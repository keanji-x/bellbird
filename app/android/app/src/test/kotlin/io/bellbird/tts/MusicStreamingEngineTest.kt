package io.bellbird.tts

import io.bellbird.tts.engine.PlaybackAdmission
import io.bellbird.tts.music.BufferedMusicSegment
import io.bellbird.tts.music.MusicGenerationGuard
import io.bellbird.tts.music.MusicReadResult
import io.bellbird.tts.music.MusicResumeAction
import io.bellbird.tts.music.MusicStreamLoopResult
import io.bellbird.tts.music.NativeCancelTokenSlot
import io.bellbird.tts.music.NpuReleaseSignal
import io.bellbird.tts.music.PauseCrossfadeSignal
import io.bellbird.tts.music.PrebufferNpuHandoff
import io.bellbird.tts.music.StreamingExitAction
import io.bellbird.tts.music.StreamingMusicSegment
import io.bellbird.tts.music.abortPlaybackFailureState
import io.bellbird.tts.music.beginInitialTrackLocked
import io.bellbird.tts.music.canTransitionCrossfadeToPlaying
import io.bellbird.tts.music.prebufferThermalRejectionReason
import io.bellbird.tts.music.resolveMusicResumeAction
import io.bellbird.tts.music.resolveStreamingLoopExit
import io.bellbird.tts.music.reuseTrackHandoffLocked
import io.bellbird.tts.music.retireForegroundProducerIfCurrent
import io.bellbird.tts.music.runAfterPrebufferHandoff
import io.bellbird.tts.music.runMusicStreamLoop
import io.bellbird.tts.music.shouldEnterBufferingPaused
import io.bellbird.tts.music.startCrossfadeTrackIfAllowed
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class MusicStreamingEngineTest {
    @Test
    fun npuReleaseSignalFiresStrictlyOnceAndIgnoresShortOrUnflaggedProgress() {
        val signal = NpuReleaseSignal(flagMask = 1L)
        val count = AtomicInteger(0)

        assertFalse(signal.checkProgress(longArrayOf(1L, 2L, 3L, 4L)) { count.incrementAndGet() })
        assertFalse(signal.checkProgress(longArrayOf(2L, 8L, 16L, 0L, 0L)) { count.incrementAndGet() })
        assertFalse(signal.checkProgress(longArrayOf(2L, 8L, 16L, 0L, 2L)) { count.incrementAndGet() })
        assertFalse(signal.isSignaled)
        assertEquals(0, count.get())

        // Bit 0 set fires once; subsequent checks from poller or read-loop are no-ops.
        assertTrue(signal.checkProgress(longArrayOf(3L, 1L, 8L, 100L, 1L)) { count.incrementAndGet() })
        assertTrue(signal.isSignaled)
        assertFalse(signal.checkProgress(longArrayOf(3L, 2L, 8L, 200L, 3L)) { count.incrementAndGet() })
        assertFalse(signal.checkFlags(1L) { count.incrementAndGet() })
        assertEquals(1, count.get())
    }

    @Test
    fun npuReleaseSignalIsThreadSafeAcrossConcurrentPollerAndReadLoop() {
        val signal = NpuReleaseSignal(flagMask = 1L)
        val count = AtomicInteger(0)
        val start = CountDownLatch(1)
        val done = CountDownLatch(2)

        val poller = Thread {
            start.await()
            repeat(500) {
                signal.checkFlags(1L) { count.incrementAndGet() }
            }
            done.countDown()
        }
        val reader = Thread {
            start.await()
            repeat(500) {
                signal.checkProgress(longArrayOf(3L, 1L, 4L, 0L, 1L)) { count.incrementAndGet() }
            }
            done.countDown()
        }
        poller.start()
        reader.start()
        start.countDown()
        assertTrue(done.await(2, TimeUnit.SECONDS))
        assertEquals(1, count.get())
    }

    @Test
    fun runMusicStreamLoopReleasesNpuEarlyAndUnblocksConcurrentPrebufferExecutor() {
        val gate = PlaybackAdmission(2_000)
        val prebufferExecutor = Executors.newSingleThreadExecutor {
            Thread(it, "BellbirdMusicPrebuf").apply { isDaemon = true }
        }
        try {
            val prebufStarted = CountDownLatch(1)
            val prebufFinished = CountDownLatch(1)
            val fgChunk2Gate = CountDownLatch(1)
            val fgReleasedCount = AtomicInteger(0)
            val prebufThreadName = AtomicBoolean(false)
            val prebufOverlappedFgGpu = AtomicBoolean(false)
            val fgStillDrainingGpu = AtomicBoolean(true)
            val readIndex = AtomicInteger(0)

            val fgResult = gate.withReleasablePermit(enabled = true, cancelled = { false }) { releaseEarly ->
                val signal = NpuReleaseSignal(flagMask = 1L)
                val readProg = LongArray(5)
                runMusicStreamLoop(
                    npuReleaseSignal = signal,
                    readProgress = readProg,
                    statusOk = 0,
                    statusCancelled = 5,
                    isStale = { false },
                    readOnce = {
                        val idx = readIndex.incrementAndGet()
                        if (idx == 2) {
                            // Hold foreground GPU drain open until prebuffer completes its NPU work.
                            assertTrue(prebufFinished.await(2, TimeUnit.SECONDS))
                        }
                        MusicReadResult(
                            status = 0,
                            bytesRead = 4800,
                            eof = idx == 2,
                            readStartMs = idx * 100L,
                            readEndMs = idx * 100L + 50L,
                        )
                    },
                    pollProgress = { prog ->
                        // Window 1 clear (no early release yet); chunk 1 finishes after NPU_RELEASED.
                        prog[0] = 3L
                        prog[4] = if (readIndex.get() >= 1) 1L else 0L
                        0
                    },
                    onNpuReleased = {
                        fgReleasedCount.incrementAndGet()
                        releaseEarly()
                        prebufferExecutor.execute {
                            prebufThreadName.set(Thread.currentThread().name == "BellbirdMusicPrebuf")
                            gate.withReleasablePermit(enabled = true, cancelled = { false }) {
                                prebufStarted.countDown()
                                prebufOverlappedFgGpu.set(fgStillDrainingGpu.get())
                                fgChunk2Gate.countDown()
                            }
                            prebufFinished.countDown()
                        }
                    },
                    onChunk = { _, _, _, eof ->
                        if (eof) {
                            fgStillDrainingGpu.set(false)
                        }
                    },
                    onEof = { _, _ -> },
                    onError = {},
                )
            }

            assertEquals(MusicStreamLoopResult.Completed, fgResult)
            assertTrue(prebufStarted.await(2, TimeUnit.SECONDS))
            assertTrue(prebufFinished.await(2, TimeUnit.SECONDS))
            assertEquals(1, fgReleasedCount.get())
            assertTrue("prebuffer must run on BellbirdMusicPrebuf", prebufThreadName.get())
            assertTrue("prebuffer must acquire permit while foreground is still draining GPU", prebufOverlappedFgGpu.get())

            // Permit count invariant must still hold (<= 1).
            assertTrue(gate.enter { false })
            assertFalse(gate.enter { false })
            gate.leave()
        } finally {
            prebufferExecutor.shutdownNow()
        }
    }

    @Test
    fun runMusicStreamLoopDoesNotReleaseBeforeFlagIsSetOnMultiWindowStream() {
        val signal = NpuReleaseSignal(flagMask = 1L)
        val readProg = LongArray(5)
        val readIndex = AtomicInteger(0)
        val releasedAtRead = AtomicInteger(-1)
        val releaseCalls = AtomicInteger(0)

        val result = runMusicStreamLoop(
            npuReleaseSignal = signal,
            readProgress = readProg,
            statusOk = 0,
            statusCancelled = 5,
            isStale = { false },
            readOnce = {
                val idx = readIndex.incrementAndGet()
                MusicReadResult(status = 0, bytesRead = 1024, eof = idx == 3, readStartMs = 0L, readEndMs = 10L)
            },
            pollProgress = { prog ->
                prog[0] = 2L
                // Only set NPU_RELEASED after final window (read 3).
                prog[4] = if (readIndex.get() >= 3) 1L else 0L
                0
            },
            onNpuReleased = {
                releasedAtRead.set(readIndex.get())
                releaseCalls.incrementAndGet()
            },
            onChunk = { _, _, _, _ -> },
            onEof = { _, _ -> },
            onError = {},
        )

        assertEquals(MusicStreamLoopResult.Completed, result)
        assertEquals(1, releaseCalls.get())
        assertEquals(3, releasedAtRead.get())
    }

    @Test
    fun runMusicStreamLoopPropagatesCancelledAndReadErrorWithoutFalseCompletion() {
        var reportedErr = ""
        val cancelledResult = runMusicStreamLoop(
            npuReleaseSignal = NpuReleaseSignal(1L),
            readProgress = LongArray(5),
            statusOk = 0,
            statusCancelled = 5,
            isStale = { false },
            readOnce = { MusicReadResult(status = 5, bytesRead = 0, eof = false, readStartMs = 0L, readEndMs = 1L) },
            pollProgress = { 0 },
            onNpuReleased = {},
            onChunk = { _, _, _, _ -> },
            onEof = { _, _ -> },
            onError = { reportedErr = it },
        )
        assertEquals(MusicStreamLoopResult.Failed("MUSIC_CANCELLED"), cancelledResult)
        assertEquals("MUSIC_CANCELLED", reportedErr)

        val errResult = runMusicStreamLoop(
            npuReleaseSignal = NpuReleaseSignal(1L),
            readProgress = LongArray(5),
            statusOk = 0,
            statusCancelled = 5,
            isStale = { false },
            readOnce = { MusicReadResult(status = 99, bytesRead = 0, eof = false, readStartMs = 0L, readEndMs = 1L) },
            pollProgress = { 0 },
            onNpuReleased = {},
            onChunk = { _, _, _, _ -> },
            onEof = { _, _ -> },
            onError = { reportedErr = it },
        )
        assertEquals(MusicStreamLoopResult.Failed("MUSIC_READ_FAILED:99"), errResult)
        assertEquals("MUSIC_READ_FAILED:99", reportedErr)
    }

    @Test
    fun runMusicStreamLoopSkipsPollOncePollerAlreadySignaledNpuReleased() {
        val signal = NpuReleaseSignal(1L)
        val releaseCalls = AtomicInteger(0)
        // Simulate poller observing NPU_RELEASED before the read loop finishes chunk #1.
        assertTrue(signal.checkFlags(1L) { releaseCalls.incrementAndGet() })
        val pollCalls = AtomicInteger(0)

        val result = runMusicStreamLoop(
            npuReleaseSignal = signal,
            readProgress = LongArray(5),
            statusOk = 0,
            statusCancelled = 5,
            isStale = { false },
            readOnce = {
                MusicReadResult(status = 0, bytesRead = 4800, eof = true, readStartMs = 0L, readEndMs = 10L)
            },
            pollProgress = {
                pollCalls.incrementAndGet()
                0
            },
            onNpuReleased = { releaseCalls.incrementAndGet() },
            onChunk = { _, _, _, _ -> },
            onEof = { _, _ -> },
            onError = {},
        )
        assertEquals(MusicStreamLoopResult.Completed, result)
        assertEquals(0, pollCalls.get())
        assertEquals(1, releaseCalls.get())
    }

    @Test
    fun abortPlaybackFailureSynchronouslyCancelsSpeculativePrebuffer() {
        val cancelledTokens = mutableListOf<Long>()
        val freedTokens = AtomicLong(0L)
        val activeSlot = NativeCancelTokenSlot(
            cancelFn = { cancelledTokens.add(it) },
            freeFn = { freedTokens.addAndGet(it) },
        )
        val prebufSlot = NativeCancelTokenSlot(
            cancelFn = { cancelledTokens.add(it) },
            freeFn = { freedTokens.addAndGet(it) },
        )
        activeSlot.publish(101L)
        prebufSlot.publish(202L)

        val guard = MusicGenerationGuard()
        val (fgGen, prebufGen) = guard.nextPrebuffer()
        val pauseSignal = PauseCrossfadeSignal()
        pauseSignal.pause()
        val streaming = StreamingMusicSegment("seg_1", "lofi_piano", 42L)

        val errGen = abortPlaybackFailureState(
            activeToken = activeSlot,
            prebufferToken = prebufSlot,
            streamingSeg = streaming,
            genGuard = guard,
            pauseSignal = pauseSignal,
        )

        assertTrue(errGen > fgGen)
        assertFalse(guard.isPlaybackCurrent(fgGen))
        assertFalse(guard.isPrebufferCurrent(fgGen, prebufGen))
        assertFalse(pauseSignal.paused)
        assertTrue(streaming.isCancelled())
        assertEquals(listOf(101L, 202L), cancelledTokens)

        activeSlot.detachAndFree()
        prebufSlot.detachAndFree()
    }

    @Test
    fun prebufferNpuHandoffWaitsForSlowCancelledPrebufferPastExternalTimeout() {
        // External caller timeout stays 1500 ms (simulated with 150 ms here), while own
        // cancelled prebuffer unwinding takes 350 ms (> external timeout) -> foreground MUST
        // wait via PrebufferNpuHandoff and succeed without NPU_BUSY!
        val gate = PlaybackAdmission(waitMs = 150)
        val handoff = PrebufferNpuHandoff(maxWaitMs = 2_000)
        val prebufAcquired = CountDownLatch(1)
        val fgWaiting = CountDownLatch(1)
        val fgSucceeded = AtomicBoolean(false)
        val fgTimedOut = AtomicBoolean(false)
        val prebufUnwound = AtomicBoolean(false)

        val prebufThread = Thread({
            gate.withReleasablePermit(enabled = true, cancelled = { false }) {
                handoff.markAcquired()
                try {
                    prebufAcquired.countDown()
                    assertTrue(fgWaiting.await(1, TimeUnit.SECONDS))
                    // Simulate uninterruptible native open/init unwind longer than external timeout.
                    Thread.sleep(350L)
                    prebufUnwound.set(true)
                } finally {
                    // Release semaphore permit BEFORE marking handoff released.
                }
            }
            handoff.markReleased()
        }, "BellbirdMusicPrebuf")

        val fgThread = Thread({
            fgWaiting.countDown()
            assertTrue("handoff must wait until prebuffer releases", handoff.awaitRelease { false })
            val res = gate.withReleasablePermit(
                enabled = true,
                cancelled = { false },
                onTimeout = { fgTimedOut.set(true) },
            ) {
                assertTrue(prebufUnwound.get())
                "fg-started"
            }
            fgSucceeded.set(res == "fg-started")
        }, "BellbirdMusicGen")

        prebufThread.start()
        assertTrue(prebufAcquired.await(1, TimeUnit.SECONDS))
        fgThread.start()
        prebufThread.join(2_000)
        fgThread.join(2_000)

        assertFalse(prebufThread.isAlive)
        assertFalse(fgThread.isAlive)
        assertFalse("must NOT trip NPU_BUSY when waiting for own cancelled prebuffer", fgTimedOut.get())
        assertTrue(fgSucceeded.get())
        assertFalse(handoff.isHolding)

        // When no prebuffer holds the NPU, external caller timeout stays intact (fail-fast).
        assertTrue(gate.enter { false })
        try {
            assertTrue(handoff.awaitRelease { false })
            var externalTimedOut = false
            gate.withReleasablePermit(
                enabled = true,
                cancelled = { false },
                onTimeout = { externalTimedOut = true },
            ) { "never" }
            assertTrue(externalTimedOut)
        } finally {
            gate.leave()
        }
    }

    @Test
    fun prebufferNpuHandoffWakesImmediatelyOnReleaseAndRespectsStale() {
        val handoff = PrebufferNpuHandoff(maxWaitMs = 5_000)
        handoff.markAcquired()
        val stale = AtomicBoolean(false)
        val started = CountDownLatch(1)
        val done = CountDownLatch(1)
        var returned = true
        val t0 = System.nanoTime()
        Thread {
            started.countDown()
            returned = handoff.awaitRelease { stale.get() }
            done.countDown()
        }.start()
        assertTrue(started.await(1, TimeUnit.SECONDS))
        Thread.sleep(30L)
        stale.set(true)
        handoff.wakeAll()
        assertTrue(done.await(1, TimeUnit.SECONDS))
        val elapsedMs = TimeUnit.NANOSECONDS.toMillis(System.nanoTime() - t0)
        assertFalse(returned)
        assertTrue("stale wakeup should be prompt (took ${elapsedMs}ms)", elapsedMs < 500L)
    }

    @Test
    fun stalePlayLoopRetireNeverCancelsNewerStartSegmentC() {
        val lock = Any()
        val guard = MusicGenerationGuard()
        val prodGen = AtomicLong(0L)
        val cancelledTokens = mutableListOf<Long>()
        val activeToken = NativeCancelTokenSlot(cancelFn = { cancelledTokens.add(it) }, freeFn = {})

        // Segment A starts.
        val playGenA = guard.nextPlayback()
        val segA = StreamingMusicSegment("seg_A", "lofi_piano", 1L)
        var currentSeg: StreamingMusicSegment? = segA
        activeToken.publish(11L)

        // Before old loop A calls retire, startSegment(C) replaces generation and active segment.
        val playGenC = guard.nextPlayback()
        val prodGenC = prodGen.incrementAndGet()
        val segC = StreamingMusicSegment("seg_C", "rainy_jazz", 2L)
        currentSeg = segC
        activeToken.publish(22L)

        val retiredA = retireForegroundProducerIfCurrent(
            lock = lock,
            genGuard = guard,
            producerGen = prodGen,
            expectedPlayGen = playGenA,
            expectedSeg = segA,
            currentSeg = { currentSeg },
            clearCurrentSeg = { currentSeg = null },
            activeToken = activeToken,
            cancelSeg = true,
        )
        assertFalse("stale A handoff must NOT retire C", retiredA)
        assertEquals(prodGenC, prodGen.get())
        assertTrue(guard.isPlaybackCurrent(playGenC))
        assertTrue(currentSeg === segC)
        assertFalse(segC.isCancelled())
        assertTrue(cancelledTokens.isEmpty())

        // Even with matching playGen, mismatched streaming identity (already replaced/retired) does nothing.
        val retiredMismatched = retireForegroundProducerIfCurrent(
            lock = lock,
            genGuard = guard,
            producerGen = prodGen,
            expectedPlayGen = playGenC,
            expectedSeg = segA,
            currentSeg = { currentSeg },
            clearCurrentSeg = { currentSeg = null },
            activeToken = activeToken,
            cancelSeg = true,
        )
        assertFalse(retiredMismatched)
        assertFalse(segC.isCancelled())
        assertTrue(cancelledTokens.isEmpty())

        // Matching C generation and identity retires C atomically.
        val retiredC = retireForegroundProducerIfCurrent(
            lock = lock,
            genGuard = guard,
            producerGen = prodGen,
            expectedPlayGen = playGenC,
            expectedSeg = segC,
            currentSeg = { currentSeg },
            clearCurrentSeg = { currentSeg = null },
            activeToken = activeToken,
            cancelSeg = true,
        )
        assertTrue(retiredC)
        assertEquals(prodGenC + 1L, prodGen.get())
        assertTrue(segC.isCancelled())
        assertEquals(listOf(22L), cancelledTokens)
    }

    @Test
    fun runAfterPrebufferHandoffReturnsTimeoutErrorAndNeverFallsThroughToNpuBusy() {
        val handoff = PrebufferNpuHandoff(maxWaitMs = 50L)
        handoff.markAcquired()
        var reportedError: String? = null
        var enteredAcquire = false
        var staleCalled = false

        val outcome = runAfterPrebufferHandoff(
            handoff = handoff,
            isStale = { false },
            onStale = {
                staleCalled = true
                "ABORTED"
            },
            onHandoffTimeout = { err ->
                reportedError = err
                err
            },
            block = {
                enteredAcquire = true
                "ACQUIRED"
            },
        )
        assertEquals("PREBUFFER_HANDOFF_TIMEOUT", outcome)
        assertEquals("PREBUFFER_HANDOFF_TIMEOUT", reportedError)
        assertFalse("must NEVER fall through to NPU_BUSY after internal handoff timeout", enteredAcquire)
        assertFalse(staleCalled)

        // When prebuffer unwinds at 2,000 ms (> default 1,500 ms external timeout), handoff succeeds cleanly!
        val gate = PlaybackAdmission(waitMs = 1_500L)
        val realHandoff = PrebufferNpuHandoff()
        val prebufHolding = CountDownLatch(1)
        val fgStart = CountDownLatch(1)
        val prebufDone = AtomicBoolean(false)
        var fgError: String? = null
        var fgOk = false

        val prebuf = Thread({
            gate.withReleasablePermit(enabled = true, cancelled = { false }) {
                realHandoff.markAcquired()
                prebufHolding.countDown()
                assertTrue(fgStart.await(1, TimeUnit.SECONDS))
                Thread.sleep(2_000L)
                prebufDone.set(true)
            }
            realHandoff.markReleased()
        }, "BellbirdMusicPrebuf")

        val fg = Thread({
            fgStart.countDown()
            val res = runAfterPrebufferHandoff(
                handoff = realHandoff,
                isStale = { false },
                onStale = { "ABORTED" },
                onHandoffTimeout = { err ->
                    fgError = err
                    err
                },
                block = {
                    gate.withReleasablePermit(
                        enabled = true,
                        cancelled = { false },
                        onTimeout = { fgError = "NPU_BUSY" },
                    ) {
                        assertTrue(prebufDone.get())
                        "OK"
                    } ?: "FAIL"
                },
            )
            fgOk = res == "OK"
        }, "BellbirdMusicGen")

        prebuf.start()
        assertTrue(prebufHolding.await(1, TimeUnit.SECONDS))
        fg.start()
        prebuf.join(4_000L)
        fg.join(4_000L)

        assertFalse(prebuf.isAlive)
        assertFalse(fg.isAlive)
        assertTrue("foreground must succeed after 2s own-prebuffer unwind", fgOk)
        assertEquals(null, fgError)
    }

    @Test
    fun prebufferThermalRejectionReasonEnforcesPlayingThresholds() {
        assertEquals(
            "thermal_critical",
            prebufferThermalRejectionReason(false, "critical", "playing", 29_000L, 30_000L),
        )
        assertEquals(
            "thermal_moderate",
            prebufferThermalRejectionReason(true, "moderate", "generating", 0L, 30_000L),
        )
        assertEquals(
            "thermal_moderate",
            prebufferThermalRejectionReason(true, "moderate", "playing", 14_999L, 30_000L),
        )
        assertEquals(
            null,
            prebufferThermalRejectionReason(true, "moderate", "playing", 15_000L, 30_000L),
        )
        assertEquals(
            "thermal_severe",
            prebufferThermalRejectionReason(true, "severe", "playing", 20_999L, 30_000L),
        )
        assertEquals(
            null,
            prebufferThermalRejectionReason(true, "severe", "playing", 21_000L, 30_000L),
        )
        assertEquals(
            null,
            prebufferThermalRejectionReason(true, "normal", "generating", 0L, 0L),
        )
    }

    @Test
    fun resolveStreamingLoopExitHandsOffToBufferedNextEvenOnRacingCancelOrError() {
        val lock = Any()
        val guard = MusicGenerationGuard()
        val prodGen = AtomicLong(0L)
        val activeToken = NativeCancelTokenSlot(cancelFn = {}, freeFn = {})
        val playGen = guard.nextPlayback()
        val segA = StreamingMusicSegment("seg_A", "lofi_piano", 1L)
        var currentSeg: StreamingMusicSegment? = segA
        activeToken.publish(77L)
        val segB = BufferedMusicSegment("seg_B", "lofi_piano", 2L, ByteArray(4800))
        var bufferedNext: BufferedMusicSegment? = segB
        val pauseSignal = PauseCrossfadeSignal()
        var emittedIdle = false

        // Simulate manual crossfadeToNext(): retires A (clears activeStreamingSeg) and sets crossfadeRequested.
        assertTrue(
            retireForegroundProducerIfCurrent(
                lock = lock,
                genGuard = guard,
                producerGen = prodGen,
                expectedPlayGen = playGen,
                expectedSeg = segA,
                currentSeg = { currentSeg },
                clearCurrentSeg = { currentSeg = null },
                activeToken = activeToken,
                cancelSeg = false,
            ),
        )
        pauseSignal.requestCrossfadeAndWake()

        // Racing MUSIC_CANCELLED / error arrives in playStreamingLoop -> MUST still hand off to B!
        val actionOnErr = resolveStreamingLoopExit(
            lock = lock,
            destroyed = { false },
            genGuard = guard,
            expectedPlayGen = playGen,
            expectedSeg = segA,
            currentSeg = { currentSeg },
            streamErrorCode = "MUSIC_CANCELLED",
            pauseSignal = pauseSignal,
            takeBufferedNext = {
                val b = bufferedNext
                bufferedNext = null
                b
            },
            onEmitIdle = { emittedIdle = true },
        )
        assertTrue("expected HandOffToBuffered(B), got $actionOnErr", actionOnErr is StreamingExitAction.HandOffToBuffered)
        assertEquals(segB, (actionOnErr as StreamingExitAction.HandOffToBuffered).segment)
        assertEquals(null, bufferedNext)
        assertFalse(pauseSignal.isCrossfadeRequested)
        assertFalse(emittedIdle)

        // Same guarantee when loop exits via Cancelled (streamErrorCode == null).
        bufferedNext = segB
        pauseSignal.requestCrossfadeAndWake()
        val actionOnCancel = resolveStreamingLoopExit(
            lock = lock,
            destroyed = { false },
            genGuard = guard,
            expectedPlayGen = playGen,
            expectedSeg = segA,
            currentSeg = { currentSeg },
            streamErrorCode = null,
            pauseSignal = pauseSignal,
            takeBufferedNext = {
                val b = bufferedNext
                bufferedNext = null
                b
            },
            onEmitIdle = { emittedIdle = true },
        )
        assertEquals(StreamingExitAction.HandOffToBuffered(segB), actionOnCancel)
        assertFalse(emittedIdle)

        // Without a pending crossfade: retired A error exits silently; live A error returns AbortError.
        val retiredErr = resolveStreamingLoopExit(
            lock = lock,
            destroyed = { false },
            genGuard = guard,
            expectedPlayGen = playGen,
            expectedSeg = segA,
            currentSeg = { currentSeg },
            streamErrorCode = "MUSIC_READ_FAILED:99",
            pauseSignal = pauseSignal,
            takeBufferedNext = { null },
            onEmitIdle = { emittedIdle = true },
        )
        assertEquals(StreamingExitAction.ExitSilent, retiredErr)
        assertFalse(emittedIdle)

        currentSeg = segA
        val liveErr = resolveStreamingLoopExit(
            lock = lock,
            destroyed = { false },
            genGuard = guard,
            expectedPlayGen = playGen,
            expectedSeg = segA,
            currentSeg = { currentSeg },
            streamErrorCode = "MUSIC_READ_FAILED:99",
            pauseSignal = pauseSignal,
            takeBufferedNext = { null },
            onEmitIdle = { emittedIdle = true },
        )
        assertEquals(StreamingExitAction.AbortError("MUSIC_READ_FAILED:99"), liveErr)
        assertFalse(emittedIdle)
    }

    @Test
    fun abortErrorMarksPlayLoopExitingUnderLockSoLateCrossfadeLaunchesBOnce() {
        val lock = Any()
        val guard = MusicGenerationGuard()
        val prodGen = AtomicLong(0L)
        val activeToken = NativeCancelTokenSlot(cancelFn = {}, freeFn = {})
        val playGenA = guard.nextPlayback()
        val segA = StreamingMusicSegment("seg_A", "lofi_piano", 1L)
        var currentSeg: StreamingMusicSegment? = segA
        activeToken.publish(88L)
        val segB = BufferedMusicSegment("seg_B", "lofi_piano", 2L, ByteArray(4800))
        var bufferedNext: BufferedMusicSegment? = segB
        val pauseSignal = PauseCrossfadeSignal()
        var playLoopExiting = false
        var activePlayLoop = true
        val launchedSegments = mutableListOf<BufferedMusicSegment>()
        var emittedIdle = false

        // 1. Play loop A hits streamErrorCode BEFORE crossfadeToNext() ran (crossfadeRequested == false).
        //    resolveStreamingLoopExit returns AbortError AND sets playLoopExiting = true inside stateLock!
        val exitAction = resolveStreamingLoopExit(
            lock = lock,
            destroyed = { false },
            genGuard = guard,
            expectedPlayGen = playGenA,
            expectedSeg = segA,
            currentSeg = { currentSeg },
            streamErrorCode = "MUSIC_READ_FAILED:99",
            pauseSignal = pauseSignal,
            takeBufferedNext = {
                val b = bufferedNext
                bufferedNext = null
                b
            },
            onMarkExiting = { playLoopExiting = true },
            onEmitIdle = { emittedIdle = true },
        )
        assertEquals(StreamingExitAction.AbortError("MUSIC_READ_FAILED:99"), exitAction)
        assertTrue("playLoopExiting MUST be true before releasing stateLock", playLoopExiting)
        assertFalse(emittedIdle)

        // 2. Manual crossfadeToNext() arrives AFTER exit decision released lock, BEFORE abortPlaybackFailure!
        //    Because playLoopExiting == true, it launches B directly with a fresh playGenB.
        var playGenB = 0L
        val crossfadeResult = synchronized(lock) {
            val b = bufferedNext
            if (b == null) {
                false to "NO_BUFFERED_SEGMENT"
            } else {
                retireForegroundProducerIfCurrent(
                    lock = lock,
                    genGuard = guard,
                    producerGen = prodGen,
                    expectedPlayGen = guard.currentPlayback(),
                    expectedSeg = segA,
                    currentSeg = { currentSeg },
                    clearCurrentSeg = { currentSeg = null },
                    activeToken = activeToken,
                    cancelSeg = false,
                )
                pauseSignal.requestCrossfadeAndWake()
                if (!activePlayLoop || playLoopExiting) {
                    bufferedNext = null
                    playLoopExiting = false
                    playGenB = guard.nextPlayback()
                    launchedSegments.add(b)
                }
                true to "OK"
            }
        }
        assertEquals(true to "OK", crossfadeResult)
        assertEquals(listOf(segB), launchedSegments)
        assertEquals(null, bufferedNext)
        assertTrue(guard.isPlaybackCurrent(playGenB))
        assertFalse(guard.isPlaybackCurrent(playGenA))

        // 3. Stale AbortError from A now tries to abort with playGenA -> ignored, B stays alive!
        val staleAbortApplied = synchronized(lock) {
            if (!guard.isPlaybackCurrent(playGenA)) {
                false
            } else {
                activePlayLoop = false
                true
            }
        }
        assertFalse(staleAbortApplied)
        assertTrue(activePlayLoop)
        assertEquals(1, launchedSegments.size)

        // 4. Stale loop from playGenA must NEVER mark playLoopExiting on newer playGenB!
        var markedForB = false
        val staleExit = resolveStreamingLoopExit(
            lock = lock,
            destroyed = { false },
            genGuard = guard,
            expectedPlayGen = playGenA,
            expectedSeg = segA,
            currentSeg = { currentSeg },
            streamErrorCode = "MUSIC_CANCELLED",
            pauseSignal = pauseSignal,
            takeBufferedNext = { null },
            onMarkExiting = { markedForB = true },
            onEmitIdle = {},
        )
        assertEquals(StreamingExitAction.ExitSilent, staleExit)
        assertFalse("stale playGenA must NOT mark playLoopExiting for playGenB", markedForB)
    }

    @Test
    fun shouldEnterBufferingPausedMatchesLatePrebufferStatesOnly() {
        assertTrue(shouldEnterBufferingPaused("idle", prebufferInFlight = true, hasBufferedNext = false))
        assertTrue(shouldEnterBufferingPaused("idle", prebufferInFlight = false, hasBufferedNext = true))
        assertTrue(shouldEnterBufferingPaused("idle", prebufferInFlight = true, hasBufferedNext = true))
        assertFalse(shouldEnterBufferingPaused("idle", prebufferInFlight = false, hasBufferedNext = false))
        assertFalse(shouldEnterBufferingPaused("playing", prebufferInFlight = true, hasBufferedNext = true))
        assertFalse(shouldEnterBufferingPaused("paused", prebufferInFlight = true, hasBufferedNext = true))
        assertFalse(shouldEnterBufferingPaused("generating", prebufferInFlight = true, hasBufferedNext = false))
        assertFalse(shouldEnterBufferingPaused("error", prebufferInFlight = false, hasBufferedNext = true))
    }

    @Test
    fun initialTrackPlayGuardBlocksConcurrentPauseStopAndDestroy() {
        val lock = Any()
        val guard = MusicGenerationGuard()
        val pauseSignal = PauseCrossfadeSignal()
        val playGen = guard.nextPlayback()
        var trackPlays = 0

        // Unpaused & current starting from "idle" (favorite) or "generating" (streaming) -> plays.
        for (initialState in listOf("idle", "generating")) {
            assertTrue(
                startCrossfadeTrackIfAllowed(
                    lock = lock,
                    canStart = {
                        canTransitionCrossfadeToPlaying(
                            isPlaybackCurrent = guard.isPlaybackCurrent(playGen),
                            isSameTrack = true,
                            isDestroyed = false,
                            isPaused = pauseSignal.paused,
                            currentState = initialState,
                        )
                    },
                    onStart = { trackPlays++ },
                ),
            )
        }
        assertEquals(2, trackPlays)

        // Concurrent pause() before initial track.play() -> must NOT start audio.
        pauseSignal.pause()
        assertFalse(
            startCrossfadeTrackIfAllowed(
                lock = lock,
                canStart = {
                    canTransitionCrossfadeToPlaying(
                        isPlaybackCurrent = guard.isPlaybackCurrent(playGen),
                        isSameTrack = true,
                        isDestroyed = false,
                        isPaused = pauseSignal.paused,
                        currentState = "generating",
                    )
                },
                onStart = { trackPlays++ },
            ),
        )
        assertEquals(2, trackPlays)

        // Concurrent stop() invalidating playGen -> must NOT start audio.
        pauseSignal.reset()
        guard.invalidateAll()
        assertFalse(
            startCrossfadeTrackIfAllowed(
                lock = lock,
                canStart = {
                    canTransitionCrossfadeToPlaying(
                        isPlaybackCurrent = guard.isPlaybackCurrent(playGen),
                        isSameTrack = true,
                        isDestroyed = false,
                        isPaused = pauseSignal.paused,
                        currentState = "idle",
                    )
                },
                onStart = { trackPlays++ },
            ),
        )
        assertEquals(2, trackPlays)

        // Destroyed or replaced track -> must NOT start audio.
        val playGen2 = guard.nextPlayback()
        assertFalse(
            startCrossfadeTrackIfAllowed(
                lock = lock,
                canStart = {
                    canTransitionCrossfadeToPlaying(
                        isPlaybackCurrent = guard.isPlaybackCurrent(playGen2),
                        isSameTrack = true,
                        isDestroyed = true,
                        isPaused = false,
                        currentState = "idle",
                    )
                },
                onStart = { trackPlays++ },
            ),
        )
        assertFalse(
            startCrossfadeTrackIfAllowed(
                lock = lock,
                canStart = {
                    canTransitionCrossfadeToPlaying(
                        isPlaybackCurrent = guard.isPlaybackCurrent(playGen2),
                        isSameTrack = false,
                        isDestroyed = false,
                        isPaused = false,
                        currentState = "idle",
                    )
                },
                onStart = { trackPlays++ },
            ),
        )
        assertEquals(2, trackPlays)
    }

    @Test
    fun resumeDuringCommittedLaunchingWindowClearsPauseWithoutWakingOldTrack() {
        assertEquals(
            MusicResumeAction.CLEAR_LAUNCHING_PAUSE,
            resolveMusicResumeAction(
                bufferingPaused = false,
                hasBufferedNext = false,
                prebufferInFlight = false,
                state = "idle",
                launchingBufferedNext = true,
                pauseSignalPaused = true,
            ),
        )
        assertEquals(
            MusicResumeAction.NONE,
            resolveMusicResumeAction(
                bufferingPaused = false,
                hasBufferedNext = false,
                prebufferInFlight = false,
                state = "idle",
                launchingBufferedNext = false,
                pauseSignalPaused = true,
            ),
        )
        assertEquals(
            MusicResumeAction.LAUNCH_BUFFERED,
            resolveMusicResumeAction(
                bufferingPaused = true,
                hasBufferedNext = true,
                prebufferInFlight = false,
                state = "idle",
                launchingBufferedNext = false,
                pauseSignalPaused = false,
            ),
        )
        assertEquals(
            MusicResumeAction.WAIT_FOR_PREBUFFER,
            resolveMusicResumeAction(
                bufferingPaused = true,
                hasBufferedNext = false,
                prebufferInFlight = true,
                state = "idle",
                launchingBufferedNext = false,
                pauseSignalPaused = false,
            ),
        )
        assertEquals(
            MusicResumeAction.RESUME_TRACK,
            resolveMusicResumeAction(
                bufferingPaused = false,
                hasBufferedNext = false,
                prebufferInFlight = false,
                state = "paused",
                launchingBufferedNext = false,
                pauseSignalPaused = true,
            ),
        )

        // Simulate blocking playback executor between crossfadeToNext() commit and playLoopBody start.
        val lock = Any()
        val guard = MusicGenerationGuard()
        val pauseSignal = PauseCrossfadeSignal()
        val playExecutor = Executors.newSingleThreadExecutor { Thread(it, "TestBlockedPlay") }
        try {
            val blockerStarted = CountDownLatch(1)
            val releaseBlocker = CountDownLatch(1)
            val loopStarted = CountDownLatch(1)
            val loopFinished = CountDownLatch(1)
            val oldTrackPlays = AtomicInteger(0)
            val newTrackPlays = AtomicInteger(0)
            var state = "idle"
            var launchingBufferedNext = false
            var finalState = ""

            playExecutor.execute {
                blockerStarted.countDown()
                releaseBlocker.await(2, TimeUnit.SECONDS)
            }
            assertTrue(blockerStarted.await(2, TimeUnit.SECONDS))

            // 1. crossfadeToNext() dequeued B and queued playLoop(B) behind blocked executor.
            val launchGen = synchronized(lock) {
                launchingBufferedNext = true
                guard.nextPlayback()
            }
            playExecutor.execute {
                loopStarted.countDown()
                synchronized(lock) {
                    beginInitialTrackLocked(
                        isPlaybackCurrent = guard.isPlaybackCurrent(launchGen),
                        isSameTrack = true,
                        isDestroyed = false,
                        isPaused = pauseSignal.paused,
                        currentState = state,
                        onPublish = { nextState ->
                            launchingBufferedNext = false
                            state = nextState
                            finalState = nextState
                        },
                        onPlay = {
                            newTrackPlays.incrementAndGet()
                        },
                    )
                }
                loopFinished.countDown()
            }

            // 2. Quick pause() before playLoop(B) starts sets pauseSignal.paused while state == "idle".
            synchronized(lock) {
                pauseSignal.pause()
            }
            // 3. Quick resume() clears pauseSignal via CLEAR_LAUNCHING_PAUSE without calling oldTrack.play().
            synchronized(lock) {
                val action = resolveMusicResumeAction(
                    bufferingPaused = false,
                    hasBufferedNext = false,
                    prebufferInFlight = false,
                    state = state,
                    launchingBufferedNext = launchingBufferedNext,
                    pauseSignalPaused = pauseSignal.paused,
                )
                assertEquals(MusicResumeAction.CLEAR_LAUNCHING_PAUSE, action)
                pauseSignal.resume()
            }

            // 4. Release blocking executor -> B must start PLAYING exactly once, never paused, with old track untouched.
            releaseBlocker.countDown()
            assertTrue(loopStarted.await(2, TimeUnit.SECONDS))
            assertTrue(loopFinished.await(2, TimeUnit.SECONDS))
            assertEquals("playing", finalState)
            assertEquals(0, oldTrackPlays.get())
            assertEquals(1, newTrackPlays.get())

            // Verify beginInitialTrackLocked never publishes "playing" without starting the track,
            // and never calls play() when paused/stale/destroyed.
            var publishedState = ""
            var startedCount = 0
            val pausedDecision = beginInitialTrackLocked(
                isPlaybackCurrent = true,
                isSameTrack = true,
                isDestroyed = false,
                isPaused = true,
                currentState = "idle",
                onPublish = { publishedState = it },
                onPlay = { startedCount++ },
            )
            assertTrue(pausedDecision.isCurrent)
            assertFalse(pausedDecision.shouldPlay)
            assertEquals("paused", publishedState)
            assertEquals(0, startedCount)

            val staleDecision = beginInitialTrackLocked(
                isPlaybackCurrent = false,
                isSameTrack = true,
                isDestroyed = false,
                isPaused = false,
                currentState = "idle",
                onPublish = { publishedState = it },
                onPlay = { startedCount++ },
            )
            assertFalse(staleDecision.isCurrent)
            assertEquals("paused", publishedState)
            assertEquals(0, startedCount)

            val playingDecision = beginInitialTrackLocked(
                isPlaybackCurrent = true,
                isSameTrack = true,
                isDestroyed = false,
                isPaused = false,
                currentState = "idle",
                onPublish = { publishedState = it },
                onPlay = { startedCount++ },
            )
            assertTrue(playingDecision.isCurrent)
            assertTrue(playingDecision.shouldPlay)
            assertEquals("playing", publishedState)
            assertEquals(1, startedCount)
        } finally {
            playExecutor.shutdownNow()
        }
    }

    @Test
    fun reuseTrackHandoffDerivesStateFromPauseSignalAndPausesIfRaced() {
        val lock = Any()
        val pauseSignal = PauseCrossfadeSignal()
        val guard = MusicGenerationGuard()
        val playGen = guard.nextPlayback()
        var state = "paused" // Stale state from paused segment A.
        var launchingBufferedNext = true
        var trackPauses = 0
        var trackPlaying = false

        // 1. Skip to buffered B while A was paused: crossfadeToNext() cleared pauseSignal and resumed track.
        pauseSignal.requestCrossfadeAndWake()
        trackPlaying = true
        val resumedDecision = synchronized(lock) {
            reuseTrackHandoffLocked(
                isPlaybackCurrent = guard.isPlaybackCurrent(playGen),
                isSameTrack = true,
                isDestroyed = false,
                isPaused = pauseSignal.paused,
                currentState = state,
                onPublish = { nextState ->
                    launchingBufferedNext = false
                    state = nextState
                },
                onPauseTrack = {
                    trackPauses++
                    trackPlaying = false
                },
            )
        }
        assertTrue(resumedDecision.isCurrent)
        assertTrue(resumedDecision.shouldPlay)
        assertEquals("playing", state)
        assertFalse(launchingBufferedNext)
        assertTrue("reused track must remain playing", trackPlaying)
        assertEquals(0, trackPauses)

        // 2. Pausing again during handoff publishes "paused" AND pauses the reused track.
        pauseSignal.pause()
        val repausedDecision = synchronized(lock) {
            reuseTrackHandoffLocked(
                isPlaybackCurrent = guard.isPlaybackCurrent(playGen),
                isSameTrack = true,
                isDestroyed = false,
                isPaused = pauseSignal.paused,
                currentState = state,
                onPublish = { nextState -> state = nextState },
                onPauseTrack = {
                    trackPauses++
                    trackPlaying = false
                },
            )
        }
        assertTrue(repausedDecision.isCurrent)
        assertFalse(repausedDecision.shouldPlay)
        assertEquals("paused", state)
        assertFalse("reused track must be paused when pauseSignal is paused", trackPlaying)
        assertEquals(1, trackPauses)

        // 3. Stale generation, replaced track, or destroyed player performs no publish or pause.
        val stale = reuseTrackHandoffLocked(
            isPlaybackCurrent = false,
            isSameTrack = true,
            isDestroyed = false,
            isPaused = true,
            currentState = "playing",
            onPublish = { state = it },
            onPauseTrack = { trackPauses++ },
        )
        val wrongTrack = reuseTrackHandoffLocked(
            isPlaybackCurrent = true,
            isSameTrack = false,
            isDestroyed = false,
            isPaused = true,
            currentState = "playing",
            onPublish = { state = it },
            onPauseTrack = { trackPauses++ },
        )
        val destroyed = reuseTrackHandoffLocked(
            isPlaybackCurrent = true,
            isSameTrack = true,
            isDestroyed = true,
            isPaused = true,
            currentState = "playing",
            onPublish = { state = it },
            onPauseTrack = { trackPauses++ },
        )
        assertFalse(stale.isCurrent)
        assertFalse(wrongTrack.isCurrent)
        assertFalse(destroyed.isCurrent)
        assertEquals("paused", state)
        assertEquals(1, trackPauses)
    }
}
