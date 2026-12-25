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
import io.bellbird.tts.music.StreamingExitAction
import io.bellbird.tts.music.StreamingMusicSegment
import io.bellbird.tts.music.beginInitialTrackLocked
import io.bellbird.tts.music.canTransitionCrossfadeToPlaying
import io.bellbird.tts.music.resolveMusicResumeAction
import io.bellbird.tts.music.resolveStreamingLoopExit
import io.bellbird.tts.music.reuseTrackHandoffLocked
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
    fun resolveStreamingLoopExitHandsOffToStagedReplayEvenOnRacingCancelOrError() {
        val lock = Any()
        val guard = MusicGenerationGuard()
        val prodGen = AtomicLong(0L)
        val activeToken = NativeCancelTokenSlot(cancelFn = {}, freeFn = {})
        val playGen = guard.nextPlayback()
        val segA = StreamingMusicSegment("seg_A", "lofi_piano", 1L)
        var currentSeg: StreamingMusicSegment? = segA
        activeToken.publish(77L)
        val segB = BufferedMusicSegment("seg_B", "lofi_piano", 2L, ByteArray(4800))
        var stagedReplay: BufferedMusicSegment? = segB
        val pauseSignal = PauseCrossfadeSignal()
        var emittedIdle = false

        // Simulate manual crossfadeToNext(): retires A and sets crossfadeRequested.
        synchronized(lock) {
            if (guard.isPlaybackCurrent(playGen) && currentSeg === segA) {
                prodGen.incrementAndGet()
                activeToken.cancel()
                currentSeg = null
            }
        }
        pauseSignal.requestCrossfadeAndWake()

        // Racing MUSIC_CANCELLED / error arrives in playStreamingLoop -> MUST still hand off to staged B!
        val actionOnErr = resolveStreamingLoopExit(
            lock = lock,
            destroyed = { false },
            genGuard = guard,
            expectedPlayGen = playGen,
            expectedSeg = segA,
            currentSeg = { currentSeg },
            streamErrorCode = "MUSIC_CANCELLED",
            pauseSignal = pauseSignal,
            takeStagedReplay = {
                val b = stagedReplay
                stagedReplay = null
                b
            },
            onEmitIdle = { emittedIdle = true },
        )
        assertTrue("expected HandOffToBuffered(B), got $actionOnErr", actionOnErr is StreamingExitAction.HandOffToBuffered)
        assertEquals(segB, (actionOnErr as StreamingExitAction.HandOffToBuffered).segment)
        assertEquals(null, stagedReplay)
        assertFalse(pauseSignal.isCrossfadeRequested)
        assertFalse(emittedIdle)

        // Same guarantee when loop exits via Cancelled (streamErrorCode == null).
        stagedReplay = segB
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
            takeStagedReplay = {
                val b = stagedReplay
                stagedReplay = null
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
            takeStagedReplay = { null },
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
            takeStagedReplay = { null },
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
        var stagedReplay: BufferedMusicSegment? = segB
        val pauseSignal = PauseCrossfadeSignal()
        var playLoopExiting = false
        var activePlayLoop = true
        val launchedSegments = mutableListOf<BufferedMusicSegment>()
        var emittedIdle = false

        val exitAction = resolveStreamingLoopExit(
            lock = lock,
            destroyed = { false },
            genGuard = guard,
            expectedPlayGen = playGenA,
            expectedSeg = segA,
            currentSeg = { currentSeg },
            streamErrorCode = "MUSIC_READ_FAILED:99",
            pauseSignal = pauseSignal,
            takeStagedReplay = {
                val b = stagedReplay
                stagedReplay = null
                b
            },
            onMarkExiting = { playLoopExiting = true },
            onEmitIdle = { emittedIdle = true },
        )
        assertEquals(StreamingExitAction.AbortError("MUSIC_READ_FAILED:99"), exitAction)
        assertTrue("playLoopExiting MUST be true before releasing stateLock", playLoopExiting)
        assertFalse(emittedIdle)

        var playGenB = 0L
        val crossfadeResult = synchronized(lock) {
            val b = stagedReplay
            if (b == null) {
                false to "NO_BUFFERED_SEGMENT"
            } else {
                if (guard.isPlaybackCurrent(guard.currentPlayback()) && currentSeg === segA) {
                    prodGen.incrementAndGet()
                    activeToken.cancel()
                    currentSeg = null
                }
                pauseSignal.requestCrossfadeAndWake()
                if (!activePlayLoop || playLoopExiting) {
                    stagedReplay = null
                    playLoopExiting = false
                    playGenB = guard.nextPlayback()
                    launchedSegments.add(b)
                }
                true to "OK"
            }
        }
        assertEquals(true to "OK", crossfadeResult)
        assertEquals(listOf(segB), launchedSegments)
        assertEquals(null, stagedReplay)
        assertTrue(guard.isPlaybackCurrent(playGenB))
        assertFalse(guard.isPlaybackCurrent(playGenA))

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
            takeStagedReplay = { null },
            onMarkExiting = { markedForB = true },
            onEmitIdle = {},
        )
        assertEquals(StreamingExitAction.ExitSilent, staleExit)
        assertFalse("stale playGenA must NOT mark playLoopExiting for playGenB", markedForB)
    }

    @Test
    fun shouldEnterBufferingPausedMatchesBackgroundAndStagedStatesOnly() {
        assertTrue(shouldEnterBufferingPaused("idle", hasStagedNext = false, backgroundJobActive = true))
        assertTrue(shouldEnterBufferingPaused("idle", hasStagedNext = true, backgroundJobActive = false))
        assertTrue(shouldEnterBufferingPaused("idle", hasStagedNext = true, backgroundJobActive = true))
        assertFalse(shouldEnterBufferingPaused("idle", hasStagedNext = false, backgroundJobActive = false))
        assertFalse(shouldEnterBufferingPaused("playing", hasStagedNext = true, backgroundJobActive = true))
        assertFalse(shouldEnterBufferingPaused("paused", hasStagedNext = true, backgroundJobActive = true))
        assertFalse(shouldEnterBufferingPaused("generating", hasStagedNext = false, backgroundJobActive = true))
        assertFalse(shouldEnterBufferingPaused("error", hasStagedNext = true, backgroundJobActive = false))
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
                hasStagedNext = false,
                state = "idle",
                launchingNext = true,
                pauseSignalPaused = true,
                backgroundJobActive = false,
            ),
        )
        assertEquals(
            MusicResumeAction.NONE,
            resolveMusicResumeAction(
                bufferingPaused = false,
                hasStagedNext = false,
                state = "idle",
                launchingNext = false,
                pauseSignalPaused = true,
                backgroundJobActive = false,
            ),
        )
        assertEquals(
            MusicResumeAction.LAUNCH_STAGED,
            resolveMusicResumeAction(
                bufferingPaused = true,
                hasStagedNext = true,
                state = "idle",
                launchingNext = false,
                pauseSignalPaused = false,
                backgroundJobActive = false,
            ),
        )
        assertEquals(
            MusicResumeAction.WAIT_FOR_BACKGROUND,
            resolveMusicResumeAction(
                bufferingPaused = true,
                hasStagedNext = false,
                state = "idle",
                launchingNext = false,
                pauseSignalPaused = false,
                backgroundJobActive = true,
            ),
        )
        assertEquals(
            MusicResumeAction.RESUME_TRACK,
            resolveMusicResumeAction(
                bufferingPaused = false,
                hasStagedNext = false,
                state = "paused",
                launchingNext = false,
                pauseSignalPaused = true,
                backgroundJobActive = false,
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
                    hasStagedNext = false,
                    state = state,
                    launchingNext = launchingBufferedNext,
                    pauseSignalPaused = pauseSignal.paused,
                    backgroundJobActive = false,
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
