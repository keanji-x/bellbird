package io.bellbird.tts

import io.bellbird.tts.music.ActiveStreamSlot
import io.bellbird.tts.music.BufferedMusicSegment
import io.bellbird.tts.music.MusicGenerationGuard
import io.bellbird.tts.music.MusicResumeAction
import io.bellbird.tts.music.NativeCancelTokenSlot
import io.bellbird.tts.music.PauseCrossfadeSignal
import io.bellbird.tts.music.PrebufferNpuHandoff
import io.bellbird.tts.music.PrebufferTaskState
import io.bellbird.tts.music.StreamProducerHandle
import io.bellbird.tts.music.StreamingExitAction
import io.bellbird.tts.music.StreamingMusicSegment
import io.bellbird.tts.music.StreamingStartGate
import io.bellbird.tts.music.beginInitialTrackLocked
import io.bellbird.tts.music.resolveMusicResumeAction
import io.bellbird.tts.music.resolveStreamingLoopExit
import io.bellbird.tts.music.reuseTrackHandoffLocked
import io.bellbird.tts.music.runStreamingSegmentLoop
import java.io.ByteArrayOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertSame
import org.junit.Assert.assertTrue
import org.junit.Test

class StreamingPrebufferHandoffTest {
    private fun constantStereoPcm(frames: Int, left: Short, right: Short): ByteArray {
        val bb = ByteBuffer.allocate(frames * 4).order(ByteOrder.LITTLE_ENDIAN)
        repeat(frames) {
            bb.putShort(left)
            bb.putShort(right)
        }
        return bb.array()
    }

    private fun newPrebufferHandle(
        segmentId: String,
        playGen: Long,
        prebufGen: Long,
        estimatedMs: Long = 28_160L,
        hasRolling: Boolean = false,
        cancelledTokens: MutableList<Long>? = null,
        tokenPtr: Long = prebufGen * 10L,
    ): StreamProducerHandle {
        val task = PrebufferTaskState(playGen, prebufGen, segmentId)
        val seg = StreamingMusicSegment(segmentId, "lofi_piano", 100L + prebufGen, estimatedMs, hasRolling)
        val tokenSlot = NativeCancelTokenSlot(
            cancelFn = { p -> cancelledTokens?.add(p) },
            freeFn = {},
        )
        tokenSlot.publish(tokenPtr)
        return StreamProducerHandle(
            segment = seg,
            tokenSlot = tokenSlot,
            streamSlot = ActiveStreamSlot(freeFn = {}),
            initialPlayGen = playGen,
            initialProducerGen = 0L,
            initialPrebufferGen = prebufGen,
            prebufferTask = task,
            isBackgroundInitial = true,
        )
    }

    @Test
    fun promotionSwitchesStalenessFromPrebufferGenToForegroundPlayAndProducerGen() {
        val guard = MusicGenerationGuard()
        val prodGen = AtomicLong(0L)
        val cancelledTokens = mutableListOf<Long>()

        val playGen1 = guard.nextPlayback()
        val fgProdGen1 = prodGen.incrementAndGet()
        val (_, pbGen2) = guard.nextPrebuffer()

        val seg2 = newPrebufferHandle(
            segmentId = "seg_2",
            playGen = playGen1,
            prebufGen = pbGen2,
            cancelledTokens = cancelledTokens,
            tokenPtr = 202L,
        )
        seg2.npuReleased = true
        seg2.startGateOpened = true
        assertTrue(
            seg2.tryMarkReadyForStreamingHandoffLocked(
                destroyed = false,
                genGuard = guard,
                currentProducerGen = prodGen.get(),
                thermalAllowed = true,
            ),
        )
        assertTrue(seg2.readyForStreamingHandoff)

        // Promote Seg 2 onto a new foreground producerGen (reusing playGen1 on same AudioTrack).
        val promotedProdGen2 = prodGen.incrementAndGet()
        assertTrue(promotedProdGen2 > fgProdGen1)
        assertTrue(
            seg2.promoteToForegroundLocked(
                newPlayGen = playGen1,
                newProducerGen = promotedProdGen2,
                thermalAllowed = true,
            ),
        )
        assertTrue(seg2.promotedToForeground)
        assertTrue(seg2.isForeground)
        assertFalse(seg2.readyForStreamingHandoff)
        assertFalse(seg2.isStale(destroyed = false, genGuard = guard, currentProducerGen = prodGen.get()))

        // Starting Seg 3 increments prebufferGen -> MUST NOT stale out or cancel promoted Seg 2!
        val (_, pbGen3) = guard.nextPrebuffer()
        val seg3 = newPrebufferHandle(
            segmentId = "seg_3",
            playGen = playGen1,
            prebufGen = pbGen3,
            cancelledTokens = cancelledTokens,
            tokenPtr = 303L,
        )
        assertFalse("Seg 3 prebufferGen bump must NOT stale promoted Seg 2",
            seg2.isStale(destroyed = false, genGuard = guard, currentProducerGen = prodGen.get()))
        assertFalse(seg3.isStale(destroyed = false, genGuard = guard, currentProducerGen = prodGen.get()))
        assertTrue(cancelledTokens.isEmpty())

        // stop() / startSegment() invalidates BOTH promoted Seg 2 and unpromoted Seg 3!
        guard.invalidateAll()
        prodGen.incrementAndGet()
        seg2.cancel()
        seg3.cancel()
        assertTrue(seg2.isStale(destroyed = false, genGuard = guard, currentProducerGen = prodGen.get()))
        assertTrue(seg3.isStale(destroyed = false, genGuard = guard, currentProducerGen = prodGen.get()))
        assertEquals(listOf(202L, 303L), cancelledTokens)
        assertTrue(seg2.segment.isCancelled())
        assertTrue(seg3.segment.isCancelled())
    }

    @Test
    fun thermalCriticalCancelsUnpromotedRejectsPromotionAndSparesPromotedForeground() {
        val guard = MusicGenerationGuard()
        val prodGen = AtomicLong(0L)
        val cancelledTokens = mutableListOf<Long>()

        val playGen = guard.nextPlayback()
        prodGen.incrementAndGet()

        // 1. Thermal critical blocks tryMarkReadyForStreamingHandoffLocked even when npuReleased && startGateOpened.
        val (_, pb1) = guard.nextPrebuffer()
        val blockedHandle = newPrebufferHandle("seg_blocked", playGen, pb1, cancelledTokens = cancelledTokens, tokenPtr = 11L)
        blockedHandle.npuReleased = true
        blockedHandle.startGateOpened = true
        assertFalse(
            blockedHandle.tryMarkReadyForStreamingHandoffLocked(
                destroyed = false,
                genGuard = guard,
                currentProducerGen = prodGen.get(),
                thermalAllowed = false,
            ),
        )
        assertFalse(blockedHandle.readyForStreamingHandoff)

        // 2. If ready before thermal escalation, promotion is rejected once thermal becomes critical.
        assertTrue(
            blockedHandle.tryMarkReadyForStreamingHandoffLocked(
                destroyed = false,
                genGuard = guard,
                currentProducerGen = prodGen.get(),
                thermalAllowed = true,
            ),
        )
        val promotedGenAttempt = prodGen.get() + 1L
        assertFalse(
            blockedHandle.promoteToForegroundLocked(
                newPlayGen = playGen,
                newProducerGen = promotedGenAttempt,
                thermalAllowed = false,
            ),
        )
        assertFalse(blockedHandle.promotedToForeground)

        // 3. Unpromoted prebuffer cancelled on critical; promoted foreground handle is untouched!
        val promotedProdGen = prodGen.incrementAndGet()
        assertTrue(blockedHandle.promoteToForegroundLocked(playGen, promotedProdGen, thermalAllowed = true))

        val (_, pb2) = guard.nextPrebuffer()
        val unpromoted = newPrebufferHandle("seg_bg", playGen, pb2, cancelledTokens = cancelledTokens, tokenPtr = 22L)

        // Simulate handleThermalStatusChanged(!advice.allowPrebuffer): only unpromoted prebuffer is cancelled.
        if (!unpromoted.promotedToForeground) {
            guard.nextPrebuffer()
            unpromoted.cancel()
        }
        assertTrue(unpromoted.isCancelled)
        assertTrue(unpromoted.segment.isCancelled())
        assertFalse("Promoted foreground handle must survive thermal critical", blockedHandle.isCancelled)
        assertFalse(blockedHandle.segment.isCancelled())
        assertFalse(blockedHandle.isStale(destroyed = false, genGuard = guard, currentProducerGen = prodGen.get()))
        assertEquals(listOf(22L), cancelledTokens)
    }

    @Test
    fun requiresBothNpuReleasedAndStartGateOpenedAndFastEofDrainsBufferedSegment() {
        val guard = MusicGenerationGuard()
        val prodGen = AtomicLong(0L)
        val playGen = guard.nextPlayback()
        prodGen.incrementAndGet()
        val (_, pbGen) = guard.nextPrebuffer()

        val handle = newPrebufferHandle("seg_2", playGen, pbGen, estimatedMs = 28_160L)
        val chunk1 = constantStereoPcm(480, 111, -111)
        val chunk2 = constantStereoPcm(480, 222, -222)
        handle.segment.append(chunk1)

        // Early chunks without npuReleased -> NOT ready.
        handle.startGateOpened = true
        handle.npuReleased = false
        assertFalse(handle.tryMarkReadyForStreamingHandoffLocked(false, guard, prodGen.get(), thermalAllowed = true))

        // npuReleased without startGateOpened -> NOT ready.
        handle.startGateOpened = false
        handle.npuReleased = true
        assertFalse(handle.tryMarkReadyForStreamingHandoffLocked(false, guard, prodGen.get(), thermalAllowed = true))

        // Both true -> immediately ready without waiting for EOF (and idempotent on second call).
        handle.startGateOpened = true
        assertTrue(handle.tryMarkReadyForStreamingHandoffLocked(false, guard, prodGen.get(), thermalAllowed = true))
        assertTrue(handle.readyForStreamingHandoff)
        assertFalse(handle.tryMarkReadyForStreamingHandoffLocked(false, guard, prodGen.get(), thermalAllowed = true))

        // Fast EOF before promotion drains full contiguous PCM into BufferedMusicSegment.
        handle.segment.append(chunk2)
        val drained = handle.segment.drainAllBytes()
        assertArrayEquals(chunk1 + chunk2, drained)
        assertEquals(0, handle.segment.availableBytes())
        val buffered = BufferedMusicSegment("seg_2", "lofi_piano", 42L, drained)
        assertEquals(20L, buffered.durationMs)

        // Rolling continuation gate waits strictly until EOF.
        val rollingGate = StreamingStartGate(estimatedDurationMs = 28_160L, hasRollingReference = true)
        assertFalse(rollingGate.onReadResult(0L, 1_500L, 4_160L, eof = false, npuReleased = true))
        assertFalse(rollingGate.onReadResult(1_500L, 3_000L, 8_000L, eof = false, npuReleased = true))
        assertTrue(rollingGate.onReadResult(3_000L, 4_000L, 28_160L, eof = true, npuReleased = true))
    }

    @Test
    fun bufferingPausedResumeAndPromotedTrackHandoffPreservePausedState() {
        // When readyForStreamingHandoff == true, getState exposes effectiveBufferedNext = true.
        assertEquals(
            MusicResumeAction.LAUNCH_BUFFERED,
            resolveMusicResumeAction(
                bufferingPaused = true,
                hasBufferedNext = true,
                prebufferInFlight = true,
                state = "idle",
                launchingBufferedNext = false,
                pauseSignalPaused = false,
            ),
        )

        val pauseSignal = PauseCrossfadeSignal()
        pauseSignal.pause()
        var startedTrack = false
        var publishedState = ""
        val initialDecision = beginInitialTrackLocked(
            isPlaybackCurrent = true,
            isSameTrack = true,
            isDestroyed = false,
            isPaused = pauseSignal.paused,
            currentState = "idle",
            onPublish = { publishedState = it },
            onPlay = { startedTrack = true },
        )
        assertTrue(initialDecision.isCurrent)
        assertFalse("Promoted streaming start must NOT auto-play while paused", initialDecision.shouldPlay)
        assertFalse(startedTrack)
        assertEquals("paused", publishedState)

        var pausedTrack = false
        val reuseDecision = reuseTrackHandoffLocked(
            isPlaybackCurrent = true,
            isSameTrack = true,
            isDestroyed = false,
            isPaused = pauseSignal.paused,
            currentState = "playing",
            onPublish = { publishedState = it },
            onPauseTrack = { pausedTrack = true },
        )
        assertTrue(reuseDecision.isCurrent)
        assertFalse(reuseDecision.shouldPlay)
        assertTrue(pausedTrack)
        assertEquals("paused", publishedState)
    }

    @Test
    fun streamingLoopFlushesTailBeforeNaturalEofHandoffAndResolvesRacingErrorToPromotedHandle() {
        val guard = MusicGenerationGuard()
        val prodGen = AtomicLong(0L)
        val playGen = guard.nextPlayback()
        prodGen.incrementAndGet()
        val (_, pbGen) = guard.nextPrebuffer()
        val promoted = newPrebufferHandle("seg_2", playGen, pbGen)
        promoted.npuReleased = true
        promoted.startGateOpened = true
        assertTrue(promoted.tryMarkReadyForStreamingHandoffLocked(false, guard, prodGen.get(), true))
        assertTrue(promoted.promoteToForegroundLocked(playGen, prodGen.incrementAndGet(), true))

        // Natural EOF flushes entire tail of Seg 1 before returning handoffStreaming = promoted.
        val seg1 = StreamingMusicSegment("seg_1", "lofi_piano", 1L, estimatedDurationMs = 1_000L)
        val pcm1 = constantStereoPcm(500, 1234, -1234)
        seg1.append(pcm1)
        seg1.markEof()
        val written = ByteArrayOutputStream()
        var pending: StreamProducerHandle? = promoted
        val outcome = runStreamingSegmentLoop(
            seg = seg1,
            stepBytes = 400,
            crossfadeBytes = 800,
            isCurrent = { true },
            awaitIfPaused = {},
            consumeCrossfade = { false },
            takeBufferedNext = { null },
            takeStreamingHandoff = {
                val h = pending
                pending = null
                h
            },
            writeChunk = { data, off, len ->
                written.write(data, off, len)
                len
            },
            onProgress = { _, _ -> },
        )
        assertEquals("Seg 1 tail must be completely flushed before streaming handoff", pcm1.size, written.size())
        assertSame(promoted, outcome.handoffStreaming)
        assertNull(outcome.nextSegment)
        assertNull(outcome.streamErrorCode)

        // Racing cancel/error from retiring A must still hand off to promoted handle.
        val pauseSignal = PauseCrossfadeSignal()
        pauseSignal.requestCrossfadeAndWake()
        val exit = resolveStreamingLoopExit(
            lock = Any(),
            destroyed = { false },
            genGuard = guard,
            expectedPlayGen = playGen,
            expectedSeg = seg1,
            currentSeg = { promoted.segment },
            streamErrorCode = "MUSIC_CANCELLED",
            pauseSignal = pauseSignal,
            takeBufferedNext = { null },
            takeStreamingHandoff = { promoted },
            onEmitIdle = { throw AssertionError("Must not emit idle when handoff is ready") },
        )
        assertTrue(exit is StreamingExitAction.HandOffToStreaming)
        assertSame(promoted, (exit as StreamingExitAction.HandOffToStreaming).handle)
        assertFalse(pauseSignal.isCrossfadeRequested)
    }

    @Test
    fun prebufferNpuHandoffCountsOverlappingHolds() {
        val handoff = PrebufferNpuHandoff(maxWaitMs = 2_000L)
        handoff.markAcquired()
        handoff.markAcquired()
        assertTrue(handoff.isHolding)

        val done = CountDownLatch(1)
        val releasedOk = AtomicBoolean(false)
        Thread {
            releasedOk.set(handoff.awaitRelease { false })
            done.countDown()
        }.start()

        handoff.markReleased()
        assertTrue("Still holding one remaining permit", handoff.isHolding)
        assertEquals(1L, done.count)

        handoff.markReleased()
        assertFalse(handoff.isHolding)
        assertTrue(done.await(1, TimeUnit.SECONDS))
        assertTrue(releasedOk.get())
    }
}
