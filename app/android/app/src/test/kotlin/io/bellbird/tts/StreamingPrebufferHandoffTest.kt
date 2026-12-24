package io.bellbird.tts

import io.bellbird.tts.engine.PlaybackAdmission
import io.bellbird.tts.music.ActiveStreamSlot
import io.bellbird.tts.music.BufferedMusicSegment
import io.bellbird.tts.music.InFlightStreamTracker
import io.bellbird.tts.music.MusicGenerationGuard
import io.bellbird.tts.music.MusicPrebufferThermalGate
import io.bellbird.tts.music.MusicResumeAction
import io.bellbird.tts.music.MusicServiceSnapshotPolicy
import io.bellbird.tts.music.MusicThermalPolicy
import io.bellbird.tts.music.NativeCancelTokenSlot
import io.bellbird.tts.music.PauseCrossfadeSignal
import io.bellbird.tts.music.PostCooldownAction
import io.bellbird.tts.music.PrebufferNpuHandoff
import io.bellbird.tts.music.PrebufferTaskState
import io.bellbird.tts.music.ReloadDrainGate
import io.bellbird.tts.music.ScopedPrebufferHandoffHold
import io.bellbird.tts.music.StereoCrossfadeMixer
import io.bellbird.tts.music.StreamProducerHandle
import io.bellbird.tts.music.StreamingExitAction
import io.bellbird.tts.music.StreamingMusicSegment
import io.bellbird.tts.music.StreamingStartGate
import io.bellbird.tts.music.TrackedStreamRunnable
import io.bellbird.tts.music.applyCrossfadePauseSignal
import io.bellbird.tts.music.beginInitialTrackLocked
import io.bellbird.tts.music.cleanupDrainedStreamRunnables
import io.bellbird.tts.music.cleanupMusicStreamSlots
import io.bellbird.tts.music.detachFailedUnpromotedPrebufferLocked
import io.bellbird.tts.music.handleResumeNoneLocked
import io.bellbird.tts.music.isAutomaticHandoffAlreadyActive
import io.bellbird.tts.music.isAutomaticHandoffBlockedByPause
import io.bellbird.tts.music.isAutomaticHandoffBlockedByStop
import io.bellbird.tts.music.promoteActivePrebufferAtomicLocked
import io.bellbird.tts.music.resolveEffectiveBufferingPaused
import io.bellbird.tts.music.resolveMusicResumeAction
import io.bellbird.tts.music.resolvePostCooldownAction
import io.bellbird.tts.music.resolveStreamingLoopExit
import io.bellbird.tts.music.reuseTrackHandoffLocked
import io.bellbird.tts.music.runStreamingSegmentLoop
import io.bellbird.tts.music.shouldClearBufferingPausedOnPrebufferClear
import io.bellbird.tts.music.shouldEnterBufferingPaused
import io.bellbird.tts.music.withLivenessTransition
import java.io.ByteArrayOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertSame
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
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

    private fun newForegroundHandle(
        segmentId: String,
        playGen: Long,
        producerGen: Long,
        tokenPtr: Long = 900L,
    ): StreamProducerHandle {
        val seg = StreamingMusicSegment(segmentId, "lofi_piano", 1L, 28_160L, false)
        val tokenSlot = NativeCancelTokenSlot(cancelFn = {}, freeFn = {})
        tokenSlot.publish(tokenPtr)
        return StreamProducerHandle(
            segment = seg,
            tokenSlot = tokenSlot,
            streamSlot = ActiveStreamSlot(freeFn = {}),
            initialPlayGen = playGen,
            initialProducerGen = producerGen,
            isBackgroundInitial = false,
        )
    }

    @Test
    fun promotionSwitchesStalenessFromPrebufferGenToForegroundPlayAndProducerGen() {
        val guard = MusicGenerationGuard()
        val prodGen = AtomicLong(0L)
        val seq = AtomicLong(0L)
        val cancelledTokens = mutableListOf<Long>()

        val playGen1 = guard.nextPlayback()
        prodGen.incrementAndGet()
        val (_, pbGen2) = withLivenessTransition(seq) { guard.nextPrebuffer() }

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
        val committed = promoteActivePrebufferAtomicLocked(
            destroyed = false,
            thermalAllowed = true,
            prebuf = seg2,
            activeForeground = null,
            genGuard = guard,
            producerGen = prodGen,
            livenessTransitionSeq = seq,
            advancePlaybackGen = false,
        )
        assertNotNull(committed)
        assertTrue(seg2.promotedToForeground)
        assertTrue(seg2.isForeground)
        assertFalse(seg2.readyForStreamingHandoff)
        assertFalse(seg2.isStale({ false }, guard, prodGen::get, seq))

        // Starting Seg 3 increments prebufferGen -> MUST NOT stale out or cancel promoted Seg 2!
        val (_, pbGen3) = withLivenessTransition(seq) { guard.nextPrebuffer() }
        val seg3 = newPrebufferHandle(
            segmentId = "seg_3",
            playGen = playGen1,
            prebufGen = pbGen3,
            cancelledTokens = cancelledTokens,
            tokenPtr = 303L,
        )
        assertFalse(
            "Seg 3 prebufferGen bump must NOT stale promoted Seg 2",
            seg2.isStale({ false }, guard, prodGen::get, seq),
        )
        assertFalse(seg3.isStale({ false }, guard, prodGen::get, seq))
        assertTrue(cancelledTokens.isEmpty())

        // stop() / startSegment() invalidates BOTH promoted Seg 2 and unpromoted Seg 3!
        withLivenessTransition(seq) {
            guard.invalidateAll()
            prodGen.incrementAndGet()
            seg2.cancel()
            seg3.cancel()
        }
        assertTrue(seg2.isStale({ false }, guard, prodGen::get, seq))
        assertTrue(seg3.isStale({ false }, guard, prodGen::get, seq))
        assertEquals(listOf(202L, 303L), cancelledTokens)
        assertTrue(seg2.segment.isCancelled())
        assertTrue(seg3.segment.isCancelled())
    }

    @Test
    fun p1_1_atomicPromotionSucceedsWhenPlayLoopAbsentOrExitingAndOnResume() {
        // Test both loopAbsent (idle+ready while B still decoding) and playLoopExiting branches:
        // Previously calling genGuard.nextPlayback() BEFORE validation always rejected promotion!
        val guard = MusicGenerationGuard()
        val prodGen = AtomicLong(0L)
        val seq = AtomicLong(0L)
        val playGenA = guard.nextPlayback()
        prodGen.incrementAndGet()
        val (_, pbGenB) = withLivenessTransition(seq) { guard.nextPrebuffer() }
        val segB = newPrebufferHandle("seg_B", playGenA, pbGenB)
        segB.npuReleased = true
        segB.startGateOpened = true
        assertTrue(segB.tryMarkReadyForStreamingHandoffLocked(false, guard, prodGen.get(), true))
        segB.segment.append(constantStereoPcm(480, 100, -100))

        // Atomic promotion advances playGen AND producerGen together after validating old gen.
        val committed = promoteActivePrebufferAtomicLocked(
            destroyed = false,
            thermalAllowed = true,
            prebuf = segB,
            activeForeground = null,
            genGuard = guard,
            producerGen = prodGen,
            livenessTransitionSeq = seq,
            advancePlaybackGen = true,
        )
        assertNotNull(committed)
        assertTrue(committed!!.playGen > playGenA)
        assertTrue(guard.isPlaybackCurrent(committed.playGen))
        assertFalse(guard.isPlaybackCurrent(playGenA))
        assertEquals(committed.producerGen, prodGen.get())
        assertEquals(0L, seq.get() and 1L) // even (committed)
        assertFalse("Promoted B must remain live on new playGen while still decoding",
            segB.isStale({ false }, guard, prodGen::get, seq))
        assertFalse(segB.segment.isEof())

        // Resume from bufferingPaused with ready streaming prebuffer resolves to LAUNCH_BUFFERED
        // and promotes cleanly with advancePlaybackGen = true.
        val (_, pbGenC) = withLivenessTransition(seq) { guard.nextPrebuffer() }
        val segC = newPrebufferHandle("seg_C", committed.playGen, pbGenC)
        segC.npuReleased = true
        segC.startGateOpened = true
        assertTrue(segC.tryMarkReadyForStreamingHandoffLocked(false, guard, prodGen.get(), true))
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
        val resumeCommit = promoteActivePrebufferAtomicLocked(
            destroyed = false,
            thermalAllowed = true,
            prebuf = segC,
            activeForeground = segB,
            genGuard = guard,
            producerGen = prodGen,
            livenessTransitionSeq = seq,
            advancePlaybackGen = true,
        )
        assertNotNull(resumeCommit)
        assertTrue(resumeCommit!!.playGen > committed.playGen)
        assertTrue(segB.isRetired)
        assertFalse(segC.isStale({ false }, guard, prodGen::get, seq))
    }

    @Test
    fun p1_2_seqlockPreventsTornLivenessSnapshotDuringPromotionAndNextPrebuffer() {
        // Forces the exact interleaving Astra caught:
        // 1. B's producer reads s1 (even) and liveness = Background(playGen=1, pbGen=2).
        // 2. Descheduled while promotion advances playGen=2, prodGen=2, flips B -> Foreground(2,2),
        //    AND Seg 3 starts (advancing prebufferGen=4).
        // 3. B's producer resumes: sees s2 != s1, retries on consistent Foreground(2,2) -> NOT stale!
        // 4. B drains remaining chunks through EOF cleanly.
        val guard = MusicGenerationGuard()
        val prodGen = AtomicLong(0L)
        val seq = AtomicLong(0L)
        val playGen1 = guard.nextPlayback()
        prodGen.incrementAndGet()
        val (_, pbGen2) = withLivenessTransition(seq) { guard.nextPrebuffer() }
        val segB = newPrebufferHandle("seg_B", playGen1, pbGen2)
        segB.npuReleased = true
        segB.startGateOpened = true
        assertTrue(segB.tryMarkReadyForStreamingHandoffLocked(false, guard, prodGen.get(), true))

        val interleavingFired = AtomicBoolean(false)
        val stale = segB.isStale(
            destroyed = { false },
            genGuard = guard,
            currentProducerGen = prodGen::get,
            transitionSeq = seq,
            afterReadLivenessForTest = {
                if (interleavingFired.compareAndSet(false, true)) {
                    val committed = promoteActivePrebufferAtomicLocked(
                        destroyed = false,
                        thermalAllowed = true,
                        prebuf = segB,
                        activeForeground = null,
                        genGuard = guard,
                        producerGen = prodGen,
                        livenessTransitionSeq = seq,
                        advancePlaybackGen = true,
                    )
                    assertNotNull(committed)
                    // Launch Seg 3 right after promotion before B finishes checking genGuard.
                    withLivenessTransition(seq) { guard.nextPrebuffer() }
                }
            },
        )
        assertTrue(interleavingFired.get())
        assertFalse("Seqlock MUST retry and observe promoted Foreground(2,2) as live", stale)

        // Drain B through EOF after promotion + Seg 3 start.
        val tail = constantStereoPcm(480, 555, -555)
        assertFalse(segB.isStale({ false }, guard, prodGen::get, seq))
        segB.segment.append(tail)
        segB.segment.markEof()
        assertTrue(segB.segment.isEof())
        assertEquals(tail.size, segB.segment.availableBytes())
    }

    @Test
    fun p1_3_readerFirstMarkErrorPreservesForegroundOwnershipForBothOriginalAndPromoted() {
        val lock = Any()
        val guard = MusicGenerationGuard()
        val prodGen = AtomicLong(0L)
        val seq = AtomicLong(0L)
        val pauseSignal = PauseCrossfadeSignal()

        // Case 1: Original foreground stream hits reader-first error.
        val playGen1 = guard.nextPlayback()
        val origHandle = newForegroundHandle("seg_1", playGen1, prodGen.incrementAndGet())
        var activeFg: StreamProducerHandle? = origHandle
        var playLoopExiting = false

        val origExit = resolveStreamingLoopExit(
            lock = lock,
            destroyed = { false },
            genGuard = guard,
            expectedPlayGen = playGen1,
            expectedSeg = origHandle.segment,
            currentSeg = { activeFg?.segment },
            streamErrorCode = "MUSIC_READ_FAILED:-3",
            pauseSignal = pauseSignal,
            takeBufferedNext = { null },
            takeStreamingHandoff = { null },
            onMarkExiting = {
                // Real production callback: MUST NOT clear activeForegroundHandle before error commits!
                playLoopExiting = true
            },
            onEmitIdle = {
                if (activeFg === origHandle) activeFg = null
            },
        )
        assertTrue("Original foreground error must NOT become ExitSilent", origExit is StreamingExitAction.AbortError)
        assertEquals("MUSIC_READ_FAILED:-3", (origExit as StreamingExitAction.AbortError).errorCode)
        assertTrue(playLoopExiting)
        assertSame("activeForegroundHandle must stay intact until abortPlaybackFailure commits", origHandle, activeFg)

        // Case 2: Promoted foreground stream hits reader-first error.
        val (_, pbGen2) = withLivenessTransition(seq) { guard.nextPrebuffer() }
        val promoted = newPrebufferHandle("seg_2", playGen1, pbGen2)
        promoted.npuReleased = true
        promoted.startGateOpened = true
        assertTrue(promoted.tryMarkReadyForStreamingHandoffLocked(false, guard, prodGen.get(), true))
        val commit = promoteActivePrebufferAtomicLocked(
            destroyed = false,
            thermalAllowed = true,
            prebuf = promoted,
            activeForeground = activeFg,
            genGuard = guard,
            producerGen = prodGen,
            livenessTransitionSeq = seq,
            advancePlaybackGen = false,
        )!!
        activeFg = commit.handle
        playLoopExiting = false

        val promotedExit = resolveStreamingLoopExit(
            lock = lock,
            destroyed = { false },
            genGuard = guard,
            expectedPlayGen = commit.playGen,
            expectedSeg = promoted.segment,
            currentSeg = { activeFg?.segment },
            streamErrorCode = "MUSIC_READ_FAILED:-7",
            pauseSignal = pauseSignal,
            takeBufferedNext = { null },
            takeStreamingHandoff = { null },
            onMarkExiting = { playLoopExiting = true },
            onEmitIdle = {
                if (activeFg === promoted) activeFg = null
            },
        )
        assertTrue("Promoted foreground error must NOT become ExitSilent", promotedExit is StreamingExitAction.AbortError)
        assertEquals("MUSIC_READ_FAILED:-7", (promotedExit as StreamingExitAction.AbortError).errorCode)
        assertTrue(playLoopExiting)
        assertSame(promoted, activeFg)
    }

    @Test
    fun p1_4_automaticHandoffIsBlockedByAnyPauseFlagWhileManualSkipProceeds() {
        assertTrue(isAutomaticHandoffBlockedByPause(automatic = true, bufferingPaused = true, pauseSignalPaused = false, state = "idle"))
        assertTrue(isAutomaticHandoffBlockedByPause(automatic = true, bufferingPaused = false, pauseSignalPaused = true, state = "playing"))
        assertTrue(isAutomaticHandoffBlockedByPause(automatic = true, bufferingPaused = false, pauseSignalPaused = false, state = "paused"))
        assertFalse(isAutomaticHandoffBlockedByPause(automatic = true, bufferingPaused = false, pauseSignalPaused = false, state = "idle"))
        assertFalse(isAutomaticHandoffBlockedByPause(automatic = true, bufferingPaused = false, pauseSignalPaused = false, state = "playing"))
        assertFalse(isAutomaticHandoffBlockedByPause(automatic = false, bufferingPaused = true, pauseSignalPaused = true, state = "paused"))
    }

    @Test
    fun p2_1_failedUnpromotedPrebufferDetachesAtomicallySoACannotPromoteIt() {
        val guard = MusicGenerationGuard()
        val prodGen = AtomicLong(0L)
        val seq = AtomicLong(0L)
        val playGen1 = guard.nextPlayback()
        prodGen.incrementAndGet()
        val (_, pbGen2) = withLivenessTransition(seq) { guard.nextPrebuffer() }
        val segB = newPrebufferHandle("seg_B", playGen1, pbGen2)
        segB.npuReleased = true
        segB.startGateOpened = true
        assertTrue(segB.tryMarkReadyForStreamingHandoffLocked(false, guard, prodGen.get(), true))
        assertTrue(segB.readyForStreamingHandoff)

        var activePrebuf: StreamProducerHandle? = segB
        var cleared = false
        val wasActive = detachFailedUnpromotedPrebufferLocked(
            handle = segB,
            activePrebufferHandle = { activePrebuf },
            clearPrebuffer = {
                activePrebuf = null
                cleared = true
            },
        )
        assertTrue(wasActive)
        assertTrue(cleared)
        assertNull(activePrebuf)
        assertTrue(segB.isCancelled)
        assertFalse(segB.readyForStreamingHandoff)
        assertTrue(segB.segment.isCancelled())

        // Segment A hitting EOF immediately after cannot promote failed segB.
        assertNull(
            promoteActivePrebufferAtomicLocked(
                destroyed = false,
                thermalAllowed = true,
                prebuf = activePrebuf,
                activeForeground = null,
                genGuard = guard,
                producerGen = prodGen,
                livenessTransitionSeq = seq,
                advancePlaybackGen = false,
            ),
        )
    }

    @Test
    fun p2_2_cancelledUnenteredPrebufferNeverDecrementsReplacementHandoffHold() {
        val handoff = PrebufferNpuHandoff(maxWaitMs = 2_000L)
        val replacementHold = ScopedPrebufferHandoffHold(handoff, enabled = true)
        val cancelledUnenteredHold = ScopedPrebufferHandoffHold(handoff, enabled = true)

        // Replacement prebuffer acquires the permit/hold first.
        replacementHold.acquire()
        assertTrue(handoff.isHolding)

        // Cancelled prebuffer never entered withReleasablePermit, so its finally calls releaseIfAcquired().
        cancelledUnenteredHold.releaseIfAcquired()
        assertTrue("Replacement hold MUST NOT be decremented by unentered prebuffer", handoff.isHolding)

        // Calling release twice on replacement is idempotent.
        replacementHold.releaseIfAcquired()
        assertFalse(handoff.isHolding)
        replacementHold.releaseIfAcquired()
        assertFalse(handoff.isHolding)
    }

    @Test
    fun p2_3_cleanupMusicStreamSlotsAlwaysFreesTokenEvenWhenStreamFreeThrows() {
        val events = mutableListOf<String>()
        val tokenSlot = NativeCancelTokenSlot(
            cancelFn = { events.add("cancel:$it") },
            freeFn = { events.add("freeToken:$it") },
        )
        val streamSlot = ActiveStreamSlot(
            freeFn = { p ->
                events.add("freeStream:$p")
                throw IllegalStateException("stream free boom")
            },
        )
        tokenSlot.publish(11L)
        streamSlot.publish(22L)

        val thrown = runCatching {
            cleanupMusicStreamSlots(
                cancelPoller = {
                    events.add("cancelPoller")
                    throw RuntimeException("poller cancel boom")
                },
                streamSlot = streamSlot,
                tokenSlot = tokenSlot,
                tokenLock = Any(),
            )
        }.exceptionOrNull()
        assertNotNull(thrown)
        assertEquals(listOf("cancelPoller", "freeStream:22", "freeToken:11"), events)

        // Second cleanup is a no-op (exactly 1 stream free and 1 token free).
        cleanupMusicStreamSlots(
            cancelPoller = {},
            streamSlot = streamSlot,
            tokenSlot = tokenSlot,
            tokenLock = Any(),
        )
        assertEquals(listOf("cancelPoller", "freeStream:22", "freeToken:11"), events)
    }

    @Test
    fun thermalCriticalCancelsUnpromotedRejectsPromotionAndSparesPromotedForeground() {
        val guard = MusicGenerationGuard()
        val prodGen = AtomicLong(0L)
        val seq = AtomicLong(0L)
        val cancelledTokens = mutableListOf<Long>()

        val playGen = guard.nextPlayback()
        prodGen.incrementAndGet()

        val (_, pb1) = withLivenessTransition(seq) { guard.nextPrebuffer() }
        val blockedHandle = newPrebufferHandle("seg_blocked", playGen, pb1, cancelledTokens = cancelledTokens, tokenPtr = 11L)
        blockedHandle.npuReleased = true
        blockedHandle.startGateOpened = true
        assertFalse(blockedHandle.tryMarkReadyForStreamingHandoffLocked(false, guard, prodGen.get(), thermalAllowed = false))
        assertFalse(blockedHandle.readyForStreamingHandoff)

        assertTrue(blockedHandle.tryMarkReadyForStreamingHandoffLocked(false, guard, prodGen.get(), thermalAllowed = true))
        assertNull(
            promoteActivePrebufferAtomicLocked(
                destroyed = false,
                thermalAllowed = false,
                prebuf = blockedHandle,
                activeForeground = null,
                genGuard = guard,
                producerGen = prodGen,
                livenessTransitionSeq = seq,
                advancePlaybackGen = false,
            ),
        )
        assertFalse(blockedHandle.promotedToForeground)

        assertNotNull(
            promoteActivePrebufferAtomicLocked(
                destroyed = false,
                thermalAllowed = true,
                prebuf = blockedHandle,
                activeForeground = null,
                genGuard = guard,
                producerGen = prodGen,
                livenessTransitionSeq = seq,
                advancePlaybackGen = false,
            ),
        )

        val (_, pb2) = withLivenessTransition(seq) { guard.nextPrebuffer() }
        val unpromoted = newPrebufferHandle("seg_bg", playGen, pb2, cancelledTokens = cancelledTokens, tokenPtr = 22L)
        if (!unpromoted.promotedToForeground) {
            withLivenessTransition(seq) {
                guard.nextPrebuffer()
                unpromoted.cancel()
            }
        }
        assertTrue(unpromoted.isCancelled)
        assertTrue(unpromoted.segment.isCancelled())
        assertFalse("Promoted foreground handle must survive thermal critical", blockedHandle.isCancelled)
        assertFalse(blockedHandle.segment.isCancelled())
        assertFalse(blockedHandle.isStale({ false }, guard, prodGen::get, seq))
        assertEquals(listOf(22L), cancelledTokens)
    }

    @Test
    fun requiresBothNpuReleasedAndStartGateOpenedAndFastEofDrainsBufferedSegment() {
        val guard = MusicGenerationGuard()
        val prodGen = AtomicLong(0L)
        val seq = AtomicLong(0L)
        val playGen = guard.nextPlayback()
        prodGen.incrementAndGet()
        val (_, pbGen) = withLivenessTransition(seq) { guard.nextPrebuffer() }

        val handle = newPrebufferHandle("seg_2", playGen, pbGen, estimatedMs = 28_160L)
        val chunk1 = constantStereoPcm(480, 111, -111)
        val chunk2 = constantStereoPcm(480, 222, -222)
        handle.segment.append(chunk1)

        handle.startGateOpened = true
        handle.npuReleased = false
        assertFalse(handle.tryMarkReadyForStreamingHandoffLocked(false, guard, prodGen.get(), thermalAllowed = true))

        handle.startGateOpened = false
        handle.npuReleased = true
        assertFalse(handle.tryMarkReadyForStreamingHandoffLocked(false, guard, prodGen.get(), thermalAllowed = true))

        handle.startGateOpened = true
        assertTrue(handle.tryMarkReadyForStreamingHandoffLocked(false, guard, prodGen.get(), thermalAllowed = true))
        assertTrue(handle.readyForStreamingHandoff)
        assertFalse(handle.tryMarkReadyForStreamingHandoffLocked(false, guard, prodGen.get(), thermalAllowed = true))

        handle.segment.append(chunk2)
        val drained = handle.segment.drainAllBytes()
        assertArrayEquals(chunk1 + chunk2, drained)
        assertEquals(0, handle.segment.availableBytes())
        val buffered = BufferedMusicSegment("seg_2", "lofi_piano", 42L, drained)
        assertEquals(20L, buffered.durationMs)

        val rollingGate = StreamingStartGate(estimatedDurationMs = 28_160L, hasRollingReference = true)
        assertFalse(rollingGate.onReadResult(0L, 1_500L, 4_160L, eof = false, npuReleased = true))
        assertFalse(rollingGate.onReadResult(1_500L, 3_000L, 8_000L, eof = false, npuReleased = true))
        assertTrue(rollingGate.onReadResult(3_000L, 4_000L, 28_160L, eof = true, npuReleased = true))
    }

    @Test
    fun bufferingPausedResumeAndPromotedTrackHandoffPreservePausedState() {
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
        val seq = AtomicLong(0L)
        val playGen = guard.nextPlayback()
        prodGen.incrementAndGet()
        val (_, pbGen) = withLivenessTransition(seq) { guard.nextPrebuffer() }
        val promoted = newPrebufferHandle("seg_2", playGen, pbGen)
        promoted.npuReleased = true
        promoted.startGateOpened = true
        assertTrue(promoted.tryMarkReadyForStreamingHandoffLocked(false, guard, prodGen.get(), true))
        assertNotNull(
            promoteActivePrebufferAtomicLocked(
                destroyed = false,
                thermalAllowed = true,
                prebuf = promoted,
                activeForeground = null,
                genGuard = guard,
                producerGen = prodGen,
                livenessTransitionSeq = seq,
                advancePlaybackGen = false,
            ),
        )

        val seg1 = StreamingMusicSegment("seg_1", "lofi_piano", 1L, estimatedDurationMs = 1_000L)
        val pcm1 = constantStereoPcm(500, 1234, -1234)
        seg1.append(pcm1)
        seg1.markEof()
        val written = ByteArrayOutputStream()
        val transitionOut = ByteArrayOutputStream()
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
            writeTransitionChunk = { data, off, len ->
                transitionOut.write(data, off, len)
                len
            },
            onRawRollingChunk = { data, off, len ->
                written.write(data, off, len)
            },
            onProgress = { _, _ -> },
        )
        assertEquals("Seg 1 raw tail must be completely preserved before streaming handoff", pcm1.size, written.size())
        assertEquals(800 + StereoCrossfadeMixer.ALBUM_GAP_BYTES, transitionOut.size())
        assertTrue(outcome.handoffApplyHeadFadeIn)
        assertSame(promoted, outcome.handoffStreaming)
        assertNull(outcome.nextSegment)
        assertNull(outcome.streamErrorCode)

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
    fun prebufferNpuHandoffCountsOverlappingHoldsAndPermitCleanupStillRuns() {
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

        val gate = PlaybackAdmission(100)
        val enterCount = AtomicInteger(0)
        gate.withReleasablePermit(enabled = true, cancelled = { false }) {
            enterCount.incrementAndGet()
        }
        assertEquals(1, enterCount.get())
    }

    @Test
    fun r2_p1_1_thermalGateAwaitCooldownWithSeqlockWriterCompletesWithoutDeadlock() {
        val guard = MusicGenerationGuard()
        val prodGen = AtomicLong(0L)
        val seq = AtomicLong(0L)
        val playGen = guard.nextPlayback()
        prodGen.incrementAndGet()
        val (_, pbGen) = withLivenessTransition(seq) { guard.nextPrebuffer() }
        val handle = newPrebufferHandle("seg_bg", playGen, pbGen)
        val thermalGate = MusicPrebufferThermalGate(initialStatus = MusicThermalPolicy.STATUS_SEVERE)

        val writerStarted = CountDownLatch(1)
        val transitionDone = CountDownLatch(1)
        val writerDone = CountDownLatch(1)
        val readerResult = AtomicBoolean(false)
        val readerDone = CountDownLatch(1)
        val callCount = AtomicInteger(0)
        val interleavingFired = AtomicBoolean(false)

        val writer = Thread({
            assertTrue(writerStarted.await(2, TimeUnit.SECONDS))
            withLivenessTransition(seq) {
                guard.invalidateAll()
                prodGen.incrementAndGet()
                handle.markCancelled()
            }
            // Signal right after withLivenessTransition restores seq to EVEN, before acquiring monitor in wakeAll().
            transitionDone.countDown()
            thermalGate.wakeAll()
            handle.cancel()
            writerDone.countDown()
        }, "seqlock-writer-thermal")

        val reader = Thread({
            val ok = thermalGate.awaitCooldown {
                val n = callCount.incrementAndGet()
                handle.isStale(
                    destroyed = { false },
                    genGuard = guard,
                    currentProducerGen = prodGen::get,
                    transitionSeq = seq,
                    afterReadLivenessForTest = {
                        // Trigger on call #2 so the reader is guaranteed INSIDE synchronized(thermalGate.monitor).
                        if (n == 2 && interleavingFired.compareAndSet(false, true)) {
                            writerStarted.countDown()
                            assertTrue(transitionDone.await(2, TimeUnit.SECONDS))
                        }
                    },
                )
            }
            readerResult.set(ok)
            readerDone.countDown()
        }, "seqlock-reader-thermal")

        writer.start()
        reader.start()
        assertTrue("Deadlock or timeout in thermalGate awaitCooldown + seqlock writer", readerDone.await(2, TimeUnit.SECONDS))
        assertTrue(writerDone.await(2, TimeUnit.SECONDS))
        assertTrue(interleavingFired.get())
        assertFalse("awaitCooldown must return false once invalidated/cancelled", readerResult.get())
        assertTrue(handle.isStale({ false }, guard, prodGen::get, seq))
        assertEquals(0L, seq.get() and 1L)
    }

    @Test
    fun r2_p1_1_prebufferNpuHandoffAwaitReleaseWithSeqlockWriterCompletesWithoutDeadlock() {
        val guard = MusicGenerationGuard()
        val prodGen = AtomicLong(0L)
        val seq = AtomicLong(0L)
        val playGen = guard.nextPlayback()
        val fgProdGen = prodGen.incrementAndGet()
        val handle = newForegroundHandle("seg_fg", playGen, fgProdGen)
        val handoff = PrebufferNpuHandoff(maxWaitMs = 5_000L)
        handoff.markAcquired()

        val writerStarted = CountDownLatch(1)
        val transitionDone = CountDownLatch(1)
        val writerDone = CountDownLatch(1)
        val readerResult = AtomicBoolean(true)
        val readerDone = CountDownLatch(1)
        val interleavingFired = AtomicBoolean(false)

        val writer = Thread({
            assertTrue(writerStarted.await(2, TimeUnit.SECONDS))
            withLivenessTransition(seq) {
                guard.invalidateAll()
                prodGen.incrementAndGet()
                handle.markCancelled()
            }
            // Signal right after withLivenessTransition restores seq to EVEN, before acquiring handoff lock in wakeAll().
            transitionDone.countDown()
            handoff.wakeAll()
            handle.cancel()
            writerDone.countDown()
        }, "seqlock-writer-handoff")

        val reader = Thread({
            val released = handoff.awaitRelease {
                handle.isStale(
                    destroyed = { false },
                    genGuard = guard,
                    currentProducerGen = prodGen::get,
                    transitionSeq = seq,
                    afterReadLivenessForTest = {
                        if (interleavingFired.compareAndSet(false, true)) {
                            writerStarted.countDown()
                            assertTrue(transitionDone.await(2, TimeUnit.SECONDS))
                        }
                    },
                )
            }
            readerResult.set(released)
            readerDone.countDown()
        }, "seqlock-reader-handoff")

        writer.start()
        reader.start()
        assertTrue("Deadlock or timeout in prebufferNpuHandoff awaitRelease + seqlock writer", readerDone.await(2, TimeUnit.SECONDS))
        assertTrue(writerDone.await(2, TimeUnit.SECONDS))
        assertTrue(interleavingFired.get())
        assertFalse("awaitRelease must exit as stale without waiting for release", readerResult.get())
        assertTrue(handle.isStale({ false }, guard, prodGen::get, seq))
        assertEquals(0L, seq.get() and 1L)
    }

    @Test
    fun r2_p1_2_automaticHandoffBlockedByExplicitStopWhileManualSkipUnaffected() {
        assertTrue(isAutomaticHandoffBlockedByStop(automatic = true, explicitlyStopped = true))
        assertFalse(isAutomaticHandoffBlockedByStop(automatic = true, explicitlyStopped = false))
        assertFalse(isAutomaticHandoffBlockedByStop(automatic = false, explicitlyStopped = true))
        assertFalse(isAutomaticHandoffBlockedByStop(automatic = false, explicitlyStopped = false))
    }

    @Test
    fun r2_p2_1_resumeCandidateCancelledAtomicallyYieldsNoPromotionOrLaunch() {
        val guard = MusicGenerationGuard()
        val prodGen = AtomicLong(0L)
        val seq = AtomicLong(0L)
        val playGen = guard.nextPlayback()
        prodGen.incrementAndGet()
        val (_, pbGen) = withLivenessTransition(seq) { guard.nextPrebuffer() }
        val segB = newPrebufferHandle("seg_B", playGen, pbGen)
        segB.npuReleased = true
        segB.startGateOpened = true
        assertTrue(segB.tryMarkReadyForStreamingHandoffLocked(false, guard, prodGen.get(), true))

        // Candidate is cancelled right before remote Play runs prepareCrossfadeOrPromotionLocked.
        var activePrebuf: StreamProducerHandle? = segB
        assertTrue(detachFailedUnpromotedPrebufferLocked(segB, { activePrebuf }) { activePrebuf = null })
        assertNull(
            promoteActivePrebufferAtomicLocked(
                destroyed = false,
                thermalAllowed = true,
                prebuf = activePrebuf,
                activeForeground = null,
                genGuard = guard,
                producerGen = prodGen,
                livenessTransitionSeq = seq,
                advancePlaybackGen = true,
            ),
        )
        assertEquals(
            MusicResumeAction.NONE,
            resolveMusicResumeAction(
                bufferingPaused = true,
                hasBufferedNext = activePrebuf != null,
                prebufferInFlight = false,
                state = "idle",
                launchingBufferedNext = false,
                pauseSignalPaused = false,
            ),
        )
    }

    @Test
    fun r3_p1_remotePlayDuringUnpausedInFlightPrebufferWaitsWithoutReturningNone() {
        assertEquals(
            MusicResumeAction.WAIT_FOR_PREBUFFER,
            resolveMusicResumeAction(
                bufferingPaused = false,
                hasBufferedNext = false,
                prebufferInFlight = true,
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
            MusicResumeAction.CLEAR_LAUNCHING_PAUSE,
            resolveMusicResumeAction(
                bufferingPaused = false,
                hasBufferedNext = false,
                prebufferInFlight = true,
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
                pauseSignalPaused = false,
            ),
        )
    }

    @Test
    fun r3_p2_generationGuardUpdatesAreLockFreeAndMonotonic() {
        val guard = MusicGenerationGuard()
        val p0 = guard.currentPlayback()
        val b0 = guard.currentPrebuffer()
        assertEquals(0L, p0)
        assertEquals(0L, b0)

        val p1 = guard.nextPlayback()
        assertEquals(1L, p1)
        assertEquals(1L, guard.currentPrebuffer())
        assertTrue(guard.isPlaybackCurrent(p1))
        assertFalse(guard.isPlaybackCurrent(p0))

        val (pbPlay, pbGen) = guard.nextPrebuffer()
        assertEquals(p1, pbPlay)
        assertEquals(2L, pbGen)
        assertTrue(guard.isPrebufferCurrent(pbPlay, pbGen))

        val inv = guard.invalidateAll()
        assertEquals(2L, inv)
        assertEquals(3L, guard.currentPrebuffer())
        assertFalse(guard.isPrebufferCurrent(pbPlay, pbGen))
        assertFalse(guard.isPlaybackCurrent(p1))
        assertTrue(guard.isPlaybackCurrent(inv))
    }

    @Test
    fun loopAbsentCrossfadeResetsPausedAndCrossfadeFlagsForBothBufferedAndStreaming() {
        // Bug 1 (streaming ready + paused + loopAbsent): Skip/Resume into ready streaming
        // prebuffer must clear paused so beginInitialTrackLocked starts PLAYING, not paused.
        val pauseSignalStreaming = PauseCrossfadeSignal()
        pauseSignalStreaming.pause()
        var existingTrackPlayed = false
        applyCrossfadePauseSignal(pauseSignalStreaming, loopAbsent = true) {
            existingTrackPlayed = true
        }
        assertFalse(pauseSignalStreaming.paused)
        assertFalse(pauseSignalStreaming.isCrossfadeRequested)
        assertFalse(existingTrackPlayed)

        // prepareCrossfadeOrPromotionLocked clears state=="paused" -> "idle" on loopAbsent launch
        // while still honoring any fresh pause that races in before beginInitialTrackLocked runs.
        val launchState = "idle"
        var startedTrack = false
        var publishedState = ""
        val decision = beginInitialTrackLocked(
            isPlaybackCurrent = true,
            isSameTrack = true,
            isDestroyed = false,
            isPaused = pauseSignalStreaming.paused,
            currentState = launchState,
            onPublish = { publishedState = it },
            onPlay = { startedTrack = true },
        )
        assertTrue(decision.shouldPlay)
        assertTrue(startedTrack)
        assertEquals("playing", publishedState)

        // Bug 2 (buffered segment + paused + loopAbsent + dirty crossfadeRequested):
        // new playLoop must start with both paused=false and crossfadeRequested=false.
        val pauseSignalBuffered = PauseCrossfadeSignal()
        pauseSignalBuffered.requestCrossfadeAndWake()
        pauseSignalBuffered.pause()
        applyCrossfadePauseSignal(pauseSignalBuffered, loopAbsent = true) {
            existingTrackPlayed = true
        }
        assertFalse(pauseSignalBuffered.paused)
        assertFalse(pauseSignalBuffered.isCrossfadeRequested)
        assertFalse(pauseSignalBuffered.consumeCrossfade())
        assertFalse(existingTrackPlayed)

        // Active loop (loopAbsent == false) still requests crossfade, clears paused, and plays track.
        pauseSignalBuffered.pause()
        applyCrossfadePauseSignal(pauseSignalBuffered, loopAbsent = false) {
            existingTrackPlayed = true
        }
        assertFalse(pauseSignalBuffered.paused)
        assertTrue(pauseSignalBuffered.isCrossfadeRequested)
        assertTrue(existingTrackPlayed)
    }

    @Test
    fun isAutomaticHandoffAlreadyActiveHandlesReversedReplyBeforeEvent() {
        // Automatic handoff sees native already launching or playing B (even before
        // playing snapshot reaches Flutter) -> must report ALREADY_PLAYING.
        assertTrue(
            isAutomaticHandoffAlreadyActive(
                automatic = true,
                launchingBufferedNext = true,
                state = "idle",
                activePlayLoop = false,
                playLoopExiting = false,
            ),
        )
        assertTrue(
            isAutomaticHandoffAlreadyActive(
                automatic = true,
                launchingBufferedNext = false,
                state = "playing",
                activePlayLoop = false,
                playLoopExiting = false,
            ),
        )
        assertTrue(
            isAutomaticHandoffAlreadyActive(
                automatic = true,
                launchingBufferedNext = false,
                state = "idle",
                activePlayLoop = true,
                playLoopExiting = false,
            ),
        )
        // Exiting loop with no launch and not playing -> still NO_BUFFERED_SEGMENT so Dart recovers.
        assertFalse(
            isAutomaticHandoffAlreadyActive(
                automatic = true,
                launchingBufferedNext = false,
                state = "idle",
                activePlayLoop = true,
                playLoopExiting = true,
            ),
        )
        assertFalse(
            isAutomaticHandoffAlreadyActive(
                automatic = true,
                launchingBufferedNext = false,
                state = "idle",
                activePlayLoop = false,
                playLoopExiting = false,
            ),
        )
        // Manual crossfade never suppresses via ALREADY_PLAYING.
        assertFalse(
            isAutomaticHandoffAlreadyActive(
                automatic = false,
                launchingBufferedNext = true,
                state = "playing",
                activePlayLoop = true,
                playLoopExiting = false,
            ),
        )
    }

    @Test
    fun reloadDrainGateAndTrackedStreamRunnableDrainQueuedTasksToZero() {
        val gate = ReloadDrainGate()
        assertFalse(gate.isDraining())
        // Simulate ModelsChannelHandler holding outer beginReloadDrain() across BOTH
        // stopAndAwaitStreamsIdle() (inner begin/end) AND EngineBridge.reloadModel().
        gate.begin()
        gate.begin()
        assertTrue(gate.isDraining())
        // stopAndAwaitStreamsIdle() returns -> inner end() runs, but reloadModel() has not finished yet!
        gate.end()
        assertTrue(
            "drain gate must remain closed between stopAndAwaitStreamsIdle return and reloadModel completion",
            gate.isDraining(),
        )
        // Only once endReloadDrain() runs in finally does the gate reopen.
        gate.end()
        assertFalse(gate.isDraining())
        gate.end()
        assertFalse(gate.isDraining())

        // Simulate destroy() draining queued unstarted foreground/prebuffer tasks via shutdownNow().
        val tracker = InFlightStreamTracker()
        val executor = java.util.concurrent.Executors.newSingleThreadExecutor()
        val blockerEntered = CountDownLatch(1)
        val releaseBlocker = CountDownLatch(1)
        val queuedBodyRan = AtomicBoolean(false)
        val runningCleanupCount = AtomicInteger(0)
        val queuedCleanupCount = AtomicInteger(0)

        try {
            tracker.enter()
            val runningTask = TrackedStreamRunnable(
                onCleanup = {
                    runningCleanupCount.incrementAndGet()
                    tracker.leave()
                },
            ) {
                blockerEntered.countDown()
                try {
                    releaseBlocker.await(5, TimeUnit.SECONDS)
                } catch (_: InterruptedException) {
                    Thread.currentThread().interrupt()
                }
            }
            executor.execute(runningTask)
            assertTrue(blockerEntered.await(2, TimeUnit.SECONDS))

            tracker.enter()
            val queuedTask = TrackedStreamRunnable(
                onCleanup = {
                    queuedCleanupCount.incrementAndGet()
                    tracker.leave()
                },
            ) {
                queuedBodyRan.set(true)
            }
            executor.execute(queuedTask)
            assertEquals(2, tracker.activeCount())

            val drained = executor.shutdownNow()
            cleanupDrainedStreamRunnables(drained)
            // Calling cancelBeforeStart again is a strict no-op (zero double-decrement).
            cleanupDrainedStreamRunnables(drained)
            assertEquals(1, queuedCleanupCount.get())
            assertFalse(queuedBodyRan.get())

            releaseBlocker.countDown()
            assertTrue(tracker.awaitIdle(timeoutMs = 2_000L))
            assertEquals(0, tracker.activeCount())
            assertEquals(1, runningCleanupCount.get())
            assertEquals(1, queuedCleanupCount.get())
        } finally {
            releaseBlocker.countDown()
            executor.shutdownNow()
        }
    }

    @Test
    fun p0_2_eagerPromoteWhenStartGateNotOpenedAndNpuAlreadyReleased() {
        val lock = Any()
        val guard = MusicGenerationGuard()
        val prodGen = AtomicLong(0L)
        val seq = AtomicLong(0L)
        val pauseSignal = PauseCrossfadeSignal()
        val cancelledTokens = mutableListOf<Long>()

        val playGen1 = guard.nextPlayback()
        val seg1 = newForegroundHandle("seg_1", playGen1, prodGen.incrementAndGet(), tokenPtr = 101L)
        val (_, pbGen2) = withLivenessTransition(seq) { guard.nextPrebuffer() }
        val seg2 = newPrebufferHandle(
            segmentId = "seg_2",
            playGen = playGen1,
            prebufGen = pbGen2,
            cancelledTokens = cancelledTokens,
            tokenPtr = 202L,
        )
        // Scenario 1: NPU already released, StartGate NOT opened yet.
        seg2.npuReleased = true
        assertFalse(seg2.startGateOpened)
        assertFalse(seg2.readyForStreamingHandoff)

        var activeFg: StreamProducerHandle? = seg1
        var activePb: StreamProducerHandle? = seg2
        var playLoopExiting = false

        val exit = resolveStreamingLoopExit(
            lock = lock,
            destroyed = { false },
            genGuard = guard,
            expectedPlayGen = playGen1,
            expectedSeg = seg1.segment,
            currentSeg = { activeFg?.segment },
            streamErrorCode = null,
            pauseSignal = pauseSignal,
            takeBufferedNext = { null },
            takeStreamingHandoff = {
                promoteActivePrebufferAtomicLocked(
                    destroyed = false,
                    thermalAllowed = true,
                    prebuf = activePb,
                    activeForeground = activeFg,
                    genGuard = guard,
                    producerGen = prodGen,
                    livenessTransitionSeq = seq,
                    advancePlaybackGen = false,
                )?.handle
            },
            tryEagerPromoteToBuffering = {
                val c = promoteActivePrebufferAtomicLocked(
                    destroyed = false,
                    thermalAllowed = true,
                    prebuf = activePb,
                    activeForeground = activeFg,
                    genGuard = guard,
                    producerGen = prodGen,
                    livenessTransitionSeq = seq,
                    advancePlaybackGen = true,
                    retireOldForeground = true,
                    requireReadyForHandoff = false,
                    awaitForegroundStart = true,
                ) ?: return@resolveStreamingLoopExit null
                activeFg = c.handle
                activePb = null
                playLoopExiting = true
                c.handle
            },
            onMarkExiting = { playLoopExiting = true },
            onEmitIdle = { fail("Must promote eagerly instead of emitting idle") },
        )

        assertTrue(exit is StreamingExitAction.PromotedToBuffering)
        val promoted = (exit as StreamingExitAction.PromotedToBuffering).handle
        assertSame(seg2, promoted)
        assertSame(seg2, activeFg)
        assertNull(activePb)
        assertTrue(playLoopExiting)
        assertTrue(seg1.isRetired)
        assertTrue(seg2.isForeground)
        assertTrue(seg2.promotedToForeground)
        assertTrue(seg2.awaitingForegroundStart)
        assertTrue(seg2.activePlayGen > playGen1)
        assertFalse(guard.isPlaybackCurrent(playGen1))

        // Launching seg_3 in the freed bg slot bumps prebufferGen -> must NOT stale seg_2!
        withLivenessTransition(seq) { guard.nextPrebuffer() }
        assertFalse(seg2.isStale({ false }, guard, prodGen::get, seq))
        assertTrue(cancelledTokens.isEmpty())

        // Foreground start claim is strictly single-shot.
        assertTrue(seg2.claimForegroundStart())
        assertFalse(seg2.awaitingForegroundStart)
        assertFalse(seg2.claimForegroundStart())
    }

    @Test
    fun p0_2_eagerPromoteWhileNpuStillRunningThenReleaseAndCancel() {
        val guard = MusicGenerationGuard()
        val prodGen = AtomicLong(0L)
        val seq = AtomicLong(0L)
        val cancelledTokens = mutableListOf<Long>()

        val playGen1 = guard.nextPlayback()
        val seg1 = newForegroundHandle("seg_1", playGen1, prodGen.incrementAndGet(), tokenPtr = 101L)
        val (_, pbGen2) = withLivenessTransition(seq) { guard.nextPrebuffer() }
        val seg2 = newPrebufferHandle(
            segmentId = "seg_2",
            playGen = playGen1,
            prebufGen = pbGen2,
            cancelledTokens = cancelledTokens,
            tokenPtr = 202L,
        )
        // Scenario 2: neither NPU released nor StartGate opened yet.
        assertFalse(seg2.npuReleased)
        assertFalse(seg2.startGateOpened)

        val committed = promoteActivePrebufferAtomicLocked(
            destroyed = false,
            thermalAllowed = true,
            prebuf = seg2,
            activeForeground = seg1,
            genGuard = guard,
            producerGen = prodGen,
            livenessTransitionSeq = seq,
            advancePlaybackGen = true,
            retireOldForeground = true,
            requireReadyForHandoff = false,
            awaitForegroundStart = true,
        )
        assertNotNull(committed)
        assertTrue(seg2.awaitingForegroundStart)
        assertFalse(seg2.npuReleased)

        // NPU releases later while seg_2 is foreground buffering.
        seg2.npuReleased = true
        assertFalse(seg2.isStale({ false }, guard, prodGen::get, seq))

        // Cancelling / stopping clears awaitingForegroundStart and stales seg_2.
        withLivenessTransition(seq) {
            guard.invalidateAll()
            prodGen.incrementAndGet()
            seg2.markCancelled()
        }
        seg2.cancel()
        assertFalse(seg2.awaitingForegroundStart)
        assertTrue(seg2.isStale({ false }, guard, prodGen::get, seq))
        assertEquals(listOf(202L), cancelledTokens)
    }

    @Test
    fun p0_2_eagerPromotionBlockedWhenPausedOnErrorOrThermalCritical() {
        val lock = Any()
        val guard = MusicGenerationGuard()
        val prodGen = AtomicLong(0L)
        val seq = AtomicLong(0L)
        val playGen1 = guard.nextPlayback()
        val seg1 = newForegroundHandle("seg_1", playGen1, prodGen.incrementAndGet())
        val (_, pbGen2) = withLivenessTransition(seq) { guard.nextPrebuffer() }
        val seg2 = newPrebufferHandle("seg_2", playGen1, pbGen2)
        seg2.npuReleased = true

        // Blocked while paused.
        val pausedSignal = PauseCrossfadeSignal().apply { pause() }
        var eagerCalled = false
        val pausedExit = resolveStreamingLoopExit(
            lock = lock,
            destroyed = { false },
            genGuard = guard,
            expectedPlayGen = playGen1,
            expectedSeg = seg1.segment,
            currentSeg = { seg1.segment },
            streamErrorCode = null,
            pauseSignal = pausedSignal,
            takeBufferedNext = { null },
            takeStreamingHandoff = { null },
            tryEagerPromoteToBuffering = {
                eagerCalled = true
                seg2
            },
            onEmitIdle = {},
        )
        assertFalse(eagerCalled)
        assertTrue(pausedExit is StreamingExitAction.EmitIdle)

        // Blocked on stream error.
        val errExit = resolveStreamingLoopExit(
            lock = lock,
            destroyed = { false },
            genGuard = guard,
            expectedPlayGen = playGen1,
            expectedSeg = seg1.segment,
            currentSeg = { seg1.segment },
            streamErrorCode = "MUSIC_READ_FAILED:-3",
            pauseSignal = PauseCrossfadeSignal(),
            takeBufferedNext = { null },
            takeStreamingHandoff = { null },
            tryEagerPromoteToBuffering = {
                eagerCalled = true
                seg2
            },
            onEmitIdle = {},
        )
        assertFalse(eagerCalled)
        assertTrue(errExit is StreamingExitAction.AbortError)

        // Blocked under critical thermal level.
        assertNull(
            promoteActivePrebufferAtomicLocked(
                destroyed = false,
                thermalAllowed = false,
                prebuf = seg2,
                activeForeground = seg1,
                genGuard = guard,
                producerGen = prodGen,
                livenessTransitionSeq = seq,
                advancePlaybackGen = true,
                requireReadyForHandoff = false,
                awaitForegroundStart = true,
            ),
        )
        assertFalse(seg2.promotedToForeground)

        // Resume action clears pauseSignal when paused during generating (buffering).
        assertEquals(
            MusicResumeAction.CLEAR_LAUNCHING_PAUSE,
            resolveMusicResumeAction(
                bufferingPaused = false,
                hasBufferedNext = false,
                prebufferInFlight = false,
                state = "generating",
                launchingBufferedNext = false,
                pauseSignalPaused = true,
            ),
        )
        assertEquals(
            MusicResumeAction.NONE,
            resolveMusicResumeAction(
                bufferingPaused = false,
                hasBufferedNext = false,
                prebufferInFlight = false,
                state = "generating",
                launchingBufferedNext = false,
                pauseSignalPaused = false,
            ),
        )
    }

    @Test
    fun r1_p1_1_awaitCooldownWakesImmediatelyAndBypassesWhenPromotedEvenIfCritical() {
        val guard = MusicGenerationGuard()
        val prodGen = AtomicLong(0L)
        val seq = AtomicLong(0L)
        val playGen = guard.nextPlayback()
        val seg1 = newForegroundHandle("seg_1", playGen, prodGen.incrementAndGet())
        val (_, pbGen) = withLivenessTransition(seq) { guard.nextPrebuffer() }
        val seg2 = newPrebufferHandle("seg_2", playGen, pbGen)
        val thermalGate = MusicPrebufferThermalGate(initialStatus = MusicThermalPolicy.STATUS_SEVERE)

        val workerEnteredWait = CountDownLatch(1)
        val workerDone = CountDownLatch(1)
        val proceedResult = AtomicBoolean(false)
        val startNs = System.nanoTime()

        Thread({
            val ok = thermalGate.awaitCooldown(
                isCancelled = { seg2.isStale({ false }, guard, prodGen::get, seq) },
                shouldBypass = { seg2.promotedToForeground },
                onBeforeWaitForTest = { workerEnteredWait.countDown() },
            )
            proceedResult.set(ok)
            workerDone.countDown()
        }, "r1-p1-1-cooldown-worker").start()

        assertTrue("Worker must enter synchronized cooldown wait", workerEnteredWait.await(1, TimeUnit.SECONDS))
        // Promote seg_2 while worker is inside monitor lock right before monitor.wait(),
        // then escalate thermal to critical (blocks on monitor until worker releases in wait()).
        val committed = promoteActivePrebufferAtomicLocked(
            destroyed = false,
            thermalAllowed = true,
            prebuf = seg2,
            activeForeground = seg1,
            genGuard = guard,
            producerGen = prodGen,
            livenessTransitionSeq = seq,
            advancePlaybackGen = true,
            retireOldForeground = true,
            requireReadyForHandoff = false,
            awaitForegroundStart = true,
        )
        assertNotNull(committed)
        thermalGate.updateStatus(MusicThermalPolicy.STATUS_CRITICAL)
        thermalGate.wakeAll()

        assertTrue("Worker must wake immediately upon promotion", workerDone.await(500, TimeUnit.MILLISECONDS))
        val elapsedMs = TimeUnit.NANOSECONDS.toMillis(System.nanoTime() - startNs)
        assertTrue("Expected fast wakeup (< 1000ms), got ${elapsedMs}ms", elapsedMs < 1_000L)
        assertTrue("Promoted foreground handle must bypass cooldown even if thermal escalated", proceedResult.get())

        // Entry race: already-critical gate still allows bypass when promoted before entering synchronized block.
        assertTrue(thermalGate.awaitCooldown(isCancelled = { false }, shouldBypass = { true }))
        assertFalse(thermalGate.awaitCooldown(isCancelled = { false }, shouldBypass = { false }))
        // Cancelled always wins over shouldBypass.
        assertFalse(thermalGate.awaitCooldown(isCancelled = { true }, shouldBypass = { true }))

        // Verify post-cooldown decision matrix for promoted vs background handles.
        assertEquals(
            PostCooldownAction.PROCEED_AS_FOREGROUND,
            resolvePostCooldownAction(
                proceedCooldown = true,
                promotedToForeground = true,
                isStale = false,
                thermalRejectReason = "thermal_moderate",
            ),
        )
        assertEquals(
            PostCooldownAction.ABORT_PROMOTED_FOREGROUND,
            resolvePostCooldownAction(
                proceedCooldown = false,
                promotedToForeground = true,
                isStale = false,
                thermalRejectReason = null,
            ),
        )
        assertEquals(
            PostCooldownAction.SKIP_STALE,
            resolvePostCooldownAction(
                proceedCooldown = false,
                promotedToForeground = true,
                isStale = true,
                thermalRejectReason = null,
            ),
        )
        assertEquals(
            PostCooldownAction.SKIP_STALE,
            resolvePostCooldownAction(
                proceedCooldown = true,
                promotedToForeground = true,
                isStale = true,
                thermalRejectReason = null,
            ),
        )
        assertEquals(
            PostCooldownAction.REJECT_BACKGROUND_THERMAL,
            resolvePostCooldownAction(
                proceedCooldown = false,
                promotedToForeground = false,
                isStale = false,
                thermalRejectReason = null,
            ),
        )
        assertEquals(
            PostCooldownAction.REJECT_BACKGROUND_THERMAL,
            resolvePostCooldownAction(
                proceedCooldown = true,
                promotedToForeground = false,
                isStale = false,
                thermalRejectReason = "thermal_moderate",
            ),
        )
        assertEquals(
            PostCooldownAction.PROCEED_AS_BACKGROUND,
            resolvePostCooldownAction(
                proceedCooldown = true,
                promotedToForeground = false,
                isStale = false,
                thermalRejectReason = null,
            ),
        )
    }

    @Test
    fun r1_p1_2_promotedForegroundPauseAndSnapshotsStayPausedAndResumeClearsPauseOnly() {
        // Pause during promoted awaitingForegroundStart enters bufferingPaused; regular generating does not.
        assertTrue(shouldEnterBufferingPaused("generating", prebufferInFlight = false, hasBufferedNext = false, awaitingForegroundStart = true))
        assertFalse(shouldEnterBufferingPaused("generating", prebufferInFlight = true, hasBufferedNext = true, awaitingForegroundStart = false))

        // Subsequent snapshots keep reporting paused + bufferingPaused=true until resumed or StartGate opens.
        assertTrue(
            resolveEffectiveBufferingPaused(
                state = "generating",
                bufferingPaused = true,
                prebufferInFlight = false,
                hasBufferedNext = false,
                awaitingForegroundStart = true,
            ),
        )
        assertFalse(
            resolveEffectiveBufferingPaused(
                state = "generating",
                bufferingPaused = true,
                prebufferInFlight = true,
                hasBufferedNext = true,
                awaitingForegroundStart = false,
            ),
        )

        val pausedSnap = MusicServiceSnapshotPolicy.resolve(
            title = "lofi_piano",
            playerState = "generating",
            prebufferInFlight = true,
            hasBufferedNext = false,
            positionMs = 0L,
            durationMs = 28_160L,
            bufferingPaused = true,
            awaitingForegroundStart = true,
        )
        assertEquals("paused", pausedSnap.state)
        assertEquals("Bellbird · Paused", pausedSnap.subtitle)

        val activeSnap = MusicServiceSnapshotPolicy.resolve(
            title = "lofi_piano",
            playerState = "generating",
            prebufferInFlight = false,
            hasBufferedNext = false,
            positionMs = 0L,
            durationMs = 28_160L,
            bufferingPaused = false,
            awaitingForegroundStart = true,
        )
        assertEquals("generating", activeSnap.state)

        // Resuming a paused awaitingForegroundStart segment clears pause only even if seg_3 is ready/in-flight/absent.
        assertEquals(
            MusicResumeAction.CLEAR_LAUNCHING_PAUSE,
            resolveMusicResumeAction(
                bufferingPaused = true,
                hasBufferedNext = true,
                prebufferInFlight = true,
                state = "generating",
                launchingBufferedNext = false,
                pauseSignalPaused = true,
                awaitingForegroundStart = true,
            ),
        )
        assertEquals(
            MusicResumeAction.CLEAR_LAUNCHING_PAUSE,
            resolveMusicResumeAction(
                bufferingPaused = true,
                hasBufferedNext = false,
                prebufferInFlight = false,
                state = "generating",
                launchingBufferedNext = false,
                pauseSignalPaused = true,
                awaitingForegroundStart = true,
            ),
        )
    }

    @Test
    fun r2_p1_2_backgroundPrebufferClearPreservesForegroundBufferingPaused() {
        // Clearing background seg_3 while foreground seg_2 is awaiting StartGate MUST preserve bufferingPaused.
        assertFalse(
            shouldClearBufferingPausedOnPrebufferClear(
                clearBufferedNext = true,
                awaitingForegroundStart = true,
            ),
        )
        assertFalse(
            shouldClearBufferingPausedOnPrebufferClear(
                clearBufferedNext = false,
                awaitingForegroundStart = true,
            ),
        )
        assertFalse(
            shouldClearBufferingPausedOnPrebufferClear(
                clearBufferedNext = false,
                awaitingForegroundStart = false,
            ),
        )
        // Idle late-prebuffer cancel clears bufferingPaused when no foreground segment is waiting.
        assertTrue(
            shouldClearBufferingPausedOnPrebufferClear(
                clearBufferedNext = true,
                awaitingForegroundStart = false,
            ),
        )

        // After seg_3 is cancelled/failed (prebufferInFlight=false, hasBufferedNext=false),
        // seg_2's paused state and MediaSession snapshot remain paused until resumed.
        assertTrue(
            resolveEffectiveBufferingPaused(
                state = "generating",
                bufferingPaused = true,
                prebufferInFlight = false,
                hasBufferedNext = false,
                awaitingForegroundStart = true,
            ),
        )
        val snapAfterSeg3Cancel = MusicServiceSnapshotPolicy.resolve(
            title = "lofi_piano",
            playerState = "generating",
            prebufferInFlight = false,
            hasBufferedNext = false,
            positionMs = 0L,
            durationMs = 28_160L,
            bufferingPaused = true,
            awaitingForegroundStart = true,
        )
        assertEquals("paused", snapAfterSeg3Cancel.state)
        assertEquals("Bellbird · Paused", snapAfterSeg3Cancel.subtitle)
    }

    @Test
    fun r4_p1_resumeDuringCriticalIdleWaitClearsPauseSignalSoCooldownHandoffPlays() {
        // Critical thermal wait: idle, no active/buffered stream, paused by user.
        val pauseSignal = PauseCrossfadeSignal()
        var bufferingPaused = false
        val explicitlyStopped = false
        var state = "idle"
        var trackPlayed = false

        // Pause during idle critical wait sets pauseSignal.paused = true.
        pauseSignal.pause()
        assertTrue(pauseSignal.paused)
        assertTrue(
            isAutomaticHandoffBlockedByPause(
                automatic = true,
                bufferingPaused = bufferingPaused,
                pauseSignalPaused = pauseSignal.paused,
                state = state,
            ),
        )

        // Resume while still critical (idle, no prebuffer, no bufferedNext) resolves to NONE.
        val action = resolveMusicResumeAction(
            bufferingPaused = bufferingPaused,
            hasBufferedNext = false,
            prebufferInFlight = false,
            state = state,
            launchingBufferedNext = false,
            pauseSignalPaused = pauseSignal.paused,
        )
        assertEquals(MusicResumeAction.NONE, action)

        // handleResumeNoneLocked clears pauseSignal and bufferingPaused without touching stop state.
        val outcome = handleResumeNoneLocked(
            bufferingPaused = bufferingPaused,
            state = state,
            remoteAction = null,
            pauseSignal = pauseSignal,
            onClearBufferingPaused = { bufferingPaused = false },
        )
        assertFalse(outcome.shouldReturnNull)
        assertFalse(outcome.remoteHandled)
        assertFalse(pauseSignal.paused)
        assertFalse(bufferingPaused)
        assertFalse(explicitlyStopped)

        // Cooldown -> prebufferNext ready -> automatic handoff MUST succeed into playing.
        assertFalse(isAutomaticHandoffBlockedByStop(automatic = true, explicitlyStopped = explicitlyStopped))
        assertFalse(
            isAutomaticHandoffBlockedByPause(
                automatic = true,
                bufferingPaused = bufferingPaused,
                pauseSignalPaused = pauseSignal.paused,
                state = state,
            ),
        )
        applyCrossfadePauseSignal(pauseSignal, loopAbsent = true)
        val startDecision = beginInitialTrackLocked(
            isPlaybackCurrent = true,
            isSameTrack = true,
            isDestroyed = false,
            isPaused = pauseSignal.paused,
            currentState = state,
            onPublish = { state = it },
            onPlay = { trackPlayed = true },
        )
        assertTrue(startDecision.isCurrent)
        assertTrue(startDecision.shouldPlay)
        assertEquals("playing", state)
        assertTrue(trackPlayed)

        // Subcase: bufferingPaused=true while idle and explicitlyStopped=true clears pause flags
        // WITHOUT clearing explicitlyStopped, so automatic handoff stays blocked by stop.
        val stoppedSignal = PauseCrossfadeSignal().apply { pause() }
        var stoppedBufferingPaused = true
        val stopped = true
        val stoppedOutcome = handleResumeNoneLocked(
            bufferingPaused = stoppedBufferingPaused,
            state = "idle",
            remoteAction = null,
            pauseSignal = stoppedSignal,
            onClearBufferingPaused = { stoppedBufferingPaused = false },
        )
        assertFalse(stoppedOutcome.shouldReturnNull)
        assertFalse(stoppedOutcome.remoteHandled)
        assertFalse(stoppedSignal.paused)
        assertFalse(stoppedBufferingPaused)
        assertTrue(isAutomaticHandoffBlockedByStop(automatic = true, explicitlyStopped = stopped))

        // Subcase: error state clears stale pauseSignal; remoteAction while playing returns null.
        val errSignal = PauseCrossfadeSignal().apply { pause() }
        val errOutcome = handleResumeNoneLocked(
            bufferingPaused = false,
            state = "error",
            remoteAction = null,
            pauseSignal = errSignal,
            onClearBufferingPaused = {},
        )
        assertFalse(errOutcome.shouldReturnNull)
        assertFalse(errOutcome.remoteHandled)
        assertFalse(errSignal.paused)

        val playingSignal = PauseCrossfadeSignal()
        assertTrue(
            handleResumeNoneLocked(
                bufferingPaused = false,
                state = "playing",
                remoteAction = "play",
                pauseSignal = playingSignal,
                onClearBufferingPaused = {},
            ).shouldReturnNull,
        )
    }
}
