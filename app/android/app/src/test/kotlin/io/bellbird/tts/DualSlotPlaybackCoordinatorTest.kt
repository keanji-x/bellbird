package io.bellbird.tts

import io.bellbird.tts.music.ActiveStreamSlot
import io.bellbird.tts.music.BufferedMusicSegment
import io.bellbird.tts.music.DualSlotPlaybackCoordinator
import io.bellbird.tts.music.DualSlotPlaybackCoordinator.CrossfadePlan
import io.bellbird.tts.music.DualSlotPlaybackCoordinator.GateDispatchKind
import io.bellbird.tts.music.DualSlotPlaybackCoordinator.HeartbeatDispatchKind
import io.bellbird.tts.music.MusicGenerationGuard
import io.bellbird.tts.music.MusicPrebufferThermalGate
import io.bellbird.tts.music.NativeCancelTokenSlot
import io.bellbird.tts.music.PauseCrossfadeSignal
import io.bellbird.tts.music.PrebufferTaskState
import io.bellbird.tts.music.StereoCrossfadeMixer
import io.bellbird.tts.music.StreamProducerHandle
import io.bellbird.tts.music.StreamingMusicSegment
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertSame
import org.junit.Assert.assertTrue
import org.junit.Test
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong

class DualSlotPlaybackCoordinatorTest {
    private class Harness {
        val lock = Any()
        val genGuard = MusicGenerationGuard()
        val producerGen = AtomicLong(0L)
        val livenessSeq = AtomicLong(0L)
        val pauseSignal = PauseCrossfadeSignal()
        val thermalGate = MusicPrebufferThermalGate()
        val destroyed = AtomicBoolean(false)
        var clockMs = 1_000L
        var bgJobActive = false
        val coord = DualSlotPlaybackCoordinator(
            stateLock = lock,
            genGuard = genGuard,
            producerGen = producerGen,
            livenessTransitionSeq = livenessSeq,
            pauseSignal = pauseSignal,
            thermalGate = thermalGate,
            destroyed = destroyed,
            nowMs = { clockMs },
            backgroundJobActive = { bgJobActive },
        )

        fun makeBuffered(id: String = "seg_buf", ms: Int = 100): BufferedMusicSegment {
            val bytes = ms * (StereoCrossfadeMixer.SAMPLE_RATE / 1000) * StereoCrossfadeMixer.FRAME_BYTES
            return BufferedMusicSegment(id, "preset_a", 7L, ByteArray(bytes))
        }

        fun makeBgHandle(
            segmentId: String = "seg_2",
            presetId: String = "lofi",
            seed: Long = 42L,
            estimatedMs: Long = 30_000L,
        ): Pair<StreamProducerHandle, PrebufferTaskState> {
            val (pg, bg) = genGuard.nextPrebuffer()
            val task = PrebufferTaskState(pg, bg, segmentId)
            val seg = StreamingMusicSegment(segmentId, presetId, seed, estimatedDurationMs = estimatedMs)
            val handle = StreamProducerHandle(
                segment = seg,
                tokenSlot = NativeCancelTokenSlot({}, {}),
                streamSlot = ActiveStreamSlot({}),
                initialPlayGen = pg,
                initialProducerGen = 0L,
                initialPrebufferGen = bg,
                prebufferTask = task,
                isBackgroundInitial = true,
            )
            return handle to task
        }

        fun attachPrebuffer(
            handle: StreamProducerHandle,
            task: PrebufferTaskState,
            stage: String = "composing_lm",
            cur: Long = 5L,
            tot: Long = 10L,
        ) {
            synchronized(lock) {
                coord.activePrebufferHandle = handle
                coord.activePrebufferTask = task
                coord.prebufferInFlight = true
                coord.activePrebufferSegmentId = handle.segment.segmentId
                coord.prebufferStage = stage
                coord.prebufferStageCurrent = cur
                coord.prebufferStageTotal = tot
            }
        }
    }

    private fun pcmBytes(ms: Int): ByteArray =
        ByteArray(ms * (StereoCrossfadeMixer.SAMPLE_RATE / 1000) * StereoCrossfadeMixer.FRAME_BYTES)

    @Test
    fun eagerPromoteFreesBgSlotPropagatesNpuReleasedAndTracksGapMs() {
        val h = Harness()
        val fgSeg = StreamingMusicSegment("seg_1", "lofi", 1L, estimatedDurationMs = 15_000L)
        val pg = h.genGuard.nextPlayback()
        val prg = h.producerGen.incrementAndGet()
        val fg = StreamProducerHandle(
            segment = fgSeg,
            tokenSlot = NativeCancelTokenSlot({}, {}),
            streamSlot = ActiveStreamSlot({}),
            initialPlayGen = pg,
            initialProducerGen = prg,
            isBackgroundInitial = false,
        )
        val (bg, task) = h.makeBgHandle(segmentId = "seg_2", estimatedMs = 24_000L)
        bg.npuReleased = true

        val promoted = synchronized(h.lock) {
            h.coord.activeForegroundHandle = fg
            h.coord.state = "playing"
            h.attachPrebuffer(bg, task, stage = "decoding_audio", cur = 3L, tot = 8L)
            h.coord.tryEagerPromoteToBufferingLocked()
        }

        assertNotNull(promoted)
        assertSame(bg, promoted)
        assertTrue(bg.promotedToForeground)
        assertTrue(bg.awaitingForegroundStart)
        assertNull(h.coord.activePrebufferHandle)
        assertNull(h.coord.activePrebufferTask)
        assertFalse(h.coord.prebufferInFlight)
        assertEquals("", h.coord.activePrebufferSegmentId)
        assertEquals("", h.coord.prebufferStage)
        assertEquals("generating", h.coord.state)
        assertEquals("decoding_audio", h.coord.stage)
        assertEquals(3L, h.coord.stageCurrent)
        assertEquals(8L, h.coord.stageTotal)
        assertEquals("seg_2", h.coord.activeSegmentId)
        assertEquals(24_000L, h.coord.durationMs)
        assertTrue(h.coord.npuReleased)
        assertTrue(h.coord.playLoopExiting)
        assertTrue(fg.isRetired)

        h.clockMs = 1_450L
        val gap = synchronized(h.lock) { h.coord.consumeForegroundEofGapMsLocked() }
        assertEquals(450L, gap)
        val secondGap = synchronized(h.lock) { h.coord.consumeForegroundEofGapMsLocked() }
        assertEquals(-1L, secondGap)
    }

    @Test
    fun eagerPromoteBlockedWhenPausedStoppedOrCriticalThermal() {
        val h = Harness()
        val (bg, task) = h.makeBgHandle()
        h.attachPrebuffer(bg, task)

        synchronized(h.lock) {
            h.coord.explicitlyStopped = true
            assertNull(h.coord.tryEagerPromoteToBufferingLocked())
            h.coord.explicitlyStopped = false

            h.coord.bufferingPaused = true
            assertNull(h.coord.tryEagerPromoteToBufferingLocked())
            h.coord.bufferingPaused = false

            h.pauseSignal.pause()
            assertNull(h.coord.tryEagerPromoteToBufferingLocked())
            h.pauseSignal.resume()

            h.thermalGate.updateStatus(4) // THERMAL_STATUS_CRITICAL
            assertNull(h.coord.tryEagerPromoteToBufferingLocked())
        }
        assertSame(bg, h.coord.activePrebufferHandle)
    }

    @Test
    fun tryClaimEagerForegroundStartIsOneShotAndRespectsPauseState() {
        val h = Harness()
        val (bg, task) = h.makeBgHandle(segmentId = "seg_2", estimatedMs = 20_000L)
        bg.segment.append(pcmBytes(200))
        bg.segment.markEof()
        bg.npuReleased = true
        bg.startGateOpened = true
        h.attachPrebuffer(bg, task)

        val promoted = synchronized(h.lock) { h.coord.tryEagerPromoteToBufferingLocked()!! }
        synchronized(h.lock) {
            h.pauseSignal.pause()
            assertTrue(
                h.coord.tryClaimEagerForegroundStartLocked(
                    handle = promoted,
                    useExactDuration = true,
                    requireFirstChunk = true,
                ),
            )
            assertEquals("paused", h.coord.state)
            assertEquals("done", h.coord.stage)
            assertEquals(200L, h.coord.durationMs)
            assertTrue(h.coord.npuReleased)
            assertFalse(h.coord.bufferingPaused)

            // One-shot guarantee: second claim must fail.
            assertFalse(
                h.coord.tryClaimEagerForegroundStartLocked(
                    handle = promoted,
                    useExactDuration = false,
                    requireFirstChunk = false,
                ),
            )
        }
    }

    @Test
    fun tryClaimEagerForegroundStartEntersPlayingWhenUnpaused() {
        val h = Harness()
        val (bg, task) = h.makeBgHandle(segmentId = "seg_3", estimatedMs = 18_000L)
        bg.startGateOpened = true
        bg.npuReleased = false
        h.attachPrebuffer(bg, task)

        val promoted = synchronized(h.lock) { h.coord.tryEagerPromoteToBufferingLocked()!! }
        synchronized(h.lock) {
            assertTrue(h.coord.tryClaimEagerForegroundStartLocked(promoted))
            assertEquals("playing", h.coord.state)
            assertEquals(18_000L, h.coord.durationMs)
            assertFalse(h.coord.npuReleased)
        }
    }

    @Test
    fun evaluateGateEventCoversAllFourBranches() {
        val h = Harness()

        // 1. NONE for unpromoted handle before both npuReleased and startGateOpened.
        val (bg1, task1) = h.makeBgHandle("seg_bg1")
        h.attachPrebuffer(bg1, task1)
        bg1.npuReleased = true
        val dNone = synchronized(h.lock) {
            h.coord.evaluateGateEventLocked(bg1, openedNow = false, onNpuReleasedNow = true, eof = false)
        }
        assertEquals(GateDispatchKind.NONE, dNone.kind)

        // 2. READY_IN_BG once both flags are true.
        bg1.startGateOpened = true
        val dReady = synchronized(h.lock) {
            h.coord.evaluateGateEventLocked(bg1, openedNow = true, onNpuReleasedNow = false, eof = false)
        }
        assertEquals(GateDispatchKind.READY_IN_BG, dReady.kind)
        assertTrue(bg1.readyForStreamingHandoff)

        // 3. PUSH_FG_NPU_RELEASED for promoted awaiting handle before StartGate opens.
        val (bg2, task2) = h.makeBgHandle("seg_bg2")
        h.attachPrebuffer(bg2, task2)
        val promoted = synchronized(h.lock) { h.coord.tryEagerPromoteToBufferingLocked()!! }
        promoted.npuReleased = true
        val dPushNpu = synchronized(h.lock) {
            h.coord.evaluateGateEventLocked(promoted, openedNow = false, onNpuReleasedNow = true, eof = false)
        }
        assertEquals(GateDispatchKind.PUSH_FG_NPU_RELEASED, dPushNpu.kind)
        assertEquals(promoted.activePlayGen, dPushNpu.fgPlayGen)
        assertTrue(h.coord.npuReleased)

        // 4. LAUNCH_FOREGROUND when EOF arrives with first chunk (or gate opens).
        promoted.segment.append(pcmBytes(100))
        val dLaunch = synchronized(h.lock) {
            h.coord.evaluateGateEventLocked(promoted, openedNow = false, onNpuReleasedNow = false, eof = true)
        }
        assertEquals(GateDispatchKind.LAUNCH_FOREGROUND, dLaunch.kind)
        assertEquals(promoted.activePlayGen, dLaunch.fgPlayGen)
        assertEquals("playing", h.coord.state)
    }

    @Test
    fun applyPrebufferHeartbeatCoversAllThreeBranches() {
        val h = Harness()
        val (bg, task) = h.makeBgHandle("seg_hb")
        h.attachPrebuffer(bg, task, stage = "encoding_text", cur = 0L, tot = 0L)

        // PUSH_BG when background stage changes.
        val dBg = synchronized(h.lock) {
            h.coord.applyPrebufferHeartbeatLocked(bg, "composing_lm", 2L, 10L)
        }
        assertEquals(HeartbeatDispatchKind.PUSH_BG, dBg.kind)
        assertEquals("composing_lm", h.coord.prebufferStage)

        // NONE on duplicate background heartbeat.
        val dBgDup = synchronized(h.lock) {
            h.coord.applyPrebufferHeartbeatLocked(bg, "composing_lm", 2L, 10L)
        }
        assertEquals(HeartbeatDispatchKind.NONE, dBgDup.kind)

        // Promote to foreground -> PUSH_FG when generating & unpaused.
        val promoted = synchronized(h.lock) { h.coord.tryEagerPromoteToBufferingLocked()!! }
        val dFg = synchronized(h.lock) {
            h.coord.applyPrebufferHeartbeatLocked(promoted, "rendering_flow", 4L, 12L)
        }
        assertEquals(HeartbeatDispatchKind.PUSH_FG, dFg.kind)
        assertEquals(promoted.activePlayGen, dFg.fgPlayGen)
        assertEquals("rendering_flow", h.coord.stage)
        assertEquals(4L, h.coord.stageCurrent)
        assertEquals(12L, h.coord.stageTotal)

        // NONE when paused even though stage updates are stored.
        synchronized(h.lock) { h.pauseSignal.pause() }
        val dFgPaused = synchronized(h.lock) {
            h.coord.applyPrebufferHeartbeatLocked(promoted, "decoding_audio", 1L, 4L)
        }
        assertEquals(HeartbeatDispatchKind.NONE, dFgPaused.kind)
        assertEquals("decoding_audio", h.coord.stage)
    }

    @Test
    fun resolvePauseAndResumeCoverAwaitingStartBufferingPausedIdleThermalAndSignaledLoop() {
        val h = Harness()
        var pauseCalls = 0
        var playCalls = 0

        // Awaiting foreground start: pause enters bufferingPaused, sets pauseSignal, invokes track pause.
        val (bg, task) = h.makeBgHandle("seg_pr")
        h.attachPrebuffer(bg, task)
        synchronized(h.lock) { h.coord.tryEagerPromoteToBufferingLocked() }
        val pAwait = synchronized(h.lock) {
            h.coord.resolvePauseLocked(onPauseTrack = { pauseCalls++ })
        }
        assertTrue(pAwait.isLatePrebufferPause)
        assertTrue(h.coord.bufferingPaused)
        assertTrue(h.pauseSignal.paused)
        assertEquals(1, pauseCalls)

        // Resuming while awaiting foreground start clears bufferingPaused & pauseSignal without play().
        val rAwait = synchronized(h.lock) {
            h.coord.resolveResumeLocked(remoteAction = "play", activePlayLoop = false, onPlayTrack = { playCalls++ })
        }
        assertTrue(rAwait.remoteHandled)
        assertTrue(rAwait.changedToWait)
        assertNull(rAwait.launchPlan)
        assertFalse(h.coord.bufferingPaused)
        assertFalse(h.pauseSignal.paused)
        assertEquals(0, playCalls)

        // Buffering paused with ready bufferedNext and active loop -> SignaledLoop + onPlayTrack inside lock.
        synchronized(h.lock) {
            h.coord.state = "idle"
            h.coord.playLoopExiting = false
            h.coord.bufferingPaused = true
            h.coord.bufferedNext = h.makeBuffered("seg_buf_loop")
        }
        val rSignal = synchronized(h.lock) {
            h.coord.resolveResumeLocked(remoteAction = "play", activePlayLoop = true, onPlayTrack = { playCalls++ })
        }
        assertSame(CrossfadePlan.SignaledLoop, rSignal.launchPlan)
        assertTrue(rSignal.remoteHandled)
        assertTrue(h.pauseSignal.isCrossfadeRequested)
        assertEquals(1, playCalls)

        // Idle thermal recovery resume (bufferingPaused=true, no bufferedNext, no prebufferInFlight) clears flags.
        synchronized(h.lock) {
            h.pauseSignal.pause()
            h.coord.state = "idle"
            h.coord.bufferingPaused = true
            h.coord.bufferedNext = null
            h.coord.prebufferInFlight = false
        }
        val rThermalIdle = synchronized(h.lock) {
            h.coord.resolveResumeLocked(remoteAction = null, activePlayLoop = false, onPlayTrack = { playCalls++ })
        }
        assertFalse(rThermalIdle.shouldReturnNull)
        assertFalse(rThermalIdle.remoteHandled)
        assertFalse(h.coord.bufferingPaused)
        assertFalse(h.pauseSignal.paused)
        assertEquals(1, playCalls)
    }

    @Test
    fun prepareCrossfadeCoversStopPauseAlreadyPlayingBufferedAndStreaming() {
        val h = Harness()

        // Automatic stopped.
        synchronized(h.lock) {
            h.coord.explicitlyStopped = true
            assertEquals(
                CrossfadePlan.Rejected("STOPPED"),
                h.coord.prepareCrossfadeOrPromotionLocked(automatic = true, activePlayLoop = false),
            )
            h.coord.explicitlyStopped = false

            // Automatic paused.
            h.coord.state = "paused"
            assertEquals(
                CrossfadePlan.Rejected("PAUSED"),
                h.coord.prepareCrossfadeOrPromotionLocked(automatic = true, activePlayLoop = false),
            )

            // Automatic already playing without candidate.
            h.coord.state = "playing"
            assertEquals(
                CrossfadePlan.Rejected("ALREADY_PLAYING"),
                h.coord.prepareCrossfadeOrPromotionLocked(automatic = true, activePlayLoop = true),
            )

            // Manual without candidate.
            assertEquals(
                CrossfadePlan.Rejected("NO_BUFFERED_SEGMENT"),
                h.coord.prepareCrossfadeOrPromotionLocked(automatic = false, activePlayLoop = false),
            )

            // Buffered launch when loop absent.
            h.coord.state = "paused"
            val buf = h.makeBuffered("seg_b1")
            h.coord.bufferedNext = buf
            val planBuf = h.coord.prepareCrossfadeOrPromotionLocked(automatic = false, activePlayLoop = false)
            assertTrue(planBuf is CrossfadePlan.LaunchBuffered)
            assertSame(buf, (planBuf as CrossfadePlan.LaunchBuffered).segment)
            assertEquals("idle", h.coord.state)
            assertTrue(h.coord.launchingBufferedNext)
            assertNull(h.coord.bufferedNext)
        }

        // Streaming launch when loop absent and prebuffer is ready.
        val (bg, task) = h.makeBgHandle("seg_s1")
        h.attachPrebuffer(bg, task)
        bg.npuReleased = true
        bg.startGateOpened = true
        synchronized(h.lock) {
            h.coord.launchingBufferedNext = false
            h.coord.evaluateGateEventLocked(bg, openedNow = true, onNpuReleasedNow = false, eof = false)
            val planStream = h.coord.prepareCrossfadeOrPromotionLocked(automatic = false, activePlayLoop = false)
            assertTrue(planStream is CrossfadePlan.LaunchStreaming)
            assertSame(bg, (planStream as CrossfadePlan.LaunchStreaming).handle)
            assertTrue(bg.promotedToForeground)
            assertTrue(h.coord.launchingBufferedNext)
        }
    }

    @Test
    fun buildStateSnapshotProjectsEffectiveStateAndBufferingPaused() {
        val h = Harness()

        // idle + launchingBufferedNext -> generating.
        synchronized(h.lock) {
            h.coord.state = "idle"
            h.coord.launchingBufferedNext = true
            val snap = h.coord.buildStateSnapshotLocked()
            assertEquals("generating", snap["state"])
            assertEquals(false, snap["bufferingPaused"])
        }

        // idle + prebufferInFlight + bufferingPaused -> paused + bufferingPaused=true.
        synchronized(h.lock) {
            h.coord.launchingBufferedNext = false
            h.coord.state = "idle"
            h.coord.prebufferInFlight = true
            h.coord.bufferingPaused = true
            val snap = h.coord.buildStateSnapshotLocked()
            assertEquals("paused", snap["state"])
            assertEquals(true, snap["bufferingPaused"])
        }

        // generating + awaitingForegroundStart + bufferingPaused -> paused + bufferingPaused=true.
        val (bg, task) = h.makeBgHandle("seg_snap")
        bg.segment.append(pcmBytes(120))
        h.attachPrebuffer(bg, task)
        synchronized(h.lock) {
            h.coord.bufferingPaused = false
            h.coord.tryEagerPromoteToBufferingLocked()
            h.coord.bufferingPaused = true
            val snap = h.coord.buildStateSnapshotLocked()
            assertEquals("paused", snap["state"])
            assertEquals(true, snap["bufferingPaused"])
            assertEquals("seg_snap", snap["segmentId"])
        }
    }

    @Test
    fun automaticCrossfadeRejectedWithoutRetiringActiveForeground() {
        val h = Harness()
        val (fg, _) = h.makeBgHandle("seg_fg")
        val initialProdGen = h.producerGen.get()
        synchronized(h.lock) {
            h.coord.activeForegroundHandle = fg
            h.coord.state = "playing"
            h.coord.playLoopExiting = false
            h.coord.bufferedNext = h.makeBuffered("seg_next")
            val plan = h.coord.prepareCrossfadeOrPromotionLocked(
                automatic = true,
                activePlayLoop = true,
            )
            assertEquals(CrossfadePlan.Rejected("ALREADY_PLAYING"), plan)
            assertSame(fg, h.coord.activeForegroundHandle)
            assertEquals(initialProdGen, h.producerGen.get())
            assertFalse(fg.segment.isCancelled())
            assertNotNull(h.coord.bufferedNext)
        }
    }

    @Test
    fun pauseAndResumeRespectActiveBackgroundDiskJob() {
        val h = Harness()
        h.bgJobActive = true
        synchronized(h.lock) {
            h.coord.state = "idle"
            val pauseRes = h.coord.resolvePauseLocked()
            assertTrue(pauseRes.isLatePrebufferPause)
            assertTrue(h.coord.bufferingPaused)
            val snap = h.coord.buildStateSnapshotLocked()
            assertEquals("paused", snap["state"])
            assertEquals(true, snap["bufferingPaused"])

            val resumeRes = h.coord.resolveResumeLocked(
                remoteAction = "play",
                activePlayLoop = false,
            )
            assertTrue(resumeRes.remoteHandled)
            assertTrue(resumeRes.changedToWait)
            assertFalse(h.coord.bufferingPaused)
        }
    }

    @Test
    fun r3_p1_1_rollingContinuationPreservedAcrossStagedReplayHandoffABC() {
        val h = Harness()
        synchronized(h.lock) {
            h.coord.activePresetId = "lofi_piano"
            h.coord.state = "playing"
            h.coord.durationMs = 29_440L
            h.coord.beginRollingOrResetLocked("roll_abc")
            assertEquals("roll_abc", h.coord.rollingSessionId)
            assertEquals(1, h.coord.rollingSegmentIndex)

            // Stage B with same rollingSessionId and hasRollingReference = true.
            val rB = h.coord.beginStageLocalNextLocked("lofi_piano")!!
            val segB = BufferedMusicSegment(
                segmentId = "seg_b",
                presetId = "lofi_piano",
                seed = 2L,
                pcm = ByteArray(100 * (StereoCrossfadeMixer.SAMPLE_RATE / 1000) * StereoCrossfadeMixer.FRAME_BYTES),
                rollingSessionId = "roll_abc",
                hasRollingReference = true,
                sourceKind = "cached",
            )
            assertTrue(
                h.coord.commitStagedReplayLocked(
                    reservation = rB,
                    segment = segB,
                    source = "cached",
                    transitionStyle = io.bellbird.tts.music.TrackTransitionStyle.ALBUM_BREATHING_GAP,
                ),
            )

            // Restoring popped rolling replay B while rolling session is active is allowed.
            val poppedB = h.coord.popStagedReplayForEofGapFillLocked()!!
            assertTrue(h.coord.restoreStagedReplayLocked(poppedB))

            // Hand off A -> B with loopAbsent=true preserves rollingSessionId and advances index/timecode.
            h.coord.state = "idle"
            val planB = h.coord.prepareCrossfadeOrPromotionLocked(automatic = false, activePlayLoop = false)
            assertTrue(planB is CrossfadePlan.LaunchBuffered)
            assertEquals("roll_abc", h.coord.rollingSessionId)
            assertEquals(2, h.coord.rollingSegmentIndex)
            assertEquals(29_440L, h.coord.rollingAccumulatedMs)

            // Stage & hand off B -> C continues the exact same rolling session.
            val rC = h.coord.beginStageLocalNextLocked("lofi_piano")!!
            val segC = segB.copy(segmentId = "seg_c", seed = 3L)
            assertTrue(
                h.coord.commitStagedReplayLocked(
                    reservation = rC,
                    segment = segC,
                    source = "cached",
                    transitionStyle = io.bellbird.tts.music.TrackTransitionStyle.ALBUM_BREATHING_GAP,
                ),
            )
            h.coord.launchingBufferedNext = false
            h.coord.state = "idle"
            h.coord.durationMs = 29_440L
            val planC = h.coord.prepareCrossfadeOrPromotionLocked(automatic = false, activePlayLoop = false)
            assertTrue(planC is CrossfadePlan.LaunchBuffered)
            assertEquals("roll_abc", h.coord.rollingSessionId)
            assertEquals(3, h.coord.rollingSegmentIndex)
            assertEquals(58_880L, h.coord.rollingAccumulatedMs)
        }
    }

    @Test
    fun r3_p1_2_stagedReplayKeepsBufferingPausedAfterBgJobCompletesAndLaunchesOnResume() {
        val h = Harness()
        h.bgJobActive = true
        synchronized(h.lock) {
            h.coord.activePresetId = "lofi_piano"
            h.coord.state = "idle"
            val pauseRes = h.coord.resolvePauseLocked()
            assertTrue(pauseRes.isLatePrebufferPause)
            assertTrue(h.coord.bufferingPaused)

            // Background job finishes and stages B while still paused.
            val res = h.coord.beginStageLocalNextLocked("lofi_piano")!!
            val segB = BufferedMusicSegment(
                segmentId = "seg_b",
                presetId = "lofi_piano",
                seed = 9L,
                pcm = ByteArray(100 * (StereoCrossfadeMixer.SAMPLE_RATE / 1000) * StereoCrossfadeMixer.FRAME_BYTES),
                sourceKind = "cached",
            )
            assertTrue(
                h.coord.commitStagedReplayLocked(
                    reservation = res,
                    segment = segB,
                    source = "cached",
                    transitionStyle = io.bellbird.tts.music.TrackTransitionStyle.ALBUM_BREATHING_GAP,
                ),
            )
            h.bgJobActive = false

            val snap = h.coord.buildStateSnapshotLocked()
            assertEquals("paused", snap["state"])
            assertEquals(true, snap["bufferingPaused"])
            assertEquals(true, snap["bufferedNext"])

            val resumeRes = h.coord.resolveResumeLocked(remoteAction = "play", activePlayLoop = false)
            assertTrue(resumeRes.remoteHandled)
            assertTrue(resumeRes.launchPlan is CrossfadePlan.LaunchBuffered)
            assertEquals("seg_b", (resumeRes.launchPlan as CrossfadePlan.LaunchBuffered).segment.segmentId)
        }
    }

    @Test
    fun r4_p1_4_serviceSnapshotStaysActiveOnlyForContinuousRadioBgJob() {
        val h = Harness()
        h.bgJobActive = true
        synchronized(h.lock) {
            h.coord.activePresetId = "lofi_piano"
            h.coord.state = "idle"
            // Standalone non-radio cold intro MUST NOT start the foreground MediaSession service.
            h.coord.activeContinuousRadio = false
            val coldSnap = h.coord.buildServiceSnapshotLocked()
            assertEquals("idle", coldSnap.state)
            assertFalse(coldSnap.isActive)

            // Continuous-radio EOF wait keeps the service alive in buffering ("generating") state.
            h.coord.activeContinuousRadio = true
            val radioSnap = h.coord.buildServiceSnapshotLocked()
            assertEquals("generating", radioSnap.state)
            assertTrue(radioSnap.isActive)

            // When paused during continuous-radio EOF wait, service stays alive in "paused" state.
            h.coord.bufferingPaused = true
            val pausedSnap = h.coord.buildServiceSnapshotLocked()
            assertEquals("paused", pausedSnap.state)
            assertTrue(pausedSnap.isActive)

            // Explicit stop always reports inactive so service stops cleanly.
            h.coord.explicitlyStopped = true
            val stoppedSnap = h.coord.buildServiceSnapshotLocked()
            assertEquals("idle", stoppedSnap.state)
            assertFalse(stoppedSnap.isActive)
        }
    }

    @Test
    fun r4_p1_1_eofPreservesRollingForSameSessionBgDiskJobAndCommitsOnce() {
        val h = Harness()
        val playGen = h.genGuard.nextPlayback()
        synchronized(h.lock) {
            h.coord.activePresetId = "lofi_piano"
            h.coord.activeSegmentId = "seg_a"
            h.coord.durationMs = 29_440L
            h.coord.positionMs = 29_440L
            h.coord.beginRollingOrResetLocked("roll_async_1")
            assertEquals("roll_async_1", h.coord.rollingSessionId)
            assertEquals(1, h.coord.rollingSegmentIndex)
            assertEquals(0L, h.coord.rollingAccumulatedMs)

            // Both legacy dual-slot holders are empty, only BackgroundCacheProducer holds roll_async_1.
            assertEquals(null, h.coord.bufferedNext)
            assertEquals(null, h.coord.activePrebufferHandle)
            assertEquals(null, h.coord.stagedReplayNext)

            // Natural EOF preserves rolling session and records A's duration once.
            h.coord.resetRollingIfNoPendingContinuationLocked("roll_async_1")
            assertEquals("roll_async_1", h.coord.rollingSessionId)
            assertEquals(29_440L, h.coord.pendingRollingFromDurationMs)

            // Direct cached B playback consumes pendingRollingFromDurationMs and advances A -> B once.
            val fromMs = h.coord.pendingRollingFromDurationMs
            h.coord.pendingRollingFromDurationMs = 0L
            assertTrue(
                h.coord.commitRollingHandoffIfCurrentLocked(
                    expectedPlayGen = playGen,
                    fromRollingSessionId = "roll_async_1",
                    toRollingSessionId = "roll_async_1",
                    toHasRollingReference = true,
                    fromDurationMs = fromMs,
                    overlapMs = 0L,
                ),
            )
            assertEquals("roll_async_1", h.coord.rollingSessionId)
            assertEquals(2, h.coord.rollingSegmentIndex)
            assertEquals(29_440L, h.coord.rollingAccumulatedMs)

            // Natural EOF with no matching background rolling job clears rolling cleanly.
            h.coord.resetRollingIfNoPendingContinuationLocked("roll_other")
            assertEquals("", h.coord.rollingSessionId)
            assertEquals(0, h.coord.rollingSegmentIndex)
            assertEquals(0L, h.coord.rollingAccumulatedMs)
        }
    }

    @Test
    fun r5_p1_1_pauseRemoteResumeStagedB_clearsPendingAndAccumulatesBForLateC() {
        val h = Harness()
        val playGen = h.genGuard.nextPlayback()
        synchronized(h.lock) {
            // A (29440ms) reaches EOF while B is rendering in BackgroundCacheProducer.
            h.coord.activePresetId = "lofi_piano"
            h.coord.activeSegmentId = "seg_a"
            h.coord.activeContinuousRadio = true
            h.coord.durationMs = 29_440L
            h.coord.positionMs = 29_440L
            h.coord.beginRollingOrResetLocked("roll_abc")
            h.bgJobActive = true
            h.coord.resetRollingIfNoPendingContinuationLocked("roll_abc")
            h.coord.state = "idle"
            assertEquals(29_440L, h.coord.pendingRollingFromDurationMs)

            // User pauses during EOF wait, then B (1200ms) finishes and stages natively.
            val pauseRes = h.coord.resolvePauseLocked()
            assertTrue(pauseRes.isLatePrebufferPause)
            val res = h.coord.beginStageLocalNextLocked("lofi_piano")!!
            val segB = BufferedMusicSegment(
                segmentId = "seg_b",
                presetId = "lofi_piano",
                seed = 2L,
                pcm = ByteArray(1_200 * (StereoCrossfadeMixer.SAMPLE_RATE / 1000) * StereoCrossfadeMixer.FRAME_BYTES),
                rollingSessionId = "roll_abc",
                hasRollingReference = true,
                sourceKind = "cached",
                continuousRadio = true,
            )
            assertTrue(
                h.coord.commitStagedReplayLocked(
                    reservation = res,
                    segment = segB,
                    source = "cached",
                    transitionStyle = io.bellbird.tts.music.TrackTransitionStyle.ALBUM_BREATHING_GAP,
                ),
            )
            h.bgJobActive = false

            // Remote lock-screen Play resumes into staged B -> accumulates A (29440ms) AND clears pending!
            val resumeRes = h.coord.resolveResumeLocked(remoteAction = "play", activePlayLoop = false)
            assertTrue(resumeRes.launchPlan is CrossfadePlan.LaunchBuffered)
            assertEquals(2, h.coord.rollingSegmentIndex)
            assertEquals(29_440L, h.coord.rollingAccumulatedMs)
            assertEquals(0L, h.coord.pendingRollingFromDurationMs)
            assertEquals(1_200L, h.coord.durationMs)

            // B (1200ms) reaches EOF while C is rendering in BackgroundCacheProducer -> records B (1200ms), NOT A!
            h.coord.positionMs = 1_200L
            h.coord.resetRollingIfNoPendingContinuationLocked("roll_abc")
            assertEquals(1_200L, h.coord.pendingRollingFromDurationMs)

            // Late C commits via direct handoff -> total accumulated = 29440 + 1200 = 30640ms, index = 3.
            val fromB = h.coord.pendingRollingFromDurationMs
            assertTrue(
                h.coord.commitRollingHandoffIfCurrentLocked(
                    expectedPlayGen = h.genGuard.currentPlayback(),
                    fromRollingSessionId = "roll_abc",
                    toRollingSessionId = "roll_abc",
                    toHasRollingReference = true,
                    fromDurationMs = fromB,
                    overlapMs = 0L,
                ),
            )
            assertEquals(3, h.coord.rollingSegmentIndex)
            assertEquals(30_640L, h.coord.rollingAccumulatedMs)
            assertEquals(0L, h.coord.pendingRollingFromDurationMs)

            // Starting a fresh non-empty rolling session clears any leftover pending duration.
            h.coord.pendingRollingFromDurationMs = 12_345L
            h.coord.beginRollingOrResetLocked("roll_new")
            assertEquals(0L, h.coord.pendingRollingFromDurationMs)
            assertEquals(1, h.coord.rollingSegmentIndex)
            assertEquals(0L, h.coord.rollingAccumulatedMs)
        }
    }
}
