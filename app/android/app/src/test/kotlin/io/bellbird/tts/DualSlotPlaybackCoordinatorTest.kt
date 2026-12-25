package io.bellbird.tts

import io.bellbird.tts.music.BufferedMusicSegment
import io.bellbird.tts.music.DualSlotPlaybackCoordinator
import io.bellbird.tts.music.MusicGenerationGuard
import io.bellbird.tts.music.MusicNowPlayingSnapshot
import io.bellbird.tts.music.MusicPrebufferThermalGate
import io.bellbird.tts.music.MusicServiceSnapshotPolicy
import io.bellbird.tts.music.MusicThermalPolicy
import io.bellbird.tts.music.PauseCrossfadeSignal
import io.bellbird.tts.music.StreamProducerHandle
import io.bellbird.tts.music.StreamingMusicSegment
import io.bellbird.tts.music.TrackTransitionStyle
import io.bellbird.tts.music.NativeCancelTokenSlot
import io.bellbird.tts.music.ActiveStreamSlot
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertSame
import org.junit.Assert.assertTrue
import org.junit.Test
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong

/** Pure JVM tests for the simplified foreground + stagedReplayNext coordinator. */
class DualSlotPlaybackCoordinatorTest {
    private class Harness(
        var clockMs: Long = 1_000L,
        var bgActive: Boolean = false,
    ) {
        val lock = Any()
        val genGuard = MusicGenerationGuard()
        val producerGen = AtomicLong(0L)
        val seq = AtomicLong(0L)
        val pauseSignal = PauseCrossfadeSignal()
        val thermalGate = MusicPrebufferThermalGate()
        val destroyed = AtomicBoolean(false)
        val coord = DualSlotPlaybackCoordinator(
            stateLock = lock,
            genGuard = genGuard,
            producerGen = producerGen,
            livenessTransitionSeq = seq,
            pauseSignal = pauseSignal,
            thermalGate = thermalGate,
            destroyed = destroyed,
            nowMs = { clockMs },
            backgroundJobActive = { bgActive },
        )

        fun makeBuffered(id: String = "seg_buf", ms: Int = 100, sourceKind: String = "cached"): BufferedMusicSegment {
            val frames = 48 * ms
            return BufferedMusicSegment(id, "lofi_piano", 1L, ByteArray(frames * 4), sourceKind = sourceKind)
        }

        fun makeFgHandle(id: String = "seg_fg", pg: Long, prodGen: Long): StreamProducerHandle =
            StreamProducerHandle(
                segment = StreamingMusicSegment(id, "lofi_piano", 1L, estimatedDurationMs = 29_440L),
                tokenSlot = NativeCancelTokenSlot({}, {}),
                streamSlot = ActiveStreamSlot {},
                initialPlayGen = pg,
                initialProducerGen = prodGen,
            )
    }

    @Test
    fun automaticCrossfadeRejectedWithoutRetiringActiveForeground() {
        val h = Harness()
        synchronized(h.lock) {
            val pg = h.genGuard.nextPlayback()
            val prg = h.producerGen.incrementAndGet()
            val fg = h.makeFgHandle("seg_a", pg, prg)
            h.coord.activeForegroundHandle = fg
            h.coord.activeSegmentId = "seg_a"
            h.coord.state = "playing"
            val res = h.coord.beginStageLocalNextLocked("lofi_piano")!!
            assertTrue(h.coord.commitStagedReplayLocked(res, h.makeBuffered("seg_b"), "cached", TrackTransitionStyle.ALBUM_BREATHING_GAP))

            val plan = h.coord.prepareCrossfadeOrPromotionLocked(automatic = true, activePlayLoop = true)
            assertEquals(DualSlotPlaybackCoordinator.CrossfadePlan.Rejected("ALREADY_PLAYING"), plan)
            assertSame(fg, h.coord.activeForegroundHandle)
            assertFalse(fg.isRetired)
            assertTrue(h.coord.hasEligibleStagedReplayLocked())
        }
    }

    @Test
    fun manualSkipSignalsLoopWhenActiveAndLaunchesBufferedWhenIdle() {
        val h = Harness()
        synchronized(h.lock) {
            h.coord.activeSegmentId = "seg_a"
            h.coord.activePresetId = "lofi_piano"
            h.coord.state = "playing"
            val res1 = h.coord.beginStageLocalNextLocked("lofi_piano")!!
            assertTrue(h.coord.commitStagedReplayLocked(res1, h.makeBuffered("seg_b"), "cached", TrackTransitionStyle.ALBUM_BREATHING_GAP))

            val activePlan = h.coord.prepareCrossfadeOrPromotionLocked(automatic = false, activePlayLoop = true)
            assertSame(DualSlotPlaybackCoordinator.CrossfadePlan.SignaledLoop, activePlan)

            // When loop is absent, launches staged replay directly.
            h.pauseSignal.reset()
            h.coord.state = "idle"
            val idlePlan = h.coord.prepareCrossfadeOrPromotionLocked(automatic = false, activePlayLoop = false)
            assertTrue(idlePlan is DualSlotPlaybackCoordinator.CrossfadePlan.LaunchBuffered)
            assertEquals("seg_b", (idlePlan as DualSlotPlaybackCoordinator.CrossfadePlan.LaunchBuffered).segment.segmentId)
            assertTrue(h.coord.launchingBufferedNext)
        }
    }

    @Test
    fun pauseAndResumeRespectActiveBackgroundDiskJob() {
        val h = Harness(bgActive = true)
        synchronized(h.lock) {
            h.coord.state = "idle"
            h.coord.activeContinuousRadio = true
            val p = h.coord.resolvePauseLocked()
            assertTrue(p.isLatePrebufferPause)
            assertTrue(h.coord.bufferingPaused)
            assertEquals("paused", h.coord.buildStateSnapshotLocked()["state"])
            assertEquals(true, h.coord.buildStateSnapshotLocked()["bufferingPaused"])

            val r = h.coord.resolveResumeLocked(remoteAction = "play", activePlayLoop = false)
            assertTrue(r.remoteHandled)
            assertTrue(r.changedToWait)
            assertFalse(h.coord.bufferingPaused)
            assertEquals("idle", h.coord.buildStateSnapshotLocked()["state"])
        }
    }

    @Test
    fun stagedReplayKeepsBufferingPausedAfterBgJobCompletesAndLaunchesOnResume() {
        val h = Harness(bgActive = false)
        synchronized(h.lock) {
            h.coord.state = "idle"
            h.coord.activePresetId = "lofi_piano"
            h.coord.activeContinuousRadio = true
            h.coord.bufferingPaused = true
            val res = h.coord.beginStageLocalNextLocked("lofi_piano")!!
            assertTrue(h.coord.commitStagedReplayLocked(res, h.makeBuffered("seg_staged"), "cached", TrackTransitionStyle.ALBUM_BREATHING_GAP))

            assertEquals("paused", h.coord.buildStateSnapshotLocked()["state"])
            assertEquals(true, h.coord.buildStateSnapshotLocked()["bufferingPaused"])

            val resumed = h.coord.resolveResumeLocked(remoteAction = "play", activePlayLoop = false)
            assertTrue(resumed.remoteHandled)
            assertTrue(resumed.launchPlan is DualSlotPlaybackCoordinator.CrossfadePlan.LaunchBuffered)
            assertFalse(h.coord.bufferingPaused)
        }
    }

    @Test
    fun serviceSnapshotStaysActiveOnlyForContinuousRadioBgJob() {
        val activeBg = MusicServiceSnapshotPolicy.resolve(
            title = "lofi_piano",
            playerState = "idle",
            positionMs = 0L,
            durationMs = 0L,
            backgroundJobActive = true,
        )
        assertEquals("generating", activeBg.state)

        val pausedBg = MusicServiceSnapshotPolicy.resolve(
            title = "lofi_piano",
            playerState = "idle",
            positionMs = 0L,
            durationMs = 0L,
            bufferingPaused = true,
            backgroundJobActive = true,
        )
        assertEquals("paused", pausedBg.state)

        val stoppedBg = MusicServiceSnapshotPolicy.resolve(
            title = "lofi_piano",
            playerState = "idle",
            positionMs = 0L,
            durationMs = 0L,
            backgroundJobActive = false,
        )
        assertEquals("idle", stoppedBg.state)
        assertFalse(stoppedBg.isActive)
    }

    @Test
    fun thermalEscalationMarksCriticalAndClearsOnRecovery() {
        val h = Harness()
        synchronized(h.lock) {
            val crit = h.coord.handleThermalStateChangedLocked(MusicThermalPolicy.STATUS_CRITICAL, 470)
            assertFalse(crit.ignored)
            assertTrue(crit.isCritical)
            assertEquals("critical", crit.levelName)
            assertEquals("critical", h.coord.buildStateSnapshotLocked()["thermalLevel"])

            val rec = h.coord.handleThermalStateChangedLocked(MusicThermalPolicy.STATUS_NONE, 360)
            assertFalse(rec.ignored)
            assertFalse(rec.isCritical)
            assertEquals("normal", rec.levelName)
        }
    }

    @Test
    fun abortPlaybackFailureInvalidatesGenerationAndClearsStagedReplay() {
        val h = Harness()
        synchronized(h.lock) {
            val pg = h.genGuard.nextPlayback()
            val prg = h.producerGen.incrementAndGet()
            val fg = h.makeFgHandle("seg_fail", pg, prg)
            h.coord.activeForegroundHandle = fg
            h.coord.state = "generating"
            val res = h.coord.beginStageLocalNextLocked("lofi_piano")!!
            assertTrue(h.coord.commitStagedReplayLocked(res, h.makeBuffered("seg_b"), "cached", TrackTransitionStyle.ALBUM_BREATHING_GAP))

            val staleAttempt = h.coord.abortPlaybackFailureLocked(pg + 1L, "STALE_ERR")
            assertNull(staleAttempt)
            assertEquals("generating", h.coord.state)

            val errGen = h.coord.abortPlaybackFailureLocked(pg, "BOOM", fg.segment, prg, requireStreamingMatch = true)
            assertTrue(errGen != null && errGen > pg)
            assertEquals("error", h.coord.state)
            assertEquals("BOOM", h.coord.lastError)
            assertFalse(h.coord.hasEligibleStagedReplayLocked())
            assertTrue(fg.isCancelled)
        }
    }

    @Test
    fun buildStateSnapshotOmitsDeletedDualSlotAndRollingKeys() {
        val h = Harness()
        val snap = synchronized(h.lock) { h.coord.buildStateSnapshotLocked() }
        for (removed in listOf(
            "bufferedNext",
            "bufferedMs",
            "prebufferSegmentId",
            "prebufferStage",
            "prebufferStageCurrent",
            "prebufferStageTotal",
            "promotedBuffering",
            "rollingSessionId",
            "rollingAccumulatedMs",
            "rollingSegmentIndex",
        )) {
            assertFalse("Snapshot must not contain deleted key: $removed", snap.containsKey(removed))
        }
        assertEquals("idle", MusicNowPlayingSnapshot().state)
    }
}
