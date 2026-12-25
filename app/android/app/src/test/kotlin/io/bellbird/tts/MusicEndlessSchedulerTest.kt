package io.bellbird.tts

import io.bellbird.tts.music.ActiveStreamSlot
import io.bellbird.tts.music.BufferedMusicSegment
import io.bellbird.tts.music.DualSlotPlaybackCoordinator
import io.bellbird.tts.music.MusicFavoritesStore
import io.bellbird.tts.music.MusicGenerationGuard
import io.bellbird.tts.music.MusicPrebufferThermalGate
import io.bellbird.tts.music.MusicSessionCache
import io.bellbird.tts.music.MusicThermalPolicy
import io.bellbird.tts.music.NativeCancelTokenSlot
import io.bellbird.tts.music.PauseCrossfadeSignal
import io.bellbird.tts.music.PrebufferTaskState
import io.bellbird.tts.music.StereoCrossfadeMixer
import io.bellbird.tts.music.StereoWavWriter
import io.bellbird.tts.music.StreamProducerHandle
import io.bellbird.tts.music.StreamingExitAction
import io.bellbird.tts.music.StreamingMusicSegment
import io.bellbird.tts.music.TrackTransitionStyle
import io.bellbird.tts.music.canonicalTrackId
import io.bellbird.tts.music.resolveStreamingLoopExit
import io.bellbird.tts.music.resolveTrackTransitionStyle
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertSame
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.nio.file.Files
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong

class MusicEndlessSchedulerTest {
    private class Harness {
        val lock = Any()
        val genGuard = MusicGenerationGuard()
        val producerGen = AtomicLong(0L)
        val livenessSeq = AtomicLong(0L)
        val pauseSignal = PauseCrossfadeSignal()
        val thermalGate = MusicPrebufferThermalGate()
        val destroyed = AtomicBoolean(false)
        var clockMs = 1_000L
        val coord = DualSlotPlaybackCoordinator(
            stateLock = lock,
            genGuard = genGuard,
            producerGen = producerGen,
            livenessTransitionSeq = livenessSeq,
            pauseSignal = pauseSignal,
            thermalGate = thermalGate,
            destroyed = destroyed,
            nowMs = { clockMs },
        )

        fun makeBuffered(
            id: String = "replay_1",
            presetId: String = "lofi_piano",
            ms: Int = 200,
            sourceKind: String = "cached",
            style: TrackTransitionStyle = TrackTransitionStyle.HARMONIC_SOFT_BLEND,
        ): BufferedMusicSegment {
            val bytes = ms * (StereoCrossfadeMixer.SAMPLE_RATE / 1000) * StereoCrossfadeMixer.FRAME_BYTES
            return BufferedMusicSegment(
                segmentId = id,
                presetId = presetId,
                seed = 7L,
                pcm = ByteArray(bytes),
                sourceKind = sourceKind,
                preferredTransitionStyle = style,
            )
        }

        fun makePrebufferHandle(segmentId: String = "fresh_next"): StreamProducerHandle {
            val (pg, bg) = genGuard.nextPrebuffer()
            val task = PrebufferTaskState(pg, bg, segmentId)
            val seg = StreamingMusicSegment(segmentId, "lofi_piano", 99L, estimatedDurationMs = 29_440L)
            return StreamProducerHandle(
                segment = seg,
                tokenSlot = NativeCancelTokenSlot({}, {}),
                streamSlot = ActiveStreamSlot({}),
                initialPlayGen = pg,
                initialProducerGen = 0L,
                initialPrebufferGen = bg,
                prebufferTask = task,
                isBackgroundInitial = true,
            )
        }
    }

    private fun makeStereoPcmMs(ms: Int): ByteArray {
        val frames = StereoCrossfadeMixer.SAMPLE_RATE.toLong() * ms / 1000L
        return ByteArray((frames * StereoCrossfadeMixer.FRAME_BYTES).toInt())
    }

    @Test
    fun stageGenRejectsOutOfOrderCommitAndPresetMismatchAndExplicitStop() {
        val h = Harness()
        val res1 = synchronized(h.lock) {
            h.genGuard.nextPlayback()
            h.coord.activePresetId = "lofi_piano"
            h.coord.explicitlyStopped = false
            h.coord.beginStageLocalNextLocked("lofi_piano")!!
        }
        val res2 = synchronized(h.lock) {
            h.coord.beginStageLocalNextLocked("lofi_piano")!!
        }
        assertTrue(res2.stageGen > res1.stageGen)

        synchronized(h.lock) {
            // Stale res1 MUST be rejected.
            assertFalse(
                h.coord.commitStagedReplayLocked(
                    reservation = res1,
                    segment = h.makeBuffered("old"),
                    source = "cached",
                    transitionStyle = TrackTransitionStyle.HARMONIC_SOFT_BLEND,
                ),
            )
            // Current res2 commits cleanly.
            assertTrue(
                h.coord.commitStagedReplayLocked(
                    reservation = res2,
                    segment = h.makeBuffered("new"),
                    source = "favorite",
                    transitionStyle = TrackTransitionStyle.ALBUM_BREATHING_GAP,
                ),
            )
            assertEquals("new", h.coord.stagedReplayNext?.segment?.segmentId)
            assertEquals("favorite", h.coord.stagedReplayNext?.source)
        }

        // Preset switch rejects stale reservation.
        val res3 = synchronized(h.lock) {
            h.coord.beginStageLocalNextLocked("lofi_piano")!!
        }
        synchronized(h.lock) {
            h.coord.activePresetId = "rainy_jazz"
            assertFalse(
                h.coord.commitStagedReplayLocked(
                    reservation = res3,
                    segment = h.makeBuffered("wrong_preset", presetId = "lofi_piano"),
                    source = "cached",
                    transitionStyle = TrackTransitionStyle.ALBUM_BREATHING_GAP,
                ),
            )
            assertNull(h.coord.stagedReplayNext)
        }

        // clearStagedReplayLocked invalidates in-flight reservation.
        val res4 = synchronized(h.lock) {
            h.coord.activePresetId = "lofi_piano"
            h.coord.beginStageLocalNextLocked("lofi_piano")!!
        }
        synchronized(h.lock) {
            h.coord.clearStagedReplayLocked()
            assertFalse(
                h.coord.commitStagedReplayLocked(
                    reservation = res4,
                    segment = h.makeBuffered("after_stop"),
                    source = "cached",
                    transitionStyle = TrackTransitionStyle.ALBUM_BREATHING_GAP,
                ),
            )
        }

        // abortPlaybackFailureLocked clears staged replay as well.
        val res5 = synchronized(h.lock) {
            h.coord.beginStageLocalNextLocked("lofi_piano")!!
        }
        synchronized(h.lock) {
            assertTrue(
                h.coord.commitStagedReplayLocked(
                    reservation = res5,
                    segment = h.makeBuffered("before_abort"),
                    source = "cached",
                    transitionStyle = TrackTransitionStyle.ALBUM_BREATHING_GAP,
                ),
            )
            val pg = h.genGuard.currentPlayback()
            h.coord.abortPlaybackFailureLocked(myPlayGen = pg, errorCode = "BOOM")
            assertNull(h.coord.stagedReplayNext)
        }
    }

    @Test
    fun eofPrefersBufferedNextElsePopsStagedReplayWithoutCancellingInFlightFresh() {
        val h = Harness()
        val pg = synchronized(h.lock) { h.genGuard.nextPlayback() }
        val fgSeg = StreamingMusicSegment("fg_1", "lofi_piano", 1L, estimatedDurationMs = 29_440L)
        val fgHandle = StreamProducerHandle(
            segment = fgSeg,
            tokenSlot = NativeCancelTokenSlot({}, {}),
            streamSlot = ActiveStreamSlot({}),
            initialPlayGen = pg,
            initialProducerGen = h.producerGen.incrementAndGet(),
            isBackgroundInitial = false,
        )
        val inFlightFresh = h.makePrebufferHandle("fresh_2")
        val replaySeg = h.makeBuffered("replay_1", sourceKind = "favorite")

        synchronized(h.lock) {
            h.coord.activeForegroundHandle = fgHandle
            h.coord.activePrebufferHandle = inFlightFresh
            h.coord.prebufferInFlight = true
            h.coord.activePresetId = "lofi_piano"
            val r = h.coord.beginStageLocalNextLocked("lofi_piano")!!
            assertTrue(
                h.coord.commitStagedReplayLocked(
                    reservation = r,
                    segment = replaySeg,
                    source = "favorite",
                    transitionStyle = TrackTransitionStyle.ALBUM_BREATHING_GAP,
                ),
            )
        }

        // Case 1: Fresh NOT ready -> EOF pops stagedReplayNext AND preserves activePrebufferHandle!
        val action1 = resolveStreamingLoopExit(
            lock = h.lock,
            destroyed = h.destroyed::get,
            genGuard = h.genGuard,
            expectedPlayGen = pg,
            expectedSeg = fgSeg,
            currentSeg = { h.coord.activeForegroundHandle?.segment },
            streamErrorCode = null,
            pauseSignal = h.pauseSignal,
            takeBufferedNext = { h.coord.bufferedNext },
            takeStreamingHandoff = { null },
            takeStagedReplay = { h.coord.popStagedReplayForEofGapFillLocked() },
            tryEagerPromoteToBuffering = { h.coord.tryEagerPromoteToBufferingLocked() },
            onEmitIdle = {},
        )
        assertTrue(action1 is StreamingExitAction.HandOffToBuffered)
        assertEquals("replay_1", (action1 as StreamingExitAction.HandOffToBuffered).segment.segmentId)
        synchronized(h.lock) {
            assertSame(inFlightFresh, h.coord.activePrebufferHandle)
            assertFalse(inFlightFresh.isCancelled)
            assertTrue(h.coord.prebufferInFlight)
            assertNull(h.coord.stagedReplayNext)
        }

        // Case 2: Fresh bufferedNext IS ready -> Fresh wins over staged replay and releases staged copy.
        val freshBuf = h.makeBuffered("fresh_ready", sourceKind = "fresh")
        synchronized(h.lock) {
            val r = h.coord.beginStageLocalNextLocked("lofi_piano")!!
            assertTrue(
                h.coord.commitStagedReplayLocked(
                    reservation = r,
                    segment = h.makeBuffered("replay_unused"),
                    source = "cached",
                    transitionStyle = TrackTransitionStyle.HARMONIC_SOFT_BLEND,
                ),
            )
            h.coord.bufferedNext = freshBuf
            assertNull(h.coord.popStagedReplayForEofGapFillLocked())
            assertNull(h.coord.stagedReplayNext)
        }
    }

    @Test
    fun rollingModeAllowsStagedReplayUnderNormalAndCriticalThermal() {
        val h = Harness()
        synchronized(h.lock) {
            h.genGuard.nextPlayback()
            h.coord.activePresetId = "lofi_piano"
            h.coord.beginRollingOrResetLocked("roll_1")
            // P1 #3: Decoupled async queue allows local WAV staging even in rolling mode.
            val normalRes = h.coord.beginStageLocalNextLocked("lofi_piano")
            assertNotNull(normalRes)
            assertTrue(
                h.coord.commitStagedReplayLocked(
                    reservation = normalRes!!,
                    segment = h.makeBuffered("normal_roll_stage"),
                    source = "cached",
                    transitionStyle = TrackTransitionStyle.ALBUM_BREATHING_GAP,
                ),
            )
            assertTrue(h.coord.hasEligibleStagedReplayLocked())
            assertEquals("normal_roll_stage", h.coord.popStagedReplayForEofGapFillLocked()?.segmentId)

            // Critical thermal also continues to allow local replay rescue.
            h.coord.handleThermalStateChangedLocked(
                osStatus = MusicThermalPolicy.STATUS_CRITICAL,
                batteryTenthsC = 470,
            )
            val res = h.coord.beginStageLocalNextLocked("lofi_piano")
            assertNotNull(res)
            assertTrue(
                h.coord.commitStagedReplayLocked(
                    reservation = res!!,
                    segment = h.makeBuffered("critical_rescue"),
                    source = "favorite",
                    transitionStyle = TrackTransitionStyle.ALBUM_BREATHING_GAP,
                ),
            )
            assertEquals("critical_rescue", h.coord.popStagedReplayForEofGapFillLocked()?.segmentId)
        }
    }

    @Test
    fun sessionCacheEnforcesDurationGate24TrackCapEarlySkipEvictionAndWriteBeforeDelete() {
        val cacheRoot = Files.createTempDirectory("bellbird_hears_cache").toFile()
        val favRoot = Files.createTempDirectory("bellbird_hears_fav").toFile()
        try {
            val cache = MusicSessionCache(cacheRoot)
            val favorites = MusicFavoritesStore(favRoot)

            // Short clips (< 10s) MUST be rejected.
            val shortPcm = makeStereoPcmMs(9_500)
            assertNull(
                cache.recordTrack(shortPcm, "Short", "lofi_piano", 1L, 84, "cap", id = "seg_short"),
            )
            assertFalse(File(cacheRoot, "seg_short.wav").exists())

            // Full clips (>= 10s) accepted; test with tiny synthetic cap via custom cache instance.
            val smallCapRoot = Files.createTempDirectory("bellbird_hears_cap").toFile()
            try {
                val capCache = MusicSessionCache(smallCapRoot, maxTracks = 3, minDurationMs = 0L)
                val tinyPcm = makeStereoPcmMs(100)
                capCache.recordTrack(tinyPcm, "T1", "lofi_piano", 1L, 84, "cap", id = "t1", createdAtMs = 100L)
                capCache.recordTrack(tinyPcm, "T2", "lofi_piano", 2L, 84, "cap", id = "t2", createdAtMs = 200L)
                capCache.recordTrack(tinyPcm, "T3", "lofi_piano", 3L, 84, "cap", id = "t3", createdAtMs = 300L)
                // Mark t3 (newest!) as early_skip -> t3 must be evicted BEFORE older t1/t2!
                assertTrue(capCache.recordFeedback("t3", "early_skip", nowMs = 350L))
                capCache.recordTrack(tinyPcm, "T4", "lofi_piano", 4L, 84, "cap", id = "t4", createdAtMs = 400L)
                val keptIds = capCache.loadHistory().tracks.map { it.id }.toSet()
                assertEquals(setOf("t1", "t2", "t4"), keptIds)
                assertFalse(File(smallCapRoot, "t3.wav").exists())

                // Write-before-delete on promoteToFavorite: favorite persists AND duplicate cache WAV is removed.
                val fav = capCache.promoteToFavorite("t1", favorites)
                assertNotNull(fav)
                assertEquals(1, favorites.listFavorites().size)
                assertNull(capCache.trackMeta("t1"))
                assertFalse(File(smallCapRoot, "t1.wav").exists())
                assertEquals(canonicalTrackId("lofi_piano", 1L, null), fav!!.canonicalId)
            } finally {
                smallCapRoot.deleteRecursively()
            }

            // Default MAX_CACHED_TRACKS constant is 24.
            assertEquals(24, MusicSessionCache.MAX_CACHED_TRACKS)
            assertEquals(10_000L, MusicSessionCache.MIN_CACHED_DURATION_MS)
            assertEquals(24L * 1024L * 1024L, MusicSessionCache.MAX_STAGED_WAV_BYTES)
        } finally {
            cacheRoot.deleteRecursively()
            favRoot.deleteRecursively()
        }
    }

    @Test
    fun boundedWavLoaderRejectsOversizedSymlinkAndMisalignedFiles() {
        val root = Files.createTempDirectory("bellbird_hears_bounds").toFile()
        try {
            val cache = MusicSessionCache(root, minDurationMs = 0L)
            val pcm = makeStereoPcmMs(100)
            assertNotNull(cache.recordTrack(pcm, "Ok", "lofi_piano", 1L, 84, "c", id = "ok_1"))
            assertNotNull(cache.loadTrackPcmBounded("ok_1", maxBytes = 1024L * 1024L))
            // Oversized limit rejects cleanly.
            assertNull(cache.loadTrackPcmBounded("ok_1", maxBytes = 100L))
            // Unsafe ID rejected.
            assertNull(cache.loadTrackPcmBounded("../evil"))

            // Symlink rejected.
            val target = File(root, "ok_1.wav")
            val link = File(root, "sym_1.wav")
            Files.createSymbolicLink(link.toPath(), target.toPath())
            assertFalse(MusicSessionCache.isValidWavFile(link))

            // Misaligned payload rejected.
            val badWav = File(root, "bad_align.wav")
            val unalignedData = ByteArray(101)
            badWav.outputStream().use { out ->
                out.write(StereoWavWriter.wavHeader(100))
                out.write(unalignedData)
            }
            assertFalse(MusicSessionCache.isValidWavFile(badWav))
        } finally {
            root.deleteRecursively()
        }
    }

    @Test
    fun resolveTrackTransitionStyleHonorsHarmonicSoftBlendOnlyForNonManualNonRolling() {
        assertEquals(
            TrackTransitionStyle.HARMONIC_SOFT_BLEND,
            resolveTrackTransitionStyle(
                manualSkip = false,
                fromRollingSessionId = "",
                toHasRollingReference = false,
                toRollingSessionId = "",
                preferredStyle = TrackTransitionStyle.HARMONIC_SOFT_BLEND,
            ),
        )
        assertEquals(
            TrackTransitionStyle.MANUAL_SKIP_CROSSFADE,
            resolveTrackTransitionStyle(
                manualSkip = true,
                fromRollingSessionId = "",
                toHasRollingReference = false,
                toRollingSessionId = "",
                preferredStyle = TrackTransitionStyle.HARMONIC_SOFT_BLEND,
            ),
        )
        assertEquals(
            TrackTransitionStyle.ROLLING_SHORT_SPLICE,
            resolveTrackTransitionStyle(
                manualSkip = false,
                fromRollingSessionId = "roll_1",
                toHasRollingReference = true,
                toRollingSessionId = "roll_1",
                preferredStyle = TrackTransitionStyle.HARMONIC_SOFT_BLEND,
            ),
        )
    }

    @Test
    fun legacySessionJsonWithoutNewFieldsLoadsWithSafeDefaults() {
        val root = Files.createTempDirectory("bellbird_hears_legacy").toFile()
        try {
            val wavFile = File(root, "legacy_1.wav")
            val pcm = makeStereoPcmMs(100)
            wavFile.outputStream().use { StereoWavWriter.writeTo(it, pcm) }
            File(root, MusicSessionCache.SESSION_FILE_NAME).writeText(
                """{"lastTrackId":"legacy_1","lastPositionMs":50,"tracks":[{"id":"legacy_1","title":"Old","presetId":"lofi_piano","seed":42,"bpm":84,"caption":"old","durationMs":100,"sizeBytes":${wavFile.length()},"createdAtMs":1000}]}""",
            )
            val loaded = MusicSessionCache(root, minDurationMs = 0L).loadHistory()
            assertEquals(1, loaded.tracks.size)
            val t = loaded.tracks.single()
            assertFalse(t.isVocal)
            assertEquals("", t.keyscale)
            assertEquals(canonicalTrackId("lofi_piano", 42L, null), t.canonicalId)
            assertEquals(0, t.stats.completeCount)
            assertEquals(0, t.stats.earlySkipCount)
        } finally {
            root.deleteRecursively()
        }
    }

    @Test
    fun p1_4_seekInterruptRestoresLocalReplayOnlyToStagedSlotAndNeverPollutesBufferedNext() {
        val h = Harness()
        synchronized(h.lock) {
            h.genGuard.nextPlayback()
            h.coord.activePresetId = "lofi_piano"
            val r1 = h.coord.beginStageLocalNextLocked("lofi_piano")!!
            assertTrue(
                h.coord.commitStagedReplayLocked(
                    reservation = r1,
                    segment = h.makeBuffered("replay_r1", sourceKind = "cached"),
                    source = "cached",
                    transitionStyle = TrackTransitionStyle.HARMONIC_SOFT_BLEND,
                ),
            )
            val popped = h.coord.popStagedReplayForEofGapFillLocked()!!
            assertTrue(popped.isLocalReplay)
            assertEquals(r1.stageGen, popped.originStageGen)
            assertNull(h.coord.stagedReplayNext)
            assertEquals("replay_r1", h.coord.pendingReplayHandoffSegmentId)

            // No newer stage/stop occurred -> restores back to stagedReplayNext (NOT bufferedNext).
            assertTrue(h.coord.restoreStagedReplayLocked(popped))
            assertNull(h.coord.bufferedNext)
            assertEquals("replay_r1", h.coord.stagedReplayNext?.segment?.segmentId)

            // If a newer stageGen invalidated popped segment -> safely discards!
            val popped2 = h.coord.popStagedReplayForEofGapFillLocked()!!
            h.coord.clearStagedReplayLocked()
            assertFalse(h.coord.restoreStagedReplayLocked(popped2))
            assertNull(h.coord.bufferedNext)
            assertNull(h.coord.stagedReplayNext)
        }
    }

    @Test
    fun p1_5_manualSkipUsesStagedReplayWithoutCancellingInFlightFreshPrebuffer() {
        val h = Harness()
        val pg = synchronized(h.lock) { h.genGuard.nextPlayback() }
        val inFlightFresh = h.makePrebufferHandle("fresh_inflight")
        synchronized(h.lock) {
            h.coord.activePresetId = "lofi_piano"
            h.coord.activePrebufferHandle = inFlightFresh
            h.coord.prebufferInFlight = true
            h.coord.state = "playing"
            val r = h.coord.beginStageLocalNextLocked("lofi_piano")!!
            assertTrue(
                h.coord.commitStagedReplayLocked(
                    reservation = r,
                    segment = h.makeBuffered("replay_skip", sourceKind = "favorite"),
                    source = "favorite",
                    transitionStyle = TrackTransitionStyle.ALBUM_BREATHING_GAP,
                ),
            )
            val plan = h.coord.prepareCrossfadeOrPromotionLocked(
                automatic = false,
                activePlayLoop = true,
            )
            assertEquals(DualSlotPlaybackCoordinator.CrossfadePlan.SignaledLoop, plan)
            assertTrue(h.pauseSignal.isCrossfadeRequested)
            assertSame(inFlightFresh, h.coord.activePrebufferHandle)
            assertFalse(inFlightFresh.isCancelled)
        }
    }

    @Test
    fun p1_10_sessionCacheRejectsProbePrefixAndShortPlayedDuration() {
        val root = Files.createTempDirectory("bellbird_hears_gate").toFile()
        try {
            val cache = MusicSessionCache(root)
            val fullPcm = makeStereoPcmMs(12_000)
            // Probe segment >= 10s MUST still be rejected.
            assertNull(
                cache.recordTrack(
                    pcm = fullPcm,
                    title = "Probe",
                    presetId = "lofi_piano",
                    seed = 1L,
                    bpm = 84,
                    caption = "probe",
                    id = "probe_abc123",
                    playedMs = 12_000L,
                ),
            )
            // Full 25s clip listened only 4s (< 10s and < 50%) MUST be rejected.
            val longPcm = makeStereoPcmMs(25_000)
            assertNull(
                cache.recordTrack(
                    pcm = longPcm,
                    title = "ShortListen",
                    presetId = "lofi_piano",
                    seed = 2L,
                    bpm = 84,
                    caption = "cap",
                    id = "seg_early",
                    playedMs = 4_000L,
                ),
            )
            // Listened 10.5s (>= 10s) MUST be accepted.
            assertNotNull(
                cache.recordTrack(
                    pcm = longPcm,
                    title = "GoodListen",
                    presetId = "lofi_piano",
                    seed = 3L,
                    bpm = 84,
                    caption = "cap",
                    id = "seg_good_listen",
                    playedMs = 10_500L,
                ),
            )
        } finally {
            root.deleteRecursively()
        }
    }

    @Test
    fun p2_5_canonicalTrackIdMatchesDartUtf8GoldenSample() {
        assertEquals(
            "cid_45baefc279a2404c",
            canonicalTrackId(presetId = "lofi_piano", seed = 42L, lyricId = "晚风_01"),
        )
    }

    @Test
    fun p2_2_readyStreamingPrebufferReleasesStagedReplayHeapCopy() {
        val h = Harness()
        val pg = synchronized(h.lock) { h.genGuard.nextPlayback() }
        val bg = h.makePrebufferHandle("fresh_stream")
        bg.npuReleased = true
        bg.startGateOpened = true
        bg.segment.append(ByteArray(4096))
        synchronized(h.lock) {
            h.coord.activePresetId = "lofi_piano"
            h.coord.activePrebufferHandle = bg
            val r = h.coord.beginStageLocalNextLocked("lofi_piano")!!
            assertTrue(
                h.coord.commitStagedReplayLocked(
                    reservation = r,
                    segment = h.makeBuffered("replay_drop"),
                    source = "cached",
                    transitionStyle = TrackTransitionStyle.HARMONIC_SOFT_BLEND,
                ),
            )
            val decision = h.coord.evaluateGateEventLocked(
                handle = bg,
                openedNow = true,
                onNpuReleasedNow = true,
                eof = false,
            )
            assertEquals(DualSlotPlaybackCoordinator.GateDispatchKind.READY_IN_BG, decision.kind)
            assertNull(h.coord.stagedReplayNext)
            assertTrue(pg >= 0L)
        }
    }

    @Test
    fun r3_commitStagedReplayRejectedWhenStreamingPrebufferAlreadyReady() {
        val h = Harness()
        synchronized(h.lock) {
            h.genGuard.nextPlayback()
            h.coord.activePresetId = "lofi_piano"
            val bg = h.makePrebufferHandle("fresh_ready")
            bg.npuReleased = true
            bg.startGateOpened = true
            bg.segment.append(ByteArray(4096))
            h.coord.activePrebufferHandle = bg
            assertEquals(
                DualSlotPlaybackCoordinator.GateDispatchKind.READY_IN_BG,
                h.coord.evaluateGateEventLocked(
                    handle = bg,
                    openedNow = true,
                    onNpuReleasedNow = true,
                    eof = false,
                ).kind,
            )

            val r = h.coord.beginStageLocalNextLocked("lofi_piano")!!
            assertFalse(
                h.coord.commitStagedReplayLocked(
                    reservation = r,
                    segment = h.makeBuffered("late_replay"),
                    source = "cached",
                    transitionStyle = TrackTransitionStyle.HARMONIC_SOFT_BLEND,
                ),
            )
            assertNull(h.coord.stagedReplayNext)
        }
    }

    @Test
    fun r3_legacyProbeEntriesFilteredOnReadPathAndIncompleteStreamCheck() {
        val root = Files.createTempDirectory("bellbird_hears_probe_read").toFile()
        try {
            val probeWav = File(root, "probe_legacy.wav")
            val validWav = File(root, "seg_valid.wav")
            val pcm = makeStereoPcmMs(12_000)
            probeWav.outputStream().use { StereoWavWriter.writeTo(it, pcm) }
            validWav.outputStream().use { StereoWavWriter.writeTo(it, pcm) }
            File(root, MusicSessionCache.SESSION_FILE_NAME).writeText(
                """{"lastTrackId":"probe_legacy","lastPositionMs":500,"tracks":[""" +
                    """{"id":"probe_legacy","title":"Probe","presetId":"lofi_piano","seed":1,"bpm":84,"caption":"p","durationMs":12000,"sizeBytes":${probeWav.length()},"createdAtMs":1000},""" +
                    """{"id":"seg_valid","title":"Real","presetId":"lofi_piano","seed":2,"bpm":84,"caption":"r","durationMs":12000,"sizeBytes":${validWav.length()},"createdAtMs":2000}]}""",
            )
            val history = MusicSessionCache(root).loadHistory()
            assertEquals(listOf("seg_valid"), history.tracks.map { it.id })
            assertNull(history.lastTrackId)
        } finally {
            root.deleteRecursively()
        }
    }

    @Test
    fun r4_failStageLocalNextMarksFailedAndEmitsSnapshotGen() {
        val h = Harness()
        synchronized(h.lock) {
            h.genGuard.nextPlayback()
            h.coord.activePresetId = "lofi_piano"
            val r = h.coord.beginStageLocalNextLocked("lofi_piano")!!
            assertEquals("loading", h.coord.stagedReplayState)
            assertTrue(h.coord.failStageLocalNextLocked(r, failedSegmentId = "corrupt_seg_1"))
            val snap = h.coord.buildStateSnapshotLocked()
            assertEquals("failed", snap["stagedReplayState"])
            assertEquals(r.stageGen, snap["stagedReplayGen"])
            assertEquals("corrupt_seg_1", snap["stagedReplaySegmentId"])
            assertEquals("corrupt_seg_1", snap["stagedReplayTrackId"])
            assertEquals(false, snap["stagedReplayReady"])
        }
    }

    @Test
    fun r4_playbackInstanceIdIncrementsEvenForSameTrackReplay() {
        val h = Harness()
        synchronized(h.lock) {
            h.coord.activeSegmentId = "solo_1"
            h.coord.markActiveTrackMetaLocked("cached", continuousRadio = true)
            val id1 = h.coord.buildStateSnapshotLocked()["playbackInstanceId"] as Long
            h.coord.markActiveTrackMetaLocked("cached", continuousRadio = true)
            val id2 = h.coord.buildStateSnapshotLocked()["playbackInstanceId"] as Long
            assertTrue(id2 > id1)
        }
    }

    @Test
    fun r4_clearStagedReplayWithClearHandoffFalsePreservesPendingHandoff() {
        val h = Harness()
        synchronized(h.lock) {
            h.genGuard.nextPlayback()
            h.coord.activePresetId = "lofi_piano"
            val r = h.coord.beginStageLocalNextLocked("lofi_piano")!!
            assertTrue(
                h.coord.commitStagedReplayLocked(
                    reservation = r,
                    segment = h.makeBuffered("rep_1"),
                    source = "favorite",
                    transitionStyle = TrackTransitionStyle.ALBUM_BREATHING_GAP,
                ),
            )
            assertNotNull(h.coord.popStagedReplayForEofGapFillLocked())
            assertEquals("rep_1", h.coord.pendingReplayHandoffSegmentId)
            h.coord.clearStagedReplayLocked(clearHandoff = false)
            assertEquals("rep_1", h.coord.pendingReplayHandoffSegmentId)
            assertEquals("favorite", h.coord.pendingReplayHandoffSource)
        }
    }

    @Test
    fun r5_sameFreshSegmentTransitionDoesNotIncrementPlaybackInstanceId() {
        val h = Harness()
        synchronized(h.lock) {
            h.coord.activeSegmentId = "fresh_A"
            h.coord.markActiveTrackMetaLocked("fresh", continuousRadio = true)
            val idGenerating = h.coord.playbackInstanceId
            val isSameActive = h.coord.activeSegmentId == "fresh_A"
            h.coord.markActiveTrackMetaLocked(
                source = "fresh",
                continuousRadio = true,
                incrementInstance = !isSameActive,
            )
            assertEquals(idGenerating, h.coord.playbackInstanceId)

            // Transitioning to a different segment B MUST increment.
            val isSameNext = h.coord.activeSegmentId == "fresh_B"
            h.coord.activeSegmentId = "fresh_B"
            h.coord.markActiveTrackMetaLocked(
                source = "fresh",
                continuousRadio = true,
                incrementInstance = !isSameNext,
            )
            assertTrue(h.coord.playbackInstanceId > idGenerating)
        }
    }

    @Test
    fun r5_bufferedFreshArchivesAt12sAndRetainsCursorBeforeStop() {
        val root = Files.createTempDirectory("bellbird_hears_buf_archive").toFile()
        try {
            val cache = MusicSessionCache(root)
            val pcm = makeStereoPcmMs(29_440)
            val listenedMs = 12_000L
            assertTrue(
                MusicSessionCache.meetsCacheListenGate(
                    playedMs = listenedMs,
                    durationMs = 29_440L,
                    minDurationMs = MusicSessionCache.MIN_CACHED_DURATION_MS,
                ),
            )
            val saved = cache.recordTrack(
                id = "seg_buf_fresh",
                title = "Buffered Fresh",
                presetId = "lofi_piano",
                seed = 777L,
                bpm = 84,
                caption = "piano",
                pcm = pcm,
                positionMs = listenedMs,
                updateCursor = true,
                playedMs = listenedMs,
            )
            assertNotNull(saved)
            // Simulate subsequent stop() persisting final cursor after playback gen invalidates.
            cache.updatePlaybackCursor("seg_buf_fresh", 12_500L)
            val reloaded = MusicSessionCache(root).loadHistory()
            assertEquals(listOf("seg_buf_fresh"), reloaded.tracks.map { it.id })
            assertEquals("seg_buf_fresh", reloaded.lastTrackId)
            assertEquals(12_500L, reloaded.lastPositionMs)
        } finally {
            root.deleteRecursively()
        }
    }
}
