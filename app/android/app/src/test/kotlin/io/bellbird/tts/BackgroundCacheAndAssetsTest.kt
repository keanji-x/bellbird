package io.bellbird.tts

import io.bellbird.tts.music.BackgroundCacheJobState
import io.bellbird.tts.music.BackgroundJobEvent
import io.bellbird.tts.music.MusicFavoritesStore
import io.bellbird.tts.music.MusicSessionCache
import io.bellbird.tts.music.MusicWarmupCoordinator
import io.bellbird.tts.music.StereoCrossfadeMixer
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.nio.file.Files
import java.util.concurrent.atomic.AtomicBoolean

class BackgroundCacheAndAssetsTest {
    private fun pcmMs(ms: Int, v: Byte = 7): ByteArray =
        ByteArray((StereoCrossfadeMixer.SAMPLE_RATE * ms / 1000) * StereoCrossfadeMixer.FRAME_BYTES) { v }

    @Test
    fun jobState_epochFencingOrderedEventsAndNonBlockingCommit() {
        val events = ArrayList<BackgroundJobEvent>()
        val state = BackgroundCacheJobState { synchronized(events) { events.add(it) } }
        // R9: negative epoch rejected even at currentEpoch == 0.
        val (negRej, _) = state.tryStart("jneg", "seg_n", "p", 0L, sessionEpoch = -1L)
        assertEquals("INVALID_REQUEST", (negRej as BackgroundCacheJobState.StartResult.Rejected).code)
        assertEquals("stale_epoch", events.last().reason)
        // Unqualified cancel does NOT bump currentEpoch.
        assertFalse(state.cancel().cancelled)
        assertEquals(0L, state.currentEpoch())

        // R5: strictly ordered events emitted under lock; generating never follows cancel.
        val (r0, _) = state.tryStart("j0", "seg_0", "p", 1L, sessionEpoch = 0L)
        val j0 = (r0 as BackgroundCacheJobState.StartResult.Accepted).job
        assertEquals("seg_0", state.activeSegmentId())
        assertTrue(state.markGenerating(j0.token))
        assertTrue(state.cancel(reason = "stopped").cancelled)
        assertNull(state.activeSegmentId())
        assertFalse(state.markGenerating(j0.token))
        assertEquals(listOf("warming", "generating", "cancelled"), events.takeLast(3).map { it.state })
        assertFalse(state.claimTerminal(j0, "cached", cacheCommitted = true))

        // Explicit epoch advances fence; supersede emits once; tokens increase monotonically.
        val (r1, _) = state.tryStart("j1", "seg_1", "p", 2L, sessionEpoch = 2L)
        val j1 = (r1 as BackgroundCacheJobState.StartResult.Accepted).job
        val (r2, prev) = state.tryStart("j2", "seg_2", "p", 3L, sessionEpoch = 3L)
        val acc2 = (r2 as BackgroundCacheJobState.StartResult.Accepted).job
        assertEquals(j1.token, prev?.token)
        assertTrue(acc2.token > j1.token)
        assertEquals("superseded", events[events.size - 2].reason)
        assertFalse(state.claimTerminal(j1, "cached", cacheCommitted = true))

        for ((badEpoch, expectedCode) in listOf(0L to "STALE_EPOCH", -1L to "INVALID_REQUEST", 2L to "STALE_EPOCH")) {
            val (rej, _) = state.tryStart("jbad", "seg_b", "p", 4L, sessionEpoch = badEpoch)
            assertEquals(expectedCode, (rej as BackgroundCacheJobState.StartResult.Rejected).code)
            assertEquals("stale_epoch", events.last().reason)
        }
        assertFalse(state.cancel(jobId = "other").cancelled)
        assertTrue(state.cancel(jobId = "other", minSessionEpoch = 4L).cancelled)
        assertEquals(4L, state.currentEpoch())

        // R12: tryClaimFinalCommit detaches activeJob atomically so cancel() never blocks or conflicts.
        val (rc, _) = state.tryStart("jc", "seg_c", "p", 9L, sessionEpoch = 5L)
        val jc = (rc as BackgroundCacheJobState.StartResult.Accepted).job
        assertTrue(state.tryClaimFinalCommit(jc.token))
        assertNull(state.activeSegmentId())
        assertFalse(state.cancel(jobId = "jc", reason = "stopped").cancelled)
        assertTrue(state.emitFinalAfterCommit(jc, "cached", cacheCommitted = true, producedMs = 1234L))
        assertFalse(state.emitFinalAfterCommit(jc, "failed", error = "dup"))
        assertEquals("cached", events.last().state)
        assertFalse(state.tryClaimFinalCommit(jc.token))

        // R12: cancel winning before tryClaimFinalCommit rejects commit.
        val (rd, _) = state.tryStart("jd", "seg_d", "p", 10L, sessionEpoch = 6L)
        val jd = (rd as BackgroundCacheJobState.StartResult.Accepted).job
        assertTrue(state.cancel(jobId = "jd", reason = "stopped").cancelled)
        assertFalse(state.tryClaimFinalCommit(jd.token))

        // R13: pre-commit write failure (finalClaimed=false, still current) emits failed/cache_write_failed, not cancelled.
        val (re, _) = state.tryStart("je", "seg_e", "p", 11L, sessionEpoch = 7L)
        val je = (re as BackgroundCacheJobState.StartResult.Accepted).job
        assertTrue(state.finishWriteResult(je, finalClaimed = false, producedMs = null))
        assertNull(state.activeSegmentId())
        assertEquals("failed", events.last().state)
        assertEquals("cache_write_failed", events.last().reason)
    }

    @Test
    fun warmup_cancelOnAbortFalseNeverCancelsNewerWarmup() {
        val coord = MusicWarmupCoordinator(Any())
        val cancelled = AtomicBoolean(false)
        val ticket = coord.tryBegin("{}", "new_preset", 1L, { true }, { cancelled.set(true) })!!
        val res = coord.awaitOrCancelForStartResult("other_preset", shouldAbort = { true }, cancelOnAbort = false)
        assertEquals(MusicWarmupCoordinator.WarmupJoinResult.ABORTED, res)
        assertFalse(cancelled.get())
        coord.finish(ticket, succeeded = false)
    }

    @Test
    fun sessionCache_pinningBoundsRollbackCursorAndFavoriteRetention() {
        val dir = Files.createTempDirectory("bb_bg_assets").toFile()
        val favDir = Files.createTempDirectory("bb_bg_favs").toFile()
        val cap6Dir = Files.createTempDirectory("bb_cap6").toFile()
        val tinyDir = Files.createTempDirectory("bb_tiny").toFile()
        try {
            val pcm = pcmMs(100)
            val favs = MusicFavoritesStore(favDir)
            var failSessionRename = false
            val cache = MusicSessionCache(
                rootDir = dir, maxTracks = 4, maxTotalBytes = 500_000L, minDurationMs = 10_000L,
                renameFile = { src, dst ->
                    if (failSessionRename && dst.name == MusicSessionCache.SESSION_FILE_NAME) false
                    else src.renameTo(dst)
                },
            )
            // R8: recordProducedAsset bypasses 10s gate, pins, and leaves resume cursor null.
            assertNotNull(cache.recordProducedAsset(pcm, "A1", "p", 1L, 84, "c", id = "a1"))
            assertNull(cache.loadHistory().lastTrackId)
            assertTrue(cache.isPinned("a1") && cache.hasValidAsset("a1"))
            assertFalse(cache.removeTrackIfUnpinned("a1")) // R7: atomic pin guard.

            // R8: deleting played resume cursor clears cursor even across fresh cache instance (restart).
            assertNotNull(cache.recordTrack(pcmMs(100), "Played", "p", 2L, 84, "c", id = "played", enforceMinDuration = false))
            assertEquals("played", cache.loadHistory().lastTrackId)
            val restarted = MusicSessionCache(dir, maxTracks = 4, maxTotalBytes = 500_000L, minDurationMs = 10_000L)
            assertTrue(restarted.removeTrack("played"))
            assertNull(restarted.loadHistory().lastTrackId)

            // shouldCommit = false aborts before overwriting existing asset or mutating pins.
            val origBytes = dir.resolve("a1.wav").readBytes()
            assertNull(cache.recordProducedAsset(pcmMs(100, 99), "A1x", "p", 9L, 84, "c", id = "a1", shouldCommit = { false }))
            assertTrue(origBytes.contentEquals(dir.resolve("a1.wav").readBytes()) && cache.isPinned("a1"))

            // promoteToFavorite keeps pinned cached WAV intact; removeTrack failure preserves pin.
            assertNotNull(cache.promoteToFavorite("a1", favs))
            assertTrue(cache.hasValidAsset("a1") && cache.isPinned("a1"))
            failSessionRename = true
            assertFalse(cache.removeTrack("a1"))
            failSessionRename = false
            assertTrue(cache.isPinned("a1"))

            // Unpinned write rejected when all maxTracks slots are pinned; pinned write evicts oldest FIFO.
            for (i in 2..4) {
                assertNotNull(cache.recordProducedAsset(pcm, "A$i", "p", i.toLong(), 84, "c", id = "a$i", pin = false))
                assertTrue(cache.pinAsset("a$i"))
            }
            assertNull(cache.recordProducedAsset(pcm, "A5", "p", 5L, 84, "c", id = "a5", pin = false))
            assertNotNull(cache.recordProducedAsset(pcm, "A5", "p", 5L, 84, "c", id = "a5", pin = true))
            assertEquals(4, cache.pinnedIdsSnapshot().size)
            assertFalse(cache.isPinned("a1"))

            // pinAsset enforces MAX_PINNED_ASSETS (6) when maxTracks > 6.
            val cap6 = MusicSessionCache(cap6Dir, maxTracks = 8, maxTotalBytes = 500_000L, minDurationMs = 0L)
            for (i in 1..7) {
                assertNotNull(cap6.recordProducedAsset(pcm, "P$i", "p", i.toLong(), 84, "c", id = "p$i", pin = false))
                assertTrue(cap6.pinAsset("p$i"))
            }
            assertEquals(MusicSessionCache.MAX_PINNED_ASSETS, cap6.pinnedIdsSnapshot().size)
            assertFalse(cap6.isPinned("p1"))

            // hasValidAsset rejects unsafe ID, corrupt WAV, and symlink; strict maxTotalBytes rejects oversized first item.
            assertFalse(cache.hasValidAsset("../evil"))
            dir.resolve("bad.wav").writeBytes(byteArrayOf(1, 2, 3))
            assertFalse(cache.hasValidAsset("bad"))
            Files.createSymbolicLink(dir.resolve("sym.wav").toPath(), dir.resolve("a2.wav").toPath())
            assertFalse(cache.hasValidAsset("sym"))
            val tiny = MusicSessionCache(tinyDir, maxTracks = 4, maxTotalBytes = 100L, minDurationMs = 0L)
            assertNull(tiny.recordProducedAsset(pcm, "Big", "p", 1L, 84, "c", id = "big"))
        } finally {
            listOf(dir, favDir, cap6Dir, tinyDir).forEach { it.deleteRecursively() }
        }
    }

    @Test
    fun jobState_emitsRealStageProgressFields() {
        val events = ArrayList<BackgroundJobEvent>()
        val state = BackgroundCacheJobState { synchronized(events) { events.add(it) } }
        val (accepted, _) = state.tryStart("jp", "seg_p", "lofi", 1L, sessionEpoch = 1L)
        val job = (accepted as BackgroundCacheJobState.StartResult.Accepted).job
        assertTrue(state.markGenerating(job.token))
        assertEquals("encoding_text", events.last().stage)
        assertTrue(state.updateProgress(job.token, "rendering_flow", 7L, 18L))
        val map = events.last().toMap()
        assertEquals("generating", map["productionJobState"])
        assertEquals("rendering_flow", map["stage"])
        assertEquals(7L, map["stageCurrent"])
        assertEquals(18L, map["stageTotal"])
        assertTrue(state.cancel(reason = "done").cancelled)
        assertFalse(state.updateProgress(job.token, "decoding_audio", 1L, 4L))
    }
}
