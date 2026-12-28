package io.bellbird.tts

import io.bellbird.tts.channels.ReloadDrainOutcome
import io.bellbird.tts.channels.executeModelReloadWithDrain
import io.bellbird.tts.music.BufferedMusicSegment
import io.bellbird.tts.music.DualSlotPlaybackCoordinator
import io.bellbird.tts.music.GenerationGuardedSeekBuffer
import io.bellbird.tts.music.MusicFavoritesStore
import io.bellbird.tts.music.MusicGenerationGuard
import io.bellbird.tts.music.MusicPrebufferThermalGate
import io.bellbird.tts.music.MusicSessionCache
import io.bellbird.tts.music.MusicSessionHostController
import io.bellbird.tts.music.PauseCrossfadeSignal
import io.bellbird.tts.music.SeekablePcmBuffer
import io.bellbird.tts.music.StereoCrossfadeMixer
import io.bellbird.tts.music.StreamingMusicSegment
import io.bellbird.tts.music.bytesToDurationMs
import io.bellbird.tts.music.flushAudioTrackSafely
import io.bellbird.tts.music.runBufferedSegmentLoop
import io.bellbird.tts.music.runStreamingSegmentLoop
import io.bellbird.tts.music.stopForModelReloadUnconditionally
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertSame
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.ByteArrayOutputStream
import java.io.File
import java.nio.file.Files
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong

class MusicWave3SessionTest {
    private fun makeStereoPcm(durationMs: Int, amplitude: Short = 8000): ByteArray {
        val frames = StereoCrossfadeMixer.SAMPLE_RATE * durationMs / 1000
        val out = ByteArray(frames * StereoCrossfadeMixer.FRAME_BYTES)
        for (i in 0 until frames) {
            val sample = if ((i / 100) % 2 == 0) amplitude.toInt() else -amplitude.toInt()
            val off = i * 4
            out[off] = (sample and 0xFF).toByte()
            out[off + 1] = ((sample ushr 8) and 0xFF).toByte()
            out[off + 2] = (sample and 0xFF).toByte()
            out[off + 3] = ((sample ushr 8) and 0xFF).toByte()
        }
        return out
    }

    @Test
    fun seekableBuffer_appendSeekClampAndWaveformPeaks() {
        val capBytes = StereoCrossfadeMixer.SAMPLE_RATE * StereoCrossfadeMixer.FRAME_BYTES * 2 // 2 s
        val buf = SeekablePcmBuffer(capacityBytes = capBytes)
        val first = makeStereoPcm(500, amplitude = 2000)
        val second = makeStereoPcm(500, amplitude = 16000)
        assertEquals(first.size, buf.append(first))
        assertEquals(second.size, buf.append(second))
        assertEquals(1000L, buf.bufferedMs())

        assertEquals(0, buf.seekToMs(-500))
        val halfOffset = buf.seekToMs(500)
        assertEquals(0, halfOffset % StereoCrossfadeMixer.FRAME_BYTES)
        assertEquals(500L, bytesToDurationMs(halfOffset.toLong()))
        assertEquals(buf.bufferedBytes(), buf.seekToMs(99_999))

        val slice = ByteArray(1024)
        val read = buf.readAt(halfOffset, slice, 0, slice.size)
        assertEquals(slice.size, read)
        assertEquals(second[0], slice[0])
        assertEquals(second[1], slice[1])

        val peaks = buf.waveformPeaks(16)
        assertEquals(16, peaks.size)
        assertTrue(peaks.all { it in 0.0..1.0 })
        // Second half is louder than first half.
        assertTrue(peaks.last() > peaks.first() * 4.0)

        // Appending past capacity caps cleanly without throwing.
        val overflow = makeStereoPcm(2000, amplitude = 4000)
        val appended = buf.append(overflow)
        assertEquals(capBytes - first.size - second.size, appended)
        assertEquals(capBytes, buf.bufferedBytes())
    }

    @Test
    fun sessionCache_enforcesFiveTrackLruAndCursorPersistence() {
        val root = Files.createTempDirectory("bellbird_cache_test").toFile()
        try {
            val cache = MusicSessionCache(root, maxTracks = 5, minDurationMs = 0L)
            val pcm = makeStereoPcm(250)
            for (i in 1..6) {
                val meta = cache.recordTrack(
                    pcm = pcm,
                    title = "Track $i",
                    presetId = "lofi_piano",
                    seed = 100L + i,
                    bpm = 84,
                    caption = "warm piano",
                    id = "seg_$i",
                    createdAtMs = 1_000L + i,
                    positionMs = 100L,
                )
                assertNotNull(meta)
            }
            val history = cache.loadHistory()
            assertEquals(5, history.tracks.size)
            assertEquals("seg_6", history.tracks.first().id)
            assertEquals("seg_2", history.tracks.last().id)
            assertFalse(File(root, "seg_1.wav").exists())
            assertTrue(File(root, "seg_6.wav").exists())

            assertTrue(cache.updatePlaybackCursor("seg_4", 180L))
            val reloaded = MusicSessionCache(root, maxTracks = 5).loadHistory()
            assertEquals("seg_4", reloaded.lastTrackId)
            assertEquals(180L, reloaded.lastPositionMs)
            // Ensure no absolute paths leak in serialized map.
            val mapStr = reloaded.toMap().toString()
            assertFalse(mapStr.contains(root.absolutePath))
        } finally {
            root.deleteRecursively()
        }
    }

    @Test
    fun sessionCache_rejectsUnsafeIdsCorruptJsonAndPromotesToFavorites() {
        val root = Files.createTempDirectory("bellbird_cache_sec").toFile()
        val favRoot = Files.createTempDirectory("bellbird_fav_sec").toFile()
        try {
            val cache = MusicSessionCache(root, minDurationMs = 0L)
            val favorites = MusicFavoritesStore(favRoot)
            val pcm = makeStereoPcm(200)

            assertNull(cache.recordTrack(pcm, "bad", "lofi_piano", 1, 80, "cap", id = "../evil"))
            assertNull(cache.loadTrackPcm("../../etc/passwd"))

            // Corrupted session.json degrades gracefully to empty history.
            File(root, MusicSessionCache.SESSION_FILE_NAME).writeText("{broken json!!!")
            val broken = cache.loadHistory()
            assertNull(broken.lastTrackId)
            assertTrue(broken.tracks.isEmpty())

            // Valid track can be promoted directly into favorites without regeneration.
            assertNotNull(
                cache.recordTrack(
                    pcm = pcm,
                    title = "Midnight Sketch",
                    presetId = "rainy_jazz",
                    seed = 777L,
                    bpm = 92,
                    caption = "smoky rhodes",
                    id = "seg_good",
                    lyricId = "lyric_1",
                ),
            )
            val fav = cache.promoteToFavorite("seg_good", favorites)
            assertNotNull(fav)
            assertEquals("Midnight Sketch", fav!!.title)
            assertEquals("rainy_jazz", fav.presetId)
            assertEquals("lyric_1", fav.lyricId)
            assertEquals(1, favorites.listFavorites().size)
        } finally {
            root.deleteRecursively()
            favRoot.deleteRecursively()
        }
    }

    @Test
    fun sessionHostController_detachNeverDestroysAndReattachReceivesEvents() {
        val destroyed = AtomicInteger(0)
        val created = AtomicInteger(0)
        val host = MusicSessionHostController(
            createPlayer = { emit ->
                created.incrementAndGet()
                emit
            },
            destroyPlayer = { destroyed.incrementAndGet() },
        )
        val p1 = host.getOrCreate()
        val p2 = host.getOrCreate()
        assertSame(p1, p2)
        assertEquals(1, created.get())

        val seenA = ArrayList<String>()
        val seenB = ArrayList<String>()
        val emitterA: (Map<String, Any?>) -> Unit = { seenA.add(it["state"].toString()) }
        val emitterB: (Map<String, Any?>) -> Unit = { seenB.add(it["state"].toString()) }

        host.attachEmitter(emitterA)
        p1(mapOf("state" to "playing"))
        assertEquals(listOf("playing"), seenA)

        // Simulating MainActivity.onDestroy() / Flutter dispose(): detach only!
        host.detachEmitter(emitterA)
        assertEquals(0, destroyed.get())
        assertNotNull(host.currentOrNull())

        p1(mapOf("state" to "paused"))
        assertEquals(listOf("playing"), seenA)

        host.attachEmitter(emitterB)
        p1(mapOf("state" to "playing"))
        assertEquals(listOf("playing"), seenB)

        host.release()
        assertEquals(1, destroyed.get())
        assertNull(host.currentOrNull())
    }

    @Test
    fun bufferedLoop_seekFlushesAndJumpsToClampedOffset() {
        val pcm = makeStereoPcm(200)
        val seg = BufferedMusicSegment("seg_seek", "lofi_piano", 1L, pcm)
        val pendingSeek = AtomicInteger(-1)
        val flushes = AtomicInteger(0)
        val didSeek = AtomicBoolean(false)
        val positions = ArrayList<Long>()

        val outcome = runBufferedSegmentLoop(
            activeSeg = seg,
            startOffset = 0,
            stepBytes = 4000,
            crossfadeBytes = 0,
            isCurrent = { true },
            awaitIfPaused = {},
            consumeCrossfade = { false },
            hasStagedNext = { false },
            takeStagedReplay = { null },
            writeChunk = { _, _, len ->
                if (didSeek.compareAndSet(false, true)) {
                    pendingSeek.set(pcm.size / 2)
                }
                len
            },
            onProgress = { positions.add(it) },
            consumeSeekOffset = {
                val v = pendingSeek.getAndSet(-1)
                if (v >= 0) v else null
            },
            onSeekFlush = { flushes.incrementAndGet() },
        )
        assertFalse(outcome.writeFailed)
        assertEquals(1, flushes.get())
        assertTrue(positions.any { it >= 95L })
    }

    @Test
    fun streamingLoop_seekReplaysFromSeekableBuffer() {
        val pcm = makeStereoPcm(120)
        val seekBuf = SeekablePcmBuffer(capacityBytes = pcm.size * 2)
        seekBuf.append(pcm)
        val seg = StreamingMusicSegment("seg_stream_seek", "lofi_piano", 2L, estimatedDurationMs = 120L)
        seg.append(pcm)
        seg.markEof()

        val pendingSeek = AtomicInteger(-1)
        val flushes = AtomicInteger(0)
        val soughtOnce = AtomicBoolean(false)
        val writes = AtomicInteger(0)

        val outcome = runStreamingSegmentLoop(
            seg = seg,
            stepBytes = 4000,
            crossfadeBytes = 0,
            isCurrent = { true },
            awaitIfPaused = {},
            consumeCrossfade = { false },
            takeStagedReplay = { null },
            writeChunk = { _, _, len ->
                writes.incrementAndGet()
                if (soughtOnce.compareAndSet(false, true)) {
                    pendingSeek.set(0) // jump back to 00:00
                }
                len
            },
            onProgress = { _, _ -> },
            consumeSeekOffset = {
                val v = pendingSeek.getAndSet(-1)
                if (v >= 0) v else null
            },
            readSeekedAt = { off, dst, max -> seekBuf.readAt(off, dst, 0, max) },
            onSeekFlush = { flushes.incrementAndGet() },
        )
        assertFalse(outcome.writeFailed)
        assertEquals(1, flushes.get())
        assertTrue(writes.get() >= 2)
    }

    @Test
    fun seekableBuffer_transferPreservesFullOpeningPcmWithoutLoss() {
        val part1 = makeStereoPcm(150, amplitude = 3000)
        val part2 = makeStereoPcm(150, amplitude = 9000)
        val prebuf = SeekablePcmBuffer(capacityBytes = (part1.size + part2.size) * 2)
        // Chunks arrive before promotion AND during promotion gap.
        prebuf.append(part1)
        prebuf.append(part2)

        val active = GenerationGuardedSeekBuffer(SeekablePcmBuffer(capacityBytes = (part1.size + part2.size) * 2))
        assertTrue(active.adoptFromForGeneration(playGen = 2L, currentPlayGen = 2L, segmentId = "seg_b", source = prebuf))
        assertEquals(0, prebuf.bufferedBytes()) // source released after transfer
        assertEquals(part1.size + part2.size, active.bufferedBytes())

        // Verify seek(0) yields exact opening PCM bytes from part1.
        val head = ByteArray(128)
        assertEquals(128, active.readAt(active.seekToMs(0), head, 0, head.size))
        for (i in head.indices) {
            assertEquals("opening byte $i", part1[i], head[i])
        }
        // Verify mid-stream offset matches start of part2.
        val mid = ByteArray(64)
        assertEquals(64, active.readAt(part1.size, mid, 0, mid.size))
        assertEquals(part2[0], mid[0])
        assertEquals(part2[1], mid[1])
    }

    @Test
    fun generationGuardedSeekBuffer_staleLoopCannotClearNewerTrack() {
        val pcmOld = makeStereoPcm(100, amplitude = 2000)
        val pcmNew = makeStereoPcm(150, amplitude = 12000)
        val guarded = GenerationGuardedSeekBuffer(SeekablePcmBuffer(capacityBytes = pcmNew.size * 4))

        assertTrue(guarded.resetForGeneration(playGen = 1L, currentPlayGen = 1L, segmentId = "seg_1", initialPcm = pcmOld))
        // New track (gen 2) takes over before old loop (gen 1) exits.
        assertTrue(guarded.resetForGeneration(playGen = 2L, currentPlayGen = 2L, segmentId = "seg_2", initialPcm = pcmNew))

        // Every stale mutation from gen 1 must be ignored.
        assertFalse(guarded.clearForGeneration(playGen = 1L, currentPlayGen = 2L))
        assertFalse(guarded.resetForGeneration(playGen = 1L, currentPlayGen = 2L, segmentId = "seg_1", initialPcm = pcmOld))
        assertFalse(guarded.appendForGeneration(playGen = 1L, currentPlayGen = 2L, segmentId = "seg_1", data = pcmOld))
        val stalePrebuf = SeekablePcmBuffer(capacityBytes = pcmOld.size * 2).apply { append(pcmOld) }
        assertFalse(guarded.adoptFromForGeneration(playGen = 1L, currentPlayGen = 2L, segmentId = "seg_1", source = stalePrebuf))

        assertEquals("seg_2", guarded.activeSegmentId())
        assertEquals(2L, guarded.activeGeneration())
        assertEquals(pcmNew.size, guarded.bufferedBytes())
        assertTrue(guarded.snapshotBytes().contentEquals(pcmNew))
    }

    @Test
    fun flushAudioTrackSafely_pausesFlushesPlaysInOrder() {
        val playingOps = ArrayList<String>()
        flushAudioTrackSafely(
            isPlaying = { true },
            pause = { playingOps.add("pause") },
            flush = { playingOps.add("flush") },
            play = { playingOps.add("play") },
        )
        assertEquals(listOf("pause", "flush", "play"), playingOps)

        val pausedOps = ArrayList<String>()
        flushAudioTrackSafely(
            isPlaying = { false },
            pause = { pausedOps.add("pause") },
            flush = { pausedOps.add("flush") },
            play = { pausedOps.add("play") },
        )
        assertEquals(listOf("flush"), pausedOps)
    }

    @Test
    fun modelReload_drainsMusicUnconditionallyWhenActivityDestroyed() {
        val previewStopped = AtomicBoolean(false)
        val musicDrained = AtomicBoolean(false)

        val ok = stopForModelReloadUnconditionally(
            activityDestroyed = true,
            stopActivityPreview = { previewStopped.set(true) },
            stopProcessMusic = {
                musicDrained.set(true)
                true
            },
        )
        assertTrue(ok)
        assertFalse(previewStopped.get())
        assertTrue(musicDrained.get())

        previewStopped.set(false)
        musicDrained.set(false)
        stopForModelReloadUnconditionally(
            activityDestroyed = false,
            stopActivityPreview = { previewStopped.set(true) },
            stopProcessMusic = {
                musicDrained.set(true)
                true
            },
        )
        assertTrue(previewStopped.get())
        assertTrue(musicDrained.get())
    }

    @Test
    fun sessionCache_trueLruTouchProtectsReplayedTrackFromEviction() {
        val root = Files.createTempDirectory("bellbird_lru_test").toFile()
        val favRoot = Files.createTempDirectory("bellbird_lru_fav").toFile()
        try {
            val cache = MusicSessionCache(root, maxTracks = 5, minDurationMs = 0L)
            val favorites = MusicFavoritesStore(favRoot)
            val pcm = makeStereoPcm(200)
            for (i in 1..5) {
                assertNotNull(
                    cache.recordTrack(
                        pcm = pcm,
                        title = "Track $i",
                        presetId = "lofi_piano",
                        seed = 100L + i,
                        bpm = 84,
                        caption = "cap",
                        id = "seg_$i",
                        createdAtMs = 1_000L + i,
                        lyricId = if (i == 1) "lyr_keep" else null,
                    ),
                )
            }
            // Replay seg_1 -> becomes MRU so seg_2 is now LRU.
            assertTrue(cache.touch("seg_1", nowMs = 5_000L))
            assertNotNull(
                cache.recordTrack(
                    pcm = pcm,
                    title = "Track 6",
                    presetId = "city_pop",
                    seed = 106L,
                    bpm = 112,
                    caption = "cap6",
                    id = "seg_6",
                    createdAtMs = 6_000L,
                ),
            )

            val history = cache.loadHistory()
            assertEquals(listOf("seg_6", "seg_1", "seg_5", "seg_4", "seg_3"), history.tracks.map { it.id })
            assertFalse(File(root, "seg_2.wav").exists())
            assertTrue(File(root, "seg_1.wav").exists())

            // Promoting replayed track preserves its immutable weak lyricId.
            val fav = cache.promoteToFavorite("seg_1", favorites)
            assertNotNull(fav)
            assertEquals("lyr_keep", fav!!.lyricId)
        } finally {
            root.deleteRecursively()
            favRoot.deleteRecursively()
        }
    }

    @Test(timeout = 2_000L)
    fun p1_1_seekableBuffer_appendAfterTransferOrReleaseNeverLoopsAndIgnoresStaleProducer() {
        val fourBytes = byteArrayOf(1, 2, 3, 4)

        // Post-transfer append must return 0 immediately (never 0 * 2 infinite loop).
        val src = SeekablePcmBuffer(capacityBytes = SeekablePcmBuffer.INITIAL_CAPACITY * 2)
        val dst = SeekablePcmBuffer(capacityBytes = SeekablePcmBuffer.INITIAL_CAPACITY * 2)
        assertEquals(4, src.append(fourBytes))
        assertEquals(4, src.transferTo(dst))
        assertTrue(src.isClosedOrTransferred())
        assertEquals(0, src.append(fourBytes))
        assertEquals(0, src.bufferedBytes())
        assertEquals(4, dst.bufferedBytes())

        // Post-release append must also return 0 immediately.
        dst.release()
        assertTrue(dst.isClosedOrTransferred())
        assertEquals(0, dst.append(fourBytes))
        assertEquals(0, dst.bufferedBytes())

        // Resetting a previously released buffer restores safe growth past INITIAL_CAPACITY.
        dst.reset()
        val big = makeStereoPcm(1500) // ~288 KB > 256 KB INITIAL_CAPACITY
        assertEquals(big.size, dst.append(big))
        assertEquals(big.size, dst.bufferedBytes())

        // Stale producer write after track switch is ignored.
        val guarded = GenerationGuardedSeekBuffer(SeekablePcmBuffer(capacityBytes = big.size * 2))
        assertTrue(guarded.resetForGeneration(playGen = 10L, currentPlayGen = 10L, segmentId = "seg_a"))
        assertTrue(guarded.appendForGeneration(playGen = 10L, currentPlayGen = 10L, segmentId = "seg_a", data = fourBytes))
        assertTrue(guarded.resetForGeneration(playGen = 11L, currentPlayGen = 11L, segmentId = "seg_b"))
        assertFalse(guarded.appendForGeneration(playGen = 10L, currentPlayGen = 11L, segmentId = "seg_a", data = big))
        assertEquals(0, guarded.bufferedBytes())
    }

    @Test(timeout = 3_000L)
    fun p1_2_streamingLoop_seekWakesEmptyProducerWaitImmediately() {
        val firstChunk = makeStereoPcm(80, amplitude = 9000)
        val seekBuf = SeekablePcmBuffer(capacityBytes = firstChunk.size * 4)
        seekBuf.append(firstChunk)
        val seg = StreamingMusicSegment("seg_wait_seek", "lofi_piano", 3L, estimatedDurationMs = 2000L)
        seg.append(firstChunk)
        // Intentionally do NOT call markEof() or append more PCM!

        val pendingSeek = AtomicInteger(-1)
        val isCurrent = AtomicBoolean(true)
        val drainedInitial = CountDownLatch(1)
        val replayedAfterSeek = CountDownLatch(1)
        val flushCount = AtomicInteger(0)
        val writeCount = AtomicInteger(0)

        val worker = Thread {
            runStreamingSegmentLoop(
                seg = seg,
                stepBytes = firstChunk.size,
                crossfadeBytes = 0,
                isCurrent = { isCurrent.get() },
                awaitIfPaused = {},
                consumeCrossfade = { false },
                takeStagedReplay = { null },
                writeChunk = { _, _, len ->
                    val n = writeCount.incrementAndGet()
                    if (n == 1) {
                        drainedInitial.countDown()
                    } else if (n >= 2) {
                        replayedAfterSeek.countDown()
                    }
                    len
                },
                onProgress = { _, _ -> },
                consumeSeekOffset = {
                    val v = pendingSeek.getAndSet(-1)
                    if (v >= 0) v else null
                },
                hasPendingSeek = { pendingSeek.get() >= 0 },
                readSeekedAt = { off, dst, max -> seekBuf.readAt(off, dst, 0, max) },
                onSeekFlush = { flushCount.incrementAndGet() },
            )
        }
        worker.start()
        try {
            assertTrue("consumer should drain chunk #1", drainedInitial.await(500L, TimeUnit.MILLISECONDS))
            // Give the consumer a brief moment to enter seg.readFrame wait on the empty queue.
            Thread.sleep(30L)
            val startNs = System.nanoTime()
            pendingSeek.set(0)
            seg.wake()
            assertTrue(
                "seek must wake empty streaming wait and replay historical PCM within 100ms",
                replayedAfterSeek.await(100L, TimeUnit.MILLISECONDS),
            )
            val elapsedMs = TimeUnit.NANOSECONDS.toMillis(System.nanoTime() - startNs)
            assertTrue("expected <100ms seek wake latency, got ${elapsedMs}ms", elapsedMs < 100L)
            assertEquals(1, flushCount.get())
        } finally {
            isCurrent.set(false)
            seg.cancel()
            worker.join(500L)
        }
    }

    @Test
    fun p1_4_executeModelReloadWithDrain_refusesReloadOnDrainFailureAndPairsBarrier() {
        val events = ArrayList<String>()
        val failOutcome = executeModelReloadWithDrain(
            beginReloadDrain = { events.add("begin") },
            stopPreviewAndDrain = {
                events.add("drain_false")
                false
            },
            reloadModel = {
                events.add("reload")
                true
            },
            endReloadDrain = { events.add("end") },
        )
        assertEquals(ReloadDrainOutcome.DrainFailed, failOutcome)
        assertEquals(listOf("begin", "drain_false", "end"), events)

        events.clear()
        val throwOutcome = executeModelReloadWithDrain(
            beginReloadDrain = { events.add("begin") },
            stopPreviewAndDrain = {
                events.add("drain_throw")
                throw IllegalStateException("timeout")
            },
            reloadModel = {
                events.add("reload")
                true
            },
            endReloadDrain = { events.add("end") },
        )
        assertEquals(ReloadDrainOutcome.DrainFailed, throwOutcome)
        assertEquals(listOf("begin", "drain_throw", "end"), events)

        events.clear()
        val okOutcome = executeModelReloadWithDrain(
            beginReloadDrain = { events.add("begin") },
            stopPreviewAndDrain = {
                events.add("drain_ok")
                true
            },
            reloadModel = {
                events.add("reload")
                true
            },
            endReloadDrain = { events.add("end") },
        )
        assertEquals(ReloadDrainOutcome.Completed, okOutcome)
        assertEquals(listOf("begin", "drain_ok", "reload", "end"), events)
    }

    @Test
    fun p2_3_sessionCache_writeFailureRollsBackWavAndPreservesOriginalHistory() {
        val root = Files.createTempDirectory("bellbird_cache_rollback").toFile()
        try {
            val cache = MusicSessionCache(root, maxTracks = 5, minDurationMs = 0L)
            val originalPcm = makeStereoPcm(200, amplitude = 4000)
            val replacementPcm = makeStereoPcm(200, amplitude = 15000)
            assertNotNull(
                cache.recordTrack(
                    pcm = originalPcm,
                    title = "Original",
                    presetId = "lofi_piano",
                    seed = 1L,
                    bpm = 84,
                    caption = "original cap",
                    id = "seg_orig",
                    createdAtMs = 1000L,
                    positionMs = 50L,
                ),
            )
            val origWavBytes = File(root, "seg_orig.wav").readBytes()
            val origJsonText = File(root, MusicSessionCache.SESSION_FILE_NAME).readText()

            // Force session.json.tmp write failure by placing a non-empty directory there.
            val blockingTmpDir = File(root, "${MusicSessionCache.SESSION_FILE_NAME}.tmp")
            blockingTmpDir.mkdirs()
            File(blockingTmpDir, "blocker").writeText("locked")

            // 1) Overwriting existing track must restore original WAV & keep session.json intact.
            assertNull(
                cache.recordTrack(
                    pcm = replacementPcm,
                    title = "Replacement",
                    presetId = "city_pop",
                    seed = 2L,
                    bpm = 112,
                    caption = "new cap",
                    id = "seg_orig",
                    createdAtMs = 2000L,
                ),
            )
            assertTrue(File(root, "seg_orig.wav").readBytes().contentEquals(origWavBytes))
            assertEquals(origJsonText, File(root, MusicSessionCache.SESSION_FILE_NAME).readText())
            assertFalse(File(root, "seg_orig.wav.bak").exists())

            // 2) Adding a brand new track must remove its orphan WAV & keep session.json intact.
            assertNull(
                cache.recordTrack(
                    pcm = replacementPcm,
                    title = "New Orphan",
                    presetId = "rainy_jazz",
                    seed = 3L,
                    bpm = 92,
                    caption = "orphan cap",
                    id = "seg_new",
                    createdAtMs = 3000L,
                ),
            )
            assertFalse(File(root, "seg_new.wav").exists())
            assertEquals(origJsonText, File(root, MusicSessionCache.SESSION_FILE_NAME).readText())
            assertEquals(listOf("seg_orig"), cache.loadHistory().tracks.map { it.id })
        } finally {
            root.deleteRecursively()
        }
    }

    @Test(timeout = 3_000L)
    fun r3_p1_1_streamingLoop_replayCaughtUpBlocksInsteadOfSpinningAndResumesOnAppend() {
        val chunk1 = ByteArray(3840) { (it % 127).toByte() }
        val chunk2 = ByteArray(3840) { ((it + 50) % 127).toByte() }
        val seekBuf = SeekablePcmBuffer(capacityBytes = 32_768)
        seekBuf.append(chunk1)
        val seg = StreamingMusicSegment("seg_replay_wait", "lofi_piano", 7L, estimatedDurationMs = 2000L)
        // Intentionally leave chunk1 unread in seg so we reproduce the exact R3 spin bug
        // where seg.available >= FRAME_BYTES while replay has caught up to seekBuf tail.
        seg.append(chunk1)

        val pendingSeek = AtomicInteger(0)
        val isCurrent = AtomicBoolean(true)
        val readCount = AtomicInteger(0)
        val playedBytes = ByteArrayOutputStream()
        val playedLock = Any()
        val firstChunkPlayed = CountDownLatch(1)
        val secondChunkPlayed = CountDownLatch(1)

        val worker = Thread {
            runStreamingSegmentLoop(
                seg = seg,
                stepBytes = 3840,
                crossfadeBytes = 0,
                isCurrent = { isCurrent.get() },
                awaitIfPaused = {},
                consumeCrossfade = { false },
                takeStagedReplay = { null },
                writeChunk = { data, off, len ->
                    val totalNow: Int
                    synchronized(playedLock) {
                        playedBytes.write(data, off, len)
                        totalNow = playedBytes.size()
                    }
                    if (totalNow >= 3840) firstChunkPlayed.countDown()
                    if (totalNow >= 7680) secondChunkPlayed.countDown()
                    len
                },
                onProgress = { _, _ -> },
                consumeSeekOffset = {
                    val v = pendingSeek.getAndSet(-1)
                    if (v >= 0) v else null
                },
                hasPendingSeek = { pendingSeek.get() >= 0 },
                readSeekedAt = { off, dst, max ->
                    readCount.incrementAndGet()
                    seekBuf.readAt(off, dst, 0, max)
                },
                onSeekFlush = {},
            )
        }
        worker.start()
        try {
            assertTrue("chunk1 should play immediately", firstChunkPlayed.await(500L, TimeUnit.MILLISECONDS))
            // Wait until consumer catches up (first 0-byte read) and reset counter to measure pure idle wait.
            Thread.sleep(20L)
            val beforeWaitReads = readCount.get()
            Thread.sleep(150L)
            val waitReads = readCount.get() - beforeWaitReads
            assertTrue(
                "caught-up replay must block on condition variable (expected <=5 reads in 150ms, got $waitReads)",
                waitReads <= 5,
            )

            // Append chunk2 and wake -> replay must resume immediately and emit all 7680 bytes.
            seekBuf.append(chunk2)
            seg.append(chunk2)
            seg.wake()
            assertTrue("chunk2 must resume immediately", secondChunkPlayed.await(300L, TimeUnit.MILLISECONDS))
            val out = synchronized(playedLock) { playedBytes.toByteArray() }
            assertEquals(7680, out.size)
            assertTrue(out.copyOfRange(0, 3840).contentEquals(chunk1))
            assertTrue(out.copyOfRange(3840, 7680).contentEquals(chunk2))
        } finally {
            isCurrent.set(false)
            seg.cancel()
            worker.join(500L)
        }
    }

    @Test(timeout = 3_000L)
    fun r3_p1_2_streamingLoop_replaySimultaneousFinalChunkAndEofPlaysAll7680Bytes() {
        val chunk1 = ByteArray(3840) { (it % 101).toByte() }
        val chunk2 = ByteArray(3840) { ((it + 37) % 101).toByte() }
        val seekBuf = SeekablePcmBuffer(capacityBytes = 32_768)
        seekBuf.append(chunk1)
        val seg = StreamingMusicSegment("seg_replay_eof", "lofi_piano", 8L, estimatedDurationMs = 2000L)
        seg.append(chunk1)

        val pendingSeek = AtomicInteger(0)
        val playedBytes = ByteArrayOutputStream()
        val playedLock = Any()
        val firstChunkPlayed = CountDownLatch(1)

        val worker = Thread {
            runStreamingSegmentLoop(
                seg = seg,
                stepBytes = 3840,
                crossfadeBytes = 0,
                isCurrent = { true },
                awaitIfPaused = {},
                consumeCrossfade = { false },
                takeStagedReplay = { null },
                writeChunk = { data, off, len ->
                    val totalNow: Int
                    synchronized(playedLock) {
                        playedBytes.write(data, off, len)
                        totalNow = playedBytes.size()
                    }
                    if (totalNow >= 3840) firstChunkPlayed.countDown()
                    len
                },
                onProgress = { _, _ -> },
                consumeSeekOffset = {
                    val v = pendingSeek.getAndSet(-1)
                    if (v >= 0) v else null
                },
                hasPendingSeek = { pendingSeek.get() >= 0 },
                readSeekedAt = { off, dst, max ->
                    seekBuf.readAt(off, dst, 0, max)
                },
                onSeekFlush = {},
            )
        }
        worker.start()
        try {
            assertTrue("chunk1 should play", firstChunkPlayed.await(500L, TimeUnit.MILLISECONDS))
            Thread.sleep(20L)
            // Append final chunk to seekBuf and immediately markEof (without appending to seg).
            seekBuf.append(chunk2)
            seg.markEof()
            worker.join(1_000L)
            assertFalse("loop must exit cleanly at EOF", worker.isAlive)
            val out = synchronized(playedLock) { playedBytes.toByteArray() }
            assertEquals("must deliver 100% of 7680 bytes without dropping tail", 7680, out.size)
            assertTrue(out.copyOfRange(0, 3840).contentEquals(chunk1))
            assertTrue(out.copyOfRange(3840, 7680).contentEquals(chunk2))
        } finally {
            seg.cancel()
            worker.join(500L)
        }
    }

    @Test
    fun r3_p2_3_sessionCache_rejectsDanglingSymlinkTmpFiles() {
        val root = Files.createTempDirectory("bellbird_cache_sym").toFile()
        val outside = Files.createTempDirectory("bellbird_cache_outside").toFile()
        try {
            val cache = MusicSessionCache(root, maxTracks = 5, minDurationMs = 0L)
            val pcm = makeStereoPcm(200)
            val danglingTarget = File(outside, "should_not_exist.json")
            val danglingTmp = File(root, "${MusicSessionCache.SESSION_FILE_NAME}.tmp")
            Files.createSymbolicLink(danglingTmp.toPath(), danglingTarget.toPath())

            assertNull(
                cache.recordTrack(
                    pcm = pcm,
                    title = "Blocked",
                    presetId = "lofi_piano",
                    seed = 9L,
                    bpm = 84,
                    caption = "cap",
                    id = "seg_sym",
                    createdAtMs = 1_000L,
                ),
            )
            assertFalse("must never create dangling symlink target", danglingTarget.exists())
            assertFalse(File(root, "seg_sym.wav").exists())
            assertTrue(cache.loadHistory().tracks.isEmpty())

            // Also reject dangling symlink on <id>.wav.tmp.
            Files.deleteIfExists(danglingTmp.toPath())
            val danglingWavTarget = File(outside, "should_not_exist.wav")
            val danglingWavTmp = File(root, "seg_sym2.wav.tmp")
            Files.createSymbolicLink(danglingWavTmp.toPath(), danglingWavTarget.toPath())

            assertNull(
                cache.recordTrack(
                    pcm = pcm,
                    title = "Blocked Wav",
                    presetId = "lofi_piano",
                    seed = 10L,
                    bpm = 84,
                    caption = "cap",
                    id = "seg_sym2",
                    createdAtMs = 2_000L,
                ),
            )
            assertFalse("must never create dangling wav symlink target", danglingWavTarget.exists())
            assertFalse(File(root, "seg_sym2.wav").exists())
            assertTrue(cache.loadHistory().tracks.isEmpty())
        } finally {
            root.deleteRecursively()
            outside.deleteRecursively()
        }
    }

    @Test
    fun r4_p2_sessionCache_writeAndBackupRestoreFailureReloadsDiskIndex() {
        val root = Files.createTempDirectory("bellbird_cache_restore_fail").toFile()
        try {
            val failRestore = AtomicBoolean(false)
            val cache = MusicSessionCache(
                rootDir = root,
                maxTracks = 5,
                minDurationMs = 0L,
                renameFile = { src, dst ->
                    if (failRestore.get() && src.name == "seg_orig.wav.bak" && dst.name == "seg_orig.wav") {
                        false
                    } else {
                        src.renameTo(dst)
                    }
                },
            )
            val origPcm = makeStereoPcm(200, amplitude = 4000)
            val keepPcm = makeStereoPcm(200, amplitude = 6000)
            val newPcm = makeStereoPcm(200, amplitude = 15000)

            assertNotNull(
                cache.recordTrack(
                    pcm = origPcm,
                    title = "Original",
                    presetId = "lofi_piano",
                    seed = 1L,
                    bpm = 84,
                    caption = "orig",
                    id = "seg_orig",
                    createdAtMs = 1_000L,
                ),
            )
            assertNotNull(
                cache.recordTrack(
                    pcm = keepPcm,
                    title = "Keep",
                    presetId = "city_pop",
                    seed = 2L,
                    bpm = 112,
                    caption = "keep",
                    id = "seg_keep",
                    createdAtMs = 2_000L,
                ),
            )
            assertEquals(listOf("seg_keep", "seg_orig"), cache.loadHistory().tracks.map { it.id })

            // Block session.json.tmp write AND fail restoring seg_orig.wav.bak -> seg_orig.wav.
            val blockingTmpDir = File(root, "${MusicSessionCache.SESSION_FILE_NAME}.tmp")
            blockingTmpDir.mkdirs()
            File(blockingTmpDir, "blocker").writeText("locked")
            failRestore.set(true)

            assertNull(
                cache.recordTrack(
                    pcm = newPcm,
                    title = "Replacement",
                    presetId = "rainy_jazz",
                    seed = 3L,
                    bpm = 92,
                    caption = "new",
                    id = "seg_orig",
                    createdAtMs = 3_000L,
                ),
            )

            // Failed restore left seg_orig.wav absent on disk; loadHistory() reads authoritative disk index.
            assertFalse(File(root, "seg_orig.wav").exists())
            assertEquals(listOf("seg_keep"), cache.loadHistory().tracks.map { it.id })
        } finally {
            root.deleteRecursively()
        }
    }

    @Test
    fun r5_p2_sessionCache_recoversFromBackupAndCleansStaleBackup() {
        val root = Files.createTempDirectory("bellbird_cache_bak_recover").toFile()
        val outside = Files.createTempDirectory("bellbird_cache_bak_outside").toFile()
        try {
            val cache = MusicSessionCache(root, maxTracks = 5, minDurationMs = 0L)
            val pcm = makeStereoPcm(200, amplitude = 5000)

            assertNotNull(
                cache.recordTrack(
                    pcm = pcm,
                    title = "First",
                    presetId = "lofi_piano",
                    seed = 1L,
                    bpm = 84,
                    caption = "first",
                    id = "seg_1",
                    createdAtMs = 1_000L,
                    positionMs = 100L,
                ),
            )
            assertNotNull(
                cache.recordTrack(
                    pcm = pcm,
                    title = "Second",
                    presetId = "city_pop",
                    seed = 2L,
                    bpm = 112,
                    caption = "second",
                    id = "seg_2",
                    createdAtMs = 2_000L,
                    positionMs = 150L,
                ),
            )

            val sessionFile = File(root, MusicSessionCache.SESSION_FILE_NAME)
            val bakFile = File(root, MusicSessionCache.SESSION_BACKUP_FILE_NAME)
            val validJson = sessionFile.readText(Charsets.UTF_8)

            // 1. Corrupt session.json + valid session.json.bak -> recover & atomically restore.
            sessionFile.writeText("{corrupt json!!!")
            bakFile.writeText(validJson)
            val recoveredCorrupt = cache.loadHistory()
            assertEquals("seg_2", recoveredCorrupt.lastTrackId)
            assertEquals(150L, recoveredCorrupt.lastPositionMs)
            assertEquals(listOf("seg_2", "seg_1"), recoveredCorrupt.tracks.map { it.id })
            assertFalse(bakFile.exists())
            assertEquals(validJson, sessionFile.readText(Charsets.UTF_8))

            // 2. Missing session.json + valid session.json.bak -> recover & atomically restore.
            assertTrue(sessionFile.delete())
            bakFile.writeText(validJson)
            val recoveredMissing = cache.loadHistory()
            assertEquals("seg_2", recoveredMissing.lastTrackId)
            assertEquals(listOf("seg_2", "seg_1"), recoveredMissing.tracks.map { it.id })
            assertFalse(bakFile.exists())
            assertTrue(sessionFile.isFile)

            // 3. Healthy session.json + stale session.json.bak -> keep primary & delete stale .bak.
            bakFile.writeText("{\"lastTrackId\":\"seg_1\",\"lastPositionMs\":0,\"tracks\":[]}")
            val healthy = cache.loadHistory()
            assertEquals("seg_2", healthy.lastTrackId)
            assertEquals(listOf("seg_2", "seg_1"), healthy.tracks.map { it.id })
            assertFalse(bakFile.exists())

            // 4. Reject symlink session.json.bak pointing outside root.
            val outsideValid = File(outside, "stolen.json").apply { writeText(validJson) }
            sessionFile.writeText("{corrupt!!!")
            Files.createSymbolicLink(bakFile.toPath(), outsideValid.toPath())
            val rejectedBakLink = cache.loadHistory()
            assertTrue(rejectedBakLink.tracks.isEmpty())
            assertTrue(Files.isSymbolicLink(bakFile.toPath()))
            assertTrue(outsideValid.exists())
            bakFile.delete()

            // 5. Reject symlink session.json (must never overwrite it from .bak).
            sessionFile.delete()
            Files.createSymbolicLink(sessionFile.toPath(), outsideValid.toPath())
            bakFile.writeText(validJson)
            val rejectedPrimaryLink = cache.loadHistory()
            assertTrue(rejectedPrimaryLink.tracks.isEmpty())
            assertTrue(Files.isSymbolicLink(sessionFile.toPath()))
        } finally {
            root.deleteRecursively()
            outside.deleteRecursively()
        }
    }

    @Test
    fun r6_p2_sessionCache_recoversMissingAndTruncatedWavFromBackupAndCleansStale() {
        val root = Files.createTempDirectory("bellbird_wav_bak_recover").toFile()
        val outside = Files.createTempDirectory("bellbird_wav_bak_outside").toFile()
        try {
            val cache = MusicSessionCache(root, maxTracks = 5, minDurationMs = 0L)
            val pcm1 = makeStereoPcm(200, amplitude = 5000)
            val pcm2 = makeStereoPcm(200, amplitude = 11000)

            assertNotNull(
                cache.recordTrack(
                    pcm = pcm1,
                    title = "Track One",
                    presetId = "lofi_piano",
                    seed = 1L,
                    bpm = 84,
                    caption = "one",
                    id = "seg_1",
                    createdAtMs = 1_000L,
                ),
            )
            assertNotNull(
                cache.recordTrack(
                    pcm = pcm2,
                    title = "Track Two",
                    presetId = "city_pop",
                    seed = 2L,
                    bpm = 112,
                    caption = "two",
                    id = "seg_2",
                    createdAtMs = 2_000L,
                ),
            )

            val wav1 = File(root, "seg_1.wav")
            val bak1 = File(root, "seg_1.wav.bak")
            val wav2 = File(root, "seg_2.wav")
            val bak2 = File(root, "seg_2.wav.bak")
            val wav1Bytes = wav1.readBytes()
            val wav2Bytes = wav2.readBytes()

            // 1. Missing seg_1.wav + intact seg_1.wav.bak -> loadTrackPcm auto-recovers & plays.
            assertTrue(wav1.delete())
            bak1.writeBytes(wav1Bytes)
            val recoveredPcm1 = cache.loadTrackPcm("seg_1")
            assertNotNull(recoveredPcm1)
            assertTrue(recoveredPcm1!!.contentEquals(pcm1))
            assertTrue(wav1.isFile)
            assertFalse(bak1.exists())

            // 2. Missing seg_2.wav + intact seg_2.wav.bak -> loadHistory auto-recovers & stays playable.
            assertTrue(wav2.delete())
            bak2.writeBytes(wav2Bytes)
            val history = cache.loadHistory()
            assertEquals(listOf("seg_2", "seg_1"), history.tracks.map { it.id })
            assertTrue(wav2.isFile)
            assertFalse(bak2.exists())
            assertTrue(cache.loadTrackPcm("seg_2")!!.contentEquals(pcm2))

            // 3. Truncated seg_1.wav + intact seg_1.wav.bak -> loadHistory restores intact backup.
            wav1.writeBytes(ByteArray(12))
            bak1.writeBytes(wav1Bytes)
            assertEquals(listOf("seg_2", "seg_1"), cache.loadHistory().tracks.map { it.id })
            assertTrue(wav1.readBytes().contentEquals(wav1Bytes))
            assertFalse(bak1.exists())

            // 4. Healthy seg_1.wav + stale seg_1.wav.bak -> keep primary WAV & delete stale backup.
            bak1.writeBytes(wav2Bytes)
            assertEquals(listOf("seg_2", "seg_1"), cache.loadHistory().tracks.map { it.id })
            assertTrue(wav1.readBytes().contentEquals(wav1Bytes))
            assertFalse(bak1.exists())

            // 5. Reject symlink seg_1.wav.bak pointing outside root.
            val outsideWav = File(outside, "external.wav").apply { writeBytes(wav1Bytes) }
            assertTrue(wav1.delete())
            Files.createSymbolicLink(bak1.toPath(), outsideWav.toPath())
            assertNull(cache.loadTrackPcm("seg_1"))
            assertEquals(listOf("seg_2"), cache.loadHistory().tracks.map { it.id })
            assertTrue(Files.isSymbolicLink(bak1.toPath()))
            assertTrue(outsideWav.exists())
        } finally {
            root.deleteRecursively()
            outside.deleteRecursively()
        }
    }

    @Test
    fun r7_p2_sessionCache_restoresIntactBackupOverCorrupt10ByteOrInvalidHeaderWav() {
        val root = Files.createTempDirectory("bellbird_wav_bak_r7").toFile()
        try {
            val cache = MusicSessionCache(root, maxTracks = 5, minDurationMs = 0L)
            val pcm = makeStereoPcm(200, amplitude = 7500)
            assertNotNull(
                cache.recordTrack(
                    pcm = pcm,
                    title = "Backup Hero",
                    presetId = "lofi_piano",
                    seed = 42L,
                    bpm = 88,
                    caption = "intact backup",
                    id = "seg_r7",
                    createdAtMs = 1_000L,
                ),
            )

            val wav = File(root, "seg_r7.wav")
            val bak = File(root, "seg_r7.wav.bak")
            val validWavBytes = wav.readBytes()

            // 1. Primary is 10-byte truncated stub, .bak is complete valid WAV.
            wav.writeBytes(ByteArray(10) { 0x55 })
            bak.writeBytes(validWavBytes)
            val recovered10 = cache.loadTrackPcm("seg_r7")
            assertNotNull(recovered10)
            assertTrue(recovered10!!.contentEquals(pcm))
            assertTrue(wav.readBytes().contentEquals(validWavBytes))
            assertFalse(bak.exists())

            // 2. Primary is >44 bytes of non-RIFF/WAVE junk, .bak is complete valid WAV.
            wav.writeBytes(ByteArray(validWavBytes.size) { 0x11 })
            bak.writeBytes(validWavBytes)
            val recoveredJunk = cache.loadTrackPcm("seg_r7")
            assertNotNull(recoveredJunk)
            assertTrue(recoveredJunk!!.contentEquals(pcm))
            assertTrue(wav.readBytes().contentEquals(validWavBytes))
            assertFalse(bak.exists())

            // 3. Primary has valid RIFF/WAVE header but truncated payload, .bak is complete valid WAV.
            wav.writeBytes(validWavBytes.copyOf(validWavBytes.size - 16))
            bak.writeBytes(validWavBytes)
            val recoveredTrunc = cache.loadTrackPcm("seg_r7")
            assertNotNull(recoveredTrunc)
            assertTrue(recoveredTrunc!!.contentEquals(pcm))
            assertTrue(wav.readBytes().contentEquals(validWavBytes))
            assertFalse(bak.exists())
        } finally {
            root.deleteRecursively()
        }
    }

    @Test
    fun seekablePcmBufferSupports110sAppendSeekAndSnapshot() {
        assertEquals(260, SeekablePcmBuffer.DEFAULT_SECONDS)
        assertEquals(49_920_000, SeekablePcmBuffer.DEFAULT_CAPACITY_BYTES)
        assertEquals(256 * 1024, SeekablePcmBuffer.INITIAL_CAPACITY)

        val buf = SeekablePcmBuffer()
        assertEquals(260_000L, buf.capacityMs())

        val bytesPerSec = 48_000 * 4
        val oneSec = ByteArray(bytesPerSec) { (it % 127).toByte() }
        // Tag the 154s mark uniquely to verify frame-aligned seeking beyond 120s (e.g. cap=4096 154.24s).
        for (s in 0 until 156) {
            oneSec[0] = (s and 0x7F).toByte()
            assertEquals(bytesPerSec, buf.append(oneSec))
        }
        assertFalse(buf.hasOverflowed())
        assertEquals(156_000L, buf.bufferedMs())
        val seekOffset = buf.seekToMs(154_000L)
        assertEquals(154 * bytesPerSec, seekOffset)
        val probe = ByteArray(16)
        assertEquals(16, buf.readAt(seekOffset, probe))
        assertEquals((154 and 0x7F).toByte(), probe[0])

        val snap = buf.snapshotBytes()
        assertEquals(156 * bytesPerSec, snap.size)
        assertEquals((155 and 0x7F).toByte(), snap[155 * bytesPerSec])
        assertEquals(48, buf.waveformPeaks().size)

        // Overflow fails closed: truncated buffers must never be marked complete or archived.
        val tiny = GenerationGuardedSeekBuffer(SeekablePcmBuffer(capacityBytes = 1024))
        assertTrue(tiny.resetForGeneration(playGen = 1L, currentPlayGen = 1L, segmentId = "seg_ov"))
        assertTrue(tiny.appendForGeneration(1L, 1L, "seg_ov", ByteArray(1536) { 1 }))
        assertFalse(tiny.markCompleteForGeneration(1L, 1L, "seg_ov"))
        assertEquals(0, tiny.snapshotBytesForSegment("seg_ov").size)
        assertEquals(0, tiny.snapshotCompleteBytesForSegment(1L, 1L, "seg_ov").size)

        // Late append overflowing an already-completed buffer must invalidate completion too.
        val late = GenerationGuardedSeekBuffer(SeekablePcmBuffer(capacityBytes = 8))
        assertTrue(late.resetForGeneration(playGen = 2L, currentPlayGen = 2L, segmentId = "seg_late", initialPcm = ByteArray(4) { 1 }))
        assertTrue(late.isCompleteForGeneration(2L, 2L, "seg_late"))
        assertTrue(late.appendForGeneration(2L, 2L, "seg_late", ByteArray(8) { 2 }))
        assertFalse(late.isCompleteForGeneration(2L, 2L, "seg_late"))
        assertEquals(0, late.snapshotBytesForSegment("seg_late").size)
        assertEquals(0, late.snapshotCompleteBytesForSegment(2L, 2L, "seg_late").size)
    }

    @Test
    fun generationGuardedSeekBufferFullSnapshotRequiresCleanEofAndMatchingGenAndSegment() {
        val guarded = GenerationGuardedSeekBuffer()
        val chunk = makeStereoPcm(500, amplitude = 4000)

        // Streaming reset starts incomplete: partial stream MUST NOT produce a complete snapshot.
        assertTrue(guarded.resetForGeneration(playGen = 7L, currentPlayGen = 7L, segmentId = "seg_long"))
        assertTrue(guarded.appendForGeneration(7L, 7L, "seg_long", chunk))
        assertFalse(guarded.isCompleteForGeneration(7L, 7L, "seg_long"))
        assertEquals(0, guarded.snapshotCompleteBytesForSegment(7L, 7L, "seg_long").size)

        // Marking complete for wrong gen or wrong segment fails closed.
        assertFalse(guarded.markCompleteForGeneration(6L, 7L, "seg_long"))
        assertFalse(guarded.markCompleteForGeneration(7L, 7L, "seg_other"))
        assertEquals(0, guarded.snapshotCompleteBytesForSegment(7L, 7L, "seg_long").size)

        // Clean EOF marks complete and yields full PCM strictly for matching (gen, segId).
        assertTrue(guarded.markCompleteForGeneration(7L, 7L, "seg_long"))
        assertEquals(chunk.size, guarded.snapshotCompleteBytesForSegment(7L, 7L, "seg_long").size)
        assertEquals(0, guarded.snapshotCompleteBytesForSegment(7L, 8L, "seg_long").size)
        assertEquals(0, guarded.snapshotCompleteBytesForSegment(7L, 7L, "seg_other").size)
        assertEquals(0, guarded.snapshotCompleteBytesForSegment(7L, 7L, "").size)

        // Pre-loaded complete PCM (buffered/favorite) is immediately complete.
        assertTrue(guarded.resetForGeneration(playGen = 8L, currentPlayGen = 8L, segmentId = "seg_buf", initialPcm = chunk))
        assertTrue(guarded.isCompleteForGeneration(8L, 8L, "seg_buf"))
        assertEquals(chunk.size, guarded.snapshotCompleteBytesForSegment(8L, 8L, "seg_buf").size)

        // Adopted prebuffer preserves completion flag accurately (false when still streaming, true when EOF).
        val prebuf = SeekablePcmBuffer()
        prebuf.append(chunk)
        assertTrue(guarded.adoptFromForGeneration(9L, 9L, "seg_prom", prebuf, alreadyComplete = false))
        assertEquals(0, guarded.snapshotCompleteBytesForSegment(9L, 9L, "seg_prom").size)
        assertTrue(guarded.markCompleteForGeneration(9L, 9L, "seg_prom"))
        assertEquals(chunk.size, guarded.snapshotCompleteBytesForSegment(9L, 9L, "seg_prom").size)
    }
}
