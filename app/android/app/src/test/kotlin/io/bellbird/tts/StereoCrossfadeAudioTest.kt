package io.bellbird.tts

import io.bellbird.tts.diagnostics.computeMusicAudioMs
import io.bellbird.tts.diagnostics.computeRealTimeFactor
import io.bellbird.tts.engine.PlaybackAdmission
import io.bellbird.tts.music.ActiveStreamSlot
import io.bellbird.tts.music.BufferedMusicSegment
import io.bellbird.tts.music.MusicFavoritesStore
import io.bellbird.tts.music.MusicGenerationGuard
import io.bellbird.tts.music.NativeCancelTokenSlot
import io.bellbird.tts.music.PauseCrossfadeSignal
import io.bellbird.tts.music.PrebufferAdmissionResult
import io.bellbird.tts.music.RollingStereoPcmBuffer
import io.bellbird.tts.music.StereoCrossfadeMixer
import io.bellbird.tts.music.StereoWavWriter
import io.bellbird.tts.music.StreamingLoopOutcome
import io.bellbird.tts.music.StreamingMusicSegment
import io.bellbird.tts.music.abortPlaybackFailureState
import io.bellbird.tts.music.canAcceptPrebuffer
import io.bellbird.tts.music.canTransitionCrossfadeToPlaying
import io.bellbird.tts.music.commitMusicErrorIfCurrent
import io.bellbird.tts.music.evaluatePrebufferAdmission
import io.bellbird.tts.music.parseEstimatedDurationMs
import io.bellbird.tts.music.runForegroundProducer
import io.bellbird.tts.music.runStreamingSegmentLoop
import io.bellbird.tts.music.shouldDispatchSnapshot
import io.bellbird.tts.music.shouldResumeOnCrossfade
import io.bellbird.tts.music.startCrossfadeTrackIfAllowed
import io.bellbird.tts.music.submitIfNotDestroyed
import io.bellbird.tts.music.writeAudioSafely
import java.io.ByteArrayOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.io.path.createTempDirectory
import kotlin.math.abs
import kotlin.math.sqrt
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class StereoCrossfadeAudioTest {
    private fun constantStereoPcm(frames: Int, left: Short, right: Short): ByteArray {
        val bb = ByteBuffer.allocate(frames * 4).order(ByteOrder.LITTLE_ENDIAN)
        repeat(frames) {
            bb.putShort(left)
            bb.putShort(right)
        }
        return bb.array()
    }

    private fun readSample(buf: ByteArray, frame: Int, ch: Int): Short =
        ByteBuffer.wrap(buf, frame * 4 + ch * 2, 2).order(ByteOrder.LITTLE_ENDIAN).short

    @Test
    fun equalPowerCrossfadePreservesEnergyAndHandlesShortClips() {
        val frames = 1000
        val amp: Short = 10_000
        val tailA = constantStereoPcm(frames, amp, (-amp).toShort())
        val headB = constantStereoPcm(frames, amp, (-amp).toShort())
        val mixed = StereoCrossfadeMixer.crossfadeBytes(tailA, headB, maxFrames = frames)
        assertEquals(frames * 4, mixed.size)

        // Endpoints match A and B closely.
        assertEquals(amp.toInt(), readSample(mixed, 0, 0).toInt())
        assertEquals(amp.toInt(), readSample(mixed, frames - 1, 0).toInt())
        assertEquals((-amp).toInt(), readSample(mixed, frames - 1, 1).toInt())

        // Midpoint of equal-power curve with equal inputs peaks at ~sqrt(2) * amp.
        val mid = readSample(mixed, frames / 2, 0).toDouble()
        assertTrue("mid=$mid", abs(mid - amp * sqrt(2.0)) < 15.0)

        // Shorter clip limits overlap length cleanly.
        val shortA = constantStereoPcm(120, 4000, 4000)
        val longB = constantStereoPcm(900, 8000, 8000)
        assertEquals(120 * 4, StereoCrossfadeMixer.crossfadeBytes(shortA, longB, maxFrames = 96_000).size)

        // Clamping prevents int16 overflow.
        val maxA = constantStereoPcm(16, Short.MAX_VALUE, Short.MIN_VALUE)
        val maxB = constantStereoPcm(16, Short.MAX_VALUE, Short.MIN_VALUE)
        val clamped = StereoCrossfadeMixer.crossfadeBytes(maxA, maxB, maxFrames = 16)
        assertEquals(Short.MAX_VALUE, readSample(clamped, 8, 0))
        assertEquals(Short.MIN_VALUE, readSample(clamped, 8, 1))
    }

    @Test
    fun rollingBufferWrapsAndMaintainsFrameAlignment() {
        val ring = RollingStereoPcmBuffer(capacityBytes = 16) // 4 frames
        // Unaligned trailing 2 bytes are dropped.
        ring.append(byteArrayOf(1, 2, 3, 4, 5, 6, 7, 8, 9, 10))
        assertEquals(8, ring.sizeBytes())
        assertArrayEquals(
            byteArrayOf(1, 2, 3, 4, 5, 6, 7, 8),
            ring.snapshotLastBytes(16),
        )
        // Wrap around retaining latest 4 frames in chronological order.
        ring.append(byteArrayOf(11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22))
        assertEquals(16, ring.sizeBytes())
        assertArrayEquals(
            byteArrayOf(5, 6, 7, 8, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22),
            ring.snapshotLastBytes(16),
        )
        // Snapshot trims unaligned request length.
        assertArrayEquals(byteArrayOf(19, 20, 21, 22), ring.snapshotLastBytes(7))
        ring.clear()
        assertEquals(0, ring.sizeBytes())
    }

    @Test
    fun stereoWavWriterProducesValid48kStereoHeader() {
        val pcm = constantStereoPcm(100, 1234, -1234)
        val out = ByteArrayOutputStream()
        StereoWavWriter.writeTo(out, pcm)
        val bytes = out.toByteArray()
        assertEquals(44 + pcm.size, bytes.size)
        val hdr = ByteBuffer.wrap(bytes, 0, 44).order(ByteOrder.LITTLE_ENDIAN)
        assertEquals("RIFF", String(bytes, 0, 4, Charsets.US_ASCII))
        assertEquals(36 + pcm.size, hdr.getInt(4))
        assertEquals("WAVEfmt ", String(bytes, 8, 8, Charsets.US_ASCII))
        assertEquals(16, hdr.getInt(16))
        assertEquals(1, hdr.getShort(20).toInt())
        assertEquals(2, hdr.getShort(22).toInt())
        assertEquals(48_000, hdr.getInt(24))
        assertEquals(48_000 * 4, hdr.getInt(28))
        assertEquals(4, hdr.getShort(32).toInt())
        assertEquals(16, hdr.getShort(34).toInt())
        assertEquals("data", String(bytes, 36, 4, Charsets.US_ASCII))
        assertEquals(pcm.size, hdr.getInt(40))

        assertTrue(runCatching { StereoWavWriter.wavHeader(3) }.isFailure)
        assertTrue(runCatching { StereoWavWriter.wavHeader(-4) }.isFailure)
    }

    @Test
    fun favoritesStoreRoundTripsAndRejectsTraversal() {
        val dir = createTempDirectory("bellbird_fav_test").toFile()
        try {
            val store = MusicFavoritesStore(dir)
            val pcm = constantStereoPcm(48_000, 500, -500) // 1.0s
            val saved = store.saveFavorite(
                pcm = pcm,
                title = "Rainy Lofi",
                presetId = "midnight_rain",
                seed = 42L,
                bpm = 86,
                caption = "warm ambient piano",
                id = "fav_test_01",
                createdAtMs = 1_700_000_000_000L,
            )
            assertEquals(1_000L, saved.durationMs)
            assertEquals(44L + pcm.size, saved.sizeBytes)

            val list = store.listFavorites()
            assertEquals(1, list.size)
            assertEquals("Rainy Lofi", list[0].title)
            assertEquals(86, list[0].bpm)
            assertNotNull(store.favoriteFile("fav_test_01"))

            // Traversal / unsafe IDs rejected.
            for (bad in listOf("../escape", "a/b", "a\\b", "", "bad..id", "a b")) {
                assertFalse(MusicFavoritesStore.isSafeId(bad))
                assertNull(store.favoriteFile(bad))
                assertFalse(store.deleteFavorite(bad))
                assertTrue(runCatching {
                    store.saveFavorite(pcm, "x", "p", 1L, null, "c", id = bad)
                }.isFailure)
            }

            assertTrue(store.deleteFavorite("fav_test_01"))
            assertTrue(store.listFavorites().isEmpty())
            assertFalse(store.deleteFavorite("fav_test_01"))
        } finally {
            dir.deleteRecursively()
        }
    }

    @Test
    fun musicAudioMsAndRtfCalculationAreExact() {
        // 10 s @ 48 kHz stereo PCM16 = 10 * 48_000 * 4 = 1_920_000 bytes
        val tenSecBytes = 10L * 48_000L * 4L
        val audioMs = computeMusicAudioMs(tenSecBytes)
        assertEquals(10_000.0, audioMs, 1e-6)
        assertEquals(0.45, computeRealTimeFactor(4_500.0, audioMs)!!, 1e-9)
        assertEquals(0.0, computeMusicAudioMs(0L), 1e-6)
        assertEquals(0.0, computeMusicAudioMs(-4L), 1e-6)
    }

    @Test
    fun cancelTokenSlotPreventsDoubleFreeAndCancelsBeforePublish() {
        val events = mutableListOf<String>()
        val slot = NativeCancelTokenSlot(
            cancelFn = { p -> events.add("cancel:$p") },
            freeFn = { p -> events.add("free:$p") },
        )
        // Cancel before publish cancels immediately when published.
        slot.cancel()
        slot.publish(42L)
        slot.detachAndFree()
        // Second detachAndFree is a no-op; subsequent cancel does not touch freed pointer.
        slot.detachAndFree()
        slot.cancel()
        assertEquals(listOf("cancel:42", "free:42"), events)
    }

    @Test
    fun generationGuardDiscardsStalePrebuffer() {
        val guard = MusicGenerationGuard()
        val p1 = guard.nextPlayback()
        val (pbPlay, pbGen1) = guard.nextPrebuffer()
        assertEquals(p1, pbPlay)
        assertTrue(guard.isPrebufferCurrent(pbPlay, pbGen1))

        val (_, pbGen2) = guard.nextPrebuffer()
        assertFalse(guard.isPrebufferCurrent(pbPlay, pbGen1))
        assertTrue(guard.isPrebufferCurrent(pbPlay, pbGen2))

        val p2 = guard.nextPlayback()
        assertFalse(guard.isPlaybackCurrent(p1))
        assertTrue(guard.isPlaybackCurrent(p2))
        assertFalse(guard.isPrebufferCurrent(pbPlay, pbGen2))
    }

    @Test
    fun pauseCrossfadeSignalWakesPausedThreadAndClearsPause() {
        val signal = PauseCrossfadeSignal()
        signal.pause()
        assertTrue(signal.paused)
        val woke = java.util.concurrent.CountDownLatch(1)
        val t = Thread {
            signal.awaitIfPaused { false }
            woke.countDown()
        }
        t.start()
        Thread.sleep(20L)
        assertEquals(1L, woke.count)
        signal.requestCrossfadeAndWake()
        assertTrue(woke.await(1L, java.util.concurrent.TimeUnit.SECONDS))
        assertFalse(signal.paused)
        assertTrue(signal.consumeCrossfade())
        assertFalse(signal.consumeCrossfade())
    }

    @Test
    fun reservedFavoriteGenerationCannotResurrectAfterStop() {
        val guard = MusicGenerationGuard()
        val reservedGen = guard.nextPlayback()
        assertTrue(guard.isPlaybackCurrent(reservedGen))
        // Simulate stop() arriving while async WAV disk read is in flight.
        guard.invalidateAll()
        assertFalse(guard.isPlaybackCurrent(reservedGen))
        // Even a second play request supersedes the earlier reserved generation.
        val newerGen = guard.nextPlayback()
        assertFalse(guard.isPlaybackCurrent(reservedGen))
        assertTrue(guard.isPlaybackCurrent(newerGen))
    }

    @Test
    fun submitIfNotDestroyedNeverThrowsAfterShutdown() {
        val exec = java.util.concurrent.Executors.newSingleThreadExecutor()
        val destroyed = java.util.concurrent.atomic.AtomicBoolean(false)
        val ran = java.util.concurrent.CountDownLatch(1)
        assertTrue(submitIfNotDestroyed(destroyed, exec) { ran.countDown() })
        assertTrue(ran.await(1L, java.util.concurrent.TimeUnit.SECONDS))

        exec.shutdownNow()
        assertFalse(submitIfNotDestroyed(destroyed, exec) {})
        destroyed.set(true)
        assertFalse(submitIfNotDestroyed(destroyed, exec) {})
    }

    @Test
    fun musicGenerationAdmissionSerializesCleanupBeforeRelease() {
        val gate = PlaybackAdmission(1_500)
        val events = java.util.Collections.synchronizedList(mutableListOf<String>())
        val active = java.util.concurrent.atomic.AtomicInteger(0)
        val maxConcurrent = java.util.concurrent.atomic.AtomicInteger(0)
        val firstEntered = java.util.concurrent.CountDownLatch(1)
        val releaseFirst = java.util.concurrent.CountDownLatch(1)

        val tokenSlot = NativeCancelTokenSlot(
            cancelFn = { p -> events.add("cancel:$p") },
            freeFn = { p -> events.add("freeToken:$p") },
        )
        val streamSlot = ActiveStreamSlot(
            freeFn = { p -> events.add("freeStream:$p") },
        )

        val musicThread = Thread {
            gate.withPermit(enabled = true, cancelled = { false }) {
                val c = active.incrementAndGet()
                maxConcurrent.accumulateAndGet(c, ::maxOf)
                events.add("music:enter")
                try {
                    tokenSlot.publish(101L)
                    streamSlot.publish(202L)
                    firstEntered.countDown()
                    assertTrue(releaseFirst.await(2L, java.util.concurrent.TimeUnit.SECONDS))
                } finally {
                    events.add("poller:cancel")
                    streamSlot.detachAndFree()
                    tokenSlot.detachAndFree()
                    events.add("music:cleanupDone")
                    active.decrementAndGet()
                }
            }
        }

        val ttsThread = Thread {
            gate.withPermit(enabled = true, cancelled = { false }) {
                val c = active.incrementAndGet()
                maxConcurrent.accumulateAndGet(c, ::maxOf)
                events.add("tts:enter")
                active.decrementAndGet()
            }
        }

        musicThread.start()
        assertTrue(firstEntered.await(2L, java.util.concurrent.TimeUnit.SECONDS))
        ttsThread.start()
        Thread.sleep(30L)
        releaseFirst.countDown()
        musicThread.join(2_000L)
        ttsThread.join(2_000L)

        assertFalse(musicThread.isAlive)
        assertFalse(ttsThread.isAlive)
        assertEquals(1, maxConcurrent.get())
        // Poller -> stream -> token must finish BEFORE music releases the permit and TTS enters.
        assertEquals(
            listOf(
                "music:enter",
                "poller:cancel",
                "freeStream:202",
                "freeToken:101",
                "music:cleanupDone",
                "tts:enter",
            ),
            events,
        )
    }

    @Test
    fun musicErrorCommitGuardsStaleTimeoutAndPrebufferWhileRecordingCurrentTimeout() {
        val gate = PlaybackAdmission(60)
        val stateLock = Any()
        val destroyed = java.util.concurrent.atomic.AtomicBoolean(false)
        val genGuard = MusicGenerationGuard()
        var lastError: String? = null

        assertTrue(gate.enter { false })
        try {
            // 1. Stale request A times out, but main thread advances to request B and clears
            //    lastError BEFORE onTimeout commits -> request A must NOT clobber request B.
            val genA = genGuard.nextPlayback()
            val timeoutReached = java.util.concurrent.CountDownLatch(1)
            val allowCommit = java.util.concurrent.CountDownLatch(1)
            var committedStale = true
            val staleThread = Thread {
                val res = gate.withPermit(
                    enabled = true,
                    cancelled = { false },
                    onTimeout = {
                        timeoutReached.countDown()
                        assertTrue(allowCommit.await(2L, java.util.concurrent.TimeUnit.SECONDS))
                        committedStale = commitMusicErrorIfCurrent(
                            lock = stateLock,
                            destroyed = destroyed::get,
                            genGuard = genGuard,
                            expectedPlaybackGen = genA,
                            emitProgress = true,
                            isStale = { false },
                            setError = { lastError = it },
                            error = "NPU_BUSY",
                        )
                    },
                ) { "unexpected" }
                assertNull(res)
            }
            staleThread.start()
            assertTrue(timeoutReached.await(2L, java.util.concurrent.TimeUnit.SECONDS))
            val genB = synchronized(stateLock) {
                lastError = null
                genGuard.nextPlayback()
            }
            allowCommit.countDown()
            staleThread.join(2_000L)
            assertFalse(staleThread.isAlive)
            assertFalse(committedStale)
            assertNull(lastError)

            // 2. Foreground timeout on current generation B commits "NPU_BUSY".
            var committedCurrent = false
            val currentRes = gate.withPermit(
                enabled = true,
                cancelled = { false },
                onTimeout = {
                    committedCurrent = commitMusicErrorIfCurrent(
                        lock = stateLock,
                        destroyed = destroyed::get,
                        genGuard = genGuard,
                        expectedPlaybackGen = genB,
                        emitProgress = true,
                        isStale = { !genGuard.isPlaybackCurrent(genB) },
                        setError = { lastError = it },
                        error = "NPU_BUSY",
                    )
                },
            ) { "unexpected" }
            assertNull(currentRes)
            assertTrue(committedCurrent)
            assertEquals("NPU_BUSY", lastError)

            // 3. Background prebuffer timeout (emitProgress = false) never pollutes foreground lastError.
            synchronized(stateLock) { lastError = null }
            var committedPrebuffer = true
            val prebufRes = gate.withPermit(
                enabled = true,
                cancelled = { false },
                onTimeout = {
                    committedPrebuffer = commitMusicErrorIfCurrent(
                        lock = stateLock,
                        destroyed = destroyed::get,
                        genGuard = genGuard,
                        expectedPlaybackGen = null,
                        emitProgress = false,
                        isStale = { false },
                        setError = { lastError = it },
                        error = "NPU_BUSY",
                    )
                },
            ) { "unexpected" }
            assertNull(prebufRes)
            assertFalse(committedPrebuffer)
            assertNull(lastError)

            // 4. Cancelled request waiting on permit skips onTimeout and native allocation completely.
            val cancelledDuringWait = java.util.concurrent.atomic.AtomicBoolean(false)
            val waiterStarted = java.util.concurrent.CountDownLatch(1)
            val timeoutFired = java.util.concurrent.atomic.AtomicBoolean(false)
            val allocated = java.util.concurrent.atomic.AtomicInteger(0)
            val cancelThread = Thread {
                val res = gate.withPermit(
                    enabled = true,
                    cancelled = {
                        waiterStarted.countDown()
                        cancelledDuringWait.get()
                    },
                    onTimeout = { timeoutFired.set(true) },
                ) {
                    allocated.incrementAndGet()
                }
                assertNull(res)
            }
            cancelThread.start()
            assertTrue(waiterStarted.await(2L, java.util.concurrent.TimeUnit.SECONDS))
            cancelledDuringWait.set(true)
            cancelThread.join(1_000L)
            assertFalse(cancelThread.isAlive)
            assertFalse(timeoutFired.get())
            assertEquals(0, allocated.get())
        } finally {
            gate.leave()
        }
    }

    @Test
    fun musicGenerationSlotCleansUpTokenOnStreamOpenFailureAndException() {
        val gate = PlaybackAdmission(500)
        val events = mutableListOf<String>()
        val tokenSlot = NativeCancelTokenSlot(
            cancelFn = { p -> events.add("cancel:$p") },
            freeFn = { p -> events.add("freeToken:$p") },
        )
        val streamSlot = ActiveStreamSlot(
            freeFn = { p -> events.add("freeStream:$p") },
        )

        // Simulated openMusicStream failure returning 0L after token publish.
        val openFailResult = gate.withPermit(enabled = true, cancelled = { false }) {
            tokenSlot.publish(7L)
            try {
                null
            } finally {
                events.add("poller:cancel")
                streamSlot.detachAndFree()
                tokenSlot.detachAndFree()
            }
        }
        assertNull(openFailResult)
        assertEquals(listOf("poller:cancel", "freeToken:7"), events)

        // Simulated exception while stream is active frees poller -> stream -> token -> permit.
        events.clear()
        val threw = runCatching {
            gate.withPermit(enabled = true, cancelled = { false }) {
                tokenSlot.publish(8L)
                try {
                    streamSlot.publish(18L)
                    throw IllegalStateException("read exploded")
                } finally {
                    events.add("poller:cancel")
                    streamSlot.detachAndFree()
                    tokenSlot.detachAndFree()
                }
            }
        }.isFailure
        assertTrue(threw)
        assertEquals(listOf("poller:cancel", "freeStream:18", "freeToken:8"), events)
        assertTrue(gate.enter { false })
        gate.leave()
    }

    @Test
    fun streamingSegmentPlaysChunkOneBeforeChunkTwoArrivesAndCrossfadesAtEof() {
        val seg = StreamingMusicSegment("s1", "lofi", 1L, estimatedDurationMs = 10_000L)
        val chunk1 = constantStereoPcm(24_000, 1000, -1000) // 0.5s
        val chunk2 = constantStereoPcm(24_000, 2000, -2000) // 0.5s
        val chunk1Played = java.util.concurrent.CountDownLatch(1)
        val releaseChunk2 = java.util.concurrent.CountDownLatch(1)
        val written = ByteArrayOutputStream()
        var outcome: StreamingLoopOutcome? = null

        val producer = Thread {
            assertTrue(seg.append(chunk1))
            assertTrue(releaseChunk2.await(2L, java.util.concurrent.TimeUnit.SECONDS))
            assertFalse(seg.append(chunk2))
            seg.markEof()
        }
        val consumer = Thread {
            outcome = runStreamingSegmentLoop(
                seg = seg,
                stepBytes = 3_840, // 20 ms
                crossfadeBytes = 4_000 * 4,
                isCurrent = { true },
                awaitIfPaused = {},
                consumeCrossfade = { false },
                takeBufferedNext = { null },
                writeChunk = { data, off, len ->
                    written.write(data, off, len)
                    if (written.size() >= 3_840) chunk1Played.countDown()
                    len
                },
                onProgress = { _, _ -> },
            )
        }
        producer.start()
        consumer.start()
        // Playback MUST begin immediately on chunk #1 while producer is still blocked on chunk #2.
        assertTrue(chunk1Played.await(1L, java.util.concurrent.TimeUnit.SECONDS))
        assertFalse(seg.isEof())
        releaseChunk2.countDown()
        producer.join(2_000L)
        consumer.join(2_000L)
        assertEquals(chunk1.size + chunk2.size, written.size())
        assertEquals(1_000L, seg.exactDurationMs)
        assertNull(outcome?.streamErrorCode)
        assertFalse(outcome?.writeFailed ?: true)

        // End-of-stream crossfade into bufferedNext blends tail of A with head of B.
        val segCf = StreamingMusicSegment("s2", "lofi", 2L, estimatedDurationMs = 2_000L)
        val tailSrc = constantStereoPcm(20_000, 10_000, 10_000)
        val nextSeg = BufferedMusicSegment("s3", "lofi", 3L, constantStereoPcm(20_000, -10_000, -10_000))
        segCf.append(tailSrc)
        segCf.markEof()
        val cfOut = ByteArrayOutputStream()
        var pendingNext: BufferedMusicSegment? = nextSeg
        val cfOutcome = runStreamingSegmentLoop(
            seg = segCf,
            stepBytes = 3_840,
            crossfadeBytes = 10_000 * 4,
            isCurrent = { true },
            awaitIfPaused = {},
            consumeCrossfade = { false },
            takeBufferedNext = { val b = pendingNext; pendingNext = null; b },
            writeChunk = { data, off, len -> cfOut.write(data, off, len); len },
            onProgress = { _, _ -> },
        )
        assertEquals(nextSeg, cfOutcome.nextSegment)
        assertEquals(10_000 * 4, cfOutcome.nextOffset)
        val cfBytes = cfOut.toByteArray()
        assertEquals(tailSrc.size, cfBytes.size)
        // Midpoint of equal-power crossfade between +10000 and -10000 is ~0.
        val midSample = readSample(cfBytes, 15_000, 0).toInt()
        assertTrue("midSample=$midSample", abs(midSample) < 50)
    }

    @Test
    fun streamingSegmentCancelPauseResumeAndErrorTerminateCleanly() {
        // 1. Mid-stream cancel wakes blocked producer/consumer immediately.
        val seg = StreamingMusicSegment("c1", "lofi", 1L, estimatedDurationMs = 30_000L)
        val active = java.util.concurrent.atomic.AtomicBoolean(true)
        val pauseSignal = PauseCrossfadeSignal()
        val wroteFirst = java.util.concurrent.CountDownLatch(1)
        val consumerDone = java.util.concurrent.CountDownLatch(1)
        val consumer = Thread {
            runStreamingSegmentLoop(
                seg = seg,
                stepBytes = 3_840,
                crossfadeBytes = 0,
                isCurrent = { active.get() },
                awaitIfPaused = { pauseSignal.awaitIfPaused { !active.get() } },
                consumeCrossfade = { pauseSignal.consumeCrossfade() },
                takeBufferedNext = { null },
                writeChunk = { _, _, len -> wroteFirst.countDown(); len },
                onProgress = { _, _ -> },
            )
            consumerDone.countDown()
        }
        consumer.start()
        seg.append(constantStereoPcm(2_000, 500, 500))
        assertTrue(wroteFirst.await(1L, java.util.concurrent.TimeUnit.SECONDS))

        // Pause -> resume -> cancel.
        pauseSignal.pause()
        seg.append(constantStereoPcm(2_000, 600, 600))
        pauseSignal.resume()
        active.set(false)
        seg.cancel()
        pauseSignal.wake()
        assertTrue(consumerDone.await(1L, java.util.concurrent.TimeUnit.SECONDS))
        assertTrue(seg.isCancelled())

        // 2. Error after chunk #1 plays chunk #1 cleanly then surfaces error code.
        val errSeg = StreamingMusicSegment("e1", "lofi", 2L, estimatedDurationMs = 5_000L)
        errSeg.append(constantStereoPcm(2_000, 700, 700))
        errSeg.markError("MUSIC_READ_FAILED:-3")
        var bytesPlayed = 0
        val errOutcome = runStreamingSegmentLoop(
            seg = errSeg,
            stepBytes = 3_840,
            crossfadeBytes = 0,
            isCurrent = { true },
            awaitIfPaused = {},
            consumeCrossfade = { false },
            takeBufferedNext = { null },
            writeChunk = { _, _, len -> bytesPlayed += len; len },
            onProgress = { _, _ -> },
        )
        assertEquals(2_000 * 4, bytesPlayed)
        assertEquals("MUSIC_READ_FAILED:-3", errOutcome.streamErrorCode)

        // 3. parseEstimatedDurationMs extracts valid duration_secs safely.
        assertEquals(30_000L, parseEstimatedDurationMs("""{"duration_secs":30.0,"caption":"x"}"""))
        assertEquals(12_500L, parseEstimatedDurationMs("""{"duration_secs":12.5}"""))
        assertEquals(0L, parseEstimatedDurationMs("""{"caption":"no duration"}"""))
        assertEquals(0L, parseEstimatedDurationMs("not-json"))
    }

    @Test
    fun p1RegressionTailChunkLossIsImpossibleWithAtomicPollOrStatus() {
        // P1-3: Repeatedly append a small tail chunk immediately followed by markEof()
        // and verify every single byte down to the last frame is delivered with zero truncation.
        repeat(20) { iter ->
            val seg = StreamingMusicSegment("tail_$iter", "lofi", iter.toLong(), 1_000L)
            val head = constantStereoPcm(300, 100, -100)
            val smallTail = constantStereoPcm(7, 777, -777) // 28 bytes (< stepBytes, non-round frame count)
            val written = ByteArrayOutputStream()
            val consumer = Thread {
                runStreamingSegmentLoop(
                    seg = seg,
                    stepBytes = 128,
                    crossfadeBytes = 400,
                    isCurrent = { true },
                    awaitIfPaused = {},
                    consumeCrossfade = { false },
                    takeBufferedNext = { null },
                    writeChunk = { data, off, len -> written.write(data, off, len); len },
                    onProgress = { _, _ -> },
                )
            }
            consumer.start()
            seg.append(head)
            Thread.yield()
            seg.append(smallTail)
            seg.markEof()
            consumer.join(2_000L)
            assertFalse(consumer.isAlive)
            val out = written.toByteArray()
            assertEquals("iter=$iter total bytes mismatch", head.size + smallTail.size, out.size)
            assertEquals(777, readSample(out, 306, 0).toInt())
            assertEquals(-777, readSample(out, 306, 1).toInt())
        }
    }

    @Test
    fun p1RegressionProducerExceptionWakesConsumerAndEmitsTerminalError() {
        // P1-4a: Exception BEFORE chunk #1 marks error and calls onError.
        val seg1 = StreamingMusicSegment("ex1", "lofi", 1L, 5_000L)
        var err1: String? = null
        runForegroundProducer(
            seg = seg1,
            isCurrent = { true },
            produce = { throw IllegalStateException("boom before chunk 1") },
            onEof = { throw AssertionError("unexpected eof") },
            onError = { err1 = it },
        )
        assertTrue(seg1.isError())
        assertTrue(err1!!.startsWith("MUSIC_PRODUCER_FAILED:IllegalStateException"))

        // P1-4b: Exception AFTER chunk #1 wakes waiting playLoop promptly with error.
        val seg2 = StreamingMusicSegment("ex2", "lofi", 2L, 5_000L)
        val chunk1 = constantStereoPcm(1_000, 300, -300)
        val consumerDone = java.util.concurrent.CountDownLatch(1)
        var consumerErr: String? = null
        val consumer = Thread {
            val out = runStreamingSegmentLoop(
                seg = seg2,
                stepBytes = 3_840,
                crossfadeBytes = 0,
                isCurrent = { true },
                awaitIfPaused = {},
                consumeCrossfade = { false },
                takeBufferedNext = { null },
                writeChunk = { _, _, len -> len },
                onProgress = { _, _ -> },
            )
            consumerErr = out.streamErrorCode
            consumerDone.countDown()
        }
        consumer.start()
        runForegroundProducer(
            seg = seg2,
            isCurrent = { true },
            produce = {
                seg2.append(chunk1)
                throw RuntimeException("boom after chunk 1")
            },
            onEof = { throw AssertionError("unexpected eof") },
            onError = {},
        )
        assertTrue(consumerDone.await(2L, java.util.concurrent.TimeUnit.SECONDS))
        assertTrue(seg2.isError())
        assertEquals("MUSIC_PRODUCER_FAILED:RuntimeException", consumerErr)
    }

    @Test
    fun p1RegressionPauseDuringCrossfadeAndPlaybackFailureCancellation() {
        // P1-5: Crossfade handoff must never overwrite paused state back to playing.
        val pauseSignal = PauseCrossfadeSignal()
        assertTrue(shouldResumeOnCrossfade(pauseSignal, "playing"))
        assertFalse(shouldResumeOnCrossfade(pauseSignal, "paused"))
        pauseSignal.pause()
        assertFalse(shouldResumeOnCrossfade(pauseSignal, "playing"))
        pauseSignal.resume()
        assertTrue(shouldResumeOnCrossfade(pauseSignal, "playing"))

        // P1-6: Fatal playback failure cancels foreground producer token, streaming segment,
        // AND invalidates/cancels active prebuffer.
        val events = mutableListOf<String>()
        val activeToken = NativeCancelTokenSlot({ events.add("activeCancel:$it") }, {})
        val prebufToken = NativeCancelTokenSlot({ events.add("prebufCancel:$it") }, {})
        activeToken.publish(11L)
        prebufToken.publish(22L)
        val guard = MusicGenerationGuard()
        val pg = guard.nextPlayback()
        val (pbPlay, pbGen) = guard.nextPrebuffer()
        assertTrue(guard.isPrebufferCurrent(pbPlay, pbGen))
        val seg = StreamingMusicSegment("f1", "lofi", 1L, 5_000L)
        pauseSignal.pause()

        val errorGen = abortPlaybackFailureState(
            activeToken = activeToken,
            prebufferToken = prebufToken,
            streamingSeg = seg,
            genGuard = guard,
            pauseSignal = pauseSignal,
        )
        assertEquals(listOf("activeCancel:11", "prebufCancel:22"), events)
        assertTrue(seg.isCancelled())
        assertFalse(guard.isPrebufferCurrent(pbPlay, pbGen))
        assertFalse(guard.isPlaybackCurrent(pg))
        assertTrue(guard.isPlaybackCurrent(errorGen))
        assertFalse(pauseSignal.paused)
        assertFalse(canAcceptPrebuffer(destroyed = false, state = "error"))
        assertFalse(canAcceptPrebuffer(destroyed = true, state = "playing"))
        assertTrue(canAcceptPrebuffer(destroyed = false, state = "idle"))
        assertTrue(canAcceptPrebuffer(destroyed = false, state = "paused"))
        assertTrue(canAcceptPrebuffer(destroyed = false, state = "playing"))
    }

    @Test
    fun r2RegressionPausedPlayLoopWakesOnPostChunkErrorAndStaleCrossfadeIsNoOp() {
        // R2 P1-2: Chunk #1 plays -> user pauses -> producer throws error ->
        // paused playLoop wakes immediately and exits with terminal error (no hang).
        val seg = StreamingMusicSegment("p1_2", "lofi", 1L, 5_000L)
        val pauseSignal = PauseCrossfadeSignal()
        val guard = MusicGenerationGuard()
        val myGen = guard.nextPlayback()
        val activeToken = NativeCancelTokenSlot({}, {})
        val prebufToken = NativeCancelTokenSlot({}, {})
        val wroteFirst = java.util.concurrent.CountDownLatch(1)
        val loopExited = java.util.concurrent.CountDownLatch(1)
        var terminalState = "playing"

        val consumer = Thread {
            runStreamingSegmentLoop(
                seg = seg,
                stepBytes = 3_840,
                crossfadeBytes = 0,
                isCurrent = { guard.isPlaybackCurrent(myGen) },
                awaitIfPaused = {
                    pauseSignal.awaitIfPaused {
                        !guard.isPlaybackCurrent(myGen) || seg.isError() || seg.isCancelled()
                    }
                },
                consumeCrossfade = { pauseSignal.consumeCrossfade() },
                takeBufferedNext = { null },
                writeChunk = { _, _, len -> wroteFirst.countDown(); len },
                onProgress = { _, _ -> },
            )
            loopExited.countDown()
        }
        consumer.start()
        seg.append(constantStereoPcm(1_000, 300, -300))
        assertTrue(wroteFirst.await(1L, java.util.concurrent.TimeUnit.SECONDS))
        pauseSignal.pause()
        terminalState = "paused"

        runForegroundProducer(
            seg = seg,
            isCurrent = { guard.isPlaybackCurrent(myGen) },
            produce = { throw IllegalStateException("npu exploded post-chunk-1") },
            onEof = { throw AssertionError("unexpected eof") },
            onError = {
                terminalState = "error"
                abortPlaybackFailureState(activeToken, prebufToken, seg, guard, pauseSignal)
            },
        )
        assertTrue("paused playLoop must wake promptly on producer error", loopExited.await(1L, java.util.concurrent.TimeUnit.SECONDS))
        assertEquals("error", terminalState)
        assertFalse(guard.isPlaybackCurrent(myGen))
        assertFalse(pauseSignal.paused)

        // R2 P1-3: Stale crossfade callback after stop / new track / destroy / pause is a strict no-op.
        assertTrue(canTransitionCrossfadeToPlaying(true, true, false, false, "playing"))
        assertFalse(canTransitionCrossfadeToPlaying(false, true, false, false, "playing"))
        assertFalse(canTransitionCrossfadeToPlaying(true, false, false, false, "playing"))
        assertFalse(canTransitionCrossfadeToPlaying(true, true, true, false, "playing"))
        assertFalse(canTransitionCrossfadeToPlaying(true, true, false, true, "playing"))
        assertFalse(canTransitionCrossfadeToPlaying(true, true, false, false, "paused"))

        // R2 P1-4: AudioTrack.write throwing an exception converts cleanly to -1 and records error.
        var recordedErr: String? = null
        val ret = writeAudioSafely(
            writeBlock = { throw IllegalStateException("track dead") },
            onException = { recordedErr = it },
        )
        assertEquals(-1, ret)
        assertEquals("AUDIO_WRITE_EXCEPTION:IllegalStateException", recordedErr)
    }

    @Test
    fun r3RegressionPrebufferAdmissionCrossfadeLockAndPollerDispatchGuard() {
        // R3 P1: Allow idle/paused/playing recovery, reject only destroyed or error with explicit reason.
        assertEquals(PrebufferAdmissionResult.ACCEPT, evaluatePrebufferAdmission(false, "idle", thermalAllowed = true))
        assertEquals(PrebufferAdmissionResult.ACCEPT, evaluatePrebufferAdmission(false, "paused", thermalAllowed = true))
        assertEquals(PrebufferAdmissionResult.ACCEPT, evaluatePrebufferAdmission(false, "playing", thermalAllowed = true))
        assertEquals(PrebufferAdmissionResult.REJECT_ERROR, evaluatePrebufferAdmission(false, "error", thermalAllowed = true))
        assertEquals(PrebufferAdmissionResult.REJECT_THERMAL, evaluatePrebufferAdmission(false, "idle", thermalAllowed = false))
        assertEquals(PrebufferAdmissionResult.REJECT_DESTROYED, evaluatePrebufferAdmission(true, "playing", thermalAllowed = true))

        // R3 P1: Exercise prebuffer submission emission contract on idle accept vs error reject.
        val emitted = mutableListOf<Map<String, Any?>>()
        fun simulatePrebuffer(destroyed: Boolean, state: String, segmentId: String, submitOk: Boolean = true): Boolean {
            return when (evaluatePrebufferAdmission(destroyed, state, thermalAllowed = true)) {
                PrebufferAdmissionResult.REJECT_DESTROYED -> false
                PrebufferAdmissionResult.REJECT_STOPPED -> {
                    emitted.add(
                        linkedMapOf(
                            "prebufferCancelled" to true,
                            "prebufferSegmentId" to segmentId,
                            "bufferedNext" to false,
                            "reason" to "stopped",
                        ),
                    )
                    false
                }
                PrebufferAdmissionResult.REJECT_ERROR -> {
                    emitted.add(
                        linkedMapOf(
                            "prebufferCancelled" to true,
                            "prebufferSegmentId" to segmentId,
                            "bufferedNext" to false,
                            "reason" to "error",
                        ),
                    )
                    false
                }
                PrebufferAdmissionResult.REJECT_THERMAL -> {
                    emitted.add(
                        linkedMapOf(
                            "prebufferCancelled" to true,
                            "prebufferSegmentId" to segmentId,
                            "bufferedNext" to false,
                            "reason" to "thermal_critical",
                        ),
                    )
                    false
                }
                PrebufferAdmissionResult.ACCEPT -> {
                    if (!submitOk) {
                        emitted.add(
                            linkedMapOf(
                                "prebufferCancelled" to true,
                                "prebufferSegmentId" to segmentId,
                                "bufferedNext" to false,
                                "reason" to "error",
                            ),
                        )
                        false
                    } else {
                        true
                    }
                }
            }
        }
        assertTrue(simulatePrebuffer(destroyed = false, state = "idle", segmentId = "seg_idle_retry"))
        assertTrue(emitted.isEmpty())
        assertFalse(simulatePrebuffer(destroyed = false, state = "error", segmentId = "seg_err"))
        assertEquals(1, emitted.size)
        assertEquals(true, emitted[0]["prebufferCancelled"])
        assertEquals("seg_err", emitted[0]["prebufferSegmentId"])
        assertEquals(false, emitted[0]["bufferedNext"])
        assertEquals("error", emitted[0]["reason"])
        assertFalse(simulatePrebuffer(destroyed = false, state = "playing", segmentId = "seg_exec_reject", submitOk = false))
        assertEquals(2, emitted.size)
        assertEquals("seg_exec_reject", emitted[1]["prebufferSegmentId"])
        assertEquals("error", emitted[1]["reason"])

        // R3 P2-1: Crossfade track.play() executes under the same lock as pause()/stop(),
        // so concurrent pause/stop prevents track.play() from running afterward.
        val lock = Any()
        var currentState = "playing"
        var paused = false
        val started = java.util.concurrent.CountDownLatch(1)
        val allowFinish = java.util.concurrent.CountDownLatch(1)
        val order = java.util.Collections.synchronizedList(mutableListOf<String>())
        val playThread = Thread {
            val ran = startCrossfadeTrackIfAllowed(
                lock = lock,
                canStart = { !paused && currentState != "paused" && currentState != "idle" },
                onStart = {
                    order.add("play_begin")
                    started.countDown()
                    assertTrue(allowFinish.await(1L, java.util.concurrent.TimeUnit.SECONDS))
                    order.add("play_end")
                },
            )
            assertTrue(ran)
        }
        playThread.start()
        assertTrue(started.await(1L, java.util.concurrent.TimeUnit.SECONDS))
        val pauseThread = Thread {
            synchronized(lock) {
                paused = true
                currentState = "paused"
                order.add("pause")
            }
        }
        pauseThread.start()
        Thread.sleep(25L)
        allowFinish.countDown()
        playThread.join(2_000L)
        pauseThread.join(2_000L)
        assertEquals(listOf("play_begin", "play_end", "pause"), order)
        // Once paused, subsequent crossfade start is strictly rejected.
        assertFalse(
            startCrossfadeTrackIfAllowed(
                lock = lock,
                canStart = { !paused && currentState != "paused" },
                onStart = { order.add("illegal_play") },
            ),
        )
        assertEquals(listOf("play_begin", "play_end", "pause"), order)

        // R3 P2-2: Queued poller snapshots are dropped on main-thread dispatch once state leaves "generating".
        assertTrue(shouldDispatchSnapshot(5L, 5L, destroyed = false, onlyIfGenerating = true, currentState = "generating"))
        assertFalse(shouldDispatchSnapshot(5L, 5L, destroyed = false, onlyIfGenerating = true, currentState = "playing"))
        assertFalse(shouldDispatchSnapshot(5L, 5L, destroyed = false, onlyIfGenerating = true, currentState = "paused"))
        assertFalse(shouldDispatchSnapshot(5L, 5L, destroyed = false, onlyIfGenerating = true, currentState = "idle"))
        assertFalse(shouldDispatchSnapshot(5L, 6L, destroyed = false, onlyIfGenerating = true, currentState = "generating"))
        assertFalse(shouldDispatchSnapshot(5L, 5L, destroyed = true, onlyIfGenerating = false, currentState = "playing"))
        assertTrue(shouldDispatchSnapshot(5L, 5L, destroyed = false, onlyIfGenerating = false, currentState = "playing"))
    }

    @Test
    fun r4RegressionExplicitStopRejectsLatePrebufferWhileNaturalEofAllowsIt() {
        assertFalse(canAcceptPrebuffer(destroyed = false, state = "idle", explicitlyStopped = true))
        assertTrue(canAcceptPrebuffer(destroyed = false, state = "idle", explicitlyStopped = false))
        assertEquals(
            PrebufferAdmissionResult.REJECT_STOPPED,
            evaluatePrebufferAdmission(
                destroyed = false,
                state = "idle",
                thermalAllowed = true,
                explicitlyStopped = true,
            ),
        )
        assertEquals(
            PrebufferAdmissionResult.ACCEPT,
            evaluatePrebufferAdmission(
                destroyed = false,
                state = "idle",
                thermalAllowed = true,
                explicitlyStopped = false,
            ),
        )

        var state = "playing"
        var explicitlyStopped = false
        var npuCalls = 0
        var fgsSyncCalls = 0
        val emitted = mutableListOf<Map<String, Any?>>()

        fun prebuffer(segmentId: String): Boolean {
            return when (evaluatePrebufferAdmission(false, state, thermalAllowed = true, explicitlyStopped = explicitlyStopped)) {
                PrebufferAdmissionResult.REJECT_DESTROYED -> false
                PrebufferAdmissionResult.REJECT_STOPPED -> {
                    emitted.add(
                        linkedMapOf(
                            "prebufferCancelled" to true,
                            "prebufferSegmentId" to segmentId,
                            "bufferedNext" to false,
                            "reason" to "stopped",
                        ),
                    )
                    if (!explicitlyStopped) fgsSyncCalls++
                    false
                }
                PrebufferAdmissionResult.REJECT_ERROR -> false
                PrebufferAdmissionResult.REJECT_THERMAL -> false
                PrebufferAdmissionResult.ACCEPT -> {
                    npuCalls++
                    true
                }
            }
        }

        // 1. Explicit stop() -> idle with explicitlyStopped=true rejects late prebufferNext()
        //    with zero NPU invocation and zero FGS start/sync.
        state = "idle"
        explicitlyStopped = true
        assertFalse(prebuffer("late_after_stop"))
        assertEquals(0, npuCalls)
        assertEquals(0, fgsSyncCalls)
        assertEquals(1, emitted.size)
        assertEquals(true, emitted[0]["prebufferCancelled"])
        assertEquals("late_after_stop", emitted[0]["prebufferSegmentId"])
        assertEquals(false, emitted[0]["bufferedNext"])
        assertEquals("stopped", emitted[0]["reason"])

        // 2. Starting new playback clears explicitlyStopped -> natural EOF idle (explicitlyStopped=false)
        //    still accepts prebufferNext() for thermal recovery / late retry.
        explicitlyStopped = false
        state = "idle"
        assertTrue(prebuffer("natural_eof_retry"))
        assertEquals(1, npuCalls)
    }

    @Test
    fun parseEstimatedDurationMsMatchesStrictJsonRulesAndClamps() {
        // String numeric value & clamping bounds [1_000, 600_000].
        assertEquals(15_000L, parseEstimatedDurationMs("""{"duration_secs":"15.0"}"""))
        assertEquals(1_000L, parseEstimatedDurationMs("""{"duration_secs":0.2}"""))
        assertEquals(600_000L, parseEstimatedDurationMs("""{"duration_secs":999.0}"""))
        // Duplicate key keeps last value (matches allowDuplicateKeys = true).
        assertEquals(20_000L, parseEstimatedDurationMs("""{"duration_secs":5,"duration_secs":20}"""))
        // Non-positive, non-numeric, or malformed JSON returns 0L.
        assertEquals(0L, parseEstimatedDurationMs("""{"duration_secs":0}"""))
        assertEquals(0L, parseEstimatedDurationMs("""{"duration_secs":-5}"""))
        assertEquals(0L, parseEstimatedDurationMs("""{"duration_secs":"abc"}"""))
        assertEquals(0L, parseEstimatedDurationMs("""{"duration_secs":[]}"""))
        assertEquals(0L, parseEstimatedDurationMs("""{"duration_secs":null}"""))
        // Large integer overflows to Double cleanly and clamps to max 600_000 ms.
        assertEquals(600_000L, parseEstimatedDurationMs("""{"duration_secs":99999999999999999999999}"""))
    }
}
