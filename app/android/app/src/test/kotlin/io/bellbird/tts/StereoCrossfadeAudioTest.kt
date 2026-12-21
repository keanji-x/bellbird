package io.bellbird.tts

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.ByteArrayOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.abs
import kotlin.math.sqrt
import kotlin.io.path.createTempDirectory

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
}
