package io.bellbird.tts

import io.bellbird.tts.music.BufferedMusicSegment
import io.bellbird.tts.music.CrossfadeTrigger
import io.bellbird.tts.music.DualSlotPlaybackCoordinator
import io.bellbird.tts.music.MusicGenerationGuard
import io.bellbird.tts.music.MusicPrebufferThermalGate
import io.bellbird.tts.music.MusicSessionCache
import io.bellbird.tts.music.PauseCrossfadeSignal
import io.bellbird.tts.music.RollingStereoPcmBuffer
import io.bellbird.tts.music.StatefulHeadFadeIn
import io.bellbird.tts.music.StereoCrossfadeMixer
import io.bellbird.tts.music.StreamingMusicSegment
import io.bellbird.tts.music.TrackTransitionStyle
import io.bellbird.tts.music.resolveStreamEofCacheCursor
import io.bellbird.tts.music.resolveTrackTransitionStyle
import io.bellbird.tts.music.runBufferedSegmentLoop
import io.bellbird.tts.music.runStreamingSegmentLoop
import java.io.ByteArrayOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.file.Files
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong
import kotlin.math.abs
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class MusicWave4TransitionsTest {
    private fun constantStereoPcm(frames: Int, left: Short, right: Short = left): ByteArray {
        val bb = ByteBuffer.allocate(frames * StereoCrossfadeMixer.FRAME_BYTES)
            .order(ByteOrder.LITTLE_ENDIAN)
        repeat(frames) {
            bb.putShort(left)
            bb.putShort(right)
        }
        return bb.array()
    }

    private fun readSample(buf: ByteArray, frame: Int, ch: Int): Short =
        ByteBuffer.wrap(buf, frame * StereoCrossfadeMixer.FRAME_BYTES + ch * 2, 2)
            .order(ByteOrder.LITTLE_ENDIAN)
            .short

    @Test
    fun dspConstantsAndPureFadeSilenceHelpersAreExactAndNonMutating() {
        assertEquals(57_600, StereoCrossfadeMixer.ALBUM_TAIL_FADE_FRAMES)
        assertEquals(28_800, StereoCrossfadeMixer.ALBUM_GAP_FRAMES)
        assertEquals(7_200, StereoCrossfadeMixer.ALBUM_HEAD_FADE_FRAMES)
        assertEquals(12_000, StereoCrossfadeMixer.MANUAL_SKIP_FADE_FRAMES)

        val src = constantStereoPcm(1_000, 10_000, -10_000)
        val snapshot = src.copyOf()

        val fadedOut = StereoCrossfadeMixer.applyCosineFadeOut(src, fadeFrames = 200)
        assertEquals(src.size, fadedOut.size)
        assertArrayEquals(snapshot, src)
        assertEquals(10_000, readSample(fadedOut, 0, 0).toInt())
        assertEquals(10_000, readSample(fadedOut, 800, 0).toInt())
        assertEquals(0, readSample(fadedOut, 999, 0).toInt())
        assertEquals(0, readSample(fadedOut, 999, 1).toInt())
        val midOut = abs(readSample(fadedOut, 900, 0).toDouble())
        assertTrue("midOut=$midOut", midOut in 6_900.0..7_200.0)

        val fadedIn = StereoCrossfadeMixer.applyCosineFadeIn(src, fadeFrames = 200)
        assertEquals(src.size, fadedIn.size)
        assertArrayEquals(snapshot, src)
        assertEquals(0, readSample(fadedIn, 0, 0).toInt())
        assertEquals(0, readSample(fadedIn, 0, 1).toInt())
        assertEquals(10_000, readSample(fadedIn, 199, 0).toInt())
        assertEquals(10_000, readSample(fadedIn, 500, 0).toInt())
        val midIn = abs(readSample(fadedIn, 100, 0).toDouble())
        assertTrue("midIn=$midIn", midIn in 6_900.0..7_200.0)

        val shortUnaligned = ByteArray(10 * StereoCrossfadeMixer.FRAME_BYTES + 3) { 0x10 }
        val clampedOut = StereoCrossfadeMixer.applyCosineFadeOut(shortUnaligned, fadeFrames = 500)
        assertEquals(10 * StereoCrossfadeMixer.FRAME_BYTES, clampedOut.size)
        assertEquals(0, readSample(clampedOut, 9, 0).toInt())
        val clampedIn = StereoCrossfadeMixer.applyCosineFadeIn(shortUnaligned, fadeFrames = 500)
        assertEquals(10 * StereoCrossfadeMixer.FRAME_BYTES, clampedIn.size)
        assertEquals(0, readSample(clampedIn, 0, 0).toInt())

        val oneFrame = constantStereoPcm(1, 8_000, -8_000)
        assertEquals(0, readSample(StereoCrossfadeMixer.applyCosineFadeOut(oneFrame, 10), 0, 0).toInt())
        assertEquals(0, readSample(StereoCrossfadeMixer.applyCosineFadeIn(oneFrame, 10), 0, 0).toInt())

        val silence = StereoCrossfadeMixer.silenceBytes(StereoCrossfadeMixer.ALBUM_GAP_FRAMES)
        assertEquals(StereoCrossfadeMixer.ALBUM_GAP_BYTES, silence.size)
        assertTrue(silence.all { it == 0.toByte() })
        assertEquals(0, StereoCrossfadeMixer.silenceBytes(-5).size)
    }

    @Test
    fun resolveTransitionStyleMatrix() {
        assertEquals(
            TrackTransitionStyle.MANUAL_SKIP_CROSSFADE,
            resolveTrackTransitionStyle(manualSkip = true),
        )
        assertEquals(
            TrackTransitionStyle.MANUAL_SKIP_CROSSFADE,
            resolveTrackTransitionStyle(
                manualSkip = true,
                preferredStyle = TrackTransitionStyle.HARMONIC_SOFT_BLEND,
            ),
        )
        assertEquals(
            TrackTransitionStyle.HARMONIC_SOFT_BLEND,
            resolveTrackTransitionStyle(
                manualSkip = false,
                preferredStyle = TrackTransitionStyle.HARMONIC_SOFT_BLEND,
            ),
        )
        assertEquals(
            TrackTransitionStyle.ALBUM_BREATHING_GAP,
            resolveTrackTransitionStyle(manualSkip = false),
        )
    }

    @Test
    fun albumBreathingGapOutputsExactTailFadeSilenceAndHeadFadeWithoutMutatingSource() {
        val framesA = StereoCrossfadeMixer.ALBUM_TAIL_FADE_FRAMES
        val framesB = StereoCrossfadeMixer.ALBUM_HEAD_FADE_FRAMES + 100
        val pcmA = constantStereoPcm(framesA, 12_000, -12_000)
        val pcmB = constantStereoPcm(framesB, 9_000, -9_000)
        val copyB = pcmB.copyOf()

        val segA = StreamingMusicSegment("a", "lofi_piano", 1L, estimatedDurationMs = 1_200L)
        segA.append(pcmA)
        segA.markEof()
        val segB = BufferedMusicSegment("b", "city_pop", 2L, pcmB)

        val rawOut = ByteArrayOutputStream()
        val transitionOut = ByteArrayOutputStream()
        var next: BufferedMusicSegment? = segB
        val outcome = runStreamingSegmentLoop(
            seg = segA,
            stepBytes = 3_840,
            crossfadeBytes = StereoCrossfadeMixer.ALBUM_TAIL_FADE_BYTES,
            isCurrent = { true },
            awaitIfPaused = {},
            consumeCrossfade = { false },
            takeStagedReplay = { val r = next; next = null; r },
            writeChunk = { d, o, l -> rawOut.write(d, o, l); l },
            writeTransitionChunk = { d, o, l -> transitionOut.write(d, o, l); l },
            onProgress = { _, _ -> },
        )

        assertEquals(segB, outcome.nextSegment)
        assertEquals(TrackTransitionStyle.ALBUM_BREATHING_GAP, outcome.handoffTransitionStyle)
        assertEquals(StereoCrossfadeMixer.ALBUM_HEAD_FADE_BYTES, outcome.nextOffset)
        assertEquals(0, rawOut.size())
        assertArrayEquals(copyB, segB.pcm)

        val tx = transitionOut.toByteArray()
        val expectedBytes =
            StereoCrossfadeMixer.ALBUM_TAIL_FADE_BYTES +
                StereoCrossfadeMixer.ALBUM_GAP_BYTES +
                StereoCrossfadeMixer.ALBUM_HEAD_FADE_BYTES
        assertEquals(expectedBytes, tx.size)
        assertEquals(12_000, readSample(tx, 0, 0).toInt())
        assertEquals(0, readSample(tx, StereoCrossfadeMixer.ALBUM_TAIL_FADE_FRAMES - 1, 0).toInt())

        val gapStartFrame = StereoCrossfadeMixer.ALBUM_TAIL_FADE_FRAMES
        val gapEndFrame = gapStartFrame + StereoCrossfadeMixer.ALBUM_GAP_FRAMES
        assertEquals(0, readSample(tx, gapStartFrame, 0).toInt())
        assertEquals(0, readSample(tx, (gapStartFrame + gapEndFrame) / 2, 0).toInt())
        assertEquals(0, readSample(tx, gapEndFrame - 1, 0).toInt())

        assertEquals(0, readSample(tx, gapEndFrame, 0).toInt())
        assertEquals(
            9_000,
            readSample(tx, gapEndFrame + StereoCrossfadeMixer.ALBUM_HEAD_FADE_FRAMES - 1, 0).toInt(),
        )
    }

    @Test
    fun albumBreathingGapInterruptsImmediatelyOnStopOrManualSkip() {
        val pcmA = constantStereoPcm(2_000, 10_000)
        val pcmB = constantStereoPcm(2_000, 8_000)

        val active = AtomicBoolean(true)
        val chunksWritten = AtomicInteger(0)
        val segStopA = StreamingMusicSegment("sa", "lofi", 1L, 1_000L)
        segStopA.append(pcmA)
        segStopA.markEof()
        var pendingStop: BufferedMusicSegment? = BufferedMusicSegment("sb", "jazz", 2L, pcmB)
        val stopOutcome = runStreamingSegmentLoop(
            seg = segStopA,
            stepBytes = 3_840,
            crossfadeBytes = pcmA.size,
            isCurrent = { active.get() },
            awaitIfPaused = {},
            consumeCrossfade = { false },
            takeStagedReplay = { val r = pendingStop; pendingStop = null; r },
            writeChunk = { _, _, l ->
                if (chunksWritten.incrementAndGet() >= 2) {
                    active.set(false)
                }
                l
            },
            onProgress = { _, _ -> },
        )
        assertTrue(stopOutcome.nextSegment == null)
        assertFalse(stopOutcome.writeFailed)
        assertTrue("Expected immediate interrupt, wrote ${chunksWritten.get()} chunks", chunksWritten.get() <= 3)

        val segSkipA = StreamingMusicSegment("ka", "lofi", 1L, 1_000L)
        segSkipA.append(pcmA)
        segSkipA.markEof()
        val skipOut = ByteArrayOutputStream()
        val calls = AtomicInteger(0)
        var pendingSkip: BufferedMusicSegment? = BufferedMusicSegment("kb", "jazz", 2L, pcmB)
        val skipOutcome = runStreamingSegmentLoop(
            seg = segSkipA,
            stepBytes = 3_840,
            crossfadeBytes = pcmA.size,
            isCurrent = { true },
            awaitIfPaused = {},
            consumeCrossfade = { false },
            consumeCrossfadeTrigger = {
                if (calls.incrementAndGet() >= 4) CrossfadeTrigger.MANUAL else CrossfadeTrigger.NONE
            },
            takeStagedReplay = { val r = pendingSkip; pendingSkip = null; r },
            writeChunk = { d, o, l -> skipOut.write(d, o, l); l },
            onProgress = { _, _ -> },
        )
        assertEquals("kb", skipOutcome.nextSegment?.segmentId)
        assertEquals(0, skipOutcome.nextOffset)
        assertTrue(
            "Silence gap must be cut short on manual skip; bytes=${skipOut.size()}",
            skipOut.size() < pcmA.size + StereoCrossfadeMixer.ALBUM_GAP_BYTES,
        )
    }

    @Test
    fun manualSkipUsesExact250msCrispCrossfadeInBufferedLoop() {
        val frames = StereoCrossfadeMixer.SAMPLE_RATE
        val segA = BufferedMusicSegment("m1", "lofi_piano", 1L, constantStereoPcm(frames, 10_000))
        val segB = BufferedMusicSegment("m2", "city_pop", 2L, constantStereoPcm(frames, -10_000))
        val signal = PauseCrossfadeSignal()
        val rawOut = ByteArrayOutputStream()
        val txOut = ByteArrayOutputStream()
        var pending: BufferedMusicSegment? = segB
        var triggered = false

        val outcome = runBufferedSegmentLoop(
            activeSeg = segA,
            startOffset = 0,
            stepBytes = 3_840,
            crossfadeBytes = StereoCrossfadeMixer.ALBUM_TAIL_FADE_BYTES,
            isCurrent = { true },
            awaitIfPaused = {},
            consumeCrossfade = { false },
            consumeCrossfadeTrigger = { signal.consumeCrossfadeRequest() },
            hasStagedNext = { pending != null },
            takeStagedReplay = { val r = pending; pending = null; r },
            writeChunk = { d, o, l ->
                rawOut.write(d, o, l)
                if (!triggered) {
                    triggered = true
                    signal.requestCrossfadeAndWake(manual = true)
                }
                l
            },
            writeTransitionChunk = { d, o, l -> txOut.write(d, o, l); l },
            onProgress = {},
        )
        assertEquals(TrackTransitionStyle.MANUAL_SKIP_CROSSFADE, outcome.handoffTransitionStyle)
        assertEquals(segB, outcome.nextBuffered)
        assertEquals(StereoCrossfadeMixer.MANUAL_SKIP_FADE_BYTES, outcome.nextOffset)
        assertEquals(StereoCrossfadeMixer.MANUAL_SKIP_FADE_BYTES, txOut.size())
        val mid = readSample(txOut.toByteArray(), StereoCrossfadeMixer.MANUAL_SKIP_FADE_FRAMES / 2, 0).toInt()
        assertTrue("mid=$mid", abs(mid) < 50)
    }

    @Test
    fun p1_1_seekDuringTailFadeAndSilenceGapAbortsTransitionRestoresBAndStaysOnA() {
        val framesA = StereoCrossfadeMixer.ALBUM_TAIL_FADE_FRAMES
        val pcmA = constantStereoPcm(framesA, 11_000, -11_000)
        val pcmB = constantStereoPcm(StereoCrossfadeMixer.SAMPLE_RATE / 2, 7_000, -7_000)

        val segA1 = StreamingMusicSegment("seek_a1", "lofi_piano", 1L, estimatedDurationMs = 1_200L)
        segA1.append(pcmA)
        segA1.markEof()
        var pendingB1: BufferedMusicSegment? = BufferedMusicSegment("seek_b1", "city_pop", 2L, pcmB)
        var restoredB1: BufferedMusicSegment? = null
        val seekTarget1 = AtomicInteger(-1)
        val seekFlushes1 = AtomicInteger(0)
        val txChunks1 = AtomicInteger(0)
        val seekFired1 = AtomicBoolean(false)

        val out1 = runStreamingSegmentLoop(
            seg = segA1,
            stepBytes = 3_840,
            crossfadeBytes = StereoCrossfadeMixer.ALBUM_TAIL_FADE_BYTES,
            isCurrent = { true },
            awaitIfPaused = {},
            consumeCrossfade = { false },
            takeStagedReplay = { val r = pendingB1; pendingB1 = null; r },
            restoreStagedReplay = { restoredB1 = it; pendingB1 = it },
            writeChunk = { _, _, l -> l },
            writeTransitionChunk = { _, _, l ->
                if (txChunks1.incrementAndGet() == 5 && seekFired1.compareAndSet(false, true)) {
                    seekTarget1.set(0)
                }
                l
            },
            consumeSeekOffset = { val v = seekTarget1.getAndSet(-1); if (v >= 0) v else null },
            hasPendingSeek = { seekTarget1.get() >= 0 },
            readSeekedAt = { off, dst, maxLen ->
                if (off >= pcmA.size) 0
                else {
                    val take = minOf(maxLen, pcmA.size - off)
                    pcmA.copyInto(dst, 0, off, off + take)
                    take
                }
            },
            onSeekFlush = { seekFlushes1.incrementAndGet() },
            onProgress = { _, _ -> },
        )
        assertEquals(1, seekFlushes1.get())
        assertEquals("seek_b1", restoredB1?.segmentId)
        assertEquals("seek_b1", out1.nextSegment?.segmentId)
        assertEquals(TrackTransitionStyle.ALBUM_BREATHING_GAP, out1.handoffTransitionStyle)

        val segA2 = StreamingMusicSegment("seek_a2", "lofi_piano", 1L, estimatedDurationMs = 1_200L)
        segA2.append(pcmA)
        segA2.markEof()
        var pendingB2: BufferedMusicSegment? = BufferedMusicSegment("seek_b2", "city_pop", 2L, pcmB)
        var restoredB2: BufferedMusicSegment? = null
        val seekTarget2 = AtomicInteger(-1)
        val seekFlushes2 = AtomicInteger(0)
        val txChunks2 = AtomicInteger(0)
        val seekFired2 = AtomicBoolean(false)

        val out2 = runStreamingSegmentLoop(
            seg = segA2,
            stepBytes = 3_840,
            crossfadeBytes = StereoCrossfadeMixer.ALBUM_TAIL_FADE_BYTES,
            isCurrent = { true },
            awaitIfPaused = {},
            consumeCrossfade = { false },
            takeStagedReplay = { val r = pendingB2; pendingB2 = null; r },
            restoreStagedReplay = { restoredB2 = it; pendingB2 = it },
            writeChunk = { _, _, l -> l },
            writeTransitionChunk = { _, _, l ->
                if (txChunks2.incrementAndGet() == 65 && seekFired2.compareAndSet(false, true)) {
                    seekTarget2.set(0)
                }
                l
            },
            consumeSeekOffset = { val v = seekTarget2.getAndSet(-1); if (v >= 0) v else null },
            hasPendingSeek = { seekTarget2.get() >= 0 },
            readSeekedAt = { off, dst, maxLen ->
                if (off >= pcmA.size) 0
                else {
                    val take = minOf(maxLen, pcmA.size - off)
                    pcmA.copyInto(dst, 0, off, off + take)
                    take
                }
            },
            onSeekFlush = { seekFlushes2.incrementAndGet() },
            onProgress = { _, _ -> },
        )
        assertEquals(1, seekFlushes2.get())
        assertEquals("seek_b2", restoredB2?.segmentId)
        assertEquals("seek_b2", out2.nextSegment?.segmentId)
    }

    @Test
    fun p1_2_reportsFullPlayedDurationThroughTailFade() {
        val framesA = StereoCrossfadeMixer.SAMPLE_RATE * 2
        val framesB = StereoCrossfadeMixer.SAMPLE_RATE
        val segA = StreamingMusicSegment("dur_a", "lofi_piano", 1L, estimatedDurationMs = 2_000L)
        segA.append(constantStereoPcm(framesA, 10_000))
        segA.markEof()
        val segB = BufferedMusicSegment("dur_b", "city_pop", 2L, constantStereoPcm(framesB, 8_000))
        var maxReportedPos = 0L
        var pending: BufferedMusicSegment? = segB

        runStreamingSegmentLoop(
            seg = segA,
            stepBytes = 3_840,
            crossfadeBytes = StereoCrossfadeMixer.ALBUM_TAIL_FADE_BYTES,
            isCurrent = { true },
            awaitIfPaused = {},
            consumeCrossfade = { false },
            takeStagedReplay = { val r = pending; pending = null; r },
            writeChunk = { _, _, l -> l },
            onProgress = { posMs, _ ->
                if (posMs > maxReportedPos) maxReportedPos = posMs
            },
        )
        assertEquals(2_000L, maxReportedPos)
    }

    @Test
    fun p2_1_replayToEofStillExecutesAlbumFade() {
        val framesA = StereoCrossfadeMixer.SAMPLE_RATE * 2
        val pcmA = constantStereoPcm(framesA, 10_000)
        val pcmB = constantStereoPcm(StereoCrossfadeMixer.SAMPLE_RATE, -10_000)

        val segA1 = StreamingMusicSegment("rp_a1", "lofi_piano", 1L, 2_000L)
        segA1.append(pcmA)
        segA1.markEof()
        val tx1 = ByteArrayOutputStream()
        var next1: BufferedMusicSegment? = BufferedMusicSegment("rp_b1", "city_pop", 2L, pcmB)
        var seek1: Int? = StereoCrossfadeMixer.SAMPLE_RATE / 2 * StereoCrossfadeMixer.FRAME_BYTES
        val out1 = runStreamingSegmentLoop(
            seg = segA1,
            stepBytes = 3_840,
            crossfadeBytes = StereoCrossfadeMixer.ALBUM_TAIL_FADE_BYTES,
            isCurrent = { true },
            awaitIfPaused = {},
            consumeCrossfade = { false },
            takeStagedReplay = { val r = next1; next1 = null; r },
            writeChunk = { _, _, l -> l },
            writeTransitionChunk = { d, o, l -> tx1.write(d, o, l); l },
            consumeSeekOffset = { val v = seek1; seek1 = null; v },
            hasPendingSeek = { seek1 != null },
            readSeekedAt = { off, dst, maxLen ->
                if (off >= pcmA.size) 0
                else {
                    val take = minOf(maxLen, pcmA.size - off)
                    pcmA.copyInto(dst, 0, off, off + take)
                    take
                }
            },
            onProgress = { _, _ -> },
        )
        assertEquals(TrackTransitionStyle.ALBUM_BREATHING_GAP, out1.handoffTransitionStyle)
        assertEquals(
            StereoCrossfadeMixer.ALBUM_TAIL_FADE_BYTES +
                StereoCrossfadeMixer.ALBUM_GAP_BYTES +
                StereoCrossfadeMixer.ALBUM_HEAD_FADE_BYTES,
            tx1.size(),
        )
    }

    @Test
    fun p2_2_statefulHeadFadeInIncreasesMonotonicallyAcrossEight20msChunks() {
        val chunkFrames = StereoCrossfadeMixer.SAMPLE_RATE / 50
        val chunkBytes = chunkFrames * StereoCrossfadeMixer.FRAME_BYTES
        val totalChunks = 8
        val input = constantStereoPcm(chunkFrames, 10_000, -10_000)
        val writer = StatefulHeadFadeIn(StereoCrossfadeMixer.ALBUM_HEAD_FADE_FRAMES)
        val out = ByteArrayOutputStream()
        val rawRecorded = ByteArrayOutputStream()

        repeat(totalChunks) {
            writer.write(
                data = input,
                off = 0,
                len = chunkBytes,
                writeFaded = { d, o, l -> out.write(d, o, l); l },
                writeRaw = { d, o, l -> out.write(d, o, l); rawRecorded.write(d, o, l); l },
                onRawWrittenForFaded = { d, o, l -> rawRecorded.write(d, o, l) },
            )
        }
        assertFalse(writer.isActive)
        val fadedBytes = out.toByteArray()
        assertEquals(totalChunks * chunkBytes, fadedBytes.size)
        val rawBytes = rawRecorded.toByteArray()
        assertEquals(totalChunks * chunkBytes, rawBytes.size)
        for (frame in 0 until totalChunks * chunkFrames) {
            assertEquals(10_000, readSample(rawBytes, frame, 0).toInt())
        }
        var prev = -1
        for (frame in 0 until totalChunks * chunkFrames) {
            val s = readSample(fadedBytes, frame, 0).toInt()
            assertTrue("Non-monotonic at frame=$frame: prev=$prev cur=$s", s >= prev)
            prev = s
        }
        assertEquals(0, readSample(fadedBytes, 0, 0).toInt())
        assertEquals(10_000, readSample(fadedBytes, StereoCrossfadeMixer.ALBUM_HEAD_FADE_FRAMES - 1, 0).toInt())
        assertEquals(10_000, readSample(fadedBytes, totalChunks * chunkFrames - 1, 0).toInt())
    }

    @Test
    fun p2_3_rollingBufferReceivesCompleteUnfadedRawTailAndHeadWithoutSilenceGap() {
        val framesA = StereoCrossfadeMixer.ALBUM_TAIL_FADE_FRAMES
        val framesB = StereoCrossfadeMixer.ALBUM_HEAD_FADE_FRAMES
        val pcmA = constantStereoPcm(framesA, 12_000, -12_000)
        val pcmB = constantStereoPcm(framesB, 9_000, -9_000)
        val segA = StreamingMusicSegment("raw_a", "lofi_piano", 1L, 1_200L)
        segA.append(pcmA)
        segA.markEof()
        val segB = BufferedMusicSegment("raw_b", "city_pop", 2L, pcmB)
        var pending: BufferedMusicSegment? = segB
        val rollingOut = ByteArrayOutputStream()
        val txOut = ByteArrayOutputStream()

        val outcome = runStreamingSegmentLoop(
            seg = segA,
            stepBytes = 3_840,
            crossfadeBytes = StereoCrossfadeMixer.ALBUM_TAIL_FADE_BYTES,
            isCurrent = { true },
            awaitIfPaused = {},
            consumeCrossfade = { false },
            takeStagedReplay = { val r = pending; pending = null; r },
            writeChunk = { d, o, l -> rollingOut.write(d, o, l); l },
            writeTransitionChunk = { d, o, l -> txOut.write(d, o, l); l },
            onRawRollingChunk = { d, o, l -> rollingOut.write(d, o, l) },
            onProgress = { _, _ -> },
        )
        assertEquals(TrackTransitionStyle.ALBUM_BREATHING_GAP, outcome.handoffTransitionStyle)
        val rollingBytes = rollingOut.toByteArray()
        assertEquals(pcmA.size + pcmB.size, rollingBytes.size)
        assertArrayEquals(pcmA, rollingBytes.copyOfRange(0, pcmA.size))
        assertArrayEquals(pcmB, rollingBytes.copyOfRange(pcmA.size, rollingBytes.size))
        assertEquals(
            StereoCrossfadeMixer.ALBUM_TAIL_FADE_BYTES +
                StereoCrossfadeMixer.ALBUM_GAP_BYTES +
                StereoCrossfadeMixer.ALBUM_HEAD_FADE_BYTES,
            txOut.size(),
        )
    }

    @Test
    fun r2_p1_3_seekInFinal20msSilenceChunkAbortsHandoffAndStaysOnA() {
        val framesA = StereoCrossfadeMixer.ALBUM_TAIL_FADE_FRAMES
        val pcmA = constantStereoPcm(framesA, 11_000)
        val pcmB = constantStereoPcm(StereoCrossfadeMixer.SAMPLE_RATE / 2, 7_000)
        val silenceChunks = StereoCrossfadeMixer.ALBUM_GAP_FRAMES / (StereoCrossfadeMixer.SAMPLE_RATE / 50)
        val finalSilenceChunkIndex = 60 + silenceChunks

        val segA1 = StreamingMusicSegment("fin_a1", "lofi_piano", 1L, 1_200L)
        segA1.append(pcmA)
        segA1.markEof()
        var pendingB1: BufferedMusicSegment? = BufferedMusicSegment("fin_b1", "city_pop", 2L, pcmB)
        var restoredB1: BufferedMusicSegment? = null
        val seek1 = AtomicInteger(-1)
        val flushes1 = AtomicInteger(0)
        val txCount1 = AtomicInteger(0)
        val fired1 = AtomicBoolean(false)

        runStreamingSegmentLoop(
            seg = segA1,
            stepBytes = 3_840,
            crossfadeBytes = StereoCrossfadeMixer.ALBUM_TAIL_FADE_BYTES,
            isCurrent = { true },
            awaitIfPaused = {},
            consumeCrossfade = { false },
            takeStagedReplay = { val r = pendingB1; pendingB1 = null; r },
            restoreStagedReplay = { restoredB1 = it; pendingB1 = it },
            writeChunk = { _, _, l -> l },
            writeTransitionChunk = { _, _, l ->
                if (txCount1.incrementAndGet() == finalSilenceChunkIndex && fired1.compareAndSet(false, true)) {
                    seek1.set(0)
                }
                l
            },
            consumeSeekOffset = { val v = seek1.getAndSet(-1); if (v >= 0) v else null },
            hasPendingSeek = { seek1.get() >= 0 },
            readSeekedAt = { off, dst, maxLen ->
                if (off >= pcmA.size) 0
                else {
                    val take = minOf(maxLen, pcmA.size - off)
                    pcmA.copyInto(dst, 0, off, off + take)
                    take
                }
            },
            onSeekFlush = { flushes1.incrementAndGet() },
            onProgress = { _, _ -> },
        )
        assertEquals(1, flushes1.get())
        assertEquals("fin_b1", restoredB1?.segmentId)
    }

    @Test
    fun r2_p1_4_manualCrossfadeReturnsAlreadyTransitioningDuringActiveOrRecentHandoff() {
        val lock = Any()
        var now = 5_000L
        val coord = DualSlotPlaybackCoordinator(
            stateLock = lock,
            genGuard = MusicGenerationGuard(),
            producerGen = AtomicLong(1L),
            livenessTransitionSeq = AtomicLong(0L),
            pauseSignal = PauseCrossfadeSignal(),
            thermalGate = MusicPrebufferThermalGate(),
            destroyed = AtomicBoolean(false),
            nowMs = { now },
        )

        synchronized(lock) {
            coord.state = "playing"
            coord.transitionInProgress = true
            val r1 = coord.prepareCrossfadeOrPromotionLocked(automatic = false, activePlayLoop = true)
            assertEquals(DualSlotPlaybackCoordinator.CrossfadePlan.Rejected("ALREADY_TRANSITIONING"), r1)

            coord.transitionInProgress = false
            coord.launchingBufferedNext = true
            val r2 = coord.prepareCrossfadeOrPromotionLocked(automatic = false, activePlayLoop = true)
            assertEquals(DualSlotPlaybackCoordinator.CrossfadePlan.Rejected("ALREADY_TRANSITIONING"), r2)

            coord.launchingBufferedNext = false
            coord.lastHandoffCompletedAtMs = 5_000L
            now = 6_200L
            val r3 = coord.prepareCrossfadeOrPromotionLocked(automatic = false, activePlayLoop = true)
            assertEquals(DualSlotPlaybackCoordinator.CrossfadePlan.Rejected("ALREADY_TRANSITIONING"), r3)

            now = 8_000L
            val r4 = coord.prepareCrossfadeOrPromotionLocked(automatic = false, activePlayLoop = true)
            assertEquals(DualSlotPlaybackCoordinator.CrossfadePlan.Rejected("NO_BUFFERED_SEGMENT"), r4)
        }
    }

    @Test
    fun r2_p2_2_manualSkipWritesCompleteRawHeadBIntoRollingBuffer() {
        val framesA = StereoCrossfadeMixer.SAMPLE_RATE
        val framesB = StereoCrossfadeMixer.SAMPLE_RATE
        val pcmA = constantStereoPcm(framesA, 12_000)
        val pcmB = constantStereoPcm(framesB, -9_000)

        val segA2 = BufferedMusicSegment("rb_a2", "lofi_piano", 1L, pcmA)
        val segB2 = BufferedMusicSegment("rb_b2", "city_pop", 2L, pcmB)
        val rolling2 = RollingStereoPcmBuffer()
        val signal2 = PauseCrossfadeSignal()
        var pending2: BufferedMusicSegment? = segB2
        val triggered2 = AtomicBoolean(false)
        val out2 = runBufferedSegmentLoop(
            activeSeg = segA2,
            startOffset = 0,
            stepBytes = 3_840,
            crossfadeBytes = StereoCrossfadeMixer.ALBUM_TAIL_FADE_BYTES,
            isCurrent = { true },
            awaitIfPaused = {},
            consumeCrossfade = { false },
            consumeCrossfadeTrigger = { signal2.consumeCrossfadeRequest() },
            hasStagedNext = { pending2 != null },
            takeStagedReplay = { val r = pending2; pending2 = null; r },
            writeChunk = { d, o, l ->
                rolling2.append(d, o, l)
                if (triggered2.compareAndSet(false, true)) {
                    signal2.requestCrossfadeAndWake(manual = true)
                }
                l
            },
            writeTransitionChunk = { _, _, l -> l },
            onRawRollingChunk = { d, o, l -> rolling2.append(d, o, l) },
            onProgress = {},
        )
        assertEquals(TrackTransitionStyle.MANUAL_SKIP_CROSSFADE, out2.handoffTransitionStyle)
        val snap2 = rolling2.snapshotLastBytes(rolling2.sizeBytes())
        val expectedHead2 = pcmB.copyOfRange(0, StereoCrossfadeMixer.MANUAL_SKIP_FADE_BYTES)
        assertTrue(snap2.size > expectedHead2.size)
        assertArrayEquals(
            expectedHead2,
            snap2.copyOfRange(snap2.size - expectedHead2.size, snap2.size),
        )
    }

    @Test
    fun r3_p1_4_seekDuringBufferedHeadFadeInCancelsRemainingFadeRestoresBAndFlushes() {
        val framesA = StereoCrossfadeMixer.ALBUM_TAIL_FADE_FRAMES * 2
        val tailStartOffset = StereoCrossfadeMixer.ALBUM_TAIL_FADE_BYTES
        val silenceChunks = StereoCrossfadeMixer.ALBUM_GAP_FRAMES / (StereoCrossfadeMixer.SAMPLE_RATE / 50)
        val firstHeadFadeChunkIndex = 60 + silenceChunks + 1
        val pcmA = constantStereoPcm(framesA, 11_000)
        val pcmB = constantStereoPcm(StereoCrossfadeMixer.SAMPLE_RATE / 2, 7_000)

        val segA = BufferedMusicSegment("hf_a", "lofi_piano", 1L, pcmA)
        val segB = BufferedMusicSegment("hf_b", "city_pop", 2L, pcmB)
        var pendingB: BufferedMusicSegment? = segB
        var restoredB: BufferedMusicSegment? = null
        val seekTarget = AtomicInteger(-1)
        val flushes = AtomicInteger(0)
        val txCount = AtomicInteger(0)
        val fired = AtomicBoolean(false)
        val targetOffset = StereoCrossfadeMixer.SAMPLE_RATE / 5 * StereoCrossfadeMixer.FRAME_BYTES
        var firstProgressAfterSeek: Long? = null
        var chunksBeforeFlush = -1

        val out = runBufferedSegmentLoop(
            activeSeg = segA,
            startOffset = tailStartOffset,
            stepBytes = 3_840,
            crossfadeBytes = StereoCrossfadeMixer.ALBUM_TAIL_FADE_BYTES,
            isCurrent = { true },
            awaitIfPaused = {},
            consumeCrossfade = { false },
            hasStagedNext = { pendingB != null },
            takeStagedReplay = { val r = pendingB; pendingB = null; r },
            restoreStagedReplay = { cand -> restoredB = cand; pendingB = cand },
            writeChunk = { _, _, l -> l },
            writeTransitionChunk = { _, _, l ->
                val c = txCount.incrementAndGet()
                if (c == firstHeadFadeChunkIndex && fired.compareAndSet(false, true)) {
                    seekTarget.set(targetOffset)
                }
                l
            },
            consumeSeekOffset = { val v = seekTarget.getAndSet(-1); if (v >= 0) v else null },
            hasPendingSeek = { seekTarget.get() >= 0 },
            onSeekFlush = {
                chunksBeforeFlush = txCount.get()
                flushes.incrementAndGet()
            },
            onProgress = { posMs ->
                if (flushes.get() == 1 && firstProgressAfterSeek == null) {
                    firstProgressAfterSeek = posMs
                }
            },
        )
        assertTrue(fired.get())
        assertEquals(1, flushes.get())
        assertEquals(firstHeadFadeChunkIndex, chunksBeforeFlush)
        assertEquals(200L, firstProgressAfterSeek)
        assertEquals("hf_b", restoredB?.segmentId)
        assertEquals("hf_b", out.nextBuffered?.segmentId)
        assertEquals(-1, seekTarget.get())
    }

    @Test
    fun wave4R4P1_2_earlyStreamBEofWhileAIsActiveWritesZeroCursorAndPreservesACursor() {
        val dir = Files.createTempDirectory("wave4_r4_eof_cursor").toFile()
        try {
            val cache = MusicSessionCache(dir, minDurationMs = 0L)
            val pcmA = constantStereoPcm(48_000, 3_000)
            val pcmB = constantStereoPcm(48_000, -3_000)

            cache.recordTrack(
                pcm = pcmA,
                title = "Track A",
                presetId = "lofi_piano",
                seed = 1L,
                bpm = 84,
                caption = "piano",
                id = "seg_a",
                createdAtMs = 1_000L,
                positionMs = 750L,
                updateCursor = true,
            )

            val earlyCursorB = resolveStreamEofCacheCursor(
                activeSegmentId = "seg_a",
                streamSegmentId = "seg_b",
                currentPositionMs = 750L,
            )
            assertEquals(0L, earlyCursorB.positionMs)
            assertFalse(earlyCursorB.updateCursor)

            cache.recordTrack(
                pcm = pcmB,
                title = "Track B",
                presetId = "lofi_piano",
                seed = 2L,
                bpm = 84,
                caption = "piano",
                id = "seg_b",
                createdAtMs = 2_000L,
                positionMs = earlyCursorB.positionMs,
                updateCursor = earlyCursorB.updateCursor,
            )
            val afterEarlyB = cache.loadHistory()
            assertEquals("seg_a", afterEarlyB.lastTrackId)
            assertEquals(750L, afterEarlyB.lastPositionMs)
            assertEquals(listOf("seg_b", "seg_a"), afterEarlyB.tracks.map { it.id })

            val activeCursorB = resolveStreamEofCacheCursor(
                activeSegmentId = "seg_b",
                streamSegmentId = "seg_b",
                currentPositionMs = 420L,
            )
            assertEquals(420L, activeCursorB.positionMs)
            assertTrue(activeCursorB.updateCursor)
            cache.recordTrack(
                pcm = pcmB,
                title = "Track B",
                presetId = "lofi_piano",
                seed = 2L,
                bpm = 84,
                caption = "piano",
                id = "seg_b",
                createdAtMs = 3_000L,
                positionMs = activeCursorB.positionMs,
                updateCursor = activeCursorB.updateCursor,
            )
            val afterActiveB = cache.loadHistory()
            assertEquals("seg_b", afterActiveB.lastTrackId)
            assertEquals(420L, afterActiveB.lastPositionMs)
        } finally {
            dir.deleteRecursively()
        }
    }

    @Test
    fun automaticTriggerNeverCutsStreamingOrBufferedSegmentMidSong() {
        val framesA = StereoCrossfadeMixer.SAMPLE_RATE * 2
        val pcmA = constantStereoPcm(framesA, 3_000)
        val pcmB = constantStereoPcm(StereoCrossfadeMixer.SAMPLE_RATE / 2, -3_000)
        val candB = BufferedMusicSegment("seg_b", "lofi_piano", 2L, pcmB)

        val segA = StreamingMusicSegment("seg_a", "lofi_piano", 1L, 2_000L)
        segA.append(pcmA)
        segA.markEof()
        var streamTriggerFired = false
        var streamWritten = 0
        val streamOut = runStreamingSegmentLoop(
            seg = segA,
            stepBytes = 3_840,
            crossfadeBytes = StereoCrossfadeMixer.ALBUM_TAIL_FADE_BYTES,
            gapFrames = 0,
            headFadeFrames = 0,
            tailFadeFrames = 0,
            isCurrent = { true },
            awaitIfPaused = {},
            consumeCrossfade = { false },
            consumeCrossfadeTrigger = {
                if (!streamTriggerFired) {
                    streamTriggerFired = true
                    CrossfadeTrigger.AUTOMATIC
                } else {
                    CrossfadeTrigger.NONE
                }
            },
            takeStagedReplay = { candB },
            writeChunk = { _, _, l -> streamWritten += l; l },
            onProgress = { _, _ -> },
        )
        assertTrue(streamTriggerFired)
        assertTrue(streamOut.nextSegment === candB)
        assertEquals(TrackTransitionStyle.ALBUM_BREATHING_GAP, streamOut.handoffTransitionStyle)
        assertEquals(pcmA.size, streamWritten)

        val bufA = BufferedMusicSegment("buf_a", "lofi_piano", 1L, pcmA)
        var bufTriggerFired = false
        var bufWritten = 0
        val bufOut = runBufferedSegmentLoop(
            activeSeg = bufA,
            startOffset = 0,
            stepBytes = 3_840,
            crossfadeBytes = StereoCrossfadeMixer.ALBUM_TAIL_FADE_BYTES,
            gapFrames = 0,
            headFadeFrames = 0,
            tailFadeFrames = 0,
            isCurrent = { true },
            awaitIfPaused = {},
            consumeCrossfade = { false },
            consumeCrossfadeTrigger = {
                if (!bufTriggerFired) {
                    bufTriggerFired = true
                    CrossfadeTrigger.AUTOMATIC
                } else {
                    CrossfadeTrigger.NONE
                }
            },
            hasStagedNext = { true },
            takeStagedReplay = { candB },
            writeChunk = { _, _, l -> bufWritten += l; l },
            onProgress = { _ -> },
        )
        assertTrue(bufTriggerFired)
        assertTrue(bufOut.nextBuffered === candB)
        assertEquals(TrackTransitionStyle.ALBUM_BREATHING_GAP, bufOut.handoffTransitionStyle)
        assertEquals(pcmA.size, bufWritten)

        var manualTriggerFired = false
        var manualWritten = 0
        val manualOut = runBufferedSegmentLoop(
            activeSeg = bufA,
            startOffset = 0,
            stepBytes = 3_840,
            crossfadeBytes = StereoCrossfadeMixer.ALBUM_TAIL_FADE_BYTES,
            gapFrames = 0,
            headFadeFrames = 0,
            tailFadeFrames = 0,
            isCurrent = { true },
            awaitIfPaused = {},
            consumeCrossfade = { false },
            consumeCrossfadeTrigger = {
                if (!manualTriggerFired) {
                    manualTriggerFired = true
                    CrossfadeTrigger.MANUAL
                } else {
                    CrossfadeTrigger.NONE
                }
            },
            hasStagedNext = { true },
            takeStagedReplay = { candB },
            writeChunk = { _, _, l -> manualWritten += l; l },
            onProgress = { _ -> },
        )
        assertTrue(manualTriggerFired)
        assertTrue(manualOut.nextBuffered === candB)
        assertEquals(TrackTransitionStyle.MANUAL_SKIP_CROSSFADE, manualOut.handoffTransitionStyle)
        assertTrue(manualWritten < pcmA.size / 2)
    }
}
