package io.bellbird.tts

import io.bellbird.tts.music.ActiveStreamSlot
import io.bellbird.tts.music.BufferedMusicSegment
import io.bellbird.tts.music.CrossfadeTrigger
import io.bellbird.tts.music.DualSlotPlaybackCoordinator
import io.bellbird.tts.music.MusicGenerationGuard
import io.bellbird.tts.music.MusicPrebufferThermalGate
import io.bellbird.tts.music.MusicSessionCache
import io.bellbird.tts.music.NativeCancelTokenSlot
import io.bellbird.tts.music.PauseCrossfadeSignal
import io.bellbird.tts.music.PrebufferTaskState
import io.bellbird.tts.music.RollingStereoPcmBuffer
import io.bellbird.tts.music.StatefulHeadFadeIn
import io.bellbird.tts.music.StereoCrossfadeMixer
import io.bellbird.tts.music.StereoWavWriter
import io.bellbird.tts.music.StreamProducerHandle
import io.bellbird.tts.music.StreamingMusicSegment
import io.bellbird.tts.music.StreamingStartGate
import io.bellbird.tts.music.TrackTransitionStyle
import io.bellbird.tts.music.bytesToDurationMs
import io.bellbird.tts.music.parseRollingSessionId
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
        assertEquals(9_600, StereoCrossfadeMixer.ROLLING_SPLICE_FRAMES)
        assertEquals(12_000, StereoCrossfadeMixer.MANUAL_SKIP_FADE_FRAMES)

        val src = constantStereoPcm(1_000, 10_000, -10_000)
        val snapshot = src.copyOf()

        // Fade-out: untouched prefix, cosine curve 1.0 -> 0.0 on tail, source unmutated.
        val fadedOut = StereoCrossfadeMixer.applyCosineFadeOut(src, fadeFrames = 200)
        assertEquals(src.size, fadedOut.size)
        assertArrayEquals(snapshot, src)
        assertEquals(10_000, readSample(fadedOut, 0, 0).toInt())
        assertEquals(10_000, readSample(fadedOut, 800, 0).toInt())
        assertEquals(0, readSample(fadedOut, 999, 0).toInt())
        assertEquals(0, readSample(fadedOut, 999, 1).toInt())
        val midOut = abs(readSample(fadedOut, 900, 0).toDouble())
        assertTrue("midOut=$midOut", midOut in 6_900.0..7_200.0)

        // Fade-in: cosine curve 0.0 -> 1.0 on head, untouched suffix, source unmutated.
        val fadedIn = StereoCrossfadeMixer.applyCosineFadeIn(src, fadeFrames = 200)
        assertEquals(src.size, fadedIn.size)
        assertArrayEquals(snapshot, src)
        assertEquals(0, readSample(fadedIn, 0, 0).toInt())
        assertEquals(0, readSample(fadedIn, 0, 1).toInt())
        assertEquals(10_000, readSample(fadedIn, 199, 0).toInt())
        assertEquals(10_000, readSample(fadedIn, 500, 0).toInt())
        val midIn = abs(readSample(fadedIn, 100, 0).toDouble())
        assertTrue("midIn=$midIn", midIn in 6_900.0..7_200.0)

        // Clamping when clip is shorter than requested fade window & unaligned input bytes.
        val shortUnaligned = ByteArray(10 * StereoCrossfadeMixer.FRAME_BYTES + 3) { 0x10 }
        val clampedOut = StereoCrossfadeMixer.applyCosineFadeOut(shortUnaligned, fadeFrames = 500)
        assertEquals(10 * StereoCrossfadeMixer.FRAME_BYTES, clampedOut.size)
        assertEquals(0, readSample(clampedOut, 9, 0).toInt())
        val clampedIn = StereoCrossfadeMixer.applyCosineFadeIn(shortUnaligned, fadeFrames = 500)
        assertEquals(10 * StereoCrossfadeMixer.FRAME_BYTES, clampedIn.size)
        assertEquals(0, readSample(clampedIn, 0, 0).toInt())

        // Single-frame edge cases.
        val oneFrame = constantStereoPcm(1, 8_000, -8_000)
        assertEquals(0, readSample(StereoCrossfadeMixer.applyCosineFadeOut(oneFrame, 10), 0, 0).toInt())
        assertEquals(0, readSample(StereoCrossfadeMixer.applyCosineFadeIn(oneFrame, 10), 0, 0).toInt())

        // Silence helper: exact 4-byte alignment and all-zero payload.
        val silence = StereoCrossfadeMixer.silenceBytes(StereoCrossfadeMixer.ALBUM_GAP_FRAMES)
        assertEquals(StereoCrossfadeMixer.ALBUM_GAP_BYTES, silence.size)
        assertTrue(silence.all { it == 0.toByte() })
        assertEquals(0, StereoCrossfadeMixer.silenceBytes(-5).size)
    }

    @Test
    fun parseRollingSessionIdAndResolveTransitionStyleMatrix() {
        assertEquals("roll_42", parseRollingSessionId("""{"rolling_session_id":" roll_42 "}"""))
        assertEquals("", parseRollingSessionId("""{"rolling_session_id":123}"""))
        assertEquals("", parseRollingSessionId("""{"caption":"no sid"}"""))
        assertEquals("", parseRollingSessionId("not-json"))

        assertEquals(
            TrackTransitionStyle.MANUAL_SKIP_CROSSFADE,
            resolveTrackTransitionStyle(
                manualSkip = true,
                fromRollingSessionId = "roll_1",
                toHasRollingReference = true,
                toRollingSessionId = "roll_1",
            ),
        )
        assertEquals(
            TrackTransitionStyle.ROLLING_SHORT_SPLICE,
            resolveTrackTransitionStyle(
                manualSkip = false,
                fromRollingSessionId = "roll_1",
                toHasRollingReference = true,
                toRollingSessionId = "roll_1",
            ),
        )
        assertEquals(
            TrackTransitionStyle.ALBUM_BREATHING_GAP,
            resolveTrackTransitionStyle(
                manualSkip = false,
                fromRollingSessionId = "roll_1",
                toHasRollingReference = false,
                toRollingSessionId = "roll_1",
            ),
        )
        assertEquals(
            TrackTransitionStyle.ALBUM_BREATHING_GAP,
            resolveTrackTransitionStyle(
                manualSkip = false,
                fromRollingSessionId = "roll_1",
                toHasRollingReference = true,
                toRollingSessionId = "roll_2",
            ),
        )
        assertEquals(
            TrackTransitionStyle.ALBUM_BREATHING_GAP,
            resolveTrackTransitionStyle(
                manualSkip = false,
                fromRollingSessionId = "",
                toHasRollingReference = true,
                toRollingSessionId = "",
            ),
        )
    }

    @Test
    fun albumBreathingGapOutputsExactTailFadeSilenceAndHeadFadeWithoutMutatingSource() {
        val framesA = StereoCrossfadeMixer.ALBUM_TAIL_FADE_FRAMES // 1.2s
        val framesB = StereoCrossfadeMixer.ALBUM_HEAD_FADE_FRAMES + 100 // 0.15s + tail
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
            takeBufferedNext = { val r = next; next = null; r },
            writeChunk = { d, o, l -> rawOut.write(d, o, l); l },
            writeTransitionChunk = { d, o, l -> transitionOut.write(d, o, l); l },
            onProgress = { _, _ -> },
        )

        assertEquals(segB, outcome.nextSegment)
        assertEquals(TrackTransitionStyle.ALBUM_BREATHING_GAP, outcome.handoffTransitionStyle)
        assertEquals(StereoCrossfadeMixer.ALBUM_HEAD_FADE_BYTES, outcome.nextOffset)
        // Transition bytes never went into the raw/rolling recording writer!
        assertEquals(0, rawOut.size())
        // Source candidate PCM (used by session cache / favorites) is 100% untouched.
        assertArrayEquals(copyB, segB.pcm)

        val tx = transitionOut.toByteArray()
        val expectedBytes =
            StereoCrossfadeMixer.ALBUM_TAIL_FADE_BYTES +
                StereoCrossfadeMixer.ALBUM_GAP_BYTES +
                StereoCrossfadeMixer.ALBUM_HEAD_FADE_BYTES
        assertEquals(expectedBytes, tx.size)

        // Tail of A starts at full amplitude and ends at exact silence.
        assertEquals(12_000, readSample(tx, 0, 0).toInt())
        assertEquals(0, readSample(tx, StereoCrossfadeMixer.ALBUM_TAIL_FADE_FRAMES - 1, 0).toInt())

        // Entire 0.6s breathing gap is strictly zero silence.
        val gapStartFrame = StereoCrossfadeMixer.ALBUM_TAIL_FADE_FRAMES
        val gapEndFrame = gapStartFrame + StereoCrossfadeMixer.ALBUM_GAP_FRAMES
        assertEquals(0, readSample(tx, gapStartFrame, 0).toInt())
        assertEquals(0, readSample(tx, (gapStartFrame + gapEndFrame) / 2, 0).toInt())
        assertEquals(0, readSample(tx, gapEndFrame - 1, 0).toInt())

        // Head of B starts at exact silence and fades smoothly to full amplitude.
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

        // 1. Stop during breathing gap exits within 1 chunk (does not wait full 0.6s).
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
            takeBufferedNext = { val r = pendingStop; pendingStop = null; r },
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

        // 2. Manual skip during breathing gap cuts straight to candidate B offset 0.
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
                // First few polls return NONE (enters ALBUM_BREATHING_GAP), then MANUAL interrupts.
                if (calls.incrementAndGet() >= 4) CrossfadeTrigger.MANUAL else CrossfadeTrigger.NONE
            },
            takeBufferedNext = { val r = pendingSkip; pendingSkip = null; r },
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
    fun rollingShortSpliceUsesExact200msOverlapWithZeroSilenceGap() {
        val framesA = StereoCrossfadeMixer.ROLLING_SPLICE_FRAMES * 2 // 0.4s
        val framesB = StereoCrossfadeMixer.ROLLING_SPLICE_FRAMES * 2
        val segA = StreamingMusicSegment(
            "r1",
            "lofi_piano",
            10L,
            estimatedDurationMs = 400L,
            rollingSessionId = "roll_abc",
        )
        segA.append(constantStereoPcm(framesA, 10_000))
        segA.markEof()
        val segB = BufferedMusicSegment(
            "r2",
            "lofi_piano",
            11L,
            constantStereoPcm(framesB, -10_000),
            hasRollingReference = true,
            rollingSessionId = "roll_abc",
        )
        val out = ByteArrayOutputStream()
        var pending: BufferedMusicSegment? = segB
        val outcome = runStreamingSegmentLoop(
            seg = segA,
            stepBytes = 3_840,
            crossfadeBytes = StereoCrossfadeMixer.ALBUM_TAIL_FADE_BYTES,
            isCurrent = { true },
            awaitIfPaused = {},
            consumeCrossfade = { false },
            takeBufferedNext = { val r = pending; pending = null; r },
            writeChunk = { d, o, l -> out.write(d, o, l); l },
            onProgress = { _, _ -> },
        )
        assertEquals(TrackTransitionStyle.ROLLING_SHORT_SPLICE, outcome.handoffTransitionStyle)
        assertEquals(StereoCrossfadeMixer.ROLLING_SPLICE_BYTES, outcome.nextOffset)
        // Exact length of A (no silence gap inserted!).
        assertEquals(framesA * StereoCrossfadeMixer.FRAME_BYTES, out.size())
        // First half stays untouched A; midpoint of 0.2s splice cancels +10k/-10k to ~0.
        val bytes = out.toByteArray()
        assertEquals(10_000, readSample(bytes, 100, 0).toInt())
        val midSplice = readSample(bytes, StereoCrossfadeMixer.ROLLING_SPLICE_FRAMES + StereoCrossfadeMixer.ROLLING_SPLICE_FRAMES / 2, 0).toInt()
        assertTrue("midSplice=$midSplice", abs(midSplice) < 50)
    }

    @Test
    fun manualSkipUsesExact250msCrispCrossfadeInBufferedLoop() {
        val frames = StereoCrossfadeMixer.SAMPLE_RATE // 1.0s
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
            hasBufferedNext = { pending != null },
            takeCrossfadeCandidate = { val r = pending; pending = null; r to null },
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
        // Equal-power midpoint of 250ms crossfade cancels +10k/-10k to ~0.
        val mid = readSample(txOut.toByteArray(), StereoCrossfadeMixer.MANUAL_SKIP_FADE_FRAMES / 2, 0).toInt()
        assertTrue("mid=$mid", abs(mid) < 50)
    }

    private fun makeStreamHandle(seg: StreamingMusicSegment): StreamProducerHandle =
        StreamProducerHandle(
            segment = seg,
            tokenSlot = NativeCancelTokenSlot(cancelFn = {}, freeFn = {}),
            streamSlot = ActiveStreamSlot(freeFn = {}),
            initialPlayGen = 1L,
            initialProducerGen = 1L,
        )

    @Test
    fun p1_1_seekDuringTailFadeAndSilenceGapAbortsTransitionRestoresBAndStaysOnA() {
        val framesA = StereoCrossfadeMixer.ALBUM_TAIL_FADE_FRAMES // 1.2s
        val pcmA = constantStereoPcm(framesA, 11_000, -11_000)
        val pcmB = constantStereoPcm(StereoCrossfadeMixer.SAMPLE_RATE / 2, 7_000, -7_000)

        // Case 1: seek arrives during 1.2s tail fade-out.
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
            stepBytes = 3_840, // 20ms
            crossfadeBytes = StereoCrossfadeMixer.ALBUM_TAIL_FADE_BYTES,
            isCurrent = { true },
            awaitIfPaused = {},
            consumeCrossfade = { false },
            takeBufferedNext = { val r = pendingB1; pendingB1 = null; r },
            restoreBufferedNext = { restoredB1 = it; pendingB1 = it },
            writeChunk = { _, _, l -> l },
            writeTransitionChunk = { _, _, l ->
                if (txChunks1.incrementAndGet() == 5 && seekFired1.compareAndSet(false, true)) {
                    // Fire seek mid-fade (stay inside tail window, then finish with B restored).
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

        // Case 2: seek arrives during 0.6s silence breathing gap (after full 1.2s fade).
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
            stepBytes = 3_840, // 20ms => 60 chunks = 1.2s fade
            crossfadeBytes = StereoCrossfadeMixer.ALBUM_TAIL_FADE_BYTES,
            isCurrent = { true },
            awaitIfPaused = {},
            consumeCrossfade = { false },
            takeBufferedNext = { val r = pendingB2; pendingB2 = null; r },
            restoreBufferedNext = { restoredB2 = it; pendingB2 = it },
            writeChunk = { _, _, l -> l },
            writeTransitionChunk = { _, _, l ->
                if (txChunks2.incrementAndGet() == 65 && seekFired2.compareAndSet(false, true)) {
                    // 65th chunk is inside the 0.6s silence breathing gap!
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
    fun p1_2_and_p1_3_reportsFullPlayedDurationAndCoordinatorTracksRollingWithoutDrift() {
        val framesA = StereoCrossfadeMixer.SAMPLE_RATE * 2 // 2.0s
        val framesB = StereoCrossfadeMixer.SAMPLE_RATE // 1.0s
        val segA = StreamingMusicSegment("dur_a", "lofi_piano", 1L, estimatedDurationMs = 2_000L)
        segA.append(constantStereoPcm(framesA, 10_000))
        segA.markEof()
        val segB = BufferedMusicSegment("dur_b", "city_pop", 2L, constantStereoPcm(framesB, 8_000))
        var maxReportedPos = 0L
        var pending: BufferedMusicSegment? = segB

        val out = runStreamingSegmentLoop(
            seg = segA,
            stepBytes = 3_840,
            crossfadeBytes = StereoCrossfadeMixer.ALBUM_TAIL_FADE_BYTES,
            isCurrent = { true },
            awaitIfPaused = {},
            consumeCrossfade = { false },
            takeBufferedNext = { val r = pending; pending = null; r },
            writeChunk = { _, _, l -> l },
            onProgress = { posMs, _ ->
                if (posMs > maxReportedPos) maxReportedPos = posMs
            },
        )
        // Must advance playedBytes all the way through the 1.2s tail fade to exact 2,000 ms (NOT 800 ms!).
        assertEquals(2_000L, maxReportedPos)
        assertEquals(2_000L, out.handoffFromPlayedMs)
        assertEquals(0L, out.handoffOverlapMs)

        // Native single source of truth subtracts exact 200ms rolling splice overlap.
        val coord = DualSlotPlaybackCoordinator(
            stateLock = Any(),
            genGuard = MusicGenerationGuard(),
            producerGen = AtomicLong(0L),
            livenessTransitionSeq = AtomicLong(0L),
            pauseSignal = PauseCrossfadeSignal(),
            thermalGate = MusicPrebufferThermalGate(),
            destroyed = AtomicBoolean(false),
            nowMs = { 0L },
        )
        coord.beginRollingOrResetLocked("roll_42")
        assertEquals("roll_42", coord.rollingSessionId)
        assertEquals(0L, coord.rollingAccumulatedMs)
        assertEquals(1, coord.rollingSegmentIndex)

        coord.advanceRollingHandoffLocked(
            fromRollingSessionId = "roll_42",
            toRollingSessionId = "roll_42",
            toHasRollingReference = true,
            fromDurationMs = 28_160L,
            overlapMs = 200L,
        )
        assertEquals(27_960L, coord.rollingAccumulatedMs)
        assertEquals(2, coord.rollingSegmentIndex)

        coord.advanceRollingHandoffLocked(
            fromRollingSessionId = "roll_42",
            toRollingSessionId = "roll_42",
            toHasRollingReference = true,
            fromDurationMs = 28_160L,
            overlapMs = 200L,
        )
        assertEquals(55_920L, coord.rollingAccumulatedMs)
        assertEquals(3, coord.rollingSegmentIndex)

        val snap = coord.buildStateSnapshotLocked()
        assertEquals("roll_42", snap["rollingSessionId"])
        assertEquals(55_920L, snap["rollingAccumulatedMs"])
        assertEquals(3, snap["rollingSegmentIndex"])

        coord.resetRollingStateLocked()
        assertEquals("", coord.rollingSessionId)
        assertEquals(0L, coord.rollingAccumulatedMs)
        assertEquals(0, coord.rollingSegmentIndex)
    }

    @Test
    fun p1_4_streamingCandidateBExecutesAllThreeTransitionDsps() {
        val framesA = StereoCrossfadeMixer.ALBUM_TAIL_FADE_FRAMES // 1.2s
        val framesB = StereoCrossfadeMixer.SAMPLE_RATE / 2 // 0.5s (still streaming / non-EOF!)

        // 1. ALBUM_BREATHING_GAP with streaming non-EOF B.
        val segA1 = StreamingMusicSegment("st_a1", "lofi_piano", 1L, 1_200L)
        segA1.append(constantStereoPcm(framesA, 12_000))
        segA1.markEof()
        val segB1 = StreamingMusicSegment("st_b1", "city_pop", 2L, 500L)
        segB1.append(constantStereoPcm(framesB, 8_000)) // NOT marked EOF!
        val tx1 = ByteArrayOutputStream()
        var handle1: StreamProducerHandle? = makeStreamHandle(segB1)
        val out1 = runStreamingSegmentLoop(
            seg = segA1,
            stepBytes = 3_840,
            crossfadeBytes = StereoCrossfadeMixer.ALBUM_TAIL_FADE_BYTES,
            isCurrent = { true },
            awaitIfPaused = {},
            consumeCrossfade = { false },
            takeBufferedNext = { null },
            takeStreamingHandoff = { val r = handle1; handle1 = null; r },
            writeChunk = { _, _, l -> l },
            writeTransitionChunk = { d, o, l -> tx1.write(d, o, l); l },
            onProgress = { _, _ -> },
        )
        assertEquals(TrackTransitionStyle.ALBUM_BREATHING_GAP, out1.handoffTransitionStyle)
        assertTrue(out1.handoffApplyHeadFadeIn)
        assertEquals(
            StereoCrossfadeMixer.ALBUM_TAIL_FADE_BYTES + StereoCrossfadeMixer.ALBUM_GAP_BYTES,
            tx1.size(),
        )
        // B's streaming bytes were untouched (head fade deferred to StatefulHeadFadeIn).
        assertEquals(framesB * StereoCrossfadeMixer.FRAME_BYTES, segB1.availableBytes())

        // 2. ROLLING_SHORT_SPLICE with streaming non-EOF B.
        val segA2 = StreamingMusicSegment("st_a2", "lofi_piano", 1L, 1_200L, rollingSessionId = "roll_s")
        segA2.append(constantStereoPcm(framesA, 10_000))
        segA2.markEof()
        val segB2 = StreamingMusicSegment(
            "st_b2",
            "lofi_piano",
            2L,
            500L,
            hasRollingReference = true,
            rollingSessionId = "roll_s",
        )
        segB2.append(constantStereoPcm(framesB, -10_000)) // NOT marked EOF!
        val tx2 = ByteArrayOutputStream()
        var handle2: StreamProducerHandle? = makeStreamHandle(segB2)
        val out2 = runStreamingSegmentLoop(
            seg = segA2,
            stepBytes = 3_840,
            crossfadeBytes = StereoCrossfadeMixer.ALBUM_TAIL_FADE_BYTES,
            isCurrent = { true },
            awaitIfPaused = {},
            consumeCrossfade = { false },
            takeBufferedNext = { null },
            takeStreamingHandoff = { val r = handle2; handle2 = null; r },
            writeChunk = { _, _, l -> l },
            writeTransitionChunk = { d, o, l -> tx2.write(d, o, l); l },
            onProgress = { _, _ -> },
        )
        assertEquals(TrackTransitionStyle.ROLLING_SHORT_SPLICE, out2.handoffTransitionStyle)
        assertFalse(out2.handoffApplyHeadFadeIn)
        assertEquals(StereoCrossfadeMixer.ROLLING_SPLICE_BYTES, out2.handoffOverlapBytes)
        assertEquals(200L, out2.handoffOverlapMs)
        assertEquals(StereoCrossfadeMixer.ROLLING_SPLICE_BYTES, tx2.size())
        // Equal-power midpoint cancels +10k/-10k to ~0.
        assertTrue(abs(readSample(tx2.toByteArray(), StereoCrossfadeMixer.ROLLING_SPLICE_FRAMES / 2, 0).toInt()) < 50)
        // B's queue retains exact remainder after the 200ms consumed splice head.
        assertEquals(
            (framesB - StereoCrossfadeMixer.ROLLING_SPLICE_FRAMES) * StereoCrossfadeMixer.FRAME_BYTES,
            segB2.availableBytes(),
        )

        // 3. MANUAL_SKIP_CROSSFADE with streaming non-EOF B (triggered once A has filled its tail buffer).
        val segA3 = StreamingMusicSegment("st_a3", "lofi_piano", 1L, 1_220L)
        segA3.append(constantStereoPcm(framesA + 960, 10_000))
        segA3.markEof()
        val segB3 = StreamingMusicSegment("st_b3", "city_pop", 2L, 500L)
        segB3.append(constantStereoPcm(framesB, -10_000)) // NOT marked EOF!
        val tx3 = ByteArrayOutputStream()
        var handle3: StreamProducerHandle? = makeStreamHandle(segB3)
        val signal3 = PauseCrossfadeSignal()
        val manualTriggered = AtomicBoolean(false)
        val out3 = runStreamingSegmentLoop(
            seg = segA3,
            stepBytes = 3_840,
            crossfadeBytes = StereoCrossfadeMixer.ALBUM_TAIL_FADE_BYTES,
            isCurrent = { true },
            awaitIfPaused = {},
            consumeCrossfade = { false },
            consumeCrossfadeTrigger = { signal3.consumeCrossfadeRequest() },
            takeBufferedNext = { null },
            takeStreamingHandoff = { val r = handle3; handle3 = null; r },
            writeChunk = { _, _, l ->
                if (manualTriggered.compareAndSet(false, true)) {
                    signal3.requestCrossfadeAndWake(manual = true)
                }
                l
            },
            writeTransitionChunk = { d, o, l -> tx3.write(d, o, l); l },
            onProgress = { _, _ -> },
        )
        assertEquals(TrackTransitionStyle.MANUAL_SKIP_CROSSFADE, out3.handoffTransitionStyle)
        assertFalse(out3.handoffApplyHeadFadeIn)
        assertEquals(StereoCrossfadeMixer.MANUAL_SKIP_FADE_BYTES, out3.handoffOverlapBytes)
        assertEquals(250L, out3.handoffOverlapMs)
        assertEquals(StereoCrossfadeMixer.MANUAL_SKIP_FADE_BYTES, tx3.size())
        assertTrue(abs(readSample(tx3.toByteArray(), StereoCrossfadeMixer.MANUAL_SKIP_FADE_FRAMES / 2, 0).toInt()) < 50)
    }

    @Test
    fun p2_1_replayToEofStillExecutesAlbumFadeAndRollingSplice() {
        val framesA = StereoCrossfadeMixer.SAMPLE_RATE * 2 // 2.0s
        val pcmA = constantStereoPcm(framesA, 10_000)
        val pcmB = constantStereoPcm(StereoCrossfadeMixer.SAMPLE_RATE, -10_000)

        // 1. Replay to EOF in ALBUM_BREATHING_GAP.
        val segA1 = StreamingMusicSegment("rp_a1", "lofi_piano", 1L, 2_000L)
        segA1.append(pcmA)
        segA1.markEof()
        val tx1 = ByteArrayOutputStream()
        var next1: BufferedMusicSegment? = BufferedMusicSegment("rp_b1", "city_pop", 2L, pcmB)
        var seek1: Int? = StereoCrossfadeMixer.SAMPLE_RATE / 2 * StereoCrossfadeMixer.FRAME_BYTES // seek to 0.5s
        val out1 = runStreamingSegmentLoop(
            seg = segA1,
            stepBytes = 3_840,
            crossfadeBytes = StereoCrossfadeMixer.ALBUM_TAIL_FADE_BYTES,
            isCurrent = { true },
            awaitIfPaused = {},
            consumeCrossfade = { false },
            takeBufferedNext = { val r = next1; next1 = null; r },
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
        assertEquals(2_000L, out1.handoffFromPlayedMs)
        assertEquals(
            StereoCrossfadeMixer.ALBUM_TAIL_FADE_BYTES +
                StereoCrossfadeMixer.ALBUM_GAP_BYTES +
                StereoCrossfadeMixer.ALBUM_HEAD_FADE_BYTES,
            tx1.size(),
        )

        // 2. Replay to EOF in ROLLING_SHORT_SPLICE.
        val segA2 = StreamingMusicSegment("rp_a2", "lofi_piano", 1L, 2_000L, rollingSessionId = "roll_r")
        segA2.append(pcmA)
        segA2.markEof()
        val tx2 = ByteArrayOutputStream()
        var next2: BufferedMusicSegment? = BufferedMusicSegment(
            "rp_b2",
            "lofi_piano",
            2L,
            pcmB,
            hasRollingReference = true,
            rollingSessionId = "roll_r",
        )
        var seek2: Int? = StereoCrossfadeMixer.SAMPLE_RATE / 2 * StereoCrossfadeMixer.FRAME_BYTES
        val out2 = runStreamingSegmentLoop(
            seg = segA2,
            stepBytes = 3_840,
            crossfadeBytes = StereoCrossfadeMixer.ALBUM_TAIL_FADE_BYTES,
            isCurrent = { true },
            awaitIfPaused = {},
            consumeCrossfade = { false },
            takeBufferedNext = { val r = next2; next2 = null; r },
            writeChunk = { _, _, l -> l },
            writeTransitionChunk = { d, o, l -> tx2.write(d, o, l); l },
            consumeSeekOffset = { val v = seek2; seek2 = null; v },
            hasPendingSeek = { seek2 != null },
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
        assertEquals(TrackTransitionStyle.ROLLING_SHORT_SPLICE, out2.handoffTransitionStyle)
        assertEquals(StereoCrossfadeMixer.ROLLING_SPLICE_BYTES, out2.handoffOverlapBytes)
        assertEquals(200L, out2.handoffOverlapMs)
        assertEquals(2_000L, out2.handoffFromPlayedMs)
        assertEquals(StereoCrossfadeMixer.ROLLING_SPLICE_BYTES, tx2.size())
    }

    @Test
    fun p2_2_statefulHeadFadeInIncreasesMonotonicallyAcrossEight20msChunks() {
        val chunkFrames = StereoCrossfadeMixer.SAMPLE_RATE / 50 // 960 frames = 20ms
        val chunkBytes = chunkFrames * StereoCrossfadeMixer.FRAME_BYTES
        val totalChunks = 8 // 160ms > 150ms (7,200 frames)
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
        // Raw buffer received exact untouched 10,000 samples for all 8 chunks!
        val rawBytes = rawRecorded.toByteArray()
        assertEquals(totalChunks * chunkBytes, rawBytes.size)
        for (frame in 0 until totalChunks * chunkFrames) {
            assertEquals(10_000, readSample(rawBytes, frame, 0).toInt())
        }
        // Faded output rises monotonically 0 -> 10,000 with zero per-chunk resets.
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
        val framesA = StereoCrossfadeMixer.ALBUM_TAIL_FADE_FRAMES // 1.2s
        val framesB = StereoCrossfadeMixer.ALBUM_HEAD_FADE_FRAMES // 0.15s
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
            takeBufferedNext = { val r = pending; pending = null; r },
            writeChunk = { d, o, l -> rollingOut.write(d, o, l); l },
            writeTransitionChunk = { d, o, l -> txOut.write(d, o, l); l },
            onRawRollingChunk = { d, o, l -> rollingOut.write(d, o, l) },
            onProgress = { _, _ -> },
        )
        assertEquals(TrackTransitionStyle.ALBUM_BREATHING_GAP, outcome.handoffTransitionStyle)
        // Rolling buffer has exact full un-faded A + full un-faded B, ZERO silence gap!
        val rollingBytes = rollingOut.toByteArray()
        assertEquals(pcmA.size + pcmB.size, rollingBytes.size)
        assertArrayEquals(pcmA, rollingBytes.copyOfRange(0, pcmA.size))
        assertArrayEquals(pcmB, rollingBytes.copyOfRange(pcmA.size, rollingBytes.size))
        // Meanwhile AudioTrack output still carries full fade-out + 0.6s silence + fade-in!
        assertEquals(
            StereoCrossfadeMixer.ALBUM_TAIL_FADE_BYTES +
                StereoCrossfadeMixer.ALBUM_GAP_BYTES +
                StereoCrossfadeMixer.ALBUM_HEAD_FADE_BYTES,
            txOut.size(),
        )
    }

    @Test
    fun r2_p1_1_bufferedTrackAToStreamingNonEofBExecutesAlbumBreathingAndRollingSplice() {
        val framesA = StereoCrossfadeMixer.ALBUM_TAIL_FADE_FRAMES * 2 // 2.4s
        val framesB = StereoCrossfadeMixer.SAMPLE_RATE / 2 // 0.5s (non-EOF)

        // 1. ALBUM_BREATHING_GAP: buffered A -> streaming non-EOF B.
        val segA1 = BufferedMusicSegment("buf_a1", "lofi_piano", 1L, constantStereoPcm(framesA, 12_000))
        val segB1 = StreamingMusicSegment("str_b1", "city_pop", 2L, 500L)
        segB1.append(constantStereoPcm(framesB, 8_000)) // NOT marked EOF!
        var handle1: StreamProducerHandle? = makeStreamHandle(segB1)
        val tx1 = ByteArrayOutputStream()
        val out1 = runBufferedSegmentLoop(
            activeSeg = segA1,
            startOffset = 0,
            stepBytes = 3_840,
            crossfadeBytes = StereoCrossfadeMixer.ALBUM_TAIL_FADE_BYTES,
            isCurrent = { true },
            awaitIfPaused = {},
            consumeCrossfade = { false },
            hasBufferedNext = { handle1 != null },
            takeCrossfadeCandidate = { val h = handle1; handle1 = null; null to h },
            writeChunk = { _, _, l -> l },
            writeTransitionChunk = { d, o, l -> tx1.write(d, o, l); l },
            onProgress = {},
        )
        assertEquals("str_b1", out1.nextStreaming?.segment?.segmentId)
        assertEquals(TrackTransitionStyle.ALBUM_BREATHING_GAP, out1.handoffTransitionStyle)
        assertTrue(out1.handoffApplyHeadFadeIn)
        assertEquals(
            StereoCrossfadeMixer.ALBUM_TAIL_FADE_BYTES + StereoCrossfadeMixer.ALBUM_GAP_BYTES,
            tx1.size(),
        )
        assertEquals(framesB * StereoCrossfadeMixer.FRAME_BYTES, segB1.availableBytes())

        // 2. ROLLING_SHORT_SPLICE: buffered A -> streaming non-EOF B.
        val segA2 = BufferedMusicSegment(
            "buf_a2",
            "lofi_piano",
            1L,
            constantStereoPcm(framesA, 10_000),
            hasRollingReference = true,
            rollingSessionId = "roll_b2s",
        )
        val segB2 = StreamingMusicSegment(
            "str_b2",
            "lofi_piano",
            2L,
            500L,
            hasRollingReference = true,
            rollingSessionId = "roll_b2s",
        )
        segB2.append(constantStereoPcm(framesB, -10_000)) // NOT marked EOF!
        var handle2: StreamProducerHandle? = makeStreamHandle(segB2)
        val tx2 = ByteArrayOutputStream()
        val out2 = runBufferedSegmentLoop(
            activeSeg = segA2,
            startOffset = 0,
            stepBytes = 3_840,
            crossfadeBytes = StereoCrossfadeMixer.ALBUM_TAIL_FADE_BYTES,
            isCurrent = { true },
            awaitIfPaused = {},
            consumeCrossfade = { false },
            hasBufferedNext = { handle2 != null },
            takeCrossfadeCandidate = { val h = handle2; handle2 = null; null to h },
            writeChunk = { _, _, l -> l },
            writeTransitionChunk = { d, o, l -> tx2.write(d, o, l); l },
            onProgress = {},
        )
        assertEquals("str_b2", out2.nextStreaming?.segment?.segmentId)
        assertEquals(TrackTransitionStyle.ROLLING_SHORT_SPLICE, out2.handoffTransitionStyle)
        assertFalse(out2.handoffApplyHeadFadeIn)
        assertEquals(StereoCrossfadeMixer.ROLLING_SPLICE_BYTES, out2.handoffOverlapBytes)
        assertEquals(200L, out2.handoffOverlapMs)
        assertEquals(StereoCrossfadeMixer.ROLLING_SPLICE_BYTES, tx2.size())
        assertTrue(abs(readSample(tx2.toByteArray(), StereoCrossfadeMixer.ROLLING_SPLICE_FRAMES / 2, 0).toInt()) < 50)
        assertEquals(
            (framesB - StereoCrossfadeMixer.ROLLING_SPLICE_FRAMES) * StereoCrossfadeMixer.FRAME_BYTES,
            segB2.availableBytes(),
        )
    }

    @Test
    fun r2_p1_2_latePrebufferPromotionPreservesAndAccumulatesRollingSession() {
        val lock = Any()
        val genGuard = MusicGenerationGuard()
        val producerGen = AtomicLong(1L)
        val livenessSeq = AtomicLong(0L)
        val pauseSignal = PauseCrossfadeSignal()
        val thermalGate = MusicPrebufferThermalGate()
        val destroyed = AtomicBoolean(false)
        val coord = DualSlotPlaybackCoordinator(
            stateLock = lock,
            genGuard = genGuard,
            producerGen = producerGen,
            livenessTransitionSeq = livenessSeq,
            pauseSignal = pauseSignal,
            thermalGate = thermalGate,
            destroyed = destroyed,
            nowMs = { 1_000L },
        )

        // Case 1: Active rolling segment 2 was buffered (activeForegroundHandle == null),
        // accumulated = 27,960 ms, index = 2, duration = 28,160 ms.
        synchronized(lock) {
            val (pg, bg) = genGuard.nextPrebuffer()
            val seg3Handle = StreamProducerHandle(
                segment = StreamingMusicSegment(
                    segmentId = "roll_seg_3",
                    presetId = "lofi_piano",
                    seed = 3L,
                    estimatedDurationMs = 28_160L,
                    hasRollingReference = true,
                    rollingSessionId = "roll_late",
                ),
                tokenSlot = NativeCancelTokenSlot(cancelFn = {}, freeFn = {}),
                streamSlot = ActiveStreamSlot(freeFn = {}),
                initialPlayGen = pg,
                initialProducerGen = 0L,
                initialPrebufferGen = bg,
                isBackgroundInitial = true,
            )
            coord.activeForegroundHandle = null
            coord.activeSegmentId = "roll_seg_2"
            coord.state = "playing"
            coord.durationMs = 28_160L
            coord.positionMs = 28_160L
            coord.rollingSessionId = "roll_late"
            coord.rollingAccumulatedMs = 27_960L
            coord.rollingSegmentIndex = 2
            coord.activePrebufferHandle = seg3Handle
            coord.activePrebufferTask = PrebufferTaskState(pg, bg, "roll_seg_3")
            coord.prebufferInFlight = true
            coord.activePrebufferSegmentId = "roll_seg_3"

            val promoted = coord.tryEagerPromoteToBufferingLocked()
            assertEquals("roll_seg_3", promoted?.segment?.segmentId)
            assertEquals("roll_late", coord.rollingSessionId)
            assertEquals(56_120L, coord.rollingAccumulatedMs) // 27,960 + 28,160
            assertEquals(3, coord.rollingSegmentIndex)
        }

        // Case 2: EmitIdle reset guard keeps rolling state while same-session prebuffer is pending,
        // and prepareCrossfadeOrPromotionLocked(loopAbsent = true) accumulates on late Buffered B launch.
        synchronized(lock) {
            coord.activeForegroundHandle = null
            coord.bufferedNext = BufferedMusicSegment(
                segmentId = "roll_seg_4",
                presetId = "lofi_piano",
                seed = 4L,
                pcm = constantStereoPcm(4_800, 5_000),
                hasRollingReference = true,
                rollingSessionId = "roll_late",
            )
            coord.durationMs = 28_160L
            coord.playLoopExiting = true
            coord.state = "idle"
            coord.resetRollingIfNoPendingContinuationLocked()
            assertEquals("roll_late", coord.rollingSessionId)
            assertEquals(56_120L, coord.rollingAccumulatedMs)
            assertEquals(3, coord.rollingSegmentIndex)

            val plan = coord.prepareCrossfadeOrPromotionLocked(automatic = true, activePlayLoop = false)
            assertTrue(plan is DualSlotPlaybackCoordinator.CrossfadePlan.LaunchBuffered)
            assertEquals("roll_late", coord.rollingSessionId)
            assertEquals(84_280L, coord.rollingAccumulatedMs) // 56,120 + 28,160
            assertEquals(4, coord.rollingSegmentIndex)

            // No same-session prebuffer pending -> resetRollingIfNoPendingContinuationLocked clears cleanly.
            coord.bufferedNext = null
            coord.activePrebufferHandle = null
            coord.resetRollingIfNoPendingContinuationLocked()
            assertEquals("", coord.rollingSessionId)
            assertEquals(0L, coord.rollingAccumulatedMs)
            assertEquals(0, coord.rollingSegmentIndex)
        }
    }

    @Test
    fun r2_p1_3_seekInFinal20msSilenceChunkAbortsHandoffAndStaysOnA() {
        val framesA = StereoCrossfadeMixer.ALBUM_TAIL_FADE_FRAMES // 1.2s (60 chunks of 20ms)
        val pcmA = constantStereoPcm(framesA, 11_000)
        val pcmB = constantStereoPcm(StereoCrossfadeMixer.SAMPLE_RATE / 2, 7_000)
        val silenceChunks = StereoCrossfadeMixer.ALBUM_GAP_FRAMES / (StereoCrossfadeMixer.SAMPLE_RATE / 50) // 30
        val finalSilenceChunkIndex = 60 + silenceChunks // 90th chunk = VERY last 20ms of silence gap!

        // 1. Streaming A -> Buffered B.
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
            takeBufferedNext = { val r = pendingB1; pendingB1 = null; r },
            restoreBufferedNext = { restoredB1 = it; pendingB1 = it },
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

        // 2. Streaming A -> Streaming non-EOF B (deferHeadFadeToNext = true).
        val segA2 = StreamingMusicSegment("fin_a2", "lofi_piano", 1L, 1_200L)
        segA2.append(pcmA)
        segA2.markEof()
        val segB2 = StreamingMusicSegment("fin_b2", "city_pop", 2L, 500L)
        segB2.append(pcmB)
        var handle2: StreamProducerHandle? = makeStreamHandle(segB2)
        var restoredH2: StreamProducerHandle? = null
        val seek2 = AtomicInteger(-1)
        val flushes2 = AtomicInteger(0)
        val txCount2 = AtomicInteger(0)
        val fired2 = AtomicBoolean(false)

        runStreamingSegmentLoop(
            seg = segA2,
            stepBytes = 3_840,
            crossfadeBytes = StereoCrossfadeMixer.ALBUM_TAIL_FADE_BYTES,
            isCurrent = { true },
            awaitIfPaused = {},
            consumeCrossfade = { false },
            takeBufferedNext = { null },
            takeStreamingHandoff = { val r = handle2; handle2 = null; r },
            restoreStreamingHandoff = { restoredH2 = it; handle2 = it },
            writeChunk = { _, _, l -> l },
            writeTransitionChunk = { _, _, l ->
                if (txCount2.incrementAndGet() == finalSilenceChunkIndex && fired2.compareAndSet(false, true)) {
                    seek2.set(0)
                }
                l
            },
            consumeSeekOffset = { val v = seek2.getAndSet(-1); if (v >= 0) v else null },
            hasPendingSeek = { seek2.get() >= 0 },
            readSeekedAt = { off, dst, maxLen ->
                if (off >= pcmA.size) 0
                else {
                    val take = minOf(maxLen, pcmA.size - off)
                    pcmA.copyInto(dst, 0, off, off + take)
                    take
                }
            },
            onSeekFlush = { flushes2.incrementAndGet() },
            onProgress = { _, _ -> },
        )
        assertEquals(1, flushes2.get())
        assertEquals("fin_b2", restoredH2?.segment?.segmentId)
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
            now = 6_200L // within 2s post-handoff window
            val r3 = coord.prepareCrossfadeOrPromotionLocked(automatic = false, activePlayLoop = true)
            assertEquals(DualSlotPlaybackCoordinator.CrossfadePlan.Rejected("ALREADY_TRANSITIONING"), r3)

            now = 8_000L // outside 2s post-handoff window
            val r4 = coord.prepareCrossfadeOrPromotionLocked(automatic = false, activePlayLoop = true)
            assertEquals(DualSlotPlaybackCoordinator.CrossfadePlan.Rejected("NO_BUFFERED_SEGMENT"), r4)
        }
    }

    @Test
    fun r2_p1_5_stalePlaybackGenerationCannotOverwriteNewSessionRollingState() {
        val lock = Any()
        val genGuard = MusicGenerationGuard()
        val coord = DualSlotPlaybackCoordinator(
            stateLock = lock,
            genGuard = genGuard,
            producerGen = AtomicLong(1L),
            livenessTransitionSeq = AtomicLong(0L),
            pauseSignal = PauseCrossfadeSignal(),
            thermalGate = MusicPrebufferThermalGate(),
            destroyed = AtomicBoolean(false),
            nowMs = { 0L },
        )

        synchronized(lock) {
            val oldGen = genGuard.nextPlayback()
            val newGen = genGuard.nextPlayback()
            coord.beginRollingOrResetLocked("new_session")
            coord.rollingAccumulatedMs = 12_000L
            coord.rollingSegmentIndex = 2

            // Exiting old generation attempts to commit stale rolling handoff -> MUST be rejected.
            val staleOk = coord.commitRollingHandoffIfCurrentLocked(
                expectedPlayGen = oldGen,
                fromRollingSessionId = "old_session",
                toRollingSessionId = "old_session",
                toHasRollingReference = true,
                fromDurationMs = 28_160L,
                overlapMs = 200L,
            )
            assertFalse(staleOk)
            assertEquals("new_session", coord.rollingSessionId)
            assertEquals(12_000L, coord.rollingAccumulatedMs)
            assertEquals(2, coord.rollingSegmentIndex)

            // Current generation commits cleanly.
            val freshOk = coord.commitRollingHandoffIfCurrentLocked(
                expectedPlayGen = newGen,
                fromRollingSessionId = "new_session",
                toRollingSessionId = "new_session",
                toHasRollingReference = true,
                fromDurationMs = 28_160L,
                overlapMs = 200L,
            )
            assertTrue(freshOk)
            assertEquals("new_session", coord.rollingSessionId)
            assertEquals(39_960L, coord.rollingAccumulatedMs)
            assertEquals(3, coord.rollingSegmentIndex)
        }
    }

    @Test
    fun r2_p2_1_rollingHandoffTotalTimecodeIsStrictlyMonotonicZeroBackwardJump() {
        val framesA = StereoCrossfadeMixer.SAMPLE_RATE // 1.0s
        val framesB = StereoCrossfadeMixer.SAMPLE_RATE // 1.0s
        val segA = StreamingMusicSegment("mono_a", "lofi_piano", 1L, 1_000L, rollingSessionId = "roll_m")
        segA.append(constantStereoPcm(framesA, 10_000))
        segA.markEof()
        val segB = BufferedMusicSegment(
            "mono_b",
            "lofi_piano",
            2L,
            constantStereoPcm(framesB, -10_000),
            hasRollingReference = true,
            rollingSessionId = "roll_m",
        )
        var maxPosA = 0L
        var pending: BufferedMusicSegment? = segB
        val out = runStreamingSegmentLoop(
            seg = segA,
            stepBytes = 3_840,
            crossfadeBytes = StereoCrossfadeMixer.ALBUM_TAIL_FADE_BYTES,
            isCurrent = { true },
            awaitIfPaused = {},
            consumeCrossfade = { false },
            takeBufferedNext = { val r = pending; pending = null; r },
            writeChunk = { _, _, l -> l },
            onProgress = { posMs, _ -> if (posMs > maxPosA) maxPosA = posMs },
        )
        assertEquals(1_000L, maxPosA)
        assertEquals(200L, out.handoffOverlapMs)
        assertEquals(200L, bytesToDurationMs(out.handoffOverlapBytes.toLong()))
        assertEquals(200L, bytesToDurationMs(out.nextOffset.toLong()))

        val coord = DualSlotPlaybackCoordinator(
            stateLock = Any(),
            genGuard = MusicGenerationGuard(),
            producerGen = AtomicLong(0L),
            livenessTransitionSeq = AtomicLong(0L),
            pauseSignal = PauseCrossfadeSignal(),
            thermalGate = MusicPrebufferThermalGate(),
            destroyed = AtomicBoolean(false),
            nowMs = { 0L },
        )
        coord.beginRollingOrResetLocked("roll_m")
        coord.advanceRollingHandoffLocked(
            fromRollingSessionId = "roll_m",
            toRollingSessionId = "roll_m",
            toHasRollingReference = true,
            fromDurationMs = 28_160L,
            overlapMs = out.handoffOverlapMs,
        )
        val totalEndA = 28_160L
        val startPosB = bytesToDurationMs(out.nextOffset.toLong())
        val totalStartB = coord.rollingAccumulatedMs + startPosB
        assertEquals(27_960L, coord.rollingAccumulatedMs)
        assertEquals(200L, startPosB)
        assertEquals(totalEndA, totalStartB) // EXACT 28,160 ms, 0 ms backward jump!
    }

    @Test
    fun r2_p2_2_rollingAndManualSkipWriteCompleteRawHeadBIntoRollingBuffer() {
        val framesA = StereoCrossfadeMixer.SAMPLE_RATE // 1.0s
        val framesB = StereoCrossfadeMixer.SAMPLE_RATE // 1.0s
        val pcmA = constantStereoPcm(framesA, 12_000)
        val pcmB = constantStereoPcm(framesB, -9_000)

        // 1. ROLLING_SHORT_SPLICE: RollingStereoPcmBuffer must end with exact unmixed 200ms head of B!
        val segA1 = StreamingMusicSegment("rb_a1", "lofi_piano", 1L, 1_000L, rollingSessionId = "roll_raw")
        segA1.append(pcmA)
        segA1.markEof()
        val segB1 = BufferedMusicSegment(
            "rb_b1",
            "lofi_piano",
            2L,
            pcmB,
            hasRollingReference = true,
            rollingSessionId = "roll_raw",
        )
        val rolling1 = RollingStereoPcmBuffer()
        var pending1: BufferedMusicSegment? = segB1
        val out1 = runStreamingSegmentLoop(
            seg = segA1,
            stepBytes = 3_840,
            crossfadeBytes = StereoCrossfadeMixer.ALBUM_TAIL_FADE_BYTES,
            isCurrent = { true },
            awaitIfPaused = {},
            consumeCrossfade = { false },
            takeBufferedNext = { val r = pending1; pending1 = null; r },
            writeChunk = { d, o, l -> rolling1.append(d, o, l); l },
            writeTransitionChunk = { _, _, l -> l },
            onRawRollingChunk = { d, o, l -> rolling1.append(d, o, l) },
            onProgress = { _, _ -> },
        )
        assertEquals(TrackTransitionStyle.ROLLING_SHORT_SPLICE, out1.handoffTransitionStyle)
        val snap1 = rolling1.snapshotLastBytes(rolling1.sizeBytes())
        val expectedHead1 = pcmB.copyOfRange(0, StereoCrossfadeMixer.ROLLING_SPLICE_BYTES)
        assertEquals(pcmA.size + expectedHead1.size, snap1.size)
        assertArrayEquals(pcmA, snap1.copyOfRange(0, pcmA.size))
        assertArrayEquals(expectedHead1, snap1.copyOfRange(pcmA.size, snap1.size))

        // 2. MANUAL_SKIP_CROSSFADE: RollingStereoPcmBuffer must end with exact unmixed 250ms head of B!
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
            hasBufferedNext = { pending2 != null },
            takeCrossfadeCandidate = { val r = pending2; pending2 = null; r to null },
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
    fun r3_p1_1_staleGenerationCannotTakeOrPromoteNewPrebufferOrPendingHandoff() {
        val lock = Any()
        val genGuard = MusicGenerationGuard()
        val producerGen = AtomicLong(1L)
        val livenessSeq = AtomicLong(0L)
        val coord = DualSlotPlaybackCoordinator(
            stateLock = lock,
            genGuard = genGuard,
            producerGen = producerGen,
            livenessTransitionSeq = livenessSeq,
            pauseSignal = PauseCrossfadeSignal(),
            thermalGate = MusicPrebufferThermalGate(),
            destroyed = AtomicBoolean(false),
            nowMs = { 0L },
        )

        synchronized(lock) {
            val oldPlayGen = genGuard.nextPlayback()
            val newPlayGen = genGuard.nextPlayback()
            val (_, newBgGen) = genGuard.nextPrebuffer()

            // Case 1: New session has a confirmed pendingStreamingHandoff.
            val pendingSeg = StreamingMusicSegment(
                segmentId = "new_pending",
                presetId = "lofi_piano",
                seed = 10L,
                estimatedDurationMs = 28_160L,
                hasRollingReference = true,
                rollingSessionId = "roll_new",
            )
            pendingSeg.append(constantStereoPcm(StereoCrossfadeMixer.ROLLING_SPLICE_FRAMES, 5_000))
            val pendingHandle = StreamProducerHandle(
                segment = pendingSeg,
                tokenSlot = NativeCancelTokenSlot(cancelFn = {}, freeFn = {}),
                streamSlot = ActiveStreamSlot(freeFn = {}),
                initialPlayGen = newPlayGen,
                initialProducerGen = 1L,
            )
            coord.pendingStreamingHandoff = pendingHandle

            // Old generation MUST return null and leave new session's pendingStreamingHandoff intact!
            val stalePendingTake = coord.takeOrPromoteStreamingHandoffLocked(
                myPlayGen = oldPlayGen,
                allowPromoteFromPrebuffer = true,
                fromRollingSessionId = "roll_new",
                allowRollingUnEofSplice = true,
            )
            assertTrue(stalePendingTake == null)
            assertTrue(coord.pendingStreamingHandoff === pendingHandle)

            // Current generation consumes it cleanly.
            val freshPendingTake = coord.takeOrPromoteStreamingHandoffLocked(
                myPlayGen = newPlayGen,
                allowPromoteFromPrebuffer = true,
            )
            assertTrue(freshPendingTake === pendingHandle)
            assertTrue(coord.pendingStreamingHandoff == null)

            // Case 2: New session has an active ready background prebuffer.
            val prebufSeg = StreamingMusicSegment(
                segmentId = "new_prebuf",
                presetId = "lofi_piano",
                seed = 11L,
                estimatedDurationMs = 28_160L,
                hasRollingReference = true,
                rollingSessionId = "roll_new",
            )
            prebufSeg.append(constantStereoPcm(StereoCrossfadeMixer.ROLLING_SPLICE_FRAMES, 6_000))
            val prebufHandle = StreamProducerHandle(
                segment = prebufSeg,
                tokenSlot = NativeCancelTokenSlot(cancelFn = {}, freeFn = {}),
                streamSlot = ActiveStreamSlot(freeFn = {}),
                initialPlayGen = newPlayGen,
                initialProducerGen = 0L,
                initialPrebufferGen = newBgGen,
                isBackgroundInitial = true,
            )
            prebufHandle.npuReleased = true
            prebufHandle.startGateOpened = true
            coord.activePrebufferHandle = prebufHandle
            coord.activePrebufferTask = PrebufferTaskState(newPlayGen, newBgGen, "new_prebuf")
            coord.prebufferInFlight = true
            assertTrue(
                prebufHandle.tryMarkReadyForStreamingHandoffLocked(
                    destroyed = false,
                    genGuard = genGuard,
                    currentProducerGen = producerGen.get(),
                    thermalAllowed = true,
                ),
            )

            // Old generation MUST NOT promote or clear new session's prebuffer!
            val stalePrebufTake = coord.takeOrPromoteStreamingHandoffLocked(
                myPlayGen = oldPlayGen,
                allowPromoteFromPrebuffer = true,
                fromRollingSessionId = "roll_new",
                allowRollingUnEofSplice = true,
            )
            assertTrue(stalePrebufTake == null)
            assertTrue(coord.activePrebufferHandle === prebufHandle)
            assertFalse(prebufHandle.promotedToForeground)

            // Current generation promotes it cleanly.
            val freshPrebufTake = coord.takeOrPromoteStreamingHandoffLocked(
                myPlayGen = newPlayGen,
                allowPromoteFromPrebuffer = true,
            )
            assertTrue(freshPrebufTake === prebufHandle)
            assertTrue(prebufHandle.promotedToForeground)
        }
    }

    @Test
    fun r3_p1_2_latePrebufferPromotionCommitsAtomicSnapshotWithZeroTornMix() {
        val lock = Any()
        val genGuard = MusicGenerationGuard()
        val producerGen = AtomicLong(1L)
        val livenessSeq = AtomicLong(0L)
        val coord = DualSlotPlaybackCoordinator(
            stateLock = lock,
            genGuard = genGuard,
            producerGen = producerGen,
            livenessTransitionSeq = livenessSeq,
            pauseSignal = PauseCrossfadeSignal(),
            thermalGate = MusicPrebufferThermalGate(),
            destroyed = AtomicBoolean(false),
            nowMs = { 2_000L },
        )

        // Case 1: Late Buffered B launch when playLoop is absent.
        synchronized(lock) {
            val segB = BufferedMusicSegment(
                segmentId = "late_buf_b",
                presetId = "city_pop",
                seed = 202L,
                pcm = constantStereoPcm(StereoCrossfadeMixer.SAMPLE_RATE, 4_000),
                hasRollingReference = true,
                rollingSessionId = "roll_atomic",
            )
            coord.activeSegmentId = "seg_a"
            coord.activePresetId = "lofi_piano"
            coord.activeSeed = 101L
            coord.positionMs = 28_160L
            coord.durationMs = 28_160L
            coord.rollingSessionId = "roll_atomic"
            coord.rollingAccumulatedMs = 28_160L
            coord.rollingSegmentIndex = 2
            coord.state = "idle"
            coord.playLoopExiting = true
            coord.bufferedNext = segB

            val plan = coord.prepareCrossfadeOrPromotionLocked(automatic = true, activePlayLoop = false)
            assertTrue(plan is DualSlotPlaybackCoordinator.CrossfadePlan.LaunchBuffered)

            val snap = coord.buildStateSnapshotLocked()
            assertEquals("generating", snap["state"])
            assertEquals("late_buf_b", snap["segmentId"])
            assertEquals("city_pop", snap["presetId"])
            assertEquals(202L, snap["seed"])
            assertEquals(0L, snap["positionMs"])
            assertEquals(56_320L, snap["rollingAccumulatedMs"])
            assertEquals(3, snap["rollingSegmentIndex"])
        }

        // Case 2: Late Streaming B launch when playLoop is absent.
        synchronized(lock) {
            val (pg, bg) = genGuard.nextPrebuffer()
            val segC = StreamingMusicSegment(
                segmentId = "late_stream_c",
                presetId = "tea_chamber",
                seed = 303L,
                estimatedDurationMs = 28_160L,
                hasRollingReference = true,
                rollingSessionId = "roll_atomic",
            )
            segC.append(constantStereoPcm(StereoCrossfadeMixer.SAMPLE_RATE, 5_000))
            val handleC = StreamProducerHandle(
                segment = segC,
                tokenSlot = NativeCancelTokenSlot(cancelFn = {}, freeFn = {}),
                streamSlot = ActiveStreamSlot(freeFn = {}),
                initialPlayGen = pg,
                initialProducerGen = 0L,
                initialPrebufferGen = bg,
                isBackgroundInitial = true,
            )
            handleC.npuReleased = true
            handleC.startGateOpened = true
            coord.activePrebufferHandle = handleC
            coord.activePrebufferTask = PrebufferTaskState(pg, bg, "late_stream_c")
            coord.prebufferInFlight = true
            assertTrue(
                handleC.tryMarkReadyForStreamingHandoffLocked(
                    destroyed = false,
                    genGuard = genGuard,
                    currentProducerGen = producerGen.get(),
                    thermalAllowed = true,
                ),
            )
            coord.launchingBufferedNext = false
            coord.playLoopExiting = true
            coord.state = "idle"
            coord.positionMs = 1_000L
            coord.durationMs = 1_000L

            val plan = coord.prepareCrossfadeOrPromotionLocked(automatic = true, activePlayLoop = false)
            assertTrue(plan is DualSlotPlaybackCoordinator.CrossfadePlan.LaunchStreaming)

            val snap = coord.buildStateSnapshotLocked()
            assertEquals("generating", snap["state"])
            assertEquals("late_stream_c", snap["segmentId"])
            assertEquals("tea_chamber", snap["presetId"])
            assertEquals(303L, snap["seed"])
            assertEquals(0L, snap["positionMs"])
            assertEquals(57_320L, snap["rollingAccumulatedMs"])
            assertEquals(4, snap["rollingSegmentIndex"])
        }
    }

    @Test
    fun r3_p1_4_seekDuringBufferedHeadFadeInCancelsRemainingFadeRestoresBAndFlushes() {
        val framesA = StereoCrossfadeMixer.ALBUM_TAIL_FADE_FRAMES * 2 // 2.4s so fadeBytes == 1.2s
        val tailStartOffset = StereoCrossfadeMixer.ALBUM_TAIL_FADE_BYTES
        val silenceChunks = StereoCrossfadeMixer.ALBUM_GAP_FRAMES / (StereoCrossfadeMixer.SAMPLE_RATE / 50) // 30 chunks
        val firstHeadFadeChunkIndex = 60 + silenceChunks + 1 // 91st chunk = VERY first 20ms of B's 150ms head fade-in!
        val pcmA = constantStereoPcm(framesA, 11_000)
        val pcmB = constantStereoPcm(StereoCrossfadeMixer.SAMPLE_RATE / 2, 7_000)

        // Buffered A -> Buffered B: seek fires on chunk #1 of B's 150ms head fade-in.
        val segA = BufferedMusicSegment("hf_a", "lofi_piano", 1L, pcmA)
        val segB = BufferedMusicSegment("hf_b", "city_pop", 2L, pcmB)
        var pendingB: BufferedMusicSegment? = segB
        var restoredB: BufferedMusicSegment? = null
        val seekTarget = AtomicInteger(-1)
        val flushes = AtomicInteger(0)
        val txCount = AtomicInteger(0)
        val fired = AtomicBoolean(false)
        val targetOffset = StereoCrossfadeMixer.SAMPLE_RATE / 5 * StereoCrossfadeMixer.FRAME_BYTES // 200ms
        var firstProgressAfterSeek: Long? = null
        var chunksBeforeFlush = -1

        val out = runBufferedSegmentLoop(
            activeSeg = segA,
            startOffset = tailStartOffset,
            stepBytes = 3_840, // 20ms
            crossfadeBytes = StereoCrossfadeMixer.ALBUM_TAIL_FADE_BYTES,
            isCurrent = { true },
            awaitIfPaused = {},
            consumeCrossfade = { false },
            hasBufferedNext = { pendingB != null },
            takeCrossfadeCandidate = { val r = pendingB; pendingB = null; r to null },
            restoreCandidate = { cand, _ -> restoredB = cand; pendingB = cand },
            writeChunk = { _, _, l -> l },
            writeTransitionChunk = { _, _, l ->
                val c = txCount.incrementAndGet()
                if (c == firstHeadFadeChunkIndex && fired.compareAndSet(false, true)) {
                    // Fire seek during the very first 20ms chunk of B's 150ms head fade-in.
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
        // Remaining 7 chunks of B's 150ms head fade-in MUST be cancelled immediately!
        assertEquals(firstHeadFadeChunkIndex, chunksBeforeFlush)
        assertEquals(200L, firstProgressAfterSeek)
        assertEquals("hf_b", restoredB?.segmentId)
        assertEquals("hf_b", out.nextBuffered?.segmentId)
        assertEquals(-1, seekTarget.get()) // seek was consumed, NEVER swallowed!
    }

    @Test
    fun r3_p1_5_realStreamingStartGateUnEofRollingBExecutes200msShortSpliceAndPreservesRawHead() {
        val lock = Any()
        val genGuard = MusicGenerationGuard()
        val producerGen = AtomicLong(1L)
        val livenessSeq = AtomicLong(0L)
        val coord = DualSlotPlaybackCoordinator(
            stateLock = lock,
            genGuard = genGuard,
            producerGen = producerGen,
            livenessTransitionSeq = livenessSeq,
            pauseSignal = PauseCrossfadeSignal(),
            thermalGate = MusicPrebufferThermalGate(),
            destroyed = AtomicBoolean(false),
            nowMs = { 0L },
        )

        val playGen = genGuard.nextPlayback()
        val (_, bgGen) = genGuard.nextPrebuffer()

        // Drive a real StreamingStartGate with hasRollingReference = true and eof = false.
        val realGate = StreamingStartGate(
            estimatedDurationMs = 28_160L,
            hasRollingReference = true,
        )
        val framesB = StereoCrossfadeMixer.SAMPLE_RATE / 2 // 500ms (>= 200ms splice head, still NOT EOF!)
        val pcmB = constantStereoPcm(framesB, -10_000)
        val segB = StreamingMusicSegment(
            segmentId = "gate_roll_b",
            presetId = "lofi_piano",
            seed = 77L,
            estimatedDurationMs = 28_160L,
            hasRollingReference = true,
            rollingSessionId = "roll_gate",
        )
        segB.append(pcmB) // NOT marked EOF!
        assertFalse(realGate.onReadResult(0L, 1_500L, 500L, eof = false, npuReleased = true))
        assertFalse(realGate.isOpened)

        val handleB = StreamProducerHandle(
            segment = segB,
            tokenSlot = NativeCancelTokenSlot(cancelFn = {}, freeFn = {}),
            streamSlot = ActiveStreamSlot(freeFn = {}),
            initialPlayGen = playGen,
            initialProducerGen = 0L,
            initialPrebufferGen = bgGen,
            isBackgroundInitial = true,
        )
        handleB.npuReleased = false
        handleB.startGateOpened = realGate.isOpened

        synchronized(lock) {
            coord.activePrebufferHandle = handleB
            coord.activePrebufferTask = PrebufferTaskState(playGen, bgGen, "gate_roll_b")
            coord.prebufferInFlight = true
            coord.rollingSessionId = "roll_gate"

            // While npuReleased == false, rolling un-EOF promotion MUST NOT fire yet.
            assertFalse(coord.canPromoteRollingUnEofForSpliceLocked("roll_gate"))
            assertTrue(
                coord.takeOrPromoteStreamingHandoffLocked(
                    myPlayGen = playGen,
                    allowPromoteFromPrebuffer = true,
                    fromRollingSessionId = "roll_gate",
                    allowRollingUnEofSplice = true,
                ) == null,
            )

            // Once npuReleased == true, even though real StreamingStartGate stays closed awaiting EOF:
            handleB.npuReleased = true
            assertFalse(coord.isPrebufferReadyForStreamingHandoffLocked())
            assertFalse(coord.canPromoteRollingUnEofForSpliceLocked("wrong_session"))
            assertTrue(coord.canPromoteRollingUnEofForSpliceLocked("roll_gate"))
        }

        // Now run A's streaming loop using the coordinator's real handoff callback!
        val framesA = StereoCrossfadeMixer.ROLLING_SPLICE_FRAMES * 2 // 400ms
        val pcmA = constantStereoPcm(framesA, 10_000)
        val segA = StreamingMusicSegment(
            segmentId = "gate_roll_a",
            presetId = "lofi_piano",
            seed = 76L,
            estimatedDurationMs = 400L,
            rollingSessionId = "roll_gate",
        )
        segA.append(pcmA)
        segA.markEof()
        val rolling = RollingStereoPcmBuffer()
        val txOut = ByteArrayOutputStream()

        val outcome = runStreamingSegmentLoop(
            seg = segA,
            stepBytes = 3_840,
            crossfadeBytes = StereoCrossfadeMixer.ALBUM_TAIL_FADE_BYTES,
            isCurrent = { true },
            awaitIfPaused = {},
            consumeCrossfade = { false },
            takeBufferedNext = { null },
            takeStreamingHandoff = {
                synchronized(lock) {
                    coord.takeOrPromoteStreamingHandoffLocked(
                        myPlayGen = playGen,
                        allowPromoteFromPrebuffer = true,
                        fromRollingSessionId = segA.rollingSessionId,
                        allowRollingUnEofSplice = true,
                    )
                }
            },
            writeChunk = { d, o, l -> rolling.append(d, o, l); l },
            writeTransitionChunk = { d, o, l -> txOut.write(d, o, l); l },
            onRawRollingChunk = { d, o, l -> rolling.append(d, o, l) },
            onProgress = { _, _ -> },
        )

        assertTrue(outcome.handoffStreaming === handleB)
        assertTrue(handleB.promotedToForeground)
        assertTrue(handleB.startGateOpened)
        assertEquals(TrackTransitionStyle.ROLLING_SHORT_SPLICE, outcome.handoffTransitionStyle)
        assertFalse(outcome.handoffApplyHeadFadeIn)
        assertEquals(StereoCrossfadeMixer.ROLLING_SPLICE_BYTES, outcome.handoffOverlapBytes)
        assertEquals(200L, outcome.handoffOverlapMs)
        assertEquals(StereoCrossfadeMixer.ROLLING_SPLICE_BYTES, txOut.size())
        // Equal-power midpoint cancels +10k / -10k to ~0.
        assertTrue(abs(readSample(txOut.toByteArray(), StereoCrossfadeMixer.ROLLING_SPLICE_FRAMES / 2, 0).toInt()) < 50)
        // RollingStereoPcmBuffer holds exact un-faded A + raw 200ms head of B!
        val rollingSnap = rolling.snapshotLastBytes(rolling.sizeBytes())
        val expectedHeadB = pcmB.copyOfRange(0, StereoCrossfadeMixer.ROLLING_SPLICE_BYTES)
        assertEquals(pcmA.size + expectedHeadB.size, rollingSnap.size)
        assertArrayEquals(pcmA, rollingSnap.copyOfRange(0, pcmA.size))
        assertArrayEquals(expectedHeadB, rollingSnap.copyOfRange(pcmA.size, rollingSnap.size))
        // Streaming segment B retains exact remaining 300ms PCM!
        assertEquals(
            (framesB - StereoCrossfadeMixer.ROLLING_SPLICE_FRAMES) * StereoCrossfadeMixer.FRAME_BYTES,
            segB.availableBytes(),
        )
    }

    @Test
    fun wave4R4P1_2_earlyStreamBEofWhileAIsActiveWritesZeroCursorAndPreservesACursor() {
        val dir = Files.createTempDirectory("wave4_r4_eof_cursor").toFile()
        try {
            val cache = MusicSessionCache(dir, minDurationMs = 0L)
            val pcmA = constantStereoPcm(48_000, 3_000) // 1s
            val pcmB = constantStereoPcm(48_000, -3_000) // 1s

            // Track A is active at 750ms in the session cache.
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

            // Stream B hits EOF while A is still activeSegmentId at 750ms -> cursor MUST be 0ms and NOT touch A!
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

            // Even with an empty cache (A not yet archived), early B EOF must never inherit A's 28s position.
            val emptyDir = Files.createTempDirectory("wave4_r4_eof_empty").toFile()
            try {
                val emptyCache = MusicSessionCache(emptyDir, minDurationMs = 0L)
                val emptyEarlyB = resolveStreamEofCacheCursor(
                    activeSegmentId = "seg_a",
                    streamSegmentId = "seg_b",
                    currentPositionMs = 28_000L,
                )
                assertEquals(0L, emptyEarlyB.positionMs)
                assertFalse(emptyEarlyB.updateCursor)
                emptyCache.recordTrack(
                    pcm = pcmB,
                    title = "Track B",
                    presetId = "lofi_piano",
                    seed = 2L,
                    bpm = 84,
                    caption = "piano",
                    id = "seg_b",
                    createdAtMs = 2_000L,
                    positionMs = emptyEarlyB.positionMs,
                    updateCursor = emptyEarlyB.updateCursor,
                )
                assertEquals(0L, emptyCache.loadHistory().lastPositionMs)
            } finally {
                emptyDir.deleteRecursively()
            }

            // Once B owns activeSegmentId, its EOF cursor records B's own position.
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
    fun wave4R4P1_1_promotedBufferingSnapshotTracksLifecycleAcrossWaitPauseStartAndAbort() {
        val lock = Any()
        val genGuard = MusicGenerationGuard()
        val prodGen = AtomicLong(1L)
        val seq = AtomicLong(0L)
        val pauseSignal = PauseCrossfadeSignal()
        val thermalGate = MusicPrebufferThermalGate()
        val destroyed = AtomicBoolean(false)
        val coord = DualSlotPlaybackCoordinator(
            stateLock = lock,
            genGuard = genGuard,
            producerGen = prodGen,
            livenessTransitionSeq = seq,
            pauseSignal = pauseSignal,
            thermalGate = thermalGate,
            destroyed = destroyed,
            nowMs = { 5_000L },
        )

        synchronized(lock) {
            genGuard.nextPlayback()
            val (playGen, bgGen) = genGuard.nextPrebuffer()
            val segB = StreamingMusicSegment(
                segmentId = "prom_b",
                presetId = "lofi_piano",
                seed = 9L,
                estimatedDurationMs = 28_160L,
                hasRollingReference = true,
                rollingSessionId = "roll_prom",
            )
            val handleB = StreamProducerHandle(
                segment = segB,
                tokenSlot = NativeCancelTokenSlot(cancelFn = {}, freeFn = {}),
                streamSlot = ActiveStreamSlot(freeFn = {}),
                initialPlayGen = playGen,
                initialProducerGen = prodGen.get(),
                initialPrebufferGen = bgGen,
                isBackgroundInitial = true,
            )
            coord.state = "playing"
            coord.activeSegmentId = "prom_a"
            coord.durationMs = 28_000L
            coord.rollingSessionId = "roll_prom"
            coord.rollingAccumulatedMs = 28_000L
            coord.rollingSegmentIndex = 1
            coord.activePrebufferHandle = handleB
            coord.activePrebufferTask = PrebufferTaskState(playGen, bgGen, "prom_b")
            coord.prebufferInFlight = true

            assertFalse(coord.buildStateSnapshotLocked()["promotedBuffering"] as Boolean)

            val eager = coord.tryEagerPromoteToBufferingLocked()
            assertTrue(eager === handleB)
            val snapWaiting = coord.buildStateSnapshotLocked()
            assertEquals("generating", snapWaiting["state"])
            assertEquals(true, snapWaiting["promotedBuffering"])
            assertEquals(56_000L, snapWaiting["rollingAccumulatedMs"])
            assertEquals(2, snapWaiting["rollingSegmentIndex"])

            // Pause during StartGate wait preserves promotedBuffering=true.
            coord.resolvePauseLocked()
            val snapPausedWait = coord.buildStateSnapshotLocked()
            assertEquals("paused", snapPausedWait["state"])
            assertEquals(true, snapPausedWait["bufferingPaused"])
            assertEquals(true, snapPausedWait["promotedBuffering"])

            // Resume wait returns to generating + promotedBuffering=true.
            coord.resolveResumeLocked(remoteAction = null, activePlayLoop = false)
            val snapResumedWait = coord.buildStateSnapshotLocked()
            assertEquals("generating", snapResumedWait["state"])
            assertEquals(true, snapResumedWait["promotedBuffering"])

            // Once first chunk arrives and StartGate claims foreground start, promotedBuffering clears.
            segB.append(constantStereoPcm(480, 1_000))
            handleB.startGateOpened = true
            assertTrue(coord.tryClaimEagerForegroundStartLocked(handleB))
            val snapPlaying = coord.buildStateSnapshotLocked()
            assertEquals("playing", snapPlaying["state"])
            assertEquals(false, snapPlaying["promotedBuffering"])

            // Abort also clears promotedBuffering if re-entered.
            coord.promotedBuffering = true
            coord.state = "generating"
            assertTrue(coord.abortPlaybackFailureLocked(handleB.activePlayGen, "TEST_ERR") != null)
            assertEquals(false, coord.buildStateSnapshotLocked()["promotedBuffering"])
        }
    }

    @Test
    fun automaticTriggerNeverCutsStreamingOrBufferedSegmentMidSong() {
        val framesA = StereoCrossfadeMixer.SAMPLE_RATE * 2 // 2.0s
        val pcmA = constantStereoPcm(framesA, 3_000)
        val pcmB = constantStereoPcm(StereoCrossfadeMixer.SAMPLE_RATE / 2, -3_000)
        val candB = BufferedMusicSegment("seg_b", "lofi_piano", 2L, pcmB)

        // 1. Streaming segment: AUTOMATIC trigger mid-song must be ignored until EOF.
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
            takeBufferedNext = { candB },
            writeChunk = { _, _, l -> streamWritten += l; l },
            onProgress = { _, _ -> },
        )
        assertTrue(streamTriggerFired)
        assertTrue(streamOut.nextSegment === candB)
        assertEquals(TrackTransitionStyle.ALBUM_BREATHING_GAP, streamOut.handoffTransitionStyle)
        assertEquals(pcmA.size, streamWritten)

        // 2. Buffered segment: AUTOMATIC trigger mid-song must be ignored until tail lookahead.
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
            hasBufferedNext = { true },
            takeCrossfadeCandidate = { candB to null },
            writeChunk = { _, _, l -> bufWritten += l; l },
            onProgress = { _ -> },
        )
        assertTrue(bufTriggerFired)
        assertTrue(bufOut.nextBuffered === candB)
        assertEquals(TrackTransitionStyle.ALBUM_BREATHING_GAP, bufOut.handoffTransitionStyle)
        assertEquals(pcmA.size, bufWritten)

        // 3. Control: MANUAL trigger MAY still cut mid-song.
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
            hasBufferedNext = { true },
            takeCrossfadeCandidate = { candB to null },
            writeChunk = { _, _, l -> manualWritten += l; l },
            onProgress = { _ -> },
        )
        assertTrue(manualTriggerFired)
        assertTrue(manualOut.nextBuffered === candB)
        assertEquals(TrackTransitionStyle.MANUAL_SKIP_CROSSFADE, manualOut.handoffTransitionStyle)
        assertTrue(manualWritten < pcmA.size / 2)
    }
}
