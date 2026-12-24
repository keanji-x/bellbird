package io.bellbird.tts.music

import java.io.OutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.sqrt

/** Pure JVM DSP: transition curves, silence gaps, and equal-power crossfade for 48 kHz stereo PCM16 LE. */
internal object StereoCrossfadeMixer {
    const val SAMPLE_RATE = 48_000
    const val CHANNELS = 2
    const val FRAME_BYTES = 4
    const val DEFAULT_CROSSFADE_FRAMES = SAMPLE_RATE * 2
    const val DEFAULT_CROSSFADE_BYTES = DEFAULT_CROSSFADE_FRAMES * FRAME_BYTES

    /** 1.2 s gentle cosine tail fade-out for album-style track endings. */
    const val ALBUM_TAIL_FADE_FRAMES = (SAMPLE_RATE * 1.2).toInt()
    const val ALBUM_TAIL_FADE_BYTES = ALBUM_TAIL_FADE_FRAMES * FRAME_BYTES

    /** 0.6 s silent breathing gap between distinct radio tracks. */
    const val ALBUM_GAP_FRAMES = (SAMPLE_RATE * 0.6).toInt()
    const val ALBUM_GAP_BYTES = ALBUM_GAP_FRAMES * FRAME_BYTES

    /** 0.15 s gentle cosine head fade-in for incoming radio tracks. */
    const val ALBUM_HEAD_FADE_FRAMES = (SAMPLE_RATE * 0.15).toInt()
    const val ALBUM_HEAD_FADE_BYTES = ALBUM_HEAD_FADE_FRAMES * FRAME_BYTES

    /** 0.2 s short equal-power phase splice between rolling continuation segments. */
    const val ROLLING_SPLICE_FRAMES = (SAMPLE_RATE * 0.2).toInt()
    const val ROLLING_SPLICE_BYTES = ROLLING_SPLICE_FRAMES * FRAME_BYTES

    /** 0.25 s crisp short crossfade for manual skip next actions. */
    const val MANUAL_SKIP_FADE_FRAMES = (SAMPLE_RATE * 0.25).toInt()
    const val MANUAL_SKIP_FADE_BYTES = MANUAL_SKIP_FADE_FRAMES * FRAME_BYTES

    /** 1.5 s gentle equal-power blend for same-station instrumental transitions. */
    const val HARMONIC_SOFT_BLEND_FRAMES = (SAMPLE_RATE * 1.5).toInt()
    const val HARMONIC_SOFT_BLEND_BYTES = HARMONIC_SOFT_BLEND_FRAMES * FRAME_BYTES

    /**
     * Blend the tail of [tailA] with the head of [headB] using equal-power `cos/sin` curves.
     * Automatically shortens the blend window when either input is shorter than [maxFrames].
     */
    fun crossfadeBytes(
        tailA: ByteArray,
        headB: ByteArray,
        maxFrames: Int = DEFAULT_CROSSFADE_FRAMES,
    ): ByteArray {
        val framesA = tailA.size / FRAME_BYTES
        val framesB = headB.size / FRAME_BYTES
        val frames = minOf(framesA, framesB, maxFrames.coerceAtLeast(0))
        if (frames <= 0) return ByteArray(0)
        val startA = (framesA - frames) * FRAME_BYTES
        val out = ByteArray(frames * FRAME_BYTES)
        val denom = if (frames > 1) (frames - 1).toDouble() else 1.0
        for (i in 0 until frames) {
            val t = if (frames > 1) i.toDouble() / denom else 0.5
            val angle = t * (PI * 0.5)
            val gainA = cos(angle)
            val gainB = sin(angle)
            for (ch in 0 until CHANNELS) {
                val off = i * FRAME_BYTES + ch * 2
                val sA = readLeShort(tailA, startA + off).toDouble()
                val sB = readLeShort(headB, off).toDouble()
                val mixed = Math.round(sA * gainA + sB * gainB).coerceIn(-32768L, 32767L).toInt()
                writeLeShort(out, off, mixed)
            }
        }
        return out
    }

    /**
     * Returns a frame-aligned copy of [pcm] with a quarter-wave cosine fade-out
     * (`1.0 -> 0.0`) applied over the last [fadeFrames] frames (clamped if shorter).
     * Never mutates [pcm].
     */
    fun applyCosineFadeOut(
        pcm: ByteArray,
        fadeFrames: Int = ALBUM_TAIL_FADE_FRAMES,
    ): ByteArray {
        val totalFrames = pcm.size / FRAME_BYTES
        if (totalFrames <= 0) return ByteArray(0)
        val out = pcm.copyOf(totalFrames * FRAME_BYTES)
        val actualFade = fadeFrames.coerceIn(0, totalFrames)
        if (actualFade <= 0) return out
        val startFrame = totalFrames - actualFade
        val denom = if (actualFade > 1) (actualFade - 1).toDouble() else 1.0
        for (i in 0 until actualFade) {
            val t = if (actualFade > 1) i.toDouble() / denom else 1.0
            val gain = cos(t * (PI * 0.5))
            val frameOff = (startFrame + i) * FRAME_BYTES
            for (ch in 0 until CHANNELS) {
                val off = frameOff + ch * 2
                val sample = readLeShort(out, off).toDouble()
                val scaled = Math.round(sample * gain).coerceIn(-32768L, 32767L).toInt()
                writeLeShort(out, off, scaled)
            }
        }
        return out
    }

    /**
     * Returns a frame-aligned copy of [pcm] with a quarter-wave cosine fade-in
     * (`0.0 -> 1.0`) applied over the first [fadeFrames] frames (clamped if shorter).
     * Never mutates [pcm].
     */
    fun applyCosineFadeIn(
        pcm: ByteArray,
        fadeFrames: Int = ALBUM_HEAD_FADE_FRAMES,
    ): ByteArray = applyCosineFadeInSlice(pcm, startFrame = 0, totalFadeFrames = fadeFrames)

    /**
     * Returns a frame-aligned copy of [pcm] with a continuous quarter-wave sine fade-in
     * (`0.0 -> 1.0`) applied starting at global frame index [startFrame] out of
     * [totalFadeFrames]. Never mutates [pcm] and never resets gain across chunk boundaries.
     */
    fun applyCosineFadeInSlice(
        pcm: ByteArray,
        startFrame: Int,
        totalFadeFrames: Int = ALBUM_HEAD_FADE_FRAMES,
    ): ByteArray {
        val totalFrames = pcm.size / FRAME_BYTES
        if (totalFrames <= 0) return ByteArray(0)
        val out = pcm.copyOf(totalFrames * FRAME_BYTES)
        if (totalFadeFrames <= 0 || startFrame >= totalFadeFrames) return out
        val denom = if (totalFadeFrames > 1) (totalFadeFrames - 1).toDouble() else 1.0
        val safeStart = startFrame.coerceAtLeast(0)
        for (i in 0 until totalFrames) {
            val globalFrame = safeStart + i
            if (globalFrame >= totalFadeFrames) break
            val t = if (totalFadeFrames > 1) globalFrame.toDouble() / denom else 0.0
            val gain = sin(t * (PI * 0.5))
            val frameOff = i * FRAME_BYTES
            for (ch in 0 until CHANNELS) {
                val off = frameOff + ch * 2
                val sample = readLeShort(out, off).toDouble()
                val scaled = Math.round(sample * gain).coerceIn(-32768L, 32767L).toInt()
                writeLeShort(out, off, scaled)
            }
        }
        return out
    }

    /** Returns [frames] of 48 kHz stereo PCM16 LE silence (strictly 4-byte frame aligned). */
    fun silenceBytes(frames: Int = ALBUM_GAP_FRAMES): ByteArray =
        ByteArray(frames.coerceAtLeast(0) * FRAME_BYTES)

    fun rmsAmplitude(pcm: ByteArray, offset: Int = 0, length: Int = pcm.size - offset): Double {
        val safeOff = offset.coerceIn(0, pcm.size)
        val avail = (pcm.size - safeOff).coerceAtMost(length.coerceAtLeast(0))
        val aligned = (avail / 2) * 2
        if (aligned <= 0) return 0.0
        var sumSq = 0.0
        val samples = aligned / 2
        var i = safeOff
        val end = safeOff + aligned
        while (i < end) {
            val v = readLeShort(pcm, i).toDouble() / 32768.0
            sumSq += v * v
            i += 2
        }
        return sqrt(sumSq / samples).coerceIn(0.0, 1.0)
    }

    private fun readLeShort(buf: ByteArray, off: Int): Int {
        val lo = buf[off].toInt() and 0xFF
        val hi = buf[off + 1].toInt()
        return (hi shl 8) or lo
    }

    private fun writeLeShort(buf: ByteArray, off: Int, value: Int) {
        buf[off] = (value and 0xFF).toByte()
        buf[off + 1] = ((value ushr 8) and 0xFF).toByte()
    }
}

/** Frame-aligned circular ring buffer retaining the latest 30 seconds of stereo PCM16 LE. */
internal class RollingStereoPcmBuffer(
    capacityBytes: Int = DEFAULT_CAPACITY_BYTES,
) {
    companion object {
        const val DEFAULT_SECONDS = 30
        const val DEFAULT_CAPACITY_BYTES =
            DEFAULT_SECONDS * StereoCrossfadeMixer.SAMPLE_RATE * StereoCrossfadeMixer.FRAME_BYTES
    }

    private val alignedCap = (capacityBytes / StereoCrossfadeMixer.FRAME_BYTES) * StereoCrossfadeMixer.FRAME_BYTES
    private val ring = ByteArray(alignedCap.coerceAtLeast(StereoCrossfadeMixer.FRAME_BYTES))
    private var writePos = 0
    private var filled = 0

    @Synchronized
    fun append(data: ByteArray, offset: Int = 0, length: Int = data.size - offset) {
        val safeOff = offset.coerceIn(0, data.size)
        val avail = (data.size - safeOff).coerceAtMost(length.coerceAtLeast(0))
        val alignedLen = (avail / StereoCrossfadeMixer.FRAME_BYTES) * StereoCrossfadeMixer.FRAME_BYTES
        if (alignedLen <= 0) return
        val start = if (alignedLen > ring.size) safeOff + (alignedLen - ring.size) else safeOff
        var remaining = alignedLen.coerceAtMost(ring.size)
        var src = start
        while (remaining > 0) {
            val chunk = minOf(remaining, ring.size - writePos)
            data.copyInto(ring, destinationOffset = writePos, startIndex = src, endIndex = src + chunk)
            writePos = (writePos + chunk) % ring.size
            src += chunk
            remaining -= chunk
            filled = (filled + chunk).coerceAtMost(ring.size)
        }
    }

    @Synchronized
    fun snapshotLastBytes(maxBytes: Int): ByteArray {
        val alignedMax = (maxBytes.coerceAtLeast(0) / StereoCrossfadeMixer.FRAME_BYTES) * StereoCrossfadeMixer.FRAME_BYTES
        val take = minOf(filled, alignedMax)
        if (take <= 0) return ByteArray(0)
        val out = ByteArray(take)
        val start = (writePos - take + ring.size) % ring.size
        val first = minOf(take, ring.size - start)
        ring.copyInto(out, destinationOffset = 0, startIndex = start, endIndex = start + first)
        if (first < take) {
            ring.copyInto(out, destinationOffset = first, startIndex = 0, endIndex = take - first)
        }
        return out
    }

    fun snapshotLastSeconds(seconds: Int): ByteArray {
        val bytes = seconds.coerceIn(1, 300) * StereoCrossfadeMixer.SAMPLE_RATE * StereoCrossfadeMixer.FRAME_BYTES
        return snapshotLastBytes(bytes)
    }

    @Synchronized
    fun sizeBytes(): Int = filled

    @Synchronized
    fun clear() {
        writePos = 0
        filled = 0
    }
}

/** Standard 48 kHz / 2-channel / 16-bit PCM RIFF WAVE writer with strict bounds checks. */
internal object StereoWavWriter {
    const val HEADER_BYTES = 44

    fun wavHeader(
        dataBytes: Int,
        sampleRate: Int = StereoCrossfadeMixer.SAMPLE_RATE,
    ): ByteArray {
        require(sampleRate > 0) { "sampleRate must be > 0" }
        require(dataBytes >= 0 && dataBytes % StereoCrossfadeMixer.FRAME_BYTES == 0) {
            "dataBytes must be non-negative and 4-byte aligned"
        }
        require(dataBytes <= Int.MAX_VALUE - 36) { "WAV payload exceeds 32-bit RIFF limit" }
        val byteRate = sampleRate.toLong() * StereoCrossfadeMixer.FRAME_BYTES
        require(byteRate <= Int.MAX_VALUE) { "byteRate overflow" }
        return ByteBuffer.allocate(HEADER_BYTES).order(ByteOrder.LITTLE_ENDIAN)
            .put("RIFF".toByteArray(Charsets.US_ASCII))
            .putInt(36 + dataBytes)
            .put("WAVEfmt ".toByteArray(Charsets.US_ASCII))
            .putInt(16)
            .putShort(1) // PCM
            .putShort(StereoCrossfadeMixer.CHANNELS.toShort())
            .putInt(sampleRate)
            .putInt(byteRate.toInt())
            .putShort(StereoCrossfadeMixer.FRAME_BYTES.toShort())
            .putShort(16)
            .put("data".toByteArray(Charsets.US_ASCII))
            .putInt(dataBytes)
            .array()
    }

    fun writeTo(output: OutputStream, pcm: ByteArray, sampleRate: Int = StereoCrossfadeMixer.SAMPLE_RATE) {
        output.write(wavHeader(pcm.size, sampleRate))
        if (pcm.isNotEmpty()) output.write(pcm)
    }
}
