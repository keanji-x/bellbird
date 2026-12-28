package io.bellbird.tts.music

import java.util.Arrays
import kotlin.math.sqrt

/**
 * Pure JVM, frame-aligned, randomly seekable 48 kHz stereo PCM16 LE buffer for the
 * currently active track (default cap: 260 s = 49.92 MB < 48 MiB staged WAV cap,
 * lazily allocated from 256 KiB).
 *
 * Supports concurrent streaming append from the producer thread and frame-aligned
 * seeking/reading/envelope extraction from the playback & snapshot threads. Tracks
 * capacity overflow so callers fail closed instead of archiving truncated audio.
 */
internal class SeekablePcmBuffer(
    capacityBytes: Int = DEFAULT_CAPACITY_BYTES,
) {
    companion object {
        const val DEFAULT_SECONDS = 260
        const val DEFAULT_CAPACITY_BYTES =
            DEFAULT_SECONDS * StereoCrossfadeMixer.SAMPLE_RATE * StereoCrossfadeMixer.FRAME_BYTES
        const val DEFAULT_WAVEFORM_BUCKETS = 48
        const val INITIAL_CAPACITY = 256 * 1024
    }

    private val frameBytes = StereoCrossfadeMixer.FRAME_BYTES
    private val sampleRate = StereoCrossfadeMixer.SAMPLE_RATE
    private val alignedCap = (capacityBytes / frameBytes).coerceAtLeast(1) * frameBytes
    private val initialCap = minOf(alignedCap, INITIAL_CAPACITY).coerceAtLeast(frameBytes)
    private var buf = ByteArray(initialCap)
    private var written = 0
    private var overflowed = false
    private var closed = false
    private var transferred = false
    private var version = 0L
    private var cachedPeaksVersion = -1L
    private var cachedPeaksBuckets = -1
    private var cachedPeaks: List<Double> = emptyList()

    private fun ensureCapacity(required: Int) {
        if (required <= buf.size) return
        val capped = required.coerceAtMost(alignedCap)
        if (capped <= buf.size) return
        var newCap = buf.size.coerceAtLeast(initialCap)
        while (newCap < capped) {
            newCap = if (newCap >= alignedCap / 2 || newCap <= 0) alignedCap else newCap * 2
        }
        buf = Arrays.copyOf(buf, newCap)
    }

    @Synchronized
    fun isClosedOrTransferred(): Boolean = closed || transferred

    @Synchronized
    fun hasOverflowed(): Boolean = overflowed

    @Synchronized
    fun reset() {
        written = 0
        overflowed = false
        closed = false
        transferred = false
        version++
        cachedPeaksVersion = -1L
    }

    /** Clears all buffered audio and releases the backing array back to GC. */
    @Synchronized
    fun release() {
        buf = ByteArray(0)
        written = 0
        overflowed = false
        closed = true
        version++
        cachedPeaksVersion = -1L
        cachedPeaks = emptyList()
    }

    /**
     * Atomically transfers 100% of buffered PCM into [target] and releases this buffer.
     * Used during prebuffer-to-foreground streaming promotion so zero opening PCM is lost.
     */
    @Synchronized
    fun transferTo(target: SeekablePcmBuffer): Int {
        if (this === target) return written
        val srcOverflowed = overflowed
        val snapshot = if (written <= 0) ByteArray(0) else buf.copyOf(written)
        target.resetWith(snapshot, markOverflowed = srcOverflowed)
        buf = ByteArray(0)
        written = 0
        overflowed = false
        transferred = true
        version++
        cachedPeaksVersion = -1L
        cachedPeaks = emptyList()
        return snapshot.size
    }

    @Synchronized
    fun resetWith(pcm: ByteArray, markOverflowed: Boolean = false) {
        val alignedInput = (pcm.size / frameBytes) * frameBytes
        val aligned = (pcm.size.coerceAtMost(alignedCap) / frameBytes) * frameBytes
        written = 0
        overflowed = markOverflowed || alignedInput > alignedCap
        closed = false
        transferred = false
        if (aligned > 0) {
            ensureCapacity(aligned)
            pcm.copyInto(buf, destinationOffset = 0, startIndex = 0, endIndex = aligned)
            written = aligned
        }
        version++
        cachedPeaksVersion = -1L
    }

    /** Appends frame-aligned PCM bytes up to capacity. Returns the number of bytes appended. */
    @Synchronized
    fun append(data: ByteArray, offset: Int = 0, length: Int = data.size - offset): Int {
        if (closed || transferred) return 0
        val safeOff = offset.coerceIn(0, data.size)
        val avail = (data.size - safeOff).coerceAtMost(length.coerceAtLeast(0))
        val alignedAvail = (avail / frameBytes) * frameBytes
        val remainingCap = alignedCap - written
        val toCopy = ((minOf(avail, remainingCap)) / frameBytes) * frameBytes
        if (alignedAvail > toCopy) {
            overflowed = true
        }
        if (toCopy <= 0) return 0
        ensureCapacity(written + toCopy)
        data.copyInto(buf, destinationOffset = written, startIndex = safeOff, endIndex = safeOff + toCopy)
        written += toCopy
        version++
        return toCopy
    }

    @Synchronized
    fun bufferedBytes(): Int = written

    @Synchronized
    fun bufferedMs(): Long = bytesToDurationMs(written.toLong())

    @Synchronized
    fun capacityMs(): Long = bytesToDurationMs(alignedCap.toLong())

    /** Clamps [positionMs] to `[0, bufferedMs]` and returns a frame-aligned byte offset. */
    @Synchronized
    fun seekToMs(positionMs: Long): Int {
        if (written < frameBytes || positionMs <= 0L) return 0
        val rawBytes = positionMs.coerceAtMost(bufferedMs()) * sampleRate.toLong() * frameBytes / 1000L
        val clamped = rawBytes.coerceIn(0L, written.toLong()).toInt()
        return (clamped / frameBytes) * frameBytes
    }

    /** Copies up to [maxLen] frame-aligned bytes starting at [byteOffset] into [dst]. */
    @Synchronized
    fun readAt(
        byteOffset: Int,
        dst: ByteArray,
        dstOffset: Int = 0,
        maxLen: Int = dst.size - dstOffset,
    ): Int {
        val safeByteOffset = ((byteOffset.coerceIn(0, written)) / frameBytes) * frameBytes
        val avail = written - safeByteOffset
        if (avail < frameBytes) return 0
        val safeDstOff = dstOffset.coerceIn(0, dst.size)
        val dstAvail = (dst.size - safeDstOff).coerceAtMost(maxLen.coerceAtLeast(0))
        val toRead = (minOf(avail, dstAvail) / frameBytes) * frameBytes
        if (toRead <= 0) return 0
        buf.copyInto(dst, destinationOffset = safeDstOff, startIndex = safeByteOffset, endIndex = safeByteOffset + toRead)
        return toRead
    }

    @Synchronized
    fun snapshotBytes(): ByteArray = if (written <= 0) ByteArray(0) else buf.copyOf(written)

    /**
     * Computes a compact normalized `[0.0..1.0]` RMS envelope across [buckets] columns
     * for the Braun perforated dot-matrix waveform. Memoized by `(version, buckets)`.
     */
    @Synchronized
    fun waveformPeaks(buckets: Int = DEFAULT_WAVEFORM_BUCKETS): List<Double> {
        val safeBuckets = buckets.coerceIn(8, 128)
        if (written < frameBytes) return emptyList()
        if (cachedPeaksVersion == version && cachedPeaksBuckets == safeBuckets) {
            return cachedPeaks
        }
        val totalFrames = written / frameBytes
        val raw = DoubleArray(safeBuckets)
        var maxVal = 0.0
        for (b in 0 until safeBuckets) {
            val startFrame = (b.toLong() * totalFrames / safeBuckets).toInt()
            val endFrame = (((b + 1).toLong() * totalFrames / safeBuckets).toInt()).coerceAtLeast(startFrame + 1)
                .coerceAtMost(totalFrames)
            // Stride larger windows so envelope computation stays sub-millisecond on 120 s clips.
            val frameCount = endFrame - startFrame
            val stride = (frameCount / 64).coerceAtLeast(1)
            var sumSq = 0.0
            var samples = 0
            var f = startFrame
            while (f < endFrame) {
                val off = f * frameBytes
                val lLo = buf[off].toInt() and 0xFF
                val lHi = buf[off + 1].toInt()
                val l = ((lHi shl 8) or lLo).toDouble() / 32768.0
                val rLo = buf[off + 2].toInt() and 0xFF
                val rHi = buf[off + 3].toInt()
                val r = ((rHi shl 8) or rLo).toDouble() / 32768.0
                val mono = 0.5 * (l + r)
                sumSq += mono * mono
                samples++
                f += stride
            }
            val rms = if (samples > 0) sqrt(sumSq / samples) else 0.0
            raw[b] = rms
            if (rms > maxVal) maxVal = rms
        }
        val scale = if (maxVal > 1e-4) maxVal else 1.0
        val out = ArrayList<Double>(safeBuckets)
        for (b in 0 until safeBuckets) {
            val norm = (raw[b] / scale).coerceIn(0.0, 1.0)
            // Round to 3 decimals for compact EventChannel snapshots.
            out.add(Math.round(norm * 1000.0) / 1000.0)
        }
        cachedPeaksVersion = version
        cachedPeaksBuckets = safeBuckets
        cachedPeaks = out
        return out
    }
}

/**
 * Pure-JVM generation-guarded wrapper around [SeekablePcmBuffer] ensuring a
 * retiring playback loop from an older `playGen` can never clear, overwrite,
 * or append into a newer generation's seekable PCM buffer.
 */
internal class GenerationGuardedSeekBuffer(
    private val buffer: SeekablePcmBuffer = SeekablePcmBuffer(),
) {
    private var ownerGen: Long = 0L
    private var ownerSegmentId: String = ""
    private var completed: Boolean = false

    @Synchronized
    fun activeSegmentId(): String = ownerSegmentId

    @Synchronized
    fun activeGeneration(): Long = ownerGen

    @Synchronized
    fun isCompleteForGeneration(playGen: Long, currentPlayGen: Long, segmentId: String): Boolean =
        segmentId.isNotBlank() &&
            playGen == currentPlayGen &&
            ownerGen == playGen &&
            ownerSegmentId == segmentId &&
            completed &&
            !buffer.hasOverflowed()

    @Synchronized
    fun resetForGeneration(
        playGen: Long,
        currentPlayGen: Long,
        segmentId: String,
        initialPcm: ByteArray? = null,
    ): Boolean {
        if (playGen != currentPlayGen) return false
        ownerGen = playGen
        ownerSegmentId = segmentId
        if (initialPcm != null) {
            buffer.resetWith(initialPcm)
        } else {
            buffer.reset()
        }
        completed = initialPcm != null &&
            !buffer.hasOverflowed() &&
            buffer.bufferedBytes() >= StereoCrossfadeMixer.FRAME_BYTES
        return true
    }

    @Synchronized
    fun adoptFromForGeneration(
        playGen: Long,
        currentPlayGen: Long,
        segmentId: String,
        source: SeekablePcmBuffer,
        alreadyComplete: Boolean = false,
    ): Boolean {
        if (playGen != currentPlayGen) return false
        ownerGen = playGen
        ownerSegmentId = segmentId
        source.transferTo(buffer)
        completed = alreadyComplete &&
            !buffer.hasOverflowed() &&
            buffer.bufferedBytes() >= StereoCrossfadeMixer.FRAME_BYTES
        return true
    }

    @Synchronized
    fun markCompleteForGeneration(
        playGen: Long,
        currentPlayGen: Long,
        segmentId: String,
    ): Boolean {
        if (segmentId.isBlank() ||
            playGen != currentPlayGen ||
            ownerGen != playGen ||
            ownerSegmentId != segmentId ||
            buffer.hasOverflowed() ||
            buffer.bufferedBytes() < StereoCrossfadeMixer.FRAME_BYTES
        ) {
            return false
        }
        completed = true
        return true
    }

    @Synchronized
    fun appendForGeneration(
        playGen: Long,
        currentPlayGen: Long,
        segmentId: String,
        data: ByteArray,
        offset: Int = 0,
        length: Int = data.size - offset,
    ): Boolean {
        if (playGen != currentPlayGen || ownerGen != playGen || ownerSegmentId != segmentId) {
            return false
        }
        completed = false
        buffer.append(data, offset, length)
        return true
    }

    @Synchronized
    fun clearForGeneration(playGen: Long, currentPlayGen: Long): Boolean {
        if (playGen != currentPlayGen || ownerGen != playGen) return false
        ownerSegmentId = ""
        completed = false
        buffer.reset()
        return true
    }

    @Synchronized
    fun bufferedBytes(): Int = buffer.bufferedBytes()

    @Synchronized
    fun bufferedMs(): Long = buffer.bufferedMs()

    @Synchronized
    fun seekToMs(positionMs: Long): Int = buffer.seekToMs(positionMs)

    @Synchronized
    fun readAt(
        byteOffset: Int,
        dst: ByteArray,
        dstOffset: Int = 0,
        maxLen: Int = dst.size - dstOffset,
    ): Int = buffer.readAt(byteOffset, dst, dstOffset, maxLen)

    @Synchronized
    fun snapshotBytes(): ByteArray = buffer.snapshotBytes()

    @Synchronized
    fun snapshotBytesForSegment(segmentId: String): ByteArray =
        if (ownerSegmentId == segmentId && !buffer.hasOverflowed()) {
            buffer.snapshotBytes()
        } else {
            ByteArray(0)
        }

    /**
     * Returns the full buffered PCM for [segmentId] strictly when generation, segment ID,
     * and clean-EOF completion all match; returns empty array otherwise (never partial audio).
     */
    @Synchronized
    fun snapshotCompleteBytesForSegment(
        playGen: Long,
        currentPlayGen: Long,
        segmentId: String,
    ): ByteArray {
        if (!isCompleteForGeneration(playGen, currentPlayGen, segmentId)) {
            return ByteArray(0)
        }
        return buffer.snapshotBytes()
    }

    @Synchronized
    fun waveformPeaks(buckets: Int = SeekablePcmBuffer.DEFAULT_WAVEFORM_BUCKETS): List<Double> =
        buffer.waveformPeaks(buckets)
}
