package io.bellbird.tts.music

import java.util.ArrayDeque
import java.util.concurrent.TimeUnit
import java.util.concurrent.locks.ReentrantLock
import kotlin.concurrent.withLock

/**
 * Thread-safe streaming PCM16 stereo queue enabling immediate playback on chunk #1.
 * P1-3: [pollOrStatus] checks available bytes and EOF/error/cancelled atomically under
 * the same lock so a final tail chunk appended before `markEof()` can never be skipped.
 */
internal enum class TrackTransitionStyle {
    ALBUM_BREATHING_GAP,
    ROLLING_SHORT_SPLICE,
    MANUAL_SKIP_CROSSFADE,
    HARMONIC_SOFT_BLEND,
}

internal fun resolveTrackTransitionStyle(
    manualSkip: Boolean,
    fromRollingSessionId: String,
    toHasRollingReference: Boolean,
    toRollingSessionId: String,
    preferredStyle: TrackTransitionStyle? = null,
): TrackTransitionStyle = when {
    manualSkip -> TrackTransitionStyle.MANUAL_SKIP_CROSSFADE
    toHasRollingReference &&
        fromRollingSessionId.isNotEmpty() &&
        fromRollingSessionId == toRollingSessionId -> TrackTransitionStyle.ROLLING_SHORT_SPLICE
    preferredStyle == TrackTransitionStyle.HARMONIC_SOFT_BLEND -> TrackTransitionStyle.HARMONIC_SOFT_BLEND
    else -> TrackTransitionStyle.ALBUM_BREATHING_GAP
}

private enum class ChunkWriteStatus {
    COMPLETED,
    SEEK_INTERRUPTED,
    SKIP_INTERRUPTED,
    ABORTED,
    FAILED,
}

/**
 * Pure-JVM stateful cosine head fade-in writer.
 * Maintains a monotonic global [frameCursor] across consecutive 20 ms chunks so gain
 * rises smoothly from `0.0 -> 1.0` without resetting per chunk, while forwarding the
 * untouched raw PCM slice via [onRawWrittenForFaded] so caches/favorites stay unpolluted.
 */
internal class StatefulHeadFadeIn(
    val totalFadeFrames: Int = StereoCrossfadeMixer.ALBUM_HEAD_FADE_FRAMES,
    initialCursor: Int = 0,
) {
    var frameCursor: Int = initialCursor.coerceIn(0, totalFadeFrames.coerceAtLeast(0))
        private set

    val isActive: Boolean
        get() = frameCursor < totalFadeFrames

    fun write(
        data: ByteArray,
        off: Int,
        len: Int,
        writeFaded: (data: ByteArray, offset: Int, len: Int) -> Int,
        writeRaw: (data: ByteArray, offset: Int, len: Int) -> Int,
        onRawWrittenForFaded: (data: ByteArray, offset: Int, len: Int) -> Unit = { _, _, _ -> },
    ): Int {
        if (!isActive || len < StereoCrossfadeMixer.FRAME_BYTES) {
            return writeRaw(data, off, len)
        }
        val remFrames = totalFadeFrames - frameCursor
        val fadeBytes = minOf(
            (len / StereoCrossfadeMixer.FRAME_BYTES) * StereoCrossfadeMixer.FRAME_BYTES,
            remFrames * StereoCrossfadeMixer.FRAME_BYTES,
        )
        if (fadeBytes <= 0) return writeRaw(data, off, len)
        val rawSlice = data.copyOfRange(off, off + fadeBytes)
        val faded = StereoCrossfadeMixer.applyCosineFadeInSlice(
            pcm = rawSlice,
            startFrame = frameCursor,
            totalFadeFrames = totalFadeFrames,
        )
        val w1 = writeFaded(faded, 0, faded.size)
        if (w1 < 0) return -1
        if (w1 > 0) {
            val alignedW1 = (w1 / StereoCrossfadeMixer.FRAME_BYTES) * StereoCrossfadeMixer.FRAME_BYTES
            if (alignedW1 > 0) {
                onRawWrittenForFaded(data, off, alignedW1)
                frameCursor += alignedW1 / StereoCrossfadeMixer.FRAME_BYTES
            }
        }
        if (w1 < fadeBytes || fadeBytes >= len) return w1
        val w2 = writeRaw(data, off + fadeBytes, len - fadeBytes)
        return if (w2 < 0) -1 else w1 + w2
    }
}

internal fun writeTransitionChunksInterruptible(
    data: ByteArray,
    stepBytes: Int,
    isCurrent: () -> Boolean,
    awaitIfPaused: () -> Unit = {},
    isInterrupted: () -> Boolean = { false },
    writeChunk: (data: ByteArray, offset: Int, len: Int) -> Int,
): Boolean {
    var off = 0
    while (off < data.size && isCurrent() && !isInterrupted()) {
        awaitIfPaused()
        if (!isCurrent() || isInterrupted()) break
        val n = minOf(stepBytes, data.size - off)
        val written = writeChunk(data, off, n)
        if (written < 0) return false
        if (written == 0) break
        off += written
    }
    return true
}

private fun writeTransitionDataStatus(
    data: ByteArray,
    start: Int,
    length: Int,
    stepBytes: Int,
    isCurrent: () -> Boolean,
    awaitIfPaused: () -> Unit,
    isSeekInterrupted: () -> Boolean,
    isSkipInterrupted: () -> Boolean,
    writeChunk: (data: ByteArray, offset: Int, len: Int) -> Int,
    onChunkWritten: (offset: Int, written: Int) -> Unit = { _, _ -> },
): ChunkWriteStatus {
    var off = start
    val end = (start + length).coerceAtMost(data.size)
    while (off < end) {
        if (!isCurrent()) return ChunkWriteStatus.ABORTED
        awaitIfPaused()
        if (!isCurrent()) return ChunkWriteStatus.ABORTED
        if (isSeekInterrupted()) return ChunkWriteStatus.SEEK_INTERRUPTED
        if (isSkipInterrupted()) return ChunkWriteStatus.SKIP_INTERRUPTED
        val n = minOf(stepBytes, end - off)
        val written = writeChunk(data, off, n)
        if (written < 0) return ChunkWriteStatus.FAILED
        if (written == 0) return ChunkWriteStatus.ABORTED
        onChunkWritten(off, written)
        off += written
    }
    if (isSeekInterrupted()) return ChunkWriteStatus.SEEK_INTERRUPTED
    return ChunkWriteStatus.COMPLETED
}

private data class TransitionResult(
    val nextOffset: Int,
    val writeFailed: Boolean,
    val aborted: Boolean,
    val style: TrackTransitionStyle,
    val seekInterrupted: Boolean = false,
    val skipInterrupted: Boolean = false,
    val overlapBytes: Int = 0,
    val applyHeadFadeIn: Boolean = false,
)

/**
 * Shared pure-JVM track transition executor used by both streaming and buffered loops.
 * Never mutates [tailA] or [candidatePcm] so cached/saved raw audio remains unpolluted,
 * forwards untouched raw slices to [onRawRollingChunk], and advances [onTailProgress]
 * only for A's audio bytes (never silence gaps or B's head fade).
 */
private fun executeTrackTransition(
    style: TrackTransitionStyle,
    tailA: ByteArray,
    tailLen: Int,
    fromTailFrontOnManual: Boolean,
    candidatePcm: ByteArray,
    deferHeadFadeToNext: Boolean = false,
    stepBytes: Int,
    tailFadeFrames: Int,
    gapFrames: Int,
    headFadeFrames: Int,
    rollingSpliceFrames: Int,
    manualSkipFadeFrames: Int,
    harmonicSoftBlendFrames: Int = StereoCrossfadeMixer.HARMONIC_SOFT_BLEND_FRAMES,
    isCurrent: () -> Boolean,
    awaitIfPaused: () -> Unit,
    isSeekInterrupted: () -> Boolean,
    isSkipInterrupted: () -> Boolean,
    writeRawChunk: (data: ByteArray, offset: Int, len: Int) -> Int,
    writeTransitionChunk: (data: ByteArray, offset: Int, len: Int) -> Int,
    onRawRollingChunk: (data: ByteArray, offset: Int, len: Int) -> Unit = { _, _, _ -> },
    onTailProgress: (bytesWritten: Int) -> Unit = {},
    onStartCrossfade: () -> Unit,
): TransitionResult {
    onStartCrossfade()
    val safeTailLen = (tailLen.coerceIn(0, tailA.size) / StereoCrossfadeMixer.FRAME_BYTES) *
        StereoCrossfadeMixer.FRAME_BYTES
    val safeCandLen = (candidatePcm.size / StereoCrossfadeMixer.FRAME_BYTES) *
        StereoCrossfadeMixer.FRAME_BYTES

    when (style) {
        TrackTransitionStyle.ALBUM_BREATHING_GAP -> {
            if (safeTailLen > 0) {
                val tailSlice = tailA.copyOfRange(0, safeTailLen)
                val fadedTail = StereoCrossfadeMixer.applyCosineFadeOut(tailSlice, tailFadeFrames)
                when (writeTransitionDataStatus(
                    fadedTail,
                    0,
                    fadedTail.size,
                    stepBytes,
                    isCurrent,
                    awaitIfPaused,
                    isSeekInterrupted,
                    isSkipInterrupted,
                    writeTransitionChunk,
                    onChunkWritten = { off, written ->
                        onRawRollingChunk(tailA, off, written)
                        onTailProgress(written)
                    },
                )) {
                    ChunkWriteStatus.FAILED -> return TransitionResult(0, true, false, style)
                    ChunkWriteStatus.ABORTED -> return TransitionResult(0, false, true, style)
                    ChunkWriteStatus.SEEK_INTERRUPTED ->
                        return TransitionResult(0, false, false, style, seekInterrupted = true)
                    ChunkWriteStatus.SKIP_INTERRUPTED ->
                        return TransitionResult(0, false, false, style, skipInterrupted = true)
                    ChunkWriteStatus.COMPLETED -> Unit
                }
            }
            if (gapFrames > 0) {
                val silence = StereoCrossfadeMixer.silenceBytes(gapFrames)
                when (writeTransitionDataStatus(
                    silence,
                    0,
                    silence.size,
                    stepBytes,
                    isCurrent,
                    awaitIfPaused,
                    isSeekInterrupted,
                    isSkipInterrupted,
                    writeTransitionChunk,
                )) {
                    ChunkWriteStatus.FAILED -> return TransitionResult(0, true, false, style)
                    ChunkWriteStatus.ABORTED -> return TransitionResult(0, false, true, style)
                    ChunkWriteStatus.SEEK_INTERRUPTED ->
                        return TransitionResult(0, false, false, style, seekInterrupted = true)
                    ChunkWriteStatus.SKIP_INTERRUPTED ->
                        return TransitionResult(0, false, false, style, skipInterrupted = true)
                    ChunkWriteStatus.COMPLETED -> Unit
                }
            }
            if (isSeekInterrupted()) {
                return TransitionResult(0, false, false, style, seekInterrupted = true)
            }
            if (deferHeadFadeToNext) {
                return TransitionResult(
                    nextOffset = 0,
                    writeFailed = false,
                    aborted = false,
                    style = style,
                    applyHeadFadeIn = true,
                )
            }
            val headBytes = minOf(headFadeFrames.coerceAtLeast(0) * StereoCrossfadeMixer.FRAME_BYTES, safeCandLen)
            if (headBytes > 0) {
                val headSlice = candidatePcm.copyOfRange(0, headBytes)
                val fadedHead = StereoCrossfadeMixer.applyCosineFadeIn(headSlice, headFadeFrames)
                when (writeTransitionDataStatus(
                    fadedHead,
                    0,
                    fadedHead.size,
                    stepBytes,
                    isCurrent,
                    awaitIfPaused,
                    isSeekInterrupted,
                    isSkipInterrupted,
                    writeTransitionChunk,
                    onChunkWritten = { off, written ->
                        onRawRollingChunk(candidatePcm, off, written)
                    },
                )) {
                    ChunkWriteStatus.FAILED -> return TransitionResult(0, true, false, style)
                    ChunkWriteStatus.ABORTED -> return TransitionResult(0, false, true, style)
                    ChunkWriteStatus.SEEK_INTERRUPTED ->
                        return TransitionResult(0, false, false, style, seekInterrupted = true)
                    ChunkWriteStatus.SKIP_INTERRUPTED ->
                        return TransitionResult(0, false, false, style, skipInterrupted = true)
                    ChunkWriteStatus.COMPLETED ->
                        return TransitionResult(fadedHead.size, false, false, style)
                }
            }
            return TransitionResult(0, false, false, style)
        }
        TrackTransitionStyle.ROLLING_SHORT_SPLICE -> {
            val maxSpliceBytes = rollingSpliceFrames.coerceAtLeast(0) * StereoCrossfadeMixer.FRAME_BYTES
            val blendLen = minOf(safeTailLen, safeCandLen, maxSpliceBytes)
            val prefixLen = safeTailLen - blendLen
            if (prefixLen > 0) {
                when (writeTransitionDataStatus(
                    tailA,
                    0,
                    prefixLen,
                    stepBytes,
                    isCurrent,
                    awaitIfPaused,
                    isSeekInterrupted,
                    { false },
                    writeRawChunk,
                    onChunkWritten = { _, written ->
                        onTailProgress(written)
                    },
                )) {
                    ChunkWriteStatus.FAILED -> return TransitionResult(0, true, false, style)
                    ChunkWriteStatus.ABORTED -> return TransitionResult(0, false, true, style)
                    ChunkWriteStatus.SEEK_INTERRUPTED ->
                        return TransitionResult(0, false, false, style, seekInterrupted = true)
                    ChunkWriteStatus.SKIP_INTERRUPTED,
                    ChunkWriteStatus.COMPLETED,
                    -> Unit
                }
            }
            if (blendLen > 0) {
                val srcTail = tailA.copyOfRange(prefixLen, safeTailLen)
                val headB = candidatePcm.copyOfRange(0, blendLen)
                val blended = StereoCrossfadeMixer.crossfadeBytes(srcTail, headB, maxFrames = rollingSpliceFrames)
                if (blended.isNotEmpty()) {
                    when (writeTransitionDataStatus(
                        blended,
                        0,
                        blended.size,
                        stepBytes,
                        isCurrent,
                        awaitIfPaused,
                        isSeekInterrupted,
                        { false },
                        writeTransitionChunk,
                        onChunkWritten = { off, written ->
                            onRawRollingChunk(srcTail, off, written)
                            onTailProgress(written)
                        },
                    )) {
                        ChunkWriteStatus.FAILED -> return TransitionResult(0, true, false, style)
                        ChunkWriteStatus.ABORTED -> return TransitionResult(0, false, true, style)
                        ChunkWriteStatus.SEEK_INTERRUPTED ->
                            return TransitionResult(0, false, false, style, seekInterrupted = true)
                        ChunkWriteStatus.SKIP_INTERRUPTED ->
                            return TransitionResult(0, false, false, style, skipInterrupted = true)
                        ChunkWriteStatus.COMPLETED -> {
                            onRawRollingChunk(headB, 0, blended.size)
                            return TransitionResult(blended.size, false, false, style, overlapBytes = blended.size)
                        }
                    }
                }
            }
            return TransitionResult(0, false, false, style)
        }
        TrackTransitionStyle.MANUAL_SKIP_CROSSFADE -> {
            val maxSkipBytes = manualSkipFadeFrames.coerceAtLeast(0) * StereoCrossfadeMixer.FRAME_BYTES
            val blendLen = minOf(safeTailLen, safeCandLen, maxSkipBytes)
            if (blendLen > 0) {
                val startA = if (fromTailFrontOnManual) 0 else safeTailLen - blendLen
                val srcTail = tailA.copyOfRange(startA, startA + blendLen)
                val headB = candidatePcm.copyOfRange(0, blendLen)
                val blended = StereoCrossfadeMixer.crossfadeBytes(srcTail, headB, maxFrames = manualSkipFadeFrames)
                if (blended.isNotEmpty()) {
                    when (writeTransitionDataStatus(
                        blended,
                        0,
                        blended.size,
                        stepBytes,
                        isCurrent,
                        awaitIfPaused,
                        isSeekInterrupted,
                        { false },
                        writeTransitionChunk,
                        onChunkWritten = { off, written ->
                            onRawRollingChunk(srcTail, off, written)
                            onTailProgress(written)
                        },
                    )) {
                        ChunkWriteStatus.FAILED -> return TransitionResult(0, true, false, style)
                        ChunkWriteStatus.ABORTED -> return TransitionResult(0, false, true, style)
                        ChunkWriteStatus.SEEK_INTERRUPTED ->
                            return TransitionResult(0, false, false, style, seekInterrupted = true)
                        ChunkWriteStatus.SKIP_INTERRUPTED,
                        ChunkWriteStatus.COMPLETED,
                        -> {
                            onRawRollingChunk(headB, 0, blended.size)
                            return TransitionResult(blended.size, false, false, style, overlapBytes = blended.size)
                        }
                    }
                }
            }
            return TransitionResult(0, false, false, style)
        }
        TrackTransitionStyle.HARMONIC_SOFT_BLEND -> {
            val maxBlendBytes = harmonicSoftBlendFrames.coerceAtLeast(0) * StereoCrossfadeMixer.FRAME_BYTES
            val blendLen = minOf(safeTailLen, safeCandLen, maxBlendBytes)
            val prefixLen = safeTailLen - blendLen
            if (prefixLen > 0) {
                when (writeTransitionDataStatus(
                    tailA,
                    0,
                    prefixLen,
                    stepBytes,
                    isCurrent,
                    awaitIfPaused,
                    isSeekInterrupted,
                    isSkipInterrupted,
                    writeRawChunk,
                    onChunkWritten = { _, written -> onTailProgress(written) },
                )) {
                    ChunkWriteStatus.FAILED -> return TransitionResult(0, true, false, style)
                    ChunkWriteStatus.ABORTED -> return TransitionResult(0, false, true, style)
                    ChunkWriteStatus.SEEK_INTERRUPTED ->
                        return TransitionResult(0, false, false, style, seekInterrupted = true)
                    ChunkWriteStatus.SKIP_INTERRUPTED ->
                        return TransitionResult(0, false, false, style, skipInterrupted = true)
                    ChunkWriteStatus.COMPLETED -> Unit
                }
            }
            if (blendLen > 0) {
                val srcTail = tailA.copyOfRange(prefixLen, safeTailLen)
                val headB = candidatePcm.copyOfRange(0, blendLen)
                val blended = StereoCrossfadeMixer.crossfadeBytes(srcTail, headB, maxFrames = harmonicSoftBlendFrames)
                if (blended.isNotEmpty()) {
                    when (writeTransitionDataStatus(
                        blended,
                        0,
                        blended.size,
                        stepBytes,
                        isCurrent,
                        awaitIfPaused,
                        isSeekInterrupted,
                        isSkipInterrupted,
                        writeTransitionChunk,
                        onChunkWritten = { off, written ->
                            onRawRollingChunk(srcTail, off, written)
                            onTailProgress(written)
                        },
                    )) {
                        ChunkWriteStatus.FAILED -> return TransitionResult(0, true, false, style)
                        ChunkWriteStatus.ABORTED -> return TransitionResult(0, false, true, style)
                        ChunkWriteStatus.SEEK_INTERRUPTED ->
                            return TransitionResult(0, false, false, style, seekInterrupted = true)
                        ChunkWriteStatus.SKIP_INTERRUPTED ->
                            return TransitionResult(0, false, false, style, skipInterrupted = true)
                        ChunkWriteStatus.COMPLETED -> {
                            onRawRollingChunk(headB, 0, blended.size)
                            return TransitionResult(blended.size, false, false, style, overlapBytes = blended.size)
                        }
                    }
                }
            }
            return TransitionResult(0, false, false, style)
        }
    }
}

private data class StreamingHeadReadResult(
    val bytes: ByteArray,
    val seekInterrupted: Boolean,
    val aborted: Boolean,
)

/**
 * Reads up to [targetBytes] frame-aligned head bytes from a streaming candidate [stream]
 * for rolling splice / manual skip crossfade. Preserves already-read bytes back at the
 * front of [stream] if interrupted by seek before the transition commits.
 */
private fun readStreamingHeadBytes(
    stream: StreamingMusicSegment,
    targetBytes: Int,
    isCurrent: () -> Boolean,
    isSeekInterrupted: () -> Boolean,
): StreamingHeadReadResult {
    val alignedTarget = (targetBytes.coerceAtLeast(0) / StereoCrossfadeMixer.FRAME_BYTES) *
        StereoCrossfadeMixer.FRAME_BYTES
    if (alignedTarget <= 0) return StreamingHeadReadResult(ByteArray(0), false, false)
    val buf = ByteArray(alignedTarget)
    var got = 0
    while (got < alignedTarget) {
        if (!isCurrent()) {
            if (got > 0) stream.pushBackFront(buf, 0, got)
            return StreamingHeadReadResult(ByteArray(0), false, true)
        }
        if (isSeekInterrupted()) {
            if (got > 0) stream.pushBackFront(buf, 0, got)
            return StreamingHeadReadResult(ByteArray(0), true, false)
        }
        val n = stream.readFrame(buf, got, alignedTarget - got) { !isCurrent() || isSeekInterrupted() }
        when {
            n > 0 -> got += n
            n == StreamingMusicSegment.READ_EOF || n == StreamingMusicSegment.READ_ERROR -> break
            else -> {
                if (got > 0) stream.pushBackFront(buf, 0, got)
                return if (isCurrent() && isSeekInterrupted()) {
                    StreamingHeadReadResult(ByteArray(0), true, false)
                } else {
                    StreamingHeadReadResult(ByteArray(0), false, true)
                }
            }
        }
    }
    return StreamingHeadReadResult(if (got == buf.size) buf else buf.copyOf(got), false, false)
}

internal class StreamingMusicSegment(
    val segmentId: String,
    val presetId: String,
    val seed: Long,
    estimatedDurationMs: Long = 0L,
    val hasRollingReference: Boolean = false,
    val rollingSessionId: String = "",
) {
    @Volatile
    var estimatedDurationMs: Long = estimatedDurationMs
        private set

    fun updateEstimatedDurationMs(durationMs: Long) {
        if (durationMs <= 0L) return
        lock.withLock {
            estimatedDurationMs = durationMs
        }
    }
    sealed class PollResult {
        data class Data(val bytes: Int) : PollResult()
        object EmptyActive : PollResult()
        object Eof : PollResult()
        data class Error(val code: String?) : PollResult()
        object Cancelled : PollResult()
    }

    companion object {
        const val READ_EOF = 0
        const val READ_ERROR = -1
        const val READ_ABORTED = -2
    }

    private val lock = ReentrantLock()
    private val notEmpty = lock.newCondition()
    private val chunks = ArrayDeque<ByteArray>()
    private var headOffset = 0
    private var available = 0
    private var totalAppended = 0L
    private var eof = false
    private var error = false
    private var errorCode: String? = null
    private var cancelled = false
    private var signalVersion = 0L

    val hasFirstChunk: Boolean
        get() = lock.withLock { totalAppended >= StereoCrossfadeMixer.FRAME_BYTES }

    val exactDurationMs: Long
        get() = lock.withLock {
            val appendedMs = bytesToDurationMs(totalAppended)
            if (eof) appendedMs else maxOf(estimatedDurationMs, appendedMs)
        }

    val appendedDurationMs: Long
        get() = lock.withLock { bytesToDurationMs(totalAppended) }

    /**
     * Drains all accumulated frame-aligned PCM bytes into a single contiguous array.
     * Used solely on the unpromoted prebuffer EOF fast-path under `stateLock` before
     * committing a `BufferedMusicSegment` for 2 s equal-power crossfade.
     */
    fun drainAllBytes(): ByteArray = lock.withLock {
        if (available < StereoCrossfadeMixer.FRAME_BYTES) return@withLock ByteArray(0)
        val aligned = (available / StereoCrossfadeMixer.FRAME_BYTES) * StereoCrossfadeMixer.FRAME_BYTES
        val out = ByteArray(aligned)
        drainLocked(out, 0, aligned)
        out
    }

    /**
     * Pushes previously drained frame-aligned PCM bytes back to the front of the queue
     * (without double-counting `totalAppended`) so seek interruption before a streaming
     * handoff commits loses zero audio frames.
     */
    fun pushBackFront(data: ByteArray, offset: Int = 0, length: Int = data.size - offset) {
        val safeOff = offset.coerceIn(0, data.size)
        val avail = (data.size - safeOff).coerceAtMost(length.coerceAtLeast(0))
        val aligned = (avail / StereoCrossfadeMixer.FRAME_BYTES) * StereoCrossfadeMixer.FRAME_BYTES
        if (aligned <= 0) return
        val copy = data.copyOfRange(safeOff, safeOff + aligned)
        lock.withLock {
            if (cancelled) return@withLock
            if (headOffset > 0) {
                val head = chunks.removeFirst()
                chunks.addFirst(head.copyOfRange(headOffset, head.size))
                headOffset = 0
            }
            chunks.addFirst(copy)
            available += aligned
            signalVersion++
            notEmpty.signalAll()
        }
    }

    /** Append frame-aligned PCM bytes. Returns `true` if this was the very first non-empty chunk. */
    fun append(data: ByteArray, offset: Int = 0, length: Int = data.size - offset): Boolean {
        val safeOff = offset.coerceIn(0, data.size)
        val avail = (data.size - safeOff).coerceAtMost(length.coerceAtLeast(0))
        val aligned = (avail / StereoCrossfadeMixer.FRAME_BYTES) * StereoCrossfadeMixer.FRAME_BYTES
        if (aligned <= 0) return false
        val copy = data.copyOfRange(safeOff, safeOff + aligned)
        return lock.withLock {
            if (cancelled || eof || error) return@withLock false
            val wasEmpty = totalAppended == 0L
            chunks.addLast(copy)
            available += aligned
            totalAppended += aligned.toLong()
            signalVersion++
            notEmpty.signalAll()
            wasEmpty
        }
    }

    fun markEof() = lock.withLock {
        if (!eof && !cancelled && !error) {
            eof = true
            signalVersion++
            notEmpty.signalAll()
        }
    }

    fun markError(code: String? = null) = lock.withLock {
        if (!error && !cancelled) {
            error = true
            errorCode = code
            signalVersion++
            notEmpty.signalAll()
        }
    }

    fun cancel() = lock.withLock {
        cancelled = true
        chunks.clear()
        headOffset = 0
        available = 0
        signalVersion++
        notEmpty.signalAll()
    }

    /** Wakes any playback thread waiting for new PCM (e.g. when a seek request or replay append arrives). */
    fun wake() = lock.withLock {
        signalVersion++
        notEmpty.signalAll()
    }

    /** Monotonic version incremented on every append, EOF, error, cancel, or explicit [wake]. */
    fun signalVersion(): Long = lock.withLock { signalVersion }

    /**
     * Blocks on the condition variable until [signalVersion] advances past [observedVersion],
     * a terminal state (`cancelled`/`eof`/`error`) is reached, [shouldWake] becomes true,
     * or [timeoutMs] elapses. Unlike [awaitSignal], ignores pre-existing queued bytes in
     * [chunks] so replay loops reading from an external seek buffer never spin when caught up.
     */
    fun awaitVersionChange(
        observedVersion: Long,
        timeoutMs: Long,
        shouldWake: () -> Boolean = { false },
    ): Boolean {
        if (timeoutMs <= 0L) return shouldWake()
        return lock.withLock {
            if (cancelled || eof || error || shouldWake() || signalVersion != observedVersion) {
                return@withLock true
            }
            try {
                notEmpty.await(timeoutMs, TimeUnit.MILLISECONDS)
            } catch (_: InterruptedException) {
                Thread.currentThread().interrupt()
            }
            cancelled || eof || error || shouldWake() || signalVersion != observedVersion
        }
    }

    /** Waits up to [timeoutMs] for new PCM, EOF, error, cancel, or [shouldWake]. */
    fun awaitSignal(timeoutMs: Long, shouldWake: () -> Boolean = { false }): Boolean {
        if (timeoutMs <= 0L) return shouldWake()
        return lock.withLock {
            if (cancelled || eof || error || shouldWake() || available >= StereoCrossfadeMixer.FRAME_BYTES) {
                return@withLock true
            }
            try {
                notEmpty.await(timeoutMs, TimeUnit.MILLISECONDS)
            } catch (_: InterruptedException) {
                Thread.currentThread().interrupt()
            }
            cancelled || eof || error || shouldWake() || available >= StereoCrossfadeMixer.FRAME_BYTES
        }
    }

    fun isEof(): Boolean = lock.withLock { eof }
    fun isError(): Boolean = lock.withLock { error }
    fun errorCode(): String? = lock.withLock { errorCode }
    fun isCancelled(): Boolean = lock.withLock { cancelled }
    fun availableBytes(): Int = lock.withLock { available }
    fun totalAppendedBytes(): Long = lock.withLock { totalAppended }

    private fun drainLocked(dst: ByteArray, safeOff: Int, maxLen: Int): Int {
        val toRead = (minOf(maxLen, available) / StereoCrossfadeMixer.FRAME_BYTES) *
            StereoCrossfadeMixer.FRAME_BYTES
        var copied = 0
        while (copied < toRead) {
            val head = chunks.first()
            val headAvail = head.size - headOffset
            val take = minOf(headAvail, toRead - copied)
            head.copyInto(dst, destinationOffset = safeOff + copied, startIndex = headOffset, endIndex = headOffset + take)
            headOffset += take
            available -= take
            copied += take
            if (headOffset >= head.size) {
                chunks.removeFirst()
                headOffset = 0
            }
        }
        return copied
    }

    /** Atomically drain ready bytes or return EOF/error/cancelled under one lock acquisition. */
    fun pollOrStatus(dst: ByteArray, offset: Int = 0, len: Int = dst.size - offset): PollResult {
        val safeOff = offset.coerceIn(0, dst.size)
        val maxLen = ((dst.size - safeOff).coerceAtMost(len.coerceAtLeast(0)) / StereoCrossfadeMixer.FRAME_BYTES) *
            StereoCrossfadeMixer.FRAME_BYTES
        lock.withLock {
            if (cancelled) return PollResult.Cancelled
            if (maxLen > 0 && available >= StereoCrossfadeMixer.FRAME_BYTES) {
                return PollResult.Data(drainLocked(dst, safeOff, maxLen))
            }
            if (error) return PollResult.Error(errorCode)
            if (eof) return PollResult.Eof
            return PollResult.EmptyActive
        }
    }

    /** Blocking frame-aligned read. Returns `> 0` bytes read, [READ_EOF], [READ_ERROR], or [READ_ABORTED]. */
    fun readFrame(
        dst: ByteArray,
        offset: Int = 0,
        len: Int = dst.size - offset,
        shouldAbort: () -> Boolean = { false },
    ): Int {
        val safeOff = offset.coerceIn(0, dst.size)
        val maxLen = ((dst.size - safeOff).coerceAtMost(len.coerceAtLeast(0)) / StereoCrossfadeMixer.FRAME_BYTES) *
            StereoCrossfadeMixer.FRAME_BYTES
        if (maxLen <= 0) return 0
        lock.withLock {
            while (true) {
                if (cancelled || shouldAbort()) return READ_ABORTED
                if (available >= StereoCrossfadeMixer.FRAME_BYTES) {
                    return drainLocked(dst, safeOff, maxLen)
                }
                if (error) return READ_ERROR
                if (eof) return READ_EOF
                try {
                    notEmpty.await(50L, TimeUnit.MILLISECONDS)
                } catch (_: InterruptedException) {
                    return READ_ABORTED
                }
            }
        }
    }

    /** Non-blocking read of any immediately ready frame-aligned bytes. */
    fun pollAvailable(dst: ByteArray, offset: Int = 0, len: Int = dst.size - offset): Int {
        val safeOff = offset.coerceIn(0, dst.size)
        val maxLen = ((dst.size - safeOff).coerceAtMost(len.coerceAtLeast(0)) / StereoCrossfadeMixer.FRAME_BYTES) *
            StereoCrossfadeMixer.FRAME_BYTES
        if (maxLen <= 0) return 0
        lock.withLock {
            if (cancelled || available < StereoCrossfadeMixer.FRAME_BYTES) return 0
            return drainLocked(dst, safeOff, maxLen)
        }
    }
}

internal data class StreamingLoopOutcome(
    val nextSegment: BufferedMusicSegment?,
    val nextOffset: Int,
    val writeFailed: Boolean,
    val streamErrorCode: String?,
    val handoffStreaming: StreamProducerHandle? = null,
    val completedNaturally: Boolean = false,
    val handoffTransitionStyle: TrackTransitionStyle? = null,
    val handoffApplyHeadFadeIn: Boolean = false,
    val handoffOverlapBytes: Int = 0,
    val handoffOverlapMs: Long = 0L,
    val handoffFromPlayedMs: Long = 0L,
)

internal data class BufferedLoopOutcome(
    val nextBuffered: BufferedMusicSegment? = null,
    val nextOffset: Int = 0,
    val nextStreaming: StreamProducerHandle? = null,
    val writeFailed: Boolean = false,
    val completedNaturally: Boolean = false,
    val handoffTransitionStyle: TrackTransitionStyle? = null,
    val handoffApplyHeadFadeIn: Boolean = false,
    val handoffOverlapBytes: Int = 0,
    val handoffOverlapMs: Long = 0L,
    val handoffFromPlayedMs: Long = 0L,
)

/**
 * Pure-JVM Android `AudioTrack.flush()` contract guard.
 * Android explicitly documents `flush()` as a no-op unless paused or stopped, so
 * flushing while playing must transition `pause -> flush -> play` to discard stale PCM.
 */
internal fun flushAudioTrackSafely(
    isPlaying: () -> Boolean,
    pause: () -> Unit,
    flush: () -> Unit,
    play: () -> Unit,
) {
    val wasPlaying = isPlaying()
    if (wasPlaying) {
        pause()
    }
    flush()
    if (wasPlaying) {
        play()
    }
}

internal fun writeAllStreaming(
    data: ByteArray,
    start: Int,
    length: Int,
    stepBytes: Int,
    isCurrent: () -> Boolean,
    writeChunk: (data: ByteArray, offset: Int, len: Int) -> Int,
    isInterrupted: () -> Boolean = { false },
): Boolean {
    var off = start
    val end = (start + length).coerceAtMost(data.size)
    while (off < end && isCurrent() && !isInterrupted()) {
        val n = minOf(stepBytes, end - off)
        val written = writeChunk(data, off, n)
        if (written < 0) return false
        if (written == 0) break
        off += written
    }
    return true
}

/**
 * Pure JVM driver for streaming playback with a sliding crossfade lookahead tail.
 * P1-3: Uses atomic [StreamingMusicSegment.pollOrStatus] so tail chunks appended immediately
 * before `markEof()` are never lost.
 */
internal fun runStreamingSegmentLoop(
    seg: StreamingMusicSegment,
    stepBytes: Int,
    crossfadeBytes: Int = StereoCrossfadeMixer.ALBUM_TAIL_FADE_BYTES,
    tailFadeFrames: Int = StereoCrossfadeMixer.ALBUM_TAIL_FADE_FRAMES,
    gapFrames: Int = StereoCrossfadeMixer.ALBUM_GAP_FRAMES,
    headFadeFrames: Int = StereoCrossfadeMixer.ALBUM_HEAD_FADE_FRAMES,
    rollingSpliceFrames: Int = StereoCrossfadeMixer.ROLLING_SPLICE_FRAMES,
    manualSkipFadeFrames: Int = StereoCrossfadeMixer.MANUAL_SKIP_FADE_FRAMES,
    initialPlayedBytes: Long = 0L,
    isCurrent: () -> Boolean,
    awaitIfPaused: () -> Unit,
    consumeCrossfade: () -> Boolean,
    consumeCrossfadeTrigger: (() -> CrossfadeTrigger)? = null,
    takeBufferedNext: () -> BufferedMusicSegment?,
    takeStreamingHandoff: () -> StreamProducerHandle? = { null },
    takeStagedReplay: () -> BufferedMusicSegment? = { null },
    restoreBufferedNext: (BufferedMusicSegment) -> Unit = {},
    restoreStreamingHandoff: (StreamProducerHandle) -> Unit = {},
    writeChunk: (data: ByteArray, offset: Int, len: Int) -> Int,
    writeTransitionChunk: ((data: ByteArray, offset: Int, len: Int) -> Int)? = null,
    onRawRollingChunk: (data: ByteArray, offset: Int, len: Int) -> Unit = { _, _, _ -> },
    onProgress: (positionMs: Long, durationMs: Long) -> Unit,
    onStartCrossfade: () -> Unit = {},
    consumeSeekOffset: () -> Int? = { null },
    hasPendingSeek: () -> Boolean = { false },
    readSeekedAt: ((offset: Int, dst: ByteArray, maxLen: Int) -> Int)? = null,
    onSeekFlush: () -> Unit = {},
): StreamingLoopOutcome {
    val alignedStep = (stepBytes / StereoCrossfadeMixer.FRAME_BYTES).coerceAtLeast(1) *
        StereoCrossfadeMixer.FRAME_BYTES
    val alignedFade = (crossfadeBytes.coerceAtLeast(0) / StereoCrossfadeMixer.FRAME_BYTES) *
        StereoCrossfadeMixer.FRAME_BYTES
    val tail = ByteArray(alignedFade)
    var tailLen = 0
    val readBuf = ByteArray(alignedStep)
    var playedBytes = initialPlayedBytes.coerceAtLeast(0L)
    var eofReached = false
    var streamErr: String? = null
    var replayOffset = -1
    val txWriter = writeTransitionChunk ?: writeChunk
    val readTrigger: () -> CrossfadeTrigger = {
        consumeCrossfadeTrigger?.invoke()
            ?: if (consumeCrossfade()) CrossfadeTrigger.MANUAL else CrossfadeTrigger.NONE
    }

    fun flushTailFront(maxBytes: Int): Boolean {
        val take = minOf(maxBytes, tailLen)
        if (take <= 0) return true
        if (hasPendingSeek()) return true
        val written = writeChunk(tail, 0, take)
        if (written < 0) return false
        if (written == 0) return true
        playedBytes += written.toLong()
        val remain = tailLen - written
        if (remain > 0) {
            tail.copyInto(tail, destinationOffset = 0, startIndex = written, endIndex = tailLen)
        }
        tailLen = remain
        onProgress(bytesToDurationMs(playedBytes), seg.exactDurationMs)
        return true
    }

    fun appendToTail(src: ByteArray, len: Int): Boolean {
        if (alignedFade == 0) {
            if (!writeAllStreaming(src, 0, len, alignedStep, isCurrent, writeChunk, hasPendingSeek)) return false
            if (hasPendingSeek()) return true
            playedBytes += len.toLong()
            onProgress(bytesToDurationMs(playedBytes), seg.exactDurationMs)
            return true
        }
        val overflow = (tailLen + len) - alignedFade
        if (overflow > 0) {
            val fromTail = minOf(overflow, tailLen)
            if (fromTail > 0 && !flushTailFront(fromTail)) return false
            if (hasPendingSeek()) return true
            val stillOverflow = (tailLen + len) - alignedFade
            if (stillOverflow > 0) {
                if (!writeAllStreaming(src, 0, stillOverflow, alignedStep, isCurrent, writeChunk, hasPendingSeek)) return false
                if (hasPendingSeek()) return true
                playedBytes += stillOverflow.toLong()
                val keep = len - stillOverflow
                if (keep > 0) {
                    src.copyInto(tail, destinationOffset = tailLen, startIndex = stillOverflow, endIndex = len)
                    tailLen += keep
                }
                onProgress(bytesToDurationMs(playedBytes), seg.exactDurationMs)
                return true
            }
        }
        src.copyInto(tail, destinationOffset = tailLen, startIndex = 0, endIndex = len)
        tailLen += len
        return true
    }

    /** Returns `null` when seek interrupted the transition and caller must `continue`. */
    fun performTransition(candidate: BufferedMusicSegment, manualSkip: Boolean): StreamingLoopOutcome? {
        val style = resolveTrackTransitionStyle(
            manualSkip = manualSkip,
            fromRollingSessionId = seg.rollingSessionId,
            toHasRollingReference = candidate.hasRollingReference,
            toRollingSessionId = candidate.rollingSessionId,
            preferredStyle = candidate.preferredTransitionStyle,
        )
        val res = executeTrackTransition(
            style = style,
            tailA = tail,
            tailLen = tailLen,
            fromTailFrontOnManual = true,
            candidatePcm = candidate.pcm,
            deferHeadFadeToNext = false,
            stepBytes = alignedStep,
            tailFadeFrames = tailFadeFrames,
            gapFrames = gapFrames,
            headFadeFrames = headFadeFrames,
            rollingSpliceFrames = rollingSpliceFrames,
            manualSkipFadeFrames = manualSkipFadeFrames,
            isCurrent = isCurrent,
            awaitIfPaused = awaitIfPaused,
            isSeekInterrupted = hasPendingSeek,
            isSkipInterrupted = { readTrigger() == CrossfadeTrigger.MANUAL },
            writeRawChunk = writeChunk,
            writeTransitionChunk = txWriter,
            onRawRollingChunk = onRawRollingChunk,
            onTailProgress = { written ->
                playedBytes += written.toLong()
                onProgress(bytesToDurationMs(playedBytes), seg.exactDurationMs)
            },
            onStartCrossfade = onStartCrossfade,
        )
        if (res.writeFailed) return StreamingLoopOutcome(null, 0, true, null, handoffTransitionStyle = style)
        if (res.aborted) return StreamingLoopOutcome(null, 0, false, null, handoffTransitionStyle = style)
        if (res.seekInterrupted) {
            restoreBufferedNext(candidate)
            return null
        }
        val finalStyle = if (res.skipInterrupted) TrackTransitionStyle.MANUAL_SKIP_CROSSFADE else style
        val fromPlayedMs = bytesToDurationMs(playedBytes)
        return StreamingLoopOutcome(
            nextSegment = candidate,
            nextOffset = if (res.skipInterrupted) 0 else res.nextOffset,
            writeFailed = false,
            streamErrorCode = null,
            handoffTransitionStyle = finalStyle,
            handoffOverlapBytes = res.overlapBytes,
            handoffOverlapMs = bytesToDurationMs(res.overlapBytes.toLong()),
            handoffFromPlayedMs = fromPlayedMs,
        )
    }

    /** Returns `null` when seek interrupted the streaming transition and caller must `continue`. */
    fun performStreamingTransition(promoted: StreamProducerHandle, manualSkip: Boolean): StreamingLoopOutcome? {
        val style = resolveTrackTransitionStyle(
            manualSkip = manualSkip,
            fromRollingSessionId = seg.rollingSessionId,
            toHasRollingReference = promoted.segment.hasRollingReference,
            toRollingSessionId = promoted.segment.rollingSessionId,
        )
        val safeTailLen = (tailLen.coerceIn(0, tail.size) / StereoCrossfadeMixer.FRAME_BYTES) *
            StereoCrossfadeMixer.FRAME_BYTES
        val headBytes: ByteArray = when (style) {
            TrackTransitionStyle.ALBUM_BREATHING_GAP -> ByteArray(0)
            TrackTransitionStyle.HARMONIC_SOFT_BLEND -> ByteArray(0)
            TrackTransitionStyle.ROLLING_SHORT_SPLICE -> {
                val maxBlend = rollingSpliceFrames.coerceAtLeast(0) * StereoCrossfadeMixer.FRAME_BYTES
                val headRes = readStreamingHeadBytes(
                    promoted.segment,
                    minOf(safeTailLen, maxBlend),
                    isCurrent,
                    hasPendingSeek,
                )
                if (headRes.aborted) {
                    return StreamingLoopOutcome(null, 0, false, null, handoffTransitionStyle = style)
                }
                if (headRes.seekInterrupted) {
                    restoreStreamingHandoff(promoted)
                    return null
                }
                headRes.bytes
            }
            TrackTransitionStyle.MANUAL_SKIP_CROSSFADE -> {
                val maxBlend = manualSkipFadeFrames.coerceAtLeast(0) * StereoCrossfadeMixer.FRAME_BYTES
                val headRes = readStreamingHeadBytes(
                    promoted.segment,
                    minOf(safeTailLen, maxBlend),
                    isCurrent,
                    hasPendingSeek,
                )
                if (headRes.aborted) {
                    return StreamingLoopOutcome(null, 0, false, null, handoffTransitionStyle = style)
                }
                if (headRes.seekInterrupted) {
                    restoreStreamingHandoff(promoted)
                    return null
                }
                headRes.bytes
            }
        }
        val res = executeTrackTransition(
            style = style,
            tailA = tail,
            tailLen = tailLen,
            fromTailFrontOnManual = true,
            candidatePcm = headBytes,
            deferHeadFadeToNext = (style == TrackTransitionStyle.ALBUM_BREATHING_GAP),
            stepBytes = alignedStep,
            tailFadeFrames = tailFadeFrames,
            gapFrames = gapFrames,
            headFadeFrames = headFadeFrames,
            rollingSpliceFrames = rollingSpliceFrames,
            manualSkipFadeFrames = manualSkipFadeFrames,
            isCurrent = isCurrent,
            awaitIfPaused = awaitIfPaused,
            isSeekInterrupted = hasPendingSeek,
            isSkipInterrupted = { readTrigger() == CrossfadeTrigger.MANUAL },
            writeRawChunk = writeChunk,
            writeTransitionChunk = txWriter,
            onRawRollingChunk = onRawRollingChunk,
            onTailProgress = { written ->
                playedBytes += written.toLong()
                onProgress(bytesToDurationMs(playedBytes), seg.exactDurationMs)
            },
            onStartCrossfade = onStartCrossfade,
        )
        if (res.writeFailed) return StreamingLoopOutcome(null, 0, true, null, handoffTransitionStyle = style)
        if (res.aborted) return StreamingLoopOutcome(null, 0, false, null, handoffTransitionStyle = style)
        if (res.seekInterrupted) {
            if (headBytes.isNotEmpty()) {
                promoted.segment.pushBackFront(headBytes)
            }
            restoreStreamingHandoff(promoted)
            return null
        }
        val finalStyle = if (res.skipInterrupted) TrackTransitionStyle.MANUAL_SKIP_CROSSFADE else style
        val fromPlayedMs = bytesToDurationMs(playedBytes)
        return StreamingLoopOutcome(
            nextSegment = null,
            nextOffset = 0,
            writeFailed = false,
            streamErrorCode = null,
            handoffStreaming = promoted,
            handoffTransitionStyle = finalStyle,
            handoffApplyHeadFadeIn = !res.skipInterrupted && res.applyHeadFadeIn,
            handoffOverlapBytes = res.overlapBytes,
            handoffOverlapMs = bytesToDurationMs(res.overlapBytes.toLong()),
            handoffFromPlayedMs = fromPlayedMs,
        )
    }

    while (isCurrent()) {
        awaitIfPaused()
        if (!isCurrent()) break

        val seekTarget = consumeSeekOffset()
        if (seekTarget != null && readSeekedAt != null) {
            val aligned = (seekTarget.coerceAtLeast(0) / StereoCrossfadeMixer.FRAME_BYTES) *
                StereoCrossfadeMixer.FRAME_BYTES
            replayOffset = aligned
            tailLen = 0
            playedBytes = aligned.toLong()
            onSeekFlush()
            onProgress(bytesToDurationMs(playedBytes), seg.exactDurationMs)
            continue
        }

        val trigger = readTrigger()
        // Hard invariant: AUTOMATIC triggers NEVER cut a playing song mid-song.
        // Only explicit manual user skips may interrupt before EOF.
        if (trigger == CrossfadeTrigger.MANUAL) {
            val candidate = takeBufferedNext()
            if (candidate != null) {
                val out = performTransition(candidate, manualSkip = true)
                if (out != null) return out
                continue
            }
            val promoted = takeStreamingHandoff()
            if (promoted != null) {
                val out = performStreamingTransition(promoted, manualSkip = true)
                if (out != null) return out
                continue
            }
            val staged = takeStagedReplay()
            if (staged != null) {
                val out = performTransition(staged, manualSkip = true)
                if (out != null) return out
                continue
            }
        }

        if (replayOffset >= 0 && readSeekedAt != null) {
            // Capture version BEFORE reading so any concurrent append/EOF/seek/cancel
            // landing after a 0-byte read advances signalVersion and wakes immediately.
            val observedVer = seg.signalVersion()
            val n = readSeekedAt(replayOffset, readBuf, alignedStep)
            if (n > 0) {
                if (!appendToTail(readBuf, n)) {
                    return StreamingLoopOutcome(null, 0, true, null)
                }
                if (!hasPendingSeek()) {
                    replayOffset += n
                }
                continue
            }
            // Read returned empty (caught up to buffer tail). On EOF, perform one final
            // drain check so a tail chunk arriving simultaneously with markEof() is never dropped.
            if (seg.isEof() || eofReached) {
                val tailN = readSeekedAt(replayOffset, readBuf, alignedStep)
                if (tailN > 0) {
                    if (!appendToTail(readBuf, tailN)) {
                        return StreamingLoopOutcome(null, 0, true, null)
                    }
                    if (!hasPendingSeek()) {
                        replayOffset += tailN
                    }
                    continue
                }
                // Guaranteed drained up to buffer tail at EOF — keep retained tailLen so the
                // unified EOF transition path still applies tail fade-out / rolling splice!
                eofReached = true
                replayOffset = -1
            } else if (seg.isCancelled()) {
                break
            } else if (seg.isError()) {
                streamErr = seg.errorCode() ?: "MUSIC_READ_FAILED"
                break
            } else if (tailLen > 0) {
                if (!flushTailFront(alignedStep)) {
                    return StreamingLoopOutcome(null, 0, true, null)
                }
                continue
            } else {
                // Block on condition variable until new PCM, EOF, error, cancel, or seek
                // advances signalVersion — never busy-spin even when seg still holds old chunks.
                seg.awaitVersionChange(observedVer, 100L) { !isCurrent() || hasPendingSeek() }
                continue
            }
        }

        if (!eofReached && alignedFade > 0 && tailLen < alignedFade) {
            when (val r = seg.pollOrStatus(tail, tailLen, alignedFade - tailLen)) {
                is StreamingMusicSegment.PollResult.Data -> tailLen += r.bytes
                StreamingMusicSegment.PollResult.Eof -> eofReached = true
                is StreamingMusicSegment.PollResult.Error -> {
                    streamErr = r.code ?: "MUSIC_READ_FAILED"
                    break
                }
                StreamingMusicSegment.PollResult.Cancelled -> break
                StreamingMusicSegment.PollResult.EmptyActive -> {}
            }
        }

        if (!eofReached) {
            when (val r = seg.pollOrStatus(readBuf, 0, alignedStep)) {
                is StreamingMusicSegment.PollResult.Data -> {
                    if (!appendToTail(readBuf, r.bytes)) {
                        return StreamingLoopOutcome(null, 0, true, null)
                    }
                }
                StreamingMusicSegment.PollResult.Eof -> eofReached = true
                is StreamingMusicSegment.PollResult.Error -> {
                    streamErr = r.code ?: "MUSIC_READ_FAILED"
                    break
                }
                StreamingMusicSegment.PollResult.Cancelled -> break
                StreamingMusicSegment.PollResult.EmptyActive -> {
                    if (tailLen > 0) {
                        if (!flushTailFront(alignedStep)) {
                            return StreamingLoopOutcome(null, 0, true, null)
                        }
                    } else {
                        val n = seg.readFrame(readBuf, 0, alignedStep) { !isCurrent() || hasPendingSeek() }
                        when {
                            n > 0 -> if (!appendToTail(readBuf, n)) {
                                return StreamingLoopOutcome(null, 0, true, null)
                            }
                            n == StreamingMusicSegment.READ_EOF -> eofReached = true
                            n == StreamingMusicSegment.READ_ERROR -> {
                                streamErr = seg.errorCode() ?: "MUSIC_READ_FAILED"
                                break
                            }
                            else -> {
                                if (isCurrent() && hasPendingSeek()) {
                                    continue
                                }
                                break
                            }
                        }
                    }
                }
            }
        } else {
            val candidate = takeBufferedNext()
            if (candidate != null) {
                val out = performTransition(candidate, manualSkip = false)
                if (out != null) return out
                continue
            }
            val promoted = takeStreamingHandoff()
            if (promoted != null) {
                val out = performStreamingTransition(promoted, manualSkip = false)
                if (out != null) return out
                continue
            }
            val staged = takeStagedReplay()
            if (staged != null) {
                val out = performTransition(staged, manualSkip = false)
                if (out != null) return out
                continue
            }
            if (tailLen > 0) {
                if (!flushTailFront(alignedStep)) {
                    return StreamingLoopOutcome(null, 0, true, null)
                }
            } else {
                break
            }
        }
    }
    return StreamingLoopOutcome(
        null,
        0,
        false,
        streamErr,
        completedNaturally = eofReached && tailLen == 0 && streamErr == null && isCurrent(),
    )
}

/**
 * Pure-JVM driver for buffered stereo PCM playback with album breathing gap,
 * rolling short splice, manual skip crossfade, and streaming-handoff support.
 */
internal fun runBufferedSegmentLoop(
    activeSeg: BufferedMusicSegment,
    startOffset: Int,
    stepBytes: Int,
    crossfadeBytes: Int = StereoCrossfadeMixer.ALBUM_TAIL_FADE_BYTES,
    tailFadeFrames: Int = StereoCrossfadeMixer.ALBUM_TAIL_FADE_FRAMES,
    gapFrames: Int = StereoCrossfadeMixer.ALBUM_GAP_FRAMES,
    headFadeFrames: Int = StereoCrossfadeMixer.ALBUM_HEAD_FADE_FRAMES,
    rollingSpliceFrames: Int = StereoCrossfadeMixer.ROLLING_SPLICE_FRAMES,
    manualSkipFadeFrames: Int = StereoCrossfadeMixer.MANUAL_SKIP_FADE_FRAMES,
    isCurrent: () -> Boolean,
    awaitIfPaused: () -> Unit,
    consumeCrossfade: () -> Boolean,
    consumeCrossfadeTrigger: (() -> CrossfadeTrigger)? = null,
    hasBufferedNext: () -> Boolean,
    takeCrossfadeCandidate: () -> Pair<BufferedMusicSegment?, StreamProducerHandle?>,
    restoreCandidate: (BufferedMusicSegment?, StreamProducerHandle?) -> Unit = { _, _ -> },
    writeChunk: (data: ByteArray, offset: Int, len: Int) -> Int,
    writeTransitionChunk: ((data: ByteArray, offset: Int, len: Int) -> Int)? = null,
    onRawRollingChunk: (data: ByteArray, offset: Int, len: Int) -> Unit = { _, _, _ -> },
    onProgress: (positionMs: Long) -> Unit,
    onStartCrossfade: () -> Unit = {},
    consumeSeekOffset: () -> Int? = { null },
    hasPendingSeek: () -> Boolean = { false },
    onSeekFlush: () -> Unit = {},
): BufferedLoopOutcome {
    var offset = startOffset
    val pcm = activeSeg.pcm
    val fadeBytes = minOf(crossfadeBytes, pcm.size / 2)
    val txWriter = writeTransitionChunk ?: writeChunk
    val readTrigger: () -> CrossfadeTrigger = {
        consumeCrossfadeTrigger?.invoke()
            ?: if (consumeCrossfade()) CrossfadeTrigger.MANUAL else CrossfadeTrigger.NONE
    }

    while ((offset < pcm.size || hasPendingSeek() || hasBufferedNext()) && isCurrent()) {
        awaitIfPaused()
        if (!isCurrent()) break

        val seekTarget = consumeSeekOffset()
        if (seekTarget != null) {
            val maxOffset = (pcm.size / StereoCrossfadeMixer.FRAME_BYTES) * StereoCrossfadeMixer.FRAME_BYTES
            val clamped = seekTarget.coerceIn(0, maxOffset)
            offset = (clamped / StereoCrossfadeMixer.FRAME_BYTES) * StereoCrossfadeMixer.FRAME_BYTES
            onSeekFlush()
            onProgress(bytesToDurationMs(offset.toLong()))
            if (offset >= pcm.size) break
            continue
        }

        val trigger = readTrigger()
        val atTailLookahead = pcm.size - offset <= fadeBytes && hasBufferedNext()
        // Hard invariant: AUTOMATIC triggers NEVER cut a playing song before EOF/tail lookahead.
        if (trigger == CrossfadeTrigger.MANUAL || atTailLookahead) {
            val isManual = trigger == CrossfadeTrigger.MANUAL
            val (candidate, pendingHandoff) = takeCrossfadeCandidate()
            if (candidate != null) {
                val style = resolveTrackTransitionStyle(
                    manualSkip = isManual,
                    fromRollingSessionId = activeSeg.rollingSessionId,
                    toHasRollingReference = candidate.hasRollingReference,
                    toRollingSessionId = candidate.rollingSessionId,
                    preferredStyle = candidate.preferredTransitionStyle,
                )
                val remainLen = (pcm.size - offset).coerceAtLeast(0)
                val sliceLen = if (isManual) {
                    minOf(remainLen, manualSkipFadeFrames.coerceAtLeast(0) * StereoCrossfadeMixer.FRAME_BYTES)
                } else {
                    remainLen
                }
                val tailSlice = pcm.copyOfRange(offset, offset + sliceLen)
                var progressOffset = offset
                val res = executeTrackTransition(
                    style = style,
                    tailA = tailSlice,
                    tailLen = tailSlice.size,
                    fromTailFrontOnManual = true,
                    candidatePcm = candidate.pcm,
                    deferHeadFadeToNext = false,
                    stepBytes = stepBytes,
                    tailFadeFrames = tailFadeFrames,
                    gapFrames = gapFrames,
                    headFadeFrames = headFadeFrames,
                    rollingSpliceFrames = rollingSpliceFrames,
                    manualSkipFadeFrames = manualSkipFadeFrames,
                    isCurrent = isCurrent,
                    awaitIfPaused = awaitIfPaused,
                    isSeekInterrupted = hasPendingSeek,
                    isSkipInterrupted = { readTrigger() == CrossfadeTrigger.MANUAL },
                    writeRawChunk = writeChunk,
                    writeTransitionChunk = txWriter,
                    onRawRollingChunk = onRawRollingChunk,
                    onTailProgress = { written ->
                        progressOffset += written
                        onProgress(bytesToDurationMs(progressOffset.toLong()))
                    },
                    onStartCrossfade = onStartCrossfade,
                )
                if (res.writeFailed) return BufferedLoopOutcome(writeFailed = true, handoffTransitionStyle = style)
                if (res.aborted) return BufferedLoopOutcome(handoffTransitionStyle = style)
                if (res.seekInterrupted) {
                    restoreCandidate(candidate, null)
                    continue
                }
                val finalStyle = if (res.skipInterrupted) TrackTransitionStyle.MANUAL_SKIP_CROSSFADE else style
                return BufferedLoopOutcome(
                    nextBuffered = candidate,
                    nextOffset = if (res.skipInterrupted) 0 else res.nextOffset,
                    handoffTransitionStyle = finalStyle,
                    handoffOverlapBytes = res.overlapBytes,
                    handoffOverlapMs = bytesToDurationMs(res.overlapBytes.toLong()),
                    handoffFromPlayedMs = bytesToDurationMs(progressOffset.toLong()),
                )
            }
            if (pendingHandoff != null) {
                val style = resolveTrackTransitionStyle(
                    manualSkip = isManual,
                    fromRollingSessionId = activeSeg.rollingSessionId,
                    toHasRollingReference = pendingHandoff.segment.hasRollingReference,
                    toRollingSessionId = pendingHandoff.segment.rollingSessionId,
                )
                val remainLen = (pcm.size - offset).coerceAtLeast(0)
                val sliceLen = if (isManual) {
                    minOf(remainLen, manualSkipFadeFrames.coerceAtLeast(0) * StereoCrossfadeMixer.FRAME_BYTES)
                } else {
                    remainLen
                }
                val tailSlice = pcm.copyOfRange(offset, offset + sliceLen)
                val safeTailLen = (tailSlice.size / StereoCrossfadeMixer.FRAME_BYTES) *
                    StereoCrossfadeMixer.FRAME_BYTES
                val headBytes: ByteArray = when (style) {
                    TrackTransitionStyle.ALBUM_BREATHING_GAP -> ByteArray(0)
                    TrackTransitionStyle.HARMONIC_SOFT_BLEND -> ByteArray(0)
                    TrackTransitionStyle.ROLLING_SHORT_SPLICE -> {
                        val maxBlend = rollingSpliceFrames.coerceAtLeast(0) * StereoCrossfadeMixer.FRAME_BYTES
                        val headRes = readStreamingHeadBytes(
                            pendingHandoff.segment,
                            minOf(safeTailLen, maxBlend),
                            isCurrent,
                            hasPendingSeek,
                        )
                        if (headRes.aborted) return BufferedLoopOutcome(handoffTransitionStyle = style)
                        if (headRes.seekInterrupted) {
                            restoreCandidate(null, pendingHandoff)
                            continue
                        }
                        headRes.bytes
                    }
                    TrackTransitionStyle.MANUAL_SKIP_CROSSFADE -> {
                        val maxBlend = manualSkipFadeFrames.coerceAtLeast(0) * StereoCrossfadeMixer.FRAME_BYTES
                        val headRes = readStreamingHeadBytes(
                            pendingHandoff.segment,
                            minOf(safeTailLen, maxBlend),
                            isCurrent,
                            hasPendingSeek,
                        )
                        if (headRes.aborted) return BufferedLoopOutcome(handoffTransitionStyle = style)
                        if (headRes.seekInterrupted) {
                            restoreCandidate(null, pendingHandoff)
                            continue
                        }
                        headRes.bytes
                    }
                }
                var progressOffset = offset
                val res = executeTrackTransition(
                    style = style,
                    tailA = tailSlice,
                    tailLen = tailSlice.size,
                    fromTailFrontOnManual = true,
                    candidatePcm = headBytes,
                    deferHeadFadeToNext = (style == TrackTransitionStyle.ALBUM_BREATHING_GAP),
                    stepBytes = stepBytes,
                    tailFadeFrames = tailFadeFrames,
                    gapFrames = gapFrames,
                    headFadeFrames = headFadeFrames,
                    rollingSpliceFrames = rollingSpliceFrames,
                    manualSkipFadeFrames = manualSkipFadeFrames,
                    isCurrent = isCurrent,
                    awaitIfPaused = awaitIfPaused,
                    isSeekInterrupted = hasPendingSeek,
                    isSkipInterrupted = { readTrigger() == CrossfadeTrigger.MANUAL },
                    writeRawChunk = writeChunk,
                    writeTransitionChunk = txWriter,
                    onRawRollingChunk = onRawRollingChunk,
                    onTailProgress = { written ->
                        progressOffset += written
                        onProgress(bytesToDurationMs(progressOffset.toLong()))
                    },
                    onStartCrossfade = onStartCrossfade,
                )
                if (res.writeFailed) return BufferedLoopOutcome(writeFailed = true, handoffTransitionStyle = style)
                if (res.aborted) return BufferedLoopOutcome(handoffTransitionStyle = style)
                if (res.seekInterrupted) {
                    if (headBytes.isNotEmpty()) {
                        pendingHandoff.segment.pushBackFront(headBytes)
                    }
                    restoreCandidate(null, pendingHandoff)
                    continue
                }
                val finalStyle = if (res.skipInterrupted) TrackTransitionStyle.MANUAL_SKIP_CROSSFADE else style
                return BufferedLoopOutcome(
                    nextStreaming = pendingHandoff,
                    handoffTransitionStyle = finalStyle,
                    handoffApplyHeadFadeIn = !res.skipInterrupted && res.applyHeadFadeIn,
                    handoffOverlapBytes = res.overlapBytes,
                    handoffOverlapMs = bytesToDurationMs(res.overlapBytes.toLong()),
                    handoffFromPlayedMs = bytesToDurationMs(progressOffset.toLong()),
                )
            }
            if (offset >= pcm.size) break
        }

        if (offset >= pcm.size) break
        val writeLen = minOf(stepBytes, pcm.size - offset)
        val written = writeChunk(pcm, offset, writeLen)
        if (written < 0) {
            return BufferedLoopOutcome(writeFailed = true)
        }
        if (written == 0) break
        offset += written
        onProgress(bytesToDurationMs(offset.toLong()))
    }
    return BufferedLoopOutcome(completedNaturally = offset >= pcm.size && isCurrent())
}

internal sealed class StreamingExitAction {
    data class HandOffToBuffered(val segment: BufferedMusicSegment) : StreamingExitAction()
    data class HandOffToStreaming(val handle: StreamProducerHandle) : StreamingExitAction()
    data class PromotedToBuffering(val handle: StreamProducerHandle) : StreamingExitAction()
    data class AbortError(val errorCode: String) : StreamingExitAction()
    object EmitIdle : StreamingExitAction()
    object ExitSilent : StreamingExitAction()
}

/**
 * Atomically resolves `playStreamingLoop` exit under [lock].
 * A confirmed manual `crossfadeToNext()` handoff (`isCrossfadeRequested && bufferedNext != null`)
 * or promoted streaming prebuffer handoff always takes precedence over a racing error/cancellation
 * from the retiring streaming segment A so segment B is never dropped.
 * On natural EOF with no ready candidate, [tryEagerPromoteToBuffering] may atomically promote an
 * active background prebuffer into foreground buffering (`state="generating"`) so its freed NPU
 * slot is advertised immediately without waiting for its `StreamingStartGate` to open.
 */
internal fun resolveStreamingLoopExit(
    lock: Any,
    destroyed: () -> Boolean,
    genGuard: MusicGenerationGuard,
    expectedPlayGen: Long,
    expectedSeg: StreamingMusicSegment,
    currentSeg: () -> StreamingMusicSegment?,
    streamErrorCode: String?,
    pauseSignal: PauseCrossfadeSignal,
    takeBufferedNext: () -> BufferedMusicSegment?,
    takeStreamingHandoff: () -> StreamProducerHandle? = { null },
    takeStagedReplay: () -> BufferedMusicSegment? = { null },
    tryEagerPromoteToBuffering: () -> StreamProducerHandle? = { null },
    onMarkExiting: () -> Unit = {},
    onEmitIdle: () -> Unit,
): StreamingExitAction = synchronized(lock) {
    if (destroyed() || !genGuard.isPlaybackCurrent(expectedPlayGen)) {
        return@synchronized StreamingExitAction.ExitSilent
    }
    val allowNaturalHandoff = streamErrorCode == null && !pauseSignal.paused
    val candidate = if (pauseSignal.isCrossfadeRequested || allowNaturalHandoff) {
        takeBufferedNext()
    } else {
        null
    }
    if (candidate != null) {
        pauseSignal.consumeCrossfade()
        return@synchronized StreamingExitAction.HandOffToBuffered(candidate)
    }
    val promoted = if (pauseSignal.isCrossfadeRequested || allowNaturalHandoff) {
        takeStreamingHandoff()
    } else {
        null
    }
    if (promoted != null) {
        pauseSignal.consumeCrossfade()
        return@synchronized StreamingExitAction.HandOffToStreaming(promoted)
    }
    if (allowNaturalHandoff) {
        val staged = takeStagedReplay()
        if (staged != null) {
            return@synchronized StreamingExitAction.HandOffToBuffered(staged)
        }
        val eager = tryEagerPromoteToBuffering()
        if (eager != null) {
            return@synchronized StreamingExitAction.PromotedToBuffering(eager)
        }
    }
    // R5 P1: Mark playLoopExiting atomically while still holding stateLock and after
    // confirming expectedPlayGen is current so any subsequent crossfadeToNext()
    // launches bufferedNext directly instead of signaling a loop that is exiting.
    onMarkExiting()
    if (streamErrorCode != null) {
        return@synchronized if (currentSeg() === expectedSeg) {
            StreamingExitAction.AbortError(streamErrorCode)
        } else {
            StreamingExitAction.ExitSilent
        }
    }
    onEmitIdle()
    StreamingExitAction.EmitIdle
}
