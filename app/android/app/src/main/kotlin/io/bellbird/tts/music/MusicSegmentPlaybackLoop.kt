package io.bellbird.tts.music

import java.util.ArrayDeque
import java.util.concurrent.TimeUnit
import java.util.concurrent.locks.ReentrantLock
import kotlin.concurrent.withLock

internal enum class TrackTransitionStyle {
    ALBUM_BREATHING_GAP,
    MANUAL_SKIP_CROSSFADE,
    HARMONIC_SOFT_BLEND,
}

internal fun resolveTrackTransitionStyle(
    manualSkip: Boolean,
    preferredStyle: TrackTransitionStyle? = null,
): TrackTransitionStyle = when {
    manualSkip -> TrackTransitionStyle.MANUAL_SKIP_CROSSFADE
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
 * rises smoothly from `0.0 -> 1.0`, while forwarding the untouched raw PCM slice via
 * [onRawWrittenForFaded] so caches/favorites stay unpolluted.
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
)

/**
 * Shared pure-JVM track transition executor used by both streaming and buffered loops.
 * Never mutates [tailA] or [candidatePcm] so cached/saved raw audio remains unpolluted.
 */
private fun executeTrackTransition(
    style: TrackTransitionStyle,
    tailA: ByteArray,
    tailLen: Int,
    candidatePcm: ByteArray,
    stepBytes: Int,
    tailFadeFrames: Int,
    gapFrames: Int,
    headFadeFrames: Int,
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
        TrackTransitionStyle.MANUAL_SKIP_CROSSFADE -> {
            val maxSkipBytes = manualSkipFadeFrames.coerceAtLeast(0) * StereoCrossfadeMixer.FRAME_BYTES
            val blendLen = minOf(safeTailLen, safeCandLen, maxSkipBytes)
            if (blendLen > 0) {
                val srcTail = tailA.copyOfRange(0, blendLen)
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

/** Thread-safe streaming PCM16 stereo queue enabling immediate playback on chunk #1. */
internal class StreamingMusicSegment(
    val segmentId: String,
    val presetId: String,
    val seed: Long,
    estimatedDurationMs: Long = 0L,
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

    fun wake() = lock.withLock {
        signalVersion++
        notEmpty.signalAll()
    }

    fun signalVersion(): Long = lock.withLock { signalVersion }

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
}

internal data class StreamingLoopOutcome(
    val nextSegment: BufferedMusicSegment?,
    val nextOffset: Int,
    val writeFailed: Boolean,
    val streamErrorCode: String?,
    val completedNaturally: Boolean = false,
    val handoffTransitionStyle: TrackTransitionStyle? = null,
)

internal data class BufferedLoopOutcome(
    val nextBuffered: BufferedMusicSegment? = null,
    val nextOffset: Int = 0,
    val writeFailed: Boolean = false,
    val completedNaturally: Boolean = false,
    val handoffTransitionStyle: TrackTransitionStyle? = null,
)

/** Android `AudioTrack.flush()` contract guard (`pause -> flush -> play`). */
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

/** Pure JVM driver for foreground streaming playback with sliding tail lookahead and EOF staged replay handoff. */
internal fun runStreamingSegmentLoop(
    seg: StreamingMusicSegment,
    stepBytes: Int,
    crossfadeBytes: Int = StereoCrossfadeMixer.ALBUM_TAIL_FADE_BYTES,
    tailFadeFrames: Int = StereoCrossfadeMixer.ALBUM_TAIL_FADE_FRAMES,
    gapFrames: Int = StereoCrossfadeMixer.ALBUM_GAP_FRAMES,
    headFadeFrames: Int = StereoCrossfadeMixer.ALBUM_HEAD_FADE_FRAMES,
    manualSkipFadeFrames: Int = StereoCrossfadeMixer.MANUAL_SKIP_FADE_FRAMES,
    initialPlayedBytes: Long = 0L,
    isCurrent: () -> Boolean,
    awaitIfPaused: () -> Unit,
    consumeCrossfade: () -> Boolean,
    consumeCrossfadeTrigger: (() -> CrossfadeTrigger)? = null,
    takeStagedReplay: () -> BufferedMusicSegment? = { null },
    restoreStagedReplay: (BufferedMusicSegment) -> Unit = {},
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
        if (take <= 0 || hasPendingSeek()) return true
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

    fun performTransition(candidate: BufferedMusicSegment, manualSkip: Boolean): StreamingLoopOutcome? {
        val style = resolveTrackTransitionStyle(
            manualSkip = manualSkip,
            preferredStyle = candidate.preferredTransitionStyle,
        )
        val res = executeTrackTransition(
            style = style,
            tailA = tail,
            tailLen = tailLen,
            candidatePcm = candidate.pcm,
            stepBytes = alignedStep,
            tailFadeFrames = tailFadeFrames,
            gapFrames = gapFrames,
            headFadeFrames = headFadeFrames,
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
            restoreStagedReplay(candidate)
            return null
        }
        val finalStyle = if (res.skipInterrupted) TrackTransitionStyle.MANUAL_SKIP_CROSSFADE else style
        return StreamingLoopOutcome(
            nextSegment = candidate,
            nextOffset = if (res.skipInterrupted) 0 else res.nextOffset,
            writeFailed = false,
            streamErrorCode = null,
            handoffTransitionStyle = finalStyle,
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

        // Hard invariant: AUTOMATIC triggers NEVER cut a playing song mid-song.
        if (readTrigger() == CrossfadeTrigger.MANUAL) {
            val staged = takeStagedReplay()
            if (staged != null) {
                val out = performTransition(staged, manualSkip = true)
                if (out != null) return out
                continue
            }
        }

        if (replayOffset >= 0 && readSeekedAt != null) {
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
                                if (isCurrent() && hasPendingSeek()) continue
                                break
                            }
                        }
                    }
                }
            }
        } else {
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

/** Pure-JVM driver for buffered stereo PCM playback with EOF staged replay handoff. */
internal fun runBufferedSegmentLoop(
    activeSeg: BufferedMusicSegment,
    startOffset: Int,
    stepBytes: Int,
    crossfadeBytes: Int = StereoCrossfadeMixer.ALBUM_TAIL_FADE_BYTES,
    tailFadeFrames: Int = StereoCrossfadeMixer.ALBUM_TAIL_FADE_FRAMES,
    gapFrames: Int = StereoCrossfadeMixer.ALBUM_GAP_FRAMES,
    headFadeFrames: Int = StereoCrossfadeMixer.ALBUM_HEAD_FADE_FRAMES,
    manualSkipFadeFrames: Int = StereoCrossfadeMixer.MANUAL_SKIP_FADE_FRAMES,
    isCurrent: () -> Boolean,
    awaitIfPaused: () -> Unit,
    consumeCrossfade: () -> Boolean,
    consumeCrossfadeTrigger: (() -> CrossfadeTrigger)? = null,
    hasStagedNext: () -> Boolean,
    takeStagedReplay: () -> BufferedMusicSegment?,
    restoreStagedReplay: (BufferedMusicSegment) -> Unit = {},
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

    while ((offset < pcm.size || hasPendingSeek() || hasStagedNext()) && isCurrent()) {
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
        val atTailLookahead = pcm.size - offset <= fadeBytes && hasStagedNext()
        // Hard invariant: AUTOMATIC triggers NEVER cut a playing song before EOF/tail lookahead.
        if (trigger == CrossfadeTrigger.MANUAL || atTailLookahead) {
            val isManual = trigger == CrossfadeTrigger.MANUAL
            val candidate = takeStagedReplay()
            if (candidate != null) {
                val style = resolveTrackTransitionStyle(
                    manualSkip = isManual,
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
                    candidatePcm = candidate.pcm,
                    stepBytes = stepBytes,
                    tailFadeFrames = tailFadeFrames,
                    gapFrames = gapFrames,
                    headFadeFrames = headFadeFrames,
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
                    restoreStagedReplay(candidate)
                    continue
                }
                val finalStyle = if (res.skipInterrupted) TrackTransitionStyle.MANUAL_SKIP_CROSSFADE else style
                return BufferedLoopOutcome(
                    nextBuffered = candidate,
                    nextOffset = if (res.skipInterrupted) 0 else res.nextOffset,
                    handoffTransitionStyle = finalStyle,
                )
            }
            if (offset >= pcm.size) break
        }

        if (offset >= pcm.size) break
        val writeLen = minOf(stepBytes, pcm.size - offset)
        val written = writeChunk(pcm, offset, writeLen)
        if (written < 0) return BufferedLoopOutcome(writeFailed = true)
        if (written == 0) break
        offset += written
        onProgress(bytesToDurationMs(offset.toLong()))
    }
    return BufferedLoopOutcome(completedNaturally = offset >= pcm.size && isCurrent())
}

internal sealed class StreamingExitAction {
    data class HandOffToBuffered(val segment: BufferedMusicSegment) : StreamingExitAction()
    data class AbortError(val errorCode: String) : StreamingExitAction()
    object EmitIdle : StreamingExitAction()
    object ExitSilent : StreamingExitAction()
}

/** Atomically resolves foreground streaming loop exit under [lock]. */
internal fun resolveStreamingLoopExit(
    lock: Any,
    destroyed: () -> Boolean,
    genGuard: MusicGenerationGuard,
    expectedPlayGen: Long,
    expectedSeg: StreamingMusicSegment,
    currentSeg: () -> StreamingMusicSegment?,
    streamErrorCode: String?,
    pauseSignal: PauseCrossfadeSignal,
    takeStagedReplay: () -> BufferedMusicSegment? = { null },
    onMarkExiting: () -> Unit = {},
    onEmitIdle: () -> Unit,
): StreamingExitAction = synchronized(lock) {
    if (destroyed() || !genGuard.isPlaybackCurrent(expectedPlayGen)) {
        return@synchronized StreamingExitAction.ExitSilent
    }
    val allowNaturalHandoff = streamErrorCode == null && !pauseSignal.paused
    if (pauseSignal.isCrossfadeRequested || allowNaturalHandoff) {
        val staged = takeStagedReplay()
        if (staged != null) {
            pauseSignal.consumeCrossfade()
            return@synchronized StreamingExitAction.HandOffToBuffered(staged)
        }
    }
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
