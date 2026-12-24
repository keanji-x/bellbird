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
internal class StreamingMusicSegment(
    val segmentId: String,
    val presetId: String,
    val seed: Long,
    estimatedDurationMs: Long = 0L,
    val hasRollingReference: Boolean = false,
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
)

internal data class BufferedLoopOutcome(
    val nextBuffered: BufferedMusicSegment? = null,
    val nextOffset: Int = 0,
    val nextStreaming: StreamProducerHandle? = null,
    val writeFailed: Boolean = false,
    val completedNaturally: Boolean = false,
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
): Boolean {
    var off = start
    val end = (start + length).coerceAtMost(data.size)
    while (off < end && isCurrent()) {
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
    crossfadeBytes: Int = StereoCrossfadeMixer.DEFAULT_CROSSFADE_BYTES,
    isCurrent: () -> Boolean,
    awaitIfPaused: () -> Unit,
    consumeCrossfade: () -> Boolean,
    takeBufferedNext: () -> BufferedMusicSegment?,
    takeStreamingHandoff: () -> StreamProducerHandle? = { null },
    writeChunk: (data: ByteArray, offset: Int, len: Int) -> Int,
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
    var playedBytes = 0L
    var eofReached = false
    var streamErr: String? = null
    var replayOffset = -1

    fun flushTailFront(maxBytes: Int): Boolean {
        val take = minOf(maxBytes, tailLen)
        if (take <= 0) return true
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
            if (!writeAllStreaming(src, 0, len, alignedStep, isCurrent, writeChunk)) return false
            playedBytes += len.toLong()
            onProgress(bytesToDurationMs(playedBytes), seg.exactDurationMs)
            return true
        }
        val overflow = (tailLen + len) - alignedFade
        if (overflow > 0) {
            val fromTail = minOf(overflow, tailLen)
            if (fromTail > 0 && !flushTailFront(fromTail)) return false
            val stillOverflow = (tailLen + len) - alignedFade
            if (stillOverflow > 0) {
                if (!writeAllStreaming(src, 0, stillOverflow, alignedStep, isCurrent, writeChunk)) return false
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

    fun performCrossfade(candidate: BufferedMusicSegment): StreamingLoopOutcome {
        onStartCrossfade()
        val remain = tailLen.coerceAtMost(alignedFade)
        val blendLen = minOf(remain, candidate.pcm.size)
        val prefixLen = remain - blendLen
        if (prefixLen > 0 && !writeAllStreaming(tail, 0, prefixLen, alignedStep, isCurrent, writeChunk)) {
            return StreamingLoopOutcome(null, 0, true, null)
        }
        val tailA = if (blendLen > 0) tail.copyOfRange(prefixLen, remain) else ByteArray(0)
        val headB = if (blendLen > 0) candidate.pcm.copyOfRange(0, blendLen) else ByteArray(0)
        val blended = StereoCrossfadeMixer.crossfadeBytes(tailA, headB)
        if (blended.isNotEmpty() && !writeAllStreaming(blended, 0, blended.size, alignedStep, isCurrent, writeChunk)) {
            return StreamingLoopOutcome(null, 0, true, null)
        }
        return StreamingLoopOutcome(candidate, blended.size, false, null)
    }

    while (isCurrent()) {
        awaitIfPaused()
        if (!isCurrent()) break

        if (consumeCrossfade()) {
            val candidate = takeBufferedNext()
            if (candidate != null) return performCrossfade(candidate)
            val promoted = takeStreamingHandoff()
            if (promoted != null) {
                return StreamingLoopOutcome(null, 0, false, null, handoffStreaming = promoted)
            }
        }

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

        if (replayOffset >= 0 && readSeekedAt != null) {
            // Capture version BEFORE reading so any concurrent append/EOF/seek/cancel
            // landing after a 0-byte read advances signalVersion and wakes immediately.
            val observedVer = seg.signalVersion()
            val n = readSeekedAt(replayOffset, readBuf, alignedStep)
            if (n > 0) {
                if (!writeAllStreaming(readBuf, 0, n, alignedStep, isCurrent, writeChunk)) {
                    return StreamingLoopOutcome(null, 0, true, null)
                }
                replayOffset += n
                playedBytes = replayOffset.toLong()
                onProgress(bytesToDurationMs(playedBytes), seg.exactDurationMs)
                continue
            }
            // Read returned empty (caught up to buffer tail). On EOF, perform one final
            // drain check so a tail chunk arriving simultaneously with markEof() is never dropped.
            if (seg.isEof() || eofReached) {
                val tailN = readSeekedAt(replayOffset, readBuf, alignedStep)
                if (tailN > 0) {
                    if (!writeAllStreaming(readBuf, 0, tailN, alignedStep, isCurrent, writeChunk)) {
                        return StreamingLoopOutcome(null, 0, true, null)
                    }
                    replayOffset += tailN
                    playedBytes = replayOffset.toLong()
                    onProgress(bytesToDurationMs(playedBytes), seg.exactDurationMs)
                    continue
                }
                // Guaranteed drained up to buffer tail at EOF — exit replay cleanly.
                eofReached = true
                tailLen = 0
                replayOffset = -1
            } else if (seg.isCancelled()) {
                break
            } else if (seg.isError()) {
                streamErr = seg.errorCode() ?: "MUSIC_READ_FAILED"
                break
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
                return performCrossfade(candidate)
            }
            if (tailLen > 0) {
                if (!flushTailFront(alignedStep)) {
                    return StreamingLoopOutcome(null, 0, true, null)
                }
            } else {
                val promoted = takeStreamingHandoff()
                if (promoted != null) {
                    return StreamingLoopOutcome(null, 0, false, null, handoffStreaming = promoted)
                }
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
 * Pure-JVM driver for buffered stereo PCM playback with 2 s equal-power crossfade
 * and streaming-handoff support. Reuses [writeAllStreaming] so buffered and
 * streaming paths share one exact chunked write loop.
 */
internal fun runBufferedSegmentLoop(
    activeSeg: BufferedMusicSegment,
    startOffset: Int,
    stepBytes: Int,
    crossfadeBytes: Int = StereoCrossfadeMixer.DEFAULT_CROSSFADE_BYTES,
    isCurrent: () -> Boolean,
    awaitIfPaused: () -> Unit,
    consumeCrossfade: () -> Boolean,
    hasBufferedNext: () -> Boolean,
    takeCrossfadeCandidate: () -> Pair<BufferedMusicSegment?, StreamProducerHandle?>,
    writeChunk: (data: ByteArray, offset: Int, len: Int) -> Int,
    onProgress: (positionMs: Long) -> Unit,
    onStartCrossfade: () -> Unit = {},
    consumeSeekOffset: () -> Int? = { null },
    onSeekFlush: () -> Unit = {},
): BufferedLoopOutcome {
    var offset = startOffset
    val pcm = activeSeg.pcm
    val fadeBytes = minOf(crossfadeBytes, pcm.size / 2)

    while (offset < pcm.size && isCurrent()) {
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

        if (consumeCrossfade() || (pcm.size - offset <= fadeBytes && hasBufferedNext())) {
            val (candidate, pendingHandoff) = takeCrossfadeCandidate()
            if (candidate != null) {
                onStartCrossfade()
                val remain = (pcm.size - offset).coerceAtMost(crossfadeBytes)
                val blendLen = minOf(remain, candidate.pcm.size)
                val prefixLen = remain - blendLen
                if (prefixLen > 0 && !writeAllStreaming(pcm, offset, prefixLen, stepBytes, isCurrent, writeChunk)) {
                    return BufferedLoopOutcome(writeFailed = true)
                }
                val tailA = pcm.copyOfRange(offset + prefixLen, offset + remain)
                val headB = candidate.pcm.copyOfRange(0, blendLen)
                val blended = StereoCrossfadeMixer.crossfadeBytes(tailA, headB)
                if (!writeAllStreaming(blended, 0, blended.size, stepBytes, isCurrent, writeChunk)) {
                    return BufferedLoopOutcome(writeFailed = true)
                }
                return BufferedLoopOutcome(nextBuffered = candidate, nextOffset = blended.size)
            }
            if (pendingHandoff != null) {
                return BufferedLoopOutcome(nextStreaming = pendingHandoff)
            }
        }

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
