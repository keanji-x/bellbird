package io.bellbird.tts.music

import io.bellbird.tts.engine.StrictJsonParser
import java.util.ArrayDeque
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.locks.ReentrantLock
import kotlin.concurrent.withLock
import kotlin.math.ceil

internal const val MAX_ZERO_WRITE_RETRIES = 20

internal fun bytesToDurationMs(bytes: Long): Long =
    bytes.coerceAtLeast(0L) * 1000L /
        (StereoCrossfadeMixer.SAMPLE_RATE.toLong() * StereoCrossfadeMixer.FRAME_BYTES)

private fun parseRequestObject(requestJson: String): Map<String, Any?>? = runCatching {
    StrictJsonParser(
        requestJson,
        allowDuplicateKeys = true,
        maxDepth = 32,
        overflowIntToDouble = true,
        countContainerDepthOnly = true,
    ).parseRootObject()
}.getOrNull()

internal fun parseEstimatedDurationMs(requestJson: String): Long {
    val obj = parseRequestObject(requestJson) ?: return 0L
    val raw = obj["duration_secs"]
    val secs = when (raw) {
        is Number -> raw.toDouble()
        is String -> raw.toDoubleOrNull()
        else -> null
    } ?: return 0L
    if (!secs.isFinite() || secs <= 0.0) return 0L
    return (secs * 1000.0).toLong().coerceIn(1_000L, 600_000L)
}

internal fun parseContinueRolling(requestJson: String): Boolean {
    val obj = parseRequestObject(requestJson) ?: return false
    return when (val raw = obj["continue_rolling"]) {
        is Boolean -> raw
        is String -> raw.equals("true", ignoreCase = true)
        else -> false
    }
}

/** R2 P1-3: Guard crossfade state transition with gen, track identity, destroy, and pause. */
internal fun canTransitionCrossfadeToPlaying(
    isPlaybackCurrent: Boolean,
    isSameTrack: Boolean,
    isDestroyed: Boolean,
    isPaused: Boolean,
    currentState: String,
): Boolean = isPlaybackCurrent && isSameTrack && !isDestroyed && !isPaused && currentState != "paused"

/** R4 P1: Reject prebuffers when destroyed, explicitly stopped, or in terminal error state;
 *  allow playing, paused, and natural-EOF/thermal-recovery idle. */
internal fun canAcceptPrebuffer(
    destroyed: Boolean,
    state: String,
    explicitlyStopped: Boolean = false,
): Boolean = !destroyed && !explicitlyStopped && state != "error"

/** R3 P1 / R4 P1: Prebuffer admission decision separating destroyed, stopped, error, thermal-critical, and accept cases. */
internal enum class PrebufferAdmissionResult {
    ACCEPT,
    REJECT_DESTROYED,
    REJECT_STOPPED,
    REJECT_ERROR,
    REJECT_THERMAL,
}

internal fun evaluatePrebufferAdmission(
    destroyed: Boolean,
    state: String,
    thermalAllowed: Boolean,
    explicitlyStopped: Boolean = false,
): PrebufferAdmissionResult = when {
    destroyed -> PrebufferAdmissionResult.REJECT_DESTROYED
    explicitlyStopped -> PrebufferAdmissionResult.REJECT_STOPPED
    state == "error" -> PrebufferAdmissionResult.REJECT_ERROR
    !thermalAllowed -> PrebufferAdmissionResult.REJECT_THERMAL
    else -> PrebufferAdmissionResult.ACCEPT
}

/** R3 P2-2: Re-check generation, destroy, optional generating/prebuffer state, and state-only eventSeq on main-thread dispatch. */
internal fun shouldDispatchSnapshot(
    capturedPlaybackGen: Long,
    currentPlaybackGen: Long,
    destroyed: Boolean,
    onlyIfGenerating: Boolean,
    currentState: String,
    capturedPrebufferGen: Long? = null,
    currentPrebufferGen: Long? = null,
    eventSeq: Long? = null,
    lastDispatchedSeq: Long = 0L,
): Boolean {
    if (onlyIfGenerating && currentState != "generating") return false
    if (destroyed || capturedPlaybackGen != currentPlaybackGen) return false
    if (capturedPrebufferGen != null && capturedPrebufferGen != currentPrebufferGen) return false
    if (eventSeq != null && eventSeq <= lastDispatchedSeq) return false
    return true
}

/** R3 P2-1: Execute crossfade state update and track.play() together under the caller's lock. */
internal inline fun startCrossfadeTrackIfAllowed(
    lock: Any,
    canStart: () -> Boolean,
    onStart: () -> Unit,
): Boolean = synchronized(lock) {
    if (canStart()) {
        onStart()
        true
    } else {
        false
    }
}

/** P1-5: Preserve paused state if pause was requested before or during crossfade handoff. */
internal fun shouldResumeOnCrossfade(pauseSignal: PauseCrossfadeSignal, currentState: String): Boolean =
    !pauseSignal.paused && currentState != "paused"

/**
 * Adaptive start-of-playback buffer watermark gate for streaming stereo music.
 * Single-window non-rolling requests (`<= singleWindowMaxMs`) model discrete
 * stride-96 output blocks (after the 104-frame / 4,160 ms first block) and full
 * 128-frame final-block decode cost so AudioTrack never underruns. Multi-window
 * requests and rolling continuations (variable leading trim) wait for EOF.
 */
internal class StreamingStartGate(
    private val estimatedDurationMs: Long,
    private val hasRollingReference: Boolean = false,
    private val singleWindowMaxMs: Long = DEFAULT_SINGLE_WINDOW_MAX_MS,
    private val streamStartMs: Long = 0L,
) {
    private var opened = false
    private var firstBlockLatched = false
    private var firstBlockEndMs = 0L
    private var firstBlockAudioMs = 0L
    private var initialRawBlockMsLatched = false
    private var initialRawBlockMs = 0.0
    @Volatile private var npuActiveStartMs: Long = 0L

    val isOpened: Boolean
        get() = opened

    fun onNpuActive(nowMs: Long) {
        if (npuActiveStartMs <= 0L && nowMs > 0L) {
            npuActiveStartMs = nowMs
        }
    }

    fun onReadResult(
        readStartMs: Long,
        readEndMs: Long,
        appendedTotalMs: Long,
        eof: Boolean,
        npuReleased: Boolean = true,
    ): Boolean {
        if (opened) return false

        if (eof && appendedTotalMs > 0L) {
            opened = true
            return true
        }
        if (appendedTotalMs <= 0L) {
            return false
        }
        if (hasRollingReference || estimatedDurationMs > singleWindowMaxMs) {
            return false
        }

        if (!firstBlockLatched) {
            if (appendedTotalMs >= FIRST_BLOCK_LATCH_MS) {
                firstBlockLatched = true
                firstBlockEndMs = readEndMs
                firstBlockAudioMs = appendedTotalMs
            }
            return false
        }

        val postFirstAudioMs = appendedTotalMs - firstBlockAudioMs
        if (postFirstAudioMs < POST_FIRST_MEASURE_MIN_MS) {
            return false
        }

        val elapsedMs = (readEndMs - firstBlockEndMs).coerceAtLeast(0L)
        val decodeRtf = elapsedMs.toDouble() / postFirstAudioMs.toDouble()
        val rawMeasuredBlockMs = decodeRtf * STRIDE_AUDIO_MS
        if (!initialRawBlockMsLatched) {
            initialRawBlockMs = rawMeasuredBlockMs
            initialRawBlockMsLatched = true
        }
        val blockTimeMs = rawMeasuredBlockMs * DECODE_RTF_HEADROOM
        val requiredGpuBufferMs = if (estimatedDurationMs > 0L) {
            val remMs = (estimatedDurationMs - appendedTotalMs).coerceAtLeast(0L)
            val remBlocks = if (remMs == 0L) 0 else ceil(remMs / STRIDE_AUDIO_MS).toInt()
            if (remBlocks == 0) {
                0L
            } else if (decodeRtf <= FAST_DECODE_RTF_THRESHOLD) {
                ceil(blockTimeMs).toLong() + SAFETY_MARGIN_MS
            } else {
                var maxDeficitMs = 0.0
                for (k in 1..remBlocks) {
                    val deficit = k * blockTimeMs - (k - 1) * STRIDE_AUDIO_MS
                    if (deficit > maxDeficitMs) maxDeficitMs = deficit
                }
                ceil(maxDeficitMs).toLong() + SAFETY_MARGIN_MS
            }
        } else if (decodeRtf <= UNKNOWN_FAST_DECODE_RTF_THRESHOLD) {
            ceil(blockTimeMs).toLong() + SAFETY_MARGIN_MS
        } else {
            UNKNOWN_DURATION_BUFFER_MS
        }

        if (!npuReleased) {
            val effectiveWindowStartMs = if (npuActiveStartMs > 0L) npuActiveStartMs else streamStartMs
            if (estimatedDurationMs <= 0L || effectiveWindowStartMs <= 0L || firstBlockEndMs <= effectiveWindowStartMs) {
                return false
            }
            // Subtract latched same-window initialRawBlockMs once so later cross-window
            // NPU stalls never shrink estWindowNpuMs.
            val window1ReadyMs = firstBlockEndMs.toDouble() - initialRawBlockMs
            val estWindowNpuMs = (window1ReadyMs - effectiveWindowStartMs.toDouble()).coerceAtLeast(0.0)
            val totalFrames = ceil(estimatedDurationMs.toDouble() / FRAME_MS).toInt()
            if (totalFrames <= 0) {
                return false
            }

            // Exact discrete 256f multi-window schedule:
            // end_1 = min(256, totalFrames), end_w = min(end_{w-1} - 32 + 256, totalFrames),
            // finalized_w = if (isFinal) totalFrames else end_w - 16.
            val windowFinalized = ArrayList<Int>()
            val windowReadyMs = ArrayList<Double>()
            var end = 0
            var w = 0
            while (end < totalFrames) {
                end = if (w == 0) {
                    minOf(WINDOW_FRAMES, totalFrames)
                } else {
                    minOf(end - WINDOW_OVERLAP + WINDOW_FRAMES, totalFrames)
                }
                val isFinal = (end == totalFrames)
                windowFinalized.add(if (isFinal) totalFrames else (end - WINDOW_LOCK_MARGIN).coerceAtLeast(0))
                windowReadyMs.add(window1ReadyMs + w * estWindowNpuMs)
                w++
            }

            // Exact discrete StreamingLatentDecoder blocks (audio.rs:156-160):
            // block k >= 1 needs 128 + (k - 1) * 96 finalized frames and delivers
            // min(estimatedDurationMs, 4_160L + (k - 1) * 3_840L); final padded block
            // unlocks on the final window and delivers estimatedDurationMs.
            val targetDurationMs = estimatedDurationMs.toDouble()
            val allWindowsDoneIdx = windowFinalized.lastIndex
            var gpuFreeMs = readEndMs.toDouble()
            var deliveredAudioMs = appendedTotalMs.toDouble()
            var blockIdx = 1
            while (deliveredAudioMs < targetDurationMs) {
                val nonFinalAudioMs = minOf(
                    targetDurationMs,
                    FIRST_BLOCK_AUDIO_MS + (blockIdx - 1) * STRIDE_AUDIO_MS,
                )
                val needFrames = DECODER_CHUNK_FRAMES + (blockIdx - 1) * DECODER_STRIDE_FRAMES
                val unlockWinIdx = windowFinalized.indexOfFirst { it >= needFrames }
                val isFinalBlock = unlockWinIdx < 0 || needFrames >= totalFrames
                val blockAudioAfterMs = if (isFinalBlock) targetDurationMs else nonFinalAudioMs
                if (blockAudioAfterMs <= deliveredAudioMs) {
                    blockIdx++
                    continue
                }
                val readyMs = if (unlockWinIdx >= 0) {
                    windowReadyMs[unlockWinIdx]
                } else {
                    windowReadyMs[allWindowsDoneIdx]
                }
                gpuFreeMs = maxOf(gpuFreeMs, readyMs) + blockTimeMs
                if ((gpuFreeMs - readEndMs.toDouble()) + SAFETY_MARGIN_MS > deliveredAudioMs) {
                    return false
                }
                deliveredAudioMs = blockAudioAfterMs
                blockIdx++
            }
            opened = true
            return true
        }

        if (appendedTotalMs >= requiredGpuBufferMs) {
            opened = true
            return true
        }
        return false
    }

    companion object {
        const val DEFAULT_SINGLE_WINDOW_MAX_MS = 30_720L
        const val SINGLE_WINDOW_MAX_MS = DEFAULT_SINGLE_WINDOW_MAX_MS
        const val FIRST_BLOCK_LATCH_MS = 4_000L
        const val FIRST_BLOCK_AUDIO_MS = 4_160.0
        const val STRIDE_AUDIO_MS = 3_840.0
        const val FRAME_MS = 40.0
        const val WINDOW_FRAMES = 256
        const val WINDOW_OVERLAP = 32
        const val WINDOW_LOCK_MARGIN = 16
        const val DECODER_CHUNK_FRAMES = 128
        const val DECODER_STRIDE_FRAMES = 96
        const val POST_FIRST_MEASURE_MIN_MS = 3_800L
        const val FAST_DECODE_RTF_THRESHOLD = 0.85
        const val UNKNOWN_FAST_DECODE_RTF_THRESHOLD = 0.90
        const val DECODE_RTF_HEADROOM = 1.15
        const val SAFETY_MARGIN_MS = 1_500L
        const val UNKNOWN_DURATION_BUFFER_MS = 16_000L
    }
}

/**
 * Thread-safe streaming PCM16 stereo queue enabling immediate playback on chunk #1.
 * P1-3: [pollOrStatus] checks available bytes and EOF/error/cancelled atomically under
 * the same lock so a final tail chunk appended before `markEof()` can never be skipped.
 */
internal class StreamingMusicSegment(
    val segmentId: String,
    val presetId: String,
    val seed: Long,
    val estimatedDurationMs: Long = 0L,
    val hasRollingReference: Boolean = false,
) {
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
            notEmpty.signalAll()
            wasEmpty
        }
    }

    fun markEof() = lock.withLock {
        if (!eof && !cancelled && !error) {
            eof = true
            notEmpty.signalAll()
        }
    }

    fun markError(code: String? = null) = lock.withLock {
        if (!error && !cancelled) {
            error = true
            errorCode = code
            notEmpty.signalAll()
        }
    }

    fun cancel() = lock.withLock {
        cancelled = true
        chunks.clear()
        headOffset = 0
        available = 0
        notEmpty.signalAll()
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
)

private fun writeAllStreaming(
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
                        val n = seg.readFrame(readBuf, 0, alignedStep) { !isCurrent() }
                        when {
                            n > 0 -> if (!appendToTail(readBuf, n)) {
                                return StreamingLoopOutcome(null, 0, true, null)
                            }
                            n == StreamingMusicSegment.READ_EOF -> eofReached = true
                            n == StreamingMusicSegment.READ_ERROR -> {
                                streamErr = seg.errorCode() ?: "MUSIC_READ_FAILED"
                                break
                            }
                            else -> break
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
    return StreamingLoopOutcome(null, 0, false, streamErr)
}

/**
 * P1-4 / R2 P1-2: Runs foreground streaming producer guaranteeing terminal `markError()`,
 * paused-consumer wakeup, and error-state emission on any thrown exception or error
 * (both before and after chunk #1).
 */
internal fun runForegroundProducer(
    seg: StreamingMusicSegment,
    isCurrent: () -> Boolean,
    produce: () -> String?,
    onEof: () -> Unit,
    onError: (errCode: String) -> Unit,
) {
    val errCode = try {
        produce()
    } catch (t: Throwable) {
        "MUSIC_PRODUCER_FAILED:${t::class.simpleName ?: "Throwable"}"
    }
    if (!isCurrent()) {
        seg.cancel()
        return
    }
    if (!seg.hasFirstChunk) {
        val code = errCode ?: "EMPTY_AUDIO"
        seg.markError(code)
        onError(code)
        return
    }
    if (errCode != null) {
        seg.markError(errCode)
        // R2 P1-2: Wake paused playLoop immediately and enter terminal error state.
        onError(errCode)
    } else {
        seg.markEof()
        onEof()
    }
}

/**
 * P1-6 / R2 P1-4: Pure helper ensuring fatal playback failure invalidates playback
 * generation (so stale workers/pollers die immediately), wakes paused playLoop,
 * cancels foreground producer, and cancels/invalidates any active or queued prebuffer.
 */
internal fun abortPlaybackFailureState(
    activeToken: NativeCancelTokenSlot,
    prebufferToken: NativeCancelTokenSlot,
    streamingSeg: StreamingMusicSegment?,
    genGuard: MusicGenerationGuard,
    pauseSignal: PauseCrossfadeSignal,
): Long {
    val errorGen = genGuard.invalidateAll()
    pauseSignal.reset()
    activeToken.cancel()
    streamingSeg?.cancel()
    prebufferToken.cancel()
    return errorGen
}

/**
 * Tracks whether this player's background prebuffer currently holds the NPU
 * permit so a foreground `startSegment()` can wait for its own cancelled
 * prebuffer to finish unwinding native open/init without tripping the
 * external-caller 1,500 ms `NPU_BUSY` timeout.
 */
internal class PrebufferNpuHandoff(
    private val maxWaitMs: Long = DEFAULT_MAX_WAIT_MS,
) {
    private val lock = Object()
    @Volatile private var holdingCount = 0

    val isHolding: Boolean
        get() = holdingCount > 0

    fun markAcquired() = synchronized(lock) {
        holdingCount++
    }

    fun markReleased() = synchronized(lock) {
        if (holdingCount > 0) {
            holdingCount--
        }
        if (holdingCount == 0) {
            lock.notifyAll()
        }
    }

    fun wakeAll() = synchronized(lock) {
        lock.notifyAll()
    }

    /**
     * Waits until the cancelled background prebuffer releases the NPU permit,
     * [isStale] becomes `true`, or [maxWaitMs] elapses. Returns `true` if the
     * permit was released before timeout/stale.
     */
    fun awaitRelease(isStale: () -> Boolean): Boolean {
        if (holdingCount == 0) return true
        val deadline = System.nanoTime() + TimeUnit.MILLISECONDS.toNanos(maxWaitMs)
        synchronized(lock) {
            while (holdingCount > 0 && !isStale()) {
                val leftNs = deadline - System.nanoTime()
                if (leftNs <= 0L) return false
                val waitMs = minOf(TimeUnit.NANOSECONDS.toMillis(leftNs).coerceAtLeast(1L), 25L)
                try {
                    lock.wait(waitMs)
                } catch (_: InterruptedException) {
                    Thread.currentThread().interrupt()
                    return holdingCount == 0
                }
            }
            return holdingCount == 0
        }
    }

    companion object {
        const val DEFAULT_MAX_WAIT_MS = 20_000L
    }
}

/**
 * Atomically verifies playback generation and streaming segment identity under [lock]
 * before retiring the foreground producer, preventing a stale playLoop handoff from
 * cancelling a newer `startSegment(C)`.
 */
internal fun retireForegroundProducerIfCurrent(
    lock: Any,
    genGuard: MusicGenerationGuard,
    producerGen: java.util.concurrent.atomic.AtomicLong,
    expectedPlayGen: Long,
    expectedSeg: StreamingMusicSegment,
    currentSeg: () -> StreamingMusicSegment?,
    clearCurrentSeg: () -> Unit,
    activeToken: NativeCancelTokenSlot,
    cancelSeg: Boolean = true,
): Boolean = synchronized(lock) {
    if (!genGuard.isPlaybackCurrent(expectedPlayGen) || currentSeg() !== expectedSeg) {
        return@synchronized false
    }
    producerGen.incrementAndGet()
    activeToken.cancel()
    clearCurrentSeg()
    if (cancelSeg) {
        expectedSeg.cancel()
    }
    true
}

/**
 * Evaluates whether a background prebuffer should be rejected after cooldown due to
 * thermal escalation relative to the current foreground playback state and position.
 */
internal fun prebufferThermalRejectionReason(
    allowPrebuffer: Boolean,
    levelName: String,
    playerState: String,
    positionMs: Long,
    durationMs: Long,
): String? {
    if (!allowPrebuffer) return "thermal_critical"
    if (playerState == "generating" && levelName != "normal") {
        return "thermal_$levelName"
    }
    if (playerState == "playing" && durationMs > 0L) {
        if (levelName == "moderate" && positionMs * 100L < durationMs * 50L) {
            return "thermal_moderate"
        }
        if (levelName == "severe" && positionMs * 100L < durationMs * 70L) {
            return "thermal_severe"
        }
    }
    return null
}

internal sealed class StreamingExitAction {
    data class HandOffToBuffered(val segment: BufferedMusicSegment) : StreamingExitAction()
    data class HandOffToStreaming(val handle: StreamProducerHandle) : StreamingExitAction()
    data class AbortError(val errorCode: String) : StreamingExitAction()
    object EmitIdle : StreamingExitAction()
    object ExitSilent : StreamingExitAction()
}

/**
 * Atomically resolves `playStreamingLoop` exit under [lock].
 * A confirmed manual `crossfadeToNext()` handoff (`isCrossfadeRequested && bufferedNext != null`)
 * or promoted streaming prebuffer handoff always takes precedence over a racing error/cancellation
 * from the retiring streaming segment A so segment B is never dropped.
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

/**
 * Waits for this player's cancelled background prebuffer to release the NPU permit
 * before entering [PlaybackAdmission.npu]. Distinguishes internal handoff timeout
 * (`"PREBUFFER_HANDOFF_TIMEOUT"`) from external-caller `"NPU_BUSY"`.
 */
internal inline fun <T> runAfterPrebufferHandoff(
    handoff: PrebufferNpuHandoff,
    noinline isStale: () -> Boolean,
    onStale: () -> T,
    onHandoffTimeout: (errorCode: String) -> T,
    block: () -> T,
): T {
    val released = handoff.awaitRelease(isStale)
    if (isStale()) return onStale()
    if (!released) return onHandoffTimeout("PREBUFFER_HANDOFF_TIMEOUT")
    return block()
}

/**
 * One-shot detector for `BELLBIRD_MUSIC_FLAG_NPU_RELEASED` (`1L`) shared across
 * concurrent poller and read-loop observers so early NPU permit release and
 * `npuReleased` snapshot notifications fire strictly once per stream.
 */
internal class NpuReleaseSignal(
    private val flagMask: Long = 1L,
) {
    private val signaled = AtomicBoolean(false)

    val isSignaled: Boolean
        get() = signaled.get()

    fun checkFlags(flags: Long, onReleased: () -> Unit): Boolean {
        if ((flags and flagMask) == 0L) return false
        if (!signaled.compareAndSet(false, true)) return false
        onReleased()
        return true
    }

    fun checkProgress(prog: LongArray, onReleased: () -> Unit): Boolean {
        if (prog.size < 5) return false
        return checkFlags(prog[4], onReleased)
    }
}

internal data class MusicReadResult(
    val status: Int,
    val bytesRead: Int,
    val eof: Boolean,
    val readStartMs: Long,
    val readEndMs: Long,
)

internal sealed class MusicStreamLoopResult {
    object Completed : MusicStreamLoopResult()
    object Aborted : MusicStreamLoopResult()
    data class Failed(val errorCode: String) : MusicStreamLoopResult()
}

/**
 * Pure-JVM pull loop driving a native music stream.
 * Checks [npuReleaseSignal] after every successful read while not yet signaled so
 * `NPU_RELEASED` is observed immediately even if the periodic poller stopped on
 * first chunk or missed the transition on a fast / multi-window stream.
 */
internal fun runMusicStreamLoop(
    npuReleaseSignal: NpuReleaseSignal,
    readProgress: LongArray,
    statusOk: Int,
    statusCancelled: Int,
    isStale: () -> Boolean,
    readOnce: () -> MusicReadResult,
    pollProgress: (LongArray) -> Int,
    onNpuReleased: () -> Unit,
    onChunk: (bytesRead: Int, readStartMs: Long, readEndMs: Long, eof: Boolean) -> Unit,
    onEof: (readStartMs: Long, readEndMs: Long) -> Unit,
    onError: (errorCode: String) -> Unit,
): MusicStreamLoopResult {
    var reachedEof = false
    while (!isStale()) {
        val r = readOnce()
        if (isStale()) {
            return MusicStreamLoopResult.Aborted
        }
        if (r.status != statusOk) {
            val err = if (r.status == statusCancelled) {
                "MUSIC_CANCELLED"
            } else {
                "MUSIC_READ_FAILED:${r.status}"
            }
            onError(err)
            return MusicStreamLoopResult.Failed(err)
        }
        if (!npuReleaseSignal.isSignaled && pollProgress(readProgress) == statusOk) {
            npuReleaseSignal.checkProgress(readProgress, onNpuReleased)
        }
        if (r.bytesRead > 0) {
            onChunk(r.bytesRead, r.readStartMs, r.readEndMs, r.eof)
        } else if (r.eof) {
            onEof(r.readStartMs, r.readEndMs)
        }
        if (isStale()) {
            return MusicStreamLoopResult.Aborted
        }
        if (r.eof) {
            reachedEof = true
            break
        }
    }
    return if (reachedEof && !isStale()) {
        MusicStreamLoopResult.Completed
    } else {
        MusicStreamLoopResult.Aborted
    }
}

/**
 * Nested RAII cleanup ensuring a throw while cancelling the poller or freeing
 * the stream handle still detaches and frees the native cancel token under [tokenLock].
 */
internal fun cleanupMusicStreamSlots(
    cancelPoller: () -> Unit,
    streamSlot: ActiveStreamSlot,
    tokenSlot: NativeCancelTokenSlot,
    tokenLock: Any,
) {
    try {
        try {
            cancelPoller()
        } finally {
            streamSlot.detachAndFree()
        }
    } finally {
        synchronized(tokenLock) {
            tokenSlot.detachAndFree()
        }
    }
}

/**
 * Tracks whether this specific background prebuffer invocation actually called
 * [PrebufferNpuHandoff.markAcquired] so a cancelled/timed-out invocation that never
 * acquired the permit never decrements a replacement prebuffer's hold count.
 */
internal class ScopedPrebufferHandoffHold(
    private val handoff: PrebufferNpuHandoff,
    private val enabled: Boolean,
) {
    private val acquired = AtomicBoolean(false)

    fun acquire() {
        if (enabled && acquired.compareAndSet(false, true)) {
            handoff.markAcquired()
        }
    }

    fun releaseIfAcquired() {
        if (acquired.compareAndSet(true, false)) {
            handoff.markReleased()
        }
    }
}

/** R2 P1-4: Wrap write invocation converting thrown exceptions into fatal error code `-1`. */
internal fun writeAudioSafely(
    writeBlock: () -> Int,
    onException: (errCode: String) -> Unit,
): Int = try {
    writeBlock()
} catch (t: Throwable) {
    onException("AUDIO_WRITE_EXCEPTION:${t::class.simpleName ?: "Throwable"}")
    -1
}
