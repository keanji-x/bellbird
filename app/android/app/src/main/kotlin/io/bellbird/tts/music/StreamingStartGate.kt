package io.bellbird.tts.music

import io.bellbird.tts.engine.StrictJsonParser
import kotlin.math.ceil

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
 * Pure-JVM coordinator encapsulating [StreamingStartGate] locking and atomic
 * `(lastReadStartMs, lastReadEndMs, lastAppendedDurationMs)` tracking so
 * foreground streaming and background prebuffer share one exact implementation.
 */
internal class StartGateCoordinator(
    estimatedDurationMs: Long,
    hasRollingReference: Boolean = false,
    singleWindowMaxMs: Long = StreamingStartGate.DEFAULT_SINGLE_WINDOW_MAX_MS,
    streamStartMs: Long = 0L,
    private val nowMs: () -> Long = { 0L },
) {
    private val lock = Any()
    private val gate = StreamingStartGate(
        estimatedDurationMs = estimatedDurationMs,
        hasRollingReference = hasRollingReference,
        singleWindowMaxMs = singleWindowMaxMs,
        streamStartMs = streamStartMs,
    )
    private var opened = false
    private var npuReleasedLatched = false
    private var lastReadStartMs = 0L
    private var lastReadEndMs = 0L
    private var lastAppendedDurationMs = 0L

    val isOpened: Boolean
        get() = synchronized(lock) { opened }

    fun onNpuActive(activeAtMs: Long) {
        synchronized(lock) { gate.onNpuActive(activeAtMs) }
    }

    /** Records read timing/duration atomically without evaluating the gate. */
    fun recordChunk(
        readStartMs: Long,
        readEndMs: Long,
        appendedTotalMs: Long,
    ) {
        synchronized(lock) {
            lastReadStartMs = readStartMs
            lastReadEndMs = readEndMs
            lastAppendedDurationMs = appendedTotalMs
        }
    }

    /**
     * Atomically records `(readStartMs, readEndMs, appendedTotalMs)` and evaluates
     * [StreamingStartGate]. Returns `true` strictly once when this call opens the gate.
     */
    fun onChunk(
        readStartMs: Long,
        readEndMs: Long,
        appendedTotalMs: Long,
        eof: Boolean,
        npuReleased: Boolean,
        onOpened: () -> Unit = {},
    ): Boolean = synchronized(lock) {
        lastReadStartMs = readStartMs
        lastReadEndMs = readEndMs
        lastAppendedDurationMs = appendedTotalMs
        evaluateLocked(
            readStartMs = readStartMs,
            readEndMs = readEndMs,
            eof = eof,
            npuReleased = npuReleased,
            onOpened = onOpened,
        )
    }

    /**
     * Re-evaluates [StreamingStartGate] on NPU release using the latest atomically
     * latched `(lastReadStartMs, lastReadEndMs, lastAppendedDurationMs)` snapshot.
     * Returns `true` strictly once when this call opens the gate.
     */
    fun onNpuReleased(
        npuReleased: Boolean = true,
        fallbackReadEndMs: Long = nowMs(),
        onOpened: () -> Unit = {},
    ): Boolean = synchronized(lock) {
        val readEnd = if (lastReadEndMs > 0L) lastReadEndMs else fallbackReadEndMs
        evaluateLocked(
            readStartMs = lastReadStartMs,
            readEndMs = readEnd,
            eof = false,
            npuReleased = npuReleased,
            onOpened = onOpened,
        )
    }

    private fun evaluateLocked(
        readStartMs: Long,
        readEndMs: Long,
        eof: Boolean,
        npuReleased: Boolean,
        onOpened: () -> Unit,
    ): Boolean {
        if (npuReleased) npuReleasedLatched = true
        if (opened) return false
        val ok = gate.onReadResult(
            readStartMs = readStartMs,
            readEndMs = readEndMs,
            appendedTotalMs = lastAppendedDurationMs,
            eof = eof,
            npuReleased = npuReleasedLatched,
        )
        if (ok) {
            opened = true
            onOpened()
        }
        return ok
    }
}
