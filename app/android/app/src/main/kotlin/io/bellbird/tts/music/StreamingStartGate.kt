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
 * Pure JVM helper ensuring the top-level JSON object sets `"is_background": <isBackground>`.
 * Splices only the target top-level value span (or inserts before the closing `}`) so all
 * other raw lexemes — including full-range unsigned 64-bit `seed` values such as
 * `18446744073709551615` — are preserved byte-for-byte without `Double` conversion.
 */
internal fun withIsBackgroundFlag(requestJson: String, isBackground: Boolean): String {
    val obj = parseRequestObject(requestJson) ?: return requestJson
    if (obj["is_background"] == isBackground) return requestJson
    val literal = if (isBackground) "true" else "false"
    val scanner = TopLevelObjectSpanScanner(requestJson)
    val matches = scanner.findTopLevelValueSpans("is_background")
    if (matches.isNotEmpty()) {
        val sb = StringBuilder(requestJson)
        // Apply right-to-left so earlier indices remain valid even if duplicate keys exist.
        for (span in matches.asReversed()) {
            sb.replace(span.first, span.last + 1, literal)
        }
        return sb.toString()
    }
    val closeIdx = scanner.closingBraceIndex
    if (closeIdx < 0) return requestJson
    val prefix = if (scanner.hasEntries) "," else ""
    return StringBuilder(requestJson.length + literal.length + 20)
        .append(requestJson, 0, closeIdx)
        .append(prefix)
        .append("\"is_background\":")
        .append(literal)
        .append(requestJson, closeIdx, requestJson.length)
        .toString()
}

private class TopLevelObjectSpanScanner(private val text: String) {
    private var pos = 0
    var closingBraceIndex: Int = -1
        private set
    var hasEntries: Boolean = false
        private set

    fun findTopLevelValueSpans(targetKey: String): List<IntRange> {
        val spans = mutableListOf<IntRange>()
        skipWs()
        if (pos >= text.length || text[pos] != '{') return emptyList()
        pos += 1
        skipWs()
        if (pos < text.length && text[pos] == '}') {
            closingBraceIndex = pos
            return spans
        }
        while (pos < text.length) {
            skipWs()
            if (pos >= text.length || text[pos] != '"') return emptyList()
            val key = parseDecodedString() ?: return emptyList()
            hasEntries = true
            skipWs()
            if (pos >= text.length || text[pos] != ':') return emptyList()
            pos += 1
            skipWs()
            val valStart = pos
            if (!skipValue()) return emptyList()
            val valEnd = pos - 1
            if (key == targetKey && valEnd >= valStart) {
                spans.add(valStart..valEnd)
            }
            skipWs()
            if (pos >= text.length) return emptyList()
            when (text[pos]) {
                ',' -> pos += 1
                '}' -> {
                    closingBraceIndex = pos
                    return spans
                }
                else -> return emptyList()
            }
        }
        return emptyList()
    }

    private fun skipWs() {
        while (pos < text.length) {
            when (text[pos]) {
                ' ', '\t', '\n', '\r' -> pos += 1
                else -> return
            }
        }
    }

    private fun parseDecodedString(): String? {
        if (pos >= text.length || text[pos] != '"') return null
        pos += 1
        val sb = StringBuilder()
        while (pos < text.length) {
            val ch = text[pos++]
            when (ch) {
                '"' -> return sb.toString()
                '\\' -> {
                    if (pos >= text.length) return null
                    when (val esc = text[pos++]) {
                        '"', '\\', '/' -> sb.append(esc)
                        'b' -> sb.append('\b')
                        'f' -> sb.append('\u000c')
                        'n' -> sb.append('\n')
                        'r' -> sb.append('\r')
                        't' -> sb.append('\t')
                        'u' -> {
                            if (pos + 4 > text.length) return null
                            val hex = text.substring(pos, pos + 4)
                            val code = hex.toIntOrNull(16) ?: return null
                            sb.append(code.toChar())
                            pos += 4
                        }
                        else -> return null
                    }
                }
                else -> sb.append(ch)
            }
        }
        return null
    }

    private fun skipString(): Boolean {
        if (pos >= text.length || text[pos] != '"') return false
        pos += 1
        while (pos < text.length) {
            val ch = text[pos++]
            if (ch == '"') return true
            if (ch == '\\') {
                if (pos >= text.length) return false
                val esc = text[pos++]
                if (esc == 'u') {
                    if (pos + 4 > text.length) return false
                    pos += 4
                }
            }
        }
        return false
    }

    private fun skipValue(): Boolean {
        if (pos >= text.length) return false
        return when (text[pos]) {
            '"' -> skipString()
            '{' -> skipContainer('{', '}')
            '[' -> skipContainer('[', ']')
            't' -> skipLiteral("true")
            'f' -> skipLiteral("false")
            'n' -> skipLiteral("null")
            '-', in '0'..'9' -> skipNumber()
            else -> false
        }
    }

    private fun skipContainer(open: Char, close: Char): Boolean {
        if (pos >= text.length || text[pos] != open) return false
        pos += 1
        var depth = 1
        while (pos < text.length && depth > 0) {
            when (text[pos]) {
                '"' -> if (!skipString()) return false
                open -> {
                    depth += 1
                    pos += 1
                }
                close -> {
                    depth -= 1
                    pos += 1
                }
                else -> pos += 1
            }
        }
        return depth == 0
    }

    private fun skipLiteral(literal: String): Boolean {
        if (!text.startsWith(literal, pos)) return false
        pos += literal.length
        return true
    }

    private fun skipNumber(): Boolean {
        val start = pos
        while (pos < text.length) {
            val ch = text[pos]
            if (ch in '0'..'9' || ch == '-' || ch == '+' || ch == '.' || ch == 'e' || ch == 'E') {
                pos += 1
            } else {
                break
            }
        }
        return pos > start
    }
}

/**
 * Returns true strictly when native progress reports active LM token composition
 * (excluding `encoding_text` / prefill at stage 0, pre-token sentinel current=0,
 * and late `rendering_flow` / `decoding_audio` stages so window timing is never
 * polluted by cold text encode/prefill or underestimated by skipping LM).
 */
internal fun isLmActiveProgress(stageCode: Long, stageCurrent: Long): Boolean =
    stageCode == 1L && stageCurrent > 0L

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
    private class MultiWindowSchedule(
        val totalFrames: Int,
        val windowCount: Int,
        val blockUnlockWin: IntArray,
        val blockAudioAfterMs: DoubleArray,
    )

    private var opened = false
    private var firstBlockLatched = false
    private var firstBlockEndMs = 0L
    private var firstBlockAudioMs = 0L
    private var initialRawBlockMsLatched = false
    private var initialRawBlockMs = 0.0
    @Volatile private var npuActiveStartMs: Long = 0L

    // Exact multi-window block observer preventing cross-window NPU idle gaps
    // from polluting GPU block decode rate while catching real same-window
    // GPU slowdowns and cross-window NPU slowdowns.
    private var schedule: MultiWindowSchedule? = null
    private var nextObservedBlockIdx = 0
    private var lastObservedBlockEndMs = 0L
    private var lastObservedBlockWinIdx = -1
    private var maxSameWindowBlockMs = -1.0
    private var prevWindowReadyMs = -1.0
    private var maxObservedWinNpuMs = -1.0
    private var latestObservedWinIdx = -1
    private var latestObservedWinReadyMs = -1.0

    val isOpened: Boolean
        get() = opened

    fun onNpuActive(nowMs: Long) {
        if (npuActiveStartMs <= 0L && nowMs > 0L) {
            npuActiveStartMs = nowMs
        }
    }

    private fun ensureSchedule(): MultiWindowSchedule? {
        schedule?.let { return it }
        if (estimatedDurationMs <= 0L) return null
        val totalFrames = ceil(estimatedDurationMs.toDouble() / FRAME_MS).toInt()
        if (totalFrames <= 0) return null

        // Exact discrete 256f multi-window schedule:
        // end_1 = min(256, totalFrames), end_w = min(end_{w-1} - 32 + 256, totalFrames),
        // finalized_w = if (isFinal) totalFrames else end_w - 16.
        val windowFinalized = ArrayList<Int>()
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
            w++
        }

        // Exact discrete StreamingLatentDecoder blocks (audio.rs:156-160):
        // block k >= 0 needs 128 + k * 96 finalized frames and delivers
        // min(estimatedDurationMs, 4_160L + k * 3_840L); final padded block
        // unlocks on the final window and delivers estimatedDurationMs.
        val targetDurationMs = estimatedDurationMs.toDouble()
        val allWindowsDoneIdx = windowFinalized.lastIndex
        val unlockWins = ArrayList<Int>()
        val audioAfter = ArrayList<Double>()
        var prevAudio = 0.0
        var blockIdx = 0
        while (prevAudio < targetDurationMs) {
            val nonFinalAudioMs = minOf(
                targetDurationMs,
                FIRST_BLOCK_AUDIO_MS + blockIdx * STRIDE_AUDIO_MS,
            )
            val needFrames = DECODER_CHUNK_FRAMES + blockIdx * DECODER_STRIDE_FRAMES
            val unlockWinIdx = windowFinalized.indexOfFirst { it >= needFrames }
            val isFinalBlock = unlockWinIdx < 0 || needFrames >= totalFrames
            val blockAudioAfterMs = if (isFinalBlock) targetDurationMs else nonFinalAudioMs
            if (blockAudioAfterMs > prevAudio) {
                unlockWins.add(if (unlockWinIdx >= 0) unlockWinIdx else allWindowsDoneIdx)
                audioAfter.add(blockAudioAfterMs)
                prevAudio = blockAudioAfterMs
            }
            blockIdx++
        }
        return MultiWindowSchedule(
            totalFrames = totalFrames,
            windowCount = windowFinalized.size,
            blockUnlockWin = unlockWins.toIntArray(),
            blockAudioAfterMs = audioAfter.toDoubleArray(),
        ).also { schedule = it }
    }

    private fun observeMultiWindowBlocks(readEndMs: Long, appendedTotalMs: Long) {
        val sched = ensureSchedule() ?: return
        while (nextObservedBlockIdx < sched.blockAudioAfterMs.size &&
            appendedTotalMs.toDouble() >= sched.blockAudioAfterMs[nextObservedBlockIdx]
        ) {
            val bIdx = nextObservedBlockIdx
            val wIdx = sched.blockUnlockWin[bIdx]
            if (bIdx > 0 && wIdx == lastObservedBlockWinIdx) {
                val deltaMs = (readEndMs - lastObservedBlockEndMs).coerceAtLeast(0L).toDouble()
                if (deltaMs > maxSameWindowBlockMs) {
                    maxSameWindowBlockMs = deltaMs
                }
                if (wIdx == 0 && latestObservedWinReadyMs < 0.0 && initialRawBlockMsLatched) {
                    latestObservedWinReadyMs = firstBlockEndMs.toDouble() - initialRawBlockMs
                }
            }
            if (wIdx > lastObservedBlockWinIdx) {
                val blockCost = when {
                    maxSameWindowBlockMs >= 0.0 -> maxSameWindowBlockMs
                    initialRawBlockMsLatched -> initialRawBlockMs
                    else -> -1.0
                }
                if (wIdx == 0) {
                    latestObservedWinIdx = 0
                    latestObservedWinReadyMs = if (blockCost >= 0.0) {
                        readEndMs.toDouble() - blockCost
                    } else {
                        -1.0
                    }
                } else {
                    val estReady = readEndMs.toDouble() - (if (blockCost >= 0.0) blockCost else 0.0)
                    val prevReady = if (latestObservedWinReadyMs >= 0.0) {
                        latestObservedWinReadyMs
                    } else {
                        prevWindowReadyMs
                    }
                    if (prevReady >= 0.0 && wIdx > latestObservedWinIdx && latestObservedWinIdx >= 0) {
                        val deltaPerWin = (estReady - prevReady) / (wIdx - latestObservedWinIdx)
                        if (deltaPerWin > maxObservedWinNpuMs) {
                            maxObservedWinNpuMs = deltaPerWin
                        }
                    }
                    prevWindowReadyMs = estReady
                    latestObservedWinIdx = wIdx
                    latestObservedWinReadyMs = estReady
                }
            }
            lastObservedBlockEndMs = readEndMs
            lastObservedBlockWinIdx = wIdx
            nextObservedBlockIdx++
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
                observeMultiWindowBlocks(readEndMs, appendedTotalMs)
            }
            return false
        }

        val postFirstAudioMs = appendedTotalMs - firstBlockAudioMs
        if (postFirstAudioMs < POST_FIRST_MEASURE_MIN_MS) {
            // Observe any block boundaries crossed by tail slices (e.g. the 160 ms tail
            // completing the 4,160 ms first block) so same-window GPU deltas stay exact.
            observeMultiWindowBlocks(readEndMs, appendedTotalMs)
            return false
        }

        val elapsedMs = (readEndMs - firstBlockEndMs).coerceAtLeast(0L)
        val decodeRtf = elapsedMs.toDouble() / postFirstAudioMs.toDouble()
        val rawMeasuredBlockMs = decodeRtf * STRIDE_AUDIO_MS
        if (!initialRawBlockMsLatched) {
            initialRawBlockMs = rawMeasuredBlockMs
            initialRawBlockMsLatched = true
        }
        observeMultiWindowBlocks(readEndMs, appendedTotalMs)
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
            val sched = ensureSchedule() ?: return false
            // Use pure same-window GPU decode rate when measured so cross-window NPU
            // idle gaps never masquerade as slow Vulkan decoding.
            val pureBlockMs = if (maxSameWindowBlockMs >= 0.0) {
                maxSameWindowBlockMs
            } else {
                initialRawBlockMs
            }
            val mwBlockTimeMs = pureBlockMs * DECODE_RTF_HEADROOM
            // Subtract latched same-window initialRawBlockMs once so later cross-window
            // NPU stalls never shrink estWindowNpuMs.
            val window1ReadyMs = firstBlockEndMs.toDouble() - initialRawBlockMs
            val estWin0NpuMs = (window1ReadyMs - effectiveWindowStartMs.toDouble()).coerceAtLeast(0.0)
            val estWindowNpuMs = maxOf(estWin0NpuMs, maxObservedWinNpuMs)
            val anchorWinIdx = if (latestObservedWinIdx > 0 && latestObservedWinReadyMs >= 0.0) {
                latestObservedWinIdx
            } else {
                0
            }
            val anchorReadyMs = if (anchorWinIdx > 0) latestObservedWinReadyMs else window1ReadyMs

            val windowReadyMs = DoubleArray(sched.windowCount) { w ->
                when {
                    w <= 0 -> window1ReadyMs
                    w < anchorWinIdx -> anchorReadyMs
                    else -> anchorReadyMs + (w - anchorWinIdx) * estWindowNpuMs
                }
            }

            // Simulate exact remaining discrete blocks against projected window readiness.
            var gpuFreeMs = readEndMs.toDouble()
            var deliveredAudioMs = appendedTotalMs.toDouble()
            for (bIdx in sched.blockAudioAfterMs.indices) {
                val blockAudioAfterMs = sched.blockAudioAfterMs[bIdx]
                if (blockAudioAfterMs <= deliveredAudioMs) {
                    continue
                }
                val readyMs = windowReadyMs[sched.blockUnlockWin[bIdx]]
                gpuFreeMs = maxOf(gpuFreeMs, readyMs) + mwBlockTimeMs
                if ((gpuFreeMs - readEndMs.toDouble()) + SAFETY_MARGIN_MS > deliveredAudioMs) {
                    return false
                }
                deliveredAudioMs = blockAudioAfterMs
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
