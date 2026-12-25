package io.bellbird.tts.music

import io.bellbird.tts.engine.StrictJsonParser
import java.util.Locale
import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.roundToLong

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

private const val DEFAULT_RADIO_SEGMENT_SECS = 28.16
private const val DEFAULT_RADIO_DURATION_EPS = 1e-6
private const val ALIGNED_NPU_SEGMENT_MS = 29_440L
private const val MIN_CLAMP_DURATION_MS = 2_000L

private fun formatDurationSecs(durationMs: Long): String {
    val secs = durationMs / 1000L
    val ms = durationMs % 1000L
    if (ms == 0L) return "$secs.0"
    val frac = String.format(Locale.US, "%03d", ms).trimEnd('0')
    return "$secs.$frac"
}

/**
 * Strictly aligns or safely clamps music request durations, preserving all other raw JSON lexemes
 * byte-for-byte via [TopLevelObjectSpanScanner].
 *
 * Allows two safe rewrites:
 * - Default radio upgrade: `resolvedDurationMs == 29_440L` when `duration_secs` equals `28.16`
 *   (within `1e-6`) -> `"29.44"`.
 * - Capacity-safe downward clamp: `resolvedDurationMs in 2_000L until parsedMs` ->
 *   `formatDurationSecs(resolvedDurationMs)`.
 *
 * Fails closed (returns `requestJson to parseEstimatedDurationMs(requestJson)` untouched) on
 * `0L`, any non-default upward expansion (`resolvedDurationMs > parsedMs`), malformed JSON,
 * duplicate keys, 0 or >1 top-level `"duration_secs"` keys, or non-numeric values.
 */
internal fun resolveAlignedRequestDuration(
    requestJson: String,
    resolvedDurationMs: Long,
): Pair<String, Long> {
    val parsedMs = parseEstimatedDurationMs(requestJson)
    if (resolvedDurationMs <= 0L || parsedMs <= 0L) {
        return requestJson to parsedMs
    }
    val strictObj = runCatching {
        StrictJsonParser(
            requestJson,
            allowDuplicateKeys = false,
            maxDepth = 32,
            overflowIntToDouble = true,
            countContainerDepthOnly = true,
        ).parseRootObject()
    }.getOrNull() ?: return requestJson to parsedMs
    val raw = strictObj["duration_secs"]
    if (raw !is Number) {
        return requestJson to parsedMs
    }
    val dur = raw.toDouble()
    if (!dur.isFinite() || dur <= 0.0) {
        return requestJson to parsedMs
    }
    val maxDurRaw = strictObj["max_duration_secs"]
    val allowsDefaultUpgrade = when {
        !strictObj.containsKey("max_duration_secs") -> true
        maxDurRaw is Number -> {
            val maxDur = maxDurRaw.toDouble()
            maxDur.isFinite() && maxDur >= 29.44
        }
        else -> false
    }
    val isDefaultUpgrade = resolvedDurationMs == ALIGNED_NPU_SEGMENT_MS &&
        abs(dur - DEFAULT_RADIO_SEGMENT_SECS) <= DEFAULT_RADIO_DURATION_EPS &&
        allowsDefaultUpgrade
    val isDownwardClamp = resolvedDurationMs in MIN_CLAMP_DURATION_MS until parsedMs
    if (!isDefaultUpgrade && !isDownwardClamp) {
        return requestJson to parsedMs
    }
    val matches = TopLevelObjectSpanScanner(requestJson).findTopLevelValueSpans("duration_secs")
    if (matches.size != 1) {
        return requestJson to parsedMs
    }
    val targetLiteral = formatDurationSecs(resolvedDurationMs)
    val spansToRewrite = mutableListOf(matches[0])
    if (isDownwardClamp && strictObj.containsKey("max_duration_secs")) {
        if (maxDurRaw !is Number) {
            return requestJson to parsedMs
        }
        val maxVal = maxDurRaw.toDouble()
        if (!maxVal.isFinite()) {
            return requestJson to parsedMs
        }
        if (maxVal > resolvedDurationMs / 1000.0) {
            val maxSpans = TopLevelObjectSpanScanner(requestJson).findTopLevelValueSpans("max_duration_secs")
            if (maxSpans.size != 1) {
                return requestJson to parsedMs
            }
            spansToRewrite.add(maxSpans[0])
        }
    }
    val sb = StringBuilder(requestJson)
    for (span in spansToRewrite.sortedByDescending { it.first }) {
        sb.replace(span.first, span.last + 1, targetLiteral)
    }
    return sb.toString() to resolvedDurationMs
}

private const val MAX_REQUEST_DURATION_SECS = 120.0

/**
 * Parses top-level `"max_duration_secs"` to compute the conservative duration budget
 * for [StreamingStartGate]. Fails closed to [alignedDurationMs] when [wasClampedDown] is
 * true, [alignedDurationMs] <= 0, or the JSON field is absent/malformed/duplicate/invalid.
 */
internal fun parseStartGateBudgetDurationMs(
    requestJson: String,
    alignedDurationMs: Long,
    wasClampedDown: Boolean,
    maxCapMs: Long = 0L,
): Long {
    if (wasClampedDown || alignedDurationMs <= 0L) {
        return alignedDurationMs
    }
    val strictObj = runCatching {
        StrictJsonParser(
            requestJson,
            allowDuplicateKeys = false,
            maxDepth = 32,
            overflowIntToDouble = true,
            countContainerDepthOnly = true,
        ).parseRootObject()
    }.getOrNull() ?: return alignedDurationMs
    val raw = strictObj["max_duration_secs"] ?: return alignedDurationMs
    if (raw !is Number) {
        return alignedDurationMs
    }
    val secs = raw.toDouble()
    if (!secs.isFinite() || secs > MAX_REQUEST_DURATION_SECS || secs <= alignedDurationMs / 1000.0) {
        return alignedDurationMs
    }
    val rawMs = (secs * 1000.0).roundToLong()
    val capped = if (maxCapMs > 0L) minOf(rawMs, maxCapMs) else rawMs
    return maxOf(capped, alignedDurationMs)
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
    private val decoderChunkFrames: Int = DECODER_CHUNK_FRAMES,
    private val autoDetectChunk256: Boolean = false,
    private val usesNpuDecoder: Boolean = false,
) {
    private class MultiWindowSchedule(
        val totalFrames: Int,
        val windowCount: Int,
        val windowEnds: IntArray,
        val blockUnlockWin: IntArray,
        val blockAudioAfterMs: DoubleArray,
    )

    private var activeChunkFrames: Int = when {
        autoDetectChunk256 -> 0 // undecided until explicit flag or first burst confirms 128f vs 256f
        decoderChunkFrames == DECODER_CHUNK_FRAMES_256 -> DECODER_CHUNK_FRAMES_256
        else -> DECODER_CHUNK_FRAMES
    }
    private var decoderModeExplicit: Boolean = !autoDetectChunk256
    private var probeStartMs: Long = 0L
    private var probeAudioMs: Long = 0L
    private var npuReleasedAtMs: Long = 0L
    private var chunk0StartMs: Long = 0L
    private var lastPreUnlockObservedMs: Long = 0L
    private var sawPostUnlockProgress: Boolean = false

    private var opened = false
    private var firstBlockLatched = false
    private var firstBlockEndMs = 0L
    private var firstBlockAudioMs = 0L
    private var initialRawBlockMsLatched = false
    private var initialRawBlockMs = 0.0
    @Volatile private var npuActiveStartMs: Long = 0L

    private val is256Mode: Boolean
        get() = activeChunkFrames == DECODER_CHUNK_FRAMES_256
    private val effChunkFrames: Int
        get() = if (is256Mode) DECODER_CHUNK_FRAMES_256 else DECODER_CHUNK_FRAMES
    private val effStrideFrames: Int
        get() = if (is256Mode) DECODER_STRIDE_FRAMES_256 else DECODER_STRIDE_FRAMES
    private val effFirstBlockAudioMs: Double
        get() = if (is256Mode) FIRST_BLOCK_AUDIO_MS_256 else FIRST_BLOCK_AUDIO_MS
    private val effStrideAudioMs: Double
        get() = if (is256Mode) STRIDE_AUDIO_MS_256 else STRIDE_AUDIO_MS
    private val effFirstBlockLatchMs: Long
        get() = if (is256Mode) FIRST_BLOCK_LATCH_MS_256 else FIRST_BLOCK_LATCH_MS
    private val effPostFirstMeasureMinMs: Long
        get() = if (is256Mode) POST_FIRST_MEASURE_MIN_MS_256 else POST_FIRST_MEASURE_MIN_MS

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

    // Tile-agnostic serial All-NPU cycle tracker (usesNpuDecoder == true):
    // Measures real cross-window (LM + DiT + Vocoder) cycle RTF across v5 (46-STFT)
    // and v6/v7 (62-STFT) tile cadences without relying on Vulkan 128/96 block thresholds.
    private var prevNpuReadEndMs: Long = 0L
    private var prevNpuAudioMs: Long = 0L
    private var firstNpuAnchorCandTimeMs: Long = 0L
    private var firstNpuAnchorCandAudioMs: Long = 0L
    private var npuCycleAnchorTimeMs: Long = 0L
    private var npuCycleAnchorAudioMs: Long = 0L
    private var maxObservedNpuCycleRtf: Double = 0.0

    val isOpened: Boolean
        get() = opened

    fun onNpuActive(nowMs: Long) {
        if (npuActiveStartMs <= 0L && nowMs > 0L) {
            npuActiveStartMs = nowMs
        }
    }

    /** Explicitly sets the native decoder chunk mode (from `BELLBIRD_MUSIC_FLAG_DECODER_256`). */
    fun onDecoderChunkMode(is256: Boolean) {
        if (firstBlockLatched) return
        val target = if (is256) DECODER_CHUNK_FRAMES_256 else DECODER_CHUNK_FRAMES
        if (!decoderModeExplicit || activeChunkFrames != target) {
            decoderModeExplicit = true
            activeChunkFrames = target
            schedule = null
            probeStartMs = 0L
            probeAudioMs = 0L
        }
    }

    /** Records an observed timestamp when chunk 0 decode actually began (window 1 ready). */
    fun onChunk0DecodeStarted(startedAtMs: Long) {
        if (chunk0StartMs <= 0L && startedAtMs > 0L) {
            chunk0StartMs = startedAtMs
        }
    }

    /**
     * Observes native progress snapshots to latch active LM start and, for 256f multi-window
     * streams, record the latest confirmed pre-unlock poll timestamp (`lastPreUnlockObservedMs`)
     * strictly BEFORE window `firstWinIdx` completes so `lastPreUnlockObservedMs <= trueGpuStart`
     * is a guaranteed conservative lower bound even under delayed polling.
     */
    fun onProgress(stageCode: Long, stageCurrent: Long, nowMs: Long, stageTotal: Long = 0L) {
        if (isLmActiveProgress(stageCode, stageCurrent)) {
            onNpuActive(nowMs)
        }
        if (is256Mode && !sawPostUnlockProgress && npuReleasedAtMs <= 0L && nowMs > 0L && estimatedDurationMs > 0L) {
            val sched = ensureSchedule() ?: return
            val firstWinIdx = sched.blockUnlockWin.firstOrNull() ?: return
            val triggerFrames = sched.windowEnds[firstWinIdx]
            val isPostUnlock = (stageCode == 1L && stageCurrent > triggerFrames) ||
                (stageCode == 2L && stageTotal > 0L && stageCurrent >= 0L &&
                    stageCurrent * sched.windowCount >= stageTotal * (firstWinIdx + 1)) ||
                stageCode >= 3L
            if (isPostUnlock) {
                sawPostUnlockProgress = true
            } else {
                val isConfirmedPreUnlock = (stageCode == 1L && stageCurrent <= triggerFrames) ||
                    (stageCode == 2L && stageTotal > 0L && stageCurrent >= 0L &&
                        stageCurrent * sched.windowCount < stageTotal * (firstWinIdx + 1))
                if (isConfirmedPreUnlock && nowMs > lastPreUnlockObservedMs) {
                    lastPreUnlockObservedMs = nowMs
                }
            }
        }
    }

    private fun ensureSchedule(): MultiWindowSchedule? {
        schedule?.let { return it }
        if (estimatedDurationMs <= 0L) return null
        val totalFrames = ceil(estimatedDurationMs.toDouble() / FRAME_MS).toInt()
        if (totalFrames <= 0) return null

        // Exact discrete 256f multi-window schedule (ov16/redo8):
        // end_0 = min(256, totalFrames), end_w = min(end_{w-1} - 16 + 256, totalFrames),
        // finalized_w = if (isFinal) totalFrames else end_w - 8.
        val windowFinalized = ArrayList<Int>()
        val windowEnds = ArrayList<Int>()
        var end = 0
        var w = 0
        while (end < totalFrames) {
            end = if (w == 0) {
                minOf(WINDOW_FRAMES, totalFrames)
            } else {
                minOf(end - WINDOW_OVERLAP + WINDOW_FRAMES, totalFrames)
            }
            val isFinal = (end == totalFrames)
            windowEnds.add(end)
            windowFinalized.add(if (isFinal) totalFrames else (end - WINDOW_LOCK_MARGIN).coerceAtLeast(0))
            w++
        }

        // Exact discrete StreamingLatentDecoder blocks (audio.rs):
        // - 128f/stride-96: block k >= 0 needs 128 + k*96 finalized frames and delivers
        //   min(estimatedDurationMs, 4_160 + k*3_840).
        // - 256f/stride-224: block k >= 0 needs 256 + k*224 finalized frames and delivers
        //   min(estimatedDurationMs, 9_280 + k*8_960).
        // Final padded block unlocks on the final window and delivers estimatedDurationMs.
        val chunkFrames = effChunkFrames
        val strideFrames = effStrideFrames
        val firstAudioMs = effFirstBlockAudioMs
        val strideAudioMs = effStrideAudioMs
        val targetDurationMs = estimatedDurationMs.toDouble()
        val allWindowsDoneIdx = windowFinalized.lastIndex
        val unlockWins = ArrayList<Int>()
        val audioAfter = ArrayList<Double>()
        var prevAudio = 0.0
        var blockIdx = 0
        while (prevAudio < targetDurationMs) {
            val nonFinalAudioMs = minOf(
                targetDurationMs,
                firstAudioMs + blockIdx * strideAudioMs,
            )
            val needFrames = chunkFrames + blockIdx * strideFrames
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
            windowEnds = windowEnds.toIntArray(),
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
        npuReleasedAtMs: Long = 0L,
    ): Boolean {
        if (opened) return false

        if (npuReleased && this.npuReleasedAtMs <= 0L) {
            this.npuReleasedAtMs = if (npuReleasedAtMs > 0L) npuReleasedAtMs else readEndMs
        }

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

        if (usesNpuDecoder) {
            return evaluateAllNpuReadResult(
                readEndMs = readEndMs,
                appendedTotalMs = appendedTotalMs,
                npuReleased = npuReleased,
            )
        }

        // Fallback auto-detection when explicit onDecoderChunkMode has not been signaled:
        // - If audio reaches >= 9,000 ms -> 256f/stride-224.
        // - Never lock into 128f on a small scheduler hiccup (e.g. 201 ms); require either a
        //   full discrete stride jump (>= 3,800 ms) or a genuine GPU-scale gap (>= 1,500 ms).
        if (!decoderModeExplicit && activeChunkFrames == 0) {
            if (appendedTotalMs >= FIRST_BLOCK_LATCH_MS_256) {
                activeChunkFrames = DECODER_CHUNK_FRAMES_256
                schedule = null
                firstBlockLatched = true
                firstBlockEndMs = if (probeStartMs > 0L && readEndMs - probeStartMs <= SAME_BURST_MS) {
                    probeStartMs
                } else {
                    readEndMs
                }
                firstBlockAudioMs = appendedTotalMs
                observeMultiWindowBlocks(firstBlockEndMs, appendedTotalMs)
                return evaluate256FirstBlockAfterNpuRelease(appendedTotalMs)
            }
            if (appendedTotalMs >= FIRST_BLOCK_LATCH_MS) {
                if (probeStartMs <= 0L) {
                    probeStartMs = readEndMs
                    probeAudioMs = appendedTotalMs
                    return false
                }
                val sliceDeltaMs = appendedTotalMs - probeAudioMs
                val gapMs = readEndMs - probeStartMs
                if (gapMs >= MIN_CONFIRM_128_GAP_MS || sliceDeltaMs >= POST_FIRST_MEASURE_MIN_MS) {
                    activeChunkFrames = DECODER_CHUNK_FRAMES
                    schedule = null
                    firstBlockLatched = true
                    firstBlockEndMs = probeStartMs
                    firstBlockAudioMs = probeAudioMs
                    observeMultiWindowBlocks(probeStartMs, probeAudioMs)
                    // Fall through to evaluate this confirmed 128f post-first sample.
                } else {
                    probeAudioMs = appendedTotalMs
                    return false
                }
            } else {
                return false
            }
        }

        if (!firstBlockLatched) {
            if (appendedTotalMs >= effFirstBlockLatchMs) {
                firstBlockLatched = true
                firstBlockEndMs = readEndMs
                firstBlockAudioMs = appendedTotalMs
                observeMultiWindowBlocks(readEndMs, appendedTotalMs)
                if (is256Mode && npuReleased) {
                    return evaluate256FirstBlockAfterNpuRelease(appendedTotalMs)
                }
            }
            return false
        }

        val postFirstAudioMs = appendedTotalMs - firstBlockAudioMs
        if (postFirstAudioMs < effPostFirstMeasureMinMs) {
            // Observe any block boundaries crossed by tail slices (e.g. the 160 ms tail
            // completing the 4,160 ms first block) so same-window GPU deltas stay exact.
            observeMultiWindowBlocks(readEndMs, appendedTotalMs)
            if (is256Mode && !initialRawBlockMsLatched && npuReleased) {
                return evaluate256FirstBlockAfterNpuRelease(appendedTotalMs)
            }
            return false
        }

        val strideAudioMs = effStrideAudioMs
        val elapsedMs = (readEndMs - firstBlockEndMs).coerceAtLeast(0L)
        val decodeRtf = elapsedMs.toDouble() / postFirstAudioMs.toDouble()
        val rawMeasuredBlockMs = decodeRtf * strideAudioMs
        if (!initialRawBlockMsLatched) {
            initialRawBlockMs = rawMeasuredBlockMs
            initialRawBlockMsLatched = true
        }
        observeMultiWindowBlocks(readEndMs, appendedTotalMs)
        val blockTimeMs = rawMeasuredBlockMs * DECODE_RTF_HEADROOM
        val requiredGpuBufferMs = if (estimatedDurationMs > 0L) {
            val remBlocks = remainingBlockCount(appendedTotalMs, strideAudioMs)
            if (remBlocks == 0) {
                0L
            } else if (decodeRtf <= FAST_DECODE_RTF_THRESHOLD) {
                ceil(blockTimeMs).toLong() + SAFETY_MARGIN_MS
            } else {
                var maxDeficitMs = 0.0
                for (k in 1..remBlocks) {
                    val deficit = k * blockTimeMs - (k - 1) * strideAudioMs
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

    /**
     * Tile-agnostic serial All-NPU start gate (`usesNpuDecoder == true`).
     *
     * Because LM, DiT, and the NPU vocoder execute serially on the same HTP without a separate
     * GPU lane, and Window 0 yields only ~3.8 s (v6/v7 62-STFT) to ~4.2 s (v5 46-STFT) of PCM
     * before Window 1's multi-second LM+DiT gap, we anchor at the end of Window 0's tile burst
     * and measure real cross-window cycle RTF over full `>= 9.0 s` window strides.
     */
    private fun evaluateAllNpuReadResult(
        readEndMs: Long,
        appendedTotalMs: Long,
        npuReleased: Boolean,
    ): Boolean {
        if (npuReleased) {
            opened = true
            return true
        }
        val gapFromPrevMs = if (prevNpuReadEndMs > 0L) (readEndMs - prevNpuReadEndMs).coerceAtLeast(0L) else 0L
        if (prevNpuReadEndMs > 0L && gapFromPrevMs >= NPU_WINDOW_GAP_MS) {
            if (npuCycleAnchorTimeMs <= 0L && prevNpuAudioMs >= NPU_ANCHOR_MIN_AUDIO_MS) {
                npuCycleAnchorTimeMs = prevNpuReadEndMs
                npuCycleAnchorAudioMs = prevNpuAudioMs
            } else if (npuCycleAnchorTimeMs > 0L &&
                prevNpuAudioMs - npuCycleAnchorAudioMs >= NPU_COMPLETED_CYCLE_MIN_AUDIO_MS
            ) {
                val deltaAudio = (prevNpuAudioMs - npuCycleAnchorAudioMs).toDouble()
                val deltaTime = (prevNpuReadEndMs - npuCycleAnchorTimeMs).coerceAtLeast(0L).toDouble()
                val cycleRtf = deltaTime / deltaAudio
                if (cycleRtf > maxObservedNpuCycleRtf) {
                    maxObservedNpuCycleRtf = cycleRtf
                }
                npuCycleAnchorTimeMs = prevNpuReadEndMs
                npuCycleAnchorAudioMs = prevNpuAudioMs
            }
        }
        if (npuCycleAnchorTimeMs <= 0L && appendedTotalMs >= NPU_ANCHOR_MIN_AUDIO_MS) {
            if (firstNpuAnchorCandTimeMs <= 0L) {
                firstNpuAnchorCandTimeMs = readEndMs
                firstNpuAnchorCandAudioMs = appendedTotalMs
            } else if (appendedTotalMs - firstNpuAnchorCandAudioMs >= NPU_NO_GAP_ANCHOR_LOCK_AUDIO_MS) {
                // Fallback anchor for ultra-fast streams with sub-1s inter-window gaps.
                npuCycleAnchorTimeMs = firstNpuAnchorCandTimeMs
                npuCycleAnchorAudioMs = firstNpuAnchorCandAudioMs
            }
        }
        var effectiveCycleRtf = maxObservedNpuCycleRtf
        if (npuCycleAnchorTimeMs > 0L) {
            val deltaAudio = (appendedTotalMs - npuCycleAnchorAudioMs).coerceAtLeast(0L).toDouble()
            val deltaTime = (readEndMs - npuCycleAnchorTimeMs).coerceAtLeast(0L).toDouble()
            if (deltaAudio >= NPU_LIVE_CYCLE_MIN_AUDIO_MS) {
                val liveRtf = deltaTime / deltaAudio
                if (liveRtf > effectiveCycleRtf) {
                    effectiveCycleRtf = liveRtf
                }
            } else if (effectiveCycleRtf > 0.0) {
                // Immediately reflect sudden mid-song thermal cliffs on the first tile after a long gap.
                val partialFloorRtf = deltaTime / maxOf(NPU_WINDOW_STRIDE_MS, deltaAudio)
                if (partialFloorRtf > effectiveCycleRtf) {
                    effectiveCycleRtf = partialFloorRtf
                }
            }
        }
        prevNpuReadEndMs = readEndMs
        prevNpuAudioMs = appendedTotalMs

        if (effectiveCycleRtf <= 0.0) {
            return false
        }
        if (estimatedDurationMs <= 0L) {
            if (effectiveCycleRtf <= UNKNOWN_FAST_DECODE_RTF_THRESHOLD &&
                appendedTotalMs >= UNKNOWN_DURATION_BUFFER_MS
            ) {
                opened = true
                return true
            }
            return false
        }
        val headroom = if (estimatedDurationMs > 35_000L) {
            NPU_LONG_SONG_THERMAL_HEADROOM
        } else {
            NPU_SHORT_SEGMENT_HEADROOM
        }
        val projectedRtf = effectiveCycleRtf * headroom
        val remAudioMs = (estimatedDurationMs - appendedTotalMs).coerceAtLeast(0L).toDouble()
        val deficitMs = (remAudioMs * (projectedRtf - 1.0)).coerceAtLeast(0.0)
        val nextBurstWaitMs = minOf(projectedRtf * NPU_WINDOW_STRIDE_MS, remAudioMs * projectedRtf)
        val requiredBufferMs = maxOf(deficitMs, nextBurstWaitMs) + SAFETY_MARGIN_MS
        if (appendedTotalMs.toDouble() >= requiredBufferMs) {
            opened = true
            return true
        }
        return false
    }

    private fun remainingBlockCount(appendedTotalMs: Long, strideAudioMs: Double): Int {
        if (is256Mode) {
            val sched = ensureSchedule()
            if (sched != null) {
                return sched.blockAudioAfterMs.count { it > appendedTotalMs.toDouble() }
            }
        }
        val remMs = (estimatedDurationMs - appendedTotalMs).coerceAtLeast(0L)
        return if (remMs == 0L) 0 else ceil(remMs / strideAudioMs).toInt()
    }

    /**
     * For 256f/stride-224 streams, block 0 (9,280 ms) unlocks after window `firstWinIdx`
     * (e.g. window 1 on 704f, or the final window on 257–480f clips). Once NPU releases,
     * compute chunk 0's GPU decode duration strictly from an observed pre-unlock lower bound
     * or chunk-0 start timestamp (never from `npuReleasedAtMs`, which may be observed late).
     * If no valid start timestamp was observed, wait conservatively for block 1 (or EOF).
     */
    private fun evaluate256FirstBlockAfterNpuRelease(appendedTotalMs: Long): Boolean {
        if (opened || !is256Mode || initialRawBlockMsLatched) return false
        if (estimatedDurationMs <= 0L || npuReleasedAtMs <= 0L) {
            return false
        }
        val observedStartMs = when {
            chunk0StartMs > 0L -> chunk0StartMs
            lastPreUnlockObservedMs > 0L -> lastPreUnlockObservedMs
            else -> return false
        }
        if (firstBlockEndMs < observedStartMs) {
            return false
        }
        val estBlock0Ms = (firstBlockEndMs - observedStartMs).toDouble()
        val blockTimeMs = estBlock0Ms * DECODE_RTF_HEADROOM
        val remBlocks = remainingBlockCount(appendedTotalMs, STRIDE_AUDIO_MS_256)
        val requiredMs = if (remBlocks == 0) {
            0L
        } else {
            var maxDeficitMs = 0.0
            for (k in 1..remBlocks) {
                val deficit = k * blockTimeMs - (k - 1) * STRIDE_AUDIO_MS_256
                if (deficit > maxDeficitMs) maxDeficitMs = deficit
            }
            ceil(maxDeficitMs).toLong() + SAFETY_MARGIN_MS
        }
        if (appendedTotalMs >= requiredMs) {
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
        const val FIRST_BLOCK_LATCH_MS_256 = 9_000L
        const val FIRST_BLOCK_AUDIO_MS_256 = 9_280.0
        const val STRIDE_AUDIO_MS_256 = 8_960.0
        const val SAME_BURST_MS = 200L
        const val MIN_CONFIRM_128_GAP_MS = 1_500L
        const val FRAME_MS = 40.0
        const val WINDOW_FRAMES = 256
        const val WINDOW_OVERLAP = 16
        const val WINDOW_LOCK_MARGIN = 8
        const val DECODER_CHUNK_FRAMES = 128
        const val DECODER_STRIDE_FRAMES = 96
        const val DECODER_CHUNK_FRAMES_256 = 256
        const val DECODER_STRIDE_FRAMES_256 = 224
        const val POST_FIRST_MEASURE_MIN_MS = 3_800L
        const val POST_FIRST_MEASURE_MIN_MS_256 = 8_900L
        const val FAST_DECODE_RTF_THRESHOLD = 0.85
        const val UNKNOWN_FAST_DECODE_RTF_THRESHOLD = 0.90
        const val DECODE_RTF_HEADROOM = 1.15
        const val NPU_SHORT_SEGMENT_HEADROOM = 1.10
        const val NPU_LONG_SONG_THERMAL_HEADROOM = 1.15
        const val NPU_WINDOW_GAP_MS = 1_000L
        const val NPU_ANCHOR_MIN_AUDIO_MS = 2_500L
        const val NPU_NO_GAP_ANCHOR_LOCK_AUDIO_MS = 2_500L
        const val NPU_COMPLETED_CYCLE_MIN_AUDIO_MS = 7_000L
        const val NPU_LIVE_CYCLE_MIN_AUDIO_MS = 9_000L
        const val NPU_WINDOW_STRIDE_MS = 9_600.0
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
    decoderChunkFrames: Int = StreamingStartGate.DECODER_CHUNK_FRAMES,
    autoDetectChunk256: Boolean = false,
    usesNpuDecoder: Boolean = false,
) {
    private val lock = Any()
    private val gate = StreamingStartGate(
        estimatedDurationMs = estimatedDurationMs,
        hasRollingReference = hasRollingReference,
        singleWindowMaxMs = singleWindowMaxMs,
        streamStartMs = streamStartMs,
        decoderChunkFrames = decoderChunkFrames,
        autoDetectChunk256 = autoDetectChunk256,
        usesNpuDecoder = usesNpuDecoder,
    )
    private var opened = false
    private var npuReleasedLatched = false
    private var npuReleasedAtMs = 0L
    private var lastReadStartMs = 0L
    private var lastReadEndMs = 0L
    private var lastAppendedDurationMs = 0L

    val isOpened: Boolean
        get() = synchronized(lock) { opened }

    fun onNpuActive(activeAtMs: Long) {
        synchronized(lock) { gate.onNpuActive(activeAtMs) }
    }

    fun onDecoderChunkMode(is256: Boolean) {
        synchronized(lock) { gate.onDecoderChunkMode(is256) }
    }

    fun onChunk0DecodeStarted(startedAtMs: Long) {
        synchronized(lock) { gate.onChunk0DecodeStarted(startedAtMs) }
    }

    fun onProgress(stageCode: Long, stageCurrent: Long, nowMs: Long, stageTotal: Long = 0L) {
        synchronized(lock) { gate.onProgress(stageCode, stageCurrent, nowMs, stageTotal) }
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
        val observedNow = if (fallbackReadEndMs > 0L) fallbackReadEndMs else nowMs()
        if (npuReleased && npuReleasedAtMs <= 0L && observedNow > 0L) {
            npuReleasedAtMs = observedNow
        }
        val readEnd = if (lastReadEndMs > 0L) lastReadEndMs else observedNow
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
        if (npuReleased) {
            npuReleasedLatched = true
            if (npuReleasedAtMs <= 0L) {
                val now = nowMs()
                npuReleasedAtMs = if (now > 0L) now else readEndMs
            }
        }
        if (opened) return false
        val ok = gate.onReadResult(
            readStartMs = readStartMs,
            readEndMs = readEndMs,
            appendedTotalMs = lastAppendedDurationMs,
            eof = eof,
            npuReleased = npuReleasedLatched,
            npuReleasedAtMs = npuReleasedAtMs,
        )
        if (ok) {
            opened = true
            onOpened()
        }
        return ok
    }
}
