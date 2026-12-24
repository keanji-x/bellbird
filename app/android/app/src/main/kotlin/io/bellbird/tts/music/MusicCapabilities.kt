package io.bellbird.tts.music

import io.bellbird.tts.engine.StrictJsonParser

/**
 * Pure-JVM read-only capability snapshot reported by the active native music model.
 * Zero Android dependencies so unit tests run directly on the host JVM.
 */
data class MusicCapabilities(
    val capacity: Int,
    val windowFrames: Int,
    val windowOverlapFrames: Int,
    val windowStrideFrames: Int,
    val recommendedSegmentMs: Long,
    val maxDurationMs: Long,
    val promptMaxTokens: Int,
    val lyricsMaxTokens: Int,
    val textBudgetTokens: Int,
    val shortDitTextBudgetTokens: Int?,
    val usesNpuDecoder: Boolean,
    val supportsIntraSongStreaming: Boolean,
) {
    fun toMap(): Map<String, Any?> = hashMapOf(
        "capacity" to capacity,
        "windowFrames" to windowFrames,
        "windowOverlapFrames" to windowOverlapFrames,
        "windowStrideFrames" to windowStrideFrames,
        "recommendedSegmentMs" to recommendedSegmentMs,
        "maxDurationMs" to maxDurationMs,
        "promptMaxTokens" to promptMaxTokens,
        "lyricsMaxTokens" to lyricsMaxTokens,
        "textBudgetTokens" to textBudgetTokens,
        "shortDitTextBudgetTokens" to shortDitTextBudgetTokens,
        "usesNpuDecoder" to usesNpuDecoder,
        "supportsIntraSongStreaming" to supportsIntraSongStreaming,
    )
}

internal fun parseMusicCapabilitiesJson(json: String?): MusicCapabilities? {
    if (json.isNullOrBlank()) return null
    val obj = runCatching {
        StrictJsonParser(
            json,
            allowDuplicateKeys = false,
            maxDepth = 8,
            overflowIntToDouble = false,
            countContainerDepthOnly = true,
        ).parseRootObject()
    }.getOrNull() ?: return null

    fun readNonNegInt(key: String): Int? {
        val raw = obj[key]
        if (raw !is Long) return null
        if (raw < 0L || raw > Int.MAX_VALUE.toLong()) return null
        return raw.toInt()
    }

    fun readNonNegLong(key: String): Long? {
        val raw = obj[key]
        if (raw !is Long || raw < 0L) return null
        return raw
    }

    fun readBool(key: String): Boolean? = obj[key] as? Boolean

    val shortDitRaw = obj["shortDitTextBudgetTokens"]
    val shortDitTextBudgetTokens: Int? = when (shortDitRaw) {
        null -> null
        is Long -> if (shortDitRaw in 0L..Int.MAX_VALUE.toLong()) shortDitRaw.toInt() else return null
        else -> return null
    }

    return MusicCapabilities(
        capacity = readNonNegInt("capacity") ?: return null,
        windowFrames = readNonNegInt("windowFrames") ?: return null,
        windowOverlapFrames = readNonNegInt("windowOverlapFrames") ?: return null,
        windowStrideFrames = readNonNegInt("windowStrideFrames") ?: return null,
        recommendedSegmentMs = readNonNegLong("recommendedSegmentMs") ?: return null,
        maxDurationMs = readNonNegLong("maxDurationMs") ?: return null,
        promptMaxTokens = readNonNegInt("promptMaxTokens") ?: return null,
        lyricsMaxTokens = readNonNegInt("lyricsMaxTokens") ?: return null,
        textBudgetTokens = readNonNegInt("textBudgetTokens") ?: return null,
        shortDitTextBudgetTokens = shortDitTextBudgetTokens,
        usesNpuDecoder = readBool("usesNpuDecoder") ?: return null,
        supportsIntraSongStreaming = readBool("supportsIntraSongStreaming") ?: return null,
    )
}
