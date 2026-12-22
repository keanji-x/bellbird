package io.bellbird.tts.speech

import io.bellbird.tts.roles.RoleBacking
import io.bellbird.tts.roles.StylePresetEntry
import java.io.IOException
import java.io.OutputStream
import kotlin.math.abs
import kotlin.math.sqrt

/**
 * Pure-Kotlin concurrency, validation, runway-gating, and PCM analysis helpers for
 * `BellbirdEngineService` and shared TTS playback paths. Kept free of Android framework
 * dependencies so every invariant is directly testable under fast JVM unit tests
 * (`testReleaseUnitTest`).
 */
internal object BatchStreamLimits {
    const val API_VERSION = 2
    const val MAX_BATCH_ITEMS = 256
    const val MAX_ITEM_CHARS = 2_000
    const val MAX_TOTAL_CHARS = 65_536
    const val MIN_SPEECH_RATE = 0.5f
    const val MAX_SPEECH_RATE = 2.0f
    /**
     * Golden clarity ceiling for closed-eye audiobook listening on native style-control models
     * (VoxCPM2) using 3-zone adaptive TSM without unstable automatic prompt rewriting.
     */
    const val MAX_STYLE_CONTROL_SPEECH_RATE = 1.5f
    const val MAX_STANDARD_SPEECH_RATE = 2.5f
    const val UNITY_SPEECH_RATE_DEADBAND = 0.03f
    const val MAX_INTER_ITEM_PAUSE_MS = 2_000

    // Mirror IBellbirdCallback.ERR_* constants for pure-JVM validation tests.
    const val ERR_INVALID_REQUEST = 1001
    const val ERR_TOO_MANY_ITEMS = 1002
    const val ERR_ENGINE_NOT_READY = 1003
    const val ERR_SYNTHESIS_FAILED = 1004
    const val ERR_STREAM_READ_FAILED = 1005
    const val ERR_UNAUTHORIZED = 1006
    const val ERR_BUSY = 1007
    const val ERR_INTERNAL = 1099
}

/**
 * Shared effective synthesis speech-rate policy for system TTS (`BellbirdTtsService`), in-app
 * preview (`PreviewPlayer`), and AIDL batch streaming (`BellbirdEngineService`):
 * - Non-finite inputs fall back safely to `1.0f`.
 * - When [supportsStyleControl] is `true` (VoxCPM2), clamps into `[0.5f, 1.5f]` and snaps values
 *   within `±0.03f` of `1.0f` to exact `1.0f` for bit-identical zero-DSP passthrough without ever
 *   mutating user/role control prompts.
 * - When [supportsStyleControl] is `false`, clamps into `[0.5f, fallbackMaxRate]`.
 */
internal fun resolveEffectiveSpeechRate(
    requestedRate: Float,
    supportsStyleControl: Boolean,
    fallbackMaxRate: Float = BatchStreamLimits.MAX_STANDARD_SPEECH_RATE,
): Float {
    val finiteRate = if (requestedRate.isFinite()) requestedRate else 1.0f
    return if (supportsStyleControl) {
        val clamped = finiteRate.coerceIn(
            BatchStreamLimits.MIN_SPEECH_RATE,
            BatchStreamLimits.MAX_STYLE_CONTROL_SPEECH_RATE,
        )
        if (abs(clamped - 1.0f) < BatchStreamLimits.UNITY_SPEECH_RATE_DEADBAND) 1.0f else clamped
    } else {
        finiteRate.coerceIn(BatchStreamLimits.MIN_SPEECH_RATE, fallbackMaxRate)
    }
}

internal enum class BatchMode {
    AUTO,
    LOW_LATENCY,
    BATCH4;

    // voice_store::is_valid_custom_voice_id reserves this prefix for .bbvoice files.
    // Keep AIDL custom voices on one B=1 path for the session, even when Rust supports B=4.
    fun forVoice(resolvedVoice: String): BatchMode =
        if (resolvedVoice.startsWith("custom_")) LOW_LATENCY else this
}

/**
 * Race-free lifecycle manager for a native `VoiceCancelToken` raw pointer (`jlong`), mirroring
 * the proven `synchronized(cancelLock)` mutex pattern from `BellbirdTtsService`.
 *
 * Invariants:
 * - `cancelFn(token)` is ONLY called while holding `lock` AND while `activeToken == token`.
 * - `release(token)` clears `activeToken = 0L` under `lock` and ONLY calls `freeFn(token)`
 *   AFTER releasing `lock`.
 * - Therefore `cancelFn` and `freeFn` can NEVER race (zero UAF), and a `cancel()` arriving
 *   before `install(token)` immediately rejects & frees the token (zero missed-cancel race).
 */
internal class SafeCancelToken(
    private val cancelFn: (Long) -> Unit,
    private val freeFn: (Long) -> Unit,
) {
    private val lock = Any()
    private var cancelled = false
    private var activeToken = 0L

    fun isCancelled(): Boolean = synchronized(lock) { cancelled }

    /**
     * Installs [token] as the active native cancel handle. Returns `false` (and immediately frees
     * [token] outside the lock) if this session has already been cancelled.
     */
    fun install(token: Long): Boolean {
        if (token == 0L) return false
        val alreadyCancelled = synchronized(lock) {
            if (cancelled) {
                true
            } else {
                activeToken = token
                false
            }
        }
        if (alreadyCancelled) {
            freeFn(token)
            return false
        }
        return true
    }

    /**
     * Marks this token cancelled and invokes [cancelFn] inside the lock if a native handle is
     * currently installed. Safe to call repeatedly from any Binder or worker thread.
     */
    fun cancel(): Boolean {
        synchronized(lock) {
            val firstCancel = !cancelled
            cancelled = true
            val tok = activeToken
            if (tok != 0L) {
                cancelFn(tok)
            }
            return firstCancel
        }
    }

    /**
     * Detaches [token] under the lock so no future `cancel()` can touch it, then frees [token]
     * outside the lock.
     */
    fun release(token: Long) {
        if (token == 0L) return
        synchronized(lock) {
            if (activeToken == token) {
                activeToken = 0L
            }
        }
        freeFn(token)
    }
}

/** The reader owns both handles until a normal return, cancellation or pipe failure. */
internal inline fun <T : Any> SafeCancelToken.useStream(
    token: Long,
    open: () -> Long,
    free: (Long) -> Unit,
    onFinish: () -> Unit = {},
    read: (Long) -> T,
): T? {
    val installed = install(token)
    try {
        if (!installed) return null
        val handle = open()
        try {
            return read(handle)
        } finally {
            if (handle != 0L) free(handle)
        }
    } finally {
        if (installed) release(token)
        onFinish()
    }
}

/**
 * Computes real remaining playback runway in wall-clock seconds:
 * - When the client explicitly reports progress via `IBellbirdSession.reportPlaybackProgress`,
 *   extrapolates conservatively using the client-reported external `playbackRate`:
 *   `bufferedSeconds = (producedSamples - consumedSamples) / (sampleRate * reportedPlaybackRate)`.
 * - When no external playback speed has been reported, engine-emitted PCM is already
 *   time-scaled by the synthesizer, so playable runway drains at real-time clock `1.0x`
 *   (preventing double rate division).
 */
internal class PlaybackRunwayTracker(
    private val sampleRate: Int,
    private val clockNs: () -> Long = { System.nanoTime() },
) {
    private val lock = Any()
    private var producedSamples = 0L
    private var firstAudioEmittedNs = 0L
    private var hasClientReport = false
    private var reportedConsumedSamples = 0L
    private var reportedPlaybackRate = 1.0f
    private var lastReportNs = 0L

    fun onSamplesProduced(sampleCount: Long) {
        if (sampleCount <= 0L) return
        synchronized(lock) {
            producedSamples += sampleCount
            if (firstAudioEmittedNs == 0L && producedSamples > 0L) {
                firstAudioEmittedNs = clockNs()
            }
        }
    }

    fun reportProgress(consumedSamples: Long, playbackRate: Float) {
        if (consumedSamples < 0L || !playbackRate.isFinite()) return
        synchronized(lock) {
            hasClientReport = true
            reportedConsumedSamples = consumedSamples
            reportedPlaybackRate = playbackRate.coerceAtLeast(0f)
            lastReportNs = clockNs()
        }
    }

    fun producedSamples(): Long = synchronized(lock) { producedSamples }

    fun bufferedSeconds(): Double = synchronized(lock) {
        if (producedSamples <= 0L || sampleRate <= 0) return@synchronized 0.0
        val now = clockNs()
        if (hasClientReport) {
            if (reportedPlaybackRate <= 0f) {
                // Playback is paused: remaining unconsumed buffer will not drain while paused.
                return@synchronized if (producedSamples > reportedConsumedSamples) {
                    Double.POSITIVE_INFINITY
                } else {
                    0.0
                }
            }
            val elapsedSec = ((now - lastReportNs).coerceAtLeast(0L)) / 1_000_000_000.0
            val rate = reportedPlaybackRate.toDouble()
            val estimatedConsumed = (reportedConsumedSamples + (elapsedSec * sampleRate * rate).toLong())
                .coerceIn(0L, producedSamples)
            val remainingSamples = (producedSamples - estimatedConsumed).coerceAtLeast(0L)
            remainingSamples.toDouble() / (sampleRate.toDouble() * rate)
        } else {
            // Engine-emitted native-rate PCM is already time-scaled; do not divide by synthesis rate a
            // second time when the client has not reported an external player speed multiplier.
            val elapsedSec = if (firstAudioEmittedNs == 0L) {
                0.0
            } else {
                ((now - firstAudioEmittedNs).coerceAtLeast(0L)) / 1_000_000_000.0
            }
            val estimatedConsumed = (elapsedSec * sampleRate).toLong()
                .coerceIn(0L, producedSamples)
            val remainingSamples = (producedSamples - estimatedConsumed).coerceAtLeast(0L)
            remainingSamples.toDouble() / sampleRate.toDouble()
        }
    }

}

/**
 * Stateful 20ms PCM16 RMS silence-valley detector with full cross-chunk remainder carryover so
 * arbitrary chunk sizes never drop tail bytes or skew pause timestamps.
 */
internal class RmsPauseScanner(
    private val sampleRate: Int,
) {
    companion object {
        const val FRAME_BYTES = 2 // 16-bit signed LE PCM mono
        const val SILENCE_RMS_THRESHOLD = 0.014
        const val SPEECH_RMS_THRESHOLD = 0.024
        const val MIN_PAUSE_WINDOWS = 4 // >= 80ms silence valley
    }

    private val windowSamples = (sampleRate / 50).also { require(it > 0) }
    private val windowBytes = windowSamples * FRAME_BYTES
    private val remainder = ByteArray(windowBytes)
    private var remainderLen = 0
    private var processedSamples = 0L
    private var seenSpeech = false
    private var quietRunWindows = 0
    private var quietStartSample = 0L
    private val pausesMs = ArrayList<Int>(8)

    fun feed(pcm: ByteArray, offset: Int = 0, length: Int = pcm.size - offset) {
        if (length <= 0) return
        var pos = offset
        val end = offset + length

        // Complete any partial 20ms window carried over from the previous chunk.
        if (remainderLen > 0) {
            val need = windowBytes - remainderLen
            val take = minOf(need, end - pos)
            System.arraycopy(pcm, pos, remainder, remainderLen, take)
            remainderLen += take
            pos += take
            if (remainderLen == windowBytes) {
                analyzeWindow(remainder, 0)
                remainderLen = 0
            }
        }

        while (pos + windowBytes <= end) {
            analyzeWindow(pcm, pos)
            pos += windowBytes
        }

        // Save any trailing partial window for the next chunk.
        val leftover = end - pos
        if (leftover > 0) {
            System.arraycopy(pcm, pos, remainder, 0, leftover)
            remainderLen = leftover
        }
    }

    private fun analyzeWindow(buf: ByteArray, offset: Int) {
        val rms = computeNormalizedRms(buf, offset, windowBytes)
        val winSample = processedSamples
        if (rms >= SPEECH_RMS_THRESHOLD) {
            if (seenSpeech && quietRunWindows >= MIN_PAUSE_WINDOWS) {
                val midSample = (quietStartSample + winSample) / 2L
                pausesMs.add((midSample * 1000L / sampleRate).toInt())
            }
            seenSpeech = true
            quietRunWindows = 0
        } else if (seenSpeech && rms < SILENCE_RMS_THRESHOLD) {
            if (quietRunWindows == 0) {
                quietStartSample = winSample
            }
            quietRunWindows++
        }
        processedSamples += windowSamples
    }

    fun finish(): IntArray = pausesMs.toIntArray()

    private fun computeNormalizedRms(pcm: ByteArray, offset: Int, length: Int): Double {
        if (length < 2) return 0.0
        var sumSq = 0.0
        val count = length / 2
        var idx = offset
        for (i in 0 until count) {
            val lo = pcm[idx].toInt() and 0xFF
            val hi = pcm[idx + 1].toInt()
            val sample = ((hi shl 8) or lo).toDouble() / 32768.0
            sumSq += sample * sample
            idx += 2
        }
        return sqrt(sumSq / count)
    }
}

internal data class RawBatchItem(
    val utteranceId: Int,
    val token: String,
    val text: String,
    val style: String,
    val pauseAfterMs: Int? = null,
)

internal data class RawBatchRequest(
    val sessionId: String,
    val voiceId: String,
    val speechRate: Double,
    val stylePresetId: String,
    val controlPrompt: String,
    val interItemPauseMs: Long,
    val detectPauses: Boolean,
    val batchMode: String,
    val legacyPreferBatch4: Boolean?,
    val warmupVoiceFirst: Boolean,
    val items: List<RawBatchItem>,
    val leadingPauseMs: Int? = null,
    val alignmentMode: String? = null,
    val alignmentEncoding: String? = null,
    val alignmentPolicy: String? = null,
)

internal data class ValidatedBatchItem(
    val utteranceId: Int,
    val token: String,
    val rawText: String,
    val spokenText: String,
    val effectiveControl: String?,
    val pauseAfterMs: Int? = null,
) {
    // spokenText is a trimmed suffix (possibly after a seek). String indices are UTF-16.
    val leadingTrimUtf16: Int = if (spokenText.isEmpty()) 0 else rawText.lastIndexOf(spokenText)
}

internal data class ValidatedBatchRequest(
    val sessionId: String,
    val voiceId: String,
    val speechRate: Float,
    val interItemPauseMs: Int,
    val detectPauses: Boolean,
    val batchMode: BatchMode,
    val warmupVoiceFirst: Boolean,
    val items: List<ValidatedBatchItem>,
    val leadingPauseMs: Int? = null,
    val alignmentMode: String? = null,
    val alignmentEncoding: String? = null,
    val alignmentPolicy: String? = null,
) {
    val hasExplicitPausePolicy = leadingPauseMs != null || items.any { it.pauseAfterMs != null }

    fun effectivePauseMs(item: ValidatedBatchItem): Int =
        (item.pauseAfterMs ?: interItemPauseMs).coerceIn(0, BatchStreamLimits.MAX_INTER_ITEM_PAUSE_MS)

    inline fun enablesAlignment(isInteractive: () -> Boolean): Boolean =
        detectPauses && alignmentMode == PackedAlignmentEncoder.MODE &&
            alignmentEncoding == PackedAlignmentEncoder.ENCODING &&
            (alignmentPolicy != "screen_on_only" || isInteractive())
}

internal data class BatchStylePresetMeta(
    val id: String,
    val deliveryPrompt: String,
    val sourceId: String? = null,
    val sourceIsDesigned: Boolean = false,
    val bakedPrompt: String? = null,
)

internal fun StylePresetEntry.toBatchStylePresetMeta(): BatchStylePresetMeta {
    val roleBacking = backing
    return BatchStylePresetMeta(
        id = id,
        deliveryPrompt = roleBacking.effectiveDeliveryPrompt ?: "",
        sourceId = roleBacking.anchoredVoiceId,
        sourceIsDesigned = roleBacking.isDesignedAnchor,
        bakedPrompt = (roleBacking as? RoleBacking.DesignedAnchor)
            ?.bakedPrompt
            ?.takeIf { it.isNotEmpty() },
    )
}

internal fun BatchStylePresetMeta.toRoleBacking(
    sanitizeControl: (String?) -> String = { VoicePreferences.sanitizeControlPrompt(it) },
): RoleBacking = RoleBacking.fromRaw(
    sourceId = sourceId.orEmpty(),
    sourceIsDesigned = sourceIsDesigned,
    controlPrompt = if (sourceIsDesigned) bakedPrompt.orEmpty() else deliveryPrompt,
    sanitize = { sanitizeControl(it) },
)

internal sealed class PreviewStartResolution {
    data class Ready(
        val voiceId: String,
        val controlPromptOverride: String?,
        val voiceDesign: Boolean,
    ) : PreviewStartResolution()

    data class UnknownPreset(val presetId: String) : PreviewStartResolution()
}

/**
 * Pure voiceId + delivery-control resolution for `MainActivity.startPreview`:
 * - Preset-only requests prefer `RoleBacking.anchoredVoiceId` when `requestedVoiceId` is null/blank
 *   so non-active saved roles (cloned or designed) do not silently fall back to the global default.
 * - Saved Voice-Designed roles (`RoleBacking.DesignedAnchor`) suppress re-applying their baked
 *   design prompt when `voiceDesign == false` (both via preset lookup and when echoed in
 *   `explicitPrompt`), while preserving distinct delivery instructions and `voiceDesign == true`.
 */
internal fun resolvePreviewStartRequest(
    requestedVoiceId: String?,
    defaultVoiceId: String,
    explicitPrompt: String?,
    stylePresetId: String?,
    voiceDesign: Boolean,
    allPresets: List<StylePresetEntry>,
    sanitizeControl: (String?) -> String = { VoicePreferences.sanitizeControlPrompt(it) },
): PreviewStartResolution {
    val cleanRequestedVoice = requestedVoiceId?.trim().orEmpty()
    val cleanPresetId = stylePresetId?.trim().orEmpty()
    val matchedPreset = if (cleanPresetId.isNotEmpty()) {
        allPresets.firstOrNull { it.id == cleanPresetId }
    } else {
        null
    }
    val matchedBacking = matchedPreset?.backing

    if (explicitPrompt == null && cleanPresetId.isNotEmpty()) {
        if (matchedBacking == null) {
            return PreviewStartResolution.UnknownPreset(cleanPresetId)
        }
        val resolvedVoiceId = cleanRequestedVoice.ifEmpty {
            matchedBacking.anchoredVoiceId ?: defaultVoiceId
        }
        val delivery = matchedBacking.effectiveDeliveryPrompt.orEmpty()
        val effectivePrompt = if (
            delivery.isNotEmpty() &&
            isBakedDesignedPromptForVoice(resolvedVoiceId, delivery, allPresets, sanitizeControl)
        ) {
            ""
        } else {
            delivery
        }
        return PreviewStartResolution.Ready(
            voiceId = resolvedVoiceId,
            controlPromptOverride = effectivePrompt,
            voiceDesign = false,
        )
    }

    val resolvedVoiceId = cleanRequestedVoice.ifEmpty {
        matchedBacking?.anchoredVoiceId ?: defaultVoiceId
    }
    val resolvedPrompt = if (
        explicitPrompt != null &&
        !voiceDesign &&
        isBakedDesignedPromptForVoice(resolvedVoiceId, explicitPrompt, allPresets, sanitizeControl)
    ) {
        ""
    } else {
        explicitPrompt
    }
    return PreviewStartResolution.Ready(
        voiceId = resolvedVoiceId,
        controlPromptOverride = resolvedPrompt,
        voiceDesign = voiceDesign,
    )
}

private fun isBakedDesignedPromptForVoice(
    resolvedVoiceId: String,
    prompt: String,
    allPresets: List<StylePresetEntry>,
    sanitizeControl: (String?) -> String,
): Boolean {
    val cleanVoice = resolvedVoiceId.trim()
    if (cleanVoice.isEmpty()) return false
    val cleanPrompt = sanitizeControl(prompt)
    if (cleanPrompt.isEmpty()) return false
    return allPresets.any { entry ->
        entry.backing { sanitizeControl(it) }.isBakedDesignPromptFor(cleanVoice, cleanPrompt)
    }
}

internal sealed class BatchValidationResult {
    data class Valid(val request: ValidatedBatchRequest) : BatchValidationResult()
    data class Invalid(val errorCode: Int, val message: String) : BatchValidationResult()
}

internal object BatchStreamValidator {
    fun validate(
        raw: RawBatchRequest,
        knownPresetPrompts: Map<String, String>,
        sanitizeControl: (String?) -> String = { VoicePreferences.sanitizeControlPrompt(it) },
        extractSpokenText: (String) -> String,
    ): BatchValidationResult = validate(
        raw = raw,
        knownPresets = knownPresetPrompts.mapValues { (id, prompt) ->
            BatchStylePresetMeta(id = id, deliveryPrompt = prompt)
        },
        sanitizeControl = sanitizeControl,
        extractSpokenText = extractSpokenText,
    )

    @JvmName("validateWithPresetMeta")
    fun validate(
        raw: RawBatchRequest,
        knownPresets: Map<String, BatchStylePresetMeta>,
        sanitizeControl: (String?) -> String = { VoicePreferences.sanitizeControlPrompt(it) },
        extractSpokenText: (String) -> String,
    ): BatchValidationResult {
        if (raw.items.isEmpty()) {
            return BatchValidationResult.Invalid(
                BatchStreamLimits.ERR_INVALID_REQUEST,
                "Batch items must not be empty",
            )
        }
        if (raw.items.size > BatchStreamLimits.MAX_BATCH_ITEMS) {
            return BatchValidationResult.Invalid(
                BatchStreamLimits.ERR_TOO_MANY_ITEMS,
                "Batch exceeds maximum of ${BatchStreamLimits.MAX_BATCH_ITEMS} items (got ${raw.items.size})",
            )
        }
        if (!raw.speechRate.isFinite()) {
            return BatchValidationResult.Invalid(
                BatchStreamLimits.ERR_INVALID_REQUEST,
                "speechRate must be a finite number",
            )
        }
        val clampedRate = raw.speechRate.toFloat()
            .coerceIn(BatchStreamLimits.MIN_SPEECH_RATE, BatchStreamLimits.MAX_SPEECH_RATE)

        val batchMode = when (raw.batchMode.trim().lowercase()) {
            "" -> if (raw.legacyPreferBatch4 == false) BatchMode.LOW_LATENCY else BatchMode.AUTO
            "auto" -> BatchMode.AUTO
            "low_latency", "low-latency", "realtime" -> BatchMode.LOW_LATENCY
            "batch4", "throughput" -> BatchMode.BATCH4
            else -> return BatchValidationResult.Invalid(
                BatchStreamLimits.ERR_INVALID_REQUEST,
                "Invalid batchMode: ${raw.batchMode}",
            )
        }

        val presetId = raw.stylePresetId.trim()
        val explicitControl = raw.controlPrompt.trim()
        val sessionControl: String? = if (explicitControl.isNotEmpty()) {
            sanitizeControl(explicitControl).ifEmpty { null }
        } else if (presetId.isNotEmpty()) {
            val presetMeta = knownPresets[presetId]
                ?: return BatchValidationResult.Invalid(
                    BatchStreamLimits.ERR_INVALID_REQUEST,
                    "Unknown stylePresetId: $presetId",
                )
            sanitizeControl(presetMeta.deliveryPrompt).ifEmpty { null }
        } else {
            null
        }

        val effectiveVoiceId = raw.voiceId.trim().ifEmpty {
            if (presetId.isNotEmpty()) {
                knownPresets[presetId]?.sourceId?.trim().orEmpty()
            } else {
                ""
            }
        }

        var totalChars = 0
        val validatedItems = ArrayList<ValidatedBatchItem>(raw.items.size)
        for ((index, item) in raw.items.withIndex()) {
            val len = item.text.length
            if (len > BatchStreamLimits.MAX_ITEM_CHARS) {
                return BatchValidationResult.Invalid(
                    BatchStreamLimits.ERR_INVALID_REQUEST,
                    "Item $index exceeds maximum length of ${BatchStreamLimits.MAX_ITEM_CHARS} characters",
                )
            }
            totalChars += len
            if (totalChars > BatchStreamLimits.MAX_TOTAL_CHARS) {
                return BatchValidationResult.Invalid(
                    BatchStreamLimits.ERR_INVALID_REQUEST,
                    "Total batch text exceeds maximum of ${BatchStreamLimits.MAX_TOTAL_CHARS} characters",
                )
            }

            val itemStyle = item.style.trim()
            val effectiveControl: String? = if (itemStyle.isNotEmpty()) {
                val itemPreset = knownPresets[itemStyle]
                if (itemPreset != null) {
                    sanitizeControl(itemPreset.deliveryPrompt).ifEmpty { null }
                } else {
                    sanitizeControl(itemStyle).ifEmpty { null }
                }
            } else {
                sessionControl
            }

            validatedItems.add(
                ValidatedBatchItem(
                    utteranceId = item.utteranceId,
                    token = item.token,
                    rawText = item.text,
                    spokenText = extractSpokenText(item.text),
                    effectiveControl = effectiveControl,
                    pauseAfterMs = item.pauseAfterMs?.coerceIn(0, BatchStreamLimits.MAX_INTER_ITEM_PAUSE_MS),
                )
            )
        }

        val finalItems = if (effectiveVoiceId.isNotBlank()) {
            suppressBakedDesignedPrompts(
                items = validatedItems,
                resolvedVoiceId = effectiveVoiceId,
                knownPresets = knownPresets.values,
                sanitizeControl = sanitizeControl,
            )
        } else {
            validatedItems
        }

        return BatchValidationResult.Valid(
            ValidatedBatchRequest(
                sessionId = raw.sessionId,
                voiceId = effectiveVoiceId,
                speechRate = clampedRate,
                interItemPauseMs = raw.interItemPauseMs
                    .coerceIn(0L, BatchStreamLimits.MAX_INTER_ITEM_PAUSE_MS.toLong()).toInt(),
                detectPauses = raw.detectPauses,
                batchMode = batchMode,
                warmupVoiceFirst = raw.warmupVoiceFirst,
                items = finalItems,
                leadingPauseMs = raw.leadingPauseMs?.coerceIn(0, BatchStreamLimits.MAX_INTER_ITEM_PAUSE_MS),
                alignmentMode = raw.alignmentMode,
                alignmentEncoding = raw.alignmentEncoding,
                alignmentPolicy = raw.alignmentPolicy,
            )
        )
    }

    /**
     * Suppresses [ValidatedBatchItem.effectiveControl] to `null` ONLY when it matches a baked
     * Voice-Design description already embedded in [resolvedVoiceId]'s acoustic anchor
     * ([RoleBacking.DesignedAnchor]). Distinct delivery instructions on that designed voice and
     * all prompts on cloned voices ([RoleBacking.ClonedAnchor]) are preserved untouched.
     */
    fun suppressBakedDesignedPrompts(
        items: List<ValidatedBatchItem>,
        resolvedVoiceId: String,
        knownPresets: Collection<BatchStylePresetMeta>,
        sanitizeControl: (String?) -> String = { VoicePreferences.sanitizeControlPrompt(it) },
    ): List<ValidatedBatchItem> {
        val cleanVoiceId = resolvedVoiceId.trim()
        if (cleanVoiceId.isEmpty() || items.isEmpty()) return items
        val bakedPrompts = knownPresets.mapNotNullTo(HashSet()) { meta ->
            val backing = meta.toRoleBacking(sanitizeControl)
            (backing as? RoleBacking.DesignedAnchor)
                ?.takeIf { it.voiceId == cleanVoiceId && it.bakedPrompt.isNotEmpty() }
                ?.bakedPrompt
        }
        if (bakedPrompts.isEmpty()) return items
        return items.map { item ->
            val control = item.effectiveControl
            if (control != null && sanitizeControl(control) in bakedPrompts) {
                item.copy(effectiveControl = null)
            } else {
                item
            }
        }
    }

    // Only group items that can share a native stream and a single style prompt.
    fun planStreamRange(items: List<ValidatedBatchItem>, start: Int, mode: BatchMode): IntRange {
        if (mode == BatchMode.LOW_LATENCY) return IntRange.EMPTY
        val range = planNextBatch4Wave(items, start, BatchStreamLimits.MAX_BATCH_ITEMS)
        val minimum = if (mode == BatchMode.AUTO) 4 else 2
        return if (range.count() >= minimum) range else IntRange.EMPTY
    }

    /**
     * Groups consecutive speakable items starting at [startIndex] (up to [maxWaveSize]) that
     * share the exact same [ValidatedBatchItem.effectiveControl]. Stops cleanly at any
     * non-speakable item or style boundary so per-item `style` is always honored in B=4 waves.
     */
    fun planNextBatch4Wave(
        items: List<ValidatedBatchItem>,
        startIndex: Int,
        maxWaveSize: Int = 4,
    ): IntRange {
        if (startIndex !in items.indices || maxWaveSize <= 0) return IntRange.EMPTY
        val first = items[startIndex]
        if (first.spokenText.isEmpty()) return IntRange.EMPTY
        val targetControl = first.effectiveControl
        var endExclusive = startIndex + 1
        val limit = minOf(startIndex + maxWaveSize, items.size)
        while (endExclusive < limit) {
            val candidate = items[endExclusive]
            if (candidate.spokenText.isEmpty() || candidate.effectiveControl != targetControl) {
                break
            }
            endExclusive++
        }
        return startIndex until endExclusive
    }
}

/**
 * One writer per slice. Explicit pauses have no EOF flush: only a nonempty speech
 * chunk can consume a pending pause. Legacy requests still write immediately after
 * a nonempty item with a successor, even if that successor turns out to be empty.
 */
internal class SlicePcmWriter(
    private val request: ValidatedBatchRequest,
    private val output: OutputStream,
    private val runway: PlaybackRunwayTracker,
    private val sampleRate: Int,
) {
    private var pendingPauseMs = (request.leadingPauseMs ?: 0).coerceIn(0, BatchStreamLimits.MAX_INTER_ITEM_PAUSE_MS)
    private var silence = ByteArray(0)
    var totalSamplesWritten = 0L
        private set

    // Report write/flush failures before EOF. A second failure on close must
    // never replace the original error or duplicate a native terminal callback.
    inline fun stream(
        isStopped: () -> Boolean,
        onError: (Int, IOException) -> Unit,
        onCompleted: (Long) -> Unit,
        produce: () -> Unit,
    ) {
        val closeError: IOException?
        try {
            produce()
            output.flush()
        } catch (e: IOException) {
            if (!isStopped()) onError(BatchStreamLimits.ERR_STREAM_READ_FAILED, e)
            return
        } finally {
            closeError = closePipe()
        }
        // Reached only after normal production and flush, never a native early return.
        if (isStopped()) return
        if (closeError != null) {
            onError(BatchStreamLimits.ERR_STREAM_READ_FAILED, closeError)
        } else {
            onCompleted(totalSamplesWritten)
        }
    }

    private fun closePipe(): IOException? = try {
        output.close()
        null
    } catch (e: IOException) {
        e
    }

    fun beforeFirstPcm() {
        writeSilence(pendingPauseMs)
        pendingPauseMs = 0
    }

    fun afterMapped(index: Int, speechSamples: Long) {
        if (speechSamples <= 0L) return
        if (request.hasExplicitPausePolicy) {
            pendingPauseMs = request.effectivePauseMs(request.items[index])
        } else if (index != request.items.lastIndex) {
            writeSilence(request.interItemPauseMs)
        }
    }

    private fun writeSilence(ms: Int) {
        if (ms == 0) return
        val bytes = (sampleRate * ms / 1000) * RmsPauseScanner.FRAME_BYTES
        if (silence.size < bytes) silence = ByteArray(bytes)
        write(silence, bytes)
    }

    fun write(pcm: ByteArray, length: Int) {
        output.write(pcm, 0, length)
        val samples = (length / RmsPauseScanner.FRAME_BYTES).toLong()
        totalSamplesWritten += samples
        runway.onSamplesProduced(samples)
    }
}

internal object PackedAlignmentEncoder {
    const val MODE = "word_dsp"
    const val ENCODING = "packed_frames_v1"
    const val MAX_PAUSES = 128
    const val MAX_TOKENS = 384
    const val MAX_TOKEN_INTS = 3 * MAX_TOKENS
    const val MAX_PACKED_INTS = 4 + MAX_PAUSES + MAX_TOKEN_INTS
    private const val MAGIC = -0x42420101

    // Rust checks grapheme boundaries against the raw input. Recheck both axes
    // against this owner's actual PCM and text before publishing a mapping.
    fun encode(pauses: IntArray, tokens: IntArray?, textLength: Int, samples: Long, sampleRate: Int): IntArray {
        if (tokens == null || tokens.size !in 3..MAX_TOKEN_INTS || tokens.size % 3 != 0 ||
            pauses.size > MAX_PAUSES || samples <= 0L
        ) return pauses
        var previousPause = 0
        for (ms in pauses) {
            if (ms < previousPause || ms.toLong() * sampleRate > samples * 1000L) return pauses
            previousPause = ms
        }
        var previousEnd = 0
        var previousFrame = 0
        for (i in tokens.indices step 3) {
            val start = tokens[i] ushr 16
            val end = tokens[i] and 0xffff
            val firstFrame = tokens[i + 1]
            val endFrame = tokens[i + 2]
            if (start < previousEnd || end <= start || end > textLength ||
                firstFrame < previousFrame || endFrame <= firstFrame || endFrame > samples
            ) return pauses
            previousEnd = end
            previousFrame = endFrame
        }
        return IntArray(4 + pauses.size + tokens.size).also { packed ->
            packed[0] = MAGIC
            packed[1] = 1 // word_dsp
            packed[2] = pauses.size
            packed[3] = tokens.size / 3
            pauses.copyInto(packed, 4)
            tokens.copyInto(packed, 4 + pauses.size)
        }
    }
}
