package io.bellbird.tts.roles

import io.bellbird.tts.EngineBridge
import io.bellbird.tts.speech.VoicePreferences

/**
 * Closed domain model representing the acoustic backing of a saved or built-in role.
 *
 * Encodes delivery-prompt suppression as an exhaustive algebraic invariant:
 * - [DesignedAnchor] has its voice-design description baked into its `.bbvoice` acoustic anchor,
 *   so [effectiveDeliveryPrompt] is unconditionally `null`.
 * - [ClonedAnchor] may carry a distinct delivery instruction separate from its reference speaker.
 * - [TextOnlyStyle] applies a semantic control prompt on top of [VoicePreferences.DEFAULT_VOICE_ID].
 * - [BuiltinDefault] is neutral synthesis with no control prompt.
 */
sealed class RoleBacking {
    data object BuiltinDefault : RoleBacking()
    data class TextOnlyStyle(val prompt: String) : RoleBacking()
    data class ClonedAnchor(val voiceId: String, val deliveryPrompt: String?) : RoleBacking()
    data class DesignedAnchor(val voiceId: String, val bakedPrompt: String) : RoleBacking()

    val effectiveDeliveryPrompt: String?
        get() = when (this) {
            BuiltinDefault, is DesignedAnchor -> null
            is TextOnlyStyle -> prompt
            is ClonedAnchor -> deliveryPrompt
        }

    val speakerVoiceId: String
        get() = when (this) {
            BuiltinDefault, is TextOnlyStyle -> VoicePreferences.DEFAULT_VOICE_ID
            is ClonedAnchor -> voiceId
            is DesignedAnchor -> voiceId
        }

    internal val anchoredVoiceId: String?
        get() = when (this) {
            BuiltinDefault, is TextOnlyStyle -> null
            is ClonedAnchor -> voiceId
            is DesignedAnchor -> voiceId
        }

    val isDesignedAnchor: Boolean
        get() = this is DesignedAnchor

    /**
     * Returns `true` ONLY when this backing is a [DesignedAnchor] for [voiceId] whose non-empty
     * baked design prompt equals [sanitizedPrompt].
     */
    fun isBakedDesignPromptFor(voiceId: String, sanitizedPrompt: String): Boolean =
        this is DesignedAnchor &&
            this.voiceId == voiceId &&
            bakedPrompt.isNotEmpty() &&
            bakedPrompt == sanitizedPrompt

    companion object {
        fun fromRaw(
            sourceId: String,
            sourceIsDesigned: Boolean,
            controlPrompt: String,
            sanitize: (String) -> String = VoicePreferences::sanitizeControlPrompt,
        ): RoleBacking {
            val cleanSource = sourceId.trim()
            val cleanPrompt = sanitize(controlPrompt)
            if (cleanSource.isEmpty()) {
                return if (cleanPrompt.isEmpty()) BuiltinDefault else TextOnlyStyle(cleanPrompt)
            }
            return if (sourceIsDesigned) {
                DesignedAnchor(voiceId = cleanSource, bakedPrompt = cleanPrompt)
            } else {
                ClonedAnchor(
                    voiceId = cleanSource,
                    deliveryPrompt = cleanPrompt.takeIf { it.isNotEmpty() },
                )
            }
        }
    }
}

data class VoiceEntry(
    val voiceId: String,
    val displayName: String,
    val languageTag: String,
    val previewText: String,
)

data class CustomVoiceEntry(
    val voiceId: String,
    val displayName: String,
    val languageTag: String,
    val previewText: String,
    val createdAtMs: Long = 0L,
) {
    fun toMap(): Map<String, Any> = mapOf(
        "voiceId" to voiceId,
        "displayName" to displayName,
        "languageTag" to languageTag,
        "previewText" to previewText,
        "createdAtMs" to createdAtMs,
        "isCustom" to true,
    )
}

data class VoiceOperationResult(
    val status: Int,
    val voice: CustomVoiceEntry? = null,
    val errorCode: String? = null,
    val errorMessage: String? = null,
) {
    val isOk: Boolean get() = status == EngineBridge.STATUS_OK && voice != null
}

data class StylePresetEntry(
    val id: String,
    val displayName: String,
    val controlPrompt: String,
    val description: String = "",
    val isCustom: Boolean = false,
    val sourceId: String = "",
    val sourceIsDesigned: Boolean = false,
) {
    val backing: RoleBacking
        get() = RoleBacking.fromRaw(
            sourceId = sourceId,
            sourceIsDesigned = sourceIsDesigned,
            controlPrompt = controlPrompt,
        )

    fun backing(sanitize: (String) -> String): RoleBacking = RoleBacking.fromRaw(
        sourceId = sourceId,
        sourceIsDesigned = sourceIsDesigned,
        controlPrompt = controlPrompt,
        sanitize = sanitize,
    )

    fun toMap(): Map<String, Any> = mapOf(
        "id" to id,
        "displayName" to displayName,
        "controlPrompt" to controlPrompt,
        "description" to description,
        "isCustom" to isCustom,
        "sourceId" to sourceId,
        "sourceIsDesigned" to sourceIsDesigned,
    )
}
