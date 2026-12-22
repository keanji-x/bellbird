package io.bellbird.tts.channels

import android.app.Activity
import android.content.Context
import io.bellbird.tts.EngineBridge
import io.bellbird.tts.TtsMethodHandler
import io.bellbird.tts.speech.PreviewPlayer
import io.bellbird.tts.speech.PreviewStartResolution
import io.bellbird.tts.speech.VoicePreferences
import io.bellbird.tts.speech.resolvePreviewStartRequest
import io.bellbird.tts.submitOrCancel
import io.flutter.plugin.common.MethodCall
import io.flutter.plugin.common.MethodChannel
import java.util.concurrent.ExecutorService
import java.util.concurrent.atomic.AtomicBoolean

internal class VoicesChannelHandler(
    private val activity: Activity,
    private val appContext: Context,
    private val executor: ExecutorService,
    private val activityDestroyed: AtomicBoolean,
    private val previewPlayer: PreviewPlayer,
) : TtsMethodHandler {
    override fun handle(call: MethodCall, result: MethodChannel.Result): Boolean {
        when (call.method) {
            "listVoicesJson" -> {
                executor.submitOrCancel(
                    isDestroyed = activityDestroyed::get,
                    onRejected = { result.success("[]") },
                ) {
                    val json = EngineBridge.listVoicesJson(appContext)
                    activity.runOnUiThread { result.success(json) }
                }
            }
            "getDefaultVoiceId" -> {
                result.success(VoicePreferences.getDefaultVoiceId(appContext))
            }
            "setDefaultVoiceId" -> {
                val voiceId = call.argument<String>("voiceId")
                if (!voiceId.isNullOrBlank()) {
                    VoicePreferences.setDefaultVoiceId(appContext, voiceId)
                }
                result.success(null)
            }
            "getSpeechRate" -> {
                result.success(VoicePreferences.getSpeechRate(appContext).toDouble())
            }
            "setSpeechRate" -> {
                val rate = call.argument<Double>("rate")?.toFloat() ?: 1.0f
                VoicePreferences.setSpeechRate(appContext, rate)
                result.success(null)
            }
            "getAppLanguage" -> {
                result.success(VoicePreferences.getAppLanguage(appContext))
            }
            "setAppLanguage" -> {
                val language = call.argument<String>("language")
                VoicePreferences.setAppLanguage(appContext, language)
                result.success(null)
            }
            "listStylePresets" -> {
                executor.submitOrCancel(
                    isDestroyed = activityDestroyed::get,
                    onRejected = { result.error("CANCELLED", "Activity destroyed", null) },
                ) {
                    try {
                        val supported = EngineBridge.supportsStyleControl(appContext)
                        val builtins = EngineBridge.listBuiltinStylePresets()
                        val all = VoicePreferences.listAllStylePresets(appContext, builtins)
                        val activeId = VoicePreferences.getValidDefaultStylePresetId(
                            appContext,
                            builtins,
                        )
                        val canAnchor = supported && EngineBridge.supportsVoiceCloning(appContext)
                        val payload = mapOf(
                            "supported" to supported,
                            "activePresetId" to activeId,
                            "canImport" to canAnchor,
                            "canDesignAnchor" to canAnchor,
                            "baseSpeakerId" to EngineBridge.defaultBaseSpeakerId(),
                            "presets" to all.map { it.toMap() },
                        )
                        activity.runOnUiThread { result.success(payload) }
                    } catch (e: Exception) {
                        activity.runOnUiThread {
                            result.error("INTERNAL", e.message ?: "Failed to list style presets", null)
                        }
                    }
                }
            }
            "setDefaultStylePresetId" -> {
                val presetId = call.argument<String>("presetId")?.trim().orEmpty()
                if (presetId.isEmpty()) {
                    result.error("INVALID_ARG", "presetId must not be empty", null)
                } else {
                    val builtins = EngineBridge.listBuiltinStylePresets()
                    val updated = VoicePreferences.setDefaultStylePresetIfExists(
                        appContext,
                        presetId,
                        builtins,
                    )
                    if (updated) {
                        result.success(presetId)
                    } else {
                        result.error("UNKNOWN_PRESET", "Unknown style preset: $presetId", null)
                    }
                }
            }
            "saveCustomStylePreset" -> {
                val displayName = call.argument<String>("displayName").orEmpty()
                val controlPrompt = call.argument<String>("controlPrompt").orEmpty()
                val description = call.argument<String>("description").orEmpty()
                val id = call.argument<String>("id")
                val setAsDefault = call.argument<Boolean>("setAsDefault") == true
                val builtinIds = EngineBridge.listBuiltinStylePresets().mapTo(HashSet()) { it.id }
                val saved = VoicePreferences.saveCustomStylePreset(
                    context = appContext,
                    displayName = displayName,
                    controlPrompt = controlPrompt,
                    builtinIds = builtinIds,
                    sourceId = call.argument<String>("sourceId").orEmpty().trim(),
                    sourceIsDesigned = call.argument<Boolean>("sourceIsDesigned") == true,
                    description = description,
                    id = id,
                    setAsDefault = setAsDefault,
                )
                if (saved != null) {
                    result.success(saved.toMap())
                } else {
                    result.error(
                        "INVALID_ARG",
                        "controlPrompt is empty or id collides with built-in preset",
                        null,
                    )
                }
            }
            "deleteCustomStylePreset" -> {
                val presetId = call.argument<String>("presetId")?.trim().orEmpty()
                val removed = if (presetId.isNotEmpty()) {
                    VoicePreferences.deleteCustomStylePreset(appContext, presetId)
                } else {
                    false
                }
                result.success(removed)
            }
            "startPreview" -> handleStartPreview(call, result)
            "stopPreview" -> {
                previewPlayer.stop(emitIdle = true)
                result.success(null)
            }
            else -> return false
        }
        return true
    }

    private fun handleStartPreview(call: MethodCall, result: MethodChannel.Result) {
        val text = call.argument<String>("text") ?: ""
        val rate = call.argument<Double>("speechRate")?.toFloat() ?: 1.0f
        val startProgress = call.argument<Double>("startProgress") ?: 0.0
        val requestId = call.argument<Number>("requestId")?.toLong() ?: 0L
        val explicitPrompt = call.argument<String>("controlPrompt")
        val presetId = call.argument<String>("stylePresetId")
        val voiceDesign = call.argument<Boolean>("voiceDesign") == true
        val allPresets = VoicePreferences.listAllStylePresets(
            appContext,
            EngineBridge.listBuiltinStylePresets(),
        )
        val requestedVoice = call.argument<String>("voiceId")
        val fallbackSpeaker = if (voiceDesign || (requestedVoice.isNullOrBlank() && explicitPrompt != null)) {
            EngineBridge.defaultBaseSpeakerId()
        } else {
            VoicePreferences.getDefaultVoiceId(appContext)
        }
        when (
            val resolved = resolvePreviewStartRequest(
                requestedVoiceId = requestedVoice,
                defaultVoiceId = fallbackSpeaker,
                explicitPrompt = explicitPrompt,
                stylePresetId = presetId,
                voiceDesign = voiceDesign,
                allPresets = allPresets,
            )
        ) {
            is PreviewStartResolution.UnknownPreset -> {
                result.error(
                    "UNKNOWN_PRESET",
                    "Unknown style preset: ${resolved.presetId}",
                    null,
                )
            }
            is PreviewStartResolution.Ready -> {
                previewPlayer.start(
                    voiceId = resolved.voiceId,
                    text = text,
                    speechRate = rate,
                    startProgress = startProgress,
                    requestId = requestId,
                    controlPromptOverride = resolved.controlPromptOverride,
                    voiceDesign = resolved.voiceDesign,
                )
                result.success(null)
            }
        }
    }
}
