package io.bellbird.tts

import android.Manifest
import android.app.Activity
import android.content.ActivityNotFoundException
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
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
    private val voiceRecorder: VoiceRecorder,
) : TtsMethodHandler {
    companion object {
        internal const val REQUEST_CODE_RECORD_AUDIO = 4101
        internal const val REQUEST_CODE_PICK_AUDIO = 4102
    }

    private data class PendingAudioPick(
        val displayName: String,
        val languageTag: String?,
        val setAsDefault: Boolean,
        val result: MethodChannel.Result,
    )

    private var pendingRecordStartResult: MethodChannel.Result? = null
    private var pendingAudioPick: PendingAudioPick? = null
    private val enrollCancelLock = Any()
    private val activeEnrollTokens = HashSet<Long>()

    override fun handle(call: MethodCall, result: MethodChannel.Result): Boolean {
        when (call.method) {
            "listVoicesJson" -> {
                executor.submitOrCancel(
                    isDestroyed = activityDestroyed::get,
                    onRejected = { result.success("[]") },
                ) {
                    val json = EngineBridge.listVoicesJson(appContext)
                    postIfAlive { result.success(json) }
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
                        postIfAlive { result.success(payload) }
                    } catch (e: Exception) {
                        postIfAlive {
                            result.error("INTERNAL", e.message ?: "Failed to list style presets", null)
                        }
                    }
                }
            }
            "getDefaultStylePresetId" -> {
                val builtins = EngineBridge.listBuiltinStylePresets()
                result.success(
                    VoicePreferences.getValidDefaultStylePresetId(appContext, builtins),
                )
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
            "listCustomVoices" -> {
                executor.submitOrCancel(
                    isDestroyed = activityDestroyed::get,
                    onRejected = { result.error("CANCELLED", "Activity destroyed", null) },
                ) {
                    try {
                        val supported = EngineBridge.supportsVoiceCloning(appContext)
                        val voices = EngineBridge.listCustomVoices(appContext)
                        val payload = mapOf(
                            "supported" to supported,
                            "voices" to voices.map { it.toMap() },
                        )
                        postIfAlive { result.success(payload) }
                    } catch (e: Exception) {
                        postIfAlive {
                            result.error("INTERNAL", e.message ?: "Failed to list custom voices", null)
                        }
                    }
                }
            }
            "createVoiceFromAudioFile" -> {
                val displayName = call.argument<String>("displayName")?.trim().orEmpty()
                val filePath = call.argument<String>("filePath")?.trim().orEmpty()
                val languageTag = call.argument<String>("languageTag")
                val setAsDefault = call.argument<Boolean>("setAsDefault") == true
                if (displayName.isEmpty() || filePath.isEmpty()) {
                    result.error("INVALID_ARG", "displayName and filePath must not be empty", null)
                } else {
                    runVoiceEnrollAsync(setAsDefault, result) { token ->
                        EngineBridge.createVoiceFromAudioFile(
                            context = appContext,
                            displayName = displayName,
                            filePath = filePath,
                            languageTag = languageTag,
                            isCancelled = { activityDestroyed.get() },
                            cancelTokenPtr = token,
                        )
                    }
                }
            }
            "pickAndImportVoice" -> handlePickAndImportVoice(call, result)
            "startVoiceRecording" -> {
                if (pendingRecordStartResult != null) {
                    result.error("BUSY", "Microphone permission request already in progress", null)
                } else {
                    previewPlayer.stop(emitIdle = true)
                    if (activity.checkSelfPermission(Manifest.permission.RECORD_AUDIO) ==
                        PackageManager.PERMISSION_GRANTED
                    ) {
                        startVoiceRecordingNow(result)
                    } else {
                        pendingRecordStartResult = result
                        activity.requestPermissions(
                            arrayOf(Manifest.permission.RECORD_AUDIO),
                            REQUEST_CODE_RECORD_AUDIO,
                        )
                    }
                }
            }
            "stopVoiceRecordingAndCreateVoice" -> {
                val displayName = call.argument<String>("displayName")?.trim().orEmpty()
                val languageTag = call.argument<String>("languageTag")
                val setAsDefault = call.argument<Boolean>("setAsDefault") == true
                if (displayName.isEmpty()) {
                    result.error("INVALID_ARG", "displayName must not be empty", null)
                } else {
                    runVoiceEnrollAsync(setAsDefault, result) { token ->
                        val recorded = voiceRecorder.stop()
                        if (recorded == null || recorded.samples.isEmpty()) {
                            VoiceOperationResult(
                                status = EngineBridge.STATUS_ERR_INVALID_ARG,
                                errorCode = "INVALID_ARG",
                                errorMessage = "No voice recording captured",
                            )
                        } else {
                            EngineBridge.createVoiceFromPcm(
                                context = appContext,
                                displayName = displayName,
                                pcm = recorded.samples,
                                sampleRate = recorded.sampleRate,
                                languageTag = languageTag,
                                cancelTokenPtr = token,
                            )
                        }
                    }
                }
            }
            "cancelVoiceRecording" -> {
                executor.submitOrCancel(
                    isDestroyed = activityDestroyed::get,
                    onRejected = { result.success(true) },
                ) {
                    try {
                        voiceRecorder.cancel()
                        postIfAlive { result.success(true) }
                    } catch (e: Throwable) {
                        postIfAlive {
                            result.error("INTERNAL", e.message ?: "Failed to cancel recording", null)
                        }
                    }
                }
            }
            "deleteCustomVoice" -> {
                val voiceId = call.argument<String>("voiceId")?.trim().orEmpty()
                if (voiceId.isEmpty()) {
                    result.error("INVALID_ARG", "voiceId must not be empty", null)
                } else {
                    executor.submitOrCancel(
                        isDestroyed = activityDestroyed::get,
                        onRejected = { result.error("CANCELLED", "Activity destroyed", null) },
                    ) {
                        try {
                            val status = EngineBridge.deleteCustomVoice(appContext, voiceId)
                            postIfAlive {
                                if (status == EngineBridge.STATUS_OK) {
                                    result.success(true)
                                } else {
                                    result.error(
                                        EngineBridge.mapStatusToErrorCode(status),
                                        EngineBridge.mapStatusToMessage(status),
                                        null,
                                    )
                                }
                            }
                        } catch (e: Throwable) {
                            postIfAlive {
                                result.error("INTERNAL", e.message ?: "Failed to delete custom voice", null)
                            }
                        }
                    }
                }
            }
            "renameCustomVoice" -> {
                val voiceId = call.argument<String>("voiceId")?.trim().orEmpty()
                val displayName = call.argument<String>("displayName")?.trim().orEmpty()
                if (voiceId.isEmpty() || displayName.isEmpty()) {
                    result.error("INVALID_ARG", "voiceId and displayName must not be empty", null)
                } else {
                    executor.submitOrCancel(
                        isDestroyed = activityDestroyed::get,
                        onRejected = { result.error("CANCELLED", "Activity destroyed", null) },
                    ) {
                        try {
                            val op = EngineBridge.renameCustomVoice(
                                context = appContext,
                                voiceId = voiceId,
                                displayName = displayName,
                            )
                            finishVoiceOperation(op, setAsDefault = false, result = result)
                        } catch (e: Throwable) {
                            postIfAlive {
                                result.error("INTERNAL", e.message ?: "Failed to rename custom voice", null)
                            }
                        }
                    }
                }
            }
            else -> return false
        }
        return true
    }

    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?): Boolean {
        if (requestCode != REQUEST_CODE_PICK_AUDIO) return false
        val pending = pendingAudioPick
        pendingAudioPick = null
        if (pending != null) {
            val uri = if (resultCode == Activity.RESULT_OK) data?.data else null
            if (uri == null) {
                pending.result.error("CANCELLED", "Audio file selection cancelled", null)
            } else {
                runVoiceEnrollAsync(pending.setAsDefault, pending.result) { token ->
                    EngineBridge.createVoiceFromAudioUri(
                        context = appContext,
                        displayName = pending.displayName,
                        uri = uri,
                        languageTag = pending.languageTag,
                        isCancelled = { activityDestroyed.get() },
                        cancelTokenPtr = token,
                    )
                }
            }
        }
        return true
    }

    override fun onRequestPermissionsResult(requestCode: Int, grantResults: IntArray): Boolean {
        if (requestCode != REQUEST_CODE_RECORD_AUDIO) return false
        val pending = pendingRecordStartResult
        pendingRecordStartResult = null
        if (pending != null) {
            val granted = grantResults.isNotEmpty() && grantResults[0] == PackageManager.PERMISSION_GRANTED
            if (granted) {
                startVoiceRecordingNow(pending)
            } else {
                pending.error("PERMISSION_DENIED", "Microphone permission denied", null)
            }
        }
        return true
    }

    override fun onDestroy() {
        synchronized(enrollCancelLock) {
            for (tok in activeEnrollTokens) {
                EngineBridge.nativeCancel(tok)
            }
        }
        pendingRecordStartResult?.error("CANCELLED", "Activity destroyed", null)
        pendingRecordStartResult = null
        pendingAudioPick?.result?.error("CANCELLED", "Activity destroyed", null)
        pendingAudioPick = null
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

    private fun handlePickAndImportVoice(call: MethodCall, result: MethodChannel.Result) {
        val displayName = call.argument<String>("displayName")?.trim().orEmpty()
        val languageTag = call.argument<String>("languageTag")
        val setAsDefault = call.argument<Boolean>("setAsDefault") == true
        if (displayName.isEmpty()) {
            result.error("INVALID_ARG", "displayName must not be empty", null)
        } else if (pendingAudioPick != null) {
            result.error("BUSY", "Another audio file picker is already active", null)
        } else {
            val intent = Intent(Intent.ACTION_OPEN_DOCUMENT).apply {
                addCategory(Intent.CATEGORY_OPENABLE)
                type = "*/*"
                putExtra(Intent.EXTRA_MIME_TYPES, arrayOf("audio/*", "video/*"))
            }
            pendingAudioPick = PendingAudioPick(
                displayName = displayName,
                languageTag = languageTag,
                setAsDefault = setAsDefault,
                result = result,
            )
            try {
                @Suppress("DEPRECATION")
                activity.startActivityForResult(intent, REQUEST_CODE_PICK_AUDIO)
            } catch (_: ActivityNotFoundException) {
                pendingAudioPick = null
                result.error("UNSUPPORTED", "No document picker available for audio files", null)
            }
        }
    }

    private fun runVoiceEnrollAsync(
        setAsDefault: Boolean,
        result: MethodChannel.Result,
        block: (cancelTokenPtr: Long) -> VoiceOperationResult,
    ) {
        executor.submitOrCancel(
            isDestroyed = activityDestroyed::get,
            onRejected = { result.error("CANCELLED", "Activity destroyed", null) },
        ) {
            var token = 0L
            try {
                token = EngineBridge.nativeCancelTokenNew()
                synchronized(enrollCancelLock) {
                    if (activityDestroyed.get()) {
                        if (token != 0L) EngineBridge.nativeCancel(token)
                    } else if (token != 0L) {
                        activeEnrollTokens.add(token)
                    }
                }
                val op = block(token)
                finishVoiceOperation(op, setAsDefault, result)
            } catch (e: Throwable) {
                postIfAlive {
                    result.error("INTERNAL", e.message ?: "Voice enrollment failed", null)
                }
            } finally {
                if (token != 0L) {
                    synchronized(enrollCancelLock) {
                        activeEnrollTokens.remove(token)
                        EngineBridge.nativeCancelTokenFree(token)
                    }
                }
            }
        }
    }

    private fun startVoiceRecordingNow(result: MethodChannel.Result) {
        val started = voiceRecorder.start()
        if (started.isSuccess) {
            result.success(
                mapOf(
                    "recording" to true,
                    "sampleRate" to started.getOrThrow(),
                    "maxDurationMs" to (VoiceRecorder.MAX_RECORD_SECONDS * 1_000),
                ),
            )
        } else {
            val err = started.exceptionOrNull()
            val code = if (err is SecurityException) "PERMISSION_DENIED" else "RECORD_ERROR"
            result.error(code, err?.message ?: "Failed to start voice recording", null)
        }
    }

    private fun finishVoiceOperation(
        op: VoiceOperationResult,
        setAsDefault: Boolean,
        result: MethodChannel.Result,
    ) {
        val voice = op.voice
        if (op.isOk && voice != null) {
            if (setAsDefault) {
                VoicePreferences.setDefaultVoiceId(appContext, voice.voiceId)
            }
            postIfAlive { result.success(voice.toMap()) }
        } else {
            postIfAlive {
                result.error(
                    op.errorCode ?: EngineBridge.mapStatusToErrorCode(op.status),
                    op.errorMessage ?: EngineBridge.mapStatusToMessage(op.status),
                    null,
                )
            }
        }
    }

    private fun postIfAlive(block: () -> Unit) {
        activity.runOnUiThread {
            if (!activityDestroyed.get()) block()
        }
    }
}
