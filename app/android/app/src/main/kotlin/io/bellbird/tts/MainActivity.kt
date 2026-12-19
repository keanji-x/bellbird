package io.bellbird.tts

import android.Manifest
import android.app.Activity
import android.content.ActivityNotFoundException
import android.content.ComponentName
import android.content.Intent
import android.content.pm.PackageManager
import android.net.Uri
import android.provider.Settings
import io.flutter.embedding.android.FlutterActivity
import io.flutter.embedding.engine.FlutterEngine
import io.flutter.plugin.common.EventChannel
import io.flutter.plugin.common.MethodChannel
import java.util.concurrent.atomic.AtomicBoolean

class MainActivity : FlutterActivity() {
    companion object {
        private const val METHOD_CHANNEL = "io.bellbird.tts/tts"
        private const val EVENT_CHANNEL = "io.bellbird.tts/preview_events"
        private const val RECORDING_EVENT_CHANNEL = "io.bellbird.tts/voice_recording_events"
        private const val REQUEST_CODE_RECORD_AUDIO = 4101
        private const val REQUEST_CODE_PICK_AUDIO = 4102
        private const val REQ_SAVE_SELF_CHECK = 4103
        private val selfCheckGate = SelfCheckGate()
        private const val REQ_IMPORT_PROSODY_MODEL = 4201
    }

    private data class PendingAudioPick(
        val displayName: String,
        val languageTag: String?,
        val setAsDefault: Boolean,
        val result: MethodChannel.Result,
    )

    private var selfCheckId = 0L
    private var selfCheckClip: PublicSelfCheck? = null
    private var pendingExport: MethodChannel.Result? = null

    private var eventSink: EventChannel.EventSink? = null
    private var recordingEventSink: EventChannel.EventSink? = null
    private lateinit var roleMedia: RoleMedia
    private lateinit var previewPlayer: PreviewPlayer
    private lateinit var voiceRecorder: VoiceRecorder
    private var pendingRecordStartResult: MethodChannel.Result? = null
    private var pendingAudioPick: PendingAudioPick? = null
    private var pendingImportResult: MethodChannel.Result? = null
    private val activityDestroyed = AtomicBoolean(false)
    private val enrollCancelLock = Any()
    private val activeEnrollTokens = HashSet<Long>()

    override fun configureFlutterEngine(flutterEngine: FlutterEngine) {
        super.configureFlutterEngine(flutterEngine)
        // Warm up native .qtts mmap + serialized optional prosody config off the Android UI thread.
        Thread({
            EngineBridge.ensureInitialized(applicationContext)
            ProsodyModelManager.syncFromPreferencesAsync(applicationContext)
        }, "BellbirdInit").start()

        previewPlayer = PreviewPlayer(applicationContext) { payload ->
            eventSink?.success(payload)
        }
        voiceRecorder = VoiceRecorder { payload ->
            recordingEventSink?.success(payload)
        }
        roleMedia = RoleMedia(
            activity = this,
            voiceRecorder = voiceRecorder,
            stopPreview = { previewPlayer.stop(emitIdle = true) },
            openAppSettings = { launchFirstResolvable(listOf(appDetailsIntent())) },
        )
        roleMedia.register(flutterEngine.dartExecutor.binaryMessenger)

        EventChannel(flutterEngine.dartExecutor.binaryMessenger, EVENT_CHANNEL)
            .setStreamHandler(object : EventChannel.StreamHandler {
                override fun onListen(arguments: Any?, events: EventChannel.EventSink?) {
                    eventSink = events
                }

                override fun onCancel(arguments: Any?) {
                    eventSink = null
                }
            })

        EventChannel(flutterEngine.dartExecutor.binaryMessenger, RECORDING_EVENT_CHANNEL)
            .setStreamHandler(object : EventChannel.StreamHandler {
                override fun onListen(arguments: Any?, events: EventChannel.EventSink?) {
                    recordingEventSink = events
                }

                override fun onCancel(arguments: Any?) {
                    recordingEventSink = null
                }
            })

        MethodChannel(flutterEngine.dartExecutor.binaryMessenger, METHOD_CHANNEL)
            .setMethodCallHandler { call, result ->
                when (call.method) {
                    "runSelfCheck" -> {
                        if (call.arguments != null) result.success(null) else runSelfCheck(result)
                    }
                    "exportSelfCheck" -> exportSelfCheck(call.arguments, result)
                    "discardSelfCheck" -> {
                        if (call.arguments == selfCheckId.toString()) selfCheckClip = null
                        result.success(null)
                    }
                    "getStartupSnapshot" -> {
                        result.success(
                            mapOf(
                                "appLanguage" to VoicePreferences.getAppLanguage(applicationContext),
                                "readingSetup" to mapOf(
                                    "enabled" to VoicePreferences.isDefaultSystemTts(applicationContext),
                                    "opened" to VoicePreferences.hasOpenedSetup(applicationContext),
                                    "autoStart" to autoStartIntents().any(::canOpen),
                                ),
                                "paletteKey" to VoicePreferences.getLastUiPalette(applicationContext),
                                "title" to VoicePreferences.getLastUiTitle(applicationContext),
                            ),
                        )
                    }
                    "saveUiAppearance" -> {
                        VoicePreferences.saveLastUiAppearance(
                            applicationContext,
                            paletteKey = call.argument<String>("paletteKey"),
                            title = call.argument<String>("title"),
                        )
                        result.success(null)
                    }
                    "getDiagnosticSnapshot" -> {
                        Thread({
                            val snapshot = runCatching { buildDiagnosticSnapshot(applicationContext) }.getOrNull()
                            runOnUiThread { result.success(snapshot?.toMap()) }
                        }, "BellbirdDiagnostics").start()
                    }
                    "getEngineStatus" -> {
                        Thread({
                            val status = EngineBridge.getEngineStatus(applicationContext)
                            runOnUiThread { result.success(status) }
                        }, "BellbirdEngineStatus").start()
                    }
                    "getDeviceModelGuideInfo" -> {
                        Thread({
                            val info = DeviceModelGuide.collect(applicationContext)
                            runOnUiThread { result.success(info.toMap()) }
                        }, "BellbirdDeviceGuide").start()
                    }
                    "openExternalUrl" -> {
                        val url = call.argument<String>("url")
                        result.success(openExternalUrl(url))
                    }
                    "listVoicesJson" -> {
                        Thread({
                            val json = EngineBridge.listVoicesJson(applicationContext)
                            runOnUiThread { result.success(json) }
                        }, "BellbirdListVoices").start()
                    }
                    "readingSetup" -> result.success(
                        mapOf(
                            "enabled" to VoicePreferences.isDefaultSystemTts(applicationContext),
                            "opened" to VoicePreferences.hasOpenedSetup(applicationContext),
                            "autoStart" to autoStartIntents().any(::canOpen),
                        ),
                    )
                    "getDefaultVoiceId" -> {
                        result.success(VoicePreferences.getDefaultVoiceId(applicationContext))
                    }
                    "setDefaultVoiceId" -> {
                        val voiceId = call.argument<String>("voiceId")
                        if (!voiceId.isNullOrBlank()) {
                            VoicePreferences.setDefaultVoiceId(applicationContext, voiceId)
                        }
                        result.success(null)
                    }
                    "getSpeechRate" -> {
                        result.success(VoicePreferences.getSpeechRate(applicationContext).toDouble())
                    }
                    "setSpeechRate" -> {
                        val rate = call.argument<Double>("rate")?.toFloat() ?: 1.0f
                        VoicePreferences.setSpeechRate(applicationContext, rate)
                        result.success(null)
                    }
                    "getAppLanguage" -> {
                        result.success(VoicePreferences.getAppLanguage(applicationContext))
                    }
                    "setAppLanguage" -> {
                        val language = call.argument<String>("language")
                        VoicePreferences.setAppLanguage(applicationContext, language)
                        result.success(null)
                    }
                    "listStylePresets" -> {
                        Thread({
                            try {
                                val supported = EngineBridge.supportsStyleControl(applicationContext)
                                val builtins = EngineBridge.listBuiltinStylePresets()
                                val all = VoicePreferences.listAllStylePresets(applicationContext, builtins)
                                val activeId = VoicePreferences.getValidDefaultStylePresetId(
                                    applicationContext,
                                    builtins,
                                )
                                val canAnchor = supported && EngineBridge.supportsVoiceCloning(applicationContext)
                                val payload = mapOf(
                                    "supported" to supported,
                                    "activePresetId" to activeId,
                                    "canImport" to canAnchor,
                                    "canDesignAnchor" to canAnchor,
                                    "baseSpeakerId" to EngineBridge.defaultBaseSpeakerId(),
                                    "presets" to all.map { it.toMap() },
                                )
                                runOnUiThread { result.success(payload) }
                            } catch (e: Exception) {
                                runOnUiThread {
                                    result.error("INTERNAL", e.message ?: "Failed to list style presets", null)
                                }
                            }
                        }, "BellbirdListStylePresets").start()
                    }
                    "getDefaultStylePresetId" -> {
                        val builtins = EngineBridge.listBuiltinStylePresets()
                        result.success(
                            VoicePreferences.getValidDefaultStylePresetId(applicationContext, builtins),
                        )
                    }
                    "setDefaultStylePresetId" -> {
                        val presetId = call.argument<String>("presetId")?.trim().orEmpty()
                        if (presetId.isEmpty()) {
                            result.error("INVALID_ARG", "presetId must not be empty", null)
                        } else {
                            val builtins = EngineBridge.listBuiltinStylePresets()
                            val updated = VoicePreferences.setDefaultStylePresetIfExists(
                                applicationContext,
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
                            context = applicationContext,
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
                            VoicePreferences.deleteCustomStylePreset(applicationContext, presetId)
                        } else {
                            false
                        }
                        result.success(removed)
                    }
                    "openTtsSettings" -> {
                        val general = call.argument<Boolean>("general") == true
                        val destination = if (general) Settings.ACTION_SETTINGS else "com.android.settings.TTS_SETTINGS"
                        val opened = launchFirstResolvable(listOf(Intent(destination)))
                        if (opened) VoicePreferences.markSetupOpened(applicationContext)
                        result.success(when {
                            opened && general -> "general"
                            opened -> "tts"
                            !general && canOpen(Intent(Settings.ACTION_SETTINGS)) -> "manual"
                            else -> "failed"
                        })
                    }
                    "openHyperOsBatterySettings" -> result.success(openHyperOsBatterySettings())
                    "openHyperOsAutoStartSettings" -> result.success(launchFirstResolvable(autoStartIntents()))
                    "startPreview" -> {
                        val text = call.argument<String>("text") ?: ""
                        val rate = call.argument<Double>("speechRate")?.toFloat() ?: 1.0f
                        val startProgress = call.argument<Double>("startProgress") ?: 0.0
                        val requestId = call.argument<Number>("requestId")?.toLong() ?: 0L
                        val explicitPrompt = call.argument<String>("controlPrompt")
                        val presetId = call.argument<String>("stylePresetId")
                        val voiceDesign = call.argument<Boolean>("voiceDesign") == true
                        val allPresets = VoicePreferences.listAllStylePresets(
                            applicationContext,
                            EngineBridge.listBuiltinStylePresets(),
                        )
                        val requestedVoice = call.argument<String>("voiceId")
                        val fallbackSpeaker = if (voiceDesign || (requestedVoice.isNullOrBlank() && explicitPrompt != null)) {
                            EngineBridge.defaultBaseSpeakerId()
                        } else {
                            VoicePreferences.getDefaultVoiceId(applicationContext)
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
                    "stopPreview" -> {
                        previewPlayer.stop(emitIdle = true)
                        result.success(null)
                    }
                    "listCustomVoices" -> {
                        Thread({
                            try {
                                val supported = EngineBridge.supportsVoiceCloning(applicationContext)
                                val voices = EngineBridge.listCustomVoices(applicationContext)
                                val payload = mapOf(
                                    "supported" to supported,
                                    "voices" to voices.map { it.toMap() },
                                )
                                runOnUiThread { result.success(payload) }
                            } catch (e: Exception) {
                                runOnUiThread {
                                    result.error("INTERNAL", e.message ?: "Failed to list custom voices", null)
                                }
                            }
                        }, "BellbirdListCustomVoices").start()
                    }
                    "createVoiceFromAudioFile" -> {
                        val displayName = call.argument<String>("displayName")?.trim().orEmpty()
                        val filePath = call.argument<String>("filePath")?.trim().orEmpty()
                        val languageTag = call.argument<String>("languageTag")
                        val setAsDefault = call.argument<Boolean>("setAsDefault") == true
                        if (displayName.isEmpty() || filePath.isEmpty()) {
                            result.error("INVALID_ARG", "displayName and filePath must not be empty", null)
                        } else {
                            runVoiceEnrollAsync("BellbirdImportFile", setAsDefault, result) { token ->
                                EngineBridge.createVoiceFromAudioFile(
                                    context = applicationContext,
                                    displayName = displayName,
                                    filePath = filePath,
                                    languageTag = languageTag,
                                    isCancelled = { activityDestroyed.get() },
                                    cancelTokenPtr = token,
                                )
                            }
                        }
                    }
                    "pickAndImportVoice" -> {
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
                                startActivityForResult(intent, REQUEST_CODE_PICK_AUDIO)
                            } catch (_: ActivityNotFoundException) {
                                pendingAudioPick = null
                                result.error("UNSUPPORTED", "No document picker available for audio files", null)
                            }
                        }
                    }
                    "startVoiceRecording" -> {
                        if (pendingRecordStartResult != null) {
                            result.error("BUSY", "Microphone permission request already in progress", null)
                        } else {
                            previewPlayer.stop(emitIdle = true)
                            if (checkSelfPermission(Manifest.permission.RECORD_AUDIO) ==
                                PackageManager.PERMISSION_GRANTED
                            ) {
                                startVoiceRecordingNow(result)
                            } else {
                                pendingRecordStartResult = result
                                requestPermissions(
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
                            runVoiceEnrollAsync("BellbirdEnrollRecording", setAsDefault, result) { token ->
                                val recorded = voiceRecorder.stop()
                                if (recorded == null || recorded.samples.isEmpty()) {
                                    VoiceOperationResult(
                                        status = EngineBridge.STATUS_ERR_INVALID_ARG,
                                        errorCode = "INVALID_ARG",
                                        errorMessage = "No voice recording captured",
                                    )
                                } else {
                                    EngineBridge.createVoiceFromPcm(
                                        context = applicationContext,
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
                        Thread({
                            try {
                                voiceRecorder.cancel()
                                runOnUiThread { result.success(true) }
                            } catch (e: Throwable) {
                                runOnUiThread {
                                    result.error("INTERNAL", e.message ?: "Failed to cancel recording", null)
                                }
                            }
                        }, "BellbirdCancelRecording").start()
                    }
                    "deleteCustomVoice" -> {
                        val voiceId = call.argument<String>("voiceId")?.trim().orEmpty()
                        if (voiceId.isEmpty()) {
                            result.error("INVALID_ARG", "voiceId must not be empty", null)
                        } else {
                            Thread({
                                try {
                                    val status = EngineBridge.deleteCustomVoice(applicationContext, voiceId)
                                    runOnUiThread {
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
                                    runOnUiThread {
                                        result.error("INTERNAL", e.message ?: "Failed to delete custom voice", null)
                                    }
                                }
                            }, "BellbirdDeleteVoice").start()
                        }
                    }
                    "renameCustomVoice" -> {
                        val voiceId = call.argument<String>("voiceId")?.trim().orEmpty()
                        val displayName = call.argument<String>("displayName")?.trim().orEmpty()
                        if (voiceId.isEmpty() || displayName.isEmpty()) {
                            result.error("INVALID_ARG", "voiceId and displayName must not be empty", null)
                        } else {
                            Thread({
                                try {
                                    val op = EngineBridge.renameCustomVoice(
                                        context = applicationContext,
                                        voiceId = voiceId,
                                        displayName = displayName,
                                    )
                                    finishVoiceOperation(op, setAsDefault = false, result = result)
                                } catch (e: Throwable) {
                                    runOnUiThread {
                                        result.error("INTERNAL", e.message ?: "Failed to rename custom voice", null)
                                    }
                                }
                            }, "BellbirdRenameVoice").start()
                        }
                    }
                    "getProsodyStatus" -> {
                        ProsodyModelManager.getStatusAsync(applicationContext) { payload, error ->
                            runOnUiThread {
                                if (error != null) {
                                    result.error("INTERNAL", error.message ?: "Failed to read prosody status", null)
                                } else {
                                    result.success(payload)
                                }
                            }
                        }
                    }
                    "setProsodyConfig" -> {
                        val mode = call.argument<Int>("mode") ?: VoicePreferences.PROSODY_MODE_OFF
                        val intensity = call.argument<Int>("intensity")
                            ?: VoicePreferences.PROSODY_INTENSITY_STANDARD
                        val modelPath = call.argument<String>("modelPath")
                        ProsodyModelManager.updateConfigAsync(
                            applicationContext,
                            mode,
                            intensity,
                            modelPath,
                        ) { payload, error ->
                            runOnUiThread {
                                if (error != null) {
                                    result.error("INTERNAL", error.message ?: "Failed to update prosody config", null)
                                } else {
                                    result.success(payload)
                                }
                            }
                        }
                    }
                    "importProsodyModel" -> {
                        if (pendingImportResult != null) {
                            result.success(mapOf("ok" to false, "error" to "已有导入任务正在进行"))
                        } else {
                            pendingImportResult = result
                            val intent = Intent(Intent.ACTION_OPEN_DOCUMENT).apply {
                                addCategory(Intent.CATEGORY_OPENABLE)
                                type = "*/*"
                            }
                            try {
                                @Suppress("DEPRECATION")
                                startActivityForResult(intent, REQ_IMPORT_PROSODY_MODEL)
                            } catch (e: Exception) {
                                pendingImportResult = null
                                result.success(mapOf("ok" to false, "error" to "无法打开文件选择器：${e.message}"))
                            }
                        }
                    }
                    "deleteProsodyModel" -> {
                        val path = call.argument<String>("modelPath").orEmpty()
                        ProsodyModelManager.deleteModelAsync(applicationContext, path) { payload, error ->
                            runOnUiThread {
                                if (error != null) {
                                    result.error("INTERNAL", error.message ?: "Failed to delete prosody model", null)
                                } else {
                                    result.success(payload)
                                }
                            }
                        }
                    }
                    else -> result.notImplemented()
                }
            }
    }

    private fun runVoiceEnrollAsync(
        threadName: String,
        setAsDefault: Boolean,
        result: MethodChannel.Result,
        block: (cancelTokenPtr: Long) -> VoiceOperationResult,
    ) {
        Thread({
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
                runOnUiThread {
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
        }, threadName).start()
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
                VoicePreferences.setDefaultVoiceId(applicationContext, voice.voiceId)
            }
            runOnUiThread { result.success(voice.toMap()) }
        } else {
            runOnUiThread {
                result.error(
                    op.errorCode ?: EngineBridge.mapStatusToErrorCode(op.status),
                    op.errorMessage ?: EngineBridge.mapStatusToMessage(op.status),
                    null,
                )
            }
        }
    }

    override fun onRequestPermissionsResult(
        requestCode: Int,
        permissions: Array<out String>,
        grantResults: IntArray,
    ) {
        if (::roleMedia.isInitialized && roleMedia.onRequestPermissionsResult(requestCode, grantResults)) {
            return
        }
        if (requestCode == REQUEST_CODE_RECORD_AUDIO) {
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
            return
        }
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
    }

    private fun runSelfCheck(result: MethodChannel.Result) {
        val id = selfCheckGate.begin() ?: return result.success(null)
        selfCheckId = id
        selfCheckClip = null
        Diagnostics.selfCheck = null
        Thread({
            val clip = runCatching { PublicSelfCheck.run(applicationContext) }.getOrNull()
            // Capture the completed run before releasing the gate. A later run
            // must never supply the verdict for this clip.
            val snapshot = runCatching { buildDiagnosticSnapshot(applicationContext) }.getOrNull()
            runOnUiThread {
                val alive = !activityDestroyed.get()
                val exportable = alive && snapshot != null && clip != null
                selfCheckGate.complete(exportable)
                if (alive) {
                    selfCheckClip = if (exportable) clip else null
                    result.success(snapshot?.toMap(if (exportable) id else null))
                }
            }
        }, "BellbirdSelfCheck").start()
    }

    private fun exportSelfCheck(id: Any?, result: MethodChannel.Result) {
        if (id != selfCheckId.toString() || selfCheckClip == null || !selfCheckGate.beginExport(selfCheckId)) {
            return result.success(false)
        }
        pendingExport = result
        try {
            startActivityForResult(Intent(Intent.ACTION_CREATE_DOCUMENT).apply {
                addCategory(Intent.CATEGORY_OPENABLE)
                type = "audio/wav"
                putExtra(Intent.EXTRA_TITLE, "Bellbird-Self-Check.wav")
            }, REQ_SAVE_SELF_CHECK)
        } catch (_: Exception) {
            pendingExport = null
            selfCheckGate.endExport()
            result.success(false)
        }
    }

    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        if (requestCode == REQ_SAVE_SELF_CHECK) {
            val result = pendingExport ?: return
            pendingExport = null
            val uri = data?.data
            val clip = selfCheckClip
            if (resultCode != Activity.RESULT_OK || uri == null || uri.scheme != "content" || clip == null) {
                selfCheckGate.endExport()
                result.success(if (resultCode == Activity.RESULT_CANCELED) null else false)
                return
            }
            Thread({
                val saved = runCatching {
                    checkNotNull(contentResolver.openOutputStream(uri, "wt")).use(clip::writeTo)
                }.isSuccess
                runOnUiThread {
                    selfCheckGate.endExport()
                    if (!activityDestroyed.get()) result.success(saved)
                }
            }, "BellbirdSaveSelfCheck").start()
            return
        }
        if (::roleMedia.isInitialized && roleMedia.onResult(requestCode, resultCode, data)) return
        if (requestCode == REQUEST_CODE_PICK_AUDIO) {
            val pending = pendingAudioPick
            pendingAudioPick = null
            if (pending != null) {
                val uri = if (resultCode == Activity.RESULT_OK) data?.data else null
                if (uri == null) {
                    pending.result.error("CANCELLED", "Audio file selection cancelled", null)
                } else {
                    runVoiceEnrollAsync("BellbirdImportUri", pending.setAsDefault, pending.result) { token ->
                        EngineBridge.createVoiceFromAudioUri(
                            context = applicationContext,
                            displayName = pending.displayName,
                            uri = uri,
                            languageTag = pending.languageTag,
                            isCancelled = { activityDestroyed.get() },
                            cancelTokenPtr = token,
                        )
                    }
                }
            }
            return
        }
        if (requestCode == REQ_IMPORT_PROSODY_MODEL) {
            val pending = pendingImportResult
            pendingImportResult = null
            if (pending == null || activityDestroyed.get()) return
            val uri = if (resultCode == Activity.RESULT_OK) data?.data else null
            if (uri == null) {
                pending.success(mapOf("ok" to false, "cancelled" to true))
                return
            }
            ProsodyModelManager.importFromUriAsync(applicationContext, uri) { payload, error ->
                runOnUiThread {
                    if (activityDestroyed.get()) return@runOnUiThread
                    if (error != null) {
                        pending.error("INTERNAL", error.message ?: "Failed to import prosody model", null)
                    } else {
                        pending.success(payload)
                    }
                }
            }
            return
        }
        super.onActivityResult(requestCode, resultCode, data)
    }

    override fun onPause() {
        super.onPause()
        if (::roleMedia.isInitialized) {
            roleMedia.stop()
        }
        if (::previewPlayer.isInitialized) {
            previewPlayer.stop(emitIdle = true)
        }
        if (::voiceRecorder.isInitialized && voiceRecorder.isRecording()) {
            voiceRecorder.cancelAsync()
        }
    }

    override fun onDestroy() {
        activityDestroyed.set(true)
        selfCheckClip = null
        pendingExport?.let {
            pendingExport = null
            selfCheckGate.endExport()
            it.success(null)
        }
        synchronized(enrollCancelLock) {
            for (tok in activeEnrollTokens) {
                EngineBridge.nativeCancel(tok)
            }
        }
        if (::roleMedia.isInitialized) {
            roleMedia.destroy()
        } else if (::voiceRecorder.isInitialized) {
            voiceRecorder.cancelAsync()
        }
        pendingRecordStartResult?.error("CANCELLED", "Activity destroyed", null)
        pendingRecordStartResult = null
        pendingAudioPick?.result?.error("CANCELLED", "Activity destroyed", null)
        pendingAudioPick = null
        pendingImportResult?.success(mapOf("ok" to false, "cancelled" to true))
        pendingImportResult = null
        if (::previewPlayer.isInitialized) {
            previewPlayer.stop(emitIdle = false)
        }
        super.onDestroy()
    }

    private fun canOpen(intent: Intent): Boolean {
        val info = packageManager.resolveActivity(intent, android.content.pm.PackageManager.MATCH_DEFAULT_ONLY)
            ?.activityInfo ?: return false
        return info.exported && info.enabled
    }

    private fun openHyperOsBatterySettings(): Boolean {
        val candidates = listOf(
            Intent().apply {
                component = ComponentName(
                    "com.miui.powerkeeper",
                    "com.miui.powerkeeper.ui.HiddenAppsConfigActivity",
                )
                putExtra("package_name", packageName)
                putExtra("package_label", "Bellbird")
            },
            Intent("miui.intent.action.POWER_HIDE_MODE_APP_LIST"),
            Intent(Settings.ACTION_IGNORE_BATTERY_OPTIMIZATION_SETTINGS),
            appDetailsIntent(),
        )
        return launchFirstResolvable(candidates)
    }

    private fun autoStartIntents() = listOf(
        Intent().apply {
            component = ComponentName(
                "com.miui.securitycenter",
                "com.miui.permcenter.autostart.AutoStartManagementActivity",
            )
        },
        Intent("miui.intent.action.OP_AUTO_START"),
    )

    private fun appDetailsIntent(): Intent =
        Intent(Settings.ACTION_APPLICATION_DETAILS_SETTINGS).apply {
            data = Uri.fromParts("package", packageName, null)
        }

    private fun openExternalUrl(rawUrl: String?): Boolean {
        if (!isAllowedExternalUrl(rawUrl)) return false
        val intent = Intent(Intent.ACTION_VIEW, Uri.parse(rawUrl!!.trim())).apply {
            addCategory(Intent.CATEGORY_BROWSABLE)
            addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        }
        return try {
            startActivity(intent)
            true
        } catch (_: ActivityNotFoundException) {
            false
        } catch (_: SecurityException) {
            false
        } catch (_: Exception) {
            false
        }
    }

    private fun launchFirstResolvable(intents: List<Intent>): Boolean {
        for (intent in intents) {
            try {
                intent.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
                startActivity(intent)
                return true
            } catch (_: Exception) {
                // Try next fallback intent
            }
        }
        return false
    }
}
