package io.bellbird.tts.roles

import android.content.Context
import android.net.Uri
import android.util.Log
import io.bellbird.tts.EngineBridge
import io.bellbird.tts.engine.PlaybackAdmission
import io.bellbird.tts.speech.VoicePreferences
import org.json.JSONArray
import org.json.JSONObject

/**
 * Custom-voice CRUD, audio/WAV import/export, JSON parsing, and native status mapping extracted
 * from [EngineBridge]. All JNI `external fun native*` symbols remain on [EngineBridge].
 */
internal object CustomVoiceBridge {
    private const val TAG = "BellbirdCustomVoice"

    fun listCustomVoicesJson(context: Context): String {
        if (!EngineBridge.ensureInitialized(context)) return "[]"
        return EngineBridge.nativeListCustomVoicesJson()
    }

    fun listCustomVoices(context: Context): List<CustomVoiceEntry> {
        val raw = listCustomVoicesJson(context)
        val result = mutableListOf<CustomVoiceEntry>()
        try {
            val arr = JSONArray(raw)
            for (i in 0 until arr.length()) {
                val obj = arr.optJSONObject(i) ?: continue
                parseCustomVoiceObject(obj)?.let(result::add)
            }
        } catch (e: Exception) {
            Log.w(TAG, "Failed to parse custom voices JSON: ${e.message}")
        }
        return result
    }

    fun createVoiceFromPcm(
        context: Context,
        displayName: String,
        pcm: ShortArray,
        sampleRate: Int,
        languageTag: String? = "zh-CN",
        cancelTokenPtr: Long = 0L,
    ): VoiceOperationResult {
        if (!EngineBridge.ensureInitialized(context)) {
            return VoiceOperationResult(
                status = EngineBridge.STATUS_ERR_NOT_INIT,
                errorCode = "NOT_INITIALIZED",
                errorMessage = EngineBridge.currentInitError() ?: "Voice engine is not initialized",
            )
        }
        val cleanName = displayName.trim()
        if (cleanName.isEmpty()) {
            return VoiceOperationResult(
                status = EngineBridge.STATUS_ERR_INVALID_ARG,
                errorCode = "INVALID_ARG",
                errorMessage = "Voice display name must not be empty",
            )
        }
        if (pcm.isEmpty() || sampleRate <= 0) {
            return VoiceOperationResult(
                status = EngineBridge.STATUS_ERR_INVALID_ARG,
                errorCode = "INVALID_ARG",
                errorMessage = "Reference audio is empty or has invalid sample rate",
            )
        }
        val cleanLang = languageTag?.trim()?.takeIf { it.isNotEmpty() }
        val outStatus = IntArray(1)
        var unsupported = false
        var notLoaded = false
        val rawJson = runAdmittedVoiceOp {
            EngineBridge.withStreamReadLock {
                if (!EngineBridge.nativeLoaded) {
                    notLoaded = true
                    null
                } else if (!EngineBridge.nativeSupportsVoiceCloning()) {
                    unsupported = true
                    null
                } else {
                    EngineBridge.nativeCreateVoiceFromPcm(
                        displayName = cleanName,
                        pcm = pcm,
                        sampleRate = sampleRate,
                        languageTag = cleanLang,
                        cancelTokenPtr = cancelTokenPtr,
                        outStatus = outStatus,
                    )
                }
            }
        }
        if (notLoaded) {
            return VoiceOperationResult(
                status = EngineBridge.STATUS_ERR_NOT_INIT,
                errorCode = "NOT_INITIALIZED",
                errorMessage = EngineBridge.currentInitError() ?: "Voice engine is not initialized",
            )
        }
        if (unsupported) {
            return VoiceOperationResult(
                status = EngineBridge.STATUS_ERR_INVALID_MODEL,
                errorCode = "UNSUPPORTED",
                errorMessage = "Active model does not include the voice-cloning audio encoder",
            )
        }
        return rawJson.fold(
            onFailure = { it },
            onSuccess = { json ->
                finishJsonOperation(
                    status = outStatus[0],
                    rawJson = json,
                    isAudioCreate = true,
                    parseErrorLabel = "created voice",
                )
            },
        )
    }

    fun createVoiceFromStyle(
        context: Context,
        displayName: String,
        controlPrompt: String,
        languageTag: String? = null,
        cancelTokenPtr: Long = 0L,
    ): VoiceOperationResult {
        if (!EngineBridge.ensureInitialized(context)) {
            return VoiceOperationResult(
                status = EngineBridge.STATUS_ERR_NOT_INIT,
                errorCode = "NOT_INITIALIZED",
                errorMessage = EngineBridge.currentInitError() ?: "Voice engine is not initialized",
            )
        }
        val cleanName = displayName.trim()
        if (cleanName.isEmpty()) {
            return VoiceOperationResult(
                status = EngineBridge.STATUS_ERR_INVALID_ARG,
                errorCode = "INVALID_ARG",
                errorMessage = "Voice display name must not be empty",
            )
        }
        val cleanPrompt = VoicePreferences.sanitizeControlPrompt(controlPrompt)
        if (cleanPrompt.isEmpty()) {
            return VoiceOperationResult(
                status = EngineBridge.STATUS_ERR_INVALID_ARG,
                errorCode = "INVALID_ARG",
                errorMessage = "Voice design control prompt must not be empty",
            )
        }
        val cleanLang = languageTag?.trim()?.takeIf { it.isNotEmpty() }
        val outStatus = IntArray(1)
        var unsupported = false
        var notLoaded = false
        val rawJson = runAdmittedVoiceOp {
            EngineBridge.withStreamReadLock {
                if (!EngineBridge.nativeLoaded) {
                    notLoaded = true
                    null
                } else if (!EngineBridge.nativeSupportsStyleControl() || !EngineBridge.nativeSupportsVoiceCloning()) {
                    unsupported = true
                    null
                } else {
                    EngineBridge.nativeCreateVoiceFromStyle(
                        displayName = cleanName,
                        controlPrompt = cleanPrompt,
                        languageTag = cleanLang,
                        cancelTokenPtr = cancelTokenPtr,
                        outStatus = outStatus,
                    )
                }
            }
        }
        if (notLoaded) {
            return VoiceOperationResult(
                status = EngineBridge.STATUS_ERR_NOT_INIT,
                errorCode = "NOT_INITIALIZED",
                errorMessage = EngineBridge.currentInitError() ?: "Voice engine is not initialized",
            )
        }
        if (unsupported) {
            return VoiceOperationResult(
                status = EngineBridge.STATUS_ERR_INVALID_MODEL,
                errorCode = "UNSUPPORTED",
                errorMessage = "Active model does not support voice design anchors",
            )
        }
        return rawJson.fold(
            onFailure = { it },
            onSuccess = { json ->
                finishJsonOperation(
                    status = outStatus[0],
                    rawJson = json,
                    isAudioCreate = false,
                    parseErrorLabel = "designed voice",
                )
            },
        )
    }

    fun createVoiceFromAudioUri(
        context: Context,
        displayName: String,
        uri: Uri,
        languageTag: String? = "zh-CN",
        isCancelled: () -> Boolean = { false },
        cancelTokenPtr: Long = 0L,
    ): VoiceOperationResult {
        val decoded = try {
            AudioImportDecoder.decodeUri(context, uri, isCancelled)
        } catch (_: InterruptedException) {
            Thread.currentThread().interrupt()
            return VoiceOperationResult(
                status = EngineBridge.STATUS_ERR_CANCELLED,
                errorCode = "CANCELLED",
                errorMessage = "Audio import cancelled",
            )
        } catch (e: Exception) {
            return VoiceOperationResult(
                status = EngineBridge.STATUS_ERR_INVALID_ARG,
                errorCode = "DECODE_ERROR",
                errorMessage = e.message ?: "Failed to decode audio file",
            )
        }
        return createVoiceFromPcm(
            context = context,
            displayName = displayName,
            pcm = decoded.samples,
            sampleRate = decoded.sampleRate,
            languageTag = languageTag,
            cancelTokenPtr = cancelTokenPtr,
        )
    }

    fun createVoiceFromAudioFile(
        context: Context,
        displayName: String,
        filePath: String,
        languageTag: String? = "zh-CN",
        isCancelled: () -> Boolean = { false },
        cancelTokenPtr: Long = 0L,
    ): VoiceOperationResult {
        val decoded = try {
            AudioImportDecoder.decodeFile(filePath, isCancelled)
        } catch (_: InterruptedException) {
            Thread.currentThread().interrupt()
            return VoiceOperationResult(
                status = EngineBridge.STATUS_ERR_CANCELLED,
                errorCode = "CANCELLED",
                errorMessage = "Audio import cancelled",
            )
        } catch (e: Exception) {
            return VoiceOperationResult(
                status = EngineBridge.STATUS_ERR_INVALID_ARG,
                errorCode = "DECODE_ERROR",
                errorMessage = e.message ?: "Failed to decode audio file",
            )
        }
        return createVoiceFromPcm(
            context = context,
            displayName = displayName,
            pcm = decoded.samples,
            sampleRate = decoded.sampleRate,
            languageTag = languageTag,
            cancelTokenPtr = cancelTokenPtr,
        )
    }

    fun deleteCustomVoice(context: Context, voiceId: String): Int {
        if (!EngineBridge.ensureInitialized(context)) return EngineBridge.STATUS_ERR_NOT_INIT
        val cleanId = voiceId.trim()
        if (cleanId.isEmpty()) return EngineBridge.STATUS_ERR_INVALID_ARG
        val status = EngineBridge.nativeDeleteCustomVoice(cleanId)
        EngineBridge.afterVoiceMutation(status)
        if (status == EngineBridge.STATUS_OK && VoicePreferences.getDefaultVoiceId(context) == cleanId) {
            val fallback = EngineBridge.listCachedVoices().firstOrNull()?.voiceId
            if (!fallback.isNullOrBlank()) {
                VoicePreferences.setDefaultVoiceId(context, fallback)
            }
        }
        return status
    }

    fun renameCustomVoice(
        context: Context,
        voiceId: String,
        displayName: String,
    ): VoiceOperationResult {
        if (!EngineBridge.ensureInitialized(context)) {
            return VoiceOperationResult(
                status = EngineBridge.STATUS_ERR_NOT_INIT,
                errorCode = "NOT_INITIALIZED",
                errorMessage = EngineBridge.currentInitError() ?: "Voice engine is not initialized",
            )
        }
        val cleanId = voiceId.trim()
        val cleanName = displayName.trim()
        if (cleanId.isEmpty() || cleanName.isEmpty()) {
            return VoiceOperationResult(
                status = EngineBridge.STATUS_ERR_INVALID_ARG,
                errorCode = "INVALID_ARG",
                errorMessage = "voiceId and displayName must not be empty",
            )
        }
        val outStatus = IntArray(1)
        val rawJson = EngineBridge.nativeRenameCustomVoice(cleanId, cleanName, outStatus)
        return finishJsonOperation(
            status = outStatus[0],
            rawJson = rawJson,
            isAudioCreate = false,
            parseErrorLabel = "renamed voice",
        )
    }

    fun importAnchorWav(
        context: Context,
        wavBytes: ByteArray,
        displayNameOverride: String? = null,
        cancelTokenPtr: Long = 0L,
    ): VoiceOperationResult {
        if (!EngineBridge.ensureInitialized(context)) {
            return VoiceOperationResult(
                status = EngineBridge.STATUS_ERR_NOT_INIT,
                errorCode = "NOT_INITIALIZED",
                errorMessage = EngineBridge.currentInitError() ?: "Voice engine is not initialized",
            )
        }
        if (wavBytes.isEmpty() || wavBytes.size.toLong() > MAX_BUNDLED_ANCHOR_BYTES) {
            return VoiceOperationResult(
                status = EngineBridge.STATUS_ERR_INVALID_ARG,
                errorCode = "INVALID_ARG",
                errorMessage = "Anchor WAV size out of bounds",
            )
        }
        val cleanName = displayNameOverride?.trim()?.takeIf { it.isNotEmpty() }
        val outStatus = IntArray(1)
        var unsupported = false
        var notLoaded = false
        val rawJson = runAdmittedVoiceOp {
            EngineBridge.withStreamReadLock {
                if (!EngineBridge.nativeLoaded) {
                    notLoaded = true
                    null
                } else if (!EngineBridge.nativeSupportsVoiceCloning()) {
                    unsupported = true
                    null
                } else {
                    EngineBridge.nativeImportAnchorWav(
                        wavBytes = wavBytes,
                        displayName = cleanName,
                        cancelTokenPtr = cancelTokenPtr,
                        outStatus = outStatus,
                    )
                }
            }
        }
        if (notLoaded) {
            return VoiceOperationResult(
                status = EngineBridge.STATUS_ERR_NOT_INIT,
                errorCode = "NOT_INITIALIZED",
                errorMessage = EngineBridge.currentInitError() ?: "Voice engine is not initialized",
            )
        }
        if (unsupported) {
            return VoiceOperationResult(
                status = EngineBridge.STATUS_ERR_INVALID_MODEL,
                errorCode = "UNSUPPORTED",
                errorMessage = "Active model does not support external voice anchors",
            )
        }
        return rawJson.fold(
            onFailure = { it },
            onSuccess = { json ->
                finishJsonOperation(
                    status = outStatus[0],
                    rawJson = json,
                    isAudioCreate = true,
                    parseErrorLabel = "imported anchor",
                )
            },
        )
    }

    fun exportAnchorWav(
        context: Context,
        voiceId: String,
        includeTranscript: Boolean = false,
    ): ByteArray? {
        if (!EngineBridge.ensureInitialized(context)) return null
        val cleanId = voiceId.trim()
        if (!isSafeCustomVoiceId(cleanId)) return null
        val outStatus = IntArray(1)
        val bytes = EngineBridge.nativeExportAnchorWav(cleanId, includeTranscript, outStatus)
        return if (outStatus[0] == EngineBridge.STATUS_OK && bytes != null && bytes.isNotEmpty()) {
            bytes
        } else {
            null
        }
    }

    private class AdmittedResult(
        val error: VoiceOperationResult?,
        val value: String?,
    ) {
        fun fold(
            onFailure: (VoiceOperationResult) -> VoiceOperationResult,
            onSuccess: (String?) -> VoiceOperationResult,
        ): VoiceOperationResult = if (error != null) onFailure(error) else onSuccess(value)
    }

    private fun runAdmittedVoiceOp(block: () -> String?): AdmittedResult {
        var timedOut = false
        var executed = false
        val value = PlaybackAdmission.npu.withPermit(
            enabled = EngineBridge.isHtpActiveIfInitialized(),
            cancelled = { Thread.currentThread().isInterrupted },
            onTimeout = { timedOut = true },
        ) {
            executed = true
            block()
        }
        return when {
            executed -> AdmittedResult(error = null, value = value)
            timedOut -> AdmittedResult(
                error = VoiceOperationResult(
                    status = EngineBridge.STATUS_ERR_INTERNAL,
                    errorCode = "BUSY",
                    errorMessage = "Voice engine is busy; please try again",
                ),
                value = null,
            )
            else -> AdmittedResult(
                error = VoiceOperationResult(
                    status = EngineBridge.STATUS_ERR_CANCELLED,
                    errorCode = "CANCELLED",
                    errorMessage = "Operation cancelled",
                ),
                value = null,
            )
        }
    }

    private fun finishJsonOperation(
        status: Int,
        rawJson: String?,
        isAudioCreate: Boolean,
        parseErrorLabel: String,
    ): VoiceOperationResult {
        EngineBridge.afterVoiceMutation(status)
        if (status != EngineBridge.STATUS_OK || rawJson.isNullOrBlank()) {
            val effectiveStatus = if (status != EngineBridge.STATUS_OK) status else EngineBridge.STATUS_ERR_INTERNAL
            return VoiceOperationResult(
                status = effectiveStatus,
                errorCode = mapStatusToErrorCode(effectiveStatus),
                errorMessage = mapStatusToMessage(effectiveStatus, isAudioCreate = isAudioCreate),
            )
        }
        val parsed = try {
            parseCustomVoiceObject(JSONObject(rawJson))
        } catch (e: Exception) {
            Log.w(TAG, "Failed to parse $parseErrorLabel JSON: ${e.message}")
            null
        }
        return if (parsed != null) {
            VoiceOperationResult(status = EngineBridge.STATUS_OK, voice = parsed)
        } else {
            VoiceOperationResult(
                status = EngineBridge.STATUS_ERR_INTERNAL,
                errorCode = "INTERNAL",
                errorMessage = "Failed to parse $parseErrorLabel metadata",
            )
        }
    }

    fun parseCustomVoiceObject(obj: JSONObject): CustomVoiceEntry? {
        val id = obj.optString("voice_id").trim()
        if (id.isEmpty()) return null
        return CustomVoiceEntry(
            voiceId = id,
            displayName = obj.optString("display_name", id),
            languageTag = obj.optString("language_tag", "zh-CN"),
            previewText = obj.optString("preview_text", ""),
            createdAtMs = obj.optLong("created_at_ms", 0L),
        )
    }

    fun mapStatusToErrorCode(status: Int): String = when (status) {
        EngineBridge.STATUS_ERR_NOT_INIT -> "NOT_INITIALIZED"
        EngineBridge.STATUS_ERR_INVALID_ARG -> "INVALID_ARG"
        EngineBridge.STATUS_ERR_INVALID_MODEL -> "UNSUPPORTED"
        EngineBridge.STATUS_ERR_UNKNOWN_VOICE -> "UNKNOWN_VOICE"
        EngineBridge.STATUS_ERR_CANCELLED -> "CANCELLED"
        else -> "INTERNAL"
    }

    fun mapStatusToMessage(status: Int, isAudioCreate: Boolean = false): String = when (status) {
        EngineBridge.STATUS_ERR_NOT_INIT -> "Voice engine is not initialized"
        EngineBridge.STATUS_ERR_INVALID_ARG -> if (isAudioCreate) {
            "Invalid voice input: check display name, voice limit, or provide >= 1.5s of clear speech"
        } else {
            "Invalid argument for custom voice operation"
        }
        EngineBridge.STATUS_ERR_INVALID_MODEL -> "Active model does not support custom voice creation"
        EngineBridge.STATUS_ERR_UNKNOWN_VOICE -> "Custom voice not found"
        EngineBridge.STATUS_ERR_CANCELLED -> "Operation cancelled"
        else -> "Custom voice operation failed (status=$status)"
    }
}
