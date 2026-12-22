package io.bellbird.tts.channels

import android.app.Activity
import android.content.Context
import android.content.Intent
import io.bellbird.tts.TtsMethodHandler
import io.bellbird.tts.speech.ProsodyModelManager
import io.bellbird.tts.speech.VoicePreferences
import io.flutter.plugin.common.MethodCall
import io.flutter.plugin.common.MethodChannel
import java.util.concurrent.atomic.AtomicBoolean

internal class ProsodyChannelHandler(
    private val activity: Activity,
    private val appContext: Context,
    private val activityDestroyed: AtomicBoolean,
) : TtsMethodHandler {
    companion object {
        internal const val REQ_IMPORT_PROSODY_MODEL = 4201
    }

    private var pendingImportResult: MethodChannel.Result? = null

    override fun handle(call: MethodCall, result: MethodChannel.Result): Boolean {
        when (call.method) {
            "getProsodyStatus" -> {
                ProsodyModelManager.getStatusAsync(appContext) { payload, error ->
                    activity.runOnUiThread {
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
                    appContext,
                    mode,
                    intensity,
                    modelPath,
                ) { payload, error ->
                    activity.runOnUiThread {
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
                        activity.startActivityForResult(intent, REQ_IMPORT_PROSODY_MODEL)
                    } catch (e: Exception) {
                        pendingImportResult = null
                        result.success(mapOf("ok" to false, "error" to "无法打开文件选择器：${e.message}"))
                    }
                }
            }
            "deleteProsodyModel" -> {
                val path = call.argument<String>("modelPath").orEmpty()
                ProsodyModelManager.deleteModelAsync(appContext, path) { payload, error ->
                    activity.runOnUiThread {
                        if (error != null) {
                            result.error("INTERNAL", error.message ?: "Failed to delete prosody model", null)
                        } else {
                            result.success(payload)
                        }
                    }
                }
            }
            else -> return false
        }
        return true
    }

    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?): Boolean {
        if (requestCode != REQ_IMPORT_PROSODY_MODEL) return false
        val pending = pendingImportResult
        pendingImportResult = null
        if (pending == null || activityDestroyed.get()) return true
        val uri = if (resultCode == Activity.RESULT_OK) data?.data else null
        if (uri == null) {
            pending.success(mapOf("ok" to false, "cancelled" to true))
            return true
        }
        ProsodyModelManager.importFromUriAsync(appContext, uri) { payload, error ->
            activity.runOnUiThread {
                if (activityDestroyed.get()) return@runOnUiThread
                if (error != null) {
                    pending.error("INTERNAL", error.message ?: "Failed to import prosody model", null)
                } else {
                    pending.success(payload)
                }
            }
        }
        return true
    }

    override fun onDestroy() {
        pendingImportResult?.success(mapOf("ok" to false, "cancelled" to true))
        pendingImportResult = null
    }
}
