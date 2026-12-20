package io.bellbird.tts

import android.app.Activity
import android.content.ActivityNotFoundException
import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.net.Uri
import android.provider.Settings
import io.flutter.plugin.common.MethodCall
import io.flutter.plugin.common.MethodChannel
import java.util.concurrent.ExecutorService
import java.util.concurrent.atomic.AtomicBoolean

internal class DiagnosticsChannelHandler(
    private val activity: Activity,
    private val appContext: Context,
    private val executor: ExecutorService,
    private val activityDestroyed: AtomicBoolean,
) : TtsMethodHandler {
    companion object {
        internal const val REQ_SAVE_SELF_CHECK = 4103
        private val selfCheckGate = SelfCheckGate()
    }

    private var selfCheckId = 0L
    private var selfCheckClip: PublicSelfCheck? = null
    private var pendingExport: MethodChannel.Result? = null

    override fun handle(call: MethodCall, result: MethodChannel.Result): Boolean {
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
                        "appLanguage" to VoicePreferences.getAppLanguage(appContext),
                        "readingSetup" to readingSetupMap(),
                        "paletteKey" to VoicePreferences.getLastUiPalette(appContext),
                        "title" to VoicePreferences.getLastUiTitle(appContext),
                    ),
                )
            }
            "saveUiAppearance" -> {
                VoicePreferences.saveLastUiAppearance(
                    appContext,
                    paletteKey = call.argument<String>("paletteKey"),
                    title = call.argument<String>("title"),
                )
                result.success(null)
            }
            "getDiagnosticSnapshot" -> {
                executor.submitOrCancel(
                    isDestroyed = activityDestroyed::get,
                    onRejected = { result.success(null) },
                ) {
                    val snapshot = runCatching { buildDiagnosticSnapshot(appContext) }.getOrNull()
                    postIfAlive { result.success(snapshot?.toMap()) }
                }
            }
            "getEngineStatus" -> {
                executor.submitOrCancel(
                    isDestroyed = activityDestroyed::get,
                    onRejected = { result.error("CANCELLED", "Activity destroyed", null) },
                ) {
                    val status = EngineBridge.getEngineStatus(appContext)
                    postIfAlive { result.success(status) }
                }
            }
            "getDeviceModelGuideInfo" -> {
                executor.submitOrCancel(
                    isDestroyed = activityDestroyed::get,
                    onRejected = { result.error("CANCELLED", "Activity destroyed", null) },
                ) {
                    val info = DeviceModelGuide.collect(appContext)
                    postIfAlive { result.success(info.toMap()) }
                }
            }
            "openExternalUrl" -> {
                result.success(openExternalUrl(call.argument<String>("url")))
            }
            "readingSetup" -> result.success(readingSetupMap())
            "openTtsSettings" -> {
                val general = call.argument<Boolean>("general") == true
                val destination = if (general) Settings.ACTION_SETTINGS else "com.android.settings.TTS_SETTINGS"
                val opened = launchFirstResolvable(listOf(Intent(destination)))
                if (opened) VoicePreferences.markSetupOpened(appContext)
                result.success(
                    when {
                        opened && general -> "general"
                        opened -> "tts"
                        !general && canOpen(Intent(Settings.ACTION_SETTINGS)) -> "manual"
                        else -> "failed"
                    },
                )
            }
            "openHyperOsBatterySettings" -> result.success(openHyperOsBatterySettings())
            "openHyperOsAutoStartSettings" -> result.success(launchFirstResolvable(autoStartIntents()))
            else -> return false
        }
        return true
    }

    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?): Boolean {
        if (requestCode != REQ_SAVE_SELF_CHECK) return false
        val result = pendingExport ?: return true
        pendingExport = null
        val uri = data?.data
        val clip = selfCheckClip
        if (resultCode != Activity.RESULT_OK || uri == null || uri.scheme != "content" || clip == null) {
            selfCheckGate.endExport()
            result.success(if (resultCode == Activity.RESULT_CANCELED) null else false)
            return true
        }
        executor.submitOrCancel(
            isDestroyed = activityDestroyed::get,
            onRejected = {
                selfCheckGate.endExport()
                if (!activityDestroyed.get()) result.success(false)
            },
        ) {
            val saved = runCatching {
                checkNotNull(activity.contentResolver.openOutputStream(uri, "wt")).use(clip::writeTo)
            }.isSuccess
            activity.runOnUiThread {
                selfCheckGate.endExport()
                if (!activityDestroyed.get()) result.success(saved)
            }
        }
        return true
    }

    override fun onDestroy() {
        selfCheckClip = null
        pendingExport?.let {
            pendingExport = null
            selfCheckGate.endExport()
            it.success(null)
        }
    }

    internal fun appDetailsIntent(): Intent =
        Intent(Settings.ACTION_APPLICATION_DETAILS_SETTINGS).apply {
            data = Uri.fromParts("package", activity.packageName, null)
        }

    internal fun launchFirstResolvable(intents: List<Intent>): Boolean {
        for (intent in intents) {
            try {
                intent.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
                activity.startActivity(intent)
                return true
            } catch (_: Exception) {
                // Try next fallback intent
            }
        }
        return false
    }

    private fun readingSetupMap(): Map<String, Any?> = mapOf(
        "enabled" to VoicePreferences.isDefaultSystemTts(appContext),
        "opened" to VoicePreferences.hasOpenedSetup(appContext),
        "autoStart" to autoStartIntents().any(::canOpen),
    )

    private fun runSelfCheck(result: MethodChannel.Result) {
        val id = selfCheckGate.begin() ?: return result.success(null)
        selfCheckId = id
        selfCheckClip = null
        Diagnostics.selfCheck = null
        executor.submitOrCancel(
            isDestroyed = activityDestroyed::get,
            onRejected = {
                selfCheckGate.complete(false)
                if (!activityDestroyed.get()) result.success(null)
            },
        ) {
            val clip = runCatching { PublicSelfCheck.run(appContext) }.getOrNull()
            // Capture the completed run before releasing the gate. A later run
            // must never supply the verdict for this clip.
            val snapshot = runCatching { buildDiagnosticSnapshot(appContext) }.getOrNull()
            activity.runOnUiThread {
                val alive = !activityDestroyed.get()
                val exportable = alive && snapshot != null && clip != null
                selfCheckGate.complete(exportable)
                if (alive) {
                    selfCheckClip = if (exportable) clip else null
                    result.success(snapshot?.toMap(if (exportable) id else null))
                }
            }
        }
    }

    private fun exportSelfCheck(id: Any?, result: MethodChannel.Result) {
        if (id != selfCheckId.toString() || selfCheckClip == null || !selfCheckGate.beginExport(selfCheckId)) {
            return result.success(false)
        }
        pendingExport = result
        try {
            @Suppress("DEPRECATION")
            activity.startActivityForResult(
                Intent(Intent.ACTION_CREATE_DOCUMENT).apply {
                    addCategory(Intent.CATEGORY_OPENABLE)
                    type = "audio/wav"
                    putExtra(Intent.EXTRA_TITLE, "Bellbird-Self-Check.wav")
                },
                REQ_SAVE_SELF_CHECK,
            )
        } catch (_: Exception) {
            pendingExport = null
            selfCheckGate.endExport()
            result.success(false)
        }
    }

    private fun canOpen(intent: Intent): Boolean {
        val info = activity.packageManager.resolveActivity(intent, PackageManager.MATCH_DEFAULT_ONLY)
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
                putExtra("package_name", activity.packageName)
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

    private fun openExternalUrl(rawUrl: String?): Boolean {
        if (!isAllowedExternalUrl(rawUrl)) return false
        val intent = Intent(Intent.ACTION_VIEW, Uri.parse(rawUrl!!.trim())).apply {
            addCategory(Intent.CATEGORY_BROWSABLE)
            addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        }
        return try {
            activity.startActivity(intent)
            true
        } catch (_: ActivityNotFoundException) {
            false
        } catch (_: SecurityException) {
            false
        } catch (_: Exception) {
            false
        }
    }

    private fun postIfAlive(block: () -> Unit) {
        activity.runOnUiThread {
            if (!activityDestroyed.get()) block()
        }
    }
}
