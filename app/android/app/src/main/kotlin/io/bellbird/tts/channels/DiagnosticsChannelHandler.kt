package io.bellbird.tts.channels

import android.app.Activity
import android.content.ActivityNotFoundException
import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.net.Uri
import android.provider.Settings
import io.bellbird.tts.EngineBridge
import io.bellbird.tts.PendingReply
import io.bellbird.tts.TtsMethodHandler
import io.bellbird.tts.diagnostics.Diagnostics
import io.bellbird.tts.diagnostics.Outcome
import io.bellbird.tts.diagnostics.PublicSelfCheck
import io.bellbird.tts.diagnostics.SelfCheckGate
import io.bellbird.tts.diagnostics.benchmarkDurationMs
import io.bellbird.tts.diagnostics.buildDiagnosticSnapshot
import io.bellbird.tts.diagnostics.computeRealTimeFactor
import io.bellbird.tts.packaging.BbpackInstaller
import io.bellbird.tts.packaging.DeviceModelGuide
import io.bellbird.tts.packaging.isAllowedExternalUrl
import io.bellbird.tts.packaging.isQttsFilename
import io.bellbird.tts.speech.VoicePreferences
import io.bellbird.tts.submitOrCancel
import io.flutter.plugin.common.MethodCall
import io.flutter.plugin.common.MethodChannel
import java.io.File
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.ExecutorService
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicReference

internal fun isBenchmarkTargetStillInstalled(
    modelsDir: File,
    boundaryDir: File,
    modelSourceKey: String,
    modelName: String,
    trustedPublicKeys: List<ByteArray>,
    currentAppVersionCode: Long,
    deviceHexagonArch: String,
    expectedLocalFileStamp: String? = null,
): Boolean {
    val source = modelSourceKey.trim()
    val name = modelName.trim()
    if (name.isEmpty()) return false
    return when {
        source == "private_files" -> {
            if (!isQttsFilename(name)) return false
            val f = File(modelsDir, name)
            if (!f.isFile || BbpackInstaller.hasSymlinkInRelativeChain(modelsDir, name)) {
                return false
            }
            val expected = expectedLocalFileStamp?.trim().orEmpty()
            if (expected.isEmpty()) return false
            BbpackInstaller.computeLocalQttsStamp(f) == expected
        }
        source.startsWith("bbpack:") -> {
            val parts = source.split(':')
            if (parts.size != 3 || !BbpackInstaller.isSafePackId(parts[1])) return false
            val packDir = File(modelsDir, parts[1])
            if (!packDir.isDirectory) return false
            val verified = BbpackInstaller.verifyInstalledPackDir(
                packDir = packDir,
                boundaryDir = boundaryDir,
                trustedPublicKeys = trustedPublicKeys,
                currentAppVersionCode = currentAppVersionCode,
                deviceHexagonArch = deviceHexagonArch,
            )
            verified != null &&
                verified.sourceKey == source &&
                verified.manifest.modelFile == name
        }
        else -> true
    }
}

internal fun safeGetEngineStatus(context: Context): Map<String, Any?> = try {
    EngineBridge.installBreadcrumb(context)
    if (EngineBridge.isCrashLoopDeferred() && !EngineBridge.isInitialized()) {
        EngineBridge.getCachedEngineStatus()
    } else {
        EngineBridge.getEngineStatus(context)
    }
} catch (t: Throwable) {
    Diagnostics.recordInitThrowable(t)
    hashMapOf(
        "ready" to false,
        "modality" to "unknown",
        "engineGeneration" to 0L,
        "modelName" to "",
        "modelSourceKey" to "",
        "localFileStamp" to "",
        "error" to t.javaClass.simpleName,
        "htpActive" to false,
        "supportsBatch4" to false,
        "supportsStyleControl" to false,
        "supportsVoiceCloning" to false,
        "initState" to Diagnostics.engine.init.name,
        "recovery" to io.bellbird.tts.diagnostics.CrashLoopGuard.state.name,
    )
}

internal enum class ExportPhase {
    AWAITING_PICKER,
    WRITING,
}

internal class ExportSlot<T>(
    val owner: Any,
    val requestCode: Int,
    val isSelfCheckWav: Boolean,
    val payload: T,
    val phase: ExportPhase,
)

/** Thread-safe single-flight coordinator spanning picker display and background write. */
internal class ExportCoordinator<T> {
    private val slot = AtomicReference<ExportSlot<T>?>(null)
    private val nextSeq = AtomicInteger(0)

    fun tryBegin(owner: Any, isSelfCheckWav: Boolean, payload: T): ExportSlot<T>? {
        if (slot.get() != null) return null
        val code = DiagnosticsChannelHandler.REQ_SAVE_EXPORT_MIN + (nextSeq.getAndIncrement() and 63)
        val next = ExportSlot(owner, code, isSelfCheckWav, payload, ExportPhase.AWAITING_PICKER)
        return if (slot.compareAndSet(null, next)) next else null
    }

    fun awaitingFor(owner: Any, requestCode: Int): ExportSlot<T>? {
        val cur = slot.get() ?: return null
        return if (cur.phase == ExportPhase.AWAITING_PICKER && cur.owner === owner && cur.requestCode == requestCode) {
            cur
        } else {
            null
        }
    }

    fun cancelAwaitingPicker(expected: ExportSlot<T>): Boolean =
        expected.phase == ExportPhase.AWAITING_PICKER && slot.compareAndSet(expected, null)

    fun transitionToWriting(expected: ExportSlot<T>): ExportSlot<T>? {
        if (expected.phase != ExportPhase.AWAITING_PICKER) return null
        val next = ExportSlot(
            expected.owner,
            expected.requestCode,
            expected.isSelfCheckWav,
            expected.payload,
            ExportPhase.WRITING,
        )
        return if (slot.compareAndSet(expected, next)) next else null
    }

    fun finishWriting(token: ExportSlot<T>): Boolean =
        token.phase == ExportPhase.WRITING && slot.compareAndSet(token, null)

    /** Clear only this owner's AWAITING_PICKER slot; leave WRITING and other owners untouched. */
    fun destroyAwaitingPicker(owner: Any): ExportSlot<T>? {
        while (true) {
            val cur = slot.get() ?: return null
            if (cur.phase != ExportPhase.AWAITING_PICKER || cur.owner !== owner) return null
            if (slot.compareAndSet(cur, null)) return cur
        }
    }

    fun current(): ExportSlot<T>? = slot.get()
}

internal class PendingExport(
    val pending: PendingReply,
    val reportBytes: ByteArray? = null,
)

internal fun encodeExportReportUtf8(
    raw: Any?,
    maxBytes: Int = DiagnosticsChannelHandler.MAX_EXPORT_REPORT_BYTES,
): ByteArray? {
    if (raw !is String || raw.isEmpty() || raw.length > maxBytes) return null
    val bytes = raw.toByteArray(Charsets.UTF_8)
    return if (bytes.size <= maxBytes) bytes else null
}

internal class DiagnosticsChannelHandler(
    private val activity: Activity,
    private val appContext: Context,
    private val executor: ExecutorService,
    private val activityDestroyed: AtomicBoolean,
) : TtsMethodHandler {
    companion object {
        internal const val REQ_SAVE_EXPORT_MIN = 4200
        internal const val REQ_SAVE_EXPORT_MAX = 4263
        internal const val MAX_EXPORT_REPORT_BYTES = 128 * 1024
        internal fun isExportRequestCode(code: Int): Boolean = code in REQ_SAVE_EXPORT_MIN..REQ_SAVE_EXPORT_MAX
        private val selfCheckGate = SelfCheckGate()
        private val exportCoordinator = ExportCoordinator<PendingExport>()
    }

    private val pendingReplies = ConcurrentHashMap.newKeySet<PendingReply>()
    private var selfCheckId = 0L
    private var selfCheckClip: PublicSelfCheck? = null

    private fun registerReply(result: MethodChannel.Result, cancelPayload: Any?): PendingReply {
        val pending = PendingReply(result, cancelPayload)
        pendingReplies.add(pending)
        return pending
    }

    private fun completeReply(
        pending: PendingReply,
        payload: Any?,
        synchronous: Boolean = false,
    ) {
        if (synchronous) {
            pendingReplies.remove(pending)
            pending.complete(payload)
            return
        }
        activity.runOnUiThread {
            pendingReplies.remove(pending)
            pending.complete(payload)
        }
    }

    override fun handle(call: MethodCall, result: MethodChannel.Result): Boolean {
        when (call.method) {
            "runSelfCheck" -> {
                if (call.arguments != null) result.success(null) else runSelfCheck(result)
            }
            "runModelBenchmark" -> runModelBenchmark(result)
            "getModelBenchmarks" -> {
                val pending = registerReply(result, cancelPayload = emptyMap<String, Any?>())
                executor.submitOrCancel(
                    isDestroyed = activityDestroyed::get,
                    onRejected = { completeReply(pending, emptyMap<String, Any?>(), synchronous = true) },
                ) {
                    val records = runCatching { VoicePreferences.loadModelBenchmarks(appContext) }
                        .getOrDefault(emptyMap())
                    completeReply(pending, records)
                }
            }
            "exportSelfCheck" -> exportSelfCheck(call.arguments, result)
            "exportDiagnosticsReport" -> exportDiagnosticsReport(call.arguments, result)
            "discardSelfCheck" -> {
                if (call.arguments == selfCheckId.toString()) selfCheckClip = null
                result.success(null)
            }
            "getStartupSnapshot" -> {
                val appearance = VoicePreferences.getLastUiAppearance(appContext)
                result.success(
                    mapOf(
                        "appLanguage" to VoicePreferences.getAppLanguage(appContext),
                        "readingSetup" to readingSetupMap(),
                        "paletteKey" to appearance.paletteKey,
                        "title" to appearance.title,
                        "modality" to appearance.modality,
                        "modelLabel" to appearance.modelLabel,
                    ),
                )
            }
            "saveUiAppearance" -> {
                VoicePreferences.saveLastUiAppearance(
                    appContext,
                    paletteKey = call.argument<String>("paletteKey"),
                    title = call.argument<String>("title"),
                    modality = call.argument<String>("modality"),
                    modelLabel = call.argument<String>("modelLabel"),
                )
                result.success(null)
            }
            "getDiagnosticSnapshot" -> {
                executor.submitOrCancel(
                    isDestroyed = activityDestroyed::get,
                    onRejected = { result.success(null) },
                ) {
                    val snapshot = runCatching { buildDiagnosticSnapshot(appContext) }.getOrNull()
                    activity.runOnUiThread { result.success(snapshot?.toMap()) }
                }
            }
            "getEngineStatus" -> {
                executor.submitOrCancel(
                    isDestroyed = activityDestroyed::get,
                    onRejected = { result.error("CANCELLED", "Activity destroyed", null) },
                ) {
                    val status = safeGetEngineStatus(appContext)
                    activity.runOnUiThread { result.success(status) }
                }
            }
            "retryAfterCrashLoop" -> {
                executor.submitOrCancel(
                    isDestroyed = activityDestroyed::get,
                    onRejected = { result.error("CANCELLED", "Activity destroyed", null) },
                ) {
                    val status = runCatching { EngineBridge.retryAfterCrashLoop(appContext) }
                        .getOrElse { t ->
                            Diagnostics.recordInitThrowable(t)
                            EngineBridge.getCachedEngineStatus()
                        }
                    activity.runOnUiThread { result.success(status) }
                }
            }
            "getDeviceModelGuideInfo" -> {
                executor.submitOrCancel(
                    isDestroyed = activityDestroyed::get,
                    onRejected = { result.error("CANCELLED", "Activity destroyed", null) },
                ) {
                    val info = DeviceModelGuide.collect(appContext)
                    activity.runOnUiThread { result.success(info.toMap()) }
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
        if (!isExportRequestCode(requestCode)) return false
        val slot = exportCoordinator.awaitingFor(this, requestCode) ?: return true
        val isWav = slot.isSelfCheckWav
        val uri = data?.data
        val clip = if (isWav) selfCheckClip else null
        val reportBytes = if (isWav) null else slot.payload.reportBytes
        val payloadReady = if (isWav) clip != null else reportBytes != null
        if (resultCode != Activity.RESULT_OK || uri == null || uri.scheme != "content" || !payloadReady) {
            if (!exportCoordinator.cancelAwaitingPicker(slot)) return true
            if (isWav) selfCheckGate.endExport()
            completeReply(
                slot.payload.pending,
                if (resultCode == Activity.RESULT_CANCELED) null else false,
                synchronous = true,
            )
            return true
        }
        val writing = exportCoordinator.transitionToWriting(slot) ?: return true
        executor.submitOrCancel(
            isDestroyed = activityDestroyed::get,
            onRejected = {
                if (exportCoordinator.finishWriting(writing) && writing.isSelfCheckWav) {
                    selfCheckGate.endExport()
                }
                completeReply(writing.payload.pending, false, synchronous = true)
            },
        ) {
            var saved = false
            try {
                saved = runCatching {
                    checkNotNull(activity.contentResolver.openOutputStream(uri, "wt")).use { out ->
                        if (writing.isSelfCheckWav) clip!!.writeTo(out) else out.write(reportBytes!!)
                    }
                }.isSuccess
            } finally {
                val finalSaved = saved
                activity.runOnUiThread {
                    if (exportCoordinator.finishWriting(writing) && writing.isSelfCheckWav) {
                        selfCheckGate.endExport()
                    }
                    completeReply(
                        writing.payload.pending,
                        if (activityDestroyed.get()) null else finalSaved,
                        synchronous = true,
                    )
                }
            }
        }
        return true
    }

    override fun onDestroy() {
        selfCheckClip = null
        exportCoordinator.destroyAwaitingPicker(this)?.let { slot ->
            if (slot.isSelfCheckWav) selfCheckGate.endExport()
            completeReply(slot.payload.pending, null, synchronous = true)
        }
        for (pending in pendingReplies.toList()) {
            completeReply(pending, pending.cancelPayload, synchronous = true)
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
        Diagnostics.lastPerfTrace = null
        val pending = registerReply(result, cancelPayload = null)
        executor.submitOrCancel(
            isDestroyed = activityDestroyed::get,
            onRejected = {
                selfCheckGate.complete(false)
                completeReply(pending, null, synchronous = true)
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
                    completeReply(
                        pending,
                        snapshot?.toMap(if (exportable) id else null),
                        synchronous = true,
                    )
                } else {
                    completeReply(pending, null, synchronous = true)
                }
            }
        }
    }

    private fun runModelBenchmark(result: MethodChannel.Result) {
        if (selfCheckGate.begin() == null) {
            result.success(mapOf("ok" to false, "code" to "BUSY"))
            return
        }
        selfCheckClip = null
        Diagnostics.selfCheck = null
        Diagnostics.lastPerfTrace = null
        val cancelPayload = mapOf("ok" to false, "code" to "CANCELLED")
        val pending = registerReply(result, cancelPayload = cancelPayload)
        executor.submitOrCancel(
            isDestroyed = activityDestroyed::get,
            onRejected = {
                selfCheckGate.complete(false)
                completeReply(pending, cancelPayload, synchronous = true)
            },
        ) {
            var payload: Map<String, Any?> = mapOf("ok" to false, "code" to "FAILED")
            try {
                var initOk = false
                var isMusic = false
                var musicResult: io.bellbird.tts.diagnostics.MusicSelfCheckResult? = null
                var clip: PublicSelfCheck? = null
                PublicSelfCheck.withPerfCapture(appContext) {
                    initOk = runCatching { EngineBridge.ensureInitialized(appContext) }.getOrDefault(false)
                    isMusic = initOk && runCatching { EngineBridge.isMusicModalityActive() }.getOrDefault(false)
                    musicResult = if (initOk && isMusic) runCatching { PublicSelfCheck.runMusic(appContext) }.getOrNull() else null
                    clip = if (initOk && !isMusic) runCatching { PublicSelfCheck.run(appContext) }.getOrNull() else null
                }
                val check = if (!isMusic) Diagnostics.selfCheck else null
                val snap = clip?.snapshot ?: EngineBridge.currentSnapshot()
                val guide = runCatching { DeviceModelGuide.hardware() }.getOrNull()
                val rtf = if (isMusic) musicResult?.rtf else computeRealTimeFactor(benchmarkDurationMs(check), check?.audioMs ?: 0.0)
                val firstPcmMs = if (isMusic) musicResult?.firstPcmMs else check?.firstPcmMs
                val modelName = snap?.modelName.orEmpty().trim()
                val modelSourceKey = snap?.modelSourceKey.orEmpty().trim()
                val htpActive = if (isMusic) {
                    runCatching { EngineBridge.isHtpActiveIfInitialized() }.getOrDefault(false)
                } else {
                    clip?.htpActive == true
                }
                val passed = if (isMusic) {
                    musicResult != null && rtf != null && modelName.isNotEmpty()
                } else {
                    clip != null && check?.outcome == Outcome.DONE && rtf != null && modelName.isNotEmpty()
                }
                payload = when {
                    snap == null -> mapOf("ok" to false, "code" to if (EngineBridge.isInitialized()) "FAILED" else "ENGINE_NOT_READY")
                    !passed || rtf == null -> mapOf("ok" to false, "code" to "FAILED")
                    else -> {
                        val chipCode = guide?.displaySocCode.orEmpty()
                        val hexagonArch = guide?.hexagonArch.orEmpty()
                        val testedAtMs = System.currentTimeMillis()
                        val stillInstalled = runCatching {
                            isBenchmarkTargetStillInstalled(
                                modelsDir = File(appContext.filesDir, "models"),
                                boundaryDir = appContext.filesDir,
                                modelSourceKey = modelSourceKey,
                                modelName = modelName,
                                trustedPublicKeys = BbpackInstaller.defaultTrustedPublicKeys(),
                                currentAppVersionCode = DeviceModelGuide.appVersionCode(appContext),
                                deviceHexagonArch = guide?.hexagonArch.orEmpty(),
                                expectedLocalFileStamp = snap.localFileStamp,
                            )
                        }.getOrDefault(false)
                        if (!stillInstalled) {
                            mapOf("ok" to false, "code" to "ENGINE_NOT_READY")
                        } else {
                            runCatching {
                                VoicePreferences.saveModelBenchmark(
                                    context = appContext,
                                    modelSourceKey = modelSourceKey,
                                    modelName = modelName,
                                    rtf = rtf,
                                    firstPcmMs = firstPcmMs,
                                    htpActive = htpActive,
                                    chipCode = chipCode,
                                    hexagonArch = hexagonArch,
                                    testedAtMs = testedAtMs,
                                )
                            }
                            buildMap {
                                put("ok", true)
                                put("code", "OK")
                                put("modelKey", VoicePreferences.benchmarkRecordKey(modelSourceKey, modelName))
                                put("modelName", modelName)
                                put("modelSourceKey", modelSourceKey)
                                put("rtf", rtf)
                                put("firstPcmMs", firstPcmMs)
                                put("htpActive", htpActive)
                                put("chipCode", chipCode)
                                put("hexagonArch", hexagonArch)
                                put("testedAtMs", testedAtMs)
                                if (isMusic) {
                                    put("modality", "music")
                                    put("benchmarkKind", "music_rtf")
                                    put("audioMs", musicResult?.audioMs)
                                }
                            }
                        }
                    }
                }
            } finally {
                // Always release the main-thread-only SelfCheckGate on the UI thread
                // after the worker finishes, even if the Activity is destroyed.
                val finalPayload = payload
                activity.runOnUiThread {
                    selfCheckGate.complete(false)
                    completeReply(
                        pending,
                        if (activityDestroyed.get()) cancelPayload else finalPayload,
                        synchronous = true,
                    )
                }
            }
        }
    }

    private fun launchCreateDocument(
        isSelfCheckWav: Boolean,
        export: PendingExport,
        mimeType: String,
        title: String,
        onAbort: () -> Unit,
    ) {
        val slot = exportCoordinator.tryBegin(this, isSelfCheckWav, export)
        if (slot == null) {
            onAbort()
            completeReply(export.pending, false, synchronous = true)
            return
        }
        try {
            @Suppress("DEPRECATION")
            activity.startActivityForResult(
                Intent(Intent.ACTION_CREATE_DOCUMENT).apply {
                    addCategory(Intent.CATEGORY_OPENABLE)
                    type = mimeType
                    putExtra(Intent.EXTRA_TITLE, title)
                },
                slot.requestCode,
            )
        } catch (_: Exception) {
            if (exportCoordinator.cancelAwaitingPicker(slot)) {
                onAbort()
                completeReply(export.pending, false, synchronous = true)
            }
        }
    }

    private fun exportSelfCheck(id: Any?, result: MethodChannel.Result) {
        if (id != selfCheckId.toString() || selfCheckClip == null || !selfCheckGate.beginExport(selfCheckId)) {
            return result.success(false)
        }
        val export = PendingExport(registerReply(result, null))
        launchCreateDocument(
            isSelfCheckWav = true,
            export = export,
            mimeType = "audio/wav",
            title = "Bellbird-Self-Check.wav",
            onAbort = selfCheckGate::endExport,
        )
    }

    private fun exportDiagnosticsReport(raw: Any?, result: MethodChannel.Result) {
        val bytes = encodeExportReportUtf8(raw) ?: return result.success(false)
        val export = PendingExport(registerReply(result, null), bytes)
        launchCreateDocument(
            isSelfCheckWav = false,
            export = export,
            mimeType = "text/plain",
            title = "Bellbird-Diagnostics.txt",
            onAbort = {},
        )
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
}
