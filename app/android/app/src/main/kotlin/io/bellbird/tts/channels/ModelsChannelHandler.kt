package io.bellbird.tts.channels

import android.app.Activity
import android.content.Context
import android.content.Intent
import android.util.Log
import io.bellbird.tts.EngineBridge
import io.bellbird.tts.ModelDownloadService
import io.bellbird.tts.PendingReply
import io.bellbird.tts.TtsMethodHandler
import io.bellbird.tts.packaging.ActiveDownloadTracker
import io.bellbird.tts.packaging.BbpackInstaller
import io.bellbird.tts.packaging.DeviceModelGuide
import io.bellbird.tts.packaging.LocalModelImporter
import io.bellbird.tts.packaging.ModelDownloadManager
import io.bellbird.tts.packaging.isQttsFilename
import io.bellbird.tts.speech.ModelSwitchCoordinator
import io.bellbird.tts.speech.VoicePreferences
import io.bellbird.tts.speech.isLocalQttsTargetActive
import io.bellbird.tts.submitOrCancel
import io.flutter.plugin.common.MethodCall
import io.flutter.plugin.common.MethodChannel
import java.io.File
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.ExecutorService
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.atomic.AtomicReference

internal data class DownloadTerminalOutcome(
    val terminalEvent: Map<String, Any?>,
    val replyPayload: Map<String, Any?>,
)

/**
 * Extracts a safe `.bbpack` packId from `bbpack:<packId>[:<sha12>]`, or `null` otherwise.
 */
internal fun parseBbpackPackIdFromSourceKey(sourceKey: String?): String? {
    val trimmed = sourceKey?.trim().orEmpty()
    if (!trimmed.startsWith("bbpack:")) return null
    val packId = trimmed.removePrefix("bbpack:").substringBefore(':')
    return packId.takeIf { BbpackInstaller.isSafePackId(it) }
}

/**
 * Determines whether a completed download must activate / hot-reload the engine:
 * - Always activate when caller requested `activate = true` or engine is not initialized yet.
 * - Always force hot-reload when the saved packId or any replaced sibling packId is currently
 *   running in memory, so stale weights/handles are never left resident.
 */
internal fun shouldActivateDownloadedModel(
    activateRequested: Boolean,
    engineInitialized: Boolean,
    activeSourceKey: String?,
    savedPackId: String,
    replacedPackIds: List<String>,
): Boolean {
    if (activateRequested || !engineInitialized) return true
    val activePackId = parseBbpackPackIdFromSourceKey(activeSourceKey) ?: return false
    return activePackId == savedPackId || activePackId in replacedPackIds
}

/**
 * Pure-JVM coordinator for post-download activation under [ModelSwitchCoordinator]'s lock:
 * - Re-reads live engine state inside the lock.
 * - Forces hot reload whenever [savedPackId] or any [replacedPackIds] is currently running in
 *   memory, even if [downloadSwitchSeq] was superseded by a concurrent switch.
 * - Otherwise activates only when [activateRequested] or the engine is uninitialized AND
 *   [downloadSwitchSeq] is still latest.
 * - Strictly inactive updates run [onSkipInactive] without disturbing the active engine.
 */
internal fun resolveMigratedPreferredLocalModel(
    currentPreferred: String?,
    replacedPackIds: List<String>,
    savedPackId: String,
): String? {
    if (savedPackId.isEmpty() || !BbpackInstaller.isSafePackId(savedPackId)) return null
    if (currentPreferred == null || replacedPackIds.isEmpty()) return null
    val matchesReplaced = replacedPackIds.any { oldId ->
        currentPreferred == oldId || currentPreferred.startsWith("$oldId/")
    }
    return if (matchesReplaced) savedPackId else null
}

internal fun resolveDrainRollbackPreferredLocalModel(
    prevPreferred: String?,
    replacedPackIds: List<String>,
    savedPackId: String,
): String? = resolveMigratedPreferredLocalModel(
    currentPreferred = prevPreferred,
    replacedPackIds = replacedPackIds,
    savedPackId = savedPackId,
) ?: prevPreferred

internal fun normalizeForcedActivationOutcome(
    outcome: Triple<Boolean, Boolean, String?>,
): Triple<Boolean, Boolean, String?> =
    if (!outcome.first && !outcome.second && outcome.third == null) {
        Triple(false, false, "RELOAD_FAILED")
    } else {
        outcome
    }

internal fun <T> coordinatePostDownloadActivation(
    coordinator: ModelSwitchCoordinator,
    downloadSwitchSeq: Long,
    activateRequested: Boolean,
    savedPackId: String,
    replacedPackIds: List<String>,
    isEngineInitialized: () -> Boolean,
    readActiveSourceKey: () -> String?,
    onActivate: () -> T,
    onSuperseded: () -> T,
    onSkipInactive: () -> T,
): T {
    var shouldRun = false
    return coordinator.runIfLatestOrForced(
        requestSeq = downloadSwitchSeq,
        force = {
            val initializedNow = isEngineInitialized()
            val activePackId = parseBbpackPackIdFromSourceKey(readActiveSourceKey())
            val targetIsCurrentlyActive = initializedNow &&
                activePackId != null &&
                (activePackId == savedPackId || activePackId in replacedPackIds)
            shouldRun = targetIsCurrentlyActive || activateRequested || !initializedNow
            targetIsCurrentlyActive
        },
        onSuperseded = {
            if (shouldRun) onSuperseded() else onSkipInactive()
        },
        action = {
            if (!shouldRun) {
                onSkipInactive()
            } else {
                onActivate()
            }
        },
    )
}

/**
 * Runs a single-flight tracked download with strict finalization ordering across normal,
 * cancelled, and exceptional exits:
 * 1. Stop foreground service (`stopService`).
 * 2. Atomically record terminal `seq` and clear the active tracker snapshot.
 * 3. Release single-flight ownership (`releaseToken`).
 * 4. Dispatch the terminal event and complete the MethodChannel reply exactly once.
 */
internal fun runDownloadWithOrderedFinalization(
    token: Any,
    tracker: ActiveDownloadTracker,
    isCancelled: () -> Boolean,
    isEngineInitialized: () -> Boolean,
    buildFallbackEvent: (state: String, code: String, initialized: Boolean) -> Map<String, Any?>,
    fileName: String,
    stopService: () -> Unit,
    releaseToken: () -> Unit,
    completeReply: (Map<String, Any?>) -> Unit,
    buildFallbackReply: ((code: String, initialized: Boolean) -> Map<String, Any?>)? = null,
    block: () -> DownloadTerminalOutcome,
) {
    val outcome = try {
        block()
    } catch (_: Throwable) {
        val cancelled = runCatching(isCancelled).getOrDefault(false)
        val fallbackCode = if (cancelled) "CANCELLED" else "INTERNAL_ERROR"
        val fallbackState = if (cancelled) "cancelled" else "failed"
        val initializedNow = runCatching(isEngineInitialized).getOrDefault(false)
        DownloadTerminalOutcome(
            terminalEvent = buildFallbackEvent(fallbackState, fallbackCode, initializedNow),
            replyPayload = buildFallbackReply?.invoke(fallbackCode, initializedNow) ?: mapOf(
                "ok" to false,
                "code" to fallbackCode,
                "fileName" to fileName,
                "initialized" to initializedNow,
                "requiresRestart" to false,
            ),
        )
    }
    var prepared: Pair<Long, Map<String, Any?>>? = null
    try {
        runCatching(stopService)
        prepared = runCatching {
            tracker.clearAndPrepareTerminal(token, outcome.terminalEvent)
        }.getOrNull()
    } finally {
        runCatching(releaseToken)
    }
    if (prepared != null) {
        tracker.dispatchEvent(prepared.first, prepared.second)
    }
    completeReply(outcome.replyPayload)
}

/**
 * Picks the target to activate after a local folder or single-file import:
 * prefers the first compatible `.bbpack` pack directory, falling back to the first imported `.qtts`.
 */
internal fun pickLocalImportActivationTarget(
    imported: List<String>,
    modelsDir: File,
    boundaryDir: File,
    trustedPublicKeys: List<ByteArray>,
    currentAppVersionCode: Long,
    deviceHexagonArch: String,
    deviceNativeFp16: String = "",
    devicePhysicalVtcmMb: Int = 0,
): Pair<String, String?>? {
    for (name in imported) {
        if (!BbpackInstaller.isSafePackId(name)) continue
        val packDir = File(modelsDir, name)
        if (!packDir.isDirectory) continue
        val verified = BbpackInstaller.verifyInstalledPackDir(
            packDir = packDir,
            boundaryDir = boundaryDir,
            trustedPublicKeys = trustedPublicKeys,
            currentAppVersionCode = currentAppVersionCode,
            deviceHexagonArch = deviceHexagonArch,
            deviceNativeFp16 = deviceNativeFp16,
            devicePhysicalVtcmMb = devicePhysicalVtcmMb,
        )
        if (verified != null && verified.compatible) {
            return name to name
        }
    }
    for (name in imported) {
        if (isQttsFilename(name) && File(modelsDir, name).isFile) {
            return name to null
        }
    }
    return null
}

/**
 * Pure-JVM testable single-flight coordinator helper for local import execution:
 * acquires a shared [ModelDownloadManager.CancelToken] (mutually exclusive with online downloads),
 * registers the `local_import` / `copying` snapshot in [ActiveDownloadTracker], runs [importWork]
 * and optional [activate] under [runDownloadWithOrderedFinalization], and guarantees stop-FGS ->
 * prepare-terminal -> release-token -> dispatch-event -> reply ordering on every exit path.
 */
internal sealed class ReloadDrainOutcome {
    object Completed : ReloadDrainOutcome()
    object DrainFailed : ReloadDrainOutcome()
    object ReloadFailed : ReloadDrainOutcome()
}

/**
 * Pure-JVM hot-reload drain barrier helper.
 * Guarantees [beginReloadDrain] / [endReloadDrain] are always paired symmetrically
 * and refuses to invoke [reloadModel] when [stopPreviewAndDrain] fails or times out.
 */
internal fun executeModelReloadWithDrain(
    beginReloadDrain: () -> Unit,
    stopPreviewAndDrain: () -> Boolean,
    reloadModel: () -> Boolean,
    endReloadDrain: () -> Unit,
): ReloadDrainOutcome {
    beginReloadDrain()
    return try {
        val drained = runCatching { stopPreviewAndDrain() }.getOrDefault(false)
        if (!drained) {
            ReloadDrainOutcome.DrainFailed
        } else if (runCatching { reloadModel() }.getOrDefault(false)) {
            ReloadDrainOutcome.Completed
        } else {
            ReloadDrainOutcome.ReloadFailed
        }
    } finally {
        endReloadDrain()
    }
}

internal fun runUnifiedLocalImport(
    downloader: ModelDownloadManager,
    tracker: ActiveDownloadTracker,
    ownedTokenRef: AtomicReference<ModelDownloadManager.CancelToken?>,
    sessionId: String,
    requestId: Int?,
    allocateSwitchSeq: () -> Long = { 0L },
    startService: () -> Long,
    updateService: (fgsToken: Long, progress: Double, stage: String) -> Unit,
    stopService: (fgsToken: Long) -> Unit,
    isEngineInitialized: () -> Boolean,
    dispatchReply: (Map<String, Any?>) -> Unit,
    onRejectedSubmit: (block: () -> Unit) -> Boolean = { it(); true },
    cleanupImportedBenchmarks: ((imported: List<String>) -> Unit)? = null,
    onFailureLog: ((code: String) -> Unit)? = null,
    activationErrorRef: AtomicReference<String?>? = null,
    activate: ((imported: List<String>, switchSeq: Long, emitInitializing: () -> Unit) -> Pair<Boolean, Boolean>)? = null,
    importWork: (
        token: ModelDownloadManager.CancelToken,
        emitProgress: (stage: String, progress: Double, currentFileIndex: Int, totalFiles: Int) -> Unit,
    ) -> Map<String, Any?>,
): Boolean {
    val token = downloader.acquireDownloadToken() ?: run {
        dispatchReply(
            mapOf(
                "ok" to false,
                "code" to "BUSY",
                "importedFiles" to emptyList<String>(),
                "initialized" to isEngineInitialized(),
                "requiresRestart" to false,
            ),
        )
        return false
    }
    ownedTokenRef.set(token)
    val switchSeq = allocateSwitchSeq()
    tracker.begin(
        token = token,
        fileName = "",
        expectedBytes = -1L,
        requestId = requestId,
        source = "local_import",
        initialState = "copying",
        sessionId = sessionId,
        currentFileIndex = 1,
        totalFiles = 1,
    )
    val accepted = onRejectedSubmit {
        var fgsToken = 0L
        val lastProgress = AtomicReference(0.0)
        val lastFileIndex = AtomicReference(1)
        val lastTotalFiles = AtomicReference(1)
        runDownloadWithOrderedFinalization(
            token = token,
            tracker = tracker,
            isCancelled = token::isCancelled,
            isEngineInitialized = isEngineInitialized,
            buildFallbackEvent = { state, code, initializedNow ->
                if (state == "failed") {
                    runCatching { onFailureLog?.invoke(code) }
                }
                LocalModelImporter.buildLocalImportProgressEvent(
                    sessionId = sessionId,
                    stage = state,
                    progress = lastProgress.get(),
                    currentFileIndex = lastFileIndex.get(),
                    totalFiles = lastTotalFiles.get(),
                    requestId = requestId,
                    code = code,
                    initialized = initializedNow,
                    requiresRestart = false,
                )
            },
            buildFallbackReply = { code, initializedNow ->
                mapOf(
                    "ok" to false,
                    "code" to code,
                    "importedFiles" to emptyList<String>(),
                    "initialized" to initializedNow,
                    "requiresRestart" to false,
                )
            },
            fileName = "",
            stopService = {
                if (fgsToken != 0L) stopService(fgsToken)
            },
            releaseToken = {
                ownedTokenRef.compareAndSet(token, null)
                downloader.releaseDownloadToken(token)
            },
            completeReply = dispatchReply,
        ) {
            fgsToken = startService()
            val emitUiProgress: (String, Double, Int, Int) -> Unit =
                { stage, progress, currentFileIndex, totalFiles ->
                    if (!ActiveDownloadTracker.isTerminalState(stage)) {
                        lastProgress.set(progress)
                        lastFileIndex.set(currentFileIndex.coerceAtLeast(1))
                        lastTotalFiles.set(totalFiles.coerceAtLeast(1))
                        if (stage == "copying" ||
                            stage == "verifying" ||
                            stage == "extracting" ||
                            stage == "initializing"
                        ) {
                            updateService(fgsToken, progress, stage)
                        }
                        val event = LocalModelImporter.buildLocalImportProgressEvent(
                            sessionId = sessionId,
                            stage = stage,
                            progress = progress,
                            currentFileIndex = currentFileIndex,
                            totalFiles = totalFiles,
                            requestId = requestId,
                        )
                        tracker.update(token, event)
                    }
                }
            val outcome = importWork(token, emitUiProgress)
            val imported = (outcome["importedFiles"] as? List<*>)?.filterIsInstance<String>()
                ?: emptyList()
            if (imported.isNotEmpty()) {
                runCatching { cleanupImportedBenchmarks?.invoke(imported) }
            }
            var importOk = outcome["ok"] == true
            var errorCode = (outcome["errorCode"] as? String).orEmpty()
            var initialized = false
            var requiresRestart = false
            var activationError: String? = null
            if (importOk) {
                if (!downloader.sealCommittedIfNotCancelled(token)) {
                    importOk = false
                    errorCode = "CANCELLED"
                } else {
                    val activationOutcome = activate?.invoke(imported, switchSeq) {
                        emitUiProgress("initializing", 1.0, lastFileIndex.get(), lastTotalFiles.get())
                    }
                    if (activationOutcome != null) {
                        initialized = activationOutcome.first
                        requiresRestart = activationOutcome.second
                    }
                    activationError = activationErrorRef?.get()?.takeIf { it.isNotBlank() }
                    if (activationError != null) {
                        importOk = false
                        errorCode = activationError
                    }
                }
            }
            val terminalState = when {
                activationError != null -> "failed"
                importOk && initialized -> "completed"
                errorCode == "CANCELLED" -> "cancelled"
                else -> "failed"
            }
            val terminalCode = if (importOk) {
                "OK"
            } else {
                errorCode.ifEmpty { "FAILED" }
            }
            if (terminalState == "failed") {
                val logCode = if (importOk) "ACTIVATION_FAILED" else terminalCode
                runCatching { onFailureLog?.invoke(logCode) }
            }
            val terminalEvent = LocalModelImporter.buildLocalImportProgressEvent(
                sessionId = sessionId,
                stage = terminalState,
                progress = if (importOk) 1.0 else lastProgress.get(),
                currentFileIndex = lastFileIndex.get(),
                totalFiles = lastTotalFiles.get(),
                requestId = requestId,
                code = terminalCode,
                initialized = initialized,
                requiresRestart = requiresRestart,
                importedCount = imported.size,
            )
            val response = mapOf(
                "ok" to importOk,
                "code" to (if (importOk) null else errorCode.ifEmpty { null }),
                "importedFiles" to imported,
                "initialized" to initialized,
                "requiresRestart" to requiresRestart,
            )
            DownloadTerminalOutcome(
                terminalEvent = terminalEvent,
                replyPayload = response,
            )
        }
    }
    if (!accepted) {
        val initNow = runCatching(isEngineInitialized).getOrDefault(false)
        val prepared = try {
            runCatching {
                tracker.clearAndPrepareTerminal(
                    token,
                    LocalModelImporter.buildLocalImportProgressEvent(
                        sessionId = sessionId,
                        stage = "cancelled",
                        progress = 0.0,
                        currentFileIndex = 1,
                        totalFiles = 1,
                        requestId = requestId,
                        code = "CANCELLED",
                        initialized = initNow,
                        requiresRestart = false,
                        importedCount = 0,
                    ),
                )
            }.getOrNull()
        } finally {
            ownedTokenRef.compareAndSet(token, null)
            downloader.releaseDownloadToken(token)
        }
        if (prepared != null) {
            tracker.dispatchEvent(prepared.first, prepared.second)
        }
        dispatchReply(
            mapOf(
                "ok" to false,
                "code" to "CANCELLED",
                "importedFiles" to emptyList<String>(),
                "initialized" to initNow,
                "requiresRestart" to false,
            ),
        )
    }
    return accepted
}

internal class ModelsChannelHandler(
    private val activity: Activity,
    private val appContext: Context,
    private val executor: ExecutorService,
    private val activityDestroyed: AtomicBoolean,
    private val stopPreview: () -> Boolean = { true },
    private val beginReloadDrain: () -> Unit = {},
    private val endReloadDrain: () -> Unit = {},
    private val downloader: ModelDownloadManager = ModelDownloadManager.shared,
    private val activeDownloadTracker: ActiveDownloadTracker = ActiveDownloadTracker.shared,
) : TtsMethodHandler {
    companion object {
        internal const val REQ_IMPORT_MODEL_FOLDER = 4105
        internal const val REQ_IMPORT_MODEL_FILE = 4106
        private val modelSwitchCoordinator = ModelSwitchCoordinator()
        private val importSessionSeq = AtomicLong(0L)
    }

    private fun stopAudioAndReloadModel(): ReloadDrainOutcome = executeModelReloadWithDrain(
        beginReloadDrain = beginReloadDrain,
        stopPreviewAndDrain = stopPreview,
        reloadModel = { EngineBridge.reloadModel(appContext) },
        endReloadDrain = endReloadDrain,
    )

    private val pendingReplies = ConcurrentHashMap.newKeySet<PendingReply>()
    private val pendingImportRef = AtomicReference<PendingReply?>(null)
    private val pendingImportSessionIdRef = AtomicReference<String?>(null)
    private val pendingImportRequestIdRef = AtomicReference<Int?>(null)
    private val ownedDownloadToken = AtomicReference<ModelDownloadManager.CancelToken?>(null)

    private fun modelsDir(): File = File(appContext.filesDir, "models")

    private fun cancelledImportPayload(initialized: Boolean = false): Map<String, Any?> = mapOf(
        "ok" to false,
        "code" to "CANCELLED",
        "importedFiles" to emptyList<String>(),
        "initialized" to initialized,
        "requiresRestart" to false,
    )

    private fun removeBenchmarksForTarget(target: String) {
        if (target.isEmpty()) return
        if (isQttsFilename(target)) {
            VoicePreferences.removeModelBenchmarks(
                appContext,
                modelSourceKey = "private_files",
                modelName = target,
            )
        } else if (BbpackInstaller.isSafePackId(target)) {
            VoicePreferences.removeModelBenchmarks(
                appContext,
                packId = target,
            )
        }
    }

    private fun activateInstalledTargetLocked(
        savedPackId: String,
        savedName: String,
        preferredTarget: String,
        replacedPackIds: List<String> = emptyList(),
    ): Triple<Boolean, Boolean, String?> {
        val prevPreferred = VoicePreferences.getPreferredLocalModel(appContext)
        val rollbackPreferred = resolveDrainRollbackPreferredLocalModel(
            prevPreferred = prevPreferred,
            replacedPackIds = replacedPackIds,
            savedPackId = savedPackId,
        )
        VoicePreferences.setPreferredLocalModel(appContext, preferredTarget)
        val wasInitialized = EngineBridge.isInitialized()
        val reloadOutcome = if (!wasInitialized) {
            val ok = runCatching {
                EngineBridge.ensureInitialized(appContext)
            }.getOrDefault(false)
            if (ok) ReloadDrainOutcome.Completed else ReloadDrainOutcome.ReloadFailed
        } else {
            stopAudioAndReloadModel()
        }
        if (reloadOutcome == ReloadDrainOutcome.DrainFailed) {
            VoicePreferences.setPreferredLocalModel(appContext, rollbackPreferred)
            val readyNow = EngineBridge.getCachedEngineStatus()["ready"] == true
            return Triple(readyNow, false, "RELOAD_DRAIN_TIMEOUT")
        }
        val loadOk = reloadOutcome == ReloadDrainOutcome.Completed
        val status = EngineBridge.getCachedEngineStatus()
        val engineReady = status["ready"] == true
        val activeName = status["modelName"] as? String
        val activeSourceKey = status["modelSourceKey"] as? String
        val activeStamp = status["localFileStamp"] as? String
        val dir = modelsDir()
        val active = when {
            savedPackId.isNotEmpty() && BbpackInstaller.isSafePackId(savedPackId) -> {
                val hw = DeviceModelGuide.hardware()
                val verified = BbpackInstaller.verifyInstalledPackDir(
                    packDir = File(dir, savedPackId),
                    boundaryDir = appContext.filesDir,
                    trustedPublicKeys = BbpackInstaller.defaultTrustedPublicKeys(),
                    currentAppVersionCode = DeviceModelGuide.appVersionCode(appContext),
                    deviceHexagonArch = hw.hexagonArch,
                    deviceNativeFp16 = hw.nativeFp16,
                    devicePhysicalVtcmMb = hw.physicalVtcmMb,
                )
                engineReady &&
                    verified != null &&
                    activeSourceKey == verified.sourceKey &&
                    activeName == verified.manifest.modelFile
            }
            isQttsFilename(savedName) -> {
                val expectedStamp = BbpackInstaller.computeLocalQttsStamp(File(dir, savedName)).orEmpty()
                isLocalQttsTargetActive(
                    ready = engineReady,
                    activeSourceKey = activeSourceKey,
                    activeModelName = activeName,
                    activeLocalFileStamp = activeStamp,
                    targetFileName = savedName,
                    expectedStamp = expectedStamp,
                )
            }
            BbpackInstaller.isSafePackId(savedName) -> {
                val hw = DeviceModelGuide.hardware()
                val verified = BbpackInstaller.verifyInstalledPackDir(
                    packDir = File(dir, savedName),
                    boundaryDir = appContext.filesDir,
                    trustedPublicKeys = BbpackInstaller.defaultTrustedPublicKeys(),
                    currentAppVersionCode = DeviceModelGuide.appVersionCode(appContext),
                    deviceHexagonArch = hw.hexagonArch,
                    deviceNativeFp16 = hw.nativeFp16,
                    devicePhysicalVtcmMb = hw.physicalVtcmMb,
                )
                engineReady &&
                    verified != null &&
                    activeSourceKey == verified.sourceKey &&
                    activeName == verified.manifest.modelFile
            }
            else -> loadOk && engineReady
        }
        return Triple(active, engineReady && !active, null)
    }

    private fun preferredTargetForInstall(savedPackId: String, savedName: String): String? = when {
        savedPackId.isNotEmpty() && BbpackInstaller.isSafePackId(savedPackId) -> savedPackId
        isQttsFilename(savedName) -> savedName
        BbpackInstaller.isSafePackId(savedName) -> savedName
        else -> null
    }

    private fun activateInstalledTarget(
        savedPackId: String,
        savedName: String,
        switchSeq: Long,
        removeBenchmarks: Boolean = true,
        emitInitializing: () -> Unit,
    ): Triple<Boolean, Boolean, String?> {
        val preferredTarget = preferredTargetForInstall(savedPackId, savedName)
            ?: return Triple(false, false, null)
        if (removeBenchmarks) {
            if (savedPackId.isNotEmpty() && BbpackInstaller.isSafePackId(savedPackId)) {
                VoicePreferences.removeModelBenchmarks(appContext, packId = savedPackId)
            } else {
                removeBenchmarksForTarget(savedName)
            }
        }
        emitInitializing()
        return modelSwitchCoordinator.runIfLatest(
            requestSeq = switchSeq,
            onSuperseded = { Triple(false, false, null) },
        ) {
            activateInstalledTargetLocked(
                savedPackId = savedPackId,
                savedName = savedName,
                preferredTarget = preferredTarget,
            )
        }
    }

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

    private fun replyPendingImportOnce(payload: Map<String, Any?>, synchronous: Boolean = false) {
        val pending = pendingImportRef.getAndSet(null) ?: return
        completeReply(pending, payload, synchronous = synchronous)
    }

    override fun handle(call: MethodCall, result: MethodChannel.Result): Boolean {
        when (call.method) {
            "fetchModelCatalog" -> {
                val source = call.argument<String>("source").orEmpty()
                val pending = registerReply(result, cancelPayload = null)
                executor.submitOrCancel(
                    isDestroyed = activityDestroyed::get,
                    onRejected = { completeReply(pending, null, synchronous = true) },
                ) {
                    val json = downloader.fetchCatalogJson(source)
                    completeReply(pending, json)
                }
            }
            "listInstalledLocalModels" -> {
                val pending = registerReply(result, cancelPayload = emptyList<Map<String, Any?>>())
                executor.submitOrCancel(
                    isDestroyed = activityDestroyed::get,
                    onRejected = { completeReply(pending, emptyList<Map<String, Any?>>(), synchronous = true) },
                ) {
                    val payload = try {
                        val dir = modelsDir()
                        val hw = DeviceModelGuide.hardware()
                        val packs = BbpackInstaller.listInstalledPacks(
                            modelsDir = dir,
                            boundaryDir = appContext.filesDir,
                            trustedPublicKeys = BbpackInstaller.defaultTrustedPublicKeys(),
                            currentAppVersionCode = DeviceModelGuide.appVersionCode(appContext),
                            deviceHexagonArch = hw.hexagonArch,
                            deviceNativeFp16 = hw.nativeFp16,
                            devicePhysicalVtcmMb = hw.physicalVtcmMb,
                        ).map { it.toLocalModelMap() }
                        val qttsFiles = LocalModelImporter.listInstalledModels(
                            modelsDir = dir,
                            boundaryDir = appContext.filesDir,
                        ).map { entry ->
                            HashMap<String, Any?>(entry).apply { put("format", "qtts") }
                        }
                        packs + qttsFiles
                    } catch (t: Throwable) {
                        Log.w("BellbirdModels", "listInstalledLocalModels failed: ${t.javaClass.simpleName}")
                        emptyList<Map<String, Any?>>()
                    }
                    completeReply(pending, payload)
                }
            }
            "selectLocalModel" -> {
                val fileName = call.argument<String>("fileName").orEmpty()
                val mySeq = modelSwitchCoordinator.allocateSeq()
                val cancelPayload = mapOf(
                    "ok" to false,
                    "code" to "CANCELLED",
                    "selectedFileName" to null,
                    "initialized" to runCatching { EngineBridge.isInitialized() }.getOrDefault(false),
                    "requiresRestart" to false,
                )
                val pending = registerReply(result, cancelPayload = cancelPayload)
                executor.submitOrCancel(
                    isDestroyed = activityDestroyed::get,
                    onRejected = { completeReply(pending, cancelPayload, synchronous = true) },
                ) {
                    val response = try {
                        val dir = modelsDir()
                        val candidateFile = File(dir, fileName)
                        val bbpackId = when {
                            isQttsFilename(fileName) && candidateFile.isFile -> null
                            BbpackInstaller.isSafePackId(fileName) && candidateFile.isDirectory -> fileName
                            '/' in fileName && BbpackInstaller.isSafePreferredLocalModel(fileName) -> {
                                val pid = fileName.substringBefore('/')
                                if (File(dir, pid).isDirectory) pid else null
                            }
                            else -> null
                        }
                        if (bbpackId != null) {
                            val hw = DeviceModelGuide.hardware()
                            val verified = BbpackInstaller.verifyInstalledPackDir(
                                packDir = File(dir, bbpackId),
                                boundaryDir = appContext.filesDir,
                                trustedPublicKeys = BbpackInstaller.defaultTrustedPublicKeys(),
                                currentAppVersionCode = DeviceModelGuide.appVersionCode(appContext),
                                deviceHexagonArch = hw.hexagonArch,
                                deviceNativeFp16 = hw.nativeFp16,
                                devicePhysicalVtcmMb = hw.physicalVtcmMb,
                            )
                            when {
                                verified == null -> mapOf(
                                    "ok" to false,
                                    "code" to "NOT_FOUND",
                                    "selectedFileName" to null,
                                    "initialized" to EngineBridge.isInitialized(),
                                    "requiresRestart" to false,
                                )
                                !verified.compatible -> mapOf(
                                    "ok" to false,
                                    "code" to (verified.incompatibleReason ?: "INCOMPATIBLE"),
                                    "selectedFileName" to null,
                                    "initialized" to EngineBridge.isInitialized(),
                                    "requiresRestart" to false,
                                )
                                else -> modelSwitchCoordinator.runIfLatest(
                                    requestSeq = mySeq,
                                    onSuperseded = {
                                        mapOf(
                                            "ok" to false,
                                            "code" to "CANCELLED",
                                            "selectedFileName" to null,
                                            "initialized" to EngineBridge.isInitialized(),
                                            "requiresRestart" to false,
                                        )
                                    },
                                ) {
                                    val prevPreferred = VoicePreferences.getPreferredLocalModel(appContext)
                                    VoicePreferences.setPreferredLocalModel(appContext, bbpackId)
                                    val wasInitialized = EngineBridge.isInitialized()
                                    if (!wasInitialized) {
                                        runCatching { EngineBridge.ensureInitialized(appContext) }
                                    } else {
                                        val cur = EngineBridge.getCachedEngineStatus()
                                        val alreadyActive = cur["modelSourceKey"] == verified.sourceKey &&
                                            cur["modelName"] == verified.manifest.modelFile
                                        if (!alreadyActive &&
                                            stopAudioAndReloadModel() == ReloadDrainOutcome.DrainFailed
                                        ) {
                                            VoicePreferences.setPreferredLocalModel(appContext, prevPreferred)
                                            val readyNow = safeGetEngineStatus(appContext)["ready"] == true
                                            return@runIfLatest mapOf(
                                                "ok" to false,
                                                "code" to "RELOAD_DRAIN_TIMEOUT",
                                                "selectedFileName" to null,
                                                "initialized" to readyNow,
                                                "requiresRestart" to false,
                                            )
                                        }
                                    }
                                    val status = safeGetEngineStatus(appContext)
                                    val engineReady = status["ready"] == true
                                    val activeName = status["modelName"] as? String
                                    val activeSourceKey = status["modelSourceKey"] as? String
                                    // Exact sourceKey comparison ensures replacing a pack never falsely
                                    // reports an older loaded pack with the same packId as active.
                                    val selectedLoaded = engineReady &&
                                        activeSourceKey == verified.sourceKey &&
                                        activeName == verified.manifest.modelFile
                                    val requiresRestart = engineReady && !selectedLoaded
                                    mapOf(
                                        "ok" to true,
                                        "code" to "OK",
                                        "selectedFileName" to bbpackId,
                                        "initialized" to selectedLoaded,
                                        "requiresRestart" to requiresRestart,
                                    )
                                }
                            }
                        } else {
                            val errorCode = LocalModelImporter.isValidInstalledModelFile(
                                modelsDir = dir,
                                fileName = fileName,
                                boundaryDir = appContext.filesDir,
                            )
                            if (errorCode != null) {
                                mapOf(
                                    "ok" to false,
                                    "code" to errorCode,
                                    "selectedFileName" to null,
                                    "initialized" to EngineBridge.isInitialized(),
                                    "requiresRestart" to false,
                                )
                            } else modelSwitchCoordinator.runIfLatest(
                                requestSeq = mySeq,
                                onSuperseded = {
                                    mapOf(
                                        "ok" to false,
                                        "code" to "CANCELLED",
                                        "selectedFileName" to null,
                                        "initialized" to EngineBridge.isInitialized(),
                                        "requiresRestart" to false,
                                    )
                                },
                            ) {
                                val prevPreferred = VoicePreferences.getPreferredLocalModel(appContext)
                                VoicePreferences.setPreferredLocalModel(appContext, fileName)
                                val expectedStamp = BbpackInstaller.computeLocalQttsStamp(candidateFile).orEmpty()
                                val wasInitialized = EngineBridge.isInitialized()
                                if (!wasInitialized) {
                                    runCatching { EngineBridge.ensureInitialized(appContext) }
                                } else {
                                    val cur = EngineBridge.getCachedEngineStatus()
                                    val alreadyActive = isLocalQttsTargetActive(
                                        ready = cur["ready"] == true,
                                        activeSourceKey = cur["modelSourceKey"] as? String,
                                        activeModelName = cur["modelName"] as? String,
                                        activeLocalFileStamp = cur["localFileStamp"] as? String,
                                        targetFileName = fileName,
                                        expectedStamp = expectedStamp,
                                    )
                                    if (!alreadyActive &&
                                        stopAudioAndReloadModel() == ReloadDrainOutcome.DrainFailed
                                    ) {
                                        VoicePreferences.setPreferredLocalModel(appContext, prevPreferred)
                                        val readyNow = safeGetEngineStatus(appContext)["ready"] == true
                                        return@runIfLatest mapOf(
                                            "ok" to false,
                                            "code" to "RELOAD_DRAIN_TIMEOUT",
                                            "selectedFileName" to null,
                                            "initialized" to readyNow,
                                            "requiresRestart" to false,
                                        )
                                    }
                                }
                                val status = safeGetEngineStatus(appContext)
                                val engineReady = status["ready"] == true
                                val selectedLoaded = isLocalQttsTargetActive(
                                    ready = engineReady,
                                    activeSourceKey = status["modelSourceKey"] as? String,
                                    activeModelName = status["modelName"] as? String,
                                    activeLocalFileStamp = status["localFileStamp"] as? String,
                                    targetFileName = fileName,
                                    expectedStamp = expectedStamp,
                                )
                                val requiresRestart = engineReady && !selectedLoaded
                                mapOf(
                                    "ok" to true,
                                    "code" to "OK",
                                    "selectedFileName" to fileName,
                                    "initialized" to selectedLoaded,
                                    "requiresRestart" to requiresRestart,
                                )
                            }
                        }
                    } catch (t: Throwable) {
                        Log.w("BellbirdModels", "selectLocalModel failed: ${t.javaClass.simpleName}")
                        mapOf(
                            "ok" to false,
                            "code" to "ERROR",
                            "selectedFileName" to null,
                            "initialized" to runCatching { EngineBridge.isInitialized() }.getOrDefault(false),
                            "requiresRestart" to false,
                        )
                    }
                    completeReply(pending, response)
                }
            }
            "deleteLocalModel" -> {
                val target = (call.argument<String>("packId") ?: call.argument<String>("fileName")).orEmpty().trim()
                val pending = registerReply(result, cancelPayload = mapOf("ok" to false, "code" to "CANCELLED"))
                executor.submitOrCancel(
                    isDestroyed = activityDestroyed::get,
                    onRejected = { completeReply(pending, mapOf("ok" to false, "code" to "CANCELLED"), synchronous = true) },
                ) {
                    val response = try {
                        val dir = modelsDir()
                        val candidate = File(dir, target)
                        val deleted = when {
                            isQttsFilename(target) && candidate.isFile -> {
                                val err = LocalModelImporter.isValidInstalledModelFile(
                                    modelsDir = dir,
                                    fileName = target,
                                    boundaryDir = appContext.filesDir,
                                )
                                if (err == null) {
                                    LocalModelImporter.safeDeleteIfNotSymlink(
                                        candidate,
                                        modelsDir = dir,
                                        boundaryDir = appContext.filesDir,
                                    )
                                    !candidate.exists()
                                } else {
                                    false
                                }
                            }
                            BbpackInstaller.isSafePackId(target) && candidate.isDirectory -> {
                                BbpackInstaller.deleteInstalledPack(
                                    modelsDir = dir,
                                    packId = target,
                                    boundaryDir = appContext.filesDir,
                                )
                            }
                            else -> false
                        }
                        if (deleted) {
                            val preferred = VoicePreferences.getPreferredLocalModel(appContext)
                            if (preferred == target || (preferred != null && preferred.startsWith("$target/"))) {
                                VoicePreferences.setPreferredLocalModel(appContext, null)
                            }
                            if (isQttsFilename(target)) {
                                VoicePreferences.removeModelBenchmarks(
                                    appContext,
                                    modelSourceKey = "private_files",
                                    modelName = target,
                                )
                            } else if (BbpackInstaller.isSafePackId(target)) {
                                VoicePreferences.removeModelBenchmarks(
                                    appContext,
                                    packId = target,
                                )
                            }
                        }
                        mapOf(
                            "ok" to deleted,
                            "code" to if (deleted) "OK" else "DELETE_FAILED",
                        )
                    } catch (t: Throwable) {
                        Log.w("BellbirdModels", "deleteLocalModel failed: ${t.javaClass.simpleName}")
                        mapOf(
                            "ok" to false,
                            "code" to "DELETE_FAILED",
                        )
                    }
                    completeReply(pending, response)
                }
            }
            "getActiveModelDownload" -> {
                // Synchronous lock-free read on caller thread so an active worker never blocks it.
                result.success(activeDownloadTracker.currentSnapshot())
            }
            "downloadModel" -> {
                val url = call.argument<String>("url").orEmpty()
                val fileName = call.argument<String>("fileName").orEmpty()
                val expectedSha256 = call.argument<String>("expectedSha256").orEmpty()
                val expectedBytes = (call.argument<Number>("sizeBytes"))?.toLong() ?: 0L
                val requestId = (call.argument<Number>("requestId"))?.toInt()
                val activateAfterInstall = call.argument<Boolean>("activate") ?: true
                // Allocate cancel token synchronously on the caller thread before queuing work.
                val token = downloader.acquireDownloadToken()
                if (token == null) {
                    result.success(
                        mapOf(
                            "ok" to false,
                            "code" to "BUSY",
                            "fileName" to fileName,
                            "initialized" to EngineBridge.isInitialized(),
                        ),
                    )
                    return true
                }
                ownedDownloadToken.set(token)
                activeDownloadTracker.begin(
                    token = token,
                    fileName = fileName,
                    expectedBytes = expectedBytes,
                    requestId = requestId,
                )
                // Capture switch sequence at download acceptance so a newer user selection made
                // while transferring is never overwritten when this download finishes.
                val downloadSwitchSeq = modelSwitchCoordinator.allocateSeq()
                val cancelPayload = mapOf(
                    "ok" to false,
                    "code" to "CANCELLED",
                    "fileName" to fileName,
                    "initialized" to EngineBridge.isInitialized(),
                )
                val pending = registerReply(result, cancelPayload = cancelPayload)
                executor.submitOrCancel(
                    isDestroyed = activityDestroyed::get,
                    onRejected = {
                        val initNow = EngineBridge.isInitialized()
                        val prepared = try {
                            runCatching {
                                activeDownloadTracker.clearAndPrepareTerminal(
                                    token,
                                    ActiveDownloadTracker.buildEvent(
                                        state = "cancelled",
                                        fileName = fileName,
                                        downloadedBytes = 0L,
                                        totalBytes = expectedBytes.takeIf { it > 0L } ?: -1L,
                                        progress = 0.0,
                                        requestId = requestId,
                                        code = "CANCELLED",
                                        initialized = initNow,
                                        requiresRestart = false,
                                    ),
                                )
                            }.getOrNull()
                        } finally {
                            ownedDownloadToken.compareAndSet(token, null)
                            downloader.releaseDownloadToken(token)
                        }
                        if (prepared != null) {
                            activeDownloadTracker.dispatchEvent(prepared.first, prepared.second)
                        }
                        completeReply(pending, cancelPayload, synchronous = true)
                    },
                ) {
                    var fgsToken = 0L
                    val lastDownloaded = AtomicLong(0L)
                    val lastTotal = AtomicLong(expectedBytes.takeIf { it > 0L } ?: -1L)
                    val lastProgress = AtomicReference(0.0)
                    fun stageEvent(
                        state: String,
                        progress: Double,
                        downloadedBytes: Long = lastDownloaded.get(),
                        totalBytes: Long = lastTotal.get(),
                        code: String? = null,
                        initialized: Boolean? = null,
                        requiresRestart: Boolean? = null,
                    ): Map<String, Any?> = ActiveDownloadTracker.buildEvent(
                        state = state,
                        fileName = fileName,
                        downloadedBytes = downloadedBytes,
                        totalBytes = totalBytes,
                        progress = progress,
                        bytesPerSecond = 0L,
                        requestId = requestId,
                        code = code,
                        initialized = initialized,
                        requiresRestart = requiresRestart,
                    )
                    runDownloadWithOrderedFinalization(
                        token = token,
                        tracker = activeDownloadTracker,
                        isCancelled = token::isCancelled,
                        isEngineInitialized = { EngineBridge.isInitialized() },
                        buildFallbackEvent = { state, code, initializedNow ->
                            stageEvent(
                                state = state,
                                progress = lastProgress.get(),
                                code = code,
                                initialized = initializedNow,
                                requiresRestart = false,
                            )
                        },
                        fileName = fileName,
                        stopService = {
                            if (fgsToken != 0L) {
                                ModelDownloadService.stop(appContext, fgsToken)
                            }
                        },
                        releaseToken = {
                            ownedDownloadToken.compareAndSet(token, null)
                            downloader.releaseDownloadToken(token)
                        },
                        completeReply = { payload -> completeReply(pending, payload) },
                    ) {
                        fgsToken = ModelDownloadService.start(appContext, fileName)
                        val emitUiProgress: (Map<String, Any?>) -> Unit = { progress ->
                            val state = (progress["state"] as? String).orEmpty().ifEmpty { "downloading" }
                            val ratio = (progress["progress"] as? Number)?.toDouble() ?: 0.0
                            val downloaded = (progress["downloadedBytes"] as? Number)?.toLong() ?: lastDownloaded.get()
                            val total = (progress["totalBytes"] as? Number)?.toLong() ?: lastTotal.get()
                            // Hold terminal events from ModelDownloadManager until transfer code and
                            // engine init outcome are finalized, avoiding duplicate or code-less terminals.
                            if (!ActiveDownloadTracker.isTerminalState(state)) {
                                lastDownloaded.set(downloaded)
                                lastTotal.set(total)
                                lastProgress.set(ratio)
                                if (state == "downloading" || state == "verifying" || state == "extracting" || state == "initializing") {
                                    ModelDownloadService.updateProgress(appContext, fgsToken, fileName, ratio, state)
                                }
                                activeDownloadTracker.update(token, progress)
                            }
                        }
                        val hw = DeviceModelGuide.hardware()
                        val transfer = downloader.downloadModel(
                            url = url,
                            fileName = fileName,
                            expectedSha256 = expectedSha256,
                            modelsDir = modelsDir(),
                            boundaryDir = appContext.filesDir,
                            expectedBytes = expectedBytes,
                            trustedPublicKeys = BbpackInstaller.defaultTrustedPublicKeys(),
                            currentAppVersionCode = DeviceModelGuide.appVersionCode(appContext),
                            deviceHexagonArch = hw.hexagonArch,
                            deviceNativeFp16 = hw.nativeFp16,
                            devicePhysicalVtcmMb = hw.physicalVtcmMb,
                            preAcquiredToken = token,
                            emitCompletedOnFinish = false,
                            releaseTokenOnExit = false,
                            pruneSupersededPackIds = true,
                            requestId = requestId,
                            onProgress = emitUiProgress,
                        )
                        var initialized = EngineBridge.isInitialized()
                        var requiresRestart = false
                        var switchErrorCode: String? = null
                        var shouldActivate = activateAfterInstall
                        if (transfer["ok"] == true) {
                            val savedPackId = (transfer["packId"] as? String).orEmpty().trim()
                            val savedName = (transfer["fileName"] as? String).orEmpty().trim()
                            val replacedPackIds = (transfer["replacedPackIds"] as? List<*>)
                                ?.filterIsInstance<String>()
                                ?.filter { BbpackInstaller.isSafePackId(it) && it != savedPackId }
                                .orEmpty()
                            for (oldId in replacedPackIds) {
                                VoicePreferences.removeModelBenchmarks(appContext, packId = oldId)
                            }
                            val preferredTarget = preferredTargetForInstall(savedPackId, savedName)
                            val switchOutcome = coordinatePostDownloadActivation(
                                coordinator = modelSwitchCoordinator,
                                downloadSwitchSeq = downloadSwitchSeq,
                                activateRequested = activateAfterInstall,
                                savedPackId = savedPackId,
                                replacedPackIds = replacedPackIds,
                                isEngineInitialized = { EngineBridge.isInitialized() },
                                readActiveSourceKey = {
                                    EngineBridge.getCachedEngineStatus()["modelSourceKey"] as? String
                                },
                                onActivate = {
                                    shouldActivate = true
                                    if (preferredTarget == null) {
                                        Triple(false, false, "RELOAD_FAILED")
                                    } else {
                                        if (savedPackId.isNotEmpty() && BbpackInstaller.isSafePackId(savedPackId)) {
                                            VoicePreferences.removeModelBenchmarks(appContext, packId = savedPackId)
                                        } else {
                                            removeBenchmarksForTarget(savedName)
                                        }
                                        emitUiProgress(stageEvent("initializing", 1.0))
                                        normalizeForcedActivationOutcome(
                                            activateInstalledTargetLocked(
                                                savedPackId = savedPackId,
                                                savedName = savedName,
                                                preferredTarget = preferredTarget,
                                                replacedPackIds = replacedPackIds,
                                            ),
                                        )
                                    }
                                },
                                onSuperseded = {
                                    shouldActivate = true
                                    resolveMigratedPreferredLocalModel(
                                        currentPreferred = VoicePreferences.getPreferredLocalModel(appContext),
                                        replacedPackIds = replacedPackIds,
                                        savedPackId = savedPackId,
                                    )?.let { nextPreferred ->
                                        VoicePreferences.setPreferredLocalModel(appContext, nextPreferred)
                                    }
                                    Triple(false, false, null)
                                },
                                onSkipInactive = {
                                    shouldActivate = false
                                    resolveMigratedPreferredLocalModel(
                                        currentPreferred = VoicePreferences.getPreferredLocalModel(appContext),
                                        replacedPackIds = replacedPackIds,
                                        savedPackId = savedPackId,
                                    )?.let { nextPreferred ->
                                        VoicePreferences.setPreferredLocalModel(appContext, nextPreferred)
                                    }
                                    if (savedPackId.isNotEmpty() && BbpackInstaller.isSafePackId(savedPackId)) {
                                        VoicePreferences.removeModelBenchmarks(appContext, packId = savedPackId)
                                    } else {
                                        removeBenchmarksForTarget(savedName)
                                    }
                                    Triple(false, false, null)
                                },
                            )
                            initialized = switchOutcome.first
                            requiresRestart = switchOutcome.second
                            switchErrorCode = switchOutcome.third
                        }
                        val transferOk = transfer["ok"] == true && switchErrorCode == null
                        val transferCode = switchErrorCode ?: (transfer["code"] as? String).orEmpty()
                        val terminalState = when {
                            switchErrorCode != null -> "failed"
                            transferOk && (initialized || !shouldActivate) -> "completed"
                            transferCode == "CANCELLED" -> "cancelled"
                            else -> "failed"
                        }
                        val terminalEvent = stageEvent(
                            state = terminalState,
                            progress = if (transferOk) 1.0 else lastProgress.get(),
                            code = transferCode.ifEmpty { if (initialized) "OK" else "FAILED" },
                            initialized = initialized,
                            requiresRestart = requiresRestart,
                        )
                        val response = HashMap<String, Any?>(transfer).apply {
                            if (switchErrorCode != null) {
                                put("ok", false)
                                put("code", switchErrorCode)
                            }
                            put("initialized", initialized)
                            put("requiresRestart", requiresRestart)
                        }
                        DownloadTerminalOutcome(
                            terminalEvent = terminalEvent,
                            replyPayload = response,
                        )
                    }
                }
            }
            "cancelModelDownload" -> {
                ownedDownloadToken.get()?.let { downloader.cancel(it) }
                result.success(null)
            }
            "importModelFolder" -> launchImportPicker(
                result = result,
                isSingleFile = false,
                requestedSessionId = call.argument<String>("sessionId"),
                requestId = (call.argument<Number>("requestId"))?.toInt(),
            )
            "importModelFile" -> launchImportPicker(
                result = result,
                isSingleFile = true,
                requestedSessionId = call.argument<String>("sessionId"),
                requestId = (call.argument<Number>("requestId"))?.toInt(),
            )
            else -> return false
        }
        return true
    }

    private fun launchImportPicker(
        result: MethodChannel.Result,
        isSingleFile: Boolean,
        requestedSessionId: String? = null,
        requestId: Int? = null,
    ) {
        val pending = registerReply(result, cancelPayload = cancelledImportPayload(initialized = false))
        if (!pendingImportRef.compareAndSet(null, pending)) {
            completeReply(
                pending,
                mapOf(
                    "ok" to false,
                    "code" to "BUSY",
                    "importedFiles" to emptyList<String>(),
                    "initialized" to EngineBridge.isInitialized(),
                    "requiresRestart" to false,
                ),
                synchronous = true,
            )
            return
        }
        val cleanSid = requestedSessionId?.trim()?.takeIf(LocalModelImporter::isSafeSessionId)
            ?: "imp_${importSessionSeq.incrementAndGet()}"
        pendingImportSessionIdRef.set(cleanSid)
        pendingImportRequestIdRef.set(requestId)
        val intent = if (isSingleFile) {
            Intent(Intent.ACTION_OPEN_DOCUMENT).apply {
                addCategory(Intent.CATEGORY_OPENABLE)
                type = "*/*"
                addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
            }
        } else {
            Intent(Intent.ACTION_OPEN_DOCUMENT_TREE).apply {
                addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
            }
        }
        val reqCode = if (isSingleFile) REQ_IMPORT_MODEL_FILE else REQ_IMPORT_MODEL_FOLDER
        try {
            @Suppress("DEPRECATION")
            activity.startActivityForResult(intent, reqCode)
        } catch (_: Exception) {
            if (pendingImportRef.compareAndSet(pending, null)) {
                pendingImportSessionIdRef.set(null)
                pendingImportRequestIdRef.set(null)
                completeReply(
                    pending,
                    mapOf(
                        "ok" to false,
                        "code" to "PICKER_FAILED",
                        "importedFiles" to emptyList<String>(),
                        "initialized" to EngineBridge.isInitialized(),
                        "requiresRestart" to false,
                    ),
                    synchronous = true,
                )
            }
        }
    }

    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?): Boolean {
        if (requestCode != REQ_IMPORT_MODEL_FOLDER && requestCode != REQ_IMPORT_MODEL_FILE) return false
        if (pendingImportRef.get() == null) return true
        val uri = data?.data
        if (resultCode != Activity.RESULT_OK || uri == null) {
            pendingImportSessionIdRef.set(null)
            pendingImportRequestIdRef.set(null)
            replyPendingImportOnce(
                mapOf(
                    "ok" to false,
                    "code" to if (resultCode == Activity.RESULT_CANCELED) "CANCELLED" else "INVALID_URI",
                    "importedFiles" to emptyList<String>(),
                    "initialized" to EngineBridge.isInitialized(),
                    "requiresRestart" to false,
                ),
                synchronous = true,
            )
            return true
        }
        val isSingleFile = requestCode == REQ_IMPORT_MODEL_FILE
        val sessionId = pendingImportSessionIdRef.getAndSet(null)
            ?: "imp_${importSessionSeq.incrementAndGet()}"
        val requestId = pendingImportRequestIdRef.getAndSet(null)
        val trustedKeys = BbpackInstaller.defaultTrustedPublicKeys()
        val appVersionCode = DeviceModelGuide.appVersionCode(appContext)
        val hw = DeviceModelGuide.hardware()
        val hexagonArch = hw.hexagonArch
        val dir = modelsDir()
        val activationErrorRef = AtomicReference<String?>(null)
        runUnifiedLocalImport(
            downloader = downloader,
            tracker = activeDownloadTracker,
            ownedTokenRef = ownedDownloadToken,
            sessionId = sessionId,
            requestId = requestId,
            allocateSwitchSeq = modelSwitchCoordinator::allocateSeq,
            startService = {
                ModelDownloadService.start(appContext, "", initialState = "copying")
            },
            updateService = { fgsToken, progress, stage ->
                ModelDownloadService.updateProgress(appContext, fgsToken, "", progress, stage)
            },
            stopService = { fgsToken ->
                ModelDownloadService.stop(appContext, fgsToken)
            },
            isEngineInitialized = { EngineBridge.isInitialized() },
            dispatchReply = { payload ->
                replyPendingImportOnce(payload, synchronous = false)
            },
            onRejectedSubmit = { work ->
                var rejected = false
                executor.submitOrCancel(
                    isDestroyed = activityDestroyed::get,
                    onRejected = { rejected = true },
                ) {
                    work()
                }
                !rejected
            },
            cleanupImportedBenchmarks = { imported ->
                for (name in imported) {
                    removeBenchmarksForTarget(name)
                }
            },
            onFailureLog = { code ->
                val safeCode = code.filter {
                    it in 'A'..'Z' || it in 'a'..'z' || it in '0'..'9' || it == '_'
                }.ifEmpty { "UNKNOWN" }
                Log.w("BellbirdModels", "Local model import failed: code=$safeCode")
            },
            activationErrorRef = activationErrorRef,
            activate = { imported, switchSeq, emitInitializing ->
                val target = pickLocalImportActivationTarget(
                    imported = imported,
                    modelsDir = dir,
                    boundaryDir = appContext.filesDir,
                    trustedPublicKeys = trustedKeys,
                    currentAppVersionCode = appVersionCode,
                    deviceHexagonArch = hexagonArch,
                    deviceNativeFp16 = hw.nativeFp16,
                    devicePhysicalVtcmMb = hw.physicalVtcmMb,
                )
                if (target != null) {
                    val outcome = activateInstalledTarget(
                        savedPackId = target.second.orEmpty(),
                        savedName = target.first,
                        switchSeq = switchSeq,
                        removeBenchmarks = false,
                        emitInitializing = emitInitializing,
                    )
                    activationErrorRef.set(outcome.third)
                    outcome.first to outcome.second
                } else {
                    false to false
                }
            },
            importWork = { token, emitProgress ->
                if (isSingleFile) {
                    LocalModelImporter.importFromDocumentUri(
                        resolver = activity.contentResolver,
                        docUri = uri,
                        modelsDir = dir,
                        boundaryDir = appContext.filesDir,
                        trustedPublicKeys = trustedKeys,
                        currentAppVersionCode = appVersionCode,
                        deviceHexagonArch = hexagonArch,
                        deviceNativeFp16 = hw.nativeFp16,
                        devicePhysicalVtcmMb = hw.physicalVtcmMb,
                        isCancelled = token::isCancelled,
                        commitLock = downloader.commitLock,
                        onCommitted = token::markCommitted,
                        attachCloseable = token::attachCloseable,
                        detachCloseable = token::detachCloseable,
                        attachCancelHook = token::attachCancelHook,
                        detachCancelHook = token::detachCancelHook,
                        onProgress = { stage, _, _, progress, currentFileIndex, totalFiles ->
                            emitProgress(stage, progress, currentFileIndex, totalFiles)
                        },
                    )
                } else {
                    LocalModelImporter.importFromTreeUri(
                        resolver = activity.contentResolver,
                        treeUri = uri,
                        modelsDir = dir,
                        boundaryDir = appContext.filesDir,
                        trustedPublicKeys = trustedKeys,
                        currentAppVersionCode = appVersionCode,
                        deviceHexagonArch = hexagonArch,
                        deviceNativeFp16 = hw.nativeFp16,
                        devicePhysicalVtcmMb = hw.physicalVtcmMb,
                        isCancelled = token::isCancelled,
                        commitLock = downloader.commitLock,
                        // Only single-file import seals the token after commit; multi-file folder
                        // import must remain cancellable between files.
                        onCommitted = null,
                        attachCloseable = token::attachCloseable,
                        detachCloseable = token::detachCloseable,
                        attachCancelHook = token::attachCancelHook,
                        detachCancelHook = token::detachCancelHook,
                        onProgress = { stage, progress, currentFileIndex, totalFiles ->
                            emitProgress(stage, progress, currentFileIndex, totalFiles)
                        },
                    )
                }
            },
        )
        return true
    }

    override fun onDestroy() {
        ownedDownloadToken.getAndSet(null)?.let { downloader.cancel(it) }
        pendingImportSessionIdRef.set(null)
        pendingImportRequestIdRef.set(null)
        replyPendingImportOnce(cancelledImportPayload(initialized = false), synchronous = true)
        for (pending in pendingReplies.toList()) {
            completeReply(pending, pending.cancelPayload, synchronous = true)
        }
    }
}
