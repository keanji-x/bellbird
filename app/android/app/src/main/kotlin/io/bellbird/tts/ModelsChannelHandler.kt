package io.bellbird.tts

import android.app.Activity
import android.content.Context
import android.content.Intent
import io.flutter.plugin.common.MethodCall
import io.flutter.plugin.common.MethodChannel
import java.io.File
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.ExecutorService
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicReference

internal class ModelsChannelHandler(
    private val activity: Activity,
    private val appContext: Context,
    private val executor: ExecutorService,
    private val activityDestroyed: AtomicBoolean,
    private val emitDownloadEvent: (Map<String, Any?>) -> Unit,
    private val downloader: ModelDownloadManager = ModelDownloadManager.shared,
) : TtsMethodHandler {
    companion object {
        internal const val REQ_IMPORT_MODEL_FOLDER = 4105
    }

    private class PendingReply(
        private val result: MethodChannel.Result,
        val cancelPayload: Any?,
    ) {
        private val replied = AtomicBoolean(false)

        fun complete(payload: Any?): Boolean {
            if (!replied.compareAndSet(false, true)) return false
            runCatching { result.success(payload) }
            return true
        }
    }

    private val pendingReplies = ConcurrentHashMap.newKeySet<PendingReply>()
    private val pendingImportRef = AtomicReference<PendingReply?>(null)
    private val ownedDownloadToken = AtomicReference<ModelDownloadManager.CancelToken?>(null)

    private fun modelsDir(): File = File(appContext.filesDir, "models")

    private fun cancelledImportPayload(initialized: Boolean = false): Map<String, Any?> = mapOf(
        "ok" to false,
        "code" to "CANCELLED",
        "importedFiles" to emptyList<String>(),
        "initialized" to initialized,
    )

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
                val pending = registerReply(result, cancelPayload = emptyList<Map<String, Any>>())
                executor.submitOrCancel(
                    isDestroyed = activityDestroyed::get,
                    onRejected = { completeReply(pending, emptyList<Map<String, Any>>(), synchronous = true) },
                ) {
                    val models = LocalModelImporter.listInstalledModels(
                        modelsDir = modelsDir(),
                        boundaryDir = appContext.filesDir,
                    )
                    completeReply(pending, models)
                }
            }
            "selectLocalModel" -> {
                val fileName = call.argument<String>("fileName").orEmpty()
                val cancelPayload = mapOf(
                    "ok" to false,
                    "code" to "CANCELLED",
                    "selectedFileName" to null,
                    "initialized" to EngineBridge.isInitialized(),
                    "requiresRestart" to false,
                )
                val pending = registerReply(result, cancelPayload = cancelPayload)
                executor.submitOrCancel(
                    isDestroyed = activityDestroyed::get,
                    onRejected = { completeReply(pending, cancelPayload, synchronous = true) },
                ) {
                    val errorCode = LocalModelImporter.isValidInstalledModelFile(
                        modelsDir = modelsDir(),
                        fileName = fileName,
                        boundaryDir = appContext.filesDir,
                    )
                    val response = if (errorCode != null) {
                        mapOf(
                            "ok" to false,
                            "code" to errorCode,
                            "selectedFileName" to null,
                            "initialized" to EngineBridge.isInitialized(),
                            "requiresRestart" to false,
                        )
                    } else {
                        VoicePreferences.setPreferredLocalModel(appContext, fileName)
                        val wasInitialized = EngineBridge.isInitialized()
                        if (!wasInitialized) {
                            runCatching { EngineBridge.ensureInitialized(appContext) }
                        }
                        val status = EngineBridge.getEngineStatus(appContext)
                        val engineReady = status["ready"] == true
                        val activeName = status["modelName"] as? String
                        val activeSourceKey = status["modelSourceKey"] as? String
                        val selectedLoaded = engineReady &&
                            activeSourceKey == "private_files" &&
                            activeName == fileName
                        val requiresRestart = engineReady && !selectedLoaded
                        mapOf(
                            "ok" to true,
                            "code" to "OK",
                            "selectedFileName" to fileName,
                            "initialized" to selectedLoaded,
                            "requiresRestart" to requiresRestart,
                        )
                    }
                    completeReply(pending, response)
                }
            }
            "downloadModel" -> {
                val url = call.argument<String>("url").orEmpty()
                val fileName = call.argument<String>("fileName").orEmpty()
                val expectedSha256 = call.argument<String>("expectedSha256").orEmpty()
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
                        ownedDownloadToken.compareAndSet(token, null)
                        downloader.releaseDownloadToken(token)
                        completeReply(pending, cancelPayload, synchronous = true)
                    },
                ) {
                    val transfer = try {
                        downloader.downloadQtts(
                            url = url,
                            fileName = fileName,
                            expectedSha256 = expectedSha256,
                            modelsDir = modelsDir(),
                            boundaryDir = appContext.filesDir,
                            preAcquiredToken = token,
                        ) { progress ->
                            activity.runOnUiThread {
                                if (!activityDestroyed.get()) emitDownloadEvent(progress)
                            }
                        }
                    } finally {
                        ownedDownloadToken.compareAndSet(token, null)
                    }
                    var initialized = EngineBridge.isInitialized()
                    if (transfer["ok"] == true && !initialized) {
                        initialized = runCatching {
                            EngineBridge.ensureInitialized(appContext)
                        }.getOrDefault(EngineBridge.isInitialized())
                    }
                    val response = HashMap<String, Any?>(transfer).apply {
                        put("initialized", initialized)
                    }
                    completeReply(pending, response)
                }
            }
            "cancelModelDownload" -> {
                ownedDownloadToken.get()?.let { downloader.cancel(it) }
                result.success(null)
            }
            "importModelFolder" -> launchImportFolder(result)
            else -> return false
        }
        return true
    }

    private fun launchImportFolder(result: MethodChannel.Result) {
        val pending = registerReply(result, cancelPayload = cancelledImportPayload(initialized = false))
        if (!pendingImportRef.compareAndSet(null, pending)) {
            completeReply(
                pending,
                mapOf(
                    "ok" to false,
                    "code" to "BUSY",
                    "importedFiles" to emptyList<String>(),
                    "initialized" to EngineBridge.isInitialized(),
                ),
                synchronous = true,
            )
            return
        }
        try {
            @Suppress("DEPRECATION")
            activity.startActivityForResult(
                Intent(Intent.ACTION_OPEN_DOCUMENT_TREE).apply {
                    addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
                },
                REQ_IMPORT_MODEL_FOLDER,
            )
        } catch (_: Exception) {
            if (pendingImportRef.compareAndSet(pending, null)) {
                completeReply(
                    pending,
                    mapOf(
                        "ok" to false,
                        "code" to "PICKER_FAILED",
                        "importedFiles" to emptyList<String>(),
                        "initialized" to EngineBridge.isInitialized(),
                    ),
                    synchronous = true,
                )
            }
        }
    }

    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?): Boolean {
        if (requestCode != REQ_IMPORT_MODEL_FOLDER) return false
        if (pendingImportRef.get() == null) return true
        val treeUri = data?.data
        if (resultCode != Activity.RESULT_OK || treeUri == null) {
            replyPendingImportOnce(
                mapOf(
                    "ok" to false,
                    "code" to if (resultCode == Activity.RESULT_CANCELED) "CANCELLED" else "INVALID_URI",
                    "importedFiles" to emptyList<String>(),
                    "initialized" to EngineBridge.isInitialized(),
                ),
                synchronous = true,
            )
            return true
        }
        executor.submitOrCancel(
            isDestroyed = activityDestroyed::get,
            onRejected = {
                replyPendingImportOnce(
                    cancelledImportPayload(initialized = EngineBridge.isInitialized()),
                    synchronous = true,
                )
            },
        ) {
            val outcome = LocalModelImporter.importFromTreeUri(
                resolver = activity.contentResolver,
                treeUri = treeUri,
                modelsDir = modelsDir(),
                boundaryDir = appContext.filesDir,
            )
            var initialized = EngineBridge.isInitialized()
            if (outcome["ok"] == true && !initialized) {
                initialized = runCatching {
                    EngineBridge.ensureInitialized(appContext)
                }.getOrDefault(EngineBridge.isInitialized())
            }
            val imported = (outcome["importedFiles"] as? List<*>)?.filterIsInstance<String>()
                ?: emptyList()
            val response = mapOf(
                "ok" to (outcome["ok"] == true),
                "code" to (outcome["errorCode"] as? String),
                "importedFiles" to imported,
                "initialized" to initialized,
            )
            replyPendingImportOnce(response, synchronous = false)
        }
        return true
    }

    override fun onDestroy() {
        ownedDownloadToken.getAndSet(null)?.let { downloader.cancel(it) }
        replyPendingImportOnce(cancelledImportPayload(initialized = false), synchronous = true)
        for (pending in pendingReplies.toList()) {
            completeReply(pending, pending.cancelPayload, synchronous = true)
        }
    }
}
