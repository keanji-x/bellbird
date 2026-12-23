package io.bellbird.tts.engine

import io.bellbird.tts.packaging.ACCEL_BACKEND_MANIFEST_NAME
import io.bellbird.tts.packaging.ACCEL_STAGED_MANIFEST_NAME
import io.bellbird.tts.packaging.ACCEL_SUBDIR_NAME
import io.bellbird.tts.packaging.isSymlink
import io.bellbird.tts.packaging.readBackendManifest
import java.io.File
import java.io.IOException

/**
 * Lightweight, JVM-testable cold-start initialization stage reported from [EngineBridge]
 * over `io.bellbird.tts/engine_init_events`.
 */
data class EngineInitProgress(
    val stage: String,
    val modelName: String = "",
    val modality: String = "",
) {
    companion object {
        const val STAGE_DISCOVERING = "discovering"
        const val STAGE_VERIFYING = "verifying"
        const val STAGE_LOADING_ENGINE = "loading_engine"
        const val STAGE_COMPILING_NPU = "compiling_npu"
        const val STAGE_READY = "ready"
        const val STAGE_MISSING = "missing"
        const val STAGE_FAILED = "failed"
        const val STAGE_DEFERRED = "deferred"
        const val STAGE_TRACE_UPDATED = "trace_updated"
        const val MODALITY_UNKNOWN = "unknown"
    }

    fun toMap(): Map<String, Any?> = mapOf(
        "stage" to stage,
        "modelName" to modelName,
        "modality" to modality,
    )
}

internal const val LITERT_COMPILE_CACHE_DIR_NAME = "litert_compile_cache"
private const val LITERT_COMPILE_COMPLETE_MARKER = ".compile_complete"

internal fun resolveLiteRtCompileCacheDir(cacheDir: File): File? {
    if (!cacheDir.isDirectory || isSymlink(cacheDir)) return null
    val topManifest = File(cacheDir, ACCEL_STAGED_MANIFEST_NAME)
    if (!topManifest.isFile || isSymlink(topManifest)) return null
    val topLines = try {
        topManifest.readLines()
    } catch (_: IOException) {
        return null
    }
    if (topLines.size < 2) return null
    val activeBackends = topLines.drop(1).map { it.trim() }.filter { it.isNotEmpty() }
    if ("litert" !in activeBackends) return null

    val accelDir = File(cacheDir, ACCEL_SUBDIR_NAME)
    if (!accelDir.isDirectory || isSymlink(accelDir)) return null
    val litertDir = File(accelDir, "litert")
    if (!litertDir.isDirectory || isSymlink(litertDir)) return null
    val backendManifest = readBackendManifest(File(litertDir, ACCEL_BACKEND_MANIFEST_NAME))
    if (backendManifest.corrupted || backendManifest.genDir.isEmpty()) return null

    val compileCacheRoot = File(cacheDir, LITERT_COMPILE_CACHE_DIR_NAME)
    if (isSymlink(compileCacheRoot)) return null
    val compileCacheDir = File(compileCacheRoot, backendManifest.genDir)
    if (isSymlink(compileCacheDir)) return null
    return compileCacheDir
}

/**
 * Return `true` when [cacheDir] has an active staged LiteRT generation directory and no
 * completed-compilation marker (`.compile_complete`) exists yet in `<cacheDir>/litert_compile_cache/<gen_16hex>`.
 *
 * Checking an explicit post-init completion sentinel (instead of any non-empty cache file) ensures
 * a partial/interrupted 14-subgraph compile still displays `compiling_npu` on the next launch.
 * Strictly read-only, symlink-safe, and never emits or logs raw paths.
 */
internal fun isFirstRunLiteRtCompile(cacheDir: File): Boolean {
    val compileCacheDir = resolveLiteRtCompileCacheDir(cacheDir) ?: return false
    if (!compileCacheDir.exists()) return true
    if (!compileCacheDir.isDirectory) return false
    val marker = File(compileCacheDir, LITERT_COMPILE_COMPLETE_MARKER)
    if (isSymlink(marker)) return false
    return !marker.isFile
}

/**
 * Record that all LiteRT subgraphs for the active staged generation finished opening/compiling
 * cleanly, so subsequent launches can show normal fast `loading_engine` feedback.
 */
internal fun markLiteRtCompileComplete(cacheDir: File): Boolean {
    val compileCacheDir = resolveLiteRtCompileCacheDir(cacheDir) ?: return false
    val compileCacheRoot = compileCacheDir.parentFile ?: return false
    if (isSymlink(compileCacheRoot) || isSymlink(compileCacheDir)) return false
    return try {
        if (!compileCacheRoot.exists() && !compileCacheRoot.mkdirs()) return false
        if (isSymlink(compileCacheRoot) || !compileCacheRoot.isDirectory) return false
        if (!compileCacheDir.exists() && !compileCacheDir.mkdirs()) return false
        if (isSymlink(compileCacheDir) || !compileCacheDir.isDirectory) return false
        val marker = File(compileCacheDir, LITERT_COMPILE_COMPLETE_MARKER)
        if (isSymlink(marker)) return false
        marker.writeText("ok\n", Charsets.UTF_8)
        true
    } catch (_: IOException) {
        false
    }
}

/**
 * Convert a model filename, pack ID, or fallback string into a short UI-safe label
 * that never exposes raw filesystem paths.
 */
internal fun cleanModelDisplayLabel(rawLabel: String?): String {
    val trimmed = rawLabel?.trim().orEmpty()
    if (trimmed.isEmpty()) return ""
    val leaf = trimmed.substringAfterLast('/').substringAfterLast('\\').trim()
    if (leaf.isEmpty()) return ""
    return if (leaf.endsWith(".qtts", ignoreCase = true)) {
        leaf.dropLast(5).trim()
    } else {
        leaf
    }
}

/**
 * Resolve the UI modality hint for a candidate source during cold start.
 * Returns [lastUiModality] only when the candidate exactly matches [lastWinnerKey];
 * otherwise returns [EngineInitProgress.MODALITY_UNKNOWN] so a different pack or
 * anonymous local `.qtts` never reuses the prior model's icon or palette.
 */
internal fun resolveCandidateModality(
    candidateSourceKey: String,
    lastWinnerKey: String?,
    lastUiModality: String?,
    isFallback: Boolean = false,
): String {
    if (isFallback) return EngineInitProgress.MODALITY_UNKNOWN
    val safeModality = lastUiModality?.trim()?.lowercase()?.takeIf { it == "tts" || it == "music" }
    return if (!lastWinnerKey.isNullOrEmpty() &&
        candidateSourceKey.isNotEmpty() &&
        candidateSourceKey == lastWinnerKey &&
        safeModality != null
    ) {
        safeModality
    } else {
        EngineInitProgress.MODALITY_UNKNOWN
    }
}

/**
 * Privacy-safe model label resolver for [EngineInitProgress].
 *
 * - Verified `.bbpack` sources expose their safe `packId` (or `modelId`).
 * - Bundled APK assets expose a stem only when matching [allowedAssetNames].
 * - User-imported filesystem `.qtts` filenames must pass no arguments and always resolve to `""`
 *   so personal filenames are never emitted.
 */
internal fun resolveSafeInitModelLabel(
    bbpackId: String? = null,
    bbpackModelId: String? = null,
    assetModelName: String? = null,
    allowedAssetNames: Collection<String> = emptyList(),
): String {
    val packLabel = cleanModelDisplayLabel(bbpackId)
    if (packLabel.isNotEmpty()) return packLabel
    val modelIdLabel = cleanModelDisplayLabel(bbpackModelId)
    if (modelIdLabel.isNotEmpty()) return modelIdLabel
    if (assetModelName != null) {
        val normalized = assetModelName.trim()
        val officialAsset = allowedAssetNames.firstOrNull { it.equals(normalized, ignoreCase = true) }
        return if (officialAsset != null) cleanModelDisplayLabel(officialAsset) else ""
    }
    return ""
}

/**
 * Thread-safe broadcast bus for [EngineInitProgress] updates with replay-on-subscribe.
 *
 * Locking invariant: callbacks are always invoked OUTSIDE [lock] so subscribers can never
 * deadlock against `initLock` or `packStoreLock`.
 */
internal class EngineInitProgressBus {
    private val lock = Any()
    private val listeners = ArrayList<(Long, EngineInitProgress) -> Unit>()
    private var latestSeq: Long = 0L

    @Volatile
    var latest: EngineInitProgress? = null
        private set

    fun emit(progress: EngineInitProgress) {
        val seq: Long
        val snapshot: List<(Long, EngineInitProgress) -> Unit>
        synchronized(lock) {
            latestSeq += 1L
            seq = latestSeq
            latest = progress
            snapshot = listeners.toList()
        }
        for (listener in snapshot) {
            runCatching { listener(seq, progress) }
        }
    }

    fun addOrderedListener(listener: (Long, EngineInitProgress) -> Unit): () -> Unit {
        val replay: EngineInitProgress?
        val replaySeq: Long
        synchronized(lock) {
            listeners.add(listener)
            replay = latest
            replaySeq = latestSeq
        }
        if (replay != null) {
            runCatching { listener(replaySeq, replay) }
        }
        return {
            removeOrderedListener(listener)
        }
    }

    fun removeOrderedListener(listener: (Long, EngineInitProgress) -> Unit) {
        synchronized(lock) {
            listeners.remove(listener)
        }
    }

    fun addListener(listener: (EngineInitProgress) -> Unit): () -> Unit =
        addOrderedListener { _, progress -> listener(progress) }
}

/**
 * Main-thread monotonic sequence gate for async event-sink delivery.
 * Ensures an older replay or out-of-order queued runnable can never overwrite a newer stage.
 */
internal class MonotonicInitEventGate {
    private var lastDeliveredSeq: Long = 0L

    fun shouldDeliver(seq: Long): Boolean {
        if (seq <= lastDeliveredSeq) return false
        lastDeliveredSeq = seq
        return true
    }
}
