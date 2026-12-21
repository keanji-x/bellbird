package io.bellbird.tts

/**
 * Lightweight, JVM-testable cold-start initialization stage reported from [EngineBridge]
 * over `io.bellbird.tts/engine_init_events`.
 */
data class EngineInitProgress(
    val stage: String,
    val modelName: String = "",
) {
    companion object {
        const val STAGE_DISCOVERING = "discovering"
        const val STAGE_VERIFYING = "verifying"
        const val STAGE_LOADING_ENGINE = "loading_engine"
        const val STAGE_READY = "ready"
        const val STAGE_MISSING = "missing"
        const val STAGE_FAILED = "failed"
    }

    fun toMap(): Map<String, Any?> = mapOf(
        "stage" to stage,
        "modelName" to modelName,
    )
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
