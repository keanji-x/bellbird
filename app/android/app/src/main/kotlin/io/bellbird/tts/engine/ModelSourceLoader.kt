package io.bellbird.tts.engine

import io.bellbird.tts.packaging.isQttsFilename

internal enum class ModelSourceTier {
    LOCAL_APK,
    PRIVATE_FILES_DIR,
    EXTERNAL_FILES_DIR,
}

/**
 * Self-contained model source coupling a source's `.qtts` models strictly to THAT source's own
 * assets (`accel/`, `voices/`). Bare filesystem sources set [allowsSourceAccel] to `false` so they
 * ALWAYS stage an empty accelerator map (pruning stale caches and never inheriting other graphs).
 */
internal data class ModelSourceBundle<P>(
    val tier: ModelSourceTier,
    val sourceLabel: String,
    val modelNames: List<String>,
    val allowsSourceAccel: Boolean,
    val payload: P,
    val sourceKey: String = "",
)

internal data class ModelInitOutcome<P>(
    val source: ModelSourceBundle<P>,
    val modelName: String,
)

/**
 * Production per-source builder establishing strict source order:
 * 1. Local APK (its own `.qtts` + its own `accel/` + `voices/`)
 * 2. Verified app-private `.bbpack` archives under `filesDir/models/<packId>/`
 *    (each strictly paired with THAT pack's own `.qtts` + signed `accel/` + `voices/`)
 * 3. App-private `filesDir/models/` and `getExternalFilesDir("models")` `.qtts` files
 *    (each paired strictly with EMPTY accelerator assets)
 */
internal fun <P> buildOrderedModelSources(
    localApk: ModelSourceBundle<P>?,
    privateFilesDir: ModelSourceBundle<P>?,
    externalFilesDir: ModelSourceBundle<P>?,
    privateBbpacks: List<ModelSourceBundle<P>> = emptyList(),
): List<ModelSourceBundle<P>> = buildList {
    if (localApk != null && localApk.modelNames.isNotEmpty()) {
        add(localApk)
    }
    for (bbpack in privateBbpacks) {
        if (bbpack.modelNames.isNotEmpty()) {
            add(bbpack)
        }
    }
    if (privateFilesDir != null && privateFilesDir.modelNames.isNotEmpty()) {
        add(privateFilesDir)
    }
    if (externalFilesDir != null && externalFilesDir.modelNames.isNotEmpty()) {
        add(externalFilesDir)
    }
}

/**
 * Reorder [sources] so a previously successful source snapshot ([lastWinnerKey]) is tried first
 * within its [ModelSourceTier], preventing warm cache eviction and redundant staging churn when
 * multiple model packs are installed.
 *
 * Security & tier invariants:
 * - Never promotes a lower-priority tier ahead of a higher-priority tier (e.g. `LOCAL_APK`).
 * - If the previously winning pack was uninstalled or replaced, its [ModelSourceBundle.sourceKey]
 *   no longer matches and standard deterministic order applies.
 */
internal fun <P> prioritizeLastWinner(
    sources: List<ModelSourceBundle<P>>,
    lastWinnerKey: String?,
): List<ModelSourceBundle<P>> {
    if (lastWinnerKey.isNullOrBlank() || sources.size <= 1) return sources
    val winnerIdx = sources.indexOfFirst { it.sourceKey.isNotEmpty() && it.sourceKey == lastWinnerKey }
    if (winnerIdx < 0) return sources
    val winnerTier = sources[winnerIdx].tier
    val tierStart = sources.indexOfFirst { it.tier == winnerTier }
    if (tierStart < 0 || winnerIdx <= tierStart) return sources
    val reordered = ArrayList<ModelSourceBundle<P>>(sources.size)
    for (i in 0 until tierStart) {
        reordered.add(sources[i])
    }
    reordered.add(sources[winnerIdx])
    for (i in tierStart until sources.size) {
        if (i != winnerIdx) {
            reordered.add(sources[i])
        }
    }
    return reordered
}

/**
 * When the user explicitly selected an installed local `.bbpack` or `.qtts` model in app-private
 * storage, try that `PRIVATE_FILES_DIR` source first while keeping all remaining verified sources
 * as ordered fallbacks.
 */
internal fun <P> prioritizeExplicitLocalModel(
    sources: List<ModelSourceBundle<P>>,
    preferredLocalModel: String?,
): List<ModelSourceBundle<P>> {
    val wanted = preferredLocalModel?.trim().orEmpty()
    if (wanted.isEmpty() || sources.size <= 1) return sources
    val idx = when {
        '/' in wanted -> {
            val wantedPackId = wanted.substringBefore('/')
            val wantedModelFile = wanted.substringAfter('/')
            sources.indexOfFirst { source ->
                source.tier == ModelSourceTier.PRIVATE_FILES_DIR &&
                    source.sourceKey.startsWith("bbpack:$wantedPackId:") &&
                    source.modelNames.contains(wantedModelFile)
            }
        }
        isQttsFilename(wanted) -> {
            // Bare local `.qtts` preference MUST match only bare file sources, never a `.bbpack`
            // whose internal `modelFile` happens to share the same filename.
            sources.indexOfFirst { source ->
                source.tier == ModelSourceTier.PRIVATE_FILES_DIR &&
                    !source.sourceKey.startsWith("bbpack:") &&
                    source.modelNames.contains(wanted)
            }
        }
        else -> {
            sources.indexOfFirst { source ->
                source.tier == ModelSourceTier.PRIVATE_FILES_DIR &&
                    source.sourceKey.startsWith("bbpack:$wanted:")
            }
        }
    }
    if (idx <= 0) return sources
    val reordered = ArrayList<ModelSourceBundle<P>>(sources.size)
    reordered.add(sources[idx])
    for (i in sources.indices) {
        if (i != idx) reordered.add(sources[i])
    }
    return reordered
}

/**
 * Production per-source model initialization coordinator called directly by
 * `EngineBridge.ensureInitialized`.
 *
 * Guarantees strict model + accelerator coupling and deferred anchor seeding:
 * - Immediately before attempting any `.qtts` from a source, calls [prepareSource] to stage ONLY
 *   that source's own accelerator assets (or an empty map for bare filesystem sources).
 * - If every `.qtts` in a source fails to open/init, advances cleanly to the next source and
 *   re-stages THAT next source's own accelerator assets before trying its `.qtts`.
 * - Calls [onModelOpened] ONLY after a candidate's [openModel] succeeds, so failed candidates NEVER
 *   seed built-in voice anchors or overwrite the last-winner hint.
 * - If [prepareSource] returns `null` (unsafe/symlink cacheDir), aborts fail-closed immediately.
 */
internal fun <P> tryInitializeOrderedModelSources(
    sources: List<ModelSourceBundle<P>>,
    prepareSource: (source: ModelSourceBundle<P>) -> String?,
    openModel: (source: ModelSourceBundle<P>, modelName: String, cacheDir: String) -> String?,
    onFirstError: (String) -> Unit = {},
    onModelOpened: (source: ModelSourceBundle<P>, modelName: String) -> Unit = { _, _ -> },
    wrapSource: (source: ModelSourceBundle<P>, block: () -> ModelInitOutcome<P>?) -> ModelInitOutcome<P>? = { _, block -> block() },
): ModelInitOutcome<P>? {
    var hasRecordedError = false
    fun recordError(err: String) {
        if (!hasRecordedError) {
            hasRecordedError = true
            onFirstError(err)
        }
    }

    for (source in sources) {
        if (source.modelNames.isEmpty()) continue
        var abortFailClosed = false
        val outcome = wrapSource(source) {
            val cacheDir = prepareSource(source)
            if (cacheDir == null) {
                recordError("加速插件缓存目录校验失败，已安全中止初始化，请清理应用缓存后重试")
                abortFailClosed = true
                return@wrapSource null
            }
            for (modelName in source.modelNames) {
                val err = openModel(source, modelName, cacheDir)
                if (err == null) {
                    onModelOpened(source, modelName)
                    return@wrapSource ModelInitOutcome(source, modelName)
                }
                recordError(err)
            }
            null
        }
        if (abortFailClosed) return null
        if (outcome != null) return outcome
    }
    return null
}
