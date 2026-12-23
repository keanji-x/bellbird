package io.bellbird.tts.engine

import android.content.Context
import android.content.res.AssetManager
import android.os.Build
import android.util.Log
import io.bellbird.tts.BuildConfig
import io.bellbird.tts.diagnostics.Diagnostics
import io.bellbird.tts.diagnostics.Stage
import io.bellbird.tts.packaging.ACCEL_BUNDLE_MANIFEST_NAME
import io.bellbird.tts.packaging.AccelStampPlan
import io.bellbird.tts.packaging.BbpackInstaller
import io.bellbird.tts.packaging.InstalledBbpack
import io.bellbird.tts.packaging.MAX_BUNDLE_MANIFEST_BYTES
import io.bellbird.tts.packaging.isSafeManagedAssetName
import io.bellbird.tts.packaging.isValidBackendId
import io.bellbird.tts.packaging.readBoundedBytes
import io.bellbird.tts.packaging.resolveAccelContentStampAndDigests
import io.bellbird.tts.packaging.resolveEffectiveCacheDir
import io.bellbird.tts.packaging.syncAccelAssets
import io.bellbird.tts.roles.seedBundledBuiltinAnchors
import java.io.File
import java.io.IOException
import java.nio.file.Files

internal sealed class ModelSourcePayload {
    data class AssetPayload(
        val assets: AssetManager,
        val sourceStampSuffix: String?,
    ) : ModelSourcePayload()

    data class BbpackPayload(
        val installed: InstalledBbpack,
    ) : ModelSourcePayload()

    data class DirectoryPayload(
        val filesByName: Map<String, File>,
    ) : ModelSourcePayload()
}

/**
 * Coordinates model file enumeration/ordering, bundled accelerator backend discovery,
 * content-addressed accel asset staging, and built-in voice anchor seeding for [EngineBridge].
 */
internal object EngineAccelCoordinator {
    private const val TAG = "BellbirdEngineBridge"

    private val PREFERRED_MODEL_NAMES = listOf(
        "model.qtts",
        "voxcpm2.qtts",
        "voxcpm_1.5.qtts",
    )

    fun displayModelLabel(
        source: ModelSourceBundle<ModelSourcePayload>,
        modelName: String? = null,
    ): String = when (val payload = source.payload) {
        is ModelSourcePayload.BbpackPayload ->
            resolveSafeInitModelLabel(
                bbpackId = payload.installed.manifest.packId,
                bbpackModelId = payload.installed.manifest.modelId,
            )
        is ModelSourcePayload.AssetPayload ->
            resolveSafeInitModelLabel(
                assetModelName = modelName ?: source.modelNames.firstOrNull(),
                allowedAssetNames = PREFERRED_MODEL_NAMES,
            )
        // Never emit user-imported local `.qtts` filenames in progress events (PII risk).
        is ModelSourcePayload.DirectoryPayload -> ""
    }

    fun sortModelCandidates(names: List<String>): List<String> {
        val sorted = names.sorted()
        val preferred = PREFERRED_MODEL_NAMES.filter { candidate ->
            sorted.any { it.equals(candidate, ignoreCase = true) }
        }.mapNotNull { candidate ->
            sorted.firstOrNull { it.equals(candidate, ignoreCase = true) }
        }
        val remaining = sorted.filter { name ->
            preferred.none { it.equals(name, ignoreCase = true) }
        }
        return preferred + remaining
    }

    @Suppress("DEPRECATION")
    fun appInstallStamp(appCtx: Context): String {
        return try {
            val pkg = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                appCtx.packageManager.getPackageInfo(
                    appCtx.packageName,
                    android.content.pm.PackageManager.PackageInfoFlags.of(0L),
                )
            } else {
                appCtx.packageManager.getPackageInfo(appCtx.packageName, 0)
            }
            "${pkg.longVersionCode}:${pkg.lastUpdateTime}"
        } catch (e: Exception) {
            Log.w(TAG, "Failed to query PackageInfo for accelerator asset stamp: ${e.message}")
            ""
        }
    }

    fun resolveBundledAccelBackends(appCtx: Context): List<String> {
        val variantDeclaredBackends = BuildConfig.PACKAGED_ACCEL_BACKENDS
            .split(',')
            .map { it.trim() }
            .filter(::isValidBackendId)
            .toSet()
        val nativeDir = appCtx.applicationInfo.nativeLibraryDir
        val diskBackends: List<String> = if (nativeDir != null) {
            File(nativeDir)
                .listFiles()
                ?.mapNotNull { file ->
                    if (!file.isFile) return@mapNotNull null
                    val name = file.name
                    if (!name.startsWith("libvoice_plugin_") || !name.endsWith(".so")) {
                        return@mapNotNull null
                    }
                    val backendId = name.removePrefix("libvoice_plugin_").removeSuffix(".so")
                    if (isValidBackendId(backendId)) backendId else null
                }
                ?.distinct()
                ?.sorted()
                .orEmpty()
        } else {
            emptyList()
        }
        // Union variant-declared backends with actual APK-extracted `nativeLibraryDir` plugins so
        // AAR-contributed or generated JNI plugin libraries are never silently dropped.
        return (diskBackends + variantDeclaredBackends).distinct().sorted()
    }

    /**
     * Synchronize optional accelerator assets strictly from a SINGLE source [sourceAssets]
     * (`assets/accel/<backend>/`, with legacy `assets/htp/` mapped to `qnn`), or pass
     * `sourceAssets = null` for filesystem models / empty builds so stale accel caches are pruned
     * and unrelated accelerator graphs are NEVER inherited.
     *
     * Uses content-addressed staging stamps (`content:<sha256>`) with exact two-way manifest
     * coverage and per-file SHA-256 verification before publish and on cache hits.
     */
    fun syncAccelForSource(
        appCtx: Context,
        bundledBackends: List<String>,
        sourceAssets: AssetManager?,
        sourceStampSuffix: String?,
        sourceLabel: String,
    ): File? {
        val assetPrefixByBackend = mutableMapOf<String, String>()
        val backendAssets: Map<String, List<String>>? = if (bundledBackends.isEmpty() || sourceAssets == null) {
            emptyMap()
        } else {
            try {
                val map = linkedMapOf<String, List<String>>()
                for (backend in bundledBackends) {
                    val accelPrefix = "accel/$backend"
                    val accelList = sourceAssets.list(accelPrefix)
                        ?.filter(::isSafeManagedAssetName)
                        ?.sorted()
                        .orEmpty()
                    if (accelList.isNotEmpty()) {
                        assetPrefixByBackend[backend] = accelPrefix
                        map[backend] = accelList
                        Log.i(TAG, "Resolved accelerator '$backend' assets from $sourceLabel")
                        continue
                    }
                    if (backend == "qnn") {
                        // 100% backward compatibility with legacy `assets/htp/` layout.
                        val legacyList = sourceAssets.list("htp")
                            ?.filter(::isSafeManagedAssetName)
                            ?.sorted()
                            .orEmpty()
                        if (legacyList.isNotEmpty()) {
                            assetPrefixByBackend[backend] = "htp"
                            map[backend] = legacyList
                            Log.i(TAG, "Resolved legacy HTP assets from $sourceLabel")
                        }
                    }
                }
                map
            } catch (e: IOException) {
                Log.w(TAG, "Failed to enumerate accelerator assets from $sourceLabel: ${e.message}")
                null
            }
        }

        val baseInstallStamp = appInstallStamp(appCtx)
        val fallbackStamp = if (sourceStampSuffix.isNullOrEmpty() || baseInstallStamp.isEmpty()) {
            baseInstallStamp
        } else {
            "$baseInstallStamp+$sourceStampSuffix"
        }
        val stampPlan = if (backendAssets != null && sourceAssets != null) {
            resolveAccelContentStampAndDigests(
                backendAssets = backendAssets,
                readManifestBytes = { backend ->
                    val prefix = assetPrefixByBackend[backend] ?: return@resolveAccelContentStampAndDigests null
                    try {
                        sourceAssets.open("$prefix/$ACCEL_BUNDLE_MANIFEST_NAME").use { input ->
                            readBoundedBytes(input, MAX_BUNDLE_MANIFEST_BYTES)
                        }
                    } catch (_: IOException) {
                        null
                    }
                },
                fallbackStamp = fallbackStamp,
            )
        } else {
            AccelStampPlan(fallbackStamp, emptyMap())
        }

        val ok = syncAccelAssets(
            cacheDir = appCtx.cacheDir,
            currentStamp = stampPlan.stamp,
            backendAssets = backendAssets,
            expectedLength = { backend, name ->
                val am = sourceAssets ?: return@syncAccelAssets -1L
                val prefix = assetPrefixByBackend[backend] ?: return@syncAccelAssets -1L
                try {
                    am.openFd("$prefix/$name").use { it.length }
                } catch (_: IOException) {
                    -1L
                }
            },
            copyAsset = { backend, name, tmp ->
                val am = sourceAssets
                    ?: throw IOException("missing AssetManager for backend $backend")
                val prefix = assetPrefixByBackend[backend]
                    ?: throw IOException("missing asset prefix for backend $backend")
                am.open("$prefix/$name").use { input ->
                    tmp.outputStream().use { output -> input.copyTo(output, 1024 * 1024) }
                }
            },
            logInfo = { Log.i(TAG, it) },
            logWarn = { Log.w(TAG, it) },
            expectedDigests = stampPlan.expectedDigestsByBackend,
            invalidManifestBackends = stampPlan.invalidBackends,
        )
        val nextStage = when {
            stampPlan.hasInvalidManifest -> Stage.INVALID_MANIFEST
            !ok || backendAssets == null -> Stage.FAILED
            backendAssets.isEmpty() -> Stage.EMPTY
            stampPlan.expectedDigestsByBackend.keys.containsAll(backendAssets.keys) -> Stage.VERIFIED
            else -> Stage.STAGED
        }
        Diagnostics.updateEngine { it.copy(accelStage = nextStage) }
        return try {
            resolveEffectiveCacheDir(appCtx.cacheDir, ok)
        } catch (e: IOException) {
            Log.e(TAG, "Unsafe cache directory state (${e.message}); aborting native init fail-closed")
            null
        }
    }

    fun syncAccelFromDirectory(
        appCtx: Context,
        bundledBackends: List<String>,
        packDir: File,
        accelBackend: String,
        signedAccelFiles: Map<String, String>,
        sourceStampSuffix: String,
        sourceLabel: String,
    ): File? {
        val baseInstallStamp = appInstallStamp(appCtx)
        val fallbackStamp = if (baseInstallStamp.isEmpty()) sourceStampSuffix else "$baseInstallStamp+$sourceStampSuffix"
        val shouldStage = accelBackend in bundledBackends && signedAccelFiles.isNotEmpty()
        val verifiedPlan: AccelStampPlan? = if (shouldStage) {
            BbpackInstaller.resolveSignedBbpackAccelPlan(
                accelBackend = accelBackend,
                signedAccelFiles = signedAccelFiles,
                readManifestBytes = {
                    val relManifest = "accel/$accelBackend/$ACCEL_BUNDLE_MANIFEST_NAME"
                    val manifestFile = File(packDir, relManifest)
                    if (!manifestFile.isFile || BbpackInstaller.hasSymlinkInRelativeChain(packDir, relManifest)) {
                        null
                    } else {
                        try {
                            manifestFile.inputStream().use { readBoundedBytes(it, MAX_BUNDLE_MANIFEST_BYTES) }
                        } catch (_: IOException) {
                            null
                        }
                    }
                },
                fallbackStamp = fallbackStamp,
            )
        } else {
            null
        }
        val manifestMismatch = shouldStage && verifiedPlan == null
        if (manifestMismatch) {
            Log.w(TAG, "[$sourceLabel] accel_bundle_manifest.json mismatch (signed=${signedAccelFiles.size} files); failing closed")
        }
        val backendAssets: Map<String, List<String>> = if (verifiedPlan != null) {
            // Stage strictly the Ed25519-signed filenames — NEVER re-enumerate on-disk directory.
            linkedMapOf(accelBackend to signedAccelFiles.keys.sorted())
        } else {
            emptyMap()
        }
        val stampPlan = verifiedPlan ?: AccelStampPlan(
            stamp = fallbackStamp,
            expectedDigestsByBackend = emptyMap(),
            invalidBackends = if (manifestMismatch) setOf(accelBackend) else emptySet(),
        )

        val ok = syncAccelAssets(
            cacheDir = appCtx.cacheDir,
            currentStamp = stampPlan.stamp,
            backendAssets = backendAssets,
            expectedLength = { backend, name ->
                val rel = "accel/$backend/$name"
                val f = File(packDir, rel)
                if (f.isFile && !BbpackInstaller.hasSymlinkInRelativeChain(packDir, rel)) {
                    f.length()
                } else {
                    -1L
                }
            },
            copyAsset = { backend, name, tmp ->
                val rel = "accel/$backend/$name"
                val f = File(packDir, rel)
                if (!f.isFile || BbpackInstaller.hasSymlinkInRelativeChain(packDir, rel)) {
                    throw IOException("missing or symlinked .bbpack accel file: $backend/$name")
                }
                f.inputStream().use { input ->
                    tmp.outputStream().use { output -> input.copyTo(output, 1024 * 1024) }
                }
            },
            logInfo = { Log.i(TAG, "[$sourceLabel] $it") },
            logWarn = { Log.w(TAG, "[$sourceLabel] $it") },
            expectedDigests = stampPlan.expectedDigestsByBackend,
            invalidManifestBackends = stampPlan.invalidBackends,
        )
        val nextStage = when {
            stampPlan.hasInvalidManifest -> Stage.INVALID_MANIFEST
            !ok -> Stage.FAILED
            backendAssets.isEmpty() -> Stage.EMPTY
            stampPlan.expectedDigestsByBackend.keys.containsAll(backendAssets.keys) -> Stage.VERIFIED
            else -> Stage.STAGED
        }
        Diagnostics.updateEngine { it.copy(accelStage = nextStage) }
        return try {
            resolveEffectiveCacheDir(appCtx.cacheDir, ok)
        } catch (e: IOException) {
            Log.e(TAG, "Unsafe cache directory state (${e.message}); aborting native init fail-closed")
            null
        }
    }

    fun orderPreferredModelFiles(files: List<File>, preferredFileName: String?): List<File> {
        if (preferredFileName.isNullOrBlank()) return files
        val preferred = files.firstOrNull { it.name == preferredFileName } ?: return files
        return listOf(preferred) + files.filter { it.name != preferredFileName }
    }

    fun listQttsFilesInDir(dir: File?, preferredFileName: String? = null): List<File> {
        if (dir == null || !dir.exists() || !dir.isDirectory) return emptyList()
        if (try { Files.isSymbolicLink(dir.toPath()) } catch (_: Exception) { true }) {
            return emptyList()
        }
        val files = dir.listFiles()
            ?.filter { f ->
                f.isFile &&
                    f.name.endsWith(".qtts", ignoreCase = true) &&
                    try { !Files.isSymbolicLink(f.toPath()) } catch (_: Exception) { false }
            }
            .orEmpty()
        val byName = files.associateBy { it.name }
        val sorted = sortModelCandidates(files.map { it.name }).mapNotNull { byName[it] }
        return orderPreferredModelFiles(sorted, preferredFileName)
    }

    fun listQttsAssets(assets: AssetManager, sourceLabel: String): List<String> =
        try {
            assets.list("")
                ?.filter { it.endsWith(".qtts", ignoreCase = true) }
                .orEmpty()
                .let(::sortModelCandidates)
        } catch (e: IOException) {
            Log.w(TAG, "Failed to enumerate .qtts assets in $sourceLabel: ${e.message}")
            emptyList()
        }

    fun seedBundledBuiltinAnchorsFromDir(
        sourceVoicesDir: File,
        voicesDir: File,
        sourceLabel: String,
    ) {
        val packDir = sourceVoicesDir.parentFile
        val safeDir = sourceVoicesDir.takeIf { dir ->
            dir.isDirectory &&
                if (packDir != null) {
                    !BbpackInstaller.hasSymlinkInRelativeChain(packDir, dir.name)
                } else {
                    !try { Files.isSymbolicLink(dir.toPath()) } catch (_: Exception) { true }
                }
        }
        val names = safeDir?.listFiles()
            ?.filter { f ->
                f.isFile && !try { Files.isSymbolicLink(f.toPath()) } catch (_: Exception) { true }
            }
            ?.map { it.name }
            ?.sorted()
            .orEmpty()
        seedBundledBuiltinAnchors(
            voicesDir = voicesDir,
            assetNames = names,
            openAsset = { name ->
                val dir = safeDir ?: throw IOException("missing voices dir")
                if (BbpackInstaller.hasSymlinkInRelativeChain(dir, name)) {
                    throw IOException("symlinked voice anchor rejected: $name")
                }
                File(dir, name).inputStream()
            },
            logInfo = { Log.i(TAG, "[$sourceLabel] $it") },
            logWarn = { Log.w(TAG, "[$sourceLabel] $it") },
        )
    }

    fun seedBundledBuiltinAnchorsFromSource(
        assets: AssetManager,
        voicesDir: File,
        sourceLabel: String,
    ) {
        val assetNames = try {
            assets.list("voices")?.toList().orEmpty()
        } catch (e: IOException) {
            Log.w(TAG, "Failed to enumerate voice anchors in $sourceLabel: ${e.message}")
            return
        }
        seedBundledBuiltinAnchors(
            voicesDir = voicesDir,
            assetNames = assetNames,
            openAsset = { name -> assets.open("voices/$name") },
            logInfo = { Log.i(TAG, "[$sourceLabel] $it") },
            logWarn = { Log.w(TAG, "[$sourceLabel] $it") },
        )
    }
}
