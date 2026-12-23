package io.bellbird.tts.speech

import android.content.Context
import android.net.Uri
import android.util.Log
import io.bellbird.tts.EngineBridge
import io.bellbird.tts.packaging.BbpackInstaller
import io.bellbird.tts.packaging.DeviceModelGuide
import java.io.File
import java.io.FileOutputStream
import java.util.UUID
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicLong
import org.json.JSONObject

data class ProsodyModelEntry(
    val path: String,
    val modelId: String,
    val displayName: String,
    val backbone: String,
    val quant: String,
    val fileSizeBytes: Long,
    val labelCount: Int,
    val removable: Boolean,
) {
    fun toMap(): Map<String, Any?> = mapOf(
        "path" to path,
        "modelId" to modelId,
        "displayName" to displayName,
        "backbone" to backbone,
        "quant" to quant,
        "fileSizeBytes" to fileSizeBytes,
        "labelCount" to labelCount,
        "removable" to removable,
    )
}

/**
 * Single serialized coordinator for optional, swappable System 1 prosody models.
 *
 * Guarantees:
 * - ALL startup syncs, settings updates, SAF imports, deletes, and status queries serialize
 *   through one dedicated background executor guarded by a monotonic [configVersion] counter.
 * - ONLY direct, non-symlink regular files inside private `filesDir/prosody_models/` are ever
 *   `mmap`-loaded or deleted (never maps mutable external storage directly, preventing SIGBUS).
 * - External SAF URIs are stream-copied with a hard 1.2 GiB cap, verified via streaming SHA-256 +
 *   strict tensor/tokenizer/schema validation (zero mmap), and published under an immutable
 *   content-addressed filename (`prosody_<fp32>.qtts`).
 * - Preferences are committed atomically in ONE edit ONLY AFTER native loading succeeds; on
 *   failure, previous selection is preserved and rolled back cleanly while returning the real error.
 * - Preserves Bellbird's background Iron Rule (pure Kotlin + JNI, zero FlutterEngine).
 */
object ProsodyModelManager {
    private const val TAG = "BellbirdProsody"
    private const val INTERNAL_DIR = "prosody_models"
    private const val MAX_IMPORT_BYTES = 1_200L * 1024L * 1024L // 1.2 GiB hard cap
    private const val MIN_FREE_SPACE_BYTES = 256L * 1024L * 1024L

    private val executor = Executors.newSingleThreadExecutor { r ->
        Thread(r, "BellbirdProsodyCoord").apply { isDaemon = true }
    }

    /** Monotonic transaction version incremented on every explicit user mutation. */
    private val configVersion = AtomicLong(0L)

    private fun internalModelsDir(context: Context): File =
        File(context.applicationContext.filesDir, INTERNAL_DIR).apply { mkdirs() }

    /**
     * Resolve and strictly verify that [candidatePath] is a direct, non-symlink regular `.qtts`
     * file inside app-private `filesDir/prosody_models/`. Returns canonical path or `null`.
     */
    private fun resolveTrustedInternalModelPath(context: Context, candidatePath: String?): String? {
        if (candidatePath.isNullOrBlank()) return null
        return try {
            val rootCanonical = internalModelsDir(context).canonicalFile
            val rawFile = File(candidatePath)
            val canonicalFile = rawFile.canonicalFile
            // Reject symlinks / path traversal / subdirectories: canonical parent must match root
            // and raw parent must also resolve to root with matching filename.
            val sameDir = canonicalFile.parentFile == rootCanonical &&
                rawFile.parentFile?.canonicalFile == rootCanonical
            val noSymlinkNameSwap = rawFile.name == canonicalFile.name
            val isQtts = canonicalFile.name.endsWith(".qtts", ignoreCase = true) &&
                !canonicalFile.name.startsWith(".tmp_")
            if (sameDir && noSymlinkNameSwap && isQtts && canonicalFile.isFile) {
                canonicalFile.path
            } else {
                null
            }
        } catch (_: Exception) {
            null
        }
    }

    private fun JSONObject.optNullableString(key: String): String? {
        if (isNull(key)) return null
        return optString(key, "").takeIf { it.isNotEmpty() }
    }

    /**
     * Header-only discovery of valid `prosody_lm` `.qtts` packages inside private immutable
     * `filesDir/prosody_models/` (0 MB weight mmap).
     */
    fun listInstalledModels(context: Context): List<ProsodyModelEntry> {
        if (!EngineBridge.nativeLoaded) return emptyList()
        val appCtx = context.applicationContext
        val dir = internalModelsDir(appCtx)
        val result = mutableListOf<ProsodyModelEntry>()
        val seenPaths = HashSet<String>()

        val files = dir.takeIf { it.exists() && it.isDirectory }
            ?.listFiles()
            ?.sortedBy { it.name }
            .orEmpty()

        for (f in files) {
            val canonical = resolveTrustedInternalModelPath(appCtx, f.path) ?: continue
            if (!seenPaths.add(canonical)) continue
            val raw = EngineBridge.nativeProsodyInspectJson(canonical)
            try {
                val obj = JSONObject(raw)
                if (!obj.optBoolean("ok", false)) continue
                val m = obj.optJSONObject("model") ?: continue
                result.add(
                    ProsodyModelEntry(
                        path = canonical,
                        modelId = m.optString("model_id", f.nameWithoutExtension),
                        displayName = m.optString("display_name", f.nameWithoutExtension),
                        backbone = m.optString("backbone", "qwen3"),
                        quant = m.optString("quant", "q8_0_g32"),
                        fileSizeBytes = m.optLong("file_size_bytes", f.length()),
                        labelCount = m.optInt("label_count", 6),
                        removable = true,
                    ),
                )
            } catch (e: Exception) {
                Log.w(TAG, "Skipping unreadable prosody file ${f.name}: ${e.message}")
            }
        }
        return result
    }

    internal fun submitTaskSafe(
        submit: () -> Unit,
        onFailure: (Throwable) -> Unit,
    ): Boolean = runCatching(submit)
        .onFailure { t ->
            runCatching { onFailure(t) }
        }
        .isSuccess

    private fun submitOnExecutor(
        onFailure: (Throwable) -> Unit,
        block: () -> Unit,
    ) {
        submitTaskSafe(
            submit = { executor.execute(block) },
            onFailure = { t ->
                runCatching { Log.w(TAG, "Prosody task submission failed: ${t.javaClass.simpleName}") }
                onFailure(t)
            },
        )
    }

    /**
     * Asynchronous startup/service sync serialized on [executor].
     * Captures [configVersion] at submission time so a stale startup sync NEVER overrides a newer
     * user config toggle (e.g., turning prosody OFF right after app launch).
     */
    fun syncFromPreferencesAsync(
        context: Context,
        onComplete: ((Map<String, Any?>) -> Unit)? = null,
    ) {
        val appCtx = context.applicationContext
        val capturedVersion = configVersion.get()
        submitOnExecutor(
            onFailure = { t ->
                val errSummary = t.message ?: t.javaClass.simpleName
                onComplete?.invoke(buildFallbackStatusPayload(overrideError = errSummary))
            },
        ) {
            val payload = try {
                syncFromPreferencesLocked(appCtx, capturedVersion)
            } catch (t: Throwable) {
                val errSummary = t.message ?: t.javaClass.simpleName
                Log.w(TAG, "Startup prosody sync failed: ${t.javaClass.simpleName}")
                runCatching {
                    buildStatusPayload(appCtx, overrideError = errSummary)
                }.getOrElse {
                    buildFallbackStatusPayload(overrideError = errSummary)
                }
            }
            runCatching { onComplete?.invoke(payload) }
        }
    }

    fun getStatusAsync(
        context: Context,
        callback: (Map<String, Any?>?, Throwable?) -> Unit,
    ) {
        val appCtx = context.applicationContext
        submitOnExecutor(onFailure = { t -> callback(null, t) }) {
            try {
                callback(buildStatusPayload(appCtx), null)
            } catch (t: Throwable) {
                callback(null, t)
            }
        }
    }

    fun updateConfigAsync(
        context: Context,
        mode: Int,
        intensity: Int,
        modelPath: String?,
        callback: (Map<String, Any?>?, Throwable?) -> Unit,
    ) {
        val appCtx = context.applicationContext
        val myVersion = configVersion.incrementAndGet()
        val clampedMode = mode.coerceIn(0, 2)
        val clampedIntensity = intensity.coerceIn(0, 2)

        // Never execute JNI unload/drop/wait on the Android UI thread; all native mutations
        // serialize strictly on `executor` guarded by `configVersion`.
        submitOnExecutor(onFailure = { t -> callback(null, t) }) {
            try {
                val payload = updateConfigLocked(appCtx, myVersion, clampedMode, clampedIntensity, modelPath)
                callback(payload, null)
            } catch (t: Throwable) {
                callback(null, t)
            }
        }
    }

    fun importFromUriAsync(
        context: Context,
        uri: Uri,
        callback: (Map<String, Any?>?, Throwable?) -> Unit,
    ) {
        val appCtx = context.applicationContext
        val myVersion = configVersion.incrementAndGet()
        submitOnExecutor(onFailure = { t -> callback(null, t) }) {
            try {
                val payload = importFromUriLocked(appCtx, myVersion, uri)
                callback(payload, null)
            } catch (t: Throwable) {
                callback(null, t)
            }
        }
    }

    fun deleteModelAsync(
        context: Context,
        targetPath: String,
        callback: (Map<String, Any?>?, Throwable?) -> Unit,
    ) {
        val appCtx = context.applicationContext
        val myVersion = configVersion.incrementAndGet()
        submitOnExecutor(onFailure = { t -> callback(null, t) }) {
            try {
                val payload = deleteModelLocked(appCtx, myVersion, targetPath)
                callback(payload, null)
            } catch (t: Throwable) {
                callback(null, t)
            }
        }
    }

    private fun bundledProsodyInstallStamp(context: Context): String {
        return try {
            val pi = context.packageManager.getPackageInfo(context.packageName, 0)
            val versionCode = if (android.os.Build.VERSION.SDK_INT >= android.os.Build.VERSION_CODES.P) {
                pi.longVersionCode
            } else {
                @Suppress("DEPRECATION")
                pi.versionCode.toLong()
            }
            "${versionCode}_${pi.lastUpdateTime}"
        } catch (_: Throwable) {
            "unknown"
        }
    }

    /**
     * One-time per-install seeding of an optional bundled director model under `assets/prosody/`.
     * Uses the exact same streaming copy + native SHA-256/schema validator + atomic rename path as
     * SAF user import, and respects any prior explicit user configuration (including OFF/delete).
     */
    private fun seedBundledProsodyAssetLocked(context: Context, capturedVersion: Long) {
        if (!EngineBridge.nativeLoaded) return
        var sourceStampPrefix = bundledProsodyInstallStamp(context)
        var bundledName = try {
            context.assets.list("prosody")
                ?.sorted()
                ?.firstOrNull { it.endsWith(".qtts.bin") || it.endsWith(".qtts") }
        } catch (_: Throwable) {
            null
        }
        var openBundledStream: (() -> java.io.InputStream)? = bundledName?.let { name ->
            { context.assets.open("prosody/$name") }
        }
        if (bundledName == null) {
            val installedPacks = try {
                BbpackInstaller.listInstalledPacks(
                    modelsDir = File(context.filesDir, "models"),
                    boundaryDir = context.filesDir,
                    trustedPublicKeys = BbpackInstaller.defaultTrustedPublicKeys(),
                    currentAppVersionCode = DeviceModelGuide.appVersionCode(context),
                    deviceHexagonArch = DeviceModelGuide.hardware().hexagonArch,
                )
            } catch (_: Throwable) {
                emptyList()
            }
            for (pack in installedPacks) {
                if (!pack.compatible) continue
                val prosodySubdir = File(pack.packDir, "prosody")
                if (!prosodySubdir.isDirectory || BbpackInstaller.hasSymlinkInRelativeChain(pack.packDir, "prosody")) {
                    continue
                }
                val cand = prosodySubdir.listFiles()
                    ?.filter { f ->
                        f.isFile &&
                            (f.name.endsWith(".qtts.bin") || f.name.endsWith(".qtts")) &&
                            !BbpackInstaller.hasSymlinkInRelativeChain(prosodySubdir, f.name)
                    }
                    ?.sortedBy { it.name }
                    ?.firstOrNull()
                if (cand != null) {
                    sourceStampPrefix = "bbpack:${pack.manifest.packId}:${pack.sourceKey}"
                    bundledName = cand.name
                    val candFile = cand
                    openBundledStream = { candFile.inputStream() }
                    break
                }
            }
        }
        val opener = openBundledStream ?: return
        if (bundledName == null) return

        val stamp = "$sourceStampPrefix:$bundledName"
        if (VoicePreferences.getBundledProsodySeededStamp(context) == stamp) {
            return
        }

        val dir = internalModelsDir(context)
        if (dir.usableSpace < MIN_FREE_SPACE_BYTES) {
            Log.w(TAG, "Insufficient storage to unpack bundled prosody model $bundledName")
            return
        }

        val tmpFile = File(dir, ".tmp_bundled_${UUID.randomUUID()}.qtts")
        try {
            var totalBytes = 0L
            opener().use { src ->
                FileOutputStream(tmpFile).use { dst ->
                    val buf = ByteArray(256 * 1024)
                    while (true) {
                        val n = src.read(buf)
                        if (n <= 0) break
                        totalBytes += n
                        if (totalBytes > MAX_IMPORT_BYTES) {
                            tmpFile.delete()
                            Log.w(TAG, "Bundled prosody model $bundledName exceeds MAX_IMPORT_BYTES")
                            return
                        }
                        dst.write(buf, 0, n)
                    }
                    dst.fd.sync()
                }
            }

            val valRaw = EngineBridge.nativeProsodyValidateFileJson(tmpFile.absolutePath)
            val valObj = JSONObject(valRaw)
            if (!valObj.optBoolean("ok", false)) {
                tmpFile.delete()
                Log.w(TAG, "Bundled prosody model $bundledName failed validation: ${valObj.optString("error")}")
                return
            }
            val modelObj = valObj.getJSONObject("model")
            val fpHex = modelObj.optString("fingerprint", "").filter { it.isLetterOrDigit() }.take(32)
                .ifEmpty { UUID.randomUUID().toString().replace("-", "") }
            val destFile = File(dir, "prosody_${fpHex}.qtts")
            if (destFile.exists()) {
                tmpFile.delete()
            } else if (!tmpFile.renameTo(destFile)) {
                tmpFile.delete()
                Log.w(TAG, "Failed to publish bundled prosody model $bundledName")
                return
            }

            val finalPath = resolveTrustedInternalModelPath(context, destFile.path) ?: return
            VoicePreferences.setBundledProsodySeededStamp(context, stamp)
            if (!VoicePreferences.hasExplicitProsodyConfig(context) && configVersion.get() == capturedVersion) {
                VoicePreferences.setProsodySettings(
                    context,
                    VoicePreferences.PROSODY_MODE_AUTO_MODEL,
                    VoicePreferences.PROSODY_INTENSITY_STANDARD,
                    finalPath,
                )
            }
            Log.i(TAG, "Seeded bundled prosody director $bundledName -> $finalPath")
        } catch (t: Throwable) {
            tmpFile.delete()
            Log.w(TAG, "Failed to seed bundled prosody model $bundledName: ${t.message}")
        }
    }

    private fun syncFromPreferencesLocked(context: Context, capturedVersion: Long): Map<String, Any?> {
        if (configVersion.get() != capturedVersion || !EngineBridge.nativeLoaded) {
            return buildStatusPayload(context)
        }
        seedBundledProsodyAssetLocked(context, capturedVersion)
        if (configVersion.get() != capturedVersion) {
            return buildStatusPayload(context)
        }
        val prefs = VoicePreferences.getProsodySettings(context)
        EngineBridge.nativeProsodySetConfig(prefs.mode, prefs.intensity)

        if (prefs.mode == VoicePreferences.PROSODY_MODE_OFF) {
            EngineBridge.nativeProsodyUnload()
            return buildStatusPayload(context)
        }
        if (prefs.mode == VoicePreferences.PROSODY_MODE_RULES_ONLY) {
            return buildStatusPayload(context)
        }

        // AutoModel mode: only load verified internal files; persist fallback ONLY AFTER load succeeds
        val installed = listInstalledModels(context)
        val savedTrusted = resolveTrustedInternalModelPath(context, prefs.modelPath)
        val targetPath = savedTrusted ?: installed.firstOrNull()?.path
        val usedFallbackPath = savedTrusted == null && targetPath != null

        if (targetPath != null && configVersion.get() == capturedVersion) {
            val rc = EngineBridge.nativeProsodyLoadPath(targetPath)
            if (rc == EngineBridge.STATUS_OK && usedFallbackPath && configVersion.get() == capturedVersion) {
                VoicePreferences.setProsodySettings(context, prefs.mode, prefs.intensity, targetPath)
            } else if (rc != EngineBridge.STATUS_OK && rc != EngineBridge.STATUS_ERR_CANCELLED) {
                Log.w(TAG, "Failed to load prosody model on startup (status=$rc)")
            }
        }
        return buildStatusPayload(context)
    }

    private fun updateConfigLocked(
        context: Context,
        myVersion: Long,
        clampedMode: Int,
        clampedIntensity: Int,
        modelPath: String?,
    ): Map<String, Any?> {
        if (configVersion.get() != myVersion) {
            return buildStatusPayload(context)
        }
        if (!EngineBridge.nativeLoaded) {
            return buildStatusPayload(context, overrideError = "语音引擎原生库未加载")
        }
        val prev = VoicePreferences.getProsodySettings(context)

        if (clampedMode == VoicePreferences.PROSODY_MODE_OFF) {
            EngineBridge.nativeProsodySetConfig(clampedMode, clampedIntensity)
            EngineBridge.nativeProsodyUnload()
            if (configVersion.get() == myVersion) {
                VoicePreferences.setProsodySettings(context, clampedMode, clampedIntensity, prev.modelPath)
            }
            return buildStatusPayload(context)
        }

        if (clampedMode == VoicePreferences.PROSODY_MODE_RULES_ONLY) {
            EngineBridge.nativeProsodySetConfig(clampedMode, clampedIntensity)
            if (configVersion.get() == myVersion) {
                VoicePreferences.setProsodySettings(context, clampedMode, clampedIntensity, prev.modelPath)
            }
            return buildStatusPayload(context)
        }

        // AutoModel: resolve trusted internal target path BEFORE touching persisted prefs
        val requestedTrusted = if (modelPath != null) {
            resolveTrustedInternalModelPath(context, modelPath)
                ?: return buildStatusPayload(
                    context,
                    overrideError = "仅允许加载应用私有目录中已校验的导演模型",
                )
        } else {
            null
        }
        val targetPath = requestedTrusted
            ?: resolveTrustedInternalModelPath(context, prev.modelPath)
            ?: listInstalledModels(context).firstOrNull()?.path

        if (targetPath == null) {
            // No model installed yet: switch UI to AutoModel awaiting import, unload any stale state
            EngineBridge.nativeProsodySetConfig(clampedMode, clampedIntensity)
            if (configVersion.get() == myVersion) {
                VoicePreferences.setProsodySettings(context, clampedMode, clampedIntensity, null)
            }
            return buildStatusPayload(context)
        }

        EngineBridge.nativeProsodySetConfig(clampedMode, clampedIntensity)
        val rc = EngineBridge.nativeProsodyLoadPath(targetPath)
        if (configVersion.get() != myVersion || rc == EngineBridge.STATUS_ERR_CANCELLED) {
            return buildStatusPayload(context)
        }

        if (rc == EngineBridge.STATUS_OK) {
            // Commit ALL 3 fields atomically ONLY AFTER native load succeeds
            VoicePreferences.setProsodySettings(context, clampedMode, clampedIntensity, targetPath)
            return buildStatusPayload(context)
        }

        // Load failed: capture original error, preserve previous preferences, and roll back native state
        val origErr = readNativeLastError() ?: "加载导演模型失败 (code=$rc)"
        Log.w(TAG, "Prosody load failed (rc=$rc, err=$origErr); rolling back native state")
        EngineBridge.nativeProsodySetConfig(prev.mode, prev.intensity)
        var rollbackSuffix = ""
        if (prev.mode == VoicePreferences.PROSODY_MODE_OFF) {
            EngineBridge.nativeProsodyUnload()
        } else if (prev.mode == VoicePreferences.PROSODY_MODE_AUTO_MODEL) {
            val prevTrusted = resolveTrustedInternalModelPath(context, prev.modelPath)
            if (prevTrusted != null && prevTrusted != targetPath) {
                val rbRc = EngineBridge.nativeProsodyLoadPath(prevTrusted)
                if (rbRc != EngineBridge.STATUS_OK) {
                    rollbackSuffix = "（回滚旧模型失败 code=$rbRc）"
                }
            }
        }
        return buildStatusPayload(context, overrideError = "$origErr$rollbackSuffix")
    }

    private fun importFromUriLocked(context: Context, myVersion: Long, uri: Uri): Map<String, Any?> {
        if (!EngineBridge.nativeLoaded) {
            return mapOf("ok" to false, "error" to "语音引擎原生库未加载")
        }
        val dir = internalModelsDir(context)
        if (dir.usableSpace < MIN_FREE_SPACE_BYTES) {
            return mapOf("ok" to false, "error" to "设备剩余存储空间不足，无法导入模型")
        }

        val tmpFile = File(dir, ".tmp_${UUID.randomUUID()}.qtts")
        try {
            val input = context.contentResolver.openInputStream(uri)
                ?: return mapOf("ok" to false, "error" to "无法读取所选文件")
            var totalBytes = 0L
            input.use { src ->
                FileOutputStream(tmpFile).use { dst ->
                    val buf = ByteArray(256 * 1024)
                    while (true) {
                        val n = src.read(buf)
                        if (n <= 0) break
                        totalBytes += n
                        if (totalBytes > MAX_IMPORT_BYTES) {
                            tmpFile.delete()
                            return mapOf("ok" to false, "error" to "模型文件超过 1.2 GB 上限")
                        }
                        dst.write(buf, 0, n)
                    }
                    dst.fd.sync()
                }
            }

            // Streaming SHA-256 + tensor/tokenizer/schema validation (bounded 256 KiB heap, zero mmap)
            val valRaw = EngineBridge.nativeProsodyValidateFileJson(tmpFile.absolutePath)
            val valObj = JSONObject(valRaw)
            if (!valObj.optBoolean("ok", false)) {
                val err = valObj.optNullableString("error") ?: "无效的语气导演模型文件"
                tmpFile.delete()
                return mapOf("ok" to false, "error" to "模型校验失败：$err")
            }
            val modelObj = valObj.getJSONObject("model")
            val fpHex = modelObj.optString("fingerprint", "").filter { it.isLetterOrDigit() }.take(32)
                .ifEmpty { UUID.randomUUID().toString().replace("-", "") }
            val destFile = File(dir, "prosody_${fpHex}.qtts")
            val newlyPublished: Boolean
            if (destFile.exists()) {
                // Identical content already imported; discard duplicate temp without touching live inode
                tmpFile.delete()
                newlyPublished = false
            } else if (!tmpFile.renameTo(destFile)) {
                tmpFile.delete()
                return mapOf("ok" to false, "error" to "发布模型文件失败")
            } else {
                newlyPublished = true
            }

            val finalPath = resolveTrustedInternalModelPath(context, destFile.path)
                ?: run {
                    if (newlyPublished) destFile.delete()
                    return mapOf("ok" to false, "error" to "导入文件路径校验失败")
                }

            if (configVersion.get() != myVersion) {
                return mapOf(
                    "ok" to true,
                    "importedPath" to finalPath,
                    "status" to buildStatusPayload(context),
                )
            }

            val prev = VoicePreferences.getProsodySettings(context)
            if (prev.mode == VoicePreferences.PROSODY_MODE_AUTO_MODEL) {
                val rc = EngineBridge.nativeProsodyLoadPath(finalPath)
                if (rc != EngineBridge.STATUS_OK) {
                    val superseded = configVersion.get() != myVersion
                    if (rc == EngineBridge.STATUS_ERR_CANCELLED && superseded) {
                        return mapOf(
                            "ok" to false,
                            "cancelled" to true,
                            "importedPath" to finalPath,
                            "status" to buildStatusPayload(context),
                        )
                    }
                    val origErr = readNativeLastError() ?: "加载新导入模型失败 (code=$rc)"
                    // Always quarantine a freshly published file that failed to load, even if
                    // another config request queued meanwhile.
                    if (newlyPublished) {
                        EngineBridge.nativeProsodyUnload()
                        destFile.delete()
                    }
                    // Only roll back native state if this transaction is still the latest version
                    var rollbackSuffix = ""
                    if (!superseded) {
                        val prevTrusted = resolveTrustedInternalModelPath(context, prev.modelPath)
                        if (prevTrusted != null && prevTrusted != finalPath) {
                            val rbRc = EngineBridge.nativeProsodyLoadPath(prevTrusted)
                            if (rbRc != EngineBridge.STATUS_OK) {
                                rollbackSuffix = "（回滚旧模型失败 code=$rbRc）"
                            }
                        }
                    }
                    val fullErr = "$origErr$rollbackSuffix"
                    return mapOf(
                        "ok" to false,
                        "error" to fullErr,
                        "status" to buildStatusPayload(context, overrideError = fullErr),
                    )
                }
            }

            // Re-check transaction version before committing preferences atomically
            if (configVersion.get() == myVersion) {
                VoicePreferences.setProsodySettings(context, prev.mode, prev.intensity, finalPath)
            }
            return mapOf(
                "ok" to true,
                "importedPath" to finalPath,
                "status" to buildStatusPayload(context),
            )
        } catch (e: Exception) {
            tmpFile.delete()
            return mapOf("ok" to false, "error" to "导入失败：${e.message ?: "未知错误"}")
        }
    }

    private fun deleteModelLocked(context: Context, myVersion: Long, targetPath: String): Map<String, Any?> {
        val canonical = resolveTrustedInternalModelPath(context, targetPath)
            ?: return mapOf("ok" to false, "error" to "仅允许删除应用私有目录下的导演模型")

        val prev = VoicePreferences.getProsodySettings(context)
        val wasSelected = prev.modelPath == canonical
        if (wasSelected && EngineBridge.nativeLoaded) {
            EngineBridge.nativeProsodyUnload()
        }
        val deleted = File(canonical).delete()
        if (!deleted) {
            if (wasSelected && prev.mode == VoicePreferences.PROSODY_MODE_AUTO_MODEL && EngineBridge.nativeLoaded) {
                EngineBridge.nativeProsodyLoadPath(canonical)
            }
            return mapOf(
                "ok" to false,
                "error" to "删除模型文件失败",
                "status" to buildStatusPayload(context),
            )
        }

        var activationError: String? = null
        var activatedFallback = false
        if (wasSelected && configVersion.get() == myVersion) {
            val next = listInstalledModels(context).firstOrNull()?.path
            if (prev.mode == VoicePreferences.PROSODY_MODE_AUTO_MODEL) {
                if (next != null) {
                    val rc = if (EngineBridge.nativeLoaded) {
                        EngineBridge.nativeProsodyLoadPath(next)
                    } else {
                        EngineBridge.STATUS_ERR_INTERNAL
                    }
                    if (configVersion.get() == myVersion) {
                        if (rc == EngineBridge.STATUS_OK) {
                            activatedFallback = true
                            VoicePreferences.setProsodySettings(context, prev.mode, prev.intensity, next)
                        } else {
                            activationError = readNativeLastError() ?: "已删除原模型，但切换备选模型失败 (code=$rc)"
                            if (EngineBridge.nativeLoaded) {
                                EngineBridge.nativeProsodySetConfig(VoicePreferences.PROSODY_MODE_OFF, prev.intensity)
                                EngineBridge.nativeProsodyUnload()
                            }
                            VoicePreferences.setProsodySettings(
                                context,
                                VoicePreferences.PROSODY_MODE_OFF,
                                prev.intensity,
                                null,
                            )
                        }
                    }
                } else {
                    if (EngineBridge.nativeLoaded) {
                        EngineBridge.nativeProsodySetConfig(VoicePreferences.PROSODY_MODE_OFF, prev.intensity)
                        EngineBridge.nativeProsodyUnload()
                    }
                    VoicePreferences.setProsodySettings(context, VoicePreferences.PROSODY_MODE_OFF, prev.intensity, null)
                }
            } else {
                VoicePreferences.setProsodySettings(context, prev.mode, prev.intensity, next)
            }
        }
        return mapOf(
            "ok" to (activationError == null),
            "fileDeleted" to true,
            "activated" to activatedFallback,
            "error" to activationError,
            "status" to buildStatusPayload(context, overrideError = activationError),
        )
    }

    private fun readNativeLastError(): String? {
        if (!EngineBridge.nativeLoaded) return null
        return try {
            JSONObject(EngineBridge.nativeProsodyStatusJson()).optNullableString("last_error")
        } catch (_: Throwable) {
            null
        }
    }

    private fun defaultProsodySettings() = VoicePreferences.ProsodySettingsSnapshot(
        mode = VoicePreferences.PROSODY_MODE_OFF,
        intensity = VoicePreferences.PROSODY_INTENSITY_STANDARD,
        modelPath = null,
    )

    internal fun readProsodySettingsSafe(
        read: () -> VoicePreferences.ProsodySettingsSnapshot,
    ): VoicePreferences.ProsodySettingsSnapshot = runCatching(read).getOrDefault(defaultProsodySettings())

    internal fun buildFallbackStatusPayload(overrideError: String? = null): Map<String, Any?> {
        val prefs = defaultProsodySettings()
        return mapOf(
            "mode" to prefs.mode,
            "intensity" to prefs.intensity,
            "selectedModelPath" to prefs.modelPath,
            "state" to "off",
            "activePath" to null,
            "lastError" to overrideError,
            "autoHits" to 0L,
            "rulesHits" to 0L,
            "fallbacks" to 0L,
            "timeouts" to 0L,
            "models" to emptyList<Map<String, Any?>>(),
        )
    }

    fun buildStatusPayload(context: Context, overrideError: String? = null): Map<String, Any?> {
        val appCtx = context.applicationContext
        val nativeRaw = if (EngineBridge.nativeLoaded) {
            runCatching { EngineBridge.nativeProsodyStatusJson() }.getOrDefault("{}")
        } else {
            "{}"
        }
        val nativeObj = try {
            JSONObject(nativeRaw)
        } catch (_: Exception) {
            JSONObject()
        }
        val models = runCatching { listInstalledModels(appCtx) }.getOrDefault(emptyList())
        val prefs = readProsodySettingsSafe { VoicePreferences.getProsodySettings(appCtx) }
        val activePath = nativeObj.optNullableString("active_path")
        val lastError = overrideError ?: nativeObj.optNullableString("last_error")
        return mapOf(
            "mode" to prefs.mode,
            "intensity" to prefs.intensity,
            "selectedModelPath" to prefs.modelPath,
            "state" to nativeObj.optString("state", "off"),
            "activePath" to activePath,
            "lastError" to lastError,
            "autoHits" to nativeObj.optLong("auto_hits", 0L),
            "rulesHits" to nativeObj.optLong("rules_hits", 0L),
            "fallbacks" to nativeObj.optLong("fallbacks", 0L),
            "timeouts" to nativeObj.optLong("timeouts", 0L),
            "models" to models.map { it.toMap() },
        )
    }
}
