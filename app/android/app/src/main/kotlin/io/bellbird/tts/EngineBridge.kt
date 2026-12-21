package io.bellbird.tts

import android.content.Context
import android.content.res.AssetManager
import android.net.Uri
import android.os.Build
import android.os.PowerManager
import android.util.Log
import org.json.JSONArray
import java.io.File
import java.io.IOException
import java.nio.ByteBuffer
import java.nio.file.Files
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.locks.ReentrantReadWriteLock
import kotlin.concurrent.read
import kotlin.concurrent.withLock
import kotlin.concurrent.write

/**
 * Immutable metadata snapshot for the currently loaded native engine instance.
 * [generation] increments monotonically on every successful load/reload so concurrent
 * stream callers and Flutter UI can detect even same-name/in-place replacements reliably.
 */
internal data class EngineSnapshot(
    val generation: Long,
    val outputHz: Int,
    val modelName: String,
    val modelSourceKey: String,
    val localFileStamp: String,
    val htpActive: Boolean = false,
    val supportsBatch4: Boolean = false,
    val supportsStyleControl: Boolean = false,
    val supportsVoiceCloning: Boolean = false,
    val voices: List<VoiceEntry> = emptyList(),
    val voiceRevision: Long = 0L,
) {
    val chunkBytes: Int get() = outputHz / 5 * 2 // 200 ms mono PCM16
}

/**
 * Singleton JNI bridge to the frozen 6-API Rust C-ABI (`libvoice_engine.so` via `libvoice_jni.so`).
 * Shared by both pure-native `BellbirdTtsService` (background, zero Flutter Engine) and foreground UI preview.
 */
object EngineBridge {
    private const val TAG = "BellbirdEngineBridge"

    private val PREFERRED_MODEL_NAMES = listOf(
        "model.qtts",
        "voxcpm2.qtts",
        "voxcpm_1.5.qtts",
    )

    private val generationSeq = AtomicLong(0L)
    private val voiceRevisionSeq = AtomicLong(0L)
    private val streamResetLock = ReentrantReadWriteLock()
    private val snapshotLock = Any()

    // Atomic immutable snapshot of the currently loaded engine instance.
    @Volatile
    private var activeSnapshot: EngineSnapshot? = null

    internal fun currentSnapshot(): EngineSnapshot? = activeSnapshot

    val outputHz: Int
        get() {
            val cached = activeSnapshot?.outputHz ?: 0
            if (cached > 0) return cached
            val rate = nativeOutputSampleRate()
            check(rate > 0) { "PCM format unavailable" }
            return rate
        }
    const val CHANNELS = 1
    val chunkBytes: Int get() = outputHz / 5 * 2 // 200 ms mono PCM16

    @JvmStatic private external fun nativeOutputSampleRate(): Int
    @JvmStatic external fun nativeResetEngine(): Int

    /**
     * Opens a synthesis stream while holding [streamResetLock]'s read lock so hot-reload reset
     * cannot interleave with stream creation. Returns `0L` with [STATUS_ERR_NOT_INIT] if
     * [expectedGeneration] no longer matches the active engine snapshot.
     */
    fun openSynthesizeStream(
        text: String,
        voiceId: String,
        speechRate: Float,
        cancelTokenPtr: Long,
        outStatus: IntArray,
        expectedGeneration: Long = 0L,
    ): Long = streamResetLock.read {
        if (expectedGeneration > 0L && activeSnapshot?.generation != expectedGeneration) {
            if (outStatus.isNotEmpty()) outStatus[0] = STATUS_ERR_NOT_INIT
            return@read 0L
        }
        nativeSynthesizeStream(text, voiceId, speechRate, cancelTokenPtr, outStatus)
    }

    fun openSynthesizeStreamWithControl(
        text: String,
        voiceId: String,
        speechRate: Float,
        controlPrompt: String?,
        cancelTokenPtr: Long,
        outStatus: IntArray,
        expectedGeneration: Long = 0L,
    ): Long = streamResetLock.read {
        if (expectedGeneration > 0L && activeSnapshot?.generation != expectedGeneration) {
            if (outStatus.isNotEmpty()) outStatus[0] = STATUS_ERR_NOT_INIT
            return@read 0L
        }
        nativeSynthesizeStreamWithControl(
            text, voiceId, speechRate, controlPrompt, cancelTokenPtr, outStatus,
        )
    }

    fun openSynthesizeStreamWithIntent(
        text: String,
        voiceId: String,
        speechRate: Float,
        intentMode: Int,
        controlPrompt: String?,
        cancelTokenPtr: Long,
        outStatus: IntArray,
        expectedGeneration: Long = 0L,
    ): Long = streamResetLock.read {
        if (expectedGeneration > 0L && activeSnapshot?.generation != expectedGeneration) {
            if (outStatus.isNotEmpty()) outStatus[0] = STATUS_ERR_NOT_INIT
            return@read 0L
        }
        nativeSynthesizeStreamWithIntent(
            text, voiceId, speechRate, intentMode, controlPrompt, cancelTokenPtr, outStatus,
        )
    }

    fun openSynthesizeBatchStream(
        sentences: Array<String>,
        voiceId: String,
        speechRate: Float,
        controlPrompt: String?,
        cancelTokenPtr: Long,
        outStatus: IntArray,
        expectedGeneration: Long = 0L,
    ): Long = streamResetLock.read {
        if (expectedGeneration > 0L && activeSnapshot?.generation != expectedGeneration) {
            if (outStatus.isNotEmpty()) outStatus[0] = STATUS_ERR_NOT_INIT
            return@read 0L
        }
        nativeSynthesizeBatchStream(
            sentences, voiceId, speechRate, controlPrompt, cancelTokenPtr, outStatus,
        )
    }

    fun openSelfCheckStream(expectedGeneration: Long = 0L): Long = streamResetLock.read {
        if (expectedGeneration > 0L && activeSnapshot?.generation != expectedGeneration) {
            return@read 0L
        }
        nativeOpenSelfCheck()
    }

    const val STATUS_OK = 0
    const val STATUS_ERR_NOT_INIT = 1
    const val STATUS_ERR_INVALID_ARG = 2
    const val STATUS_ERR_INVALID_MODEL = 3
    const val STATUS_ERR_UNKNOWN_VOICE = 4
    const val STATUS_ERR_CANCELLED = 5
    const val STATUS_ERR_INTERNAL = 99

    const val MODALITY_UNKNOWN = 0
    const val MODALITY_TTS = 1
    const val MODALITY_MUSIC = 2
    const val MUSIC_SAMPLE_RATE = 48_000
    const val MUSIC_CHANNELS = 2
    const val MUSIC_FRAME_BYTES = 4

    @Volatile
    private var thermalRegistered = false

    internal fun activeLocalFileStamp(): String = activeSnapshot?.localFileStamp.orEmpty()

    @Volatile
    private var lastInitError: String? = null

    private val cachedVoices = VoiceCatalog { parseVoicesJson(nativeListVoicesJson()) }
    private val initGate = EngineInitGate(cachedVoices)
    private val initProgressBus = EngineInitProgressBus()

    val latestInitProgress: EngineInitProgress?
        get() = initProgressBus.latest

    fun addInitProgressListener(listener: (EngineInitProgress) -> Unit): () -> Unit =
        initProgressBus.addListener(listener)

    fun addOrderedInitProgressListener(
        listener: (Long, EngineInitProgress) -> Unit,
    ): () -> Unit = initProgressBus.addOrderedListener(listener)

    private fun emitInitProgress(stage: String, modelName: String = "") {
        initProgressBus.emit(
            EngineInitProgress(
                stage = stage,
                modelName = cleanModelDisplayLabel(modelName),
            ),
        )
    }

    private fun displayModelLabel(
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

    @Volatile
    private var cachedBuiltinStylePresets: List<StylePresetEntry>? = null

    private val presetCacheLock = Any()

    init {
        System.loadLibrary("voice_engine")
        System.loadLibrary("voice_jni")
    }

    @JvmStatic
    external fun nativeInitFromPath(modelPath: String, cacheDir: String): Int

    @JvmStatic
    external fun nativeInitFromFd(fd: Int, offset: Long, len: Long, cacheDir: String): Int

    @JvmStatic
    external fun nativeListVoicesJson(): String

    @JvmStatic
    external fun nativeListStylePresetsJson(): String

    @JvmStatic
    external fun nativeSupportsStyleControl(): Boolean

    @JvmStatic
    external fun nativeSetVoicesDir(voicesDir: String): Int

    @JvmStatic
    external fun nativeSupportsVoiceCloning(): Boolean

    @JvmStatic
    external fun nativeListCustomVoicesJson(): String

    @JvmStatic
    external fun nativeCreateVoiceFromPcm(
        displayName: String,
        pcm: ShortArray,
        sampleRate: Int,
        languageTag: String?,
        cancelTokenPtr: Long,
        outStatus: IntArray,
    ): String?

    @JvmStatic
    external fun nativeCreateVoiceFromStyle(
        displayName: String,
        controlPrompt: String,
        languageTag: String?,
        cancelTokenPtr: Long,
        outStatus: IntArray,
    ): String?

    @JvmStatic
    external fun nativeDeleteCustomVoice(voiceId: String): Int

    @JvmStatic
    external fun nativeRenameCustomVoice(
        voiceId: String,
        displayName: String,
        outStatus: IntArray,
    ): String?

    @JvmStatic
    external fun nativeImportAnchorWav(
        wavBytes: ByteArray,
        displayName: String?,
        cancelTokenPtr: Long,
        outStatus: IntArray,
    ): String?

    @JvmStatic
    external fun nativeExportAnchorWav(
        voiceId: String,
        includeTranscript: Boolean,
        outStatus: IntArray,
    ): ByteArray?

    @JvmStatic
    external fun nativeIsHtpActive(): Boolean

    @JvmStatic external fun nativeOpenSelfCheck(): Long
    @JvmStatic external fun nativeObservation(handle: Long): DoubleArray?
    @JvmStatic private external fun nativeInstallBreadcrumb(fd: Int): Long

    private val breadcrumbLock = Any()
    private var installed = false
    internal fun installBreadcrumb(context: Context) = synchronized(breadcrumbLock) {
        if (!installed) {
            Diagnostics.previous = runCatching {
                val file = File(context.noBackupFilesDir, "synthesis.stage")
                android.os.ParcelFileDescriptor.open(
                    file, android.os.ParcelFileDescriptor.MODE_READ_WRITE or
                        android.os.ParcelFileDescriptor.MODE_CREATE,
                ).use { previousBreadcrumb(nativeInstallBreadcrumb(it.fd)) }
            }.getOrNull()
            installed = true
        }
    }

    @JvmStatic
    external fun nativeSupportsBatch4(): Boolean

    @JvmStatic
    external fun nativeSynthesizeBatchStream(
        sentences: Array<String>,
        voiceId: String,
        speechRate: Float,
        controlPrompt: String?,
        cancelTokenPtr: Long,
        outStatus: IntArray,
    ): Long

    @JvmStatic
    external fun nativeBatchReadPcmInto(
        batchStreamPtr: Long,
        directBuffer: ByteBuffer,
        outMeta: IntArray,
        runwaySeconds: Double,
    ): Int

    // Reader thread only. Enable before the first read and take before freeing the handle.
    @JvmStatic
    external fun nativeStreamEnableAlignment(streamPtr: Long, rawText: String, leadingTrimUtf16: Int): Int

    @JvmStatic
    external fun nativeStreamTakeAlignmentTokens(streamPtr: Long, cap: Int): IntArray?

    @JvmStatic
    external fun nativeBatchStreamEnableAlignment(
        batchStreamPtr: Long,
        rawTexts: Array<String>,
        leadingTrimsUtf16: IntArray,
    ): Int

    @JvmStatic
    external fun nativeBatchStreamTakeAlignmentTokens(batchStreamPtr: Long, localIdx: Int, cap: Int): IntArray?

    @JvmStatic
    external fun nativeBatchStreamFree(batchStreamPtr: Long)

    @JvmStatic
    external fun nativeCancelTokenNew(): Long

    @JvmStatic
    external fun nativeCancel(tokenPtr: Long)

    @JvmStatic
    external fun nativeCancelTokenFree(tokenPtr: Long)

    @JvmStatic
    external fun nativeSynthesizeStream(
        text: String,
        voiceId: String,
        speechRate: Float,
        cancelTokenPtr: Long,
        outStatus: IntArray,
    ): Long

    const val INTENT_MANUAL_OVERRIDE = 0
    const val INTENT_FOLLOW_SETTINGS = 1
    const val INTENT_VOICE_DESIGN_PREVIEW = 2

    @JvmStatic
    external fun nativeSynthesizeStreamWithControl(
        text: String,
        voiceId: String,
        speechRate: Float,
        controlPrompt: String?,
        cancelTokenPtr: Long,
        outStatus: IntArray,
    ): Long

    @JvmStatic
    external fun nativeSynthesizeStreamWithIntent(
        text: String,
        voiceId: String,
        speechRate: Float,
        intentMode: Int,
        controlPrompt: String?,
        cancelTokenPtr: Long,
        outStatus: IntArray,
    ): Long

    @JvmStatic
    external fun nativeProsodySetConfig(mode: Int, intensity: Int): Int

    @JvmStatic
    external fun nativeProsodyLoadPath(modelPath: String): Int

    @JvmStatic
    external fun nativeProsodyLoadFd(fd: Int, offset: Long, len: Long, label: String?): Int

    @JvmStatic
    external fun nativeProsodyUnload(): Int

    @JvmStatic
    external fun nativeProsodyStatusJson(): String

    @JvmStatic
    external fun nativeProsodyInspectJson(modelPath: String): String

    @JvmStatic
    external fun nativeProsodyValidateFileJson(modelPath: String): String

    /** Opt in on a newly opened preview handle only, before the first pull. */
    @JvmStatic
    external fun nativeEnableAudiobookBuffer(streamPtr: Long): Int

    @JvmStatic
    external fun nativeReadPcmInto(
        streamPtr: Long,
        directBuffer: ByteBuffer,
        outMeta: IntArray,
    ): Int

    @JvmStatic
    external fun nativeStreamFree(streamPtr: Long)

    @JvmStatic
    external fun nativeNotifyThermalStatus(level: Int)

    @JvmStatic
    external fun nativeModelModality(): Int

    @JvmStatic
    external fun nativeMusicOpenStream(
        requestJson: String,
        cancelTokenPtr: Long,
        outStatus: IntArray,
    ): Long

    @JvmStatic
    external fun nativeMusicOpenSelfCheck(
        cancelTokenPtr: Long,
        outStatus: IntArray,
    ): Long

    @JvmStatic
    external fun nativeMusicReadPcmInto(
        streamPtr: Long,
        directBuffer: ByteBuffer,
        outMeta: IntArray,
    ): Int

    @JvmStatic
    external fun nativeMusicGetProgress(
        streamPtr: Long,
        outProgress: LongArray,
    ): Int

    @JvmStatic
    external fun nativeMusicStreamFree(streamPtr: Long)

    fun isMusicModalityActive(): Boolean =
        initGate.initialized && nativeModelModality() == MODALITY_MUSIC

    fun activeModalityString(): String {
        if (!initGate.initialized) return "unknown"
        return when (nativeModelModality()) {
            MODALITY_MUSIC -> "music"
            MODALITY_TTS -> "tts"
            else -> "unknown"
        }
    }

    private fun sortModelCandidates(names: List<String>): List<String> {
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
    private fun appInstallStamp(appCtx: Context): String {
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

    private sealed class ModelSourcePayload {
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

    internal fun resolveBundledAccelBackends(appCtx: Context): List<String> {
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
    private fun syncAccelForSource(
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
        Diagnostics.engine = Diagnostics.engine.copy(accelStage = when {
            stampPlan.hasInvalidManifest -> Stage.INVALID_MANIFEST
            !ok || backendAssets == null -> Stage.FAILED
            backendAssets.isEmpty() -> Stage.EMPTY
            stampPlan.expectedDigestsByBackend.keys.containsAll(backendAssets.keys) -> Stage.VERIFIED
            else -> Stage.STAGED
        })
        return try {
            resolveEffectiveCacheDir(appCtx.cacheDir, ok)
        } catch (e: IOException) {
            Log.e(TAG, "Unsafe cache directory state (${e.message}); aborting native init fail-closed")
            null
        }
    }

    private fun syncAccelFromDirectory(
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
        Diagnostics.engine = Diagnostics.engine.copy(accelStage = when {
            stampPlan.hasInvalidManifest -> Stage.INVALID_MANIFEST
            !ok -> Stage.FAILED
            backendAssets.isEmpty() -> Stage.EMPTY
            stampPlan.expectedDigestsByBackend.keys.containsAll(backendAssets.keys) -> Stage.VERIFIED
            else -> Stage.STAGED
        })
        return try {
            resolveEffectiveCacheDir(appCtx.cacheDir, ok)
        } catch (e: IOException) {
            Log.e(TAG, "Unsafe cache directory state (${e.message}); aborting native init fail-closed")
            null
        }
    }

    private fun tryInitFromAssetManager(
        assets: AssetManager,
        assetName: String,
        sourceLabel: String,
        cacheDir: String,
    ): String? {
        return try {
            val status = assets.openFd(assetName).use { afd ->
                nativeInitFromFd(
                    afd.parcelFileDescriptor.fd,
                    afd.startOffset,
                    afd.length,
                    cacheDir,
                )
            }
            if (status == STATUS_ERR_INVALID_MODEL) {
                Diagnostics.engine = Diagnostics.engine.progress(InitState.INVALID_MODEL)
            }
            if (status == STATUS_OK) {
                Log.i(TAG, "Bellbird native engine opened from $sourceLabel: $assetName")
                null
            } else {
                val err = "模型加载失败（$sourceLabel / $assetName，错误码 $status）"
                Log.e(TAG, err)
                err
            }
        } catch (e: IOException) {
            val err = "模型无法零拷贝打开（$sourceLabel / $assetName）：${e.message}"
            Log.e(TAG, err)
            err
        }
    }

    internal fun orderPreferredModelFiles(files: List<File>, preferredFileName: String?): List<File> {
        if (preferredFileName.isNullOrBlank()) return files
        val preferred = files.firstOrNull { it.name == preferredFileName } ?: return files
        return listOf(preferred) + files.filter { it.name != preferredFileName }
    }

    private fun listQttsFilesInDir(dir: File?, preferredFileName: String? = null): List<File> {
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

    private fun listQttsAssets(assets: AssetManager, sourceLabel: String): List<String> =
        try {
            assets.list("")
                ?.filter { it.endsWith(".qtts", ignoreCase = true) }
                .orEmpty()
                .let(::sortModelCandidates)
        } catch (e: IOException) {
            Log.w(TAG, "Failed to enumerate .qtts assets in $sourceLabel: ${e.message}")
            emptyList()
        }

    fun ensureInitialized(context: Context): Boolean = initGate.ensureInitialized {
        initializeLocked(context.applicationContext)
    }

    /**
     * Unloads the active native engine (when idle) and initializes the newly preferred model
     * without requiring a process restart. Returns `false` cleanly if a synthesis stream is
     * currently active (preserving the existing loaded model).
     */
    fun reloadModel(context: Context): Boolean {
        val appCtx = context.applicationContext
        return initGate.reload(
            resetLocked = { clearState ->
                streamResetLock.write {
                    val status = nativeResetEngine()
                    if (status != STATUS_OK) {
                        Log.w(TAG, "Unable to reset active native engine for hot-reload (status=$status)")
                        false
                    } else {
                        // Clear snapshot, presets, initialized flag, and voice catalog atomically
                        // BEFORE releasing streamResetLock.writeLock().
                        synchronized(snapshotLock) {
                            activeSnapshot = null
                        }
                        synchronized(presetCacheLock) {
                            cachedBuiltinStylePresets = null
                        }
                        clearState()
                        true
                    }
                }
            },
            initializeLocked = { initializeLocked(appCtx) },
        )
    }

    private fun initializeLocked(appCtx: Context): Boolean {
        installBreadcrumb(appCtx)
        Diagnostics.engine = EngineFacts(init = InitState.LOADING)
        emitInitProgress(EngineInitProgress.STAGE_DISCOVERING)
        val bundledBackends = resolveBundledAccelBackends(appCtx)
        Diagnostics.engine = Diagnostics.engine.copy(
            qnnPlugin = "qnn" in bundledBackends,
            litertPlugin = "litert" in bundledBackends,
        )

        // Register durable custom-voice storage (`filesDir/voices`, never `cacheDir`) before
        // loading the model so persisted `.bbvoice` characters and built-in anchors are available immediately.
        val voicesDir = voicesDirectory(appCtx)
        Diagnostics.engine = Diagnostics.engine.copy(
            anchorBefore = hasPersistedVoiceAnchor(voicesDir, VoicePreferences.DEFAULT_VOICE_ID),
        )
        if (!voicesDir.exists()) {
            voicesDir.mkdirs()
        }
        val voicesDirStatus = nativeSetVoicesDir(voicesDir.absolutePath)
        if (voicesDirStatus != STATUS_OK) {
            Log.w(TAG, "Failed to register custom voices dir ${voicesDir.absolutePath}: status=$voicesDirStatus")
        }

        // Build self-contained per-source bundles: each model source is coupled strictly to its
        // OWN accelerator graphs & anchors (filesystem sources strictly stage empty accel map).
        val localApkModels = listQttsAssets(appCtx.assets, "APK asset")
        val localApkSource = ModelSourceBundle<ModelSourcePayload>(
            tier = ModelSourceTier.LOCAL_APK,
            sourceLabel = "APK asset",
            modelNames = localApkModels,
            allowsSourceAccel = true,
            payload = ModelSourcePayload.AssetPayload(appCtx.assets, sourceStampSuffix = null),
            sourceKey = "local_apk",
        )
        val preferredLocal = VoicePreferences.getPreferredLocalModel(appCtx)
        val modelsRoot = File(appCtx.filesDir, "models")
        val appVersionCode = DeviceModelGuide.appVersionCode(appCtx)
        val deviceArch = DeviceModelGuide.hardware().hexagonArch
        val installedBbpacks = BbpackInstaller.listInstalledPacks(
            modelsDir = modelsRoot,
            boundaryDir = appCtx.filesDir,
            trustedPublicKeys = BbpackInstaller.defaultTrustedPublicKeys(),
            currentAppVersionCode = appVersionCode,
            deviceHexagonArch = deviceArch,
        )
        val bbpackSources = installedBbpacks
            .filter { it.compatible }
            .map { pack ->
                ModelSourceBundle<ModelSourcePayload>(
                    tier = ModelSourceTier.PRIVATE_FILES_DIR,
                    sourceLabel = "bbpack ${pack.manifest.packId}",
                    modelNames = listOf(pack.manifest.modelFile),
                    allowsSourceAccel = pack.allowsSourceAccel,
                    payload = ModelSourcePayload.BbpackPayload(pack),
                    sourceKey = pack.sourceKey,
                )
            }
        val packState = when {
            installedBbpacks.any { it.compatible && it.allowsSourceAccel } -> PackState.VERIFIED
            installedBbpacks.isEmpty() -> PackState.NONE
            else -> PackState.UNVERIFIED
        }
        Diagnostics.engine = Diagnostics.engine.copy(
            pack = packState,
            signatureRejected = installedBbpacks.any { it.incompatibleReason == "UNTRUSTED_SIGNATURE" },
            packCode = installedBbpacks.singleOrNull()?.manifest?.minAppVersionCode?.takeIf { it > 0L },
        )
        val privateFiles = listQttsFilesInDir(modelsRoot, preferredLocal)
        val privateSource = ModelSourceBundle<ModelSourcePayload>(
            tier = ModelSourceTier.PRIVATE_FILES_DIR,
            sourceLabel = "local file (filesDir/models)",
            modelNames = privateFiles.map { it.name },
            allowsSourceAccel = false,
            payload = ModelSourcePayload.DirectoryPayload(privateFiles.associateBy { it.name }),
            sourceKey = "private_files",
        )
        val externalFiles = listQttsFilesInDir(appCtx.getExternalFilesDir("models"))
        val externalSource = ModelSourceBundle<ModelSourcePayload>(
            tier = ModelSourceTier.EXTERNAL_FILES_DIR,
            sourceLabel = "local file (externalFilesDir/models)",
            modelNames = externalFiles.map { it.name },
            allowsSourceAccel = false,
            payload = ModelSourcePayload.DirectoryPayload(externalFiles.associateBy { it.name }),
            sourceKey = "external_files",
        )

        val baseOrderedSources = prioritizeLastWinner(
            sources = buildOrderedModelSources(
                localApk = localApkSource,
                privateFilesDir = privateSource,
                externalFilesDir = externalSource,
                privateBbpacks = bbpackSources,
            ),
            lastWinnerKey = VoicePreferences.getLastModelSourceKey(appCtx),
        )
        val orderedSources = prioritizeExplicitLocalModel(baseOrderedSources, preferredLocal)

        if (orderedSources.isEmpty()) {
            // Still clean up any stale accel caches when no model source exists.
            syncAccelForSource(
                appCtx = appCtx,
                bundledBackends = bundledBackends,
                sourceAssets = null,
                sourceStampSuffix = null,
                sourceLabel = "empty",
            )
            Diagnostics.engine = Diagnostics.engine.progress(InitState.MISSING)
            activeSnapshot = null
            lastInitError = "未找到模型文件（.qtts），请安装配套模型包或导入本地模型"
            emitInitProgress(EngineInitProgress.STAGE_MISSING)
            Log.w(TAG, "Bellbird native engine unavailable: $lastInitError")
            return false
        }

        var firstFailure: String? = null
        var lastOpenedLocalStamp = ""
        val outcome = tryInitializeOrderedModelSources(
            sources = orderedSources,
            wrapSource = { source, block ->
                // Hold the shared .bbpack read lock across re-verification, prepareSource
                // (syncAccelFromDirectory), openModel (nativeInitFromPath), and anchor seeding
                // so concurrent install/delete cannot swap model.qtts or accel/ between discovery
                // and native open.
                val bbPayload = source.payload as? ModelSourcePayload.BbpackPayload
                if (bbPayload != null) {
                    BbpackInstaller.packStoreLock.readLock().withLock {
                        val expected = bbPayload.installed
                        val fresh = BbpackInstaller.verifyInstalledPackDirLocked(
                            packDir = expected.packDir,
                            boundaryDir = appCtx.filesDir,
                            trustedPublicKeys = BbpackInstaller.defaultTrustedPublicKeys(),
                            currentAppVersionCode = appVersionCode,
                            deviceHexagonArch = deviceArch,
                        )
                        if (fresh == null ||
                            !fresh.compatible ||
                            fresh.sourceKey != expected.sourceKey ||
                            fresh.allowsSourceAccel != expected.allowsSourceAccel ||
                            fresh.signedAccelFiles != expected.signedAccelFiles ||
                            fresh.manifest.modelFile != expected.manifest.modelFile
                        ) {
                            Log.w(
                                TAG,
                                "Skipping stale or modified .bbpack source ${expected.manifest.packId} " +
                                    "(expected=${expected.sourceKey}, actual=${fresh?.sourceKey})",
                            )
                            return@withLock null
                        }
                        block()
                    }
                } else {
                    block()
                }
            },
            prepareSource = { source ->
                emitInitProgress(
                    EngineInitProgress.STAGE_VERIFYING,
                    displayModelLabel(source),
                )
                val bbPack = (source.payload as? ModelSourcePayload.BbpackPayload)?.installed
                val packCode = bbPack?.manifest?.minAppVersionCode?.takeIf { it > 0L }
                Diagnostics.engine = Diagnostics.engine.preparing(
                    tier = source.tier,
                    version = packCode,
                    isPack = bbPack != null,
                )
                when (val payload = source.payload) {
                    is ModelSourcePayload.AssetPayload -> {
                        // Do NOT seed bundled voice anchors here: defer until openModel succeeds
                        // so a failed candidate never pollutes voicesDir for the eventual winner.
                        syncAccelForSource(
                            appCtx = appCtx,
                            bundledBackends = bundledBackends,
                            sourceAssets = if (source.allowsSourceAccel) payload.assets else null,
                            sourceStampSuffix = payload.sourceStampSuffix,
                            sourceLabel = source.sourceLabel,
                        )?.absolutePath
                    }
                    is ModelSourcePayload.BbpackPayload -> {
                        val pack = payload.installed
                        if (source.allowsSourceAccel && pack.allowsSourceAccel) {
                            syncAccelFromDirectory(
                                appCtx = appCtx,
                                bundledBackends = bundledBackends,
                                packDir = pack.packDir,
                                accelBackend = pack.manifest.accelBackend,
                                signedAccelFiles = pack.signedAccelFiles,
                                sourceStampSuffix = pack.sourceKey,
                                sourceLabel = source.sourceLabel,
                            )?.absolutePath
                        } else {
                            syncAccelForSource(
                                appCtx = appCtx,
                                bundledBackends = bundledBackends,
                                sourceAssets = null,
                                sourceStampSuffix = null,
                                sourceLabel = source.sourceLabel,
                            )?.absolutePath
                        }
                    }
                    is ModelSourcePayload.DirectoryPayload -> {
                        // Filesystem models strictly stage empty accel map (clean stale cache, CPU-only).
                        syncAccelForSource(
                            appCtx = appCtx,
                            bundledBackends = bundledBackends,
                            sourceAssets = null,
                            sourceStampSuffix = null,
                            sourceLabel = source.sourceLabel,
                        )?.absolutePath
                    }
                }
            },
            openModel = { source, modelName, cacheDir ->
                Diagnostics.engine = Diagnostics.engine.progress(InitState.LOADING)
                val initStage = if (
                    "litert" in bundledBackends &&
                    isFirstRunLiteRtCompile(File(cacheDir))
                ) {
                    EngineInitProgress.STAGE_COMPILING_NPU
                } else {
                    EngineInitProgress.STAGE_LOADING_ENGINE
                }
                emitInitProgress(
                    initStage,
                    displayModelLabel(source, modelName),
                )
                when (val payload = source.payload) {
                    is ModelSourcePayload.AssetPayload -> {
                        tryInitFromAssetManager(
                            assets = payload.assets,
                            assetName = modelName,
                            sourceLabel = source.sourceLabel,
                            cacheDir = cacheDir,
                        )
                    }
                    is ModelSourcePayload.BbpackPayload -> {
                        val modelFile = payload.installed.modelFileHandle
                        val status = nativeInitFromPath(modelFile.absolutePath, cacheDir)
                        if (status == STATUS_ERR_INVALID_MODEL) {
                            Diagnostics.engine = Diagnostics.engine.progress(InitState.INVALID_MODEL)
                        }
                        if (status == STATUS_OK) {
                            Log.i(TAG, "Bellbird native engine opened from .bbpack: ${modelFile.absolutePath}")
                            null
                        } else {
                            val err = "模型包加载失败（${payload.installed.manifest.packId}，错误码 $status）"
                            Log.e(TAG, err)
                            err
                        }
                    }
                    is ModelSourcePayload.DirectoryPayload -> {
                        val modelFile = payload.filesByName[modelName]
                        if (modelFile == null) {
                            "本地模型文件缺失（$modelName）"
                        } else {
                            val stampBefore = BbpackInstaller.computeLocalQttsStamp(modelFile).orEmpty()
                            val status = nativeInitFromPath(modelFile.absolutePath, cacheDir)
                            if (status == STATUS_ERR_INVALID_MODEL) {
                                Diagnostics.engine = Diagnostics.engine.progress(InitState.INVALID_MODEL)
                            }
                            if (status == STATUS_OK) {
                                val stampAfter = BbpackInstaller.computeLocalQttsStamp(modelFile).orEmpty()
                                if (stampBefore.isEmpty() || stampAfter != stampBefore) {
                                    nativeResetEngine()
                                    val err = "本地模型在加载期间已变更（${modelFile.name}）"
                                    Log.w(TAG, err)
                                    err
                                } else {
                                    lastOpenedLocalStamp = stampBefore
                                    Log.i(TAG, "Bellbird native engine opened from local file: ${modelFile.absolutePath}")
                                    null
                                }
                            } else {
                                val err = "本地模型加载失败（${modelFile.name}，错误码 $status）"
                                Log.e(TAG, err)
                                err
                            }
                        }
                    }
                }.also { error ->
                    if (error == null && initStage == EngineInitProgress.STAGE_COMPILING_NPU) {
                        markLiteRtCompileComplete(File(cacheDir))
                    }
                    if (error != null && Diagnostics.engine.init == InitState.LOADING) {
                        Diagnostics.engine = Diagnostics.engine.progress(InitState.OPEN_FAILED)
                    }
                }
            },
            onFirstError = { err -> firstFailure = err },
            onModelOpened = { source, modelName ->
                // Sync bundled built-in voice anchors only for TTS models; music models skip
                // speaker-anchor seeding and voicesDir reload so empty voices never warn or fail.
                val isMusic = nativeModelModality() == MODALITY_MUSIC
                if (!isMusic) {
                    when (val payload = source.payload) {
                        is ModelSourcePayload.AssetPayload -> {
                            seedBundledBuiltinAnchorsFromSource(
                                assets = payload.assets,
                                voicesDir = voicesDir,
                                sourceLabel = source.sourceLabel,
                            )
                        }
                        is ModelSourcePayload.BbpackPayload -> {
                            seedBundledBuiltinAnchorsFromDir(
                                sourceVoicesDir = File(payload.installed.packDir, "voices"),
                                voicesDir = voicesDir,
                                sourceLabel = source.sourceLabel,
                            )
                        }
                        is ModelSourcePayload.DirectoryPayload -> {
                            seedBundledBuiltinAnchors(
                                voicesDir = voicesDir,
                                assetNames = emptyList(),
                                openAsset = { throw IOException("no bundled assets for local model") },
                                logInfo = { Log.i(TAG, "[${source.sourceLabel}] $it") },
                                logWarn = { Log.w(TAG, "[${source.sourceLabel}] $it") },
                            )
                        }
                    }
                    val reloadStatus = nativeSetVoicesDir(voicesDir.absolutePath)
                    Diagnostics.engine = Diagnostics.engine.copy(anchorReload = reloadStatus == STATUS_OK)
                    if (reloadStatus != STATUS_OK) {
                        Log.w(TAG, "Failed to reload custom voices dir after anchor sync: status=$reloadStatus")
                    }
                } else {
                    Diagnostics.engine = Diagnostics.engine.copy(anchorReload = null)
                }
                // Finalize atomic engine snapshot before EngineInitGate refreshes cachedVoices and releases initialized=true.
                val loadedOutputHz = nativeOutputSampleRate().takeIf { it > 0 } ?: 0
                val localStamp = when (source.payload) {
                    is ModelSourcePayload.DirectoryPayload -> lastOpenedLocalStamp
                    else -> ""
                }
                val loadedHtpActive = nativeIsHtpActive()
                val loadedBatch4 = nativeSupportsBatch4()
                val loadedStyleControl = nativeSupportsStyleControl()
                val loadedVoiceCloning = nativeSupportsVoiceCloning()
                val loadedVoices = cachedVoices.refresh()
                val loadedVoiceRev = voiceRevisionSeq.incrementAndGet()
                synchronized(presetCacheLock) {
                    cachedBuiltinStylePresets = null
                }
                synchronized(snapshotLock) {
                    activeSnapshot = EngineSnapshot(
                        generation = generationSeq.incrementAndGet(),
                        outputHz = loadedOutputHz,
                        modelName = modelName,
                        modelSourceKey = source.sourceKey,
                        localFileStamp = localStamp,
                        htpActive = loadedHtpActive,
                        supportsBatch4 = loadedBatch4,
                        supportsStyleControl = loadedStyleControl,
                        supportsVoiceCloning = loadedVoiceCloning,
                        voices = loadedVoices,
                        voiceRevision = loadedVoiceRev,
                    )
                }
                lastInitError = null
                registerThermalObserver(appCtx)
                if (source.sourceKey.isNotEmpty()) {
                    VoicePreferences.setLastModelSourceKey(appCtx, source.sourceKey)
                }
                Diagnostics.engine = Diagnostics.engine.progress(InitState.READY)
                Log.i(TAG, "Bellbird native engine initialized from ${source.sourceLabel}: $modelName")
            },
        )

        if (outcome != null) {
            emitInitProgress(
                EngineInitProgress.STAGE_READY,
                displayModelLabel(outcome.source, outcome.modelName),
            )
            return true
        }

        if (Diagnostics.engine.init == InitState.LOADING) {
            Diagnostics.engine = Diagnostics.engine.progress(InitState.STAGE_FAILED)
        }
        activeSnapshot = null
        lastInitError = firstFailure ?: "未找到模型文件（.qtts），请安装配套模型包或导入本地模型"
        emitInitProgress(EngineInitProgress.STAGE_FAILED)
        Log.w(TAG, "Bellbird native engine unavailable: $lastInitError")
        return false
    }

    private fun seedBundledBuiltinAnchorsFromDir(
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

    private fun seedBundledBuiltinAnchorsFromSource(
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

    fun voicesDirectory(context: Context): File =
        File(context.applicationContext.filesDir, "voices")

    fun isInitialized(): Boolean = initGate.initialized

    /** Triggers background native initialization once without blocking the calling thread. */
    fun triggerAsyncInit(context: Context) {
        val appCtx = context.applicationContext
        initGate.triggerAsyncInit { ensureInitialized(appCtx) }
    }

    /** Non-blocking status snapshot safe for Binder/UI threads (never triggers model load). */
    fun getCachedEngineStatus(): Map<String, Any?> {
        val snap = activeSnapshot
        val ready = initGate.initialized && snap != null
        val isMusic = ready && nativeModelModality() == MODALITY_MUSIC
        return hashMapOf(
            "ready" to ready,
            "modality" to activeModalityString(),
            "engineGeneration" to (snap?.generation ?: 0L),
            "modelName" to snap?.modelName.orEmpty(),
            "modelSourceKey" to snap?.modelSourceKey.orEmpty(),
            "localFileStamp" to snap?.localFileStamp.orEmpty(),
            "error" to lastInitError,
            "htpActive" to (ready && snap.htpActive),
            "supportsBatch4" to (ready && !isMusic && snap.supportsBatch4),
            "supportsStyleControl" to (ready && !isMusic && snap.supportsStyleControl),
            "supportsVoiceCloning" to (ready && !isMusic && snap.supportsVoiceCloning),
        )
    }

    /** Non-blocking voice list snapshot safe for Binder threads (zero locks, zero JNI). */
    fun listCachedVoices(): List<VoiceEntry> = initGate.listCachedVoices()

    /**
     * Single source of truth for the active model's default built-in speaker ID
     * (never returns a cloned `custom_*` voice ID).
     */
    fun defaultBaseSpeakerId(): String =
        initGate.listCachedVoices().firstOrNull { !isSafeCustomVoiceId(it.voiceId) }?.voiceId
            ?: VoicePreferences.DEFAULT_VOICE_ID

    /**
     * Non-blocking voice snapshot for Binder metadata callbacks: reads the lock-free snapshot
     * without ever acquiring `initLock` or `VoiceCatalog`'s monitor, and kicks off background
     * initialization if the engine is not yet ready (enabling self-recovery after model install).
     */
    fun listCachedVoicesOrTriggerInit(context: Context): List<VoiceEntry> {
        if (initGate.initialized) return initGate.listCachedVoices()
        val appCtx = context.applicationContext
        return initGate.readCachedVoicesOrTriggerInit { ensureInitialized(appCtx) }
    }

    /**
     * Refreshes runtime accelerator capabilities (`htpActive`, `supportsBatch4`) for the active
     * snapshot under `streamResetLock.read` -> `snapshotLock` so fallback from NPU to CPU is
     * reflected atomically without racing hot-reload reset.
     */
    internal fun refreshRuntimeCapabilities(expectedGeneration: Long = 0L): EngineSnapshot? =
        streamResetLock.read {
            val snap = activeSnapshot ?: return@read null
            val gen = snap.generation
            if (expectedGeneration > 0L && gen != expectedGeneration) return@read null
            if (!initGate.initialized) return@read null
            val liveHtp = nativeIsHtpActive()
            val liveBatch4 = nativeSupportsBatch4()
            synchronized(snapshotLock) {
                val cur = activeSnapshot ?: return@read null
                if (cur.generation != gen) return@read null
                if (cur.htpActive == liveHtp && cur.supportsBatch4 == liveBatch4) {
                    cur
                } else {
                    cur.copy(htpActive = liveHtp, supportsBatch4 = liveBatch4).also {
                        activeSnapshot = it
                    }
                }
            }
        }

    /**
     * Refreshes the voice catalog under `streamResetLock.read` -> `snapshotLock`, updating the
     * active snapshot only if the generation still matches and the revision is monotonically newer.
     */
    internal fun refreshVoicesInSnapshot(): List<VoiceEntry> = streamResetLock.read {
        val snap = activeSnapshot ?: return@read emptyList()
        val gen = snap.generation
        val rev = voiceRevisionSeq.incrementAndGet()
        val refreshed = cachedVoices.refresh()
        synchronized(snapshotLock) {
            val cur = activeSnapshot ?: return@read refreshed
            if (cur.generation == gen && rev > cur.voiceRevision) {
                activeSnapshot = cur.copy(voices = refreshed, voiceRevision = rev)
            }
        }
        refreshed
    }

    /** Non-blocking HTP active check reflecting actual runtime execution profile & poison state. */
    fun isHtpActiveIfInitialized(): Boolean =
        if (!initGate.initialized) false else refreshRuntimeCapabilities()?.htpActive == true

    /** Non-blocking Batch=4 capability check. */
    fun supportsBatch4IfInitialized(): Boolean =
        if (!initGate.initialized) false else refreshRuntimeCapabilities()?.supportsBatch4 == true

    fun getEngineStatus(context: Context): Map<String, Any?> {
        ensureInitialized(context)
        val snap = refreshRuntimeCapabilities() ?: activeSnapshot
        val ready = initGate.initialized && snap != null
        val isMusic = ready && nativeModelModality() == MODALITY_MUSIC
        return hashMapOf(
            "ready" to ready,
            "modality" to activeModalityString(),
            "engineGeneration" to (snap?.generation ?: 0L),
            "modelName" to snap?.modelName.orEmpty(),
            "modelSourceKey" to snap?.modelSourceKey.orEmpty(),
            "localFileStamp" to snap?.localFileStamp.orEmpty(),
            "error" to lastInitError,
            "supportsStyleControl" to (ready && !isMusic && snap.supportsStyleControl),
            "supportsVoiceCloning" to (ready && !isMusic && snap.supportsVoiceCloning),
            "htpActive" to (ready && snap.htpActive),
        )
    }

    fun supportsVoiceCloning(context: Context): Boolean {
        if (!ensureInitialized(context)) return false
        return nativeSupportsVoiceCloning()
    }

    internal fun currentInitError(): String? = lastInitError

    internal fun afterVoiceMutation(status: Int) {
        if (status != STATUS_OK) return
        refreshVoicesInSnapshot()
    }

    fun listCustomVoicesJson(context: Context): String =
        CustomVoiceBridge.listCustomVoicesJson(context)

    fun listCustomVoices(context: Context): List<CustomVoiceEntry> =
        CustomVoiceBridge.listCustomVoices(context)

    fun createVoiceFromPcm(
        context: Context,
        displayName: String,
        pcm: ShortArray,
        sampleRate: Int,
        languageTag: String? = "zh-CN",
        cancelTokenPtr: Long = 0L,
    ): VoiceOperationResult = CustomVoiceBridge.createVoiceFromPcm(
        context = context,
        displayName = displayName,
        pcm = pcm,
        sampleRate = sampleRate,
        languageTag = languageTag,
        cancelTokenPtr = cancelTokenPtr,
    )

    fun createVoiceFromStyle(
        context: Context,
        displayName: String,
        controlPrompt: String,
        languageTag: String? = null,
        cancelTokenPtr: Long = 0L,
    ): VoiceOperationResult = CustomVoiceBridge.createVoiceFromStyle(
        context = context,
        displayName = displayName,
        controlPrompt = controlPrompt,
        languageTag = languageTag,
        cancelTokenPtr = cancelTokenPtr,
    )

    fun createVoiceFromAudioUri(
        context: Context,
        displayName: String,
        uri: Uri,
        languageTag: String? = "zh-CN",
        isCancelled: () -> Boolean = { false },
        cancelTokenPtr: Long = 0L,
    ): VoiceOperationResult = CustomVoiceBridge.createVoiceFromAudioUri(
        context = context,
        displayName = displayName,
        uri = uri,
        languageTag = languageTag,
        isCancelled = isCancelled,
        cancelTokenPtr = cancelTokenPtr,
    )

    fun createVoiceFromAudioFile(
        context: Context,
        displayName: String,
        filePath: String,
        languageTag: String? = "zh-CN",
        isCancelled: () -> Boolean = { false },
        cancelTokenPtr: Long = 0L,
    ): VoiceOperationResult = CustomVoiceBridge.createVoiceFromAudioFile(
        context = context,
        displayName = displayName,
        filePath = filePath,
        languageTag = languageTag,
        isCancelled = isCancelled,
        cancelTokenPtr = cancelTokenPtr,
    )

    fun deleteCustomVoice(context: Context, voiceId: String): Int =
        CustomVoiceBridge.deleteCustomVoice(context, voiceId)

    fun renameCustomVoice(
        context: Context,
        voiceId: String,
        displayName: String,
    ): VoiceOperationResult = CustomVoiceBridge.renameCustomVoice(context, voiceId, displayName)

    fun importAnchorWav(
        context: Context,
        wavBytes: ByteArray,
        displayNameOverride: String? = null,
        cancelTokenPtr: Long = 0L,
    ): VoiceOperationResult = CustomVoiceBridge.importAnchorWav(
        context = context,
        wavBytes = wavBytes,
        displayNameOverride = displayNameOverride,
        cancelTokenPtr = cancelTokenPtr,
    )

    fun exportAnchorWav(
        context: Context,
        voiceId: String,
        includeTranscript: Boolean = false,
    ): ByteArray? = CustomVoiceBridge.exportAnchorWav(context, voiceId, includeTranscript)

    internal fun mapStatusToErrorCode(status: Int): String =
        CustomVoiceBridge.mapStatusToErrorCode(status)

    internal fun mapStatusToMessage(status: Int, isAudioCreate: Boolean = false): String =
        CustomVoiceBridge.mapStatusToMessage(status, isAudioCreate)

    fun supportsStyleControl(context: Context): Boolean {
        if (!ensureInitialized(context)) return false
        return nativeSupportsStyleControl()
    }

    /** Non-blocking check for callers already on the UI thread (e.g. initial duration estimate). */
    fun isStyleControlActiveIfInitialized(): Boolean =
        initGate.initialized && nativeSupportsStyleControl()

    fun listBuiltinStylePresetsJson(): String = nativeListStylePresetsJson()

    /**
     * Return curated built-in style presets from Rust (cached once per process; reads a static
     * constant array in native code with zero disk I/O and no model initialization).
     */
    fun listBuiltinStylePresets(): List<StylePresetEntry> {
        cachedBuiltinStylePresets?.let { return it }
        synchronized(presetCacheLock) {
            cachedBuiltinStylePresets?.let { return it }
            val raw = listBuiltinStylePresetsJson()
            val result = mutableListOf<StylePresetEntry>()
            try {
                val arr = JSONArray(raw)
                for (i in 0 until arr.length()) {
                    val obj = arr.getJSONObject(i)
                    val id = obj.optString("id").trim()
                    if (id.isEmpty()) continue
                    result.add(
                        StylePresetEntry(
                            id = id,
                            displayName = obj.optString("display_name", id),
                            controlPrompt = obj.optString("control_prompt", ""),
                            description = obj.optString("description", ""),
                            isCustom = false,
                        )
                    )
                }
            } catch (e: Exception) {
                Log.w(TAG, "Failed to parse style presets JSON: ${e.message}")
            }
            if (result.isNotEmpty()) {
                val immutable = result.toList()
                cachedBuiltinStylePresets = immutable
                return immutable
            }
            return emptyList()
        }
    }

    fun listVoicesJson(context: Context): String {
        if (!ensureInitialized(context)) return "[]"
        return nativeListVoicesJson()
    }

    private fun parseVoicesJson(raw: String): List<VoiceEntry>? {
        val result = mutableListOf<VoiceEntry>()
        try {
            val arr = JSONArray(raw)
            for (i in 0 until arr.length()) {
                val obj = arr.getJSONObject(i)
                result.add(
                    VoiceEntry(
                        voiceId = obj.optString("voice_id"),
                        displayName = obj.optString("display_name"),
                        languageTag = obj.optString("language_tag", "zh-CN"),
                        previewText = obj.optString("preview_text"),
                    )
                )
            }
        } catch (e: Exception) {
            Log.w(TAG, "Failed to parse voices JSON: ${e.message}")
            return null
        }
        return result
    }

    fun listVoices(context: Context): List<VoiceEntry> {
        if (!ensureInitialized(context)) return emptyList()
        return cachedVoices.refresh()
    }

    private fun registerThermalObserver(context: Context) {
        if (thermalRegistered || Build.VERSION.SDK_INT < Build.VERSION_CODES.Q) return
        try {
            val pm = context.getSystemService(Context.POWER_SERVICE) as? PowerManager ?: return
            nativeNotifyThermalStatus(mapThermalLevel(pm.currentThermalStatus))
            pm.addThermalStatusListener { status ->
                nativeNotifyThermalStatus(mapThermalLevel(status))
            }
            thermalRegistered = true
        } catch (e: Exception) {
            Log.w(TAG, "Thermal listener registration skipped: ${e.message}")
        }
    }

    private fun mapThermalLevel(androidStatus: Int): Int = when {
        androidStatus <= PowerManager.THERMAL_STATUS_NONE -> 0
        androidStatus == PowerManager.THERMAL_STATUS_LIGHT -> 1
        androidStatus == PowerManager.THERMAL_STATUS_MODERATE -> 2
        androidStatus == PowerManager.THERMAL_STATUS_SEVERE -> 3
        else -> 4
    }
}
