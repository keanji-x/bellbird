package io.bellbird.tts

import android.content.Context
import android.content.res.AssetManager
import android.net.Uri
import android.os.Build
import android.os.PowerManager
import android.util.Log
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.io.IOException
import java.io.InputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.channels.FileChannel
import java.nio.file.AtomicMoveNotSupportedException
import java.nio.file.Files
import java.nio.file.LinkOption
import java.nio.file.StandardCopyOption
import java.nio.file.StandardOpenOption
import java.util.concurrent.atomic.AtomicLong
import java.util.zip.CRC32

private const val BUILTIN_ANCHORS_SUBDIR = "anchors"
private const val BUNDLED_ANCHORS_SUBDIR = "bundled_anchors"
private const val ANCHOR_WAV_EXTENSION = ".wav"
private const val BBAN_VERSION = 1
private const val ANCHOR_MAX_META_BYTES = 16 * 1024
private const val ANCHOR_MAX_DURATION_SECS = 10
private const val MAX_BUNDLED_ANCHOR_BYTES = 1_310_720L // Matches Rust MAX_ANCHOR_WAV_BYTES (1.25 MiB)
private val SUPPORTED_ANCHOR_SAMPLE_RATES = setOf(16_000, 24_000, 44_100, 48_000)
private val ANCHOR_SEED_SEQ = AtomicLong(0L)

internal fun isSafeCustomVoiceId(id: String): Boolean {
    if (!id.startsWith("custom_") || id.length <= "custom_".length || id.length > 48) {
        return false
    }
    return id.all { ch -> ch in 'a'..'z' || ch in '0'..'9' || ch == '_' || ch == '-' }
}

internal fun isSafeBuiltinAnchorId(id: String): Boolean {
    if (id.isEmpty() || id.length > 48 || id.startsWith("custom_")) {
        return false
    }
    return id.all { ch -> ch in 'a'..'z' || ch in '0'..'9' || ch == '_' || ch == '-' }
}

internal fun isSafeBundledAnchorAssetName(name: String): Boolean {
    if (!name.endsWith(ANCHOR_WAV_EXTENSION)) return false
    val stem = name.removeSuffix(ANCHOR_WAV_EXTENSION)
    return isSafeBuiltinAnchorId(stem)
}

/**
 * Validates canonical PCM16 WAV + trailing `bban` v1 RIFF chunk and IEEE CRC32
 * (matching Rust `voice_store::decode_anchor_wav`).
 */
internal fun isValidAnchorWavBytes(bytes: ByteArray): Boolean {
    if (bytes.size < 44 || bytes.size.toLong() > MAX_BUNDLED_ANCHOR_BYTES) return false
    fun ascii4(off: Int, s: String): Boolean =
        bytes[off] == s[0].code.toByte() &&
            bytes[off + 1] == s[1].code.toByte() &&
            bytes[off + 2] == s[2].code.toByte() &&
            bytes[off + 3] == s[3].code.toByte()
    if (!ascii4(0, "RIFF") || !ascii4(8, "WAVE")) return false
    val le = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
    val riffSize = le.getInt(4).toLong() and 0xFFFF_FFFFL
    if (riffSize + 8L != bytes.size.toLong()) return false

    var cursor = 12
    var chunks = 0
    var sampleRate = 0
    var pcmOff = -1
    var pcmLen = 0
    var bbanOff = -1
    var bbanLen = 0

    while (cursor < bytes.size) {
        if (++chunks > 32 || cursor + 8 > bytes.size) return false
        val lenLong = le.getInt(cursor + 4).toLong() and 0xFFFF_FFFFL
        val dataStart = cursor + 8
        val dataEnd = dataStart + lenLong
        val pad = (lenLong and 1L).toInt()
        val next = dataEnd + pad
        if (next > bytes.size.toLong()) return false
        if (pad == 1 && bytes[dataEnd.toInt()] != 0.toByte()) return false

        when {
            ascii4(cursor, "fmt ") -> {
                if (sampleRate != 0 || pcmOff >= 0 || lenLong != 16L) return false
                val fmt = le.getShort(dataStart).toInt() and 0xFFFF
                val ch = le.getShort(dataStart + 2).toInt() and 0xFFFF
                val sr = le.getInt(dataStart + 4)
                val byteRate = le.getInt(dataStart + 8)
                val align = le.getShort(dataStart + 12).toInt() and 0xFFFF
                val bits = le.getShort(dataStart + 14).toInt() and 0xFFFF
                if (fmt != 1 || ch != 1 || bits != 16 || align != 2 || byteRate != sr * 2 ||
                    sr !in SUPPORTED_ANCHOR_SAMPLE_RATES
                ) return false
                sampleRate = sr
            }
            ascii4(cursor, "data") -> {
                if (sampleRate == 0 || pcmOff >= 0 || lenLong == 0L || (lenLong and 1L) != 0L) return false
                if (lenLong / 2L > sampleRate.toLong() * ANCHOR_MAX_DURATION_SECS) return false
                pcmOff = dataStart
                pcmLen = lenLong.toInt()
            }
            ascii4(cursor, "bban") -> {
                if (pcmOff < 0 || bbanOff >= 0 || next != bytes.size.toLong()) return false
                bbanOff = dataStart
                bbanLen = lenLong.toInt()
            }
            ascii4(cursor, "RIFF") -> return false
        }
        cursor = next.toInt()
    }
    if (sampleRate == 0 || pcmOff < 0 || bbanOff < 0) return false
    val jsonLen = bbanLen - 8
    if (jsonLen !in 1..ANCHOR_MAX_META_BYTES) return false
    val version = le.getShort(bbanOff).toInt() and 0xFFFF
    val reserved = le.getShort(bbanOff + 2).toInt() and 0xFFFF
    val expectedCrc = le.getInt(bbanOff + 4).toLong() and 0xFFFF_FFFFL
    if (version != BBAN_VERSION || reserved != 0) return false

    val prefix = ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN)
        .putInt(sampleRate).putInt(pcmLen).array()
    val crc = CRC32()
    crc.update(prefix)
    crc.update(bytes, pcmOff, pcmLen)
    crc.update(bytes, bbanOff + 8, jsonLen)
    return crc.value == expectedCrc
}

private fun isValidPersistedAnchorFile(voicesDir: File, candidate: File): Boolean = try {
    if (Files.isSymbolicLink(voicesDir.toPath()) ||
        candidate.parentFile.let { it != null && Files.isSymbolicLink(it.toPath()) } ||
        Files.isSymbolicLink(candidate.toPath()) ||
        !candidate.isFile
    ) {
        false
    } else {
        val size = candidate.length()
        size in 44..MAX_BUNDLED_ANCHOR_BYTES &&
            isValidAnchorWavBytes(Files.readAllBytes(candidate.toPath()))
    }
} catch (_: Exception) {
    false
}

internal fun hasPersistedVoiceAnchor(voicesDir: File, voiceId: String): Boolean {
    if (voiceId.isBlank()) return false
    if (voiceId.startsWith("custom_")) {
        if (!isSafeCustomVoiceId(voiceId)) return false
        return isValidPersistedAnchorFile(voicesDir, File(voicesDir, "$voiceId$ANCHOR_WAV_EXTENSION"))
    }
    if (!isSafeBuiltinAnchorId(voiceId)) return false
    return isValidPersistedAnchorFile(
        voicesDir,
        File(File(voicesDir, BUNDLED_ANCHORS_SUBDIR), "$voiceId$ANCHOR_WAV_EXTENSION"),
    ) || isValidPersistedAnchorFile(
        voicesDir,
        File(File(voicesDir, BUILTIN_ANCHORS_SUBDIR), "$voiceId$ANCHOR_WAV_EXTENSION"),
    )
}

/**
 * Synchronizes optional pre-bundled studio built-in `.wav` anchors from the winning ModelPack/APK
 * `assets/voices/` into `<voicesDir>/bundled_anchors/` atomically:
 * - Writes new seeds and atomically replaces existing seeds in `bundled_anchors/` when bytes differ.
 * - Withdraws all stale seeds in `bundled_anchors/` not present in the winning source (including
 *   when switching to a seedless ModelPack or local `.qtts` file).
 * - Never touches engine cold-generated anchors in `<voicesDir>/anchors/` or custom voices.
 */
internal fun seedBundledBuiltinAnchors(
    voicesDir: File,
    assetNames: List<String>,
    openAsset: (String) -> InputStream,
    logInfo: (String) -> Unit = {},
    logWarn: (String) -> Unit = {},
): Int {
    val safeNames = assetNames.filter(::isSafeBundledAnchorAssetName).distinct().sorted()

    try {
        if (Files.isSymbolicLink(voicesDir.toPath())) {
            logWarn("Skipping bundled voice anchor seeding: voicesDir is a symlink")
            return 0
        }
    } catch (_: Exception) {
        return 0
    }

    val anchorsDir = File(voicesDir, BUNDLED_ANCHORS_SUBDIR)
    try {
        if (anchorsDir.exists() && (Files.isSymbolicLink(anchorsDir.toPath()) || !anchorsDir.isDirectory)) {
            logWarn("Skipping bundled voice anchor seeding: anchors path is not a regular directory")
            return 0
        }
        if (safeNames.isEmpty()) {
            if (anchorsDir.isDirectory) {
                withdrawStaleBuiltinAnchors(anchorsDir, emptySet(), logInfo)
            }
            return 0
        }
        if (!anchorsDir.exists() && !anchorsDir.mkdirs() && !anchorsDir.isDirectory) {
            logWarn("Failed to create built-in anchors directory: ${anchorsDir.absolutePath}")
            return 0
        }
    } catch (e: Exception) {
        logWarn("Failed to prepare built-in anchors directory: ${e.message}")
        return 0
    }

    var seeded = 0
    val activeValidNames = mutableSetOf<String>()
    val buf = ByteArray(16 * 1024)
    for (name in safeNames) {
        val dest = File(anchorsDir, name)
        val destIsSymlink = try {
            Files.isSymbolicLink(dest.toPath())
        } catch (_: Exception) {
            true
        }
        if (destIsSymlink) {
            logWarn("Skipping bundled voice anchor $name: destination is a symlink")
            continue
        }

        val seq = ANCHOR_SEED_SEQ.incrementAndGet()
        val tmp = File(anchorsDir, "$name.seed.tmp.${Thread.currentThread().id}.$seq")
        try {
            val payloadOut = java.io.ByteArrayOutputStream()
            var totalBytes = 0L
            openAsset(name).use { input ->
                while (true) {
                    val n = input.read(buf)
                    if (n <= 0) break
                    totalBytes += n
                    if (totalBytes > MAX_BUNDLED_ANCHOR_BYTES) {
                        throw IOException("bundled anchor $name exceeds $MAX_BUNDLED_ANCHOR_BYTES bytes")
                    }
                    payloadOut.write(buf, 0, n)
                }
            }
            val bytes = payloadOut.toByteArray()
            if (!isValidAnchorWavBytes(bytes)) {
                logWarn("Skipped invalid bundled voice anchor asset: $name ($totalBytes bytes)")
                continue
            }
            activeValidNames.add(name)

            val unchanged = try {
                Files.isRegularFile(dest.toPath(), LinkOption.NOFOLLOW_LINKS) &&
                    Files.size(dest.toPath()) == bytes.size.toLong() &&
                    Files.readAllBytes(dest.toPath()).contentEquals(bytes)
            } catch (_: Exception) {
                false
            }
            if (unchanged) continue

            FileChannel.open(
                tmp.toPath(),
                StandardOpenOption.CREATE_NEW,
                StandardOpenOption.WRITE,
            ).use { channel ->
                val bb = ByteBuffer.wrap(bytes)
                while (bb.hasRemaining()) {
                    channel.write(bb)
                }
                channel.force(true)
            }

            try {
                Files.move(
                    tmp.toPath(),
                    dest.toPath(),
                    StandardCopyOption.REPLACE_EXISTING,
                    StandardCopyOption.ATOMIC_MOVE,
                )
            } catch (_: AtomicMoveNotSupportedException) {
                Files.move(tmp.toPath(), dest.toPath(), StandardCopyOption.REPLACE_EXISTING)
            }
            seeded++
            logInfo("Synced bundled built-in voice anchor: $name ($totalBytes bytes)")
        } catch (e: Exception) {
            Files.deleteIfExists(tmp.toPath())
            logWarn("Failed to seed bundled voice anchor $name: ${e.message}")
        }
    }
    withdrawStaleBuiltinAnchors(anchorsDir, activeValidNames, logInfo)
    return seeded
}

private fun withdrawStaleBuiltinAnchors(
    anchorsDir: File,
    activeNames: Set<String>,
    logInfo: (String) -> Unit,
) {
    val entries = anchorsDir.listFiles() ?: return
    for (entry in entries) {
        val name = entry.name
        if (!isSafeBundledAnchorAssetName(name) || name in activeNames) continue
        try {
            val path = entry.toPath()
            if (!Files.isSymbolicLink(path) && Files.isRegularFile(path, LinkOption.NOFOLLOW_LINKS)) {
                if (Files.deleteIfExists(path)) {
                    logInfo("Withdrew stale bundled voice anchor: $name")
                }
            }
        } catch (_: Exception) {
            // Best-effort cleanup of stale bundled anchor
        }
    }
}

data class VoiceEntry(
    val voiceId: String,
    val displayName: String,
    val languageTag: String,
    val previewText: String,
)

data class CustomVoiceEntry(
    val voiceId: String,
    val displayName: String,
    val languageTag: String,
    val previewText: String,
    val createdAtMs: Long = 0L,
) {
    fun toMap(): Map<String, Any> = mapOf(
        "voiceId" to voiceId,
        "displayName" to displayName,
        "languageTag" to languageTag,
        "previewText" to previewText,
        "createdAtMs" to createdAtMs,
        "isCustom" to true,
    )
}

data class VoiceOperationResult(
    val status: Int,
    val voice: CustomVoiceEntry? = null,
    val errorCode: String? = null,
    val errorMessage: String? = null,
) {
    val isOk: Boolean get() = status == EngineBridge.STATUS_OK && voice != null
}

data class StylePresetEntry(
    val id: String,
    val displayName: String,
    val controlPrompt: String,
    val description: String = "",
    val isCustom: Boolean = false,
    val sourceId: String = "",
    val sourceIsDesigned: Boolean = false,
) {
    fun toMap(): Map<String, Any> = mapOf(
        "id" to id,
        "displayName" to displayName,
        "controlPrompt" to controlPrompt,
        "description" to description,
        "isCustom" to isCustom,
        "sourceId" to sourceId,
        "sourceIsDesigned" to sourceIsDesigned,
    )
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

    // Rust binds one immutable output format per engine process. Read only after init.
    val outputHz: Int by lazy {
        nativeOutputSampleRate().also { check(it > 0) { "PCM format unavailable" } }
    }
    const val CHANNELS = 1
    val chunkBytes: Int get() = outputHz / 5 * 2 // 200 ms mono PCM16

    @JvmStatic private external fun nativeOutputSampleRate(): Int

    const val STATUS_OK = 0
    const val STATUS_ERR_NOT_INIT = 1
    const val STATUS_ERR_INVALID_ARG = 2
    const val STATUS_ERR_INVALID_MODEL = 3
    const val STATUS_ERR_UNKNOWN_VOICE = 4
    const val STATUS_ERR_CANCELLED = 5
    const val STATUS_ERR_INTERNAL = 99

    @Volatile
    private var thermalRegistered = false

    @Volatile
    private var activeModelName: String = ""

    @Volatile
    private var lastInitError: String? = null

    private val cachedVoices = VoiceCatalog { parseVoicesJson(nativeListVoicesJson()) }
    private val initGate = EngineInitGate(cachedVoices)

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
            val packCode: Long? = null,
        ) : ModelSourcePayload()

        data class DirectoryPayload(
            val filesByName: Map<String, File>,
        ) : ModelSourcePayload()
    }

    private fun resolveBundledAccelBackends(appCtx: Context): List<String> {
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
     * and unrelated companion graphs are NEVER inherited.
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

    private fun listQttsFilesInDir(dir: File?): List<File> {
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
        return sortModelCandidates(files.map { it.name }).mapNotNull { byName[it] }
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
        val appCtx = context.applicationContext
        installBreadcrumb(appCtx)
        Diagnostics.engine = EngineFacts(init = InitState.LOADING)
        val trustedPacks = discoverTrustedModelPacks(appCtx) { state, rejected ->
            Diagnostics.engine = Diagnostics.engine.copy(pack = state, signatureRejected = rejected)
        }
        val bundledBackends = resolveBundledAccelBackends(appCtx)
        Diagnostics.engine = Diagnostics.engine.copy(
            packCode = trustedPacks.singleOrNull()?.versionCode,
            qnnPlugin = "qnn" in bundledBackends,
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
        val companionSources = trustedPacks.map { pack ->
            val packLabel = "companion pack ${pack.packageName}"
            val packSnapshotKey = "${pack.packageName}:${pack.versionCode}:${pack.lastUpdateTime}"
            ModelSourceBundle<ModelSourcePayload>(
                tier = ModelSourceTier.COMPANION_PACK,
                sourceLabel = packLabel,
                modelNames = listQttsAssets(pack.assets, packLabel),
                allowsSourceAccel = true,
                payload = ModelSourcePayload.AssetPayload(
                    assets = pack.assets,
                    packCode = pack.versionCode,
                    sourceStampSuffix = "${pack.packageName}@${pack.versionCode}:${pack.lastUpdateTime}",
                ),
                sourceKey = "companion:$packSnapshotKey",
            )
        }
        val privateFiles = listQttsFilesInDir(File(appCtx.filesDir, "models"))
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

        val orderedSources = prioritizeLastWinner(
            sources = buildOrderedModelSources(
                localApk = localApkSource,
                trustedPacks = companionSources,
                privateFilesDir = privateSource,
                externalFilesDir = externalSource,
            ),
            lastWinnerKey = VoicePreferences.getLastModelSourceKey(appCtx),
        )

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
            activeModelName = ""
            lastInitError = "未找到模型文件（.qtts），请安装配套模型包或导入本地模型"
            Log.w(TAG, "Bellbird native engine unavailable: $lastInitError")
            return@ensureInitialized false
        }

        var firstFailure: String? = null
        val outcome = tryInitializeOrderedModelSources(
            sources = orderedSources,
            prepareSource = { source ->
                val packCode = (source.payload as? ModelSourcePayload.AssetPayload)?.packCode
                Diagnostics.engine = Diagnostics.engine.preparing(source.tier, packCode)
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
                when (val payload = source.payload) {
                    is ModelSourcePayload.AssetPayload -> {
                        tryInitFromAssetManager(
                            assets = payload.assets,
                            assetName = modelName,
                            sourceLabel = source.sourceLabel,
                            cacheDir = cacheDir,
                        )
                    }
                    is ModelSourcePayload.DirectoryPayload -> {
                        val modelFile = payload.filesByName[modelName]
                        if (modelFile == null) {
                            "本地模型文件缺失（$modelName）"
                        } else {
                            val status = nativeInitFromPath(modelFile.absolutePath, cacheDir)
                            if (status == STATUS_ERR_INVALID_MODEL) {
                                Diagnostics.engine = Diagnostics.engine.progress(InitState.INVALID_MODEL)
                            }
                            if (status == STATUS_OK) {
                                Log.i(TAG, "Bellbird native engine opened from local file: ${modelFile.absolutePath}")
                                null
                            } else {
                                val err = "本地模型加载失败（${modelFile.name}，错误码 $status）"
                                Log.e(TAG, err)
                                err
                            }
                        }
                    }
                }.also { error ->
                    if (error != null && Diagnostics.engine.init == InitState.LOADING) {
                        Diagnostics.engine = Diagnostics.engine.progress(InitState.OPEN_FAILED)
                    }
                }
            },
            onFirstError = { err -> firstFailure = err },
            onModelOpened = { source, modelName ->
                // Sync bundled built-in voice anchors from the winning source (updating changed seeds
                // and withdrawing stale seeds when switching packs or to a local seedless model),
                // then reload native voicesDir so L1/L2 state stays consistent.
                val payload = source.payload
                if (payload is ModelSourcePayload.AssetPayload) {
                    seedBundledBuiltinAnchorsFromSource(
                        assets = payload.assets,
                        voicesDir = voicesDir,
                        sourceLabel = source.sourceLabel,
                    )
                } else {
                    seedBundledBuiltinAnchors(
                        voicesDir = voicesDir,
                        assetNames = emptyList(),
                        openAsset = { throw IOException("no bundled assets for local model") },
                        logInfo = { Log.i(TAG, "[${source.sourceLabel}] $it") },
                        logWarn = { Log.w(TAG, "[${source.sourceLabel}] $it") },
                    )
                }
                val reloadStatus = nativeSetVoicesDir(voicesDir.absolutePath)
                Diagnostics.engine = Diagnostics.engine.copy(anchorReload = reloadStatus == STATUS_OK)
                if (reloadStatus != STATUS_OK) {
                    Log.w(TAG, "Failed to reload custom voices dir after anchor sync: status=$reloadStatus")
                }
                // Finalize engine metadata before EngineInitGate refreshes cachedVoices and releases initialized=true.
                activeModelName = modelName
                lastInitError = null
                registerThermalObserver(appCtx)
                if (source.sourceKey.isNotEmpty()) {
                    VoicePreferences.setLastModelSourceKey(appCtx, source.sourceKey)
                }
                Diagnostics.engine = Diagnostics.engine.progress(InitState.READY)
                Log.i(TAG, "Bellbird native engine initialized from ${source.sourceLabel}: $modelName")
            },
        )

        if (outcome != null) return@ensureInitialized true

        if (Diagnostics.engine.init == InitState.LOADING) {
            Diagnostics.engine = Diagnostics.engine.progress(InitState.STAGE_FAILED)
        }
        activeModelName = ""
        lastInitError = firstFailure ?: "未找到模型文件（.qtts），请安装配套模型包或导入本地模型"
        Log.w(TAG, "Bellbird native engine unavailable: $lastInitError")
        false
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
        val ready = initGate.initialized
        return hashMapOf(
            "ready" to ready,
            "modelName" to activeModelName,
            "error" to lastInitError,
            "htpActive" to (ready && nativeIsHtpActive()),
            "supportsBatch4" to (ready && nativeSupportsBatch4()),
            "supportsStyleControl" to (ready && nativeSupportsStyleControl()),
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

    /** Non-blocking HTP active check reflecting actual runtime execution profile & poison state. */
    fun isHtpActiveIfInitialized(): Boolean = initGate.initialized && nativeIsHtpActive()

    /** Non-blocking Batch=4 capability check. */
    fun supportsBatch4IfInitialized(): Boolean = initGate.initialized && nativeSupportsBatch4()

    fun getEngineStatus(context: Context): Map<String, Any?> {
        ensureInitialized(context)
        val ready = initGate.initialized
        return hashMapOf(
            "ready" to ready,
            "modelName" to activeModelName,
            "error" to lastInitError,
            "supportsStyleControl" to (ready && nativeSupportsStyleControl()),
            "supportsVoiceCloning" to (ready && nativeSupportsVoiceCloning()),
            "htpActive" to isHtpActiveIfInitialized(),
        )
    }

    fun supportsVoiceCloning(context: Context): Boolean {
        if (!ensureInitialized(context)) return false
        return nativeSupportsVoiceCloning()
    }

    fun listCustomVoicesJson(context: Context): String {
        if (!ensureInitialized(context)) return "[]"
        return nativeListCustomVoicesJson()
    }

    fun listCustomVoices(context: Context): List<CustomVoiceEntry> {
        val raw = listCustomVoicesJson(context)
        val result = mutableListOf<CustomVoiceEntry>()
        try {
            val arr = JSONArray(raw)
            for (i in 0 until arr.length()) {
                val obj = arr.optJSONObject(i) ?: continue
                parseCustomVoiceObject(obj)?.let(result::add)
            }
        } catch (e: Exception) {
            Log.w(TAG, "Failed to parse custom voices JSON: ${e.message}")
        }
        return result
    }

    fun createVoiceFromPcm(
        context: Context,
        displayName: String,
        pcm: ShortArray,
        sampleRate: Int,
        languageTag: String? = "zh-CN",
        cancelTokenPtr: Long = 0L,
    ): VoiceOperationResult {
        if (!ensureInitialized(context)) {
            return VoiceOperationResult(
                status = STATUS_ERR_NOT_INIT,
                errorCode = "NOT_INITIALIZED",
                errorMessage = lastInitError ?: "Voice engine is not initialized",
            )
        }
        if (!nativeSupportsVoiceCloning()) {
            return VoiceOperationResult(
                status = STATUS_ERR_INVALID_MODEL,
                errorCode = "UNSUPPORTED",
                errorMessage = "Active model does not include the voice-cloning audio encoder",
            )
        }
        val cleanName = displayName.trim()
        if (cleanName.isEmpty()) {
            return VoiceOperationResult(
                status = STATUS_ERR_INVALID_ARG,
                errorCode = "INVALID_ARG",
                errorMessage = "Voice display name must not be empty",
            )
        }
        if (pcm.isEmpty() || sampleRate <= 0) {
            return VoiceOperationResult(
                status = STATUS_ERR_INVALID_ARG,
                errorCode = "INVALID_ARG",
                errorMessage = "Reference audio is empty or has invalid sample rate",
            )
        }
        val outStatus = IntArray(1)
        val rawJson = nativeCreateVoiceFromPcm(
            displayName = cleanName,
            pcm = pcm,
            sampleRate = sampleRate,
            languageTag = languageTag?.trim()?.takeIf { it.isNotEmpty() },
            cancelTokenPtr = cancelTokenPtr,
            outStatus = outStatus,
        )
        val status = outStatus[0]
        cachedVoices.afterMutation(status)
        if (status != STATUS_OK || rawJson.isNullOrBlank()) {
            val effectiveStatus = if (status != STATUS_OK) status else STATUS_ERR_INTERNAL
            return VoiceOperationResult(
                status = effectiveStatus,
                errorCode = mapStatusToErrorCode(effectiveStatus),
                errorMessage = mapStatusToMessage(effectiveStatus, isAudioCreate = true),
            )
        }
        val parsed = try {
            parseCustomVoiceObject(JSONObject(rawJson))
        } catch (e: Exception) {
            Log.w(TAG, "Failed to parse created custom voice JSON: ${e.message}")
            null
        }
        return if (parsed != null) {
            VoiceOperationResult(status = STATUS_OK, voice = parsed)
        } else {
            VoiceOperationResult(
                status = STATUS_ERR_INTERNAL,
                errorCode = "INTERNAL",
                errorMessage = "Failed to parse created voice metadata",
            )
        }
    }

    fun createVoiceFromStyle(
        context: Context,
        displayName: String,
        controlPrompt: String,
        languageTag: String? = null,
        cancelTokenPtr: Long = 0L,
    ): VoiceOperationResult {
        if (!ensureInitialized(context)) {
            return VoiceOperationResult(
                status = STATUS_ERR_NOT_INIT,
                errorCode = "NOT_INITIALIZED",
                errorMessage = lastInitError ?: "Voice engine is not initialized",
            )
        }
        if (!nativeSupportsStyleControl() || !nativeSupportsVoiceCloning()) {
            return VoiceOperationResult(
                status = STATUS_ERR_INVALID_MODEL,
                errorCode = "UNSUPPORTED",
                errorMessage = "Active model does not support voice design anchors",
            )
        }
        val cleanName = displayName.trim()
        if (cleanName.isEmpty()) {
            return VoiceOperationResult(
                status = STATUS_ERR_INVALID_ARG,
                errorCode = "INVALID_ARG",
                errorMessage = "Voice display name must not be empty",
            )
        }
        val cleanPrompt = VoicePreferences.sanitizeControlPrompt(controlPrompt)
        if (cleanPrompt.isEmpty()) {
            return VoiceOperationResult(
                status = STATUS_ERR_INVALID_ARG,
                errorCode = "INVALID_ARG",
                errorMessage = "Voice design control prompt must not be empty",
            )
        }
        val outStatus = IntArray(1)
        val rawJson = nativeCreateVoiceFromStyle(
            displayName = cleanName,
            controlPrompt = cleanPrompt,
            languageTag = languageTag?.trim()?.takeIf { it.isNotEmpty() },
            cancelTokenPtr = cancelTokenPtr,
            outStatus = outStatus,
        )
        val status = outStatus[0]
        cachedVoices.afterMutation(status)
        if (status != STATUS_OK || rawJson.isNullOrBlank()) {
            val effectiveStatus = if (status != STATUS_OK) status else STATUS_ERR_INTERNAL
            return VoiceOperationResult(
                status = effectiveStatus,
                errorCode = mapStatusToErrorCode(effectiveStatus),
                errorMessage = mapStatusToMessage(effectiveStatus, isAudioCreate = false),
            )
        }
        val parsed = try {
            parseCustomVoiceObject(JSONObject(rawJson))
        } catch (e: Exception) {
            Log.w(TAG, "Failed to parse designed custom voice JSON: ${e.message}")
            null
        }
        return if (parsed != null) {
            VoiceOperationResult(status = STATUS_OK, voice = parsed)
        } else {
            VoiceOperationResult(
                status = STATUS_ERR_INTERNAL,
                errorCode = "INTERNAL",
                errorMessage = "Failed to parse designed voice metadata",
            )
        }
    }

    fun createVoiceFromAudioUri(
        context: Context,
        displayName: String,
        uri: Uri,
        languageTag: String? = "zh-CN",
        isCancelled: () -> Boolean = { false },
        cancelTokenPtr: Long = 0L,
    ): VoiceOperationResult {
        val decoded = try {
            AudioImportDecoder.decodeUri(context, uri, isCancelled)
        } catch (e: InterruptedException) {
            Thread.currentThread().interrupt()
            return VoiceOperationResult(
                status = STATUS_ERR_CANCELLED,
                errorCode = "CANCELLED",
                errorMessage = "Audio import cancelled",
            )
        } catch (e: Exception) {
            return VoiceOperationResult(
                status = STATUS_ERR_INVALID_ARG,
                errorCode = "DECODE_ERROR",
                errorMessage = e.message ?: "Failed to decode audio file",
            )
        }
        return createVoiceFromPcm(
            context = context,
            displayName = displayName,
            pcm = decoded.samples,
            sampleRate = decoded.sampleRate,
            languageTag = languageTag,
            cancelTokenPtr = cancelTokenPtr,
        )
    }

    fun createVoiceFromAudioFile(
        context: Context,
        displayName: String,
        filePath: String,
        languageTag: String? = "zh-CN",
        isCancelled: () -> Boolean = { false },
        cancelTokenPtr: Long = 0L,
    ): VoiceOperationResult {
        val decoded = try {
            AudioImportDecoder.decodeFile(filePath, isCancelled)
        } catch (e: InterruptedException) {
            Thread.currentThread().interrupt()
            return VoiceOperationResult(
                status = STATUS_ERR_CANCELLED,
                errorCode = "CANCELLED",
                errorMessage = "Audio import cancelled",
            )
        } catch (e: Exception) {
            return VoiceOperationResult(
                status = STATUS_ERR_INVALID_ARG,
                errorCode = "DECODE_ERROR",
                errorMessage = e.message ?: "Failed to decode audio file",
            )
        }
        return createVoiceFromPcm(
            context = context,
            displayName = displayName,
            pcm = decoded.samples,
            sampleRate = decoded.sampleRate,
            languageTag = languageTag,
            cancelTokenPtr = cancelTokenPtr,
        )
    }

    fun deleteCustomVoice(context: Context, voiceId: String): Int {
        if (!ensureInitialized(context)) return STATUS_ERR_NOT_INIT
        val cleanId = voiceId.trim()
        if (cleanId.isEmpty()) return STATUS_ERR_INVALID_ARG
        val status = nativeDeleteCustomVoice(cleanId)
        cachedVoices.afterMutation(status)
        if (status == STATUS_OK && VoicePreferences.getDefaultVoiceId(context) == cleanId) {
            val fallback = cachedVoices.snapshot.firstOrNull()?.voiceId
            if (!fallback.isNullOrBlank()) {
                VoicePreferences.setDefaultVoiceId(context, fallback)
            }
        }
        return status
    }

    fun renameCustomVoice(
        context: Context,
        voiceId: String,
        displayName: String,
    ): VoiceOperationResult {
        if (!ensureInitialized(context)) {
            return VoiceOperationResult(
                status = STATUS_ERR_NOT_INIT,
                errorCode = "NOT_INITIALIZED",
                errorMessage = lastInitError ?: "Voice engine is not initialized",
            )
        }
        val cleanId = voiceId.trim()
        val cleanName = displayName.trim()
        if (cleanId.isEmpty() || cleanName.isEmpty()) {
            return VoiceOperationResult(
                status = STATUS_ERR_INVALID_ARG,
                errorCode = "INVALID_ARG",
                errorMessage = "voiceId and displayName must not be empty",
            )
        }
        val outStatus = IntArray(1)
        val rawJson = nativeRenameCustomVoice(cleanId, cleanName, outStatus)
        val status = outStatus[0]
        cachedVoices.afterMutation(status)
        if (status != STATUS_OK || rawJson.isNullOrBlank()) {
            val effectiveStatus = if (status != STATUS_OK) status else STATUS_ERR_INTERNAL
            return VoiceOperationResult(
                status = effectiveStatus,
                errorCode = mapStatusToErrorCode(effectiveStatus),
                errorMessage = mapStatusToMessage(effectiveStatus, isAudioCreate = false),
            )
        }
        val parsed = try {
            parseCustomVoiceObject(JSONObject(rawJson))
        } catch (e: Exception) {
            Log.w(TAG, "Failed to parse renamed custom voice JSON: ${e.message}")
            null
        }
        return if (parsed != null) {
            VoiceOperationResult(status = STATUS_OK, voice = parsed)
        } else {
            VoiceOperationResult(
                status = STATUS_ERR_INTERNAL,
                errorCode = "INTERNAL",
                errorMessage = "Failed to parse renamed voice metadata",
            )
        }
    }

    fun importAnchorWav(
        context: Context,
        wavBytes: ByteArray,
        displayNameOverride: String? = null,
        cancelTokenPtr: Long = 0L,
    ): VoiceOperationResult {
        if (!ensureInitialized(context)) {
            return VoiceOperationResult(
                status = STATUS_ERR_NOT_INIT,
                errorCode = "NOT_INITIALIZED",
                errorMessage = lastInitError ?: "Voice engine is not initialized",
            )
        }
        if (!nativeSupportsVoiceCloning()) {
            return VoiceOperationResult(
                status = STATUS_ERR_INVALID_MODEL,
                errorCode = "UNSUPPORTED",
                errorMessage = "Active model does not support external voice anchors",
            )
        }
        if (wavBytes.isEmpty() || wavBytes.size.toLong() > MAX_BUNDLED_ANCHOR_BYTES) {
            return VoiceOperationResult(
                status = STATUS_ERR_INVALID_ARG,
                errorCode = "INVALID_ARG",
                errorMessage = "Anchor WAV size out of bounds",
            )
        }
        val outStatus = IntArray(1)
        val rawJson = nativeImportAnchorWav(
            wavBytes = wavBytes,
            displayName = displayNameOverride?.trim()?.takeIf { it.isNotEmpty() },
            cancelTokenPtr = cancelTokenPtr,
            outStatus = outStatus,
        )
        val status = outStatus[0]
        cachedVoices.afterMutation(status)
        if (status != STATUS_OK || rawJson.isNullOrBlank()) {
            val effectiveStatus = if (status != STATUS_OK) status else STATUS_ERR_INTERNAL
            return VoiceOperationResult(
                status = effectiveStatus,
                errorCode = mapStatusToErrorCode(effectiveStatus),
                errorMessage = mapStatusToMessage(effectiveStatus, isAudioCreate = true),
            )
        }
        val parsed = try {
            parseCustomVoiceObject(JSONObject(rawJson))
        } catch (e: Exception) {
            Log.w(TAG, "Failed to parse imported anchor voice JSON: ${e.message}")
            null
        }
        return if (parsed != null) {
            VoiceOperationResult(status = STATUS_OK, voice = parsed)
        } else {
            VoiceOperationResult(
                status = STATUS_ERR_INTERNAL,
                errorCode = "INTERNAL",
                errorMessage = "Failed to parse imported anchor metadata",
            )
        }
    }

    fun exportAnchorWav(
        context: Context,
        voiceId: String,
        includeTranscript: Boolean = false,
    ): ByteArray? {
        if (!ensureInitialized(context)) return null
        val cleanId = voiceId.trim()
        if (!isSafeCustomVoiceId(cleanId)) return null
        val outStatus = IntArray(1)
        val bytes = nativeExportAnchorWav(cleanId, includeTranscript, outStatus)
        return if (outStatus[0] == STATUS_OK && bytes != null && bytes.isNotEmpty()) bytes else null
    }

    private fun parseCustomVoiceObject(obj: JSONObject): CustomVoiceEntry? {
        val id = obj.optString("voice_id").trim()
        if (id.isEmpty()) return null
        return CustomVoiceEntry(
            voiceId = id,
            displayName = obj.optString("display_name", id),
            languageTag = obj.optString("language_tag", "zh-CN"),
            previewText = obj.optString("preview_text", ""),
            createdAtMs = obj.optLong("created_at_ms", 0L),
        )
    }

    internal fun mapStatusToErrorCode(status: Int): String = when (status) {
        STATUS_ERR_NOT_INIT -> "NOT_INITIALIZED"
        STATUS_ERR_INVALID_ARG -> "INVALID_ARG"
        STATUS_ERR_INVALID_MODEL -> "UNSUPPORTED"
        STATUS_ERR_UNKNOWN_VOICE -> "UNKNOWN_VOICE"
        STATUS_ERR_CANCELLED -> "CANCELLED"
        else -> "INTERNAL"
    }

    internal fun mapStatusToMessage(status: Int, isAudioCreate: Boolean = false): String = when (status) {
        STATUS_ERR_NOT_INIT -> "Voice engine is not initialized"
        STATUS_ERR_INVALID_ARG -> if (isAudioCreate) {
            "Invalid voice input: check display name, voice limit, or provide >= 1.5s of clear speech"
        } else {
            "Invalid argument for custom voice operation"
        }
        STATUS_ERR_INVALID_MODEL -> "Active model does not support custom voice creation"
        STATUS_ERR_UNKNOWN_VOICE -> "Custom voice not found"
        STATUS_ERR_CANCELLED -> "Operation cancelled"
        else -> "Custom voice operation failed (status=$status)"
    }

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
