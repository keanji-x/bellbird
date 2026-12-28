package io.bellbird.tts.packaging

import io.bellbird.tts.BuildConfig
import io.bellbird.tts.engine.StrictJsonParser
import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import java.nio.ByteBuffer
import java.nio.charset.CharacterCodingException
import java.nio.charset.CodingErrorAction
import java.nio.charset.StandardCharsets
import java.nio.file.AtomicMoveNotSupportedException
import java.nio.file.Files
import java.nio.file.LinkOption
import java.nio.file.StandardCopyOption
import java.security.MessageDigest
import java.util.UUID
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.locks.ReentrantReadWriteLock
import kotlin.concurrent.withLock

internal data class BbpackManifest(
    val packSchemaVersion: Int,
    val packId: String,
    val modelId: String,
    val packVersion: String,
    val targetArch: String,
    val accelBackend: String,
    val qnnSdkVersion: String,
    val minAppVersionCode: Long,
    val modelFile: String,
    val modelFp: String,
    val files: Map<String, String>,
) {
    val hasAccel: Boolean
        get() = accelBackend != "none" || files.keys.any { it.startsWith("accel/") }
}

internal data class BbpackInstallResult(
    val ok: Boolean,
    val code: String,
    val packId: String? = null,
    val modelFile: String? = null,
    val hasAccel: Boolean = false,
    val manifest: BbpackManifest? = null,
    val replacedPackIds: List<String> = emptyList(),
) {
    fun toMap(): Map<String, Any?> = mapOf(
        "ok" to ok,
        "code" to code,
        "packId" to packId,
        "modelFile" to modelFile,
        "hasAccel" to hasAccel,
    )
}

internal data class InstalledBbpack(
    val packDir: File,
    val manifest: BbpackManifest,
    val manifestSha256: String,
    val signatureVerified: Boolean,
    val allowsSourceAccel: Boolean,
    val compatible: Boolean,
    val incompatibleReason: String? = null,
    val totalSizeBytes: Long = 0L,
    val signedAccelFiles: Map<String, String> = emptyMap(),
    val signaturePresent: Boolean = false,
) {
    val isSignatureRejected: Boolean
        get() = (manifest.hasAccel || signaturePresent) && !signatureVerified

    val sourceKey: String
        get() = "bbpack:${manifest.packId}:${manifestSha256.take(12)}"

    val modelFileHandle: File
        get() = File(packDir, manifest.modelFile)

    fun toLocalModelMap(): Map<String, Any?> = mapOf(
        "fileName" to manifest.packId,
        "sizeBytes" to totalSizeBytes,
        "sourceKey" to sourceKey,
        "packId" to manifest.packId,
        "modelId" to manifest.modelId,
        "modelFile" to manifest.modelFile,
        "version" to manifest.packVersion,
        "targetArch" to manifest.targetArch,
        "hasAccel" to allowsSourceAccel,
        "minAppVersionCode" to manifest.minAppVersionCode,
        "compatible" to compatible,
        "incompatibleReason" to incompatibleReason,
        "format" to "bbpack",
    )
}

/**
 * Installer, load-time verifier, crash-recovery handler, and lifecycle manager for signed
 * `.bbpack` archives under app-private `filesDir/models/<packId>/`.
 */
internal object BbpackInstaller {
    const val MANIFEST_NAME = "pack_manifest.json"
    const val SIGNATURE_NAME = "pack_manifest.sig"
    const val PACK_SCHEMA_VERSION = 1
    const val MAX_MANIFEST_BYTES = 256 * 1024
    const val MAX_SIGNATURE_BYTES = 256
    const val MAX_ARCHIVE_BYTES = 8L * 1024 * 1024 * 1024
    const val MAX_ENTRY_BYTES = 6L * 1024 * 1024 * 1024
    const val MAX_TOTAL_BYTES = 12L * 1024 * 1024 * 1024
    const val MAX_ZIP_CD_BYTES = 16L * 1024 * 1024
    const val MAX_ZIP_ENTRIES = 512
    const val MIN_EXTRACT_HEADROOM_BYTES = 128L * 1024 * 1024
    const val SPACE_CHECK_INTERVAL_BYTES = 16L * 1024 * 1024
    const val PROGRESS_THROTTLE_MS = 150L

    /**
     * Process-wide read/write lock protecting installed `.bbpack` directory swaps & deletions:
     * - Read lock is held across `listInstalledPacks`, `verifyInstalledPackDir`, and `EngineBridge`'s
     *   `.bbpack` `prepareSource` + `openModel` + anchor-seeding window so concurrent installs/deletes
     *   cannot swap files underneath an active load.
     * - Write lock is held ONLY for microsecond directory renames (`recoverInterruptedSwaps`,
     *   2-move swap, and `deleteInstalledPack` rename to `.bbpack_trash_*`); all recursive directory
     *   deletions run OUTSIDE both `packStoreLock` and `ModelDownloadManager.commitLock`.
     */
    internal val packStoreLock = ReentrantReadWriteLock()
    private val activeStageDirs = ConcurrentHashMap.newKeySet<String>()
    internal val activeTrashDirs = ConcurrentHashMap.newKeySet<String>()

    internal const val QTTS_HEADER_BYTES = 128
    private const val COPY_BUFFER_BYTES = 64 * 1024
    private const val MIN_EXTRA_FREE_BYTES = 256L * 1024 * 1024
    private const val STAGE_PREFIX = ".bbpack_stage_"
    internal const val BACKUP_PREFIX = ".bbpack_backup_"
    internal const val TRASH_PREFIX = ".bbpack_trash_"

    private val ZIP_LOCAL_MAGIC = byteArrayOf(0x50, 0x4B, 0x03, 0x04)
    private val SAFE_PACK_ID_REGEX = Regex("^[a-z0-9][a-z0-9_-]{0,63}$")
    private val SAFE_SLUG_REGEX = Regex("^[a-z0-9][a-z0-9._-]{0,63}$")
    private val SAFE_ARCH_REGEX = Regex("^[a-z0-9_]{1,24}$")
    private val SAFE_BACKEND_REGEX = Regex("^[a-z0-9_]{1,23}$")
    private val SHA256_HEX_REGEX = Regex("^[0-9a-f]{64}$")
    private val MODEL_FP_HEX_REGEX = Regex("^[0-9a-f]{32}$")
    private val STRICT_PACK_VERSION_REGEX =
        Regex("^(?:([a-z0-9][a-z0-9_-]*)-)?v(0|[1-9][0-9]{0,8})$")
    private val REQUIRED_KEYS = setOf(
        "packSchemaVersion",
        "packId",
        "modelId",
        "packVersion",
        "targetArch",
        "accelBackend",
        "qnnSdkVersion",
        "minAppVersionCode",
        "modelFile",
        "modelFp",
        "files",
    )

    internal fun parseStrictPackVersion(raw: String?): Pair<String, Int>? {
        val normalized = raw?.trim()?.lowercase() ?: return null
        if (normalized.isEmpty()) return null
        val m = STRICT_PACK_VERSION_REGEX.matchEntire(normalized) ?: return null
        val num = m.groupValues[2].toIntOrNull() ?: return null
        return m.groupValues[1] to num
    }

    internal fun isStrictlyNewerPackVersion(
        installedVersion: String,
        incomingVersion: String,
    ): Boolean {
        val installed = parseStrictPackVersion(installedVersion) ?: return false
        val incoming = parseStrictPackVersion(incomingVersion) ?: return false
        return installed.first == incoming.first && incoming.second > installed.second
    }

    fun hasZipMagic(header: ByteArray, length: Int = header.size): Boolean {
        if (length < 4 || header.size < 4) return false
        for (i in 0 until 4) {
            if (header[i] != ZIP_LOCAL_MAGIC[i]) return false
        }
        return true
    }

    /**
     * Strict packId rule (no dots, no `.qtts`/`.bbpack` suffix collision with bare local files).
     */
    fun isSafePackId(value: String?): Boolean {
        if (value == null || !SAFE_PACK_ID_REGEX.matches(value)) return false
        val lower = value.lowercase()
        return !lower.endsWith(".qtts") && !lower.endsWith(".bbpack")
    }

    private fun isSafeModelId(value: String?): Boolean =
        value != null && !value.contains("..") && SAFE_SLUG_REGEX.matches(value)

    fun isSafePreferredLocalModel(value: String?): Boolean {
        val v = value?.trim().orEmpty()
        if (v.isEmpty()) return false
        if (isQttsFilename(v)) return true
        if (isSafePackId(v)) return true
        val slash = v.indexOf('/')
        if (slash > 0 && slash == v.lastIndexOf('/')) {
            val packId = v.substring(0, slash)
            val modelFile = v.substring(slash + 1)
            return isSafePackId(packId) && isQttsFilename(modelFile)
        }
        return false
    }

    fun defaultTrustedPublicKeys(): List<ByteArray> =
        Ed25519Verifier.parseTrustedPublicKeys(BuildConfig.BBPACK_TRUSTED_PUBLIC_KEYS)

    internal fun usableSpaceFor(dir: File): Long {
        var cur: File? = dir.absoluteFile
        while (cur != null && !cur.exists()) {
            cur = cur.parentFile
        }
        return cur?.usableSpace ?: 0L
    }

    /**
     * Pre-download check requiring space for BOTH the downloaded archive AND extracted content
     * plus safety headroom (`max(2.2 * archiveBytes, archiveBytes + 256 MiB)`).
     */
    fun hasSufficientFreeSpace(
        dir: File,
        archiveBytes: Long,
        freeSpaceProvider: (File) -> Long = ::usableSpaceFor,
    ): Boolean {
        if (archiveBytes < 0L) return false
        val usable = freeSpaceProvider(dir)
        val requiredWithBuffer = if (archiveBytes > Long.MAX_VALUE - MIN_EXTRA_FREE_BYTES) {
            return false
        } else {
            archiveBytes + MIN_EXTRA_FREE_BYTES
        }
        val requiredRatio = if (archiveBytes > Long.MAX_VALUE / 3L) {
            return false
        } else {
            kotlin.math.ceil(archiveBytes.toDouble() * 2.2).toLong()
        }
        return usable >= maxOf(requiredWithBuffer, requiredRatio)
    }

    /**
     * Post-download extraction check when the `.bbpack` archive is already on disk:
     * requires space for the extracted copy plus headroom (`max(1.2 * archiveBytes, archiveBytes + 128 MiB)`).
     */
    fun hasSufficientExtractionSpace(
        dir: File,
        archiveBytes: Long,
        freeSpaceProvider: (File) -> Long = ::usableSpaceFor,
    ): Boolean {
        if (archiveBytes < 0L) return false
        val usable = freeSpaceProvider(dir)
        val requiredWithBuffer = if (archiveBytes > Long.MAX_VALUE - MIN_EXTRACT_HEADROOM_BYTES) {
            return false
        } else {
            archiveBytes + MIN_EXTRACT_HEADROOM_BYTES
        }
        val requiredRatio = if (archiveBytes > Long.MAX_VALUE / 2L) {
            return false
        } else {
            kotlin.math.ceil(archiveBytes.toDouble() * 1.2).toLong()
        }
        return usable >= maxOf(requiredWithBuffer, requiredRatio)
    }

    /**
     * Checks EVERY path component between [root] (inclusive) and `File(root, relPath)` (inclusive)
     * to guarantee no symlink exists in any ancestor or leaf directory/file.
     */
    internal fun hasSymlinkInRelativeChain(root: File, relPath: String): Boolean {
        if (isSymlink(root)) return true
        var cur = root
        for (segment in relPath.split('/')) {
            if (segment.isEmpty()) continue
            cur = File(cur, segment)
            if (isSymlink(cur)) return true
        }
        return false
    }

    /**
     * Validates the ZIP Central Directory (supporting both standard ZIP and ZIP64 EOCD for
     * archives exceeding 2 GiB, matching Python `zipfile.ZipFile(..., allowZip64=True)`):
     * - Rejects multi-disk archives.
     * - Caps `cdSize <= MAX_ZIP_CD_BYTES` and `totalEntries <= MAX_ZIP_ENTRIES`.
     * - Strictly bounds parsing to `cdEnd = cdOffset + cdSize <= cdLimitAbs`.
     * - Rejects truncated/overlapping headers and requires `pos == cdEnd && seen == totalEntries`.
     * - Rejects any entry carrying Unix symlink (`0xA000`) or other non-regular file type bits.
     * Returns `null` when valid, or an error code (`SYMLINK_REJECTED`, `TOO_MANY_ENTRIES`,
     * `INVALID_ARCHIVE`).
     */
    internal fun validateCentralDirectory(
        zipFile: File,
        maxEntries: Int = MAX_ZIP_ENTRIES,
        maxCdBytes: Long = MAX_ZIP_CD_BYTES,
    ): String? = BbpackZipReader.validateCentralDirectory(
        zipFile = zipFile,
        maxEntries = maxEntries,
        maxCdBytes = maxCdBytes,
    )

    internal fun hasSymlinkOrSpecialUnixEntry(zipFile: File): Boolean =
        validateCentralDirectory(zipFile) != null

    private fun bytesToLowerHex(bytes: ByteArray): String {
        val alphabet = "0123456789abcdef"
        val out = CharArray(bytes.size * 2)
        for (i in bytes.indices) {
            val v = bytes[i].toInt() and 0xFF
            out[i * 2] = alphabet[v ushr 4]
            out[i * 2 + 1] = alphabet[v and 0x0F]
        }
        return String(out)
    }

    private fun sha256Bytes(bytes: ByteArray): String =
        bytesToLowerHex(MessageDigest.getInstance("SHA-256").digest(bytes))

    private fun sha256File(file: File): String? {
        if (isSymlink(file) || !file.isFile) return null
        return try {
            val md = MessageDigest.getInstance("SHA-256")
            file.inputStream().use { input ->
                val buf = ByteArray(COPY_BUFFER_BYTES)
                while (true) {
                    val n = input.read(buf)
                    if (n <= 0) break
                    md.update(buf, 0, n)
                }
            }
            bytesToLowerHex(md.digest())
        } catch (_: IOException) {
            null
        }
    }

    private fun isSymlink(file: File): Boolean = try {
        Files.isSymbolicLink(file.toPath())
    } catch (_: Exception) {
        true
    }

    private fun isSafeArchiveRelPath(raw: String): Boolean {
        if (raw.isEmpty() || raw.length > 256) return false
        if (raw.startsWith("/") || raw.endsWith("/")) return false
        if ('\\' in raw || '\u0000' in raw || '\n' in raw || '\r' in raw || "//" in raw) return false
        val segments = raw.split('/')
        return segments.all { seg ->
            seg.isNotEmpty() && seg != "." && seg != ".." && isSafeModelFilename(seg)
        }
    }

    private fun isAllowedContentPath(rel: String, modelFile: String, accelBackend: String): Boolean {
        if (rel == modelFile) return true
        if (accelBackend != "none" && rel.startsWith("accel/$accelBackend/")) return true
        // Accept legacy `prosody/*` entries purely as inert verified files so existing signed
        // `.bbpack` archives and already-installed packs continue to verify without loading them.
        if (rel.startsWith("voices/") || rel.startsWith("prosody/")) return true
        return false
    }

    private fun parseNonNegativeLong(raw: Any?): Long? = when (raw) {
        is Long -> raw.takeIf { it >= 0L }
        is Int -> raw.toLong().takeIf { it >= 0L }
        else -> null
    }

    internal fun parseManifestBytes(raw: ByteArray): BbpackManifest? {
        if (raw.isEmpty() || raw.size > MAX_MANIFEST_BYTES) return null
        val text = try {
            StandardCharsets.UTF_8.newDecoder()
                .onMalformedInput(CodingErrorAction.REPORT)
                .onUnmappableCharacter(CodingErrorAction.REPORT)
                .decode(ByteBuffer.wrap(raw))
                .toString()
        } catch (_: CharacterCodingException) {
            return null
        }
        val root = try {
            StrictJsonParser(text).parseRootObject()
        } catch (_: Exception) {
            return null
        }
        if (root.keys != REQUIRED_KEYS) return null
        if (root["packSchemaVersion"] != PACK_SCHEMA_VERSION.toLong()) return null

        val packId = root["packId"] as? String ?: return null
        if (!isSafePackId(packId)) return null
        val modelId = root["modelId"] as? String ?: return null
        if (!isSafeModelId(modelId)) return null
        val packVersion = root["packVersion"] as? String ?: return null
        if (packVersion.trim().isEmpty() || packVersion.length > 64) return null
        val targetArch = root["targetArch"] as? String ?: return null
        if (!SAFE_ARCH_REGEX.matches(targetArch)) return null
        val accelBackend = root["accelBackend"] as? String ?: return null
        if (accelBackend != "none" && !SAFE_BACKEND_REGEX.matches(accelBackend)) return null
        // An NPU accelerator pack MUST declare a concrete target arch, never "cpu".
        if (accelBackend != "none" && targetArch.equals("cpu", ignoreCase = true)) return null
        val qnnSdkVersion = root["qnnSdkVersion"] as? String ?: return null
        if (qnnSdkVersion.length > 64) return null
        val minAppVersionCode = parseNonNegativeLong(root["minAppVersionCode"]) ?: return null
        val modelFile = root["modelFile"] as? String ?: return null
        if (!isQttsFilename(modelFile)) return null
        val modelFp = root["modelFp"] as? String ?: return null
        if (!MODEL_FP_HEX_REGEX.matches(modelFp)) return null

        val filesRaw = root["files"] as? Map<*, *> ?: return null
        if (filesRaw.isEmpty()) return null
        val files = linkedMapOf<String, String>()
        for ((k, v) in filesRaw) {
            val rel = k as? String ?: return null
            val digest = v as? String ?: return null
            if (!isSafeArchiveRelPath(rel)) return null
            if (rel == MANIFEST_NAME || rel == SIGNATURE_NAME) return null
            if (!isAllowedContentPath(rel, modelFile, accelBackend)) return null
            if (!SHA256_HEX_REGEX.matches(digest)) return null
            files[rel] = digest
        }
        if (!files.containsKey(modelFile)) return null
        if ((accelBackend == "qnn" || accelBackend == "litert") &&
            !files.containsKey("accel/$accelBackend/accel_bundle_manifest.json")
        ) {
            return null
        }

        return BbpackManifest(
            packSchemaVersion = PACK_SCHEMA_VERSION,
            packId = packId,
            modelId = modelId,
            packVersion = packVersion,
            targetArch = targetArch,
            accelBackend = accelBackend,
            qnnSdkVersion = qnnSdkVersion,
            minAppVersionCode = minAppVersionCode,
            modelFile = modelFile,
            modelFp = modelFp,
            files = files,
        )
    }

    internal fun readQttsHeaderFp(file: File): String? {
        if (isSymlink(file) || !file.isFile) return null
        return try {
            file.inputStream().use { input ->
                val hdr = ByteArray(QTTS_HEADER_BYTES)
                var read = 0
                while (read < QTTS_HEADER_BYTES) {
                    val n = input.read(hdr, read, QTTS_HEADER_BYTES - read)
                    if (n <= 0) break
                    read += n
                }
                if (read < QTTS_HEADER_BYTES || !LocalModelImporter.hasQttsMagic(hdr, read)) {
                    null
                } else {
                    bytesToLowerHex(hdr.copyOfRange(16, 32))
                }
            }
        } catch (_: IOException) {
            null
        }
    }

    internal fun computeLocalQttsStamp(file: File): String? {
        if (!file.isFile) return null
        val fp = readQttsHeaderFp(file) ?: return null
        return "$fp:${file.length()}:${file.lastModified()}"
    }

    /**
     * Strict architecture compatibility check:
     * - Pure CPU packs (`accelBackend == "none"`) run on any device.
     * - Accelerator packs require a concrete non-`cpu` `targetArch`.
     * - `litert` packs accept concrete LiteRT targets (`litert`, `litert_npu`, `litert_gpu`)
     *   without requiring a Qualcomm `deviceHexagonArch`.
     * - `qnn` and other vendor packs require a known matching `deviceHexagonArch`.
     */
    internal fun isCompatibleArch(
        targetArch: String,
        accelBackend: String,
        deviceHexagonArch: String,
    ): Boolean {
        if (accelBackend == "none") return true
        if (targetArch.equals("cpu", ignoreCase = true)) return false
        if (accelBackend == "litert") {
            return targetArch.lowercase() in setOf("litert", "litert_npu", "litert_gpu")
        }
        if (deviceHexagonArch.isBlank()) return false
        return targetArch.equals(deviceHexagonArch.trim(), ignoreCase = true)
    }

    private fun verifySignature(
        manifestBytes: ByteArray,
        sigBytes: ByteArray,
        trustedPublicKeys: List<ByteArray>,
    ): Boolean {
        val sigText = try {
            StandardCharsets.US_ASCII.newDecoder()
                .onMalformedInput(CodingErrorAction.REPORT)
                .onUnmappableCharacter(CodingErrorAction.REPORT)
                .decode(ByteBuffer.wrap(sigBytes))
                .toString()
                .trim()
        } catch (_: CharacterCodingException) {
            return false
        }
        return Ed25519Verifier.verifyHexAny(manifestBytes, sigText, trustedPublicKeys)
    }

    internal fun safeDeleteRecursively(root: File, allowedBoundary: File): Boolean {
        val rootPath = root.toPath()
        if (!Files.exists(rootPath, LinkOption.NOFOLLOW_LINKS)) return true
        if (isSymlink(root)) return false
        val rootCanon = try {
            root.canonicalFile
        } catch (_: IOException) {
            return false
        }
        val boundaryCanon = try {
            allowedBoundary.canonicalFile
        } catch (_: IOException) {
            return false
        }
        if (rootCanon == boundaryCanon || !rootCanon.path.startsWith(boundaryCanon.path + File.separator)) {
            return false
        }
        if (root.isDirectory) {
            val children = root.listFiles()
                ?: return !Files.exists(rootPath, LinkOption.NOFOLLOW_LINKS)
            for (child in children) {
                if (isSymlink(child)) {
                    if (!child.delete() && Files.exists(child.toPath(), LinkOption.NOFOLLOW_LINKS)) {
                        return false
                    }
                } else if (child.isDirectory) {
                    if (!safeDeleteRecursively(child, rootCanon)) return false
                } else {
                    if (!child.delete() && Files.exists(child.toPath(), LinkOption.NOFOLLOW_LINKS)) {
                        return false
                    }
                }
            }
        }
        return !Files.exists(rootPath, LinkOption.NOFOLLOW_LINKS) ||
            root.delete() ||
            !Files.exists(rootPath, LinkOption.NOFOLLOW_LINKS)
    }

    private fun moveDirAtomic(src: File, dst: File): Boolean = try {
        Files.move(
            src.toPath(),
            dst.toPath(),
            StandardCopyOption.ATOMIC_MOVE,
        )
        true
    } catch (_: AtomicMoveNotSupportedException) {
        false
    } catch (_: IOException) {
        false
    }

    /**
     * Recovers from any crash/kill that happened between `finalDir -> .bbpack_backup_<packId>`
     * and `stageDir -> finalDir`, and opportunistically cleans up stray `.bbpack_trash_*` dirs.
     *
     * Lock discipline: all directory renames run under `packStoreLock.writeLock()`; recursive
     * deletion of `.bbpack_trash_*` runs strictly OUTSIDE the write lock.
     */
    fun recoverInterruptedSwaps(modelsDir: File, boundaryDir: File? = null) {
        val trashToDelete = mutableListOf<File>()
        try {
            val modelsCanon = packStoreLock.writeLock().withLock {
                if (LocalModelImporter.hasSymlinkInChain(modelsDir, boundaryDir) || !modelsDir.isDirectory) {
                    return@withLock null
                }
                val entries = modelsDir.listFiles() ?: return@withLock null
                for (entry in entries) {
                    if (isSymlink(entry) || !entry.isDirectory) continue
                    when {
                        entry.name.startsWith(BACKUP_PREFIX) -> {
                            val packId = entry.name.removePrefix(BACKUP_PREFIX)
                            if (!isSafePackId(packId)) continue
                            val target = File(modelsDir, packId)
                            if (isSymlink(target)) continue
                            if (!target.exists()) {
                                moveDirAtomic(entry, target)
                            } else if (target.isDirectory) {
                                val trashDir = File(modelsDir, "$TRASH_PREFIX${UUID.randomUUID()}")
                                if (moveDirAtomic(entry, trashDir)) {
                                    activeTrashDirs.add(trashDir.name)
                                    trashToDelete.add(trashDir)
                                }
                            }
                        }
                        entry.name.startsWith(TRASH_PREFIX) -> {
                            if (activeTrashDirs.add(entry.name)) {
                                trashToDelete.add(entry)
                            }
                        }
                        entry.name.startsWith(STAGE_PREFIX) && !activeStageDirs.contains(entry.name) -> {
                            val trashDir = File(modelsDir, "$TRASH_PREFIX${UUID.randomUUID()}")
                            if (moveDirAtomic(entry, trashDir)) {
                                activeTrashDirs.add(trashDir.name)
                                trashToDelete.add(trashDir)
                            }
                        }
                    }
                }
                try {
                    modelsDir.canonicalFile
                } catch (_: IOException) {
                    null
                }
            }
            if (modelsCanon != null) {
                for (trash in trashToDelete) {
                    safeDeleteRecursively(trash, modelsCanon)
                }
            }
        } finally {
            trashToDelete.forEach { activeTrashDirs.remove(it.name) }
        }
    }

    /**
     * Extracts and verifies a signed `.bbpack` archive into `modelsDir/<packId>/`.
     * All extraction and SHA-256 verification execute OUTSIDE [commitLock]; [commitLock] is held
     * ONLY for the microsecond final publish/swap step so main-thread cancellation never blocks.
     */
    fun installFromZip(
        zipFile: File,
        modelsDir: File,
        boundaryDir: File? = null,
        trustedPublicKeys: List<ByteArray> = defaultTrustedPublicKeys(),
        currentAppVersionCode: Long = 0L,
        deviceHexagonArch: String = "",
        deviceNativeFp16: String = "",
        devicePhysicalVtcmMb: Int = 0,
        requireSignatureForCpu: Boolean = false,
        alreadyDownloaded: Boolean = false,
        pruneSupersededPackIds: Boolean = false,
        isCancelled: () -> Boolean = { false },
        commitLock: Any? = null,
        freeSpaceProvider: (File) -> Long = ::usableSpaceFor,
        clockMs: () -> Long = { System.currentTimeMillis() },
        onProgress: ((stage: String, processedBytes: Long, totalBytes: Long) -> Unit)? = null,
        onCommitted: (() -> Unit)? = null,
    ): BbpackInstallResult {
        if (isCancelled()) return BbpackInstallResult(false, "CANCELLED")
        if (LocalModelImporter.hasSymlinkInChain(modelsDir, boundaryDir)) {
            return BbpackInstallResult(false, "SYMLINK_REJECTED")
        }
        if (isSymlink(zipFile) || !zipFile.isFile) {
            return BbpackInstallResult(false, "INVALID_ARCHIVE")
        }
        if (!modelsDir.exists() && !modelsDir.mkdirs()) {
            return BbpackInstallResult(false, "IO_ERROR")
        }
        if (!modelsDir.isDirectory || LocalModelImporter.hasSymlinkInChain(modelsDir, boundaryDir)) {
            return BbpackInstallResult(false, "SYMLINK_REJECTED")
        }
        recoverInterruptedSwaps(modelsDir, boundaryDir)

        val archiveBytes = zipFile.length()
        if (archiveBytes > MAX_ARCHIVE_BYTES) {
            return BbpackInstallResult(false, "FILE_TOO_LARGE")
        }
        val enoughSpace = if (alreadyDownloaded) {
            hasSufficientExtractionSpace(modelsDir, archiveBytes, freeSpaceProvider)
        } else {
            hasSufficientFreeSpace(modelsDir, archiveBytes, freeSpaceProvider)
        }
        if (!enoughSpace) {
            return BbpackInstallResult(false, "INSUFFICIENT_STORAGE")
        }
        val zf = try {
            BbpackZipReader.open(zipFile)
        } catch (e: BbpackZipException) {
            return BbpackInstallResult(false, e.code)
        } catch (_: Exception) {
            return BbpackInstallResult(false, "INVALID_ARCHIVE")
        }

        var stageDir: File? = null
        try {
            zf.use { zip ->
                val entriesByName = linkedMapOf<String, BbpackZipEntry>()
                for (entry in zip.entries) {
                    if (isCancelled()) return BbpackInstallResult(false, "CANCELLED")
                    if (entriesByName.size >= MAX_ZIP_ENTRIES) {
                        return BbpackInstallResult(false, "TOO_MANY_ENTRIES")
                    }
                    val name = entry.name
                    if (entry.isDirectory) {
                        return BbpackInstallResult(false, "INVALID_ARCHIVE_ENTRY")
                    }
                    if (!isSafeArchiveRelPath(name)) {
                        return BbpackInstallResult(false, "PATH_TRAVERSAL")
                    }
                    if (entriesByName.containsKey(name)) {
                        return BbpackInstallResult(false, "DUPLICATE_ENTRY")
                    }
                    entriesByName[name] = entry
                }

                onProgress?.invoke("verifying", 0L, 0L)
                val manifestEntry = entriesByName[MANIFEST_NAME]
                    ?: return BbpackInstallResult(false, "MISSING_MANIFEST")
                val manifestBytes = zip.openEntryStream(manifestEntry).use { input ->
                    readBoundedBytes(input, MAX_MANIFEST_BYTES)
                } ?: return BbpackInstallResult(false, "INVALID_MANIFEST")
                val manifest = parseManifestBytes(manifestBytes)
                    ?: return BbpackInstallResult(false, "INVALID_MANIFEST")

                if (manifest.minAppVersionCode > currentAppVersionCode) {
                    return BbpackInstallResult(false, "APP_UPDATE_REQUIRED", manifest.packId, manifest.modelFile)
                }
                if (!isCompatibleArch(manifest.targetArch, manifest.accelBackend, deviceHexagonArch)) {
                    return BbpackInstallResult(false, "ARCH_INCOMPATIBLE", manifest.packId, manifest.modelFile)
                }

                val sigEntry = entriesByName[SIGNATURE_NAME]
                val sigBytes = if (sigEntry != null) {
                    zip.openEntryStream(sigEntry).use { input ->
                        readBoundedBytes(input, MAX_SIGNATURE_BYTES)
                    } ?: return BbpackInstallResult(false, "UNTRUSTED_SIGNATURE", manifest.packId, manifest.modelFile)
                } else {
                    null
                }
                val mustVerifySig = manifest.hasAccel || requireSignatureForCpu
                val sigValid = sigBytes != null && verifySignature(manifestBytes, sigBytes, trustedPublicKeys)
                if ((mustVerifySig || sigBytes != null) && !sigValid) {
                    return BbpackInstallResult(false, "UNTRUSTED_SIGNATURE", manifest.packId, manifest.modelFile)
                }

                val actualContent = entriesByName.keys - setOf(MANIFEST_NAME, SIGNATURE_NAME)
                val declaredContent = manifest.files.keys
                if (actualContent != declaredContent) {
                    return BbpackInstallResult(false, "MANIFEST_FILE_MISMATCH", manifest.packId, manifest.modelFile)
                }

                if (manifest.accelBackend != "none") {
                    val bundleRel = "accel/${manifest.accelBackend}/$ACCEL_BUNDLE_MANIFEST_NAME"
                    val bundleEntry = entriesByName[bundleRel]
                    val expectedBundleSha = manifest.files[bundleRel]
                    if (bundleEntry != null && expectedBundleSha != null) {
                        val bundleBytes = zip.openEntryStream(bundleEntry).use { input ->
                            readBoundedBytes(input, MAX_BUNDLE_MANIFEST_BYTES)
                        } ?: return BbpackInstallResult(false, "INVALID_BUNDLE_MANIFEST", manifest.packId, manifest.modelFile)
                        if (sha256Bytes(bundleBytes) != expectedBundleSha) {
                            return BbpackInstallResult(false, "SHA256_MISMATCH", manifest.packId, manifest.modelFile)
                        }
                        val reqs = parseBundleCapabilityRequirements(manifest.accelBackend, bundleBytes)
                            ?: return BbpackInstallResult(false, "INVALID_BUNDLE_MANIFEST", manifest.packId, manifest.modelFile)
                        val capErr = checkDeviceCapabilityForBundle(
                            nativeFp16 = deviceNativeFp16,
                            physicalVtcmMb = devicePhysicalVtcmMb,
                            reqs = reqs,
                        )
                        if (capErr != null) {
                            return BbpackInstallResult(false, capErr, manifest.packId, manifest.modelFile)
                        }
                    }
                }

                // Refuse collision with an existing regular file (e.g. bare .qtts) before staging.
                val preCheckTarget = File(modelsDir, manifest.packId)
                if (isSymlink(preCheckTarget)) {
                    return BbpackInstallResult(false, "SYMLINK_REJECTED", manifest.packId, manifest.modelFile)
                }
                if (preCheckTarget.exists() && !preCheckTarget.isDirectory) {
                    return BbpackInstallResult(false, "CONFLICT_WITH_FILE", manifest.packId, manifest.modelFile)
                }

                val createdStage = File(modelsDir, "$STAGE_PREFIX${UUID.randomUUID()}")
                activeStageDirs.add(createdStage.name)
                if (!createdStage.mkdir()) {
                    activeStageDirs.remove(createdStage.name)
                    return BbpackInstallResult(false, "IO_ERROR", manifest.packId, manifest.modelFile)
                }
                stageDir = createdStage
                val stageCanon = createdStage.canonicalFile

                var sumExtractBytes = 0L
                var hasUnknownExtractSize = false
                for (rel in manifest.files.keys) {
                    val entrySize = entriesByName[rel]?.uncompressedSize ?: -1L
                    if (entrySize < 0L || entrySize > Long.MAX_VALUE - sumExtractBytes) {
                        hasUnknownExtractSize = true
                        break
                    }
                    sumExtractBytes += entrySize
                }
                val totalExtractBytes = if (!hasUnknownExtractSize && sumExtractBytes > 0L) {
                    sumExtractBytes
                } else {
                    archiveBytes
                }

                var totalExtracted = 0L
                var nextSpaceCheckAt = SPACE_CHECK_INTERVAL_BYTES
                var lastProgressEmitMs = clockMs()
                onProgress?.invoke("extracting", 0L, totalExtractBytes)
                val buf = ByteArray(COPY_BUFFER_BYTES)
                for ((rel, expectedSha) in manifest.files) {
                    if (isCancelled()) {
                        return BbpackInstallResult(false, "CANCELLED", manifest.packId, manifest.modelFile)
                    }
                    val entry = entriesByName[rel]
                        ?: return BbpackInstallResult(false, "MANIFEST_FILE_MISMATCH", manifest.packId, manifest.modelFile)
                    val outFile = File(createdStage, rel)
                    val parent = outFile.parentFile ?: return BbpackInstallResult(false, "PATH_TRAVERSAL")
                    if (!parent.exists() && !parent.mkdirs()) {
                        return BbpackInstallResult(false, "IO_ERROR", manifest.packId, manifest.modelFile)
                    }
                    if (hasSymlinkInRelativeChain(createdStage, rel) ||
                        !outFile.canonicalFile.path.startsWith(stageCanon.path + File.separator)
                    ) {
                        return BbpackInstallResult(false, "PATH_TRAVERSAL", manifest.packId, manifest.modelFile)
                    }
                    val md = MessageDigest.getInstance("SHA-256")
                    var entryBytes = 0L
                    val isModelFile = rel == manifest.modelFile
                    val header = if (isModelFile) ByteArray(QTTS_HEADER_BYTES) else null
                    var headerRead = 0

                    zip.openEntryStream(entry).use { input ->
                        FileOutputStream(outFile).use { out ->
                            while (true) {
                                if (isCancelled()) {
                                    return BbpackInstallResult(false, "CANCELLED", manifest.packId, manifest.modelFile)
                                }
                                val n = input.read(buf)
                                if (n <= 0) break
                                entryBytes += n
                                totalExtracted += n
                                if (entryBytes > MAX_ENTRY_BYTES || totalExtracted > MAX_TOTAL_BYTES) {
                                    return BbpackInstallResult(false, "SIZE_LIMIT_EXCEEDED", manifest.packId, manifest.modelFile)
                                }
                                if (totalExtracted >= nextSpaceCheckAt) {
                                    if (freeSpaceProvider(modelsDir) < MIN_EXTRACT_HEADROOM_BYTES) {
                                        return BbpackInstallResult(false, "INSUFFICIENT_STORAGE", manifest.packId, manifest.modelFile)
                                    }
                                    nextSpaceCheckAt = totalExtracted + SPACE_CHECK_INTERVAL_BYTES
                                }
                                if (header != null && headerRead < QTTS_HEADER_BYTES) {
                                    val copyLen = minOf(QTTS_HEADER_BYTES - headerRead, n)
                                    System.arraycopy(buf, 0, header, headerRead, copyLen)
                                    headerRead += copyLen
                                }
                                out.write(buf, 0, n)
                                md.update(buf, 0, n)

                                val now = clockMs()
                                if (now - lastProgressEmitMs >= PROGRESS_THROTTLE_MS) {
                                    onProgress?.invoke("extracting", totalExtracted, totalExtractBytes)
                                    lastProgressEmitMs = now
                                }
                            }
                            out.flush()
                            runCatching { out.fd.sync() }
                        }
                    }

                    val actualSha = bytesToLowerHex(md.digest())
                    if (actualSha != expectedSha) {
                        return BbpackInstallResult(false, "SHA256_MISMATCH", manifest.packId, manifest.modelFile)
                    }
                    if (header != null) {
                        if (headerRead < QTTS_HEADER_BYTES || !LocalModelImporter.hasQttsMagic(header, headerRead)) {
                            return BbpackInstallResult(false, "BAD_MAGIC", manifest.packId, manifest.modelFile)
                        }
                        val actualFp = bytesToLowerHex(header.copyOfRange(16, 32))
                        if (actualFp != manifest.modelFp) {
                            return BbpackInstallResult(false, "MODEL_FP_MISMATCH", manifest.packId, manifest.modelFile)
                        }
                    }
                }
                onProgress?.invoke("extracting", totalExtracted, maxOf(totalExtractBytes, totalExtracted))

                // Write manifest & optional signature verbatim into staging dir.
                File(createdStage, MANIFEST_NAME).writeBytes(manifestBytes)
                if (sigBytes != null) {
                    File(createdStage, SIGNATURE_NAME).writeBytes(sigBytes)
                }

                // Acquire packStoreLock.writeLock() FIRST and commitLock INSIDE it so
                // main-thread ModelDownloadManager.cancel() (which only acquires commitLock)
                // NEVER blocks behind an in-flight EngineBridge model load holding readLock!
                // Delete trash/backup directories strictly OUTSIDE both locks.
                val trashToDelete = mutableListOf<File>()
                val result = try {
                    val published = packStoreLock.writeLock().withLock {
                        if (commitLock != null) {
                            synchronized(commitLock) {
                                val res = publishStageAtomic(
                                    createdStage = createdStage,
                                    modelsDir = modelsDir,
                                    boundaryDir = boundaryDir,
                                    manifest = manifest,
                                    sigValid = sigValid,
                                    pruneSupersededPackIds = pruneSupersededPackIds,
                                    isCancelled = isCancelled,
                                    trashList = trashToDelete,
                                )
                                if (res.ok) {
                                    onCommitted?.invoke()
                                }
                                res
                            }
                        } else {
                            val res = publishStageAtomic(
                                createdStage = createdStage,
                                modelsDir = modelsDir,
                                boundaryDir = boundaryDir,
                                manifest = manifest,
                                sigValid = sigValid,
                                pruneSupersededPackIds = pruneSupersededPackIds,
                                isCancelled = isCancelled,
                                trashList = trashToDelete,
                            )
                            if (res.ok) {
                                onCommitted?.invoke()
                            }
                            res
                        }
                    }
                    if (published.ok) {
                        activeStageDirs.remove(createdStage.name)
                        stageDir = null
                    }
                    if (trashToDelete.isNotEmpty()) {
                        val modelsCanon = try {
                            modelsDir.canonicalFile
                        } catch (_: IOException) {
                            null
                        }
                        if (modelsCanon != null) {
                            for (trash in trashToDelete) {
                                safeDeleteRecursively(trash, modelsCanon)
                            }
                        }
                    }
                    published
                } finally {
                    trashToDelete.forEach { activeTrashDirs.remove(it.name) }
                }
                return result
            }
        } catch (e: BbpackZipException) {
            return BbpackInstallResult(false, e.code)
        } catch (_: IOException) {
            return BbpackInstallResult(false, "IO_ERROR")
        } catch (_: Exception) {
            return BbpackInstallResult(false, "INVALID_ARCHIVE")
        } finally {
            val leftOver = stageDir
            if (leftOver != null) {
                try {
                    if (leftOver.exists()) {
                        safeDeleteRecursively(leftOver, modelsDir)
                    }
                } finally {
                    activeStageDirs.remove(leftOver.name)
                }
            }
        }
    }

    private fun publishStageAtomic(
        createdStage: File,
        modelsDir: File,
        boundaryDir: File?,
        manifest: BbpackManifest,
        sigValid: Boolean,
        pruneSupersededPackIds: Boolean = false,
        isCancelled: () -> Boolean,
        trashList: MutableList<File>,
    ): BbpackInstallResult {
        if (isCancelled()) {
            return BbpackInstallResult(false, "CANCELLED", manifest.packId, manifest.modelFile)
        }
        if (LocalModelImporter.hasSymlinkInChain(modelsDir, boundaryDir)) {
            return BbpackInstallResult(false, "SYMLINK_REJECTED", manifest.packId, manifest.modelFile)
        }
        val finalDir = File(modelsDir, manifest.packId)
        if (isSymlink(finalDir)) {
            return BbpackInstallResult(false, "SYMLINK_REJECTED", manifest.packId, manifest.modelFile)
        }
        if (finalDir.exists() && !finalDir.isDirectory) {
            return BbpackInstallResult(false, "CONFLICT_WITH_FILE", manifest.packId, manifest.modelFile)
        }
        if (pruneSupersededPackIds && sigValid && finalDir.exists()) {
            val existingManifestFile = File(finalDir, MANIFEST_NAME)
            if (hasSymlinkInRelativeChain(finalDir, MANIFEST_NAME) || !existingManifestFile.isFile) {
                return BbpackInstallResult(false, "DOWNGRADE_REJECTED", manifest.packId, manifest.modelFile)
            }
            val existingBytes = try {
                existingManifestFile.inputStream().use { readBoundedBytes(it, MAX_MANIFEST_BYTES) }
            } catch (_: IOException) {
                null
            } ?: return BbpackInstallResult(false, "DOWNGRADE_REJECTED", manifest.packId, manifest.modelFile)
            val existingManifest = parseManifestBytes(existingBytes)
                ?: return BbpackInstallResult(false, "DOWNGRADE_REJECTED", manifest.packId, manifest.modelFile)
            val sameIdentity = existingManifest.packId == manifest.packId &&
                existingManifest.modelId.equals(manifest.modelId, ignoreCase = true) &&
                existingManifest.targetArch.equals(manifest.targetArch, ignoreCase = true) &&
                existingManifest.accelBackend.equals(manifest.accelBackend, ignoreCase = true)
            val existingVersion = parseStrictPackVersion(existingManifest.packVersion)
            val incomingVersion = parseStrictPackVersion(manifest.packVersion)
            val comparableNotDowngrade = existingVersion != null &&
                incomingVersion != null &&
                existingVersion.first == incomingVersion.first &&
                incomingVersion.second >= existingVersion.second
            if (!sameIdentity || !comparableNotDowngrade) {
                return BbpackInstallResult(false, "DOWNGRADE_REJECTED", manifest.packId, manifest.modelFile)
            }
        }

        val backupDir = if (finalDir.exists()) {
            val candidate = File(modelsDir, "$BACKUP_PREFIX${manifest.packId}")
            if (isSymlink(candidate)) {
                return BbpackInstallResult(false, "SYMLINK_REJECTED", manifest.packId, manifest.modelFile)
            }
            if (candidate.exists()) {
                val staleTrash = File(modelsDir, "$TRASH_PREFIX${UUID.randomUUID()}")
                if (moveDirAtomic(candidate, staleTrash)) {
                    activeTrashDirs.add(staleTrash.name)
                    trashList.add(staleTrash)
                } else {
                    return BbpackInstallResult(false, "ATOMIC_MOVE_FAILED", manifest.packId, manifest.modelFile)
                }
            }
            candidate
        } else {
            null
        }
        if (backupDir != null && !moveDirAtomic(finalDir, backupDir)) {
            return BbpackInstallResult(false, "ATOMIC_MOVE_FAILED", manifest.packId, manifest.modelFile)
        }
        if (!moveDirAtomic(createdStage, finalDir)) {
            if (backupDir != null) {
                val restored = moveDirAtomic(backupDir, finalDir)
                if (!restored) {
                    return BbpackInstallResult(false, "ROLLBACK_FAILED", manifest.packId, manifest.modelFile)
                }
            }
            return BbpackInstallResult(false, "ATOMIC_MOVE_FAILED", manifest.packId, manifest.modelFile)
        }
        if (backupDir != null) {
            val trashDir = File(modelsDir, "$TRASH_PREFIX${UUID.randomUUID()}")
            if (moveDirAtomic(backupDir, trashDir)) {
                activeTrashDirs.add(trashDir.name)
                trashList.add(trashDir)
            }
        }
        val replacedPackIds = mutableListOf<String>()
        if (pruneSupersededPackIds && sigValid) {
            val siblings = modelsDir.listFiles().orEmpty()
            for (sibling in siblings) {
                if (!sibling.isDirectory ||
                    isSymlink(sibling) ||
                    sibling.name.startsWith('.') ||
                    !isSafePackId(sibling.name) ||
                    sibling.name == manifest.packId
                ) {
                    continue
                }
                val siblingManifestFile = File(sibling, MANIFEST_NAME)
                if (hasSymlinkInRelativeChain(sibling, MANIFEST_NAME) || !siblingManifestFile.isFile) {
                    continue
                }
                val siblingBytes = try {
                    siblingManifestFile.inputStream().use { readBoundedBytes(it, MAX_MANIFEST_BYTES) }
                } catch (_: IOException) {
                    null
                } ?: continue
                val siblingManifest = parseManifestBytes(siblingBytes) ?: continue
                if (siblingManifest.packId != sibling.name) continue
                if (siblingManifest.modelId.equals(manifest.modelId, ignoreCase = true) &&
                    siblingManifest.targetArch.equals(manifest.targetArch, ignoreCase = true) &&
                    siblingManifest.accelBackend.equals(manifest.accelBackend, ignoreCase = true) &&
                    isStrictlyNewerPackVersion(siblingManifest.packVersion, manifest.packVersion)
                ) {
                    val siblingTrash = File(modelsDir, "$TRASH_PREFIX${UUID.randomUUID()}")
                    if (moveDirAtomic(sibling, siblingTrash)) {
                        activeTrashDirs.add(siblingTrash.name)
                        trashList.add(siblingTrash)
                        replacedPackIds.add(sibling.name)
                    }
                }
            }
        }
        return BbpackInstallResult(
            ok = true,
            code = "OK",
            packId = manifest.packId,
            modelFile = manifest.modelFile,
            hasAccel = manifest.hasAccel && sigValid,
            manifest = manifest,
            replacedPackIds = replacedPackIds,
        )
    }

    private fun computeDirSizeBytes(dir: File): Long {
        var total = 0L
        val entries = dir.listFiles() ?: return 0L
        for (entry in entries) {
            if (isSymlink(entry)) continue
            total += if (entry.isDirectory) computeDirSizeBytes(entry) else entry.length()
        }
        return total
    }

    /**
     * Load-time verification of an installed `.bbpack` directory.
     * Returns [InstalledBbpack.signedAccelFiles] containing the EXACT Ed25519-signed
     * `accel/<backend>/<name> -> sha256` entries so callers never re-enumerate or trust
     * unsigned on-disk files.
     */
    fun verifyInstalledPackDir(
        packDir: File,
        boundaryDir: File? = null,
        trustedPublicKeys: List<ByteArray> = defaultTrustedPublicKeys(),
        currentAppVersionCode: Long = 0L,
        deviceHexagonArch: String = "",
        deviceNativeFp16: String = "",
        devicePhysicalVtcmMb: Int = 0,
    ): InstalledBbpack? {
        packDir.parentFile?.let { parent ->
            recoverInterruptedSwaps(parent, boundaryDir)
        }
        return packStoreLock.readLock().withLock {
            verifyInstalledPackDirLocked(
                packDir = packDir,
                boundaryDir = boundaryDir,
                trustedPublicKeys = trustedPublicKeys,
                currentAppVersionCode = currentAppVersionCode,
                deviceHexagonArch = deviceHexagonArch,
                deviceNativeFp16 = deviceNativeFp16,
                devicePhysicalVtcmMb = devicePhysicalVtcmMb,
            )
        }
    }

    internal fun verifyInstalledPackDirLocked(
        packDir: File,
        boundaryDir: File?,
        trustedPublicKeys: List<ByteArray>,
        currentAppVersionCode: Long,
        deviceHexagonArch: String,
        deviceNativeFp16: String = "",
        devicePhysicalVtcmMb: Int = 0,
    ): InstalledBbpack? {
        if (LocalModelImporter.hasSymlinkInChain(packDir, boundaryDir)) return null
        if (!packDir.isDirectory || !isSafePackId(packDir.name)) return null

        val manifestFile = File(packDir, MANIFEST_NAME)
        if (hasSymlinkInRelativeChain(packDir, MANIFEST_NAME) || !manifestFile.isFile) return null
        val manifestBytes = try {
            manifestFile.inputStream().use { readBoundedBytes(it, MAX_MANIFEST_BYTES) }
        } catch (_: IOException) {
            null
        } ?: return null
        val manifest = parseManifestBytes(manifestBytes) ?: return null
        if (manifest.packId != packDir.name) return null

        val packCanon = try {
            packDir.canonicalFile
        } catch (_: IOException) {
            return null
        }

        val modelFile = File(packDir, manifest.modelFile)
        if (hasSymlinkInRelativeChain(packDir, manifest.modelFile) || !modelFile.isFile) return null
        val modelCanon = try {
            modelFile.canonicalFile
        } catch (_: IOException) {
            return null
        }
        if (modelCanon.parentFile != packCanon) return null
        val modelFp = readQttsHeaderFp(modelFile) ?: return null
        if (modelFp != manifest.modelFp) return null

        val sigFile = File(packDir, SIGNATURE_NAME)
        val sigPresent = try {
            Files.exists(sigFile.toPath(), LinkOption.NOFOLLOW_LINKS)
        } catch (_: Exception) {
            false
        }
        val sigVerified = if (!hasSymlinkInRelativeChain(packDir, SIGNATURE_NAME) && sigFile.isFile) {
            val sigBytes = try {
                sigFile.inputStream().use { readBoundedBytes(it, MAX_SIGNATURE_BYTES) }
            } catch (_: IOException) {
                null
            }
            sigBytes != null && verifySignature(manifestBytes, sigBytes, trustedPublicKeys)
        } else {
            false
        }

        var incompatibleReason = when {
            manifest.minAppVersionCode > currentAppVersionCode -> "APP_UPDATE_REQUIRED"
            !isCompatibleArch(manifest.targetArch, manifest.accelBackend, deviceHexagonArch) -> "ARCH_INCOMPATIBLE"
            else -> null
        }
        if (incompatibleReason == null && manifest.accelBackend != "none") {
            val bundleRel = "accel/${manifest.accelBackend}/$ACCEL_BUNDLE_MANIFEST_NAME"
            val bundleFile = File(packDir, bundleRel)
            val expectedBundleSha = manifest.files[bundleRel]
            if (expectedBundleSha != null && !hasSymlinkInRelativeChain(packDir, bundleRel) && bundleFile.isFile) {
                val bundleBytes = try {
                    bundleFile.inputStream().use { readBoundedBytes(it, MAX_BUNDLE_MANIFEST_BYTES) }
                } catch (_: IOException) {
                    null
                }
                incompatibleReason = when {
                    bundleBytes == null || sha256Bytes(bundleBytes) != expectedBundleSha -> "INVALID_BUNDLE_MANIFEST"
                    else -> {
                        val reqs = parseBundleCapabilityRequirements(manifest.accelBackend, bundleBytes)
                        if (reqs == null) {
                            "INVALID_BUNDLE_MANIFEST"
                        } else {
                            checkDeviceCapabilityForBundle(deviceNativeFp16, devicePhysicalVtcmMb, reqs)
                        }
                    }
                }
            }
        }

        // Extract exact direct-child signed accel files map for TOCTOU-free load-time staging.
        val signedAccelMap = linkedMapOf<String, String>()
        val accelPrefix = "accel/${manifest.accelBackend}/"
        var accelEntriesValid = manifest.accelBackend != "none" && sigVerified && incompatibleReason == null
        if (accelEntriesValid) {
            for ((rel, expectedSha) in manifest.files) {
                if (!rel.startsWith(accelPrefix)) continue
                val baseName = rel.removePrefix(accelPrefix)
                if (!isSafeManagedAssetName(baseName)) {
                    accelEntriesValid = false
                    break
                }
                signedAccelMap[baseName] = expectedSha
            }
            if (signedAccelMap.isEmpty()) {
                accelEntriesValid = false
            }
        }

        val allowsSourceAccel = if (accelEntriesValid) {
            val accelRelDir = accelPrefix.trimEnd('/')
            val accelDir = File(packDir, accelRelDir)
            val onDiskEntries = if (accelDir.isDirectory && !hasSymlinkInRelativeChain(packDir, accelRelDir)) {
                accelDir.listFiles()
            } else {
                null
            }
            val noExtraOrSymlinkEntries = onDiskEntries != null &&
                onDiskEntries.all { f -> !isSymlink(f) && f.isFile } &&
                onDiskEntries.map { it.name }.toSet() == signedAccelMap.keys
            noExtraOrSymlinkEntries && signedAccelMap.all { (baseName, expectedSha) ->
                val relFile = "$accelPrefix$baseName"
                val f = File(packDir, relFile)
                if (hasSymlinkInRelativeChain(packDir, relFile) || !f.isFile) return@all false
                val canon = try {
                    f.canonicalFile
                } catch (_: IOException) {
                    return@all false
                }
                if (!canon.path.startsWith(packCanon.path + File.separator)) return@all false
                sha256File(f) == expectedSha
            }
        } else {
            false
        }

        return InstalledBbpack(
            packDir = packDir,
            manifest = manifest,
            manifestSha256 = sha256Bytes(manifestBytes),
            signatureVerified = sigVerified,
            allowsSourceAccel = allowsSourceAccel,
            compatible = incompatibleReason == null,
            incompatibleReason = incompatibleReason,
            totalSizeBytes = computeDirSizeBytes(packDir),
            signedAccelFiles = if (allowsSourceAccel) signedAccelMap else emptyMap(),
            signaturePresent = sigPresent,
        )
    }

    fun listInstalledPacks(
        modelsDir: File,
        boundaryDir: File? = null,
        trustedPublicKeys: List<ByteArray> = defaultTrustedPublicKeys(),
        currentAppVersionCode: Long = 0L,
        deviceHexagonArch: String = "",
        deviceNativeFp16: String = "",
        devicePhysicalVtcmMb: Int = 0,
    ): List<InstalledBbpack> {
        recoverInterruptedSwaps(modelsDir, boundaryDir)
        return packStoreLock.readLock().withLock {
            if (LocalModelImporter.hasSymlinkInChain(modelsDir, boundaryDir) || !modelsDir.isDirectory) {
                return@withLock emptyList()
            }
            val entries = modelsDir.listFiles() ?: return@withLock emptyList()
            entries
                .filter { dir ->
                    dir.isDirectory &&
                        !isSymlink(dir) &&
                        !dir.name.startsWith('.') &&
                        isSafePackId(dir.name)
                }
                .sortedBy { it.name }
                .mapNotNull { dir ->
                    verifyInstalledPackDirLocked(
                        packDir = dir,
                        boundaryDir = boundaryDir,
                        trustedPublicKeys = trustedPublicKeys,
                        currentAppVersionCode = currentAppVersionCode,
                        deviceHexagonArch = deviceHexagonArch,
                        deviceNativeFp16 = deviceNativeFp16,
                        devicePhysicalVtcmMb = devicePhysicalVtcmMb,
                    )
                }
        }
    }

    /**
     * Strictly validates a signed `.bbpack` accelerator file map against the on-disk
     * `accel_bundle_manifest.json` without re-enumerating the directory:
     * - Every filename in [signedAccelFiles] must pass [isSafeManagedAssetName].
     * - `accel_bundle_manifest.json` MUST be present in [signedAccelFiles], its SHA-256 MUST
     *   match the signed manifest digest, AND its parsed `files` map (plus its own digest) MUST
     *   equal [signedAccelFiles] exactly (no different digest, missing file, or extra file).
     * Returns `null` on any mismatch so callers fail closed.
     */
    internal fun resolveSignedBbpackAccelPlan(
        accelBackend: String,
        signedAccelFiles: Map<String, String>,
        readManifestBytes: () -> ByteArray?,
        fallbackStamp: String,
    ): AccelStampPlan? {
        if (signedAccelFiles.isEmpty()) return null
        if (!signedAccelFiles.keys.all(::isSafeManagedAssetName)) return null
        val expectedManifestSha = signedAccelFiles[ACCEL_BUNDLE_MANIFEST_NAME] ?: return null
        val manifestBytes = readManifestBytes() ?: return null
        if (sha256Bytes(manifestBytes) != expectedManifestSha) return null

        val backendAssets = mapOf(accelBackend to signedAccelFiles.keys.sorted())
        val plan = resolveAccelContentStampAndDigests(
            backendAssets = backendAssets,
            readManifestBytes = { manifestBytes },
            fallbackStamp = fallbackStamp,
        )
        if (plan.hasInvalidManifest) return null
        val parsedFullDigests = plan.expectedDigestsByBackend[accelBackend] ?: return null
        if (parsedFullDigests != signedAccelFiles) return null
        return plan
    }

    fun deleteInstalledPack(
        modelsDir: File,
        packId: String,
        boundaryDir: File? = null,
    ): Boolean {
        if (!isSafePackId(packId)) return false
        val (trashDir, modelsCanon) = packStoreLock.writeLock().withLock {
            if (LocalModelImporter.hasSymlinkInChain(modelsDir, boundaryDir) || !modelsDir.isDirectory) {
                return@withLock null to null
            }
            val targetDir = File(modelsDir, packId)
            if (!targetDir.exists() || isSymlink(targetDir) || !targetDir.isDirectory) {
                return@withLock null to null
            }
            val mCanon = try {
                modelsDir.canonicalFile
            } catch (_: IOException) {
                return@withLock null to null
            }
            val targetCanon = try {
                targetDir.canonicalFile
            } catch (_: IOException) {
                return@withLock null to null
            }
            if (targetCanon.parentFile != mCanon) return@withLock null to null
            val candidateTrash = File(modelsDir, "$TRASH_PREFIX${UUID.randomUUID()}")
            if (!moveDirAtomic(targetDir, candidateTrash)) {
                return@withLock null to null
            }
            activeTrashDirs.add(candidateTrash.name)
            candidateTrash to mCanon
        }
        if (trashDir == null || modelsCanon == null) return false
        try {
            safeDeleteRecursively(trashDir, modelsCanon)
        } finally {
            activeTrashDirs.remove(trashDir.name)
        }
        return true
    }
}
