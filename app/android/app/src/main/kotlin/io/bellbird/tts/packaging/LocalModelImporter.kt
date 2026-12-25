package io.bellbird.tts.packaging

import android.content.ContentResolver
import android.net.Uri
import android.os.CancellationSignal
import android.os.OperationCanceledException
import android.provider.DocumentsContract
import android.provider.OpenableColumns
import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import java.io.InputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.file.AtomicMoveNotSupportedException
import java.nio.file.Files
import java.nio.file.StandardCopyOption
import java.util.concurrent.atomic.AtomicBoolean
import java.util.zip.CRC32

/**
 * Validates and atomically imports local `.qtts` models into app-private `filesDir/models/`
 * using zero-permission SAF `ACTION_OPEN_DOCUMENT_TREE`.
 */
internal object LocalModelImporter {
    private const val MAGIC_LEN = 8
    private const val QTTS_VERSION = 1
    private const val QTTS_SECTION_ALIGN = 64L
    private const val QTTS_MAX_META_BYTES = 1L * 1024 * 1024
    private const val QTTS_MAX_VOCAB_BYTES = 24L * 1024 * 1024
    private const val QTTS_MAX_PREFIX_INDEX_BYTES = 4L * 1024 * 1024
    private const val QTTS_MAX_TENSOR_INDEX_BYTES = 4L * 1024 * 1024
    private const val QTTS_MAX_TENSORS = 65_536L
    private const val QTTS_MIN_TENSOR_INDEX_ENTRY_BYTES = 60L
    private const val BUFFER_BYTES = 64 * 1024
    private const val IMPORT_TMP_SUFFIX = ".import.tmp"
    private const val EXTERNAL_STORAGE_DOCUMENTS_AUTHORITY =
        "com.android.externalstorage.documents"
    private const val DOWNLOADS_DOCUMENTS_AUTHORITY =
        "com.android.providers.downloads.documents"
    private val MEDIASTORE_TRASHED_OR_PENDING_PREFIX = Regex("^\\.(?:trashed|pending)-\\d+-")
    private val QTTS_MAGIC_BYTES = "QTTS0001".toByteArray(Charsets.US_ASCII)
    private val importInProgress = AtomicBoolean(false)

    fun hasQttsMagic(header: ByteArray, length: Int = header.size): Boolean {
        if (length < MAGIC_LEN || header.size < MAGIC_LEN) return false
        for (i in 0 until MAGIC_LEN) {
            if (header[i] != QTTS_MAGIC_BYTES[i]) return false
        }
        return true
    }

    /**
     * Validates a 128-byte `QTTS0001` header matching `tools/qtts-packer/qtts_packer/header.py`
     * and `crates/voice-runtime/src/package.rs` 1:1 (magic, version, IEEE CRC32 over bytes
     * `0..100`, 64-byte section alignment, monotonic non-overlapping bounds, caps, `tensor_count`,
     * and `<= fileSize`).
     */
    internal fun isValidQttsHeaderBytes(header: ByteArray, fileSize: Long): Boolean {
        val headerLen = BbpackInstaller.QTTS_HEADER_BYTES
        if (header.size < headerLen || fileSize < headerLen.toLong()) return false
        if (!hasQttsMagic(header, headerLen)) return false
        val buf = ByteBuffer.wrap(header, 0, headerLen).order(ByteOrder.LITTLE_ENDIAN)
        val version = buf.getInt(8).toLong() and 0xFFFFFFFFL
        if (version != QTTS_VERSION.toLong()) return false

        val expectedCrc = buf.getInt(100).toLong() and 0xFFFFFFFFL
        val crc = CRC32()
        crc.update(header, 0, 100)
        if (crc.value != expectedCrc) return false

        val metaOff = buf.getLong(32)
        val metaLen = buf.getLong(40)
        val vocabOff = buf.getLong(48)
        val vocabLen = buf.getLong(56)
        val pkvOff = buf.getLong(64)
        val pkvLen = buf.getLong(72)
        val tidxOff = buf.getLong(80)
        val tidxLen = buf.getLong(88)
        val tensorCount = buf.getInt(96).toLong() and 0xFFFFFFFFL

        val sections = arrayOf(
            Triple(metaOff, metaLen, QTTS_MAX_META_BYTES),
            Triple(vocabOff, vocabLen, QTTS_MAX_VOCAB_BYTES),
            Triple(pkvOff, pkvLen, QTTS_MAX_PREFIX_INDEX_BYTES),
            Triple(tidxOff, tidxLen, QTTS_MAX_TENSOR_INDEX_BYTES),
        )
        var end = headerLen.toLong()
        for ((off, len, maxLen) in sections) {
            if (off < 0L || len < 0L) return false
            if (len == 0L) {
                if (off != 0L) return false
                continue
            }
            if (len > maxLen) return false
            if (off < end || off % QTTS_SECTION_ALIGN != 0L) return false
            if (off > fileSize - len) return false
            end = off + len
        }
        if (metaLen <= 0L) return false
        if (tensorCount > QTTS_MAX_TENSORS ||
            tensorCount > tidxLen / QTTS_MIN_TENSOR_INDEX_ENTRY_BYTES
        ) {
            return false
        }
        if (end > Long.MAX_VALUE - (QTTS_SECTION_ALIGN - 1L)) return false
        val dataOffset = (end + (QTTS_SECTION_ALIGN - 1L)) and (QTTS_SECTION_ALIGN - 1L).inv()
        if (tidxLen > 0L && dataOffset > fileSize) return false
        return true
    }

    internal fun isValidQttsHeader(file: File, fileSize: Long): Boolean {
        if (!file.isFile || fileSize < BbpackInstaller.QTTS_HEADER_BYTES.toLong()) return false
        return try {
            file.inputStream().use { input ->
                val hdr = ByteArray(BbpackInstaller.QTTS_HEADER_BYTES)
                var read = 0
                while (read < hdr.size) {
                    val n = input.read(hdr, read, hdr.size - read)
                    if (n <= 0) break
                    read += n
                }
                read == hdr.size && isValidQttsHeaderBytes(hdr, fileSize)
            }
        } catch (_: IOException) {
            false
        }
    }

    /**
     * Checks that [dir] (and every ancestor strictly below [boundaryDir], if supplied) is not a
     * symbolic link. Returns `true` when any checked path component is a symlink.
     */
    fun hasSymlinkInChain(dir: File, boundaryDir: File? = null): Boolean {
        var current: File? = dir.absoluteFile
        val stopAt = boundaryDir?.absoluteFile
        while (current != null) {
            if (try { Files.isSymbolicLink(current.toPath()) } catch (_: Exception) { true }) {
                return true
            }
            if (stopAt != null && current == stopAt) {
                return false
            }
            current = current.parentFile
            if (stopAt == null) break
        }
        return false
    }

    fun isSafeTargetFile(modelsDir: File, fileName: String, boundaryDir: File? = null): Boolean {
        if (hasSymlinkInChain(modelsDir, boundaryDir)) return false
        val candidate = File(modelsDir, fileName)
        if (try { Files.isSymbolicLink(candidate.toPath()) } catch (_: Exception) { true }) {
            return false
        }
        return try {
            candidate.canonicalFile.parentFile == modelsDir.canonicalFile
        } catch (_: IOException) {
            false
        }
    }

    fun isValidInstalledModelFile(
        modelsDir: File,
        fileName: String,
        boundaryDir: File? = null,
    ): String? {
        if (!isSafeModelFilename(fileName) || !fileName.endsWith(".qtts", ignoreCase = true)) {
            return "INVALID_FILENAME"
        }
        if (hasSymlinkInChain(modelsDir, boundaryDir)) return "SYMLINK_REJECTED"
        if (!modelsDir.isDirectory) return "NOT_FOUND"
        val target = File(modelsDir, fileName)
        if (try { Files.isSymbolicLink(target.toPath()) } catch (_: Exception) { true }) {
            return "SYMLINK_REJECTED"
        }
        if (!isSafeTargetFile(modelsDir, fileName, boundaryDir)) return "SYMLINK_REJECTED"
        return if (target.isFile) null else "NOT_FOUND"
    }

    /**
     * Strictly atomic replacement within the same directory. Never falls back to a non-atomic
     * copy or move when `ATOMIC_MOVE` is unsupported.
     */
    fun atomicReplace(source: File, target: File): Boolean = try {
        Files.move(
            source.toPath(),
            target.toPath(),
            StandardCopyOption.ATOMIC_MOVE,
            StandardCopyOption.REPLACE_EXISTING,
        )
        true
    } catch (_: AtomicMoveNotSupportedException) {
        false
    } catch (_: IOException) {
        false
    }

    fun safeDeleteIfNotSymlink(file: File, modelsDir: File? = null, boundaryDir: File? = null) {
        try {
            if (modelsDir != null && hasSymlinkInChain(modelsDir, boundaryDir)) return
            if (!Files.isSymbolicLink(file.toPath()) && file.exists()) {
                file.delete()
            }
        } catch (_: Exception) {
            // Best-effort cleanup.
        }
    }

    fun importStream(
        input: InputStream,
        rawFileName: String,
        modelsDir: File,
        boundaryDir: File? = null,
        onTempFileCreated: ((File) -> Unit)? = null,
        totalBytesHint: Long = -1L,
        maxModelBytes: Long = ModelDownloadManager.MAX_DOWNLOAD_BYTES,
        isCancelled: () -> Boolean = { false },
        commitLock: Any? = null,
        onCommitted: (() -> Unit)? = null,
        freeSpaceProvider: (File) -> Long = BbpackInstaller::usableSpaceFor,
        clockMs: () -> Long = { System.currentTimeMillis() },
        onProgress: ((stage: String, processedBytes: Long, totalBytes: Long, progress: Double) -> Unit)? = null,
    ): Map<String, Any?> {
        if (isCancelled()) {
            return mapOf("ok" to false, "errorCode" to "CANCELLED")
        }
        if (!isSafeModelFilename(rawFileName) || !rawFileName.endsWith(".qtts", ignoreCase = true)) {
            return mapOf("ok" to false, "errorCode" to "INVALID_FILENAME")
        }
        if (!importInProgress.compareAndSet(false, true)) {
            return mapOf("ok" to false, "errorCode" to "BUSY")
        }

        var tmp: File? = null
        var committed = false
        return try {
            if (isCancelled()) {
                return mapOf("ok" to false, "errorCode" to "CANCELLED")
            }
            if (hasSymlinkInChain(modelsDir, boundaryDir)) {
                return mapOf("ok" to false, "errorCode" to "SYMLINK_REJECTED")
            }
            if (!modelsDir.exists() && !modelsDir.mkdirs()) {
                return mapOf("ok" to false, "errorCode" to "IO_ERROR")
            }
            if (!modelsDir.isDirectory || hasSymlinkInChain(modelsDir, boundaryDir)) {
                return mapOf("ok" to false, "errorCode" to "SYMLINK_REJECTED")
            }
            if (!isSafeTargetFile(modelsDir, rawFileName, boundaryDir)) {
                return mapOf("ok" to false, "errorCode" to "SYMLINK_REJECTED")
            }
            if (totalBytesHint > maxModelBytes) {
                return mapOf("ok" to false, "errorCode" to "FILE_TOO_LARGE")
            }
            if (freeSpaceProvider(modelsDir) < ModelDownloadManager.MIN_DOWNLOAD_HEADROOM_BYTES) {
                return mapOf("ok" to false, "errorCode" to "INSUFFICIENT_STORAGE")
            }

            val target = File(modelsDir, rawFileName)
            val header = ByteArray(MAGIC_LEN)
            var headerRead = 0
            while (headerRead < MAGIC_LEN) {
                if (isCancelled()) {
                    return mapOf("ok" to false, "errorCode" to "CANCELLED")
                }
                val n = input.read(header, headerRead, MAGIC_LEN - headerRead)
                if (n <= 0) break
                headerRead += n
            }
            if (!hasQttsMagic(header, headerRead)) {
                return mapOf("ok" to false, "errorCode" to "BAD_MAGIC")
            }

            val createdTmp = File.createTempFile("${rawFileName}.", IMPORT_TMP_SUFFIX, modelsDir)
            tmp = createdTmp
            onTempFileCreated?.invoke(createdTmp)
            if (Files.isSymbolicLink(createdTmp.toPath()) ||
                createdTmp.canonicalFile.parentFile != modelsDir.canonicalFile
            ) {
                return mapOf("ok" to false, "errorCode" to "SYMLINK_REJECTED")
            }

            var totalWritten = headerRead.toLong()
            var nextSpaceCheckAt = ModelDownloadManager.SPACE_CHECK_INTERVAL_BYTES
            var lastProgressEmitMs = 0L
            onProgress?.invoke("copying", totalWritten, totalBytesHint, 0.0)
            FileOutputStream(createdTmp).use { out ->
                out.write(header, 0, headerRead)
                val buf = ByteArray(BUFFER_BYTES)
                while (true) {
                    if (isCancelled()) {
                        return mapOf("ok" to false, "errorCode" to "CANCELLED")
                    }
                    val read = input.read(buf)
                    if (read <= 0) break
                    totalWritten += read
                    if (totalWritten > maxModelBytes) {
                        return mapOf("ok" to false, "errorCode" to "FILE_TOO_LARGE")
                    }
                    if (totalWritten >= nextSpaceCheckAt) {
                        if (freeSpaceProvider(modelsDir) < ModelDownloadManager.MIN_DOWNLOAD_HEADROOM_BYTES) {
                            return mapOf("ok" to false, "errorCode" to "INSUFFICIENT_STORAGE")
                        }
                        nextSpaceCheckAt = totalWritten + ModelDownloadManager.SPACE_CHECK_INTERVAL_BYTES
                    }
                    out.write(buf, 0, read)
                    val now = clockMs()
                    if (onProgress != null && now - lastProgressEmitMs >= BbpackInstaller.PROGRESS_THROTTLE_MS) {
                        val copyRatio = if (totalBytesHint > 0L) {
                            (totalWritten.toDouble() / totalBytesHint.toDouble()).coerceIn(0.0, 1.0)
                        } else {
                            0.0
                        }
                        onProgress("copying", totalWritten, totalBytesHint, copyRatio)
                        lastProgressEmitMs = now
                    }
                }
                out.flush()
                runCatching { out.fd.sync() }
            }
            onProgress?.invoke("copying", totalWritten, maxOf(totalBytesHint, totalWritten), 1.0)

            if (isCancelled()) {
                return mapOf("ok" to false, "errorCode" to "CANCELLED")
            }
            if (totalBytesHint > 0L && totalWritten != totalBytesHint) {
                return mapOf("ok" to false, "errorCode" to "IO_ERROR")
            }
            if (totalWritten < BbpackInstaller.QTTS_HEADER_BYTES.toLong() ||
                !isValidQttsHeader(createdTmp, totalWritten)
            ) {
                return mapOf("ok" to false, "errorCode" to "BAD_MAGIC")
            }

            fun commitMove(): Map<String, Any?> {
                if (isCancelled()) {
                    return mapOf("ok" to false, "errorCode" to "CANCELLED")
                }
                if (hasSymlinkInChain(modelsDir, boundaryDir) || Files.isSymbolicLink(target.toPath())) {
                    return mapOf("ok" to false, "errorCode" to "SYMLINK_REJECTED")
                }
                if (!atomicReplace(createdTmp, target)) {
                    return mapOf("ok" to false, "errorCode" to "ATOMIC_MOVE_FAILED")
                }
                committed = true
                onCommitted?.invoke()
                return mapOf(
                    "ok" to true,
                    "fileName" to rawFileName,
                    "sizeBytes" to target.length(),
                    "errorCode" to null,
                )
            }
            if (commitLock != null) {
                synchronized(commitLock) { commitMove() }
            } else {
                commitMove()
            }
        } catch (_: IOException) {
            if (isCancelled()) {
                mapOf("ok" to false, "errorCode" to "CANCELLED")
            } else {
                mapOf("ok" to false, "errorCode" to "IO_ERROR")
            }
        } catch (_: SecurityException) {
            mapOf("ok" to false, "errorCode" to "IO_ERROR")
        } finally {
            val activeTmp = tmp
            if (!committed && activeTmp != null) {
                safeDeleteIfNotSymlink(activeTmp, modelsDir, boundaryDir)
            }
            importInProgress.set(false)
        }
    }

    fun listInstalledModels(modelsDir: File, boundaryDir: File? = null): List<Map<String, Any>> {
        if (hasSymlinkInChain(modelsDir, boundaryDir) || !modelsDir.isDirectory) {
            return emptyList()
        }
        val entries = modelsDir.listFiles() ?: return emptyList()
        return entries
            .filter { file ->
                file.isFile &&
                    !Files.isSymbolicLink(file.toPath()) &&
                    file.name.endsWith(".qtts", ignoreCase = true) &&
                    isSafeModelFilename(file.name)
            }
            .sortedBy { it.name }
            .map { file ->
                mapOf(
                    "fileName" to file.name,
                    "sizeBytes" to file.length(),
                    "localFileStamp" to BbpackInstaller.computeLocalQttsStamp(file).orEmpty(),
                )
            }
    }

    fun importBbpackStream(
        input: InputStream,
        rawFileName: String,
        modelsDir: File,
        boundaryDir: File? = null,
        trustedPublicKeys: List<ByteArray> = BbpackInstaller.defaultTrustedPublicKeys(),
        currentAppVersionCode: Long = 0L,
        deviceHexagonArch: String = "",
        deviceNativeFp16: String = "",
        devicePhysicalVtcmMb: Int = 0,
        maxArchiveBytes: Long = BbpackInstaller.MAX_ARCHIVE_BYTES,
        totalBytesHint: Long = -1L,
        isCancelled: () -> Boolean = { false },
        commitLock: Any? = null,
        onCommitted: (() -> Unit)? = null,
        clockMs: () -> Long = { System.currentTimeMillis() },
        freeSpaceProvider: (File) -> Long = BbpackInstaller::usableSpaceFor,
        onProgress: ((stage: String, processedBytes: Long, totalBytes: Long, progress: Double) -> Unit)? = null,
    ): Map<String, Any?> {
        if (isCancelled()) {
            return mapOf("ok" to false, "errorCode" to "CANCELLED")
        }
        if (!isBbpackFilename(rawFileName)) {
            return mapOf("ok" to false, "errorCode" to "INVALID_FILENAME")
        }
        if (!importInProgress.compareAndSet(false, true)) {
            return mapOf("ok" to false, "errorCode" to "BUSY")
        }

        var tmp: File? = null
        return try {
            if (isCancelled()) {
                return mapOf("ok" to false, "errorCode" to "CANCELLED")
            }
            if (hasSymlinkInChain(modelsDir, boundaryDir)) {
                return mapOf("ok" to false, "errorCode" to "SYMLINK_REJECTED")
            }
            if (!modelsDir.exists() && !modelsDir.mkdirs()) {
                return mapOf("ok" to false, "errorCode" to "IO_ERROR")
            }
            if (!modelsDir.isDirectory || hasSymlinkInChain(modelsDir, boundaryDir)) {
                return mapOf("ok" to false, "errorCode" to "SYMLINK_REJECTED")
            }
            if (freeSpaceProvider(modelsDir) < BbpackInstaller.MIN_EXTRACT_HEADROOM_BYTES) {
                return mapOf("ok" to false, "errorCode" to "INSUFFICIENT_STORAGE")
            }
            val header = ByteArray(4)
            var headerRead = 0
            while (headerRead < 4) {
                if (isCancelled()) {
                    return mapOf("ok" to false, "errorCode" to "CANCELLED")
                }
                val n = input.read(header, headerRead, 4 - headerRead)
                if (n <= 0) break
                headerRead += n
            }
            if (!BbpackInstaller.hasZipMagic(header, headerRead)) {
                return mapOf("ok" to false, "errorCode" to "BAD_MAGIC")
            }

            val createdTmp = File.createTempFile("${rawFileName}.", IMPORT_TMP_SUFFIX, modelsDir)
            tmp = createdTmp
            if (Files.isSymbolicLink(createdTmp.toPath()) ||
                createdTmp.canonicalFile.parentFile != modelsDir.canonicalFile
            ) {
                return mapOf("ok" to false, "errorCode" to "SYMLINK_REJECTED")
            }
            var totalWritten = headerRead.toLong()
            var nextSpaceCheckAt = BbpackInstaller.SPACE_CHECK_INTERVAL_BYTES
            var lastProgressEmitMs = 0L
            onProgress?.invoke("copying", totalWritten, totalBytesHint, 0.0)
            FileOutputStream(createdTmp).use { out ->
                out.write(header, 0, headerRead)
                val buf = ByteArray(BUFFER_BYTES)
                while (true) {
                    if (isCancelled()) {
                        return mapOf("ok" to false, "errorCode" to "CANCELLED")
                    }
                    val read = input.read(buf)
                    if (read <= 0) break
                    totalWritten += read
                    if (totalWritten > maxArchiveBytes) {
                        return mapOf("ok" to false, "errorCode" to "FILE_TOO_LARGE")
                    }
                    if (totalWritten >= nextSpaceCheckAt) {
                        if (freeSpaceProvider(modelsDir) < BbpackInstaller.MIN_EXTRACT_HEADROOM_BYTES) {
                            return mapOf("ok" to false, "errorCode" to "INSUFFICIENT_STORAGE")
                        }
                        nextSpaceCheckAt = totalWritten + BbpackInstaller.SPACE_CHECK_INTERVAL_BYTES
                    }
                    out.write(buf, 0, read)
                    val now = clockMs()
                    if (onProgress != null && now - lastProgressEmitMs >= BbpackInstaller.PROGRESS_THROTTLE_MS) {
                        val copyRatio = if (totalBytesHint > 0L) {
                            (totalWritten.toDouble() / totalBytesHint.toDouble()).coerceIn(0.0, 1.0)
                        } else {
                            0.0
                        }
                        onProgress("copying", totalWritten, totalBytesHint, copyRatio)
                        lastProgressEmitMs = now
                    }
                }
                out.flush()
                runCatching { out.fd.sync() }
            }
            onProgress?.invoke("copying", totalWritten, maxOf(totalBytesHint, totalWritten), 1.0)

            if (isCancelled()) {
                return mapOf("ok" to false, "errorCode" to "CANCELLED")
            }

            val installRes = BbpackInstaller.installFromZip(
                zipFile = createdTmp,
                modelsDir = modelsDir,
                boundaryDir = boundaryDir,
                trustedPublicKeys = trustedPublicKeys,
                currentAppVersionCode = currentAppVersionCode,
                deviceHexagonArch = deviceHexagonArch,
                deviceNativeFp16 = deviceNativeFp16,
                devicePhysicalVtcmMb = devicePhysicalVtcmMb,
                alreadyDownloaded = true,
                isCancelled = isCancelled,
                commitLock = commitLock,
                onCommitted = onCommitted,
                clockMs = clockMs,
                freeSpaceProvider = freeSpaceProvider,
                onProgress = if (onProgress != null) {
                    { stage, processed, total ->
                        val ratio = if (total > 0L) {
                            (processed.toDouble() / total.toDouble()).coerceIn(0.0, 1.0)
                        } else {
                            0.0
                        }
                        onProgress(stage, processed, total, ratio)
                    }
                } else {
                    null
                },
            )
            if (!installRes.ok) {
                mapOf("ok" to false, "errorCode" to installRes.code)
            } else {
                mapOf(
                    "ok" to true,
                    "fileName" to (installRes.packId ?: rawFileName),
                    "packId" to installRes.packId,
                    "hasAccel" to installRes.hasAccel,
                    "format" to "bbpack",
                    "errorCode" to null,
                )
            }
        } catch (_: IOException) {
            if (isCancelled()) {
                mapOf("ok" to false, "errorCode" to "CANCELLED")
            } else {
                mapOf("ok" to false, "errorCode" to "IO_ERROR")
            }
        } catch (_: SecurityException) {
            mapOf("ok" to false, "errorCode" to "IO_ERROR")
        } finally {
            val activeTmp = tmp
            if (activeTmp != null) {
                safeDeleteIfNotSymlink(activeTmp, modelsDir, boundaryDir)
            }
            importInProgress.set(false)
        }
    }

    internal fun isSafeSessionId(raw: String?): Boolean {
        if (raw.isNullOrEmpty() || raw.length > 64) return false
        return raw.all { it.isLetterOrDigit() || it == '_' || it == '-' }
    }

    internal fun buildLocalImportProgressEvent(
        sessionId: String,
        stage: String,
        progress: Double,
        currentFileIndex: Int,
        totalFiles: Int,
        requestId: Int? = null,
        code: String? = null,
        initialized: Boolean? = null,
        requiresRestart: Boolean? = null,
        importedCount: Int? = null,
    ): Map<String, Any?> = LinkedHashMap<String, Any?>(11).apply {
        put("source", "local_import")
        put("sessionId", sessionId)
        put("state", stage)
        put("progress", progress.coerceIn(0.0, 1.0))
        put("currentFileIndex", currentFileIndex.coerceAtLeast(1))
        put("totalFiles", totalFiles.coerceAtLeast(1))
        if (requestId != null) put("requestId", requestId)
        if (!code.isNullOrEmpty()) put("code", code)
        if (initialized != null) put("initialized", initialized)
        if (requiresRestart != null) put("requiresRestart", requiresRestart)
        if (importedCount != null) put("importedCount", importedCount.coerceAtLeast(0))
    }

    internal fun isHiddenOrTrashedSafDocument(
        docId: String,
        displayName: String?,
        authority: String? = null,
    ): Boolean {
        if (displayName != null && displayName.trimStart().startsWith('.')) {
            return true
        }
        val relative = docId.substringAfter(':', docId).trimEnd('/')
        if (relative.isEmpty()) return false
        val isPathBasedProvider =
            authority == EXTERNAL_STORAGE_DOCUMENTS_AUTHORITY ||
                (authority == DOWNLOADS_DOCUMENTS_AUTHORITY && docId.startsWith("raw:"))
        if (isPathBasedProvider) {
            return relative.split('/').any { it.isNotEmpty() && it.startsWith('.') }
        }
        val leaf = relative.substringAfterLast('/', relative)
        return MEDIASTORE_TRASHED_OR_PENDING_PREFIX.containsMatchIn(leaf)
    }

    internal data class DocumentMeta(
        val displayName: String?,
        val sizeBytes: Long,
    )

    /**
     * Pure-JVM testable core for single-document SAF imports (`.bbpack` or `.qtts`).
     */
    internal fun importFromDocument(
        queryMeta: () -> DocumentMeta?,
        openStream: () -> InputStream?,
        modelsDir: File,
        boundaryDir: File? = null,
        trustedPublicKeys: List<ByteArray> = BbpackInstaller.defaultTrustedPublicKeys(),
        currentAppVersionCode: Long = 0L,
        deviceHexagonArch: String = "",
        deviceNativeFp16: String = "",
        devicePhysicalVtcmMb: Int = 0,
        maxModelBytes: Long = ModelDownloadManager.MAX_DOWNLOAD_BYTES,
        isCancelled: () -> Boolean = { false },
        commitLock: Any? = null,
        onCommitted: (() -> Unit)? = null,
        attachCloseable: ((AutoCloseable?) -> Unit)? = null,
        detachCloseable: ((AutoCloseable?) -> Unit)? = null,
        clockMs: () -> Long = { System.currentTimeMillis() },
        freeSpaceProvider: (File) -> Long = BbpackInstaller::usableSpaceFor,
        onProgress: ((stage: String, processedBytes: Long, totalBytes: Long, progress: Double, currentFileIndex: Int, totalFiles: Int) -> Unit)? = null,
    ): Map<String, Any?> {
        if (isCancelled()) {
            return mapOf(
                "ok" to false,
                "importedFiles" to emptyList<String>(),
                "errorCode" to "CANCELLED",
            )
        }
        val meta = try {
            queryMeta()
        } catch (_: Exception) {
            return mapOf(
                "ok" to false,
                "importedFiles" to emptyList<String>(),
                "errorCode" to if (isCancelled()) "CANCELLED" else "READ_ERROR",
            )
        } ?: return mapOf(
            "ok" to false,
            "importedFiles" to emptyList<String>(),
            "errorCode" to if (isCancelled()) "CANCELLED" else "READ_ERROR",
        )

        val fileName = meta.displayName
        val sizeBytes = meta.sizeBytes.takeIf { it > 0L } ?: -1L
        if (fileName.isNullOrBlank() || !isSafeModelFilename(fileName)) {
            return mapOf(
                "ok" to false,
                "importedFiles" to emptyList<String>(),
                "errorCode" to "INVALID_FILENAME",
            )
        }
        val isBbpack = fileName.endsWith(".bbpack", ignoreCase = true)
        val isQtts = fileName.endsWith(".qtts", ignoreCase = true)
        if (!isBbpack && !isQtts) {
            return mapOf(
                "ok" to false,
                "importedFiles" to emptyList<String>(),
                "errorCode" to "UNSUPPORTED_FORMAT",
            )
        }
        if (isCancelled()) {
            return mapOf(
                "ok" to false,
                "importedFiles" to emptyList<String>(),
                "errorCode" to "CANCELLED",
            )
        }

        val stream = try {
            openStream()
        } catch (_: Exception) {
            return mapOf(
                "ok" to false,
                "importedFiles" to emptyList<String>(),
                "errorCode" to if (isCancelled()) "CANCELLED" else "READ_ERROR",
            )
        } ?: return mapOf(
            "ok" to false,
            "importedFiles" to emptyList<String>(),
            "errorCode" to if (isCancelled()) "CANCELLED" else "READ_ERROR",
        )

        return try {
            attachCloseable?.invoke(stream)
            val res = try {
                stream.use { input ->
                    if (isBbpack) {
                        importBbpackStream(
                            input = input,
                            rawFileName = fileName,
                            modelsDir = modelsDir,
                            boundaryDir = boundaryDir,
                            trustedPublicKeys = trustedPublicKeys,
                            currentAppVersionCode = currentAppVersionCode,
                            deviceHexagonArch = deviceHexagonArch,
                            deviceNativeFp16 = deviceNativeFp16,
                            devicePhysicalVtcmMb = devicePhysicalVtcmMb,
                            totalBytesHint = sizeBytes,
                            isCancelled = isCancelled,
                            commitLock = commitLock,
                            onCommitted = onCommitted,
                            clockMs = clockMs,
                            freeSpaceProvider = freeSpaceProvider,
                            onProgress = if (onProgress != null) {
                                { stage, processed, total, progress ->
                                    onProgress(stage, processed, total, progress, 1, 1)
                                }
                            } else {
                                null
                            },
                        )
                    } else {
                        importStream(
                            input = input,
                            rawFileName = fileName,
                            modelsDir = modelsDir,
                            boundaryDir = boundaryDir,
                            totalBytesHint = sizeBytes,
                            maxModelBytes = maxModelBytes,
                            isCancelled = isCancelled,
                            commitLock = commitLock,
                            onCommitted = onCommitted,
                            freeSpaceProvider = freeSpaceProvider,
                            clockMs = clockMs,
                            onProgress = if (onProgress != null) {
                                { stage, processed, total, progress ->
                                    onProgress(stage, processed, total, progress, 1, 1)
                                }
                            } else {
                                null
                            },
                        )
                    }
                }
            } finally {
                detachCloseable?.invoke(stream)
            }
            if (res["ok"] == true) {
                mapOf(
                    "ok" to true,
                    "importedFiles" to listOf((res["fileName"] as? String) ?: fileName),
                    "errorCode" to null,
                )
            } else {
                mapOf(
                    "ok" to false,
                    "importedFiles" to emptyList<String>(),
                    "errorCode" to (res["errorCode"] as? String ?: "IO_ERROR"),
                )
            }
        } catch (_: Exception) {
            mapOf(
                "ok" to false,
                "importedFiles" to emptyList<String>(),
                "errorCode" to if (isCancelled()) "CANCELLED" else "READ_ERROR",
            )
        }
    }

    /**
     * Imports a single `.bbpack` or `.qtts` document picked via SAF `ACTION_OPEN_DOCUMENT`
     * (works directly in `Download/` on Android 11+ where `ACTION_OPEN_DOCUMENT_TREE` is blocked).
     */
    fun importFromDocumentUri(
        resolver: ContentResolver,
        docUri: Uri,
        modelsDir: File,
        boundaryDir: File? = null,
        trustedPublicKeys: List<ByteArray> = BbpackInstaller.defaultTrustedPublicKeys(),
        currentAppVersionCode: Long = 0L,
        deviceHexagonArch: String = "",
        deviceNativeFp16: String = "",
        devicePhysicalVtcmMb: Int = 0,
        maxModelBytes: Long = ModelDownloadManager.MAX_DOWNLOAD_BYTES,
        isCancelled: () -> Boolean = { false },
        commitLock: Any? = null,
        onCommitted: (() -> Unit)? = null,
        attachCloseable: ((AutoCloseable?) -> Unit)? = null,
        detachCloseable: ((AutoCloseable?) -> Unit)? = null,
        attachCancelHook: (((() -> Unit)?) -> Unit)? = null,
        detachCancelHook: (((() -> Unit)?) -> Unit)? = null,
        clockMs: () -> Long = { System.currentTimeMillis() },
        freeSpaceProvider: (File) -> Long = BbpackInstaller::usableSpaceFor,
        onProgress: ((stage: String, processedBytes: Long, totalBytes: Long, progress: Double, currentFileIndex: Int, totalFiles: Int) -> Unit)? = null,
    ): Map<String, Any?> {
        val cancellationSignal = CancellationSignal()
        val cancelHook: () -> Unit = { runCatching { cancellationSignal.cancel() } }
        attachCancelHook?.invoke(cancelHook)
        return try {
            importFromDocument(
                queryMeta = {
                    val projection = arrayOf(
                        OpenableColumns.DISPLAY_NAME,
                        OpenableColumns.SIZE,
                    )
                    val cursor = resolver.query(
                        docUri,
                        projection,
                        null,
                        null,
                        null,
                        cancellationSignal,
                    ) ?: return@importFromDocument null
                    cursor.use { c ->
                        if (!c.moveToFirst()) return@importFromDocument null
                        val nameIdx = c.getColumnIndex(OpenableColumns.DISPLAY_NAME)
                        val sizeIdx = c.getColumnIndex(OpenableColumns.SIZE)
                        val displayName = if (nameIdx >= 0 && !c.isNull(nameIdx)) c.getString(nameIdx) else null
                        val sizeBytes = if (sizeIdx >= 0 && !c.isNull(sizeIdx)) c.getLong(sizeIdx) else -1L
                        DocumentMeta(displayName = displayName, sizeBytes = sizeBytes)
                    }
                },
                openStream = {
                    resolver.openAssetFileDescriptor(docUri, "r", cancellationSignal)
                        ?.createInputStream()
                },
                modelsDir = modelsDir,
                boundaryDir = boundaryDir,
                trustedPublicKeys = trustedPublicKeys,
                currentAppVersionCode = currentAppVersionCode,
                deviceHexagonArch = deviceHexagonArch,
                deviceNativeFp16 = deviceNativeFp16,
                devicePhysicalVtcmMb = devicePhysicalVtcmMb,
                maxModelBytes = maxModelBytes,
                isCancelled = isCancelled,
                commitLock = commitLock,
                onCommitted = onCommitted,
                attachCloseable = attachCloseable,
                detachCloseable = detachCloseable,
                clockMs = clockMs,
                freeSpaceProvider = freeSpaceProvider,
                onProgress = onProgress,
            )
        } catch (_: OperationCanceledException) {
            mapOf(
                "ok" to false,
                "importedFiles" to emptyList<String>(),
                "errorCode" to "CANCELLED",
            )
        } finally {
            detachCancelHook?.invoke(cancelHook)
        }
    }

    fun importFromTreeUri(
        resolver: ContentResolver,
        treeUri: Uri,
        modelsDir: File,
        boundaryDir: File? = null,
        trustedPublicKeys: List<ByteArray> = BbpackInstaller.defaultTrustedPublicKeys(),
        currentAppVersionCode: Long = 0L,
        deviceHexagonArch: String = "",
        deviceNativeFp16: String = "",
        devicePhysicalVtcmMb: Int = 0,
        maxModelBytes: Long = ModelDownloadManager.MAX_DOWNLOAD_BYTES,
        isCancelled: () -> Boolean = { false },
        commitLock: Any? = null,
        onCommitted: (() -> Unit)? = null,
        attachCloseable: ((AutoCloseable?) -> Unit)? = null,
        detachCloseable: ((AutoCloseable?) -> Unit)? = null,
        attachCancelHook: (((() -> Unit)?) -> Unit)? = null,
        detachCancelHook: (((() -> Unit)?) -> Unit)? = null,
        clockMs: () -> Long = { System.currentTimeMillis() },
        freeSpaceProvider: (File) -> Long = BbpackInstaller::usableSpaceFor,
        onProgress: ((stage: String, progress: Double, currentFileIndex: Int, totalFiles: Int) -> Unit)? = null,
        onByteProgress: ((stage: String, processedBytes: Long, totalBytes: Long, progress: Double, currentFileIndex: Int, totalFiles: Int) -> Unit)? = null,
    ): Map<String, Any?> {
        if (isCancelled()) {
            return mapOf(
                "ok" to false,
                "importedFiles" to emptyList<String>(),
                "errorCode" to "CANCELLED",
            )
        }
        val importedFiles = mutableListOf<String>()
        var lastError: String? = null
        val cancellationSignal = CancellationSignal()
        val cancelHook: () -> Unit = { runCatching { cancellationSignal.cancel() } }
        attachCancelHook?.invoke(cancelHook)
        val childrenUri = try {
            DocumentsContract.buildChildDocumentsUriUsingTree(
                treeUri,
                DocumentsContract.getTreeDocumentId(treeUri),
            )
        } catch (_: Exception) {
            detachCancelHook?.invoke(cancelHook)
            return mapOf(
                "ok" to false,
                "importedFiles" to emptyList<String>(),
                "errorCode" to "INVALID_URI",
            )
        }

        val projection = arrayOf(
            DocumentsContract.Document.COLUMN_DOCUMENT_ID,
            DocumentsContract.Document.COLUMN_DISPLAY_NAME,
            DocumentsContract.Document.COLUMN_MIME_TYPE,
            DocumentsContract.Document.COLUMN_SIZE,
        )

        data class ImportEntry(
            val docId: String,
            val displayName: String,
            val isBbpack: Boolean,
            val sizeBytes: Long,
        )

        try {
            val entries = mutableListOf<ImportEntry>()
            val cursor = resolver.query(
                childrenUri,
                projection,
                null,
                null,
                null,
                cancellationSignal,
            ) ?: return mapOf(
                "ok" to false,
                "importedFiles" to emptyList<String>(),
                "errorCode" to "READ_ERROR",
            )
            cursor.use { c ->
                val idIdx = c.getColumnIndex(DocumentsContract.Document.COLUMN_DOCUMENT_ID)
                val nameIdx = c.getColumnIndex(DocumentsContract.Document.COLUMN_DISPLAY_NAME)
                val mimeIdx = c.getColumnIndex(DocumentsContract.Document.COLUMN_MIME_TYPE)
                val sizeIdx = c.getColumnIndex(DocumentsContract.Document.COLUMN_SIZE)
                val treeAuthority = treeUri.authority
                while (c.moveToNext()) {
                    if (isCancelled()) {
                        return mapOf(
                            "ok" to false,
                            "importedFiles" to importedFiles,
                            "errorCode" to "CANCELLED",
                        )
                    }
                    val mime = if (mimeIdx >= 0) c.getString(mimeIdx) else null
                    if (mime == DocumentsContract.Document.MIME_TYPE_DIR) continue
                    val displayName = if (nameIdx >= 0) c.getString(nameIdx) else null
                    val isQtts = displayName != null && displayName.endsWith(".qtts", ignoreCase = true)
                    val isBbpack = displayName != null && displayName.endsWith(".bbpack", ignoreCase = true)
                    if (!isQtts && !isBbpack) continue
                    val docId = if (idIdx >= 0) c.getString(idIdx) else null
                    if (docId.isNullOrEmpty()) continue
                    if (isHiddenOrTrashedSafDocument(docId, displayName, treeAuthority)) continue
                    val sizeBytes = if (sizeIdx >= 0 && !c.isNull(sizeIdx)) c.getLong(sizeIdx) else -1L
                    entries.add(ImportEntry(docId, displayName, isBbpack, sizeBytes))
                }
            }
            val totalFiles = entries.size
            for ((idx, entry) in entries.withIndex()) {
                if (isCancelled()) {
                    return mapOf(
                        "ok" to false,
                        "importedFiles" to importedFiles,
                        "errorCode" to "CANCELLED",
                    )
                }
                val fileIndex = idx + 1
                val docUri = DocumentsContract.buildDocumentUriUsingTree(treeUri, entry.docId)
                val stream = resolver.openAssetFileDescriptor(docUri, "r", cancellationSignal)
                    ?.createInputStream()
                if (stream == null) {
                    if (isCancelled()) {
                        return mapOf(
                            "ok" to false,
                            "importedFiles" to importedFiles,
                            "errorCode" to "CANCELLED",
                        )
                    }
                    lastError = "READ_ERROR"
                    continue
                }
                val emitProgress: ((String, Long, Long, Double) -> Unit)? =
                    if (onProgress != null || onByteProgress != null) {
                        { stage, processed, total, progress ->
                            onProgress?.invoke(stage, progress, fileIndex, totalFiles)
                            onByteProgress?.invoke(stage, processed, total, progress, fileIndex, totalFiles)
                        }
                    } else {
                        null
                    }
                attachCloseable?.invoke(stream)
                val res = try {
                    stream.use { input ->
                        if (entry.isBbpack) {
                            importBbpackStream(
                                input = input,
                                rawFileName = entry.displayName,
                                modelsDir = modelsDir,
                                boundaryDir = boundaryDir,
                                trustedPublicKeys = trustedPublicKeys,
                                currentAppVersionCode = currentAppVersionCode,
                                deviceHexagonArch = deviceHexagonArch,
                                deviceNativeFp16 = deviceNativeFp16,
                                devicePhysicalVtcmMb = devicePhysicalVtcmMb,
                                totalBytesHint = entry.sizeBytes,
                                isCancelled = isCancelled,
                                commitLock = commitLock,
                                onCommitted = onCommitted,
                                clockMs = clockMs,
                                freeSpaceProvider = freeSpaceProvider,
                                onProgress = emitProgress,
                            )
                        } else {
                            importStream(
                                input = input,
                                rawFileName = entry.displayName,
                                modelsDir = modelsDir,
                                boundaryDir = boundaryDir,
                                totalBytesHint = entry.sizeBytes,
                                maxModelBytes = maxModelBytes,
                                isCancelled = isCancelled,
                                commitLock = commitLock,
                                onCommitted = onCommitted,
                                freeSpaceProvider = freeSpaceProvider,
                                clockMs = clockMs,
                                onProgress = emitProgress,
                            )
                        }
                    }
                } finally {
                    detachCloseable?.invoke(stream)
                }
                if (res["ok"] == true) {
                    importedFiles.add((res["fileName"] as? String) ?: entry.displayName)
                } else {
                    val code = res["errorCode"] as? String ?: "IO_ERROR"
                    lastError = code
                    if (code == "CANCELLED" || isCancelled()) {
                        return mapOf(
                            "ok" to false,
                            "importedFiles" to importedFiles,
                            "errorCode" to "CANCELLED",
                        )
                    }
                }
            }
        } catch (_: OperationCanceledException) {
            return mapOf(
                "ok" to false,
                "importedFiles" to importedFiles,
                "errorCode" to "CANCELLED",
            )
        } catch (_: Exception) {
            return mapOf(
                "ok" to false,
                "importedFiles" to importedFiles,
                "errorCode" to if (isCancelled()) "CANCELLED" else "READ_ERROR",
            )
        } finally {
            detachCancelHook?.invoke(cancelHook)
        }

        return if (importedFiles.isNotEmpty()) {
            mapOf(
                "ok" to true,
                "importedFiles" to importedFiles,
                "errorCode" to null,
            )
        } else {
            mapOf(
                "ok" to false,
                "importedFiles" to emptyList<String>(),
                "errorCode" to (lastError ?: "NO_QTTS_FOUND"),
            )
        }
    }
}
