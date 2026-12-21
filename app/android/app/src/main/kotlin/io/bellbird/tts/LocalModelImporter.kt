package io.bellbird.tts

import android.content.ContentResolver
import android.net.Uri
import android.provider.DocumentsContract
import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import java.io.InputStream
import java.nio.file.AtomicMoveNotSupportedException
import java.nio.file.Files
import java.nio.file.StandardCopyOption
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Validates and atomically imports local `.qtts` models into app-private `filesDir/models/`
 * using zero-permission SAF `ACTION_OPEN_DOCUMENT_TREE`.
 */
internal object LocalModelImporter {
    private const val MAGIC_LEN = 8
    private const val BUFFER_BYTES = 64 * 1024
    private const val IMPORT_TMP_SUFFIX = ".import.tmp"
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
    ): Map<String, Any?> {
        if (!isSafeModelFilename(rawFileName) || !rawFileName.endsWith(".qtts", ignoreCase = true)) {
            return mapOf("ok" to false, "errorCode" to "INVALID_FILENAME")
        }
        if (!importInProgress.compareAndSet(false, true)) {
            return mapOf("ok" to false, "errorCode" to "BUSY")
        }

        var tmp: File? = null
        var committed = false
        return try {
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

            val target = File(modelsDir, rawFileName)
            val header = ByteArray(MAGIC_LEN)
            var headerRead = 0
            while (headerRead < MAGIC_LEN) {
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

            FileOutputStream(createdTmp).use { out ->
                out.write(header, 0, headerRead)
                val buf = ByteArray(BUFFER_BYTES)
                while (true) {
                    val read = input.read(buf)
                    if (read <= 0) break
                    out.write(buf, 0, read)
                }
                out.flush()
                runCatching { out.fd.sync() }
            }

            if (hasSymlinkInChain(modelsDir, boundaryDir) || Files.isSymbolicLink(target.toPath())) {
                return mapOf("ok" to false, "errorCode" to "SYMLINK_REJECTED")
            }
            if (!atomicReplace(createdTmp, target)) {
                return mapOf("ok" to false, "errorCode" to "ATOMIC_MOVE_FAILED")
            }
            committed = true
            mapOf(
                "ok" to true,
                "fileName" to rawFileName,
                "sizeBytes" to target.length(),
                "errorCode" to null,
            )
        } catch (_: IOException) {
            mapOf("ok" to false, "errorCode" to "IO_ERROR")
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
        maxArchiveBytes: Long = BbpackInstaller.MAX_ARCHIVE_BYTES,
        totalBytesHint: Long = -1L,
        clockMs: () -> Long = { System.currentTimeMillis() },
        freeSpaceProvider: (File) -> Long = BbpackInstaller::usableSpaceFor,
        onProgress: ((stage: String, processedBytes: Long, totalBytes: Long, progress: Double) -> Unit)? = null,
    ): Map<String, Any?> {
        if (!isBbpackFilename(rawFileName)) {
            return mapOf("ok" to false, "errorCode" to "INVALID_FILENAME")
        }
        if (!importInProgress.compareAndSet(false, true)) {
            return mapOf("ok" to false, "errorCode" to "BUSY")
        }

        var tmp: File? = null
        return try {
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
            onProgress?.invoke("verifying", totalWritten, totalBytesHint, 0.0)
            FileOutputStream(createdTmp).use { out ->
                out.write(header, 0, headerRead)
                val buf = ByteArray(BUFFER_BYTES)
                while (true) {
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
                            (totalWritten.toDouble() / totalBytesHint.toDouble()).coerceIn(0.0, 1.0) * 0.5
                        } else {
                            0.0
                        }
                        onProgress("verifying", totalWritten, totalBytesHint, copyRatio)
                        lastProgressEmitMs = now
                    }
                }
                out.flush()
                runCatching { out.fd.sync() }
            }
            onProgress?.invoke("verifying", totalWritten, maxOf(totalBytesHint, totalWritten), 0.5)

            val installRes = BbpackInstaller.installFromZip(
                zipFile = createdTmp,
                modelsDir = modelsDir,
                boundaryDir = boundaryDir,
                trustedPublicKeys = trustedPublicKeys,
                currentAppVersionCode = currentAppVersionCode,
                deviceHexagonArch = deviceHexagonArch,
                alreadyDownloaded = true,
                clockMs = clockMs,
                freeSpaceProvider = freeSpaceProvider,
                onProgress = if (onProgress != null) {
                    { stage, processed, total ->
                        val mappedStage = if (stage == "extracting") "installing" else "verifying"
                        val rawRatio = if (total > 0L) {
                            (processed.toDouble() / total.toDouble()).coerceIn(0.0, 1.0)
                        } else {
                            0.0
                        }
                        val overall = if (mappedStage == "installing") {
                            0.5 + rawRatio * 0.5
                        } else {
                            0.5
                        }
                        onProgress(mappedStage, processed, total, overall.coerceIn(0.0, 1.0))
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
            mapOf("ok" to false, "errorCode" to "IO_ERROR")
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
    ): Map<String, Any?> = linkedMapOf(
        "source" to "local_import",
        "sessionId" to sessionId,
        "state" to stage,
        "progress" to progress.coerceIn(0.0, 1.0),
        "currentFileIndex" to currentFileIndex.coerceAtLeast(1),
        "totalFiles" to totalFiles.coerceAtLeast(1),
    )

    fun importFromTreeUri(
        resolver: ContentResolver,
        treeUri: Uri,
        modelsDir: File,
        boundaryDir: File? = null,
        trustedPublicKeys: List<ByteArray> = BbpackInstaller.defaultTrustedPublicKeys(),
        currentAppVersionCode: Long = 0L,
        deviceHexagonArch: String = "",
        onProgress: ((stage: String, progress: Double, currentFileIndex: Int, totalFiles: Int) -> Unit)? = null,
    ): Map<String, Any?> {
        val importedFiles = mutableListOf<String>()
        var lastError: String? = null
        val childrenUri = try {
            DocumentsContract.buildChildDocumentsUriUsingTree(
                treeUri,
                DocumentsContract.getTreeDocumentId(treeUri),
            )
        } catch (_: Exception) {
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
            val cursor = resolver.query(childrenUri, projection, null, null, null)
                ?: return mapOf(
                    "ok" to false,
                    "importedFiles" to emptyList<String>(),
                    "errorCode" to "READ_ERROR",
                )
            cursor.use { c ->
                val idIdx = c.getColumnIndex(DocumentsContract.Document.COLUMN_DOCUMENT_ID)
                val nameIdx = c.getColumnIndex(DocumentsContract.Document.COLUMN_DISPLAY_NAME)
                val mimeIdx = c.getColumnIndex(DocumentsContract.Document.COLUMN_MIME_TYPE)
                val sizeIdx = c.getColumnIndex(DocumentsContract.Document.COLUMN_SIZE)
                while (c.moveToNext()) {
                    val mime = if (mimeIdx >= 0) c.getString(mimeIdx) else null
                    if (mime == DocumentsContract.Document.MIME_TYPE_DIR) continue
                    val displayName = if (nameIdx >= 0) c.getString(nameIdx) else null
                    val isQtts = displayName != null && displayName.endsWith(".qtts", ignoreCase = true)
                    val isBbpack = displayName != null && displayName.endsWith(".bbpack", ignoreCase = true)
                    if (!isQtts && !isBbpack) continue
                    val docId = if (idIdx >= 0) c.getString(idIdx) else null
                    if (docId.isNullOrEmpty()) continue
                    val sizeBytes = if (sizeIdx >= 0 && !c.isNull(sizeIdx)) c.getLong(sizeIdx) else -1L
                    entries.add(ImportEntry(docId, displayName, isBbpack, sizeBytes))
                }
            }
            val totalFiles = entries.size
            for ((idx, entry) in entries.withIndex()) {
                val fileIndex = idx + 1
                val docUri = DocumentsContract.buildDocumentUriUsingTree(treeUri, entry.docId)
                val stream = resolver.openInputStream(docUri)
                if (stream == null) {
                    lastError = "READ_ERROR"
                    continue
                }
                val res = stream.use { input ->
                    if (entry.isBbpack) {
                        importBbpackStream(
                            input = input,
                            rawFileName = entry.displayName,
                            modelsDir = modelsDir,
                            boundaryDir = boundaryDir,
                            trustedPublicKeys = trustedPublicKeys,
                            currentAppVersionCode = currentAppVersionCode,
                            deviceHexagonArch = deviceHexagonArch,
                            totalBytesHint = entry.sizeBytes,
                            onProgress = if (onProgress != null) {
                                { stage, _, _, progress ->
                                    onProgress(stage, progress, fileIndex, totalFiles)
                                }
                            } else {
                                null
                            },
                        )
                    } else {
                        onProgress?.invoke("installing", 0.0, fileIndex, totalFiles)
                        val r = importStream(input, entry.displayName, modelsDir, boundaryDir = boundaryDir)
                        onProgress?.invoke("installing", 1.0, fileIndex, totalFiles)
                        r
                    }
                }
                if (res["ok"] == true) {
                    importedFiles.add((res["fileName"] as? String) ?: entry.displayName)
                } else {
                    lastError = res["errorCode"] as? String ?: "IO_ERROR"
                }
            }
        } catch (_: Exception) {
            return mapOf(
                "ok" to false,
                "importedFiles" to importedFiles,
                "errorCode" to "READ_ERROR",
            )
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
