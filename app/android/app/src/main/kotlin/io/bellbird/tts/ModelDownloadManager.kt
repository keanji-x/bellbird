package io.bellbird.tts

import java.io.ByteArrayOutputStream
import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import java.net.HttpURLConnection
import java.net.URI
import java.net.URL
import java.nio.ByteBuffer
import java.nio.charset.CharacterCodingException
import java.nio.charset.CodingErrorAction
import java.nio.charset.StandardCharsets
import java.nio.file.Files
import java.security.MessageDigest
import java.util.Locale
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicReference

/**
 * Bounded remote catalog fetcher and single-flight `.qtts` downloader with caller-thread
 * cancel tokens, commit-locked atomic replacement, symlink-safe temp handling, manual redirect
 * validation, `QTTS0001` header verification, and streaming SHA-256 verification.
 */
internal class ModelDownloadManager(
    private val connectionOpener: (URL) -> HttpURLConnection = {
        it.openConnection() as HttpURLConnection
    },
    private val clockMs: () -> Long = { System.currentTimeMillis() },
) {
    internal class CancelToken {
        private val cancelled = AtomicBoolean(false)
        private val committed = AtomicBoolean(false)

        @Volatile
        private var connection: HttpURLConnection? = null

        fun isCancelled(): Boolean = cancelled.get()

        fun isCommitted(): Boolean = committed.get()

        fun markCommitted() {
            committed.set(true)
        }

        fun cancel(): Boolean {
            if (committed.get()) return false
            cancelled.set(true)
            connection?.let { conn -> runCatching { conn.disconnect() } }
            return true
        }

        fun attachConnection(conn: HttpURLConnection?) {
            connection = conn
            if (conn != null && cancelled.get()) {
                runCatching { conn.disconnect() }
            }
        }

        fun detachAndDisconnect() {
            val prev = connection
            connection = null
            prev?.let { conn -> runCatching { conn.disconnect() } }
        }
    }

    companion object {
        const val MAX_CATALOG_BYTES = 262_144 // 256 KiB UTF-8
        const val MAX_DOWNLOAD_BYTES = 4L * 1024 * 1024 * 1024 // 4 GiB hard streamed cap
        const val MIN_DOWNLOAD_HEADROOM_BYTES = 256L * 1024 * 1024 // 256 MiB
        const val SPACE_CHECK_INTERVAL_BYTES = 16L * 1024 * 1024 // 16 MiB
        const val MAX_REDIRECT_HOPS = 5
        const val CONNECT_TIMEOUT_MS = 8_000
        const val READ_TIMEOUT_MS = 12_000
        const val PROGRESS_THROTTLE_MS = 150L
        private const val BUFFER_BYTES = 64 * 1024
        private const val PART_SUFFIX = ".part"
        private const val MAGIC_LEN = 8

        val shared = ModelDownloadManager()

        internal fun isRedirectStatus(code: Int): Boolean =
            code == 301 || code == 302 || code == 303 || code == 307 || code == 308

        internal fun resolveValidatedRedirect(
            currentUrl: String,
            locationHeader: String?,
            validator: (String?) -> Boolean,
        ): String? {
            val trimmed = locationHeader?.trim().orEmpty()
            if (trimmed.isEmpty()) return null
            val resolved = try {
                URI(currentUrl).resolve(trimmed).toString()
            } catch (_: Exception) {
                return null
            }
            if (!resolved.startsWith("https://", ignoreCase = true)) return null
            return if (validator(resolved)) resolved else null
        }

        private fun bytesToLowerHex(bytes: ByteArray): String {
            val hex = CharArray(bytes.size * 2)
            val alphabet = "0123456789abcdef"
            for (i in bytes.indices) {
                val v = bytes[i].toInt() and 0xFF
                hex[i * 2] = alphabet[v ushr 4]
                hex[i * 2 + 1] = alphabet[v and 0x0F]
            }
            return String(hex)
        }
    }

    private val activeToken = AtomicReference<CancelToken?>(null)
    private val commitLock = Any()

    fun isDownloading(): Boolean = activeToken.get() != null

    /**
     * Synchronously acquires a single-flight cancellation token on the caller thread before
     * handing download execution off to a background worker.
     */
    fun acquireDownloadToken(): CancelToken? {
        val token = CancelToken()
        return if (activeToken.compareAndSet(null, token)) token else null
    }

    fun releaseDownloadToken(token: CancelToken) {
        activeToken.compareAndSet(token, null)
    }

    fun cancel(expectedToken: CancelToken? = null): Boolean {
        return synchronized(commitLock) {
            val current = activeToken.get() ?: return false
            if (expectedToken != null && current !== expectedToken) {
                return false
            }
            current.cancel()
        }
    }

    fun fetchCatalogJson(source: String): String? {
        val candidates = when (source.lowercase(Locale.ROOT)) {
            "cn" -> listOf(MODELSCOPE_CN_MANIFEST_URL)
            "intl" -> listOf(HUGGINGFACE_MANIFEST_URL, GITHUB_PAGES_MANIFEST_URL)
            else -> return null
        }
        for (url in candidates) {
            val json = fetchUtf8Bounded(url, MAX_CATALOG_BYTES, ::isAllowedBellbirdWebUrl)
            if (json != null) return json
        }
        return null
    }

    internal fun fetchUtf8Bounded(
        startUrl: String,
        maxBytes: Int,
        urlValidator: (String?) -> Boolean,
    ): String? {
        var currentUrl = startUrl
        for (hop in 0..MAX_REDIRECT_HOPS) {
            if (!urlValidator(currentUrl)) return null
            val conn = try {
                connectionOpener(URL(currentUrl))
            } catch (_: Exception) {
                return null
            }
            try {
                conn.instanceFollowRedirects = false
                conn.connectTimeout = CONNECT_TIMEOUT_MS
                conn.readTimeout = READ_TIMEOUT_MS
                conn.requestMethod = "GET"
                conn.setRequestProperty("Accept", "application/json")
                conn.connect()

                val code = conn.responseCode
                if (isRedirectStatus(code)) {
                    if (hop == MAX_REDIRECT_HOPS) return null
                    val nextUrl = resolveValidatedRedirect(
                        currentUrl,
                        conn.getHeaderField("Location"),
                        urlValidator,
                    ) ?: return null
                    currentUrl = nextUrl
                    continue
                }
                if (code != HttpURLConnection.HTTP_OK) return null

                val declaredLength = conn.contentLengthLong
                if (declaredLength > maxBytes) return null

                val rawBytes = conn.inputStream.use { input ->
                    val out = ByteArrayOutputStream(
                        if (declaredLength in 1..maxBytes) declaredLength.toInt() else 8192,
                    )
                    val buf = ByteArray(8192)
                    var total = 0
                    while (true) {
                        val read = input.read(buf)
                        if (read <= 0) break
                        total += read
                        if (total > maxBytes) return null
                        out.write(buf, 0, read)
                    }
                    out.toByteArray()
                }
                return try {
                    StandardCharsets.UTF_8.newDecoder()
                        .onMalformedInput(CodingErrorAction.REPORT)
                        .onUnmappableCharacter(CodingErrorAction.REPORT)
                        .decode(ByteBuffer.wrap(rawBytes))
                        .toString()
                } catch (_: CharacterCodingException) {
                    null
                }
            } catch (_: Exception) {
                return null
            } finally {
                runCatching { conn.disconnect() }
            }
        }
        return null
    }

    fun downloadQtts(
        url: String,
        fileName: String,
        expectedSha256: String,
        modelsDir: File,
        boundaryDir: File? = null,
        preAcquiredToken: CancelToken? = null,
        beforeCommitHook: ((CancelToken) -> Unit)? = null,
        onProgress: (Map<String, Any?>) -> Unit,
    ): Map<String, Any?> = downloadModel(
        url = url,
        fileName = fileName,
        expectedSha256 = expectedSha256,
        modelsDir = modelsDir,
        boundaryDir = boundaryDir,
        preAcquiredToken = preAcquiredToken,
        beforeCommitHook = beforeCommitHook,
        onProgress = onProgress,
    )

    fun downloadModel(
        url: String,
        fileName: String,
        expectedSha256: String,
        modelsDir: File,
        boundaryDir: File? = null,
        expectedBytes: Long = 0L,
        maxDownloadBytes: Long = MAX_DOWNLOAD_BYTES,
        freeSpaceProvider: (File) -> Long = BbpackInstaller::usableSpaceFor,
        trustedPublicKeys: List<ByteArray> = emptyList(),
        currentAppVersionCode: Long = 0L,
        deviceHexagonArch: String = "",
        preAcquiredToken: CancelToken? = null,
        beforeCommitHook: ((CancelToken) -> Unit)? = null,
        emitCompletedOnFinish: Boolean = true,
        requestId: Int? = null,
        onProgress: (Map<String, Any?>) -> Unit,
    ): Map<String, Any?> {
        if (!isAllowedBellbirdWebUrl(url)) {
            if (preAcquiredToken != null) releaseDownloadToken(preAcquiredToken)
            return mapOf("ok" to false, "code" to "INVALID_URL", "fileName" to fileName)
        }
        if (!isSafeModelFilename(fileName)) {
            if (preAcquiredToken != null) releaseDownloadToken(preAcquiredToken)
            return mapOf("ok" to false, "code" to "INVALID_FILENAME", "fileName" to fileName)
        }
        val isBbpack = isBbpackFilename(fileName)
        val isQtts = isQttsFilename(fileName)
        if (!isQtts && !isBbpack) {
            if (preAcquiredToken != null) releaseDownloadToken(preAcquiredToken)
            return mapOf("ok" to false, "code" to "UNSUPPORTED_FORMAT", "fileName" to fileName)
        }
        if (!isValidSha256Hex(expectedSha256)) {
            if (preAcquiredToken != null) releaseDownloadToken(preAcquiredToken)
            return mapOf("ok" to false, "code" to "INVALID_SHA256", "fileName" to fileName)
        }

        val token = preAcquiredToken ?: acquireDownloadToken()
            ?: return mapOf("ok" to false, "code" to "BUSY", "fileName" to fileName)

        var committed = false
        var terminalEmitted = false
        var partFile: File? = null
        var downloadedBytes = 0L
        var totalBytes = -1L

        fun emit(
            state: String,
            progress: Double,
            emittedDownloaded: Long = downloadedBytes,
            emittedTotal: Long = totalBytes,
            bytesPerSecond: Long = 0L,
        ) {
            val payload = HashMap<String, Any?>(7).apply {
                put("state", state)
                put("fileName", fileName)
                put("downloadedBytes", emittedDownloaded)
                put("totalBytes", emittedTotal)
                put("progress", progress.coerceIn(0.0, 1.0))
                put("bytesPerSecond", bytesPerSecond.coerceAtLeast(0L))
                if (requestId != null) {
                    put("requestId", requestId)
                }
            }
            onProgress(payload)
        }

        return try {
            // Abort immediately if cancelled before worker started executing.
            if (token.isCancelled()) {
                return mapOf("ok" to false, "code" to "CANCELLED", "fileName" to fileName)
            }
            // Validate modelsDir symlink safety BEFORE creating any temp/part file.
            if (LocalModelImporter.hasSymlinkInChain(modelsDir, boundaryDir)) {
                return mapOf("ok" to false, "code" to "SYMLINK_REJECTED", "fileName" to fileName)
            }
            if (!modelsDir.exists() && !modelsDir.mkdirs()) {
                return mapOf("ok" to false, "code" to "IO_ERROR", "fileName" to fileName)
            }
            if (!modelsDir.isDirectory ||
                LocalModelImporter.hasSymlinkInChain(modelsDir, boundaryDir) ||
                !LocalModelImporter.isSafeTargetFile(modelsDir, fileName, boundaryDir)
            ) {
                return mapOf("ok" to false, "code" to "SYMLINK_REJECTED", "fileName" to fileName)
            }
            if (isBbpack && expectedBytes > 0L && !BbpackInstaller.hasSufficientFreeSpace(modelsDir, expectedBytes, freeSpaceProvider)) {
                return mapOf("ok" to false, "code" to "INSUFFICIENT_STORAGE", "fileName" to fileName)
            }
            if (expectedBytes > maxDownloadBytes) {
                return mapOf("ok" to false, "code" to "FILE_TOO_LARGE", "fileName" to fileName)
            }

            val createdPart = File.createTempFile("${fileName}.", PART_SUFFIX, modelsDir)
            partFile = createdPart
            if (Files.isSymbolicLink(createdPart.toPath()) ||
                createdPart.canonicalFile.parentFile != modelsDir.canonicalFile
            ) {
                return mapOf("ok" to false, "code" to "SYMLINK_REJECTED", "fileName" to fileName)
            }
            val targetFile = File(modelsDir, fileName)

            var currentUrl = url
            var openedConn: HttpURLConnection? = null
            for (hop in 0..MAX_REDIRECT_HOPS) {
                if (token.isCancelled()) {
                    return mapOf("ok" to false, "code" to "CANCELLED", "fileName" to fileName)
                }
                val validator: (String?) -> Boolean = if (hop == 0) {
                    ::isAllowedBellbirdWebUrl
                } else {
                    ::isAllowedDownloadRedirectUrl
                }
                if (!validator(currentUrl)) {
                    return mapOf("ok" to false, "code" to "INVALID_REDIRECT", "fileName" to fileName)
                }
                val conn = connectionOpener(URL(currentUrl))
                token.attachConnection(conn)
                if (token.isCancelled()) {
                    token.attachConnection(null)
                    runCatching { conn.disconnect() }
                    return mapOf("ok" to false, "code" to "CANCELLED", "fileName" to fileName)
                }
                conn.instanceFollowRedirects = false
                conn.connectTimeout = CONNECT_TIMEOUT_MS
                conn.readTimeout = READ_TIMEOUT_MS
                conn.requestMethod = "GET"
                conn.connect()

                val code = conn.responseCode
                if (isRedirectStatus(code)) {
                    val location = conn.getHeaderField("Location")
                    token.attachConnection(null)
                    runCatching { conn.disconnect() }
                    if (hop == MAX_REDIRECT_HOPS) {
                        return mapOf("ok" to false, "code" to "TOO_MANY_REDIRECTS", "fileName" to fileName)
                    }
                    currentUrl = resolveValidatedRedirect(
                        currentUrl,
                        location,
                        ::isAllowedDownloadRedirectUrl,
                    ) ?: return mapOf("ok" to false, "code" to "INVALID_REDIRECT", "fileName" to fileName)
                    continue
                }
                if (code != HttpURLConnection.HTTP_OK) {
                    token.attachConnection(null)
                    runCatching { conn.disconnect() }
                    return mapOf("ok" to false, "code" to "HTTP_$code", "fileName" to fileName)
                }
                openedConn = conn
                break
            }

            val conn = openedConn
                ?: return mapOf("ok" to false, "code" to "TOO_MANY_REDIRECTS", "fileName" to fileName)
            totalBytes = conn.contentLengthLong.takeIf { it > 0L } ?: -1L
            if (totalBytes > maxDownloadBytes) {
                return mapOf("ok" to false, "code" to "FILE_TOO_LARGE", "fileName" to fileName)
            }
            if (isBbpack && totalBytes > 0L && !BbpackInstaller.hasSufficientFreeSpace(modelsDir, totalBytes, freeSpaceProvider)) {
                return mapOf("ok" to false, "code" to "INSUFFICIENT_STORAGE", "fileName" to fileName)
            }
            emit("downloading", 0.0)

            val digest = MessageDigest.getInstance("SHA-256")
            val magicLen = if (isBbpack) 4 else MAGIC_LEN
            val magicBuf = ByteArray(magicLen)
            var magicRead = 0
            var magicVerified = false
            var lastEmitMs = clockMs()
            var speedWindowStartMs = lastEmitMs
            var speedWindowStartBytes = 0L
            var smoothBytesPerSecond = 0L
            var nextSpaceCheckAt = SPACE_CHECK_INTERVAL_BYTES

            conn.inputStream.use { input ->
                FileOutputStream(createdPart).use { out ->
                    val buf = ByteArray(BUFFER_BYTES)
                    while (true) {
                        if (token.isCancelled()) {
                            return mapOf("ok" to false, "code" to "CANCELLED", "fileName" to fileName)
                        }
                        val read = input.read(buf)
                        if (read <= 0) break

                        if (downloadedBytes + read > maxDownloadBytes) {
                            return mapOf("ok" to false, "code" to "FILE_TOO_LARGE", "fileName" to fileName)
                        }
                        if (downloadedBytes + read >= nextSpaceCheckAt) {
                            if (freeSpaceProvider(modelsDir) < MIN_DOWNLOAD_HEADROOM_BYTES) {
                                return mapOf("ok" to false, "code" to "INSUFFICIENT_STORAGE", "fileName" to fileName)
                            }
                            nextSpaceCheckAt = downloadedBytes + read + SPACE_CHECK_INTERVAL_BYTES
                        }

                        if (!magicVerified) {
                            val needed = magicLen - magicRead
                            val copyLen = minOf(needed, read)
                            System.arraycopy(buf, 0, magicBuf, magicRead, copyLen)
                            magicRead += copyLen
                            if (magicRead == magicLen) {
                                val okMagic = if (isBbpack) {
                                    BbpackInstaller.hasZipMagic(magicBuf, magicLen)
                                } else {
                                    LocalModelImporter.hasQttsMagic(magicBuf, magicLen)
                                }
                                if (!okMagic) {
                                    return mapOf("ok" to false, "code" to "BAD_MAGIC", "fileName" to fileName)
                                }
                                magicVerified = true
                            }
                        }

                        out.write(buf, 0, read)
                        digest.update(buf, 0, read)
                        downloadedBytes += read

                        val now = clockMs()
                        if (now - lastEmitMs >= PROGRESS_THROTTLE_MS) {
                            val dtMs = now - speedWindowStartMs
                            val deltaBytes = downloadedBytes - speedWindowStartBytes
                            if (dtMs > 0L && deltaBytes >= 0L) {
                                val instantBps = ((deltaBytes.toDouble() * 1000.0) / dtMs.toDouble())
                                    .toLong()
                                    .coerceAtLeast(0L)
                                smoothBytesPerSecond = if (smoothBytesPerSecond == 0L) {
                                    instantBps
                                } else {
                                    (smoothBytesPerSecond * 0.6 + instantBps * 0.4)
                                        .toLong()
                                        .coerceAtLeast(0L)
                                }
                                speedWindowStartMs = now
                                speedWindowStartBytes = downloadedBytes
                            }
                            val ratio = if (totalBytes > 0L) downloadedBytes.toDouble() / totalBytes else 0.0
                            emit(
                                state = "downloading",
                                progress = ratio,
                                emittedDownloaded = downloadedBytes,
                                emittedTotal = totalBytes,
                                bytesPerSecond = smoothBytesPerSecond,
                            )
                            lastEmitMs = now
                        }
                    }
                    if (!token.isCancelled()) {
                        emit(
                            state = "verifying",
                            progress = 0.0,
                            emittedDownloaded = downloadedBytes,
                            emittedTotal = if (totalBytes > 0L) totalBytes else downloadedBytes,
                            bytesPerSecond = 0L,
                        )
                    }
                    out.flush()
                    runCatching { out.fd.sync() }
                }
            }

            if (token.isCancelled()) {
                return mapOf("ok" to false, "code" to "CANCELLED", "fileName" to fileName)
            }
            if (!magicVerified) {
                return mapOf("ok" to false, "code" to "BAD_MAGIC", "fileName" to fileName)
            }
            val actualSha256 = bytesToLowerHex(digest.digest())
            if (actualSha256 != expectedSha256) {
                return mapOf("ok" to false, "code" to "SHA256_MISMATCH", "fileName" to fileName)
            }

            beforeCommitHook?.invoke(token)

            if (isBbpack) {
                // Run full ZIP extraction/verification OUTSIDE commitLock so main-thread cancel()
                // never blocks; commitLock is acquired ONLY around the microsecond final swap.
                val installRes = if (token.isCancelled()) {
                    BbpackInstallResult(false, "CANCELLED")
                } else {
                    BbpackInstaller.installFromZip(
                        zipFile = createdPart,
                        modelsDir = modelsDir,
                        boundaryDir = boundaryDir,
                        trustedPublicKeys = trustedPublicKeys,
                        currentAppVersionCode = currentAppVersionCode,
                        deviceHexagonArch = deviceHexagonArch,
                        alreadyDownloaded = true,
                        isCancelled = token::isCancelled,
                        commitLock = commitLock,
                        freeSpaceProvider = freeSpaceProvider,
                        clockMs = clockMs,
                        onProgress = { stage, processedBytes, totalExtractBytes ->
                            if (!token.isCancelled()) {
                                when (stage) {
                                    "verifying" -> emit(
                                        state = "verifying",
                                        progress = 0.0,
                                        emittedDownloaded = downloadedBytes,
                                        emittedTotal = if (totalBytes > 0L) totalBytes else downloadedBytes,
                                        bytesPerSecond = 0L,
                                    )
                                    "extracting" -> {
                                        val ratio = if (totalExtractBytes > 0L) {
                                            processedBytes.toDouble() / totalExtractBytes.toDouble()
                                        } else {
                                            0.0
                                        }
                                        emit(
                                            state = "extracting",
                                            progress = ratio,
                                            emittedDownloaded = processedBytes,
                                            emittedTotal = totalExtractBytes,
                                            bytesPerSecond = 0L,
                                        )
                                    }
                                }
                            }
                        },
                        onCommitted = {
                            committed = true
                            token.markCommitted()
                        },
                    )
                }
                if (!installRes.ok) {
                    return mapOf("ok" to false, "code" to installRes.code, "fileName" to fileName)
                }
                committed = true
                token.markCommitted()
                totalBytes = downloadedBytes
                if (emitCompletedOnFinish) {
                    emit("completed", 1.0)
                }
                terminalEmitted = true
                mapOf(
                    "ok" to true,
                    "code" to "OK",
                    "fileName" to fileName,
                    "packId" to installRes.packId,
                    "modelFile" to installRes.modelFile,
                    "hasAccel" to installRes.hasAccel,
                    "format" to "bbpack",
                )
            } else {
                val moveError = synchronized(commitLock) {
                    when {
                        token.isCancelled() -> "CANCELLED"
                        LocalModelImporter.hasSymlinkInChain(modelsDir, boundaryDir) ||
                            Files.isSymbolicLink(targetFile.toPath()) -> "SYMLINK_REJECTED"
                        !LocalModelImporter.atomicReplace(createdPart, targetFile) -> "ATOMIC_MOVE_FAILED"
                        else -> {
                            committed = true
                            token.markCommitted()
                            null
                        }
                    }
                }
                if (moveError != null) {
                    return mapOf("ok" to false, "code" to moveError, "fileName" to fileName)
                }

                totalBytes = downloadedBytes
                if (emitCompletedOnFinish) {
                    emit("completed", 1.0)
                }
                terminalEmitted = true
                mapOf("ok" to true, "code" to "OK", "fileName" to fileName)
            }
        } catch (_: IOException) {
            val code = if (token.isCancelled()) "CANCELLED" else "NETWORK_ERROR"
            mapOf("ok" to false, "code" to code, "fileName" to fileName)
        } catch (_: Exception) {
            val code = if (token.isCancelled()) "CANCELLED" else "NETWORK_ERROR"
            mapOf("ok" to false, "code" to code, "fileName" to fileName)
        } finally {
            token.detachAndDisconnect()
            val pf = partFile
            // Always clean up temp `.bbpack` archive on both success and failure;
            // for `.qtts` only clean up when not committed (atomic move consumed it).
            if ((isBbpack || !committed) && pf != null && !LocalModelImporter.hasSymlinkInChain(modelsDir, boundaryDir)) {
                LocalModelImporter.safeDeleteIfNotSymlink(pf, modelsDir, boundaryDir)
            }
            if (!committed && !terminalEmitted) {
                val ratio = if (totalBytes > 0L) downloadedBytes.toDouble() / totalBytes else 0.0
                emit(if (token.isCancelled()) "cancelled" else "failed", ratio)
            }
            releaseDownloadToken(token)
        }
    }
}
