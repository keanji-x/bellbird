package io.bellbird.tts.packaging

import java.io.ByteArrayOutputStream
import java.io.File
import java.io.IOException
import java.net.HttpURLConnection
import java.net.URI
import java.net.URL
import java.nio.ByteBuffer
import java.nio.channels.Channels
import java.nio.channels.FileChannel
import java.nio.charset.CharacterCodingException
import java.nio.charset.CodingErrorAction
import java.nio.charset.StandardCharsets
import java.nio.file.Files
import java.nio.file.LinkOption
import java.nio.file.OpenOption
import java.nio.file.StandardOpenOption
import java.security.MessageDigest
import java.util.Locale
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicReference
import java.util.concurrent.locks.ReentrantLock

/**
 * Bounded remote catalog fetcher and single-flight `.qtts` / `.bbpack` downloader with
 * caller-thread cancel tokens, HTTP `Range` resumable downloads, commit-locked atomic
 * replacement, symlink-safe temp handling, manual redirect validation, header magic verification,
 * and streaming SHA-256 verification.
 */
internal class ModelDownloadManager(
    private val connectionOpener: (URL) -> HttpURLConnection = {
        it.openConnection() as HttpURLConnection
    },
    private val clockMs: () -> Long = { System.currentTimeMillis() },
    private val sleepMs: ((Long) -> Unit)? = null,
    private val logWarn: (String) -> Unit = { msg ->
        runCatching { android.util.Log.w("BellbirdDownload", msg) }
    },
    private val cancelCleanupDispatcher: (Runnable) -> Unit = { task ->
        sharedCancelCleanupExecutor.execute(task)
    },
) {
    internal class CancelToken {
        private val cancelled = AtomicBoolean(false)
        private val committed = AtomicBoolean(false)
        private val sealed = AtomicBoolean(false)
        private val waitLock = ReentrantLock()
        private val cancelCond = waitLock.newCondition()

        private val handleLock = Any()
        private var connection: HttpURLConnection? = null
        private var closeable: AutoCloseable? = null
        private var cancelHook: (() -> Unit)? = null

        internal class DetachedHandles(
            val connection: HttpURLConnection?,
            val closeable: AutoCloseable?,
            val cancelHook: (() -> Unit)?,
        ) {
            fun isEmpty(): Boolean = connection == null && closeable == null && cancelHook == null

            fun closeAll() {
                connection?.let { conn -> runCatching { conn.disconnect() } }
                closeable?.let { c -> runCatching { c.close() } }
                cancelHook?.let { hook -> runCatching { hook() } }
            }
        }

        fun isCancelled(): Boolean = cancelled.get()

        fun isCommitted(): Boolean = committed.get()

        fun markCommitted() {
            committed.set(true)
        }

        fun sealTerminal() {
            sealed.set(true)
        }

        internal fun markCancelledAndDetach(): Pair<Boolean, DetachedHandles?> {
            if (committed.get() || sealed.get()) return false to null
            cancelled.set(true)
            waitLock.lock()
            try {
                cancelCond.signalAll()
            } finally {
                waitLock.unlock()
            }
            val detached = synchronized(handleLock) {
                val snap = DetachedHandles(
                    connection = connection,
                    closeable = closeable,
                    cancelHook = cancelHook,
                )
                connection = null
                closeable = null
                cancelHook = null
                snap
            }
            return true to detached
        }

        fun cancel(): Boolean {
            val (didCancel, detached) = markCancelledAndDetach()
            if (!didCancel) return false
            detached?.closeAll()
            return true
        }

        /**
         * Sleeps up to [delayMs] ms, waking immediately when [cancel] is called.
         * Returns `true` if the backoff elapsed without cancellation.
         */
        fun awaitBackoff(delayMs: Long): Boolean {
            if (delayMs <= 0L) return !cancelled.get()
            var remainingNs = TimeUnit.MILLISECONDS.toNanos(delayMs)
            waitLock.lock()
            try {
                while (!cancelled.get()) {
                    if (remainingNs <= 0L) return true
                    remainingNs = cancelCond.awaitNanos(remainingNs)
                }
                return false
            } finally {
                waitLock.unlock()
            }
        }

        fun attachConnection(conn: HttpURLConnection?) {
            val closeImmediately = synchronized(handleLock) {
                connection = conn
                conn != null && cancelled.get()
            }
            if (closeImmediately) {
                runCatching { conn!!.disconnect() }
            }
        }

        fun attachCloseable(c: AutoCloseable?) {
            val closeImmediately = synchronized(handleLock) {
                closeable = c
                c != null && cancelled.get()
            }
            if (closeImmediately) {
                runCatching { c!!.close() }
            }
        }

        fun detachCloseable(expected: AutoCloseable? = null) {
            synchronized(handleLock) {
                if (expected == null || closeable === expected) {
                    closeable = null
                }
            }
        }

        fun attachCancelHook(hook: (() -> Unit)?) {
            val invokeImmediately = synchronized(handleLock) {
                cancelHook = hook
                hook != null && cancelled.get()
            }
            if (invokeImmediately) {
                runCatching { hook!!.invoke() }
            }
        }

        fun detachCancelHook(expected: (() -> Unit)? = null) {
            synchronized(handleLock) {
                if (expected == null || cancelHook === expected) {
                    cancelHook = null
                }
            }
        }

        fun detachAndDisconnect() {
            val prev = synchronized(handleLock) {
                val p = connection
                connection = null
                p
            }
            prev?.let { conn -> runCatching { conn.disconnect() } }
        }
    }

    companion object {
        const val MAX_CATALOG_BYTES = 262_144 // 256 KiB UTF-8
        const val MAX_DOWNLOAD_BYTES = 8L * 1024 * 1024 * 1024 // 8 GiB hard streamed cap
        const val MIN_DOWNLOAD_HEADROOM_BYTES = 256L * 1024 * 1024 // 256 MiB
        const val SPACE_CHECK_INTERVAL_BYTES = 16L * 1024 * 1024 // 16 MiB
        const val MAX_REDIRECT_HOPS = 5
        const val CONNECT_TIMEOUT_MS = 12_000
        const val READ_TIMEOUT_MS = 30_000
        const val MAX_RESUME_RETRIES = 5
        const val MAX_RANGE_CHUNKS = 256
        const val PROGRESS_THROTTLE_MS = 150L
        private const val BUFFER_BYTES = 64 * 1024
        private const val PART_SUFFIX = ".part"
        private const val MAGIC_LEN = 8
        private val CONTENT_RANGE_REGEX = Regex("""^bytes\s+(\d+)-(\d+)/(\d+|\*)$""", RegexOption.IGNORE_CASE)

        val shared = ModelDownloadManager()
        private val cancelCleanupSeq = AtomicInteger(1)
        private val sharedCancelCleanupExecutor: ExecutorService =
            Executors.newCachedThreadPool { task ->
                Thread(task, "BellbirdCancel-${cancelCleanupSeq.getAndIncrement()}").apply {
                    isDaemon = true
                }
            }

        internal fun hashExistingFile(
            file: File,
            digest: MessageDigest,
            isCancelled: () -> Boolean,
            onChunkHashed: ((Long) -> Unit)? = null,
        ): Long? {
            val buf = ByteArray(BUFFER_BYTES)
            var total = 0L
            file.inputStream().use { input ->
                while (true) {
                    if (isCancelled()) return null
                    val n = input.read(buf)
                    if (n <= 0) break
                    digest.update(buf, 0, n)
                    total += n
                    onChunkHashed?.invoke(total)
                }
            }
            return total
        }

        internal data class ContentRange(val start: Long, val end: Long, val total: Long?)

        internal fun parseContentRange(header: String?): ContentRange? {
            val trimmed = header?.trim().orEmpty()
            val m = CONTENT_RANGE_REGEX.matchEntire(trimmed) ?: return null
            val start = m.groupValues[1].toLongOrNull() ?: return null
            val end = m.groupValues[2].toLongOrNull() ?: return null
            if (start < 0L || end < start) return null
            val totalStr = m.groupValues[3]
            val total = if (totalStr == "*") {
                null
            } else {
                val t = totalStr.toLongOrNull() ?: return null
                if (t <= end) return null
                t
            }
            return ContentRange(start = start, end = end, total = total)
        }

        internal fun resumablePartFileName(fileName: String, expectedSha256: String): String =
            "$fileName.${expectedSha256.take(12)}$PART_SUFFIX"

        internal fun stalePartRegex(fileName: String): Regex =
            Regex("^${Regex.escape(fileName)}\\.[0-9a-f]{12}\\.part$")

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

        private fun safeAdd(a: Long, b: Long): Long {
            if (a <= 0L) return b.coerceAtLeast(0L)
            if (b <= 0L) return a
            return if (a > Long.MAX_VALUE - b) Long.MAX_VALUE else a + b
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
    internal val commitLock = Any()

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

    internal fun sealCommittedIfNotCancelled(token: CancelToken): Boolean =
        synchronized(commitLock) {
            if (token.isCancelled()) {
                false
            } else {
                token.markCommitted()
                true
            }
        }

    fun cancel(expectedToken: CancelToken? = null): Boolean {
        val detached = synchronized(commitLock) {
            val current = activeToken.get() ?: return false
            if (expectedToken != null && current !== expectedToken) {
                return false
            }
            val (didCancel, handles) = current.markCancelledAndDetach()
            if (!didCancel) return false
            handles
        }
        // Dispatch blocking disconnect/close/CancellationSignal.cancel() asynchronously on a
        // daemon thread outside commitLock so main-thread cancelModelDownload() and onDestroy()
        // return immediately even when a SAF provider blocks in close().
        if (detached != null && !detached.isEmpty()) {
            runCatching {
                cancelCleanupDispatcher(Runnable { detached.closeAll() })
            }
        }
        return true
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
        deviceNativeFp16: String = "",
        devicePhysicalVtcmMb: Int = 0,
        preAcquiredToken: CancelToken? = null,
        beforeCommitHook: ((CancelToken) -> Unit)? = null,
        emitCompletedOnFinish: Boolean = true,
        releaseTokenOnExit: Boolean = true,
        pruneSupersededPackIds: Boolean = false,
        requestId: Int? = null,
        onProgress: (Map<String, Any?>) -> Unit,
    ): Map<String, Any?> {
        if (!isAllowedBellbirdWebUrl(url)) {
            if (preAcquiredToken != null && releaseTokenOnExit) releaseDownloadToken(preAcquiredToken)
            return mapOf("ok" to false, "code" to "INVALID_URL", "fileName" to fileName)
        }
        if (!isSafeModelFilename(fileName)) {
            if (preAcquiredToken != null && releaseTokenOnExit) releaseDownloadToken(preAcquiredToken)
            return mapOf("ok" to false, "code" to "INVALID_FILENAME", "fileName" to fileName)
        }
        val isBbpack = isBbpackFilename(fileName)
        val isQtts = isQttsFilename(fileName)
        if (!isQtts && !isBbpack) {
            if (preAcquiredToken != null && releaseTokenOnExit) releaseDownloadToken(preAcquiredToken)
            return mapOf("ok" to false, "code" to "UNSUPPORTED_FORMAT", "fileName" to fileName)
        }
        if (!isValidSha256Hex(expectedSha256)) {
            if (preAcquiredToken != null && releaseTokenOnExit) releaseDownloadToken(preAcquiredToken)
            return mapOf("ok" to false, "code" to "INVALID_SHA256", "fileName" to fileName)
        }

        val token = preAcquiredToken ?: acquireDownloadToken()
            ?: return mapOf("ok" to false, "code" to "BUSY", "fileName" to fileName)
        val shouldReleaseTokenOnExit = preAcquiredToken == null || releaseTokenOnExit

        var committed = false
        var terminalEmitted = false
        var keepPartForResume = false
        var partFile: File? = null
        var downloadedBytes = 0L
        var knownTotalBytes = expectedBytes.takeIf { it > 0L } ?: -1L
        var totalBytes = knownTotalBytes
        val magicLen = if (isBbpack) 4 else MAGIC_LEN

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
            runCatching { onProgress(payload) }
        }

        fun isPartFileSafe(file: File): Boolean =
            !LocalModelImporter.hasSymlinkInChain(modelsDir, boundaryDir) &&
                !Files.isSymbolicLink(file.toPath()) &&
                file.canonicalFile.parentFile == modelsDir.canonicalFile

        fun verifyHeaderMagic(file: File): Boolean {
            if (!file.isFile || file.length() < magicLen) return false
            val buf = ByteArray(magicLen)
            val read = file.inputStream().use { it.read(buf) }
            if (read < magicLen) return false
            return if (isBbpack) {
                BbpackInstaller.hasZipMagic(buf, magicLen)
            } else {
                LocalModelImporter.hasQttsMagic(buf, magicLen)
            }
        }

        /**
         * Returns the validated resumable offset on disk. Requires `length >= magicLen` and a
         * matching header magic; shorter/corrupt `.part` files are deleted and reset to 0 so
         * later attempts never lose `magicVerified` or report a false `BAD_MAGIC`.
         */
        fun refreshResumablePart(file: File): Long {
            if (!file.isFile) return 0L
            val existingLen = file.length()
            val validExisting = existingLen >= magicLen &&
                existingLen <= maxDownloadBytes &&
                (expectedBytes <= 0L || existingLen <= expectedBytes) &&
                verifyHeaderMagic(file)
            return if (validExisting) {
                existingLen
            } else {
                LocalModelImporter.safeDeleteIfNotSymlink(file, modelsDir, boundaryDir)
                0L
            }
        }

        fun hashExistingFile(file: File, digest: MessageDigest): Long? =
            Companion.hashExistingFile(file, digest, token::isCancelled)

        fun hasSufficientResumeSpace(totalExpected: Long, remainingExpected: Long): Boolean {
            if (totalExpected <= 0L) return true
            if (remainingExpected <= 0L) {
                return BbpackInstaller.hasSufficientExtractionSpace(modelsDir, totalExpected, freeSpaceProvider)
            }
            val ratioBytes = if (totalExpected > Long.MAX_VALUE / 2L) {
                return false
            } else {
                kotlin.math.ceil(totalExpected.toDouble() * 1.2).toLong()
            }
            val bufferBytes = if (totalExpected > Long.MAX_VALUE - BbpackInstaller.MIN_EXTRACT_HEADROOM_BYTES) {
                return false
            } else {
                totalExpected + BbpackInstaller.MIN_EXTRACT_HEADROOM_BYTES
            }
            val extractRequired = maxOf(ratioBytes, bufferBytes)
            if (remainingExpected > Long.MAX_VALUE - extractRequired) return false
            return freeSpaceProvider(modelsDir) >= remainingExpected + extractRequired
        }

        fun isTransientHttpStatus(code: Int): Boolean = code == 429 || code in 500..599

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
            if (expectedBytes > maxDownloadBytes) {
                return mapOf("ok" to false, "code" to "FILE_TOO_LARGE", "fileName" to fileName)
            }

            val partName = resumablePartFileName(fileName, expectedSha256)
            val oldPartPattern = stalePartRegex(fileName)
            // Remove stale .part files matching exactly `<fileName>.<sha12>.part` with another SHA.
            modelsDir.listFiles()?.forEach { f ->
                if (f.name != partName &&
                    oldPartPattern.matches(f.name) &&
                    !Files.isSymbolicLink(f.toPath())
                ) {
                    LocalModelImporter.safeDeleteIfNotSymlink(f, modelsDir, boundaryDir)
                }
            }

            val createdPart = File(modelsDir, partName)
            if (!isPartFileSafe(createdPart)) {
                return mapOf("ok" to false, "code" to "SYMLINK_REJECTED", "fileName" to fileName)
            }
            partFile = createdPart

            var resumeOffset = try {
                refreshResumablePart(createdPart)
            } catch (e: IOException) {
                logWarn("Download local part read error ($fileName): ${e.javaClass.simpleName}")
                return mapOf("ok" to false, "code" to "IO_ERROR", "fileName" to fileName)
            }
            downloadedBytes = resumeOffset
            var magicVerified = resumeOffset >= magicLen

            val remainingExpected = if (expectedBytes > 0L) {
                (expectedBytes - resumeOffset).coerceAtLeast(0L)
            } else {
                0L
            }
            if (isBbpack && expectedBytes > 0L) {
                val hasSpace = if (resumeOffset > 0L) {
                    hasSufficientResumeSpace(expectedBytes, remainingExpected)
                } else {
                    BbpackInstaller.hasSufficientFreeSpace(modelsDir, expectedBytes, freeSpaceProvider)
                }
                if (!hasSpace) {
                    return mapOf("ok" to false, "code" to "INSUFFICIENT_STORAGE", "fileName" to fileName)
                }
            }

            val targetFile = File(modelsDir, fileName)
            var actualSha256: String? = null

            // Fast-path: if a full resumable part file is already on disk, verify SHA-256 before any HTTP call.
            if (resumeOffset > 0L && expectedBytes > 0L && resumeOffset == expectedBytes && magicVerified) {
                emit(
                    state = "verifying",
                    progress = 0.0,
                    emittedDownloaded = downloadedBytes,
                    emittedTotal = expectedBytes,
                    bytesPerSecond = 0L,
                )
                val preDigest = MessageDigest.getInstance("SHA-256")
                val hashed = try {
                    hashExistingFile(createdPart, preDigest)
                } catch (e: IOException) {
                    logWarn("Download fast-path hash I/O error ($fileName): ${e.javaClass.simpleName}")
                    return mapOf("ok" to false, "code" to "IO_ERROR", "fileName" to fileName)
                } ?: return mapOf("ok" to false, "code" to "CANCELLED", "fileName" to fileName)
                val existingSha = bytesToLowerHex(preDigest.digest())
                if (hashed == expectedBytes && existingSha == expectedSha256) {
                    actualSha256 = existingSha
                    knownTotalBytes = expectedBytes
                    totalBytes = expectedBytes
                } else {
                    LocalModelImporter.safeDeleteIfNotSymlink(createdPart, modelsDir, boundaryDir)
                    resumeOffset = 0L
                    downloadedBytes = 0L
                    magicVerified = false
                }
            }

            logWarn("Download start: file=$fileName expectedBytes=$expectedBytes resumeOffset=$resumeOffset")

            var attempt = 0
            var rangeResetRetries = 0
            var rangeChunks = 0
            var bytesSinceSpaceCheck = 0L
            while (actualSha256 == null) {
                if (token.isCancelled()) {
                    return mapOf("ok" to false, "code" to "CANCELLED", "fileName" to fileName)
                }
                var openedConn: HttpURLConnection? = null
                var responseCode = -1
                var transientError: String? = null
                try {
                    var currentUrl = url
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
                        conn.setRequestProperty("Accept-Encoding", "identity")
                        conn.setRequestProperty("Connection", "close")
                        if (resumeOffset > 0L) {
                            conn.setRequestProperty("Range", "bytes=$resumeOffset-")
                        }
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
                        responseCode = code
                        openedConn = conn
                        break
                    }
                } catch (e: IOException) {
                    token.detachAndDisconnect()
                    if (token.isCancelled()) {
                        return mapOf("ok" to false, "code" to "CANCELLED", "fileName" to fileName)
                    }
                    logWarn("Download connect error ($fileName, attempt=${attempt + 1}): ${e.javaClass.simpleName}")
                    transientError = "NETWORK_ERROR"
                }

                if (transientError == null) {
                    val conn = openedConn
                        ?: return mapOf("ok" to false, "code" to "TOO_MANY_REDIRECTS", "fileName" to fileName)

                    if (responseCode == 416 && resumeOffset > 0L) {
                        token.detachAndDisconnect()
                        val validHeader = try {
                            createdPart.isFile && verifyHeaderMagic(createdPart)
                        } catch (e: IOException) {
                            logWarn("Download 416 header read error ($fileName): ${e.javaClass.simpleName}")
                            return mapOf("ok" to false, "code" to "IO_ERROR", "fileName" to fileName)
                        }
                        if (validHeader) {
                            val existingLen = createdPart.length()
                            emit(
                                state = "verifying",
                                progress = 0.0,
                                emittedDownloaded = existingLen,
                                emittedTotal = if (totalBytes > 0L) totalBytes else existingLen,
                                bytesPerSecond = 0L,
                            )
                            val checkDigest = MessageDigest.getInstance("SHA-256")
                            val len = try {
                                hashExistingFile(createdPart, checkDigest)
                            } catch (e: IOException) {
                                logWarn("Download 416 hash I/O error ($fileName): ${e.javaClass.simpleName}")
                                return mapOf("ok" to false, "code" to "IO_ERROR", "fileName" to fileName)
                            } ?: return mapOf("ok" to false, "code" to "CANCELLED", "fileName" to fileName)
                            if (bytesToLowerHex(checkDigest.digest()) == expectedSha256) {
                                downloadedBytes = len
                                knownTotalBytes = len
                                totalBytes = len
                                magicVerified = true
                                actualSha256 = expectedSha256
                                break
                            }
                        }
                        if (rangeResetRetries < 1) {
                            rangeResetRetries++
                            LocalModelImporter.safeDeleteIfNotSymlink(createdPart, modelsDir, boundaryDir)
                            resumeOffset = 0L
                            downloadedBytes = 0L
                            knownTotalBytes = expectedBytes.takeIf { it > 0L } ?: -1L
                            totalBytes = knownTotalBytes
                            magicVerified = false
                            continue
                        }
                        return mapOf("ok" to false, "code" to "HTTP_416", "fileName" to fileName)
                    }

                    if (isTransientHttpStatus(responseCode)) {
                        token.detachAndDisconnect()
                        logWarn("Download transient HTTP $responseCode ($fileName, attempt=${attempt + 1})")
                        transientError = "HTTP_$responseCode"
                    } else if (responseCode != HttpURLConnection.HTTP_OK &&
                        responseCode != HttpURLConnection.HTTP_PARTIAL
                    ) {
                        token.detachAndDisconnect()
                        logWarn("Download failed HTTP $responseCode ($fileName)")
                        return mapOf("ok" to false, "code" to "HTTP_$responseCode", "fileName" to fileName)
                    } else {
                        val appending: Boolean
                        val expectedSegmentBytes: Long
                        if (responseCode == HttpURLConnection.HTTP_PARTIAL) {
                            val cr = parseContentRange(conn.getHeaderField("Content-Range"))
                            if (resumeOffset <= 0L || cr == null || cr.start != resumeOffset) {
                                token.detachAndDisconnect()
                                if (rangeResetRetries < 1) {
                                    rangeResetRetries++
                                    LocalModelImporter.safeDeleteIfNotSymlink(createdPart, modelsDir, boundaryDir)
                                    resumeOffset = 0L
                                    downloadedBytes = 0L
                                    knownTotalBytes = expectedBytes.takeIf { it > 0L } ?: -1L
                                    totalBytes = knownTotalBytes
                                    magicVerified = false
                                    continue
                                }
                                return mapOf("ok" to false, "code" to "INVALID_RANGE", "fileName" to fileName)
                            }
                            // Check end >= maxDownloadBytes before any end + 1 arithmetic to prevent overflow.
                            if (cr.end >= maxDownloadBytes || (cr.total != null && cr.total > maxDownloadBytes)) {
                                token.detachAndDisconnect()
                                return mapOf("ok" to false, "code" to "FILE_TOO_LARGE", "fileName" to fileName)
                            }
                            // Unknown total (`/*`) without a known expected length cannot safely detect EOF.
                            val unknownTotalWithoutExpected = cr.total == null && knownTotalBytes <= 0L
                            val expectedMismatch = expectedBytes > 0L && (
                                (cr.total != null && cr.total != expectedBytes) ||
                                    cr.end >= expectedBytes
                                )
                            if (unknownTotalWithoutExpected || expectedMismatch) {
                                token.detachAndDisconnect()
                                if (rangeResetRetries < 1) {
                                    rangeResetRetries++
                                    LocalModelImporter.safeDeleteIfNotSymlink(createdPart, modelsDir, boundaryDir)
                                    resumeOffset = 0L
                                    downloadedBytes = 0L
                                    knownTotalBytes = expectedBytes.takeIf { it > 0L } ?: -1L
                                    totalBytes = knownTotalBytes
                                    magicVerified = false
                                    continue
                                }
                                return mapOf("ok" to false, "code" to "INVALID_RANGE", "fileName" to fileName)
                            }
                            // Safe from overflow because 0 <= cr.start <= cr.end < maxDownloadBytes.
                            expectedSegmentBytes = (cr.end - cr.start) + 1L
                            if (cr.total != null) {
                                knownTotalBytes = cr.total
                                totalBytes = cr.total
                            } else {
                                // Unknown total (`/*`): keep knownTotalBytes rather than treating end+1 as total.
                                totalBytes = knownTotalBytes
                            }
                            if (isBbpack) {
                                val hasSpace = if (totalBytes > 0L) {
                                    hasSufficientResumeSpace(totalBytes, (totalBytes - resumeOffset).coerceAtLeast(0L))
                                } else {
                                    freeSpaceProvider(modelsDir) >= safeAdd(expectedSegmentBytes, MIN_DOWNLOAD_HEADROOM_BYTES)
                                }
                                if (!hasSpace) {
                                    token.detachAndDisconnect()
                                    return mapOf("ok" to false, "code" to "INSUFFICIENT_STORAGE", "fileName" to fileName)
                                }
                            }
                            appending = true
                        } else {
                            // 200 OK: server sent full file from byte 0.
                            val declaredLen = conn.contentLengthLong.takeIf { it > 0L } ?: -1L
                            if (declaredLen > maxDownloadBytes) {
                                token.detachAndDisconnect()
                                return mapOf("ok" to false, "code" to "FILE_TOO_LARGE", "fileName" to fileName)
                            }
                            if (declaredLen > 0L) {
                                knownTotalBytes = declaredLen
                            }
                            totalBytes = knownTotalBytes
                            expectedSegmentBytes = declaredLen
                            // Reclaiming the existing .part file frees its disk blocks when overwriting from 0.
                            val existingPartBytes = if (createdPart.isFile) createdPart.length() else 0L
                            if (isBbpack && totalBytes > 0L) {
                                val hasSpace = BbpackInstaller.hasSufficientFreeSpace(
                                    dir = modelsDir,
                                    archiveBytes = totalBytes,
                                    freeSpaceProvider = { d -> safeAdd(freeSpaceProvider(d), existingPartBytes) },
                                )
                                if (!hasSpace) {
                                    token.detachAndDisconnect()
                                    return mapOf("ok" to false, "code" to "INSUFFICIENT_STORAGE", "fileName" to fileName)
                                }
                            }
                            resumeOffset = 0L
                            downloadedBytes = 0L
                            magicVerified = false
                            appending = false
                        }

                        if (!isPartFileSafe(createdPart)) {
                            token.detachAndDisconnect()
                            return mapOf("ok" to false, "code" to "SYMLINK_REJECTED", "fileName" to fileName)
                        }

                        val digest = MessageDigest.getInstance("SHA-256")
                        if (appending && resumeOffset > 0L) {
                            val hashed = try {
                                hashExistingFile(createdPart, digest)
                            } catch (e: IOException) {
                                token.detachAndDisconnect()
                                logWarn("Download resume hash I/O error ($fileName): ${e.javaClass.simpleName}")
                                return mapOf("ok" to false, "code" to "IO_ERROR", "fileName" to fileName)
                            } ?: run {
                                token.detachAndDisconnect()
                                return mapOf("ok" to false, "code" to "CANCELLED", "fileName" to fileName)
                            }
                            if (hashed != resumeOffset) {
                                token.detachAndDisconnect()
                                LocalModelImporter.safeDeleteIfNotSymlink(createdPart, modelsDir, boundaryDir)
                                resumeOffset = 0L
                                downloadedBytes = 0L
                                knownTotalBytes = expectedBytes.takeIf { it > 0L } ?: -1L
                                totalBytes = knownTotalBytes
                                magicVerified = false
                                continue
                            }
                        }

                        val initialRatio = if (totalBytes > 0L) {
                            downloadedBytes.toDouble() / totalBytes
                        } else {
                            0.0
                        }
                        emit(
                            state = "downloading",
                            progress = initialRatio,
                            emittedDownloaded = downloadedBytes,
                            emittedTotal = totalBytes,
                            bytesPerSecond = 0L,
                        )

                        val magicBuf = ByteArray(magicLen)
                        var magicRead = 0
                        var lastEmitMs = clockMs()
                        var speedWindowStartMs = lastEmitMs
                        var speedWindowStartBytes = downloadedBytes
                        var smoothBytesPerSecond = 0L
                        var bytesReadThisSegment = 0L

                        val input = try {
                            conn.inputStream
                        } catch (e: IOException) {
                            token.detachAndDisconnect()
                            if (token.isCancelled()) {
                                return mapOf("ok" to false, "code" to "CANCELLED", "fileName" to fileName)
                            }
                            resumeOffset = try {
                                refreshResumablePart(createdPart)
                            } catch (_: IOException) {
                                return mapOf("ok" to false, "code" to "IO_ERROR", "fileName" to fileName)
                            }
                            downloadedBytes = resumeOffset
                            magicVerified = resumeOffset >= magicLen
                            logWarn("Download openStream error ($fileName, attempt=${attempt + 1}): ${e.javaClass.simpleName}")
                            transientError = "NETWORK_ERROR"
                            null
                        }

                        if (input != null) {
                            val channel = try {
                                val openOpts = if (appending) {
                                    arrayOf<OpenOption>(
                                        StandardOpenOption.CREATE,
                                        StandardOpenOption.WRITE,
                                        StandardOpenOption.APPEND,
                                        LinkOption.NOFOLLOW_LINKS,
                                    )
                                } else {
                                    arrayOf<OpenOption>(
                                        StandardOpenOption.CREATE,
                                        StandardOpenOption.WRITE,
                                        StandardOpenOption.TRUNCATE_EXISTING,
                                        LinkOption.NOFOLLOW_LINKS,
                                    )
                                }
                                FileChannel.open(createdPart.toPath(), *openOpts)
                            } catch (e: IOException) {
                                runCatching { input.close() }
                                token.detachAndDisconnect()
                                val errCode = if (Files.isSymbolicLink(createdPart.toPath())) {
                                    "SYMLINK_REJECTED"
                                } else {
                                    "IO_ERROR"
                                }
                                logWarn("Download local open error ($fileName): ${e.javaClass.simpleName}")
                                return mapOf("ok" to false, "code" to errCode, "fileName" to fileName)
                            }

                            var streamInterrupted = false
                            try {
                                input.use { inStream ->
                                    channel.use { fileChannel ->
                                        val outStream = Channels.newOutputStream(fileChannel)
                                        val buf = ByteArray(BUFFER_BYTES)
                                        while (true) {
                                            if (token.isCancelled()) {
                                                return mapOf("ok" to false, "code" to "CANCELLED", "fileName" to fileName)
                                            }
                                            val read = try {
                                                inStream.read(buf)
                                            } catch (e: IOException) {
                                                if (token.isCancelled()) {
                                                    return mapOf("ok" to false, "code" to "CANCELLED", "fileName" to fileName)
                                                }
                                                streamInterrupted = true
                                                logWarn("Download stream interrupted at $downloadedBytes B ($fileName, attempt=${attempt + 1}): ${e.javaClass.simpleName}")
                                                break
                                            }
                                            if (read <= 0) break

                                            if (expectedSegmentBytes > 0L && bytesReadThisSegment + read > expectedSegmentBytes) {
                                                return mapOf("ok" to false, "code" to "INVALID_RANGE", "fileName" to fileName)
                                            }
                                            if (downloadedBytes + read > maxDownloadBytes) {
                                                return mapOf("ok" to false, "code" to "FILE_TOO_LARGE", "fileName" to fileName)
                                            }
                                            if (bytesSinceSpaceCheck + read >= SPACE_CHECK_INTERVAL_BYTES) {
                                                if (freeSpaceProvider(modelsDir) < MIN_DOWNLOAD_HEADROOM_BYTES) {
                                                    return mapOf("ok" to false, "code" to "INSUFFICIENT_STORAGE", "fileName" to fileName)
                                                }
                                                bytesSinceSpaceCheck = (bytesSinceSpaceCheck + read) % SPACE_CHECK_INTERVAL_BYTES
                                            } else {
                                                bytesSinceSpaceCheck += read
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

                                            try {
                                                outStream.write(buf, 0, read)
                                            } catch (e: IOException) {
                                                logWarn("Download local write error ($fileName): ${e.javaClass.simpleName}")
                                                return mapOf("ok" to false, "code" to "IO_ERROR", "fileName" to fileName)
                                            }
                                            digest.update(buf, 0, read)
                                            downloadedBytes += read
                                            bytesReadThisSegment += read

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
                                        try {
                                            outStream.flush()
                                            fileChannel.force(true)
                                        } catch (e: IOException) {
                                            logWarn("Download local flush error ($fileName): ${e.javaClass.simpleName}")
                                            return mapOf("ok" to false, "code" to "IO_ERROR", "fileName" to fileName)
                                        }
                                    }
                                }
                            } finally {
                                token.detachAndDisconnect()
                            }

                            if (token.isCancelled()) {
                                return mapOf("ok" to false, "code" to "CANCELLED", "fileName" to fileName)
                            }
                            if (streamInterrupted) {
                                resumeOffset = try {
                                    refreshResumablePart(createdPart)
                                } catch (e: IOException) {
                                    logWarn("Download local part stat error ($fileName): ${e.javaClass.simpleName}")
                                    return mapOf("ok" to false, "code" to "IO_ERROR", "fileName" to fileName)
                                }
                                downloadedBytes = resumeOffset
                                magicVerified = resumeOffset >= magicLen
                                transientError = "NETWORK_ERROR"
                            } else if (expectedSegmentBytes > 0L && bytesReadThisSegment < expectedSegmentBytes) {
                                resumeOffset = try {
                                    refreshResumablePart(createdPart)
                                } catch (e: IOException) {
                                    logWarn("Download local part stat error ($fileName): ${e.javaClass.simpleName}")
                                    return mapOf("ok" to false, "code" to "IO_ERROR", "fileName" to fileName)
                                }
                                downloadedBytes = resumeOffset
                                magicVerified = resumeOffset >= magicLen
                                logWarn("Download truncated segment $bytesReadThisSegment/$expectedSegmentBytes ($fileName, attempt=${attempt + 1})")
                                transientError = "NETWORK_ERROR"
                            } else if (totalBytes > 0L && downloadedBytes < totalBytes) {
                                resumeOffset = try {
                                    refreshResumablePart(createdPart)
                                } catch (e: IOException) {
                                    logWarn("Download local part stat error ($fileName): ${e.javaClass.simpleName}")
                                    return mapOf("ok" to false, "code" to "IO_ERROR", "fileName" to fileName)
                                }
                                downloadedBytes = resumeOffset
                                magicVerified = resumeOffset >= magicLen
                                // Only valid 206 partial segments making forward progress may continue without
                                // consuming retry budget, capped by MAX_RANGE_CHUNKS. Short 200 OK reads are
                                // truncations and must consume finite MAX_RESUME_RETRIES.
                                if (appending && bytesReadThisSegment > 0L && rangeChunks < MAX_RANGE_CHUNKS) {
                                    rangeChunks++
                                    continue
                                }
                                logWarn("Download short response at $downloadedBytes/$totalBytes ($fileName, appending=$appending, chunks=$rangeChunks)")
                                transientError = "NETWORK_ERROR"
                            } else {
                                if (!magicVerified) {
                                    logWarn("Download bad magic ($fileName, downloaded=$downloadedBytes)")
                                    return mapOf("ok" to false, "code" to "BAD_MAGIC", "fileName" to fileName)
                                }
                                emit(
                                    state = "verifying",
                                    progress = 0.0,
                                    emittedDownloaded = downloadedBytes,
                                    emittedTotal = if (totalBytes > 0L) totalBytes else downloadedBytes,
                                    bytesPerSecond = 0L,
                                )
                                actualSha256 = bytesToLowerHex(digest.digest())
                                logWarn("Download stream complete: file=$fileName bytes=$downloadedBytes/$totalBytes sha12=${actualSha256.take(12)}")
                                break
                            }
                        }
                    }
                }

                if (attempt < MAX_RESUME_RETRIES && !token.isCancelled()) {
                    attempt++
                    val delayMs = 1_000L * attempt
                    try {
                        if (sleepMs != null) {
                            sleepMs.invoke(delayMs)
                        } else {
                            token.awaitBackoff(delayMs)
                        }
                    } catch (_: InterruptedException) {
                        Thread.currentThread().interrupt()
                        if (token.isCancelled()) {
                            return mapOf("ok" to false, "code" to "CANCELLED", "fileName" to fileName)
                        }
                        keepPartForResume = createdPart.isFile && createdPart.length() > 0L
                        return mapOf("ok" to false, "code" to transientError, "fileName" to fileName)
                    }
                    if (token.isCancelled()) {
                        return mapOf("ok" to false, "code" to "CANCELLED", "fileName" to fileName)
                    }
                    continue
                }
                if (token.isCancelled()) {
                    return mapOf("ok" to false, "code" to "CANCELLED", "fileName" to fileName)
                }
                keepPartForResume = createdPart.isFile && createdPart.length() > 0L
                return mapOf("ok" to false, "code" to transientError, "fileName" to fileName)
            }

            if (token.isCancelled()) {
                return mapOf("ok" to false, "code" to "CANCELLED", "fileName" to fileName)
            }
            if (!magicVerified) {
                return mapOf("ok" to false, "code" to "BAD_MAGIC", "fileName" to fileName)
            }
            if (actualSha256 != expectedSha256) {
                logWarn("Download SHA-256 mismatch ($fileName): actual12=${actualSha256?.take(12)} expected12=${expectedSha256.take(12)}")
                return mapOf("ok" to false, "code" to "SHA256_MISMATCH", "fileName" to fileName)
            }

            beforeCommitHook?.invoke(token)

            if (!isPartFileSafe(createdPart)) {
                return mapOf("ok" to false, "code" to "SYMLINK_REJECTED", "fileName" to fileName)
            }

            if (isBbpack) {
                logWarn("Install start (.bbpack): file=$fileName size=${createdPart.length()}")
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
                        deviceNativeFp16 = deviceNativeFp16,
                        devicePhysicalVtcmMb = devicePhysicalVtcmMb,
                        alreadyDownloaded = true,
                        pruneSupersededPackIds = pruneSupersededPackIds,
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
                logWarn("Install done (.bbpack): file=$fileName ok=${installRes.ok} code=${installRes.code} packId=${installRes.packId}")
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
                    "replacedPackIds" to installRes.replacedPackIds,
                )
            } else {
                val moveError = synchronized(commitLock) {
                    when {
                        token.isCancelled() -> "CANCELLED"
                        !isPartFileSafe(createdPart) || Files.isSymbolicLink(targetFile.toPath()) -> "SYMLINK_REJECTED"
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
        } catch (e: IOException) {
            val code = if (token.isCancelled()) "CANCELLED" else "IO_ERROR"
            logWarn("Download local I/O error ($fileName): ${e.javaClass.simpleName}")
            mapOf("ok" to false, "code" to code, "fileName" to fileName)
        } catch (e: Exception) {
            val code = if (token.isCancelled()) "CANCELLED" else "INTERNAL_ERROR"
            keepPartForResume = false
            logWarn("Download internal error ($fileName): ${e.javaClass.simpleName}")
            mapOf("ok" to false, "code" to code, "fileName" to fileName)
        } finally {
            try {
                token.detachAndDisconnect()
                val pf = partFile
                // Atomically seal token and decide final cancel/retention state under commitLock
                // so a concurrent cancel() cannot slip in between retention decision and release.
                val (finalCancelled, shouldKeepPart) = synchronized(commitLock) {
                    token.sealTerminal()
                    val wasCancelled = token.isCancelled()
                    wasCancelled to (keepPartForResume && !wasCancelled && !committed)
                }
                if (!shouldKeepPart && (isBbpack || !committed) && pf != null && !LocalModelImporter.hasSymlinkInChain(modelsDir, boundaryDir)) {
                    LocalModelImporter.safeDeleteIfNotSymlink(pf, modelsDir, boundaryDir)
                }
                if (!committed && !terminalEmitted) {
                    val ratio = if (totalBytes > 0L) downloadedBytes.toDouble() / totalBytes else 0.0
                    emit(if (finalCancelled) "cancelled" else "failed", ratio)
                }
            } finally {
                if (shouldReleaseTokenOnExit) {
                    releaseDownloadToken(token)
                }
            }
        }
    }
}
