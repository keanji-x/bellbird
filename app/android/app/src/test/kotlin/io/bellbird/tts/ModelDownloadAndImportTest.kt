package io.bellbird.tts

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.ByteArrayInputStream
import java.io.File
import java.io.InputStream
import java.net.HttpURLConnection
import java.net.URL
import java.nio.file.Files
import java.security.MessageDigest
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit

class ModelDownloadAndImportTest {

    @get:Rule
    val tempFolder = TemporaryFolder()

    private fun sha256Hex(bytes: ByteArray): String {
        val digest = MessageDigest.getInstance("SHA-256").digest(bytes)
        return digest.joinToString("") { "%02x".format(it) }
    }

    private fun validQttsBytes(payload: String = "sample-payload"): ByteArray =
        ("QTTS0001$payload").toByteArray(Charsets.US_ASCII)

    private class FakeHttpURLConnection(
        url: URL,
        private val code: Int,
        private val body: ByteArray = ByteArray(0),
        private val headers: Map<String, String> = emptyMap(),
        private val customStream: InputStream? = null,
        private val declaredLength: Long = body.size.toLong(),
        private val onDisconnect: () -> Unit = {},
    ) : HttpURLConnection(url) {
        var disconnected = false

        override fun connect() {}

        override fun disconnect() {
            disconnected = true
            onDisconnect()
        }

        override fun usingProxy(): Boolean = false

        override fun getResponseCode(): Int = code

        override fun getContentLengthLong(): Long = declaredLength

        override fun getHeaderField(name: String?): String? =
            headers.entries.firstOrNull { it.key.equals(name, ignoreCase = true) }?.value

        override fun getInputStream(): InputStream = customStream ?: ByteArrayInputStream(body)
    }

    @Test
    fun localImporterCommitsValidQttsAtomically() {
        val modelsDir = tempFolder.newFolder("models")
        val bytes = validQttsBytes("hello-world")
        val result = LocalModelImporter.importStream(
            input = ByteArrayInputStream(bytes),
            rawFileName = "voxcpm2.qtts",
            modelsDir = modelsDir,
        )

        assertEquals(true, result["ok"])
        assertEquals("voxcpm2.qtts", result["fileName"])
        assertEquals(bytes.size.toLong(), result["sizeBytes"])
        val committed = File(modelsDir, "voxcpm2.qtts")
        assertTrue(committed.isFile)
        assertArrayEquals(bytes, committed.readBytes())
        assertFalse(File(modelsDir, "voxcpm2.qtts.import.tmp").exists())

        val listed = LocalModelImporter.listInstalledModels(modelsDir)
        assertEquals(1, listed.size)
        assertEquals("voxcpm2.qtts", listed[0]["fileName"])
        assertEquals(bytes.size.toLong(), listed[0]["sizeBytes"])
    }

    @Test
    fun localImporterRejectsBadMagicAndDeletesTempFile() {
        val modelsDir = tempFolder.newFolder("models_bad")
        val result = LocalModelImporter.importStream(
            input = ByteArrayInputStream("NOTQTTS!payload".toByteArray(Charsets.US_ASCII)),
            rawFileName = "broken.qtts",
            modelsDir = modelsDir,
        )

        assertEquals(false, result["ok"])
        assertEquals("BAD_MAGIC", result["errorCode"])
        assertFalse(File(modelsDir, "broken.qtts").exists())
        assertFalse(File(modelsDir, "broken.qtts.import.tmp").exists())
    }

    @Test
    fun localImporterRejectsShortStream() {
        val modelsDir = tempFolder.newFolder("models_short")
        val result = LocalModelImporter.importStream(
            input = ByteArrayInputStream("QTTS00".toByteArray(Charsets.US_ASCII)),
            rawFileName = "short.qtts",
            modelsDir = modelsDir,
        )

        assertEquals(false, result["ok"])
        assertEquals("BAD_MAGIC", result["errorCode"])
        assertFalse(File(modelsDir, "short.qtts").exists())
    }

    @Test
    fun localImporterRejectsUnsafeFilenameAndNonQtts() {
        val modelsDir = tempFolder.newFolder("models_unsafe")
        val bytes = validQttsBytes()
        for (badName in listOf("../escape.qtts", "dir/model.qtts", ".hidden.qtts", "model.apk", "")) {
            val res = LocalModelImporter.importStream(
                input = ByteArrayInputStream(bytes),
                rawFileName = badName,
                modelsDir = modelsDir,
            )
            assertEquals("Expected failure for $badName", false, res["ok"])
            assertEquals("INVALID_FILENAME", res["errorCode"])
        }
    }

    @Test
    fun localImporterRejectsExistingSymlinkTarget() {
        val modelsDir = tempFolder.newFolder("models_sym")
        val outside = tempFolder.newFile("outside.qtts")
        outside.writeText("original")
        val link = File(modelsDir, "sym.qtts")
        Files.createSymbolicLink(link.toPath(), outside.toPath())

        val result = LocalModelImporter.importStream(
            input = ByteArrayInputStream(validQttsBytes("overwrite")),
            rawFileName = "sym.qtts",
            modelsDir = modelsDir,
        )

        assertEquals(false, result["ok"])
        assertEquals("SYMLINK_REJECTED", result["errorCode"])
        assertEquals("original", outside.readText())
        assertFalse(File(modelsDir, "sym.qtts.import.tmp").exists())
    }

    @Test
    fun downloadPreconditionsRejectApkInvalidUrlAndBadSha256() {
        val modelsDir = tempFolder.newFolder("dl_pre")
        val manager = ModelDownloadManager()
        val validUrl = "https://github.com/keanji-x/bellbird/releases/download/model-v1/model.qtts"
        val apkUrl = "https://github.com/keanji-x/bellbird/releases/download/model-v1/bellbird-model-v1-sd8elite-v79.apk"
        val validSha = sha256Hex(validQttsBytes())

        val apkRes = manager.downloadQtts(
            url = apkUrl,
            fileName = "bellbird-model-v1-sd8elite-v79.apk",
            expectedSha256 = validSha,
            modelsDir = modelsDir,
        ) {}
        assertEquals(false, apkRes["ok"])
        assertEquals("UNSUPPORTED_FORMAT", apkRes["code"])

        val badUrlRes = manager.downloadQtts(
            url = "https://evil.example.com/model.qtts",
            fileName = "model.qtts",
            expectedSha256 = validSha,
            modelsDir = modelsDir,
        ) {}
        assertEquals(false, badUrlRes["ok"])
        assertEquals("INVALID_URL", badUrlRes["code"])

        val badShaRes = manager.downloadQtts(
            url = validUrl,
            fileName = "model.qtts",
            expectedSha256 = validSha.uppercase(),
            modelsDir = modelsDir,
        ) {}
        assertEquals(false, badShaRes["ok"])
        assertEquals("INVALID_SHA256", badShaRes["code"])

        val badNameRes = manager.downloadQtts(
            url = validUrl,
            fileName = "../evil.qtts",
            expectedSha256 = validSha,
            modelsDir = modelsDir,
        ) {}
        assertEquals(false, badNameRes["ok"])
        assertEquals("INVALID_FILENAME", badNameRes["code"])
    }

    @Test
    fun redirectValidatorRejectsDowngradeAndDisallowedHosts() {
        val base = "https://github.com/keanji-x/bellbird/releases/download/model-v1/model.qtts"
        assertNotNull(
            ModelDownloadManager.resolveValidatedRedirect(
                base,
                "https://objects.githubusercontent.com/asset/model.qtts",
                ::isAllowedDownloadRedirectUrl,
            ),
        )
        assertNull(
            ModelDownloadManager.resolveValidatedRedirect(
                base,
                "http://objects.githubusercontent.com/asset/model.qtts",
                ::isAllowedDownloadRedirectUrl,
            ),
        )
        assertNull(
            ModelDownloadManager.resolveValidatedRedirect(
                base,
                "https://evil.example.com/asset/model.qtts",
                ::isAllowedDownloadRedirectUrl,
            ),
        )
        assertNull(
            ModelDownloadManager.resolveValidatedRedirect(
                base,
                "  ",
                ::isAllowedDownloadRedirectUrl,
            ),
        )
    }

    @Test
    fun fetchCatalogEnforcesSizeCapAndIntlFallback() {
        val validJson = """{"schemaVersion":1,"updatedAt":"2026-12-20","models":[]}"""
        val oversized = "a".repeat(ModelDownloadManager.MAX_CATALOG_BYTES + 1)

        val fallbackUrls = mutableListOf<String>()
        val fallbackManager = ModelDownloadManager(
            connectionOpener = { url ->
                fallbackUrls.add(url.toString())
                if (url.host == "huggingface.co") {
                    FakeHttpURLConnection(url, code = 503)
                } else {
                    FakeHttpURLConnection(url, code = 200, body = validJson.toByteArray(Charsets.UTF_8))
                }
            },
        )
        assertEquals(validJson, fallbackManager.fetchCatalogJson("intl"))
        assertEquals(listOf(HUGGINGFACE_MANIFEST_URL, GITHUB_PAGES_MANIFEST_URL), fallbackUrls)

        val capManager = ModelDownloadManager(
            connectionOpener = { url ->
                FakeHttpURLConnection(
                    url,
                    code = 200,
                    body = oversized.toByteArray(Charsets.UTF_8),
                    declaredLength = -1L,
                )
            },
        )
        assertNull(capManager.fetchCatalogJson("cn"))
        assertNull(capManager.fetchCatalogJson("unknown"))
    }

    @Test
    fun downloadSucceedsAcrossAllowedRedirectAndRejectsHashMismatch() {
        val modelsDir = tempFolder.newFolder("dl_ok")
        val bytes = validQttsBytes("verified-model")
        val expectedSha = sha256Hex(bytes)
        val events = mutableListOf<Map<String, Any?>>()
        var time = 0L

        val manager = ModelDownloadManager(
            connectionOpener = { url ->
                if (url.host == "github.com") {
                    FakeHttpURLConnection(
                        url,
                        code = 302,
                        headers = mapOf("Location" to "https://objects.githubusercontent.com/pkg/model.qtts"),
                    )
                } else {
                    FakeHttpURLConnection(url, code = 200, body = bytes)
                }
            },
            clockMs = { time.also { time += 200L } },
        )

        val okRes = manager.downloadQtts(
            url = "https://github.com/keanji-x/bellbird/releases/download/model-v1/model.qtts",
            fileName = "voxcpm2.qtts",
            expectedSha256 = expectedSha,
            modelsDir = modelsDir,
        ) { events.add(it) }

        assertEquals(true, okRes["ok"])
        assertEquals("OK", okRes["code"])
        assertArrayEquals(bytes, File(modelsDir, "voxcpm2.qtts").readBytes())
        assertFalse(File(modelsDir, "voxcpm2.qtts.part").exists())
        assertEquals("completed", events.last()["state"])

        val mismatchRes = manager.downloadQtts(
            url = "https://github.com/keanji-x/bellbird/releases/download/model-v1/model.qtts",
            fileName = "badhash.qtts",
            expectedSha256 = "0".repeat(64),
            modelsDir = modelsDir,
        ) {}
        assertEquals(false, mismatchRes["ok"])
        assertEquals("SHA256_MISMATCH", mismatchRes["code"])
        assertFalse(File(modelsDir, "badhash.qtts").exists())
        assertFalse(File(modelsDir, "badhash.qtts.part").exists())
    }

    @Test
    fun downloadEnforcesSingleFlightAndCancelDeletesPartFile() {
        val modelsDir = tempFolder.newFolder("dl_cancel")
        val bytes = validQttsBytes("streaming-data")
        val expectedSha = sha256Hex(bytes)
        val started = CountDownLatch(1)
        val allowFinish = CountDownLatch(1)
        val blockingStream = object : InputStream() {
            private var pos = 0
            override fun read(): Int {
                if (pos == 0) {
                    started.countDown()
                    allowFinish.await(5, TimeUnit.SECONDS)
                }
                return if (pos < bytes.size) bytes[pos++].toInt() and 0xFF else -1
            }

            override fun read(b: ByteArray, off: Int, len: Int): Int {
                if (pos == 0) {
                    started.countDown()
                    allowFinish.await(5, TimeUnit.SECONDS)
                }
                if (pos >= bytes.size) return -1
                val count = minOf(len, bytes.size - pos)
                System.arraycopy(bytes, pos, b, off, count)
                pos += count
                return count
            }
        }

        val manager = ModelDownloadManager(
            connectionOpener = { url ->
                FakeHttpURLConnection(
                    url,
                    code = 200,
                    body = bytes,
                    customStream = blockingStream,
                    onDisconnect = { allowFinish.countDown() },
                )
            },
        )

        val exec = Executors.newSingleThreadExecutor()
        try {
            val future = exec.submit<Map<String, Any?>> {
                manager.downloadQtts(
                    url = "https://github.com/keanji-x/bellbird/releases/download/model-v1/model.qtts",
                    fileName = "cancel.qtts",
                    expectedSha256 = expectedSha,
                    modelsDir = modelsDir,
                ) {}
            }
            assertTrue(started.await(5, TimeUnit.SECONDS))
            assertTrue(manager.isDownloading())

            val busyRes = manager.downloadQtts(
                url = "https://github.com/keanji-x/bellbird/releases/download/model-v1/model.qtts",
                fileName = "other.qtts",
                expectedSha256 = expectedSha,
                modelsDir = modelsDir,
            ) {}
            assertEquals(false, busyRes["ok"])
            assertEquals("BUSY", busyRes["code"])

            manager.cancel()
            val cancelRes = future.get(5, TimeUnit.SECONDS)
            assertEquals(false, cancelRes["ok"])
            assertEquals("CANCELLED", cancelRes["code"])
            assertFalse(manager.isDownloading())
            assertFalse(File(modelsDir, "cancel.qtts").exists())
            assertFalse(File(modelsDir, "cancel.qtts.part").exists())
        } finally {
            allowFinish.countDown()
            exec.shutdownNow()
        }
    }

    @Test
    fun cancelBeforeStartTokenAbortsBeforeCreatingFilesOrConnecting() {
        val modelsDir = tempFolder.newFolder("dl_pre_cancel")
        var connectCalled = false
        val manager = ModelDownloadManager(
            connectionOpener = { url ->
                connectCalled = true
                FakeHttpURLConnection(url, code = 200, body = validQttsBytes())
            },
        )
        val token = manager.acquireDownloadToken()
        assertNotNull(token)
        manager.cancel()

        val res = manager.downloadQtts(
            url = "https://github.com/keanji-x/bellbird/releases/download/model-v1/model.qtts",
            fileName = "never.qtts",
            expectedSha256 = sha256Hex(validQttsBytes()),
            modelsDir = modelsDir,
            preAcquiredToken = token,
        ) {}

        assertEquals(false, res["ok"])
        assertEquals("CANCELLED", res["code"])
        assertFalse(connectCalled)
        assertFalse(manager.isDownloading())
        assertTrue(modelsDir.listFiles().isNullOrEmpty())
    }

    @Test
    fun cancelJustBeforeCommitAbortsUnderCommitLockAndDeletesPartFile() {
        val modelsDir = tempFolder.newFolder("dl_commit_cancel")
        val bytes = validQttsBytes("commit-race")
        val manager = ModelDownloadManager(
            connectionOpener = { url ->
                FakeHttpURLConnection(url, code = 200, body = bytes)
            },
        )

        val res = manager.downloadQtts(
            url = "https://github.com/keanji-x/bellbird/releases/download/model-v1/model.qtts",
            fileName = "race.qtts",
            expectedSha256 = sha256Hex(bytes),
            modelsDir = modelsDir,
            beforeCommitHook = { token -> token.cancel() },
        ) {}

        assertEquals(false, res["ok"])
        assertEquals("CANCELLED", res["code"])
        assertFalse(File(modelsDir, "race.qtts").exists())
        assertTrue(modelsDir.listFiles().isNullOrEmpty())
    }

    @Test
    fun symlinkModelsDirIsRejectedWithoutDeletingExternalFiles() {
        val root = tempFolder.newFolder("sym_root")
        val externalDir = File(root, "external").apply { mkdirs() }
        val precious = File(externalDir, "keep.qtts").apply { writeBytes(validQttsBytes("keep")) }
        val symlinkDir = File(root, "models")
        Files.createSymbolicLink(symlinkDir.toPath(), externalDir.toPath())

        val manager = ModelDownloadManager(
            connectionOpener = { url ->
                FakeHttpURLConnection(url, code = 200, body = validQttsBytes("new"))
            },
        )
        val dlRes = manager.downloadQtts(
            url = "https://github.com/keanji-x/bellbird/releases/download/model-v1/model.qtts",
            fileName = "keep.qtts",
            expectedSha256 = sha256Hex(validQttsBytes("new")),
            modelsDir = symlinkDir,
            boundaryDir = root,
        ) {}
        assertEquals(false, dlRes["ok"])
        assertEquals("SYMLINK_REJECTED", dlRes["code"])
        assertTrue(precious.exists())
        assertArrayEquals(validQttsBytes("keep"), precious.readBytes())

        val importRes = LocalModelImporter.importStream(
            input = ByteArrayInputStream(validQttsBytes("new")),
            rawFileName = "keep.qtts",
            modelsDir = symlinkDir,
            boundaryDir = root,
        )
        assertEquals(false, importRes["ok"])
        assertEquals("SYMLINK_REJECTED", importRes["errorCode"])
        assertTrue(precious.exists())
        assertArrayEquals(validQttsBytes("keep"), precious.readBytes())
    }

    @Test
    fun sequentialImportsAllocateUniqueTempFilesAndRejectConcurrentBusy() {
        val modelsDir = tempFolder.newFolder("uniq_tmp")
        val tempNames = mutableListOf<String>()
        val bytes = validQttsBytes("unique")

        repeat(2) { idx ->
            val res = LocalModelImporter.importStream(
                input = ByteArrayInputStream(bytes),
                rawFileName = "m$idx.qtts",
                modelsDir = modelsDir,
                onTempFileCreated = { tempNames.add(it.name) },
            )
            assertEquals(true, res["ok"])
        }
        assertEquals(2, tempNames.toSet().size)
        assertTrue(tempNames.all { it.endsWith(".import.tmp") && it != "m0.qtts.import.tmp" })

        val started = CountDownLatch(1)
        val release = CountDownLatch(1)
        val slowStream = object : InputStream() {
            private var pos = 0
            override fun read(): Int {
                if (pos == 0) {
                    started.countDown()
                    release.await(5, TimeUnit.SECONDS)
                }
                return if (pos < bytes.size) bytes[pos++].toInt() and 0xFF else -1
            }

            override fun read(b: ByteArray, off: Int, len: Int): Int {
                if (pos == 0) {
                    started.countDown()
                    release.await(5, TimeUnit.SECONDS)
                }
                if (pos >= bytes.size) return -1
                val n = minOf(len, bytes.size - pos)
                System.arraycopy(bytes, pos, b, off, n)
                pos += n
                return n
            }
        }
        val exec = Executors.newSingleThreadExecutor()
        try {
            val first = exec.submit<Map<String, Any?>> {
                LocalModelImporter.importStream(slowStream, "slow.qtts", modelsDir)
            }
            assertTrue(started.await(5, TimeUnit.SECONDS))
            val second = LocalModelImporter.importStream(
                ByteArrayInputStream(bytes),
                "other.qtts",
                modelsDir,
            )
            assertEquals(false, second["ok"])
            assertEquals("BUSY", second["errorCode"])
            release.countDown()
            assertEquals(true, first.get(5, TimeUnit.SECONDS)["ok"])
        } finally {
            release.countDown()
            exec.shutdownNow()
        }

        // Strict atomicMove returns false cleanly when source does not exist.
        assertFalse(
            LocalModelImporter.atomicReplace(
                File(modelsDir, "missing.tmp"),
                File(modelsDir, "target.qtts"),
            ),
        )
    }

    @Test
    fun selectLocalModelValidatorChecksFilenameExistenceAndSymlinks() {
        val root = tempFolder.newFolder("select_root")
        val modelsDir = File(root, "models").apply { mkdirs() }
        File(modelsDir, "valid.qtts").writeBytes(validQttsBytes())
        val outside = File(root, "outside.qtts").apply { writeBytes(validQttsBytes()) }
        Files.createSymbolicLink(File(modelsDir, "sym.qtts").toPath(), outside.toPath())

        assertNull(LocalModelImporter.isValidInstalledModelFile(modelsDir, "valid.qtts", root))
        assertEquals(
            "NOT_FOUND",
            LocalModelImporter.isValidInstalledModelFile(modelsDir, "missing.qtts", root),
        )
        assertEquals(
            "INVALID_FILENAME",
            LocalModelImporter.isValidInstalledModelFile(modelsDir, "../escape.qtts", root),
        )
        assertEquals(
            "INVALID_FILENAME",
            LocalModelImporter.isValidInstalledModelFile(modelsDir, "pack.apk", root),
        )
        assertEquals(
            "SYMLINK_REJECTED",
            LocalModelImporter.isValidInstalledModelFile(modelsDir, "sym.qtts", root),
        )
    }

    @Test
    fun prioritizeExplicitLocalModelPromotesSelectedBbpackOrQttsWhileKeepingFallbacks() {
        val sources = listOf(
            ModelSourceBundle(ModelSourceTier.LOCAL_APK, "apk", listOf("bundled.qtts"), true, "a", "local_apk"),
            ModelSourceBundle(ModelSourceTier.PRIVATE_FILES_DIR, "bbpack", listOf("model.qtts"), true, "b", "bbpack:vox_v79:sig1"),
            ModelSourceBundle(ModelSourceTier.PRIVATE_FILES_DIR, "priv", listOf("custom.qtts"), false, "c", "private_files"),
        )
        // Unset or missing preference preserves default tier order.
        assertEquals(listOf("local_apk", "bbpack:vox_v79:sig1", "private_files"), prioritizeExplicitLocalModel(sources, null).map { it.sourceKey })
        assertEquals(listOf("local_apk", "bbpack:vox_v79:sig1", "private_files"), prioritizeExplicitLocalModel(sources, "missing.qtts").map { it.sourceKey })
        // Explicit existing local bare .qtts moves private_files first while preserving fallbacks.
        assertEquals(listOf("private_files", "local_apk", "bbpack:vox_v79:sig1"), prioritizeExplicitLocalModel(sources, "custom.qtts").map { it.sourceKey })
        // Explicit existing .bbpack moves that pack first without shadowing bare .qtts.
        assertEquals(listOf("bbpack:vox_v79:sig1", "local_apk", "private_files"), prioritizeExplicitLocalModel(sources, "vox_v79").map { it.sourceKey })
    }

    @Test
    fun cancelWithExpectedTokenDoesNotCancelDifferentOwnerDownload() {
        val manager = ModelDownloadManager()
        val foreignToken = ModelDownloadManager.CancelToken()
        val ownedToken = manager.acquireDownloadToken()
        assertNotNull(ownedToken)
        try {
            // Foreign Activity token cannot cancel owned download.
            assertFalse(manager.cancel(foreignToken))
            assertFalse(ownedToken!!.isCancelled())
            // Matching owner token cancels cleanly.
            assertTrue(manager.cancel(ownedToken))
            assertTrue(ownedToken.isCancelled())
        } finally {
            manager.releaseDownloadToken(ownedToken!!)
        }
    }

    @Test
    fun downloadReportsSpeedTelemetryVerifyingStageAndOptionalCompleted() {
        val modelsDir = tempFolder.newFolder("dl_telemetry")
        val payload = validQttsBytes("A".repeat(200_000))
        val expectedSha = sha256Hex(payload)
        var timeMs = 0L
        val events = mutableListOf<Map<String, Any?>>()

        val manager = ModelDownloadManager(
            connectionOpener = { url ->
                FakeHttpURLConnection(
                    url,
                    code = 200,
                    body = payload,
                    declaredLength = payload.size.toLong(),
                )
            },
            clockMs = { timeMs.also { timeMs += 200L } },
        )

        val res = manager.downloadModel(
            url = "https://github.com/keanji-x/bellbird/releases/download/model-v1/model.qtts",
            fileName = "speed.qtts",
            expectedSha256 = expectedSha,
            modelsDir = modelsDir,
            emitCompletedOnFinish = true,
        ) { events.add(it) }

        assertEquals(true, res["ok"])
        val downloadingEvents = events.filter { it["state"] == "downloading" }
        assertTrue(downloadingEvents.size >= 2)
        assertTrue(
            "Expected positive speed telemetry on throttled download emits",
            downloadingEvents.drop(1).all { (it["bytesPerSecond"] as Long) > 0L },
        )
        for (i in 1 until downloadingEvents.size) {
            assertTrue(
                (downloadingEvents[i]["downloadedBytes"] as Long) >=
                    (downloadingEvents[i - 1]["downloadedBytes"] as Long),
            )
        }
        val verifyingIdx = events.indexOfFirst { it["state"] == "verifying" }
        assertTrue(verifyingIdx > events.indexOfLast { it["state"] == "downloading" })
        assertEquals(0.0, events[verifyingIdx]["progress"] as Double, 1e-9)
        assertEquals(0L, events[verifyingIdx]["bytesPerSecond"] as Long)
        assertEquals("completed", events.last()["state"])

        val eventsNoComplete = mutableListOf<Map<String, Any?>>()
        val resNoComplete = manager.downloadModel(
            url = "https://github.com/keanji-x/bellbird/releases/download/model-v1/model.qtts",
            fileName = "speed2.qtts",
            expectedSha256 = expectedSha,
            modelsDir = modelsDir,
            emitCompletedOnFinish = false,
        ) { eventsNoComplete.add(it) }
        assertEquals(true, resNoComplete["ok"])
        assertTrue(eventsNoComplete.any { it["state"] == "verifying" })
        assertFalse(eventsNoComplete.any { it["state"] == "completed" })
    }

    @Test
    fun cancelAfterMarkCommittedReturnsFalseAndPreservesCommittedState() {
        val manager = ModelDownloadManager()
        val token = manager.acquireDownloadToken()
        assertNotNull(token)
        try {
            token!!.markCommitted()
            assertTrue(token.isCommitted())
            assertFalse(token.cancel())
            assertFalse(token.isCancelled())
            assertFalse(manager.cancel(token))
            assertFalse(token.isCancelled())
        } finally {
            manager.releaseDownloadToken(token!!)
        }

        // Verify requestId is propagated onto emitted download events.
        val modelsDir = tempFolder.newFolder("dl_req_id")
        val payload = validQttsBytes("request-id-check")
        val events = mutableListOf<Map<String, Any?>>()
        val dlManager = ModelDownloadManager(
            connectionOpener = { url ->
                FakeHttpURLConnection(url, code = 200, body = payload)
            },
        )
        val res = dlManager.downloadModel(
            url = "https://github.com/keanji-x/bellbird/releases/download/model-v1/model.qtts",
            fileName = "reqid.qtts",
            expectedSha256 = sha256Hex(payload),
            modelsDir = modelsDir,
            requestId = 42,
        ) { events.add(it) }
        assertEquals(true, res["ok"])
        assertTrue(events.isNotEmpty())
        assertTrue(events.all { it["requestId"] == 42 })
    }
}
