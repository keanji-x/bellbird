package io.bellbird.tts

import io.bellbird.tts.channels.pickLocalImportActivationTarget
import io.bellbird.tts.engine.ModelSourceBundle
import io.bellbird.tts.engine.ModelSourceTier
import io.bellbird.tts.engine.prioritizeExplicitLocalModel
import io.bellbird.tts.channels.coordinatePostDownloadActivation
import io.bellbird.tts.channels.normalizeForcedActivationOutcome
import io.bellbird.tts.channels.parseBbpackPackIdFromSourceKey
import io.bellbird.tts.channels.resolveDrainRollbackPreferredLocalModel
import io.bellbird.tts.channels.resolveMigratedPreferredLocalModel
import io.bellbird.tts.channels.shouldActivateDownloadedModel
import io.bellbird.tts.speech.ModelSwitchCoordinator
import io.bellbird.tts.packaging.ActiveDownloadTracker
import io.bellbird.tts.packaging.BbpackInstaller
import io.bellbird.tts.packaging.GITHUB_PAGES_MANIFEST_URL
import io.bellbird.tts.packaging.HUGGINGFACE_MANIFEST_URL
import io.bellbird.tts.packaging.LocalModelImporter
import io.bellbird.tts.packaging.ModelDownloadManager
import io.bellbird.tts.packaging.isAllowedDownloadRedirectUrl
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
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

class ModelDownloadAndImportTest {

    @get:Rule
    val tempFolder = TemporaryFolder()

    private fun sha256Hex(bytes: ByteArray): String {
        val digest = MessageDigest.getInstance("SHA-256").digest(bytes)
        return digest.joinToString("") { "%02x".format(it) }
    }

    private fun validQttsBytes(payload: String = "sample-payload"): ByteArray {
        val rawPayload = payload.toByteArray(Charsets.US_ASCII)
        val body = if (rawPayload.size >= 2) {
            rawPayload.clone()
        } else {
            ByteArray(2).also { rawPayload.copyInto(it, 0) }
        }
        // Place valid minimal JSON object "{}" at meta_offset=128 while preserving caller payload uniqueness.
        if (body.size == 2) {
            body[0] = '{'.code.toByte()
            body[1] = '}'.code.toByte()
        }
        val fileBytes = ByteArray(BbpackInstaller.QTTS_HEADER_BYTES + body.size)
        val hdr = java.nio.ByteBuffer.wrap(fileBytes, 0, BbpackInstaller.QTTS_HEADER_BYTES)
            .order(java.nio.ByteOrder.LITTLE_ENDIAN)
        "QTTS0001".toByteArray(Charsets.US_ASCII).copyInto(fileBytes, 0)
        hdr.putInt(8, 1) // version = 1
        hdr.putInt(12, 0) // flags = 0
        for (i in 16 until 32) fileBytes[i] = 0x2A.toByte() // deterministic fingerprint
        hdr.putLong(32, BbpackInstaller.QTTS_HEADER_BYTES.toLong()) // meta_offset = 128
        hdr.putLong(40, body.size.toLong()) // meta_size >= 2
        val crc = java.util.zip.CRC32()
        crc.update(fileBytes, 0, 100)
        hdr.putInt(100, crc.value.toInt())
        body.copyInto(fileBytes, BbpackInstaller.QTTS_HEADER_BYTES)
        return fileBytes
    }

    private class FakeHttpURLConnection(
        url: URL,
        private val code: Int,
        private val body: ByteArray = ByteArray(0),
        private val headers: Map<String, String> = emptyMap(),
        private val customStream: InputStream? = null,
        private val declaredLength: Long = body.size.toLong(),
        private val onDisconnect: () -> Unit = {},
        val capturedRequestHeaders: MutableMap<String, String> = mutableMapOf(),
    ) : HttpURLConnection(url) {
        var disconnected = false

        override fun setRequestProperty(key: String?, value: String?) {
            if (key != null && value != null) {
                capturedRequestHeaders[key] = value
            }
            super.setRequestProperty(key, value)
        }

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
        assertTrue(modelsDir.listFiles().orEmpty().none { it.name.endsWith(".part") })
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
        assertTrue(modelsDir.listFiles().orEmpty().none { it.name.endsWith(".part") })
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
            assertTrue(modelsDir.listFiles().orEmpty().none { it.name.endsWith(".part") })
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

    @Test
    fun downloadAutomaticallyResumesViaHttpRangeWithoutSpeedSpike() {
        val modelsDir = tempFolder.newFolder("dl_auto_resume")
        val bytes = validQttsBytes("R".repeat(100_000))
        val expectedSha = sha256Hex(bytes)
        val split = 80_000
        val tail = bytes.copyOfRange(split, bytes.size)
        val tailChunk = 10_000
        val capturedPerCall = mutableListOf<MutableMap<String, String>>()
        val events = mutableListOf<Map<String, Any?>>()
        var callCount = 0
        var timeMs = 0L

        val manager = ModelDownloadManager(
            connectionOpener = { url ->
                callCount++
                val reqHeaders = mutableMapOf<String, String>()
                capturedPerCall.add(reqHeaders)
                if (callCount == 1) {
                    val failStream = object : InputStream() {
                        private var pos = 0
                        override fun read(): Int {
                            if (pos < split) return bytes[pos++].toInt() and 0xFF
                            throw java.io.IOException("simulated drop")
                        }

                        override fun read(b: ByteArray, off: Int, len: Int): Int {
                            if (pos < split) {
                                val n = minOf(len, split - pos)
                                System.arraycopy(bytes, pos, b, off, n)
                                pos += n
                                return n
                            }
                            throw java.io.IOException("simulated drop")
                        }
                    }
                    FakeHttpURLConnection(
                        url = url,
                        code = 200,
                        body = bytes,
                        customStream = failStream,
                        declaredLength = bytes.size.toLong(),
                        capturedRequestHeaders = reqHeaders,
                    )
                } else {
                    val chunkedTail = object : InputStream() {
                        private var pos = 0
                        override fun read(): Int =
                            if (pos < tail.size) tail[pos++].toInt() and 0xFF else -1

                        override fun read(b: ByteArray, off: Int, len: Int): Int {
                            if (pos >= tail.size) return -1
                            val n = minOf(len, tailChunk, tail.size - pos)
                            System.arraycopy(tail, pos, b, off, n)
                            pos += n
                            return n
                        }
                    }
                    FakeHttpURLConnection(
                        url = url,
                        code = 206,
                        body = tail,
                        headers = mapOf("Content-Range" to "bytes $split-${bytes.size - 1}/${bytes.size}"),
                        customStream = chunkedTail,
                        declaredLength = tail.size.toLong(),
                        capturedRequestHeaders = reqHeaders,
                    )
                }
            },
            clockMs = { timeMs.also { timeMs += 200L } },
            sleepMs = {},
            logWarn = {},
        )

        val res = manager.downloadModel(
            url = "https://modelscope.cn/models/KeanjiX/bellbird/resolve/master/releases/model.qtts",
            fileName = "resume.qtts",
            expectedSha256 = expectedSha,
            modelsDir = modelsDir,
            expectedBytes = bytes.size.toLong(),
            requestId = 7,
        ) { events.add(it) }

        assertEquals(true, res["ok"])
        assertEquals("OK", res["code"])
        assertEquals(2, callCount)
        assertEquals("identity", capturedPerCall[0]["Accept-Encoding"])
        assertEquals("close", capturedPerCall[0]["Connection"])
        assertNull(capturedPerCall[0]["Range"])
        assertEquals("identity", capturedPerCall[1]["Accept-Encoding"])
        assertEquals("close", capturedPerCall[1]["Connection"])
        assertEquals("bytes=$split-", capturedPerCall[1]["Range"])
        assertArrayEquals(bytes, File(modelsDir, "resume.qtts").readBytes())
        assertFalse(
            File(modelsDir, ModelDownloadManager.resumablePartFileName("resume.qtts", expectedSha)).exists(),
        )

        // Ensure first resumed speed sample measures ONLY bytes downloaded after resumeOffset
        // (10_000 B / 0.2 s = 50_000 B/s), NOT 90_000 B / 0.2 s = 450_000 B/s.
        val resumedProgress = events.filter {
            it["state"] == "downloading" &&
                (it["downloadedBytes"] as Long) > split.toLong() &&
                (it["bytesPerSecond"] as Long) > 0L
        }
        assertTrue("Expected resumed downloading speed events", resumedProgress.isNotEmpty())
        val firstResumedBps = resumedProgress.first()["bytesPerSecond"] as Long
        assertTrue(
            "Expected no EWMA speed spike after resume, got $firstResumedBps B/s",
            firstResumedBps in 1L..100_000L,
        )

        val verifyingIdx = events.indexOfFirst { it["state"] == "verifying" }
        assertTrue("Expected verifying event after resumed download", verifyingIdx >= 0)
        assertEquals(0.0, events[verifyingIdx]["progress"] as Double, 1e-9)
        assertEquals(0L, events[verifyingIdx]["bytesPerSecond"] as Long)
        assertEquals("completed", events.last()["state"])
        assertTrue(events.all { it["requestId"] == 7 })
    }

    @Test
    fun downloadRetainsPartAcrossExhaustedNetworkFailuresAndResumesOnNextCall() {
        val modelsDir = tempFolder.newFolder("dl_cross_call_resume")
        val bytes = validQttsBytes("cross-call-resume-bytes-xyz")
        val expectedSha = sha256Hex(bytes)
        val split = 12
        var failNetwork = true
        var rangeHeaderSeen: String? = null
        val partFile = File(modelsDir, ModelDownloadManager.resumablePartFileName("x.qtts", expectedSha))

        val manager = ModelDownloadManager(
            connectionOpener = { url ->
                if (failNetwork) {
                    val partStream = object : InputStream() {
                        private var sent = false
                        override fun read(): Int = throw java.io.IOException("offline")
                        override fun read(b: ByteArray, off: Int, len: Int): Int {
                            if (!sent && partFile.length() == 0L) {
                                sent = true
                                val n = minOf(len, split)
                                System.arraycopy(bytes, 0, b, off, n)
                                return n
                            }
                            throw java.io.IOException("offline")
                        }
                    }
                    FakeHttpURLConnection(
                        url = url,
                        code = 200,
                        body = bytes,
                        customStream = partStream,
                        declaredLength = bytes.size.toLong(),
                    )
                } else {
                    val tail = bytes.copyOfRange(split, bytes.size)
                    val headers = mutableMapOf<String, String>()
                    FakeHttpURLConnection(
                        url = url,
                        code = 206,
                        body = tail,
                        headers = mapOf("Content-Range" to "bytes $split-${bytes.size - 1}/${bytes.size}"),
                        declaredLength = tail.size.toLong(),
                        capturedRequestHeaders = headers,
                    ).also {
                        // Record after request properties are set by reading map reference at verify time
                        rangeHeaderSeen = null
                    }
                }
            },
            sleepMs = {},
            logWarn = {},
        )

        val firstRes = manager.downloadQtts(
            url = "https://modelscope.cn/models/KeanjiX/bellbird/resolve/master/releases/x.qtts",
            fileName = "x.qtts",
            expectedSha256 = expectedSha,
            modelsDir = modelsDir,
        ) {}
        assertEquals(false, firstRes["ok"])
        assertEquals("NETWORK_ERROR", firstRes["code"])
        assertTrue(partFile.isFile)
        assertEquals(split.toLong(), partFile.length())

        failNetwork = false
        val secondHeaders = mutableMapOf<String, String>()
        val secondManager = ModelDownloadManager(
            connectionOpener = { url ->
                val tail = bytes.copyOfRange(split, bytes.size)
                FakeHttpURLConnection(
                    url = url,
                    code = 206,
                    body = tail,
                    headers = mapOf("Content-Range" to "bytes $split-${bytes.size - 1}/${bytes.size}"),
                    declaredLength = tail.size.toLong(),
                    capturedRequestHeaders = secondHeaders,
                )
            },
            sleepMs = {},
            logWarn = {},
        )
        val secondRes = secondManager.downloadQtts(
            url = "https://modelscope.cn/models/KeanjiX/bellbird/resolve/master/releases/x.qtts",
            fileName = "x.qtts",
            expectedSha256 = expectedSha,
            modelsDir = modelsDir,
        ) {}
        rangeHeaderSeen = secondHeaders["Range"]
        assertEquals(true, secondRes["ok"])
        assertEquals("bytes=$split-", rangeHeaderSeen)
        assertArrayEquals(bytes, File(modelsDir, "x.qtts").readBytes())
        assertFalse(partFile.exists())
    }

    @Test
    fun downloadCancelDuringBackoffAndShaMismatchDeleteResumablePartAndStaleParts() {
        val modelsDir = tempFolder.newFolder("dl_clean_part")
        val bytes = validQttsBytes("cleanup-check-payload")
        val expectedSha = sha256Hex(bytes)
        val stalePart = File(modelsDir, ModelDownloadManager.resumablePartFileName("c.qtts", "f".repeat(64)))
        stalePart.writeBytes(validQttsBytes("old"))
        val partFile = File(modelsDir, ModelDownloadManager.resumablePartFileName("c.qtts", expectedSha))

        // Cancel during sleepMs backoff must abort and delete both stale and active .part files.
        val cancelManagerRef = arrayOfNulls<ModelDownloadManager>(1)
        val cancelTokenRef = arrayOfNulls<ModelDownloadManager.CancelToken>(1)
        val cancelManager = ModelDownloadManager(
            connectionOpener = { url ->
                val partialStream = object : InputStream() {
                    private var sent = false
                    override fun read(): Int = throw java.io.IOException("drop")
                    override fun read(b: ByteArray, off: Int, len: Int): Int {
                        if (!sent) {
                            sent = true
                            val n = minOf(len, 12)
                            System.arraycopy(bytes, 0, b, off, n)
                            return n
                        }
                        throw java.io.IOException("drop")
                    }
                }
                FakeHttpURLConnection(
                    url = url,
                    code = 200,
                    body = bytes,
                    customStream = partialStream,
                    declaredLength = bytes.size.toLong(),
                )
            },
            sleepMs = {
                cancelManagerRef[0]?.cancel(cancelTokenRef[0])
            },
            logWarn = {},
        )
        cancelManagerRef[0] = cancelManager
        val token = cancelManager.acquireDownloadToken()!!
        cancelTokenRef[0] = token

        val cancelRes = cancelManager.downloadModel(
            url = "https://modelscope.cn/models/KeanjiX/bellbird/resolve/master/releases/c.qtts",
            fileName = "c.qtts",
            expectedSha256 = expectedSha,
            modelsDir = modelsDir,
            preAcquiredToken = token,
        ) {}
        assertEquals(false, cancelRes["ok"])
        assertEquals("CANCELLED", cancelRes["code"])
        assertFalse(stalePart.exists())
        assertFalse(partFile.exists())

        // SHA-256 mismatch after resuming from an existing .part file must delete the .part file.
        val split = 12
        partFile.writeBytes(bytes.copyOfRange(0, split))
        val badTail = ByteArray(bytes.size - split) { 0x42 }
        val mismatchManager = ModelDownloadManager(
            connectionOpener = { url ->
                FakeHttpURLConnection(
                    url = url,
                    code = 206,
                    body = badTail,
                    headers = mapOf("Content-Range" to "bytes $split-${bytes.size - 1}/${bytes.size}"),
                    declaredLength = badTail.size.toLong(),
                )
            },
            sleepMs = {},
            logWarn = {},
        )
        val mismatchRes = mismatchManager.downloadModel(
            url = "https://modelscope.cn/models/KeanjiX/bellbird/resolve/master/releases/c.qtts",
            fileName = "c.qtts",
            expectedSha256 = expectedSha,
            modelsDir = modelsDir,
            expectedBytes = bytes.size.toLong(),
        ) {}
        assertEquals(false, mismatchRes["ok"])
        assertEquals("SHA256_MISMATCH", mismatchRes["code"])
        assertFalse(partFile.exists())
        assertFalse(File(modelsDir, "c.qtts").exists())
    }

    @Test
    fun downloadFallsBackToFullBodyWhenServerReturns200IgnoringRange() {
        val modelsDir = tempFolder.newFolder("dl_200_fallback")
        val bytes = validQttsBytes("full-body-fallback-data")
        val expectedSha = sha256Hex(bytes)
        val partFile = File(modelsDir, ModelDownloadManager.resumablePartFileName("fb.qtts", expectedSha))
        partFile.writeBytes(bytes.copyOfRange(0, 10))
        val reqHeaders = mutableMapOf<String, String>()

        val manager = ModelDownloadManager(
            connectionOpener = { url ->
                FakeHttpURLConnection(
                    url = url,
                    code = 200,
                    body = bytes,
                    declaredLength = bytes.size.toLong(),
                    capturedRequestHeaders = reqHeaders,
                )
            },
            sleepMs = {},
            logWarn = {},
        )
        val res = manager.downloadModel(
            url = "https://modelscope.cn/models/KeanjiX/bellbird/resolve/master/releases/fb.qtts",
            fileName = "fb.qtts",
            expectedSha256 = expectedSha,
            modelsDir = modelsDir,
        ) {}
        assertEquals(true, res["ok"])
        assertEquals("bytes=10-", reqHeaders["Range"])
        assertArrayEquals(bytes, File(modelsDir, "fb.qtts").readBytes())
        assertFalse(partFile.exists())
    }

    @Test
    fun downloadHandles416CompleteHitAnd416MismatchReset() {
        // Case A: 416 with intact full .part file (expectedBytes = 0 so 0-byte fast-path is skipped).
        val dirA = tempFolder.newFolder("dl_416_ok")
        val bytes = validQttsBytes("already-complete-on-disk")
        val expectedSha = sha256Hex(bytes)
        val partA = File(dirA, ModelDownloadManager.resumablePartFileName("full.qtts", expectedSha))
        partA.writeBytes(bytes)
        val eventsA = mutableListOf<Map<String, Any?>>()
        var callsA = 0

        val mgrA = ModelDownloadManager(
            connectionOpener = { url ->
                callsA++
                FakeHttpURLConnection(url = url, code = 416)
            },
            sleepMs = {},
            logWarn = {},
        )
        val resA = mgrA.downloadModel(
            url = "https://modelscope.cn/models/KeanjiX/bellbird/resolve/master/releases/full.qtts",
            fileName = "full.qtts",
            expectedSha256 = expectedSha,
            modelsDir = dirA,
            expectedBytes = 0L,
            requestId = 19,
        ) { eventsA.add(it) }
        assertEquals(true, resA["ok"])
        assertEquals(1, callsA)
        assertArrayEquals(bytes, File(dirA, "full.qtts").readBytes())
        assertFalse(partA.exists())
        val verifyingEvent = eventsA.firstOrNull { it["state"] == "verifying" }
        assertNotNull(verifyingEvent)
        assertEquals(0.0, verifyingEvent!!["progress"] as Double, 1e-9)
        assertEquals(0L, verifyingEvent["bytesPerSecond"] as Long)
        assertEquals(19, verifyingEvent["requestId"])
        assertEquals("completed", eventsA.last()["state"])

        // Case B: 416 with corrupted .part resets once and re-downloads via 200 OK.
        val dirB = tempFolder.newFolder("dl_416_reset")
        val partB = File(dirB, ModelDownloadManager.resumablePartFileName("reset.qtts", expectedSha))
        partB.writeBytes(validQttsBytes("corrupt-content-mismatch"))
        var callsB = 0
        val mgrB = ModelDownloadManager(
            connectionOpener = { url ->
                callsB++
                if (callsB == 1) {
                    FakeHttpURLConnection(url = url, code = 416)
                } else {
                    FakeHttpURLConnection(url = url, code = 200, body = bytes)
                }
            },
            sleepMs = {},
            logWarn = {},
        )
        val resB = mgrB.downloadModel(
            url = "https://modelscope.cn/models/KeanjiX/bellbird/resolve/master/releases/reset.qtts",
            fileName = "reset.qtts",
            expectedSha256 = expectedSha,
            modelsDir = dirB,
            expectedBytes = 0L,
        ) {}
        assertEquals(true, resB["ok"])
        assertEquals(2, callsB)
        assertArrayEquals(bytes, File(dirB, "reset.qtts").readBytes())
        assertFalse(partB.exists())
    }

    @Test
    fun downloadZeroByteFastPathSkipsNetworkAndEmitsVerifying() {
        val modelsDir = tempFolder.newFolder("dl_fast_path")
        val bytes = validQttsBytes("zero-http-fast-path-payload")
        val expectedSha = sha256Hex(bytes)
        val partFile = File(modelsDir, ModelDownloadManager.resumablePartFileName("fast.qtts", expectedSha))
        partFile.writeBytes(bytes)
        var httpCalls = 0
        val events = mutableListOf<Map<String, Any?>>()

        val manager = ModelDownloadManager(
            connectionOpener = { url ->
                httpCalls++
                FakeHttpURLConnection(url = url, code = 200, body = bytes)
            },
            sleepMs = {},
            logWarn = {},
        )
        val res = manager.downloadModel(
            url = "https://modelscope.cn/models/KeanjiX/bellbird/resolve/master/releases/fast.qtts",
            fileName = "fast.qtts",
            expectedSha256 = expectedSha,
            modelsDir = modelsDir,
            expectedBytes = bytes.size.toLong(),
            requestId = 88,
        ) { events.add(it) }

        assertEquals(true, res["ok"])
        assertEquals(0, httpCalls)
        assertArrayEquals(bytes, File(modelsDir, "fast.qtts").readBytes())
        assertFalse(partFile.exists())
        assertEquals("verifying", events.first()["state"])
        assertEquals(0.0, events.first()["progress"] as Double, 1e-9)
        assertEquals(0L, events.first()["bytesPerSecond"] as Long)
        assertEquals(88, events.first()["requestId"])
        assertEquals("completed", events.last()["state"])
    }

    @Test
    fun download206ValidatesContentRangeTotalAndMaxSizeAndRemainingSpace() {
        val modelsDir = tempFolder.newFolder("dl_206_bounds")
        val bytes = validQttsBytes("range-bounds-payload-123456")
        val expectedSha = sha256Hex(bytes)
        val partFile = File(modelsDir, ModelDownloadManager.resumablePartFileName("b.qtts", expectedSha))
        partFile.writeBytes(bytes.copyOfRange(0, 10))

        // Conflicting total vs expectedBytes across reset fails closed with INVALID_RANGE and deletes .part.
        val conflictMgr = ModelDownloadManager(
            connectionOpener = { url ->
                FakeHttpURLConnection(
                    url = url,
                    code = 206,
                    body = bytes.copyOfRange(10, bytes.size),
                    headers = mapOf("Content-Range" to "bytes 10-${bytes.size + 4}/${bytes.size + 5}"),
                )
            },
            sleepMs = {},
            logWarn = {},
        )
        val conflictRes = conflictMgr.downloadModel(
            url = "https://modelscope.cn/models/KeanjiX/bellbird/resolve/master/releases/b.qtts",
            fileName = "b.qtts",
            expectedSha256 = expectedSha,
            modelsDir = modelsDir,
            expectedBytes = bytes.size.toLong(),
        ) {}
        assertEquals(false, conflictRes["ok"])
        assertEquals("INVALID_RANGE", conflictRes["code"])
        assertFalse(partFile.exists())

        // Oversized Content-Range total fails with FILE_TOO_LARGE and deletes .part.
        partFile.writeBytes(bytes.copyOfRange(0, 10))
        val oversizeMgr = ModelDownloadManager(
            connectionOpener = { url ->
                FakeHttpURLConnection(
                    url = url,
                    code = 206,
                    body = bytes.copyOfRange(10, bytes.size),
                    headers = mapOf("Content-Range" to "bytes 10-999/1000"),
                )
            },
            sleepMs = {},
            logWarn = {},
        )
        val oversizeRes = oversizeMgr.downloadModel(
            url = "https://modelscope.cn/models/KeanjiX/bellbird/resolve/master/releases/b.qtts",
            fileName = "b.qtts",
            expectedSha256 = expectedSha,
            modelsDir = modelsDir,
            maxDownloadBytes = 500L,
        ) {}
        assertEquals(false, oversizeRes["ok"])
        assertEquals("FILE_TOO_LARGE", oversizeRes["code"])
        assertFalse(partFile.exists())

        // Insufficient remaining space on 206 for .bbpack fails with INSUFFICIENT_STORAGE and deletes .part.
        val zipHeader = byteArrayOf(0x50, 0x4B, 0x03, 0x04, 0, 0, 0, 0, 0, 0)
        val bbpackSha = "a".repeat(64)
        val bbpackPart = File(modelsDir, ModelDownloadManager.resumablePartFileName("p.bbpack", bbpackSha))
        bbpackPart.writeBytes(zipHeader)
        val spaceMgr = ModelDownloadManager(
            connectionOpener = { url ->
                FakeHttpURLConnection(
                    url = url,
                    code = 206,
                    body = ByteArray(10),
                    headers = mapOf("Content-Range" to "bytes 10-100000/100001"),
                )
            },
            sleepMs = {},
            logWarn = {},
        )
        val spaceRes = spaceMgr.downloadModel(
            url = "https://modelscope.cn/models/KeanjiX/bellbird/resolve/master/releases/p.bbpack",
            fileName = "p.bbpack",
            expectedSha256 = bbpackSha,
            modelsDir = modelsDir,
            freeSpaceProvider = { 1024L },
        ) {}
        assertEquals(false, spaceRes["ok"])
        assertEquals("INSUFFICIENT_STORAGE", spaceRes["code"])
        assertFalse(bbpackPart.exists())
    }

    @Test
    fun parseContentRangeValidatesFormatAndBounds() {
        val ok = ModelDownloadManager.parseContentRange("bytes 100-199/500")
        assertNotNull(ok)
        assertEquals(100L, ok!!.start)
        assertEquals(199L, ok.end)
        assertEquals(500L, ok.total)

        val okUpper = ModelDownloadManager.parseContentRange("  BYTES 0-0/1  ")
        assertNotNull(okUpper)
        assertEquals(0L, okUpper!!.start)
        assertEquals(0L, okUpper.end)
        assertEquals(1L, okUpper.total)

        val unknownTotal = ModelDownloadManager.parseContentRange("bytes 0-9/*")
        assertNotNull(unknownTotal)
        assertNull(unknownTotal!!.total)

        assertNull(ModelDownloadManager.parseContentRange("bytes 200-100/500"))
        assertNull(ModelDownloadManager.parseContentRange("bytes 0-500/500"))
        assertNull(ModelDownloadManager.parseContentRange("bytes -1-10/20"))
        assertNull(ModelDownloadManager.parseContentRange("items 0-10/20"))
        assertNull(ModelDownloadManager.parseContentRange(""))
        assertNull(ModelDownloadManager.parseContentRange(null))
    }

    @Test
    fun cancelDuringDefaultBackoffWakesImmediatelyAndDeletesPart() {
        val modelsDir = tempFolder.newFolder("dl_wake_backoff")
        val bytes = validQttsBytes("wake-backoff-payload")
        val expectedSha = sha256Hex(bytes)
        val firstAttemptFailed = CountDownLatch(1)
        val manager = ModelDownloadManager(
            connectionOpener = { url ->
                val partialStream = object : InputStream() {
                    private var sent = false
                    override fun read(): Int = throw java.io.IOException("drop")
                    override fun read(b: ByteArray, off: Int, len: Int): Int {
                        if (!sent) {
                            sent = true
                            val n = minOf(len, 12)
                            System.arraycopy(bytes, 0, b, off, n)
                            return n
                        }
                        firstAttemptFailed.countDown()
                        throw java.io.IOException("drop")
                    }
                }
                FakeHttpURLConnection(
                    url = url,
                    code = 200,
                    body = bytes,
                    customStream = partialStream,
                    declaredLength = bytes.size.toLong(),
                )
            },
            logWarn = {},
        )
        val exec = Executors.newSingleThreadExecutor()
        try {
            val future = exec.submit<Map<String, Any?>> {
                manager.downloadModel(
                    url = "https://modelscope.cn/models/KeanjiX/bellbird/resolve/master/releases/w.qtts",
                    fileName = "w.qtts",
                    expectedSha256 = expectedSha,
                    modelsDir = modelsDir,
                ) {}
            }
            assertTrue(firstAttemptFailed.await(5, TimeUnit.SECONDS))
            Thread.sleep(30L)
            val startMs = System.nanoTime()
            assertTrue(manager.cancel())
            val res = future.get(2, TimeUnit.SECONDS)
            val elapsedMs = TimeUnit.NANOSECONDS.toMillis(System.nanoTime() - startMs)
            assertEquals(false, res["ok"])
            assertEquals("CANCELLED", res["code"])
            assertTrue("Expected wakeable backoff cancel < 500ms, took ${elapsedMs}ms", elapsedMs < 500L)
            assertTrue(modelsDir.listFiles().orEmpty().none { it.name.endsWith(".part") })
        } finally {
            exec.shutdownNow()
        }
    }

    @Test
    fun cancelDuringResumeFastPathHashAbortsAndDeletesPart() {
        val modelsDir = tempFolder.newFolder("dl_hash_cancel")
        val bytes = validQttsBytes("H".repeat(200_000))
        val expectedSha = sha256Hex(bytes)
        val partFile = File(modelsDir, ModelDownloadManager.resumablePartFileName("h.qtts", expectedSha))
        partFile.writeBytes(bytes)
        val managerRef = arrayOfNulls<ModelDownloadManager>(1)
        val manager = ModelDownloadManager(
            connectionOpener = { throw AssertionError("Fast-path must not open HTTP") },
            logWarn = {},
        )
        managerRef[0] = manager
        val res = manager.downloadModel(
            url = "https://modelscope.cn/models/KeanjiX/bellbird/resolve/master/releases/h.qtts",
            fileName = "h.qtts",
            expectedSha256 = expectedSha,
            modelsDir = modelsDir,
            expectedBytes = bytes.size.toLong(),
        ) { ev ->
            if (ev["state"] == "verifying") {
                managerRef[0]?.cancel()
            }
        }
        assertEquals(false, res["ok"])
        assertEquals("CANCELLED", res["code"])
        assertFalse(partFile.exists())
        assertFalse(File(modelsDir, "h.qtts").exists())
    }

    @Test
    fun shortHeaderPartResetsCleanlyWithoutFalseBadMagic() {
        // 3-byte QTTS partial file (< 8-byte QTTS magic) must be deleted and downloaded from 0.
        val qttsDir = tempFolder.newFolder("dl_short_qtts")
        val qttsBytes = validQttsBytes("short-header-reset-ok")
        val qttsSha = sha256Hex(qttsBytes)
        val qttsPart = File(qttsDir, ModelDownloadManager.resumablePartFileName("s.qtts", qttsSha))
        qttsPart.writeBytes(qttsBytes.copyOfRange(0, 3))
        val qttsHeaders = mutableMapOf<String, String>()
        val qttsMgr = ModelDownloadManager(
            connectionOpener = { url ->
                FakeHttpURLConnection(
                    url = url,
                    code = 200,
                    body = qttsBytes,
                    capturedRequestHeaders = qttsHeaders,
                )
            },
            sleepMs = {},
            logWarn = {},
        )
        val qttsRes = qttsMgr.downloadModel(
            url = "https://modelscope.cn/models/KeanjiX/bellbird/resolve/master/releases/s.qtts",
            fileName = "s.qtts",
            expectedSha256 = qttsSha,
            modelsDir = qttsDir,
            expectedBytes = qttsBytes.size.toLong(),
        ) {}
        assertEquals(true, qttsRes["ok"])
        assertNull(qttsHeaders["Range"])
        assertArrayEquals(qttsBytes, File(qttsDir, "s.qtts").readBytes())

        // 2-byte ZIP partial file (< 4-byte ZIP magic) must also reset cleanly from byte 0.
        val zipDir = tempFolder.newFolder("dl_short_zip")
        val zipPart = File(zipDir, ModelDownloadManager.resumablePartFileName("s.bbpack", "a".repeat(64)))
        zipPart.writeBytes(byteArrayOf(0x50, 0x4B))
        val zipHeaders = mutableMapOf<String, String>()
        val zipMgr = ModelDownloadManager(
            connectionOpener = { url ->
                FakeHttpURLConnection(
                    url = url,
                    code = 200,
                    body = byteArrayOf(0x50, 0x4B, 0x03, 0x04, 1, 2, 3, 4),
                    capturedRequestHeaders = zipHeaders,
                )
            },
            sleepMs = {},
            logWarn = {},
        )
        val zipRes = zipMgr.downloadModel(
            url = "https://modelscope.cn/models/KeanjiX/bellbird/resolve/master/releases/s.bbpack",
            fileName = "s.bbpack",
            expectedSha256 = "a".repeat(64),
            modelsDir = zipDir,
            freeSpaceProvider = { 10L * 1024 * 1024 * 1024 },
        ) {}
        assertNull(zipHeaders["Range"])
        assertEquals("SHA256_MISMATCH", zipRes["code"])
        assertFalse(zipPart.exists())
    }

    @Test
    fun downloadRetriesOn429And503AndTruncatedEof() {
        val modelsDir = tempFolder.newFolder("dl_transient_http")
        val bytes = validQttsBytes("retry-429-503-truncated-payload")
        val expectedSha = sha256Hex(bytes)
        val split = 12
        var call = 0

        val manager = ModelDownloadManager(
            connectionOpener = { url ->
                call++
                when (call) {
                    1 -> FakeHttpURLConnection(url, code = 429)
                    2 -> FakeHttpURLConnection(url, code = 503)
                    3 -> FakeHttpURLConnection(
                        url = url,
                        code = 200,
                        body = bytes.copyOfRange(0, split),
                        declaredLength = bytes.size.toLong(),
                    )
                    else -> FakeHttpURLConnection(
                        url = url,
                        code = 206,
                        body = bytes.copyOfRange(split, bytes.size),
                        headers = mapOf("Content-Range" to "bytes $split-${bytes.size - 1}/${bytes.size}"),
                    )
                }
            },
            sleepMs = {},
            logWarn = {},
        )
        val res = manager.downloadModel(
            url = "https://modelscope.cn/models/KeanjiX/bellbird/resolve/master/releases/t.qtts",
            fileName = "t.qtts",
            expectedSha256 = expectedSha,
            modelsDir = modelsDir,
        ) {}
        assertEquals(true, res["ok"])
        assertEquals(4, call)
        assertArrayEquals(bytes, File(modelsDir, "t.qtts").readBytes())
    }

    @Test
    fun download200WithoutContentLengthPreservesExpectedBytes() {
        val modelsDir = tempFolder.newFolder("dl_200_unknown_len")
        val bytes = validQttsBytes("chunked-transfer-payload")
        val expectedSha = sha256Hex(bytes)
        val events = mutableListOf<Map<String, Any?>>()

        val manager = ModelDownloadManager(
            connectionOpener = { url ->
                FakeHttpURLConnection(
                    url = url,
                    code = 200,
                    body = bytes,
                    declaredLength = -1L,
                )
            },
            sleepMs = {},
            logWarn = {},
        )
        val res = manager.downloadModel(
            url = "https://modelscope.cn/models/KeanjiX/bellbird/resolve/master/releases/u.qtts",
            fileName = "u.qtts",
            expectedSha256 = expectedSha,
            modelsDir = modelsDir,
            expectedBytes = bytes.size.toLong(),
        ) { events.add(it) }
        assertEquals(true, res["ok"])
        val downloading = events.first { it["state"] == "downloading" }
        assertEquals(bytes.size.toLong(), downloading["totalBytes"])
    }

    @Test
    fun download206UnknownTotalPreservesKnownTotalAndContinuesSegments() {
        val modelsDir = tempFolder.newFolder("dl_206_star")
        val bytes = validQttsBytes("segment-star-total-payload-0123456789")
        val expectedSha = sha256Hex(bytes)
        val partFile = File(modelsDir, ModelDownloadManager.resumablePartFileName("star.qtts", expectedSha))
        partFile.writeBytes(bytes.copyOfRange(0, 10))
        val events = mutableListOf<Map<String, Any?>>()
        var call = 0

        val manager = ModelDownloadManager(
            connectionOpener = { url ->
                call++
                if (call == 1) {
                    FakeHttpURLConnection(
                        url = url,
                        code = 206,
                        body = bytes.copyOfRange(10, 20),
                        headers = mapOf("Content-Range" to "bytes 10-19/*"),
                    )
                } else {
                    FakeHttpURLConnection(
                        url = url,
                        code = 206,
                        body = bytes.copyOfRange(20, bytes.size),
                        headers = mapOf("Content-Range" to "bytes 20-${bytes.size - 1}/*"),
                    )
                }
            },
            sleepMs = {},
            logWarn = {},
        )
        val res = manager.downloadModel(
            url = "https://modelscope.cn/models/KeanjiX/bellbird/resolve/master/releases/star.qtts",
            fileName = "star.qtts",
            expectedSha256 = expectedSha,
            modelsDir = modelsDir,
            expectedBytes = bytes.size.toLong(),
        ) { events.add(it) }
        assertEquals(true, res["ok"])
        assertEquals(2, call)
        assertArrayEquals(bytes, File(modelsDir, "star.qtts").readBytes())
        assertTrue(
            events.filter { it["state"] == "downloading" }.all { it["totalBytes"] == bytes.size.toLong() },
        )

        // Overflow boundary: end == Long.MAX_VALUE must fail cleanly with FILE_TOO_LARGE.
        partFile.writeBytes(bytes.copyOfRange(0, 10))
        val overflowMgr = ModelDownloadManager(
            connectionOpener = { url ->
                FakeHttpURLConnection(
                    url = url,
                    code = 206,
                    headers = mapOf("Content-Range" to "bytes 10-${Long.MAX_VALUE}/*"),
                )
            },
            sleepMs = {},
            logWarn = {},
        )
        val overflowRes = overflowMgr.downloadModel(
            url = "https://modelscope.cn/models/KeanjiX/bellbird/resolve/master/releases/star.qtts",
            fileName = "star.qtts",
            expectedSha256 = expectedSha,
            modelsDir = modelsDir,
            maxDownloadBytes = 1000L,
        ) {}
        assertEquals(false, overflowRes["ok"])
        assertEquals("FILE_TOO_LARGE", overflowRes["code"])
        assertFalse(partFile.exists())
    }

    @Test
    fun download200FallbackCountsReclaimablePartSpace() {
        val modelsDir = tempFolder.newFolder("dl_200_reclaim")
        val headerAndBody = ByteArray(1024).also {
            byteArrayOf(0x50, 0x4B, 0x03, 0x04).copyInto(it, 0)
        }
        val expectedSha = sha256Hex(headerAndBody)
        val partFile = File(modelsDir, ModelDownloadManager.resumablePartFileName("rec.bbpack", expectedSha))
        partFile.writeBytes(headerAndBody.copyOfRange(0, 512))
        // Required for 1024 B bbpack: 1024 + 256 MiB. Report free = 256 MiB + 700 B:
        // without reclaiming 512 B, 200 fallback would fail; with reclaim (256 MiB + 1212 B) it passes!
        val freeBytes = (256L * 1024 * 1024) + 700L

        val manager = ModelDownloadManager(
            connectionOpener = { url ->
                FakeHttpURLConnection(
                    url = url,
                    code = 200,
                    body = headerAndBody,
                    declaredLength = headerAndBody.size.toLong(),
                )
            },
            sleepMs = {},
            logWarn = {},
        )
        val res = manager.downloadModel(
            url = "https://modelscope.cn/models/KeanjiX/bellbird/resolve/master/releases/rec.bbpack",
            fileName = "rec.bbpack",
            expectedSha256 = expectedSha,
            modelsDir = modelsDir,
            expectedBytes = headerAndBody.size.toLong(),
            freeSpaceProvider = { freeBytes },
        ) {}
        // Space check passed (reclaimed .part), failing later only because payload is not a valid signed zip.
        assertNotNull(res["code"])
        assertTrue("Expected space check to pass, got ${res["code"]}", res["code"] != "INSUFFICIENT_STORAGE")
    }

    @Test
    fun stalePartCleanupDoesNotDeleteDifferentModelSharingPrefix() {
        val modelsDir = tempFolder.newFolder("dl_stale_regex")
        val bytes = validQttsBytes("prefix-isolation-payload")
        val expectedSha = sha256Hex(bytes)
        val otherModelPart = File(
            modelsDir,
            ModelDownloadManager.resumablePartFileName("a.qtts.v2.qtts", "b".repeat(64)),
        )
        otherModelPart.writeBytes(validQttsBytes("keep-me"))
        val oldSameModelPart = File(
            modelsDir,
            ModelDownloadManager.resumablePartFileName("a.qtts", "c".repeat(64)),
        )
        oldSameModelPart.writeBytes(validQttsBytes("delete-me"))

        val manager = ModelDownloadManager(
            connectionOpener = { url ->
                FakeHttpURLConnection(url = url, code = 200, body = bytes)
            },
            sleepMs = {},
            logWarn = {},
        )
        val res = manager.downloadModel(
            url = "https://modelscope.cn/models/KeanjiX/bellbird/resolve/master/releases/a.qtts",
            fileName = "a.qtts",
            expectedSha256 = expectedSha,
            modelsDir = modelsDir,
        ) {}
        assertEquals(true, res["ok"])
        assertFalse(oldSameModelPart.exists())
        assertTrue(otherModelPart.exists())
    }

    @Test
    fun repeatedShort200WithoutContentLengthExhaustsRetriesAndTerminates() {
        val modelsDir = tempFolder.newFolder("dl_short_200_bound")
        val bytes = validQttsBytes("expected-full-payload-much-longer-than-short-200")
        val expectedSha = sha256Hex(bytes)
        var calls = 0

        val manager = ModelDownloadManager(
            connectionOpener = { url ->
                calls++
                FakeHttpURLConnection(
                    url = url,
                    code = 200,
                    body = bytes.copyOfRange(0, 12),
                    declaredLength = -1L,
                )
            },
            sleepMs = {},
            logWarn = {},
        )
        val res = manager.downloadModel(
            url = "https://modelscope.cn/models/KeanjiX/bellbird/resolve/master/releases/short200.qtts",
            fileName = "short200.qtts",
            expectedSha256 = expectedSha,
            modelsDir = modelsDir,
            expectedBytes = bytes.size.toLong(),
        ) {}
        assertEquals(false, res["ok"])
        assertEquals("NETWORK_ERROR", res["code"])
        assertEquals(1 + ModelDownloadManager.MAX_RESUME_RETRIES, calls)
        assertTrue(
            File(modelsDir, ModelDownloadManager.resumablePartFileName("short200.qtts", expectedSha)).isFile,
        )
    }

    @Test
    fun download206UnknownTotalWithoutExpectedBytesFallsBackTo200() {
        val modelsDir = tempFolder.newFolder("dl_206_star_no_expected")
        val bytes = validQttsBytes("star-fallback-full-body-payload")
        val expectedSha = sha256Hex(bytes)
        val partFile = File(modelsDir, ModelDownloadManager.resumablePartFileName("fbstar.qtts", expectedSha))
        partFile.writeBytes(bytes.copyOfRange(0, 10))
        var calls = 0

        val manager = ModelDownloadManager(
            connectionOpener = { url ->
                calls++
                if (calls == 1) {
                    FakeHttpURLConnection(
                        url = url,
                        code = 206,
                        body = bytes.copyOfRange(10, 20),
                        headers = mapOf("Content-Range" to "bytes 10-19/*"),
                    )
                } else {
                    FakeHttpURLConnection(
                        url = url,
                        code = 200,
                        body = bytes,
                        declaredLength = bytes.size.toLong(),
                    )
                }
            },
            sleepMs = {},
            logWarn = {},
        )
        val res = manager.downloadModel(
            url = "https://modelscope.cn/models/KeanjiX/bellbird/resolve/master/releases/fbstar.qtts",
            fileName = "fbstar.qtts",
            expectedSha256 = expectedSha,
            modelsDir = modelsDir,
            expectedBytes = 0L,
        ) {}
        assertEquals(true, res["ok"])
        assertEquals(2, calls)
        assertArrayEquals(bytes, File(modelsDir, "fbstar.qtts").readBytes())
        assertFalse(partFile.exists())
    }

    @Test
    fun hashExistingFileCancelsMidReadAfterFirstChunk() {
        val file = tempFolder.newFile("large_hash.qtts")
        val payload = validQttsBytes("X".repeat(200_000)) // > 128 KiB (multiple 64 KiB chunks)
        file.writeBytes(payload)
        var cancelled = false
        var chunksSeen = 0
        var lastBytesRead = 0L

        val hashed = ModelDownloadManager.hashExistingFile(
            file = file,
            digest = MessageDigest.getInstance("SHA-256"),
            isCancelled = { cancelled },
            onChunkHashed = { total ->
                chunksSeen++
                lastBytesRead = total
                if (chunksSeen == 1) {
                    cancelled = true
                }
            },
        )
        assertNull("Expected mid-hash cancel to return null", hashed)
        assertEquals(1, chunksSeen)
        assertTrue("Expected partial read (< full file), got $lastBytesRead", lastBytesRead in 1L until payload.size.toLong())
    }

    private fun buildTestCpuBbpackBytes(
        packId: String = "prog_cpu_pack",
        modelFile: String = "demo.qtts",
        payloadBytes: Int = 64 * 1024,
    ): ByteArray {
        val qttsHeader = ByteArray(128).apply {
            "QTTS0001".toByteArray(Charsets.US_ASCII).copyInto(this, 0)
            for (i in 16 until 32) this[i] = 0x2A.toByte()
        }
        val modelBytes = qttsHeader + ByteArray(payloadBytes) { (it % 127).toByte() }
        val modelSha = sha256Hex(modelBytes)
        val modelFp = qttsHeader.copyOfRange(16, 32).joinToString("") { "%02x".format(it) }
        val manifest = """{"packSchemaVersion":1,"packId":"$packId","modelId":"demo_tts","packVersion":"1.0","targetArch":"cpu","accelBackend":"none","qnnSdkVersion":"","minAppVersionCode":0,"modelFile":"$modelFile","modelFp":"$modelFp","files":{"$modelFile":"$modelSha"}}"""
            .toByteArray(Charsets.UTF_8)

        val zipBuf = java.io.ByteArrayOutputStream()
        java.util.zip.ZipOutputStream(zipBuf).use { zos ->
            zos.putNextEntry(java.util.zip.ZipEntry(BbpackInstaller.MANIFEST_NAME))
            zos.write(manifest)
            zos.closeEntry()
            zos.putNextEntry(java.util.zip.ZipEntry(modelFile))
            zos.write(modelBytes)
            zos.closeEntry()
        }
        return zipBuf.toByteArray()
    }

    @Test
    fun importBbpackStreamReportsCopyingVerifyingAndExtractingStagesSeparately() {
        val modelsDir = tempFolder.newFolder("models_bbpack_prog")
        val archiveBytes = buildTestCpuBbpackBytes(packId = "prog_cpu_pack")

        var tick = 0L
        val events = mutableListOf<Pair<String, Double>>()
        val res = LocalModelImporter.importBbpackStream(
            input = ByteArrayInputStream(archiveBytes),
            rawFileName = "prog_cpu_pack.bbpack",
            modelsDir = modelsDir,
            totalBytesHint = archiveBytes.size.toLong(),
            clockMs = { tick += 200L; tick },
            freeSpaceProvider = { 10L * 1024 * 1024 * 1024 },
            onProgress = { stage, _, _, progress ->
                events.add(stage to progress)
            },
        )
        assertEquals(true, res["ok"])
        val copyEvents = events.filter { it.first == "copying" }
        val verifyEvents = events.filter { it.first == "verifying" }
        val extractEvents = events.filter { it.first == "extracting" }
        assertTrue("expected copying stage, got $events", copyEvents.isNotEmpty())
        assertTrue("expected verifying stage, got $events", verifyEvents.isNotEmpty())
        assertTrue("expected extracting stage, got $events", extractEvents.isNotEmpty())
        assertTrue("progress must stay within 0..1", events.all { it.second in 0.0..1.0 })
        // Stage order: copying -> verifying -> extracting.
        assertTrue(events.indexOfFirst { it.first == "copying" } < events.indexOfFirst { it.first == "verifying" })
        assertTrue(events.indexOfFirst { it.first == "verifying" } < events.indexOfFirst { it.first == "extracting" })
        // Within copying and extracting, progress is monotonic and ends at 1.0.
        for (stageList in listOf(copyEvents, extractEvents)) {
            for (i in 1 until stageList.size) {
                assertTrue(
                    "progress must be monotonic within stage: ${stageList[i - 1]} -> ${stageList[i]}",
                    stageList[i].second + 1e-9 >= stageList[i - 1].second,
                )
            }
            assertEquals(1.0, stageList.last().second, 1e-6)
        }
    }

    @Test
    fun importStreamAndBbpackStreamSupportMidCopyAndMidExtractCancelWithCleanup() {
        val modelsDir = tempFolder.newFolder("models_cancel_import")

        // 1. Mid-copy cancellation for bare .qtts cleans up .import.tmp.
        val qttsBytes = validQttsBytes("A".repeat(200_000))
        val qttsCancelFlag = java.util.concurrent.atomic.AtomicBoolean(false)
        var qttsReadCalls = 0
        val qttsInput = object : ByteArrayInputStream(qttsBytes) {
            override fun read(b: ByteArray, off: Int, len: Int): Int {
                qttsReadCalls++
                if (qttsReadCalls >= 3) qttsCancelFlag.set(true)
                return super.read(b, off, len)
            }
        }
        val qttsRes = LocalModelImporter.importStream(
            input = qttsInput,
            rawFileName = "cancel_me.qtts",
            modelsDir = modelsDir,
            totalBytesHint = qttsBytes.size.toLong(),
            isCancelled = qttsCancelFlag::get,
        )
        assertEquals(false, qttsRes["ok"])
        assertEquals("CANCELLED", qttsRes["errorCode"])
        assertFalse(File(modelsDir, "cancel_me.qtts").exists())
        assertTrue(modelsDir.listFiles().orEmpty().none { it.name.endsWith(".import.tmp") })

        // 2. Mid-copy cancellation for .bbpack cleans up .import.tmp.
        val bbpackBytes = buildTestCpuBbpackBytes(packId = "cancel_copy_pack", payloadBytes = 200_000)
        val bbCopyCancelFlag = java.util.concurrent.atomic.AtomicBoolean(false)
        var bbReadCalls = 0
        val bbInput = object : ByteArrayInputStream(bbpackBytes) {
            override fun read(b: ByteArray, off: Int, len: Int): Int {
                bbReadCalls++
                if (bbReadCalls >= 3) bbCopyCancelFlag.set(true)
                return super.read(b, off, len)
            }
        }
        val bbCopyRes = LocalModelImporter.importBbpackStream(
            input = bbInput,
            rawFileName = "cancel_copy_pack.bbpack",
            modelsDir = modelsDir,
            totalBytesHint = bbpackBytes.size.toLong(),
            isCancelled = bbCopyCancelFlag::get,
            freeSpaceProvider = { 10L * 1024 * 1024 * 1024 },
        )
        assertEquals(false, bbCopyRes["ok"])
        assertEquals("CANCELLED", bbCopyRes["errorCode"])
        assertFalse(File(modelsDir, "cancel_copy_pack").exists())
        assertTrue(modelsDir.listFiles().orEmpty().none { it.name.endsWith(".import.tmp") })

        // 3. Mid-extract cancellation for .bbpack cleans up .import.tmp and staging dir.
        val bbExtractBytes = buildTestCpuBbpackBytes(packId = "cancel_ext_pack", payloadBytes = 200_000)
        val bbExtractCancelFlag = java.util.concurrent.atomic.AtomicBoolean(false)
        val bbExtractRes = LocalModelImporter.importBbpackStream(
            input = ByteArrayInputStream(bbExtractBytes),
            rawFileName = "cancel_ext_pack.bbpack",
            modelsDir = modelsDir,
            totalBytesHint = bbExtractBytes.size.toLong(),
            isCancelled = bbExtractCancelFlag::get,
            freeSpaceProvider = { 10L * 1024 * 1024 * 1024 },
            onProgress = { stage, _, _, _ ->
                if (stage == "extracting") bbExtractCancelFlag.set(true)
            },
        )
        assertEquals(false, bbExtractRes["ok"])
        assertEquals("CANCELLED", bbExtractRes["errorCode"])
        assertFalse(File(modelsDir, "cancel_ext_pack").exists())
        assertTrue(modelsDir.listFiles().orEmpty().none { it.name.endsWith(".import.tmp") })
        assertTrue(modelsDir.listFiles().orEmpty().none { it.name.startsWith(".bbpack_stage_") })
    }

    @Test
    fun importFromDocumentHandlesBbpackQttsAndRejectsBadNamesAndExtensions() {
        val modelsDir = tempFolder.newFolder("models_doc_import")

        // Valid .bbpack document import reports copying -> verifying -> extracting with file index 1/1.
        val bbpackBytes = buildTestCpuBbpackBytes(packId = "doc_cpu_pack")
        val bbStages = mutableListOf<String>()
        var bbTick = 0L
        val bbRes = LocalModelImporter.importFromDocument(
            queryMeta = { LocalModelImporter.DocumentMeta("doc_cpu_pack.bbpack", bbpackBytes.size.toLong()) },
            openStream = { ByteArrayInputStream(bbpackBytes) },
            modelsDir = modelsDir,
            clockMs = { bbTick += 200L; bbTick },
            freeSpaceProvider = { 10L * 1024 * 1024 * 1024 },
            onProgress = { stage, _, _, _, idx, total ->
                assertEquals(1, idx)
                assertEquals(1, total)
                bbStages.add(stage)
            },
        )
        assertEquals(true, bbRes["ok"])
        assertEquals(listOf("doc_cpu_pack"), bbRes["importedFiles"])
        assertTrue(bbStages.contains("copying"))
        assertTrue(bbStages.contains("verifying"))
        assertTrue(bbStages.contains("extracting"))

        // Valid .qtts document import succeeds with copying progress.
        val qttsBytes = validQttsBytes("doc-qtts-body")
        val qttsStages = mutableListOf<String>()
        val qttsRes = LocalModelImporter.importFromDocument(
            queryMeta = { LocalModelImporter.DocumentMeta("doc_model.qtts", qttsBytes.size.toLong()) },
            openStream = { ByteArrayInputStream(qttsBytes) },
            modelsDir = modelsDir,
            onProgress = { stage, _, _, _, idx, total ->
                assertEquals(1, idx)
                assertEquals(1, total)
                qttsStages.add(stage)
            },
        )
        assertEquals(true, qttsRes["ok"])
        assertEquals(listOf("doc_model.qtts"), qttsRes["importedFiles"])
        assertTrue(qttsStages.contains("copying"))
        assertTrue(File(modelsDir, "doc_model.qtts").isFile)

        // Unsupported extension is rejected with UNSUPPORTED_FORMAT.
        val badExtRes = LocalModelImporter.importFromDocument(
            queryMeta = { LocalModelImporter.DocumentMeta("notes.txt", 12L) },
            openStream = { ByteArrayInputStream("hello world!".toByteArray()) },
            modelsDir = modelsDir,
        )
        assertEquals(false, badExtRes["ok"])
        assertEquals("UNSUPPORTED_FORMAT", badExtRes["errorCode"])

        // Unsafe path traversal filename is rejected with INVALID_FILENAME.
        val badNameRes = LocalModelImporter.importFromDocument(
            queryMeta = { LocalModelImporter.DocumentMeta("../evil.qtts", 12L) },
            openStream = { ByteArrayInputStream(qttsBytes) },
            modelsDir = modelsDir,
        )
        assertEquals(false, badNameRes["ok"])
        assertEquals("INVALID_FILENAME", badNameRes["errorCode"])

        // Activation target preference: compatible .bbpack wins over .qtts.
        val preferred = pickLocalImportActivationTarget(
            imported = listOf("doc_model.qtts", "doc_cpu_pack"),
            modelsDir = modelsDir,
            boundaryDir = modelsDir,
            trustedPublicKeys = emptyList(),
            currentAppVersionCode = 0L,
            deviceHexagonArch = "",
        )
        assertEquals("doc_cpu_pack" to "doc_cpu_pack", preferred)

        // Fallback to .qtts when no compatible .bbpack is present.
        val fallback = pickLocalImportActivationTarget(
            imported = listOf("doc_model.qtts", "nonexistent_pack"),
            modelsDir = modelsDir,
            boundaryDir = modelsDir,
            trustedPublicKeys = emptyList(),
            currentAppVersionCode = 0L,
            deviceHexagonArch = "",
        )
        assertEquals("doc_model.qtts" to null, fallback)
    }

    @Test
    fun importStreamRejectsTruncatedHeaderShortStreamOversizedAndLowSpacePreservingExisting() {
        val modelsDir = tempFolder.newFolder("models_qtts_hardened")
        val existing = File(modelsDir, "model.qtts")
        val existingBytes = validQttsBytes("original-good-model")
        existing.writeBytes(existingBytes)

        // 1. Magic-only / < 128 byte truncated header rejected with BAD_MAGIC.
        val magicOnly = "QTTS0001short".toByteArray(Charsets.US_ASCII)
        val shortHdrRes = LocalModelImporter.importStream(
            input = ByteArrayInputStream(magicOnly),
            rawFileName = "model.qtts",
            modelsDir = modelsDir,
        )
        assertEquals(false, shortHdrRes["ok"])
        assertEquals("BAD_MAGIC", shortHdrRes["errorCode"])
        assertArrayEquals(existingBytes, existing.readBytes())
        assertTrue(modelsDir.listFiles().orEmpty().none { it.name.endsWith(".import.tmp") })

        // 2. Stream shorter than totalBytesHint rejected with IO_ERROR.
        val valid = validQttsBytes("new-content")
        val truncatedRes = LocalModelImporter.importStream(
            input = ByteArrayInputStream(valid),
            rawFileName = "model.qtts",
            modelsDir = modelsDir,
            totalBytesHint = valid.size + 512L,
        )
        assertEquals(false, truncatedRes["ok"])
        assertEquals("IO_ERROR", truncatedRes["errorCode"])
        assertArrayEquals(existingBytes, existing.readBytes())
        assertTrue(modelsDir.listFiles().orEmpty().none { it.name.endsWith(".import.tmp") })

        // 3. Oversized totalBytesHint and oversized stream rejected with FILE_TOO_LARGE.
        val bigHintRes = LocalModelImporter.importStream(
            input = ByteArrayInputStream(valid),
            rawFileName = "model.qtts",
            modelsDir = modelsDir,
            totalBytesHint = 1024L,
            maxModelBytes = 512L,
        )
        assertEquals(false, bigHintRes["ok"])
        assertEquals("FILE_TOO_LARGE", bigHintRes["errorCode"])
        val bigStreamRes = LocalModelImporter.importStream(
            input = ByteArrayInputStream(validQttsBytes("B".repeat(1024))),
            rawFileName = "model.qtts",
            modelsDir = modelsDir,
            maxModelBytes = 256L,
        )
        assertEquals(false, bigStreamRes["ok"])
        assertEquals("FILE_TOO_LARGE", bigStreamRes["errorCode"])
        assertArrayEquals(existingBytes, existing.readBytes())
        assertTrue(modelsDir.listFiles().orEmpty().none { it.name.endsWith(".import.tmp") })

        // 4. Low free space rejected with INSUFFICIENT_STORAGE.
        val lowSpaceRes = LocalModelImporter.importStream(
            input = ByteArrayInputStream(valid),
            rawFileName = "model.qtts",
            modelsDir = modelsDir,
            freeSpaceProvider = { ModelDownloadManager.MIN_DOWNLOAD_HEADROOM_BYTES - 1L },
        )
        assertEquals(false, lowSpaceRes["ok"])
        assertEquals("INSUFFICIENT_STORAGE", lowSpaceRes["errorCode"])
        assertArrayEquals(existingBytes, existing.readBytes())

        // 5. Full QTTS0001 header checks: bad version, bad CRC32, out-of-bounds section offset.
        fun mutateHeaderAndComputeCrc(base: ByteArray, recomputeCrc: Boolean, mutate: (java.nio.ByteBuffer) -> Unit): ByteArray {
            val copy = base.clone()
            val bb = java.nio.ByteBuffer.wrap(copy, 0, BbpackInstaller.QTTS_HEADER_BYTES)
                .order(java.nio.ByteOrder.LITTLE_ENDIAN)
            mutate(bb)
            if (recomputeCrc) {
                val crc = java.util.zip.CRC32()
                crc.update(copy, 0, 100)
                bb.putInt(100, crc.value.toInt())
            }
            return copy
        }

        val badVersion = mutateHeaderAndComputeCrc(valid, recomputeCrc = true) { it.putInt(8, 2) }
        val badVersionRes = LocalModelImporter.importStream(
            input = ByteArrayInputStream(badVersion),
            rawFileName = "model.qtts",
            modelsDir = modelsDir,
        )
        assertEquals(false, badVersionRes["ok"])
        assertEquals("BAD_MAGIC", badVersionRes["errorCode"])
        assertArrayEquals(existingBytes, existing.readBytes())

        val badCrc = mutateHeaderAndComputeCrc(valid, recomputeCrc = false) { it.putInt(100, it.getInt(100) xor 0x1) }
        val badCrcRes = LocalModelImporter.importStream(
            input = ByteArrayInputStream(badCrc),
            rawFileName = "model.qtts",
            modelsDir = modelsDir,
        )
        assertEquals(false, badCrcRes["ok"])
        assertEquals("BAD_MAGIC", badCrcRes["errorCode"])
        assertArrayEquals(existingBytes, existing.readBytes())

        val oobSection = mutateHeaderAndComputeCrc(valid, recomputeCrc = true) {
            it.putLong(40, valid.size.toLong()) // meta_size exceeds file_size - 128
        }
        val oobRes = LocalModelImporter.importStream(
            input = ByteArrayInputStream(oobSection),
            rawFileName = "model.qtts",
            modelsDir = modelsDir,
        )
        assertEquals(false, oobRes["ok"])
        assertEquals("BAD_MAGIC", oobRes["errorCode"])
        assertArrayEquals(existingBytes, existing.readBytes())

        val unaligned = mutateHeaderAndComputeCrc(valid, recomputeCrc = true) {
            it.putLong(32, 130L)
            it.putLong(40, 2L)
        }
        val unalignedRes = LocalModelImporter.importStream(
            input = ByteArrayInputStream(unaligned),
            rawFileName = "model.qtts",
            modelsDir = modelsDir,
        )
        assertEquals(false, unalignedRes["ok"])
        assertEquals("BAD_MAGIC", unalignedRes["errorCode"])
        assertArrayEquals(existingBytes, existing.readBytes())
        assertTrue(modelsDir.listFiles().orEmpty().none { it.name.endsWith(".import.tmp") })
    }

    @Test
    fun singleFileCommitSealsTokenAndCancelRunsCloseAndHookOutsideCommitLock() {
        val modelsDir = tempFolder.newFolder("models_commit_seal_and_offlock")
        val manager = ModelDownloadManager()
        val token = manager.acquireDownloadToken()!!
        val valid = validQttsBytes("sealed-single-file")
        val committedRes = LocalModelImporter.importFromDocument(
            queryMeta = { LocalModelImporter.DocumentMeta("sealed.qtts", valid.size.toLong()) },
            openStream = { ByteArrayInputStream(valid) },
            modelsDir = modelsDir,
            isCancelled = token::isCancelled,
            commitLock = manager.commitLock,
            onCommitted = token::markCommitted,
            attachCloseable = token::attachCloseable,
            detachCloseable = token::detachCloseable,
        )
        assertEquals(true, committedRes["ok"])
        assertFalse("Cancel after single-file commit must return false", manager.cancel(token))
        manager.releaseDownloadToken(token)

        // Verify close() and cancelHook() run strictly OUTSIDE commitLock.
        val token2 = manager.acquireDownloadToken()!!
        val handlesDone = CountDownLatch(2)
        var closeHeldLock: Boolean? = null
        var hookHeldLock: Boolean? = null
        token2.attachCloseable(
            AutoCloseable {
                closeHeldLock = Thread.holdsLock(manager.commitLock)
                handlesDone.countDown()
            },
        )
        token2.attachCancelHook {
            hookHeldLock = Thread.holdsLock(manager.commitLock)
            handlesDone.countDown()
        }
        assertTrue(manager.cancel(token2))
        assertTrue(handlesDone.await(5, TimeUnit.SECONDS))
        assertEquals(false, closeHeldLock)
        assertEquals(false, hookHeldLock)
        manager.releaseDownloadToken(token2)

        // Verify slow blocking close() does NOT block ModelDownloadManager.cancel() from returning.
        val token3 = manager.acquireDownloadToken()!!
        val closeEntered = CountDownLatch(1)
        val allowCloseExit = CountDownLatch(1)
        val closeFinished = CountDownLatch(1)
        token3.attachCloseable(
            AutoCloseable {
                closeEntered.countDown()
                allowCloseExit.await(5, TimeUnit.SECONDS)
                closeFinished.countDown()
            },
        )
        val t0 = System.nanoTime()
        assertTrue(manager.cancel(token3))
        val elapsedMs = TimeUnit.NANOSECONDS.toMillis(System.nanoTime() - t0)
        assertTrue("cancel() must return immediately without blocking on slow close(), took ${elapsedMs}ms", elapsedMs < 500L)
        assertTrue(closeEntered.await(5, TimeUnit.SECONDS))
        allowCloseExit.countDown()
        assertTrue(closeFinished.await(5, TimeUnit.SECONDS))
        manager.releaseDownloadToken(token3)
    }

    @Test
    fun cancelTokenClosesBlockingDocumentStreamImmediatelyAndCleansTempFile() {
        val modelsDir = tempFolder.newFolder("models_blocking_cancel")
        val existing = File(modelsDir, "blocking.qtts")
        val existingBytes = validQttsBytes("keep-existing")
        existing.writeBytes(existingBytes)

        val valid = validQttsBytes("X".repeat(1024))
        val enteredBlock = CountDownLatch(1)
        val closedLatch = CountDownLatch(1)
        val blockingStream = object : InputStream() {
            private var pos = 0

            override fun read(): Int {
                if (closedLatch.count == 0L) throw java.io.IOException("stream closed")
                return if (pos < valid.size) valid[pos++].toInt() and 0xFF else -1
            }

            override fun read(b: ByteArray, off: Int, len: Int): Int {
                if (pos == 0) {
                    val n = minOf(len, 16)
                    valid.copyInto(b, off, 0, n)
                    pos += n
                    return n
                }
                enteredBlock.countDown()
                if (closedLatch.await(5, TimeUnit.SECONDS)) {
                    throw java.io.IOException("closed by cancel")
                }
                return -1
            }

            override fun close() {
                closedLatch.countDown()
            }
        }

        val manager = ModelDownloadManager()
        val token = manager.acquireDownloadToken()!!
        val exec = Executors.newSingleThreadExecutor()
        try {
            val future = exec.submit<Map<String, Any?>> {
                LocalModelImporter.importFromDocument(
                    queryMeta = { LocalModelImporter.DocumentMeta("blocking.qtts", valid.size.toLong()) },
                    openStream = { blockingStream },
                    modelsDir = modelsDir,
                    isCancelled = token::isCancelled,
                    commitLock = manager.commitLock,
                    onCommitted = token::markCommitted,
                    attachCloseable = token::attachCloseable,
                    detachCloseable = token::detachCloseable,
                )
            }
            assertTrue(enteredBlock.await(5, TimeUnit.SECONDS))
            assertTrue(manager.cancel(token))
            assertTrue(closedLatch.await(5, TimeUnit.SECONDS))
            val res = future.get(5, TimeUnit.SECONDS)
            assertEquals(false, res["ok"])
            assertEquals("CANCELLED", res["errorCode"])
            assertArrayEquals(existingBytes, existing.readBytes())
            assertTrue(modelsDir.listFiles().orEmpty().none { it.name.endsWith(".import.tmp") })
        } finally {
            manager.releaseDownloadToken(token)
            exec.shutdownNow()
        }
    }

    @Test
    fun buildLocalImportProgressEventIsSanitizedAndIsolatedFromDownloadTracker() {
        val event = LocalModelImporter.buildLocalImportProgressEvent(
            sessionId = "imp_7",
            stage = "verifying",
            progress = 0.42,
            currentFileIndex = 1,
            totalFiles = 2,
        )
        assertEquals("local_import", event["source"])
        assertEquals("imp_7", event["sessionId"])
        assertEquals("verifying", event["state"])
        assertEquals(0.42, event["progress"] as Double, 1e-9)
        assertEquals(1, event["currentFileIndex"])
        assertEquals(2, event["totalFiles"])
        // Privacy: zero local filename or path keys in local import events.
        assertFalse(event.containsKey("fileName"))
        assertFalse(event.containsKey("path"))
        assertFalse(event.containsKey("downloadedBytes"))

        // Safe sessionId validation rejects traversal / spaces / oversized strings.
        assertTrue(LocalModelImporter.isSafeSessionId("imp_1"))
        assertTrue(LocalModelImporter.isSafeSessionId("abc-123_XYZ"))
        assertFalse(LocalModelImporter.isSafeSessionId(""))
        assertFalse(LocalModelImporter.isSafeSessionId("../bad"))
        assertFalse(LocalModelImporter.isSafeSessionId("has space"))
        assertFalse(LocalModelImporter.isSafeSessionId("a".repeat(65)))

        // ActiveDownloadTracker snapshot stays completely untouched by local import events.
        val tracker = ActiveDownloadTracker()
        assertNull(tracker.currentSnapshot())
    }

    @Test
    fun isHiddenOrTrashedSafDocumentFiltersTrashedPendingAndHiddenEntries() {
        val extStorage = "com.android.externalstorage.documents"
        val downloads = "com.android.providers.downloads.documents"
        val cloud = "com.example.cloud.documents"

        // ExternalStorageProvider: Android 11+ MediaStore-trashed file with stripped _display_name.
        assertTrue(
            LocalModelImporter.isHiddenOrTrashedSafDocument(
                "primary:Download/BellbirdFM/.trashed-1800496918-bellbird-ace-v79.bbpack",
                "bellbird-ace-v79.bbpack",
                extStorage,
            ),
        )
        // ExternalStorageProvider: trashed file at volume root.
        assertTrue(
            LocalModelImporter.isHiddenOrTrashedSafDocument(
                "primary:.trashed-1800496918-model.qtts",
                "model.qtts",
                extStorage,
            ),
        )
        // ExternalStorageProvider: pending MediaStore file and hidden parent folder.
        assertTrue(
            LocalModelImporter.isHiddenOrTrashedSafDocument(
                "primary:Download/.pending-1700000000-model.bbpack",
                "model.bbpack",
                extStorage,
            ),
        )
        assertTrue(
            LocalModelImporter.isHiddenOrTrashedSafDocument(
                "primary:Download/.Trash/model.bbpack",
                "model.bbpack",
                extStorage,
            ),
        )
        assertTrue(
            LocalModelImporter.isHiddenOrTrashedSafDocument(
                "primary:Download/BellbirdFM/.trashed-1800496918-model.bbpack/",
                "model.bbpack",
                extStorage,
            ),
        )
        // Second colon regression: only the first volume prefix colon is stripped.
        assertFalse(
            LocalModelImporter.isHiddenOrTrashedSafDocument(
                "primary:Download/name:.v2.bbpack",
                "name:.v2.bbpack",
                extStorage,
            ),
        )
        // ExternalStorageProvider: normal active files and mid-name dots.
        assertFalse(
            LocalModelImporter.isHiddenOrTrashedSafDocument(
                "primary:Download/BellbirdFM/bellbird-ace-v79-v2.bbpack",
                "bellbird-ace-v79-v2.bbpack",
                extStorage,
            ),
        )
        assertFalse(
            LocalModelImporter.isHiddenOrTrashedSafDocument(
                "primary:Download/v0.5.0/model.qtts",
                "model.qtts",
                extStorage,
            ),
        )
        assertFalse(
            LocalModelImporter.isHiddenOrTrashedSafDocument(
                "primary:Download/BellbirdFM/bellbird-ace-v79-v2.bbpack/",
                "bellbird-ace-v79-v2.bbpack",
                extStorage,
            ),
        )
        assertFalse(
            LocalModelImporter.isHiddenOrTrashedSafDocument(
                "primary:Download/BellbirdFM/model.bbpack",
                null,
                extStorage,
            ),
        )

        // DownloadsProvider: raw: paths are path-based; non-raw IDs stay opaque.
        assertTrue(
            LocalModelImporter.isHiddenOrTrashedSafDocument(
                "raw:/storage/emulated/0/Download/.trashed-1800496918-model.bbpack",
                "model.bbpack",
                downloads,
            ),
        )
        assertFalse(
            LocalModelImporter.isHiddenOrTrashedSafDocument(
                "raw:/storage/emulated/0/Download/model.bbpack",
                "model.bbpack",
                downloads,
            ),
        )
        assertTrue(
            LocalModelImporter.isHiddenOrTrashedSafDocument(
                "raw:/storage/emulated/0/Download/.hidden/model.bbpack",
                "model.bbpack",
                downloads,
            ),
        )
        assertFalse(
            LocalModelImporter.isHiddenOrTrashedSafDocument(
                "msf:12345",
                "model.bbpack",
                downloads,
            ),
        )

        // Opaque / unknown providers: arbitrary dot-segments in docId must NOT be rejected.
        assertFalse(
            LocalModelImporter.isHiddenOrTrashedSafDocument(
                "cloud:.token42",
                "model.bbpack",
                cloud,
            ),
        )
        assertFalse(
            LocalModelImporter.isHiddenOrTrashedSafDocument(
                "cloud:objects/.index/42",
                "model.bbpack",
                cloud,
            ),
        )
        assertFalse(
            LocalModelImporter.isHiddenOrTrashedSafDocument("document:987", "model.qtts"),
        )
        // Opaque provider with hidden displayName (raw and leading whitespace).
        assertTrue(
            LocalModelImporter.isHiddenOrTrashedSafDocument("msf:42", ".hidden.bbpack", cloud),
        )
        assertTrue(
            LocalModelImporter.isHiddenOrTrashedSafDocument("msf:42", " .hidden.bbpack", null),
        )
        // Opaque / unknown provider with explicit MediaStore trashed/pending marker on leaf.
        assertTrue(
            LocalModelImporter.isHiddenOrTrashedSafDocument(
                "cloud:.trashed-1800496918-model.bbpack",
                "model.bbpack",
                cloud,
            ),
        )
        assertTrue(
            LocalModelImporter.isHiddenOrTrashedSafDocument(
                "cloud:objects/.pending-1700000000-model.qtts",
                "model.qtts",
                null,
            ),
        )
        assertTrue(
            LocalModelImporter.isHiddenOrTrashedSafDocument(
                "unknown:folder/.trashed-1800496918-model.bbpack/",
                "model.bbpack",
                null,
            ),
        )
    }

    @Test
    fun shouldActivateDownloadedModelCoversActiveReplacedUninitializedAndInactiveCases() {
        assertEquals("ming-v3-v79", parseBbpackPackIdFromSourceKey("bbpack:ming-v3-v79:abcdef123456"))
        assertNull(parseBbpackPackIdFromSourceKey("private_files"))
        assertNull(parseBbpackPackIdFromSourceKey("bbpack:../escape:123"))

        // Active request always activates.
        assertTrue(
            shouldActivateDownloadedModel(
                activateRequested = true,
                engineInitialized = true,
                activeSourceKey = "bbpack:other-v79:111111111111",
                savedPackId = "ming-v4-v79",
                replacedPackIds = emptyList(),
            ),
        )
        // Uninitialized engine always activates even if caller passed activate=false.
        assertTrue(
            shouldActivateDownloadedModel(
                activateRequested = false,
                engineInitialized = false,
                activeSourceKey = null,
                savedPackId = "ming-v4-v79",
                replacedPackIds = emptyList(),
            ),
        )
        // Same packId currently running forces hot reload.
        assertTrue(
            shouldActivateDownloadedModel(
                activateRequested = false,
                engineInitialized = true,
                activeSourceKey = "bbpack:ming-v4-v79:111111111111",
                savedPackId = "ming-v4-v79",
                replacedPackIds = emptyList(),
            ),
        )
        // Cross-packId replacement of the currently running pack forces hot reload.
        assertTrue(
            shouldActivateDownloadedModel(
                activateRequested = false,
                engineInitialized = true,
                activeSourceKey = "bbpack:ming-v3-v79:111111111111",
                savedPackId = "ming-v4-v79",
                replacedPackIds = listOf("ming-v3-v79"),
            ),
        )
        // Strictly inactive model update leaves the running engine untouched.
        assertFalse(
            shouldActivateDownloadedModel(
                activateRequested = false,
                engineInitialized = true,
                activeSourceKey = "bbpack:ming-v4-v79:111111111111",
                savedPackId = "ace-flash-v8-v79",
                replacedPackIds = listOf("ace-flash-v7-v79"),
            ),
        )
    }

    @Test
    fun coordinatePostDownloadActivationForcesReloadWhenTargetSwitchedInConcurrently() {
        val coordinator = ModelSwitchCoordinator()

        // 1. User switched concurrently to the SAME packId while downloading -> stale seq MUST force reload.
        val staleSeq1 = coordinator.allocateSeq()
        coordinator.allocateSeq() // Concurrent selectLocalModel to same pack.
        val outcomeSame = coordinatePostDownloadActivation(
            coordinator = coordinator,
            downloadSwitchSeq = staleSeq1,
            activateRequested = false,
            savedPackId = "ming-v4-v79",
            replacedPackIds = listOf("ming-v3-v79"),
            isEngineInitialized = { true },
            readActiveSourceKey = { "bbpack:ming-v3-v79:111111111111" },
            onActivate = { "RELOADED" },
            onSuperseded = { "SUPERSEDED" },
            onSkipInactive = { "SKIPPED" },
        )
        assertEquals("RELOADED", outcomeSame)

        // 2. User switched concurrently to a DIFFERENT model -> stale seq MUST be superseded.
        val staleSeq2 = coordinator.allocateSeq()
        coordinator.allocateSeq() // Concurrent selectLocalModel to another pack.
        val outcomeOther = coordinatePostDownloadActivation(
            coordinator = coordinator,
            downloadSwitchSeq = staleSeq2,
            activateRequested = true,
            savedPackId = "ming-v4-v79",
            replacedPackIds = listOf("ming-v3-v79"),
            isEngineInitialized = { true },
            readActiveSourceKey = { "bbpack:ace-flash-v8-v79:222222222222" },
            onActivate = { "RELOADED" },
            onSuperseded = { "SUPERSEDED" },
            onSkipInactive = { "SKIPPED" },
        )
        assertEquals("SUPERSEDED", outcomeOther)

        // 3. Inactive update when another model is active skips reload cleanly.
        val latestSeq = coordinator.allocateSeq()
        val outcomeInactive = coordinatePostDownloadActivation(
            coordinator = coordinator,
            downloadSwitchSeq = latestSeq,
            activateRequested = false,
            savedPackId = "ace-flash-v8-v79",
            replacedPackIds = listOf("ace-flash-v7-v79"),
            isEngineInitialized = { true },
            readActiveSourceKey = { "bbpack:ming-v4-v79:111111111111" },
            onActivate = { "RELOADED" },
            onSuperseded = { "SUPERSEDED" },
            onSkipInactive = { "SKIPPED" },
        )
        assertEquals("SKIPPED", outcomeInactive)
    }

    @Test
    fun resolveMigratedPreferredLocalModelAndForcedOutcomeNormalization() {
        // Migrates only when preference still targets one of replacedPackIds.
        assertEquals(
            "ming-v4-v79",
            resolveMigratedPreferredLocalModel(
                currentPreferred = "ming-v3-v79",
                replacedPackIds = listOf("ming-v3-v79"),
                savedPackId = "ming-v4-v79",
            ),
        )
        assertEquals(
            "ming-v4-v79",
            resolveMigratedPreferredLocalModel(
                currentPreferred = "ming-v3-v79/model.qtts",
                replacedPackIds = listOf("ming-v3-v79"),
                savedPackId = "ming-v4-v79",
            ),
        )
        // Must NOT overwrite a concurrent selectLocalModel preference.
        assertNull(
            resolveMigratedPreferredLocalModel(
                currentPreferred = "ace-flash-v8-v79",
                replacedPackIds = listOf("ming-v3-v79"),
                savedPackId = "ming-v4-v79",
            ),
        )
        assertNull(
            resolveMigratedPreferredLocalModel(
                currentPreferred = null,
                replacedPackIds = listOf("ming-v3-v79"),
                savedPackId = "ming-v4-v79",
            ),
        )

        // Forced reload returning neither initialized nor requiresRestart nor error becomes RELOAD_FAILED.
        assertEquals(
            Triple(false, false, "RELOAD_FAILED"),
            normalizeForcedActivationOutcome(Triple(false, false, null)),
        )
        assertEquals(
            Triple(false, true, null),
            normalizeForcedActivationOutcome(Triple(false, true, null)),
        )
        assertEquals(
            Triple(true, false, null),
            normalizeForcedActivationOutcome(Triple(true, false, null)),
        )
        assertEquals(
            Triple(false, false, "RELOAD_DRAIN_TIMEOUT"),
            normalizeForcedActivationOutcome(Triple(false, false, "RELOAD_DRAIN_TIMEOUT")),
        )

        // Drain-timeout rollback must remap a deleted replacedPackId to savedPackId while preserving unrelated preferences.
        assertEquals(
            "ming-v4-v79",
            resolveDrainRollbackPreferredLocalModel(
                prevPreferred = "ming-v3-v79",
                replacedPackIds = listOf("ming-v3-v79"),
                savedPackId = "ming-v4-v79",
            ),
        )
        assertEquals(
            "ming-v4-v79",
            resolveDrainRollbackPreferredLocalModel(
                prevPreferred = "ming-v3-v79/model.qtts",
                replacedPackIds = listOf("ming-v3-v79"),
                savedPackId = "ming-v4-v79",
            ),
        )
        assertEquals(
            "ace-flash-v8-v79",
            resolveDrainRollbackPreferredLocalModel(
                prevPreferred = "ace-flash-v8-v79",
                replacedPackIds = listOf("ming-v3-v79"),
                savedPackId = "ming-v4-v79",
            ),
        )
        assertNull(
            resolveDrainRollbackPreferredLocalModel(
                prevPreferred = null,
                replacedPackIds = listOf("ming-v3-v79"),
                savedPackId = "ming-v4-v79",
            ),
        )
    }
}
