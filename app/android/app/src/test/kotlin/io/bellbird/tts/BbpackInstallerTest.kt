package io.bellbird.tts

import io.bellbird.tts.engine.ModelSourceBundle
import io.bellbird.tts.engine.ModelSourceTier
import io.bellbird.tts.engine.prioritizeExplicitLocalModel
import io.bellbird.tts.packaging.BbpackInstallResult
import io.bellbird.tts.packaging.BbpackInstaller
import io.bellbird.tts.packaging.Ed25519Verifier
import io.bellbird.tts.packaging.InstalledBbpack
import io.bellbird.tts.packaging.LocalModelImporter
import io.bellbird.tts.packaging.ModelDownloadManager
import java.io.ByteArrayInputStream
import java.io.File
import java.io.FileOutputStream
import java.net.HttpURLConnection
import java.net.URL
import java.nio.charset.StandardCharsets
import java.nio.file.Files
import java.security.MessageDigest
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

class BbpackInstallerTest {

    @get:Rule
    val tempFolder = TemporaryFolder()

    companion object {
        private const val TEST_PUB_HEX =
            "45e75ae2824b100b5dad308bfa1eecd58762dd9720078b76ea8479cf0b9651c7"
        private const val FP_HEX = "0123456789abcdef0123456789abcdef"
        private const val ACCEL_MANIFEST_JSON =
            """{"backend_id":"qnn","files":{"graph.bin":"94378cdf12c85037b85066cc402f0a0889ea7479da0caad07c06ad008aa7c7a8"},"schema_version":1}"""
        private const val M1_JSON =
            """{"accelBackend":"qnn","files":{"accel/qnn/accel_bundle_manifest.json":"d62bbac362a02fb5262144a5aec444e67a5305a16cba204c02f2e7463e687811","accel/qnn/graph.bin":"94378cdf12c85037b85066cc402f0a0889ea7479da0caad07c06ad008aa7c7a8","model.qtts":"4e1dd8e74605191ef96a5d078bb97a8b93f422da0c0e6d94fde2a99b72ecdc78"},"minAppVersionCode":10,"modelFile":"model.qtts","modelFp":"0123456789abcdef0123456789abcdef","modelId":"voxcpm2","packId":"voxcpm2-v4-v79","packSchemaVersion":1,"packVersion":"model-v4","qnnSdkVersion":"2.48.40","targetArch":"v79"}"""
        private const val SIG1_HEX =
            "c0e1dc1549734b41f84ac70d3b37e31d8aad8244da3a18d5f2bdc5ebedd4826223ee8f75ec090a5cca5ea33265cf313f20824c0c16a6b276e89a3fb300570407"
        private const val M2_JSON =
            """{"accelBackend":"qnn","files":{"accel/qnn/accel_bundle_manifest.json":"d62bbac362a02fb5262144a5aec444e67a5305a16cba204c02f2e7463e687811","accel/qnn/graph.bin":"94378cdf12c85037b85066cc402f0a0889ea7479da0caad07c06ad008aa7c7a8","model.qtts":"4e1dd8e74605191ef96a5d078bb97a8b93f422da0c0e6d94fde2a99b72ecdc78"},"minAppVersionCode":10,"modelFile":"model.qtts","modelFp":"0123456789abcdef0123456789abcdef","modelId":"voxcpm2","packId":"voxcpm2-v4-v79","packSchemaVersion":1,"packVersion":"model-v5","qnnSdkVersion":"2.48.40","targetArch":"v79"}"""
        private const val SIG2_HEX =
            "43e8f442cbd9e39a5b7aafe785b0cbc2bbe6b64331f4d2cebbdbc4bd38f18bd35fdd4565a8da6fca11c6ac1f362b82c7e911ac9aca25678003599da8b1504d00"
        private const val M81_JSON =
            """{"accelBackend":"qnn","files":{"accel/qnn/accel_bundle_manifest.json":"d62bbac362a02fb5262144a5aec444e67a5305a16cba204c02f2e7463e687811","accel/qnn/graph.bin":"94378cdf12c85037b85066cc402f0a0889ea7479da0caad07c06ad008aa7c7a8","model.qtts":"4e1dd8e74605191ef96a5d078bb97a8b93f422da0c0e6d94fde2a99b72ecdc78"},"minAppVersionCode":10,"modelFile":"model.qtts","modelFp":"0123456789abcdef0123456789abcdef","modelId":"voxcpm2","packId":"voxcpm2-v4-v81","packSchemaVersion":1,"packVersion":"model-v4","qnnSdkVersion":"2.48.40","targetArch":"v81"}"""
        private const val SIG81_HEX =
            "1dc32659c088a371b07992791924501fee9f81e1b06e67ab8bb9bdce642fdfe5e04fa1842133650defb8fa7d8bb70839d6b4b7944475cc4d4d75576fa121ec05"

        private val TRUSTED_KEYS = Ed25519Verifier.parseTrustedPublicKeys(TEST_PUB_HEX)
    }

    private fun qttsBytes(fpHex: String = FP_HEX, body: ByteArray = "qtts-test-payload".toByteArray(StandardCharsets.UTF_8)): ByteArray {
        val hdr = ByteArray(128)
        "QTTS0001".toByteArray(StandardCharsets.US_ASCII).copyInto(hdr, 0)
        hdr[8] = 1
        Ed25519Verifier.hexToBytes(fpHex).copyInto(hdr, 16)
        return hdr + body
    }

    private fun sha256Hex(bytes: ByteArray): String =
        MessageDigest.getInstance("SHA-256").digest(bytes).joinToString("") { "%02x".format(it) }

    private fun writeZip(target: File, entries: List<Pair<String, ByteArray>>): File {
        ZipOutputStream(FileOutputStream(target)).use { zos ->
            for ((name, bytes) in entries) {
                zos.putNextEntry(ZipEntry(name))
                zos.write(bytes)
                zos.closeEntry()
            }
        }
        return target
    }

    private fun validSignedNpuZip(
        target: File,
        manifestJson: String = M1_JSON,
        sigHex: String? = SIG1_HEX,
        graphBytes: ByteArray = "qnn-graph-data-v1".toByteArray(StandardCharsets.UTF_8),
        extraEntries: List<Pair<String, ByteArray>> = emptyList(),
    ): File {
        val entries = mutableListOf(
            "pack_manifest.json" to manifestJson.toByteArray(StandardCharsets.UTF_8),
            "model.qtts" to qttsBytes(),
            "accel/qnn/graph.bin" to graphBytes,
            "accel/qnn/accel_bundle_manifest.json" to ACCEL_MANIFEST_JSON.toByteArray(StandardCharsets.UTF_8),
        )
        if (sigHex != null) {
            entries.add("pack_manifest.sig" to sigHex.toByteArray(StandardCharsets.US_ASCII))
        }
        entries.addAll(extraEntries)
        return writeZip(target, entries)
    }

    private fun unsignedCpuZip(target: File, packId: String = "voxcpm2-cpu"): File {
        val model = qttsBytes(body = "cpu-only-payload".toByteArray(StandardCharsets.UTF_8))
        val modelSha = sha256Hex(model)
        val manifest =
            """{"accelBackend":"none","files":{"model.qtts":"$modelSha"},"minAppVersionCode":1,"modelFile":"model.qtts","modelFp":"$FP_HEX","modelId":"voxcpm2","packId":"$packId","packSchemaVersion":1,"packVersion":"cpu-v1","qnnSdkVersion":"","targetArch":"cpu"}"""
        return writeZip(
            target,
            listOf(
                "pack_manifest.json" to manifest.toByteArray(StandardCharsets.UTF_8),
                "model.qtts" to model,
            ),
        )
    }

    @Test
    fun signedNpuPackInstallsVerifiesAndEnablesAccel() {
        val base = tempFolder.newFolder("signed_ok")
        val modelsDir = File(base, "models")
        val zip = validSignedNpuZip(File(base, "v4.bbpack"))

        val res = BbpackInstaller.installFromZip(
            zipFile = zip,
            modelsDir = modelsDir,
            boundaryDir = base,
            trustedPublicKeys = TRUSTED_KEYS,
            currentAppVersionCode = 10L,
            deviceHexagonArch = "v79", deviceNativeFp16 = "supported", devicePhysicalVtcmMb = 8,
        )
        assertTrue(res.ok)
        assertEquals("OK", res.code)
        assertEquals("voxcpm2-v4-v79", res.packId)
        assertEquals("model.qtts", res.modelFile)
        assertTrue(res.hasAccel)

        val verified = BbpackInstaller.verifyInstalledPackDir(
            packDir = File(modelsDir, "voxcpm2-v4-v79"),
            boundaryDir = base,
            trustedPublicKeys = TRUSTED_KEYS,
            currentAppVersionCode = 10L,
            deviceHexagonArch = "v79", deviceNativeFp16 = "supported", devicePhysicalVtcmMb = 8,
        )
        assertNotNull(verified)
        assertTrue(verified!!.signatureVerified)
        assertTrue(verified.allowsSourceAccel)
        assertTrue(verified.compatible)
        assertTrue(verified.sourceKey.startsWith("bbpack:voxcpm2-v4-v79:"))

        val listed = BbpackInstaller.listInstalledPacks(
            modelsDir = modelsDir,
            boundaryDir = base,
            trustedPublicKeys = TRUSTED_KEYS,
            currentAppVersionCode = 10L,
            deviceHexagonArch = "v79", deviceNativeFp16 = "supported", devicePhysicalVtcmMb = 8,
        )
        assertEquals(1, listed.size)
        assertEquals("bbpack", listed[0].toLocalModelMap()["format"])
        assertEquals(true, listed[0].toLocalModelMap()["hasAccel"])
    }

    @Test
    fun unsignedNpuPackRejectedWhileUnsignedCpuPackAllowedWithoutAccel() {
        val base = tempFolder.newFolder("unsigned_check")
        val modelsDir = File(base, "models")
        val unsignedNpu = validSignedNpuZip(File(base, "npu_unsigned.bbpack"), sigHex = null)

        val npuRes = BbpackInstaller.installFromZip(
            zipFile = unsignedNpu,
            modelsDir = modelsDir,
            boundaryDir = base,
            trustedPublicKeys = TRUSTED_KEYS,
            currentAppVersionCode = 10L,
            deviceHexagonArch = "v79", deviceNativeFp16 = "supported", devicePhysicalVtcmMb = 8,
        )
        assertFalse(npuRes.ok)
        assertEquals("UNTRUSTED_SIGNATURE", npuRes.code)
        assertFalse(File(modelsDir, "voxcpm2-v4-v79").exists())

        val cpuZip = unsignedCpuZip(File(base, "cpu.bbpack"))
        val cpuRes = BbpackInstaller.installFromZip(
            zipFile = cpuZip,
            modelsDir = modelsDir,
            boundaryDir = base,
            trustedPublicKeys = TRUSTED_KEYS,
            currentAppVersionCode = 10L,
            deviceHexagonArch = "v79", deviceNativeFp16 = "supported", devicePhysicalVtcmMb = 8,
        )
        assertTrue(cpuRes.ok)
        assertFalse(cpuRes.hasAccel)

        val verifiedCpu = BbpackInstaller.verifyInstalledPackDir(
            packDir = File(modelsDir, "voxcpm2-cpu"),
            boundaryDir = base,
            trustedPublicKeys = TRUSTED_KEYS,
            currentAppVersionCode = 10L,
            deviceHexagonArch = "v79", deviceNativeFp16 = "supported", devicePhysicalVtcmMb = 8,
        )
        assertNotNull(verifiedCpu)
        assertFalse(verifiedCpu!!.allowsSourceAccel)
        assertTrue(verifiedCpu.compatible)
    }

    @Test
    fun rejectsTamperedFileStrayEntryAndZipSlip() {
        val base = tempFolder.newFolder("bad_zips")
        val modelsDir = File(base, "models")

        val tampered = validSignedNpuZip(
            File(base, "tampered.bbpack"),
            graphBytes = "tampered-graph-vX".toByteArray(StandardCharsets.UTF_8),
        )
        assertEquals(
            "SHA256_MISMATCH",
            BbpackInstaller.installFromZip(tampered, modelsDir, base, TRUSTED_KEYS, 10L, "v79", "supported", 8).code,
        )

        val stray = validSignedNpuZip(
            File(base, "stray.bbpack"),
            extraEntries = listOf("voices/extra.wav" to "extra".toByteArray(StandardCharsets.UTF_8)),
        )
        assertEquals(
            "MANIFEST_FILE_MISMATCH",
            BbpackInstaller.installFromZip(stray, modelsDir, base, TRUSTED_KEYS, 10L, "v79", "supported", 8).code,
        )

        val zipSlip = validSignedNpuZip(
            File(base, "slip.bbpack"),
            extraEntries = listOf("../evil.txt" to "boom".toByteArray(StandardCharsets.UTF_8)),
        )
        assertEquals(
            "PATH_TRAVERSAL",
            BbpackInstaller.installFromZip(zipSlip, modelsDir, base, TRUSTED_KEYS, 10L, "v79", "supported", 8).code,
        )
        assertFalse(File(base, "evil.txt").exists())
    }

    @Test
    fun enforcesMinAppVersionCodeAndTargetArchCompatibility() {
        val base = tempFolder.newFolder("compat_check")
        val modelsDir = File(base, "models")

        val v79Zip = validSignedNpuZip(File(base, "v79.bbpack"))
        assertEquals(
            "APP_UPDATE_REQUIRED",
            BbpackInstaller.installFromZip(v79Zip, modelsDir, base, TRUSTED_KEYS, 9L, "v79", "supported", 8).code,
        )

        val v81Zip = validSignedNpuZip(File(base, "v81.bbpack"), manifestJson = M81_JSON, sigHex = SIG81_HEX)
        assertEquals(
            "ARCH_INCOMPATIBLE",
            BbpackInstaller.installFromZip(v81Zip, modelsDir, base, TRUSTED_KEYS, 10L, "v79", "supported", 8).code,
        )
    }

    @Test
    fun atomicReplaceUpgradesCleanlyAndKeepsOldPackOnFailedUpgrade() {
        val base = tempFolder.newFolder("atomic_upgrade")
        val modelsDir = File(base, "models")

        val v1 = validSignedNpuZip(File(base, "v1.bbpack"), manifestJson = M1_JSON, sigHex = SIG1_HEX)
        assertTrue(BbpackInstaller.installFromZip(v1, modelsDir, base, TRUSTED_KEYS, 10L, "v79", "supported", 8).ok)
        assertEquals(
            "model-v4",
            BbpackInstaller.verifyInstalledPackDir(File(modelsDir, "voxcpm2-v4-v79"), base, TRUSTED_KEYS, 10L, "v79")!!.manifest.packVersion,
        )

        // Bad upgrade (tampered) must fail and preserve model-v4 intact.
        val badV2 = validSignedNpuZip(
            File(base, "v2_bad.bbpack"),
            manifestJson = M2_JSON,
            sigHex = SIG2_HEX,
            graphBytes = "corrupted".toByteArray(StandardCharsets.UTF_8),
        )
        assertFalse(BbpackInstaller.installFromZip(badV2, modelsDir, base, TRUSTED_KEYS, 10L, "v79", "supported", 8).ok)
        assertEquals(
            "model-v4",
            BbpackInstaller.verifyInstalledPackDir(File(modelsDir, "voxcpm2-v4-v79"), base, TRUSTED_KEYS, 10L, "v79")!!.manifest.packVersion,
        )

        // Valid upgrade atomically replaces model-v4 with model-v5.
        val v2 = validSignedNpuZip(File(base, "v2.bbpack"), manifestJson = M2_JSON, sigHex = SIG2_HEX)
        assertTrue(BbpackInstaller.installFromZip(v2, modelsDir, base, TRUSTED_KEYS, 10L, "v79", "supported", 8).ok)
        assertEquals(
            "model-v5",
            BbpackInstaller.verifyInstalledPackDir(File(modelsDir, "voxcpm2-v4-v79"), base, TRUSTED_KEYS, 10L, "v79")!!.manifest.packVersion,
        )
    }

    @Test
    fun loadTimeVerificationDisablesAccelWhenDiskFileTamperedOrSignatureRemoved() {
        val base = tempFolder.newFolder("load_verify")
        val modelsDir = File(base, "models")
        val zip = validSignedNpuZip(File(base, "v4.bbpack"))
        assertTrue(BbpackInstaller.installFromZip(zip, modelsDir, base, TRUSTED_KEYS, 10L, "v79", "supported", 8).ok)

        val packDir = File(modelsDir, "voxcpm2-v4-v79")
        val graph = File(packDir, "accel/qnn/graph.bin")
        val original = graph.readBytes()
        graph.writeBytes("tampered!".toByteArray(StandardCharsets.UTF_8))
        val afterTamper = BbpackInstaller.verifyInstalledPackDir(packDir, base, TRUSTED_KEYS, 10L, "v79", "supported", 8)
        assertNotNull(afterTamper)
        assertFalse(afterTamper!!.allowsSourceAccel)

        graph.writeBytes(original)
        val sigFile = File(packDir, "pack_manifest.sig")
        assertTrue(sigFile.delete())
        val afterNoSig = BbpackInstaller.verifyInstalledPackDir(packDir, base, TRUSTED_KEYS, 10L, "v79", "supported", 8)
        assertNotNull(afterNoSig)
        assertFalse(afterNoSig!!.signatureVerified)
        assertFalse(afterNoSig.allowsSourceAccel)
    }

    @Test
    fun deleteInstalledPackRejectsTraversalAndSymlinks() {
        val base = tempFolder.newFolder("delete_check")
        val modelsDir = File(base, "models")
        val outside = File(base, "outside").apply { mkdirs() }
        File(outside, "keep.txt").writeText("safe")

        assertFalse(BbpackInstaller.deleteInstalledPack(modelsDir, "../outside", base))
        assertTrue(File(outside, "keep.txt").exists())

        val zip = unsignedCpuZip(File(base, "cpu.bbpack"))
        assertTrue(BbpackInstaller.installFromZip(zip, modelsDir, base, TRUSTED_KEYS, 10L, "v79", "supported", 8).ok)
        val symLink = File(modelsDir, "sym-pack")
        Files.createSymbolicLink(symLink.toPath(), outside.toPath())
        assertFalse(BbpackInstaller.deleteInstalledPack(modelsDir, "sym-pack", base))
        assertTrue(File(outside, "keep.txt").exists())

        assertTrue(BbpackInstaller.deleteInstalledPack(modelsDir, "voxcpm2-cpu", base))
        assertFalse(File(modelsDir, "voxcpm2-cpu").exists())
        assertNull(BbpackInstaller.verifyInstalledPackDir(File(modelsDir, "voxcpm2-cpu"), base, TRUSTED_KEYS, 10L, "v79"))
    }

    @Test
    fun insufficientStorageGuardRejectsInstall() {
        val base = tempFolder.newFolder("space_check")
        val modelsDir = File(base, "models")
        val zip = unsignedCpuZip(File(base, "cpu.bbpack"))

        val res = BbpackInstaller.installFromZip(
            zipFile = zip,
            modelsDir = modelsDir,
            boundaryDir = base,
            trustedPublicKeys = TRUSTED_KEYS,
            currentAppVersionCode = 10L,
            deviceHexagonArch = "v79", deviceNativeFp16 = "supported", devicePhysicalVtcmMb = 8,
            freeSpaceProvider = { 1024L },
        )
        assertFalse(res.ok)
        assertEquals("INSUFFICIENT_STORAGE", res.code)
        assertFalse(BbpackInstaller.hasSufficientFreeSpace(modelsDir, 1_000_000_000L) { 2_000_000_000L })
        assertTrue(BbpackInstaller.hasSufficientFreeSpace(modelsDir, 1_000_000_000L) { 2_300_000_000L })
    }

    @Test
    fun downloadModelInstallsSignedBbpackAndDeletesTempArchive() {
        val base = tempFolder.newFolder("dl_bbpack")
        val modelsDir = File(base, "models")
        val zipBytes = validSignedNpuZip(File(base, "src.bbpack")).readBytes()
        val sha = sha256Hex(zipBytes)
        val url = "https://modelscope.cn/models/KeanjiX/bellbird/resolve/master/voxcpm2-v4-v79.bbpack"

        val manager = ModelDownloadManager(
            connectionOpener = { u ->
                object : HttpURLConnection(u) {
                    override fun connect() {}
                    override fun disconnect() {}
                    override fun usingProxy(): Boolean = false
                    override fun getResponseCode(): Int = HTTP_OK
                    override fun getContentLengthLong(): Long = zipBytes.size.toLong()
                    override fun getInputStream() = ByteArrayInputStream(zipBytes)
                }
            },
        )
        val res = manager.downloadModel(
            url = url,
            fileName = "voxcpm2-v4-v79.bbpack",
            expectedSha256 = sha,
            modelsDir = modelsDir,
            boundaryDir = base,
            trustedPublicKeys = TRUSTED_KEYS,
            currentAppVersionCode = 10L,
            deviceHexagonArch = "v79", deviceNativeFp16 = "supported", devicePhysicalVtcmMb = 8,
        ) {}
        assertEquals(true, res["ok"])
        assertEquals("voxcpm2-v4-v79", res["packId"])
        assertEquals(true, res["hasAccel"])
        assertEquals("bbpack", res["format"])
        assertTrue(File(modelsDir, "voxcpm2-v4-v79/model.qtts").isFile)
        // Temp archive must be deleted after install.
        val leftover = modelsDir.listFiles().orEmpty().filter { it.name.endsWith(".part") || it.name.endsWith(".bbpack") }
        assertTrue("Expected no leftover temp archives, got $leftover", leftover.isEmpty())
    }

    @Test
    fun signedAccelPlanRejectsExtraOrTamperedAccelManifestAndExtraFile() {
        val base = tempFolder.newFolder("b1_accel_toctou")
        val modelsDir = File(base, "models")
        val zip = validSignedNpuZip(File(base, "v4.bbpack"))
        assertTrue(BbpackInstaller.installFromZip(zip, modelsDir, base, TRUSTED_KEYS, 10L, "v79", "supported", 8).ok)

        val packDir = File(modelsDir, "voxcpm2-v4-v79")
        val verified = BbpackInstaller.verifyInstalledPackDir(packDir, base, TRUSTED_KEYS, 10L, "v79", "supported", 8)!!
        assertTrue(verified.allowsSourceAccel)
        assertEquals(
            setOf("graph.bin", "accel_bundle_manifest.json"),
            verified.signedAccelFiles.keys,
        )

        // Valid signed accel manifest passes resolveSignedBbpackAccelPlan.
        val validPlan = BbpackInstaller.resolveSignedBbpackAccelPlan(
            accelBackend = "qnn",
            signedAccelFiles = verified.signedAccelFiles,
            readManifestBytes = { ACCEL_MANIFEST_JSON.toByteArray(StandardCharsets.UTF_8) },
            fallbackStamp = "fb",
        )
        assertNotNull(validPlan)

        // Tampered accel_bundle_manifest.json fails closed.
        assertNull(
            BbpackInstaller.resolveSignedBbpackAccelPlan(
                accelBackend = "qnn",
                signedAccelFiles = verified.signedAccelFiles,
                readManifestBytes = {
                    """{"backend_id":"qnn","files":{"graph.bin":"${"0".repeat(64)}"},"schema_version":1}"""
                        .toByteArray(StandardCharsets.UTF_8)
                },
                fallbackStamp = "fb",
            ),
        )

        // Extra rogue file placed inside accel/qnn/ causes verifyInstalledPackDir to fail closed.
        val rogue = File(packDir, "accel/qnn/evil.bin")
        rogue.writeText("rogue")
        val afterExtra = BbpackInstaller.verifyInstalledPackDir(packDir, base, TRUSTED_KEYS, 10L, "v79", "supported", 8)!!
        assertFalse(afterExtra.allowsSourceAccel)
        assertTrue(afterExtra.signedAccelFiles.isEmpty())
    }

    @Test
    fun packIdRejectsExtensionsAndDotsAndDetectsFileConflict() {
        assertFalse(BbpackInstaller.isSafePackId("foo.qtts"))
        assertFalse(BbpackInstaller.isSafePackId("foo.bbpack"))
        assertFalse(BbpackInstaller.isSafePackId("foo.bar"))
        assertTrue(BbpackInstaller.isSafePackId("voxcpm2-v4-v79"))

        val base = tempFolder.newFolder("b2_conflict")
        val modelsDir = File(base, "models").apply { mkdirs() }
        // Place a regular file with the same name as packId.
        File(modelsDir, "voxcpm2-cpu").writeBytes(qttsBytes())
        val zip = unsignedCpuZip(File(base, "cpu.bbpack"), packId = "voxcpm2-cpu")
        val res = BbpackInstaller.installFromZip(zip, modelsDir, base, TRUSTED_KEYS, 10L, "v79", "supported", 8)
        assertFalse(res.ok)
        assertEquals("CONFLICT_WITH_FILE", res.code)
        assertTrue(File(modelsDir, "voxcpm2-cpu").isFile)
    }

    @Test
    fun installRespectsCancelCallbackAndDoesNotHoldCommitLockDuringExtraction() {
        val base = tempFolder.newFolder("b3_cancel")
        val modelsDir = File(base, "models")
        val zip = unsignedCpuZip(File(base, "cpu.bbpack"))
        var checks = 0
        val res = BbpackInstaller.installFromZip(
            zipFile = zip,
            modelsDir = modelsDir,
            boundaryDir = base,
            trustedPublicKeys = TRUSTED_KEYS,
            currentAppVersionCode = 10L,
            deviceHexagonArch = "v79", deviceNativeFp16 = "supported", devicePhysicalVtcmMb = 8,
            isCancelled = {
                checks += 1
                checks >= 2
            },
            commitLock = Any(),
        )
        assertFalse(res.ok)
        assertEquals("CANCELLED", res.code)
        assertFalse(File(modelsDir, "voxcpm2-cpu").exists())
    }

    @Test
    fun prioritizeExplicitLocalModelSeparatesBareQttsFromBbpack() {
        val bbpackSource = ModelSourceBundle(
            tier = ModelSourceTier.PRIVATE_FILES_DIR,
            sourceLabel = "bbpack voxcpm2-v4-v79",
            modelNames = listOf("model.qtts"),
            allowsSourceAccel = true,
            payload = "bbpack",
            sourceKey = "bbpack:voxcpm2-v4-v79:abcdef012345",
        )
        val bareQttsSource = ModelSourceBundle(
            tier = ModelSourceTier.PRIVATE_FILES_DIR,
            sourceLabel = "local file",
            modelNames = listOf("model.qtts"),
            allowsSourceAccel = false,
            payload = "bare",
            sourceKey = "private_files",
        )
        val ordered = listOf(bbpackSource, bareQttsSource)

        // Selecting bare "model.qtts" must promote bareQttsSource, NOT bbpackSource.
        assertEquals(
            "private_files",
            prioritizeExplicitLocalModel(ordered, "model.qtts").first().sourceKey,
        )
        // Selecting packId promotes bbpackSource.
        assertEquals(
            bbpackSource.sourceKey,
            prioritizeExplicitLocalModel(listOf(bareQttsSource, bbpackSource), "voxcpm2-v4-v79").first().sourceKey,
        )
    }

    @Test
    fun recoverInterruptedSwapsRestoresBackupAndDeletesStaleBackup() {
        val base = tempFolder.newFolder("b6_recover")
        val modelsDir = File(base, "models").apply { mkdirs() }

        // Case 1: target missing, backup exists -> restored.
        val bak1 = File(modelsDir, ".bbpack_backup_pack-a").apply { mkdirs() }
        File(bak1, "marker.txt").writeText("restored")
        BbpackInstaller.recoverInterruptedSwaps(modelsDir, base)
        assertFalse(bak1.exists())
        assertEquals("restored", File(modelsDir, "pack-a/marker.txt").readText())

        // Case 2: both target and backup exist -> stale backup removed.
        val bak2 = File(modelsDir, ".bbpack_backup_pack-a").apply { mkdirs() }
        File(bak2, "old.txt").writeText("stale")
        BbpackInstaller.recoverInterruptedSwaps(modelsDir, base)
        assertFalse(bak2.exists())
        assertEquals("restored", File(modelsDir, "pack-a/marker.txt").readText())
    }

    @Test
    fun extractionSpaceVsPreDownloadSpaceAndSafImportLimits() {
        val base = tempFolder.newFolder("b7_limits")
        val modelsDir = File(base, "models").apply { mkdirs() }

        // Pre-download requires ~2.2x; post-download extraction requires only ~1.2x.
        assertFalse(BbpackInstaller.hasSufficientFreeSpace(modelsDir, 1_000_000_000L) { 1_300_000_000L })
        assertTrue(BbpackInstaller.hasSufficientExtractionSpace(modelsDir, 1_000_000_000L) { 1_300_000_000L })
        assertFalse(BbpackInstaller.hasSufficientExtractionSpace(modelsDir, 1_000_000_000L) { 1_100_000_000L })

        val zipBytes = unsignedCpuZip(File(base, "cpu.bbpack")).readBytes()
        val tooLarge = LocalModelImporter.importBbpackStream(
            input = ByteArrayInputStream(zipBytes),
            rawFileName = "cpu.bbpack",
            modelsDir = modelsDir,
            boundaryDir = base,
            maxArchiveBytes = 64L,
            freeSpaceProvider = { 10L * 1024 * 1024 * 1024 },
        )
        assertEquals(false, tooLarge["ok"])
        assertEquals("FILE_TOO_LARGE", tooLarge["errorCode"])

        val noSpace = LocalModelImporter.importBbpackStream(
            input = ByteArrayInputStream(zipBytes),
            rawFileName = "cpu.bbpack",
            modelsDir = modelsDir,
            boundaryDir = base,
            freeSpaceProvider = { 1024L },
        )
        assertEquals(false, noSpace["ok"])
        assertEquals("INSUFFICIENT_STORAGE", noSpace["errorCode"])
    }

    @Test
    fun unknownDeviceArchAndCpuTargetArchWithQnnAreRejected() {
        assertFalse(BbpackInstaller.isCompatibleArch("v79", "qnn", ""))
        assertFalse(BbpackInstaller.isCompatibleArch("cpu", "qnn", "v79"))
        assertTrue(BbpackInstaller.isCompatibleArch("v79", "qnn", "v79"))
        assertTrue(BbpackInstaller.isCompatibleArch("cpu", "none", ""))
        assertTrue(BbpackInstaller.isCompatibleArch("litert", "litert", ""))
        assertTrue(BbpackInstaller.isCompatibleArch("litert_npu", "litert", ""))
        assertTrue(BbpackInstaller.isCompatibleArch("litert_gpu", "litert", ""))
        assertFalse(BbpackInstaller.isCompatibleArch("cpu", "litert", ""))
        assertFalse(BbpackInstaller.isCompatibleArch("v79", "litert", "v79"))

        val base = tempFolder.newFolder("b8_unknown_arch")
        val modelsDir = File(base, "models")
        val zip = validSignedNpuZip(File(base, "v4.bbpack"))
        assertEquals(
            "ARCH_INCOMPATIBLE",
            BbpackInstaller.installFromZip(zip, modelsDir, base, TRUSTED_KEYS, 10L, "").code,
        )
    }

    @Test
    fun centralDirectoryRejectsUnixSymlinkExternalAttr() {
        val base = tempFolder.newFolder("nit10_symlink_cd")
        val modelsDir = File(base, "models")
        val zip = unsignedCpuZip(File(base, "sym.bbpack"))
        val raw = zip.readBytes()

        // Find the first Central Directory header signature (0x02014b50) and set Unix symlink mode 0xA1FF.
        var found = false
        for (i in 0 until raw.size - 46) {
            if (raw[i] == 0x50.toByte() &&
                raw[i + 1] == 0x4B.toByte() &&
                raw[i + 2] == 0x01.toByte() &&
                raw[i + 3] == 0x02.toByte()
            ) {
                raw[i + 40] = 0xFF.toByte()
                raw[i + 41] = 0xA1.toByte()
                found = true
                break
            }
        }
        assertTrue(found)
        zip.writeBytes(raw)
        assertTrue(BbpackInstaller.hasSymlinkOrSpecialUnixEntry(zip))
        assertEquals(
            "SYMLINK_REJECTED",
            BbpackInstaller.installFromZip(zip, modelsDir, base, TRUSTED_KEYS, 10L, "v79", "supported", 8).code,
        )
    }

    @Test
    fun validateCentralDirectoryEnforcesEntryAndSizeCapsAndRejectsZip64OrMultiDisk() {
        val base = tempFolder.newFolder("cd_bounds")
        val zip = unsignedCpuZip(File(base, "ok.bbpack"))
        assertNull(BbpackInstaller.validateCentralDirectory(zip))
        assertEquals("TOO_MANY_ENTRIES", BbpackInstaller.validateCentralDirectory(zip, maxEntries = 1))
        assertEquals("INVALID_ARCHIVE", BbpackInstaller.validateCentralDirectory(zip, maxCdBytes = 10L))

        // Multi-disk marker in EOCD must be rejected.
        val multiDisk = File(base, "multi.bbpack")
        val mdBytes = zip.readBytes()
        val eocdIdx = mdBytes.size - 22
        mdBytes[eocdIdx + 4] = 1
        multiDisk.writeBytes(mdBytes)
        assertEquals("INVALID_ARCHIVE", BbpackInstaller.validateCentralDirectory(multiDisk))

        // ZIP64 EOCD sentinel (0xFFFF entries) must be rejected cleanly.
        val zip64 = File(base, "zip64.bbpack")
        val z64Bytes = zip.readBytes()
        z64Bytes[eocdIdx + 10] = 0xFF.toByte()
        z64Bytes[eocdIdx + 11] = 0xFF.toByte()
        zip64.writeBytes(z64Bytes)
        assertEquals("INVALID_ARCHIVE", BbpackInstaller.validateCentralDirectory(zip64))
    }

    @Test
    fun recoverInterruptedSwapsCleansTrashAndSymlinkAncestorCheckFailsClosed() {
        val base = tempFolder.newFolder("trash_and_symlink_ancestor")
        val modelsDir = File(base, "models").apply { mkdirs() }
        val trash = File(modelsDir, ".bbpack_trash_old-uuid").apply { mkdirs() }
        File(trash, "junk.bin").writeText("junk")
        val orphanStage = File(modelsDir, ".bbpack_stage_crashed-uuid").apply { mkdirs() }
        File(orphanStage, "partial.bin").writeText("partial")
        BbpackInstaller.recoverInterruptedSwaps(modelsDir, base)
        assertFalse(trash.exists())
        assertFalse(orphanStage.exists())

        val packDir = File(modelsDir, "voxcpm2-v4-v79").apply { mkdirs() }
        val outside = File(base, "outside").apply { mkdirs() }
        Files.createSymbolicLink(File(packDir, "accel").toPath(), outside.toPath())
        assertTrue(BbpackInstaller.hasSymlinkInRelativeChain(packDir, "accel/qnn/graph.bin"))
    }

    @Test
    fun validateCentralDirectoryAcceptsWellFormedZip64Eocd() {
        val base = tempFolder.newFolder("valid_zip64")
        val stdZip = unsignedCpuZip(File(base, "std.bbpack"))
        val raw = stdZip.readBytes()
        val eocdPos = raw.size - 22
        val totalEntries = ((raw[eocdPos + 10].toInt() and 0xFF) or ((raw[eocdPos + 11].toInt() and 0xFF) shl 8)).toLong()
        val cdSize = (0 until 4).fold(0L) { acc, i -> acc or ((raw[eocdPos + 12 + i].toLong() and 0xFFL) shl (8 * i)) }
        val cdOffset = (0 until 4).fold(0L) { acc, i -> acc or ((raw[eocdPos + 16 + i].toLong() and 0xFFL) shl (8 * i)) }

        // Build a well-formed ZIP64 EOCD (56B) + ZIP64 Locator (20B) + EOCD (22B) with sentinels.
        val out = java.io.ByteArrayOutputStream()
        out.write(raw, 0, eocdPos)
        val z64EocdOffset = eocdPos.toLong()
        val z64Eocd = java.nio.ByteBuffer.allocate(56).order(java.nio.ByteOrder.LITTLE_ENDIAN)
            .putInt(0x06064b50)
            .putLong(44L)
            .putShort(45)
            .putShort(45)
            .putInt(0)
            .putInt(0)
            .putLong(totalEntries)
            .putLong(totalEntries)
            .putLong(cdSize)
            .putLong(cdOffset)
            .array()
        out.write(z64Eocd)
        val z64Loc = java.nio.ByteBuffer.allocate(20).order(java.nio.ByteOrder.LITTLE_ENDIAN)
            .putInt(0x07064b50)
            .putInt(0)
            .putLong(z64EocdOffset)
            .putInt(1)
            .array()
        out.write(z64Loc)
        val eocd = java.nio.ByteBuffer.allocate(22).order(java.nio.ByteOrder.LITTLE_ENDIAN)
            .putInt(0x06054b50)
            .putShort(0)
            .putShort(0)
            .putShort(0xFFFF.toShort())
            .putShort(0xFFFF.toShort())
            .putInt(0xFFFFFFFF.toInt())
            .putInt(0xFFFFFFFF.toInt())
            .putShort(0)
            .array()
        out.write(eocd)

        val zip64File = File(base, "valid_zip64.bbpack")
        zip64File.writeBytes(out.toByteArray())
        assertNull(BbpackInstaller.validateCentralDirectory(zip64File))
        assertEquals("TOO_MANY_ENTRIES", BbpackInstaller.validateCentralDirectory(zip64File, maxEntries = 1))
    }

    @Test
    fun installWaitingOnPackReadLockDoesNotHoldCommitLockDuringCancel() {
        val base = tempFolder.newFolder("lock_order")
        val modelsDir = File(base, "models").apply { mkdirs() }
        val zip = unsignedCpuZip(File(base, "cpu.bbpack"))
        val commitLock = Any()
        val cancelled = java.util.concurrent.atomic.AtomicBoolean(false)
        val installerStarted = java.util.concurrent.CountDownLatch(1)
        val installResult = java.util.concurrent.atomic.AtomicReference<BbpackInstallResult>()

        // Hold packStoreLock.readLock() simulating a long EngineBridge model load.
        BbpackInstaller.packStoreLock.readLock().lock()
        val worker = Thread {
            installerStarted.countDown()
            installResult.set(
                BbpackInstaller.installFromZip(
                    zipFile = zip,
                    modelsDir = modelsDir,
                    boundaryDir = base,
                    trustedPublicKeys = TRUSTED_KEYS,
                    currentAppVersionCode = 10L,
                    deviceHexagonArch = "v79", deviceNativeFp16 = "supported", devicePhysicalVtcmMb = 8,
                    isCancelled = cancelled::get,
                    commitLock = commitLock,
                ),
            )
        }
        try {
            worker.start()
            assertTrue(installerStarted.await(5, java.util.concurrent.TimeUnit.SECONDS))
            // Give installer time to finish extraction and block on packStoreLock.writeLock().
            Thread.sleep(150)
            // Main thread cancel acquires commitLock immediately (MUST NOT deadlock or block on readLock!).
            synchronized(commitLock) {
                cancelled.set(true)
            }
        } finally {
            BbpackInstaller.packStoreLock.readLock().unlock()
        }
        worker.join(5_000)
        assertFalse(worker.isAlive)
        assertEquals("CANCELLED", installResult.get()?.code)
        assertFalse(File(modelsDir, "voxcpm2-cpu").exists())
    }

    @Test
    fun verifyInstalledPackDirLockedDoesNotSelfDeadlockUnderReadLock() {
        val base = tempFolder.newFolder("read_lock_reverify")
        val modelsDir = File(base, "models").apply { mkdirs() }
        val zip = validSignedNpuZip(File(base, "npu.bbpack"))
        val installed = BbpackInstaller.installFromZip(
            zipFile = zip,
            modelsDir = modelsDir,
            boundaryDir = base,
            trustedPublicKeys = TRUSTED_KEYS,
            currentAppVersionCode = 10L,
            deviceHexagonArch = "v79", deviceNativeFp16 = "supported", devicePhysicalVtcmMb = 8,
        )
        assertTrue(installed.ok)
        val packDir = File(modelsDir, requireNotNull(installed.packId))
        val verifiedRef = java.util.concurrent.atomic.AtomicReference<InstalledBbpack?>()
        val worker = Thread {
            BbpackInstaller.packStoreLock.readLock().lock()
            try {
                verifiedRef.set(
                    BbpackInstaller.verifyInstalledPackDirLocked(
                        packDir = packDir,
                        boundaryDir = base,
                        trustedPublicKeys = TRUSTED_KEYS,
                        currentAppVersionCode = 10L,
                        deviceHexagonArch = "v79", deviceNativeFp16 = "supported", devicePhysicalVtcmMb = 8,
                    ),
                )
            } finally {
                BbpackInstaller.packStoreLock.readLock().unlock()
            }
        }
        worker.start()
        worker.join(3_000)
        assertFalse("verifyInstalledPackDirLocked must never deadlock under readLock", worker.isAlive)
        assertNotNull(verifiedRef.get())
        assertTrue(verifiedRef.get()!!.allowsSourceAccel)
    }

    @Test
    fun downloadModelRejectsUnknownLengthOversizedStreamAndDeletesPartFile() {
        val base = tempFolder.newFolder("dl_cap")
        val modelsDir = File(base, "models").apply { mkdirs() }
        val payload = ByteArray(1024).also { bytes ->
            "QTTS0001".toByteArray(StandardCharsets.US_ASCII).copyInto(bytes, 0)
        }
        val url = "https://modelscope.cn/models/KeanjiX/bellbird/resolve/master/big.qtts"
        val manager = ModelDownloadManager(
            connectionOpener = { u ->
                object : HttpURLConnection(u) {
                    override fun connect() {}
                    override fun disconnect() {}
                    override fun usingProxy(): Boolean = false
                    override fun getResponseCode(): Int = HTTP_OK
                    override fun getContentLengthLong(): Long = -1L
                    override fun getInputStream() = ByteArrayInputStream(payload)
                }
            },
        )
        val res = manager.downloadModel(
            url = url,
            fileName = "big.qtts",
            expectedSha256 = sha256Hex(payload),
            modelsDir = modelsDir,
            boundaryDir = base,
            maxDownloadBytes = 256L,
            freeSpaceProvider = { 10L * 1024 * 1024 * 1024 },
        ) {}
        assertEquals(false, res["ok"])
        assertEquals("FILE_TOO_LARGE", res["code"])
        assertTrue(modelsDir.listFiles().orEmpty().isEmpty())
    }

    @Test
    fun installFromZipEmitsStagedProgressOutsideLocksWithThrottledMonotonicBytes() {
        val base = tempFolder.newFolder("bbpack_progress")
        val modelsDir = File(base, "models")
        val modelBytes = qttsBytes(body = ByteArray(150_000) { (it and 0x7F).toByte() })
        val modelSha = sha256Hex(modelBytes)
        val manifest =
            """{"accelBackend":"none","files":{"model.qtts":"$modelSha"},"minAppVersionCode":1,"modelFile":"model.qtts","modelFp":"$FP_HEX","modelId":"voxcpm2","packId":"voxcpm2-cpu-prog","packSchemaVersion":1,"packVersion":"cpu-v1","qnnSdkVersion":"","targetArch":"cpu"}"""
        val zip = writeZip(
            File(base, "cpu_prog.bbpack"),
            listOf(
                "pack_manifest.json" to manifest.toByteArray(StandardCharsets.UTF_8),
                "model.qtts" to modelBytes,
            ),
        )

        val commitLock = Any()
        val events = mutableListOf<Triple<String, Long, Long>>()
        var timeMs = 0L

        val res = BbpackInstaller.installFromZip(
            zipFile = zip,
            modelsDir = modelsDir,
            boundaryDir = base,
            trustedPublicKeys = TRUSTED_KEYS,
            currentAppVersionCode = 10L,
            deviceHexagonArch = "v79", deviceNativeFp16 = "supported", devicePhysicalVtcmMb = 8,
            commitLock = commitLock,
            clockMs = { timeMs.also { timeMs += 100L } },
            onProgress = { stage, processed, total ->
                assertFalse(
                    "onProgress must never run while holding packStoreLock.writeLock",
                    BbpackInstaller.packStoreLock.isWriteLockedByCurrentThread,
                )
                assertFalse(
                    "onProgress must never run while holding commitLock",
                    Thread.holdsLock(commitLock),
                )
                events.add(Triple(stage, processed, total))
            },
        )
        assertTrue(res.ok)
        assertTrue(events.isNotEmpty())
        assertEquals("verifying", events.first().first)
        assertEquals(0L, events.first().second)
        assertEquals(0L, events.first().third)

        val extractEvents = events.filter { it.first == "extracting" }
        assertTrue("Expected >= 3 extracting events (start, mid, final)", extractEvents.size >= 3)
        assertEquals(0L, extractEvents.first().second)
        assertEquals(modelBytes.size.toLong(), extractEvents.last().second)
        assertTrue(extractEvents.last().third >= extractEvents.last().second)
        for (i in 1 until extractEvents.size) {
            assertTrue(
                "Extraction bytes must be monotonically non-decreasing",
                extractEvents[i].second >= extractEvents[i - 1].second,
            )
        }
    }

    @Test
    fun downloadModelBbpackEmitsAllStagesAndRespectsEmitCompletedOnFinish() {
        val base = tempFolder.newFolder("dl_bbpack_stages")
        val modelsDir = File(base, "models")
        val zipBytes = validSignedNpuZip(File(base, "src.bbpack")).readBytes()
        val sha = sha256Hex(zipBytes)
        val url = "https://modelscope.cn/models/KeanjiX/bellbird/resolve/master/voxcpm2-v4-v79.bbpack"

        fun runDownload(emitCompleted: Boolean): List<Map<String, Any?>> {
            val events = mutableListOf<Map<String, Any?>>()
            var timeMs = 0L
            val manager = ModelDownloadManager(
                connectionOpener = { u ->
                    object : HttpURLConnection(u) {
                        override fun connect() {}
                        override fun disconnect() {}
                        override fun usingProxy(): Boolean = false
                        override fun getResponseCode(): Int = HTTP_OK
                        override fun getContentLengthLong(): Long = zipBytes.size.toLong()
                        override fun getInputStream() = ByteArrayInputStream(zipBytes)
                    }
                },
                clockMs = { timeMs.also { timeMs += 200L } },
            )
            val res = manager.downloadModel(
                url = url,
                fileName = "voxcpm2-v4-v79.bbpack",
                expectedSha256 = sha,
                modelsDir = modelsDir,
                boundaryDir = base,
                trustedPublicKeys = TRUSTED_KEYS,
                currentAppVersionCode = 10L,
                deviceHexagonArch = "v79", deviceNativeFp16 = "supported", devicePhysicalVtcmMb = 8,
                emitCompletedOnFinish = emitCompleted,
            ) { events.add(it) }
            assertEquals(true, res["ok"])
            return events
        }

        val withCompleted = runDownload(emitCompleted = true)
        val statesWith = withCompleted.map { it["state"] as String }
        assertTrue(statesWith.indexOf("downloading") >= 0)
        assertTrue(statesWith.indexOf("verifying") > statesWith.indexOf("downloading"))
        assertTrue(statesWith.indexOf("extracting") > statesWith.indexOf("verifying"))
        assertEquals("completed", statesWith.last())
        assertTrue(withCompleted.all { ((it["bytesPerSecond"] as? Long) ?: -1L) >= 0L })

        val withoutCompleted = runDownload(emitCompleted = false)
        val statesWithout = withoutCompleted.map { it["state"] as String }
        assertTrue(statesWithout.contains("downloading"))
        assertTrue(statesWithout.contains("verifying"))
        assertTrue(statesWithout.contains("extracting"))
        assertFalse(statesWithout.contains("completed"))
    }

    @Test
    fun installFromZipInvokesOnCommittedInsideCommitLockAndBlocksLateCancel() {
        val base = tempFolder.newFolder("bbpack_on_committed")
        val modelsDir = File(base, "models")
        val zip = unsignedCpuZip(File(base, "cpu_commit.bbpack"), packId = "voxcpm2-cpu-commit")
        val commitLock = Any()
        val token = ModelDownloadManager.CancelToken()
        var committedCalledInsideLock = false
        var cancelDuringCommitResult: Boolean? = null

        val res = BbpackInstaller.installFromZip(
            zipFile = zip,
            modelsDir = modelsDir,
            boundaryDir = base,
            trustedPublicKeys = TRUSTED_KEYS,
            currentAppVersionCode = 10L,
            deviceHexagonArch = "v79", deviceNativeFp16 = "supported", devicePhysicalVtcmMb = 8,
            isCancelled = token::isCancelled,
            commitLock = commitLock,
            onCommitted = {
                committedCalledInsideLock = Thread.holdsLock(commitLock)
                token.markCommitted()
                cancelDuringCommitResult = token.cancel()
            },
        )
        assertTrue(res.ok)
        assertTrue(committedCalledInsideLock)
        assertEquals(false, cancelDuringCommitResult)
        assertTrue(token.isCommitted())
        assertFalse(token.isCancelled())
    }

    @Test
    fun downloadModelBbpackZeroHttpFastPathAnd416HitEmitVerifyingAndExtracting() {
        val base = tempFolder.newFolder("dl_bbpack_resume_stages")
        val modelsDir = File(base, "models").apply { mkdirs() }
        val zipBytes = validSignedNpuZip(File(base, "src.bbpack")).readBytes()
        val sha = sha256Hex(zipBytes)
        val fileName = "voxcpm2-v4-v79.bbpack"
        val partFile = File(modelsDir, ModelDownloadManager.resumablePartFileName(fileName, sha))
        val url = "https://modelscope.cn/models/KeanjiX/bellbird/resolve/master/$fileName"

        // Case 1: 0-HTTP fast-path hits intact full .part on disk and emits verifying + extracting.
        partFile.writeBytes(zipBytes)
        var fastPathCalls = 0
        val fastPathEvents = mutableListOf<Map<String, Any?>>()
        var t1 = 0L
        val fastPathMgr = ModelDownloadManager(
            connectionOpener = {
                fastPathCalls++
                throw AssertionError("0-byte fast-path must not open HTTP")
            },
            clockMs = { t1.also { t1 += 200L } },
            logWarn = {},
        )
        val resFast = fastPathMgr.downloadModel(
            url = url,
            fileName = fileName,
            expectedSha256 = sha,
            modelsDir = modelsDir,
            boundaryDir = base,
            expectedBytes = zipBytes.size.toLong(),
            trustedPublicKeys = TRUSTED_KEYS,
            currentAppVersionCode = 10L,
            deviceHexagonArch = "v79", deviceNativeFp16 = "supported", devicePhysicalVtcmMb = 8,
        ) { fastPathEvents.add(it) }
        assertEquals(true, resFast["ok"])
        assertEquals(0, fastPathCalls)
        assertFalse(partFile.exists())
        val fastStates = fastPathEvents.map { it["state"] as String }
        assertTrue(fastStates.contains("verifying"))
        assertTrue(fastStates.contains("extracting"))
        assertEquals("completed", fastStates.last())

        // Case 2: 416 complete hit (expectedBytes = 0) verifies intact .part and emits verifying + extracting.
        partFile.writeBytes(zipBytes)
        var calls416 = 0
        val events416 = mutableListOf<Map<String, Any?>>()
        var t2 = 0L
        val mgr416 = ModelDownloadManager(
            connectionOpener = { u ->
                calls416++
                object : HttpURLConnection(u) {
                    override fun connect() {}
                    override fun disconnect() {}
                    override fun usingProxy(): Boolean = false
                    override fun getResponseCode(): Int = 416
                }
            },
            clockMs = { t2.also { t2 += 200L } },
            logWarn = {},
        )
        val res416 = mgr416.downloadModel(
            url = url,
            fileName = fileName,
            expectedSha256 = sha,
            modelsDir = modelsDir,
            boundaryDir = base,
            expectedBytes = 0L,
            trustedPublicKeys = TRUSTED_KEYS,
            currentAppVersionCode = 10L,
            deviceHexagonArch = "v79", deviceNativeFp16 = "supported", devicePhysicalVtcmMb = 8,
        ) { events416.add(it) }
        assertEquals(true, res416["ok"])
        assertEquals(1, calls416)
        assertFalse(partFile.exists())
        val states416 = events416.map { it["state"] as String }
        assertTrue(states416.contains("verifying"))
        assertTrue(states416.contains("extracting"))
        assertEquals("completed", states416.last())
    }

    @Test
    fun deleteInstalledPackConcurrentWithRecoverAndListAlwaysReturnsTrueAndLeavesNoTrash() {
        val base = tempFolder.newFolder("concurrent_delete_trash")
        val modelsDir = File(base, "models").apply { mkdirs() }
        val iterations = 20

        for (i in 0 until iterations) {
            val packId = "voxcpm2-race-$i"
            val packDir = File(modelsDir, packId).apply { mkdirs() }
            // Populate a multi-file, nested-directory pack to widen the concurrent delete window.
            for (sub in listOf("accel/qnn", "voices/sub")) {
                val d = File(packDir, sub).apply { mkdirs() }
                for (f in 0 until 8) {
                    File(d, "blob_$f.bin").writeBytes(ByteArray(256) { (f + i).toByte() })
                }
            }
            File(packDir, "model.qtts").writeBytes(qttsBytes())

            val running = java.util.concurrent.atomic.AtomicBoolean(true)
            val workerError = java.util.concurrent.atomic.AtomicReference<Throwable?>(null)
            val startLatch = java.util.concurrent.CountDownLatch(1)
            val workers = (0 until 4).map { idx ->
                Thread {
                    startLatch.await()
                    try {
                        while (running.get()) {
                            if (idx % 2 == 0) {
                                BbpackInstaller.recoverInterruptedSwaps(modelsDir, base)
                            } else {
                                BbpackInstaller.listInstalledPacks(
                                    modelsDir = modelsDir,
                                    boundaryDir = base,
                                    trustedPublicKeys = TRUSTED_KEYS,
                                    currentAppVersionCode = 10L,
                                    deviceHexagonArch = "v79", deviceNativeFp16 = "supported", devicePhysicalVtcmMb = 8,
                                )
                            }
                        }
                    } catch (t: Throwable) {
                        workerError.compareAndSet(null, t)
                    }
                }.apply { start() }
            }

            startLatch.countDown()
            val deleted = BbpackInstaller.deleteInstalledPack(modelsDir, packId, base)
            running.set(false)
            workers.forEach { it.join(5_000) }

            assertNull("Worker thread threw unexpectedly: ${workerError.get()}", workerError.get())
            assertTrue("Expected no stuck worker threads", workers.none { it.isAlive })
            assertTrue("deleteInstalledPack must return true on iteration $i", deleted)
            assertFalse("Target pack dir must be gone on iteration $i", packDir.exists())
        }

        BbpackInstaller.recoverInterruptedSwaps(modelsDir, base)
        val leftoverTrash = modelsDir.listFiles().orEmpty().filter {
            it.name.startsWith(BbpackInstaller.TRASH_PREFIX)
        }
        assertTrue("Expected no leftover trash dirs, got $leftoverTrash", leftoverTrash.isEmpty())
        assertTrue(
            "activeTrashDirs must be empty after operations complete, got ${BbpackInstaller.activeTrashDirs}",
            BbpackInstaller.activeTrashDirs.isEmpty(),
        )
    }

    @Test
    fun recoverInterruptedSwapsSkipsActiveTrashDirsUntilReleased() {
        val base = tempFolder.newFolder("active_trash_skip")
        val modelsDir = File(base, "models").apply { mkdirs() }
        val activeTrash = File(modelsDir, "${BbpackInstaller.TRASH_PREFIX}active-owned").apply { mkdirs() }
        val activeMarker = File(activeTrash, "keep.bin").apply { writeText("in-use") }
        val staleTrash = File(modelsDir, "${BbpackInstaller.TRASH_PREFIX}stale-orphan").apply { mkdirs() }
        File(staleTrash, "drop.bin").writeText("orphan")

        BbpackInstaller.activeTrashDirs.add(activeTrash.name)
        try {
            BbpackInstaller.recoverInterruptedSwaps(modelsDir, base)
            assertTrue("Active trash dir must be skipped", activeTrash.exists())
            assertTrue("Active trash contents must stay intact", activeMarker.exists())
            assertTrue(
                "recoverInterruptedSwaps must not clear another owner's registration",
                BbpackInstaller.activeTrashDirs.contains(activeTrash.name),
            )
            assertFalse("Unclaimed stale trash dir should be cleaned", staleTrash.exists())
        } finally {
            BbpackInstaller.activeTrashDirs.remove(activeTrash.name)
        }

        BbpackInstaller.recoverInterruptedSwaps(modelsDir, base)
        assertFalse("Released trash dir should now be cleaned", activeTrash.exists())
        assertTrue(BbpackInstaller.activeTrashDirs.isEmpty())
    }

    @Test
    fun installAtomicReplaceWithStaleBackupClearsActiveTrashDirs() {
        val base = tempFolder.newFolder("stale_backup_trash_registry")
        val modelsDir = File(base, "models").apply { mkdirs() }
        val v1 = validSignedNpuZip(File(base, "v1.bbpack"), manifestJson = M1_JSON, sigHex = SIG1_HEX)
        assertTrue(BbpackInstaller.installFromZip(v1, modelsDir, base, TRUSTED_KEYS, 10L, "v79", "supported", 8).ok)

        val staleBackup = File(modelsDir, "${BbpackInstaller.BACKUP_PREFIX}voxcpm2-v4-v79").apply { mkdirs() }
        File(staleBackup, "old.txt").writeText("stale")

        val v2 = validSignedNpuZip(File(base, "v2.bbpack"), manifestJson = M2_JSON, sigHex = SIG2_HEX)
        assertTrue(BbpackInstaller.installFromZip(v2, modelsDir, base, TRUSTED_KEYS, 10L, "v79", "supported", 8).ok)

        val leftover = modelsDir.listFiles().orEmpty().filter {
            it.name.startsWith(BbpackInstaller.TRASH_PREFIX) ||
                it.name.startsWith(BbpackInstaller.BACKUP_PREFIX)
        }
        assertTrue("Expected no leftover trash/backup dirs, got $leftover", leftover.isEmpty())
        assertTrue(BbpackInstaller.activeTrashDirs.isEmpty())
    }

    @Test
    fun safeDeleteRecursivelyToleratesVanishedChildrenAndEnforcesSymlinkAndBoundaryRules() {
        val base = tempFolder.newFolder("safe_delete_rules")
        val boundary = File(base, "models").apply { mkdirs() }
        val outside = File(base, "outside").apply { mkdirs() }
        val outsideFile = File(outside, "secret.txt").apply { writeText("keep") }

        // Already-absent root succeeds.
        assertTrue(BbpackInstaller.safeDeleteRecursively(File(boundary, "missing"), boundary))

        // Out-of-boundary directory and boundary itself must be rejected.
        assertFalse(BbpackInstaller.safeDeleteRecursively(outside, boundary))
        assertTrue(outsideFile.exists())
        assertFalse(BbpackInstaller.safeDeleteRecursively(boundary, boundary))
        assertTrue(boundary.exists())

        // Live root symlink and dangling root symlink must both be rejected.
        val liveLink = File(boundary, "live-link")
        Files.createSymbolicLink(liveLink.toPath(), outside.toPath())
        assertFalse(BbpackInstaller.safeDeleteRecursively(liveLink, boundary))
        assertTrue(outsideFile.exists())
        assertTrue(Files.isSymbolicLink(liveLink.toPath()))

        val danglingRootLink = File(boundary, "dangling-root")
        Files.createSymbolicLink(danglingRootLink.toPath(), File(base, "nonexistent-target").toPath())
        assertFalse(BbpackInstaller.safeDeleteRecursively(danglingRootLink, boundary))
        assertTrue(Files.isSymbolicLink(danglingRootLink.toPath()))

        // Dangling symlink inside a non-writable directory cannot be deleted; NOFOLLOW_LINKS must
        // detect it still exists and return false (unlike File.exists()).
        val roDir = File(boundary, "readonly-trash").apply { mkdirs() }
        val danglingChild = File(roDir, "dangling-child")
        Files.createSymbolicLink(danglingChild.toPath(), File(base, "gone-target").toPath())
        assertTrue("Expected read-only dir permission change to succeed", roDir.setWritable(false))
        try {
            assertFalse(
                "safeDeleteRecursively must return false when dangling child symlink survives",
                BbpackInstaller.safeDeleteRecursively(roDir, boundary),
            )
            assertTrue(Files.isSymbolicLink(danglingChild.toPath()))
        } finally {
            roDir.setWritable(true)
            if (Files.isSymbolicLink(danglingChild.toPath())) {
                danglingChild.delete()
            }
        }

        // Concurrently vanished children must be tolerated and return true.
        for (i in 0 until 20) {
            val target = File(boundary, "vanishing-$i").apply { mkdirs() }
            val sub = File(target, "sub").apply { mkdirs() }
            val files = (0 until 30).map { j ->
                File(if (j % 2 == 0) target else sub, "f_$j.bin").apply { writeText("x") }
            }
            val start = java.util.concurrent.CountDownLatch(1)
            val racer = Thread {
                start.await()
                files.forEach { it.delete() }
                sub.delete()
            }.apply { start() }
            start.countDown()
            val ok = BbpackInstaller.safeDeleteRecursively(target, boundary)
            racer.join(5_000)
            assertTrue("safeDeleteRecursively must tolerate vanished children on iteration $i", ok)
            assertFalse("Target dir must be gone after safeDeleteRecursively on iteration $i", target.exists())
        }
    }

    @Test
    fun signatureRejectedDistinguishesUntrustedFromUnsignedCpuAndValidSignedPacks() {
        val base = tempFolder.newFolder("sig_rejected_diag")
        val modelsDir = File(base, "models")

        // 1. Valid signed NPU pack -> NOT rejected.
        val npuZip = validSignedNpuZip(File(base, "npu.bbpack"))
        assertTrue(BbpackInstaller.installFromZip(npuZip, modelsDir, base, TRUSTED_KEYS, 10L, "v79", "supported", 8).ok)
        val npuPackDir = File(modelsDir, "voxcpm2-v4-v79")
        val validNpu = BbpackInstaller.verifyInstalledPackDir(npuPackDir, base, TRUSTED_KEYS, 10L, "v79", "supported", 8)!!
        assertTrue(validNpu.signatureVerified)
        assertFalse(validNpu.isSignatureRejected)

        // 2. Valid signed NPU pack on incompatible arch -> NOT misblamed as signature rejection.
        val wrongArchNpu = BbpackInstaller.verifyInstalledPackDir(npuPackDir, base, TRUSTED_KEYS, 10L, "v75", "supported", 8)!!
        assertEquals("ARCH_INCOMPATIBLE", wrongArchNpu.incompatibleReason)
        assertTrue(wrongArchNpu.signatureVerified)
        assertFalse(wrongArchNpu.isSignatureRejected)

        // 3. NPU pack with corrupted signature -> signatureRejected = true.
        val sigFile = File(npuPackDir, "pack_manifest.sig")
        sigFile.writeText("0".repeat(128))
        val badSigNpu = BbpackInstaller.verifyInstalledPackDir(npuPackDir, base, TRUSTED_KEYS, 10L, "v79", "supported", 8)!!
        assertFalse(badSigNpu.signatureVerified)
        assertFalse(badSigNpu.allowsSourceAccel)
        assertTrue(badSigNpu.isSignatureRejected)

        // 4. NPU pack with missing signature -> signatureRejected = true (still CPU-compatible).
        assertTrue(sigFile.delete())
        val noSigNpu = BbpackInstaller.verifyInstalledPackDir(npuPackDir, base, TRUSTED_KEYS, 10L, "v79", "supported", 8)!!
        assertFalse(noSigNpu.signatureVerified)
        assertFalse(noSigNpu.allowsSourceAccel)
        assertTrue(noSigNpu.compatible)
        assertTrue(noSigNpu.isSignatureRejected)

        // 5. Unsigned CPU pack (accelBackend = "none", no sig file) -> NO false positive.
        val cpuZip = unsignedCpuZip(File(base, "cpu.bbpack"))
        assertTrue(BbpackInstaller.installFromZip(cpuZip, modelsDir, base, TRUSTED_KEYS, 10L, "v79", "supported", 8).ok)
        val cpuPackDir = File(modelsDir, "voxcpm2-cpu")
        val unsignedCpu = BbpackInstaller.verifyInstalledPackDir(cpuPackDir, base, TRUSTED_KEYS, 10L, "v79", "supported", 8)!!
        assertFalse(unsignedCpu.signatureVerified)
        assertFalse(unsignedCpu.signaturePresent)
        assertFalse(unsignedCpu.isSignatureRejected)

        // 6. CPU pack with an invalid signature file present -> signatureRejected = true.
        val cpuSigFile = File(cpuPackDir, "pack_manifest.sig")
        cpuSigFile.writeText("deadbeef")
        val badSigCpu = BbpackInstaller.verifyInstalledPackDir(cpuPackDir, base, TRUSTED_KEYS, 10L, "v79", "supported", 8)!!
        assertFalse(badSigCpu.signatureVerified)
        assertTrue(badSigCpu.signaturePresent)
        assertTrue(badSigCpu.isSignatureRejected)

        // 7. CPU pack where pack_manifest.sig is replaced by a symlink -> signatureRejected = true.
        assertTrue(cpuSigFile.delete())
        val dummyTarget = File(base, "dummy.sig").apply { writeText("0".repeat(128)) }
        Files.createSymbolicLink(cpuSigFile.toPath(), dummyTarget.toPath())
        val symSigCpu = BbpackInstaller.verifyInstalledPackDir(cpuPackDir, base, TRUSTED_KEYS, 10L, "v79", "supported", 8)!!
        assertFalse(symSigCpu.signatureVerified)
        assertTrue(symSigCpu.signaturePresent)
        assertTrue(symSigCpu.isSignatureRejected)
    }

    @Test
    fun legacySignedPackWithProsodyEntryVerifiesAndInstallsAsInertData() {
        val base = tempFolder.newFolder("legacy_prosody_pack")
        val modelsDir = File(base, "models")

        val kpg = java.security.KeyPairGenerator.getInstance("Ed25519")
        val kp = kpg.generateKeyPair()
        val pubEncoded = kp.public.encoded
        val rawPub = pubEncoded.copyOfRange(pubEncoded.size - 32, pubEncoded.size)
        val pubHex = rawPub.joinToString("") { "%02x".format(it) }
        val trustedKeys = Ed25519Verifier.parseTrustedPublicKeys(pubHex)

        val model = qttsBytes()
        val graph = "qnn-graph-data-legacy".toByteArray(StandardCharsets.UTF_8)
        val accelManifest = ACCEL_MANIFEST_JSON.toByteArray(StandardCharsets.UTF_8)
        val prosodyBlob = "inert-legacy-prosody-bytes".toByteArray(StandardCharsets.UTF_8)

        val files = sortedMapOf(
            "accel/qnn/accel_bundle_manifest.json" to sha256Hex(accelManifest),
            "accel/qnn/graph.bin" to sha256Hex(graph),
            "model.qtts" to sha256Hex(model),
            "prosody/director.qtts.bin" to sha256Hex(prosodyBlob),
        )
        val filesJson = files.entries.joinToString(",") { (k, v) -> "\"$k\":\"$v\"" }
        val manifestJson =
            """{"accelBackend":"qnn","files":{$filesJson},"minAppVersionCode":10,"modelFile":"model.qtts","modelFp":"$FP_HEX","modelId":"voxcpm2","packId":"voxcpm2-legacy-v79","packSchemaVersion":1,"packVersion":"model-v3","qnnSdkVersion":"2.48.40","targetArch":"v79"}"""
        val manifestBytes = manifestJson.toByteArray(StandardCharsets.UTF_8)

        val signer = java.security.Signature.getInstance("Ed25519")
        signer.initSign(kp.private)
        signer.update(manifestBytes)
        val sigHex = signer.sign().joinToString("") { "%02x".format(it) }

        val zip = writeZip(
            File(base, "legacy.bbpack"),
            listOf(
                "pack_manifest.json" to manifestBytes,
                "pack_manifest.sig" to sigHex.toByteArray(StandardCharsets.US_ASCII),
                "model.qtts" to model,
                "accel/qnn/graph.bin" to graph,
                "accel/qnn/accel_bundle_manifest.json" to accelManifest,
                "prosody/director.qtts.bin" to prosodyBlob,
            ),
        )

        val res = BbpackInstaller.installFromZip(
            zipFile = zip,
            modelsDir = modelsDir,
            boundaryDir = base,
            trustedPublicKeys = trustedKeys,
            currentAppVersionCode = 10L,
            deviceHexagonArch = "v79", deviceNativeFp16 = "supported", devicePhysicalVtcmMb = 8,
        )
        assertTrue("Expected legacy pack with prosody/ to install cleanly: ${res.code}", res.ok)
        assertEquals("voxcpm2-legacy-v79", res.packId)

        val packDir = File(modelsDir, "voxcpm2-legacy-v79")
        assertTrue(File(packDir, "prosody/director.qtts.bin").isFile)
        val verified = BbpackInstaller.verifyInstalledPackDir(
            packDir = packDir,
            boundaryDir = base,
            trustedPublicKeys = trustedKeys,
            currentAppVersionCode = 10L,
            deviceHexagonArch = "v79", deviceNativeFp16 = "supported", devicePhysicalVtcmMb = 8,
        )
        assertNotNull(verified)
        assertTrue(verified!!.signatureVerified)
        assertTrue(verified.allowsSourceAccel)
    }

    @Test
    fun installAndVerifyRejectIncompatibleFp16AndVtcmCapabilities() {
        val base = tempFolder.newFolder("bbpack_caps")
        val modelsDir = File(base, "models").apply { mkdirs() }
        val kp = java.security.KeyPairGenerator.getInstance("Ed25519").generateKeyPair()
        val trustedKeys = listOf(kp.public.encoded.takeLast(32).toByteArray())
        val model = qttsBytes()
        val graph = "CTX".toByteArray(StandardCharsets.UTF_8)
        val graphSha = sha256Hex(graph)
        fun buildPack(name: String, arch: String, accelJson: String): File {
            val ab = accelJson.toByteArray(StandardCharsets.UTF_8)
            val files = """"accel/qnn/accel_bundle_manifest.json":"${sha256Hex(ab)}","accel/qnn/graph.bin":"$graphSha","model.qtts":"${sha256Hex(model)}""""
            val mb = """{"accelBackend":"qnn","files":{$files},"minAppVersionCode":10,"modelFile":"model.qtts","modelFp":"$FP_HEX","modelId":"voxcpm2","packId":"$name","packSchemaVersion":1,"packVersion":"model-v4","qnnSdkVersion":"2.53.0","targetArch":"$arch"}""".toByteArray(StandardCharsets.UTF_8)
            val sig = java.security.Signature.getInstance("Ed25519").run { initSign(kp.private); update(mb); sign().joinToString("") { "%02x".format(it) } }
            return writeZip(File(base, "$name.bbpack"), listOf("pack_manifest.json" to mb, "pack_manifest.sig" to sig.toByteArray(StandardCharsets.US_ASCII), "model.qtts" to model, "accel/qnn/graph.bin" to graph, "accel/qnn/accel_bundle_manifest.json" to ab))
        }
        val v73Zip = buildPack("vox-v73", "v73", """{"schema_version":1,"backend_id":"qnn","files":{"graph.bin":"$graphSha"}}""")
        assertEquals("FP16_UNKNOWN", BbpackInstaller.installFromZip(v73Zip, modelsDir, base, trustedKeys, 10L, "v73").code)
        assertEquals("FP16_UNSUPPORTED", BbpackInstaller.installFromZip(v73Zip, modelsDir, base, trustedKeys, 10L, "v73", "unsupported", 4).code)
        assertTrue(BbpackInstaller.installFromZip(v73Zip, modelsDir, base, trustedKeys, 10L, "v73", "supported", 0).ok)
        val ver7675 = BbpackInstaller.verifyInstalledPackDir(File(modelsDir, "vox-v73"), base, trustedKeys, 10L, "v73", "unsupported", 4)!!
        assertFalse(ver7675.compatible)
        assertEquals("FP16_UNSUPPORTED", ver7675.incompatibleReason)
        val v85Zip = buildPack("vox-v85-12m", "v85", """{"schema_version":1,"backend_id":"qnn","requires":{"fp16":true,"min_vtcm_mb":12},"files":{"graph.bin":"$graphSha"}}""")
        assertEquals("VTCM_UNKNOWN", BbpackInstaller.installFromZip(v85Zip, modelsDir, base, trustedKeys, 10L, "v85", "supported", 0).code)
        assertEquals("VTCM_INSUFFICIENT", BbpackInstaller.installFromZip(v85Zip, modelsDir, base, trustedKeys, 10L, "v85", "supported", 8).code)
        assertTrue(BbpackInstaller.installFromZip(v85Zip, modelsDir, base, trustedKeys, 10L, "v85", "supported", 12).ok)
    }

    @Test
    fun samePackIdUpgradeChangesManifestShaAndSourceKey() {
        val base = tempFolder.newFolder("same_pack_upgrade")
        val modelsDir = File(base, "models")
        val zipV4 = validSignedNpuZip(File(base, "v4.bbpack"), manifestJson = M1_JSON, sigHex = SIG1_HEX)
        val zipV5 = validSignedNpuZip(File(base, "v5.bbpack"), manifestJson = M2_JSON, sigHex = SIG2_HEX)

        val res1 = BbpackInstaller.installFromZip(
            zipFile = zipV4,
            modelsDir = modelsDir,
            boundaryDir = base,
            trustedPublicKeys = TRUSTED_KEYS,
            currentAppVersionCode = 10L,
            deviceHexagonArch = "v79",
            deviceNativeFp16 = "supported",
            devicePhysicalVtcmMb = 8,
        )
        assertTrue("Expected res1 ok: ${res1.code}", res1.ok)
        assertTrue(res1.replacedPackIds.isEmpty())
        val first = BbpackInstaller.verifyInstalledPackDir(
            packDir = File(modelsDir, "voxcpm2-v4-v79"),
            boundaryDir = base,
            trustedPublicKeys = TRUSTED_KEYS,
            currentAppVersionCode = 10L,
            deviceHexagonArch = "v79",
            deviceNativeFp16 = "supported",
            devicePhysicalVtcmMb = 8,
        )!!

        val res2 = BbpackInstaller.installFromZip(
            zipFile = zipV5,
            modelsDir = modelsDir,
            boundaryDir = base,
            trustedPublicKeys = TRUSTED_KEYS,
            currentAppVersionCode = 10L,
            deviceHexagonArch = "v79",
            deviceNativeFp16 = "supported",
            devicePhysicalVtcmMb = 8,
        )
        assertTrue("Expected res2 ok: ${res2.code}", res2.ok)
        assertTrue(res2.replacedPackIds.isEmpty())
        val second = BbpackInstaller.verifyInstalledPackDir(
            packDir = File(modelsDir, "voxcpm2-v4-v79"),
            boundaryDir = base,
            trustedPublicKeys = TRUSTED_KEYS,
            currentAppVersionCode = 10L,
            deviceHexagonArch = "v79",
            deviceNativeFp16 = "supported",
            devicePhysicalVtcmMb = 8,
        )!!
        assertFalse(first.manifestSha256 == second.manifestSha256)
        assertFalse(first.sourceKey == second.sourceKey)
        assertEquals("model-v5", second.manifest.packVersion)
    }

    @Test
    fun crossPackIdUpgradeCleansOnlyMatchingIdentityAndPreservesUnrelatedPacks() {
        val base = tempFolder.newFolder("cross_pack_upgrade")
        val modelsDir = File(base, "models").apply { mkdirs() }
        val kp = java.security.KeyPairGenerator.getInstance("Ed25519").generateKeyPair()
        val trustedKeys = listOf(kp.public.encoded.takeLast(32).toByteArray())
        val model = qttsBytes()
        val modelSha = sha256Hex(model)
        val graph = "CTX".toByteArray(StandardCharsets.UTF_8)
        val graphSha = sha256Hex(graph)
        val accelBytes = """{"schema_version":1,"backend_id":"qnn","files":{"graph.bin":"$graphSha"}}""".toByteArray(StandardCharsets.UTF_8)
        val accelSha = sha256Hex(accelBytes)

        fun signedZip(packId: String, modelId: String, version: String, arch: String, minApp: Long = 10L, badSig: Boolean = false, corruptGraph: Boolean = false): File {
            val manifestBytes = """{"accelBackend":"qnn","files":{"accel/qnn/accel_bundle_manifest.json":"$accelSha","accel/qnn/graph.bin":"$graphSha","model.qtts":"$modelSha"},"minAppVersionCode":$minApp,"modelFile":"model.qtts","modelFp":"$FP_HEX","modelId":"$modelId","packId":"$packId","packSchemaVersion":1,"packVersion":"$version","qnnSdkVersion":"2.53.0","targetArch":"$arch"}""".toByteArray(StandardCharsets.UTF_8)
            val sigBytes = if (badSig) {
                "0".repeat(128).toByteArray(StandardCharsets.US_ASCII)
            } else {
                java.security.Signature.getInstance("Ed25519").run {
                    initSign(kp.private)
                    update(manifestBytes)
                    sign().joinToString("") { "%02x".format(it) }.toByteArray(StandardCharsets.US_ASCII)
                }
            }
            return writeZip(
                File(base, "$packId-$version-${if (badSig) "bad" else if (corruptGraph) "corrupt" else "ok"}.bbpack"),
                listOf(
                    "pack_manifest.json" to manifestBytes,
                    "pack_manifest.sig" to sigBytes,
                    "model.qtts" to model,
                    "accel/qnn/graph.bin" to (if (corruptGraph) "BAD".toByteArray(StandardCharsets.UTF_8) else graph),
                    "accel/qnn/accel_bundle_manifest.json" to accelBytes,
                ),
            )
        }

        // Install old ming-v3 (v79), different model (ace-flash v79), and different arch (ming v81).
        assertTrue(BbpackInstaller.installFromZip(signedZip("ming-v3-v79", "ming", "ming-v3", "v79"), modelsDir, base, trustedKeys, 10L, "v79", "supported", 8).ok)
        assertTrue(BbpackInstaller.installFromZip(signedZip("ace-v7-v79", "ace-flash", "ace-v7", "v79"), modelsDir, base, trustedKeys, 10L, "v79", "supported", 8).ok)
        assertTrue(BbpackInstaller.installFromZip(signedZip("ming-v3-v81", "ming", "ming-v3", "v81"), modelsDir, base, trustedKeys, 10L, "v81", "supported", 8).ok)

        // Failed cross-packId updates must leave ming-v3-v79 untouched.
        assertEquals("UNTRUSTED_SIGNATURE", BbpackInstaller.installFromZip(signedZip("ming-v4-v79", "ming", "ming-v4", "v79", badSig = true), modelsDir, base, trustedKeys, 10L, "v79", "supported", 8).code)
        assertEquals("SHA256_MISMATCH", BbpackInstaller.installFromZip(signedZip("ming-v4-v79", "ming", "ming-v4", "v79", corruptGraph = true), modelsDir, base, trustedKeys, 10L, "v79", "supported", 8).code)
        assertEquals("APP_UPDATE_REQUIRED", BbpackInstaller.installFromZip(signedZip("ming-v4-v79", "ming", "ming-v4", "v79", minApp = 99L), modelsDir, base, trustedKeys, 10L, "v79", "supported", 8).code)
        assertEquals("CANCELLED", BbpackInstaller.installFromZip(signedZip("ming-v4-v79", "ming", "ming-v4", "v79"), modelsDir, base, trustedKeys, 10L, "v79", "supported", 8, isCancelled = { true }).code)
        assertTrue(File(modelsDir, "ming-v3-v79").isDirectory)
        assertFalse(File(modelsDir, "ming-v4-v79").exists())

        // Valid cross-packId upgrade with pruneSupersededPackIds=true removes ONLY ming-v3-v79 and reports it in replacedPackIds.
        val upgraded = BbpackInstaller.installFromZip(
            zipFile = signedZip("ming-v4-v79", "ming", "ming-v4", "v79"),
            modelsDir = modelsDir,
            boundaryDir = base,
            trustedPublicKeys = trustedKeys,
            currentAppVersionCode = 10L,
            deviceHexagonArch = "v79",
            deviceNativeFp16 = "supported",
            devicePhysicalVtcmMb = 8,
            pruneSupersededPackIds = true,
        )
        assertTrue("Expected upgrade success: ${upgraded.code}", upgraded.ok)
        assertEquals(listOf("ming-v3-v79"), upgraded.replacedPackIds)
        assertTrue(File(modelsDir, "ming-v4-v79").isDirectory)
        assertFalse(File(modelsDir, "ming-v3-v79").exists())
        assertTrue(File(modelsDir, "ace-v7-v79").isDirectory)
        assertTrue(File(modelsDir, "ming-v3-v81").isDirectory)
        assertTrue(modelsDir.listFiles().orEmpty().none { it.name.startsWith(".bbpack_trash_") })
    }

    @Test
    fun pruneSupersededPackIdsRequiresFlagSignatureAndStrictlyNewerVersion() {
        val base = tempFolder.newFolder("cross_pack_version_guard")
        val modelsDir = File(base, "models").apply { mkdirs() }
        val kp = java.security.KeyPairGenerator.getInstance("Ed25519").generateKeyPair()
        val trustedKeys = listOf(kp.public.encoded.takeLast(32).toByteArray())
        val model = qttsBytes()
        val modelSha = sha256Hex(model)
        val graph = "CTX".toByteArray(StandardCharsets.UTF_8)
        val graphSha = sha256Hex(graph)
        val accelBytes = """{"schema_version":1,"backend_id":"qnn","files":{"graph.bin":"$graphSha"}}""".toByteArray(StandardCharsets.UTF_8)
        val accelSha = sha256Hex(accelBytes)

        fun signedZip(packId: String, version: String): File {
            val manifestBytes = """{"accelBackend":"qnn","files":{"accel/qnn/accel_bundle_manifest.json":"$accelSha","accel/qnn/graph.bin":"$graphSha","model.qtts":"$modelSha"},"minAppVersionCode":10,"modelFile":"model.qtts","modelFp":"$FP_HEX","modelId":"ming","packId":"$packId","packSchemaVersion":1,"packVersion":"$version","qnnSdkVersion":"2.53.0","targetArch":"v79"}""".toByteArray(StandardCharsets.UTF_8)
            val sigBytes = java.security.Signature.getInstance("Ed25519").run {
                initSign(kp.private)
                update(manifestBytes)
                sign().joinToString("") { "%02x".format(it) }.toByteArray(StandardCharsets.US_ASCII)
            }
            return writeZip(
                File(base, "$packId.bbpack"),
                listOf(
                    "pack_manifest.json" to manifestBytes,
                    "pack_manifest.sig" to sigBytes,
                    "model.qtts" to model,
                    "accel/qnn/graph.bin" to graph,
                    "accel/qnn/accel_bundle_manifest.json" to accelBytes,
                ),
            )
        }

        // Strict version helper sanity checks.
        assertTrue(BbpackInstaller.isStrictlyNewerPackVersion("ming-v3", "ming-v4"))
        assertFalse(BbpackInstaller.isStrictlyNewerPackVersion("ming-v5", "ming-v4"))
        assertFalse(BbpackInstaller.isStrictlyNewerPackVersion("ming-v4", "ming-v4"))
        assertFalse(BbpackInstaller.isStrictlyNewerPackVersion("cpu-v1", "ming-v4"))
        assertFalse(BbpackInstaller.isStrictlyNewerPackVersion("ming-v03", "ming-v4"))
        assertFalse(BbpackInstaller.isStrictlyNewerPackVersion("ming-v3-rc1", "ming-v4"))

        // Default pruneSupersededPackIds=false MUST NOT delete existing siblings.
        assertTrue(BbpackInstaller.installFromZip(signedZip("ming-v3-v79", "ming-v3"), modelsDir, base, trustedKeys, 10L, "v79", "supported", 8).ok)
        assertTrue(BbpackInstaller.installFromZip(signedZip("ming-v5-v79", "ming-v5"), modelsDir, base, trustedKeys, 10L, "v79", "supported", 8).ok)
        assertTrue(File(modelsDir, "ming-v3-v79").isDirectory)
        assertTrue(File(modelsDir, "ming-v5-v79").isDirectory)

        // Unsigned CPU pack even with pruneSupersededPackIds=true MUST NOT prune sibling CPU packs.
        assertTrue(BbpackInstaller.installFromZip(unsignedCpuZip(File(base, "cpu1.bbpack"), "ming-cpu-v1"), modelsDir, base, trustedKeys, 1L, "v79").ok)
        val cpu2 = BbpackInstaller.installFromZip(unsignedCpuZip(File(base, "cpu2.bbpack"), "ming-cpu-v2"), modelsDir, base, trustedKeys, 1L, "v79", pruneSupersededPackIds = true)
        assertTrue(cpu2.ok)
        assertTrue(cpu2.replacedPackIds.isEmpty())
        assertTrue(File(modelsDir, "ming-cpu-v1").isDirectory)
        assertTrue(File(modelsDir, "ming-cpu-v2").isDirectory)

        // Installing signed ming-v4 with pruneSupersededPackIds=true prunes ONLY v3 and preserves v5.
        val v4 = BbpackInstaller.installFromZip(
            zipFile = signedZip("ming-v4-v79", "ming-v4"),
            modelsDir = modelsDir,
            boundaryDir = base,
            trustedPublicKeys = trustedKeys,
            currentAppVersionCode = 10L,
            deviceHexagonArch = "v79",
            deviceNativeFp16 = "supported",
            devicePhysicalVtcmMb = 8,
            pruneSupersededPackIds = true,
        )
        assertTrue(v4.ok)
        assertEquals(listOf("ming-v3-v79"), v4.replacedPackIds)
        assertFalse(File(modelsDir, "ming-v3-v79").exists())
        assertTrue(File(modelsDir, "ming-v4-v79").isDirectory)
        assertTrue(File(modelsDir, "ming-v5-v79").isDirectory)
    }

    @Test
    fun samePackIdDowngradeAndIncomparableVersionAreRejectedWhenPruning() {
        val base = tempFolder.newFolder("same_pack_downgrade_guard")
        val modelsDir = File(base, "models").apply { mkdirs() }
        val kp = java.security.KeyPairGenerator.getInstance("Ed25519").generateKeyPair()
        val trustedKeys = listOf(kp.public.encoded.takeLast(32).toByteArray())
        val model = qttsBytes()
        val modelSha = sha256Hex(model)
        val graph = "CTX".toByteArray(StandardCharsets.UTF_8)
        val graphSha = sha256Hex(graph)
        val accelBytes = """{"schema_version":1,"backend_id":"qnn","files":{"graph.bin":"$graphSha"}}""".toByteArray(StandardCharsets.UTF_8)
        val accelSha = sha256Hex(accelBytes)

        fun signedZip(packId: String, version: String): File {
            val manifestBytes = """{"accelBackend":"qnn","files":{"accel/qnn/accel_bundle_manifest.json":"$accelSha","accel/qnn/graph.bin":"$graphSha","model.qtts":"$modelSha"},"minAppVersionCode":10,"modelFile":"model.qtts","modelFp":"$FP_HEX","modelId":"ming","packId":"$packId","packSchemaVersion":1,"packVersion":"$version","qnnSdkVersion":"2.53.0","targetArch":"v79"}""".toByteArray(StandardCharsets.UTF_8)
            val sigBytes = java.security.Signature.getInstance("Ed25519").run {
                initSign(kp.private)
                update(manifestBytes)
                sign().joinToString("") { "%02x".format(it) }.toByteArray(StandardCharsets.US_ASCII)
            }
            return writeZip(
                File(base, "$packId-$version.bbpack"),
                listOf(
                    "pack_manifest.json" to manifestBytes,
                    "pack_manifest.sig" to sigBytes,
                    "model.qtts" to model,
                    "accel/qnn/graph.bin" to graph,
                    "accel/qnn/accel_bundle_manifest.json" to accelBytes,
                ),
            )
        }

        // Seed sibling v3 and target packId at v5.
        assertTrue(BbpackInstaller.installFromZip(signedZip("ming-v3-v79", "ming-v3"), modelsDir, base, trustedKeys, 10L, "v79", "supported", 8).ok)
        assertTrue(BbpackInstaller.installFromZip(signedZip("ming-target-v79", "ming-v5"), modelsDir, base, trustedKeys, 10L, "v79", "supported", 8).ok)

        // Downgrade v5 -> v4 with pruneSupersededPackIds=true must fail and preserve both v5 and sibling v3.
        val downgrade = BbpackInstaller.installFromZip(
            zipFile = signedZip("ming-target-v79", "ming-v4"),
            modelsDir = modelsDir,
            boundaryDir = base,
            trustedPublicKeys = trustedKeys,
            currentAppVersionCode = 10L,
            deviceHexagonArch = "v79",
            deviceNativeFp16 = "supported",
            devicePhysicalVtcmMb = 8,
            pruneSupersededPackIds = true,
        )
        assertFalse(downgrade.ok)
        assertEquals("DOWNGRADE_REJECTED", downgrade.code)
        assertEquals("ming-v5", BbpackInstaller.verifyInstalledPackDir(File(modelsDir, "ming-target-v79"), base, trustedKeys, 10L, "v79", "supported", 8)!!.manifest.packVersion)
        assertTrue(File(modelsDir, "ming-v3-v79").isDirectory)

        // Same-version repair (v5 -> v5) succeeds cleanly when pruning.
        val repair = BbpackInstaller.installFromZip(
            zipFile = signedZip("ming-target-v79", "ming-v5"),
            modelsDir = modelsDir,
            boundaryDir = base,
            trustedPublicKeys = trustedKeys,
            currentAppVersionCode = 10L,
            deviceHexagonArch = "v79",
            deviceNativeFp16 = "supported",
            devicePhysicalVtcmMb = 8,
            pruneSupersededPackIds = true,
        )
        assertTrue("Expected same-version repair ok: ${repair.code}", repair.ok)
        assertFalse(File(modelsDir, "ming-v3-v79").exists())

        // Incomparable version (ming-v5-dev) must also reject signed v4 overwrite when pruning.
        assertTrue(BbpackInstaller.installFromZip(signedZip("ming-dev-v79", "ming-v5-dev"), modelsDir, base, trustedKeys, 10L, "v79", "supported", 8).ok)
        val incomp = BbpackInstaller.installFromZip(
            zipFile = signedZip("ming-dev-v79", "ming-v4"),
            modelsDir = modelsDir,
            boundaryDir = base,
            trustedPublicKeys = trustedKeys,
            currentAppVersionCode = 10L,
            deviceHexagonArch = "v79",
            deviceNativeFp16 = "supported",
            devicePhysicalVtcmMb = 8,
            pruneSupersededPackIds = true,
        )
        assertFalse(incomp.ok)
        assertEquals("DOWNGRADE_REJECTED", incomp.code)
        assertEquals("ming-v5-dev", BbpackInstaller.verifyInstalledPackDir(File(modelsDir, "ming-dev-v79"), base, trustedKeys, 10L, "v79", "supported", 8)!!.manifest.packVersion)

        // Missing or corrupt manifest in existing target dir must fail-closed with DOWNGRADE_REJECTED.
        val missingManifestDir = File(modelsDir, "ming-missing-v79").apply { mkdirs() }
        File(missingManifestDir, "keep.txt").writeText("preserve")
        val missingRes = BbpackInstaller.installFromZip(
            zipFile = signedZip("ming-missing-v79", "ming-v4"),
            modelsDir = modelsDir,
            boundaryDir = base,
            trustedPublicKeys = trustedKeys,
            currentAppVersionCode = 10L,
            deviceHexagonArch = "v79",
            deviceNativeFp16 = "supported",
            devicePhysicalVtcmMb = 8,
            pruneSupersededPackIds = true,
        )
        assertFalse(missingRes.ok)
        assertEquals("DOWNGRADE_REJECTED", missingRes.code)
        assertTrue(File(missingManifestDir, "keep.txt").isFile)

        val corruptManifestDir = File(modelsDir, "ming-corrupt-v79").apply { mkdirs() }
        File(corruptManifestDir, BbpackInstaller.MANIFEST_NAME).writeText("{not-json")
        val corruptRes = BbpackInstaller.installFromZip(
            zipFile = signedZip("ming-corrupt-v79", "ming-v4"),
            modelsDir = modelsDir,
            boundaryDir = base,
            trustedPublicKeys = trustedKeys,
            currentAppVersionCode = 10L,
            deviceHexagonArch = "v79",
            deviceNativeFp16 = "supported",
            devicePhysicalVtcmMb = 8,
            pruneSupersededPackIds = true,
        )
        assertFalse(corruptRes.ok)
        assertEquals("DOWNGRADE_REJECTED", corruptRes.code)
        assertEquals("{not-json", File(corruptManifestDir, BbpackInstaller.MANIFEST_NAME).readText())
    }
}
