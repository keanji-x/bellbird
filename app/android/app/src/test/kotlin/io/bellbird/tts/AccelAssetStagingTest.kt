package io.bellbird.tts

import io.bellbird.tts.packaging.ACCEL_BUNDLE_MANIFEST_NAME
import io.bellbird.tts.packaging.BackendManifestStatus
import io.bellbird.tts.packaging.MAX_BUNDLE_MANIFEST_BYTES
import io.bellbird.tts.packaging.computeAccelContentStamp
import io.bellbird.tts.packaging.generationDirName
import io.bellbird.tts.packaging.resolveAccelContentStampAndDigests
import io.bellbird.tts.packaging.resolveEffectiveCacheDir
import io.bellbird.tts.packaging.syncAccelAssets
import io.bellbird.tts.packaging.syncHtpAssets
import java.io.File
import java.io.IOException
import java.nio.file.Files
import java.security.MessageDigest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class AccelAssetStagingTest {

    private fun newTempDir(prefix: String): File =
        Files.createTempDirectory(prefix).toFile()

    @Test
    fun multiBackendIsolationAndIdempotentSha256CacheHit() {
        val cache = newTempDir("bellbird_accel_multi_")
        try {
            val payloads = mapOf(
                ("qnn" to "voxcpm2.locdit.b1.ctx.onnx") to "QNN_LOCDIT_V79_BYTES".toByteArray(),
                ("qnn" to "accel_bundle_manifest.json") to "{\"schema_version\":1}".toByteArray(),
                ("vulkan" to "voxcpm2.locdit.b1.ctx.onnx") to "VULKAN_SHADER_CACHE_BYTES".toByteArray(),
            )
            var copies = 0
            val ok1 = syncAccelAssets(
                cacheDir = cache,
                currentStamp = "10:1700000000",
                backendAssets = mapOf(
                    "qnn" to listOf("voxcpm2.locdit.b1.ctx.onnx", "accel_bundle_manifest.json"),
                    "vulkan" to listOf("voxcpm2.locdit.b1.ctx.onnx"),
                ),
                expectedLength = { b, n -> payloads[b to n]?.size?.toLong() ?: -1L },
                copyAsset = { b, n, tmp ->
                    copies += 1
                    tmp.writeBytes(payloads.getValue(b to n))
                },
            )
            assertTrue(ok1)
            assertEquals(3, copies)

            // Same filename in two backends is cleanly isolated in generation-scoped directories.
            val gen10 = generationDirName("10:1700000000")
            val qnnFile = File(cache, "accel/qnn/$gen10/voxcpm2.locdit.b1.ctx.onnx")
            val vkFile = File(cache, "accel/vulkan/$gen10/voxcpm2.locdit.b1.ctx.onnx")
            assertEquals("QNN_LOCDIT_V79_BYTES", qnnFile.readText())
            assertEquals("VULKAN_SHADER_CACHE_BYTES", vkFile.readText())

            // Top-level & backend manifests match Rust `parse_android_staged_manifest` contract.
            val topLines = File(cache, ".accel_staged_manifest").readLines()
            assertEquals(listOf("10:1700000000", "qnn", "vulkan"), topLines)
            val qnnManifestLines = File(cache, "accel/qnn/.accel_backend_manifest").readLines()
            assertEquals("10:1700000000", qnnManifestLines[0])
            assertEquals("gen=$gen10", qnnManifestLines[1])

            // Second sync with identical stamp + untouched files hits fast path (0 copies).
            val ok2 = syncAccelAssets(
                cacheDir = cache,
                currentStamp = "10:1700000000",
                backendAssets = mapOf(
                    "qnn" to listOf("voxcpm2.locdit.b1.ctx.onnx", "accel_bundle_manifest.json"),
                    "vulkan" to listOf("voxcpm2.locdit.b1.ctx.onnx"),
                ),
                expectedLength = { b, n -> payloads[b to n]?.size?.toLong() ?: -1L },
                copyAsset = { _, _, _ -> throw AssertionError("unexpected re-copy on cache hit") },
            )
            assertTrue(ok2)

            // Tampering with staged file bytes (same length!) MUST trigger SHA-256 re-stage.
            qnnFile.writeBytes("XNN_LOCDIT_V79_BYTES".toByteArray())
            var restaged = 0
            val ok3 = syncAccelAssets(
                cacheDir = cache,
                currentStamp = "10:1700000000",
                backendAssets = mapOf(
                    "qnn" to listOf("voxcpm2.locdit.b1.ctx.onnx", "accel_bundle_manifest.json"),
                    "vulkan" to listOf("voxcpm2.locdit.b1.ctx.onnx"),
                ),
                expectedLength = { b, n -> payloads[b to n]?.size?.toLong() ?: -1L },
                copyAsset = { b, n, tmp ->
                    restaged += 1
                    tmp.writeBytes(payloads.getValue(b to n))
                },
            )
            assertTrue(ok3)
            assertEquals(2, restaged) // Only `qnn` backend re-staged; `vulkan` stayed cache-hit!
            assertEquals("QNN_LOCDIT_V79_BYTES", qnnFile.readText())
        } finally {
            cache.deleteRecursively()
        }
    }

    @Test
    fun legacyRootHtpMigrationAndCorruptedManifestPreserveUserAndRepackFiles() {
        val cache = newTempDir("bellbird_accel_legacy_")
        try {
            // Simulate old manifestless + corrupted-manifest root files alongside user/repack files.
            val legacyKnown = File(cache, "voxcpm2.locdit.b1.ctx.onnx").apply { writeText("OLD_V2") }
            val userOnnx = File(cache, "user_custom_model.onnx").apply { writeText("KEEP_ME") }
            val repackFile = File(cache, "voxcpm2.repack").apply { writeText("KEEP_REPACK") }
            val c2wFile = File(cache, "vocoder.c2wi8").apply { writeText("KEEP_C2W") }
            // Corrupted legacy manifest attempting to inject path traversal / user file deletion.
            File(cache, ".htp_staged_manifest").writeText("1:old\n../evil.onnx\nuser_custom_model.onnx\n")

            val ok = syncHtpAssets(
                cacheDir = cache,
                currentStamp = "20:1700000500",
                htpAssets = listOf("voxcpm2.locdit.b1.ctx.onnx"),
                expectedLength = { 10L },
                copyAsset = { _, tmp -> tmp.writeText("NEW_V3_CTX") },
            )
            assertTrue(ok)
            // Legacy Bellbird root graph and old manifest cleaned up:
            assertFalse(legacyKnown.exists())
            assertFalse(File(cache, ".htp_staged_manifest").exists())
            // User & engine cache files 100% preserved:
            assertEquals("KEEP_ME", userOnnx.readText())
            assertEquals("KEEP_REPACK", repackFile.readText())
            assertEquals("KEEP_C2W", c2wFile.readText())
            // New graph staged cleanly under generation-isolated accel/qnn/gen_<16hex>/:
            val gen20 = generationDirName("20:1700000500")
            assertEquals("NEW_V3_CTX", File(cache, "accel/qnn/$gen20/voxcpm2.locdit.b1.ctx.onnx").readText())

            // Downgrade to pure CPU APK (empty asset map): removes managed accel dirs & top manifest,
            // while still preserving user & repack files.
            val okCpu = syncAccelAssets(
                cacheDir = cache,
                currentStamp = "21:1700000900",
                backendAssets = emptyMap(),
                expectedLength = { _, _ -> -1L },
                copyAsset = { _, _, _ -> throw AssertionError("CPU APK should not copy") },
            )
            assertTrue(okCpu)
            assertFalse(File(cache, ".accel_staged_manifest").exists())
            assertFalse(File(cache, "accel/qnn/$gen20/voxcpm2.locdit.b1.ctx.onnx").exists())
            assertEquals("KEEP_ME", userOnnx.readText())
            assertEquals("KEEP_REPACK", repackFile.readText())
            assertEquals("KEEP_C2W", c2wFile.readText())
        } finally {
            cache.deleteRecursively()
        }
    }

    @Test
    fun failureInjectionAndSymlinkRejectionFailClosedToCpuFallback() {
        val cache = newTempDir("bellbird_accel_fail_")
        try {
            // Seed a valid previous generation first.
            val seedOk = syncAccelAssets(
                cacheDir = cache,
                currentStamp = "30:100",
                backendAssets = mapOf("qnn" to listOf("voxcpm2.locdit.b1.ctx.onnx")),
                expectedLength = { _, _ -> 8L },
                copyAsset = { _, _, tmp -> tmp.writeText("GOOD_V30") },
            )
            assertTrue(seedOk)
            assertTrue(File(cache, ".accel_staged_manifest").isFile)

            // 1. Copy failure mid-upgrade invalidates top-level manifest and routes to cpu_fallback/.
            val copyFail = syncAccelAssets(
                cacheDir = cache,
                currentStamp = "31:200",
                backendAssets = mapOf("qnn" to listOf("voxcpm2.locdit.b1.ctx.onnx")),
                expectedLength = { _, _ -> 8L },
                copyAsset = { _, _, _ -> throw IOException("simulated ENOSPC") },
            )
            assertFalse(copyFail)
            assertFalse(File(cache, ".accel_staged_manifest").exists())
            val fbDir = resolveEffectiveCacheDir(cache, copyFail)
            assertEquals("cpu_fallback", fbDir.name)
            assertFalse(File(fbDir, ".accel_staged_manifest").exists())

            // 2. Enumeration failure (`null`) fails closed.
            assertFalse(
                syncAccelAssets(
                    cacheDir = cache,
                    currentStamp = "32:300",
                    backendAssets = null,
                    expectedLength = { _, _ -> -1L },
                    copyAsset = { _, _, _ -> },
                ),
            )

            // 3. Unsafe traversal filename fails closed.
            assertFalse(
                syncAccelAssets(
                    cacheDir = cache,
                    currentStamp = "33:400",
                    backendAssets = mapOf("qnn" to listOf("../escape.onnx")),
                    expectedLength = { _, _ -> 4L },
                    copyAsset = { _, _, tmp -> tmp.writeText("1234") },
                ),
            )

            // 4. Symlink accel directory fails closed.
            val target = newTempDir("bellbird_symlink_target_")
            try {
                File(cache, "accel").deleteRecursively()
                Files.createSymbolicLink(File(cache, "accel").toPath(), target.toPath())
                assertFalse(
                    syncAccelAssets(
                        cacheDir = cache,
                        currentStamp = "34:500",
                        backendAssets = mapOf("qnn" to listOf("voxcpm2.locdit.b1.ctx.onnx")),
                        expectedLength = { _, _ -> 4L },
                        copyAsset = { _, _, tmp -> tmp.writeText("1234") },
                    ),
                )

                // 5. Symlink cpu_fallback MUST throw IOException and NEVER delete target manifest!
                val victimManifest = File(target, ".accel_staged_manifest").apply { writeText("DO_NOT_DELETE\n") }
                File(cache, "cpu_fallback").deleteRecursively()
                Files.createSymbolicLink(File(cache, "cpu_fallback").toPath(), target.toPath())
                var threw = false
                try {
                    resolveEffectiveCacheDir(cache, syncOk = false)
                } catch (_: IOException) {
                    threw = true
                }
                assertTrue("resolveEffectiveCacheDir must reject symlink cpu_fallback", threw)
                assertTrue("symlink target manifest must remain untouched", victimManifest.exists())
            } finally {
                target.deleteRecursively()
            }
        } finally {
            cache.deleteRecursively()
        }
    }

    @Test
    fun corruptedNewManifestAndForgedLegacyManifestNeverDeleteUserFilesAndSupportsOnnxData() {
        val cache = newTempDir("bellbird_accel_corrupt_protect_")
        try {
            // 1. Forged legacy `.htp_staged_manifest` with clean header + user files MUST NOT delete them!
            val rootUserOnnx = File(cache, "user.onnx").apply { writeText("USER_ONNX") }
            val rootUserJson = File(cache, "user.json").apply { writeText("USER_JSON") }
            File(cache, ".htp_staged_manifest").writeText("1:valid\nuser.onnx\nuser.json\n")

            // 2. Corrupted backend manifest listing a user file before a malformed line MUST NOT prune it!
            val qnnDir = File(cache, "accel/qnn").apply { mkdirs() }
            val backendUserFile = File(qnnDir, "user_keep.onnx").apply { writeText("KEEP_IN_BACKEND") }
            val sha = "a".repeat(64)
            File(qnnDir, ".accel_backend_manifest").writeText(
                "9:old\nuser_keep.onnx\t15\t$sha\nMALFORMED_LINE\n",
            )

            val ok = syncAccelAssets(
                cacheDir = cache,
                currentStamp = "40:900",
                backendAssets = mapOf(
                    "qnn" to listOf(
                        "voxcpm2.locdit.b1.ctx.onnx",
                        "voxcpm2.locdit.b1.onnx.data",
                        "accel_bundle_manifest.json",
                    ),
                ),
                expectedLength = { _, n ->
                    when (n) {
                        "voxcpm2.locdit.b1.ctx.onnx" -> 7L
                        "voxcpm2.locdit.b1.onnx.data" -> 9L
                        else -> 2L
                    }
                },
                copyAsset = { _, n, tmp ->
                    when (n) {
                        "voxcpm2.locdit.b1.ctx.onnx" -> tmp.writeText("CTX_V40")
                        "voxcpm2.locdit.b1.onnx.data" -> tmp.writeText("EXT_DATA!")
                        else -> tmp.writeText("{}")
                    }
                },
            )
            assertTrue(ok)
            assertEquals("USER_ONNX", rootUserOnnx.readText())
            assertEquals("USER_JSON", rootUserJson.readText())
            assertEquals("KEEP_IN_BACKEND", backendUserFile.readText())
            val gen40 = generationDirName("40:900")
            assertEquals("EXT_DATA!", File(qnnDir, "$gen40/voxcpm2.locdit.b1.onnx.data").readText())
            // User/stale file in `accel/qnn/` is completely isolated OUTSIDE `gen_<16hex>/`!
            assertFalse(File(qnnDir, "$gen40/user_keep.onnx").exists())

            // 3. Symlinked top-level manifest in empty-asset (CPU) mode MUST fail closed!
            val decoy = File(cache, "decoy_manifest").apply { writeText("DECOY") }
            File(cache, ".accel_staged_manifest").delete()
            Files.createSymbolicLink(File(cache, ".accel_staged_manifest").toPath(), decoy.toPath())
            val emptyRes = syncAccelAssets(
                cacheDir = cache,
                currentStamp = "41:950",
                backendAssets = emptyMap(),
                expectedLength = { _, _ -> -1L },
                copyAsset = { _, _, _ -> },
            )
            assertFalse("symlinked top manifest must fail closed even on empty assets", emptyRes)
            assertTrue("symlink target must not be deleted", decoy.exists())
        } finally {
            cache.deleteRecursively()
        }
    }

    @Test
    fun sameNameRootUserFileAndUnownedGenDirSurviveRevocationAndFailedStaging() {
        val cache = newTempDir("bellbird_accel_owner_sep_")
        try {
            val qnnDir = File(cache, "accel/qnn").apply { mkdirs() }
            // User places a file in `accel/qnn/` with the EXACT SAME filename as a managed asset,
            // AND an unowned directory matching `gen_<16hex>`!
            val userSameName = File(qnnDir, "voxcpm2.locdit.b1.ctx.onnx").apply {
                writeText("USER_ROOT_DO_NOT_DELETE")
            }
            val unownedGen = File(qnnDir, "gen_deadbeef01234567").apply { mkdirs() }
            val unownedNote = File(unownedGen, "user_note.txt").apply { writeText("KEEP_ME") }

            // 1. Normal generation sync stages managed asset under owned `gen_<hash>/` without touching root!
            val ok = syncAccelAssets(
                cacheDir = cache,
                currentStamp = "50:1000",
                backendAssets = mapOf(
                    "qnn" to listOf("voxcpm2.locdit.b1.ctx.onnx", "accel_bundle_manifest.json"),
                ),
                expectedLength = { _, n -> if (n.endsWith(".onnx")) 7L else 2L },
                copyAsset = { _, n, tmp -> tmp.writeText(if (n.endsWith(".onnx")) "MGD_V50" else "{}") },
            )
            assertTrue(ok)
            val gen50 = generationDirName("50:1000")
            assertEquals("MGD_V50", File(qnnDir, "$gen50/voxcpm2.locdit.b1.ctx.onnx").readText())
            assertEquals("USER_ROOT_DO_NOT_DELETE", userSameName.readText())
            assertEquals("KEEP_ME", unownedNote.readText())

            // 2. Failed staging cleanup MUST prune owned `gen50`/`gen51` without touching same-name root file or unowned gen dir!
            val failRes = syncAccelAssets(
                cacheDir = cache,
                currentStamp = "51:1050",
                backendAssets = mapOf(
                    "qnn" to listOf("voxcpm2.locdit.b1.ctx.onnx", "accel_bundle_manifest.json"),
                ),
                expectedLength = { _, _ -> -1L },
                copyAsset = { _, _, _ -> throw IOException("simulated disk full") },
            )
            assertFalse(failRes)
            assertEquals("USER_ROOT_DO_NOT_DELETE", userSameName.readText())
            assertEquals("KEEP_ME", unownedNote.readText())
            assertFalse(File(qnnDir, gen50).exists())

            // 3. Re-stage cleanly, then revoke backend completely (empty map): owned gen removed, user files preserved!
            assertTrue(
                syncAccelAssets(
                    cacheDir = cache,
                    currentStamp = "52:1100",
                    backendAssets = mapOf(
                        "qnn" to listOf("voxcpm2.locdit.b1.ctx.onnx", "accel_bundle_manifest.json"),
                    ),
                    expectedLength = { _, n -> if (n.endsWith(".onnx")) 7L else 2L },
                    copyAsset = { _, n, tmp -> tmp.writeText(if (n.endsWith(".onnx")) "MGD_V52" else "{}") },
                ),
            )
            val gen52 = generationDirName("52:1100")
            assertTrue(File(qnnDir, "$gen52/voxcpm2.locdit.b1.ctx.onnx").exists())

            assertTrue(
                syncAccelAssets(
                    cacheDir = cache,
                    currentStamp = "53:1200",
                    backendAssets = emptyMap(),
                    expectedLength = { _, _ -> -1L },
                    copyAsset = { _, _, _ -> },
                ),
            )
            assertFalse(File(qnnDir, gen52).exists())
            assertEquals("USER_ROOT_DO_NOT_DELETE", userSameName.readText())
            assertEquals("KEEP_ME", unownedNote.readText())

            // 4. Truncated/missing `gen=` line in `.accel_backend_manifest` (forged/corrupted into
            //    legacyFlat shape) MUST NOT delete a root user file whose content/SHA-256 differs!
            val bogusSha = "b".repeat(64)
            File(qnnDir, ".accel_backend_manifest").writeText(
                "54:1250\nvoxcpm2.locdit.b1.ctx.onnx\t23\t$bogusSha\n",
            )
            assertTrue(
                syncAccelAssets(
                    cacheDir = cache,
                    currentStamp = "55:1300",
                    backendAssets = emptyMap(),
                    expectedLength = { _, _ -> -1L },
                    copyAsset = { _, _, _ -> },
                ),
            )
            assertEquals("USER_ROOT_DO_NOT_DELETE", userSameName.readText())

            // 5. Corrupted `.accel_owned_gens` mixing a valid-looking line with a bad line MUST NOT
            //    delete ANY `gen_<16hex>` directory, MUST fail closed & quarantine metadata, AND
            //    subsequent launch MUST recover cleanly instead of wedging permanently on CPU!
            File(qnnDir, ".accel_owned_gens").writeText("gen_deadbeef01234567\tbad_stamp\nCORRUPT\n")
            val corruptSync = syncAccelAssets(
                cacheDir = cache,
                currentStamp = "56:1350",
                backendAssets = mapOf("qnn" to listOf("accel_bundle_manifest.json")),
                expectedLength = { _, _ -> 2L },
                copyAsset = { _, _, tmp -> tmp.writeText("{}") },
            )
            assertFalse("corrupted .accel_owned_gens must fail closed", corruptSync)
            assertEquals("KEEP_ME", unownedNote.readText())
            assertEquals("USER_ROOT_DO_NOT_DELETE", userSameName.readText())
            // Next launch after quarantine recovers cleanly!
            val recoveredSync = syncAccelAssets(
                cacheDir = cache,
                currentStamp = "56:1350",
                backendAssets = mapOf("qnn" to listOf("accel_bundle_manifest.json")),
                expectedLength = { _, _ -> 2L },
                copyAsset = { _, _, tmp -> tmp.writeText("{}") },
            )
            assertTrue("launch after quarantining corrupt .accel_owned_gens must recover", recoveredSync)
            assertEquals("KEEP_ME", unownedNote.readText())
            assertEquals("USER_ROOT_DO_NOT_DELETE", userSameName.readText())

            // 6. Real upgrade from db935c8 single-column `.accel_owned_gens` (`gen_<16hex>` only) +
            //    intact `.accel_backend_manifest` MUST migrate atomically to stamp-bound v2 format,
            //    succeed immediately AND on subsequent launch/upgrade, while preserving unowned dirs!
            val gen56 = generationDirName("56:1350")
            File(qnnDir, ".accel_owned_gens").writeText("$gen56\n")
            val sameLaunchUpgrade = syncAccelAssets(
                cacheDir = cache,
                currentStamp = "56:1350",
                backendAssets = mapOf("qnn" to listOf("accel_bundle_manifest.json")),
                expectedLength = { _, _ -> 2L },
                copyAsset = { _, _, tmp -> tmp.writeText("{}") },
            )
            assertTrue("upgrade from db935c8 single-column .accel_owned_gens must succeed", sameLaunchUpgrade)
            assertTrue(
                "migrated .accel_owned_gens must now record stamp-bound two-column entry",
                File(qnnDir, ".accel_owned_gens").readText().contains("$gen56\t56:1350"),
            )
            val nextVersionUpgrade = syncAccelAssets(
                cacheDir = cache,
                currentStamp = "57:1400",
                backendAssets = mapOf("qnn" to listOf("accel_bundle_manifest.json")),
                expectedLength = { _, _ -> 2L },
                copyAsset = { _, _, tmp -> tmp.writeText("{}") },
            )
            assertTrue("subsequent APK upgrade after migration must succeed", nextVersionUpgrade)
            assertFalse("migrated old gen56 must be pruned after upgrade to 57:1400", File(qnnDir, gen56).exists())
            assertTrue(File(qnnDir, "${generationDirName("57:1400")}/accel_bundle_manifest.json").exists())
            assertEquals("KEEP_ME", unownedNote.readText())
            assertEquals("USER_ROOT_DO_NOT_DELETE", userSameName.readText())

            // 7. Single-column legacy migration rejected because an extra user file exists inside
            //    `prev.genDir` (AND when a managed file's SHA-256 differs): quarantine MUST preserve
            //    that directory AND its user file (never re-infer ownership in failClosed!), and
            //    the next launch with the SAME stamp MUST recover into a non-colliding `gen_*` dir
            //    and hit fast-path cache on the 3rd launch!
            val gen57 = generationDirName("57:1400")
            val userExtraInsideGen57 = File(qnnDir, "$gen57/user_extra.txt").apply {
                writeText("DO_NOT_DELETE_ON_MIGRATION_REJECT")
            }
            File(qnnDir, ".accel_owned_gens").writeText("$gen57\n")
            val rejectMig = syncAccelAssets(
                cacheDir = cache,
                currentStamp = "57:1400",
                backendAssets = mapOf("qnn" to listOf("accel_bundle_manifest.json")),
                expectedLength = { _, _ -> 2L },
                copyAsset = { _, _, tmp -> tmp.writeText("{}") },
            )
            assertFalse("single-col migration with extra user file must fail closed", rejectMig)
            assertEquals(
                "user file inside rejected gen57 MUST survive quarantine + failClosed!",
                "DO_NOT_DELETE_ON_MIGRATION_REJECT",
                userExtraInsideGen57.readText(),
            )
            assertFalse(
                "top-level manifest must be revoked after quarantine",
                File(cache, ".accel_staged_manifest").exists(),
            )

            // Launch 2 with the SAME stamp `57:1400` while orphan `gen57` still exists on disk:
            // MUST preserve `gen57` untouched and stage cleanly into non-colliding `57:1400#1`!
            var copyCount = 0
            val recoverSlot = syncAccelAssets(
                cacheDir = cache,
                currentStamp = "57:1400",
                backendAssets = mapOf("qnn" to listOf("accel_bundle_manifest.json")),
                expectedLength = { _, _ -> 2L },
                copyAsset = { _, _, tmp ->
                    copyCount += 1
                    tmp.writeText("{}")
                },
            )
            assertTrue("launch 2 with same stamp & existing orphan dir must recover cleanly", recoverSlot)
            assertEquals(1, copyCount)
            val gen57Alt = generationDirName("57:1400#1")
            assertTrue(File(qnnDir, "$gen57Alt/accel_bundle_manifest.json").exists())
            assertEquals("DO_NOT_DELETE_ON_MIGRATION_REJECT", userExtraInsideGen57.readText())

            // Launch 3 with the SAME stamp `57:1400`: MUST hit fast-path cache (0 copies) while
            // keeping orphan `gen57` & its user file completely intact!
            val cacheHit = syncAccelAssets(
                cacheDir = cache,
                currentStamp = "57:1400",
                backendAssets = mapOf("qnn" to listOf("accel_bundle_manifest.json")),
                expectedLength = { _, _ -> 2L },
                copyAsset = { _, _, _ -> copyCount += 1 },
            )
            assertTrue("launch 3 must hit fast-path cache on alternate generation slot", cacheHit)
            assertEquals(1, copyCount)
            assertEquals("DO_NOT_DELETE_ON_MIGRATION_REJECT", userExtraInsideGen57.readText())
            assertEquals("KEEP_ME", unownedNote.readText())
            assertEquals("USER_ROOT_DO_NOT_DELETE", userSameName.readText())
        } finally {
            cache.deleteRecursively()
        }
    }

    private fun sha256(bytes: ByteArray): String =
        MessageDigest.getInstance("SHA-256").digest(bytes).joinToString("") { "%02x".format(it) }

    private fun buildValidBundleManifestJson(
        backend: String = "qnn",
        filesBySubgraph: Map<String, Map<String, String>>,
    ): ByteArray {
        val sgJson = filesBySubgraph.entries.joinToString(",") { (sg, files) ->
            val filesJson = files.entries.joinToString(",") { (name, sha) -> "\"$name\":\"$sha\"" }
            "\"$sg\":{\"onnx_ir_version\":10,\"qnn_sdk_version\":\"2.48.0\",\"files\":{$filesJson}}"
        }
        return (
            "{\"schema_version\":1,\"runtime_abi\":3,\"backend_id\":\"$backend\"," +
                "\"target_tag\":\"$backend:v79\",\"model_fp\":\"${"a".repeat(32)}\"," +
                "\"subgraphs\":{$sgJson}}"
            ).toByteArray(Charsets.UTF_8)
    }

    @Test
    fun contentAddressedStampSkipsRecopyAcrossAppVersionUpgradesAndRestagesOnMutation() {
        val cache = newTempDir("bellbird_accel_content_stamp_")
        try {
            val ctxBytesV1 = "LOCDIT_V79_GRAPH_BYTES_V1".toByteArray()
            val binBytesV1 = "SHARED_WEIGHT_BIN_BYTES_V1".toByteArray()
            val manifestV1 = buildValidBundleManifestJson(
                backend = "qnn",
                filesBySubgraph = mapOf(
                    "voxcpm2.locdit.b1" to mapOf(
                        "voxcpm2.locdit.b1.ctx.onnx" to sha256(ctxBytesV1),
                        "voxcpm2.locdit.b1.ctx_qnn.bin" to sha256(binBytesV1),
                    ),
                ),
            )
            val assetsV1 = mapOf(
                "qnn" to listOf(
                    "voxcpm2.locdit.b1.ctx.onnx",
                    "voxcpm2.locdit.b1.ctx_qnn.bin",
                    ACCEL_BUNDLE_MANIFEST_NAME,
                ),
            )
            val payloadsV1 = mapOf(
                ("qnn" to "voxcpm2.locdit.b1.ctx.onnx") to ctxBytesV1,
                ("qnn" to "voxcpm2.locdit.b1.ctx_qnn.bin") to binBytesV1,
                ("qnn" to ACCEL_BUNDLE_MANIFEST_NAME) to manifestV1,
            )

            // App v4 -> v5 -> v6 code-only upgrade: fallbackStamp changes, manifest unchanged.
            val stampV4 = computeAccelContentStamp(assetsV1, { manifestV1 }, fallbackStamp = "4:1700000001")
            val stampV5 = computeAccelContentStamp(assetsV1, { manifestV1 }, fallbackStamp = "5:1700009999")
            assertTrue("expected content:<sha256> prefix, got $stampV4", stampV4.startsWith("content:"))
            assertEquals("content:<64hex> expected", "content:".length + 64, stampV4.length)
            assertEquals("code-only app upgrade must produce identical content stamp", stampV4, stampV5)

            // Initial staging (v4) copies 3 files.
            var copies = 0
            assertTrue(
                syncAccelAssets(
                    cacheDir = cache,
                    currentStamp = stampV4,
                    backendAssets = assetsV1,
                    expectedLength = { b, n -> payloadsV1.getValue(b to n).size.toLong() },
                    copyAsset = { b, n, tmp ->
                        copies += 1
                        tmp.writeBytes(payloadsV1.getValue(b to n))
                    },
                ),
            )
            assertEquals(3, copies)
            val genV1 = generationDirName(stampV4)
            assertTrue(File(cache, "accel/qnn/$genV1/voxcpm2.locdit.b1.ctx.onnx").isFile)

            // Code-only App upgrade (v5) with same content stamp triggers ZERO copies!
            assertTrue(
                syncAccelAssets(
                    cacheDir = cache,
                    currentStamp = stampV5,
                    backendAssets = assetsV1,
                    expectedLength = { b, n -> payloadsV1.getValue(b to n).size.toLong() },
                    copyAsset = { _, _, _ -> throw AssertionError("unexpected recopy on code-only upgrade") },
                ),
            )
            assertEquals(3, copies)

            // Update NPU graph bytes & manifest sha256 -> stamp MUST change & re-stage cleanly!
            val ctxBytesV2 = "LOCDIT_V79_GRAPH_BYTES_V2".toByteArray()
            val manifestV2 = buildValidBundleManifestJson(
                backend = "qnn",
                filesBySubgraph = mapOf(
                    "voxcpm2.locdit.b1" to mapOf(
                        "voxcpm2.locdit.b1.ctx.onnx" to sha256(ctxBytesV2),
                        "voxcpm2.locdit.b1.ctx_qnn.bin" to sha256(binBytesV1),
                    ),
                ),
            )
            val stampPlanV6 = resolveAccelContentStampAndDigests(assetsV1, { manifestV2 }, fallbackStamp = "6:1700015000")
            val stampV6 = stampPlanV6.stamp
            assertTrue(stampV6.startsWith("content:"))
            assertNotEquals("manifest mutation must produce a different content stamp", stampV4, stampV6)

            val payloadsV2 = payloadsV1 + mapOf(
                ("qnn" to "voxcpm2.locdit.b1.ctx.onnx") to ctxBytesV2,
                ("qnn" to ACCEL_BUNDLE_MANIFEST_NAME) to manifestV2,
            )
            var restaged = 0
            assertTrue(
                syncAccelAssets(
                    cacheDir = cache,
                    currentStamp = stampV6,
                    backendAssets = assetsV1,
                    expectedLength = { b, n -> payloadsV2.getValue(b to n).size.toLong() },
                    copyAsset = { b, n, tmp ->
                        restaged += 1
                        tmp.writeBytes(payloadsV2.getValue(b to n))
                    },
                    expectedDigests = stampPlanV6.expectedDigestsByBackend,
                ),
            )
            assertEquals(3, restaged)
            val genV2 = generationDirName(stampV6)
            assertFalse("old generation dir must be pruned after content update", File(cache, "accel/qnn/$genV1").exists())
            assertTrue(File(cache, "accel/qnn/$genV2/voxcpm2.locdit.b1.ctx.onnx").isFile)
            assertEquals("LOCDIT_V79_GRAPH_BYTES_V2", File(cache, "accel/qnn/$genV2/voxcpm2.locdit.b1.ctx.onnx").readText())

            // Upgrading to a CPU-only build (empty backendAssets) returns fallbackStamp and cleans up staged dir.
            val cpuStamp = computeAccelContentStamp(emptyMap(), { manifestV2 }, fallbackStamp = "7:1700020000")
            assertEquals("7:1700020000", cpuStamp)
            assertTrue(
                syncAccelAssets(
                    cacheDir = cache,
                    currentStamp = cpuStamp,
                    backendAssets = emptyMap(),
                    expectedLength = { _, _ -> -1L },
                    copyAsset = { _, _, _ -> throw AssertionError("CPU build should not copy") },
                ),
            )
            assertFalse(File(cache, ".accel_staged_manifest").exists())
            assertFalse(File(cache, "accel/qnn/$genV2").exists())
        } finally {
            cache.deleteRecursively()
        }
    }

    @Test
    fun contentAddressedStampDistinguishesLegacyNoManifestFromInvalidManifestFailClosed() {
        val fallback = "12:1700000123"
        val validSha = "b".repeat(64)
        val assets = mapOf(
            "qnn" to listOf("voxcpm2.locdit.b1.ctx.onnx", ACCEL_BUNDLE_MANIFEST_NAME),
        )
        val goodManifest = buildValidBundleManifestJson(
            backend = "qnn",
            filesBySubgraph = mapOf("voxcpm2.locdit.b1" to mapOf("voxcpm2.locdit.b1.ctx.onnx" to validSha)),
        )

        // A. Genuine LEGACY_NO_MANIFEST (manifest absent from backend asset list) -> clean fallback, NOT invalid.
        val noManifestListed = mapOf("qnn" to listOf("voxcpm2.locdit.b1.ctx.onnx"))
        val legacyPlan = resolveAccelContentStampAndDigests(noManifestListed, { goodManifest }, fallback)
        assertFalse("manifestless legacy backend must not be flagged invalid", legacyPlan.hasInvalidManifest)
        assertEquals(BackendManifestStatus.LEGACY_NO_MANIFEST, legacyPlan.backendStatuses["qnn"])
        assertEquals(fallback, legacyPlan.stamp)

        // B. Present-but-invalid manifests MUST be marked INVALID_MANIFEST (never silently downgraded to fallback!).
        fun assertInvalidManifest(
            desc: String,
            backendAssets: Map<String, List<String>>,
            reader: (String) -> ByteArray?,
            expectedInvalidBackend: String = "qnn",
        ) {
            val plan = resolveAccelContentStampAndDigests(backendAssets, reader, fallback)
            assertTrue("$desc: must set hasInvalidManifest", plan.hasInvalidManifest)
            assertTrue("$desc: must flag $expectedInvalidBackend", expectedInvalidBackend in plan.invalidBackends)
            assertEquals(BackendManifestStatus.INVALID_MANIFEST, plan.backendStatuses[expectedInvalidBackend])
            assertNotEquals("$desc: must NOT silently return fallbackStamp", fallback, plan.stamp)
            assertFalse("$desc: must NOT return content stamp", plan.stamp.startsWith("content:"))
        }

        // 1. Missing/unreadable manifest bytes (`null`) when manifest is listed
        assertInvalidManifest("unreadable manifest", assets, { null })

        // 2. Malformed JSON
        assertInvalidManifest("malformed JSON", assets, { "{not json".toByteArray() })

        // 3. Oversized manifest (> 64 KiB)
        val oversized = ByteArray(MAX_BUNDLE_MANIFEST_BYTES + 1) { ' '.code.toByte() }
        assertInvalidManifest("oversized manifest", assets, { oversized })

        // 4. Manifest missing a listed non-manifest asset
        val incomplete = buildValidBundleManifestJson(
            backend = "qnn",
            filesBySubgraph = mapOf("other" to mapOf("other.ctx.onnx" to validSha)),
        )
        assertInvalidManifest("missing asset declaration", assets, { incomplete })

        // 5. Invalid non-64-hex sha256 inside manifest
        val badShaManifest = buildValidBundleManifestJson(
            backend = "qnn",
            filesBySubgraph = mapOf("voxcpm2.locdit.b1" to mapOf("voxcpm2.locdit.b1.ctx.onnx" to "not_a_sha")),
        )
        assertInvalidManifest("invalid hex sha256", assets, { badShaManifest })

        // 6. Mismatched `backend_id` inside manifest
        val wrongBackend = buildValidBundleManifestJson(
            backend = "vulkan",
            filesBySubgraph = mapOf("voxcpm2.locdit.b1" to mapOf("voxcpm2.locdit.b1.ctx.onnx" to validSha)),
        )
        assertInvalidManifest("mismatched backend_id", assets, { wrongBackend })

        // 7. One valid backend + one invalid backend -> fails closed while preserving valid backend status
        val multiInvalidAssets = mapOf(
            "qnn" to listOf("voxcpm2.locdit.b1.ctx.onnx", ACCEL_BUNDLE_MANIFEST_NAME),
            "vulkan" to listOf("shader.bin", ACCEL_BUNDLE_MANIFEST_NAME),
        )
        val multiInvalidPlan = resolveAccelContentStampAndDigests(
            multiInvalidAssets,
            { b -> if (b == "qnn") goodManifest else null },
            fallback,
        )
        assertTrue(multiInvalidPlan.hasInvalidManifest)
        assertEquals(setOf("vulkan"), multiInvalidPlan.invalidBackends)
        assertEquals(BackendManifestStatus.VALID_MANIFEST, multiInvalidPlan.backendStatuses["qnn"])
        assertEquals(BackendManifestStatus.INVALID_MANIFEST, multiInvalidPlan.backendStatuses["vulkan"])
        assertTrue("valid backend digests preserved", multiInvalidPlan.expectedDigestsByBackend.containsKey("qnn"))

        // 8. Exact two-way coverage: manifest declares an EXTRA file missing from backendAssets
        val manifestWithExtra = buildValidBundleManifestJson(
            backend = "qnn",
            filesBySubgraph = mapOf(
                "voxcpm2.locdit.b1" to mapOf(
                    "voxcpm2.locdit.b1.ctx.onnx" to validSha,
                    "voxcpm2.locdit.b1.ctx_qnn.bin" to validSha,
                ),
            ),
        )
        assertInvalidManifest("manifest declaring missing asset", assets, { manifestWithExtra })

        // 9. Exact two-way coverage: backendAssets contains an EXTRA undeclared file
        val assetsWithStray = mapOf(
            "qnn" to listOf("voxcpm2.locdit.b1.ctx.onnx", "undeclared_stray.bin", ACCEL_BUNDLE_MANIFEST_NAME),
        )
        assertInvalidManifest("undeclared extra asset", assetsWithStray, { goodManifest })
    }

    @Test
    fun tamperedBundleWithUndeclaredExtraFileFailsClosedAndMixedLegacyPreservesValidBackendDigests() {
        val cache = newTempDir("bellbird_accel_p1a_")
        try {
            val goodCtx = "GOOD".toByteArray()
            val wrongCtx = "WRNG".toByteArray()
            val extraBytes = "STRAY_EXTRA_FILE".toByteArray()
            val validManifest = buildValidBundleManifestJson(
                backend = "qnn",
                filesBySubgraph = mapOf(
                    "voxcpm2.locdit.b1" to mapOf("voxcpm2.locdit.b1.ctx.onnx" to sha256(goodCtx)),
                ),
            )

            // Seed a prior valid generation so we also prove `.accel_staged_manifest` gets revoked on failure.
            val cleanAssets = mapOf("qnn" to listOf("voxcpm2.locdit.b1.ctx.onnx", ACCEL_BUNDLE_MANIFEST_NAME))
            val cleanPayloads = mapOf(
                ("qnn" to "voxcpm2.locdit.b1.ctx.onnx") to goodCtx,
                ("qnn" to ACCEL_BUNDLE_MANIFEST_NAME) to validManifest,
            )
            val cleanPlan = resolveAccelContentStampAndDigests(cleanAssets, { validManifest }, fallbackStamp = "1:100")
            assertFalse(cleanPlan.hasInvalidManifest)
            assertTrue(
                syncAccelAssets(
                    cacheDir = cache,
                    currentStamp = cleanPlan.stamp,
                    backendAssets = cleanAssets,
                    expectedLength = { b, n -> cleanPayloads.getValue(b to n).size.toLong() },
                    copyAsset = { b, n, tmp -> tmp.writeBytes(cleanPayloads.getValue(b to n)) },
                    expectedDigests = cleanPlan.expectedDigestsByBackend,
                    invalidManifestBackends = cleanPlan.invalidBackends,
                ),
            )
            assertTrue(File(cache, ".accel_staged_manifest").isFile)

            // 1. Exact Astra reproducer: manifest declares SHA(GOOD), supplied bytes are WRNG, AND
            //    an undeclared `extra.bin` is added. MUST fail closed (sync=false), revoke top-level
            //    manifest, publish NO generation, and route to clean `cpu_fallback`!
            val tamperedAssets = mapOf(
                "qnn" to listOf("voxcpm2.locdit.b1.ctx.onnx", "extra.bin", ACCEL_BUNDLE_MANIFEST_NAME),
            )
            val tamperedPayloads = mapOf(
                ("qnn" to "voxcpm2.locdit.b1.ctx.onnx") to wrongCtx,
                ("qnn" to "extra.bin") to extraBytes,
                ("qnn" to ACCEL_BUNDLE_MANIFEST_NAME) to validManifest,
            )
            val tamperedPlan = resolveAccelContentStampAndDigests(tamperedAssets, { validManifest }, fallbackStamp = "2:200")
            assertTrue("tampered bundle with extra.bin must flag invalid manifest", tamperedPlan.hasInvalidManifest)
            val tamperedSync = syncAccelAssets(
                cacheDir = cache,
                currentStamp = tamperedPlan.stamp,
                backendAssets = tamperedAssets,
                expectedLength = { b, n -> tamperedPayloads.getValue(b to n).size.toLong() },
                copyAsset = { _, _, _ -> throw AssertionError("invalid manifest must fail closed before copying") },
                expectedDigests = tamperedPlan.expectedDigestsByBackend,
                invalidManifestBackends = tamperedPlan.invalidBackends,
            )
            assertFalse("tampered bundle MUST fail closed (sync=false)", tamperedSync)
            assertFalse("top-level .accel_staged_manifest MUST NOT exist", File(cache, ".accel_staged_manifest").exists())
            val fbDir = resolveEffectiveCacheDir(cache, tamperedSync)
            assertEquals("cpu_fallback", fbDir.name)
            assertFalse(File(fbDir, ".accel_staged_manifest").exists())

            // 2. Mixed backends: `qnn` has a VALID manifest while `vulkan` is LEGACY_NO_MANIFEST.
            //    Overall stamp falls back to install stamp, AND `qnn`'s SHA-256 verification MUST stay active!
            val mixedAssets = mapOf(
                "qnn" to listOf("voxcpm2.locdit.b1.ctx.onnx", ACCEL_BUNDLE_MANIFEST_NAME),
                "vulkan" to listOf("shader.bin"),
            )
            val mixedPlan = resolveAccelContentStampAndDigests(
                mixedAssets,
                { b -> if (b == "qnn") validManifest else null },
                fallbackStamp = "3:300",
            )
            assertFalse(mixedPlan.hasInvalidManifest)
            assertEquals("3:300", mixedPlan.stamp)
            assertEquals(BackendManifestStatus.VALID_MANIFEST, mixedPlan.backendStatuses["qnn"])
            assertEquals(BackendManifestStatus.LEGACY_NO_MANIFEST, mixedPlan.backendStatuses["vulkan"])
            assertTrue("qnn digests must NOT be discarded by legacy vulkan backend", mixedPlan.expectedDigestsByBackend.containsKey("qnn"))

            // Tampered `qnn` bytes under mixed plan MUST STILL fail closed!
            val mixedTamperedPayloads = mapOf(
                ("qnn" to "voxcpm2.locdit.b1.ctx.onnx") to wrongCtx,
                ("qnn" to ACCEL_BUNDLE_MANIFEST_NAME) to validManifest,
                ("vulkan" to "shader.bin") to "SPV_OK".toByteArray(),
            )
            val mixedTamperedOk = syncAccelAssets(
                cacheDir = cache,
                currentStamp = mixedPlan.stamp,
                backendAssets = mixedAssets,
                expectedLength = { b, n -> mixedTamperedPayloads.getValue(b to n).size.toLong() },
                copyAsset = { b, n, tmp -> tmp.writeBytes(mixedTamperedPayloads.getValue(b to n)) },
                expectedDigests = mixedPlan.expectedDigestsByBackend,
                invalidManifestBackends = mixedPlan.invalidBackends,
            )
            assertFalse("valid backend SHA-256 check must still catch tampered bytes in mixed mode", mixedTamperedOk)
            assertFalse(File(cache, ".accel_staged_manifest").exists())

            // Valid `qnn` bytes + legacy `vulkan` succeeds cleanly!
            val mixedGoodPayloads = mixedTamperedPayloads + mapOf(("qnn" to "voxcpm2.locdit.b1.ctx.onnx") to goodCtx)
            val mixedGoodOk = syncAccelAssets(
                cacheDir = cache,
                currentStamp = mixedPlan.stamp,
                backendAssets = mixedAssets,
                expectedLength = { b, n -> mixedGoodPayloads.getValue(b to n).size.toLong() },
                copyAsset = { b, n, tmp -> tmp.writeBytes(mixedGoodPayloads.getValue(b to n)) },
                expectedDigests = mixedPlan.expectedDigestsByBackend,
                invalidManifestBackends = mixedPlan.invalidBackends,
            )
            assertTrue("valid qnn + legacy vulkan must succeed", mixedGoodOk)
            assertTrue(File(cache, ".accel_staged_manifest").isFile)
        } finally {
            cache.deleteRecursively()
        }
    }

    @Test
    fun sameLengthMutationRejectedBeforePublishAndCorruptCacheSelfHealsOnValidPack() {
        val cache = newTempDir("bellbird_accel_sha_verify_")
        try {
            val goodCtx = "GOOD_LOCDIT_V79_DATA_1234".toByteArray()
            val badCtxSameLen = "EVIL_LOCDIT_V79_DATA_1234".toByteArray()
            assertEquals(goodCtx.size, badCtxSameLen.size)

            val manifest = buildValidBundleManifestJson(
                backend = "qnn",
                filesBySubgraph = mapOf(
                    "voxcpm2.locdit.b1" to mapOf(
                        "voxcpm2.locdit.b1.ctx.onnx" to sha256(goodCtx),
                    ),
                ),
            )
            val assets = mapOf("qnn" to listOf("voxcpm2.locdit.b1.ctx.onnx", ACCEL_BUNDLE_MANIFEST_NAME))
            val plan = resolveAccelContentStampAndDigests(assets, { manifest }, fallbackStamp = "10:1000")
            assertTrue(plan.stamp.startsWith("content:"))

            // 1. Same-length mutated bytes with unchanged manifest MUST fail closed BEFORE atomic publish!
            val badPayloads = mapOf(
                ("qnn" to "voxcpm2.locdit.b1.ctx.onnx") to badCtxSameLen,
                ("qnn" to ACCEL_BUNDLE_MANIFEST_NAME) to manifest,
            )
            val badOk = syncAccelAssets(
                cacheDir = cache,
                currentStamp = plan.stamp,
                backendAssets = assets,
                expectedLength = { b, n -> badPayloads.getValue(b to n).size.toLong() },
                copyAsset = { b, n, tmp -> tmp.writeBytes(badPayloads.getValue(b to n)) },
                expectedDigests = plan.expectedDigestsByBackend,
            )
            assertFalse("same-length mutated bytes must fail closed before publish", badOk)
            assertFalse(File(cache, ".accel_staged_manifest").exists())
            val gen = generationDirName(plan.stamp)
            assertFalse("broken generation must not be published", File(cache, "accel/qnn/$gen/voxcpm2.locdit.b1.ctx.onnx").exists())

            // 2. Simulate a pre-existing broken cache on disk whose `.accel_backend_manifest` AND
            //    on-disk file BOTH record the bad same-length digest under the same content stamp.
            //    When a valid pack arrives, cache-hit MUST reject the mismatched digest and self-heal!
            val qnnDir = File(cache, "accel/qnn").apply { mkdirs() }
            val genDir = File(qnnDir, gen).apply { mkdirs() }
            File(genDir, "voxcpm2.locdit.b1.ctx.onnx").writeBytes(badCtxSameLen)
            File(genDir, ACCEL_BUNDLE_MANIFEST_NAME).writeBytes(manifest)
            File(qnnDir, ".accel_owned_gens").writeText("$gen\t${plan.stamp}\n")
            File(qnnDir, ".accel_backend_manifest").writeText(
                buildString {
                    appendLine(plan.stamp)
                    appendLine("gen=$gen")
                    appendLine("$ACCEL_BUNDLE_MANIFEST_NAME\t${manifest.size}\t${sha256(manifest)}")
                    appendLine("voxcpm2.locdit.b1.ctx.onnx\t${badCtxSameLen.size}\t${sha256(badCtxSameLen)}")
                },
            )
            File(cache, ".accel_staged_manifest").writeText("${plan.stamp}\nqnn\n")

            val goodPayloads = mapOf(
                ("qnn" to "voxcpm2.locdit.b1.ctx.onnx") to goodCtx,
                ("qnn" to ACCEL_BUNDLE_MANIFEST_NAME) to manifest,
            )
            var healCopies = 0
            val healedOk = syncAccelAssets(
                cacheDir = cache,
                currentStamp = plan.stamp,
                backendAssets = assets,
                expectedLength = { b, n -> goodPayloads.getValue(b to n).size.toLong() },
                copyAsset = { b, n, tmp ->
                    healCopies += 1
                    tmp.writeBytes(goodPayloads.getValue(b to n))
                },
                expectedDigests = plan.expectedDigestsByBackend,
            )
            assertTrue("corrupted cached generation must self-heal when corrected pack arrives", healedOk)
            assertEquals("must re-stage both files to heal", 2, healCopies)
            assertEquals("GOOD_LOCDIT_V79_DATA_1234", File(genDir, "voxcpm2.locdit.b1.ctx.onnx").readText())

            // 3. Subsequent upgrade with different versionCode:lastUpdateTime hits repaired cache (0 copies)!
            val planNextVersion = resolveAccelContentStampAndDigests(assets, { manifest }, fallbackStamp = "11:2000")
            assertEquals(plan.stamp, planNextVersion.stamp)
            val hitOk = syncAccelAssets(
                cacheDir = cache,
                currentStamp = planNextVersion.stamp,
                backendAssets = assets,
                expectedLength = { b, n -> goodPayloads.getValue(b to n).size.toLong() },
                copyAsset = { _, _, _ -> throw AssertionError("repaired cache should hit with 0 copies") },
                expectedDigests = planNextVersion.expectedDigestsByBackend,
            )
            assertTrue(hitOk)
        } finally {
            cache.deleteRecursively()
        }
    }

    @Test
    fun duplicateJsonKeysAndLeadingZeroOrStringSchemaVersionFailClosedAndRevokeActiveGeneration() {
        val cache = newTempDir("bellbird_accel_strict_json_")
        try {
            val goodBytes = "GOOD".toByteArray()
            val wrongBytes = "WRNG".toByteArray()
            val goodSha = sha256(goodBytes)
            val wrongSha = sha256(wrongBytes)
            val assets = mapOf("qnn" to listOf("g.onnx", ACCEL_BUNDLE_MANIFEST_NAME))

            fun seedValidActiveGeneration() {
                val validManifest = buildValidBundleManifestJson(
                    backend = "qnn",
                    filesBySubgraph = mapOf("sg" to mapOf("g.onnx" to goodSha)),
                )
                val payloads = mapOf(
                    ("qnn" to "g.onnx") to goodBytes,
                    ("qnn" to ACCEL_BUNDLE_MANIFEST_NAME) to validManifest,
                )
                val plan = resolveAccelContentStampAndDigests(assets, { validManifest }, fallbackStamp = "1:100")
                assertFalse(plan.hasInvalidManifest)
                assertTrue(
                    syncAccelAssets(
                        cacheDir = cache,
                        currentStamp = plan.stamp,
                        backendAssets = assets,
                        expectedLength = { b, n -> payloads.getValue(b to n).size.toLong() },
                        copyAsset = { b, n, tmp -> tmp.writeBytes(payloads.getValue(b to n)) },
                        expectedDigests = plan.expectedDigestsByBackend,
                        invalidManifestBackends = plan.invalidBackends,
                    ),
                )
                assertTrue("valid generation must publish top-level manifest", File(cache, ".accel_staged_manifest").isFile)
            }

            // 1. Duplicate key inside `files` (`"g.onnx": SHA(GOOD), "g.onnx": SHA(WRNG)` with WRNG bytes)
            //    MUST fail closed, revoke `.accel_staged_manifest`, and route to `cpu_fallback`!
            seedValidActiveGeneration()
            val dupFilesManifest = (
                "{\"schema_version\":1,\"backend_id\":\"qnn\"," +
                    "\"files\":{\"g.onnx\":\"$goodSha\",\"g.onnx\":\"$wrongSha\"}}"
                ).toByteArray(Charsets.UTF_8)
            val dupPlan = resolveAccelContentStampAndDigests(assets, { dupFilesManifest }, fallbackStamp = "2:200")
            assertTrue("duplicate key in files must be rejected", dupPlan.hasInvalidManifest)
            val dupSync = syncAccelAssets(
                cacheDir = cache,
                currentStamp = dupPlan.stamp,
                backendAssets = assets,
                expectedLength = { _, n -> if (n == "g.onnx") wrongBytes.size.toLong() else dupFilesManifest.size.toLong() },
                copyAsset = { _, _, _ -> throw AssertionError("duplicate-key manifest must fail closed before copying") },
                expectedDigests = dupPlan.expectedDigestsByBackend,
                invalidManifestBackends = dupPlan.invalidBackends,
            )
            assertFalse("duplicate files key MUST fail closed (sync=false)", dupSync)
            assertFalse("top-level .accel_staged_manifest MUST be revoked", File(cache, ".accel_staged_manifest").exists())
            val dupFb = resolveEffectiveCacheDir(cache, dupSync)
            assertEquals("cpu_fallback", dupFb.name)
            assertFalse(File(dupFb, ".accel_staged_manifest").exists())

            // 2. Leading-zero JSON number (`"schema_version": 01`) with GOOD bytes
            //    MUST fail closed, revoke `.accel_staged_manifest`, and route to `cpu_fallback`!
            seedValidActiveGeneration()
            val leadingZeroManifest = (
                "{\"schema_version\":01,\"backend_id\":\"qnn\",\"files\":{\"g.onnx\":\"$goodSha\"}}"
                ).toByteArray(Charsets.UTF_8)
            val lzPlan = resolveAccelContentStampAndDigests(assets, { leadingZeroManifest }, fallbackStamp = "3:300")
            assertTrue("leading-zero schema_version 01 must be rejected", lzPlan.hasInvalidManifest)
            val lzSync = syncAccelAssets(
                cacheDir = cache,
                currentStamp = lzPlan.stamp,
                backendAssets = assets,
                expectedLength = { _, n -> if (n == "g.onnx") goodBytes.size.toLong() else leadingZeroManifest.size.toLong() },
                copyAsset = { _, _, _ -> throw AssertionError("leading-zero manifest must fail closed before copying") },
                expectedDigests = lzPlan.expectedDigestsByBackend,
                invalidManifestBackends = lzPlan.invalidBackends,
            )
            assertFalse("schema_version: 01 MUST fail closed (sync=false)", lzSync)
            assertFalse("top-level .accel_staged_manifest MUST be revoked", File(cache, ".accel_staged_manifest").exists())
            val lzFb = resolveEffectiveCacheDir(cache, lzSync)
            assertEquals("cpu_fallback", lzFb.name)
            assertFalse(File(lzFb, ".accel_staged_manifest").exists())

            // 3. String `"schema_version": "1"` and duplicate root/subgraph keys MUST also be rejected.
            val strVerManifest = (
                "{\"schema_version\":\"1\",\"backend_id\":\"qnn\",\"files\":{\"g.onnx\":\"$goodSha\"}}"
                ).toByteArray(Charsets.UTF_8)
            assertTrue(
                "string schema_version \"1\" must be rejected",
                resolveAccelContentStampAndDigests(assets, { strVerManifest }, fallbackStamp = "4:400").hasInvalidManifest,
            )
            val dupRootManifest = (
                "{\"schema_version\":1,\"schema_version\":1,\"backend_id\":\"qnn\",\"files\":{\"g.onnx\":\"$goodSha\"}}"
                ).toByteArray(Charsets.UTF_8)
            assertTrue(
                "duplicate root key must be rejected",
                resolveAccelContentStampAndDigests(assets, { dupRootManifest }, fallbackStamp = "5:500").hasInvalidManifest,
            )
            val dupSubgraphManifest = (
                "{\"schema_version\":1,\"backend_id\":\"qnn\",\"subgraphs\":{" +
                    "\"sg\":{\"files\":{\"g.onnx\":\"$goodSha\"}}," +
                    "\"sg\":{\"files\":{\"g.onnx\":\"$goodSha\"}}}}"
                ).toByteArray(Charsets.UTF_8)
            assertTrue(
                "duplicate subgraph key must be rejected",
                resolveAccelContentStampAndDigests(assets, { dupSubgraphManifest }, fallbackStamp = "6:600").hasInvalidManifest,
            )
            val overflowIntManifest = (
                "{\"schema_version\":1,\"runtime_abi\":99999999999999999999999999999," +
                    "\"backend_id\":\"qnn\",\"files\":{\"g.onnx\":\"$goodSha\"}}"
                ).toByteArray(Charsets.UTF_8)
            assertTrue(
                "oversized integer in manifest must be rejected",
                resolveAccelContentStampAndDigests(assets, { overflowIntManifest }, fallbackStamp = "7:700").hasInvalidManifest,
            )
            val deepNested = "{\"x\":".repeat(20) + "1" + "}".repeat(20)
            val deepManifest = (
                "{\"schema_version\":1,\"backend_id\":\"qnn\",\"meta\":$deepNested," +
                    "\"files\":{\"g.onnx\":\"$goodSha\"}}"
                ).toByteArray(Charsets.UTF_8)
            assertTrue(
                "nesting deeper than 16 in manifest must be rejected",
                resolveAccelContentStampAndDigests(assets, { deepManifest }, fallbackStamp = "8:800").hasInvalidManifest,
            )
        } finally {
            cache.deleteRecursively()
        }
    }

    @Test
    fun bundleManifest64KiBBoundaryAndCapabilityContractParity() {
        assertEquals(65536, MAX_BUNDLE_MANIFEST_BYTES)
        val gSha = sha256("PAYLOAD".toByteArray())
        val qnnAssets = mapOf("qnn" to listOf("g.onnx", ACCEL_BUNDLE_MANIFEST_NAME))
        val ltAssets = mapOf("litert" to listOf("m.tflite", ACCEL_BUNDLE_MANIFEST_NAME))

        // 1. Exact 65536 bytes accepted, 65537 rejected.
        val base = "{\"schema_version\":1,\"backend_id\":\"qnn\",\"files\":{\"g.onnx\":\"$gSha\"}}"
        val exact = base.toByteArray(Charsets.UTF_8) + ByteArray(65536 - base.length) { ' '.code.toByte() }
        assertEquals(65536, exact.size)
        assertFalse(resolveAccelContentStampAndDigests(qnnAssets, { exact }, "1:1").hasInvalidManifest)
        val over = exact + ByteArray(1) { ' '.code.toByte() }
        assertEquals(65537, over.size)
        assertTrue(resolveAccelContentStampAndDigests(qnnAssets, { over }, "1:1").hasInvalidManifest)

        // 2. Valid legacy & explicit capability contracts.
        val validCases = listOf(
            qnnAssets to "{\"schema_version\":1,\"backend_id\":\"qnn\",\"target_tag\":\"qnn:v73\",\"compile_options\":{\"htp_arch\":\"v73\",\"fp16_precision\":true},\"files\":{\"g.onnx\":\"$gSha\"}}",
            ltAssets to "{\"schema_version\":1,\"backend_id\":\"litert\",\"target_tag\":\"litert:npu\",\"files\":{\"m.tflite\":\"$gSha\"}}",
            qnnAssets to "{\"schema_version\":1,\"backend_id\":\"qnn\",\"graph_variant\":\"int_only\",\"requires\":{\"fp16\":false,\"min_vtcm_mb\":4},\"compile_options\":{\"htp_arch\":\"v73\",\"fp16_precision\":false},\"files\":{\"g.onnx\":\"$gSha\"}}",
            qnnAssets to "{\"schema_version\":1,\"backend_id\":\"qnn\",\"requires\":{\"fp16\":false},\"compile_options\":{\"htp_arch\":\"v73\",\"fp16_precision\":false},\"files\":{\"g.onnx\":\"$gSha\"}}",
            qnnAssets to "{\"schema_version\":1,\"backend_id\":\"qnn\",\"graph_variant\":\"fp16_mixed\",\"requires\":{\"fp16\":true,\"min_vtcm_mb\":12},\"files\":{\"g.onnx\":\"$gSha\"}}",
        )
        for ((assets, json) in validCases) {
            val plan = resolveAccelContentStampAndDigests(assets, { json.toByteArray(Charsets.UTF_8) }, "1:1")
            assertFalse("expected valid for $json", plan.hasInvalidManifest)
        }

        // 3. Invalid types, unknown keys, out-of-range VTCM, nulls, and contradictions rejected.
        val invalidCases = listOf(
            qnnAssets to "\"graph_variant\":\"bf16\"",
            qnnAssets to "\"graph_variant\":null",
            qnnAssets to "\"requires\":null",
            qnnAssets to "\"requires\":[]",
            qnnAssets to "\"requires\":{\"unknown\":true}",
            qnnAssets to "\"requires\":{\"fp16\":1}",
            qnnAssets to "\"requires\":{\"fp16\":null}",
            qnnAssets to "\"requires\":{\"min_vtcm_mb\":true}",
            qnnAssets to "\"requires\":{\"min_vtcm_mb\":-1}",
            qnnAssets to "\"requires\":{\"min_vtcm_mb\":-0}",
            qnnAssets to "\"requires\":{\"min_vtcm_mb\":65}",
            qnnAssets to "\"requires\":{\"min_vtcm_mb\":4.0}",
            qnnAssets to "\"compile_options\":{\"fp16_precision\":\"true\"}",
            qnnAssets to "\"graph_variant\":\"int_only\",\"requires\":{\"fp16\":true}",
            qnnAssets to "\"graph_variant\":\"fp16_mixed\",\"requires\":{\"fp16\":false}",
            qnnAssets to "\"compile_options\":{\"fp16_precision\":false},\"requires\":{\"fp16\":true}",
            qnnAssets to "\"compile_options\":{\"fp16_precision\":false},\"graph_variant\":\"fp16_mixed\"",
            qnnAssets to "\"compile_options\":{\"htp_arch\":\"v73\",\"fp16_precision\":false}",
            qnnAssets to "\"compile_options\":{\"fp16_precision\":true},\"requires\":{\"fp16\":false}",
            qnnAssets to "\"compile_options\":{\"fp16_precision\":true},\"graph_variant\":\"int_only\"",
            ltAssets to "\"requires\":{\"min_vtcm_mb\":4}",
            ltAssets to "\"compile_options\":{\"htp_arch\":\"v73\"}",
            ltAssets to "\"graph_variant\":\"int_only\"",
            ltAssets to "\"target_tag\":\"qnn:v73\"",
        )
        for ((assets, extra) in invalidCases) {
            val isQnn = assets.containsKey("qnn")
            val backend = if (isQnn) "qnn" else "litert"
            val fname = if (isQnn) "g.onnx" else "m.tflite"
            val raw = "{\"schema_version\":1,\"backend_id\":\"$backend\",$extra,\"files\":{\"$fname\":\"$gSha\"}}".toByteArray(Charsets.UTF_8)
            val plan = resolveAccelContentStampAndDigests(assets, { raw }, "1:1")
            assertTrue("expected invalid for $backend {$extra}", plan.hasInvalidManifest)
        }
        // P2-3: explicit backend_id: null rejected.
        val nullBackend = "{\"schema_version\":1,\"backend_id\":null,\"files\":{\"g.onnx\":\"$gSha\"}}".toByteArray(Charsets.UTF_8)
        assertTrue(resolveAccelContentStampAndDigests(qnnAssets, { nullBackend }, "1:1").hasInvalidManifest)

        // 4. Returned BundleCapabilityRequirements & checkDeviceCapabilityForBundle matrix.
        val fp16ReqJson = "{\"schema_version\":1,\"backend_id\":\"qnn\",\"files\":{\"g.onnx\":\"$gSha\"}}".toByteArray(Charsets.UTF_8)
        val fp16Plan = resolveAccelContentStampAndDigests(qnnAssets, { fp16ReqJson }, "1:1")
        val fp16Req = fp16Plan.requirementsByBackend.getValue("qnn")
        assertTrue(fp16Req.requiresFp16)
        assertEquals(0, fp16Req.minVtcmMb)
        assertEquals(null, io.bellbird.tts.packaging.checkDeviceCapabilityForBundle("supported", 0, fp16Req))
        assertEquals("FP16_UNSUPPORTED", io.bellbird.tts.packaging.checkDeviceCapabilityForBundle("unsupported", 4, fp16Req))
        assertEquals("FP16_UNKNOWN", io.bellbird.tts.packaging.checkDeviceCapabilityForBundle("unknown", 0, fp16Req))
        assertEquals("FP16_UNKNOWN", io.bellbird.tts.packaging.checkDeviceCapabilityForBundle("", 0, fp16Req))
        assertEquals("FP16_UNKNOWN", io.bellbird.tts.packaging.checkDeviceCapabilityForBundle("bogus", 0, fp16Req))

        val vtcm12Json = "{\"schema_version\":1,\"backend_id\":\"qnn\",\"requires\":{\"fp16\":true,\"min_vtcm_mb\":12},\"files\":{\"g.onnx\":\"$gSha\"}}".toByteArray(Charsets.UTF_8)
        val vtcm12Req = resolveAccelContentStampAndDigests(qnnAssets, { vtcm12Json }, "1:1")
            .requirementsByBackend.getValue("qnn")
        assertEquals(12, vtcm12Req.minVtcmMb)
        assertEquals("VTCM_UNKNOWN", io.bellbird.tts.packaging.checkDeviceCapabilityForBundle("supported", 0, vtcm12Req))
        assertEquals("VTCM_INSUFFICIENT", io.bellbird.tts.packaging.checkDeviceCapabilityForBundle("supported", 8, vtcm12Req))
        assertEquals(null, io.bellbird.tts.packaging.checkDeviceCapabilityForBundle("supported", 12, vtcm12Req))
    }
}
