package io.bellbird.tts

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.file.Files
import java.security.MessageDigest
import java.util.zip.CRC32

class CompanionPackDiscoveryTest {

    private val hostCert = "a".repeat(64)
    private val otherCert = "b".repeat(64)
    private val hostSingle = SignatureDigestSet(setOf(hostCert), hasMultipleSigners = false)

    private fun sha256(bytes: ByteArray): String =
        MessageDigest.getInstance("SHA-256").digest(bytes).joinToString("") { "%02x".format(it) }

    private fun buildManifest(backend: String, files: Map<String, ByteArray>): ByteArray {
        val entriesJson = files.entries.joinToString(",") { (name, bytes) ->
            "\"$name\":\"${sha256(bytes)}\""
        }
        return (
            "{\"schema_version\":1,\"runtime_abi\":3,\"backend_id\":\"$backend\"," +
                "\"target_tag\":\"$backend:v79\",\"model_fp\":\"${"c".repeat(32)}\"," +
                "\"subgraphs\":{\"sg\":{\"onnx_ir_version\":10,\"qnn_sdk_version\":\"2.48.0\"," +
                "\"files\":{$entriesJson}}}}"
            ).toByteArray(Charsets.UTF_8)
    }

    private data class FakeSourceAssets(
        val accelFiles: Map<String, Map<String, ByteArray>>,
    )

    private fun stageSourceIntoCache(
        cacheDir: File,
        source: ModelSourceBundle<FakeSourceAssets>,
        fallbackStamp: String,
    ): File {
        val backendAssets: Map<String, List<String>> = if (!source.allowsSourceAccel) {
            emptyMap()
        } else {
            source.payload.accelFiles.mapValues { (_, files) -> files.keys.sorted() }
        }
        val stampPlan = if (source.allowsSourceAccel && backendAssets.isNotEmpty()) {
            resolveAccelContentStampAndDigests(
                backendAssets = backendAssets,
                readManifestBytes = { b -> source.payload.accelFiles[b]?.get(ACCEL_BUNDLE_MANIFEST_NAME) },
                fallbackStamp = fallbackStamp,
            )
        } else {
            AccelStampPlan(fallbackStamp, emptyMap())
        }
        val ok = syncAccelAssets(
            cacheDir = cacheDir,
            currentStamp = stampPlan.stamp,
            backendAssets = backendAssets,
            expectedLength = { b, n -> source.payload.accelFiles[b]?.get(n)?.size?.toLong() ?: -1L },
            copyAsset = { b, n, tmp -> tmp.writeBytes(source.payload.accelFiles.getValue(b).getValue(n)) },
            expectedDigests = stampPlan.expectedDigestsByBackend,
            invalidManifestBackends = stampPlan.invalidBackends,
        )
        return resolveEffectiveCacheDir(cacheDir, ok)
    }

    @Test
    fun signatureVerificationAcceptsExactSingleSignerMatchAndRejectsMismatchEmptyOrMultiSigner() {
        val sameSingle = SignatureDigestSet(setOf(hostCert), hasMultipleSigners = false)
        assertTrue(isTrustedSameSignature(hostSingle, sameSingle))

        val diffSingle = SignatureDigestSet(setOf(otherCert), hasMultipleSigners = false)
        assertFalse(isTrustedSameSignature(hostSingle, diffSingle))

        val emptySet = SignatureDigestSet(emptySet(), hasMultipleSigners = false)
        assertFalse(isTrustedSameSignature(hostSingle, emptySet))
        assertFalse(isTrustedSameSignature(emptySet, sameSingle))
        assertFalse(isTrustedSameSignature(emptySet, emptySet))

        val multiHost = SignatureDigestSet(setOf(hostCert, otherCert), hasMultipleSigners = true)
        val multiCand = SignatureDigestSet(setOf(hostCert, otherCert), hasMultipleSigners = true)
        assertFalse(isTrustedSameSignature(multiHost, multiCand))
        assertFalse(isTrustedSameSignature(hostSingle, multiCand))

        val flaggedMulti = SignatureDigestSet(setOf(hostCert), hasMultipleSigners = true)
        assertFalse(isTrustedSameSignature(hostSingle, flaggedMulti))
        assertFalse(isTrustedSameSignature(flaggedMulti, sameSingle))

        val twoDigests = SignatureDigestSet(setOf(hostCert, otherCert), hasMultipleSigners = false)
        assertFalse(isTrustedSameSignature(hostSingle, twoDigests))

        val malformed = SignatureDigestSet(setOf("not_a_sha256"), hasMultipleSigners = false)
        assertFalse(isTrustedSameSignature(malformed, malformed))
    }

    @Test
    fun postOpenPackageIdentityReVerificationRejectsAnyMutation() {
        val base = PackageIdentitySnapshot(
            packageName = "io.bellbird.pack.voxcpm2_npu_v79",
            versionCode = 10L,
            lastUpdateTime = 1700000100L,
            uid = 10234,
            sourceDir = "/data/app/~~abc/io.bellbird.pack.voxcpm2_npu_v79-xyz/base.apk",
            signatures = SignatureDigestSet(setOf(hostCert), hasMultipleSigners = false),
        )
        assertTrue(matchesVerifiedPackageIdentity(hostSingle, base, base))
        assertFalse(matchesVerifiedPackageIdentity(hostSingle, base, base.copy(versionCode = 11L)))
        assertFalse(matchesVerifiedPackageIdentity(hostSingle, base, base.copy(lastUpdateTime = 1700000200L)))
        assertFalse(matchesVerifiedPackageIdentity(hostSingle, base, base.copy(uid = 10999)))
        assertFalse(matchesVerifiedPackageIdentity(hostSingle, base, base.copy(sourceDir = "/data/app/other/base.apk")))
        assertFalse(matchesVerifiedPackageIdentity(hostSingle, base, base.copy(sourceDir = "")))
        assertFalse(
            matchesVerifiedPackageIdentity(
                hostSingle,
                base,
                base.copy(signatures = SignatureDigestSet(setOf(otherCert), hasMultipleSigners = false)),
            ),
        )
        assertFalse(
            matchesVerifiedPackageIdentity(
                hostSingle,
                base,
                base,
                openedSourceDir = "/data/app/stale/base.apk",
            ),
        )
        assertFalse(
            matchesVerifiedPackageIdentity(
                hostSingle,
                base,
                base,
                openedUid = 10555,
            ),
        )
    }

    @Test
    fun packageNameValidationEnforcesStrictPrefixAndSafeAsciiSegments() {
        assertTrue(isValidModelPackPackageName("io.bellbird.pack.voxcpm2_npu_v79"))
        assertTrue(isValidModelPackPackageName("io.bellbird.pack.v79"))
        assertTrue(isValidModelPackPackageName("io.bellbird.pack.voxcpm2.v79_full"))

        assertFalse(isValidModelPackPackageName(""))
        assertFalse(isValidModelPackPackageName("io.bellbird.tts"))
        assertFalse(isValidModelPackPackageName("io.bellbird.pack."))
        assertFalse(isValidModelPackPackageName("com.evil.pack.voxcpm2"))

        assertFalse(isValidModelPackPackageName("io.bellbird.pack..evil"))
        assertFalse(isValidModelPackPackageName("io.bellbird.pack.a..b"))
        assertFalse(isValidModelPackPackageName("io.bellbird.pack.a."))
        assertFalse(isValidModelPackPackageName("io.bellbird.pack.VoxCPM2"))
        assertFalse(isValidModelPackPackageName("io.bellbird.pack.voxcpm2-v79"))
        assertFalse(isValidModelPackPackageName("io.bellbird.pack.vox/evil"))
        assertFalse(isValidModelPackPackageName("io.bellbird.pack.vox evil"))

        val maxOk = MODEL_PACK_PACKAGE_PREFIX + "a".repeat(128 - MODEL_PACK_PACKAGE_PREFIX.length)
        val tooLong = MODEL_PACK_PACKAGE_PREFIX + "a".repeat(129 - MODEL_PACK_PACKAGE_PREFIX.length)
        assertTrue(isValidModelPackPackageName(maxOk))
        assertFalse(isValidModelPackPackageName(tooLong))
    }

    @Test
    fun selectOrderedTrustedPacksFiltersDeduplicatesAndOrdersDeterministically() {
        val trusted = SignatureDigestSet(setOf(hostCert), hasMultipleSigners = false)
        val untrusted = SignatureDigestSet(setOf(otherCert), hasMultipleSigners = false)

        val candidates = listOf(
            CompanionPackCandidate("io.bellbird.pack.evil_v99", 99L, 9999L, untrusted),
            CompanionPackCandidate("com.other.pack.v99", 99L, 9999L, trusted),
            CompanionPackCandidate("io.bellbird.pack.old_v69", 5L, 5000L, trusted),
            CompanionPackCandidate("io.bellbird.pack.voxcpm2_npu_v79", 7L, 1000L, trusted),
            CompanionPackCandidate("io.bellbird.pack.alpha_v79", 10L, 2000L, trusted),
            CompanionPackCandidate("io.bellbird.pack.beta_v79", 10L, 3000L, trusted),
            CompanionPackCandidate("io.bellbird.pack.aardvark_v79", 10L, 2000L, trusted),
            CompanionPackCandidate("io.bellbird.pack.voxcpm2_npu_v79", 12L, 1500L, trusted),
        )

        val ordered = selectOrderedTrustedPacks(hostSingle, candidates)
        assertEquals(
            listOf(
                "io.bellbird.pack.voxcpm2_npu_v79",
                "io.bellbird.pack.beta_v79",
                "io.bellbird.pack.aardvark_v79",
                "io.bellbird.pack.alpha_v79",
                "io.bellbird.pack.old_v69",
            ),
            ordered.map { it.packageName },
        )
        assertEquals(12L, ordered.first().versionCode)
    }

    @Test
    fun productionResolverCouplesModelAndAccelPerSourceAndFallsBackFromV81ToV79() {
        val cache = Files.createTempDirectory("bellbird_prod_v81_v79_").toFile()
        try {
            val trusted = SignatureDigestSet(setOf(hostCert), hasMultipleSigners = false)
            val orderedPacks = selectOrderedTrustedPacks(
                hostSingle,
                listOf(
                    CompanionPackCandidate("io.bellbird.pack.voxcpm2_npu_v81", 20L, 5000L, trusted),
                    CompanionPackCandidate("io.bellbird.pack.voxcpm2_npu_v79", 10L, 4000L, trusted),
                ),
            )
            assertEquals(
                listOf("io.bellbird.pack.voxcpm2_npu_v81", "io.bellbird.pack.voxcpm2_npu_v79"),
                orderedPacks.map { it.packageName },
            )

            val v81Ctx = "V81_GRAPH_BYTES".toByteArray()
            val v81Assets = FakeSourceAssets(
                mapOf(
                    "qnn" to mapOf(
                        "voxcpm2.locdit.b1.ctx.onnx" to v81Ctx,
                        ACCEL_BUNDLE_MANIFEST_NAME to buildManifest("qnn", mapOf("voxcpm2.locdit.b1.ctx.onnx" to v81Ctx)),
                    ),
                ),
            )
            val v79Ctx = "V79_GRAPH_BYTES".toByteArray()
            val v79Assets = FakeSourceAssets(
                mapOf(
                    "qnn" to mapOf(
                        "voxcpm2.locdit.b1.ctx.onnx" to v79Ctx,
                        ACCEL_BUNDLE_MANIFEST_NAME to buildManifest("qnn", mapOf("voxcpm2.locdit.b1.ctx.onnx" to v79Ctx)),
                    ),
                ),
            )
            val packAssetsMap = mapOf(
                "io.bellbird.pack.voxcpm2_npu_v81" to v81Assets,
                "io.bellbird.pack.voxcpm2_npu_v79" to v79Assets,
            )

            // Core APK has empty local models; trusted companion packs are v81 (higher vc) then v79.
            val sources = buildOrderedModelSources(
                localApk = ModelSourceBundle(ModelSourceTier.LOCAL_APK, "APK asset", emptyList(), true, FakeSourceAssets(emptyMap())),
                trustedPacks = orderedPacks.map { p ->
                    ModelSourceBundle(
                        tier = ModelSourceTier.COMPANION_PACK,
                        sourceLabel = "companion pack ${p.packageName}",
                        modelNames = listOf("voxcpm2.qtts"),
                        allowsSourceAccel = true,
                        payload = packAssetsMap.getValue(p.packageName),
                    )
                },
                privateFilesDir = null,
                externalFilesDir = null,
            )

            val seenGraphPerAttempt = mutableListOf<Pair<String, String>>()
            val outcome = tryInitializeOrderedModelSources(
                sources = sources,
                prepareSource = { src -> stageSourceIntoCache(cache, src, "1:100").absolutePath },
                openModel = { src, _, cacheDir ->
                    val manifestLines = File(cacheDir, "accel/qnn/.accel_backend_manifest").readLines()
                    val gen = manifestLines[1].removePrefix("gen=")
                    val stagedGraph = File(cacheDir, "accel/qnn/$gen/voxcpm2.locdit.b1.ctx.onnx").readText()
                    seenGraphPerAttempt.add(src.sourceLabel to stagedGraph)
                    if (src.sourceLabel.contains("v81")) {
                        "incompatible v81 pack on v79 device"
                    } else {
                        null
                    }
                },
            )

            assertNotNull(outcome)
            assertEquals("companion pack io.bellbird.pack.voxcpm2_npu_v79", outcome!!.source.sourceLabel)
            assertEquals(
                listOf(
                    "companion pack io.bellbird.pack.voxcpm2_npu_v81" to "V81_GRAPH_BYTES",
                    "companion pack io.bellbird.pack.voxcpm2_npu_v79" to "V79_GRAPH_BYTES",
                ),
                seenGraphPerAttempt,
            )
            // After v79 succeeds, ONLY v79's generation directory remains on disk (v81 pruned!).
            val qnnManifest = File(cache, "accel/qnn/.accel_backend_manifest").readLines()
            val activeGen = qnnManifest[1].removePrefix("gen=")
            assertEquals("V79_GRAPH_BYTES", File(cache, "accel/qnn/$activeGen/voxcpm2.locdit.b1.ctx.onnx").readText())
            val genDirs = File(cache, "accel/qnn").listFiles()?.filter { it.isDirectory && it.name.startsWith("gen_") }.orEmpty()
            assertEquals(1, genDirs.size)
        } finally {
            cache.deleteRecursively()
        }
    }

    @Test
    fun productionResolverBrokenPackANeverLeaksGraphsToPackB() {
        val cache = Files.createTempDirectory("bellbird_prod_broken_a_").toFile()
        try {
            // Pack A has tampered same-length graph bytes -> staging fails closed (cpu_fallback),
            // and Pack A's slim model fails to open; Pack B MUST stage and use Pack B's own graphs!
            val packAGood = "PACK_A_EXPECTED".toByteArray()
            val packABad = "PACK_A_CORRUPT!".toByteArray()
            val packA = ModelSourceBundle(
                tier = ModelSourceTier.COMPANION_PACK,
                sourceLabel = "companion pack io.bellbird.pack.broken_a",
                modelNames = listOf("voxcpm2.qtts"),
                allowsSourceAccel = true,
                payload = FakeSourceAssets(
                    mapOf(
                        "qnn" to mapOf(
                            "voxcpm2.locdit.b1.ctx.onnx" to packABad,
                            ACCEL_BUNDLE_MANIFEST_NAME to buildManifest("qnn", mapOf("voxcpm2.locdit.b1.ctx.onnx" to packAGood)),
                        ),
                    ),
                ),
            )
            val packBCtx = "PACK_B_VALID_GRAPH".toByteArray()
            val packB = ModelSourceBundle(
                tier = ModelSourceTier.COMPANION_PACK,
                sourceLabel = "companion pack io.bellbird.pack.valid_b",
                modelNames = listOf("voxcpm2.qtts"),
                allowsSourceAccel = true,
                payload = FakeSourceAssets(
                    mapOf(
                        "qnn" to mapOf(
                            "voxcpm2.locdit.b1.ctx.onnx" to packBCtx,
                            ACCEL_BUNDLE_MANIFEST_NAME to buildManifest("qnn", mapOf("voxcpm2.locdit.b1.ctx.onnx" to packBCtx)),
                        ),
                    ),
                ),
            )

            val sources = buildOrderedModelSources(null, listOf(packA, packB), null, null)
            val observedCacheDirs = mutableListOf<Pair<String, String>>()
            val outcome = tryInitializeOrderedModelSources(
                sources = sources,
                prepareSource = { src -> stageSourceIntoCache(cache, src, "2:200").absolutePath },
                openModel = { src, _, cacheDir ->
                    observedCacheDirs.add(src.sourceLabel to File(cacheDir).name)
                    if (src === packA) {
                        // Pack A failed closed to cpu_fallback; its slim model cannot run without HTP.
                        assertEquals("cpu_fallback", File(cacheDir).name)
                        "pack A slim model requires HTP"
                    } else {
                        assertEquals(cache.name, File(cacheDir).name)
                        val gen = File(cacheDir, "accel/qnn/.accel_backend_manifest").readLines()[1].removePrefix("gen=")
                        assertEquals("PACK_B_VALID_GRAPH", File(cacheDir, "accel/qnn/$gen/voxcpm2.locdit.b1.ctx.onnx").readText())
                        null
                    }
                },
            )

            assertNotNull(outcome)
            assertEquals(packB.sourceLabel, outcome!!.source.sourceLabel)
            assertEquals(2, observedCacheDirs.size)
        } finally {
            cache.deleteRecursively()
        }
    }

    @Test
    fun productionResolverPreventsCompanionGraphLeakageToLocalApkAndFilesystemModels() {
        val cache = Files.createTempDirectory("bellbird_prod_no_leak_").toFile()
        try {
            val compCtx = "COMPANION_QNN_GRAPH".toByteArray()
            val companionPack = ModelSourceBundle(
                tier = ModelSourceTier.COMPANION_PACK,
                sourceLabel = "companion pack io.bellbird.pack.unrelated_v79",
                modelNames = listOf("voxcpm2.qtts"),
                allowsSourceAccel = true,
                payload = FakeSourceAssets(
                    mapOf(
                        "qnn" to mapOf(
                            "voxcpm2.locdit.b1.ctx.onnx" to compCtx,
                            ACCEL_BUNDLE_MANIFEST_NAME to buildManifest("qnn", mapOf("voxcpm2.locdit.b1.ctx.onnx" to compCtx)),
                        ),
                    ),
                ),
            )

            // Pre-populate stale companion accel cache on disk first!
            stageSourceIntoCache(cache, companionPack, "3:300")
            assertTrue(File(cache, ".accel_staged_manifest").isFile)

            // 1. Local CPU-only APK model + unrelated companion pack -> uses ONLY local APK (empty accel)
            //    and prunes stale companion accel cache (0 companion graph leakage!).
            val localCpuApk = ModelSourceBundle(
                tier = ModelSourceTier.LOCAL_APK,
                sourceLabel = "APK asset",
                modelNames = listOf("qwen3_1.7b_customvoice.qtts"),
                allowsSourceAccel = true,
                payload = FakeSourceAssets(emptyMap()),
            )
            val sourcesLocal = buildOrderedModelSources(localCpuApk, listOf(companionPack), null, null)
            val outcomeLocal = tryInitializeOrderedModelSources(
                sources = sourcesLocal,
                prepareSource = { src -> stageSourceIntoCache(cache, src, "4:400").absolutePath },
                openModel = { src, name, cacheDir ->
                    assertEquals(ModelSourceTier.LOCAL_APK, src.tier)
                    assertEquals("qwen3_1.7b_customvoice.qtts", name)
                    assertFalse("local CPU APK must NOT inherit companion accel manifest", File(cacheDir, ".accel_staged_manifest").exists())
                    null
                },
            )
            assertNotNull(outcomeLocal)
            assertEquals(ModelSourceTier.LOCAL_APK, outcomeLocal!!.source.tier)

            // 2. Filesystem `.qtts` + stale accel cache from companion pack -> filesystem source stages
            //    EMPTY accel map (cleans stale accel cache, runs CPU-only with 0 companion graph leakage!).
            stageSourceIntoCache(cache, companionPack, "5:500")
            assertTrue(File(cache, ".accel_staged_manifest").isFile)

            val fsSource = ModelSourceBundle(
                tier = ModelSourceTier.PRIVATE_FILES_DIR,
                sourceLabel = "local file (filesDir/models)",
                modelNames = listOf("user_model.qtts"),
                allowsSourceAccel = false,
                payload = FakeSourceAssets(companionPack.payload.accelFiles), // Even if payload had graphs, allowsSourceAccel=false MUST ignore them!
            )
            val sourcesFs = buildOrderedModelSources(
                localApk = null,
                trustedPacks = listOf(companionPack),
                privateFilesDir = fsSource,
                externalFilesDir = null,
            )
            val outcomeFs = tryInitializeOrderedModelSources(
                sources = sourcesFs,
                prepareSource = { src -> stageSourceIntoCache(cache, src, "6:600").absolutePath },
                openModel = { src, name, cacheDir ->
                    if (src.tier == ModelSourceTier.COMPANION_PACK) {
                        "companion pack rejected"
                    } else {
                        assertEquals(ModelSourceTier.PRIVATE_FILES_DIR, src.tier)
                        assertEquals("user_model.qtts", name)
                        assertFalse(
                            "filesystem model must prune stale accel manifest and run CPU-only",
                            File(cacheDir, ".accel_staged_manifest").exists(),
                        )
                        null
                    }
                },
            )
            assertNotNull(outcomeFs)
            assertEquals(ModelSourceTier.PRIVATE_FILES_DIR, outcomeFs!!.source.tier)
        } finally {
            cache.deleteRecursively()
        }
    }

    private fun buildValidAnchorWav(voiceId: String, fillByte: Byte): ByteArray {
        val metaJson =
            """{"schema_version":1,"origin":"Bundled","voice_id":"$voiceId","display_name":"$voiceId","language_tag":"zh-CN","preview_text":"test","created_at_ms":1700000000000}"""
                .toByteArray(Charsets.UTF_8)
        val pcmBytes = ByteArray(480 * 2) { fillByte }
        val crcPrefix = ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN)
            .putInt(48_000).putInt(pcmBytes.size).array()
        val crc = CRC32().apply {
            update(crcPrefix)
            update(pcmBytes)
            update(metaJson)
        }.value.toInt()
        val bbanLen = 8 + metaJson.size
        val bbanPad = bbanLen and 1
        val riffBodyLen = 4 + 24 + 8 + pcmBytes.size + 8 + bbanLen + bbanPad
        val out = ByteArray(8 + riffBodyLen)
        val le = ByteBuffer.wrap(out).order(ByteOrder.LITTLE_ENDIAN)
        "RIFF".toByteArray(Charsets.US_ASCII).copyInto(out, 0)
        le.putInt(4, riffBodyLen)
        "WAVE".toByteArray(Charsets.US_ASCII).copyInto(out, 8)
        "fmt ".toByteArray(Charsets.US_ASCII).copyInto(out, 12)
        le.putInt(16, 16)
        le.putShort(20, 1)
        le.putShort(22, 1)
        le.putInt(24, 48_000)
        le.putInt(28, 96_000)
        le.putShort(32, 2)
        le.putShort(34, 16)
        "data".toByteArray(Charsets.US_ASCII).copyInto(out, 36)
        le.putInt(40, pcmBytes.size)
        pcmBytes.copyInto(out, 44)
        val bbanOff = 44 + pcmBytes.size
        "bban".toByteArray(Charsets.US_ASCII).copyInto(out, bbanOff)
        le.putInt(bbanOff + 4, bbanLen)
        le.putShort(bbanOff + 8, 1)
        le.putShort(bbanOff + 10, 0)
        le.putInt(bbanOff + 12, crc)
        metaJson.copyInto(out, bbanOff + 16)
        return out
    }

    @Test
    fun failedCandidateNeverSeedsVoiceAnchorsWhileWinningSourceSeedsCleanly() {
        val cache = Files.createTempDirectory("bellbird_anchor_defer_cache_").toFile()
        val voicesDir = Files.createTempDirectory("bellbird_anchor_defer_voices_").toFile()
        try {
            val anchorName = "voxcpm_default.wav"
            val packAAnchor = buildValidAnchorWav("voxcpm_default", fillByte = 0x11)
            val packBAnchor = buildValidAnchorWav("voxcpm_default", fillByte = 0x22)
            val anchorsBySource = mapOf(
                "companion pack io.bellbird.pack.broken_a" to mapOf(anchorName to packAAnchor),
                "companion pack io.bellbird.pack.valid_b" to mapOf(anchorName to packBAnchor),
            )

            val packACtx = "PACK_A_GRAPH".toByteArray()
            val packBCtx = "PACK_B_GRAPH".toByteArray()
            val packA = ModelSourceBundle(
                tier = ModelSourceTier.COMPANION_PACK,
                sourceLabel = "companion pack io.bellbird.pack.broken_a",
                modelNames = listOf("voxcpm2.qtts"),
                allowsSourceAccel = true,
                payload = FakeSourceAssets(
                    mapOf(
                        "qnn" to mapOf(
                            "voxcpm2.locdit.b1.ctx.onnx" to packACtx,
                            ACCEL_BUNDLE_MANIFEST_NAME to buildManifest("qnn", mapOf("voxcpm2.locdit.b1.ctx.onnx" to packACtx)),
                        ),
                    ),
                ),
                sourceKey = "companion:io.bellbird.pack.broken_a:20:2000",
            )
            val packB = ModelSourceBundle(
                tier = ModelSourceTier.COMPANION_PACK,
                sourceLabel = "companion pack io.bellbird.pack.valid_b",
                modelNames = listOf("voxcpm2.qtts"),
                allowsSourceAccel = true,
                payload = FakeSourceAssets(
                    mapOf(
                        "qnn" to mapOf(
                            "voxcpm2.locdit.b1.ctx.onnx" to packBCtx,
                            ACCEL_BUNDLE_MANIFEST_NAME to buildManifest("qnn", mapOf("voxcpm2.locdit.b1.ctx.onnx" to packBCtx)),
                        ),
                    ),
                ),
                sourceKey = "companion:io.bellbird.pack.valid_b:10:1000",
            )

            val seededAnchorFile = File(voicesDir, "bundled_anchors/$anchorName")
            val seededFromSources = mutableListOf<String>()
            val outcome = tryInitializeOrderedModelSources(
                sources = buildOrderedModelSources(null, listOf(packA, packB), null, null),
                prepareSource = { src -> stageSourceIntoCache(cache, src, "1:100").absolutePath },
                openModel = { src, _, _ ->
                    // During openModel of packA and packB, voicesDir/bundled_anchors MUST NOT have been polluted by packA!
                    assertFalse("failed source A must not pre-seed anchors before init succeeds", seededAnchorFile.exists())
                    if (src === packA) "pack A init failed" else null
                },
                onModelOpened = { src, _ ->
                    seededFromSources.add(src.sourceLabel)
                    val anchors = anchorsBySource[src.sourceLabel].orEmpty()
                    seedBundledBuiltinAnchors(
                        voicesDir = voicesDir,
                        assetNames = anchors.keys.toList(),
                        openAsset = { name -> anchors.getValue(name).inputStream() },
                    )
                },
            )

            assertNotNull(outcome)
            assertEquals(listOf(packB.sourceLabel), seededFromSources)
            assertTrue("winning source B must seed anchor into voicesDir/bundled_anchors/", seededAnchorFile.isFile)
            assertArrayEquals(packBAnchor, seededAnchorFile.readBytes())
        } finally {
            cache.deleteRecursively()
            voicesDir.deleteRecursively()
        }
    }

    @Test
    fun lastWinnerHintPreventsV81CacheEvictionChurnOnConsecutiveLaunches() {
        val cache = Files.createTempDirectory("bellbird_last_winner_cache_").toFile()
        try {
            val v81Ctx = "V81_INCOMPATIBLE_GRAPH".toByteArray()
            val v79Ctx = "V79_COMPATIBLE_GRAPH".toByteArray()
            val v81 = ModelSourceBundle(
                tier = ModelSourceTier.COMPANION_PACK,
                sourceLabel = "companion pack io.bellbird.pack.voxcpm2_npu_v81",
                modelNames = listOf("voxcpm2.qtts"),
                allowsSourceAccel = true,
                payload = FakeSourceAssets(
                    mapOf(
                        "qnn" to mapOf(
                            "voxcpm2.locdit.b1.ctx.onnx" to v81Ctx,
                            ACCEL_BUNDLE_MANIFEST_NAME to buildManifest("qnn", mapOf("voxcpm2.locdit.b1.ctx.onnx" to v81Ctx)),
                        ),
                    ),
                ),
                sourceKey = "companion:io.bellbird.pack.voxcpm2_npu_v81:20:5000",
            )
            val v79 = ModelSourceBundle(
                tier = ModelSourceTier.COMPANION_PACK,
                sourceLabel = "companion pack io.bellbird.pack.voxcpm2_npu_v79",
                modelNames = listOf("voxcpm2.qtts"),
                allowsSourceAccel = true,
                payload = FakeSourceAssets(
                    mapOf(
                        "qnn" to mapOf(
                            "voxcpm2.locdit.b1.ctx.onnx" to v79Ctx,
                            ACCEL_BUNDLE_MANIFEST_NAME to buildManifest("qnn", mapOf("voxcpm2.locdit.b1.ctx.onnx" to v79Ctx)),
                        ),
                    ),
                ),
                sourceKey = "companion:io.bellbird.pack.voxcpm2_npu_v79:10:4000",
            )

            var lastWinnerKey: String? = null
            var totalCopies = 0
            fun stageCounting(src: ModelSourceBundle<FakeSourceAssets>, fallbackStamp: String): File {
                val backendAssets = src.payload.accelFiles.mapValues { (_, files) -> files.keys.sorted() }
                val plan = resolveAccelContentStampAndDigests(
                    backendAssets = backendAssets,
                    readManifestBytes = { b -> src.payload.accelFiles[b]?.get(ACCEL_BUNDLE_MANIFEST_NAME) },
                    fallbackStamp = fallbackStamp,
                )
                val ok = syncAccelAssets(
                    cacheDir = cache,
                    currentStamp = plan.stamp,
                    backendAssets = backendAssets,
                    expectedLength = { b, n -> src.payload.accelFiles[b]?.get(n)?.size?.toLong() ?: -1L },
                    copyAsset = { b, n, tmp ->
                        totalCopies += 1
                        tmp.writeBytes(src.payload.accelFiles.getValue(b).getValue(n))
                    },
                    expectedDigests = plan.expectedDigestsByBackend,
                    invalidManifestBackends = plan.invalidBackends,
                )
                return resolveEffectiveCacheDir(cache, ok)
            }

            // Launch 1 (no hint yet): tries v81 -> fails -> falls back to v79 -> remembers v79 snapshot key.
            val launch1Order = prioritizeLastWinner(
                buildOrderedModelSources(null, listOf(v81, v79), null, null),
                lastWinnerKey,
            )
            val launch1Tried = mutableListOf<String>()
            val out1 = tryInitializeOrderedModelSources(
                sources = launch1Order,
                prepareSource = { src ->
                    launch1Tried.add(src.sourceKey)
                    stageCounting(src, "5:1000").absolutePath
                },
                openModel = { src, _, _ -> if (src === v81) "v81 unsupported on v79 SoC" else null },
                onModelOpened = { src, _ -> lastWinnerKey = src.sourceKey },
            )
            assertNotNull(out1)
            assertEquals(listOf(v81.sourceKey, v79.sourceKey), launch1Tried)
            assertEquals(v79.sourceKey, lastWinnerKey)
            val copiesAfterLaunch1 = totalCopies
            assertEquals(4, copiesAfterLaunch1) // 2 files for v81 + 2 files for v79

            // Launch 2 (with lastWinnerKey): tries v79 FIRST -> ZERO v81 staging churn & ZERO recopies!
            val launch2Order = prioritizeLastWinner(
                buildOrderedModelSources(null, listOf(v81, v79), null, null),
                lastWinnerKey,
            )
            val launch2Tried = mutableListOf<String>()
            val out2 = tryInitializeOrderedModelSources(
                sources = launch2Order,
                prepareSource = { src ->
                    launch2Tried.add(src.sourceKey)
                    stageCounting(src, "6:2000").absolutePath // Even after Core APK code upgrade!
                },
                openModel = { src, _, _ -> if (src === v81) "v81 unsupported" else null },
            )
            assertNotNull(out2)
            assertEquals("Launch 2 must try v79 first without touching v81", listOf(v79.sourceKey), launch2Tried)
            assertEquals("Launch 2 must hit warm v79 cache with ZERO recopies", copiesAfterLaunch1, totalCopies)

            // Tier safety: if user upgrades Core -> All-in-One (LOCAL_APK has model), LOCAL_APK still wins over companion hint!
            val localAllInOne = ModelSourceBundle(
                tier = ModelSourceTier.LOCAL_APK,
                sourceLabel = "APK asset",
                modelNames = listOf("voxcpm2.qtts"),
                allowsSourceAccel = true,
                payload = FakeSourceAssets(emptyMap()),
                sourceKey = "local_apk",
            )
            val upgradedOrder = prioritizeLastWinner(
                buildOrderedModelSources(localAllInOne, listOf(v81, v79), null, null),
                lastWinnerKey,
            )
            assertEquals(
                listOf("local_apk", v79.sourceKey, v81.sourceKey),
                upgradedOrder.map { it.sourceKey },
            )

            // Snapshot invalidation: if v79 is updated (new versionCode), standard deterministic order resumes.
            val v79Updated = v79.copy(sourceKey = "companion:io.bellbird.pack.voxcpm2_npu_v79:11:9000")
            val updatedOrder = prioritizeLastWinner(
                buildOrderedModelSources(null, listOf(v81, v79Updated), null, null),
                lastWinnerKey,
            )
            assertEquals(listOf(v81.sourceKey, v79Updated.sourceKey), updatedOrder.map { it.sourceKey })
        } finally {
            cache.deleteRecursively()
        }
    }
}
