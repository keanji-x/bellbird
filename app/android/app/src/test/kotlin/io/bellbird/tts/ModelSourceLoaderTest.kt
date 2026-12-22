package io.bellbird.tts

import io.bellbird.tts.engine.ModelSourceBundle
import io.bellbird.tts.engine.ModelSourceTier
import io.bellbird.tts.engine.buildOrderedModelSources
import io.bellbird.tts.engine.prioritizeExplicitLocalModel
import io.bellbird.tts.engine.prioritizeLastWinner
import io.bellbird.tts.engine.tryInitializeOrderedModelSources
import io.bellbird.tts.packaging.ACCEL_BUNDLE_MANIFEST_NAME
import io.bellbird.tts.packaging.AccelStampPlan
import io.bellbird.tts.packaging.resolveAccelContentStampAndDigests
import io.bellbird.tts.packaging.resolveEffectiveCacheDir
import io.bellbird.tts.packaging.syncAccelAssets
import io.bellbird.tts.roles.seedBundledBuiltinAnchors
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.file.Files
import java.security.MessageDigest
import java.util.zip.CRC32
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test

class ModelSourceLoaderTest {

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
    fun buildOrderedModelSourcesOrdersLocalApkThenBbpacksThenBareFilesystem() {
        val localApk = ModelSourceBundle(
            ModelSourceTier.LOCAL_APK, "APK asset", listOf("bundled.qtts"), true,
            FakeSourceAssets(emptyMap()), "local_apk",
        )
        val packA = ModelSourceBundle(
            ModelSourceTier.PRIVATE_FILES_DIR, "bbpack alpha", listOf("model.qtts"), true,
            FakeSourceAssets(emptyMap()), "bbpack:alpha:sha1",
        )
        val packB = ModelSourceBundle(
            ModelSourceTier.PRIVATE_FILES_DIR, "bbpack beta", listOf("model.qtts"), true,
            FakeSourceAssets(emptyMap()), "bbpack:beta:sha2",
        )
        val priv = ModelSourceBundle(
            ModelSourceTier.PRIVATE_FILES_DIR, "private files", listOf("local.qtts"), false,
            FakeSourceAssets(emptyMap()), "private_files",
        )
        val ext = ModelSourceBundle(
            ModelSourceTier.EXTERNAL_FILES_DIR, "external files", listOf("ext.qtts"), false,
            FakeSourceAssets(emptyMap()), "external_files",
        )

        val ordered = buildOrderedModelSources(
            localApk = localApk,
            privateFilesDir = priv,
            externalFilesDir = ext,
            privateBbpacks = listOf(packA, packB),
        )
        assertEquals(
            listOf("local_apk", "bbpack:alpha:sha1", "bbpack:beta:sha2", "private_files", "external_files"),
            ordered.map { it.sourceKey },
        )
    }

    @Test
    fun productionResolverCouplesModelAndAccelPerBbpackAndFallsBackCleanly() {
        val cache = Files.createTempDirectory("bellbird_bbpack_fallback_").toFile()
        try {
            val v81Ctx = "V81_GRAPH_BYTES".toByteArray()
            val v81Pack = ModelSourceBundle(
                tier = ModelSourceTier.PRIVATE_FILES_DIR,
                sourceLabel = "bbpack voxcpm2-v81",
                modelNames = listOf("model.qtts"),
                allowsSourceAccel = true,
                payload = FakeSourceAssets(
                    mapOf(
                        "qnn" to mapOf(
                            "voxcpm2.locdit.b1.ctx.onnx" to v81Ctx,
                            ACCEL_BUNDLE_MANIFEST_NAME to buildManifest("qnn", mapOf("voxcpm2.locdit.b1.ctx.onnx" to v81Ctx)),
                        ),
                    ),
                ),
                sourceKey = "bbpack:voxcpm2-v81:sig1",
            )
            val v79Ctx = "V79_GRAPH_BYTES".toByteArray()
            val v79Pack = ModelSourceBundle(
                tier = ModelSourceTier.PRIVATE_FILES_DIR,
                sourceLabel = "bbpack voxcpm2-v79",
                modelNames = listOf("model.qtts"),
                allowsSourceAccel = true,
                payload = FakeSourceAssets(
                    mapOf(
                        "qnn" to mapOf(
                            "voxcpm2.locdit.b1.ctx.onnx" to v79Ctx,
                            ACCEL_BUNDLE_MANIFEST_NAME to buildManifest("qnn", mapOf("voxcpm2.locdit.b1.ctx.onnx" to v79Ctx)),
                        ),
                    ),
                ),
                sourceKey = "bbpack:voxcpm2-v79:sig2",
            )

            val sources = buildOrderedModelSources(
                localApk = null,
                privateFilesDir = null,
                externalFilesDir = null,
                privateBbpacks = listOf(v81Pack, v79Pack),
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
                    if (src.sourceLabel.contains("v81")) "incompatible v81 pack" else null
                },
            )

            assertNotNull(outcome)
            assertEquals("bbpack voxcpm2-v79", outcome!!.source.sourceLabel)
            assertEquals(
                listOf(
                    "bbpack voxcpm2-v81" to "V81_GRAPH_BYTES",
                    "bbpack voxcpm2-v79" to "V79_GRAPH_BYTES",
                ),
                seenGraphPerAttempt,
            )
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
    fun brokenBbpackNeverLeaksGraphsToNextBbpackOrBareQtts() {
        val cache = Files.createTempDirectory("bellbird_bbpack_noleak_").toFile()
        try {
            val packAGood = "PACK_A_EXPECTED".toByteArray()
            val packABad = "PACK_A_CORRUPT!".toByteArray()
            val packA = ModelSourceBundle(
                tier = ModelSourceTier.PRIVATE_FILES_DIR,
                sourceLabel = "bbpack broken_a",
                modelNames = listOf("model.qtts"),
                allowsSourceAccel = true,
                payload = FakeSourceAssets(
                    mapOf(
                        "qnn" to mapOf(
                            "voxcpm2.locdit.b1.ctx.onnx" to packABad,
                            ACCEL_BUNDLE_MANIFEST_NAME to buildManifest("qnn", mapOf("voxcpm2.locdit.b1.ctx.onnx" to packAGood)),
                        ),
                    ),
                ),
                sourceKey = "bbpack:broken_a:sigA",
            )
            val packBCtx = "PACK_B_VALID_GRAPH".toByteArray()
            val packB = ModelSourceBundle(
                tier = ModelSourceTier.PRIVATE_FILES_DIR,
                sourceLabel = "bbpack valid_b",
                modelNames = listOf("model.qtts"),
                allowsSourceAccel = true,
                payload = FakeSourceAssets(
                    mapOf(
                        "qnn" to mapOf(
                            "voxcpm2.locdit.b1.ctx.onnx" to packBCtx,
                            ACCEL_BUNDLE_MANIFEST_NAME to buildManifest("qnn", mapOf("voxcpm2.locdit.b1.ctx.onnx" to packBCtx)),
                        ),
                    ),
                ),
                sourceKey = "bbpack:valid_b:sigB",
            )

            val sources = buildOrderedModelSources(null, null, null, listOf(packA, packB))
            val outcome = tryInitializeOrderedModelSources(
                sources = sources,
                prepareSource = { src -> stageSourceIntoCache(cache, src, "2:200").absolutePath },
                openModel = { src, _, cacheDir ->
                    if (src === packA) {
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

            // Bare filesystem .qtts must prune stale accel cache and run CPU-only.
            val fsSource = ModelSourceBundle(
                tier = ModelSourceTier.PRIVATE_FILES_DIR,
                sourceLabel = "local file (filesDir/models)",
                modelNames = listOf("user_model.qtts"),
                allowsSourceAccel = false,
                payload = FakeSourceAssets(packB.payload.accelFiles),
                sourceKey = "private_files",
            )
            val outcomeFs = tryInitializeOrderedModelSources(
                sources = buildOrderedModelSources(null, fsSource, null, listOf(packB)),
                prepareSource = { src -> stageSourceIntoCache(cache, src, "3:300").absolutePath },
                openModel = { src, name, cacheDir ->
                    if (src === packB) {
                        "bbpack rejected"
                    } else {
                        assertEquals("user_model.qtts", name)
                        assertFalse(File(cacheDir, ".accel_staged_manifest").exists())
                        null
                    }
                },
            )
            assertNotNull(outcomeFs)
            assertEquals("private_files", outcomeFs!!.source.sourceKey)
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
                "bbpack broken_a" to mapOf(anchorName to packAAnchor),
                "bbpack valid_b" to mapOf(anchorName to packBAnchor),
            )
            val packA = ModelSourceBundle(
                tier = ModelSourceTier.PRIVATE_FILES_DIR,
                sourceLabel = "bbpack broken_a",
                modelNames = listOf("model.qtts"),
                allowsSourceAccel = false,
                payload = FakeSourceAssets(emptyMap()),
                sourceKey = "bbpack:broken_a:sigA",
            )
            val packB = ModelSourceBundle(
                tier = ModelSourceTier.PRIVATE_FILES_DIR,
                sourceLabel = "bbpack valid_b",
                modelNames = listOf("model.qtts"),
                allowsSourceAccel = false,
                payload = FakeSourceAssets(emptyMap()),
                sourceKey = "bbpack:valid_b:sigB",
            )

            val seededAnchorFile = File(voicesDir, "bundled_anchors/$anchorName")
            val outcome = tryInitializeOrderedModelSources(
                sources = buildOrderedModelSources(null, null, null, listOf(packA, packB)),
                prepareSource = { src -> stageSourceIntoCache(cache, src, "1:100").absolutePath },
                openModel = { src, _, _ ->
                    assertFalse(seededAnchorFile.exists())
                    if (src === packA) "init failed" else null
                },
                onModelOpened = { src, _ ->
                    val anchors = anchorsBySource[src.sourceLabel].orEmpty()
                    seedBundledBuiltinAnchors(
                        voicesDir = voicesDir,
                        assetNames = anchors.keys.toList(),
                        openAsset = { name -> anchors.getValue(name).inputStream() },
                    )
                },
            )
            assertNotNull(outcome)
            assertTrue(seededAnchorFile.isFile)
            assertArrayEquals(packBAnchor, seededAnchorFile.readBytes())
        } finally {
            cache.deleteRecursively()
            voicesDir.deleteRecursively()
        }
    }

    @Test
    fun lastWinnerHintReordersWithinTierWithoutOverridingLocalApk() {
        val cache = Files.createTempDirectory("bellbird_last_winner_cache_").toFile()
        try {
            val v81Ctx = "V81_INCOMPATIBLE_GRAPH".toByteArray()
            val v79Ctx = "V79_COMPATIBLE_GRAPH".toByteArray()
            val v81 = ModelSourceBundle(
                tier = ModelSourceTier.PRIVATE_FILES_DIR,
                sourceLabel = "bbpack voxcpm2-v81",
                modelNames = listOf("model.qtts"),
                allowsSourceAccel = true,
                payload = FakeSourceAssets(
                    mapOf(
                        "qnn" to mapOf(
                            "voxcpm2.locdit.b1.ctx.onnx" to v81Ctx,
                            ACCEL_BUNDLE_MANIFEST_NAME to buildManifest("qnn", mapOf("voxcpm2.locdit.b1.ctx.onnx" to v81Ctx)),
                        ),
                    ),
                ),
                sourceKey = "bbpack:voxcpm2-v81:sig1",
            )
            val v79 = ModelSourceBundle(
                tier = ModelSourceTier.PRIVATE_FILES_DIR,
                sourceLabel = "bbpack voxcpm2-v79",
                modelNames = listOf("model.qtts"),
                allowsSourceAccel = true,
                payload = FakeSourceAssets(
                    mapOf(
                        "qnn" to mapOf(
                            "voxcpm2.locdit.b1.ctx.onnx" to v79Ctx,
                            ACCEL_BUNDLE_MANIFEST_NAME to buildManifest("qnn", mapOf("voxcpm2.locdit.b1.ctx.onnx" to v79Ctx)),
                        ),
                    ),
                ),
                sourceKey = "bbpack:voxcpm2-v79:sig2",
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

            val launch1Order = prioritizeLastWinner(
                buildOrderedModelSources(null, null, null, listOf(v81, v79)),
                lastWinnerKey,
            )
            val launch1Tried = mutableListOf<String>()
            tryInitializeOrderedModelSources(
                sources = launch1Order,
                prepareSource = { src ->
                    launch1Tried.add(src.sourceKey)
                    stageCounting(src, "5:1000").absolutePath
                },
                openModel = { src, _, _ -> if (src === v81) "v81 unsupported" else null },
                onModelOpened = { src, _ -> lastWinnerKey = src.sourceKey },
            )
            assertEquals(listOf(v81.sourceKey, v79.sourceKey), launch1Tried)
            assertEquals(v79.sourceKey, lastWinnerKey)
            val copiesAfterLaunch1 = totalCopies

            val launch2Order = prioritizeLastWinner(
                buildOrderedModelSources(null, null, null, listOf(v81, v79)),
                lastWinnerKey,
            )
            val launch2Tried = mutableListOf<String>()
            tryInitializeOrderedModelSources(
                sources = launch2Order,
                prepareSource = { src ->
                    launch2Tried.add(src.sourceKey)
                    stageCounting(src, "6:2000").absolutePath
                },
                openModel = { src, _, _ -> if (src === v81) "v81 unsupported" else null },
            )
            assertEquals(listOf(v79.sourceKey), launch2Tried)
            assertEquals(copiesAfterLaunch1, totalCopies)

            // Tier safety: LOCAL_APK always stays ahead of PRIVATE_FILES_DIR hint.
            val localApk = ModelSourceBundle(
                tier = ModelSourceTier.LOCAL_APK,
                sourceLabel = "APK asset",
                modelNames = listOf("model.qtts"),
                allowsSourceAccel = true,
                payload = FakeSourceAssets(emptyMap()),
                sourceKey = "local_apk",
            )
            val upgraded = prioritizeLastWinner(
                buildOrderedModelSources(localApk, null, null, listOf(v81, v79)),
                lastWinnerKey,
            )
            assertEquals(listOf("local_apk", v79.sourceKey, v81.sourceKey), upgraded.map { it.sourceKey })
        } finally {
            cache.deleteRecursively()
        }
    }

    @Test
    fun explicitPreferredBbpackOrBareQttsDoNotCrossMatch() {
        val bbpack = ModelSourceBundle(
            tier = ModelSourceTier.PRIVATE_FILES_DIR,
            sourceLabel = "bbpack vox_v79",
            modelNames = listOf("model.qtts"),
            allowsSourceAccel = true,
            payload = FakeSourceAssets(emptyMap()),
            sourceKey = "bbpack:vox_v79:sig1",
        )
        val bare = ModelSourceBundle(
            tier = ModelSourceTier.PRIVATE_FILES_DIR,
            sourceLabel = "local file",
            modelNames = listOf("model.qtts"),
            allowsSourceAccel = false,
            payload = FakeSourceAssets(emptyMap()),
            sourceKey = "private_files",
        )
        val sources = buildOrderedModelSources(null, bare, null, listOf(bbpack))
        assertEquals(
            listOf("private_files", "bbpack:vox_v79:sig1"),
            prioritizeExplicitLocalModel(sources, "model.qtts").map { it.sourceKey },
        )
        assertEquals(
            listOf("bbpack:vox_v79:sig1", "private_files"),
            prioritizeExplicitLocalModel(sources, "vox_v79/model.qtts").map { it.sourceKey },
        )
        assertEquals(
            listOf("bbpack:vox_v79:sig1", "private_files"),
            prioritizeExplicitLocalModel(sources, "vox_v79").map { it.sourceKey },
        )
    }
}
