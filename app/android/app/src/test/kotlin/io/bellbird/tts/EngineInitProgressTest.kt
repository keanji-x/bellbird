package io.bellbird.tts

import io.bellbird.tts.engine.EngineInitProgress
import io.bellbird.tts.engine.EngineInitProgressBus
import io.bellbird.tts.engine.LITERT_COMPILE_CACHE_DIR_NAME
import io.bellbird.tts.engine.MonotonicInitEventGate
import io.bellbird.tts.engine.cleanModelDisplayLabel
import io.bellbird.tts.engine.isFirstRunLiteRtCompile
import io.bellbird.tts.engine.markLiteRtCompileComplete
import io.bellbird.tts.engine.resolveCandidateModality
import io.bellbird.tts.engine.resolveSafeInitModelLabel
import io.bellbird.tts.packaging.ACCEL_BACKEND_MANIFEST_NAME
import io.bellbird.tts.packaging.ACCEL_STAGED_MANIFEST_NAME
import io.bellbird.tts.packaging.ACCEL_SUBDIR_NAME
import java.io.File
import java.nio.file.Files
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class EngineInitProgressTest {
    @Test
    fun emitsOrderedStagesAndUpdatesLatest() {
        val bus = EngineInitProgressBus()
        val seen = mutableListOf<EngineInitProgress>()
        val unsubscribe = bus.addListener { seen.add(it) }

        assertNull(bus.latest)
        val expected = listOf(
            EngineInitProgress(EngineInitProgress.STAGE_DISCOVERING),
            EngineInitProgress(EngineInitProgress.STAGE_VERIFYING, "bellbird-ming-v79"),
            EngineInitProgress(EngineInitProgress.STAGE_LOADING_ENGINE, "bellbird-ming-v79"),
            EngineInitProgress(EngineInitProgress.STAGE_READY, "bellbird-ming-v79"),
        )
        expected.forEach(bus::emit)

        assertEquals(expected, seen)
        assertEquals(expected.last(), bus.latest)
        assertEquals(
            mapOf("stage" to "ready", "modelName" to "bellbird-ming-v79", "modality" to ""),
            bus.latest?.toMap(),
        )
        unsubscribe()
    }

    @Test
    fun lateSubscriberImmediatelyReplaysLatestSnapshot() {
        val bus = EngineInitProgressBus()
        bus.emit(EngineInitProgress(EngineInitProgress.STAGE_DISCOVERING))
        val verifying = EngineInitProgress(EngineInitProgress.STAGE_VERIFYING, "voxcpm2-npu-v79")
        bus.emit(verifying)

        val seen = mutableListOf<EngineInitProgress>()
        val unsubscribe = bus.addListener { seen.add(it) }

        assertEquals(listOf(verifying), seen)
        val loading = EngineInitProgress(EngineInitProgress.STAGE_LOADING_ENGINE, "voxcpm2-npu-v79")
        bus.emit(loading)
        assertEquals(listOf(verifying, loading), seen)
        unsubscribe()
    }

    @Test
    fun unsubscribeStopsDeliveryAndIsolatesThrowingListeners() {
        val bus = EngineInitProgressBus()
        val firstSeen = mutableListOf<EngineInitProgress>()
        val secondSeen = mutableListOf<EngineInitProgress>()

        val unsubFirst = bus.addListener { firstSeen.add(it) }
        val unsubThrowing = bus.addListener { throw IllegalStateException("boom") }
        val unsubSecond = bus.addListener { secondSeen.add(it) }

        val first = EngineInitProgress(EngineInitProgress.STAGE_VERIFYING, "ming")
        bus.emit(first)
        assertEquals(listOf(first), firstSeen)
        assertEquals(listOf(first), secondSeen)

        unsubFirst()
        val missing = EngineInitProgress(EngineInitProgress.STAGE_MISSING)
        bus.emit(missing)
        assertEquals(listOf(first), firstSeen)
        assertEquals(listOf(first, missing), secondSeen)

        unsubThrowing()
        unsubSecond()
        bus.emit(EngineInitProgress(EngineInitProgress.STAGE_FAILED))
        assertEquals(listOf(first, missing), secondSeen)
    }

    @Test
    fun cleanModelDisplayLabelStripsPathsAndQttsSuffix() {
        assertEquals("bellbird-ming-v79", cleanModelDisplayLabel("bellbird-ming-v79"))
        assertEquals("model", cleanModelDisplayLabel("/data/user/0/io.bellbird.tts/files/models/model.qtts"))
        assertEquals("voxcpm2", cleanModelDisplayLabel("C:\\models\\voxcpm2.QTTS"))
        assertEquals("", cleanModelDisplayLabel("   "))
        assertEquals("", cleanModelDisplayLabel(null))
    }

    @Test
    fun resolveSafeInitModelLabelEnforcesPrivacyPolicy() {
        val officialAssets = listOf("model.qtts", "voxcpm2.qtts", "voxcpm_1.5.qtts")

        // Verified .bbpack prefers packId, then falls back to modelId.
        assertEquals(
            "bellbird-ming-v79",
            resolveSafeInitModelLabel(
                bbpackId = "bellbird-ming-v79",
                bbpackModelId = "ming_dense",
            ),
        )
        assertEquals(
            "ming_dense",
            resolveSafeInitModelLabel(
                bbpackId = "  ",
                bbpackModelId = "ming_dense",
            ),
        )

        // Official bundled APK assets emit clean stem (case-insensitive exact match).
        assertEquals(
            "voxcpm2",
            resolveSafeInitModelLabel(
                assetModelName = "VOXCPM2.QTTS",
                allowedAssetNames = officialAssets,
            ),
        )
        // Non-official or path-prefixed asset names are suppressed.
        assertEquals(
            "",
            resolveSafeInitModelLabel(
                assetModelName = "john_doe_custom_voice.qtts",
                allowedAssetNames = officialAssets,
            ),
        )
        assertEquals(
            "",
            resolveSafeInitModelLabel(
                assetModelName = "../model.qtts",
                allowedAssetNames = officialAssets,
            ),
        )

        // Bare local DirectoryPayload resolves to empty string (never emits user filename).
        assertEquals("", resolveSafeInitModelLabel())
    }

    @Test
    fun monotonicGatePreventsOutOfOrderReplayFromOverwritingNewerTerminalStage() {
        val bus = EngineInitProgressBus()
        val queued = mutableListOf<Pair<Long, EngineInitProgress>>()
        bus.emit(EngineInitProgress(EngineInitProgress.STAGE_VERIFYING, "ming"))

        val unsub = bus.addOrderedListener { seq, progress ->
            queued.add(seq to progress)
        }
        bus.emit(EngineInitProgress(EngineInitProgress.STAGE_READY, "ming"))
        unsub()

        // Simulate async main-thread delivery where the newer terminal event runs
        // before the older replayed snapshot.
        assertEquals(2, queued.size)
        val gate = MonotonicInitEventGate()
        val delivered = mutableListOf<EngineInitProgress>()
        for ((seq, progress) in queued.reversed()) {
            if (gate.shouldDeliver(seq)) {
                delivered.add(progress)
            }
        }
        assertEquals(
            listOf(EngineInitProgress(EngineInitProgress.STAGE_READY, "ming")),
            delivered,
        )
    }

    @Test
    fun compilingNpuStageRoundTripsWithoutLeakingPaths() {
        val progress = EngineInitProgress(
            EngineInitProgress.STAGE_COMPILING_NPU,
            cleanModelDisplayLabel("bellbird-ming-litert-npu"),
        )
        assertEquals(
            mapOf("stage" to "compiling_npu", "modelName" to "bellbird-ming-litert-npu", "modality" to ""),
            progress.toMap(),
        )
    }

    @Test
    fun toMapIncludesModalityWhenReported() {
        val musicReady = EngineInitProgress(
            stage = EngineInitProgress.STAGE_READY,
            modelName = "ace-flash",
            modality = "music",
        )
        assertEquals(
            mapOf("stage" to "ready", "modelName" to "ace-flash", "modality" to "music"),
            musicReady.toMap(),
        )

        val ttsReady = EngineInitProgress(
            stage = EngineInitProgress.STAGE_READY,
            modelName = "bellbird-ming-v79",
            modality = "tts",
        )
        assertEquals(
            mapOf("stage" to "ready", "modelName" to "bellbird-ming-v79", "modality" to "tts"),
            ttsReady.toMap(),
        )
    }

    @Test
    fun isFirstRunLiteRtCompileDetectsMissingEmptyAndPopulatedCompileCache() {
        val root = Files.createTempDirectory("bellbird_litert_cache_test").toFile()
        try {
            val gen = "gen_0123456789abcdef"

            // Missing top-level manifest (e.g. fresh install or cpu_fallback) -> false.
            assertFalse(isFirstRunLiteRtCompile(root))

            // QNN-only staged -> false.
            File(root, ACCEL_STAGED_MANIFEST_NAME).writeText("content:abc\nqnn\n")
            assertFalse(isFirstRunLiteRtCompile(root))

            // LiteRT staged, missing backend manifest -> false.
            File(root, ACCEL_STAGED_MANIFEST_NAME).writeText("content:abc\nlitert\n")
            val litertDir = File(root, "$ACCEL_SUBDIR_NAME/litert").apply { mkdirs() }
            assertFalse(isFirstRunLiteRtCompile(root))

            // Legacy flat backend manifest (no gen=) -> false.
            val backendManifest = File(litertDir, ACCEL_BACKEND_MANIFEST_NAME)
            backendManifest.writeText("content:abc\n")
            assertFalse(isFirstRunLiteRtCompile(root))

            // Corrupted backend manifest -> false.
            backendManifest.writeText("content:abc\ngen=not_a_gen\n")
            assertFalse(isFirstRunLiteRtCompile(root))

            // Valid gen= manifest, missing compile cache dir -> true (first run!).
            backendManifest.writeText("content:abc\ngen=$gen\n")
            assertTrue(isFirstRunLiteRtCompile(root))

            // Empty compile cache dir -> true (interrupted or never populated).
            val compileDir = File(root, "$LITERT_COMPILE_CACHE_DIR_NAME/$gen").apply { mkdirs() }
            assertTrue(isFirstRunLiteRtCompile(root))

            // Partial compiled file from an interrupted multi-subgraph run -> STILL true!
            val partialFile = File(compileDir, "ming.dit.cache")
            partialFile.writeBytes(byteArrayOf(1, 2, 3, 4))
            assertTrue(isFirstRunLiteRtCompile(root))

            // Marking compile complete after full engine open succeeds -> false (cached launch).
            assertTrue(markLiteRtCompileComplete(root))
            assertFalse(isFirstRunLiteRtCompile(root))
        } finally {
            root.deleteRecursively()
        }
    }

    @Test
    fun isFirstRunLiteRtCompileRejectsSymlinkedCompileCacheDir() {
        val root = Files.createTempDirectory("bellbird_litert_symlink_test").toFile()
        val outside = Files.createTempDirectory("bellbird_litert_outside").toFile()
        try {
            val gen = "gen_fedcba9876543210"
            File(root, ACCEL_STAGED_MANIFEST_NAME).writeText("content:def\nlitert\n")
            val litertDir = File(root, "$ACCEL_SUBDIR_NAME/litert").apply { mkdirs() }
            File(litertDir, ACCEL_BACKEND_MANIFEST_NAME).writeText("content:def\ngen=$gen\n")
            Files.createSymbolicLink(
                File(root, LITERT_COMPILE_CACHE_DIR_NAME).toPath(),
                outside.toPath(),
            )
            assertFalse(isFirstRunLiteRtCompile(root))
        } finally {
            root.deleteRecursively()
            outside.deleteRecursively()
        }
    }

    @Test
    fun resolveCandidateModalityMatchesOnlyExactLastWinnerSourceKey() {
        assertEquals(
            "music",
            resolveCandidateModality(
                candidateSourceKey = "bbpack:ace-flash-v79:1",
                lastWinnerKey = "bbpack:ace-flash-v79:1",
                lastUiModality = "music",
            ),
        )
        assertEquals(
            EngineInitProgress.MODALITY_UNKNOWN,
            resolveCandidateModality(
                candidateSourceKey = "bbpack:bellbird-ming-v79:1",
                lastWinnerKey = "bbpack:ace-flash-v79:1",
                lastUiModality = "music",
            ),
        )
        assertEquals(
            EngineInitProgress.MODALITY_UNKNOWN,
            resolveCandidateModality(
                candidateSourceKey = "private_files",
                lastWinnerKey = "bbpack:ace-flash-v79:1",
                lastUiModality = "music",
            ),
        )
        assertEquals(
            EngineInitProgress.MODALITY_UNKNOWN,
            resolveCandidateModality(
                candidateSourceKey = "bbpack:ace-flash-v79:1",
                lastWinnerKey = null,
                lastUiModality = "music",
            ),
        )
        assertEquals(
            EngineInitProgress.MODALITY_UNKNOWN,
            resolveCandidateModality(
                candidateSourceKey = "bbpack:ace-flash-v79:1",
                lastWinnerKey = "bbpack:ace-flash-v79:1",
                lastUiModality = "video",
            ),
        )
        // Fallback attempts always return MODALITY_UNKNOWN even when sharing private_files/external_files.
        assertEquals(
            EngineInitProgress.MODALITY_UNKNOWN,
            resolveCandidateModality(
                candidateSourceKey = "private_files",
                lastWinnerKey = "private_files",
                lastUiModality = "music",
                isFallback = true,
            ),
        )

        val unknownProgress = EngineInitProgress(
            stage = EngineInitProgress.STAGE_VERIFYING,
            modelName = "",
            modality = EngineInitProgress.MODALITY_UNKNOWN,
        )
        assertEquals(
            mapOf("stage" to "verifying", "modelName" to "", "modality" to "unknown"),
            unknownProgress.toMap(),
        )
    }
}
