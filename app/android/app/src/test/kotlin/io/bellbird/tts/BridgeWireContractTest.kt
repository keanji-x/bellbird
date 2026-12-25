package io.bellbird.tts

import io.bellbird.tts.engine.EngineInitProgress
import io.bellbird.tts.engine.StrictJsonParser
import io.bellbird.tts.music.*
import io.bellbird.tts.packaging.BbpackManifest
import io.bellbird.tts.packaging.InstalledBbpack
import io.bellbird.tts.packaging.LocalModelImporter
import io.bellbird.tts.roles.StylePresetEntry
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong

/** Pure-JVM wire contract tests validating Kotlin serializers against `bridge_wire_contracts.json`. */
class BridgeWireContractTest {
    private val appDir: File by lazy {
        listOf(File("../.."), File(".."), File("."), File("app"))
            .firstOrNull { File(it, "test_contracts/bridge_wire_contracts.json").isFile }
            ?: error("Could not locate test_contracts/bridge_wire_contracts.json from ${File(".").absolutePath}")
    }
    private val contracts: Map<String, Any?> by lazy {
        StrictJsonParser(File(appDir, "test_contracts/bridge_wire_contracts.json").readText(Charsets.UTF_8)).parseRootObject()
    }
    @Suppress("UNCHECKED_CAST") private fun contract(name: String): Map<String, Any?> = contracts.getValue(name) as Map<String, Any?>

    private fun assertShape(label: String, expected: Map<String, Any?>, actual: Map<String, Any?>) {
        assertEquals("$label keys mismatch", expected.keys, actual.keys)
        for ((k, exp) in expected) assertType("$label.$k", exp, actual[k])
    }

    @Suppress("UNCHECKED_CAST")
    private fun assertType(path: String, expected: Any?, actual: Any?) {
        when (expected) {
            null -> assertTrue("$path expected null, got ${actual?.javaClass}", actual == null)
            is Boolean -> assertTrue("$path expected Boolean, got ${actual?.javaClass}", actual is Boolean)
            is Long -> assertTrue("$path expected integer, got ${actual?.javaClass}", actual is Byte || actual is Short || actual is Int || actual is Long)
            is Double -> assertTrue("$path expected float, got ${actual?.javaClass}", actual is Double || actual is Float)
            is String -> assertTrue("$path expected String, got ${actual?.javaClass}", actual is String)
            is Map<*, *> -> {
                if (expected.size == 1 && expected.containsKey("\$bytes")) {
                    assertTrue("$path expected non-empty ByteArray, got ${actual?.javaClass}", actual is ByteArray && actual.isNotEmpty())
                } else {
                    assertTrue("$path expected Map, got ${actual?.javaClass}", actual is Map<*, *>)
                    assertShape(path, expected as Map<String, Any?>, actual as Map<String, Any?>)
                }
            }
            is List<*> -> {
                if (expected.isEmpty()) {
                    assertTrue("$path expected empty List, got $actual", actual is List<*> && actual.isEmpty())
                } else {
                    assertTrue("$path expected non-empty List, got ${actual?.javaClass}", actual is List<*> && actual.isNotEmpty())
                    (actual as List<*>).forEachIndexed { idx, item -> assertType("$path[$idx]", expected[0], item) }
                }
            }
        }
    }

    private fun sourceMapKeys(relPath: String, start: String, stop: String): Set<String> {
        val src = File(appDir, relPath).readText(Charsets.UTF_8)
        val i = src.indexOf(start).also { require(it >= 0) { "Missing anchor: $start" } }
        val j = src.indexOf(stop, i + start.length).also { require(it > i) { "Missing stop: $stop" } }
        return Regex("\"([A-Za-z][A-Za-z0-9_]*)\"\\s+to\\b").findAll(src.substring(i, j)).map { it.groupValues[1] }.toSet()
    }

    @Test fun engineStatusAndInitAndModelContracts() {
        val tts = EngineSnapshot(3L, 44100, "voxcpm2.qtts", "bbpack:voxcpm2-v79:abcdef012345", "stamp_01", true, false, true, true, emptyList(), 0L, EngineBridge.MODALITY_TTS)
        assertShape("engine_status_tts", contract("engine_status_tts"), buildEngineStatusMap(true, tts, null))
        val music = EngineSnapshot(4L, 48000, "acestep_turbo.qtts", "bbpack:ace-flash-v79:123456abcdef", "stamp_02", true, false, false, false, emptyList(), 0L, EngineBridge.MODALITY_MUSIC)
        assertShape("engine_status_music", contract("engine_status_music"), buildEngineStatusMap(true, music, null))
        assertShape("engine_init_progress", contract("engine_init_progress"), EngineInitProgress(EngineInitProgress.STAGE_LOADING_ENGINE, "voxcpm2.qtts", "tts").toMap())
        val manifest = BbpackManifest(1, "voxcpm2-v79", "voxcpm2", "1.0.0", "v79", "qnn", "2.30", 42L, "voxcpm2.qtts", "fp", emptyMap())
        assertShape("installed_local_model", contract("installed_local_model"), InstalledBbpack(File("."), manifest, "abcdef0123456789", true, true, false, "abi_mismatch", 1572864000L).toLocalModelMap())
        assertShape("model_download_progress", contract("model_download_progress"), LocalModelImporter.buildLocalImportProgressEvent("imp-001", "copying", 0.5, 1, 2, 7, "OK", true, true, 2))
    }

    @Test fun musicContractsMatchRealSerializersWithoutMerging() {
        assertShape("music_capabilities", contract("music_capabilities"), MusicCapabilities(3072, 256, 16, 240, 29440L, 115840L, 256, 384, 510, 126, true, true).toMap())
        val coord = DualSlotPlaybackCoordinator(Any(), MusicGenerationGuard(), AtomicLong(0L), AtomicLong(0L), PauseCrossfadeSignal(), MusicPrebufferThermalGate(), AtomicBoolean(false), { 1000L })
        coord.waveformPeaks = listOf(0.1, 0.45, 0.8); coord.lastError = "timeout"
        assertShape("music_state_snapshot", contract("music_state_snapshot"), coord.buildStateSnapshotLocked())
        assertShape("music_background_job_event", contract("music_background_job_event"), BackgroundJobEvent("job_01", "seg_001", "ambient_rain", 42L, "failed", 5L, true, 6000L, "thermal", "oom", "rendering_flow", 7L, 18L).toMap())
        val stats = TrackPlaybackStats(2, 1, 3, 1700000005000L)
        val track = CachedTrackMeta("seg_001", "Rain Signal", "ambient_rain", 42L, 88, "warm tape rain", 29440L, 5652524L, 1700000000000L, 1700000005000L, "lyr_01", true, "C minor", "cid_0123456789abcdef", stats, lyricRevision = 2)
        assertShape("music_session_history", contract("music_session_history"), MusicSessionHistory("seg_001", 12000L, listOf(track)).toMap())
        assertShape("music_favorite", contract("music_favorite"), MusicFavoriteMeta("fav_001", "Midnight Tape", "lofi_dusk", 99L, 82, "soft Rhodes chords", 30000L, 5760044L, 1700000010000L, "lyr_02", true, "A minor", "cid_fedcba9876543210", stats, lyricRevision = 3).toMap())
    }

    @Test fun punchPosterStartupAndRoleCatalogContracts() {
        val encoded = BraunPunchCodec.encodePayloadMap(mapOf("isTrack" to false, "isRolling" to false, "usesBuiltinCaption" to true, "paletteIndex" to 0, "frequencyMhz" to 96.5, "bpm" to 90, "builtinStationIdx" to 0, "seed" to 42L, "title" to "Test", "stationName" to "", "caption" to "", "lyrics" to ""))
        assertEquals(true, encoded["ok"])
        assertShape("punch_poster_encode_result", contract("punch_poster_encode_result"), encoded)
        val diagRel = "android/app/src/main/kotlin/io/bellbird/tts/channels/DiagnosticsChannelHandler.kt"
        val startup = contract("startup_snapshot")
        assertEquals(startup.keys, sourceMapKeys(diagRel, "\"getStartupSnapshot\" ->", "\"saveUiAppearance\" ->"))
        @Suppress("UNCHECKED_CAST")
        assertEquals((startup["readingSetup"] as Map<String, Any?>).keys, sourceMapKeys(diagRel, "private fun readingSetupMap()", "private fun runSelfCheck"))
        val role = contract("role_catalog")
        assertEquals(role.keys, sourceMapKeys("android/app/src/main/kotlin/io/bellbird/tts/channels/VoicesChannelHandler.kt", "val payload = mapOf(", "activity.runOnUiThread"))
        @Suppress("UNCHECKED_CAST")
        assertShape("role_catalog.presets[0]", (role["presets"] as List<Map<String, Any?>>).single(), StylePresetEntry("narrator", "Narrator", "calm clear narration", "Warm narrator", true, "src_1", true).toMap())
    }
}
