package io.bellbird.tts

import io.bellbird.tts.channels.parseLyricRevisionValue
import io.bellbird.tts.music.MusicFavoritesStore
import io.bellbird.tts.music.MusicSessionCache
import io.bellbird.tts.music.MusicStudioStore
import io.bellbird.tts.music.StartSegmentOutcome
import io.bellbird.tts.music.evaluatePreOpenThermalReject
import io.bellbird.tts.music.evaluateStartSegmentAdmission
import io.bellbird.tts.music.parseMetaFromRequest
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.nio.file.Files

class MusicStudioAndFavoritesTest {
    @Test
    fun `studio store saves and loads atomic JSON and enforces bounds`() {
        val dir = Files.createTempDirectory("studio-store-test").toFile()
        try {
            val file = File(dir, "music_studio.json")
            val store = MusicStudioStore(file)
            assertNull(store.loadJson())

            assertFalse(store.saveJson("not-json"))
            assertFalse(store.saveJson("  [1,2,3] "))

            val oversized = "{\"pad\":\"" + "a".repeat(MusicStudioStore.MAX_JSON_BYTES) + "\"}"
            assertFalse(store.saveJson(oversized))

            val payload = """{"version":1,"customStations":[{"id":"fm_1","frequencyMhz":93.6}]}"""
            assertTrue(store.saveJson(payload))
            assertEquals(payload, store.loadJson())
            assertFalse(File(dir, "music_studio.json.tmp").exists())
        } finally {
            dir.deleteRecursively()
        }
    }

    @Test
    fun `favorites store persists valid lyricId and drops invalid traversal lyricId`() {
        val dir = Files.createTempDirectory("fav-lyric-test").toFile()
        try {
            val store = MusicFavoritesStore(dir)
            val pcm = ByteArray(48000 * 4) // 1s 48kHz stereo

            val linked = store.saveFavorite(
                pcm = pcm,
                title = "末班车 · 暮色人声",
                presetId = "indie_vocal",
                seed = 101L,
                bpm = 96,
                caption = "indie ballad",
                id = "fav_linked",
                createdAtMs = 1700000000002L,
                lyricId = "lyric_builtin_last_train",
            )
            assertEquals("lyric_builtin_last_train", linked.lyricId)

            val sanitized = store.saveFavorite(
                pcm = pcm,
                title = "Bad Link",
                presetId = "lofi_piano",
                seed = 102L,
                bpm = 84,
                caption = "lofi",
                id = "fav_bad_link",
                createdAtMs = 1700000000001L,
                lyricId = "../secret",
            )
            assertNull(sanitized.lyricId)

            val listed = store.listFavorites()
            assertEquals(2, listed.size)
            assertEquals("lyric_builtin_last_train", listed.first { it.id == "fav_linked" }.lyricId)
            assertNull(listed.first { it.id == "fav_bad_link" }.lyricId)
            assertEquals("lyric_builtin_last_train", listed.first { it.id == "fav_linked" }.toMap()["lyricId"])
        } finally {
            dir.deleteRecursively()
        }
    }

    @Test
    fun `startSegment admission blocks critical non-probe while allowing probe`() {
        assertEquals(
            StartSegmentOutcome.THERMAL_BLOCKED,
            evaluateStartSegmentAdmission(destroyed = false, reloading = false, isProbe = false, thermalAllowed = false),
        )
        assertEquals(
            StartSegmentOutcome.STARTED,
            evaluateStartSegmentAdmission(destroyed = false, reloading = false, isProbe = true, thermalAllowed = false),
        )
        assertEquals(
            StartSegmentOutcome.RELOADING,
            evaluateStartSegmentAdmission(destroyed = false, reloading = true, isProbe = false, thermalAllowed = false),
        )
        assertEquals(
            StartSegmentOutcome.FAILED,
            evaluateStartSegmentAdmission(destroyed = true, reloading = false, isProbe = true, thermalAllowed = true),
        )
        assertEquals(
            StartSegmentOutcome.STARTED,
            evaluateStartSegmentAdmission(destroyed = false, reloading = false, isProbe = false, thermalAllowed = true),
        )
        // P0: critical thermal blocks pre-open even when prebuffer was promoted to foreground.
        assertEquals("THERMAL_CRITICAL", evaluatePreOpenThermalReject(false, true, false, "critical", "generating", 0, 0))
        assertEquals("thermal_critical", evaluatePreOpenThermalReject(false, false, false, "critical", "playing", 0, 1000))
        assertNull(evaluatePreOpenThermalReject(false, true, true, "severe", "generating", 0, 0))
        assertNull(evaluatePreOpenThermalReject(true, true, false, "critical", "generating", 0, 0))
        // P2 #1: strict integer-only lyricRevision parsing.
        assertEquals(3, parseLyricRevisionValue(3))
        assertEquals(4, parseLyricRevisionValue(4L))
        assertNull(parseLyricRevisionValue(2.7))
        assertNull(parseLyricRevisionValue(Long.MAX_VALUE))
        assertNull(parseLyricRevisionValue(0))
        assertNull(parseLyricRevisionValue("2"))
    }

    @Test
    fun `favorites store serializes concurrent dedupe and replaces corrupted existing WAV`() {
        val dir = Files.createTempDirectory("fav-r2-test").toFile()
        val cacheDir = Files.createTempDirectory("cache-r2-test").toFile()
        val pool = Executors.newFixedThreadPool(4)
        try {
            val store = MusicFavoritesStore(dir)
            val pcm = ByteArray(48000 * 4)
            val gate = CountDownLatch(1)
            val futures = (1..4).map { idx ->
                pool.submit<String> {
                    gate.await(2, TimeUnit.SECONDS)
                    store.saveFavorite(pcm, "T$idx", "lofi_piano", 55L, 84, "c", id = "fav_c$idx", createdAtMs = idx.toLong(), lyricId = "lyr_u", lyricRevision = 2).id
                }
            }
            gate.countDown()
            val ids = futures.map { it.get(5, TimeUnit.SECONDS) }.toSet()
            assertEquals(1, ids.size)
            assertEquals(1, store.listFavorites().size)
            assertEquals(1, dir.listFiles { f -> f.name.endsWith(".wav") }?.size ?: 0)
            assertEquals(1, dir.listFiles { f -> f.name.endsWith(".json") }?.size ?: 0)

            // Corrupt existing WAV; promoteToFavorite must write valid PCM instead of deduping to corrupted copy.
            val existingId = ids.single()
            File(dir, "$existingId.wav").writeBytes(byteArrayOf(1, 2, 3, 4))
            val cache = MusicSessionCache(cacheDir, minDurationMs = 0L)
            cache.recordTrack(pcm, "Good", "lofi_piano", 55L, 84, "c", id = "seg_good", lyricId = "lyr_u", lyricRevision = 2)!!
            val repaired = cache.promoteToFavorite("seg_good", store)!!
            assertTrue(MusicSessionCache.isValidWavFile(File(dir, "${repaired.id}.wav")))
            assertTrue(repaired.id != existingId)
            assertFalse(File(dir, "$existingId.wav").exists())

            // R2 P1 #3: shorter valid favorite with same canonicalId upgrades in-place to full length.
            val fullPcm = ByteArray(48000 * 4 * 2) // 2s vs existing 1s
            cache.recordTrack(fullPcm, "Full", "lofi_piano", 55L, 84, "c", id = "seg_full", lyricId = "lyr_u", lyricRevision = 2)!!
            val upgraded = cache.promoteToFavorite("seg_full", store)!!
            assertEquals(repaired.id, upgraded.id)
            assertEquals(2000L, upgraded.durationMs)
            assertEquals(2, upgraded.lyricRevision)
            assertEquals(1, dir.listFiles { f -> f.name.endsWith(".wav") }?.size ?: 0)
            assertEquals(1, dir.listFiles { f -> f.name.endsWith(".json") }?.size ?: 0)
            assertTrue(MusicSessionCache.isValidWavFile(File(dir, "${upgraded.id}.wav")))

            // R2 P2 #1: disk JSON rejects float 2.7 / "2.7" and accepts strict integer string "3".
            File(dir, "fav_flt.wav").writeBytes(ByteArray(44 + pcm.size))
            File(dir, "fav_flt.json").writeText("""{"id":"fav_flt","title":"F","presetId":"p","seed":1,"caption":"c","durationMs":1000,"sizeBytes":1,"createdAtMs":1,"lyricId":"l","lyricRevision":2.7}""", Charsets.UTF_8)
            assertNull(store.listFavorites().first { it.id == "fav_flt" }.lyricRevision)
            assertNull(MusicSessionCache.parseDiskLyricRevision("2.7"))
            assertEquals(3, MusicSessionCache.parseDiskLyricRevision("3"))
        } finally {
            pool.shutdownNow()
            dir.deleteRecursively()
            cacheDir.deleteRecursively()
        }
    }

    @Test
    fun `favorites store deduplicates identical canonicalId without creating extra files`() {
        val dir = Files.createTempDirectory("fav-dedupe-test").toFile()
        try {
            val store = MusicFavoritesStore(dir)
            val pcm = ByteArray(48000 * 4)
            val first = store.saveFavorite(
                pcm = pcm, title = "First", presetId = "lofi_piano", seed = 77L,
                bpm = 84, caption = "lofi", id = "fav_first", createdAtMs = 1000L,
                lyricId = "lyr_1", lyricRevision = 2,
            )
            val duplicate = store.saveFavorite(
                pcm = pcm, title = "Duplicate", presetId = "lofi_piano", seed = 77L,
                bpm = 84, caption = "lofi", id = "fav_second", createdAtMs = 2000L,
                lyricId = "lyr_1", lyricRevision = 2,
            )
            assertEquals(first.id, duplicate.id)
            assertEquals(first.canonicalId, duplicate.canonicalId)
            assertEquals(1, store.listFavorites().size)
            assertFalse(File(dir, "fav_second.wav").exists())
            assertFalse(File(dir, "fav_second.json").exists())
        } finally {
            dir.deleteRecursively()
        }
    }

    @Test
    fun `session cache and favorites round-trip lyricRevision and default legacy JSON to null`() {
        val cacheDir = Files.createTempDirectory("cache-rev-test").toFile()
        val favDir = Files.createTempDirectory("fav-rev-test").toFile()
        try {
            val cache = MusicSessionCache(cacheDir, minDurationMs = 0L)
            val favs = MusicFavoritesStore(favDir)
            val pcm = ByteArray(48000 * 4)
            val meta = parseMetaFromRequest(
                """{"caption":"jazz","lyrics":"line","bpm":92}""", "rainy_jazz", 42L,
                lyricId = "lyr_rev", lyricRevision = 3,
            )
            assertEquals(3, meta.lyricRevision)
            assertNull(
                parseMetaFromRequest("""{"caption":"jazz"}""", "rainy_jazz", 42L, lyricId = null, lyricRevision = 3)
                    .lyricRevision,
            )
            val saved = cache.recordTrack(
                pcm = pcm, title = "Rev Track", presetId = "rainy_jazz", seed = 42L,
                bpm = 92, caption = "jazz", id = "seg_rev", lyricId = "lyr_rev", lyricRevision = 3,
            )!!
            assertEquals(3, saved.lyricRevision)
            assertEquals(3, cache.loadHistory().tracks.first().lyricRevision)
            assertEquals(3, cache.loadHistory().tracks.first().toMap()["lyricRevision"])

            val promoted = cache.promoteToFavorite("seg_rev", favs)!!
            assertEquals(3, promoted.lyricRevision)
            assertEquals(3, favs.listFavorites().first().lyricRevision)
            assertEquals(3, favs.listFavorites().first().toMap()["lyricRevision"])

            // Legacy JSON without lyricRevision deserializes cleanly as null.
            val legacyJson = File(favDir, "fav_legacy.json")
            File(favDir, "fav_legacy.wav").writeBytes(ByteArray(44 + pcm.size))
            legacyJson.writeText(
                """{"id":"fav_legacy","title":"Old","presetId":"lofi_piano","seed":9,"bpm":80,"caption":"c","durationMs":1000,"sizeBytes":100,"createdAtMs":1,"lyricId":"lyr_old"}""",
                Charsets.UTF_8,
            )
            assertNull(favs.listFavorites().first { it.id == "fav_legacy" }.lyricRevision)
            val sessionJson = File(cacheDir, MusicSessionCache.SESSION_FILE_NAME)
            File(cacheDir, "seg_legacy.wav").writeBytes(ByteArray(44 + pcm.size))
            sessionJson.writeText(
                """{"lastTrackId":"seg_legacy","lastPositionMs":0,"tracks":[{"id":"seg_legacy","title":"Old","presetId":"lofi_piano","seed":9,"bpm":80,"caption":"c","durationMs":1000,"sizeBytes":100,"createdAtMs":1,"lastAccessedAtMs":1,"lyricId":"lyr_old","isVocal":true}]}""",
                Charsets.UTF_8,
            )
            assertNull(cache.loadHistory().tracks.first { it.id == "seg_legacy" }.lyricRevision)
        } finally {
            cacheDir.deleteRecursively()
            favDir.deleteRecursively()
        }
    }
}
