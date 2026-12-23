package io.bellbird.tts

import io.bellbird.tts.music.MusicFavoritesStore
import io.bellbird.tts.music.MusicStudioStore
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

            // Clear dangling lyricId atomically across saved favorites.
            assertTrue(store.clearLyricId("lyric_builtin_last_train"))
            assertTrue(store.clearLyricId("lyric_nonexistent"))
            assertFalse(store.clearLyricId("../bad"))
            val afterClear = store.listFavorites()
            assertNull(afterClear.first { it.id == "fav_linked" }.lyricId)
            assertNull(afterClear.first { it.id == "fav_linked" }.toMap()["lyricId"])
        } finally {
            dir.deleteRecursively()
        }
    }
}
