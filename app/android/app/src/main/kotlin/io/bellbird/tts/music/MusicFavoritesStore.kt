package io.bellbird.tts.music

import io.bellbird.tts.packaging.isSymlink
import io.bellbird.tts.speech.VoicePreferences
import java.io.File
import java.nio.file.Files
import java.util.UUID

internal data class MusicFavoriteMeta(
    val id: String,
    val title: String,
    val presetId: String,
    val seed: Long,
    val bpm: Int?,
    val caption: String,
    val durationMs: Long,
    val sizeBytes: Long,
    val createdAtMs: Long,
    val lyricId: String? = null,
) {
    fun toMap(): Map<String, Any?> = linkedMapOf(
        "id" to id,
        "title" to title,
        "presetId" to presetId,
        "seed" to seed,
        "bpm" to bpm,
        "caption" to caption,
        "durationMs" to durationMs,
        "sizeBytes" to sizeBytes,
        "createdAtMs" to createdAtMs,
        "lyricId" to lyricId,
    )

    fun toJson(): String = buildString {
        append('{')
        append("\"id\":"); VoicePreferences.appendJsonString(this, id)
        append(",\"title\":"); VoicePreferences.appendJsonString(this, title)
        append(",\"presetId\":"); VoicePreferences.appendJsonString(this, presetId)
        append(",\"seed\":").append(seed)
        append(",\"bpm\":").append(bpm?.toString() ?: "null")
        append(",\"caption\":"); VoicePreferences.appendJsonString(this, caption)
        append(",\"durationMs\":").append(durationMs)
        append(",\"sizeBytes\":").append(sizeBytes)
        append(",\"createdAtMs\":").append(createdAtMs)
        append(",\"lyricId\":")
        if (lyricId != null) VoicePreferences.appendJsonString(this, lyricId) else append("null")
        append('}')
    }
}

/** Manages saved favorite 48 kHz stereo WAV clips and JSON sidecars under `music_favorites/`. */
internal class MusicFavoritesStore(private val rootDir: File) {
    companion object {
        private val SAFE_ID_REGEX = Regex("^[A-Za-z0-9_-]{1,64}$")

        fun isSafeId(id: String): Boolean = SAFE_ID_REGEX.matches(id)
    }

    private fun ensureDir(): File {
        if (!rootDir.exists()) rootDir.mkdirs()
        check(rootDir.isDirectory && !isSymlink(rootDir)) { "unsafe favorites dir" }
        return rootDir
    }

    private fun isSymlink(file: File): Boolean =
        try { Files.isSymbolicLink(file.toPath()) } catch (_: Exception) { true }

    private fun safeChild(id: String, ext: String): File {
        require(isSafeId(id)) { "invalid favorite id" }
        val dir = ensureDir()
        val child = File(dir, "$id.$ext")
        require(child.parentFile == dir && !isSymlink(child)) { "unsafe favorite path" }
        return child
    }

    fun saveFavorite(
        pcm: ByteArray,
        title: String,
        presetId: String,
        seed: Long,
        bpm: Int?,
        caption: String,
        id: String = "fav_${System.currentTimeMillis()}_${UUID.randomUUID().toString().take(8)}",
        createdAtMs: Long = System.currentTimeMillis(),
        lyricId: String? = null,
    ): MusicFavoriteMeta {
        require(pcm.isNotEmpty() && pcm.size % StereoCrossfadeMixer.FRAME_BYTES == 0) {
            "PCM payload must be non-empty and 4-byte aligned"
        }
        val cleanLyricId = lyricId?.trim()?.takeIf { it.isNotEmpty() && isSafeId(it) }
        val wavFile = safeChild(id, "wav")
        val jsonFile = safeChild(id, "json")
        val wavTmp = File(wavFile.parentFile, "${wavFile.name}.tmp")
        val jsonTmp = File(jsonFile.parentFile, "${jsonFile.name}.tmp")
        var committedWav = false
        try {
            wavTmp.outputStream().use { StereoWavWriter.writeTo(it, pcm) }
            val durationMs = pcm.size.toLong() * 1000L /
                (StereoCrossfadeMixer.SAMPLE_RATE.toLong() * StereoCrossfadeMixer.FRAME_BYTES)
            val meta = MusicFavoriteMeta(
                id = id,
                title = title.trim().ifEmpty { "Untitled" }.take(80),
                presetId = presetId.trim().take(64),
                seed = seed,
                bpm = bpm,
                caption = caption.trim().take(512),
                durationMs = durationMs,
                sizeBytes = wavTmp.length(),
                createdAtMs = createdAtMs,
                lyricId = cleanLyricId,
            )
            jsonTmp.writeText(meta.toJson(), Charsets.UTF_8)
            check(wavTmp.renameTo(wavFile)) { "failed to commit favorite WAV" }
            committedWav = true
            check(jsonTmp.renameTo(jsonFile)) { "failed to commit favorite metadata" }
            return meta
        } catch (t: Throwable) {
            wavTmp.delete()
            jsonTmp.delete()
            if (committedWav && !jsonFile.exists()) {
                wavFile.delete()
            }
            throw t
        }
    }

    fun listFavorites(): List<MusicFavoriteMeta> {
        if (!rootDir.exists() || !rootDir.isDirectory || isSymlink(rootDir)) return emptyList()
        val files = rootDir.listFiles { f -> f.isFile && f.name.endsWith(".json") && !isSymlink(f) }
            .orEmpty()
        return files.mapNotNull { file ->
            val id = file.name.removeSuffix(".json")
            if (!isSafeId(id)) return@mapNotNull null
            val wav = File(rootDir, "$id.wav")
            if (!wav.isFile || isSymlink(wav)) return@mapNotNull null
            runCatching {
                val obj = VoicePreferences.parseJsonObject(file.readText(Charsets.UTF_8))
                fun parseLong(raw: Any?): Long? = when (raw) {
                    is Number -> raw.toLong()
                    is String -> raw.toLongOrNull()
                    else -> null
                }
                MusicFavoriteMeta(
                    id = id,
                    title = (obj["title"] as? String) ?: "Untitled",
                    presetId = (obj["presetId"] as? String).orEmpty(),
                    seed = parseLong(obj["seed"]) ?: 0L,
                    bpm = parseLong(obj["bpm"])?.toInt(),
                    caption = (obj["caption"] as? String).orEmpty(),
                    durationMs = parseLong(obj["durationMs"]) ?: 0L,
                    sizeBytes = wav.length(),
                    createdAtMs = parseLong(obj["createdAtMs"]) ?: 0L,
                    lyricId = (obj["lyricId"] as? String)?.trim()?.takeIf { it.isNotEmpty() && isSafeId(it) },
                )
            }.getOrNull()
        }.sortedByDescending { it.createdAtMs }
    }

    fun deleteFavorite(id: String): Boolean {
        if (!isSafeId(id)) return false
        val wav = safeChild(id, "wav")
        val json = safeChild(id, "json")
        val deletedWav = if (wav.exists()) wav.delete() else false
        val deletedJson = if (json.exists()) json.delete() else false
        return deletedWav || deletedJson
    }

    /**
     * Clears matching [lyricId] from every saved sidecar atomically.
     * Returns `true` when zero or more matches are cleared cleanly, and `false`
     * on invalid ID or any I/O failure.
     */
    fun clearLyricId(lyricId: String): Boolean {
        val target = lyricId.trim()
        if (!isSafeId(target)) return false
        if (rootDir.exists() && (!rootDir.isDirectory || isSymlink(rootDir))) return false
        var allOk = true
        for (meta in listFavorites()) {
            if (meta.lyricId != target) continue
            var jsonTmp: File? = null
            runCatching {
                val jsonFile = safeChild(meta.id, "json")
                val tmp = File(jsonFile.parentFile, "${jsonFile.name}.tmp")
                jsonTmp = tmp
                val updated = meta.copy(lyricId = null)
                tmp.writeText(updated.toJson(), Charsets.UTF_8)
                check(tmp.renameTo(jsonFile)) { "failed to clear lyricId" }
            }.onFailure {
                jsonTmp?.delete()
                allOk = false
            }
        }
        return allOk
    }

    fun favoriteFile(id: String): File? {
        if (!isSafeId(id)) return null
        val wav = safeChild(id, "wav")
        return wav.takeIf { it.isFile && !isSymlink(it) }
    }
}
