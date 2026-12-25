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
    val isVocal: Boolean? = null,
    val keyscale: String = "",
    val canonicalId: String = canonicalTrackId(presetId, seed, lyricId),
    val stats: TrackPlaybackStats = TrackPlaybackStats.EMPTY,
    val lyricRevision: Int? = null,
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
        "lyricRevision" to lyricRevision,
        "isVocal" to isVocal,
        "keyscale" to keyscale,
        "canonicalId" to canonicalId,
        "stats" to stats.toMap(),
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
        append(",\"lyricRevision\":").append(lyricRevision?.toString() ?: "null")
        append(",\"isVocal\":").append(isVocal?.toString() ?: "null")
        append(",\"keyscale\":"); VoicePreferences.appendJsonString(this, keyscale)
        append(",\"canonicalId\":"); VoicePreferences.appendJsonString(this, canonicalId)
        append(",\"stats\":").append(stats.toJson())
        append('}')
    }
}

/** Manages saved favorite 48 kHz stereo WAV clips and JSON sidecars under `music_favorites/`. */
internal class MusicFavoritesStore(private val rootDir: File) {
    companion object {
        private val SAFE_ID_REGEX = Regex("^[A-Za-z0-9_-]{1,64}$")

        fun isSafeId(id: String): Boolean = SAFE_ID_REGEX.matches(id)
    }

    private val storeLock = Any()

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
        isVocal: Boolean? = null,
        keyscale: String = "",
        canonicalId: String? = null,
        stats: TrackPlaybackStats = TrackPlaybackStats.EMPTY,
        lyricRevision: Int? = null,
    ): MusicFavoriteMeta = synchronized(storeLock) {
        require(pcm.isNotEmpty() && pcm.size % StereoCrossfadeMixer.FRAME_BYTES == 0) {
            "PCM payload must be non-empty and 4-byte aligned"
        }
        val cleanPreset = presetId.trim().take(64)
        val cleanLyricId = lyricId?.trim()?.takeIf { it.isNotEmpty() && isSafeId(it) }
        val cleanLyricRevision = if (cleanLyricId != null) lyricRevision?.takeIf { it >= 1 } else null
        val cleanCanonicalId = canonicalId?.trim()?.takeIf { it.isNotEmpty() && isSafeId(it) }
            ?: canonicalTrackId(cleanPreset, seed, cleanLyricId)
        val incomingDurationMs = pcm.size.toLong() * 1000L /
            (StereoCrossfadeMixer.SAMPLE_RATE.toLong() * StereoCrossfadeMixer.FRAME_BYTES)
        var targetId = id
        var preservedStats = stats
        var preservedRev = cleanLyricRevision
        listFavorites().firstOrNull { it.canonicalId == cleanCanonicalId }?.let { existing ->
            val existingWav = safeChild(existing.id, "wav")
            if (MusicSessionCache.isValidWavFile(existingWav)) {
                if (existing.durationMs >= incomingDurationMs) return@synchronized existing
                targetId = existing.id
                preservedRev = cleanLyricRevision ?: existing.lyricRevision
                preservedStats = TrackPlaybackStats(
                    maxOf(existing.stats.completeCount, stats.completeCount),
                    maxOf(existing.stats.replayCount, stats.replayCount),
                    maxOf(existing.stats.earlySkipCount, stats.earlySkipCount),
                    maxOf(existing.stats.lastPlayedAtMs, stats.lastPlayedAtMs),
                )
            } else {
                runCatching { existingWav.delete() }
                runCatching { safeChild(existing.id, "json").delete() }
            }
        }
        val wavFile = safeChild(targetId, "wav")
        val jsonFile = safeChild(targetId, "json")
        val wavTmp = File(wavFile.parentFile, "${wavFile.name}.tmp")
        val jsonTmp = File(jsonFile.parentFile, "${jsonFile.name}.tmp")
        var committedWav = false
        try {
            wavTmp.outputStream().use { StereoWavWriter.writeTo(it, pcm) }
            val meta = MusicFavoriteMeta(
                id = targetId,
                title = title.trim().ifEmpty { "Untitled" }.take(80),
                presetId = cleanPreset,
                seed = seed,
                bpm = bpm,
                caption = caption.trim().take(512),
                durationMs = incomingDurationMs,
                sizeBytes = wavTmp.length(),
                createdAtMs = createdAtMs,
                lyricId = cleanLyricId,
                isVocal = isVocal,
                keyscale = keyscale.trim().take(32),
                canonicalId = cleanCanonicalId,
                stats = preservedStats,
                lyricRevision = preservedRev,
            )
            jsonTmp.writeText(meta.toJson(), Charsets.UTF_8)
            check(wavTmp.renameTo(wavFile)) { "failed to commit favorite WAV" }
            committedWav = true
            check(jsonTmp.renameTo(jsonFile)) { "failed to commit favorite metadata" }
            meta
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
                val rawText = file.readText(Charsets.UTF_8)
                val obj = VoicePreferences.parseJsonObject(rawText)
                fun parseLong(raw: Any?): Long? = when (raw) {
                    is Number -> raw.toLong()
                    is String -> raw.toLongOrNull()
                    else -> null
                }
                fun parseOptBoolean(raw: Any?): Boolean? = when (raw) {
                    is Boolean -> raw
                    is String -> when {
                        raw.equals("true", ignoreCase = true) -> true
                        raw.equals("false", ignoreCase = true) -> false
                        else -> null
                    }
                    else -> null
                }
                val presetId = (obj["presetId"] as? String).orEmpty()
                val seed = parseLong(obj["seed"]) ?: 0L
                val lyricId = (obj["lyricId"] as? String)?.trim()?.takeIf { it.isNotEmpty() && isSafeId(it) }
                val canonicalId = (obj["canonicalId"] as? String)?.trim()?.takeIf { it.isNotEmpty() && isSafeId(it) }
                    ?: canonicalTrackId(presetId, seed, lyricId)
                MusicFavoriteMeta(
                    id = id,
                    title = (obj["title"] as? String) ?: "Untitled",
                    presetId = presetId,
                    seed = seed,
                    bpm = parseLong(obj["bpm"])?.toInt(),
                    caption = (obj["caption"] as? String).orEmpty(),
                    durationMs = parseLong(obj["durationMs"]) ?: 0L,
                    sizeBytes = wav.length(),
                    createdAtMs = parseLong(obj["createdAtMs"]) ?: 0L,
                    lyricId = lyricId,
                    isVocal = parseOptBoolean(obj["isVocal"]),
                    keyscale = (obj["keyscale"] as? String).orEmpty().trim().take(32),
                    canonicalId = canonicalId,
                    stats = TrackPlaybackStats.extractFromJsonObject(rawText),
                    lyricRevision = if (lyricId != null) MusicSessionCache.parseDiskLyricRevision(obj["lyricRevision"]) else null,
                )
            }.getOrNull()
        }.sortedByDescending { it.createdAtMs }
    }

    fun deleteFavorite(id: String): Boolean = synchronized(storeLock) {
        if (!isSafeId(id)) return@synchronized false
        val wav = safeChild(id, "wav")
        val json = safeChild(id, "json")
        val deletedWav = if (wav.exists()) wav.delete() else false
        val deletedJson = if (json.exists()) json.delete() else false
        deletedWav || deletedJson
    }

    fun favoriteFile(id: String): File? {
        if (!isSafeId(id)) return null
        val wav = safeChild(id, "wav")
        return wav.takeIf { it.isFile && !isSymlink(it) }
    }

    /** Bounded WAV loader enforcing `isSafeId`, non-symlink, RIFF/WAVE header, 4-byte alignment, and `<= maxBytes`. */
    fun loadFavoritePcmBounded(
        id: String,
        maxBytes: Long = MusicSessionCache.MAX_STAGED_WAV_BYTES,
    ): ByteArray? {
        if (!isSafeId(id) || !rootDir.exists() || !rootDir.isDirectory || isSymlink(rootDir)) {
            return null
        }
        val wav = safeChild(id, "wav")
        return MusicSessionCache.readVerifiedWavPcm(wav, maxBytes = maxBytes)
    }

    /** Atomically updates favorite sidecar listening feedback (`complete`, `replay`, `early_skip`). */
    fun recordFeedback(
        id: String,
        event: String,
        nowMs: Long = System.currentTimeMillis(),
    ): Boolean = synchronized(storeLock) {
        if (!isSafeId(id) || !rootDir.exists() || !rootDir.isDirectory || isSymlink(rootDir)) {
            return@synchronized false
        }
        val meta = listFavorites().firstOrNull { it.id == id } ?: return@synchronized false
        val nextStats = meta.stats.applyEvent(event, nowMs)
        if (nextStats == meta.stats) return@synchronized false
        val updated = meta.copy(stats = nextStats)
        val jsonFile = safeChild(id, "json")
        val jsonTmp = File(jsonFile.parentFile, "${jsonFile.name}.tmp")
        if (isSymlink(jsonTmp)) return@synchronized false
        runCatching {
            jsonTmp.writeText(updated.toJson(), Charsets.UTF_8)
            check(jsonTmp.renameTo(jsonFile)) { "failed to commit favorite feedback" }
            true
        }.onFailure {
            if (!isSymlink(jsonTmp)) runCatching { jsonTmp.delete() }
        }.getOrDefault(false)
    }
}
