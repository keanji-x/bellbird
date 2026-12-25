package io.bellbird.tts.music

import io.bellbird.tts.speech.VoicePreferences
import java.io.File
import java.nio.file.Files
import java.util.UUID

/**
 * Lightweight listening feedback counters persisted alongside cached/favorite
 * sidecar metadata. All fields default safely for legacy JSON records.
 */
internal data class TrackPlaybackStats(
    val completeCount: Int = 0,
    val replayCount: Int = 0,
    val earlySkipCount: Int = 0,
    val lastPlayedAtMs: Long = 0L,
) {
    fun toMap(): Map<String, Any?> = linkedMapOf(
        "completeCount" to completeCount,
        "replayCount" to replayCount,
        "earlySkipCount" to earlySkipCount,
        "lastPlayedAtMs" to lastPlayedAtMs,
    )

    fun toJson(): String = buildString {
        append('{')
        append("\"completeCount\":").append(completeCount.coerceAtLeast(0))
        append(",\"replayCount\":").append(replayCount.coerceAtLeast(0))
        append(",\"earlySkipCount\":").append(earlySkipCount.coerceAtLeast(0))
        append(",\"lastPlayedAtMs\":").append(lastPlayedAtMs.coerceAtLeast(0L))
        append('}')
    }

    fun applyEvent(event: String, nowMs: Long): TrackPlaybackStats {
        val safeNow = nowMs.coerceAtLeast(0L)
        return when (event.trim().lowercase()) {
            "complete" -> copy(
                completeCount = completeCount + 1,
                lastPlayedAtMs = maxOf(lastPlayedAtMs, safeNow),
            )
            "replay" -> copy(
                replayCount = replayCount + 1,
                lastPlayedAtMs = maxOf(lastPlayedAtMs, safeNow),
            )
            "early_skip" -> copy(
                earlySkipCount = earlySkipCount + 1,
                lastPlayedAtMs = maxOf(lastPlayedAtMs, safeNow),
            )
            else -> this
        }
    }

    companion object {
        val EMPTY = TrackPlaybackStats()

        private fun parseLong(raw: Any?): Long? = when (raw) {
            is Number -> raw.toLong()
            is String -> raw.toLongOrNull()
            else -> null
        }

        fun fromMap(raw: Any?): TrackPlaybackStats {
            val map = raw as? Map<*, *> ?: return EMPTY
            return TrackPlaybackStats(
                completeCount = (parseLong(map["completeCount"]) ?: 0L).toInt().coerceAtLeast(0),
                replayCount = (parseLong(map["replayCount"]) ?: 0L).toInt().coerceAtLeast(0),
                earlySkipCount = (parseLong(map["earlySkipCount"]) ?: 0L).toInt().coerceAtLeast(0),
                lastPlayedAtMs = (parseLong(map["lastPlayedAtMs"]) ?: 0L).coerceAtLeast(0L),
            )
        }

        fun extractFromJsonObject(json: String): TrackPlaybackStats {
            val keyIdx = json.indexOf("\"stats\"")
            if (keyIdx < 0) return EMPTY
            val objStart = json.indexOf('{', keyIdx)
            if (objStart < 0) return EMPTY
            var depth = 0
            var inString = false
            var escaped = false
            var i = objStart
            while (i < json.length) {
                val c = json[i]
                if (inString) {
                    if (escaped) {
                        escaped = false
                    } else if (c == '\\') {
                        escaped = true
                    } else if (c == '"') {
                        inString = false
                    }
                } else {
                    when (c) {
                        '"' -> inString = true
                        '{' -> depth++
                        '}' -> {
                            depth--
                            if (depth == 0) {
                                val slice = json.substring(objStart, i + 1)
                                return runCatching {
                                    fromMap(VoicePreferences.parseJsonObject(slice))
                                }.getOrDefault(EMPTY)
                            }
                        }
                    }
                }
                i++
            }
            return EMPTY
        }
    }
}

/**
 * Deterministic cross-platform canonical track ID matching pure-Dart
 * `computeCanonicalTrackId` (`cid_<16 lowercase hex>`).
 */
internal fun canonicalTrackId(
    presetId: String,
    seed: Long,
    lyricId: String?,
): String {
    val p = presetId.trim()
    val s = seed.coerceAtLeast(0L)
    val l = lyricId?.trim().orEmpty()
    val input = "$p|$s|$l"
    var h1 = 0x811c9dc5L
    var h2 = 0x050c5d1fL
    for (byte in input.toByteArray(Charsets.UTF_8)) {
        val b = (byte.toInt() and 0xFF).toLong()
        h1 = h1 xor b
        h1 = (h1 * 0x01000193L) and 0xFFFFFFFFL
        h2 = h2 xor b
        h2 = (h2 * 0x01000193L) and 0xFFFFFFFFL
    }
    return "cid_%08x%08x".format(h1, h2)
}

internal data class CachedTrackMeta(
    val id: String,
    val title: String,
    val presetId: String,
    val seed: Long,
    val bpm: Int?,
    val caption: String,
    val durationMs: Long,
    val sizeBytes: Long,
    val createdAtMs: Long,
    val lastAccessedAtMs: Long = createdAtMs,
    val lyricId: String? = null,
    val isVocal: Boolean = false,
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
        "lastAccessedAtMs" to lastAccessedAtMs,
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
        append(",\"lastAccessedAtMs\":").append(lastAccessedAtMs)
        append(",\"lyricId\":")
        if (lyricId != null) VoicePreferences.appendJsonString(this, lyricId) else append("null")
        append(",\"lyricRevision\":").append(lyricRevision?.toString() ?: "null")
        append(",\"isVocal\":").append(isVocal)
        append(",\"keyscale\":"); VoicePreferences.appendJsonString(this, keyscale)
        append(",\"canonicalId\":"); VoicePreferences.appendJsonString(this, canonicalId)
        append(",\"stats\":").append(stats.toJson())
        append('}')
    }
}

internal data class MusicSessionHistory(
    val lastTrackId: String?,
    val lastPositionMs: Long,
    val tracks: List<CachedTrackMeta>,
) {
    fun toMap(): Map<String, Any?> = linkedMapOf(
        "lastTrackId" to lastTrackId,
        "lastPositionMs" to lastPositionMs.coerceAtLeast(0L),
        "tracks" to tracks.map { it.toMap() },
    )
}

/**
 * Atomic 24-track / 140 MiB value-weighted LRU ring cache under `music_session_cache/`.
 *
 * Persists completed 48 kHz stereo WAVs alongside a lightweight `session.json`
 * holding `lastTrackId`, `lastPositionMs`, and ordered metadata so cold-start
 * relaunches and H-EARS local replay run instantaneously with zero NPU recomputation.
 *
 * Security invariants:
 * - Strictly validates track IDs via [isSafeId] (`^[A-Za-z0-9_-]{1,64}$`).
 * - Rejects symlinks on root dir, temp files, WAVs, and `session.json`.
 * - Enforces bounded WAV reads (`<= MAX_STAGED_WAV_BYTES`) and 4-byte frame alignment.
 * - Never exposes absolute filesystem paths or internal filenames in maps.
 */
internal class MusicSessionCache(
    private val rootDir: File,
    private val maxTracks: Int = MAX_CACHED_TRACKS,
    private val maxTotalBytes: Long = MAX_TOTAL_BYTES,
    private val minDurationMs: Long = MIN_CACHED_DURATION_MS,
    private val renameFile: (File, File) -> Boolean = { src, dst -> src.renameTo(dst) },
) {
    companion object {
        const val MAX_CACHED_TRACKS = 24
        const val MAX_PINNED_ASSETS = 6
        const val MAX_TOTAL_BYTES = 140L * 1024L * 1024L
        const val MIN_CACHED_DURATION_MS = 10_000L
        const val MAX_STAGED_WAV_BYTES = 24L * 1024L * 1024L
        const val SESSION_FILE_NAME = "session.json"
        const val SESSION_BACKUP_FILE_NAME = "$SESSION_FILE_NAME.bak"
        private const val MAX_SESSION_JSON_BYTES = 128 * 1024
        private val SAFE_ID_REGEX = Regex("^[A-Za-z0-9_-]{1,64}$")
        private val STRICT_POS_INT_REGEX = Regex("^[1-9][0-9]{0,9}$")

        fun isSafeId(id: String): Boolean = SAFE_ID_REGEX.matches(id)

        internal fun parseDiskLyricRevision(raw: Any?): Int? {
            val v = when (raw) {
                is Int -> raw.toLong()
                is Long -> raw
                is String -> raw.takeIf { STRICT_POS_INT_REGEX.matches(it) }?.toLongOrNull() ?: return null
                else -> return null
            }
            return v.takeIf { it in 1L..Int.MAX_VALUE.toLong() }?.toInt()
        }

        fun isProbeSegmentId(id: String): Boolean = id.trim().startsWith("probe_")

        fun meetsCacheListenGate(playedMs: Long, durationMs: Long, minDurationMs: Long): Boolean {
            if (minDurationMs <= 0L) return true
            if (playedMs >= minDurationMs) return true
            return durationMs > 0L && playedMs > 0L && playedMs * 2L >= durationMs
        }

        private fun readLeInt(bytes: ByteArray, offset: Int): Int =
            (bytes[offset].toInt() and 0xFF) or
                ((bytes[offset + 1].toInt() and 0xFF) shl 8) or
                ((bytes[offset + 2].toInt() and 0xFF) shl 16) or
                ((bytes[offset + 3].toInt() and 0xFF) shl 24)

        internal fun isSymlinkFile(file: File): Boolean =
            try { Files.isSymbolicLink(file.toPath()) } catch (_: Exception) { true }

        /** Validates RIFF/WAVE header, symlink safety, optional max byte bound, and 4-byte alignment. */
        internal fun isValidWavFile(file: File, maxBytes: Long = Long.MAX_VALUE): Boolean {
            if (!file.isFile || isSymlinkFile(file)) return false
            val len = file.length()
            if (len <= StereoWavWriter.HEADER_BYTES || len > maxBytes) return false
            val dataLen = len - StereoWavWriter.HEADER_BYTES
            if (dataLen % StereoCrossfadeMixer.FRAME_BYTES != 0L) return false
            val header = ByteArray(StereoWavWriter.HEADER_BYTES)
            val read = runCatching {
                file.inputStream().use { input ->
                    var total = 0
                    while (total < header.size) {
                        val n = input.read(header, total, header.size - total)
                        if (n < 0) break
                        total += n
                    }
                    total
                }
            }.getOrDefault(0)
            if (read != StereoWavWriter.HEADER_BYTES) return false
            val isRiff = header[0] == 'R'.code.toByte() &&
                header[1] == 'I'.code.toByte() &&
                header[2] == 'F'.code.toByte() &&
                header[3] == 'F'.code.toByte()
            val isWave = header[8] == 'W'.code.toByte() &&
                header[9] == 'A'.code.toByte() &&
                header[10] == 'V'.code.toByte() &&
                header[11] == 'E'.code.toByte()
            if (!isRiff || !isWave) return false
            val riffChunkSize = readLeInt(header, 4).toLong() and 0xFFFF_FFFFL
            val dataChunkSize = readLeInt(header, 40).toLong() and 0xFFFF_FFFFL
            return riffChunkSize == len - 8L && dataChunkSize == dataLen
        }

        /** Safely reads frame-aligned PCM16 bytes from a verified non-symlink WAV file within [maxBytes]. */
        internal fun readVerifiedWavPcm(file: File, maxBytes: Long = MAX_STAGED_WAV_BYTES): ByteArray? {
            if (!isValidWavFile(file, maxBytes = maxBytes)) return null
            val bytes = runCatching { file.readBytes() }.getOrNull() ?: return null
            if (bytes.size <= StereoWavWriter.HEADER_BYTES || bytes.size.toLong() > maxBytes) return null
            val pcmLen = ((bytes.size - StereoWavWriter.HEADER_BYTES) / StereoCrossfadeMixer.FRAME_BYTES) *
                StereoCrossfadeMixer.FRAME_BYTES
            if (pcmLen <= 0) return null
            return bytes.copyOfRange(StereoWavWriter.HEADER_BYTES, StereoWavWriter.HEADER_BYTES + pcmLen)
        }
    }

    private val lock = Any()
    private val maxPinnedAssets = minOf(MAX_PINNED_ASSETS, maxTracks.coerceAtLeast(1))
    private val pinnedIds = LinkedHashSet<String>()

    fun pinAsset(id: String): Boolean = synchronized(lock) {
        val safeId = sanitizeId(id) ?: return false
        if (!hasValidAssetLocked(safeId)) return false
        if (safeId in pinnedIds) return true
        while (pinnedIds.size >= maxPinnedAssets) {
            val it = pinnedIds.iterator()
            it.next()
            it.remove()
        }
        pinnedIds.add(safeId)
    }

    fun unpinAsset(id: String): Boolean = synchronized(lock) {
        sanitizeId(id)?.let { pinnedIds.remove(it) } ?: false
    }

    fun isPinned(id: String): Boolean = synchronized(lock) {
        sanitizeId(id)?.let { it in pinnedIds } ?: false
    }

    fun pinnedIdsSnapshot(): Set<String> = synchronized(lock) { LinkedHashSet(pinnedIds) }

    fun hasValidAsset(id: String): Boolean = synchronized(lock) { hasValidAssetLocked(id) }

    private fun hasValidAssetLocked(id: String): Boolean {
        val safeId = sanitizeId(id) ?: return false
        if (!rootDir.exists() || !rootDir.isDirectory || isSymlink(rootDir)) return false
        if (readHistoryLocked().tracks.none { it.id == safeId }) return false
        val wav = File(rootDir, "$safeId.wav")
        return wav.parentFile == rootDir && isValidWavFile(wav, maxBytes = MAX_STAGED_WAV_BYTES)
    }

    private fun isSymlink(file: File): Boolean = isSymlinkFile(file)

    private fun ensureDir(): File {
        if (!rootDir.exists()) rootDir.mkdirs()
        check(rootDir.isDirectory && !isSymlink(rootDir)) { "unsafe session cache dir" }
        return rootDir
    }

    private fun safeWavFile(id: String): File {
        require(isSafeId(id)) { "invalid session track id" }
        val dir = ensureDir()
        val child = File(dir, "$id.wav")
        require(child.parentFile == dir && !isSymlink(child)) { "unsafe session wav path" }
        return child
    }

    private fun sessionFile(): File {
        val dir = ensureDir()
        val file = File(dir, SESSION_FILE_NAME)
        require(file.parentFile == dir && !isSymlink(file)) { "unsafe session json path" }
        return file
    }

    private fun sanitizeId(raw: String?): String? =
        raw?.trim()?.takeIf { it.isNotEmpty() && isSafeId(it) }

    private fun sanitizeTitle(raw: String, fallback: String): String {
        val cleaned = raw
            .replace(Regex("[\\x00-\\x1f\\x7f\\\\]+"), " ")
            .trim()
        if (cleaned.isEmpty() || cleaned.contains('/')) return fallback
        return cleaned.replace("..", "").trim().ifEmpty { fallback }.take(80)
    }

    private fun partitionForRetention(
        tracks: List<CachedTrackMeta>,
        activePins: LinkedHashSet<String> = pinnedIds,
    ): Pair<List<CachedTrackMeta>, List<CachedTrackMeta>> {
        val byId = tracks.associateBy { it.id }
        val pinOrder = activePins.toList().asReversed().mapNotNull { byId[it] }.take(maxPinnedAssets)
        val pinnedSet = pinOrder.mapTo(HashSet()) { it.id }
        val unpinned = tracks.filterNot { it.id in pinnedSet }.sortedWith(
            compareBy<CachedTrackMeta>(
                { if (it.stats.earlySkipCount > 0) 1 else 0 },
                { it.stats.earlySkipCount },
            )
                .thenByDescending { it.lastAccessedAtMs }
                .thenByDescending { it.createdAtMs },
        )
        val kept = ArrayList<CachedTrackMeta>()
        val evicted = ArrayList<CachedTrackMeta>()
        var keptBytes = 0L
        for (meta in pinOrder + unpinned) {
            if (kept.size < maxTracks && keptBytes + meta.sizeBytes <= maxTotalBytes) {
                kept.add(meta)
                keptBytes += meta.sizeBytes
            } else {
                evicted.add(meta)
            }
        }
        return kept to evicted
    }

    private fun writeSessionLocked(
        lastTrackId: String?,
        lastPositionMs: Long,
        tracks: List<CachedTrackMeta>,
    ) {
        val file = sessionFile()
        val tmp = File(file.parentFile, "$SESSION_FILE_NAME.tmp")
        check(!isSymlink(tmp)) { "unsafe session tmp file" }
        val json = buildString {
            append('{')
            append("\"lastTrackId\":")
            if (lastTrackId != null && isSafeId(lastTrackId)) {
                VoicePreferences.appendJsonString(this, lastTrackId)
            } else {
                append("null")
            }
            append(",\"lastPositionMs\":").append(lastPositionMs.coerceAtLeast(0L))
            append(",\"tracks\":[")
            tracks.forEachIndexed { i, meta ->
                if (i > 0) append(',')
                append(meta.toJson())
            }
            append("]}")
        }
        val bytes = json.toByteArray(Charsets.UTF_8)
        check(bytes.size <= MAX_SESSION_JSON_BYTES) { "session json exceeds size limit" }
        try {
            tmp.outputStream().use { out ->
                out.write(bytes)
                out.fd.sync()
            }
            check(renameFile(tmp, file)) { "failed to commit session json" }
            val bak = File(file.parentFile, SESSION_BACKUP_FILE_NAME)
            if (bak.parentFile == file.parentFile && bak.isFile && !isSymlink(bak)) {
                runCatching { bak.delete() }
            }
        } catch (t: Throwable) {
            if (!isSymlink(tmp)) {
                runCatching { tmp.delete() }
            }
            throw t
        }
    }

    private fun parseLong(raw: Any?): Long? = when (raw) {
        is Number -> raw.toLong()
        is String -> raw.toLongOrNull()
        else -> null
    }

    private fun parseBoolean(raw: Any?): Boolean = when (raw) {
        is Boolean -> raw
        is String -> raw.equals("true", ignoreCase = true)
        else -> false
    }

    private fun parseTrackJson(slice: String, obj: Map<String, Any?>): CachedTrackMeta? {
        val id = sanitizeId(obj["id"] as? String) ?: return null
        if (isProbeSegmentId(id)) return null
        val wav = File(rootDir, "$id.wav")
        if (!wav.isFile || isSymlink(wav)) return null
        val presetId = (obj["presetId"] as? String).orEmpty().take(64)
        val seed = parseLong(obj["seed"]) ?: 0L
        val lyricId = sanitizeId(obj["lyricId"] as? String)
        val createdAtMs = (parseLong(obj["createdAtMs"]) ?: 0L).coerceAtLeast(0L)
        val lastAccessedAtMs = (parseLong(obj["lastAccessedAtMs"]) ?: createdAtMs).coerceAtLeast(0L)
        val canonicalId = sanitizeId(obj["canonicalId"] as? String)
            ?: canonicalTrackId(presetId, seed, lyricId)
        val stats = TrackPlaybackStats.extractFromJsonObject(slice)
        return CachedTrackMeta(
            id = id,
            title = sanitizeTitle((obj["title"] as? String).orEmpty(), "Untitled"),
            presetId = presetId,
            seed = seed,
            bpm = parseLong(obj["bpm"])?.toInt(),
            caption = (obj["caption"] as? String).orEmpty().take(512),
            durationMs = (parseLong(obj["durationMs"]) ?: 0L).coerceAtLeast(0L),
            sizeBytes = wav.length(),
            createdAtMs = createdAtMs,
            lastAccessedAtMs = lastAccessedAtMs,
            lyricId = lyricId,
            isVocal = parseBoolean(obj["isVocal"]),
            keyscale = (obj["keyscale"] as? String).orEmpty().trim().take(32),
            canonicalId = canonicalId,
            stats = stats,
            lyricRevision = if (lyricId != null) parseDiskLyricRevision(obj["lyricRevision"]) else null,
        )
    }

    /** Minimal top-level `"tracks":[{...},{...}]` object array parser matching `VoicePreferences`. */
    private fun parseTracksArray(json: String): List<CachedTrackMeta> {
        val keyIdx = json.indexOf("\"tracks\"")
        if (keyIdx < 0) return emptyList()
        val arrStart = json.indexOf('[', keyIdx)
        if (arrStart < 0) return emptyList()
        val result = ArrayList<CachedTrackMeta>()
        val seen = HashSet<String>()
        var i = arrStart + 1
        val n = json.length
        while (i < n) {
            while (i < n && (json[i].isWhitespace() || json[i] == ',')) i++
            if (i >= n || json[i] == ']') break
            if (json[i] != '{') break
            val objStart = i
            var depth = 0
            var inString = false
            var escaped = false
            while (i < n) {
                val c = json[i]
                if (inString) {
                    if (escaped) {
                        escaped = false
                    } else if (c == '\\') {
                        escaped = true
                    } else if (c == '"') {
                        inString = false
                    }
                } else {
                    when (c) {
                        '"' -> inString = true
                        '{' -> depth++
                        '}' -> {
                            depth--
                            if (depth == 0) {
                                i++
                                val slice = json.substring(objStart, i)
                                runCatching {
                                    parseTrackJson(slice, VoicePreferences.parseJsonObject(slice))
                                }.getOrNull()?.let { meta ->
                                    if (seen.add(meta.id)) result.add(meta)
                                }
                                break
                            }
                        }
                    }
                }
                i++
            }
        }
        return result
    }

    private fun parseSessionFile(file: File): MusicSessionHistory? {
        if (!file.exists() || !file.isFile || isSymlink(file) || file.length() > MAX_SESSION_JSON_BYTES) {
            return null
        }
        val text = runCatching { file.readText(Charsets.UTF_8).trim() }.getOrNull() ?: return null
        if (!text.startsWith('{') || !text.endsWith('}')) return null
        val parsed = runCatching { VoicePreferences.parseJsonObject(text) }.getOrNull() ?: return null
        val tracks = parseTracksArray(text).take(maxTracks)
        val rawLastId = sanitizeId(parsed["lastTrackId"] as? String)
        val validLastTrack = tracks.firstOrNull { it.id == rawLastId }
        val rawPos = (parseLong(parsed["lastPositionMs"]) ?: 0L).coerceAtLeast(0L)
        val clampedPos = if (validLastTrack != null && validLastTrack.durationMs > 0L) {
            rawPos.coerceAtMost(validLastTrack.durationMs)
        } else {
            0L
        }
        return MusicSessionHistory(
            lastTrackId = validLastTrack?.id,
            lastPositionMs = clampedPos,
            tracks = tracks,
        )
    }

    private fun recoverSingleWavBackupLocked(id: String) {
        if (!isSafeId(id)) return
        val bak = File(rootDir, "$id.wav.bak")
        if (bak.parentFile != rootDir || !bak.isFile || isSymlink(bak)) return
        val wav = File(rootDir, "$id.wav")
        if (wav.parentFile != rootDir || isSymlink(wav)) return
        val bakValid = isValidWavFile(bak)
        if (!wav.exists()) {
            if (bakValid) {
                runCatching { renameFile(bak, wav) }
            } else {
                runCatching { bak.delete() }
            }
        } else if (wav.isFile) {
            if (isValidWavFile(wav)) {
                runCatching { bak.delete() }
            } else if (bakValid) {
                if (runCatching { wav.delete() }.getOrDefault(false)) {
                    runCatching { renameFile(bak, wav) }
                }
            } else {
                runCatching { bak.delete() }
            }
        }
    }

    private fun recoverWavBackupsLocked(excludeId: String? = null) {
        if (!rootDir.exists() || !rootDir.isDirectory || isSymlink(rootDir)) return
        val entries = rootDir.listFiles() ?: return
        for (entry in entries) {
            val name = entry.name
            if (!name.endsWith(".wav.bak")) continue
            val id = name.removeSuffix(".wav.bak")
            if (id == excludeId || !isSafeId(id)) continue
            recoverSingleWavBackupLocked(id)
        }
    }

    private fun readHistoryLocked(excludeWavBackupId: String? = null): MusicSessionHistory {
        if (!rootDir.exists() || !rootDir.isDirectory || isSymlink(rootDir)) {
            return MusicSessionHistory(null, 0L, emptyList())
        }
        recoverWavBackupsLocked(excludeId = excludeWavBackupId)
        val file = File(rootDir, SESSION_FILE_NAME)
        if (isSymlink(file)) {
            return MusicSessionHistory(null, 0L, emptyList())
        }
        val bak = File(rootDir, SESSION_BACKUP_FILE_NAME)
        val hasSafeBak = bak.parentFile == rootDir && bak.isFile && !isSymlink(bak)
        parseSessionFile(file)?.let { primary ->
            if (hasSafeBak) {
                runCatching { bak.delete() }
            }
            return primary
        }
        if (hasSafeBak) {
            parseSessionFile(bak)?.let { recovered ->
                if (!isSymlink(file) && (!file.exists() || file.isFile)) {
                    runCatching { renameFile(bak, file) }
                }
                return recovered
            }
        }
        return MusicSessionHistory(null, 0L, emptyList())
    }

    fun loadHistory(): MusicSessionHistory = synchronized(lock) {
        readHistoryLocked()
    }

    /**
     * Atomically writes [pcm] into the value-weighted LRU ring cache, updates `session.json`,
     * and deletes any evicted track WAV files safely. Short clips below [minDurationMs] are
     * rejected so fragments never pollute the endless radio replay pool.
     */
    fun recordProducedAsset(
        pcm: ByteArray, title: String, presetId: String, seed: Long, bpm: Int?, caption: String,
        id: String = "trk_${System.currentTimeMillis()}_${UUID.randomUUID().toString().take(8)}",
        createdAtMs: Long = System.currentTimeMillis(), lastAccessedAtMs: Long = createdAtMs,
        lyricId: String? = null, isVocal: Boolean = false, keyscale: String = "",
        pin: Boolean = true, shouldCommit: () -> Boolean = { true },
        lyricRevision: Int? = null,
    ): CachedTrackMeta? = recordTrack(
        pcm, title, presetId, seed, bpm, caption, id, createdAtMs, lastAccessedAtMs,
        lyricId, isVocal, keyscale, positionMs = 0L, playedMs = -1L,
        updateCursor = false, enforceMinDuration = false, pinOnCommit = pin, shouldCommit = shouldCommit,
        lyricRevision = lyricRevision,
    )

    fun recordTrack(
        pcm: ByteArray,
        title: String,
        presetId: String,
        seed: Long,
        bpm: Int?,
        caption: String,
        id: String = "trk_${System.currentTimeMillis()}_${UUID.randomUUID().toString().take(8)}",
        createdAtMs: Long = System.currentTimeMillis(),
        lastAccessedAtMs: Long = createdAtMs,
        lyricId: String? = null,
        isVocal: Boolean = false,
        keyscale: String = "",
        positionMs: Long = 0L,
        playedMs: Long = -1L,
        updateCursor: Boolean = true,
        enforceMinDuration: Boolean = true,
        pinOnCommit: Boolean = false,
        shouldCommit: () -> Boolean = { true },
        lyricRevision: Int? = null,
    ): CachedTrackMeta? = synchronized(lock) {
        if (pcm.size < StereoCrossfadeMixer.FRAME_BYTES) return null
        val safeId = sanitizeId(id) ?: return null
        if (isProbeSegmentId(safeId)) return null
        val alignedLen = (pcm.size / StereoCrossfadeMixer.FRAME_BYTES) * StereoCrossfadeMixer.FRAME_BYTES
        val durationMs = bytesToDurationMs(alignedLen.toLong())
        if (enforceMinDuration && durationMs < minDurationMs) return null
        if (playedMs >= 0L && !meetsCacheListenGate(playedMs, durationMs, minDurationMs)) return null
        val alignedPcm = if (alignedLen == pcm.size) pcm else pcm.copyOf(alignedLen)
        val safeLyricId = sanitizeId(lyricId)
        val cleanLyricRevision = if (safeLyricId != null) lyricRevision?.takeIf { it >= 1 } else null
        val cleanPreset = presetId.trim().take(64)
        runCatching {
            val wavFile = safeWavFile(safeId)
            recoverSingleWavBackupLocked(safeId)
            val tmpFile = File(wavFile.parentFile, "${wavFile.name}.tmp")
            val backupFile = File(wavFile.parentFile, "${wavFile.name}.bak")
            check(!isSymlink(tmpFile)) { "unsafe session tmp wav" }
            check(!isSymlink(backupFile)) { "unsafe session backup wav" }
            val hadPreviousWav = wavFile.exists()
            var committedWav = false
            var movedToBackup = false
            try {
                tmpFile.outputStream().use { out ->
                    StereoWavWriter.writeTo(out, alignedPcm)
                    out.fd.sync()
                }
                if (tmpFile.length() > maxTotalBytes || !shouldCommit()) {
                    if (!isSymlink(tmpFile)) runCatching { tmpFile.delete() }
                    return@runCatching null
                }
                if (hadPreviousWav) {
                    check(!isSymlink(wavFile)) { "unsafe existing session wav" }
                    backupFile.delete()
                    check(renameFile(wavFile, backupFile)) { "failed to backup existing session wav" }
                    movedToBackup = true
                }
                check(renameFile(tmpFile, wavFile)) { "failed to commit cached wav" }
                committedWav = true
                val prev = readHistoryLocked(excludeWavBackupId = if (movedToBackup) safeId else null)
                val existingStats = prev.tracks.firstOrNull { it.id == safeId }?.stats
                    ?: TrackPlaybackStats.EMPTY
                val meta = CachedTrackMeta(
                    id = safeId,
                    title = sanitizeTitle(title, cleanPreset.ifBlank { "Track" }),
                    presetId = cleanPreset,
                    seed = seed,
                    bpm = bpm,
                    caption = caption.trim().take(512),
                    durationMs = durationMs,
                    sizeBytes = wavFile.length(),
                    createdAtMs = createdAtMs,
                    lastAccessedAtMs = lastAccessedAtMs,
                    lyricId = safeLyricId,
                    isVocal = isVocal,
                    keyscale = keyscale.trim().take(32),
                    canonicalId = canonicalTrackId(cleanPreset, seed, safeLyricId),
                    stats = existingStats,
                    lyricRevision = cleanLyricRevision,
                )
                val merged = buildList {
                    add(meta)
                    for (existing in prev.tracks) {
                        if (existing.id != meta.id) add(existing)
                    }
                }
                val effectivePins = LinkedHashSet(pinnedIds)
                if (pinOnCommit) {
                    effectivePins.remove(safeId)
                    while (effectivePins.size >= maxPinnedAssets) {
                        val it = effectivePins.iterator()
                        it.next()
                        it.remove()
                    }
                    effectivePins.add(safeId)
                }
                val (kept, evicted) = partitionForRetention(merged, effectivePins)
                check(kept.any { it.id == meta.id }) { "new entry exceeded retention bounds" }
                val candidateLastId = if (updateCursor) meta.id else prev.lastTrackId
                val nextLastId = when {
                    candidateLastId != null && kept.any { it.id == candidateLastId } -> candidateLastId
                    updateCursor -> kept.firstOrNull()?.id
                    else -> null
                }
                val nextLastPos = if (updateCursor && nextLastId == meta.id) {
                    positionMs.coerceIn(0L, durationMs)
                } else if (nextLastId == prev.lastTrackId) {
                    prev.lastPositionMs
                } else {
                    0L
                }
                writeSessionLocked(nextLastId, nextLastPos, kept)
                val survivingIds = kept.mapTo(HashSet()) { it.id }
                pinnedIds.clear()
                for (pid in effectivePins) {
                    if (pid in survivingIds) pinnedIds.add(pid)
                }
                if (movedToBackup) {
                    runCatching { backupFile.delete() }
                }
                for (old in evicted) {
                    runCatching {
                        val f = File(rootDir, "${old.id}.wav")
                        if (f.parentFile == rootDir && f.exists() && !isSymlink(f)) {
                            f.delete()
                        }
                    }
                }
                meta
            } catch (t: Throwable) {
                if (!isSymlink(tmpFile)) {
                    runCatching { tmpFile.delete() }
                }
                if (committedWav && !isSymlink(wavFile)) {
                    runCatching { wavFile.delete() }
                }
                if (movedToBackup) {
                    if (!isSymlink(backupFile) && backupFile.isFile && !isSymlink(wavFile)) {
                        runCatching { renameFile(backupFile, wavFile) }
                    }
                }
                throw t
            }
        }.getOrNull()
    }

    /**
     * Marks cached track [id] as most-recently-used so true LRU eviction preserves
     * tracks the user just re-listened to instead of evicting strictly in FIFO order.
     */
    fun touch(id: String, nowMs: Long = System.currentTimeMillis()): Boolean = synchronized(lock) {
        val safeId = sanitizeId(id) ?: return false
        runCatching {
            val prev = readHistoryLocked()
            val target = prev.tracks.firstOrNull { it.id == safeId } ?: return@runCatching false
            val updated = target.copy(lastAccessedAtMs = maxOf(nowMs, target.lastAccessedAtMs))
            val reordered = buildList {
                add(updated)
                for (existing in prev.tracks) {
                    if (existing.id != safeId) add(existing)
                }
            }.sortedByDescending { it.lastAccessedAtMs }
            writeSessionLocked(prev.lastTrackId, prev.lastPositionMs, reordered)
            true
        }.getOrDefault(false)
    }

    /** Records a discrete listening feedback event (`complete`, `replay`, `early_skip`). */
    fun recordFeedback(
        id: String,
        event: String,
        nowMs: Long = System.currentTimeMillis(),
    ): Boolean = synchronized(lock) {
        val safeId = sanitizeId(id) ?: return false
        runCatching {
            val prev = readHistoryLocked()
            val target = prev.tracks.firstOrNull { it.id == safeId } ?: return@runCatching false
            val nextStats = target.stats.applyEvent(event, nowMs)
            if (nextStats == target.stats) return@runCatching false
            val bumpAccess = event.trim().equals("complete", ignoreCase = true) ||
                event.trim().equals("replay", ignoreCase = true)
            val updated = target.copy(
                stats = nextStats,
                lastAccessedAtMs = if (bumpAccess) maxOf(nowMs, target.lastAccessedAtMs) else target.lastAccessedAtMs,
            )
            val nextTracks = prev.tracks.map { if (it.id == safeId) updated else it }
            writeSessionLocked(prev.lastTrackId, prev.lastPositionMs, nextTracks)
            true
        }.getOrDefault(false)
    }

    /** Removes a track entry from `session.json` first and deletes its WAV safely. */
    fun removeTrack(id: String): Boolean = synchronized(lock) { removeTrackLocked(id) }

    /** Atomically checks `!isPinned(id)` and removes the track under the same lock. */
    fun removeTrackIfUnpinned(id: String): Boolean = synchronized(lock) {
        val safeId = sanitizeId(id) ?: return false
        if (safeId in pinnedIds) false else removeTrackLocked(safeId)
    }

    private fun removeTrackLocked(id: String): Boolean {
        val safeId = sanitizeId(id) ?: return false
        return runCatching {
            val prev = readHistoryLocked()
            val remaining = prev.tracks.filterNot { it.id == safeId }
            if (remaining.size == prev.tracks.size) return@runCatching false
            val nextLastId = if (prev.lastTrackId == safeId) null else prev.lastTrackId
            val nextLastPos = if (prev.lastTrackId == safeId) 0L else prev.lastPositionMs
            writeSessionLocked(nextLastId, nextLastPos, remaining)
            pinnedIds.remove(safeId)
            val wav = File(rootDir, "$safeId.wav")
            if (wav.parentFile == rootDir && wav.exists() && !isSymlink(wav)) {
                runCatching { wav.delete() }
            }
            true
        }.getOrDefault(false)
    }

    /** Atomically updates only the playback cursor (`lastTrackId` + `lastPositionMs`). */
    fun updatePlaybackCursor(trackId: String?, positionMs: Long): Boolean = synchronized(lock) {
        runCatching {
            val prev = readHistoryLocked()
            val safeId = sanitizeId(trackId)
            val matched = if (safeId != null) prev.tracks.firstOrNull { it.id == safeId } else null
            val nextLastId = matched?.id ?: prev.lastTrackId
            val nextLastPos = if (matched != null) {
                if (matched.durationMs > 0L) positionMs.coerceIn(0L, matched.durationMs)
                else positionMs.coerceAtLeast(0L)
            } else if (safeId == null) {
                positionMs.coerceAtLeast(0L)
            } else {
                prev.lastPositionMs
            }
            if (nextLastId == prev.lastTrackId && nextLastPos == prev.lastPositionMs) {
                return@runCatching true
            }
            writeSessionLocked(nextLastId, nextLastPos, prev.tracks)
            true
        }.getOrDefault(false)
    }

    fun trackMeta(id: String): CachedTrackMeta? = synchronized(lock) {
        val safeId = sanitizeId(id) ?: return null
        readHistoryLocked().tracks.firstOrNull { it.id == safeId }
    }

    fun loadTrackPcm(id: String): ByteArray? = synchronized(lock) {
        val safeId = sanitizeId(id) ?: return null
        if (!rootDir.exists() || !rootDir.isDirectory || isSymlink(rootDir)) return null
        recoverSingleWavBackupLocked(safeId)
        val wav = File(rootDir, "$safeId.wav")
        if (wav.parentFile != rootDir || !wav.isFile || isSymlink(wav)) return null
        readVerifiedWavPcm(wav, maxBytes = MAX_STAGED_WAV_BYTES)
    }

    /** Bounded WAV loader enforcing `isSafeId`, non-symlink, RIFF/WAVE header, 4-byte alignment, and `<= maxBytes`. */
    fun loadTrackPcmBounded(
        id: String,
        maxBytes: Long = MAX_STAGED_WAV_BYTES,
    ): Pair<CachedTrackMeta, ByteArray>? = synchronized(lock) {
        val safeId = sanitizeId(id) ?: return null
        if (!rootDir.exists() || !rootDir.isDirectory || isSymlink(rootDir)) return null
        val meta = readHistoryLocked().tracks.firstOrNull { it.id == safeId } ?: return null
        val wav = File(rootDir, "$safeId.wav")
        if (wav.parentFile != rootDir || !wav.isFile || isSymlink(wav)) return null
        val pcm = readVerifiedWavPcm(wav, maxBytes = maxBytes) ?: return null
        meta to pcm
    }

    /**
     * Copies a cached track directly into [favorites] without regenerating audio.
     * Strictly write-before-delete: removes the redundant cache copy ONLY after
     * `favorites.saveFavorite(...)` commits successfully to disk.
     */
    fun promoteToFavorite(
        id: String,
        favorites: MusicFavoritesStore,
        titleOverride: String? = null,
    ): MusicFavoriteMeta? {
        val meta: CachedTrackMeta
        val pcm: ByteArray
        synchronized(lock) {
            meta = trackMeta(id) ?: return null
            pcm = loadTrackPcm(id) ?: return null
        }
        val title = titleOverride?.trim()?.takeIf { it.isNotEmpty() } ?: meta.title
        val saved = runCatching {
            favorites.saveFavorite(
                pcm = pcm,
                title = title,
                presetId = meta.presetId,
                seed = meta.seed,
                bpm = meta.bpm,
                caption = meta.caption,
                createdAtMs = meta.createdAtMs,
                lyricId = meta.lyricId,
                isVocal = meta.isVocal,
                keyscale = meta.keyscale,
                canonicalId = meta.canonicalId,
                stats = meta.stats,
                lyricRevision = meta.lyricRevision,
            )
        }.getOrNull() ?: return null
        // Atomically skip removal if a concurrent pinAsset pinned this cached copy.
        removeTrackIfUnpinned(id)
        return saved
    }
}
