package io.bellbird.tts.music

import java.io.ByteArrayOutputStream
import java.io.File
import java.io.InputStream
import java.nio.file.Files
import java.util.UUID
import java.util.concurrent.atomic.AtomicInteger
import java.util.logging.Logger

/**
 * Pure-JVM canonical path, stream-size, URI-scheme, and bounded-queue guards
 * for poster PNG exports, scoped WAV sharing, and offline poster decoding.
 * Prevents path traversal (`../`), symlink escape, OOM, and private-dir exposure.
 */
object MusicPosterPathGuard {
    private val logger = Logger.getLogger("MusicPosterPathGuard")
    private val SAFE_ID_REGEX = Regex("^[A-Za-z0-9_-]{1,64}$")
    private val SAFE_HEX8_REGEX = Regex("^[a-f0-9]{8}$")
    private val SAFE_NAME_CLEAN_REGEX = Regex("[^A-Za-z0-9_\\-\u4e00-\u9fff]+")
    private val seq = AtomicInteger(0)

    const val DIR_SHARED_POSTERS = "shared_posters"
    const val DIR_SHARED_AUDIO = "shared_audio"
    const val DIR_FAVORITES = "music_favorites"
    const val DIR_SESSION_CACHE = "music_session_cache"
    const val MAX_POSTER_PNG_BYTES = 16 * 1024 * 1024 // 16 MiB
    const val MAX_IMPORT_IMAGE_BYTES = 16 * 1024 * 1024 // 16 MiB
    const val MAX_IMPORT_IMAGE_SIDE_PX = 1200 // computeSampleSize keeps max side <= 2400
    const val MAX_FINAL_DECODE_SIDE_PX = 2400
    const val MAX_DECODED_BYTES_GUARD = 24L * 1024L * 1024L
    const val MAX_SHARED_POSTERS_KEPT = 6
    const val MAX_SHARED_AUDIO_KEPT = 4
    const val SHARED_POSTER_TTL_MS = 10 * 60 * 1000L
    const val SHARED_AUDIO_TTL_MS = 10 * 60 * 1000L
    const val MAX_PENDING_IMPORTS = 4

    fun isSafeId(id: String): Boolean = SAFE_ID_REGEX.matches(id)

    /** Only Android `content://` URIs are accepted for poster import (rejects `file://`, etc.). */
    fun isAllowedImportScheme(scheme: String?): Boolean =
        scheme != null && scheme.equals("content", ignoreCase = true)

    /** Reads [input] into a single bounded byte snapshot; returns `null` if empty or over [maxBytes]. */
    fun readBytesBounded(input: InputStream, maxBytes: Int = MAX_IMPORT_IMAGE_BYTES): ByteArray? {
        if (maxBytes <= 0) return null
        val out = ByteArrayOutputStream(minOf(maxBytes, 64 * 1024))
        val buf = ByteArray(8192)
        var total = 0
        while (true) {
            val n = input.read(buf)
            if (n < 0) break
            if (n == 0) continue
            total += n
            if (total > maxBytes) return null
            out.write(buf, 0, n)
        }
        return if (total > 0) out.toByteArray() else null
    }

    fun sanitizeFileStem(raw: String, fallback: String = "bellbird_radio"): String {
        val cleaned = raw
            .replace("..", "")
            .replace(SAFE_NAME_CLEAN_REGEX, "_")
            .trim('_')
            .take(40)
        return cleaned.ifEmpty { fallback }
    }

    /**
     * Resolves a shareable `.wav` strictly inside `filesDir/music_favorites/` or
     * `filesDir/music_session_cache/`. Rejects traversal, symlinks, and missing files.
     * Callers MUST copy this file into [DIR_SHARED_AUDIO] before sharing via FileProvider.
     */
    fun resolveShareableWav(filesDir: File, kind: String, id: String): File? {
        if (!isSafeId(id)) return null
        val subdir = when (kind) {
            "favorite" -> DIR_FAVORITES
            "cached" -> DIR_SESSION_CACHE
            else -> return null
        }
        val baseDir = File(filesDir, subdir)
        if (!baseDir.exists() || !baseDir.isDirectory || isSymlink(baseDir)) return null
        val canonicalBase = runCatching { baseDir.canonicalFile }.getOrNull() ?: return null
        val candidate = File(canonicalBase, "$id.wav")
        if (isSymlink(candidate)) return null
        val canonicalCandidate = runCatching { candidate.canonicalFile }.getOrNull() ?: return null
        if (canonicalCandidate.parentFile != canonicalBase) return null
        if (!canonicalCandidate.isFile || !canonicalCandidate.name.endsWith(".wav")) return null
        return canonicalCandidate
    }

    /** Prepares a safe, strictly-contained destination file under `cacheDir/shared_posters/`. */
    fun prepareSharedPosterFile(
        cacheDir: File,
        stemHint: String,
        nowMs: Long = System.currentTimeMillis(),
    ): File {
        val dir = File(cacheDir, DIR_SHARED_POSTERS)
        if (!dir.exists()) dir.mkdirs()
        check(dir.isDirectory && !isSymlink(dir)) { "unsafe shared_posters directory" }
        // Keep at most maxKept - 1 existing files so count stays strictly <= MAX_SHARED_POSTERS_KEPT after write.
        pruneOldFiles(
            dir = dir,
            suffix = ".png",
            maxKept = (MAX_SHARED_POSTERS_KEPT - 1).coerceAtLeast(0),
            ttlMs = SHARED_POSTER_TTL_MS,
            nowMs = nowMs,
        )
        val canonicalDir = dir.canonicalFile
        val stem = sanitizeFileStem(stemHint)
        val suffix = seq.getAndIncrement() and 0xFFFF
        val target = File(canonicalDir, "${stem}_${nowMs}_$suffix.png")
        check(target.canonicalFile.parentFile == canonicalDir) { "unsafe poster target path" }
        return target
    }

    /**
     * Prepares a randomized short-named temp `.wav` copy inside `cacheDir/shared_audio/`
     * so FileProvider never exposes internal private dirs or original `<id>.wav` names.
     */
    fun prepareSharedAudioFile(
        cacheDir: File,
        randomHex8: String = UUID.randomUUID().toString().replace("-", "").take(8).lowercase(),
        nowMs: Long = System.currentTimeMillis(),
    ): File {
        val dir = File(cacheDir, DIR_SHARED_AUDIO)
        if (!dir.exists()) dir.mkdirs()
        check(dir.isDirectory && !isSymlink(dir)) { "unsafe shared_audio directory" }
        pruneOldFiles(
            dir = dir,
            suffix = ".wav",
            maxKept = (MAX_SHARED_AUDIO_KEPT - 1).coerceAtLeast(0),
            ttlMs = SHARED_AUDIO_TTL_MS,
            nowMs = nowMs,
        )
        val canonicalDir = dir.canonicalFile
        val token = if (SAFE_HEX8_REGEX.matches(randomHex8)) {
            randomHex8
        } else {
            UUID.randomUUID().toString().replace("-", "").take(8).lowercase()
        }
        val target = File(canonicalDir, "bellbird_$token.wav")
        check(target.canonicalFile.parentFile == canonicalDir) { "unsafe shared audio target path" }
        return target
    }

    fun pruneOldSharedPosters(
        dir: File,
        nowMs: Long = System.currentTimeMillis(),
        maxKept: Int = MAX_SHARED_POSTERS_KEPT,
        deleteFn: (File) -> Boolean = { it.delete() },
    ): Int = pruneOldFiles(dir, ".png", maxKept, SHARED_POSTER_TTL_MS, nowMs, deleteFn)

    fun pruneOldSharedAudio(
        dir: File,
        nowMs: Long = System.currentTimeMillis(),
        maxKept: Int = MAX_SHARED_AUDIO_KEPT,
        deleteFn: (File) -> Boolean = { it.delete() },
    ): Int = pruneOldFiles(dir, ".wav", maxKept, SHARED_AUDIO_TTL_MS, nowMs, deleteFn)

    internal fun pruneDirectory(
        dir: File,
        suffix: String,
        maxKept: Int,
        ttlMs: Long,
        nowMs: Long,
        deleteFn: (File) -> Boolean = { it.delete() },
    ): Int = pruneOldFiles(dir, suffix, maxKept, ttlMs, nowMs, deleteFn)

    private fun pruneOldFiles(
        dir: File,
        suffix: String,
        maxKept: Int,
        ttlMs: Long,
        nowMs: Long,
        deleteFn: (File) -> Boolean = { it.delete() },
    ): Int {
        val files = dir.listFiles { f -> f.isFile && !isSymlink(f) && f.name.endsWith(suffix) }
            ?.sortedByDescending { it.lastModified() }
            ?: return 0
        var uncleanedCount = 0
        files.forEachIndexed { idx, file ->
            val expired = (nowMs - file.lastModified()) > ttlMs
            if (expired || idx >= maxKept) {
                val deleted = runCatching { deleteFn(file) }.getOrDefault(false)
                if (!deleted) {
                    uncleanedCount++
                    logger.warning("Failed to prune stale shared temp file (uncleaned=$uncleanedCount)")
                }
            }
        }
        return uncleanedCount
    }

    /** Exact `Long` ceiling-divided decoded dimension for a given `inSampleSize`. */
    fun estimatedSampledDim(srcDim: Int, sampleSize: Int): Long {
        if (srcDim <= 0 || sampleSize <= 0) return 0L
        val s = sampleSize.toLong()
        return (srcDim.toLong() + s - 1L) / s
    }

    /**
     * Computes an OOM-safe power-of-two `inSampleSize` using unified `Long` ceiling
     * division so both decoded dimensions fit strictly within `maxSidePx * 2`.
     */
    fun computeSampleSize(srcW: Int, srcH: Int, maxSidePx: Int = MAX_IMPORT_IMAGE_SIDE_PX): Int {
        if (srcW <= 0 || srcH <= 0 || maxSidePx <= 0) return 1
        val maxDim = maxSidePx.toLong() * 2L
        var sample = 1L
        while (estimatedSampledDim(srcW, sample.toInt()) > maxDim ||
            estimatedSampledDim(srcH, sample.toInt()) > maxDim
        ) {
            if (sample >= (1L shl 30)) break
            sample *= 2L
        }
        return sample.toInt().coerceAtLeast(1)
    }

    private fun isSymlink(file: File): Boolean =
        try {
            Files.isSymbolicLink(file.toPath())
        } catch (_: Exception) {
            true
        }
}

/**
 * Thread-safe bounded FIFO queue for pending imported posters so rapid `ACTION_SEND`
 * intents never overwrite each other while a confirmation sheet is open.
 */
internal class BoundedFifoQueue<T>(private val capacity: Int) {
    private val lock = Any()
    private val deque = ArrayDeque<T>()

    fun enqueue(item: T): Boolean = synchronized(lock) {
        if (deque.size >= capacity) return false
        deque.addLast(item)
        true
    }

    fun poll(): T? = synchronized(lock) {
        if (deque.isEmpty()) null else deque.removeFirst()
    }

    fun clear() = synchronized(lock) {
        deque.clear()
    }

    fun size(): Int = synchronized(lock) { deque.size }
}
