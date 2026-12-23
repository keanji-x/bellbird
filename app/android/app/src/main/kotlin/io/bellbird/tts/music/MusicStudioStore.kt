package io.bellbird.tts.music

import java.io.File
import java.nio.file.Files

/**
 * Atomic JSON store for Infinity FM studio state (`music_studio.json`).
 * Stores only user-authored stations, lyric drafts, and local probe records —
 * never local filesystem paths or device identifiers.
 */
internal class MusicStudioStore(private val file: File) {
    companion object {
        const val MAX_JSON_BYTES: Int = 512 * 1024
    }

    private val lock = Any()

    private fun isSymlink(target: File): Boolean =
        try { Files.isSymbolicLink(target.toPath()) } catch (_: Exception) { true }

    private fun ensureSafeParent(): File {
        val parent = file.parentFile ?: error("studio store has no parent directory")
        if (!parent.exists()) parent.mkdirs()
        check(parent.isDirectory && !isSymlink(parent)) { "unsafe studio dir" }
        check(!file.exists() || !isSymlink(file)) { "unsafe studio file" }
        return parent
    }

    fun loadJson(): String? = synchronized(lock) {
        if (!file.exists() || !file.isFile || isSymlink(file)) return null
        if (file.length() > MAX_JSON_BYTES) return null
        return runCatching {
            file.readText(Charsets.UTF_8).trim().takeIf { it.startsWith('{') && it.endsWith('}') }
        }.getOrNull()
    }

    fun saveJson(json: String): Boolean = synchronized(lock) {
        val trimmed = json.trim()
        if (!trimmed.startsWith('{') || !trimmed.endsWith('}')) return false
        val bytes = trimmed.toByteArray(Charsets.UTF_8)
        if (bytes.size > MAX_JSON_BYTES) return false
        return runCatching {
            val parent = ensureSafeParent()
            val tmp = File(parent, "${file.name}.tmp")
            check(!tmp.exists() || !isSymlink(tmp)) { "unsafe studio tmp file" }
            try {
                tmp.outputStream().use { out ->
                    out.write(bytes)
                    out.fd.sync()
                }
                check(tmp.renameTo(file)) { "failed to commit studio json" }
                true
            } catch (t: Throwable) {
                tmp.delete()
                throw t
            }
        }.getOrDefault(false)
    }
}
