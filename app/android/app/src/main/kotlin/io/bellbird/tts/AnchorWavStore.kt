package io.bellbird.tts

import java.io.ByteArrayOutputStream
import java.io.File
import java.io.IOException
import java.io.InputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.channels.FileChannel
import java.nio.file.AtomicMoveNotSupportedException
import java.nio.file.Files
import java.nio.file.LinkOption
import java.nio.file.StandardCopyOption
import java.nio.file.StandardOpenOption
import java.util.concurrent.atomic.AtomicLong
import java.util.zip.CRC32

private const val BUILTIN_ANCHORS_SUBDIR = "anchors"
private const val BUNDLED_ANCHORS_SUBDIR = "bundled_anchors"
private const val ANCHOR_WAV_EXTENSION = ".wav"
private const val BBAN_VERSION = 1
private const val ANCHOR_MAX_META_BYTES = 16 * 1024
private const val ANCHOR_MAX_DURATION_SECS = 10
internal const val MAX_BUNDLED_ANCHOR_BYTES = 1_310_720L // Matches Rust MAX_ANCHOR_WAV_BYTES (1.25 MiB)
private val SUPPORTED_ANCHOR_SAMPLE_RATES = setOf(16_000, 24_000, 44_100, 48_000)
private val ANCHOR_SEED_SEQ = AtomicLong(0L)

internal fun isSafeCustomVoiceId(id: String): Boolean {
    if (!id.startsWith("custom_") || id.length <= "custom_".length || id.length > 48) {
        return false
    }
    return id.all { ch -> ch in 'a'..'z' || ch in '0'..'9' || ch == '_' || ch == '-' }
}

internal fun isSafeBuiltinAnchorId(id: String): Boolean {
    if (id.isEmpty() || id.length > 48 || id.startsWith("custom_")) {
        return false
    }
    return id.all { ch -> ch in 'a'..'z' || ch in '0'..'9' || ch == '_' || ch == '-' }
}

internal fun isSafeBundledAnchorAssetName(name: String): Boolean {
    if (!name.endsWith(ANCHOR_WAV_EXTENSION)) return false
    val stem = name.removeSuffix(ANCHOR_WAV_EXTENSION)
    return isSafeBuiltinAnchorId(stem)
}

/**
 * Validates canonical PCM16 WAV + trailing `bban` v1 RIFF chunk and IEEE CRC32
 * (matching Rust `voice_store::decode_anchor_wav`).
 */
internal fun isValidAnchorWavBytes(bytes: ByteArray): Boolean {
    if (bytes.size < 44 || bytes.size.toLong() > MAX_BUNDLED_ANCHOR_BYTES) return false
    fun ascii4(off: Int, s: String): Boolean =
        bytes[off] == s[0].code.toByte() &&
            bytes[off + 1] == s[1].code.toByte() &&
            bytes[off + 2] == s[2].code.toByte() &&
            bytes[off + 3] == s[3].code.toByte()
    if (!ascii4(0, "RIFF") || !ascii4(8, "WAVE")) return false
    val le = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
    val riffSize = le.getInt(4).toLong() and 0xFFFF_FFFFL
    if (riffSize + 8L != bytes.size.toLong()) return false

    var cursor = 12
    var chunks = 0
    var sampleRate = 0
    var pcmOff = -1
    var pcmLen = 0
    var bbanOff = -1
    var bbanLen = 0

    while (cursor < bytes.size) {
        if (++chunks > 32 || cursor + 8 > bytes.size) return false
        val lenLong = le.getInt(cursor + 4).toLong() and 0xFFFF_FFFFL
        val dataStart = cursor + 8
        val dataEnd = dataStart + lenLong
        val pad = (lenLong and 1L).toInt()
        val next = dataEnd + pad
        if (next > bytes.size.toLong()) return false
        if (pad == 1 && bytes[dataEnd.toInt()] != 0.toByte()) return false

        when {
            ascii4(cursor, "fmt ") -> {
                if (sampleRate != 0 || pcmOff >= 0 || lenLong != 16L) return false
                val fmt = le.getShort(dataStart).toInt() and 0xFFFF
                val ch = le.getShort(dataStart + 2).toInt() and 0xFFFF
                val sr = le.getInt(dataStart + 4)
                val byteRate = le.getInt(dataStart + 8)
                val align = le.getShort(dataStart + 12).toInt() and 0xFFFF
                val bits = le.getShort(dataStart + 14).toInt() and 0xFFFF
                if (fmt != 1 || ch != 1 || bits != 16 || align != 2 || byteRate != sr * 2 ||
                    sr !in SUPPORTED_ANCHOR_SAMPLE_RATES
                ) return false
                sampleRate = sr
            }
            ascii4(cursor, "data") -> {
                if (sampleRate == 0 || pcmOff >= 0 || lenLong == 0L || (lenLong and 1L) != 0L) return false
                if (lenLong / 2L > sampleRate.toLong() * ANCHOR_MAX_DURATION_SECS) return false
                pcmOff = dataStart
                pcmLen = lenLong.toInt()
            }
            ascii4(cursor, "bban") -> {
                if (pcmOff < 0 || bbanOff >= 0 || next != bytes.size.toLong()) return false
                bbanOff = dataStart
                bbanLen = lenLong.toInt()
            }
            ascii4(cursor, "RIFF") -> return false
        }
        cursor = next.toInt()
    }
    if (sampleRate == 0 || pcmOff < 0 || bbanOff < 0) return false
    val jsonLen = bbanLen - 8
    if (jsonLen !in 1..ANCHOR_MAX_META_BYTES) return false
    val version = le.getShort(bbanOff).toInt() and 0xFFFF
    val reserved = le.getShort(bbanOff + 2).toInt() and 0xFFFF
    val expectedCrc = le.getInt(bbanOff + 4).toLong() and 0xFFFF_FFFFL
    if (version != BBAN_VERSION || reserved != 0) return false

    val prefix = ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN)
        .putInt(sampleRate).putInt(pcmLen).array()
    val crc = CRC32()
    crc.update(prefix)
    crc.update(bytes, pcmOff, pcmLen)
    crc.update(bytes, bbanOff + 8, jsonLen)
    return crc.value == expectedCrc
}

private fun isValidPersistedAnchorFile(voicesDir: File, candidate: File): Boolean = try {
    if (Files.isSymbolicLink(voicesDir.toPath()) ||
        candidate.parentFile.let { it != null && Files.isSymbolicLink(it.toPath()) } ||
        Files.isSymbolicLink(candidate.toPath()) ||
        !candidate.isFile
    ) {
        false
    } else {
        val size = candidate.length()
        size in 44..MAX_BUNDLED_ANCHOR_BYTES &&
            isValidAnchorWavBytes(Files.readAllBytes(candidate.toPath()))
    }
} catch (_: Exception) {
    false
}

internal fun hasPersistedVoiceAnchor(voicesDir: File, voiceId: String): Boolean {
    if (voiceId.isBlank()) return false
    if (voiceId.startsWith("custom_")) {
        if (!isSafeCustomVoiceId(voiceId)) return false
        return isValidPersistedAnchorFile(voicesDir, File(voicesDir, "$voiceId$ANCHOR_WAV_EXTENSION"))
    }
    if (!isSafeBuiltinAnchorId(voiceId)) return false
    return isValidPersistedAnchorFile(
        voicesDir,
        File(File(voicesDir, BUNDLED_ANCHORS_SUBDIR), "$voiceId$ANCHOR_WAV_EXTENSION"),
    ) || isValidPersistedAnchorFile(
        voicesDir,
        File(File(voicesDir, BUILTIN_ANCHORS_SUBDIR), "$voiceId$ANCHOR_WAV_EXTENSION"),
    )
}

/**
 * Synchronizes optional pre-bundled studio built-in `.wav` anchors from the winning ModelPack/APK
 * `assets/voices/` into `<voicesDir>/bundled_anchors/` atomically:
 * - Writes new seeds and atomically replaces existing seeds in `bundled_anchors/` when bytes differ.
 * - Withdraws all stale seeds in `bundled_anchors/` not present in the winning source (including
 *   when switching to a seedless ModelPack or local `.qtts` file).
 * - Never touches engine cold-generated anchors in `<voicesDir>/anchors/` or custom voices.
 */
internal fun seedBundledBuiltinAnchors(
    voicesDir: File,
    assetNames: List<String>,
    openAsset: (String) -> InputStream,
    logInfo: (String) -> Unit = {},
    logWarn: (String) -> Unit = {},
): Int {
    val safeNames = assetNames.filter(::isSafeBundledAnchorAssetName).distinct().sorted()

    try {
        if (Files.isSymbolicLink(voicesDir.toPath())) {
            logWarn("Skipping bundled voice anchor seeding: voicesDir is a symlink")
            return 0
        }
    } catch (_: Exception) {
        return 0
    }

    val anchorsDir = File(voicesDir, BUNDLED_ANCHORS_SUBDIR)
    try {
        if (anchorsDir.exists() && (Files.isSymbolicLink(anchorsDir.toPath()) || !anchorsDir.isDirectory)) {
            logWarn("Skipping bundled voice anchor seeding: anchors path is not a regular directory")
            return 0
        }
        if (safeNames.isEmpty()) {
            if (anchorsDir.isDirectory) {
                withdrawStaleBuiltinAnchors(anchorsDir, emptySet(), logInfo)
            }
            return 0
        }
        if (!anchorsDir.exists() && !anchorsDir.mkdirs() && !anchorsDir.isDirectory) {
            logWarn("Failed to create built-in anchors directory: ${anchorsDir.absolutePath}")
            return 0
        }
    } catch (e: Exception) {
        logWarn("Failed to prepare built-in anchors directory: ${e.message}")
        return 0
    }

    var seeded = 0
    val activeValidNames = mutableSetOf<String>()
    val buf = ByteArray(16 * 1024)
    for (name in safeNames) {
        val dest = File(anchorsDir, name)
        val destIsSymlink = try {
            Files.isSymbolicLink(dest.toPath())
        } catch (_: Exception) {
            true
        }
        if (destIsSymlink) {
            logWarn("Skipping bundled voice anchor $name: destination is a symlink")
            continue
        }

        val seq = ANCHOR_SEED_SEQ.incrementAndGet()
        val tmp = File(anchorsDir, "$name.seed.tmp.${Thread.currentThread().id}.$seq")
        try {
            val payloadOut = ByteArrayOutputStream()
            var totalBytes = 0L
            openAsset(name).use { input ->
                while (true) {
                    val n = input.read(buf)
                    if (n <= 0) break
                    totalBytes += n
                    if (totalBytes > MAX_BUNDLED_ANCHOR_BYTES) {
                        throw IOException("bundled anchor $name exceeds $MAX_BUNDLED_ANCHOR_BYTES bytes")
                    }
                    payloadOut.write(buf, 0, n)
                }
            }
            val bytes = payloadOut.toByteArray()
            if (!isValidAnchorWavBytes(bytes)) {
                logWarn("Skipped invalid bundled voice anchor asset: $name ($totalBytes bytes)")
                continue
            }
            activeValidNames.add(name)

            val unchanged = try {
                Files.isRegularFile(dest.toPath(), LinkOption.NOFOLLOW_LINKS) &&
                    Files.size(dest.toPath()) == bytes.size.toLong() &&
                    Files.readAllBytes(dest.toPath()).contentEquals(bytes)
            } catch (_: Exception) {
                false
            }
            if (unchanged) continue

            FileChannel.open(
                tmp.toPath(),
                StandardOpenOption.CREATE_NEW,
                StandardOpenOption.WRITE,
            ).use { channel ->
                val bb = ByteBuffer.wrap(bytes)
                while (bb.hasRemaining()) {
                    channel.write(bb)
                }
                channel.force(true)
            }

            try {
                Files.move(
                    tmp.toPath(),
                    dest.toPath(),
                    StandardCopyOption.REPLACE_EXISTING,
                    StandardCopyOption.ATOMIC_MOVE,
                )
            } catch (_: AtomicMoveNotSupportedException) {
                Files.move(tmp.toPath(), dest.toPath(), StandardCopyOption.REPLACE_EXISTING)
            }
            seeded++
            logInfo("Synced bundled built-in voice anchor: $name ($totalBytes bytes)")
        } catch (e: Exception) {
            Files.deleteIfExists(tmp.toPath())
            logWarn("Failed to seed bundled voice anchor $name: ${e.message}")
        }
    }
    withdrawStaleBuiltinAnchors(anchorsDir, activeValidNames, logInfo)
    return seeded
}

private fun withdrawStaleBuiltinAnchors(
    anchorsDir: File,
    activeNames: Set<String>,
    logInfo: (String) -> Unit,
) {
    val entries = anchorsDir.listFiles() ?: return
    for (entry in entries) {
        val name = entry.name
        if (!isSafeBundledAnchorAssetName(name) || name in activeNames) continue
        try {
            val path = entry.toPath()
            if (!Files.isSymbolicLink(path) && Files.isRegularFile(path, LinkOption.NOFOLLOW_LINKS)) {
                if (Files.deleteIfExists(path)) {
                    logInfo("Withdrew stale bundled voice anchor: $name")
                }
            }
        } catch (_: Exception) {
            // Best-effort cleanup of stale bundled anchor
        }
    }
}
