package io.bellbird.tts.music

import java.io.ByteArrayOutputStream
import java.nio.charset.CharacterCodingException
import java.nio.charset.CodingErrorAction
import java.util.zip.DataFormatException
import java.util.zip.Deflater
import java.util.zip.Inflater
import kotlin.math.roundToInt

/** Density tier for the Braun perforated speaker-grille optical score (Pure-JVM). */
enum class PunchTier(
    val id: Int,
    val cols: Int,
    val rows: Int,
    val anchorSize: Int,
    val rsBlocks: Int,
    val eccPerBlock: Int,
    val maxPayloadBytes: Int,
) {
    T0(id = 0, cols = 56, rows = 24, anchorSize = 3, rsBlocks = 1, eccPerBlock = 36, maxPayloadBytes = 120),
    T1(id = 1, cols = 72, rows = 32, anchorSize = 4, rsBlocks = 2, eccPerBlock = 32, maxPayloadBytes = 209),
    T2(id = 2, cols = 88, rows = 40, anchorSize = 5, rsBlocks = 2, eccPerBlock = 48, maxPayloadBytes = 324);

    val totalCells: Int get() = cols * rows - 4 * anchorSize * anchorSize
    val totalBytes: Int get() = totalCells / 8
    val totalEccBytes: Int get() = rsBlocks * eccPerBlock
    val totalDataBytes: Int get() = totalBytes - totalEccBytes

    fun isAnchorCell(x: Int, y: Int): Boolean {
        val a = anchorSize
        val inX = x < a || x >= cols - a
        val inY = y < a || y >= rows - a
        return inX && inY
    }

    companion object {
        fun byId(id: Int): PunchTier? = entries.firstOrNull { it.id == id }
    }
}

/**
 * Decoded or encodable recipe payload for `Punch Matrix v1` (Pure-JVM).
 *
 * Seed semantics (shared with Dart `BraunPunchCodec`):
 * - [isTrack] `true` denotes a specific track recipe carrying a pinned [seed] (including valid `0`).
 * - [isTrack] `false` denotes a pure station recipe where callers allocate a fresh seed on import.
 */
data class PunchPayload(
    val isTrack: Boolean,
    val isRolling: Boolean,
    val usesBuiltinCaption: Boolean,
    val paletteIndex: Int,
    val frequencyMhz: Double,
    val bpm: Int,
    val builtinStationIdx: Int,
    val seed: Long,
    val title: String,
    val stationName: String,
    val caption: String,
    val lyrics: String,
) {
    fun withoutLyrics(): PunchPayload = copy(isTrack = false, lyrics = "")

    fun toMap(): Map<String, Any?> = linkedMapOf(
        "isTrack" to isTrack,
        "isRolling" to isRolling,
        "usesBuiltinCaption" to usesBuiltinCaption,
        "paletteIndex" to paletteIndex,
        "frequencyMhz" to frequencyMhz,
        "bpm" to bpm,
        "builtinStationIdx" to builtinStationIdx,
        "seed" to (seed and 0xFFFFFFFFL),
        "title" to title,
        "stationName" to stationName,
        "caption" to caption,
        "lyrics" to lyrics,
    )

    companion object {
        private fun asExactInt(raw: Any?): Int? = when (raw) {
            is Byte, is Short, is Int -> (raw as Number).toInt()
            is Long -> if (raw in Int.MIN_VALUE.toLong()..Int.MAX_VALUE.toLong()) raw.toInt() else null
            else -> null
        }

        private fun asUint32Long(raw: Any?): Long? = when (raw) {
            is Byte, is Short, is Int, is Long -> {
                val value = (raw as Number).toLong()
                if (value in 0L..0xFFFFFFFFL) value else null
            }
            else -> null
        }

        private fun asFiniteDouble(raw: Any?): Double? = when (raw) {
            is Number -> raw.toDouble().takeIf { it.isFinite() }
            else -> null
        }

        /** Safely parses a platform-channel map into a [PunchPayload], or `null` if invalid. */
        fun fromMap(raw: Map<*, *>): PunchPayload? {
            val isTrack = raw["isTrack"] as? Boolean ?: return null
            val isRolling = raw["isRolling"] as? Boolean ?: return null
            val usesBuiltinCaption = raw["usesBuiltinCaption"] as? Boolean ?: return null
            val paletteIndex = asExactInt(raw["paletteIndex"]) ?: return null
            val frequencyMhz = asFiniteDouble(raw["frequencyMhz"]) ?: return null
            val bpm = asExactInt(raw["bpm"]) ?: return null
            val builtinStationIdx = asExactInt(raw["builtinStationIdx"]) ?: return null
            val seed = asUint32Long(raw["seed"]) ?: return null
            val title = raw["title"] as? String ?: return null
            val stationName = raw["stationName"] as? String ?: return null
            val caption = raw["caption"] as? String ?: return null
            val lyrics = raw["lyrics"] as? String ?: return null
            return PunchPayload(
                isTrack = isTrack,
                isRolling = isRolling,
                usesBuiltinCaption = usesBuiltinCaption,
                paletteIndex = paletteIndex,
                frequencyMhz = frequencyMhz,
                bpm = bpm,
                builtinStationIdx = builtinStationIdx,
                seed = seed,
                title = title,
                stationName = stationName,
                caption = caption,
                lyrics = lyrics,
            )
        }
    }
}

class PunchMatrix(
    val tier: PunchTier,
    val bits: ByteArray,
    val payloadBytes: Int,
    val isDeflated: Boolean,
) {
    fun bitAt(x: Int, y: Int): Int = bits[y * tier.cols + x].toInt() and 1
}

/** Categorizes why a [PunchPayload] could not be encoded into `Punch Matrix v1`. */
enum class PunchExceedReason {
    FIELD_TOO_LONG,
    COMPRESSED_TOO_LARGE,
}

class PunchCapacityExceededException(
    val requiredBytes: Int,
    val maxBytes: Int,
    val reason: PunchExceedReason = PunchExceedReason.COMPRESSED_TOO_LARGE,
    val fieldName: String? = null,
) : RuntimeException(
    "PunchCapacityExceeded(reason=$reason, field=$fieldName, required=$requiredBytes, max=$maxBytes)",
)

class PunchDecodeException(val reason: String) : RuntimeException("PunchDecodeException($reason)")

/**
 * Pure-JVM implementation of the Bellbird `Punch Matrix v1` codec.
 * Byte-for-byte compatible with Dart `BraunPunchCodec`.
 */
object BraunPunchCodec {
    const val MAGIC_0 = 0xBB
    const val MAGIC_1 = 0x51
    const val HEADER_SIZE = 8
    const val FRAME_HEADER_SIZE = 7
    const val MAX_DECOMPRESSED_BYTES = 8192
    const val CUSTOM_STATION_IDX = 255
    const val MAX_BUILTIN_STATION_IDX = 6
    const val MAX_PALETTE_INDEX = 4

    const val MAX_TITLE_CHARS = 80
    const val MAX_STATION_NAME_CHARS = 40
    const val MAX_CAPTION_CHARS = 512
    const val MAX_LYRICS_CHARS = 2048

    private const val FLAG_IS_TRACK = 0x80
    private const val FLAG_IS_ROLLING = 0x40
    private const val FLAG_USES_BUILTIN_CAPTION = 0x20
    private const val FLAG_IS_DEFLATED = 0x10
    private const val MASK_SEED_BASE = 0xBB51A347u

    fun encodePayloadMap(raw: Map<*, *>): Map<String, Any?> {
        val payload = PunchPayload.fromMap(raw)
            ?: return mapOf("ok" to false, "reason" to "invalidPayload")
        return try {
            val matrix = encode(payload)
            mapOf(
                "ok" to true,
                "tierId" to matrix.tier.id,
                "bits" to matrix.bits,
                "payloadBytes" to matrix.payloadBytes,
                "isDeflated" to matrix.isDeflated,
            )
        } catch (e: PunchCapacityExceededException) {
            val canFitWithoutLyrics = payload.lyrics.isNotEmpty() &&
                runCatching { encode(payload.withoutLyrics()) }.isSuccess
            mapOf(
                "ok" to false,
                "reason" to if (e.reason == PunchExceedReason.FIELD_TOO_LONG) {
                    "fieldTooLong"
                } else {
                    "compressedTooLarge"
                },
                "fieldName" to e.fieldName,
                "requiredBytes" to e.requiredBytes,
                "maxBytes" to e.maxBytes,
                "canFitWithoutLyrics" to canFitWithoutLyrics,
            )
        } catch (_: PunchDecodeException) {
            mapOf("ok" to false, "reason" to "invalidPayload")
        } catch (_: IllegalArgumentException) {
            mapOf("ok" to false, "reason" to "invalidPayload")
        }
    }

    fun encode(payload: PunchPayload): PunchMatrix {
        val (packed, isDeflated) = serializePayload(payload)
        val tier = PunchTier.entries.firstOrNull { packed.size <= it.maxPayloadBytes }
            ?: throw PunchCapacityExceededException(
                packed.size,
                PunchTier.T2.maxPayloadBytes,
                reason = PunchExceedReason.COMPRESSED_TOO_LARGE,
            )
        val codeword = encodeFrameBytes(tier, packed)
        applyMask(codeword, tier.id)
        val bits = packCodewordToGrid(tier, codeword)
        return PunchMatrix(tier, bits, packed.size, isDeflated)
    }

    fun decodeGrid(tier: PunchTier, bits: ByteArray): PunchPayload {
        if (bits.size != tier.cols * tier.rows) throw PunchDecodeException("grid_size_mismatch")
        val codeword = unpackGridToCodeword(tier, bits)
        return decodeCodeword(tier, codeword)
    }

    fun decodeCodeword(tier: PunchTier, maskedCodeword: ByteArray): PunchPayload {
        if (maskedCodeword.size != tier.totalBytes) {
            throw PunchDecodeException("codeword_size_mismatch")
        }
        val codeword = maskedCodeword.copyOf()
        applyMask(codeword, tier.id)
        val frame = rsDecodeInterleaved(tier, codeword)
        if ((frame[0].toInt() and 0xFF) != MAGIC_0 || (frame[1].toInt() and 0xFF) != MAGIC_1) {
            throw PunchDecodeException("bad_magic")
        }
        if ((frame[2].toInt() and 0xFF) != tier.id) {
            throw PunchDecodeException("tier_mismatch")
        }
        val payloadLen = ((frame[3].toInt() and 0xFF) shl 8) or (frame[4].toInt() and 0xFF)
        if (payloadLen < HEADER_SIZE || payloadLen > tier.maxPayloadBytes) {
            throw PunchDecodeException("invalid_payload_length")
        }
        val storedCrc = ((frame[5].toInt() and 0xFF) shl 8) or (frame[6].toInt() and 0xFF)
        if (storedCrc != crc16Frame(frame, payloadLen)) {
            throw PunchDecodeException("crc_mismatch")
        }
        val payloadBytes = frame.copyOfRange(FRAME_HEADER_SIZE, FRAME_HEADER_SIZE + payloadLen)
        return deserializePayload(payloadBytes)
    }

    fun encodeFrameBytes(tier: PunchTier, payloadBytes: ByteArray): ByteArray {
        if (payloadBytes.size < HEADER_SIZE || payloadBytes.size > tier.maxPayloadBytes) {
            throw PunchCapacityExceededException(payloadBytes.size, tier.maxPayloadBytes)
        }
        val frame = ByteArray(tier.totalDataBytes)
        frame[0] = MAGIC_0.toByte()
        frame[1] = MAGIC_1.toByte()
        frame[2] = tier.id.toByte()
        frame[3] = ((payloadBytes.size ushr 8) and 0xFF).toByte()
        frame[4] = (payloadBytes.size and 0xFF).toByte()
        System.arraycopy(payloadBytes, 0, frame, FRAME_HEADER_SIZE, payloadBytes.size)
        val crc = crc16Frame(frame, payloadBytes.size)
        frame[5] = ((crc ushr 8) and 0xFF).toByte()
        frame[6] = (crc and 0xFF).toByte()
        return rsEncodeInterleaved(tier, frame)
    }

    fun serializePayloadBytes(payload: PunchPayload): ByteArray = serializePayload(payload).first

    private fun serializePayload(payload: PunchPayload): Pair<ByteArray, Boolean> {
        val freqOffset = ((payload.frequencyMhz.coerceIn(88.0, 108.0) - 88.0) * 10.0)
            .roundToInt()
            .coerceIn(0, 200)
        val bpmOffset = (payload.bpm.coerceIn(60, 160) - 60).coerceIn(0, 100)
        val paletteIdx = payload.paletteIndex.coerceIn(0, MAX_PALETTE_INDEX)
        val builtinIdx = if (payload.builtinStationIdx in 0..MAX_BUILTIN_STATION_IDX) {
            payload.builtinStationIdx
        } else {
            CUSTOM_STATION_IDX
        }
        if (payload.usesBuiltinCaption && builtinIdx !in 0..MAX_BUILTIN_STATION_IDX) {
            throw PunchDecodeException("contradictory_builtin_flag")
        }

        val title = cleanSingleLine(payload.title)
        val stationName = if (payload.usesBuiltinCaption) "" else cleanSingleLine(payload.stationName)
        val caption = if (payload.usesBuiltinCaption) "" else cleanSingleLine(payload.caption)
        val lyrics = cleanLyrics(payload.lyrics)

        if (title.length > MAX_TITLE_CHARS) {
            throw PunchCapacityExceededException(
                title.length,
                MAX_TITLE_CHARS,
                reason = PunchExceedReason.FIELD_TOO_LONG,
                fieldName = "title",
            )
        }
        if (stationName.length > MAX_STATION_NAME_CHARS) {
            throw PunchCapacityExceededException(
                stationName.length,
                MAX_STATION_NAME_CHARS,
                reason = PunchExceedReason.FIELD_TOO_LONG,
                fieldName = "stationName",
            )
        }
        if (caption.length > MAX_CAPTION_CHARS) {
            throw PunchCapacityExceededException(
                caption.length,
                MAX_CAPTION_CHARS,
                reason = PunchExceedReason.FIELD_TOO_LONG,
                fieldName = "caption",
            )
        }
        if (lyrics.length > MAX_LYRICS_CHARS) {
            throw PunchCapacityExceededException(
                lyrics.length,
                MAX_LYRICS_CHARS,
                reason = PunchExceedReason.FIELD_TOO_LONG,
                fieldName = "lyrics",
            )
        }

        val rawText = "$title\u0000$stationName\u0000$caption\u0000$lyrics".toByteArray(Charsets.UTF_8)
        if (rawText.size > MAX_DECOMPRESSED_BYTES) {
            throw PunchCapacityExceededException(
                rawText.size,
                MAX_DECOMPRESSED_BYTES,
                reason = PunchExceedReason.COMPRESSED_TOO_LARGE,
                fieldName = "payload",
            )
        }
        val deflated = deflateRaw(rawText)
        val useDeflate = deflated.size < rawText.size
        val body = if (useDeflate) deflated else rawText

        var flags = paletteIdx and 0x0F
        if (payload.isTrack) flags = flags or FLAG_IS_TRACK
        if (payload.isRolling) flags = flags or FLAG_IS_ROLLING
        if (payload.usesBuiltinCaption) flags = flags or FLAG_USES_BUILTIN_CAPTION
        if (useDeflate) flags = flags or FLAG_IS_DEFLATED

        val out = ByteArray(HEADER_SIZE + body.size)
        out[0] = flags.toByte()
        out[1] = freqOffset.toByte()
        out[2] = bpmOffset.toByte()
        out[3] = builtinIdx.toByte()
        val seed = payload.seed and 0xFFFFFFFFL
        out[4] = ((seed ushr 24) and 0xFFL).toByte()
        out[5] = ((seed ushr 16) and 0xFFL).toByte()
        out[6] = ((seed ushr 8) and 0xFFL).toByte()
        out[7] = (seed and 0xFFL).toByte()
        System.arraycopy(body, 0, out, HEADER_SIZE, body.size)
        return out to useDeflate
    }

    private fun deserializePayload(bytes: ByteArray): PunchPayload {
        if (bytes.size < HEADER_SIZE) throw PunchDecodeException("payload_too_short")
        val flags = bytes[0].toInt() and 0xFF
        val paletteIdx = flags and 0x0F
        if (paletteIdx > MAX_PALETTE_INDEX) throw PunchDecodeException("invalid_palette")
        val isTrack = (flags and FLAG_IS_TRACK) != 0
        val isRolling = (flags and FLAG_IS_ROLLING) != 0
        val usesBuiltinCaption = (flags and FLAG_USES_BUILTIN_CAPTION) != 0
        val isDeflated = (flags and FLAG_IS_DEFLATED) != 0

        val freqOffset = bytes[1].toInt() and 0xFF
        val bpmOffset = bytes[2].toInt() and 0xFF
        if (freqOffset > 200 || bpmOffset > 100) throw PunchDecodeException("header_out_of_range")
        val builtinIdx = bytes[3].toInt() and 0xFF
        if (builtinIdx > MAX_BUILTIN_STATION_IDX && builtinIdx != CUSTOM_STATION_IDX) {
            throw PunchDecodeException("invalid_station_index")
        }
        if (usesBuiltinCaption && builtinIdx !in 0..MAX_BUILTIN_STATION_IDX) {
            throw PunchDecodeException("contradictory_builtin_flag")
        }
        val seed = ((bytes[4].toLong() and 0xFFL) shl 24) or
            ((bytes[5].toLong() and 0xFFL) shl 16) or
            ((bytes[6].toLong() and 0xFFL) shl 8) or
            (bytes[7].toLong() and 0xFFL)

        val body = bytes.copyOfRange(HEADER_SIZE, bytes.size)
        val rawTextBytes = if (isDeflated) {
            inflateRawBounded(body, MAX_DECOMPRESSED_BYTES)
        } else {
            if (body.size > MAX_DECOMPRESSED_BYTES) throw PunchDecodeException("body_too_large")
            body
        }

        val text = try {
            val decoder = Charsets.UTF_8.newDecoder()
                .onMalformedInput(CodingErrorAction.REPORT)
                .onUnmappableCharacter(CodingErrorAction.REPORT)
            decoder.decode(java.nio.ByteBuffer.wrap(rawTextBytes)).toString()
        } catch (_: CharacterCodingException) {
            throw PunchDecodeException("invalid_utf8")
        }

        val parts = text.split('\u0000')
        if (parts.size != 4) throw PunchDecodeException("invalid_field_count")
        val title = cleanSingleLine(parts[0])
        val stationName = cleanSingleLine(parts[1])
        val caption = cleanSingleLine(parts[2])
        val lyrics = cleanLyrics(parts[3])
        if (title.length > MAX_TITLE_CHARS ||
            stationName.length > MAX_STATION_NAME_CHARS ||
            caption.length > MAX_CAPTION_CHARS ||
            lyrics.length > MAX_LYRICS_CHARS
        ) {
            throw PunchDecodeException("field_too_long")
        }
        val freqMhz = ((880 + freqOffset).toDouble() / 10.0)
        return PunchPayload(
            isTrack = isTrack,
            isRolling = isRolling,
            usesBuiltinCaption = usesBuiltinCaption,
            paletteIndex = paletteIdx,
            frequencyMhz = freqMhz,
            bpm = 60 + bpmOffset,
            builtinStationIdx = builtinIdx,
            seed = seed,
            title = title,
            stationName = stationName,
            caption = caption,
            lyrics = lyrics,
        )
    }

    private fun deflateRaw(input: ByteArray): ByteArray {
        val deflater = Deflater(Deflater.BEST_COMPRESSION, true)
        return try {
            deflater.setInput(input)
            deflater.finish()
            val out = ByteArrayOutputStream(input.size)
            val buf = ByteArray(256)
            while (!deflater.finished()) {
                val n = deflater.deflate(buf)
                if (n <= 0) break
                out.write(buf, 0, n)
            }
            out.toByteArray()
        } finally {
            deflater.end()
        }
    }

    private fun inflateRawBounded(input: ByteArray, maxBytes: Int): ByteArray {
        val inflater = Inflater(true)
        return try {
            inflater.setInput(input)
            val out = ByteArrayOutputStream(minOf(input.size * 2, maxBytes))
            val buf = ByteArray(256)
            var total = 0
            while (!inflater.finished()) {
                val n = inflater.inflate(buf)
                if (n > 0) {
                    total += n
                    if (total > maxBytes) throw PunchDecodeException("decompressed_too_large")
                    out.write(buf, 0, n)
                } else if (inflater.needsInput() || inflater.needsDictionary()) {
                    throw PunchDecodeException("inflate_truncated")
                }
            }
            if (inflater.remaining != 0) throw PunchDecodeException("inflate_trailing_bytes")
            out.toByteArray()
        } catch (e: PunchDecodeException) {
            throw e
        } catch (_: DataFormatException) {
            throw PunchDecodeException("inflate_failed")
        } finally {
            inflater.end()
        }
    }

    private val singleLineControlRe = Regex("[\\x00-\\x1F\\x7F]+")
    private val whitespaceRe = Regex("\\s+")
    private val lyricsControlRe = Regex("[\\x00-\\x09\\x0B-\\x1F\\x7F]+")

    private fun cleanSingleLine(input: String): String =
        input
            .replace(singleLineControlRe, " ")
            .replace(whitespaceRe, " ")
            .trim()

    private fun cleanLyrics(input: String): String =
        input
            .replace("\r\n", "\n")
            .replace("\r", "\n")
            .replace(lyricsControlRe, "")
            .trim()

    private fun crc16Frame(frame: ByteArray, payloadLen: Int): Int {
        var crc = 0xFFFF
        fun feed(b: Int) {
            crc = crc xor ((b and 0xFF) shl 8)
            repeat(8) {
                crc = if ((crc and 0x8000) != 0) {
                    ((crc shl 1) xor 0x1021) and 0xFFFF
                } else {
                    (crc shl 1) and 0xFFFF
                }
            }
        }
        for (i in 0 until 5) feed(frame[i].toInt())
        for (i in 0 until payloadLen) feed(frame[FRAME_HEADER_SIZE + i].toInt())
        return crc
    }

    internal fun applyMask(bytes: ByteArray, tierId: Int) {
        var state = MASK_SEED_BASE xor (tierId.toUInt() * 0x9E3779B9u)
        if (state == 0u) state = 0x6D2B79F5u
        for (i in bytes.indices) {
            state = state xor (state shl 13)
            state = state xor (state shr 17)
            state = state xor (state shl 5)
            bytes[i] = ((bytes[i].toInt() and 0xFF) xor (state.toInt() and 0xFF)).toByte()
        }
    }

    private fun packCodewordToGrid(tier: PunchTier, codeword: ByteArray): ByteArray {
        val bits = ByteArray(tier.cols * tier.rows)
        var bitIdx = 0
        val totalCodewordBits = codeword.size * 8
        for (y in 0 until tier.rows) {
            for (x in 0 until tier.cols) {
                if (tier.isAnchorCell(x, y)) continue
                bits[y * tier.cols + x] = if (bitIdx < totalCodewordBits) {
                    val b = codeword[bitIdx ushr 3].toInt() and 0xFF
                    ((b ushr (7 - (bitIdx and 7))) and 1).toByte()
                } else {
                    ((x + y) and 1).toByte()
                }
                bitIdx++
            }
        }
        return bits
    }

    private fun unpackGridToCodeword(tier: PunchTier, bits: ByteArray): ByteArray {
        val codeword = ByteArray(tier.totalBytes)
        var bitIdx = 0
        val totalCodewordBits = codeword.size * 8
        for (y in 0 until tier.rows) {
            for (x in 0 until tier.cols) {
                if (tier.isAnchorCell(x, y)) continue
                if (bitIdx >= totalCodewordBits) return codeword
                if ((bits[y * tier.cols + x].toInt() and 1) != 0) {
                    val byteIdx = bitIdx ushr 3
                    codeword[byteIdx] = ((codeword[byteIdx].toInt() and 0xFF) or (1 shl (7 - (bitIdx and 7)))).toByte()
                }
                bitIdx++
            }
        }
        return codeword
    }

    private fun blockDataLen(totalK: Int, numBlocks: Int, blockIdx: Int): Int =
        (totalK / numBlocks) + if (blockIdx < (totalK % numBlocks)) 1 else 0

    private fun rsEncodeInterleaved(tier: PunchTier, data: ByteArray): ByteArray {
        val bCount = tier.rsBlocks
        val ecc = tier.eccPerBlock
        val totalK = tier.totalDataBytes
        val out = ByteArray(tier.totalBytes)
        val parityBlocks = Array(bCount) { b ->
            val len = blockDataLen(totalK, bCount, b)
            val block = ByteArray(len) { i -> data[i * bCount + b] }
            Gf256Rs.encode(block, ecc)
        }
        System.arraycopy(data, 0, out, 0, totalK)
        var pos = totalK
        for (p in 0 until ecc) {
            for (b in 0 until bCount) {
                out[pos++] = parityBlocks[b][p]
            }
        }
        return out
    }

    private fun rsDecodeInterleaved(tier: PunchTier, codeword: ByteArray): ByteArray {
        val bCount = tier.rsBlocks
        val ecc = tier.eccPerBlock
        val totalK = tier.totalDataBytes
        val data = ByteArray(totalK)
        for (b in 0 until bCount) {
            val len = blockDataLen(totalK, bCount, b)
            val block = ByteArray(len + ecc)
            for (i in 0 until len) block[i] = codeword[i * bCount + b]
            for (p in 0 until ecc) block[len + p] = codeword[totalK + p * bCount + b]
            val corrected = Gf256Rs.decode(block, ecc)
                ?: throw PunchDecodeException("rs_uncorrectable")
            for (i in 0 until len) data[i * bCount + b] = corrected[i]
        }
        return data
    }
}

/** GF(256) Reed-Solomon codec with primitive polynomial `0x11D` (first consecutive root = 0). */
internal object Gf256Rs {
    private val exp = IntArray(512)
    private val log = IntArray(256)

    init {
        var x = 1
        for (i in 0 until 255) {
            exp[i] = x
            log[x] = i
            x = x shl 1
            if ((x and 0x100) != 0) x = x xor 0x11D
        }
        for (i in 255 until 512) exp[i] = exp[i - 255]
    }

    private fun mul(a: Int, b: Int): Int = if (a == 0 || b == 0) 0 else exp[log[a] + log[b]]

    private fun div(a: Int, b: Int): Int {
        if (a == 0) return 0
        require(b != 0) { "gf_div_by_zero" }
        return exp[(log[a] + 255 - log[b]) % 255]
    }

    private fun polyMul(p: IntArray, q: IntArray): IntArray {
        val out = IntArray(p.size + q.size - 1)
        for (j in q.indices) {
            for (i in p.indices) {
                out[i + j] = out[i + j] xor mul(p[i], q[j])
            }
        }
        return out
    }

    private fun polyScale(p: IntArray, x: Int): IntArray = IntArray(p.size) { mul(p[it], x) }

    private fun polyEval(p: IntArray, x: Int): Int {
        var y = p[0]
        for (i in 1 until p.size) y = mul(y, x) xor p[i]
        return y
    }

    private fun polyEvalLow(p: IntArray, x: Int): Int {
        var y = 0
        var xPow = 1
        for (c in p) {
            if (c != 0) y = y xor mul(c, xPow)
            xPow = mul(xPow, x)
        }
        return y
    }

    private fun polyAddLow(p: IntArray, q: IntArray): IntArray {
        val maxLen = maxOf(p.size, q.size)
        val out = IntArray(maxLen)
        for (i in p.indices) out[i] = p[i]
        for (i in q.indices) out[i] = out[i] xor q[i]
        return out
    }

    private fun generator(ecc: Int): IntArray {
        var g = intArrayOf(1)
        for (i in 0 until ecc) g = polyMul(g, intArrayOf(1, exp[i]))
        return g
    }

    fun encode(msg: ByteArray, ecc: Int): ByteArray {
        val gen = generator(ecc)
        val rem = IntArray(msg.size + ecc)
        for (i in msg.indices) rem[i] = msg[i].toInt() and 0xFF
        for (i in msg.indices) {
            val coef = rem[i]
            if (coef != 0) {
                for (j in 1 until gen.size) {
                    rem[i + j] = rem[i + j] xor mul(gen[j], coef)
                }
            }
        }
        return ByteArray(ecc) { rem[msg.size + it].toByte() }
    }

    fun decode(msgIn: ByteArray, ecc: Int): ByteArray? {
        val msg = IntArray(msgIn.size) { msgIn[it].toInt() and 0xFF }
        val synd = IntArray(ecc)
        var hasError = false
        for (i in 0 until ecc) {
            val s = polyEval(msg, exp[i])
            synd[i] = s
            if (s != 0) hasError = true
        }
        if (!hasError) return msgIn.copyOfRange(0, msgIn.size - ecc)

        // Berlekamp-Massey (low-degree-first: Lambda[0] == 1)
        var errLoc = intArrayOf(1)
        var oldLoc = intArrayOf(1)
        var l = 0
        for (n in 0 until ecc) {
            var delta = synd[n]
            var j = 1
            while (j <= l && j < errLoc.size) {
                if (errLoc[j] != 0 && synd[n - j] != 0) {
                    delta = delta xor mul(errLoc[j], synd[n - j])
                }
                j++
            }
            val shiftedOld = IntArray(oldLoc.size + 1)
            System.arraycopy(oldLoc, 0, shiftedOld, 1, oldLoc.size)
            oldLoc = shiftedOld
            if (delta != 0) {
                val term = polyScale(oldLoc, delta)
                if (2 * l <= n) {
                    oldLoc = polyScale(errLoc, div(1, delta))
                    l = n + 1 - l
                }
                errLoc = polyAddLow(errLoc, term)
            }
        }
        var top = errLoc.size - 1
        while (top > 0 && errLoc[top] == 0) top--
        errLoc = errLoc.copyOfRange(0, top + 1)
        val numErrors = errLoc.size - 1
        if (numErrors <= 0 || numErrors * 2 > ecc) return null

        // Chien search (degree d = len - 1 - pos, root = alpha^(-d))
        val errPos = mutableListOf<Int>()
        val len = msg.size
        for (pos in 0 until len) {
            val d = (len - 1 - pos) % 255
            val xInv = exp[(255 - d) % 255]
            if (polyEvalLow(errLoc, xInv) == 0) errPos.add(pos)
        }
        if (errPos.size != numErrors) return null

        // Error evaluator Omega(z) = S(z) * Lambda(z) mod z^ecc (low-degree-first)
        val omega = IntArray(ecc)
        for (i in 0 until ecc) {
            val si = synd[i]
            if (si == 0) continue
            var j = 0
            while (j < errLoc.size && i + j < ecc) {
                if (errLoc[j] != 0) omega[i + j] = omega[i + j] xor mul(si, errLoc[j])
                j++
            }
        }

        // Formal derivative Lambda'(z) in GF(2^m)
        val errLocPrime = IntArray(if (errLoc.size > 1) errLoc.size - 1 else 1)
        var i = 1
        while (i < errLoc.size) {
            errLocPrime[i - 1] = errLoc[i]
            i += 2
        }

        // Forney algorithm (FCR = 0)
        for (pos in errPos) {
            val d = (len - 1 - pos) % 255
            val x = exp[d]
            val xInv = exp[(255 - d) % 255]
            val denom = polyEvalLow(errLocPrime, xInv)
            if (denom == 0) return null
            val y = polyEvalLow(omega, xInv)
            val mag = div(mul(x, y), denom)
            msg[pos] = msg[pos] xor mag
        }

        for (k in 0 until ecc) {
            if (polyEval(msg, exp[k]) != 0) return null
        }
        return ByteArray(len - ecc) { msg[it].toByte() }
    }
}
