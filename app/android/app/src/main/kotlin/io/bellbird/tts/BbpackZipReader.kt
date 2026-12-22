package io.bellbird.tts

import java.io.Closeable
import java.io.File
import java.io.IOException
import java.io.InputStream
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.charset.CharacterCodingException
import java.nio.charset.CodingErrorAction
import java.nio.charset.StandardCharsets
import java.util.zip.CRC32
import java.util.zip.DataFormatException
import java.util.zip.Inflater

internal class BbpackZipException(
    val code: String,
    message: String = code,
    cause: Throwable? = null,
) : IOException(message, cause)

internal class BbpackZipEntry(
    val name: String,
    val nameBytes: ByteArray,
    val method: Int,
    val crc32: Long,
    val compressedSize: Long,
    val uncompressedSize: Long,
    val localHeaderOffset: Long,
) {
    val isDirectory: Boolean
        get() = name.endsWith("/")
}

/**
 * Pure-Kotlin, zero-dependency 64-bit ZIP/ZIP64 reader built directly on [RandomAccessFile].
 *
 * Avoids Android ART `java.util.zip.ZipFile` bugs on archives exceeding 4 GiB where
 * `EOCD32.cdOffset == 0xFFFFFFFF` and CEN entries carry ZIP64 (`0x0001`) extended offsets/sizes.
 */
internal class BbpackZipReader private constructor(
    private val raf: RandomAccessFile,
    val cdOffset: Long,
    val entries: List<BbpackZipEntry>,
) : Closeable {

    private val rafLock = Any()
    @Volatile
    private var closed = false

    companion object {
        const val METHOD_STORED = 0
        const val METHOD_DEFLATED = 8

        private const val SIG_LFH = 0x04034b50L
        private const val SIG_CEN = 0x02014b50L
        private const val SIG_EOCD = 0x06054b50L
        private const val SIG_ZIP64_EOCD = 0x06064b50L
        private const val SIG_ZIP64_LOCATOR = 0x07064b50L

        private const val EOCD_MIN_BYTES = 22
        private const val EOCD_MAX_SEARCH_BYTES = 65_557L
        private const val ZIP64_LOCATOR_BYTES = 20
        private const val ZIP64_EOCD_FIXED_BYTES = 56
        private const val ZIP64_MIN_RECORD_SIZE = 44L
        private const val CEN_FIXED_BYTES = 46
        private const val LFH_FIXED_BYTES = 30
        private const val EXTRA_ZIP64_ID = 0x0001

        private const val FLAG_ENCRYPTED = 0x0001
        private const val UNIX_FILE_TYPE_MASK = 0xF000
        private const val UNIX_FILE_TYPE_REGULAR = 0x8000

        private const val UINT16_MAX = 0xFFFF
        private const val UINT32_MAX = 0xFFFFFFFFL

        private const val INFLATE_INPUT_BUFFER_BYTES = 8192

        private sealed class ParseResult {
            data class Ok(val cdOffset: Long, val entries: List<BbpackZipEntry>) : ParseResult()
            data class Err(val code: String) : ParseResult()
        }

        /**
         * Validates the ZIP/ZIP64 Central Directory using the exact same parser as [open].
         * Returns `null` when valid, or an error code (`SYMLINK_REJECTED`, `TOO_MANY_ENTRIES`,
         * `INVALID_ARCHIVE`).
         */
        fun validateCentralDirectory(
            zipFile: File,
            maxEntries: Int = BbpackInstaller.MAX_ZIP_ENTRIES,
            maxCdBytes: Long = BbpackInstaller.MAX_ZIP_CD_BYTES,
        ): String? = try {
            RandomAccessFile(zipFile, "r").use { raf ->
                when (val parsed = parseCentralDirectory(raf, maxEntries, maxCdBytes)) {
                    is ParseResult.Ok -> null
                    is ParseResult.Err -> parsed.code
                }
            }
        } catch (_: Exception) {
            "INVALID_ARCHIVE"
        }

        /**
         * Opens and validates a ZIP/ZIP64 archive from disk.
         * Throws [BbpackZipException] with the specific error code on any validation failure.
         */
        fun open(
            zipFile: File,
            maxEntries: Int = BbpackInstaller.MAX_ZIP_ENTRIES,
            maxCdBytes: Long = BbpackInstaller.MAX_ZIP_CD_BYTES,
        ): BbpackZipReader {
            val raf = try {
                RandomAccessFile(zipFile, "r")
            } catch (e: Exception) {
                throw BbpackZipException("INVALID_ARCHIVE", "Failed to open archive", e)
            }
            return try {
                when (val parsed = parseCentralDirectory(raf, maxEntries, maxCdBytes)) {
                    is ParseResult.Ok -> BbpackZipReader(raf, parsed.cdOffset, parsed.entries)
                    is ParseResult.Err -> {
                        runCatching { raf.close() }
                        throw BbpackZipException(parsed.code)
                    }
                }
            } catch (e: BbpackZipException) {
                runCatching { raf.close() }
                throw e
            } catch (e: Exception) {
                runCatching { raf.close() }
                throw BbpackZipException("INVALID_ARCHIVE", "Malformed archive", e)
            }
        }

        private fun parseCentralDirectory(
            raf: RandomAccessFile,
            maxEntries: Int,
            maxCdBytes: Long,
        ): ParseResult {
            val fileLen = raf.length()
            if (fileLen < EOCD_MIN_BYTES.toLong()) return ParseResult.Err("INVALID_ARCHIVE")
            val searchLen = minOf(fileLen, EOCD_MAX_SEARCH_BYTES).toInt()
            val tail = ByteArray(searchLen)
            raf.seek(fileLen - searchLen)
            raf.readFully(tail)

            var eocdRel = -1
            for (i in searchLen - EOCD_MIN_BYTES downTo 0) {
                if (readUInt32LE(tail, i) == SIG_EOCD) {
                    val commentLen = readUInt16LE(tail, i + 20)
                    if (i + EOCD_MIN_BYTES + commentLen == searchLen) {
                        eocdRel = i
                        break
                    }
                }
            }
            if (eocdRel < 0) return ParseResult.Err("INVALID_ARCHIVE")

            val diskNum = readUInt16LE(tail, eocdRel + 4)
            val cdStartDisk = readUInt16LE(tail, eocdRel + 6)
            val entriesOnDisk = readUInt16LE(tail, eocdRel + 8)
            val totalEntries32 = readUInt16LE(tail, eocdRel + 10)
            val cdSize32 = readUInt32LE(tail, eocdRel + 12)
            val cdOffset32 = readUInt32LE(tail, eocdRel + 16)
            val eocdAbs = (fileLen - searchLen) + eocdRel

            val hasZip64Sentinel =
                diskNum == UINT16_MAX ||
                    cdStartDisk == UINT16_MAX ||
                    entriesOnDisk == UINT16_MAX ||
                    totalEntries32 == UINT16_MAX ||
                    cdSize32 == UINT32_MAX ||
                    cdOffset32 == UINT32_MAX

            var hasZip64Locator = false
            val locBuf = ByteArray(ZIP64_LOCATOR_BYTES)
            if (eocdAbs >= ZIP64_LOCATOR_BYTES.toLong()) {
                raf.seek(eocdAbs - ZIP64_LOCATOR_BYTES.toLong())
                raf.readFully(locBuf)
                if (readUInt32LE(locBuf, 0) == SIG_ZIP64_LOCATOR) {
                    hasZip64Locator = true
                }
            }

            val totalEntries: Long
            val cdSize: Long
            val cdOffset: Long
            val cdLimitAbs: Long

            if (hasZip64Sentinel || hasZip64Locator) {
                if (!hasZip64Locator) return ParseResult.Err("INVALID_ARCHIVE")
                val locDisk = readUInt32LE(locBuf, 4)
                val z64Offset = readUInt64LE(locBuf, 8)
                val totalDisks = readUInt32LE(locBuf, 16)
                if (locDisk != 0L || totalDisks != 1L) return ParseResult.Err("INVALID_ARCHIVE")
                val locStartAbs = eocdAbs - ZIP64_LOCATOR_BYTES.toLong()
                if (z64Offset < 0L || locStartAbs < ZIP64_EOCD_FIXED_BYTES.toLong() ||
                    z64Offset > locStartAbs - ZIP64_EOCD_FIXED_BYTES.toLong()
                ) {
                    return ParseResult.Err("INVALID_ARCHIVE")
                }

                val z64Buf = ByteArray(ZIP64_EOCD_FIXED_BYTES)
                raf.seek(z64Offset)
                raf.readFully(z64Buf)
                if (readUInt32LE(z64Buf, 0) != SIG_ZIP64_EOCD) return ParseResult.Err("INVALID_ARCHIVE")
                val recordSize = readUInt64LE(z64Buf, 4)
                if (recordSize < ZIP64_MIN_RECORD_SIZE ||
                    recordSize > locStartAbs - z64Offset - 12L
                ) {
                    return ParseResult.Err("INVALID_ARCHIVE")
                }
                val z64Disk = readUInt32LE(z64Buf, 16)
                val z64CdDisk = readUInt32LE(z64Buf, 20)
                val z64EntriesOnDisk = readUInt64LE(z64Buf, 24)
                val z64TotalEntries = readUInt64LE(z64Buf, 32)
                val z64CdSize = readUInt64LE(z64Buf, 40)
                val z64CdOffset = readUInt64LE(z64Buf, 48)
                if (z64Disk != 0L || z64CdDisk != 0L || z64EntriesOnDisk != z64TotalEntries) {
                    return ParseResult.Err("INVALID_ARCHIVE")
                }
                if (z64TotalEntries < 0L || z64CdSize < 0L || z64CdOffset < 0L) {
                    return ParseResult.Err("INVALID_ARCHIVE")
                }
                totalEntries = z64TotalEntries
                cdSize = z64CdSize
                cdOffset = z64CdOffset
                cdLimitAbs = z64Offset
            } else {
                if (diskNum != 0 || cdStartDisk != 0 || entriesOnDisk != totalEntries32) {
                    return ParseResult.Err("INVALID_ARCHIVE")
                }
                totalEntries = totalEntries32.toLong()
                cdSize = cdSize32
                cdOffset = cdOffset32
                cdLimitAbs = eocdAbs
            }

            if (totalEntries > maxEntries.toLong()) return ParseResult.Err("TOO_MANY_ENTRIES")
            if (cdSize > maxCdBytes) return ParseResult.Err("INVALID_ARCHIVE")
            if (cdOffset > cdLimitAbs || cdSize > cdLimitAbs - cdOffset) {
                return ParseResult.Err("INVALID_ARCHIVE")
            }

            val cdEnd = cdOffset + cdSize
            val hdr = ByteArray(CEN_FIXED_BYTES)
            val entries = ArrayList<BbpackZipEntry>(totalEntries.toInt())
            val utf8Decoder = StandardCharsets.UTF_8.newDecoder()
                .onMalformedInput(CodingErrorAction.REPORT)
                .onUnmappableCharacter(CodingErrorAction.REPORT)

            var pos = cdOffset
            var seen = 0L
            while (seen < totalEntries) {
                if (cdEnd - pos < CEN_FIXED_BYTES.toLong()) return ParseResult.Err("INVALID_ARCHIVE")
                raf.seek(pos)
                raf.readFully(hdr)
                if (readUInt32LE(hdr, 0) != SIG_CEN) return ParseResult.Err("INVALID_ARCHIVE")

                val flags = readUInt16LE(hdr, 8)
                val method = readUInt16LE(hdr, 10)
                val crc32 = readUInt32LE(hdr, 16)
                val compressedSize32 = readUInt32LE(hdr, 20)
                val uncompressedSize32 = readUInt32LE(hdr, 24)
                val nameLen = readUInt16LE(hdr, 28)
                val extraLen = readUInt16LE(hdr, 30)
                val commentLen = readUInt16LE(hdr, 32)
                val diskStart16 = readUInt16LE(hdr, 34)
                val externalAttr = readUInt32LE(hdr, 38)
                val localHeaderOffset32 = readUInt32LE(hdr, 42)

                // Preserve exact error code priority: reject symlink/non-regular Unix entries first.
                val unixMode = (externalAttr ushr 16).toInt()
                val fileType = unixMode and UNIX_FILE_TYPE_MASK
                if (fileType != 0 && fileType != UNIX_FILE_TYPE_REGULAR) {
                    return ParseResult.Err("SYMLINK_REJECTED")
                }

                val nextPos = pos + CEN_FIXED_BYTES.toLong() + nameLen + extraLen + commentLen
                if (nextPos <= pos || nextPos > cdEnd) return ParseResult.Err("INVALID_ARCHIVE")
                if ((flags and FLAG_ENCRYPTED) != 0) return ParseResult.Err("INVALID_ARCHIVE")
                if (method != METHOD_STORED && method != METHOD_DEFLATED) {
                    return ParseResult.Err("INVALID_ARCHIVE")
                }

                val nameBytes = ByteArray(nameLen)
                if (nameLen > 0) raf.readFully(nameBytes)
                val extraBytes = ByteArray(extraLen)
                if (extraLen > 0) raf.readFully(extraBytes)

                val name = try {
                    utf8Decoder.reset()
                    utf8Decoder.decode(ByteBuffer.wrap(nameBytes)).toString()
                } catch (_: CharacterCodingException) {
                    return ParseResult.Err("INVALID_ARCHIVE")
                }

                val resolved = resolveZip64CenFields(
                    extraBytes = extraBytes,
                    uncompressedSize32 = uncompressedSize32,
                    compressedSize32 = compressedSize32,
                    localHeaderOffset32 = localHeaderOffset32,
                    diskStart16 = diskStart16,
                ) ?: return ParseResult.Err("INVALID_ARCHIVE")

                if (resolved.diskStart != 0L) return ParseResult.Err("INVALID_ARCHIVE")
                if (method == METHOD_STORED && resolved.compressedSize != resolved.uncompressedSize) {
                    return ParseResult.Err("INVALID_ARCHIVE")
                }

                entries.add(
                    BbpackZipEntry(
                        name = name,
                        nameBytes = nameBytes,
                        method = method,
                        crc32 = crc32,
                        compressedSize = resolved.compressedSize,
                        uncompressedSize = resolved.uncompressedSize,
                        localHeaderOffset = resolved.localHeaderOffset,
                    ),
                )
                pos = nextPos
                seen += 1L
            }

            if (pos != cdEnd || seen != totalEntries) {
                return ParseResult.Err("INVALID_ARCHIVE")
            }
            return ParseResult.Ok(cdOffset, entries)
        }

        private data class Zip64CenFields(
            val uncompressedSize: Long,
            val compressedSize: Long,
            val localHeaderOffset: Long,
            val diskStart: Long,
        )

        /**
         * Parses PKWARE APPNOTE §4.5.3 ZIP64 Extended Information Extra Field (`0x0001`).
         * Returns `null` on malformed TLV bounds, duplicate `0x0001` blocks, missing/truncated
         * required 64-bit fields, or negative signed-Long overflow values.
         */
        private fun resolveZip64CenFields(
            extraBytes: ByteArray,
            uncompressedSize32: Long,
            compressedSize32: Long,
            localHeaderOffset32: Long,
            diskStart16: Int,
        ): Zip64CenFields? {
            var z64Found = false
            var z64DataOff = 0
            var z64DataSize = 0
            var off = 0
            while (off < extraBytes.size) {
                if (extraBytes.size - off < 4) return null
                val headerId = readUInt16LE(extraBytes, off)
                val dataSize = readUInt16LE(extraBytes, off + 2)
                off += 4
                if (dataSize > extraBytes.size - off) return null
                if (headerId == EXTRA_ZIP64_ID) {
                    if (z64Found) return null
                    z64Found = true
                    z64DataOff = off
                    z64DataSize = dataSize
                }
                off += dataSize
            }

            val needUncomp = uncompressedSize32 == UINT32_MAX
            val needComp = compressedSize32 == UINT32_MAX
            val needOffset = localHeaderOffset32 == UINT32_MAX
            val needDisk = diskStart16 == UINT16_MAX
            val requiredBytes =
                (if (needUncomp) 8 else 0) +
                    (if (needComp) 8 else 0) +
                    (if (needOffset) 8 else 0) +
                    (if (needDisk) 4 else 0)

            var uncompressedSize = uncompressedSize32
            var compressedSize = compressedSize32
            var localHeaderOffset = localHeaderOffset32
            var diskStart = diskStart16.toLong()

            if (requiredBytes > 0) {
                if (!z64Found || z64DataSize < requiredBytes) return null
                var p = z64DataOff
                if (needUncomp) {
                    uncompressedSize = readUInt64LE(extraBytes, p)
                    p += 8
                }
                if (needComp) {
                    compressedSize = readUInt64LE(extraBytes, p)
                    p += 8
                }
                if (needOffset) {
                    localHeaderOffset = readUInt64LE(extraBytes, p)
                    p += 8
                }
                if (needDisk) {
                    diskStart = readUInt32LE(extraBytes, p)
                }
                if (uncompressedSize < 0L || compressedSize < 0L || localHeaderOffset < 0L) {
                    return null
                }
            }
            return Zip64CenFields(
                uncompressedSize = uncompressedSize,
                compressedSize = compressedSize,
                localHeaderOffset = localHeaderOffset,
                diskStart = diskStart,
            )
        }

        private fun readUInt16LE(buf: ByteArray, offset: Int): Int =
            (buf[offset].toInt() and 0xFF) or ((buf[offset + 1].toInt() and 0xFF) shl 8)

        private fun readUInt32LE(buf: ByteArray, offset: Int): Long =
            ByteBuffer.wrap(buf, offset, 4).order(ByteOrder.LITTLE_ENDIAN).int.toLong() and UINT32_MAX

        private fun readUInt64LE(buf: ByteArray, offset: Int): Long {
            var result = 0L
            for (i in 0 until 8) {
                result = result or ((buf[offset + i].toLong() and 0xFFL) shl (8 * i))
            }
            return result
        }
    }

    /**
     * Opens a verified, bounded [InputStream] for [entry].
     *
     * Validates the Local File Header against CEN (`method`, non-encrypted, exact `nameBytes`),
     * guarantees `dataOffset + compressedSize <= cdOffset` with overflow-safe arithmetic, and
     * enforces exact uncompressed length and IEEE CRC32 at EOF.
     */
    fun openEntryStream(entry: BbpackZipEntry): InputStream {
        if (closed) throw IOException("ZIP archive is closed")
        val lfhOff = entry.localHeaderOffset
        if (lfhOff < 0L || cdOffset < LFH_FIXED_BYTES.toLong() || lfhOff > cdOffset - LFH_FIXED_BYTES.toLong()) {
            throw BbpackZipException("INVALID_ARCHIVE", "Local file header out of bounds")
        }
        val lfh = ByteArray(LFH_FIXED_BYTES)
        val lfhNameBytes: ByteArray
        val dataOffset: Long
        synchronized(rafLock) {
            if (closed) throw IOException("ZIP archive is closed")
            raf.seek(lfhOff)
            raf.readFully(lfh)
            if (readUInt32LE(lfh, 0) != SIG_LFH) {
                throw BbpackZipException("INVALID_ARCHIVE", "Invalid local file header signature")
            }
            val lfhFlags = readUInt16LE(lfh, 6)
            val lfhMethod = readUInt16LE(lfh, 8)
            val lfhNameLen = readUInt16LE(lfh, 26)
            val lfhExtraLen = readUInt16LE(lfh, 28)

            if ((lfhFlags and FLAG_ENCRYPTED) != 0) {
                throw BbpackZipException("INVALID_ARCHIVE", "Encrypted local file header")
            }
            if (lfhMethod != entry.method) {
                throw BbpackZipException("INVALID_ARCHIVE", "LFH/CEN compression method mismatch")
            }
            if (lfhNameLen != entry.nameBytes.size) {
                throw BbpackZipException("INVALID_ARCHIVE", "LFH/CEN filename length mismatch")
            }
            val headerEnd = lfhOff + LFH_FIXED_BYTES.toLong()
            if (lfhNameLen.toLong() > cdOffset - headerEnd) {
                throw BbpackZipException("INVALID_ARCHIVE", "LFH filename overlaps Central Directory")
            }
            val afterName = headerEnd + lfhNameLen.toLong()
            if (lfhExtraLen.toLong() > cdOffset - afterName) {
                throw BbpackZipException("INVALID_ARCHIVE", "LFH extra field overlaps Central Directory")
            }
            dataOffset = afterName + lfhExtraLen.toLong()
            if (entry.compressedSize < 0L || entry.compressedSize > cdOffset - dataOffset) {
                throw BbpackZipException("INVALID_ARCHIVE", "Entry data overlaps Central Directory")
            }
            lfhNameBytes = ByteArray(lfhNameLen)
            if (lfhNameLen > 0) {
                raf.seek(headerEnd)
                raf.readFully(lfhNameBytes)
            }
        }
        if (!lfhNameBytes.contentEquals(entry.nameBytes)) {
            throw BbpackZipException("INVALID_ARCHIVE", "LFH/CEN filename mismatch")
        }

        val raw = BoundedRafInputStream(dataOffset, entry.compressedSize)
        return when (entry.method) {
            METHOD_STORED -> StoredEntryInputStream(raw, entry.uncompressedSize, entry.crc32)
            METHOD_DEFLATED -> DeflatedEntryInputStream(raw, entry.uncompressedSize, entry.crc32)
            else -> throw BbpackZipException("INVALID_ARCHIVE", "Unsupported compression method")
        }
    }

    override fun close() {
        synchronized(rafLock) {
            if (!closed) {
                closed = true
                raf.close()
            }
        }
    }

    private inner class BoundedRafInputStream(
        startOffset: Long,
        length: Long,
    ) : InputStream() {
        private var cursor = startOffset
        private var remaining = length
        private val singleByte = ByteArray(1)
        private var streamClosed = false

        override fun read(): Int {
            val n = read(singleByte, 0, 1)
            return if (n < 0) -1 else singleByte[0].toInt() and 0xFF
        }

        override fun read(b: ByteArray, off: Int, len: Int): Int {
            if (streamClosed) throw IOException("Stream is closed")
            if (off < 0 || len < 0 || len > b.size - off) throw IndexOutOfBoundsException()
            if (len == 0) return 0
            if (remaining <= 0L) return -1
            val toRead = minOf(len.toLong(), remaining).toInt()
            val n = synchronized(rafLock) {
                if (closed) throw IOException("ZIP archive is closed")
                raf.seek(cursor)
                raf.read(b, off, toRead)
            }
            if (n < 0) {
                throw BbpackZipException("INVALID_ARCHIVE", "Unexpected EOF in ZIP entry")
            }
            cursor += n.toLong()
            remaining -= n.toLong()
            return n
        }

        override fun close() {
            streamClosed = true
        }
    }

    private class StoredEntryInputStream(
        private val raw: InputStream,
        private val expectedSize: Long,
        private val expectedCrc: Long,
    ) : InputStream() {
        private val crc = CRC32()
        private var bytesRead = 0L
        private var verified = false
        private val singleByte = ByteArray(1)
        private var streamClosed = false

        override fun read(): Int {
            val n = read(singleByte, 0, 1)
            return if (n < 0) -1 else singleByte[0].toInt() and 0xFF
        }

        override fun read(b: ByteArray, off: Int, len: Int): Int {
            if (streamClosed) throw IOException("Stream is closed")
            if (off < 0 || len < 0 || len > b.size - off) throw IndexOutOfBoundsException()
            if (len == 0) return 0
            if (verified) return -1
            val n = raw.read(b, off, len)
            if (n < 0) {
                if (bytesRead != expectedSize) {
                    throw BbpackZipException("INVALID_ARCHIVE", "Stored entry size mismatch")
                }
                if (crc.value != expectedCrc) {
                    throw BbpackZipException("INVALID_ARCHIVE", "Stored entry CRC32 mismatch")
                }
                verified = true
                return -1
            }
            if (n.toLong() > expectedSize - bytesRead) {
                throw BbpackZipException("INVALID_ARCHIVE", "Stored entry exceeds declared size")
            }
            bytesRead += n.toLong()
            crc.update(b, off, n)
            return n
        }

        override fun close() {
            if (!streamClosed) {
                streamClosed = true
                raw.close()
            }
        }
    }

    private class DeflatedEntryInputStream(
        private val raw: InputStream,
        private val expectedSize: Long,
        private val expectedCrc: Long,
    ) : InputStream() {
        private val inflater = Inflater(true)
        private val inBuf = ByteArray(INFLATE_INPUT_BUFFER_BYTES)
        private val crc = CRC32()
        private var bytesRead = 0L
        private var finishedEof = false
        private val singleByte = ByteArray(1)
        private var streamClosed = false

        override fun read(): Int {
            val n = read(singleByte, 0, 1)
            return if (n < 0) -1 else singleByte[0].toInt() and 0xFF
        }

        override fun read(b: ByteArray, off: Int, len: Int): Int {
            if (streamClosed) throw IOException("Stream is closed")
            if (off < 0 || len < 0 || len > b.size - off) throw IndexOutOfBoundsException()
            if (len == 0) return 0
            if (finishedEof) return -1

            while (true) {
                val n = try {
                    inflater.inflate(b, off, len)
                } catch (e: DataFormatException) {
                    throw BbpackZipException("INVALID_ARCHIVE", "Corrupt deflate stream", e)
                }
                if (n > 0) {
                    if (n.toLong() > expectedSize - bytesRead) {
                        throw BbpackZipException(
                            "INVALID_ARCHIVE",
                            "ZIP entry exceeds declared uncompressed size",
                        )
                    }
                    bytesRead += n.toLong()
                    crc.update(b, off, n)
                    return n
                }
                if (inflater.finished()) {
                    if (bytesRead != expectedSize) {
                        throw BbpackZipException("INVALID_ARCHIVE", "Deflated entry size mismatch")
                    }
                    if (crc.value != expectedCrc) {
                        throw BbpackZipException("INVALID_ARCHIVE", "Deflated entry CRC32 mismatch")
                    }
                    finishedEof = true
                    return -1
                }
                if (inflater.needsDictionary()) {
                    throw BbpackZipException("INVALID_ARCHIVE", "Preset deflate dictionary not supported")
                }
                if (inflater.needsInput()) {
                    val readIn = raw.read(inBuf, 0, inBuf.size)
                    if (readIn < 0) {
                        throw BbpackZipException("INVALID_ARCHIVE", "Truncated deflate stream")
                    }
                    inflater.setInput(inBuf, 0, readIn)
                }
            }
        }

        override fun close() {
            if (!streamClosed) {
                streamClosed = true
                try {
                    inflater.end()
                } finally {
                    raw.close()
                }
            }
        }
    }
}
