package io.bellbird.tts

import io.bellbird.tts.channels.runUnifiedLocalImport
import io.bellbird.tts.packaging.ActiveDownloadTracker
import io.bellbird.tts.packaging.BbpackInstaller
import io.bellbird.tts.packaging.BbpackZipException
import io.bellbird.tts.packaging.BbpackZipReader
import io.bellbird.tts.packaging.Ed25519Verifier
import io.bellbird.tts.packaging.ModelDownloadManager
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.FileOutputStream
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.charset.StandardCharsets
import java.util.concurrent.atomic.AtomicReference
import java.util.zip.CRC32
import java.util.zip.Deflater
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

class BbpackZipReaderTest {

    @get:Rule
    val tempFolder = TemporaryFolder()

    companion object {
        private const val TEST_PUB_HEX =
            "45e75ae2824b100b5dad308bfa1eecd58762dd9720078b76ea8479cf0b9651c7"
        private const val FP_HEX = "0123456789abcdef0123456789abcdef"
        private const val ACCEL_MANIFEST_JSON =
            """{"backend_id":"qnn","files":{"graph.bin":"94378cdf12c85037b85066cc402f0a0889ea7479da0caad07c06ad008aa7c7a8"},"schema_version":1}"""
        private const val M1_JSON =
            """{"accelBackend":"qnn","files":{"accel/qnn/accel_bundle_manifest.json":"d62bbac362a02fb5262144a5aec444e67a5305a16cba204c02f2e7463e687811","accel/qnn/graph.bin":"94378cdf12c85037b85066cc402f0a0889ea7479da0caad07c06ad008aa7c7a8","model.qtts":"4e1dd8e74605191ef96a5d078bb97a8b93f422da0c0e6d94fde2a99b72ecdc78"},"minAppVersionCode":10,"modelFile":"model.qtts","modelFp":"0123456789abcdef0123456789abcdef","modelId":"voxcpm2","packId":"voxcpm2-v4-v79","packSchemaVersion":1,"packVersion":"model-v4","qnnSdkVersion":"2.48.40","targetArch":"v79"}"""
        private const val SIG1_HEX =
            "c0e1dc1549734b41f84ac70d3b37e31d8aad8244da3a18d5f2bdc5ebedd4826223ee8f75ec090a5cca5ea33265cf313f20824c0c16a6b276e89a3fb300570407"
        private val TRUSTED_KEYS = Ed25519Verifier.parseTrustedPublicKeys(TEST_PUB_HEX)

        private const val OFFSET_OVER_2G = 2_200_000_000L
        private const val OFFSET_OVER_2G_B = 2_300_000_000L
        private const val OFFSET_OVER_4G = 4_300_000_000L
        private const val OFFSET_OVER_4G_B = 4_400_000_000L
        private const val UINT32_MAX = 0xFFFFFFFFL
    }

    private data class RawEntrySpec(
        val name: String,
        val nameBytes: ByteArray = name.toByteArray(StandardCharsets.UTF_8),
        val uncompressed: ByteArray,
        val method: Int,
        val offset: Long,
        val flags: Int = 0,
        val lfhFlags: Int = flags,
        val lfhMethod: Int = method,
        val lfhNameBytes: ByteArray = nameBytes,
        val lfhExtraBytes: ByteArray = ByteArray(0),
        val lfhCrcOverride: Long? = null,
        val lfhCompSizeOverride: Long? = null,
        val lfhUncompSizeOverride: Long? = null,
        val dataDescriptorBytes: ByteArray? = null,
        val cenExternalAttr: Int = (0x81A4 shl 16), // regular file 0644
        val cenDiskStart16: Int = 0,
        val cenCrcOverride: Long? = null,
        val cenCompressedSizeOverride: Long? = null,
        val cenUncompressedSizeOverride: Long? = null,
        val compressedPayloadOverride: ByteArray? = null,
        val cenExtraOverride: ByteArray? = null,
        val forceZip64OffsetField: Boolean = false,
    )

    private fun crc32Of(bytes: ByteArray): Long {
        val c = CRC32()
        c.update(bytes)
        return c.value
    }

    private fun deflateRaw(bytes: ByteArray): ByteArray {
        val deflater = Deflater(Deflater.DEFAULT_COMPRESSION, true)
        try {
            deflater.setInput(bytes)
            deflater.finish()
            val out = ByteArrayOutputStream()
            val buf = ByteArray(4096)
            while (!deflater.finished()) {
                val n = deflater.deflate(buf)
                if (n > 0) out.write(buf, 0, n)
            }
            return out.toByteArray()
        } finally {
            deflater.end()
        }
    }

    private fun qttsBytes(
        fpHex: String = FP_HEX,
        body: ByteArray = "qtts-test-payload".toByteArray(StandardCharsets.UTF_8),
    ): ByteArray {
        val hdr = ByteArray(128)
        "QTTS0001".toByteArray(StandardCharsets.US_ASCII).copyInto(hdr, 0)
        hdr[8] = 1
        Ed25519Verifier.hexToBytes(fpHex).copyInto(hdr, 16)
        return hdr + body
    }

    private fun buildSparseArchive(
        target: File,
        specs: List<RawEntrySpec>,
        cdOffsetOverride: Long? = null,
        forceZip64Eocd: Boolean = false,
        locDisk: Int = 0,
        locTotalDisks: Int = 1,
        z64Disk: Int = 0,
        z64CdDisk: Int = 0,
        eocdDisk: Int = 0,
        eocdCdDisk: Int = 0,
    ): File {
        RandomAccessFile(target, "rw").use { raf ->
            raf.setLength(0L)
            data class WrittenEntry(
                val spec: RawEntrySpec,
                val lfhOffset: Long,
                val crc: Long,
                val compSize: Long,
                val uncompSize: Long,
            )

            val written = mutableListOf<WrittenEntry>()
            var maxEnd = 0L
            for (spec in specs) {
                val compressed = spec.compressedPayloadOverride ?: when (spec.method) {
                    BbpackZipReader.METHOD_STORED -> spec.uncompressed
                    BbpackZipReader.METHOD_DEFLATED -> deflateRaw(spec.uncompressed)
                    else -> spec.uncompressed
                }
                val crc = spec.cenCrcOverride ?: crc32Of(spec.uncompressed)
                val compSize = spec.cenCompressedSizeOverride ?: compressed.size.toLong()
                val uncompSize = spec.cenUncompressedSizeOverride ?: spec.uncompressed.size.toLong()

                val lfhCrc = spec.lfhCrcOverride ?: if ((spec.lfhFlags and 0x0008) != 0) 0L else crc
                val lfhComp = spec.lfhCompSizeOverride ?: if ((spec.lfhFlags and 0x0008) != 0) 0L else compSize
                val lfhUncomp = spec.lfhUncompSizeOverride ?: if ((spec.lfhFlags and 0x0008) != 0) 0L else uncompSize
                val lfh = ByteBuffer.allocate(30).order(ByteOrder.LITTLE_ENDIAN)
                    .putInt(0x04034b50)
                    .putShort(45)
                    .putShort(spec.lfhFlags.toShort())
                    .putShort(spec.lfhMethod.toShort())
                    .putShort(0)
                    .putShort(0)
                    .putInt((lfhCrc and 0xFFFFFFFFL).toInt())
                    .putInt((if (lfhComp >= UINT32_MAX) UINT32_MAX else lfhComp).toInt())
                    .putInt((if (lfhUncomp >= UINT32_MAX) UINT32_MAX else lfhUncomp).toInt())
                    .putShort(spec.lfhNameBytes.size.toShort())
                    .putShort(spec.lfhExtraBytes.size.toShort())
                    .array()
                raf.seek(spec.offset)
                raf.write(lfh)
                raf.write(spec.lfhNameBytes)
                raf.write(spec.lfhExtraBytes)
                raf.write(compressed)
                if (spec.dataDescriptorBytes != null) {
                    raf.write(spec.dataDescriptorBytes)
                }
                val end = raf.filePointer
                if (end > maxEnd) maxEnd = end
                written.add(WrittenEntry(spec, spec.offset, crc, compSize, uncompSize))
            }

            val cdOffset = cdOffsetOverride ?: maxEnd
            val cdOut = ByteArrayOutputStream()
            for (w in written) {
                val spec = w.spec
                val needUncomp = w.uncompSize >= UINT32_MAX
                val needComp = w.compSize >= UINT32_MAX
                val needOffset = w.lfhOffset >= UINT32_MAX || spec.forceZip64OffsetField
                val needDisk = spec.cenDiskStart16 == 0xFFFF

                val extra = spec.cenExtraOverride ?: run {
                    val dataSize =
                        (if (needUncomp) 8 else 0) +
                            (if (needComp) 8 else 0) +
                            (if (needOffset) 8 else 0) +
                            (if (needDisk) 4 else 0)
                    if (dataSize == 0) {
                        ByteArray(0)
                    } else {
                        val bb = ByteBuffer.allocate(4 + dataSize).order(ByteOrder.LITTLE_ENDIAN)
                        bb.putShort(0x0001)
                        bb.putShort(dataSize.toShort())
                        if (needUncomp) bb.putLong(w.uncompSize)
                        if (needComp) bb.putLong(w.compSize)
                        if (needOffset) bb.putLong(w.lfhOffset)
                        if (needDisk) bb.putInt(0)
                        bb.array()
                    }
                }

                val cen = ByteBuffer.allocate(46).order(ByteOrder.LITTLE_ENDIAN)
                    .putInt(0x02014b50)
                    .putShort(0x032D) // Unix + version 4.5
                    .putShort(45)
                    .putShort(spec.flags.toShort())
                    .putShort(spec.method.toShort())
                    .putShort(0)
                    .putShort(0)
                    .putInt((w.crc and 0xFFFFFFFFL).toInt())
                    .putInt((if (needComp) UINT32_MAX else w.compSize).toInt())
                    .putInt((if (needUncomp) UINT32_MAX else w.uncompSize).toInt())
                    .putShort(spec.nameBytes.size.toShort())
                    .putShort(extra.size.toShort())
                    .putShort(0)
                    .putShort(spec.cenDiskStart16.toShort())
                    .putShort(0)
                    .putInt(spec.cenExternalAttr)
                    .putInt((if (needOffset) UINT32_MAX else w.lfhOffset).toInt())
                    .array()
                cdOut.write(cen)
                cdOut.write(spec.nameBytes)
                cdOut.write(extra)
            }
            val cdBytes = cdOut.toByteArray()
            raf.seek(cdOffset)
            raf.write(cdBytes)

            val needZ64 = forceZip64Eocd ||
                cdOffset >= UINT32_MAX ||
                cdBytes.size.toLong() >= UINT32_MAX ||
                written.size >= 0xFFFF
            if (needZ64) {
                val z64EocdOff = raf.filePointer
                val z64Eocd = ByteBuffer.allocate(56).order(ByteOrder.LITTLE_ENDIAN)
                    .putInt(0x06064b50)
                    .putLong(44L)
                    .putShort(45)
                    .putShort(45)
                    .putInt(z64Disk)
                    .putInt(z64CdDisk)
                    .putLong(written.size.toLong())
                    .putLong(written.size.toLong())
                    .putLong(cdBytes.size.toLong())
                    .putLong(cdOffset)
                    .array()
                raf.write(z64Eocd)
                val z64Loc = ByteBuffer.allocate(20).order(ByteOrder.LITTLE_ENDIAN)
                    .putInt(0x07064b50)
                    .putInt(locDisk)
                    .putLong(z64EocdOff)
                    .putInt(locTotalDisks)
                    .array()
                raf.write(z64Loc)
                val eocd = ByteBuffer.allocate(22).order(ByteOrder.LITTLE_ENDIAN)
                    .putInt(0x06054b50)
                    .putShort(eocdDisk.toShort())
                    .putShort(eocdCdDisk.toShort())
                    .putShort(0xFFFF.toShort())
                    .putShort(0xFFFF.toShort())
                    .putInt(0xFFFFFFFF.toInt())
                    .putInt(0xFFFFFFFF.toInt())
                    .putShort(0)
                    .array()
                raf.write(eocd)
            } else {
                val eocd = ByteBuffer.allocate(22).order(ByteOrder.LITTLE_ENDIAN)
                    .putInt(0x06054b50)
                    .putShort(eocdDisk.toShort())
                    .putShort(eocdCdDisk.toShort())
                    .putShort(written.size.toShort())
                    .putShort(written.size.toShort())
                    .putInt(cdBytes.size)
                    .putInt(cdOffset.toInt())
                    .putShort(0)
                    .array()
                raf.write(eocd)
            }
        }
        return target
    }

    private fun readAllBytes(reader: BbpackZipReader, name: String): ByteArray {
        val entry = reader.entries.first { it.name == name }
        return reader.openEntryStream(entry).use { it.readBytes() }
    }

    private fun assertZipCode(expectedCode: String, block: () -> Unit) {
        try {
            block()
            fail("Expected BbpackZipException($expectedCode)")
        } catch (e: BbpackZipException) {
            assertEquals(expectedCode, e.code)
        }
    }

    @Test
    fun standardStoredAndDeflatedRoundtrip() {
        val zip = tempFolder.newFile("standard.zip")
        val empty = ByteArray(0)
        val text = "Bellbird ZIP64 reader roundtrip check!".toByteArray(StandardCharsets.UTF_8)
        val binary = ByteArray(150_000) { i -> ((i * 31 + 7) and 0xFF).toByte() }

        ZipOutputStream(FileOutputStream(zip)).use { zos ->
            val storedEmpty = ZipEntry("empty.bin").apply {
                method = ZipEntry.STORED
                size = 0L
                compressedSize = 0L
                crc = 0L
            }
            zos.putNextEntry(storedEmpty)
            zos.closeEntry()

            val storedBin = ZipEntry("stored.bin").apply {
                method = ZipEntry.STORED
                size = binary.size.toLong()
                compressedSize = binary.size.toLong()
                crc = crc32Of(binary)
            }
            zos.putNextEntry(storedBin)
            zos.write(binary)
            zos.closeEntry()

            val defText = ZipEntry("note.txt").apply { method = ZipEntry.DEFLATED }
            zos.putNextEntry(defText)
            zos.write(text)
            zos.closeEntry()

            val defBin = ZipEntry("deflated.bin").apply { method = ZipEntry.DEFLATED }
            zos.putNextEntry(defBin)
            zos.write(binary)
            zos.closeEntry()

            val defEmpty = ZipEntry("empty_def.bin").apply { method = ZipEntry.DEFLATED }
            zos.putNextEntry(defEmpty)
            zos.closeEntry()
        }

        assertNull(BbpackZipReader.validateCentralDirectory(zip))
        BbpackZipReader.open(zip).use { reader ->
            assertEquals(5, reader.entries.size)
            assertArrayEquals(empty, readAllBytes(reader, "empty.bin"))
            assertArrayEquals(binary, readAllBytes(reader, "stored.bin"))
            assertArrayEquals(text, readAllBytes(reader, "note.txt"))
            assertArrayEquals(binary, readAllBytes(reader, "deflated.bin"))
            assertArrayEquals(empty, readAllBytes(reader, "empty_def.bin"))
        }
    }

    @Test
    fun readsSparseOver4GiBZip64ArchiveWithEntriesAbove2GAnd4G() {
        val zip = tempFolder.newFile("sparse_over_4g.zip")
        val p0 = "manifest-head".toByteArray(StandardCharsets.UTF_8)
        val p1 = ByteArray(4096) { i -> ((i * 17) and 0xFF).toByte() }
        val p2 = "above-2g-stored".toByteArray(StandardCharsets.UTF_8)
        val p3 = ByteArray(8192) { i -> ((i * 53 + 11) and 0xFF).toByte() }
        val p4 = "above-4g-stored-tail".toByteArray(StandardCharsets.UTF_8)

        buildSparseArchive(
            zip,
            listOf(
                RawEntrySpec("head.txt", uncompressed = p0, method = BbpackZipReader.METHOD_STORED, offset = 0L),
                RawEntrySpec("mid_def.bin", uncompressed = p1, method = BbpackZipReader.METHOD_DEFLATED, offset = OFFSET_OVER_2G),
                RawEntrySpec("mid_sto.txt", uncompressed = p2, method = BbpackZipReader.METHOD_STORED, offset = OFFSET_OVER_2G_B),
                RawEntrySpec("hi_def.bin", uncompressed = p3, method = BbpackZipReader.METHOD_DEFLATED, offset = OFFSET_OVER_4G),
                RawEntrySpec("hi_sto.txt", uncompressed = p4, method = BbpackZipReader.METHOD_STORED, offset = OFFSET_OVER_4G_B),
            ),
            forceZip64Eocd = true,
        )

        assertTrue("Expected sparse archive > 4 GiB", zip.length() > UINT32_MAX)
        assertNull(BbpackZipReader.validateCentralDirectory(zip))
        BbpackZipReader.open(zip).use { reader ->
            assertTrue("Expected cdOffset > 4 GiB", reader.cdOffset > UINT32_MAX)
            assertEquals(5, reader.entries.size)
            assertEquals(OFFSET_OVER_2G, reader.entries[1].localHeaderOffset)
            assertEquals(OFFSET_OVER_4G, reader.entries[3].localHeaderOffset)
            assertArrayEquals(p0, readAllBytes(reader, "head.txt"))
            assertArrayEquals(p1, readAllBytes(reader, "mid_def.bin"))
            assertArrayEquals(p2, readAllBytes(reader, "mid_sto.txt"))
            assertArrayEquals(p3, readAllBytes(reader, "hi_def.bin"))
            assertArrayEquals(p4, readAllBytes(reader, "hi_sto.txt"))
        }
    }

    @Test
    fun installFromZipSucceedsEndToEndOnSignedSparseOver4GiBZip64Bbpack() {
        val base = tempFolder.newFolder("signed_sparse_zip64")
        val modelsDir = File(base, "models")
        val archive = File(base, "ace-v2-sparse.bbpack")

        buildSparseArchive(
            archive,
            listOf(
                RawEntrySpec(
                    "pack_manifest.json",
                    uncompressed = M1_JSON.toByteArray(StandardCharsets.UTF_8),
                    method = BbpackZipReader.METHOD_STORED,
                    offset = 0L,
                ),
                RawEntrySpec(
                    "pack_manifest.sig",
                    uncompressed = SIG1_HEX.toByteArray(StandardCharsets.US_ASCII),
                    method = BbpackZipReader.METHOD_DEFLATED,
                    offset = OFFSET_OVER_2G,
                ),
                RawEntrySpec(
                    "accel/qnn/accel_bundle_manifest.json",
                    uncompressed = ACCEL_MANIFEST_JSON.toByteArray(StandardCharsets.UTF_8),
                    method = BbpackZipReader.METHOD_STORED,
                    offset = OFFSET_OVER_2G_B,
                ),
                RawEntrySpec(
                    "accel/qnn/graph.bin",
                    uncompressed = "qnn-graph-data-v1".toByteArray(StandardCharsets.UTF_8),
                    method = BbpackZipReader.METHOD_DEFLATED,
                    offset = OFFSET_OVER_4G,
                ),
                RawEntrySpec(
                    "model.qtts",
                    uncompressed = qttsBytes(),
                    method = BbpackZipReader.METHOD_STORED,
                    offset = OFFSET_OVER_4G_B,
                ),
            ),
            forceZip64Eocd = true,
        )

        assertTrue(archive.length() > UINT32_MAX)
        val res = BbpackInstaller.installFromZip(
            zipFile = archive,
            modelsDir = modelsDir,
            boundaryDir = base,
            trustedPublicKeys = TRUSTED_KEYS,
            currentAppVersionCode = 10L,
            deviceHexagonArch = "v79",
            deviceNativeFp16 = "supported",
            devicePhysicalVtcmMb = 8,
            alreadyDownloaded = true,
            freeSpaceProvider = { 100L * 1024 * 1024 * 1024 },
        )
        assertTrue("Expected install success, got ${res.code}", res.ok)
        assertEquals("OK", res.code)
        assertEquals("voxcpm2-v4-v79", res.packId)
        assertTrue(res.hasAccel)

        val verified = BbpackInstaller.verifyInstalledPackDir(
            packDir = File(modelsDir, "voxcpm2-v4-v79"),
            boundaryDir = base,
            trustedPublicKeys = TRUSTED_KEYS,
            currentAppVersionCode = 10L,
            deviceHexagonArch = "v79",
            deviceNativeFp16 = "supported",
            devicePhysicalVtcmMb = 8,
        )
        assertNotNull(verified)
        assertTrue(verified!!.allowsSourceAccel)
    }

    @Test
    fun rejectsBadCrcTruncatedAndZipBombEntries() {
        val badCrcSto = buildSparseArchive(
            tempFolder.newFile("bad_crc_sto.zip"),
            listOf(
                RawEntrySpec(
                    "a.bin",
                    uncompressed = "hello".toByteArray(StandardCharsets.UTF_8),
                    method = BbpackZipReader.METHOD_STORED,
                    offset = 0L,
                    cenCrcOverride = 0xDEADBEEFL,
                ),
            ),
        )
        BbpackZipReader.open(badCrcSto).use { reader ->
            assertZipCode("INVALID_ARCHIVE") { readAllBytes(reader, "a.bin") }
        }

        val badCrcDef = buildSparseArchive(
            tempFolder.newFile("bad_crc_def.zip"),
            listOf(
                RawEntrySpec(
                    "a.bin",
                    uncompressed = "hello deflated".toByteArray(StandardCharsets.UTF_8),
                    method = BbpackZipReader.METHOD_DEFLATED,
                    offset = 0L,
                    cenCrcOverride = 0x12345678L,
                ),
            ),
        )
        BbpackZipReader.open(badCrcDef).use { reader ->
            assertZipCode("INVALID_ARCHIVE") { readAllBytes(reader, "a.bin") }
        }

        val fullDeflated = deflateRaw("this is a longer string to truncate cleanly".toByteArray(StandardCharsets.UTF_8))
        val truncatedDef = buildSparseArchive(
            tempFolder.newFile("truncated_def.zip"),
            listOf(
                RawEntrySpec(
                    "a.bin",
                    uncompressed = "this is a longer string to truncate cleanly".toByteArray(StandardCharsets.UTF_8),
                    method = BbpackZipReader.METHOD_DEFLATED,
                    offset = 0L,
                    compressedPayloadOverride = fullDeflated.copyOf(fullDeflated.size - 3),
                ),
            ),
        )
        BbpackZipReader.open(truncatedDef).use { reader ->
            assertZipCode("INVALID_ARCHIVE") { readAllBytes(reader, "a.bin") }
        }

        val truncatedSto = buildSparseArchive(
            tempFolder.newFile("truncated_sto.zip"),
            listOf(
                RawEntrySpec(
                    "a.bin",
                    uncompressed = "abcdef".toByteArray(StandardCharsets.UTF_8),
                    method = BbpackZipReader.METHOD_STORED,
                    offset = 0L,
                    cenCompressedSizeOverride = 3L,
                    cenUncompressedSizeOverride = 3L,
                    compressedPayloadOverride = "abc".toByteArray(StandardCharsets.UTF_8),
                    cenCrcOverride = crc32Of("abcdef".toByteArray(StandardCharsets.UTF_8)),
                ),
            ),
        )
        BbpackZipReader.open(truncatedSto).use { reader ->
            assertZipCode("INVALID_ARCHIVE") { readAllBytes(reader, "a.bin") }
        }

        // Zip bomb: CEN declares 4 bytes, deflate stream actually inflates to 1024 bytes.
        val bombPayload = ByteArray(1024) { 'A'.code.toByte() }
        val bombZip = buildSparseArchive(
            tempFolder.newFile("zip_bomb.zip"),
            listOf(
                RawEntrySpec(
                    "bomb.bin",
                    uncompressed = bombPayload,
                    method = BbpackZipReader.METHOD_DEFLATED,
                    offset = 0L,
                    cenUncompressedSizeOverride = 4L,
                    cenCrcOverride = crc32Of(bombPayload.copyOf(4)),
                ),
            ),
        )
        BbpackZipReader.open(bombZip).use { reader ->
            assertZipCode("INVALID_ARCHIVE") { readAllBytes(reader, "bomb.bin") }
        }
    }

    @Test
    fun rejectsSecurityAndFormatViolations() {
        val sample = "payload".toByteArray(StandardCharsets.UTF_8)

        // Encrypted CEN flag
        val encCen = buildSparseArchive(
            tempFolder.newFile("enc_cen.zip"),
            listOf(RawEntrySpec("a.txt", uncompressed = sample, method = 0, offset = 0L, flags = 0x0001)),
        )
        assertEquals("INVALID_ARCHIVE", BbpackZipReader.validateCentralDirectory(encCen))

        // Encrypted LFH flag
        val encLfh = buildSparseArchive(
            tempFolder.newFile("enc_lfh.zip"),
            listOf(RawEntrySpec("a.txt", uncompressed = sample, method = 0, offset = 0L, flags = 0, lfhFlags = 0x0001)),
        )
        BbpackZipReader.open(encLfh).use { reader ->
            assertZipCode("INVALID_ARCHIVE") { readAllBytes(reader, "a.txt") }
        }

        // Unsupported method (12 = BZIP2)
        val badMethod = buildSparseArchive(
            tempFolder.newFile("bad_method.zip"),
            listOf(RawEntrySpec("a.txt", uncompressed = sample, method = 12, offset = 0L)),
        )
        assertEquals("INVALID_ARCHIVE", BbpackZipReader.validateCentralDirectory(badMethod))

        // LFH filename mismatch
        val lfhMismatch = buildSparseArchive(
            tempFolder.newFile("lfh_mismatch.zip"),
            listOf(
                RawEntrySpec(
                    "a.txt",
                    uncompressed = sample,
                    method = 0,
                    offset = 0L,
                    lfhNameBytes = "b.txt".toByteArray(StandardCharsets.UTF_8),
                ),
            ),
        )
        BbpackZipReader.open(lfhMismatch).use { reader ->
            assertZipCode("INVALID_ARCHIVE") { readAllBytes(reader, "a.txt") }
        }

        // LFH/CEN overlap
        val overlap = buildSparseArchive(
            tempFolder.newFile("overlap.zip"),
            listOf(RawEntrySpec("a.txt", uncompressed = sample, method = 0, offset = 0L)),
            cdOffsetOverride = 32L,
        )
        assertZipCode("INVALID_ARCHIVE") {
            BbpackZipReader.open(overlap).use { reader -> readAllBytes(reader, "a.txt") }
        }

        // Symlink Unix mode preserves SYMLINK_REJECTED priority
        val sym = buildSparseArchive(
            tempFolder.newFile("symlink.zip"),
            listOf(
                RawEntrySpec(
                    "link.txt",
                    uncompressed = sample,
                    method = 0,
                    offset = 0L,
                    cenExternalAttr = (0xA1FF shl 16),
                ),
            ),
        )
        assertEquals("SYMLINK_REJECTED", BbpackZipReader.validateCentralDirectory(sym))

        // Duplicate entry name -> DUPLICATE_ENTRY via BbpackInstaller
        val dupBase = tempFolder.newFolder("dup_entry")
        val dup = buildSparseArchive(
            File(dupBase, "dup.bbpack"),
            listOf(
                RawEntrySpec("a.txt", uncompressed = sample, method = 0, offset = 0L),
                RawEntrySpec("a.txt", uncompressed = sample, method = 0, offset = 100L),
            ),
        )
        assertEquals(
            "DUPLICATE_ENTRY",
            BbpackInstaller.installFromZip(dup, File(dupBase, "models"), dupBase, TRUSTED_KEYS, 10L, "v79").code,
        )

        // Multi-disk variants
        val mdLoc = buildSparseArchive(
            tempFolder.newFile("md_loc.zip"),
            listOf(RawEntrySpec("a.txt", uncompressed = sample, method = 0, offset = 0L)),
            forceZip64Eocd = true,
            locTotalDisks = 2,
        )
        assertEquals("INVALID_ARCHIVE", BbpackZipReader.validateCentralDirectory(mdLoc))

        val mdZ64 = buildSparseArchive(
            tempFolder.newFile("md_z64.zip"),
            listOf(RawEntrySpec("a.txt", uncompressed = sample, method = 0, offset = 0L)),
            forceZip64Eocd = true,
            z64Disk = 1,
        )
        assertEquals("INVALID_ARCHIVE", BbpackZipReader.validateCentralDirectory(mdZ64))

        val mdCen = buildSparseArchive(
            tempFolder.newFile("md_cen.zip"),
            listOf(RawEntrySpec("a.txt", uncompressed = sample, method = 0, offset = 0L, cenDiskStart16 = 1)),
        )
        assertEquals("INVALID_ARCHIVE", BbpackZipReader.validateCentralDirectory(mdCen))

        // Truncated ZIP64 extra field (headerId=0x0001, dataSize=4, needs 8 bytes for offset)
        val truncExtra = ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN)
            .putShort(0x0001)
            .putShort(4)
            .putInt(123)
            .array()
        val truncZip64 = buildSparseArchive(
            tempFolder.newFile("trunc_z64_extra.zip"),
            listOf(
                RawEntrySpec(
                    "a.txt",
                    uncompressed = sample,
                    method = 0,
                    offset = 0L,
                    forceZip64OffsetField = true,
                    cenExtraOverride = truncExtra,
                ),
            ),
        )
        assertEquals("INVALID_ARCHIVE", BbpackZipReader.validateCentralDirectory(truncZip64))

        // Negative 64-bit offset in ZIP64 extra field
        val negExtra = ByteBuffer.allocate(12).order(ByteOrder.LITTLE_ENDIAN)
            .putShort(0x0001)
            .putShort(8)
            .putLong(-1L)
            .array()
        val negZip64 = buildSparseArchive(
            tempFolder.newFile("neg_z64_extra.zip"),
            listOf(
                RawEntrySpec(
                    "a.txt",
                    uncompressed = sample,
                    method = 0,
                    offset = 0L,
                    forceZip64OffsetField = true,
                    cenExtraOverride = negExtra,
                ),
            ),
        )
        assertEquals("INVALID_ARCHIVE", BbpackZipReader.validateCentralDirectory(negZip64))

        // Non-UTF-8 filename
        val badUtf8 = buildSparseArchive(
            tempFolder.newFile("bad_utf8.zip"),
            listOf(
                RawEntrySpec(
                    "ignored",
                    nameBytes = byteArrayOf(0xFF.toByte(), 0xFE.toByte(), 0x2E, 0x62),
                    uncompressed = sample,
                    method = 0,
                    offset = 0L,
                ),
            ),
        )
        assertEquals("INVALID_ARCHIVE", BbpackZipReader.validateCentralDirectory(badUtf8))
    }

    @Test
    fun runUnifiedLocalImportInvokesFailureLogOnFailureOnly() {
        val logged = mutableListOf<String>()
        val downloader = ModelDownloadManager()
        val tracker = ActiveDownloadTracker()
        val tokenRef = AtomicReference<ModelDownloadManager.CancelToken?>(null)

        runUnifiedLocalImport(
            downloader = downloader,
            tracker = tracker,
            ownedTokenRef = tokenRef,
            sessionId = "imp_log_fail",
            requestId = 1,
            startService = { 1L },
            updateService = { _, _, _ -> },
            stopService = {},
            isEngineInitialized = { false },
            dispatchReply = {},
            onFailureLog = { logged.add(it) },
            importWork = { _, _ ->
                mapOf("ok" to false, "errorCode" to "INVALID_ARCHIVE", "importedFiles" to emptyList<String>())
            },
        )
        assertEquals(listOf("INVALID_ARCHIVE"), logged)

        logged.clear()
        runUnifiedLocalImport(
            downloader = downloader,
            tracker = tracker,
            ownedTokenRef = tokenRef,
            sessionId = "imp_log_cancel",
            requestId = 2,
            startService = { 2L },
            updateService = { _, _, _ -> },
            stopService = {},
            isEngineInitialized = { false },
            dispatchReply = {},
            onFailureLog = { logged.add(it) },
            importWork = { _, _ ->
                mapOf("ok" to false, "errorCode" to "CANCELLED", "importedFiles" to emptyList<String>())
            },
        )
        assertTrue(logged.isEmpty())

        logged.clear()
        runUnifiedLocalImport(
            downloader = downloader,
            tracker = tracker,
            ownedTokenRef = tokenRef,
            sessionId = "imp_log_ok",
            requestId = 3,
            startService = { 3L },
            updateService = { _, _, _ -> },
            stopService = {},
            isEngineInitialized = { true },
            dispatchReply = {},
            onFailureLog = { logged.add(it) },
            activate = { _, _, _ -> true to false },
            importWork = { _, _ ->
                mapOf("ok" to true, "errorCode" to "", "importedFiles" to listOf("ace-npu-v79"))
            },
        )
        assertTrue(logged.isEmpty())
    }

    @Test
    fun rejectsOverlappingEntryRangesAndTrailingDeflateBytes() {
        val payloadA = ByteArray(100) { 'A'.code.toByte() }
        val payloadB = "second-entry".toByteArray(StandardCharsets.UTF_8)

        // (a) Entry A [0, 30+5+100=135) overlaps Entry B starting at 100.
        val overlappingEntries = buildSparseArchive(
            tempFolder.newFile("overlap_entries.zip"),
            listOf(
                RawEntrySpec("a.bin", uncompressed = payloadA, method = BbpackZipReader.METHOD_STORED, offset = 0L),
                RawEntrySpec("b.bin", uncompressed = payloadB, method = BbpackZipReader.METHOD_STORED, offset = 100L),
            ),
            cdOffsetOverride = 500L,
        )
        assertZipCode("INVALID_ARCHIVE") {
            BbpackZipReader.open(overlappingEntries).use { it.entries }
        }

        // Duplicate identical localHeaderOffset rejected immediately.
        val sameOffset = buildSparseArchive(
            tempFolder.newFile("same_offset.zip"),
            listOf(
                RawEntrySpec("a.bin", uncompressed = payloadB, method = BbpackZipReader.METHOD_STORED, offset = 0L),
                RawEntrySpec("b.bin", uncompressed = payloadB, method = BbpackZipReader.METHOD_STORED, offset = 0L),
            ),
            cdOffsetOverride = 500L,
        )
        assertZipCode("INVALID_ARCHIVE") {
            BbpackZipReader.open(sameOffset).use { it.entries }
        }

        // (b) DEFLATED stream with buffered trailing bytes after zlib end (fits in 8192B buffer).
        val smallPlain = "hello deflate trailing check".toByteArray(StandardCharsets.UTF_8)
        val smallWithTrailing = deflateRaw(smallPlain) + byteArrayOf(0x00, 0x11, 0x22, 0x33)
        val bufferedTrailingZip = buildSparseArchive(
            tempFolder.newFile("deflate_trailing_buffered.zip"),
            listOf(
                RawEntrySpec(
                    "t.bin",
                    uncompressed = smallPlain,
                    method = BbpackZipReader.METHOD_DEFLATED,
                    offset = 0L,
                    compressedPayloadOverride = smallWithTrailing,
                    cenCompressedSizeOverride = smallWithTrailing.size.toLong(),
                ),
            ),
        )
        BbpackZipReader.open(bufferedTrailingZip).use { reader ->
            assertZipCode("INVALID_ARCHIVE") { readAllBytes(reader, "t.bin") }
        }

        // (c) DEFLATED stream with unread suffix bytes beyond the 8192B inflater input buffer.
        val largeRandom = ByteArray(20_000)
        java.util.Random(42L).nextBytes(largeRandom)
        val largeDeflated = deflateRaw(largeRandom)
        assertTrue("Expected compressed stream > 8192B, got ${largeDeflated.size}", largeDeflated.size > 8192)
        val largeWithSuffix = largeDeflated + ByteArray(500) { 0x5A.toByte() }
        val suffixTrailingZip = buildSparseArchive(
            tempFolder.newFile("deflate_trailing_suffix.zip"),
            listOf(
                RawEntrySpec(
                    "big.bin",
                    uncompressed = largeRandom,
                    method = BbpackZipReader.METHOD_DEFLATED,
                    offset = 0L,
                    compressedPayloadOverride = largeWithSuffix,
                    cenCompressedSizeOverride = largeWithSuffix.size.toLong(),
                ),
            ),
        )
        BbpackZipReader.open(suffixTrailingZip).use { reader ->
            assertZipCode("INVALID_ARCHIVE") { readAllBytes(reader, "big.bin") }
        }
    }

    @Test
    fun enforcesLfhConsistencyBit3DataDescriptorsAndExactZip64ExtraLen() {
        val data = "data-descriptor-and-lfh-check".toByteArray(StandardCharsets.UTF_8)
        val compressed = deflateRaw(data)
        val crc = crc32Of(data)

        val dd16Valid = ByteBuffer.allocate(16).order(ByteOrder.LITTLE_ENDIAN)
            .putInt(0x08074b50)
            .putInt(crc.toInt())
            .putInt(compressed.size)
            .putInt(data.size)
            .array()

        // Conflicting bit 3 between CEN and LFH
        val bit3Mismatch = buildSparseArchive(
            tempFolder.newFile("bit3_mismatch.zip"),
            listOf(
                RawEntrySpec(
                    "a.bin",
                    uncompressed = data,
                    method = BbpackZipReader.METHOD_DEFLATED,
                    offset = 0L,
                    flags = 0x0008,
                    lfhFlags = 0x0000,
                    dataDescriptorBytes = dd16Valid,
                ),
            ),
        )
        BbpackZipReader.open(bit3Mismatch).use { reader ->
            assertZipCode("INVALID_ARCHIVE") { readAllBytes(reader, "a.bin") }
        }

        // Non-bit-3 LFH CRC mismatch vs CEN
        val lfhCrcMismatch = buildSparseArchive(
            tempFolder.newFile("lfh_crc_mismatch.zip"),
            listOf(
                RawEntrySpec(
                    "a.bin",
                    uncompressed = data,
                    method = BbpackZipReader.METHOD_STORED,
                    offset = 0L,
                    lfhCrcOverride = 0xCAFEBABEL,
                ),
            ),
        )
        BbpackZipReader.open(lfhCrcMismatch).use { reader ->
            assertZipCode("INVALID_ARCHIVE") { readAllBytes(reader, "a.bin") }
        }

        // Non-bit-3 LFH with valid 16B ZIP64 sizes extra field passes; mismatched fails.
        val lfhZ64Ok = ByteBuffer.allocate(20).order(ByteOrder.LITTLE_ENDIAN)
            .putShort(0x0001)
            .putShort(16)
            .putLong(data.size.toLong())
            .putLong(data.size.toLong())
            .array()
        val lfhZ64ValidZip = buildSparseArchive(
            tempFolder.newFile("lfh_z64_ok.zip"),
            listOf(
                RawEntrySpec(
                    "a.bin",
                    uncompressed = data,
                    method = BbpackZipReader.METHOD_STORED,
                    offset = 0L,
                    lfhCompSizeOverride = UINT32_MAX,
                    lfhUncompSizeOverride = UINT32_MAX,
                    lfhExtraBytes = lfhZ64Ok,
                ),
            ),
        )
        BbpackZipReader.open(lfhZ64ValidZip).use { reader ->
            assertArrayEquals(data, readAllBytes(reader, "a.bin"))
        }

        val lfhZ64Bad = ByteBuffer.allocate(20).order(ByteOrder.LITTLE_ENDIAN)
            .putShort(0x0001)
            .putShort(16)
            .putLong(data.size.toLong() + 1L)
            .putLong(data.size.toLong())
            .array()
        val lfhZ64MismatchZip = buildSparseArchive(
            tempFolder.newFile("lfh_z64_bad.zip"),
            listOf(
                RawEntrySpec(
                    "a.bin",
                    uncompressed = data,
                    method = BbpackZipReader.METHOD_STORED,
                    offset = 0L,
                    lfhCompSizeOverride = UINT32_MAX,
                    lfhUncompSizeOverride = UINT32_MAX,
                    lfhExtraBytes = lfhZ64Bad,
                ),
            ),
        )
        BbpackZipReader.open(lfhZ64MismatchZip).use { reader ->
            assertZipCode("INVALID_ARCHIVE") { readAllBytes(reader, "a.bin") }
        }

        // Bit 3 with non-zero LFH CRC rejected
        val bit3NonZeroLfh = buildSparseArchive(
            tempFolder.newFile("bit3_nonzero_lfh.zip"),
            listOf(
                RawEntrySpec(
                    "a.bin",
                    uncompressed = data,
                    method = BbpackZipReader.METHOD_DEFLATED,
                    offset = 0L,
                    flags = 0x0008,
                    lfhCrcOverride = crc,
                    dataDescriptorBytes = dd16Valid,
                ),
            ),
        )
        BbpackZipReader.open(bit3NonZeroLfh).use { reader ->
            assertZipCode("INVALID_ARCHIVE") { readAllBytes(reader, "a.bin") }
        }

        // Bit 3 valid unsigned 12B, signed 16B, unsigned 20B, signed 24B data descriptors all accepted.
        val dd12 = ByteBuffer.allocate(12).order(ByteOrder.LITTLE_ENDIAN)
            .putInt(crc.toInt()).putInt(compressed.size).putInt(data.size).array()
        val dd20 = ByteBuffer.allocate(20).order(ByteOrder.LITTLE_ENDIAN)
            .putInt(crc.toInt()).putLong(compressed.size.toLong()).putLong(data.size.toLong()).array()
        val dd24 = ByteBuffer.allocate(24).order(ByteOrder.LITTLE_ENDIAN)
            .putInt(0x08074b50).putInt(crc.toInt()).putLong(compressed.size.toLong()).putLong(data.size.toLong()).array()
        for ((idx, ddBytes) in listOf(dd12, dd16Valid, dd20, dd24).withIndex()) {
            val z = buildSparseArchive(
                tempFolder.newFile("dd_ok_$idx.zip"),
                listOf(
                    RawEntrySpec(
                        "a.bin",
                        uncompressed = data,
                        method = BbpackZipReader.METHOD_DEFLATED,
                        offset = 0L,
                        flags = 0x0008,
                        dataDescriptorBytes = ddBytes,
                    ),
                ),
            )
            BbpackZipReader.open(z).use { reader ->
                assertArrayEquals(data, readAllBytes(reader, "a.bin"))
            }
        }

        // Bit 3 tampered data descriptor rejected
        val dd16Bad = ByteBuffer.allocate(16).order(ByteOrder.LITTLE_ENDIAN)
            .putInt(0x08074b50).putInt(0x11223344).putInt(compressed.size).putInt(data.size).array()
        val ddBadZip = buildSparseArchive(
            tempFolder.newFile("dd_bad.zip"),
            listOf(
                RawEntrySpec(
                    "a.bin",
                    uncompressed = data,
                    method = BbpackZipReader.METHOD_DEFLATED,
                    offset = 0L,
                    flags = 0x0008,
                    dataDescriptorBytes = dd16Bad,
                ),
            ),
        )
        BbpackZipReader.open(ddBadZip).use { reader ->
            assertZipCode("INVALID_ARCHIVE") { readAllBytes(reader, "a.bin") }
        }

        // P2-2: Surplus bytes in CEN 0x0001 extra field rejected (16B when only offset sentinel = 8B expected).
        val surplusZ64 = ByteBuffer.allocate(20).order(ByteOrder.LITTLE_ENDIAN)
            .putShort(0x0001)
            .putShort(16)
            .putLong(0L)
            .putLong(0L)
            .array()
        val surplusZip = buildSparseArchive(
            tempFolder.newFile("surplus_z64_extra.zip"),
            listOf(
                RawEntrySpec(
                    "a.bin",
                    uncompressed = data,
                    method = BbpackZipReader.METHOD_STORED,
                    offset = 0L,
                    forceZip64OffsetField = true,
                    cenExtraOverride = surplusZ64,
                ),
            ),
        )
        assertEquals("INVALID_ARCHIVE", BbpackZipReader.validateCentralDirectory(surplusZip))

        // P2-2: Unneeded payload bytes in CEN 0x0001 extra field when no 32-bit sentinel is set rejected.
        val unneededZ64 = ByteBuffer.allocate(12).order(ByteOrder.LITTLE_ENDIAN)
            .putShort(0x0001)
            .putShort(8)
            .putLong(0L)
            .array()
        val unneededZip = buildSparseArchive(
            tempFolder.newFile("unneeded_z64_extra.zip"),
            listOf(
                RawEntrySpec(
                    "a.bin",
                    uncompressed = data,
                    method = BbpackZipReader.METHOD_STORED,
                    offset = 0L,
                    cenExtraOverride = unneededZ64,
                ),
            ),
        )
        assertEquals("INVALID_ARCHIVE", BbpackZipReader.validateCentralDirectory(unneededZip))
    }

    @Test
    fun symlinkRejectedPriorityNotMaskedByEarlierEncryptedOrUnsupportedMethodEntry() {
        val sample = "payload".toByteArray(StandardCharsets.UTF_8)

        val encThenSym = buildSparseArchive(
            tempFolder.newFile("enc_then_sym.zip"),
            listOf(
                RawEntrySpec("enc.txt", uncompressed = sample, method = 0, offset = 0L, flags = 0x0001),
                RawEntrySpec(
                    "link.txt",
                    uncompressed = sample,
                    method = 0,
                    offset = 100L,
                    cenExternalAttr = (0xA1FF shl 16),
                ),
            ),
        )
        assertEquals("SYMLINK_REJECTED", BbpackZipReader.validateCentralDirectory(encThenSym))
        assertZipCode("SYMLINK_REJECTED") { BbpackZipReader.open(encThenSym) }

        val methodThenSym = buildSparseArchive(
            tempFolder.newFile("method_then_sym.zip"),
            listOf(
                RawEntrySpec("bz2.txt", uncompressed = sample, method = 12, offset = 0L),
                RawEntrySpec(
                    "link.txt",
                    uncompressed = sample,
                    method = 0,
                    offset = 100L,
                    cenExternalAttr = (0xA1FF shl 16),
                ),
            ),
        )
        assertEquals("SYMLINK_REJECTED", BbpackZipReader.validateCentralDirectory(methodThenSym))
        assertZipCode("SYMLINK_REJECTED") { BbpackZipReader.open(methodThenSym) }
    }

    @Test
    fun supportsPythonStyleUnconditional16ByteLfhZip64ExtraFieldPerAppnote453() {
        val data = "python-zipfile-force-zip64-lfh-compat-test".toByteArray(StandardCharsets.UTF_8)
        val compressed = deflateRaw(data)
        val crc = crc32Of(data)

        // 1. Non-sentinel 32-bit sizes + matching 16-byte 0x0001 (usz_u64, csz_u64) -> ACCEPTED.
        val matching16 = ByteBuffer.allocate(20).order(ByteOrder.LITTLE_ENDIAN)
            .putShort(0x0001)
            .putShort(16)
            .putLong(data.size.toLong())
            .putLong(compressed.size.toLong())
            .array()
        val pythonLikeZip = buildSparseArchive(
            tempFolder.newFile("py_lfh_z64_ok.zip"),
            listOf(
                RawEntrySpec(
                    "py.bin",
                    uncompressed = data,
                    method = BbpackZipReader.METHOD_DEFLATED,
                    offset = 0L,
                    lfhExtraBytes = matching16,
                ),
            ),
        )
        BbpackZipReader.open(pythonLikeZip).use { reader ->
            assertArrayEquals(data, readAllBytes(reader, "py.bin"))
        }

        // 2. Non-sentinel 32-bit sizes + mismatching 16-byte 0x0001 -> REJECTED.
        val mismatching16 = ByteBuffer.allocate(20).order(ByteOrder.LITTLE_ENDIAN)
            .putShort(0x0001)
            .putShort(16)
            .putLong(data.size.toLong())
            .putLong(compressed.size.toLong() + 1L)
            .array()
        val mismatchZip = buildSparseArchive(
            tempFolder.newFile("py_lfh_z64_mismatch.zip"),
            listOf(
                RawEntrySpec(
                    "py.bin",
                    uncompressed = data,
                    method = BbpackZipReader.METHOD_DEFLATED,
                    offset = 0L,
                    lfhExtraBytes = mismatching16,
                ),
            ),
        )
        BbpackZipReader.open(mismatchZip).use { reader ->
            assertZipCode("INVALID_ARCHIVE") { readAllBytes(reader, "py.bin") }
        }

        // 3. Non-sentinel 32-bit sizes + invalid-length 0x0001 (8B or 24B) -> REJECTED.
        for (badLen in listOf(8, 24)) {
            val badExtra = ByteBuffer.allocate(4 + badLen).order(ByteOrder.LITTLE_ENDIAN)
                .putShort(0x0001)
                .putShort(badLen.toShort())
                .array()
            val badLenZip = buildSparseArchive(
                tempFolder.newFile("py_lfh_z64_len_$badLen.zip"),
                listOf(
                    RawEntrySpec(
                        "py.bin",
                        uncompressed = data,
                        method = BbpackZipReader.METHOD_DEFLATED,
                        offset = 0L,
                        lfhExtraBytes = badExtra,
                    ),
                ),
            )
            BbpackZipReader.open(badLenZip).use { reader ->
                assertZipCode("INVALID_ARCHIVE") { readAllBytes(reader, "py.bin") }
            }
        }

        // 4. usz32 == 0xFFFFFFFF + 16-byte 0x0001 -> ACCEPTED; 8-byte 0x0001 -> REJECTED.
        val uszSentinel16 = buildSparseArchive(
            tempFolder.newFile("lfh_usz_sentinel_16.zip"),
            listOf(
                RawEntrySpec(
                    "py.bin",
                    uncompressed = data,
                    method = BbpackZipReader.METHOD_DEFLATED,
                    offset = 0L,
                    lfhUncompSizeOverride = UINT32_MAX,
                    lfhExtraBytes = matching16,
                ),
            ),
        )
        BbpackZipReader.open(uszSentinel16).use { reader ->
            assertArrayEquals(data, readAllBytes(reader, "py.bin"))
        }

        val only8 = ByteBuffer.allocate(12).order(ByteOrder.LITTLE_ENDIAN)
            .putShort(0x0001)
            .putShort(8)
            .putLong(data.size.toLong())
            .array()
        val uszSentinel8 = buildSparseArchive(
            tempFolder.newFile("lfh_usz_sentinel_8.zip"),
            listOf(
                RawEntrySpec(
                    "py.bin",
                    uncompressed = data,
                    method = BbpackZipReader.METHOD_DEFLATED,
                    offset = 0L,
                    lfhUncompSizeOverride = UINT32_MAX,
                    lfhExtraBytes = only8,
                ),
            ),
        )
        BbpackZipReader.open(uszSentinel8).use { reader ->
            assertZipCode("INVALID_ARCHIVE") { readAllBytes(reader, "py.bin") }
        }

        // 5. Bit 3 with zeroed 16-byte (0, 0) LFH 0x0001 -> ACCEPTED; non-zero -> REJECTED.
        val dd16 = ByteBuffer.allocate(16).order(ByteOrder.LITTLE_ENDIAN)
            .putInt(0x08074b50).putInt(crc.toInt()).putInt(compressed.size).putInt(data.size).array()
        val zeroed16 = ByteBuffer.allocate(20).order(ByteOrder.LITTLE_ENDIAN)
            .putShort(0x0001).putShort(16).putLong(0L).putLong(0L).array()
        val bit3ZeroedZip = buildSparseArchive(
            tempFolder.newFile("bit3_lfh_z64_zeroed.zip"),
            listOf(
                RawEntrySpec(
                    "py.bin",
                    uncompressed = data,
                    method = BbpackZipReader.METHOD_DEFLATED,
                    offset = 0L,
                    flags = 0x0008,
                    lfhExtraBytes = zeroed16,
                    dataDescriptorBytes = dd16,
                ),
            ),
        )
        BbpackZipReader.open(bit3ZeroedZip).use { reader ->
            assertArrayEquals(data, readAllBytes(reader, "py.bin"))
        }

        val bit3NonZeroExtra = buildSparseArchive(
            tempFolder.newFile("bit3_lfh_z64_nonzero.zip"),
            listOf(
                RawEntrySpec(
                    "py.bin",
                    uncompressed = data,
                    method = BbpackZipReader.METHOD_DEFLATED,
                    offset = 0L,
                    flags = 0x0008,
                    lfhExtraBytes = matching16,
                    dataDescriptorBytes = dd16,
                ),
            ),
        )
        BbpackZipReader.open(bit3NonZeroExtra).use { reader ->
            assertZipCode("INVALID_ARCHIVE") { readAllBytes(reader, "py.bin") }
        }
    }
}
