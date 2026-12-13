package io.bellbird.tts

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.ByteArrayInputStream
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.file.Files
import java.util.zip.CRC32

class BuiltinVoiceAnchorTest {

    private fun buildValidBbvoice(
        voiceId: String,
        archTag: Int = 2,
        patchSize: Int = 4,
        featDim: Int = 64,
        numPatches: Int = 2,
        fillByte: Byte = 0x3C,
    ): ByteArray {
        val metaJson =
            """{"voice_id":"$voiceId","display_name":"Test","language_tag":"zh-CN","preview_text":"test","created_at_ms":1700000000000}"""
                .toByteArray(Charsets.UTF_8)
        val latentBytes = ByteArray(numPatches * patchSize * featDim * 2) { fillByte }
        val payload = ByteArray(metaJson.size + latentBytes.size)
        System.arraycopy(metaJson, 0, payload, 0, metaJson.size)
        System.arraycopy(latentBytes, 0, payload, metaJson.size, latentBytes.size)

        val crc = CRC32().apply { update(payload) }.value.toInt()
        val out = ByteArray(32 + payload.size)
        val header = ByteBuffer.wrap(out, 0, 32).order(ByteOrder.LITTLE_ENDIAN)
        "BBVC0001".toByteArray(Charsets.US_ASCII).copyInto(out, 0)
        header.putInt(8, 1)
        header.putInt(12, archTag)
        header.putShort(16, patchSize.toShort())
        header.putShort(18, featDim.toShort())
        header.putShort(20, numPatches.toShort())
        header.putShort(22, 0)
        header.putInt(24, metaJson.size)
        header.putInt(28, crc)
        System.arraycopy(payload, 0, out, 32, payload.size)
        return out
    }

    @Test
    fun assetNameAndIdValidation_rejectsCustomTraversalAndMalformedNames() {
        assertTrue(isSafeBuiltinAnchorId("voxcpm_default"))
        assertTrue(isSafeBuiltinAnchorId("narrator-01"))
        assertTrue(isSafeBuiltinAnchorId("a".repeat(48)))

        assertFalse(isSafeBuiltinAnchorId(""))
        assertFalse(isSafeBuiltinAnchorId("a".repeat(49)))
        assertFalse(isSafeBuiltinAnchorId("custom_"))
        assertFalse(isSafeBuiltinAnchorId("custom_abc123"))
        assertFalse(isSafeBuiltinAnchorId("../evil"))
        assertFalse(isSafeBuiltinAnchorId("Upper"))
        assertFalse(isSafeBuiltinAnchorId("sub/voice"))

        assertTrue(isSafeBundledAnchorAssetName("voxcpm_default.bbvoice"))
        assertFalse(isSafeBundledAnchorAssetName("custom_abc.bbvoice"))
        assertFalse(isSafeBundledAnchorAssetName("../voxcpm_default.bbvoice"))
        assertFalse(isSafeBundledAnchorAssetName("voxcpm_default.BBVOICE"))
        assertFalse(isSafeBundledAnchorAssetName("voxcpm_default.txt"))
        assertFalse(isSafeBundledAnchorAssetName(".bbvoice"))
    }

    @Test
    fun seedBundledBuiltinAnchors_seedsAtomicallyNeverOverwritesAndIsolatesCustomVoices() {
        val tempRoot = Files.createTempDirectory("bellbird_anchor_seed_test").toFile()
        try {
            val voicesDir = File(tempRoot, "voices").apply { mkdirs() }
            val studioBytes = buildValidBbvoice("voxcpm_default", fillByte = 0x3C)
            val existingBytes = buildValidBbvoice("narrator_a", fillByte = 0x2A)
            val replacementBytes = buildValidBbvoice("narrator_a", fillByte = 0x55)

            // Pre-populate an existing anchor for narrator_a that MUST NOT be overwritten
            val anchorsDir = File(voicesDir, "anchors").apply { mkdirs() }
            val existingFile = File(anchorsDir, "narrator_a.bbvoice")
            existingFile.writeBytes(existingBytes)

            val assets = mapOf(
                "voxcpm_default.bbvoice" to studioBytes,
                "narrator_a.bbvoice" to replacementBytes,
                "custom_should_skip.bbvoice" to studioBytes,
                "../escape.bbvoice" to studioBytes,
                "empty_voice.bbvoice" to ByteArray(0),
                "corrupt_voice.bbvoice" to "NOT_A_BBVOICE".toByteArray(),
                "oversized_voice.bbvoice" to ByteArray(256 * 1024 + 16),
                "readme.txt" to "ignore".toByteArray(),
            )

            val seeded = seedBundledBuiltinAnchors(
                voicesDir = voicesDir,
                assetNames = assets.keys.toList(),
                openAsset = { name -> ByteArrayInputStream(assets.getValue(name)) },
            )
            assertEquals(1, seeded)

            val defaultDest = File(anchorsDir, "voxcpm_default.bbvoice")
            assertTrue(defaultDest.isFile)
            assertArrayEquals(studioBytes, defaultDest.readBytes())
            assertArrayEquals(existingBytes, existingFile.readBytes())

            // Rejected assets must not be written
            assertFalse(File(anchorsDir, "custom_should_skip.bbvoice").exists())
            assertFalse(File(anchorsDir, "empty_voice.bbvoice").exists())
            assertFalse(File(anchorsDir, "corrupt_voice.bbvoice").exists())
            assertFalse(File(anchorsDir, "oversized_voice.bbvoice").exists())
            assertFalse(File(voicesDir, "escape.bbvoice").exists())

            // Re-running seeding is a clean no-op
            val secondPass = seedBundledBuiltinAnchors(
                voicesDir = voicesDir,
                assetNames = assets.keys.toList(),
                openAsset = { name -> ByteArrayInputStream(assets.getValue(name)) },
            )
            assertEquals(0, secondPass)

            // Verify hasPersistedVoiceAnchor validates both built-in anchors/ and custom top-level files
            assertTrue(hasPersistedVoiceAnchor(voicesDir, "voxcpm_default"))
            assertTrue(hasPersistedVoiceAnchor(voicesDir, "narrator_a"))
            assertFalse(hasPersistedVoiceAnchor(voicesDir, "missing_voice"))
            assertFalse(hasPersistedVoiceAnchor(voicesDir, "../voxcpm_default"))

            val customFile = File(voicesDir, "custom_abc123.bbvoice")
            assertFalse(hasPersistedVoiceAnchor(voicesDir, "custom_abc123"))
            customFile.writeBytes(buildValidBbvoice("custom_abc123"))
            assertTrue(hasPersistedVoiceAnchor(voicesDir, "custom_abc123"))
        } finally {
            tempRoot.deleteRecursively()
        }
    }

    @Test
    fun hasPersistedVoiceAnchor_rejectsCorruptTruncatedWrongMagicAndBadCrcFiles() {
        val tempRoot = Files.createTempDirectory("bellbird_anchor_corrupt_test").toFile()
        try {
            val voicesDir = File(tempRoot, "voices").apply { mkdirs() }
            val anchorsDir = File(voicesDir, "anchors").apply { mkdirs() }
            val valid = buildValidBbvoice("voxcpm_default")

            val badMagic = valid.copyOf().also { it[0] = 'X'.code.toByte() }
            File(anchorsDir, "bad_magic.bbvoice").writeBytes(badMagic)
            assertFalse(hasPersistedVoiceAnchor(voicesDir, "bad_magic"))

            val badVersion = valid.copyOf()
            ByteBuffer.wrap(badVersion, 0, 32).order(ByteOrder.LITTLE_ENDIAN).putInt(8, 2)
            File(anchorsDir, "bad_version.bbvoice").writeBytes(badVersion)
            assertFalse(hasPersistedVoiceAnchor(voicesDir, "bad_version"))

            val badArch = valid.copyOf()
            ByteBuffer.wrap(badArch, 0, 32).order(ByteOrder.LITTLE_ENDIAN).putInt(12, 99)
            File(anchorsDir, "bad_arch.bbvoice").writeBytes(badArch)
            assertFalse(hasPersistedVoiceAnchor(voicesDir, "bad_arch"))

            val truncated = valid.copyOf(valid.size - 4)
            File(anchorsDir, "truncated.bbvoice").writeBytes(truncated)
            assertFalse(hasPersistedVoiceAnchor(voicesDir, "truncated"))

            val badCrc = valid.copyOf().also { it[it.lastIndex] = (it[it.lastIndex].toInt() xor 0xFF).toByte() }
            File(anchorsDir, "bad_crc.bbvoice").writeBytes(badCrc)
            assertFalse(hasPersistedVoiceAnchor(voicesDir, "bad_crc"))

            // Non-zero reserved field (bytes 22..24) must be rejected even with matching CRC32.
            val badReserved = valid.copyOf()
            ByteBuffer.wrap(badReserved, 0, 32).order(ByteOrder.LITTLE_ENDIAN).putShort(22, 1)
            File(anchorsDir, "bad_reserved.bbvoice").writeBytes(badReserved)
            assertFalse(hasPersistedVoiceAnchor(voicesDir, "bad_reserved"))

            // Empty metadata (metaLen == 0) must be rejected even with matching length & CRC32.
            val emptyMetaLatents = ByteArray(2 * 4 * 64 * 2) { 0x3C }
            val emptyMetaCrc = CRC32().apply { update(emptyMetaLatents) }.value.toInt()
            val emptyMeta = ByteArray(32 + emptyMetaLatents.size)
            "BBVC0001".toByteArray(Charsets.US_ASCII).copyInto(emptyMeta, 0)
            ByteBuffer.wrap(emptyMeta, 0, 32).order(ByteOrder.LITTLE_ENDIAN).apply {
                putInt(8, 1)
                putInt(12, 2)
                putShort(16, 4)
                putShort(18, 64)
                putShort(20, 2)
                putShort(22, 0)
                putInt(24, 0)
                putInt(28, emptyMetaCrc)
            }
            System.arraycopy(emptyMetaLatents, 0, emptyMeta, 32, emptyMetaLatents.size)
            File(anchorsDir, "empty_meta.bbvoice").writeBytes(emptyMeta)
            assertFalse(hasPersistedVoiceAnchor(voicesDir, "empty_meta"))

            val garbage = "not a real bbvoice".toByteArray()
            File(anchorsDir, "garbage.bbvoice").writeBytes(garbage)
            assertFalse(hasPersistedVoiceAnchor(voicesDir, "garbage"))

            File(anchorsDir, "oversized.bbvoice").writeBytes(ByteArray(256 * 1024 + 64))
            assertFalse(hasPersistedVoiceAnchor(voicesDir, "oversized"))
        } finally {
            tempRoot.deleteRecursively()
        }
    }

    @Test
    fun seedAndLookup_rejectSymlinks() {
        val tempRoot = Files.createTempDirectory("bellbird_anchor_symlink_test").toFile()
        try {
            val voicesDir = File(tempRoot, "voices").apply { mkdirs() }
            val anchorsDir = File(voicesDir, "anchors").apply { mkdirs() }
            val outsideBytes = buildValidBbvoice("sym_voice", fillByte = 0x11)
            val outsideTarget = File(tempRoot, "outside.bbvoice").apply {
                writeBytes(outsideBytes)
            }
            val symAnchor = File(anchorsDir, "sym_voice.bbvoice")
            Files.createSymbolicLink(symAnchor.toPath(), outsideTarget.toPath())

            assertFalse(hasPersistedVoiceAnchor(voicesDir, "sym_voice"))
            val seeded = seedBundledBuiltinAnchors(
                voicesDir = voicesDir,
                assetNames = listOf("sym_voice.bbvoice"),
                openAsset = { ByteArrayInputStream(buildValidBbvoice("sym_voice", fillByte = 0x77)) },
            )
            assertEquals(0, seeded)
            assertArrayEquals(outsideBytes, outsideTarget.readBytes())
        } finally {
            tempRoot.deleteRecursively()
        }
    }
}
