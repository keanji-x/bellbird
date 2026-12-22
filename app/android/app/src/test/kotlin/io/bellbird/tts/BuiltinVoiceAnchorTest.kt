package io.bellbird.tts

import io.bellbird.tts.roles.hasPersistedVoiceAnchor
import io.bellbird.tts.roles.isSafeBuiltinAnchorId
import io.bellbird.tts.roles.isSafeBundledAnchorAssetName
import io.bellbird.tts.roles.seedBundledBuiltinAnchors
import java.io.ByteArrayInputStream
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.file.Files
import java.util.zip.CRC32
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class BuiltinVoiceAnchorTest {

    private fun buildValidAnchorWav(
        voiceId: String,
        sampleRate: Int = 48_000,
        numSamples: Int = 480,
        fillByte: Byte = 0x3C,
        origin: String = "Bundled",
    ): ByteArray {
        val metaJson =
            """{"schema_version":1,"origin":"$origin","voice_id":"$voiceId","display_name":"Test","language_tag":"zh-CN","preview_text":"test","created_at_ms":1700000000000}"""
                .toByteArray(Charsets.UTF_8)
        val pcmBytes = ByteArray(numSamples * 2) { fillByte }
        val crcPrefix = ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN)
            .putInt(sampleRate).putInt(pcmBytes.size).array()
        val crc = CRC32().apply {
            update(crcPrefix)
            update(pcmBytes)
            update(metaJson)
        }.value.toInt()
        val bbanLen = 8 + metaJson.size
        val bbanPad = bbanLen and 1
        val riffBodyLen = 4 + 24 + 8 + pcmBytes.size + 8 + bbanLen + bbanPad
        val out = ByteArray(8 + riffBodyLen)
        val le = ByteBuffer.wrap(out).order(ByteOrder.LITTLE_ENDIAN)
        "RIFF".toByteArray(Charsets.US_ASCII).copyInto(out, 0)
        le.putInt(4, riffBodyLen)
        "WAVE".toByteArray(Charsets.US_ASCII).copyInto(out, 8)
        "fmt ".toByteArray(Charsets.US_ASCII).copyInto(out, 12)
        le.putInt(16, 16)
        le.putShort(20, 1)
        le.putShort(22, 1)
        le.putInt(24, sampleRate)
        le.putInt(28, sampleRate * 2)
        le.putShort(32, 2)
        le.putShort(34, 16)
        "data".toByteArray(Charsets.US_ASCII).copyInto(out, 36)
        le.putInt(40, pcmBytes.size)
        pcmBytes.copyInto(out, 44)
        val bbanOff = 44 + pcmBytes.size
        "bban".toByteArray(Charsets.US_ASCII).copyInto(out, bbanOff)
        le.putInt(bbanOff + 4, bbanLen)
        le.putShort(bbanOff + 8, 1)
        le.putShort(bbanOff + 10, 0)
        le.putInt(bbanOff + 12, crc)
        metaJson.copyInto(out, bbanOff + 16)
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

        assertTrue(isSafeBundledAnchorAssetName("voxcpm_default.wav"))
        assertFalse(isSafeBundledAnchorAssetName("custom_abc.wav"))
        assertFalse(isSafeBundledAnchorAssetName("../voxcpm_default.wav"))
        assertFalse(isSafeBundledAnchorAssetName("voxcpm_default.WAV"))
        assertFalse(isSafeBundledAnchorAssetName("voxcpm_default.bbvoice"))
        assertFalse(isSafeBundledAnchorAssetName(".wav"))
    }

    @Test
    fun seedBundledBuiltinAnchors_syncsUpdatesWithdrawsStaleAndIsolatesCustomVoices() {
        val tempRoot = Files.createTempDirectory("bellbird_anchor_seed_test").toFile()
        try {
            val voicesDir = File(tempRoot, "voices").apply { mkdirs() }
            val studioBytes = buildValidAnchorWav("voxcpm_default", fillByte = 0x3C, origin = "ColdGen")
            val localColdGenBytes = buildValidAnchorWav("voxcpm_default", fillByte = 0x22, origin = "ColdGen")
            val existingBytes = buildValidAnchorWav("narrator_a", fillByte = 0x2A)
            val replacementBytes = buildValidAnchorWav("narrator_a", fillByte = 0x55)
            val staleBytes = buildValidAnchorWav("old_pack_voice", fillByte = 0x19)

            val localAnchorsDir = File(voicesDir, "anchors").apply { mkdirs() }
            val localColdGenFile = File(localAnchorsDir, "voxcpm_default.wav").apply {
                writeBytes(localColdGenBytes)
            }
            val bundledDir = File(voicesDir, "bundled_anchors").apply { mkdirs() }
            val existingFile = File(bundledDir, "narrator_a.wav").apply { writeBytes(existingBytes) }
            val staleFile = File(bundledDir, "old_pack_voice.wav").apply { writeBytes(staleBytes) }
            val customFile = File(voicesDir, "custom_abc123.wav")
            customFile.writeBytes(buildValidAnchorWav("custom_abc123"))

            val assets = mapOf(
                "voxcpm_default.wav" to studioBytes,
                "narrator_a.wav" to replacementBytes,
                "custom_should_skip.wav" to studioBytes,
                "../escape.wav" to studioBytes,
                "empty_voice.wav" to ByteArray(0),
                "corrupt_voice.wav" to "NOT_A_WAV".toByteArray(),
                "oversized_voice.wav" to ByteArray(1_310_720 + 16),
                "readme.txt" to "ignore".toByteArray(),
            )

            // Both new seed (`voxcpm_default.wav`) and changed seed (`narrator_a.wav`) are synced into
            // `bundled_anchors/`; stale `old_pack_voice.wav` is withdrawn; same-name local ColdGen in
            // `anchors/voxcpm_default.wav` and custom voices are NEVER overwritten.
            val seeded = seedBundledBuiltinAnchors(
                voicesDir = voicesDir,
                assetNames = assets.keys.toList(),
                openAsset = { name -> ByteArrayInputStream(assets.getValue(name)) },
            )
            assertEquals(2, seeded)

            val defaultDest = File(bundledDir, "voxcpm_default.wav")
            assertTrue(defaultDest.isFile)
            assertArrayEquals(studioBytes, defaultDest.readBytes())
            assertArrayEquals(localColdGenBytes, localColdGenFile.readBytes())
            assertArrayEquals(replacementBytes, existingFile.readBytes())
            assertFalse(staleFile.exists())
            assertTrue(customFile.isFile)

            assertFalse(File(bundledDir, "custom_should_skip.wav").exists())
            assertFalse(File(bundledDir, "empty_voice.wav").exists())
            assertFalse(File(bundledDir, "corrupt_voice.wav").exists())
            assertFalse(File(bundledDir, "oversized_voice.wav").exists())
            assertFalse(File(voicesDir, "escape.wav").exists())

            // Re-running with identical bytes is a zero-write no-op.
            assertEquals(
                0,
                seedBundledBuiltinAnchors(
                    voicesDir = voicesDir,
                    assetNames = assets.keys.toList(),
                    openAsset = { name -> ByteArrayInputStream(assets.getValue(name)) },
                ),
            )

            assertTrue(hasPersistedVoiceAnchor(voicesDir, "voxcpm_default"))
            assertTrue(hasPersistedVoiceAnchor(voicesDir, "narrator_a"))
            assertFalse(hasPersistedVoiceAnchor(voicesDir, "missing_voice"))
            assertFalse(hasPersistedVoiceAnchor(voicesDir, "../voxcpm_default"))
            assertTrue(hasPersistedVoiceAnchor(voicesDir, "custom_abc123"))

            // Switching to a seedless ModelPack or local model withdraws ALL bundled seeds
            // (even one carrying ColdGen origin), while preserving the same-name local ColdGen
            // file in `anchors/` and custom voices.
            assertEquals(
                0,
                seedBundledBuiltinAnchors(
                    voicesDir = voicesDir,
                    assetNames = emptyList(),
                    openAsset = { throw AssertionError("unused") },
                ),
            )
            assertFalse(defaultDest.exists())
            assertFalse(existingFile.exists())
            assertArrayEquals(localColdGenBytes, localColdGenFile.readBytes())
            assertTrue(hasPersistedVoiceAnchor(voicesDir, "voxcpm_default"))
            assertFalse(hasPersistedVoiceAnchor(voicesDir, "narrator_a"))
            assertTrue(customFile.isFile)
        } finally {
            tempRoot.deleteRecursively()
        }
    }

    @Test
    fun hasPersistedVoiceAnchor_rejectsCorruptTruncatedWrongVersionAndBadCrcFiles() {
        val tempRoot = Files.createTempDirectory("bellbird_anchor_corrupt_test").toFile()
        try {
            val voicesDir = File(tempRoot, "voices").apply { mkdirs() }
            val anchorsDir = File(voicesDir, "anchors").apply { mkdirs() }
            val valid = buildValidAnchorWav("voxcpm_default")

            File(anchorsDir, "bad_magic.wav").writeBytes(valid.copyOf().also { it[0] = 'X'.code.toByte() })
            assertFalse(hasPersistedVoiceAnchor(voicesDir, "bad_magic"))

            val bbanOff = 44 + 480 * 2
            val badVersion = valid.copyOf()
            ByteBuffer.wrap(badVersion).order(ByteOrder.LITTLE_ENDIAN).putShort(bbanOff + 8, 2)
            File(anchorsDir, "bad_version.wav").writeBytes(badVersion)
            assertFalse(hasPersistedVoiceAnchor(voicesDir, "bad_version"))

            val badReserved = valid.copyOf()
            ByteBuffer.wrap(badReserved).order(ByteOrder.LITTLE_ENDIAN).putShort(bbanOff + 10, 1)
            File(anchorsDir, "bad_reserved.wav").writeBytes(badReserved)
            assertFalse(hasPersistedVoiceAnchor(voicesDir, "bad_reserved"))

            File(anchorsDir, "truncated.wav").writeBytes(valid.copyOf(valid.size - 4))
            assertFalse(hasPersistedVoiceAnchor(voicesDir, "truncated"))

            File(anchorsDir, "bad_crc.wav").writeBytes(
                valid.copyOf().also { it[44] = (it[44].toInt() xor 0x01).toByte() },
            )
            assertFalse(hasPersistedVoiceAnchor(voicesDir, "bad_crc"))

            File(anchorsDir, "oversized.wav").writeBytes(ByteArray(1_310_720 + 64))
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
            val bundledDir = File(voicesDir, "bundled_anchors").apply { mkdirs() }
            val outsideBytes = buildValidAnchorWav("sym_voice", fillByte = 0x11)
            val outsideTarget = File(tempRoot, "outside.wav").apply { writeBytes(outsideBytes) }
            val symAnchor = File(bundledDir, "sym_voice.wav")
            Files.createSymbolicLink(symAnchor.toPath(), outsideTarget.toPath())

            assertFalse(hasPersistedVoiceAnchor(voicesDir, "sym_voice"))
            val seeded = seedBundledBuiltinAnchors(
                voicesDir = voicesDir,
                assetNames = listOf("sym_voice.wav"),
                openAsset = { ByteArrayInputStream(buildValidAnchorWav("sym_voice", fillByte = 0x77)) },
            )
            assertEquals(0, seeded)
            assertArrayEquals(outsideBytes, outsideTarget.readBytes())
        } finally {
            tempRoot.deleteRecursively()
        }
    }
}
