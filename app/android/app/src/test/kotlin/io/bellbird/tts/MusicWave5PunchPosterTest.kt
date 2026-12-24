package io.bellbird.tts

import io.bellbird.tts.music.BraunPunchCodec
import io.bellbird.tts.music.BraunPunchOpticalDecoder
import io.bellbird.tts.music.DecodedRaster
import io.bellbird.tts.music.MusicFavoritesStore
import io.bellbird.tts.music.MusicPosterBridge
import io.bellbird.tts.music.MusicPosterPathGuard
import io.bellbird.tts.music.MusicSessionCache
import io.bellbird.tts.music.PunchCapacityExceededException
import io.bellbird.tts.music.PunchDecodeException
import io.bellbird.tts.music.PunchMatrix
import io.bellbird.tts.music.PunchPayload
import io.bellbird.tts.music.PunchTier
import java.io.ByteArrayInputStream
import java.io.ByteArrayOutputStream
import java.io.File
import java.nio.file.Files
import java.util.Base64
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.zip.Deflater
import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.cos
import kotlin.math.floor
import kotlin.math.hypot
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sin
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test

class MusicWave5PunchPosterTest {
    private data class PaletteColors(
        val name: String,
        val backdrop: Int,
        val bodyTop: Int,
        val bodyBottom: Int,
        val grillePlate: Int,
        val grilleBorder: Int,
        val dotOnOuter: Int,
        val dotOnCenter: Int,
        val dotOff: Int,
        val rivetGroove: Int,
        val rivetCap: Int,
        val rivetHex: Int,
        val accent: Int,
    )

    private class Raster(val width: Int, val height: Int, val pixels: IntArray = IntArray(width * height)) {
        fun fillRect(x0: Double, y0: Double, x1: Double, y1: Double, rgb: Int) {
            val argb = rgb or (0xFF shl 24)
            val ix0 = x0.roundToInt().coerceIn(0, width)
            val iy0 = y0.roundToInt().coerceIn(0, height)
            val ix1 = x1.roundToInt().coerceIn(0, width)
            val iy1 = y1.roundToInt().coerceIn(0, height)
            for (y in iy0 until iy1) {
                val off = y * width
                for (x in ix0 until ix1) pixels[off + x] = argb
            }
        }

        /** Anti-aliased disc matching Skia/Canvas circle rasterization. */
        fun fillCircle(cx: Double, cy: Double, r: Double, rgb: Int) {
            val minX = floor(cx - r - 1.0).toInt().coerceIn(0, width - 1)
            val maxX = ceil(cx + r + 1.0).toInt().coerceIn(0, width - 1)
            val minY = floor(cy - r - 1.0).toInt().coerceIn(0, height - 1)
            val maxY = ceil(cy + r + 1.0).toInt().coerceIn(0, height - 1)
            val fr = (rgb ushr 16) and 0xFF
            val fg = (rgb ushr 8) and 0xFF
            val fb = rgb and 0xFF
            for (y in minY..maxY) {
                val rowOff = y * width
                val dy = (y + 0.5) - cy
                for (x in minX..maxX) {
                    val dx = (x + 0.5) - cx
                    val dist = hypot(dx, dy)
                    val cov = (r + 0.5 - dist).coerceIn(0.0, 1.0)
                    if (cov <= 0.0) continue
                    val bg = pixels[rowOff + x]
                    if (cov >= 1.0) {
                        pixels[rowOff + x] = rgb or (0xFF shl 24)
                    } else {
                        val inv = 1.0 - cov
                        val nr = (((bg ushr 16) and 0xFF) * inv + fr * cov).roundToInt().coerceIn(0, 255)
                        val ng = (((bg ushr 8) and 0xFF) * inv + fg * cov).roundToInt().coerceIn(0, 255)
                        val nb = ((bg and 0xFF) * inv + fb * cov).roundToInt().coerceIn(0, 255)
                        pixels[rowOff + x] = (0xFF shl 24) or (nr shl 16) or (ng shl 8) or nb
                    }
                }
            }
        }

        /** Regular hexagon centered at `(cx, cy)` with vertex radius `r`. */
        fun fillHexagon(cx: Double, cy: Double, r: Double, rgb: Int) {
            val vx = DoubleArray(6) { i -> cx + cos(i * Math.PI / 3.0) * r }
            val vy = DoubleArray(6) { i -> cy + sin(i * Math.PI / 3.0) * r }
            val minX = floor(cx - r - 1.0).toInt().coerceIn(0, width - 1)
            val maxX = ceil(cx + r + 1.0).toInt().coerceIn(0, width - 1)
            val minY = floor(cy - r - 1.0).toInt().coerceIn(0, height - 1)
            val maxY = ceil(cy + r + 1.0).toInt().coerceIn(0, height - 1)
            val argb = rgb or (0xFF shl 24)
            for (y in minY..maxY) {
                val py = y + 0.5
                val rowOff = y * width
                for (x in minX..maxX) {
                    val px = x + 0.5
                    var inside = false
                    var j = 5
                    for (i in 0 until 6) {
                        val cond = ((vy[i] > py) != (vy[j] > py)) &&
                            (px < (vx[j] - vx[i]) * (py - vy[i]) / ((vy[j] - vy[i]) + 1e-12) + vx[i])
                        if (cond) inside = !inside
                        j = i
                    }
                    if (inside) pixels[rowOff + x] = argb
                }
            }
        }
    }

    // Mirrors `BraunRadioChassisTheme.fromPalette(MorandiPalette.byIndex(i))` 1:1 (0..7).
    private val allPalettes = listOf(
        PaletteColors(
            name = "dustyRose",
            backdrop = 0x140A0B,
            bodyTop = 0x644345,
            bodyBottom = 0x291315,
            grillePlate = 0x271314,
            grilleBorder = 0x050202,
            dotOnOuter = 0xF7EBEC,
            dotOnCenter = 0xF6AACD,
            dotOff = 0x392123,
            rivetGroove = 0x050101,
            rivetCap = 0xA58D8E,
            rivetHex = 0x050202,
            accent = 0xF6AACD,
        ),
        PaletteColors(
            name = "slateMist",
            backdrop = 0x060E13,
            bodyTop = 0x355162,
            bodyBottom = 0x091D28,
            grillePlate = 0x0A1C26,
            grilleBorder = 0x010305,
            dotOnOuter = 0xE7F0F5,
            dotOnCenter = 0x74D5E7,
            dotOff = 0x172C38,
            rivetGroove = 0x010305,
            rivetCap = 0x8397A3,
            rivetHex = 0x010305,
            accent = 0x74D5E7,
        ),
        PaletteColors(
            name = "sageAsh",
            backdrop = 0x060F0C,
            bodyTop = 0x345548,
            bodyBottom = 0x082018,
            grillePlate = 0x091E17,
            grilleBorder = 0x010302,
            dotOnOuter = 0xE7F1ED,
            dotOnCenter = 0x9FD59D,
            dotOff = 0x162F26,
            rivetGroove = 0x010302,
            rivetCap = 0x839A91,
            rivetHex = 0x010302,
            accent = 0x9FD59D,
        ),
        PaletteColors(
            name = "oatKhaki",
            backdrop = 0x292115,
            bodyTop = 0xF2E6D5,
            bodyBottom = 0xCEC2B0,
            grillePlate = 0xEADFCE,
            grilleBorder = 0xAEA392,
            dotOnOuter = 0x1E170B,
            dotOnCenter = 0x874201,
            dotOff = 0xDED3C1,
            rivetGroove = 0x1E170B,
            rivetCap = 0xE9DDCC,
            rivetHex = 0x1E170B,
            accent = 0x874201,
        ),
        PaletteColors(
            name = "lilacSmoke",
            backdrop = 0x0E0C14,
            bodyTop = 0x4F4863,
            bodyBottom = 0x1C1729,
            grillePlate = 0x1A1627,
            grilleBorder = 0x030205,
            dotOnOuter = 0xEFEDF6,
            dotOnCenter = 0xAEC1FF,
            dotOff = 0x2A2539,
            rivetGroove = 0x030205,
            rivetCap = 0x9591A4,
            rivetHex = 0x030205,
            accent = 0xAEC1FF,
        ),
        PaletteColors(
            name = "terracotta",
            backdrop = 0x140B07,
            bodyTop = 0x634538,
            bodyBottom = 0x28150C,
            grillePlate = 0x26140D,
            grilleBorder = 0x050201,
            dotOnOuter = 0xF6ECE8,
            dotOnCenter = 0xFEAAA7,
            dotOff = 0x38231A,
            rivetGroove = 0x050101,
            rivetCap = 0xA48E85,
            rivetHex = 0x050201,
            accent = 0xFEAAA7,
        ),
        PaletteColors(
            name = "celadonPorcelain",
            backdrop = 0x192525,
            bodyTop = 0xDAECED,
            bodyBottom = 0xB6C8C9,
            grillePlate = 0xD3E4E5,
            grilleBorder = 0x98A9AA,
            dotOnOuter = 0x0F1B1B,
            dotOnCenter = 0x0B6756,
            dotOff = 0xC7D8D9,
            rivetGroove = 0x0F1B1B,
            rivetCap = 0xD1E3E4,
            rivetHex = 0x0F1B1B,
            accent = 0x0B6756,
        ),
        PaletteColors(
            name = "indigoInk",
            backdrop = 0x090D14,
            bodyTop = 0x404E63,
            bodyBottom = 0x121B29,
            grillePlate = 0x121A27,
            grilleBorder = 0x020205,
            dotOnOuter = 0xEAEFF6,
            dotOnCenter = 0x8DCDF4,
            dotOff = 0x1F2939,
            rivetGroove = 0x010205,
            rivetCap = 0x8B95A4,
            rivetHex = 0x020205,
            accent = 0x8DCDF4,
        ),
    )

    private fun fnv32(bytes: ByteArray): Long {
        var h = 0x811c9dc5L
        for (b in bytes) {
            h = h xor (b.toLong() and 0xFFL)
            h = (h * 0x01000193L) and 0xFFFFFFFFL
        }
        return h
    }

    private fun ByteArray.toHex(): String = joinToString("") { "%02x".format(it.toInt() and 0xFF) }

    @Test
    fun codecMatchesDartGoldenVectorsBitForBit() {
        val raw = "末班车\u0000夜行电台\u0000温暖毛毡钢琴\u0000路灯拉长影子".toByteArray(Charsets.UTF_8)
        val payload = ByteArray(8 + raw.size)
        payload[0] = 0x83.toByte()
        payload[1] = 0x38
        payload[2] = 0x20
        payload[3] = 0xFF.toByte()
        payload[4] = 0x00
        payload[5] = 0x00
        payload[6] = 0x03
        payload[7] = 0xE9.toByte()
        System.arraycopy(raw, 0, payload, 8, raw.size)
        assertEquals(68, payload.size)

        val expected = mapOf(
            0 to Triple(163, "bb51000044d4f9833820ff00" to "c24ade2732dc38d304c49e7d", 0x5c0fe52bL),
            1 to Triple(280, "bb510100445ccb833820ff00" to "7f2c9665552b71b4c0f35f5d", 0x857a45ddL),
            2 to Triple(427, "bb51020044d4bc833820ff00" to "d602882206e7dc70eb849145", 0x05c96139L),
        )
        for (tier in PunchTier.entries) {
            val cw = BraunPunchCodec.encodeFrameBytes(tier, payload)
            val (len, headTail, fnv) = expected.getValue(tier.id)
            assertEquals("T${tier.id} len", len, cw.size)
            assertEquals("T${tier.id} head", headTail.first, cw.copyOfRange(0, 12).toHex())
            assertEquals("T${tier.id} tail", headTail.second, cw.copyOfRange(cw.size - 12, cw.size).toHex())
            assertEquals("T${tier.id} fnv", fnv, fnv32(cw))
        }

        // Cross-language Raw Deflate stream generated by Dart `ZLibCodec(raw: true, level: 9)`.
        val dartPayloadBytes = Base64.getDecoder().decode(
            "0zgg/wAAA+k1zU0KgkAYAFDXc63u0EZaBu0Cpb1SYJmkRRbqLDKk0LBRsh8M7TD2fTNzi1a9CzykF+7mojkpkFARO3x7B7dQ8JViuEMWIYvl5si9qjNM+V6L6QNqH4KsM0x8lpBQLCKIKkXtDzV9OCDiybjJ0LahKSH3cLmAdg/tXPofgv8L1xYGU/GxeFqLeC/OG6L2RmNtog+IMG5Ia2k50GZ8xb7NgYczDEK4Ln4=",
        )
        val cw = BraunPunchCodec.encodeFrameBytes(PunchTier.T1, dartPayloadBytes)
        BraunPunchCodec.applyMask(cw, PunchTier.T1.id)
        val decoded = BraunPunchCodec.decodeCodeword(PunchTier.T1, cw)
        assertTrue(decoded.isTrack)
        assertTrue(decoded.isRolling)
        assertFalse(decoded.usesBuiltinCaption)
        assertEquals(3, decoded.paletteIndex)
        assertEquals(93.6, decoded.frequencyMhz, 0.01)
        assertEquals(92, decoded.bpm)
        assertEquals(255, decoded.builtinStationIdx)
        assertEquals(1001L, decoded.seed)
        assertEquals("末班车", decoded.title)
        assertEquals("夜行电台", decoded.stationName)
        assertEquals("温暖毛毡钢琴、黑胶底噪、深夜氛围", decoded.caption)
        assertEquals("[Verse]\n路灯把影子拉得很长\n末班车摇晃过空街角\n[Chorus]\n耳机里循环你的晚安", decoded.lyrics)
    }

    @Test
    fun rsErrorInjectionRecoversUpToHalfEccAndRejectsBeyond() {
        val sample = PunchPayload(
            isTrack = true,
            isRolling = false,
            usesBuiltinCaption = false,
            paletteIndex = 2,
            frequencyMhz = 98.6,
            bpm = 104,
            builtinStationIdx = 255,
            seed = 0xCAFEBABEL,
            title = "雨夜电台",
            stationName = "松石台",
            caption = "analog synth, soft rain, midnight focus",
            lyrics = "窗外雨声轻敲玻璃\n旋律在房间里慢慢流淌",
        )
        val mat = BraunPunchCodec.encode(sample)
        val rawCw = BraunPunchCodec.encodeFrameBytes(mat.tier, BraunPunchCodec.serializePayloadBytes(sample))
        BraunPunchCodec.applyMask(rawCw, mat.tier.id)

        val maxErr = mat.tier.eccPerBlock / 2
        val damaged = rawCw.copyOf()
        for (i in 0 until maxErr) {
            val pos = i * mat.tier.rsBlocks
            damaged[pos] = (damaged[pos].toInt() xor 0xA5).toByte()
        }
        val repaired = BraunPunchCodec.decodeCodeword(mat.tier, damaged)
        assertEquals(sample, repaired)

        val overDamaged = rawCw.copyOf()
        for (i in 0..maxErr) {
            val pos = i * mat.tier.rsBlocks
            overDamaged[pos] = (overDamaged[pos].toInt() xor 0x5A).toByte()
        }
        try {
            BraunPunchCodec.decodeCodeword(mat.tier, overDamaged)
            fail("expected rs_uncorrectable")
        } catch (e: PunchDecodeException) {
            assertEquals("rs_uncorrectable", e.reason)
        }
    }

    @Test
    fun codecRejectsOverCapacityDecompressionBombAndBadHeaderFields() {
        val hugeLyrics = (0 until 60).joinToString("\n") { i ->
            "独特的第${i}段旋律 ${(i * 97) % 1000} abcdefghijklmnop"
        }
        val over = PunchPayload(
            isTrack = true,
            isRolling = false,
            usesBuiltinCaption = false,
            paletteIndex = 0,
            frequencyMhz = 95.2,
            bpm = 100,
            builtinStationIdx = 255,
            seed = 42,
            title = "超长诗篇",
            stationName = "测试台",
            caption = "felt piano",
            lyrics = hugeLyrics,
        )
        try {
            BraunPunchCodec.encode(over)
            fail("expected PunchCapacityExceededException")
        } catch (e: PunchCapacityExceededException) {
            assertTrue(e.requiredBytes > e.maxBytes)
        }

        // Decompression bomb: 10 KiB of zeros raw-deflates to ~20 bytes (< T0 max).
        val zeros = ByteArray(10 * 1024)
        val deflater = Deflater(Deflater.BEST_COMPRESSION, true)
        deflater.setInput(zeros)
        deflater.finish()
        val zout = ByteArrayOutputStream()
        val zbuf = ByteArray(256)
        while (!deflater.finished()) {
            val n = deflater.deflate(zbuf)
            if (n <= 0) break
            zout.write(zbuf, 0, n)
        }
        deflater.end()
        val bombBody = zout.toByteArray()
        assertTrue("compressed bomb fits T0", bombBody.size + 8 <= PunchTier.T0.maxPayloadBytes)
        val bombPayload = ByteArray(8 + bombBody.size)
        bombPayload[0] = 0x10
        bombPayload[1] = 20
        bombPayload[2] = 30
        bombPayload[3] = 255.toByte()
        System.arraycopy(bombBody, 0, bombPayload, 8, bombBody.size)
        val bombCw = BraunPunchCodec.encodeFrameBytes(PunchTier.T0, bombPayload)
        BraunPunchCodec.applyMask(bombCw, PunchTier.T0.id)
        try {
            BraunPunchCodec.decodeCodeword(PunchTier.T0, bombCw)
            fail("expected decompressed_too_large")
        } catch (e: PunchDecodeException) {
            assertEquals("decompressed_too_large", e.reason)
        }

        val badCases = listOf(
            "invalid_palette" to byteArrayOf(0x09, 10, 10, 0, 0, 0, 0, 0, 0, 0, 0),
            "header_out_of_range" to byteArrayOf(0x00, 220.toByte(), 10, 0, 0, 0, 0, 0, 0, 0, 0),
            "header_out_of_range" to byteArrayOf(0x00, 10, 150.toByte(), 0, 0, 0, 0, 0, 0, 0, 0),
            "invalid_station_index" to byteArrayOf(0x00, 10, 10, 99, 0, 0, 0, 0, 0, 0, 0),
            "contradictory_builtin_flag" to byteArrayOf(0x20, 10, 10, 255.toByte(), 0, 0, 0, 0, 0, 0, 0),
            "invalid_utf8" to byteArrayOf(0x00, 10, 10, 255.toByte(), 0, 0, 0, 0, 0xFF.toByte(), 0xFE.toByte(), 0),
            "invalid_field_count" to byteArrayOf(0x00, 10, 10, 255.toByte(), 0, 0, 0, 0, 'a'.code.toByte(), 0, 'b'.code.toByte()),
        )
        for ((expectedReason, rawPayload) in badCases) {
            val cw = BraunPunchCodec.encodeFrameBytes(PunchTier.T0, rawPayload)
            BraunPunchCodec.applyMask(cw, PunchTier.T0.id)
            try {
                BraunPunchCodec.decodeCodeword(PunchTier.T0, cw)
                fail("expected $expectedReason")
            } catch (e: PunchDecodeException) {
                assertEquals(expectedReason, e.reason)
            }
        }

        // Encode-side contradictory builtin flag must be rejected immediately.
        try {
            BraunPunchCodec.encode(
                PunchPayload(
                    isTrack = false,
                    isRolling = false,
                    usesBuiltinCaption = true,
                    paletteIndex = 1,
                    frequencyMhz = 93.6,
                    bpm = 92,
                    builtinStationIdx = 255,
                    seed = 0,
                    title = "bad",
                    stationName = "FM",
                    caption = "stereo",
                    lyrics = "",
                ),
            )
            fail("expected contradictory_builtin_flag on encode")
        } catch (e: PunchDecodeException) {
            assertEquals("contradictory_builtin_flag", e.reason)
        }
    }

    @Test
    fun codecRejects2049And4096CharsWithoutSilentTruncation() {
        for (len in listOf(2049, 4096)) {
            val over = PunchPayload(
                isTrack = true,
                isRolling = false,
                usesBuiltinCaption = false,
                paletteIndex = 1,
                frequencyMhz = 93.6,
                bpm = 92,
                builtinStationIdx = 255,
                seed = 7,
                title = "long",
                stationName = "FM",
                caption = "felt piano",
                lyrics = "A".repeat(len),
            )
            try {
                BraunPunchCodec.encode(over)
                fail("expected PunchCapacityExceededException for len=$len")
            } catch (e: PunchCapacityExceededException) {
                assertEquals(len, e.requiredBytes)
                assertEquals(BraunPunchCodec.MAX_LYRICS_CHARS, e.maxBytes)
            }
        }
    }

    @Test
    fun opticalDecoderPassesAll8PalettesAll3TiersWithJpeg70ResizeRotateAndCrop() {
        val payloadsByTier = listOf(
            // T0
            PunchPayload(
                isTrack = false,
                isRolling = false,
                usesBuiltinCaption = true,
                paletteIndex = 0,
                frequencyMhz = 88.4,
                bpm = 84,
                builtinStationIdx = 0,
                seed = 101,
                title = "深夜钢琴",
                stationName = "",
                caption = "",
                lyrics = "",
            ),
            // T1
            PunchPayload(
                isTrack = true,
                isRolling = true,
                usesBuiltinCaption = false,
                paletteIndex = 1,
                frequencyMhz = 93.6,
                bpm = 92,
                builtinStationIdx = 255,
                seed = 1001,
                title = "末班车",
                stationName = "夜行电台",
                caption = "温暖毛毡钢琴、黑胶底噪、深夜氛围",
                lyrics = "[Verse]\n路灯把影子拉得很长\n末班车摇晃过空街角\n[Chorus]\n耳机里循环你的晚安",
            ),
            // T2
            PunchPayload(
                isTrack = true,
                isRolling = false,
                usesBuiltinCaption = false,
                paletteIndex = 3,
                frequencyMhz = 106.2,
                bpm = 118,
                builtinStationIdx = 255,
                seed = 9001,
                title = "雨夜归程",
                stationName = "暮烟电台",
                caption = "rainy night electric piano and brushed drums",
                lyrics = "窗外细雨沿着屋檐轻轻滴落\n" +
                    "老式收音机飘出微温的磁带声\n" +
                    "你转身把伞留在了地铁站出口\n" +
                    "路灯把潮湿柏油路染成琥珀色\n" +
                    "咖啡杯里的波纹映着城市霓虹\n" +
                    "深夜末班车摇晃过安静的桥洞",
            ),
        )

        var checks = 0
        val failures = mutableListOf<String>()
        for ((tierIdx, basePayload) in payloadsByTier.withIndex()) {
            val expectedTier = PunchTier.entries[tierIdx]
            for (palIdx in allPalettes.indices) {
                val payload = basePayload.copy(paletteIndex = palIdx)
                val mat = BraunPunchCodec.encode(payload)
                assertEquals(expectedTier, mat.tier)
                val pal = allPalettes[palIdx]
                val label = "T${tierIdx}_${pal.name}"

                val full = renderPosterBitmap(mat, pal, width = 1080, height = 1440)
                fun check(caseName: String, img: Raster, expectRot: Int? = null) {
                    checks++
                    val r = BraunPunchOpticalDecoder.decode(img.pixels, img.width, img.height)
                    if (r == null) {
                        failures.add("$label $caseName: null")
                    } else if (r.payload != payload) {
                        failures.add("$label $caseName: payload mismatch")
                    } else if (r.tier != expectedTier) {
                        failures.add("$label $caseName: tier ${r.tier} != $expectedTier")
                    } else if (expectRot != null && r.rotationDeg != expectRot) {
                        failures.add("$label $caseName: rot ${r.rotationDeg} != $expectRot")
                    }
                }
                check("clean", full)
                val jpeg720 = jpegCompressViaJdk(resizeBilinear(full, 720, 960), quality = 0.70f)
                check("jpeg70+720w", jpeg720)
                for (deg in listOf(90, 180, 270)) {
                    check("rot=$deg", rotateRightAngles(jpeg720, deg), expectRot = deg)
                }
                val cropped = jpegCompressViaJdk(cropGrilleRegion(jpeg720), quality = 0.70f)
                check("crop", cropped)
            }
        }
        assertEquals(8 * 3 * 6, checks)
        if (failures.isNotEmpty()) {
            fail("${failures.size}/$checks failed:\n" + failures.joinToString("\n"))
        }
    }

    @Test
    fun opticalDecoderPassesAstra540x720Jpeg70T0All8Palettes() {
        val basePayload = PunchPayload(
            isTrack = true,
            isRolling = true,
            usesBuiltinCaption = false,
            paletteIndex = 3,
            frequencyMhz = 93.6,
            bpm = 92,
            builtinStationIdx = 255,
            seed = 1001,
            title = "abc",
            stationName = "FM",
            caption = "stereo",
            lyrics = "",
        )
        val failures = mutableListOf<String>()
        for (palIdx in allPalettes.indices) {
            val payload = basePayload.copy(paletteIndex = palIdx)
            val mat = BraunPunchCodec.encode(payload)
            assertEquals(PunchTier.T0, mat.tier)
            val pal = allPalettes[palIdx]
            val full = renderPosterBitmap(mat, pal, width = 1080, height = 1440)
            val j540 = jpegCompressViaJdk(resizeBilinear(full, 540, 720), quality = 0.70f)
            for (deg in listOf(0, 90, 180, 270)) {
                val img = if (deg == 0) j540 else rotateRightAngles(j540, deg)
                val decoded = BraunPunchOpticalDecoder.decode(img.pixels, img.width, img.height)
                if (decoded == null) {
                    failures.add("540x720 Q70 T0 ${pal.name} rot=$deg: null")
                } else if (decoded.payload != payload) {
                    failures.add("540x720 Q70 T0 ${pal.name} rot=$deg: payload mismatch")
                } else if (decoded.rotationDeg != deg) {
                    failures.add("540x720 Q70 T0 ${pal.name} rot=$deg: got rot=${decoded.rotationDeg}")
                }
            }
        }
        if (failures.isNotEmpty()) {
            fail(failures.joinToString("\n"))
        }
    }

    @Test
    fun posterBridgeDecodePipelineHandlesNullBoundsSingleOpenAndLimits() {
        val payload = PunchPayload(
            isTrack = true,
            isRolling = false,
            usesBuiltinCaption = false,
            paletteIndex = 3,
            frequencyMhz = 93.6,
            bpm = 92,
            builtinStationIdx = 255,
            seed = 1001,
            title = "末班车",
            stationName = "夜行台",
            caption = "felt piano",
            lyrics = "路灯拉长影子",
        )
        val mat = BraunPunchCodec.encode(payload)
        val raster = renderPosterBitmap(mat, allPalettes[3], width = 720, height = 960)
        val pngBytes = encodePngViaJdk(raster)

        val openCount = AtomicInteger(0)
        val recycled = AtomicBoolean(false)
        val boundsProbed = AtomicBoolean(false)
        val result = MusicPosterBridge.decodePosterFromStream(
            openStream = {
                openCount.incrementAndGet()
                ByteArrayInputStream(pngBytes)
            },
            probeBounds = { bytes ->
                boundsProbed.set(true)
                val img = decodeImageViaJdk(bytes)
                img.width to img.height
            },
            decodeBitmap = { bytes, sampleSize ->
                assertEquals(1, sampleSize)
                val img = decodeImageViaJdk(bytes)
                object : DecodedRaster {
                    override val width: Int get() = img.width
                    override val height: Int get() = img.height
                    override fun readPixels(): IntArray = img.pixels
                    override fun recycle() {
                        recycled.set(true)
                    }
                }
            },
        )
        assertEquals(1, openCount.get())
        assertTrue(boundsProbed.get())
        assertTrue(recycled.get())
        assertNotNull(result)
        assertEquals(true, result!!["ok"])
        @Suppress("UNCHECKED_CAST")
        val decodedMap = result["payload"] as Map<String, Any?>
        assertEquals("末班车", decodedMap["title"])
        assertEquals(1001L, decodedMap["seed"])

        // Reject oversized stream (> maxBytes).
        val oversized = MusicPosterBridge.decodePosterFromStream(
            openStream = { ByteArrayInputStream(ByteArray(32)) },
            maxBytes = 16,
            probeBounds = { fail("should not probe oversized stream"); 0 to 0 },
            decodeBitmap = { _, _ -> fail("should not decode oversized stream"); null },
        )
        assertNull(oversized)

        // Reject final bitmap exceeding max side (2400px) and still recycle it.
        val recycledOversized = AtomicBoolean(false)
        val rejectedDim = MusicPosterBridge.decodePosterFromStream(
            openStream = { ByteArrayInputStream(byteArrayOf(1, 2, 3)) },
            probeBounds = { 100 to 100 },
            decodeBitmap = { _, _ ->
                object : DecodedRaster {
                    override val width: Int get() = 2401
                    override val height: Int get() = 100
                    override fun readPixels(): IntArray = throw AssertionError("must reject before readPixels")
                    override fun recycle() {
                        recycledOversized.set(true)
                    }
                }
            },
        )
        assertNull(rejectedDim)
        assertTrue(recycledOversized.get())

        // URI scheme checks.
        assertTrue(MusicPosterPathGuard.isAllowedImportScheme("content"))
        assertTrue(MusicPosterPathGuard.isAllowedImportScheme("CONTENT"))
        assertFalse(MusicPosterPathGuard.isAllowedImportScheme("file"))
        assertFalse(MusicPosterPathGuard.isAllowedImportScheme("http"))
        assertFalse(MusicPosterPathGuard.isAllowedImportScheme(null))
    }

    @Test
    fun pathGuardBlocksTraversalSymlinksAndUnexpectedKinds() {
        val root = Files.createTempDirectory("bb_poster_guard").toFile()
        try {
            val filesDir = File(root, "files").apply { mkdirs() }
            val cacheDir = File(root, "cache").apply { mkdirs() }
            val favDir = File(filesDir, MusicPosterPathGuard.DIR_FAVORITES).apply { mkdirs() }
            val sessDir = File(filesDir, MusicPosterPathGuard.DIR_SESSION_CACHE).apply { mkdirs() }
            val outsideFile = File(root, "secret.wav").apply { writeBytes(byteArrayOf(1, 2, 3)) }
            val validFav = File(favDir, "fav_ok-1.wav").apply { writeBytes(byteArrayOf(1, 2, 3)) }
            val validCached = File(sessDir, "cached_ok-2.wav").apply { writeBytes(byteArrayOf(1, 2, 3)) }
            File(favDir, "not_wav.txt").writeText("no")
            Files.createSymbolicLink(File(favDir, "sym_escape.wav").toPath(), outsideFile.toPath())

            assertEquals(validFav.canonicalFile, MusicPosterPathGuard.resolveShareableWav(filesDir, "favorite", "fav_ok-1"))
            assertEquals(validCached.canonicalFile, MusicPosterPathGuard.resolveShareableWav(filesDir, "cached", "cached_ok-2"))

            assertNull(MusicPosterPathGuard.resolveShareableWav(filesDir, "favorite", "../secret"))
            assertNull(MusicPosterPathGuard.resolveShareableWav(filesDir, "favorite", "a/b"))
            assertNull(MusicPosterPathGuard.resolveShareableWav(filesDir, "favorite", "sym_escape"))
            assertNull(MusicPosterPathGuard.resolveShareableWav(filesDir, "other", "fav_ok-1"))
            assertNull(MusicPosterPathGuard.resolveShareableWav(filesDir, "favorite", "not_wav"))
            assertNull(MusicPosterPathGuard.resolveShareableWav(filesDir, "favorite", ""))

            val prepared = MusicPosterPathGuard.prepareSharedPosterFile(cacheDir, "../../evil/name:1", nowMs = 1000L)
            assertTrue(prepared.parentFile == File(cacheDir, MusicPosterPathGuard.DIR_SHARED_POSTERS).canonicalFile)
            assertFalse(prepared.name.contains(".."))
            assertFalse(prepared.name.contains('/'))
            assertTrue(prepared.name.endsWith(".png"))

            val sharedDir = File(cacheDir, MusicPosterPathGuard.DIR_SHARED_POSTERS)
            val now = 2_000_000L
            for (i in 0 until 8) {
                val f = File(sharedDir, "p_$i.png").apply { writeBytes(byteArrayOf(0)) }
                f.setLastModified(now - i * 1000L)
            }
            val expired = File(sharedDir, "old.png").apply { writeBytes(byteArrayOf(0)) }
            expired.setLastModified(now - MusicPosterPathGuard.SHARED_POSTER_TTL_MS - 10_000L)
            MusicPosterPathGuard.pruneOldSharedPosters(sharedDir, nowMs = now)
            val remaining = sharedDir.listFiles()?.size ?: 0
            assertTrue(remaining <= MusicPosterPathGuard.MAX_SHARED_POSTERS_KEPT)
            assertFalse(expired.exists())

            assertEquals(1, MusicPosterPathGuard.computeSampleSize(1200, 1600, maxSidePx = 1200))
            assertEquals(2, MusicPosterPathGuard.computeSampleSize(3000, 2000, maxSidePx = 1200))
            assertEquals("bellbird_radio", MusicPosterPathGuard.sanitizeFileStem("../../!!!"))

            // Exact cap: creating a new poster leaves <= MAX_SHARED_POSTERS_KEPT files.
            val capDir = File(root, "cap_cache").apply { mkdirs() }
            for (i in 0 until 10) {
                val f = MusicPosterPathGuard.prepareSharedPosterFile(capDir, "track_$i", nowMs = now + i)
                f.writeBytes(byteArrayOf(i.toByte()))
            }
            val postersAfter = File(capDir, MusicPosterPathGuard.DIR_SHARED_POSTERS).listFiles()?.size ?: 0
            assertTrue("expected <= ${MusicPosterPathGuard.MAX_SHARED_POSTERS_KEPT}, got $postersAfter", postersAfter <= MusicPosterPathGuard.MAX_SHARED_POSTERS_KEPT)

            // Randomized shared_audio copies never keep original <id>.wav name and cap count.
            for (i in 0 until 7) {
                val f = MusicPosterPathGuard.prepareSharedAudioFile(capDir, nowMs = now + i)
                assertTrue(Regex("^bellbird_[a-f0-9]{8}\\.wav$").matches(f.name))
                assertTrue(f.parentFile == File(capDir, MusicPosterPathGuard.DIR_SHARED_AUDIO).canonicalFile)
                f.writeBytes(byteArrayOf(i.toByte()))
            }
            val audioAfter = File(capDir, MusicPosterPathGuard.DIR_SHARED_AUDIO).listFiles()?.size ?: 0
            assertTrue("expected <= ${MusicPosterPathGuard.MAX_SHARED_AUDIO_KEPT}, got $audioAfter", audioAfter <= MusicPosterPathGuard.MAX_SHARED_AUDIO_KEPT)
        } finally {
            root.deleteRecursively()
        }
    }

    @Test
    fun sampleSizeUsesUnifiedLongCeilingForBoundaryDimensions() {
        assertEquals(4, MusicPosterPathGuard.computeSampleSize(4801, 3200, maxSidePx = 1200))
        assertEquals(1201L, MusicPosterPathGuard.estimatedSampledDim(4801, 4))
        assertEquals(800L, MusicPosterPathGuard.estimatedSampledDim(3200, 4))

        assertEquals(8, MusicPosterPathGuard.computeSampleSize(9601, 3200, maxSidePx = 1200))
        assertEquals(1201L, MusicPosterPathGuard.estimatedSampledDim(9601, 8))
        assertEquals(400L, MusicPosterPathGuard.estimatedSampledDim(3200, 8))

        // Verify decodePosterFromStream accepts 4801x3200 and 9601x3200 (invokes decodeBitmap instead of false-rejecting).
        for ((srcW, srcH, expectedSample) in listOf(
            Triple(4801, 3200, 4),
            Triple(9601, 3200, 8),
        )) {
            var seenSample = -1
            var decodeCalled = false
            MusicPosterBridge.decodePosterFromStream(
                openStream = { ByteArrayInputStream(byteArrayOf(1, 2, 3, 4)) },
                probeBounds = { srcW to srcH },
                decodeBitmap = { _, sample ->
                    decodeCalled = true
                    seenSample = sample
                    object : DecodedRaster {
                        override val width: Int = MusicPosterPathGuard.estimatedSampledDim(srcW, sample).toInt()
                        override val height: Int = MusicPosterPathGuard.estimatedSampledDim(srcH, sample).toInt()
                        override fun readPixels(): IntArray = IntArray(width * height)
                        override fun recycle() {}
                    }
                },
            )
            assertTrue("Expected $srcW x $srcH not to be falsely rejected before decodeBitmap", decodeCalled)
            assertEquals(expectedSample, seenSample)
        }
    }

    @Test
    fun launchTimeoutGateAbortsLateMainThreadLaunchAndPruneReportsDeleteFailures() {
        var lateRunnable: (() -> Unit)? = null
        val startInvoked = AtomicInteger(0)
        val ok = MusicPosterBridge.launchWithTimeoutGate(
            waitTimeoutMs = 25L,
            dispatchMain = { block -> lateRunnable = block },
            isDestroyed = { false },
            startAction = {
                startInvoked.incrementAndGet()
                true
            },
        )
        assertFalse(ok)
        assertNotNull(lateRunnable)
        // Simulate main thread catching up AFTER timeout — must NOT launch late UI.
        lateRunnable!!.invoke()
        assertEquals(0, startInvoked.get())

        val root = Files.createTempDirectory("bb_prune_fail").toFile()
        try {
            val now = 2_000_000L
            for (i in 0 until 3) {
                val f = File(root, "old_$i.png").apply { writeBytes(byteArrayOf(0)) }
                f.setLastModified(now - MusicPosterPathGuard.SHARED_POSTER_TTL_MS - 10_000L)
            }
            val failedCount = MusicPosterPathGuard.pruneOldSharedPosters(
                dir = root,
                nowMs = now,
                deleteFn = { false },
            )
            assertEquals(3, failedCount)
        } finally {
            root.deleteRecursively()
        }
    }

    @Test
    fun payloadFromMapAndEncodePayloadMapCoverAllTiersErrorsAndSeedZero() {
        val tierPayloads = listOf(
            PunchTier.T0 to PunchPayload(
                isTrack = true,
                isRolling = false,
                usesBuiltinCaption = true,
                paletteIndex = 1,
                frequencyMhz = 88.4,
                bpm = 84,
                builtinStationIdx = 0,
                seed = 0L,
                title = "深夜钢琴",
                stationName = "",
                caption = "",
                lyrics = "",
            ),
            PunchTier.T1 to PunchPayload(
                isTrack = true,
                isRolling = true,
                usesBuiltinCaption = false,
                paletteIndex = 3,
                frequencyMhz = 93.6,
                bpm = 92,
                builtinStationIdx = 255,
                seed = 1001L,
                title = "末班车",
                stationName = "夜行电台",
                caption = "温暖毛毡钢琴、黑胶底噪、深夜氛围",
                lyrics = "[Verse]\n路灯把影子拉得很长\n末班车摇晃过空街角\n[Chorus]\n耳机里循环你的晚安",
            ),
            PunchTier.T2 to PunchPayload(
                isTrack = true,
                isRolling = false,
                usesBuiltinCaption = false,
                paletteIndex = 4,
                frequencyMhz = 106.2,
                bpm = 118,
                builtinStationIdx = 255,
                seed = 0xFFFFFFFFL,
                title = "雨夜归程",
                stationName = "暮烟电台",
                caption = "rainy night electric piano and brushed drums",
                lyrics = "窗外细雨沿着屋檐轻轻滴落\n" +
                    "老式收音机飘出微温的磁带声\n" +
                    "你转身把伞留在了地铁站出口\n" +
                    "路灯把潮湿柏油路染成琥珀色\n" +
                    "咖啡杯里的波纹映着城市霓虹\n" +
                    "深夜末班车摇晃过安静的桥洞",
            ),
        )

        for ((expectedTier, payload) in tierPayloads) {
            val map = payload.toMap()
            val parsed = PunchPayload.fromMap(map)
            assertEquals(payload, parsed)

            val res = BraunPunchCodec.encodePayloadMap(map)
            assertEquals(true, res["ok"])
            assertEquals(expectedTier.id, res["tierId"])
            val bits = res["bits"] as ByteArray
            assertEquals(expectedTier.cols * expectedTier.rows, bits.size)
            assertTrue((res["payloadBytes"] as Int) <= expectedTier.maxPayloadBytes)
            assertNotNull(res["isDeflated"] as? Boolean)

            val roundTripped = BraunPunchCodec.decodeGrid(expectedTier, bits)
            assertEquals(payload, roundTripped)
        }

        // withoutLyrics() clears lyrics and marks recipe as station (isTrack = false).
        val stripped = tierPayloads[1].second.withoutLyrics()
        assertFalse(stripped.isTrack)
        assertEquals("", stripped.lyrics)
        assertEquals(tierPayloads[1].second.title, stripped.title)

        // seed == 0 arrives safely as Int(0) or Long(0L).
        val seedIntMap = tierPayloads[0].second.toMap().toMutableMap().apply { this["seed"] = 0 }
        assertEquals(0L, PunchPayload.fromMap(seedIntMap)?.seed)
        assertEquals(true, BraunPunchCodec.encodePayloadMap(seedIntMap)["ok"])

        // fieldTooLong on title: canFitWithoutLyrics MUST be false even when lyrics are present.
        val tooLongTitleMap = tierPayloads[1].second.toMap().toMutableMap().apply {
            this["title"] = "T".repeat(BraunPunchCodec.MAX_TITLE_CHARS + 5)
        }
        val titleRes = BraunPunchCodec.encodePayloadMap(tooLongTitleMap)
        assertEquals(false, titleRes["ok"])
        assertEquals("fieldTooLong", titleRes["reason"])
        assertEquals("title", titleRes["fieldName"])
        assertEquals(BraunPunchCodec.MAX_TITLE_CHARS + 5, titleRes["requiredBytes"])
        assertEquals(BraunPunchCodec.MAX_TITLE_CHARS, titleRes["maxBytes"])
        assertEquals(false, titleRes["canFitWithoutLyrics"])

        // fieldTooLong on lyrics with short metadata: canFitWithoutLyrics MUST be true.
        val tooLongLyricsMap = tierPayloads[1].second.toMap().toMutableMap().apply {
            this["lyrics"] = "L".repeat(BraunPunchCodec.MAX_LYRICS_CHARS + 1)
        }
        val lyricsRes = BraunPunchCodec.encodePayloadMap(tooLongLyricsMap)
        assertEquals(false, lyricsRes["ok"])
        assertEquals("fieldTooLong", lyricsRes["reason"])
        assertEquals("lyrics", lyricsRes["fieldName"])
        assertEquals(BraunPunchCodec.MAX_LYRICS_CHARS + 1, lyricsRes["requiredBytes"])
        assertEquals(BraunPunchCodec.MAX_LYRICS_CHARS, lyricsRes["maxBytes"])
        assertEquals(true, lyricsRes["canFitWithoutLyrics"])

        // compressedTooLarge with huge unique lyrics & short metadata -> canFitWithoutLyrics == true.
        val hugeUniqueLyrics = (0 until 60).joinToString("\n") { i ->
            "独特的第${i}段旋律 ${(i * 97) % 1000} abcdefghijklmnop"
        }
        val overLyricsRes = BraunPunchCodec.encodePayloadMap(
            tierPayloads[1].second.copy(lyrics = hugeUniqueLyrics).toMap(),
        )
        assertEquals(false, overLyricsRes["ok"])
        assertEquals("compressedTooLarge", overLyricsRes["reason"])
        assertTrue((overLyricsRes["requiredBytes"] as Int) > (overLyricsRes["maxBytes"] as Int))
        assertEquals(true, overLyricsRes["canFitWithoutLyrics"])

        // compressedTooLarge with empty lyrics & incompressible caption -> canFitWithoutLyrics == false.
        val pseudoRandom = java.util.Random(42L)
        val alphabet = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789!@#\$%^&*()-_=+[]{}|;:',.<>?/"
        val incompressibleCaption = (0 until BraunPunchCodec.MAX_CAPTION_CHARS)
            .map { alphabet[pseudoRandom.nextInt(alphabet.length)] }
            .joinToString("")
        val overCaptionRes = BraunPunchCodec.encodePayloadMap(
            tierPayloads[1].second.copy(caption = incompressibleCaption, lyrics = "").toMap(),
        )
        assertEquals(false, overCaptionRes["ok"])
        assertEquals("compressedTooLarge", overCaptionRes["reason"])
        assertEquals(false, overCaptionRes["canFitWithoutLyrics"])

        // Contradictory builtin flags -> invalidPayload (never throws out of encodePayloadMap).
        val contradictory = PunchPayload(
            isTrack = false,
            isRolling = false,
            usesBuiltinCaption = true,
            paletteIndex = 1,
            frequencyMhz = 93.6,
            bpm = 92,
            builtinStationIdx = BraunPunchCodec.CUSTOM_STATION_IDX,
            seed = 0L,
            title = "bad",
            stationName = "FM",
            caption = "stereo",
            lyrics = "",
        ).toMap()
        val contradictoryRes = BraunPunchCodec.encodePayloadMap(contradictory)
        assertEquals(false, contradictoryRes["ok"])
        assertEquals("invalidPayload", contradictoryRes["reason"])

        // Invalid maps: NaN/Infinity frequency, missing field, wrong types, negative/overflow seed.
        val base = tierPayloads[0].second.toMap()
        val invalidMaps = listOf(
            base - "title",
            base.toMutableMap().apply { this["frequencyMhz"] = Double.NaN },
            base.toMutableMap().apply { this["frequencyMhz"] = Double.POSITIVE_INFINITY },
            base.toMutableMap().apply { this["isTrack"] = "true" },
            base.toMutableMap().apply { this["bpm"] = 92.5 },
            base.toMutableMap().apply { this["seed"] = -1L },
            base.toMutableMap().apply { this["seed"] = 0x1_0000_0000L },
        )
        for (invalid in invalidMaps) {
            assertNull(PunchPayload.fromMap(invalid))
            val res = BraunPunchCodec.encodePayloadMap(invalid)
            assertEquals(false, res["ok"])
            assertEquals("invalidPayload", res["reason"])
        }
    }

    /** Renders exact chassis + grille geometry mirroring `BraunRadioPoster` & `BraunPunchGrillePainter`. */
    private fun renderPosterBitmap(matrix: PunchMatrix, pal: PaletteColors, width: Int, height: Int): Raster {
        val r = Raster(width, height)
        val scale = width / 360.0
        r.fillRect(0.0, 0.0, width.toDouble(), height.toDouble(), pal.backdrop)

        val bodyX = 26.0 * scale
        val bodyY = 52.0 * scale
        val bodyW = width - 52.0 * scale
        val bodyH = height - 76.0 * scale
        r.fillRect(bodyX, bodyY, bodyX + bodyW, bodyY + bodyH, pal.bodyTop)

        val padH = 18.0 * scale
        val grilleBoxX = bodyX + padH
        val grilleBoxY = bodyY + 46.0 * scale
        val grilleBoxW = bodyW - padH * 2.0
        val tier = matrix.tier
        val grilleBoxH = grilleBoxW * (tier.rows.toDouble() / tier.cols.toDouble())

        r.fillRect(grilleBoxX, grilleBoxY, grilleBoxX + grilleBoxW, grilleBoxY + grilleBoxH, pal.grilleBorder)
        r.fillRect(
            grilleBoxX + scale,
            grilleBoxY + scale,
            grilleBoxX + grilleBoxW - scale,
            grilleBoxY + grilleBoxH - scale,
            pal.grillePlate,
        )

        val innerPad = 4.5 * scale
        val gx = grilleBoxX + innerPad
        val gy = grilleBoxY + innerPad
        val gw = grilleBoxW - innerPad * 2.0
        val gh = grilleBoxH - innerPad * 2.0
        val pitch = min(gw / tier.cols, gh / tier.rows)
        val ox = gx + (gw - pitch * tier.cols) * 0.5
        val oy = gy + (gh - pitch * tier.rows) * 0.5

        val onR = pitch * 0.36
        val offR = pitch * 0.14
        val midY = tier.rows * 0.5
        for (y in 0 until tier.rows) {
            val distFromMid = abs(y + 0.5 - midY) / midY
            for (x in 0 until tier.cols) {
                if (tier.isAnchorCell(x, y)) continue
                val cx = ox + (x + 0.5) * pitch
                val cy = oy + (y + 0.5) * pitch
                if (matrix.bitAt(x, y) == 1) {
                    val waveEnv = 0.34 + 0.22 * abs(sin(x * 0.24))
                    r.fillCircle(cx, cy, onR, if (distFromMid < waveEnv) pal.dotOnCenter else pal.dotOnOuter)
                } else {
                    r.fillCircle(cx, cy, offR, pal.dotOff)
                }
            }
        }

        val a = tier.anchorSize
        val rivetR = a * pitch * 0.46
        val corners = listOf(
            Triple(ox + a * 0.5 * pitch, oy + a * 0.5 * pitch, false),
            Triple(ox + (tier.cols - a * 0.5) * pitch, oy + a * 0.5 * pitch, false),
            Triple(ox + a * 0.5 * pitch, oy + (tier.rows - a * 0.5) * pitch, false),
            Triple(ox + (tier.cols - a * 0.5) * pitch, oy + (tier.rows - a * 0.5) * pitch, true),
        )
        for ((cx, cy, isBr) in corners) {
            r.fillCircle(cx, cy, rivetR * 0.90, pal.rivetGroove)
            r.fillCircle(cx, cy, rivetR * 0.62, pal.rivetCap)
            if (isBr) {
                r.fillCircle(cx, cy, rivetR * 0.29, pal.accent)
            } else {
                r.fillHexagon(cx, cy, rivetR * 0.28, pal.rivetHex)
            }
        }
        return r
    }

    private fun cropGrilleRegion(src: Raster): Raster {
        // Poster grille sits at x=[9.7%..90.3%], y=[20.4%..46.2%] (T2 tallest).
        val x0 = (src.width * 0.06).roundToInt()
        val y0 = (src.height * 0.16).roundToInt()
        val w = (src.width * 0.88).roundToInt()
        val h = (src.height * 0.36).roundToInt()
        val out = Raster(w, h)
        for (y in 0 until h) {
            System.arraycopy(src.pixels, (y0 + y) * src.width + x0, out.pixels, y * w, w)
        }
        return out
    }

    private fun resizeBilinear(src: Raster, dstW: Int, dstH: Int): Raster {
        val out = Raster(dstW, dstH)
        val sx = (src.width - 1).toDouble() / (dstW - 1)
        val sy = (src.height - 1).toDouble() / (dstH - 1)
        for (y in 0 until dstH) {
            val fy = y * sy
            val y0 = fy.toInt().coerceIn(0, src.height - 1)
            val y1 = min(src.height - 1, y0 + 1)
            val dy = fy - y0
            for (x in 0 until dstW) {
                val fx = x * sx
                val x0 = fx.toInt().coerceIn(0, src.width - 1)
                val x1 = min(src.width - 1, x0 + 1)
                val dx = fx - x0
                val p00 = src.pixels[y0 * src.width + x0]
                val p10 = src.pixels[y0 * src.width + x1]
                val p01 = src.pixels[y1 * src.width + x0]
                val p11 = src.pixels[y1 * src.width + x1]
                fun ch(shift: Int): Int {
                    val top = ((p00 ushr shift) and 0xFF) * (1 - dx) + ((p10 ushr shift) and 0xFF) * dx
                    val bot = ((p01 ushr shift) and 0xFF) * (1 - dx) + ((p11 ushr shift) and 0xFF) * dx
                    return (top * (1 - dy) + bot * dy).roundToInt().coerceIn(0, 255)
                }
                out.pixels[y * dstW + x] = (0xFF shl 24) or (ch(16) shl 16) or (ch(8) shl 8) or ch(0)
            }
        }
        return out
    }

    private fun rotateRightAngles(src: Raster, deg: Int): Raster {
        val swap = deg == 90 || deg == 270
        val dstW = if (swap) src.height else src.width
        val dstH = if (swap) src.width else src.height
        val dst = Raster(dstW, dstH)
        for (y in 0 until src.height) {
            for (x in 0 until src.width) {
                val p = src.pixels[y * src.width + x]
                when (deg) {
                    90 -> dst.pixels[x * dstW + (src.height - 1 - y)] = p
                    180 -> dst.pixels[(src.height - 1 - y) * dstW + (src.width - 1 - x)] = p
                    270 -> dst.pixels[(src.width - 1 - x) * dstW + y] = p
                    else -> dst.pixels[y * dstW + x] = p
                }
            }
        }
        return dst
    }

    /**
     * Real RFC 10918 JPEG compression via the host JDK `javax.imageio.ImageIO` loaded
     * reflectively (since Android's compile-time `android.jar` omits `java.awt`).
     */
    private fun jpegCompressViaJdk(src: Raster, quality: Float): Raster {
        val biCls = Class.forName("java.awt.image.BufferedImage")
        val typeRgb = biCls.getField("TYPE_INT_RGB").getInt(null)
        val bi = biCls.getConstructor(Int::class.javaPrimitiveType, Int::class.javaPrimitiveType, Int::class.javaPrimitiveType)
            .newInstance(src.width, src.height, typeRgb)
        val setRgb = biCls.getMethod(
            "setRGB",
            Int::class.javaPrimitiveType,
            Int::class.javaPrimitiveType,
            Int::class.javaPrimitiveType,
            Int::class.javaPrimitiveType,
            IntArray::class.java,
            Int::class.javaPrimitiveType,
            Int::class.javaPrimitiveType,
        )
        setRgb.invoke(bi, 0, 0, src.width, src.height, src.pixels, 0, src.width)

        val imageIoCls = Class.forName("javax.imageio.ImageIO")
        val writers = imageIoCls.getMethod("getImageWritersByFormatName", String::class.java)
            .invoke(null, "jpeg") as Iterator<*>
        val writer = writers.next()!!
        val writerCls = Class.forName("javax.imageio.ImageWriter")
        val param = writerCls.getMethod("getDefaultWriteParam").invoke(writer)
        val iwpCls = Class.forName("javax.imageio.ImageWriteParam")
        val modeExplicit = iwpCls.getField("MODE_EXPLICIT").getInt(null)
        iwpCls.getMethod("setCompressionMode", Int::class.javaPrimitiveType).invoke(param, modeExplicit)
        iwpCls.getMethod("setCompressionQuality", Float::class.javaPrimitiveType).invoke(param, quality)

        val baos = ByteArrayOutputStream()
        val ios = imageIoCls.getMethod("createImageOutputStream", Any::class.java).invoke(null, baos)
        val iioImgCls = Class.forName("javax.imageio.IIOImage")
        val iioImg = iioImgCls.getConstructor(
            Class.forName("java.awt.image.RenderedImage"),
            List::class.java,
            Class.forName("javax.imageio.metadata.IIOMetadata"),
        ).newInstance(bi, null, null)
        writerCls.getMethod("setOutput", Any::class.java).invoke(writer, ios)
        writerCls.getMethod(
            "write",
            Class.forName("javax.imageio.metadata.IIOMetadata"),
            iioImgCls,
            iwpCls,
        ).invoke(writer, null, iioImg, param)
        ios.javaClass.getMethod("close").invoke(ios)
        writerCls.getMethod("dispose").invoke(writer)

        val decoded = imageIoCls.getMethod("read", java.io.InputStream::class.java)
            .invoke(null, ByteArrayInputStream(baos.toByteArray()))!!
        val dw = biCls.getMethod("getWidth").invoke(decoded) as Int
        val dh = biCls.getMethod("getHeight").invoke(decoded) as Int
        val out = IntArray(dw * dh)
        biCls.getMethod(
            "getRGB",
            Int::class.javaPrimitiveType,
            Int::class.javaPrimitiveType,
            Int::class.javaPrimitiveType,
            Int::class.javaPrimitiveType,
            IntArray::class.java,
            Int::class.javaPrimitiveType,
            Int::class.javaPrimitiveType,
        ).invoke(decoded, 0, 0, dw, dh, out, 0, dw)
        return Raster(dw, dh, out)
    }

    private fun encodePngViaJdk(src: Raster): ByteArray {
        val biCls = Class.forName("java.awt.image.BufferedImage")
        val typeArgb = biCls.getField("TYPE_INT_ARGB").getInt(null)
        val bi = biCls.getConstructor(Int::class.javaPrimitiveType, Int::class.javaPrimitiveType, Int::class.javaPrimitiveType)
            .newInstance(src.width, src.height, typeArgb)
        biCls.getMethod(
            "setRGB",
            Int::class.javaPrimitiveType,
            Int::class.javaPrimitiveType,
            Int::class.javaPrimitiveType,
            Int::class.javaPrimitiveType,
            IntArray::class.java,
            Int::class.javaPrimitiveType,
            Int::class.javaPrimitiveType,
        ).invoke(bi, 0, 0, src.width, src.height, src.pixels, 0, src.width)
        val baos = ByteArrayOutputStream()
        val imageIoCls = Class.forName("javax.imageio.ImageIO")
        imageIoCls.getMethod(
            "write",
            Class.forName("java.awt.image.RenderedImage"),
            String::class.java,
            java.io.OutputStream::class.java,
        ).invoke(null, bi, "png", baos)
        return baos.toByteArray()
    }

    private fun decodeImageViaJdk(bytes: ByteArray): Raster {
        val biCls = Class.forName("java.awt.image.BufferedImage")
        val imageIoCls = Class.forName("javax.imageio.ImageIO")
        val decoded = imageIoCls.getMethod("read", java.io.InputStream::class.java)
            .invoke(null, ByteArrayInputStream(bytes))!!
        val dw = biCls.getMethod("getWidth").invoke(decoded) as Int
        val dh = biCls.getMethod("getHeight").invoke(decoded) as Int
        val out = IntArray(dw * dh)
        biCls.getMethod(
            "getRGB",
            Int::class.javaPrimitiveType,
            Int::class.javaPrimitiveType,
            Int::class.javaPrimitiveType,
            Int::class.javaPrimitiveType,
            IntArray::class.java,
            Int::class.javaPrimitiveType,
            Int::class.javaPrimitiveType,
        ).invoke(decoded, 0, 0, dw, dh, out, 0, dw)
        return Raster(dw, dh, out)
    }

    @Test
    fun promoteCachedTrackPreservesOriginalCreatedAtMsForLyricIsolation() {
        val root = Files.createTempDirectory("bellbird_w5_promote_ts_").toFile()
        try {
            val cacheDir = File(root, "music_session_cache")
            val favDir = File(root, "music_favorites")
            val cache = MusicSessionCache(cacheDir, minDurationMs = 0L)
            val favorites = MusicFavoritesStore(favDir)
            val pcm = ByteArray(48_000 * 4) // 1s stereo PCM
            val recordedAtMs = 2_000L

            cache.recordTrack(
                id = "seg_orig",
                pcm = pcm,
                title = "末班车",
                presetId = "lofi_piano",
                seed = 4829L,
                bpm = 84,
                caption = "warm piano",
                lyricId = "draft_1",
                createdAtMs = recordedAtMs,
            )

            // Promoting much later (e.g. after draft_1 was edited at t=3_000) MUST preserve
            // the original recording timestamp so historical export never leaks newer edits.
            val fav = cache.promoteToFavorite("seg_orig", favorites)
            assertNotNull(fav)
            assertEquals(recordedAtMs, fav!!.createdAtMs)
            assertEquals("draft_1", fav.lyricId)
            val listed = favorites.listFavorites().single()
            assertEquals(recordedAtMs, listed.createdAtMs)
        } finally {
            root.deleteRecursively()
        }
    }
}
