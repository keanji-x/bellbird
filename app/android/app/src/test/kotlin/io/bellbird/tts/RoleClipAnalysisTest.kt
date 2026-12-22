package io.bellbird.tts

import io.bellbird.tts.roles.DecodedPcm
import io.bellbird.tts.roles.ROLE_CLIP_PEAK_BUCKETS
import io.bellbird.tts.roles.buildClipPayload
import io.bellbird.tts.roles.classifyMicPermissionDenial
import io.bellbird.tts.roles.computeWaveformPeaks
import io.bellbird.tts.roles.hasUsableSpeech
import kotlin.math.PI
import kotlin.math.sin
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class RoleClipAnalysisTest {
    @Test
    fun emptyAndTinyBuffersProduceBoundedPeaksWithoutCrashing() {
        val emptyPeaks = computeWaveformPeaks(ShortArray(0))
        assertEquals(ROLE_CLIP_PEAK_BUCKETS, emptyPeaks.size)
        assertTrue(emptyPeaks.all { it == 0.0 })

        val tiny = shortArrayOf(0, 8192, -16384, 32767)
        val tinyPeaks = computeWaveformPeaks(tiny)
        assertEquals(ROLE_CLIP_PEAK_BUCKETS, tinyPeaks.size)
        assertTrue(tinyPeaks.all { it in 0.0..1.0 })
        assertTrue(tinyPeaks.maxOrNull()!! > 0.99)
    }

    @Test
    fun speechValidationRejectsTooShortOrSilentRecordings() {
        val shortSamples = ShortArray(16_000 / 2) { 12_000 } // 500 ms
        val shortPcm = DecodedPcm(shortSamples, 16_000, offsetMs = 0, totalMs = 500)
        assertFalse(hasUsableSpeech(shortPcm, computeWaveformPeaks(shortSamples)))

        val silentSamples = ShortArray(16_000 * 3) { 10 } // 3 s near-zero
        val silentPcm = DecodedPcm(silentSamples, 16_000, offsetMs = 0, totalMs = 3_000)
        assertFalse(hasUsableSpeech(silentPcm, computeWaveformPeaks(silentSamples)))
    }

    @Test
    fun speechValidationAcceptsAudibleRecordingAndSilentIntroOfLongMedia() {
        val speechSamples = ShortArray(16_000 * 2) { i ->
            (sin(2.0 * PI * 220.0 * i / 16_000.0) * 14_000.0).toInt().toShort()
        }
        val speechPcm = DecodedPcm(speechSamples, 16_000, offsetMs = 0, totalMs = 2_000)
        assertTrue(hasUsableSpeech(speechPcm, computeWaveformPeaks(speechSamples)))

        // Silent first 2 s window of a 60 s video remains valid so user can seek forward.
        val silentWindow = ShortArray(16_000 * 2) { 0 }
        val longMediaPcm = DecodedPcm(silentWindow, 16_000, offsetMs = 0, totalMs = 60_000)
        assertTrue(hasUsableSpeech(longMediaPcm, computeWaveformPeaks(silentWindow)))
    }

    @Test
    fun buildClipPayloadPreservesRecordingFlagAndMetadata() {
        val samples = ShortArray(16_000 * 5) { 9_000 }
        val pcm = DecodedPcm(samples, 16_000, offsetMs = 0, totalMs = 5_000)
        val peaks = computeWaveformPeaks(samples)

        val payload = buildClipPayload(
            clipId = 7,
            name = "本地录音",
            pcm = pcm,
            peaks = peaks,
            isRecording = true,
        )
        assertEquals(7, payload["clip"])
        assertEquals("本地录音", payload["name"])
        assertEquals(5_000L, payload["durationMs"])
        assertEquals(0L, payload["offsetMs"])
        assertEquals(5_000L, payload["totalMs"])
        assertEquals(true, payload["isRecording"])
        assertEquals(ROLE_CLIP_PEAK_BUCKETS, (payload["peaks"] as DoubleArray).size)
    }

    @Test
    fun permissionDenialClassifierDistinguishesPermanentDenial() {
        assertEquals("PERMISSION_DENIED", classifyMicPermissionDenial(shouldShowRationale = true))
        assertEquals(
            "PERMISSION_PERMANENTLY_DENIED",
            classifyMicPermissionDenial(shouldShowRationale = false),
        )
    }
}
