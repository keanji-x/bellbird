package io.bellbird.tts.roles

import kotlin.math.abs
import kotlin.math.sqrt

internal const val ROLE_CLIP_PEAK_BUCKETS = 112
internal const val ROLE_CLIP_MIN_DURATION_MS = 1_000L
internal const val ROLE_CLIP_MIN_PEAK = 0.05

/**
 * Downsamples mono PCM16 audio into [buckets] perceptually scaled waveform peaks in `[0.0, 1.0]`.
 */
internal fun computeWaveformPeaks(
    samples: ShortArray,
    buckets: Int = ROLE_CLIP_PEAK_BUCKETS,
): DoubleArray {
    if (buckets <= 0) return DoubleArray(0)
    if (samples.isEmpty()) return DoubleArray(buckets)
    val n = samples.size
    return DoubleArray(buckets) { i ->
        val start = ((i.toLong() * n) / buckets).toInt()
        val end = ((((i + 1).toLong() * n) / buckets).toInt()).coerceAtLeast(start + 1).coerceAtMost(n)
        var max = 0
        for (j in start until end) {
            val mag = abs(samples[j].toInt())
            if (mag > max) max = mag
        }
        sqrt(max / 32768.0).coerceIn(0.0, 1.0)
    }
}

/**
 * Returns true when [pcm] has at least [minDurationMs] of audio and—when the full media fits in
 * this window—contains audible signal above [minPeak].
 */
internal fun hasUsableSpeech(
    pcm: DecodedPcm,
    peaks: DoubleArray,
    minDurationMs: Long = ROLE_CLIP_MIN_DURATION_MS,
    minPeak: Double = ROLE_CLIP_MIN_PEAK,
): Boolean {
    if (pcm.durationMs < minDurationMs) return false
    val maxPeak = peaks.maxOrNull() ?: 0.0
    val coversWholeMedia = pcm.totalMs <= 0L || pcm.totalMs <= pcm.durationMs
    return !coversWholeMedia || maxPeak >= minPeak
}

internal fun buildClipPayload(
    clipId: Int,
    name: String,
    pcm: DecodedPcm,
    peaks: DoubleArray,
    isRecording: Boolean,
): Map<String, Any> = mapOf(
    "clip" to clipId,
    "name" to name,
    "durationMs" to pcm.durationMs,
    "peaks" to peaks,
    "offsetMs" to pcm.offsetMs,
    "totalMs" to pcm.totalMs,
    "isRecording" to isRecording,
)

/**
 * Maps a denied `RECORD_AUDIO` runtime permission callback to a stable Flutter error code.
 * Must be called from `onRequestPermissionsResult` after a denial so
 * [shouldShowRationale] distinguishes a one-time denial from a permanent ("Don't ask again") denial.
 */
internal fun classifyMicPermissionDenial(shouldShowRationale: Boolean): String =
    if (shouldShowRationale) "PERMISSION_DENIED" else "PERMISSION_PERMANENTLY_DENIED"
