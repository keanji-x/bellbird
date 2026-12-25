package io.bellbird.tts.diagnostics

import android.content.Context
import android.util.Log
import io.bellbird.tts.EngineBridge
import io.bellbird.tts.EngineSnapshot
import io.bellbird.tts.engine.PlaybackAdmission
import java.io.OutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.Executors
import java.util.concurrent.ScheduledExecutorService
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger

/** Main-thread only. Serialize runs and document writes even across Activity recreation. */
internal class SelfCheckGate {
    private var generation = 0L
    private var busy = false
    private var ready = false

    fun begin(): Long? {
        if (busy) return null
        busy = true
        ready = false
        return ++generation
    }

    fun complete(success: Boolean) {
        ready = success
        busy = false
    }

    fun beginExport(id: Long): Boolean {
        if (busy || !ready || generation != id) return false
        busy = true
        return true
    }

    fun endExport() {
        busy = false
    }
}

internal fun classifyMusicOpenOutcome(status: Int): Outcome = when (status) {
    EngineBridge.STATUS_ERR_NOT_INIT -> Outcome.OPEN_FAILED
    EngineBridge.STATUS_ERR_CANCELLED -> Outcome.CANCELLED
    else -> Outcome.REJECTED
}

internal fun classifyMusicReadOutcome(status: Int): Outcome = when (status) {
    EngineBridge.STATUS_ERR_CANCELLED -> Outcome.CANCELLED
    else -> Outcome.READ_FAILED
}

/** Result of the fixed 10 s stereo instrumental music self-check benchmark. */
internal data class MusicSelfCheckResult(
    val totalBytes: Long,
    val audioMs: Double,
    val elapsedMs: Double,
    val firstPcmMs: Long?,
    val rtf: Double?,
)

internal fun computeMusicAudioMs(
    totalBytes: Long,
    sampleRate: Int = EngineBridge.MUSIC_SAMPLE_RATE,
    channels: Int = EngineBridge.MUSIC_CHANNELS,
): Double {
    if (totalBytes <= 0L || sampleRate <= 0 || channels <= 0) return 0.0
    val bytesPerSec = sampleRate.toDouble() * channels.toDouble() * 2.0
    return totalBytes.toDouble() / bytesPerSec * 1000.0
}

internal enum class SelfCheckModality {
    TTS,
    MUSIC;

    companion object {
        fun fromCode(code: Int): SelfCheckModality? = when (code) {
            EngineBridge.MODALITY_TTS -> TTS
            EngineBridge.MODALITY_MUSIC -> MUSIC
            EngineBridge.MODALITY_UNKNOWN -> null
            else -> null
        }
    }
}

/** Only the fixed native entry point can produce an exportable recording. */
internal class PublicSelfCheck private constructor(
    private val pcm: ByteArray,
    private val size: Int,
    private val rate: Int,
    internal val snapshot: EngineSnapshot,
    internal val htpActive: Boolean,
    internal val channels: Int = 1,
    internal val musicResult: MusicSelfCheckResult? = null,
) {
    fun writeTo(output: OutputStream) {
        output.write(wavHeader(size, rate, channels))
        output.write(pcm, 0, size)
    }

    companion object {
        private fun maxBytes(rate: Int, channels: Int = 1) = rate * channels * 2 * 5

        internal fun wavHeader(size: Int, rate: Int, channels: Int = 1): ByteArray {
            require(channels in 1..2 && rate > 0)
            val frameBytes = channels * 2
            require(size in frameBytes..maxBytes(rate, channels) && size % frameBytes == 0)
            return ByteBuffer.allocate(44).order(ByteOrder.LITTLE_ENDIAN)
                .put("RIFF".toByteArray()).putInt(36 + size).put("WAVEfmt ".toByteArray())
                .putInt(16).putShort(1).putShort(channels.toShort()).putInt(rate)
                .putInt(rate * frameBytes).putShort(frameBytes.toShort()).putShort(16)
                .put("data".toByteArray()).putInt(size).array()
        }

        private val perfCaptureDepth = AtomicInteger(0)

        internal inline fun <T> withPerfCapture(
            context: Context?,
            sampleHardware: Boolean = true,
            block: () -> T,
        ): T {
            val isOuter = perfCaptureDepth.getAndIncrement() == 0
            if (!isOuter) {
                return try {
                    block()
                } finally {
                    perfCaptureDepth.decrementAndGet()
                }
            }
            Diagnostics.lastPerfTrace = null
            BellbirdPerfLog.captureSetter(true)
            val appCtx = context?.applicationContext ?: context
            val samplerActive = AtomicBoolean(true)
            val emitHw = {
                if (appCtx != null && samplerActive.get()) {
                    val sample = BellbirdPerfLog.sampleHardwareTelemetry(appCtx)
                    if (samplerActive.get()) {
                        BellbirdPerfLog.emit {
                            BellbirdPerfLog.formatHwSampleLine(BellbirdPerfLog.nowMs(), sample)
                        }
                    }
                }
            }
            var sampler: ScheduledExecutorService? = null
            return try {
                if (sampleHardware && appCtx != null) {
                    runCatching { emitHw() }
                    sampler = Executors.newSingleThreadScheduledExecutor { r ->
                        Thread(r, "bellbird-perf-hw").apply { isDaemon = true }
                    }
                    sampler?.scheduleWithFixedDelay({ runCatching { emitHw() } }, 500L, 500L, TimeUnit.MILLISECONDS)
                }
                block()
            } finally {
                samplerActive.set(false)
                sampler?.shutdownNow()
                runCatching { sampler?.awaitTermination(200L, TimeUnit.MILLISECONDS) }
                if (sampleHardware && appCtx != null) {
                    runCatching {
                        BellbirdPerfLog.emit {
                            BellbirdPerfLog.formatHwSampleLine(
                                BellbirdPerfLog.nowMs(),
                                BellbirdPerfLog.sampleHardwareTelemetry(appCtx),
                            )
                        }
                    }
                }
                BellbirdPerfLog.captureSetter(false)
                Diagnostics.lastPerfTrace = BellbirdPerfLog.traceDrainer()?.takeIf { it.isNotBlank() }
                perfCaptureDepth.decrementAndGet()
            }
        }

        fun runMusic(context: Context): MusicSelfCheckResult? = withPerfCapture(context) {
            val ready = runCatching { EngineBridge.ensureInitialized(context) }.getOrDefault(false)
            if (!ready) return@withPerfCapture null
            val snapshot = EngineBridge.currentSnapshot()?.takeIf { it.isMusic && it.generation > 0L }
                ?: return@withPerfCapture null
            runMusicClip(snapshot)?.musicResult
        }

        private fun runMusicClip(snapshot: EngineSnapshot): PublicSelfCheck? {
            if (snapshot.generation <= 0L) return null
            return executeWithAdmission(
                admission = PlaybackAdmission.npu,
                enabled = true,
                cancelled = { Thread.currentThread().isInterrupted },
                onTimeout = { Log.w(TAG, "Music self-check timed out waiting for NPU permit") },
            ) {
                val measurement = Diagnostics.streams.begin(
                    Route.SELF_CHECK,
                    EngineBridge.MUSIC_SAMPLE_RATE,
                    modelFamily = ModelFamily.MUSIC,
                    channels = EngineBridge.MUSIC_CHANNELS,
                )
                val chunkBytes = EngineBridge.MUSIC_SAMPLE_RATE / 5 * EngineBridge.MUSIC_FRAME_BYTES
                val buffer = ByteBuffer.allocateDirect(chunkBytes)
                val chunk = ByteArray(chunkBytes)
                val pcm = ByteArray(maxBytes(EngineBridge.MUSIC_SAMPLE_RATE, EngineBridge.MUSIC_CHANNELS))
                val meta = IntArray(2)
                val statusOut = IntArray(1)
                var cancelPtr = 0L
                var handle = 0L
                var cancelled = false
                try {
                    measurement.outcome = Outcome.REJECTED
                    cancelPtr = EngineBridge.nativeCancelTokenNew()
                    if (cancelPtr == 0L) return@executeWithAdmission null
                    val startNs = System.nanoTime()
                    handle = EngineBridge.openMusicSelfCheckStream(
                        cancelTokenPtr = cancelPtr,
                        outStatus = statusOut,
                        expectedGeneration = snapshot.generation,
                    )
                    if (handle == 0L || statusOut[0] != EngineBridge.STATUS_OK) {
                        val openOutcome = classifyMusicOpenOutcome(statusOut[0])
                        measurement.outcome = openOutcome
                        cancelled = openOutcome == Outcome.CANCELLED
                        return@executeWithAdmission null
                    }
                    measurement.outcome = Outcome.READ_FAILED
                    var totalBytes = 0L
                    var firstPcmMs: Long? = null
                    var size = 0
                    while (true) {
                        val status = EngineBridge.nativeMusicReadPcmInto(handle, buffer, meta)
                        if (status != EngineBridge.STATUS_OK) {
                            val readOutcome = classifyMusicReadOutcome(status)
                            measurement.outcome = readOutcome
                            cancelled = readOutcome == Outcome.CANCELLED
                            return@executeWithAdmission null
                        }
                        val count = meta[0]
                        val isFinal = meta[1] != 0
                        if (count < 0 || count > chunkBytes || count % EngineBridge.MUSIC_FRAME_BYTES != 0) {
                            return@executeWithAdmission null
                        }
                        if (count > 0) {
                            if (firstPcmMs == null) firstPcmMs = (System.nanoTime() - startNs) / 1_000_000L
                            totalBytes += count.toLong()
                            buffer.position(0)
                            buffer.get(chunk, 0, count)
                            measurement.add(chunk, count)
                            val keep = minOf(count, pcm.size - size)
                            if (keep > 0) {
                                chunk.copyInto(pcm, size, 0, keep)
                                size += keep
                            }
                        }
                        if (isFinal) break
                    }
                    if (totalBytes <= 0L || size == 0) return@executeWithAdmission null
                    val elapsedMs = (System.nanoTime() - startNs) / 1_000_000.0
                    val audioMs = computeMusicAudioMs(totalBytes)
                    val measuredHtp = EngineBridge.refreshRuntimeCapabilities(
                        expectedGeneration = snapshot.generation,
                    )?.htpActive ?: snapshot.htpActive
                    val musicResult = MusicSelfCheckResult(
                        totalBytes = totalBytes,
                        audioMs = audioMs,
                        elapsedMs = elapsedMs,
                        firstPcmMs = firstPcmMs,
                        rtf = computeRealTimeFactor(elapsedMs, audioMs),
                    )
                    measurement.outcome = Outcome.DONE
                    PublicSelfCheck(
                        pcm = pcm,
                        size = size,
                        rate = EngineBridge.MUSIC_SAMPLE_RATE,
                        snapshot = snapshot,
                        htpActive = measuredHtp,
                        channels = EngineBridge.MUSIC_CHANNELS,
                        musicResult = musicResult,
                    )
                } finally {
                    // Free stream BEFORE cancel token, record selfCheck, and finish all BEFORE permit release.
                    try {
                        try {
                            if (handle != 0L) EngineBridge.nativeMusicStreamFree(handle)
                        } finally {
                            if (cancelPtr != 0L) EngineBridge.nativeCancelTokenFree(cancelPtr)
                        }
                    } finally {
                        Diagnostics.selfCheck = measurement.finish(cancelled)
                    }
                }
            }
        }

        private const val TAG = "PublicSelfCheck"

        internal fun <T> executeWithAdmission(
            admission: PlaybackAdmission,
            enabled: Boolean,
            cancelled: () -> Boolean,
            onTimeout: () -> Unit = {},
            block: () -> T?,
        ): T? = admission.withPermit(
            enabled = enabled,
            cancelled = cancelled,
            onTimeout = onTimeout,
            block = block,
        )

        internal fun runForActiveModality(context: Context): PublicSelfCheck? = withPerfCapture(context) {
            // Capture starts BEFORE ensureInitialized so cold-init qnn_open/vk_open events are recorded;
            // Diagnostics.streams.begin stays strictly after sampler startup so firstPcmMs is unaffected.
            val ready = runCatching { EngineBridge.ensureInitialized(context) }.getOrDefault(false)
            if (!ready) return@withPerfCapture null
            val snapshot = EngineBridge.currentSnapshot() ?: return@withPerfCapture null
            val modality = SelfCheckModality.fromCode(snapshot.modality) ?: return@withPerfCapture null
            when (modality) {
                SelfCheckModality.TTS -> runTts(snapshot)
                SelfCheckModality.MUSIC -> runMusicClip(snapshot)
            }
        }

        fun run(context: Context): PublicSelfCheck? = runForActiveModality(context)

        private fun runTts(snapshot: EngineSnapshot): PublicSelfCheck? {
            if (snapshot.outputHz <= 0) return null
            val modelFamily = readModelFamily().takeUnless { it == ModelFamily.MUSIC } ?: ModelFamily.UNKNOWN
            return executeWithAdmission(
                admission = PlaybackAdmission.npu,
                // Conservatively always acquire the NPU permit for TTS self-check even when
                // isHtpActiveIfInitialized() is transiently false during slim poison/rebuild.
                enabled = true,
                cancelled = { Thread.currentThread().isInterrupted },
                onTimeout = {
                    Log.w(TAG, "Self-check timed out waiting for NPU permit")
                },
            ) {
                val measurement = Diagnostics.streams.begin(
                    Route.SELF_CHECK,
                    snapshot.outputHz,
                    modelFamily = modelFamily,
                )
                var handle = 0L
                try {
                    measurement.outcome = Outcome.REJECTED
                    handle = EngineBridge.openSelfCheckStream(expectedGeneration = snapshot.generation)
                    if (handle == 0L) return@executeWithAdmission null
                    measurement.outcome = Outcome.READ_FAILED
                    read(handle, snapshot, measurement)
                } finally {
                    try {
                        if (handle != 0L) {
                            try {
                                measurement.capture(handle)
                            } finally {
                                EngineBridge.nativeStreamFree(handle)
                            }
                        }
                    } finally {
                        Diagnostics.selfCheck = measurement.finish(false)
                    }
                }
            }
        }

        private fun read(
            handle: Long,
            snapshot: EngineSnapshot,
            measurement: StreamMeasurement,
        ): PublicSelfCheck? {
            val buffer = ByteBuffer.allocateDirect(snapshot.chunkBytes)
            val chunk = ByteArray(buffer.capacity())
            val meta = IntArray(2)
            val rate = snapshot.outputHz
            val pcm = ByteArray(maxBytes(rate))
            var size = 0
            // Keep at most the first five seconds. Require a successful EOF even if
            // the utterance runs slightly long, so a late error cannot publish a clip.
            var total = 0
            while (true) {
                val status = EngineBridge.nativeReadPcmInto(handle, buffer, meta)
                if (status != EngineBridge.STATUS_OK) return null
                val count = meta[0]
                val final = meta[1] != 0
                if (count !in 0..chunk.size || count % 2 != 0 || (count == 0 && !final)) return null
                total += count
                if (total > pcm.size * 3) return null
                if (count > 0) {
                    buffer.position(0)
                    buffer.get(chunk, 0, count)
                    measurement.add(chunk, count)
                    val keep = minOf(count, pcm.size - size)
                    chunk.copyInto(pcm, size, 0, keep)
                    size += keep
                }
                if (final) {
                    if (size == 0) return null
                    // Sample live runtime backend BEFORE nativeStreamFree releases the active-stream pin.
                    val measuredHtp = EngineBridge.refreshRuntimeCapabilities(
                        expectedGeneration = snapshot.generation,
                    )?.htpActive ?: snapshot.htpActive
                    measurement.outcome = Outcome.DONE
                    return PublicSelfCheck(pcm, size, rate, snapshot, measuredHtp)
                }
            }
        }
    }
}
