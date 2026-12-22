package io.bellbird.tts.roles

import android.annotation.SuppressLint
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import android.os.Handler
import android.os.Looper
import android.util.Log
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.abs
import kotlin.math.log10
import kotlin.math.sqrt

internal fun selectPreferredSampleRate(
    candidates: IntArray = VoiceRecorder.PREFERRED_SAMPLE_RATES,
    tryOpen: (Int) -> Boolean,
): Int? {
    for (rate in candidates) {
        if (tryOpen(rate)) return rate
    }
    return null
}

/**
 * Thread-safe offline microphone recorder for custom voice enrollment (mono PCM16).
 *
 * Prefers 48 kHz (`lcm(16, 24)` for lossless cross-model anchoring) with deterministic
 * `48 -> 44.1 -> 16 kHz` fallback (verifying `RECORDSTATE_RECORDING` before returning),
 * enforces the [MAX_RECORD_SECONDS] (10 s) anchor cap, guards all session state with a
 * monotonic generation counter, and fails fast on device drop or teardown timeout.
 */
class VoiceRecorder(
    private val onEvent: (Map<String, Any>) -> Unit,
) {
    companion object {
        private const val TAG = "BellbirdVoiceRecorder"
        val PREFERRED_SAMPLE_RATES = intArrayOf(48_000, 44_100, 16_000)
        const val MAX_RECORD_SECONDS = 10
        private const val PROGRESS_INTERVAL_MS = 64L
        private const val STOP_JOIN_TIMEOUT_MS = 2_000L
    }

    private val mainHandler = Handler(Looper.getMainLooper())
    private val lock = Any()
    private val stopRequested = AtomicBoolean(false)
    private val cancelled = AtomicBoolean(false)

    private var sessionGen: Long = 0L
    private var activeThread: Thread? = null
    private var activeRecord: AudioRecord? = null
    private var activeSampleRate: Int = PREFERRED_SAMPLE_RATES.last()
    private var capturedSamples: ShortArray = ShortArray(0)
    private var capturedLength: Int = 0
    private var captureFailed = false
    private var recording = false

    fun isRecording(): Boolean = synchronized(lock) { recording }

    /** Starts capture and returns the actual negotiated sample rate (`48000` / `44100` / `16000`). */
    @SuppressLint("MissingPermission")
    fun start(): Result<Int> {
        synchronized(lock) {
            if (recording || activeThread != null) {
                return Result.failure(IllegalStateException("Recording is already in progress"))
            }
            val opened = try {
                openBestAudioRecord()
            } catch (e: Exception) {
                return Result.failure(e)
            } ?: return Result.failure(
                IllegalStateException("Device microphone does not support 48/44.1/16 kHz mono PCM"),
            )
            val (record, sampleRate) = opened

            val gen = ++sessionGen
            stopRequested.set(false)
            cancelled.set(false)
            activeSampleRate = sampleRate
            capturedSamples = ShortArray(sampleRate * 6)
            capturedLength = 0
            captureFailed = false
            activeRecord = record
            recording = true

            val worker = Thread({
                captureLoop(record, sampleRate, gen)
            }, "BellbirdVoiceRecord")
            activeThread = worker
            try {
                worker.start()
            } catch (e: Throwable) {
                activeRecord = null
                activeThread = null
                recording = false
                capturedSamples = ShortArray(0)
                runCatching { record.stop() }
                runCatching { record.release() }
                return Result.failure(
                    if (e is Exception) e else IllegalStateException("Failed to start capture thread", e),
                )
            }
            return Result.success(sampleRate)
        }
    }

    fun stop(): DecodedPcm? {
        val thread: Thread?
        val gen: Long
        synchronized(lock) {
            gen = sessionGen
            if (!recording && activeThread == null) {
                return if (!cancelled.get() && !captureFailed && capturedLength > 0) {
                    val out = capturedSamples.copyOf(capturedLength)
                    val sr = activeSampleRate
                    capturedLength = 0
                    capturedSamples = ShortArray(0)
                    DecodedPcm(out, sr)
                } else {
                    capturedLength = 0
                    capturedSamples = ShortArray(0)
                    null
                }
            }
            stopRequested.set(true)
            thread = activeThread
            try {
                activeRecord?.stop()
            } catch (_: Exception) {
                // Capture loop will observe stopRequested and exit cleanly
            }
        }
        if (thread != null && thread !== Thread.currentThread()) {
            try {
                thread.join(STOP_JOIN_TIMEOUT_MS)
            } catch (_: InterruptedException) {
                Thread.currentThread().interrupt()
            }
            if (thread.isAlive) {
                synchronized(lock) {
                    if (sessionGen == gen) {
                        cancelled.set(true)
                    }
                }
                Log.w(TAG, "Capture thread did not stop within ${STOP_JOIN_TIMEOUT_MS}ms")
                return null
            }
        }
        synchronized(lock) {
            if (sessionGen != gen || cancelled.get() || captureFailed || capturedLength <= 0) {
                if (sessionGen == gen) {
                    capturedLength = 0
                    capturedSamples = ShortArray(0)
                }
                return null
            }
            val out = capturedSamples.copyOf(capturedLength)
            val sr = activeSampleRate
            capturedLength = 0
            capturedSamples = ShortArray(0)
            return DecodedPcm(out, sr)
        }
    }

    /**
     * Non-blocking cancellation safe to call from Android UI lifecycle callbacks (`onPause` /
     * `onDestroy`) without risking an ANR from joining the capture thread on the main thread.
     */
    fun cancelAsync() {
        val shouldEmit: Boolean
        val gen: Long
        synchronized(lock) {
            gen = sessionGen
            shouldEmit = recording || activeThread != null
            cancelled.set(true)
            stopRequested.set(true)
            try {
                activeRecord?.stop()
            } catch (_: Exception) {
                // Best-effort unblock of blocking AudioRecord.read
            }
            capturedLength = 0
            capturedSamples = ShortArray(0)
        }
        if (shouldEmit) {
            emit("cancelled", 0, -60.0, 0.0, false, gen)
        }
    }

    fun cancel() {
        val thread: Thread?
        val gen: Long
        synchronized(lock) {
            gen = sessionGen
            cancelled.set(true)
            stopRequested.set(true)
            thread = activeThread
            try {
                activeRecord?.stop()
            } catch (_: Exception) {
                // Best-effort unblock of blocking AudioRecord.read
            }
        }
        if (thread != null && thread !== Thread.currentThread()) {
            try {
                thread.join(STOP_JOIN_TIMEOUT_MS)
            } catch (_: InterruptedException) {
                Thread.currentThread().interrupt()
            }
        }
        val shouldEmit: Boolean
        synchronized(lock) {
            shouldEmit = sessionGen == gen
            if (shouldEmit) {
                capturedLength = 0
                capturedSamples = ShortArray(0)
            }
        }
        if (shouldEmit) {
            emit("cancelled", 0, -60.0, 0.0, false, gen)
        }
    }

    @SuppressLint("MissingPermission")
    private fun openBestAudioRecord(): Pair<AudioRecord, Int>? {
        var opened: AudioRecord? = null
        val selectedRate = selectPreferredSampleRate(PREFERRED_SAMPLE_RATES) { rate ->
            val minBufBytes = AudioRecord.getMinBufferSize(
                rate,
                AudioFormat.CHANNEL_IN_MONO,
                AudioFormat.ENCODING_PCM_16BIT,
            )
            if (minBufBytes <= 0) return@selectPreferredSampleRate false
            val bufferBytes = (minBufBytes * 2).coerceAtLeast(rate * 2 / 4) // >= 250ms
            val rec = createStartedAudioRecord(rate, bufferBytes)
            if (rec != null) {
                opened = rec
                true
            } else {
                false
            }
        }
        val rec = opened
        return if (selectedRate != null && rec != null) rec to selectedRate else null
    }

    @SuppressLint("MissingPermission")
    private fun createStartedAudioRecord(sampleRate: Int, bufferBytes: Int): AudioRecord? {
        val sources = intArrayOf(
            MediaRecorder.AudioSource.VOICE_RECOGNITION,
            MediaRecorder.AudioSource.MIC,
        )
        for (source in sources) {
            var candidate: AudioRecord? = null
            try {
                candidate = AudioRecord(
                    source,
                    sampleRate,
                    AudioFormat.CHANNEL_IN_MONO,
                    AudioFormat.ENCODING_PCM_16BIT,
                    bufferBytes,
                )
                if (candidate.state != AudioRecord.STATE_INITIALIZED) {
                    candidate.release()
                    continue
                }
                candidate.startRecording()
                if (candidate.recordingState == AudioRecord.RECORDSTATE_RECORDING) {
                    return candidate
                }
                Log.w(TAG, "AudioRecord did not enter RECORDSTATE_RECORDING for sr=$sampleRate source=$source")
                runCatching { candidate.stop() }
                candidate.release()
            } catch (e: SecurityException) {
                candidate?.let { runCatching { it.stop() }; runCatching { it.release() } }
                throw e
            } catch (e: Exception) {
                Log.w(TAG, "AudioRecord start failed for sr=$sampleRate source=$source: ${e.message}")
                candidate?.let { runCatching { it.stop() }; runCatching { it.release() } }
            }
        }
        return null
    }

    private fun captureLoop(record: AudioRecord, sampleRate: Int, gen: Long) {
        val maxSamples = sampleRate * MAX_RECORD_SECONDS
        val readChunk = ShortArray((sampleRate * 64 / 1_000).coerceAtLeast(1024))
        var limitReached = false
        var failed = false
        var lastProgressAt = 0L
        try {
            if (stopRequested.get()) {
                return
            }
            emit("recording", 0, -60.0, 0.0, false, gen)

            while (!stopRequested.get()) {
                val read = record.read(readChunk, 0, readChunk.size)
                if (read < 0) {
                    Log.w(TAG, "AudioRecord.read returned error $read")
                    failed = true
                    break
                }
                if (read == 0) continue

                var sumSq = 0.0
                var peak = 0
                for (i in 0 until read) {
                    val v = readChunk[i].toInt()
                    val a = abs(v)
                    if (a > peak) peak = a
                    val f = v / 32768.0
                    sumSq += f * f
                }
                val rms = sqrt(sumSq / read.toDouble()).coerceAtLeast(1e-6)
                val rmsDb = (20.0 * log10(rms)).coerceIn(-60.0, 0.0)
                val peakNorm = (peak / 32768.0).coerceIn(0.0, 1.0)

                val currentLen: Int
                synchronized(lock) {
                    if (sessionGen != gen || cancelled.get()) {
                        break
                    }
                    val spaceLeft = maxSamples - capturedLength
                    val toCopy = read.coerceAtMost(spaceLeft)
                    if (toCopy > 0) {
                        if (capturedLength + toCopy > capturedSamples.size) {
                            val newCap = (capturedSamples.size * 2)
                                .coerceAtLeast(capturedLength + toCopy)
                                .coerceAtMost(maxSamples)
                            capturedSamples = capturedSamples.copyOf(newCap)
                        }
                        System.arraycopy(readChunk, 0, capturedSamples, capturedLength, toCopy)
                        capturedLength += toCopy
                    }
                    currentLen = capturedLength
                    if (capturedLength >= maxSamples) {
                        limitReached = true
                        stopRequested.set(true)
                    }
                }

                val now = System.currentTimeMillis()
                if (limitReached || now - lastProgressAt >= PROGRESS_INTERVAL_MS) {
                    lastProgressAt = now
                    val elapsedMs = (currentLen.toLong() * 1_000L / sampleRate.toLong()).toInt()
                    emit(
                        state = if (limitReached) "limit_reached" else "recording",
                        elapsedMs = elapsedMs,
                        rmsDb = rmsDb,
                        peak = peakNorm,
                        limitReached = limitReached,
                        gen = gen,
                    )
                }
            }
        } catch (e: Exception) {
            Log.e(TAG, "Recording loop error: ${e.message}")
            failed = true
        } finally {
            // Detach activeRecord first so concurrent stop()/cancel() cannot race with release(),
            // then release hardware AudioRecord BEFORE clearing activeThread/recording so a new
            // start() cannot overlap with hardware teardown.
            synchronized(lock) {
                if (sessionGen == gen) {
                    activeRecord = null
                }
            }
            try {
                if (record.recordingState == AudioRecord.RECORDSTATE_RECORDING) {
                    record.stop()
                }
            } catch (_: Exception) {
                // Ignore stop race
            }
            try {
                record.release()
            } catch (_: Exception) {
                // Best-effort cleanup
            }
            val finalElapsedMs: Int
            val shouldEmitFinal: Boolean
            synchronized(lock) {
                if (sessionGen == gen) {
                    if (failed) {
                        captureFailed = true
                        capturedLength = 0
                        capturedSamples = ShortArray(0)
                    }
                    activeThread = null
                    recording = false
                    finalElapsedMs = (capturedLength.toLong() * 1_000L / sampleRate.toLong()).toInt()
                    shouldEmitFinal = !cancelled.get()
                } else {
                    finalElapsedMs = 0
                    shouldEmitFinal = false
                }
            }
            if (shouldEmitFinal) {
                if (failed) {
                    emit("error", 0, -60.0, 0.0, false, gen)
                } else if (!limitReached) {
                    emit("stopped", finalElapsedMs, -60.0, 0.0, false, gen)
                }
            }
        }
    }

    private fun emit(
        state: String,
        elapsedMs: Int,
        rmsDb: Double,
        peak: Double,
        limitReached: Boolean,
        gen: Long,
    ) {
        val payload = mapOf<String, Any>(
            "state" to state,
            "elapsedMs" to elapsedMs,
            "maxDurationMs" to (MAX_RECORD_SECONDS * 1_000),
            "rmsDb" to rmsDb,
            "peak" to peak,
            "limitReached" to limitReached,
        )
        mainHandler.post {
            if (synchronized(lock) { sessionGen == gen }) {
                onEvent(payload)
            }
        }
    }
}
