package io.bellbird.tts.speech

import android.content.Context
import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioTrack
import android.os.Handler
import android.os.Looper
import android.os.PowerManager
import android.os.SystemClock
import android.util.Log
import io.bellbird.tts.EngineBridge
import io.bellbird.tts.diagnostics.Diagnostics
import io.bellbird.tts.diagnostics.Outcome
import io.bellbird.tts.diagnostics.Route
import io.bellbird.tts.engine.PlaybackAdmission
import io.bellbird.tts.engine.PreviewQueue
import java.nio.ByteBuffer
import java.util.concurrent.atomic.AtomicInteger

/**
 * In-app foreground preview player wired to the exact same Rust `EngineBridge` singleton.
 * Plays native-rate PCM16 Mono via AudioTrack with <20ms cancel and live progress callbacks
 * so the Braun Vertical Glass Vernier needle moves in real sync with audio playback.
 */
class PreviewPlayer(
    private val context: Context,
    private val onEvent: (Map<String, Any>) -> Unit,
) {
    companion object {
        private const val TAG = "PreviewPlayer"
        private val previews = PreviewQueue()
    }

    private val mainHandler = Handler(Looper.getMainLooper())
    private val generation = AtomicInteger(0)
    private val stateLock = Any()

    @Volatile
    private var activeCancelToken: Long = 0L

    @Volatile
    private var activeTrack: AudioTrack? = null

    private var currentRequestId = 0L

    fun start(
        voiceId: String,
        text: String,
        speechRate: Float = 1.0f,
        startProgress: Double = 0.0,
        requestId: Long = 0L,
        controlPromptOverride: String? = null,
        voiceDesign: Boolean = false,
    ) {
        stop(emitIdle = false)
        val myGen = generation.incrementAndGet()
        currentRequestId = requestId

        val cleanText = text.trim()
        if (cleanText.isEmpty()) {
            emitState(myGen, requestId, playing = false, progress = 0.0, elapsedMs = 0, totalMs = 0, completed = false, failed = true)
            return
        }

        val clampedStart = startProgress.coerceIn(0.0, 0.92)
        val startIndex = ((cleanText.length * clampedStart).toInt()).coerceIn(0, (cleanText.length - 1).coerceAtLeast(0))
        val sliceText = spokenText(cleanText, startIndex)
        if (sliceText.isEmpty()) {
            emitState(myGen, requestId, playing = false, progress = 1.0,
                elapsedMs = 0, totalMs = 0, completed = true)
            return
        }

        // Estimate full duration matching Bellbird speech cadence (~180ms/char / effectiveRate).
        // Native style-control models (VoxCPM2) allow explicit rates up to 1.5x via 3-zone
        // adaptive TSM and snap near-1.0x requests to 1.0f zero-DSP passthrough.
        val nonWsFull = cleanText.count { !it.isWhitespace() }.coerceAtLeast(1)
        val rate = resolveEffectiveSpeechRate(speechRate, supportsStyleControl = false)
        val initialRate = resolveEffectiveSpeechRate(rate, EngineBridge.isStyleControlActiveIfInitialized())
        var estimatedTotalMs = ((nonWsFull * 180.0 / initialRate).toLong()).coerceIn(1_500L, 120_000L)
        var baseElapsedMs = (estimatedTotalMs * clampedStart).toLong()

        previews.submit({ generation.get() == myGen }) {
            val snapshot = try {
                if (EngineBridge.ensureInitialized(context)) {
                    EngineBridge.currentSnapshot()?.takeIf { it.outputHz > 0 }
                } else {
                    null
                }
            } catch (e: Exception) {
                Log.w(TAG, "Preview initialization failed", e)
                null
            }
            val cancelToken = if (snapshot != null) {
                try {
                    EngineBridge.nativeCancelTokenNew()
                } catch (e: Exception) {
                    Log.w(TAG, "Preview cancel token allocation failed", e)
                    0L
                }
            } else {
                0L
            }
            if (snapshot == null || cancelToken == 0L) {
                if (cancelToken != 0L) EngineBridge.nativeCancelTokenFree(cancelToken)
                emitState(myGen, requestId, playing = false, progress = clampedStart,
                    elapsedMs = baseElapsedMs, totalMs = estimatedTotalMs, completed = false, failed = true)
                return@submit
            }

            synchronized(stateLock) {
                if (generation.get() != myGen) {
                    EngineBridge.nativeCancelTokenFree(cancelToken)
                    return@submit
                }
                activeCancelToken = cancelToken
            }

            val sampleRate = snapshot.outputHz
            val chunkBytes = snapshot.chunkBytes
            val statusBuf = IntArray(1)
            val metaBuf = IntArray(2)

            var streamHandle = 0L
            var track: AudioTrack? = null
            var completed = false
            var cancelled = false
            val wakeLock = try {
                val pm = context.getSystemService(Context.POWER_SERVICE) as? PowerManager
                pm?.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "Bellbird:PreviewPlayback")?.apply {
                    setReferenceCounted(false)
                    acquire(10 * 60 * 1000L)
                }
            } catch (_: Exception) {
                null
            }

            val measurement = Diagnostics.streams.begin(Route.PREVIEW, sampleRate)
            try {
                val directBuf = ByteBuffer.allocateDirect(chunkBytes)
                val pcmBytes = ByteArray(chunkBytes)
                PlaybackAdmission.npu.withPermit(
                    enabled = EngineBridge.isHtpActiveIfInitialized(),
                    cancelled = { generation.get() != myGen },
                    onTimeout = { Log.w(TAG, "Preview waiting for system TTS timed out") },
                ) {
                    try {
                        val supportsStyleControl = EngineBridge.supportsStyleControl(context)
                        val effectiveRate = resolveEffectiveSpeechRate(rate, supportsStyleControl)
                        estimatedTotalMs = ((nonWsFull * 180.0 / effectiveRate).toLong()).coerceIn(1_500L, 120_000L)
                        baseElapsedMs = (estimatedTotalMs * clampedStart).toLong()
                        streamHandle = if (supportsStyleControl) {
                            val isExplicitOverride = controlPromptOverride != null
                            val effectivePrompt = if (isExplicitOverride) {
                                VoicePreferences.sanitizeControlPrompt(controlPromptOverride)
                                    .takeIf { it.isNotEmpty() }
                            } else {
                                VoicePreferences.resolveActiveControlPrompt(
                                    context,
                                    EngineBridge.listBuiltinStylePresets(),
                                    voiceId,
                                )
                            }
                            val intentMode = when {
                                voiceDesign && effectivePrompt != null ->
                                    EngineBridge.INTENT_VOICE_DESIGN_PREVIEW
                                isExplicitOverride -> EngineBridge.INTENT_MANUAL_OVERRIDE
                                else -> EngineBridge.INTENT_FOLLOW_SETTINGS
                            }
                            EngineBridge.openSynthesizeStreamWithIntent(
                                sliceText,
                                voiceId,
                                effectiveRate,
                                intentMode,
                                effectivePrompt,
                                cancelToken,
                                statusBuf,
                                expectedGeneration = snapshot.generation,
                            )
                        } else {
                            EngineBridge.openSynthesizeStream(
                                sliceText,
                                voiceId,
                                rate,
                                cancelToken,
                                statusBuf,
                                expectedGeneration = snapshot.generation,
                            )
                        }
                        if (streamHandle == 0L || statusBuf[0] != EngineBridge.STATUS_OK) {
                            Log.w(TAG, "Preview synthesize failed: status=${statusBuf[0]}")
                            return@submit
                        }

                        check(EngineBridge.nativeEnableAudiobookBuffer(streamHandle) == EngineBridge.STATUS_OK) {
                            "Cannot configure preview buffering"
                        }

                        measurement.outcome = Outcome.PLAYBACK_FAILED
                        val minBufSize = AudioTrack.getMinBufferSize(
                            sampleRate,
                            AudioFormat.CHANNEL_OUT_MONO,
                            AudioFormat.ENCODING_PCM_16BIT,
                        ).coerceAtLeast(chunkBytes)

                        val trackBufferBytes = maxOf(minBufSize * 4, chunkBytes * 4)
                        track = AudioTrack.Builder()
                            .setAudioAttributes(
                                AudioAttributes.Builder()
                                    .setUsage(AudioAttributes.USAGE_MEDIA)
                                    .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                                    .build()
                            )
                            .setAudioFormat(
                                AudioFormat.Builder()
                                    .setSampleRate(sampleRate)
                                    .setEncoding(AudioFormat.ENCODING_PCM_16BIT)
                                    .setChannelMask(AudioFormat.CHANNEL_OUT_MONO)
                                    .build()
                            )
                            .setBufferSizeInBytes(trackBufferBytes)
                            .setTransferMode(AudioTrack.MODE_STREAM)
                            .build()

                        synchronized(stateLock) {
                            if (generation.get() != myGen) {
                                return@submit
                            }
                            activeTrack = track
                        }

                        var started = false
                        // Rust gates the first pull. Only prime the small hardware buffer here.
                        val prefillBytes = chunkBytes * 2L
                        var totalWrittenBytes = 0L
                        var lastAmplitude = 0.0

                        while (generation.get() == myGen) {
                            val readStatus = EngineBridge.nativeReadPcmInto(streamHandle, directBuf, metaBuf)
                            if (readStatus == EngineBridge.STATUS_ERR_CANCELLED) {
                                cancelled = true
                                break
                            }
                            if (readStatus != EngineBridge.STATUS_OK) {
                                measurement.outcome = Outcome.READ_FAILED
                                break
                            }

                            val bytesWritten = metaBuf[0]
                            val isFinal = metaBuf[1] != 0

                            if (bytesWritten > 0) {
                                directBuf.position(0)
                                directBuf.get(pcmBytes, 0, bytesWritten)
                                measurement.add(pcmBytes, bytesWritten)
                                var offset = 0
                                while (offset < bytesWritten && generation.get() == myGen) {
                                    val written = track.write(pcmBytes, offset, bytesWritten - offset, AudioTrack.WRITE_BLOCKING)
                                    if (generation.get() != myGen) return@submit
                                    check(written > 0) { "AudioTrack write failed: $written" }
                                    offset += written
                                    totalWrittenBytes += written
                                }
                            }

                            // Prebuffering is not playback. Also start short utterances whose
                            // final packet contains no samples.
                            if (!started && totalWrittenBytes > 0 && (totalWrittenBytes >= prefillBytes || isFinal)) {
                                synchronized(stateLock) {
                                    if (generation.get() != myGen) return@submit
                                    track.play()
                                    started = track.playState == AudioTrack.PLAYSTATE_PLAYING
                                }
                                if (!started) break
                            }
                            if (started && generation.get() == myGen) {
                                val playedMs = (track.playbackHeadPosition.toLong() and 0xFFFF_FFFFL) * 1000L / sampleRate
                                val elapsed = (baseElapsedMs + playedMs).coerceAtMost(estimatedTotalMs)
                                val amp = computeRmsAmplitude(pcmBytes, bytesWritten)
                                lastAmplitude = amp
                                emitState(
                                    myGen, requestId,
                                    playing = true,
                                    progress = (elapsed.toDouble() / estimatedTotalMs).coerceIn(clampedStart, 0.995),
                                    elapsedMs = elapsed,
                                    totalMs = estimatedTotalMs,
                                    completed = false,
                                    amplitude = amp,
                                    htpActive = EngineBridge.isHtpActiveIfInitialized(),
                                )
                            }
                            if (isFinal) {
                                // Keep AudioTrack PLAYING while draining buffered speech tail: AOSP resets
                                // playbackHeadPosition to 0 immediately on stop() for PCM MODE_STREAM.
                                // Append zero-PCM silence (not counted in totalWrittenFrames) so short clips
                                // release AudioFlinger's FS_FILLING gate and long clips flush without underrun.
                                val totalWrittenFrames = totalWrittenBytes / 2L
                                if (started && totalWrittenFrames > 0L && generation.get() == myGen) {
                                    val bufferFrames = runCatching { track.bufferSizeInFrames }
                                        .getOrDefault((trackBufferBytes / 2).coerceAtLeast(1))
                                    val actualBufferBytes = maxOf(trackBufferBytes, bufferFrames * 2)
                                    val padBytes = previewDrainSilencePadBytes(
                                        totalWrittenBytes = totalWrittenBytes,
                                        bufferSizeInBytes = actualBufferBytes,
                                        minBufSize = minBufSize,
                                    )
                                    if (padBytes > 0L) {
                                        val silenceChunk = ByteArray(sampleRate * 2 / 20) // 50 ms
                                        var padRemaining = padBytes
                                        while (padRemaining > 0L && generation.get() == myGen) {
                                            val toWrite = minOf(padRemaining, silenceChunk.size.toLong()).toInt()
                                            val written = track.write(silenceChunk, 0, toWrite, AudioTrack.WRITE_BLOCKING)
                                            if (generation.get() != myGen) break
                                            check(written >= 0) { "AudioTrack silence pad write failed: $written" }
                                            if (written == 0) break
                                            padRemaining -= written
                                        }
                                    }
                                    if (generation.get() == myGen) {
                                        val drained = drainAudioTrackPlayback(
                                            totalFrames = totalWrittenFrames,
                                            sampleRate = sampleRate,
                                            bufferFrames = bufferFrames,
                                            cancelled = { generation.get() != myGen },
                                            headPosition = {
                                                if (generation.get() != myGen) {
                                                    0L
                                                } else {
                                                    track.playbackHeadPosition.toLong() and 0xFFFF_FFFFL
                                                }
                                            },
                                            onProgress = { headFrames ->
                                                if (generation.get() == myGen) {
                                                    val playedMs = headFrames * 1000L / sampleRate
                                                    val elapsed = (baseElapsedMs + playedMs).coerceAtMost(estimatedTotalMs)
                                                    val remainingFrac = ((totalWrittenFrames - headFrames).toDouble() /
                                                        bufferFrames.coerceAtLeast(1)).coerceIn(0.0, 1.0)
                                                    emitState(
                                                        myGen, requestId,
                                                        playing = true,
                                                        progress = (elapsed.toDouble() / estimatedTotalMs).coerceIn(clampedStart, 0.995),
                                                        elapsedMs = elapsed,
                                                        totalMs = estimatedTotalMs,
                                                        completed = false,
                                                        amplitude = lastAmplitude * remainingFrac,
                                                        htpActive = EngineBridge.isHtpActiveIfInitialized(),
                                                    )
                                                }
                                            },
                                            nowMs = { SystemClock.elapsedRealtime() },
                                        )
                                        completed = drained && generation.get() == myGen
                                    }
                                } else {
                                    // Clean zero-byte EOF (e.g. URL-only input stripped by Rust) is normal completion.
                                    completed = generation.get() == myGen
                                }
                                break
                            }
                        }
                    } finally {
                        if (streamHandle != 0L) {
                            val handle = streamHandle
                            streamHandle = 0L
                            try {
                                measurement.capture(handle)
                            } finally {
                                EngineBridge.nativeStreamFree(handle)
                            }
                        }
                    }
                }
            } catch (e: Exception) {
                Log.w(TAG, "Preview playback stopped: ${e.message}")
            } finally {
                val underruns: Int?
                synchronized(stateLock) {
                    if (activeCancelToken == cancelToken) activeCancelToken = 0L
                    if (activeTrack === track) activeTrack = null
                    underruns = runCatching { track?.underrunCount }.getOrNull()
                    try {
                        track?.pause()
                        track?.flush()
                    } catch (_: Exception) {}
                    try {
                        track?.release()
                    } catch (_: Exception) {}
                }
                if (completed) measurement.outcome = Outcome.DONE
                measurement.finish(cancelled || generation.get() != myGen, underruns)
                if (cancelToken != 0L) EngineBridge.nativeCancelTokenFree(cancelToken)
                try {
                    if (wakeLock?.isHeld == true) wakeLock.release()
                } catch (_: Exception) {}

                if (generation.get() == myGen) {
                    emitState(
                        myGen, requestId,
                        playing = false,
                        progress = if (completed) 1.0 else clampedStart,
                        elapsedMs = if (completed) estimatedTotalMs else baseElapsedMs,
                        totalMs = estimatedTotalMs,
                        completed = completed,
                        failed = !completed && !cancelled,
                        htpActive = EngineBridge.isHtpActiveIfInitialized(),
                    )
                }
            }
        }
    }

    fun stop(emitIdle: Boolean = true) {
        val stoppedGen = generation.incrementAndGet()
        synchronized(stateLock) {
            // Serialize pause/flush with worker release() so AudioTrack is never touched after release.
            val token = activeCancelToken
            if (token != 0L) EngineBridge.nativeCancel(token)
            val track = activeTrack
            activeCancelToken = 0L
            activeTrack = null
            try {
                track?.pause()
                track?.flush()
            } catch (_: Exception) {}
        }
        if (emitIdle) {
            emitState(stoppedGen, currentRequestId, playing = false, progress = -1.0, elapsedMs = -1, totalMs = -1, completed = false)
        }
    }

    private fun computeRmsAmplitude(pcm: ByteArray, length: Int): Double {
        val sampleCount = length / 2
        if (sampleCount <= 0) return 0.0
        var sumSq = 0.0
        var i = 0
        // Stride by 8 samples for ultra-low CPU overhead
        var counted = 0
        while (i + 1 < length) {
            val lo = pcm[i].toInt() and 0xFF
            val hi = pcm[i + 1].toInt()
            val sample = ((hi shl 8) or lo) / 32768.0
            sumSq += sample * sample
            counted++
            i += 16
        }
        if (counted == 0) return 0.0
        val rms = kotlin.math.sqrt(sumSq / counted)
        return (rms * 3.2).coerceIn(0.0, 1.0)
    }

    private fun emitState(
        owner: Int,
        requestId: Long,
        playing: Boolean,
        progress: Double,
        elapsedMs: Long,
        totalMs: Long,
        completed: Boolean,
        amplitude: Double = 0.0,
        failed: Boolean = false,
        htpActive: Boolean? = null,
    ) {
        val payload = hashMapOf<String, Any>(
            "requestId" to requestId,
            "failed" to failed,
            "playing" to playing,
            "progress" to progress,
            "elapsedMs" to elapsedMs,
            "totalMs" to totalMs,
            "completed" to completed,
            "amplitude" to amplitude,
        )
        if (htpActive != null) payload["htpActive"] = htpActive
        mainHandler.post { if (generation.get() == owner) onEvent(payload) }
    }
}
