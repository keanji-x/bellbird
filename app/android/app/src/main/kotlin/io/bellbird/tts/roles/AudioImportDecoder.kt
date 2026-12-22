package io.bellbird.tts.roles

import android.content.Context
import android.media.AudioFormat
import android.media.MediaCodec
import android.media.MediaExtractor
import android.media.MediaFormat
import android.net.Uri
import java.io.File
import java.nio.ByteOrder
import kotlin.math.roundToInt

/**
 * Mono PCM16 buffer decoded from an imported audio file or captured from the microphone.
 */
data class DecodedPcm(
    val samples: ShortArray,
    val sampleRate: Int,
    val offsetMs: Long = 0,
    val totalMs: Long = 0,
) {
    val durationMs: Long
        get() = if (sampleRate > 0) (samples.size.toLong() * 1_000L) / sampleRate.toLong() else 0L
}

/**
 * Offline Android platform audio decoder (`MediaExtractor` + `MediaCodec`, zero third-party deps).
 * Decodes WAV / MP3 / M4A / AAC / OGG / OPUS / FLAC from a SAF [Uri] or local file path into
 * mono PCM16, bounded to [MAX_DECODE_SECONDS] to prevent OOM on long podcasts or audiobooks.
 */
object AudioImportDecoder {
    const val MAX_DECODE_SECONDS = 30
    private const val MIN_SAMPLE_RATE = 8_000
    private const val MAX_SAMPLE_RATE = 192_000
    private const val DEQUEUE_TIMEOUT_US = 10_000L
    private const val MAX_STALL_ITERATIONS = 500

    fun decodeUri(
        context: Context,
        uri: Uri,
        isCancelled: () -> Boolean = { false },
        offsetMs: Long = 0,
    ): DecodedPcm {
        val extractor = MediaExtractor()
        try {
            extractor.setDataSource(context.applicationContext, uri, null)
            return decodeFromExtractor(extractor, isCancelled, offsetMs)
        } finally {
            try {
                extractor.release()
            } catch (_: Exception) {
                // Best-effort cleanup
            }
        }
    }

    fun decodeFile(
        filePath: String,
        isCancelled: () -> Boolean = { false },
    ): DecodedPcm {
        val file = File(filePath)
        if (!file.isFile || !file.canRead()) {
            throw IllegalArgumentException("Audio file does not exist or is unreadable")
        }
        val extractor = MediaExtractor()
        try {
            extractor.setDataSource(file.absolutePath)
            return decodeFromExtractor(extractor, isCancelled)
        } finally {
            try {
                extractor.release()
            } catch (_: Exception) {
                // Best-effort cleanup
            }
        }
    }

    private fun decodeFromExtractor(
        extractor: MediaExtractor,
        isCancelled: () -> Boolean,
        offsetMs: Long = 0,
    ): DecodedPcm {
        var audioTrackIndex = -1
        var inputFormat: MediaFormat? = null
        var mime: String? = null
        for (i in 0 until extractor.trackCount) {
            val fmt = extractor.getTrackFormat(i)
            val m = fmt.getString(MediaFormat.KEY_MIME)
            if (m != null && m.startsWith("audio/")) {
                audioTrackIndex = i
                inputFormat = fmt
                mime = m
                break
            }
        }
        if (audioTrackIndex < 0 || inputFormat == null || mime == null) {
            throw IllegalArgumentException("No supported audio track found in file")
        }
        extractor.selectTrack(audioTrackIndex)
        val totalMs = if (inputFormat.containsKey(MediaFormat.KEY_DURATION)) {
            inputFormat.getLong(MediaFormat.KEY_DURATION) / 1000
        } else 0L
        if (offsetMs > 0) extractor.seekTo(offsetMs * 1000, MediaExtractor.SEEK_TO_CLOSEST_SYNC)
        val actualMs = extractor.sampleTime.coerceAtLeast(0) / 1000

        var sampleRate = if (inputFormat.containsKey(MediaFormat.KEY_SAMPLE_RATE)) {
            inputFormat.getInteger(MediaFormat.KEY_SAMPLE_RATE)
        } else {
            16_000
        }
        var channels = if (inputFormat.containsKey(MediaFormat.KEY_CHANNEL_COUNT)) {
            inputFormat.getInteger(MediaFormat.KEY_CHANNEL_COUNT)
        } else {
            1
        }
        if (channels !in 1..8) {
            throw IllegalArgumentException("Unsupported audio channel count: $channels")
        }
        var pcmEncoding = readPcmEncoding(inputFormat)

        var codec: MediaCodec? = null
        var codecStarted = false
        try {
            codec = MediaCodec.createDecoderByType(mime)
            codec.configure(inputFormat, null, null, 0)
            codec.start()
            codecStarted = true

            val bufferInfo = MediaCodec.BufferInfo()
            var sawInputEos = false
            var sawOutputEos = false
            var stallCount = 0

            val initialCap = (sampleRate.coerceIn(MIN_SAMPLE_RATE, 48_000) * 6).coerceAtLeast(16_384)
            var outBuf = ShortArray(initialCap)
            var outLen = 0

            fun maxMonoSamples(): Int {
                val sr = sampleRate.coerceIn(MIN_SAMPLE_RATE, MAX_SAMPLE_RATE)
                return sr * MAX_DECODE_SECONDS
            }

            fun appendMonoSample(s: Short) {
                if (outLen >= outBuf.size) {
                    val newSize = (outBuf.size * 2).coerceAtMost(maxMonoSamples()).coerceAtLeast(outLen + 1)
                    outBuf = outBuf.copyOf(newSize)
                }
                outBuf[outLen++] = s
            }

            while (!sawOutputEos && outLen < maxMonoSamples()) {
                if (isCancelled()) {
                    throw InterruptedException("Audio import cancelled")
                }

                var madeProgress = false
                if (!sawInputEos) {
                    val inIndex = codec.dequeueInputBuffer(DEQUEUE_TIMEOUT_US)
                    if (inIndex >= 0) {
                        val inBuf = codec.getInputBuffer(inIndex)
                        if (inBuf == null) {
                            codec.queueInputBuffer(
                                inIndex,
                                0,
                                0,
                                0L,
                                MediaCodec.BUFFER_FLAG_END_OF_STREAM,
                            )
                            throw IllegalArgumentException("Audio decoder returned null input buffer")
                        }
                        val sampleSize = extractor.readSampleData(inBuf, 0)
                        if (sampleSize < 0) {
                            codec.queueInputBuffer(
                                inIndex,
                                0,
                                0,
                                0L,
                                MediaCodec.BUFFER_FLAG_END_OF_STREAM,
                            )
                            sawInputEos = true
                        } else {
                            val ptsUs = extractor.sampleTime.coerceAtLeast(0L)
                            codec.queueInputBuffer(inIndex, 0, sampleSize, ptsUs, 0)
                            extractor.advance()
                        }
                        madeProgress = true
                    }
                }

                val outIndex = codec.dequeueOutputBuffer(bufferInfo, DEQUEUE_TIMEOUT_US)
                when {
                    outIndex == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED -> {
                        val newFmt = codec.outputFormat
                        if (newFmt.containsKey(MediaFormat.KEY_SAMPLE_RATE)) {
                            sampleRate = newFmt.getInteger(MediaFormat.KEY_SAMPLE_RATE)
                        }
                        if (newFmt.containsKey(MediaFormat.KEY_CHANNEL_COUNT)) {
                            channels = newFmt.getInteger(MediaFormat.KEY_CHANNEL_COUNT)
                        }
                        if (channels !in 1..8) {
                            throw IllegalArgumentException("Unsupported audio channel count: $channels")
                        }
                        pcmEncoding = readPcmEncoding(newFmt)
                        madeProgress = true
                    }
                    outIndex == MediaCodec.INFO_TRY_AGAIN_LATER -> {
                        // Checked against bounded stallCount below.
                    }
                    outIndex >= 0 -> {
                        madeProgress = true
                        try {
                            val outByteBuf = codec.getOutputBuffer(outIndex)
                            if (outByteBuf != null && bufferInfo.size > 0) {
                                val slice = outByteBuf.duplicate()
                                val offset = bufferInfo.offset
                                val size = bufferInfo.size
                                val end = offset.toLong() + size.toLong()
                                if (offset < 0 || size < 0 || end > slice.capacity().toLong()) {
                                    throw IllegalArgumentException(
                                        "Invalid MediaCodec output buffer slice: offset=$offset size=$size cap=${slice.capacity()}",
                                    )
                                }
                                slice.clear()
                                slice.limit(end.toInt())
                                slice.position(offset)
                                slice.order(ByteOrder.LITTLE_ENDIAN)

                                val limit = maxMonoSamples()
                                when (pcmEncoding) {
                                    AudioFormat.ENCODING_PCM_16BIT -> {
                                        val bytesPerFrame = channels * 2
                                        val frames = slice.remaining() / bytesPerFrame
                                        for (f in 0 until frames) {
                                            if (outLen >= limit) break
                                            var sum = 0
                                            for (c in 0 until channels) {
                                                sum += slice.short.toInt()
                                            }
                                            val mono = (sum / channels).coerceIn(
                                                Short.MIN_VALUE.toInt(),
                                                Short.MAX_VALUE.toInt(),
                                            )
                                            appendMonoSample(mono.toShort())
                                        }
                                    }
                                    AudioFormat.ENCODING_PCM_FLOAT -> {
                                        val bytesPerFrame = channels * 4
                                        val frames = slice.remaining() / bytesPerFrame
                                        for (f in 0 until frames) {
                                            if (outLen >= limit) break
                                            var sum = 0.0f
                                            for (c in 0 until channels) {
                                                val v = slice.float
                                                if (v.isFinite()) sum += v
                                            }
                                            val avg = (sum / channels.toFloat()).coerceIn(-1.0f, 1.0f)
                                            val mono = (avg * 32767.0f).roundToInt().coerceIn(
                                                Short.MIN_VALUE.toInt(),
                                                Short.MAX_VALUE.toInt(),
                                            )
                                            appendMonoSample(mono.toShort())
                                        }
                                    }
                                    AudioFormat.ENCODING_PCM_8BIT -> {
                                        val frames = slice.remaining() / channels
                                        for (f in 0 until frames) {
                                            if (outLen >= limit) break
                                            var sum = 0
                                            for (c in 0 until channels) {
                                                val u8 = slice.get().toInt() and 0xFF
                                                sum += (u8 - 128) shl 8
                                            }
                                            val mono = (sum / channels).coerceIn(
                                                Short.MIN_VALUE.toInt(),
                                                Short.MAX_VALUE.toInt(),
                                            )
                                            appendMonoSample(mono.toShort())
                                        }
                                    }
                                    else -> {
                                        throw IllegalArgumentException(
                                            "Unsupported decoded PCM encoding: $pcmEncoding",
                                        )
                                    }
                                }
                            }
                            if ((bufferInfo.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0) {
                                sawOutputEos = true
                            }
                        } finally {
                            codec.releaseOutputBuffer(outIndex, false)
                        }
                    }
                }

                if (madeProgress) {
                    stallCount = 0
                } else {
                    stallCount += 1
                    if (stallCount > MAX_STALL_ITERATIONS) {
                        if (sawInputEos && outLen > 0) {
                            break
                        }
                        throw IllegalArgumentException("Audio decoder stalled on malformed stream")
                    }
                }
            }

            if (sampleRate !in MIN_SAMPLE_RATE..MAX_SAMPLE_RATE) {
                throw IllegalArgumentException("Unsupported audio sample rate: $sampleRate Hz")
            }
            if (outLen == 0) {
                throw IllegalArgumentException("Decoded audio contains no samples")
            }
            return DecodedPcm(outBuf.copyOf(outLen), sampleRate, actualMs, totalMs)
        } finally {
            if (codec != null) {
                if (codecStarted) {
                    try {
                        codec.stop()
                    } catch (_: Exception) {
                        // Ignore stop errors on abnormal exit
                    }
                }
                try {
                    codec.release()
                } catch (_: Exception) {
                    // Best-effort cleanup
                }
            }
        }
    }

    private fun readPcmEncoding(format: MediaFormat): Int {
        return if (format.containsKey(MediaFormat.KEY_PCM_ENCODING)) {
            format.getInteger(MediaFormat.KEY_PCM_ENCODING)
        } else {
            AudioFormat.ENCODING_PCM_16BIT
        }
    }
}
