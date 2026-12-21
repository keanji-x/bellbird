package io.bellbird.tts

import android.content.Context
import java.io.OutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder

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

/** Only the fixed native entry point can produce an exportable recording. */
internal class PublicSelfCheck private constructor(
    private val pcm: ByteArray,
    private val size: Int,
    private val rate: Int,
    internal val snapshot: EngineSnapshot,
    internal val htpActive: Boolean,
) {
    fun writeTo(output: OutputStream) {
        output.write(wavHeader(size, rate))
        output.write(pcm, 0, size)
    }

    companion object {
        private fun maxBytes(rate: Int) = rate * 2 * 5

        internal fun wavHeader(size: Int, rate: Int): ByteArray {
            require(size in 2..maxBytes(rate) && size % 2 == 0)
            return ByteBuffer.allocate(44).order(ByteOrder.LITTLE_ENDIAN)
                .put("RIFF".toByteArray()).putInt(36 + size).put("WAVEfmt ".toByteArray())
                .putInt(16).putShort(1).putShort(1).putInt(rate).putInt(rate * 2)
                .putShort(2).putShort(16).put("data".toByteArray()).putInt(size).array()
        }

        fun run(context: Context): PublicSelfCheck? {
            // Keep cold initialization out of the standardized synthesis timer.
            val ready = runCatching { EngineBridge.ensureInitialized(context) }.getOrDefault(false)
            if (!ready) return null
            val snapshot = EngineBridge.currentSnapshot()?.takeIf { it.outputHz > 0 } ?: return null
            val measurement = Diagnostics.streams.begin(Route.SELF_CHECK, snapshot.outputHz)
            var handle = 0L
            try {
                measurement.outcome = Outcome.REJECTED
                handle = EngineBridge.openSelfCheckStream(expectedGeneration = snapshot.generation)
                if (handle == 0L) return null
                measurement.outcome = Outcome.READ_FAILED
                return read(handle, snapshot, measurement)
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
