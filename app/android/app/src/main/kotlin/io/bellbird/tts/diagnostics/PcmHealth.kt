package io.bellbird.tts.diagnostics

import kotlin.math.abs
import kotlin.math.log10

internal data class Quarter(val samples: Int, val db: Double, val hf: Double?, val jumps: Int)

internal data class PcmHealth(
    val peakAbs: Int,
    val clipCount: Long,
    val hardJumpCount: Long,
    val bodyDb: Double?,
    val tailDb: Double,
    val tailHfRatio: Double?,
    val quarters: List<Quarter?> = emptyList(),
)

/**
 * Keep only energy and jump totals in 1 ms bins. EOF can fall inside a bin:
 * include that fraction in Q4, so even the last sample is audited. Window
 * counts make the sub-ms slop explicit. Never retain per-sample magnitudes.
 */
internal class PcmMeter(sampleRate: Int) {
    private val binSamples = (sampleRate / 1000).also { require(it > 0) }
    private companion object {
        const val BINS = 1001
    }

    private val energy = LongArray(BINS)
    private val differences = LongArray(BINS)
    private val leading = LongArray(BINS)
    private val steps = IntArray(BINS)
    private var total = 0L
    private var power = 0L
    private var previous = 0
    private var peak = 0
    private var clips = 0L
    private var jumps = 0L

    fun add(bytes: ByteArray, length: Int) {
        var offset = 0
        val limit = minOf(bytes.size, length)
        while (offset + 1 < limit) {
            val index = (total / binSamples % BINS).toInt()
            val used = (total % binSamples).toInt()
            val n = minOf(binSamples - used, (limit - offset) / 2)
            var e = 0L
            var d = 0L
            var hits = 0
            var prev = previous
            if (used == 0) {
                energy[index] = 0
                differences[index] = 0
                steps[index] = 0
            }
            repeat(n) { i ->
                val x = (bytes[offset].toInt() and 255) or (bytes[offset + 1].toInt() shl 8)
                offset += 2
                peak = maxOf(peak, abs(x))
                if (x == -32768 || x == 32767) clips++
                val delta = if (total == 0L && i == 0) 0 else x - prev
                if (abs(delta) >= 16384) hits++
                val square = delta.toLong() * delta
                if (used + i == 0) leading[index] = square
                d += square
                e += x.toLong() * x
                prev = x
            }
            previous = prev
            energy[index] += e
            differences[index] += d
            steps[index] += hits
            power += e
            jumps += hits
            total += n
        }
    }

    private fun window(begin: Long, end: Long): Quarter? {
        val start = maxOf(0L, begin)
        val count = end - start
        if (count <= 0) return null
        var e = 0L
        var d = -leading[(start / binSamples % BINS).toInt()]
        var hits = 0
        var pos = start
        while (pos < end) {
            val i = (pos / binSamples % BINS).toInt()
            e += energy[i]
            d += differences[i]
            hits += steps[i]
            pos += binSamples
        }
        return Quarter(count.toInt(), db(e, count), if (e == 0L || count < 2) null else d / (4.0 * e), hits)
    }

    fun finish(): PcmHealth? {
        previous = 0
        if (total == 0L) return null
        // Keep the v1 110–120 ms tail comparable across upgrades.
        val start = maxOf(0L, ((total - 1) / (binSamples * 10) - 11) * binSamples * 10)
        val tail = window(start, total)!!
        var body = power
        var pos = start
        while (pos < total) {
            body -= energy[(pos / binSamples % BINS).toInt()]
            pos += binSamples
        }
        val aligned = total - total % binSamples
        val quarters = List(4) { i ->
            val begin = aligned - (4 - i) * 250 * binSamples
            window(begin, if (i == 3) total else begin + 250 * binSamples)
        }
        return PcmHealth(
            peak, clips, jumps, if (start == 0L) null else db(body, start),
            tail.db, tail.hf, quarters,
        )
    }

    private fun db(sum: Long, samples: Long): Double =
        if (sum == 0L) -120.0 else maxOf(-120.0, 10 * log10(sum.toDouble() / samples / 1073741824.0))
}
