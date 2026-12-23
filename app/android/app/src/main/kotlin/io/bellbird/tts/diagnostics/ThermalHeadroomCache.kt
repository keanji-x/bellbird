package io.bellbird.tts.diagnostics

import android.os.Build
import android.os.PowerManager
import android.os.SystemClock

/**
 * Single process-wide cache for Android 11+ `PowerManager.getThermalHeadroom(10)`.
 *
 * Android enforces a process-wide rate limit (~1 call / 10 s) and returns `NaN` when over-polled.
 * Centralizing all Kotlin callers behind this object prevents competing diagnostic or thermal
 * monitors in the same process from exhausting the OS quota.
 */
internal object ThermalHeadroomCache {
    const val POLL_INTERVAL_MS = 10_000L

    private val lock = Any()
    private var lastPollMs: Long = Long.MIN_VALUE
    private var cachedValue: Float? = null

    fun resetForTests() {
        synchronized(lock) {
            lastPollMs = Long.MIN_VALUE
            cachedValue = null
        }
    }

    fun get(pm: PowerManager?, nowMs: Long = SystemClock.elapsedRealtime()): Float? {
        if (pm == null || Build.VERSION.SDK_INT < Build.VERSION_CODES.R) return null
        return pollRateLimited(nowMs) { pm.getThermalHeadroom(10) }
    }

    internal fun pollRateLimited(nowMs: Long, fetcher: () -> Float?): Float? =
        synchronized(lock) {
            val shouldPoll = lastPollMs == Long.MIN_VALUE ||
                nowMs < lastPollMs ||
                (nowMs - lastPollMs) >= POLL_INTERVAL_MS
            if (shouldPoll) {
                lastPollMs = nowMs
                cachedValue = runCatching { fetcher() }
                    .getOrNull()
                    ?.takeIf { it.isFinite() && it >= 0f }
            }
            cachedValue
        }
}
