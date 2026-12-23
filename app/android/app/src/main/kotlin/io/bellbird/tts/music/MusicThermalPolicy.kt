package io.bellbird.tts.music


/** Pure JVM thermal backoff advice mapping Android `PowerManager.THERMAL_STATUS_*` levels. */
internal data class MusicThermalAdvice(
    val levelName: String,
    val prebufferTriggerRatio: Double,
    val prebufferCooldownMs: Long,
    val allowPrebuffer: Boolean,
    val perfDegraded: Boolean,
)

internal object MusicThermalPolicy {
    // Matches android.os.PowerManager.THERMAL_STATUS_* without coupling JVM tests to Android SDK.
    const val STATUS_NONE = 0
    const val STATUS_LIGHT = 1
    const val STATUS_MODERATE = 2
    const val STATUS_SEVERE = 3
    const val STATUS_CRITICAL = 4

    val NORMAL = MusicThermalAdvice(
        levelName = "normal",
        prebufferTriggerRatio = 0.30,
        prebufferCooldownMs = 0L,
        allowPrebuffer = true,
        perfDegraded = false,
    )
    val MODERATE = MusicThermalAdvice(
        levelName = "moderate",
        prebufferTriggerRatio = 0.50,
        prebufferCooldownMs = 3_000L,
        allowPrebuffer = true,
        perfDegraded = false,
    )
    val SEVERE = MusicThermalAdvice(
        levelName = "severe",
        prebufferTriggerRatio = 0.70,
        prebufferCooldownMs = 6_000L,
        allowPrebuffer = true,
        perfDegraded = true,
    )
    val CRITICAL = MusicThermalAdvice(
        levelName = "critical",
        prebufferTriggerRatio = 1.0,
        prebufferCooldownMs = 10_000L,
        allowPrebuffer = false,
        perfDegraded = true,
    )

    fun fromStatus(status: Int): MusicThermalAdvice = when {
        status <= STATUS_LIGHT -> NORMAL
        status == STATUS_MODERATE -> MODERATE
        status == STATUS_SEVERE -> SEVERE
        else -> CRITICAL
    }
}

/**
 * Cancellable thermal gate shared by `StereoMusicPlayer` and pure JVM unit tests.
 * Ensures `stop()` / `destroy()` / `startSegment()` wake cooldown sleeps immediately.
 */
internal class MusicPrebufferThermalGate(
    initialStatus: Int = MusicThermalPolicy.STATUS_NONE,
    private val clockMs: () -> Long = System::currentTimeMillis,
) {
    private val monitor = Object()
    @Volatile private var advice: MusicThermalAdvice = MusicThermalPolicy.fromStatus(initialStatus)

    fun updateStatus(status: Int): MusicThermalAdvice {
        val next = MusicThermalPolicy.fromStatus(status)
        synchronized(monitor) {
            advice = next
            monitor.notifyAll()
        }
        return next
    }

    fun currentAdvice(): MusicThermalAdvice = advice

    fun canStartPrebuffer(): Boolean = advice.allowPrebuffer

    fun wakeAll() = synchronized(monitor) {
        monitor.notifyAll()
    }

    /**
     * Waits for [MusicThermalAdvice.prebufferCooldownMs] if > 0 without blocking cancellation.
     * Returns `true` when prebuffering is still permitted after the cooldown completes.
     */
    fun awaitCooldown(isCancelled: () -> Boolean): Boolean =
        awaitCooldown(isCancelled = isCancelled, shouldBypass = { false })

    /**
     * Waits for [MusicThermalAdvice.prebufferCooldownMs] if > 0 without blocking cancellation.
     * Returns `true` when prebuffering is still permitted after the cooldown completes or when
     * [shouldBypass] becomes `true` (e.g. promoted to foreground) while not cancelled.
     */
    fun awaitCooldown(
        isCancelled: () -> Boolean,
        shouldBypass: () -> Boolean,
        onBeforeWaitForTest: (() -> Unit)? = null,
    ): Boolean {
        synchronized(monitor) {
            if (isCancelled()) return false
            if (shouldBypass()) return true
            val initial = advice
            if (!initial.allowPrebuffer) return false
            val waitMs = initial.prebufferCooldownMs
            if (waitMs <= 0L) return true
            val deadline = clockMs() + waitMs
            while (!isCancelled()) {
                if (shouldBypass()) return true
                val cur = advice
                if (!cur.allowPrebuffer) return false
                val remaining = deadline - clockMs()
                if (remaining <= 0L) return true
                onBeforeWaitForTest?.invoke()
                try {
                    monitor.wait(remaining.coerceAtMost(250L))
                } catch (_: InterruptedException) {
                    return false
                }
            }
            return false
        }
    }
}
