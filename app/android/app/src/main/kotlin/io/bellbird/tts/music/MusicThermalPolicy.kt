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

    // Battery temperature thresholds in tenths of °C (BatteryManager.EXTRA_TEMPERATURE),
    // calibrated for ~4.5-5.5 °C skin-over-battery delta on handheld hardware.
    const val BATTERY_LIGHT_TENTHS_C = 355
    const val BATTERY_MODERATE_TENTHS_C = 380
    const val BATTERY_SEVERE_TENTHS_C = 410
    const val BATTERY_CRITICAL_TENTHS_C = 440

    /**
     * Maps Android `BatteryManager.EXTRA_TEMPERATURE` (tenths of °C) to a normalized thermal
     * level matching `PowerManager.THERMAL_STATUS_*` (`0..4`). Non-positive or unavailable
     * readings fail safe to [STATUS_NONE].
     */
    fun batteryTenthsCToThermalLevel(tenthsC: Int): Int = when {
        tenthsC < BATTERY_LIGHT_TENTHS_C -> STATUS_NONE
        tenthsC < BATTERY_MODERATE_TENTHS_C -> STATUS_LIGHT
        tenthsC < BATTERY_SEVERE_TENTHS_C -> STATUS_MODERATE
        tenthsC < BATTERY_CRITICAL_TENTHS_C -> STATUS_SEVERE
        else -> STATUS_CRITICAL
    }

    /** Computes the native NPU thermal level as `max(normalizedOsLevel, batteryLevel)`. */
    fun effectiveThermalLevel(osStatus: Int, batteryTenthsC: Int): Int {
        val osLevel = osStatus.coerceIn(STATUS_NONE, STATUS_CRITICAL)
        return maxOf(osLevel, batteryTenthsCToThermalLevel(batteryTenthsC))
    }

    /**
     * Resolves prebuffer/scheduler thermal advice directly from `max(osStatus, batteryLevel)` so
     * Dart sees real `MODERATE`/`SEVERE` levels before skin temperature exceeds 40 °C.
     * `MODERATE` keeps `prebufferCooldownMs = 0L` so playback shifts toward local tracks smoothly
     * without introducing artificial hard stalls.
     */
    fun fromPrebufferStatus(osStatus: Int, batteryTenthsC: Int): MusicThermalAdvice =
        fromStatus(effectiveThermalLevel(osStatus, batteryTenthsC))

    val NORMAL = MusicThermalAdvice(
        levelName = "normal",
        prebufferTriggerRatio = 0.30,
        prebufferCooldownMs = 0L,
        allowPrebuffer = true,
        perfDegraded = false,
    )
    val MODERATE = MusicThermalAdvice(
        levelName = "moderate",
        prebufferTriggerRatio = 0.30,
        prebufferCooldownMs = 0L,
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
 * Serializes OS thermal status and battery temperature updates together with native delivery
 * under a single lock so concurrent init workers and broadcast receivers can never deliver
 * out-of-order levels, overwrite newer live receiver samples with stale sticky readings, or
 * suppress retry after a failed native call.
 */
internal class ThermalStatusPublisher(
    private val notifyNative: (Int) -> Boolean,
) {
    private val lock = Any()
    private var nativeReady = false
    private var osLevel = MusicThermalPolicy.STATUS_NONE
    private var osFromLiveUpdate = false
    private var batteryTenthsC = -1
    private var batteryFromLiveUpdate = false
    private var lastDeliveredLevel = -1

    fun currentOsLevel(): Int = synchronized(lock) { osLevel }

    fun currentBatteryTenthsC(): Int = synchronized(lock) { batteryTenthsC }

    /**
     * Enables native delivery and publishes the initial combined level.
     * Pre-init seed values only populate state when no live callback has already been recorded.
     */
    fun initialize(initialOsLevel: Int?, initialBatteryTenthsC: Int) {
        synchronized(lock) {
            nativeReady = true
            if (initialOsLevel != null && !osFromLiveUpdate) {
                osLevel = initialOsLevel.coerceIn(
                    MusicThermalPolicy.STATUS_NONE,
                    MusicThermalPolicy.STATUS_CRITICAL,
                )
            }
            if (initialBatteryTenthsC > 0 && !batteryFromLiveUpdate) {
                batteryTenthsC = initialBatteryTenthsC
            }
            publishLocked()
        }
    }

    /** Records a live OS thermal level update and publishes if effective level changed (or prior send failed). */
    fun updateOsLevel(level: Int) {
        synchronized(lock) {
            osLevel = level.coerceIn(
                MusicThermalPolicy.STATUS_NONE,
                MusicThermalPolicy.STATUS_CRITICAL,
            )
            osFromLiveUpdate = true
            publishLocked()
        }
    }

    /** Records a live battery temperature update (tenths of °C) and publishes if needed. */
    fun updateBatteryTemperature(tenthsC: Int) {
        if (tenthsC <= 0) return
        synchronized(lock) {
            batteryTenthsC = tenthsC
            batteryFromLiveUpdate = true
            publishLocked()
        }
    }

    /** Records both OS and battery inputs atomically without clobbering live readings with pre-init seeds. */
    fun updateInputs(
        osLevel: Int,
        batteryTenthsC: Int,
        isLiveOs: Boolean = true,
        isLiveBattery: Boolean = true,
    ) {
        synchronized(lock) {
            if (isLiveOs || !osFromLiveUpdate) {
                this.osLevel = osLevel.coerceIn(
                    MusicThermalPolicy.STATUS_NONE,
                    MusicThermalPolicy.STATUS_CRITICAL,
                )
                if (isLiveOs) {
                    osFromLiveUpdate = true
                }
            }
            if (batteryTenthsC > 0 && (isLiveBattery || !batteryFromLiveUpdate)) {
                this.batteryTenthsC = batteryTenthsC
                if (isLiveBattery) {
                    batteryFromLiveUpdate = true
                }
            }
            publishLocked()
        }
    }

    private fun publishLocked() {
        if (!nativeReady) return
        val effective = MusicThermalPolicy.effectiveThermalLevel(osLevel, batteryTenthsC)
        if (effective != lastDeliveredLevel) {
            if (notifyNative(effective)) {
                lastDeliveredLevel = effective
            }
        }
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

    fun updateState(osStatus: Int, batteryTenthsC: Int): MusicThermalAdvice {
        val next = MusicThermalPolicy.fromPrebufferStatus(osStatus, batteryTenthsC)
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
