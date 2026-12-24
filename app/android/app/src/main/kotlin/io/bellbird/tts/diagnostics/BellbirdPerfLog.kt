package io.bellbird.tts.diagnostics

import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.os.BatteryManager
import android.os.Build
import android.os.PowerManager
import android.os.SystemClock
import android.util.Log
import io.bellbird.tts.EngineBridge
import java.util.Locale

internal data class HardwareTelemetry(
    val currentUa: Int? = null,
    val voltageMv: Int? = null,
    val batteryTempC: Double? = null,
    val charging: Boolean? = null,
    val thermalStatus: Int? = null,
    val thermalHeadroom: Float? = null,
)

/**
 * Unified L3 `BellbirdPerf v2` logger & zero-permission hardware telemetry sampler.
 *
 * All timestamps use `SystemClock.elapsedRealtime()` (`CLOCK_BOOTTIME`), matching L0 `/proc/uptime`,
 * L1 C++ `perf_boot_ms()`, and L2 Rust `mono_ms()` with zero sleep-induced offset.
 */
internal object BellbirdPerfLog {
    const val TAG = "BellbirdPerf"
    internal const val HEADROOM_POLL_INTERVAL_MS = ThermalHeadroomCache.POLL_INTERVAL_MS

    @Volatile internal var clockMs: () -> Long = { SystemClock.elapsedRealtime() }
    @Volatile internal var nativeLoadedProvider: () -> Boolean = { EngineBridge.nativeLoaded }
    @Volatile internal var nativeEnabledProvider: () -> Boolean = { EngineBridge.perfEnabledSafe() }
    @Volatile internal var nativeEmitter: (String) -> Boolean = { EngineBridge.perfEmitSafe(it) }
    @Volatile internal var captureSetter: (Boolean) -> Unit = { EngineBridge.perfCaptureSetSafe(it) }
    @Volatile internal var traceDrainer: () -> String? = { EngineBridge.perfDrainSafe() }
    @Volatile internal var loggableDebugProvider: () -> Boolean = {
        runCatching { Log.isLoggable(TAG, Log.DEBUG) }.getOrDefault(false)
    }
    @Volatile internal var fallbackLogger: (String) -> Unit = { line ->
        runCatching { Log.d(TAG, line) }
    }

    internal fun resetForTests() {
        ThermalHeadroomCache.resetForTests()
        clockMs = { SystemClock.elapsedRealtime() }
        nativeLoadedProvider = { EngineBridge.nativeLoaded }
        nativeEnabledProvider = { EngineBridge.perfEnabledSafe() }
        nativeEmitter = { EngineBridge.perfEmitSafe(it) }
        captureSetter = { EngineBridge.perfCaptureSetSafe(it) }
        traceDrainer = { EngineBridge.perfDrainSafe() }
        loggableDebugProvider = { runCatching { Log.isLoggable(TAG, Log.DEBUG) }.getOrDefault(false) }
        fallbackLogger = { line -> runCatching { Log.d(TAG, line) } }
    }

    internal fun pollThermalHeadroomRateLimited(nowMs: Long, fetcher: () -> Float?): Float? =
        ThermalHeadroomCache.pollRateLimited(nowMs, fetcher)

    fun nowMs(): Long = clockMs()

    fun isEnabled(): Boolean = nativeEnabledProvider() || loggableDebugProvider()

    inline fun emit(make: () -> String) {
        if (!isEnabled()) return
        val line = make()
        if (line.isBlank()) return
        // When native is loaded, bellbird_perf_emit_v1 validates zero-PII and writes to BOTH
        // the capture ring buffer and logcat/stderr; never duplicate or bypass PII rejection.
        if (nativeLoadedProvider()) {
            nativeEmitter(line)
        } else if (loggableDebugProvider()) {
            fallbackLogger(line)
        }
    }

    fun sampleHardwareTelemetry(context: Context): HardwareTelemetry {
        val pm = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            runCatching { context.getSystemService(PowerManager::class.java) }.getOrNull()
        } else {
            null
        }
        val thermalStatus = if (pm != null && Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            runCatching { pm.currentThermalStatus }.getOrNull()
        } else {
            null
        }
        val thermalHeadroom = ThermalHeadroomCache.get(pm, nowMs())
        val currentUa = runCatching {
            val bm = context.getSystemService(BatteryManager::class.java) ?: return@runCatching null
            bm.getIntProperty(BatteryManager.BATTERY_PROPERTY_CURRENT_NOW)
                .takeIf { it != Int.MIN_VALUE }
        }.getOrNull()
        val intent = runCatching {
            context.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
        }.getOrNull()
        val batteryTempC = intent?.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, Int.MIN_VALUE)
            ?.takeIf { it != Int.MIN_VALUE }
            ?.let { it / 10.0 }
        val voltageMv = intent?.getIntExtra(BatteryManager.EXTRA_VOLTAGE, -1)
            ?.takeIf { it > 0 }
        val charging = intent?.getIntExtra(BatteryManager.EXTRA_STATUS, -1)?.let { status ->
            when (status) {
                BatteryManager.BATTERY_STATUS_CHARGING,
                BatteryManager.BATTERY_STATUS_FULL -> true
                BatteryManager.BATTERY_STATUS_DISCHARGING,
                BatteryManager.BATTERY_STATUS_NOT_CHARGING -> false
                else -> null
            }
        }
        return HardwareTelemetry(
            currentUa = currentUa,
            voltageMv = voltageMv,
            batteryTempC = batteryTempC,
            charging = charging,
            thermalStatus = thermalStatus,
            thermalHeadroom = thermalHeadroom,
        )
    }

    fun formatHwSampleLine(tMs: Long, hw: HardwareTelemetry): String = buildString {
        append("ev=hw_sample t_ms=").append(tMs)
        hw.currentUa?.let { append(" i_ua=").append(it) }
        hw.voltageMv?.let { append(" v_mv=").append(it) }
        hw.batteryTempC?.takeIf { it.isFinite() }?.let {
            append(" bat_c=").append(String.format(Locale.ROOT, "%.1f", it))
        }
        hw.charging?.let { append(" chg=").append(if (it) 1 else 0) }
        hw.thermalStatus?.let { append(" therm_os=").append(it) }
        hw.thermalHeadroom?.takeIf { it.isFinite() && it >= 0f }?.let {
            append(" therm_hr=").append(String.format(Locale.ROOT, "%.2f", it))
        }
    }
}
