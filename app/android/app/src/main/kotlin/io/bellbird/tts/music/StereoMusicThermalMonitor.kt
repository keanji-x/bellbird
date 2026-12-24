package io.bellbird.tts.music

import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.os.BatteryManager
import android.os.Build
import android.os.PowerManager
import android.util.Log
import io.bellbird.tts.EngineBridge
import io.bellbird.tts.diagnostics.BellbirdPerfLog

internal class ThermalMonitorHandles {
    var powerManager: PowerManager? = null
    var thermalListener: Any? = null
    var batteryReceiver: BroadcastReceiver? = null
}

internal fun StereoMusicPlayer.registerThermalMonitor() {
        val initialBatteryTenths = EngineBridge.readBatteryTemperatureTenthsC(appContext)
        var initialOsStatus = MusicThermalPolicy.STATUS_NONE
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            runCatching {
                val pm = appContext.getSystemService(PowerManager::class.java)
                if (pm != null) {
                    thermalHandles.powerManager = pm
                    initialOsStatus = pm.currentThermalStatus
                    val listener = PowerManager.OnThermalStatusChangedListener { status ->
                        handleOsThermalStatusChanged(status)
                    }
                    pm.addThermalStatusListener(listener)
                    thermalHandles.thermalListener = listener
                }
            }
        }
        handleThermalInputsChanged(initialOsStatus, initialBatteryTenths, emitUpdate = false)
        runCatching {
            val receiver = object : BroadcastReceiver() {
                override fun onReceive(context: Context?, intent: Intent?) {
                    if (intent?.action != Intent.ACTION_BATTERY_CHANGED) return
                    val temp = intent.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, -1)
                    if (temp > 0) {
                        handleBatteryTemperatureChanged(temp)
                    }
                }
            }
            val filter = IntentFilter(Intent.ACTION_BATTERY_CHANGED)
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                appContext.registerReceiver(receiver, filter, Context.RECEIVER_NOT_EXPORTED)
            } else {
                appContext.registerReceiver(receiver, filter)
            }
            thermalHandles.batteryReceiver = receiver
        }
}

internal fun StereoMusicPlayer.unregisterThermalMonitor() {
        val receiver = thermalHandles.batteryReceiver
        if (receiver != null) {
            runCatching { appContext.unregisterReceiver(receiver) }
            thermalHandles.batteryReceiver = null
        }
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            val pm = thermalHandles.powerManager
            val listener = thermalHandles.thermalListener
            if (pm != null && listener is PowerManager.OnThermalStatusChangedListener) {
                runCatching { pm.removeThermalStatusListener(listener) }
            }
            thermalHandles.thermalListener = null
            thermalHandles.powerManager = null
        }
}

private enum class ThermalUpdateSource { INIT, OS, BATTERY }

// R3 P1-4: Serialize thermal status updates, active prebuffer invalidation,
// and bufferedNext commits under the SAME stateLock.
private fun StereoMusicPlayer.handleOsThermalStatusChanged(osStatus: Int) {
    val batteryTenths = synchronized(stateLock) { lastBatteryTenthsC }
    handleThermalInputsChanged(osStatus, batteryTenths, source = ThermalUpdateSource.OS)
}

private fun StereoMusicPlayer.handleBatteryTemperatureChanged(batteryTenthsC: Int) {
    val osStatus = synchronized(stateLock) { lastOsThermalStatus }
    handleThermalInputsChanged(osStatus, batteryTenthsC, source = ThermalUpdateSource.BATTERY)
}

private fun StereoMusicPlayer.handleThermalInputsChanged(
    osStatus: Int,
    batteryTenthsC: Int,
    emitUpdate: Boolean = true,
    source: ThermalUpdateSource = ThermalUpdateSource.INIT,
) {
    val effectiveNpuLevel: Int
    val resolvedBatteryTenths: Int
    val shouldLog: Boolean
    val decision = synchronized(stateLock) {
        lastOsThermalStatus = osStatus
        if (batteryTenthsC > 0) {
            lastBatteryTenthsC = batteryTenthsC
        }
        resolvedBatteryTenths = lastBatteryTenthsC
        effectiveNpuLevel = MusicThermalPolicy.effectiveThermalLevel(osStatus, resolvedBatteryTenths)
        val d = slotCoord.handleThermalStateChangedLocked(
            osStatus = osStatus,
            batteryTenthsC = resolvedBatteryTenths,
            onPerfDegraded = { warmupCoord.cancelActive() },
        )
        shouldLog = !d.ignored && (
            d.levelName != lastLoggedPrebufferLevel ||
                effectiveNpuLevel != lastLoggedNpuThermalLevel
            )
        if (shouldLog) {
            lastLoggedPrebufferLevel = d.levelName
            lastLoggedNpuThermalLevel = effectiveNpuLevel
        }
        d
    }
    if (decision.ignored) return
    when (source) {
        ThermalUpdateSource.OS -> EngineBridge.updateOsThermalStatus(osStatus)
        ThermalUpdateSource.BATTERY -> EngineBridge.updateBatteryTemperatureTenthsC(batteryTenthsC)
        ThermalUpdateSource.INIT -> EngineBridge.updateThermalInputs(
            osStatus = osStatus,
            batteryTenthsC = resolvedBatteryTenths,
            isLiveOs = false,
            isLiveBattery = false,
        )
    }
    if (shouldLog) {
        val tempLabel = if (resolvedBatteryTenths > 0) {
            "${resolvedBatteryTenths / 10}.${resolvedBatteryTenths % 10}"
        } else {
            "na"
        }
        Log.i(
            "BellbirdMusic",
            "thermal_change os_status=$osStatus batt_c=$tempLabel npu_level=$effectiveNpuLevel level=${decision.levelName} allow_prebuf=${!decision.isCritical}",
        )
        BellbirdPerfLog.emit {
            val batPart = if (resolvedBatteryTenths > 0) " bat_c=$tempLabel" else ""
            val effPart = if (effectiveNpuLevel in 0..3) " eff=$effectiveNpuLevel" else ""
            "ev=thermal t_ms=${BellbirdPerfLog.nowMs()} os=$osStatus$batPart$effPart"
        }
    }
    if (decision.isCritical) {
        backgroundCacheProducer.cancel(reason = "thermal_critical")
    }
    if (!emitUpdate) return
    val cancelledTask = decision.cancelledTask
    if (cancelledTask != null) {
        emitPrebufferCancelledOnce(cancelledTask, "thermal_critical")
    } else if (shouldLog) {
        pushState(forceServiceSync = (decision.isCritical && decision.syncIdle))
    }
}
