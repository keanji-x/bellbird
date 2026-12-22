package io.bellbird.tts.diagnostics

import android.app.ActivityManager
import android.app.ApplicationExitInfo
import android.content.Context
import android.os.Build
import android.os.Process
import android.system.Os
import android.system.OsConstants
import io.bellbird.tts.BuildConfig
import io.bellbird.tts.EngineBridge
import io.bellbird.tts.packaging.DeviceModelGuide
import io.bellbird.tts.roles.hasPersistedVoiceAnchor
import java.io.File

private fun previousExit(context: Context): Exit {
    if (Build.VERSION.SDK_INT < 30) return Exit.UNKNOWN
    val manager = context.getSystemService(ActivityManager::class.java) ?: return Exit.UNKNOWN
    val last = manager.getHistoricalProcessExitReasons(context.packageName, 0, 1).firstOrNull()
    return when (last?.reason) {
        null, ApplicationExitInfo.REASON_UNKNOWN -> Exit.UNKNOWN
        ApplicationExitInfo.REASON_LOW_MEMORY -> Exit.LOW_MEMORY
        ApplicationExitInfo.REASON_CRASH -> Exit.CRASH
        ApplicationExitInfo.REASON_CRASH_NATIVE -> Exit.CRASH_NATIVE
        ApplicationExitInfo.REASON_ANR -> Exit.ANR
        ApplicationExitInfo.REASON_USER_REQUESTED, ApplicationExitInfo.REASON_USER_STOPPED -> Exit.USER
        else -> Exit.OTHER
    }
}

// No model initialization, package discovery, log reading or DSP activation on export.
internal fun buildDiagnosticSnapshot(context: Context): DiagnosticSnapshot {
    runCatching { EngineBridge.installBreadcrumb(context) }
    val engine = Diagnostics.engine
    val streams = Diagnostics.streams.snapshot()
    val ready = engine.init == InitState.READY
    val env = EnvironmentFacts(
        coreCode = BuildConfig.VERSION_CODE,
        sdk = Build.VERSION.SDK_INT,
        processBits = if (Process.is64Bit()) 64 else 32,
        pageBytes = runCatching { Os.sysconf(OsConstants._SC_PAGESIZE) }.getOrNull()?.takeIf { it > 0 },
        target = runCatching { Target.fromTag(DeviceModelGuide.hardware().targetTag) }.getOrDefault(Target.UNKNOWN),
        cdspVisible = runCatching {
            File("/dev/fastrpc-cdsp").exists() || File("/dev/fastrpc-cdsp-secure").exists()
        }.getOrNull(),
        previousExit = runCatching { previousExit(context) }.getOrDefault(Exit.UNKNOWN),
        htpActive = if (ready) runCatching { EngineBridge.nativeIsHtpActive() }.getOrNull() else null,
        batch4 = if (ready) runCatching { EngineBridge.nativeSupportsBatch4() }.getOrNull() else null,
        defaultAnchor = runCatching {
            hasPersistedVoiceAnchor(EngineBridge.voicesDirectory(context), "voxcpm_default")
        }.getOrNull(),
    )
    val inventory = runCatching { decodeObservation(EngineBridge.nativeObservation(0)) }.getOrNull()
    return diagnosticSnapshot(env, engine, streams, Diagnostics.previous, inventory, Diagnostics.selfCheck)
}
