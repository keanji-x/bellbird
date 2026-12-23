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

private data class ExitInfoFacts(
    val exit: Exit = Exit.UNKNOWN,
    val code: Int? = null,
    val subreason: Int? = null,
    val pssMb: Long? = null,
    val rssMb: Long? = null,
    val hint: ExitHint = ExitHint.NONE,
)

private fun previousExitInfo(context: Context): ExitInfoFacts {
    if (Build.VERSION.SDK_INT < 30) return ExitInfoFacts()
    val manager = context.getSystemService(ActivityManager::class.java) ?: return ExitInfoFacts()
    val last = manager.getHistoricalProcessExitReasons(context.packageName, 0, 1).firstOrNull()
        ?: return ExitInfoFacts()
    val exit = when (last.reason) {
        ApplicationExitInfo.REASON_UNKNOWN -> Exit.UNKNOWN
        ApplicationExitInfo.REASON_LOW_MEMORY -> Exit.LOW_MEMORY
        ApplicationExitInfo.REASON_CRASH -> Exit.CRASH
        ApplicationExitInfo.REASON_CRASH_NATIVE -> Exit.CRASH_NATIVE
        ApplicationExitInfo.REASON_ANR -> Exit.ANR
        ApplicationExitInfo.REASON_USER_REQUESTED, ApplicationExitInfo.REASON_USER_STOPPED -> Exit.USER
        else -> Exit.OTHER
    }
    // getSubreason() is not in the public android-35 SDK stub; read safely via reflection.
    val subreason = runCatching {
        last.javaClass.getMethod("getSubreason").invoke(last) as? Int
    }.getOrNull()
    val pssMb = runCatching { last.pss.takeIf { it >= 0L }?.div(1024L) }.getOrNull()
    val rssMb = runCatching { last.rss.takeIf { it >= 0L }?.div(1024L) }.getOrNull()
    val hint = runCatching { classifyExitHint(last.description) }.getOrDefault(ExitHint.NONE)
    return ExitInfoFacts(
        exit = exit,
        code = last.reason,
        subreason = subreason,
        pssMb = pssMb,
        rssMb = rssMb,
        hint = hint,
    )
}

// No model initialization, package discovery, log reading or DSP activation on export.
internal fun buildDiagnosticSnapshot(context: Context): DiagnosticSnapshot {
    runCatching { JvmCrashBreadcrumb.installHandler(context) }
    runCatching { EngineBridge.installBreadcrumb(context) }
    val engine = Diagnostics.engine
    val streams = Diagnostics.streams.snapshot()
    val ready = engine.init == InitState.READY
    val exitInfo = runCatching { previousExitInfo(context) }.getOrDefault(ExitInfoFacts())
    val jvmCrash = Diagnostics.previousJvmCrash
    val env = EnvironmentFacts(
        coreCode = BuildConfig.VERSION_CODE,
        sdk = Build.VERSION.SDK_INT,
        processBits = if (Process.is64Bit()) 64 else 32,
        pageBytes = runCatching { Os.sysconf(OsConstants._SC_PAGESIZE) }.getOrNull()?.takeIf { it > 0 },
        target = runCatching { Target.fromTag(DeviceModelGuide.hardware().targetTag) }.getOrDefault(Target.UNKNOWN),
        cdspVisible = runCatching {
            File("/dev/fastrpc-cdsp").exists() || File("/dev/fastrpc-cdsp-secure").exists()
        }.getOrNull(),
        previousExit = exitInfo.exit,
        htpActive = if (ready && EngineBridge.nativeLoaded) runCatching { EngineBridge.isHtpActiveSafe() }.getOrNull() else null,
        batch4 = if (ready && EngineBridge.nativeLoaded) runCatching { EngineBridge.supportsBatch4Safe() }.getOrNull() else null,
        defaultAnchor = runCatching {
            hasPersistedVoiceAnchor(EngineBridge.voicesDirectory(context), "voxcpm_default")
        }.getOrNull(),
        previousExitCode = exitInfo.code,
        previousSubreason = exitInfo.subreason,
        previousPssMb = exitInfo.pssMb,
        previousRssMb = exitInfo.rssMb,
        previousExitHint = exitInfo.hint,
        previousJvmCrash = jvmCrash?.kind ?: CrashKind.NONE,
        previousJvmThread = jvmCrash?.thread ?: CrashThread.UNKNOWN,
        previousJvmSite = jvmCrash?.site ?: CrashSite.UNKNOWN,
    )
    val inventory = runCatching { decodeObservation(EngineBridge.observationSafe(0)) }.getOrNull()
    return diagnosticSnapshot(env, engine, streams, Diagnostics.previous, inventory, Diagnostics.selfCheck)
}
