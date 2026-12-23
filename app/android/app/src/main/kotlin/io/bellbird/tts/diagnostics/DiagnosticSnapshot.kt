package io.bellbird.tts.diagnostics

import android.app.ActivityManager
import android.content.Context
import android.os.Build
import android.os.PowerManager
import android.os.Process
import android.os.StatFs
import android.system.Os
import android.system.OsConstants
import io.bellbird.tts.BuildConfig
import io.bellbird.tts.EngineBridge
import io.bellbird.tts.packaging.DeviceModelGuide
import io.bellbird.tts.packaging.SOC_REGISTRY_SEEDS
import io.bellbird.tts.roles.hasPersistedVoiceAnchor
import java.io.File
import java.util.Locale

private fun mapVendor(raw: String): SocVendor = when (raw.trim().lowercase(Locale.ROOT)) {
    "qualcomm" -> SocVendor.QUALCOMM
    "mediatek" -> SocVendor.MEDIATEK
    "google" -> SocVendor.GOOGLE
    "samsung" -> SocVendor.SAMSUNG
    "hisilicon" -> SocVendor.HISILICON
    "unisoc" -> SocVendor.UNISOC
    "xiaomi" -> SocVendor.XIAOMI
    else -> SocVendor.UNKNOWN
}

private fun bucketCacheBytes(freeBytes: Long?): MemBucket {
    if (freeBytes == null || freeBytes < 0L) return MemBucket.UNKNOWN
    val mb = freeBytes / (1024L * 1024L)
    return when {
        mb < 128L -> MemBucket.LT_128M
        mb < 512L -> MemBucket.B_128_512M
        mb < 2048L -> MemBucket.B_512M_2G
        mb < 8192L -> MemBucket.B_2_8G
        else -> MemBucket.GT_8G
    }
}

private fun readThermalState(context: Context): ThermalState {
    if (Build.VERSION.SDK_INT < Build.VERSION_CODES.Q) return ThermalState.UNKNOWN
    return runCatching {
        val pm = context.getSystemService(PowerManager::class.java) ?: return@runCatching ThermalState.UNKNOWN
        when (pm.currentThermalStatus) {
            PowerManager.THERMAL_STATUS_NONE -> ThermalState.NONE
            PowerManager.THERMAL_STATUS_LIGHT -> ThermalState.LIGHT
            PowerManager.THERMAL_STATUS_MODERATE -> ThermalState.MODERATE
            PowerManager.THERMAL_STATUS_SEVERE -> ThermalState.SEVERE
            PowerManager.THERMAL_STATUS_CRITICAL -> ThermalState.CRITICAL
            PowerManager.THERMAL_STATUS_EMERGENCY -> ThermalState.EMERGENCY
            PowerManager.THERMAL_STATUS_SHUTDOWN -> ThermalState.SHUTDOWN
            else -> ThermalState.UNKNOWN
        }
    }.getOrDefault(ThermalState.UNKNOWN)
}

internal fun readModelFamily(): ModelFamily = when (EngineBridge.modelFamilySafe()) {
    1 -> ModelFamily.VOXCPM2
    2 -> ModelFamily.MING
    3 -> ModelFamily.MUSIC
    else -> ModelFamily.UNKNOWN
}

private fun vendorFromAdapter(adapter: Int): SocVendor? = when (adapter) {
    in 1..6 -> SocVendor.MEDIATEK
    in 10..13 -> SocVendor.GOOGLE
    21 -> SocVendor.CPU
    else -> null
}

// No model initialization, package discovery, log reading, /vendor/lib64 scanning, or DSP activation on export.
internal fun buildDiagnosticSnapshot(context: Context): DiagnosticSnapshot {
    runCatching { JvmCrashBreadcrumb.installHandler(context) }
    runCatching { EngineBridge.installBreadcrumb(context) }
    val engine = Diagnostics.engine
    val streams = Diagnostics.streams.snapshot()
    val ready = engine.init == InitState.READY

    val flightPrev = if (EngineBridge.nativeLoaded) {
        runCatching { decodeFlightRecorder(EngineBridge.flightRecorderSafe(previous = true)) }.getOrNull()
    } else {
        null
    }
    val flightCurr = if (EngineBridge.nativeLoaded) {
        runCatching { decodeFlightRecorder(EngineBridge.flightRecorderSafe(previous = false)) }.getOrNull()
    } else {
        null
    }
    val prevBootId = flightPrev?.bootId?.takeIf { it != 0L } ?: Diagnostics.previousBootId

    val (candidates, lmkSupported) = runCatching {
        queryHistoricalExitCandidates(context, BuildConfig.VERSION_CODE, expectedBootId = prevBootId)
    }.getOrDefault(emptyList<RawExitCandidate>() to null)
    val historyEntries = candidates.take(8).map { it.entry }
    val lastEntry = historyEntries.firstOrNull()

    NativeCrashTraceCache.scheduleParseIfNeeded(candidates, expectedBootId = prevBootId)
    val expectedTraceKey = NativeCrashTraceCache.computeCacheKey(candidates, expectedBootId = prevBootId)
    val nativeCrash = NativeCrashTraceCache.current(expectedTraceKey)
    val traceState = nativeCrash?.state ?: if (Build.VERSION.SDK_INT < Build.VERSION_CODES.S) {
        NativeTraceState.UNSUPPORTED
    } else {
        NativeTraceState.NO_TRACE
    }

    val hw = runCatching { DeviceModelGuide.hardware() }.getOrNull()
    val socIndex = if (hw != null && hw.displaySocCode.isNotBlank()) {
        SOC_REGISTRY_SEEDS.indexOfFirst { seed ->
            seed.canonicalCode.equals(hw.displaySocCode, ignoreCase = true) ||
                (seed.socIds.isNotEmpty() && hw.displaySocCode.startsWith(seed.canonicalCode, ignoreCase = true))
        }
    } else {
        -1
    }
    val socVendor = hw?.vendor?.let(::mapVendor) ?: SocVendor.UNKNOWN
    val socMatch = when {
        socIndex >= 0 -> SocMatch.EXACT
        socVendor != SocVendor.UNKNOWN -> SocMatch.VENDOR_ONLY
        else -> SocMatch.NONE
    }

    val memInfo = runCatching {
        val am = context.getSystemService(ActivityManager::class.java) ?: return@runCatching null
        ActivityManager.MemoryInfo().also { am.getMemoryInfo(it) }
    }.getOrNull()
    val cacheFreeBytes = runCatching { StatFs(context.cacheDir.absolutePath).availableBytes }.getOrNull()

    val accelRaw = if (ready && EngineBridge.nativeLoaded) {
        runCatching { EngineBridge.activeAccelInfoSafe() }.getOrNull()
    } else {
        null
    }
    val activeBackend = accelRaw?.getOrNull(0)?.let { code ->
        ActiveBackend.entries.getOrNull(code) ?: ActiveBackend.UNKNOWN
    } ?: ActiveBackend.UNKNOWN
    val activeAccel = accelRaw?.getOrNull(1)?.let { code ->
        ActiveAccel.entries.getOrNull(code) ?: ActiveAccel.UNKNOWN
    } ?: ActiveAccel.UNKNOWN
    val rawVendor = when (accelRaw?.getOrNull(2)) {
        1 -> SocVendor.QUALCOMM
        2 -> SocVendor.MEDIATEK
        3 -> SocVendor.GOOGLE
        4 -> SocVendor.CPU
        else -> SocVendor.UNKNOWN
    }
    val activeVendor = if (rawVendor != SocVendor.UNKNOWN) {
        rawVendor
    } else if (activeBackend == ActiveBackend.LITERT) {
        // Derive strictly from the plugin's actual selected adapter; never guess from SoC alone.
        vendorFromAdapter(flightCurr?.probeSelectedAdapter ?: 0) ?: SocVendor.UNKNOWN
    } else {
        SocVendor.UNKNOWN
    }
    val rawFully = when (accelRaw?.getOrNull(3)) {
        0 -> false
        1 -> true
        else -> null
    }
    val fullyDelegated = rawFully ?: if (
        flightCurr?.delegatedNodes != null &&
        flightCurr.totalNodes != null &&
        flightCurr.totalNodes > 0
    ) {
        flightCurr.delegatedNodes >= flightCurr.totalNodes
    } else {
        null
    }

    val jvmCrash = Diagnostics.previousJvmCrash
    val env = EnvironmentFacts(
        coreCode = BuildConfig.VERSION_CODE,
        sdk = Build.VERSION.SDK_INT,
        processBits = if (Process.is64Bit()) 64 else 32,
        pageBytes = runCatching { Os.sysconf(OsConstants._SC_PAGESIZE) }.getOrNull()?.takeIf { it > 0 },
        target = runCatching { Target.fromTag(hw?.targetTag.orEmpty()) }.getOrDefault(Target.UNKNOWN),
        cdspVisible = runCatching {
            File("/dev/fastrpc-cdsp").exists() || File("/dev/fastrpc-cdsp-secure").exists()
        }.getOrNull(),
        previousExit = lastEntry?.exit ?: Exit.UNKNOWN,
        htpActive = if (ready && EngineBridge.nativeLoaded) runCatching { EngineBridge.isHtpActiveSafe() }.getOrNull() else null,
        batch4 = if (ready && EngineBridge.nativeLoaded) runCatching { EngineBridge.supportsBatch4Safe() }.getOrNull() else null,
        defaultAnchor = runCatching {
            hasPersistedVoiceAnchor(EngineBridge.voicesDirectory(context), "voxcpm_default")
        }.getOrNull(),
        previousExitCode = lastEntry?.code,
        previousSubreason = lastEntry?.subreason,
        previousPssMb = lastEntry?.pssMb,
        previousRssMb = lastEntry?.rssMb,
        previousExitHint = lastEntry?.hint ?: ExitHint.NONE,
        previousJvmCrash = jvmCrash?.kind ?: CrashKind.NONE,
        previousJvmThread = jvmCrash?.thread ?: CrashThread.UNKNOWN,
        previousJvmSite = jvmCrash?.site ?: CrashSite.UNKNOWN,
        socIndex = socIndex,
        socVendor = socVendor,
        socMatch = socMatch,
        memTotalMb = memInfo?.totalMem?.takeIf { it > 0L }?.div(1024L * 1024L),
        memAvailMb = memInfo?.availMem?.takeIf { it >= 0L }?.div(1024L * 1024L),
        memLow = memInfo?.lowMemory,
        cacheFreeBucket = bucketCacheBytes(cacheFreeBytes),
        apusysVisible = runCatching { File("/dev/apusys").exists() }.getOrNull(),
        thermal = readThermalState(context),
        lowMemKillSupported = lmkSupported,
        modelFamily = if (ready) readModelFamily() else ModelFamily.UNKNOWN,
        activeBackend = activeBackend,
        activeAccelerator = activeAccel,
        activeVendor = activeVendor,
        fullyDelegated = fullyDelegated,
        recovery = CrashLoopGuard.state,
        nativeTraceState = traceState,
        exitHistory = historyEntries,
        nativeCrash = nativeCrash,
        flightPrev = flightPrev,
        flightCurr = flightCurr,
    )
    val inventory = runCatching { decodeObservation(EngineBridge.observationSafe(0)) }.getOrNull()
    return diagnosticSnapshot(env, engine, streams, Diagnostics.previous, inventory, Diagnostics.selfCheck)
}
