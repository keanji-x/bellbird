package io.bellbird.tts

import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.content.res.AssetManager
import android.net.Uri
import android.os.BatteryManager
import android.os.Build
import android.os.PowerManager
import android.util.Log
import io.bellbird.tts.music.MusicCapabilities
import io.bellbird.tts.music.MusicThermalPolicy
import io.bellbird.tts.music.parseMusicCapabilitiesJson
import io.bellbird.tts.diagnostics.CrashKind
import io.bellbird.tts.diagnostics.CrashLoopGuard
import io.bellbird.tts.diagnostics.Diagnostics
import io.bellbird.tts.diagnostics.EngineFacts
import io.bellbird.tts.diagnostics.Exit
import io.bellbird.tts.diagnostics.InitState
import io.bellbird.tts.diagnostics.InitStep
import io.bellbird.tts.diagnostics.JvmCrashBreadcrumb
import io.bellbird.tts.diagnostics.NativeCrashTraceCache
import io.bellbird.tts.diagnostics.PackState
import io.bellbird.tts.diagnostics.RecoveryState
import io.bellbird.tts.diagnostics.classifyCrashKind
import io.bellbird.tts.diagnostics.previousBreadcrumb
import io.bellbird.tts.diagnostics.queryHistoricalExitCandidates
import io.bellbird.tts.engine.BellbirdApplication
import io.bellbird.tts.engine.EngineAccelCoordinator
import io.bellbird.tts.engine.EngineInitProgress
import io.bellbird.tts.engine.EngineInitProgressBus
import io.bellbird.tts.engine.ModelSourceBundle
import io.bellbird.tts.engine.ModelSourcePayload
import io.bellbird.tts.engine.ModelSourceTier
import io.bellbird.tts.engine.buildOrderedModelSources
import io.bellbird.tts.engine.cleanModelDisplayLabel
import io.bellbird.tts.engine.isFirstRunLiteRtCompile
import io.bellbird.tts.engine.markLiteRtCompileComplete
import io.bellbird.tts.engine.prioritizeExplicitLocalModel
import io.bellbird.tts.engine.prioritizeLastWinner
import io.bellbird.tts.engine.resolveCandidateModality
import io.bellbird.tts.engine.tryInitializeOrderedModelSources
import io.bellbird.tts.packaging.BbpackInstaller
import io.bellbird.tts.packaging.DeviceModelGuide
import io.bellbird.tts.roles.CustomVoiceBridge
import io.bellbird.tts.roles.CustomVoiceEntry
import io.bellbird.tts.roles.StylePresetEntry
import io.bellbird.tts.roles.VoiceEntry
import io.bellbird.tts.roles.VoiceOperationResult
import io.bellbird.tts.roles.hasPersistedVoiceAnchor
import io.bellbird.tts.roles.isSafeCustomVoiceId
import io.bellbird.tts.roles.seedBundledBuiltinAnchors
import io.bellbird.tts.speech.EngineInitGate
import io.bellbird.tts.speech.LanguageRegistryGen
import io.bellbird.tts.speech.SupportedLanguagesCache
import io.bellbird.tts.speech.VoiceCatalog
import io.bellbird.tts.speech.VoicePreferences
import java.io.File
import java.io.IOException
import java.nio.ByteBuffer
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.locks.ReentrantReadWriteLock
import kotlin.concurrent.read
import kotlin.concurrent.withLock
import kotlin.concurrent.write
import org.json.JSONArray

/**
 * Immutable metadata snapshot for the currently loaded native engine instance.
 * [generation] increments monotonically on every successful load/reload so concurrent
 * stream callers and Flutter UI can detect even same-name/in-place replacements reliably.
 */
internal data class EngineSnapshot(
    val generation: Long,
    val outputHz: Int,
    val modelName: String,
    val modelSourceKey: String,
    val localFileStamp: String,
    val htpActive: Boolean = false,
    val supportsBatch4: Boolean = false,
    val supportsStyleControl: Boolean = false,
    val supportsVoiceCloning: Boolean = false,
    val voices: List<VoiceEntry> = emptyList(),
    val voiceRevision: Long = 0L,
    val modality: Int = EngineBridge.MODALITY_UNKNOWN,
    val supportedLanguages: List<String> = LanguageRegistryGen.DEFAULT_SUPPORTED_LANGUAGES,
) {
    val chunkBytes: Int get() = outputHz / 5 * 2 // 200 ms mono PCM16
    val isMusic: Boolean get() = modality == EngineBridge.MODALITY_MUSIC
    val modalityString: String
        get() = when (modality) {
            EngineBridge.MODALITY_MUSIC -> "music"
            EngineBridge.MODALITY_TTS -> "tts"
            else -> "unknown"
        }
}

internal fun buildEngineStatusMap(
    ready: Boolean,
    snap: EngineSnapshot?,
    error: String?,
): Map<String, Any?> {
    val effectiveReady = ready && snap != null
    val isMusic = effectiveReady && snap.isMusic
    return hashMapOf(
        "ready" to effectiveReady,
        "modality" to if (effectiveReady) snap.modalityString else "unknown",
        "engineGeneration" to (snap?.generation ?: 0L),
        "modelName" to snap?.modelName.orEmpty(),
        "modelSourceKey" to snap?.modelSourceKey.orEmpty(),
        "localFileStamp" to snap?.localFileStamp.orEmpty(),
        "error" to if (effectiveReady) null else error,
        "htpActive" to (effectiveReady && snap.htpActive),
        "supportsBatch4" to (effectiveReady && !isMusic && snap.supportsBatch4),
        "supportsStyleControl" to (effectiveReady && !isMusic && snap.supportsStyleControl),
        "supportsVoiceCloning" to (effectiveReady && !isMusic && snap.supportsVoiceCloning),
        "supportedLanguages" to if (effectiveReady && !isMusic) snap.supportedLanguages else emptyList<String>(),
        "initState" to Diagnostics.engine.init.name,
        "recovery" to CrashLoopGuard.state.name,
    )
}

internal fun readStatusSnapshot(
    lock: Any,
    readInitialized: () -> Boolean,
    readSnapshot: () -> EngineSnapshot?,
    readError: () -> String?,
): Map<String, Any?> = synchronized(lock) {
    val snap = readSnapshot()
    val ready = readInitialized() && snap != null
    buildEngineStatusMap(
        ready = ready,
        snap = snap,
        error = if (ready) null else readError(),
    )
}

/**
 * Singleton JNI bridge to the frozen 6-API Rust C-ABI (`libvoice_engine.so` via `libvoice_jni.so`).
 * Shared by both pure-native `BellbirdTtsService` (background, zero Flutter Engine) and foreground UI preview.
 */
object EngineBridge {
    private const val TAG = "BellbirdEngineBridge"

    private val generationSeq = AtomicLong(0L)
    private val voiceRevisionSeq = AtomicLong(0L)
    private val streamResetLock = ReentrantReadWriteLock()
    private val snapshotLock = Any()

    // Atomic immutable snapshot of the currently loaded engine instance.
    @Volatile
    private var activeSnapshot: EngineSnapshot? = null

    internal fun currentSnapshot(): EngineSnapshot? = activeSnapshot

    internal inline fun <T> withStreamReadLock(block: () -> T): T = streamResetLock.read(block)

    val outputHz: Int
        get() {
            val cached = activeSnapshot?.outputHz ?: 0
            if (cached > 0) return cached
            val rate = nativeOutputSampleRate()
            check(rate > 0) { "PCM format unavailable" }
            return rate
        }
    const val CHANNELS = 1
    val chunkBytes: Int get() = outputHz / 5 * 2 // 200 ms mono PCM16

    @JvmStatic private external fun nativeOutputSampleRate(): Int
    @JvmStatic external fun nativeResetEngine(): Int

    /**
     * Opens a synthesis stream while holding [streamResetLock]'s read lock so hot-reload reset
     * cannot interleave with stream creation. Returns `0L` with [STATUS_ERR_NOT_INIT] if
     * [expectedGeneration] no longer matches the active engine snapshot.
     */
    fun openSynthesizeStream(
        text: String,
        voiceId: String,
        speechRate: Float,
        cancelTokenPtr: Long,
        outStatus: IntArray,
        expectedGeneration: Long = 0L,
    ): Long = streamResetLock.read {
        if (expectedGeneration > 0L && activeSnapshot?.generation != expectedGeneration) {
            if (outStatus.isNotEmpty()) outStatus[0] = STATUS_ERR_NOT_INIT
            return@read 0L
        }
        nativeSynthesizeStream(text, voiceId, speechRate, cancelTokenPtr, outStatus)
    }

    fun openSynthesizeStreamWithControl(
        text: String,
        voiceId: String,
        speechRate: Float,
        controlPrompt: String?,
        cancelTokenPtr: Long,
        outStatus: IntArray,
        expectedGeneration: Long = 0L,
    ): Long = streamResetLock.read {
        if (expectedGeneration > 0L && activeSnapshot?.generation != expectedGeneration) {
            if (outStatus.isNotEmpty()) outStatus[0] = STATUS_ERR_NOT_INIT
            return@read 0L
        }
        nativeSynthesizeStreamWithControl(
            text, voiceId, speechRate, controlPrompt, cancelTokenPtr, outStatus,
        )
    }

    fun openSynthesizeStreamWithIntent(
        text: String,
        voiceId: String,
        speechRate: Float,
        intentMode: Int,
        controlPrompt: String?,
        cancelTokenPtr: Long,
        outStatus: IntArray,
        expectedGeneration: Long = 0L,
    ): Long = streamResetLock.read {
        if (expectedGeneration > 0L && activeSnapshot?.generation != expectedGeneration) {
            if (outStatus.isNotEmpty()) outStatus[0] = STATUS_ERR_NOT_INIT
            return@read 0L
        }
        nativeSynthesizeStreamWithIntent(
            text, voiceId, speechRate, intentMode, controlPrompt, cancelTokenPtr, outStatus,
        )
    }

    fun openSynthesizeBatchStream(
        sentences: Array<String>,
        voiceId: String,
        speechRate: Float,
        controlPrompt: String?,
        cancelTokenPtr: Long,
        outStatus: IntArray,
        expectedGeneration: Long = 0L,
    ): Long = streamResetLock.read {
        if (expectedGeneration > 0L && activeSnapshot?.generation != expectedGeneration) {
            if (outStatus.isNotEmpty()) outStatus[0] = STATUS_ERR_NOT_INIT
            return@read 0L
        }
        nativeSynthesizeBatchStream(
            sentences, voiceId, speechRate, controlPrompt, cancelTokenPtr, outStatus,
        )
    }

    fun openSelfCheckStream(expectedGeneration: Long = 0L): Long = streamResetLock.read {
        if (expectedGeneration > 0L && activeSnapshot?.generation != expectedGeneration) {
            return@read 0L
        }
        nativeOpenSelfCheck()
    }

    /**
     * Opens a music generation stream while holding [streamResetLock]'s read lock so hot-reload
     * reset cannot interleave with stream creation. Returns `0L` with [STATUS_ERR_NOT_INIT] if
     * [expectedGeneration] no longer matches the active engine snapshot.
     */
    fun openMusicStream(
        requestJson: String,
        cancelTokenPtr: Long,
        outStatus: IntArray,
        expectedGeneration: Long = 0L,
    ): Long = streamResetLock.read {
        if (expectedGeneration > 0L && activeSnapshot?.generation != expectedGeneration) {
            if (outStatus.isNotEmpty()) outStatus[0] = STATUS_ERR_NOT_INIT
            return@read 0L
        }
        nativeMusicOpenStream(requestJson, cancelTokenPtr, outStatus)
    }

    /**
     * Opens the fixed public 10 s instrumental self-check stream while holding [streamResetLock]'s
     * read lock so hot-reload reset cannot interleave with stream creation.
     */
    fun openMusicSelfCheckStream(
        cancelTokenPtr: Long,
        outStatus: IntArray,
        expectedGeneration: Long = 0L,
    ): Long = streamResetLock.read {
        if (expectedGeneration > 0L && activeSnapshot?.generation != expectedGeneration) {
            if (outStatus.isNotEmpty()) outStatus[0] = STATUS_ERR_NOT_INIT
            return@read 0L
        }
        nativeMusicOpenSelfCheck(cancelTokenPtr, outStatus)
    }

    const val STATUS_OK = 0
    const val STATUS_ERR_NOT_INIT = 1
    const val STATUS_ERR_INVALID_ARG = 2
    const val STATUS_ERR_INVALID_MODEL = 3
    const val STATUS_ERR_UNKNOWN_VOICE = 4
    const val STATUS_ERR_CANCELLED = 5
    const val STATUS_ERR_INTERNAL = 99

    const val MODALITY_UNKNOWN = 0
    const val MODALITY_TTS = 1
    const val MODALITY_MUSIC = 2
    const val MUSIC_SAMPLE_RATE = 48_000
    const val MUSIC_CHANNELS = 2
    const val MUSIC_FRAME_BYTES = 4
    const val MUSIC_FLAG_NPU_RELEASED = 1L
    const val MUSIC_FLAG_DECODER_256 = 2L

    @Volatile
    private var thermalRegistered = false

    private val thermalPublisher = io.bellbird.tts.music.ThermalStatusPublisher { level ->
        runCatching { nativeNotifyThermalStatus(level) }.isSuccess
    }

    internal fun activeLocalFileStamp(): String = activeSnapshot?.localFileStamp.orEmpty()

    @Volatile
    private var lastInitError: String? = null

    @Volatile
    private var pendingReadyLabel: String = ""

    @Volatile
    private var pendingReadySourceKey: String = ""

    @Volatile
    private var lastAppContext: Context? = null

    private val cachedVoices = VoiceCatalog { parseVoicesJson(nativeListVoicesJson()) }
    private val initGate = EngineInitGate(
        voices = cachedVoices,
        onInitThrowable = { t ->
            Diagnostics.recordInitThrowable(t, markOpenFailed = !initGateInitializedSafe())
            Log.e(TAG, "Engine init throwable: ${t.javaClass.simpleName}")
        },
        onInitReady = {
            val (label, readyModality, readySourceKey) = synchronized(snapshotLock) {
                val safeLabel = pendingReadyLabel.also { pendingReadyLabel = "" }
                val safeSourceKey = pendingReadySourceKey.also { pendingReadySourceKey = "" }
                val modalityStr = activeSnapshot?.modalityString
                    ?.takeIf { it == "tts" || it == "music" }
                    .orEmpty()
                Triple(safeLabel, modalityStr, safeSourceKey)
            }
            lastAppContext?.let { ctx ->
                if (readySourceKey.isNotEmpty()) {
                    runCatching { VoicePreferences.setLastModelSourceKey(ctx, readySourceKey) }
                }
                if (readyModality.isNotEmpty()) {
                    runCatching { VoicePreferences.recordReadyModality(ctx, readyModality, label) }
                }
            }
            Diagnostics.updateEngine {
                it.progress(InitState.READY).copy(initStep = InitStep.DONE, initError = CrashKind.NONE)
            }
            lastAppContext?.let { ctx ->
                runCatching { CrashLoopGuard.markReady(ctx, BuildConfig.VERSION_CODE) }
                runCatching { JvmCrashBreadcrumb.confirmHealthyAndClear(ctx) }
            }
            emitInitProgress(EngineInitProgress.STAGE_READY, label, readyModality)
        },
        onPostInitRollback = {
            rollbackOpenedNativeEngine(
                err = "引擎初始化异常（音色目录刷新失败）",
                emitFailed = true,
            )
        },
    )

    private fun initGateInitializedSafe(): Boolean = runCatching { initGate.initialized }.getOrDefault(false)
    private val initProgressBus = EngineInitProgressBus()

    val latestInitProgress: EngineInitProgress?
        get() = initProgressBus.latest

    fun addInitProgressListener(listener: (EngineInitProgress) -> Unit): () -> Unit =
        initProgressBus.addListener(listener)

    fun addOrderedInitProgressListener(
        listener: (Long, EngineInitProgress) -> Unit,
    ): () -> Unit = initProgressBus.addOrderedListener(listener)

    private fun emitInitProgress(
        stage: String,
        modelName: String = "",
        modality: String = "",
    ) {
        val wireModality = if (modality == EngineInitProgress.MODALITY_UNKNOWN) {
            EngineInitProgress.MODALITY_UNKNOWN
        } else {
            VoicePreferences.normalizeUiModality(modality).orEmpty()
        }
        initProgressBus.emit(
            EngineInitProgress(
                stage = stage,
                modelName = cleanModelDisplayLabel(modelName),
                modality = wireModality,
            ),
        )
    }

    @Volatile
    private var cachedBuiltinStylePresets: List<StylePresetEntry>? = null

    private val presetCacheLock = Any()

    @Volatile
    internal var nativeLoaded: Boolean = false

    @Volatile
    private var nativeLoadError: CrashKind = CrashKind.NONE

    init {
        try {
            System.loadLibrary("voice_engine")
            System.loadLibrary("voice_jni")
            nativeLoaded = true
            nativeLoadError = CrashKind.NONE
        } catch (t: Throwable) {
            nativeLoaded = false
            nativeLoadError = classifyCrashKind(t)
            runCatching { Log.e(TAG, "Failed to load native libraries: ${t.javaClass.simpleName}") }
        }
    }

    @JvmStatic
    external fun nativeInitFromPath(modelPath: String, cacheDir: String): Int

    @JvmStatic
    external fun nativeInitFromFd(fd: Int, offset: Long, len: Long, cacheDir: String): Int

    @JvmStatic
    external fun nativeListVoicesJson(): String

    @JvmStatic
    external fun nativeListSupportedLanguagesJson(): String

    @JvmStatic
    external fun nativeListStylePresetsJson(): String

    @JvmStatic
    external fun nativeSupportsStyleControl(): Boolean

    @JvmStatic
    external fun nativeSetVoicesDir(voicesDir: String): Int

    @JvmStatic
    external fun nativeSupportsVoiceCloning(): Boolean

    @JvmStatic
    external fun nativeListCustomVoicesJson(): String

    @JvmStatic
    external fun nativeCreateVoiceFromPcm(
        displayName: String,
        pcm: ShortArray,
        sampleRate: Int,
        languageTag: String?,
        cancelTokenPtr: Long,
        outStatus: IntArray,
    ): String?

    @JvmStatic
    external fun nativeCreateVoiceFromStyle(
        displayName: String,
        controlPrompt: String,
        languageTag: String?,
        cancelTokenPtr: Long,
        outStatus: IntArray,
    ): String?

    @JvmStatic
    external fun nativeDeleteCustomVoice(voiceId: String): Int

    @JvmStatic
    external fun nativeRenameCustomVoice(
        voiceId: String,
        displayName: String,
        outStatus: IntArray,
    ): String?

    @JvmStatic
    external fun nativeImportAnchorWav(
        wavBytes: ByteArray,
        displayName: String?,
        cancelTokenPtr: Long,
        outStatus: IntArray,
    ): String?

    @JvmStatic
    external fun nativeExportAnchorWav(
        voiceId: String,
        includeTranscript: Boolean,
        outStatus: IntArray,
    ): ByteArray?

    @JvmStatic
    external fun nativeIsHtpActive(): Boolean

    internal fun isHtpActiveSafe(): Boolean = if (!nativeLoaded) false else nativeIsHtpActive()

    @JvmStatic external fun nativeOpenSelfCheck(): Long
    @JvmStatic external fun nativeObservation(handle: Long): DoubleArray?

    internal fun observationSafe(handle: Long): DoubleArray? =
        if (!nativeLoaded) null else nativeObservation(handle)

    @JvmStatic private external fun nativeInstallBreadcrumb(fd: Int): Long
    @JvmStatic private external fun nativeModelFamily(): Int
    @JvmStatic private external fun nativeActiveAccelInfo(): IntArray?
    @JvmStatic private external fun nativePerfCaptureSet(enabled: Boolean)
    @JvmStatic private external fun nativePerfEnabled(): Boolean
    @JvmStatic private external fun nativePerfEmit(line: String): Boolean
    @JvmStatic private external fun nativePerfDrain(maxBytes: Int): String?

    internal fun modelFamilySafe(): Int =
        if (!nativeLoaded) 0 else runCatching { nativeModelFamily() }.getOrDefault(0)

    internal fun activeAccelInfoSafe(): IntArray? =
        if (!nativeLoaded) null else runCatching { nativeActiveAccelInfo() }.getOrNull()

    internal fun perfCaptureSetSafe(enabled: Boolean) {
        if (!nativeLoaded) return
        runCatching { nativePerfCaptureSet(enabled) }
    }

    internal fun perfEnabledSafe(): Boolean =
        if (!nativeLoaded) false else runCatching { nativePerfEnabled() }.getOrDefault(false)

    internal fun perfEmitSafe(line: String): Boolean =
        if (!nativeLoaded) false else runCatching { nativePerfEmit(line) }.getOrDefault(false)

    internal fun perfDrainSafe(maxBytes: Int = 32_768): String? =
        if (!nativeLoaded) null else runCatching { nativePerfDrain(maxBytes) }.getOrNull()

    private val breadcrumbLock = Any()
    private var installed = false
    private var traceListenerRegistered = false
    internal fun installBreadcrumb(context: Context) = synchronized(breadcrumbLock) {
        val appCtx = context.applicationContext
        lastAppContext = appCtx
        JvmCrashBreadcrumb.installHandler(appCtx)
        if (!traceListenerRegistered) {
            traceListenerRegistered = true
            NativeCrashTraceCache.addListener {
                emitInitProgress(EngineInitProgress.STAGE_TRACE_UPDATED)
            }
        }
        if (!installed) {
            Diagnostics.previousJvmCrash = JvmCrashBreadcrumb.loadPrevious(appCtx)
            Diagnostics.previous = if (nativeLoaded) {
                runCatching {
                    val file = File(appCtx.noBackupFilesDir, "synthesis.stage")
                    android.os.ParcelFileDescriptor.open(
                        file, android.os.ParcelFileDescriptor.MODE_READ_WRITE or
                            android.os.ParcelFileDescriptor.MODE_CREATE,
                    ).use { pfd ->
                        previousBreadcrumb(nativeInstallBreadcrumb(pfd.fd))
                    }
                }.getOrNull()
            } else {
                null
            }
            val prevBootId = BellbirdApplication.previousBootId
            Diagnostics.previousBootId = prevBootId
            val (candidates, _) = runCatching {
                queryHistoricalExitCandidates(appCtx, BuildConfig.VERSION_CODE, expectedBootId = prevBootId)
            }.getOrDefault(emptyList<io.bellbird.tts.diagnostics.RawExitCandidate>() to null)
            NativeCrashTraceCache.scheduleParseIfNeeded(candidates, expectedBootId = prevBootId)
            val prevBootEntry = io.bellbird.tts.diagnostics.selectPreviousBootExit(candidates, prevBootId)
            val prevExit = prevBootEntry?.exit ?: Exit.UNKNOWN
            val prevExitStatus = prevBootEntry?.status ?: 0
            val recovery = CrashLoopGuard.evaluatePrevious(
                appCtx,
                BuildConfig.VERSION_CODE,
                Diagnostics.previous?.phase,
                prevExit,
                prevExitStatus,
            )
            if (recovery == RecoveryState.CRASH_LOOP) {
                Diagnostics.updateEngine { cur ->
                    if (cur.init == InitState.UNKNOWN || cur.init == InitState.LOADING) {
                        cur.copy(init = InitState.DEFERRED)
                    } else {
                        cur
                    }
                }
                emitInitProgress(EngineInitProgress.STAGE_DEFERRED)
            }
            installed = true
        }
    }

    fun isCrashLoopDeferred(): Boolean = CrashLoopGuard.isDeferred()

    fun retryAfterCrashLoop(context: Context): Map<String, Any?> {
        val appCtx = context.applicationContext
        installBreadcrumb(appCtx)
        if (!CrashLoopGuard.consumeDeferredForRetry(appCtx, BuildConfig.VERSION_CODE)) {
            return getCachedEngineStatus()
        }
        Diagnostics.updateEngine { cur ->
            if (cur.init == InitState.DEFERRED) cur.copy(init = InitState.UNKNOWN) else cur
        }
        runCatching { ensureInitialized(appCtx) }
        // Return cached status (NOT getEngineStatus) so a failed retry never triggers a second open attempt.
        return getCachedEngineStatus()
    }

    @JvmStatic
    external fun nativeSupportsBatch4(): Boolean

    internal fun supportsBatch4Safe(): Boolean = if (!nativeLoaded) false else nativeSupportsBatch4()

    @JvmStatic
    external fun nativeSynthesizeBatchStream(
        sentences: Array<String>,
        voiceId: String,
        speechRate: Float,
        controlPrompt: String?,
        cancelTokenPtr: Long,
        outStatus: IntArray,
    ): Long

    @JvmStatic
    external fun nativeBatchReadPcmInto(
        batchStreamPtr: Long,
        directBuffer: ByteBuffer,
        outMeta: IntArray,
        runwaySeconds: Double,
    ): Int

    // Reader thread only. Enable before the first read and take before freeing the handle.
    @JvmStatic
    external fun nativeStreamEnableAlignment(streamPtr: Long, rawText: String, leadingTrimUtf16: Int): Int

    @JvmStatic
    external fun nativeStreamTakeAlignmentTokens(streamPtr: Long, cap: Int): IntArray?

    @JvmStatic
    external fun nativeBatchStreamEnableAlignment(
        batchStreamPtr: Long,
        rawTexts: Array<String>,
        leadingTrimsUtf16: IntArray,
    ): Int

    @JvmStatic
    external fun nativeBatchStreamTakeAlignmentTokens(batchStreamPtr: Long, localIdx: Int, cap: Int): IntArray?

    @JvmStatic
    external fun nativeBatchStreamFree(batchStreamPtr: Long)

    @JvmStatic
    external fun nativeCancelTokenNew(): Long

    @JvmStatic
    external fun nativeCancel(tokenPtr: Long)

    @JvmStatic
    external fun nativeCancelTokenFree(tokenPtr: Long)

    @JvmStatic
    external fun nativeSynthesizeStream(
        text: String,
        voiceId: String,
        speechRate: Float,
        cancelTokenPtr: Long,
        outStatus: IntArray,
    ): Long

    const val INTENT_MANUAL_OVERRIDE = 0
    const val INTENT_FOLLOW_SETTINGS = 1
    const val INTENT_VOICE_DESIGN_PREVIEW = 2

    @JvmStatic
    external fun nativeSynthesizeStreamWithControl(
        text: String,
        voiceId: String,
        speechRate: Float,
        controlPrompt: String?,
        cancelTokenPtr: Long,
        outStatus: IntArray,
    ): Long

    @JvmStatic
    external fun nativeSynthesizeStreamWithIntent(
        text: String,
        voiceId: String,
        speechRate: Float,
        intentMode: Int,
        controlPrompt: String?,
        cancelTokenPtr: Long,
        outStatus: IntArray,
    ): Long

    /** Opt in on a newly opened preview handle only, before the first pull. */
    @JvmStatic
    external fun nativeEnableAudiobookBuffer(streamPtr: Long): Int

    @JvmStatic
    external fun nativeReadPcmInto(
        streamPtr: Long,
        directBuffer: ByteBuffer,
        outMeta: IntArray,
    ): Int

    @JvmStatic
    external fun nativeStreamFree(streamPtr: Long)

    @JvmStatic
    external fun nativeNotifyThermalStatus(level: Int)

    @JvmStatic
    external fun nativeModelModality(): Int

    @JvmStatic
    external fun nativeMusicCapabilitiesJson(): String?

    @JvmStatic
    external fun nativeMusicRecommendedDurationMs(): Long

    @JvmStatic
    external fun nativeMusicResolveDurationMs(requestJson: String): Long

    @JvmStatic
    external fun nativeMusicOpenStream(
        requestJson: String,
        cancelTokenPtr: Long,
        outStatus: IntArray,
    ): Long

    @JvmStatic
    external fun nativeMusicOpenSelfCheck(
        cancelTokenPtr: Long,
        outStatus: IntArray,
    ): Long

    @JvmStatic
    external fun nativeMusicReadPcmInto(
        streamPtr: Long,
        directBuffer: ByteBuffer,
        outMeta: IntArray,
    ): Int

    @JvmStatic
    external fun nativeMusicGetProgress(
        streamPtr: Long,
        outProgress: LongArray,
    ): Int

    @JvmStatic
    external fun nativeMusicStreamFree(streamPtr: Long)

    fun isMusicModalityActive(): Boolean {
        val snap = activeSnapshot
        return initGate.initialized && snap != null && snap.isMusic
    }

    fun musicCapabilitiesJson(): String? {
        val snap = activeSnapshot
        if (!nativeLoaded || !initGate.initialized || snap == null || !snap.isMusic) return null
        return runCatching { nativeMusicCapabilitiesJson() }.getOrNull()
    }

    fun musicCapabilities(): MusicCapabilities? =
        parseMusicCapabilitiesJson(musicCapabilitiesJson())

    fun musicRecommendedDurationMs(): Long {
        val snap = activeSnapshot
        if (!nativeLoaded || !initGate.initialized || snap == null || !snap.isMusic) return 0L
        return runCatching { nativeMusicRecommendedDurationMs() }.getOrDefault(0L)
    }

    fun musicResolveDurationMs(requestJson: String): Long {
        val snap = activeSnapshot
        if (!nativeLoaded || !initGate.initialized || snap == null || !snap.isMusic) return 0L
        return runCatching { nativeMusicResolveDurationMs(requestJson) }.getOrDefault(0L)
    }

    fun activeModalityString(): String {
        val snap = activeSnapshot
        if (!initGate.initialized || snap == null) return "unknown"
        return snap.modalityString
    }

    internal fun resolveBundledAccelBackends(appCtx: Context): List<String> =
        EngineAccelCoordinator.resolveBundledAccelBackends(appCtx)

    private fun tryInitFromAssetManager(
        assets: AssetManager,
        assetName: String,
        sourceLabel: String,
        cacheDir: String,
        setNativeOpened: (Boolean) -> Unit,
    ): String? {
        var opened = false
        return try {
            val status = assets.openFd(assetName).use { afd ->
                val rc = nativeInitFromFd(
                    afd.parcelFileDescriptor.fd,
                    afd.startOffset,
                    afd.length,
                    cacheDir,
                )
                if (rc == STATUS_OK) {
                    opened = true
                    setNativeOpened(true)
                }
                rc
            }
            if (status == STATUS_ERR_INVALID_MODEL) {
                Diagnostics.updateEngine { it.progress(InitState.INVALID_MODEL) }
            }
            if (status == STATUS_OK) {
                Log.i(TAG, "Bellbird native engine opened from $sourceLabel: $assetName")
                null
            } else {
                val err = "模型加载失败（$sourceLabel / $assetName，错误码 $status）"
                Log.e(TAG, err)
                err
            }
        } catch (e: IOException) {
            if (opened) {
                rollbackOpenedNativeEngine()
                setNativeOpened(false)
            }
            val err = "模型无法零拷贝打开（$sourceLabel / $assetName）：${e.message}"
            Log.e(TAG, err)
            err
        }
    }

    internal fun orderPreferredModelFiles(files: List<File>, preferredFileName: String?): List<File> =
        EngineAccelCoordinator.orderPreferredModelFiles(files, preferredFileName)

    fun ensureInitialized(context: Context): Boolean = initGate.ensureInitialized {
        initializeLocked(context.applicationContext)
    }

    /**
     * Unloads the active native engine (when idle) and initializes the newly preferred model
     * without requiring a process restart. Returns `false` cleanly if a synthesis stream is
     * currently active (preserving the existing loaded model).
     */
    internal fun completeReloadReset(
        resetNative: () -> Int,
        clearCaches: () -> Unit,
        clearState: () -> Unit,
        resetDiagnostics: () -> Unit,
        invalidateLanguagesCache: () -> Unit,
        onInvalidateError: (Throwable) -> Unit = {},
    ): Boolean {
        if (resetNative() != STATUS_OK) {
            return false
        }
        // Clear snapshot, presets, initialized flag, voice catalog, and diagnostics
        // BEFORE non-fatal cache invalidation and BEFORE releasing streamResetLock.writeLock().
        clearCaches()
        clearState()
        resetDiagnostics()
        runCatching { invalidateLanguagesCache() }
            .onFailure(onInvalidateError)
        return true
    }

    internal fun openLocalModelWithStampCheck(
        computeStamp: () -> String,
        openNative: () -> Int,
        resetNative: () -> Unit,
        setNativeOpened: (Boolean) -> Unit,
        onInvalidModel: () -> Unit,
        onStampMismatch: () -> String,
        onOpenSuccess: (stamp: String) -> String?,
        onOpenFailure: (status: Int) -> String,
    ): String? {
        val stampBefore = computeStamp()
        val status = openNative()
        if (status == STATUS_OK) {
            setNativeOpened(true)
        }
        if (status == STATUS_ERR_INVALID_MODEL) {
            onInvalidModel()
        }
        if (status != STATUS_OK) {
            return onOpenFailure(status)
        }
        val stampAfter = computeStamp()
        return if (stampBefore.isEmpty() || stampAfter != stampBefore) {
            streamResetLock.write {
                resetNative()
            }
            setNativeOpened(false)
            onStampMismatch()
        } else {
            onOpenSuccess(stampBefore)
        }
    }

    fun reloadModel(context: Context): Boolean {
        val appCtx = context.applicationContext
        if (!initGate.initialized) {
            SupportedLanguagesCache.invalidate(appCtx)
        }
        return initGate.reload(
            resetLocked = { clearState ->
                streamResetLock.write {
                    completeReloadReset(
                        resetNative = {
                            nativeResetEngine().also { status ->
                                if (status != STATUS_OK) {
                                    Log.w(TAG, "Unable to reset active native engine for hot-reload (status=$status)")
                                }
                            }
                        },
                        clearCaches = {
                            synchronized(snapshotLock) {
                                activeSnapshot = null
                            }
                            synchronized(presetCacheLock) {
                                cachedBuiltinStylePresets = null
                            }
                        },
                        clearState = clearState,
                        resetDiagnostics = {
                            Diagnostics.updateEngine { it.copy(init = InitState.UNKNOWN) }
                        },
                        invalidateLanguagesCache = {
                            SupportedLanguagesCache.invalidate(appCtx)
                        },
                        onInvalidateError = { e ->
                            Log.w(TAG, "SupportedLanguagesCache invalidate failed during reload: ${e.javaClass.simpleName}")
                        },
                    )
                }
            },
            initializeLocked = { initializeLocked(appCtx) },
        )
    }

    private fun rollbackOpenedNativeEngine(err: String? = null, emitFailed: Boolean = false) {
        streamResetLock.write {
            runCatching {
                if (nativeLoaded) {
                    nativeResetEngine()
                }
            }
            synchronized(presetCacheLock) {
                cachedBuiltinStylePresets = null
            }
            runCatching { cachedVoices.clear() }
            synchronized(snapshotLock) {
                activeSnapshot = null
                pendingReadyLabel = ""
                pendingReadySourceKey = ""
                if (err != null) {
                    lastInitError = err
                }
            }
        }
        if (emitFailed) {
            emitInitProgress(EngineInitProgress.STAGE_FAILED)
        }
    }

    private fun initializeLocked(appCtx: Context): Boolean {
        lastAppContext = appCtx.applicationContext
        installBreadcrumb(appCtx)
        if (CrashLoopGuard.isDeferred()) {
            Diagnostics.updateEngine { cur ->
                if (cur.init != InitState.READY) cur.copy(init = InitState.DEFERRED) else cur
            }
            synchronized(snapshotLock) {
                activeSnapshot = null
                pendingReadyLabel = ""
                pendingReadySourceKey = ""
                lastInitError = "检测到连续初始化异常中断，已暂停自动加载"
            }
            emitInitProgress(EngineInitProgress.STAGE_DEFERRED)
            return false
        }
        if (!nativeLoaded) {
            Diagnostics.updateEngine {
                EngineFacts(
                    init = InitState.OPEN_FAILED,
                    initStep = InitStep.OPEN_NATIVE,
                    initError = nativeLoadError,
                )
            }
            val err = "引擎原生库加载失败（$nativeLoadError）"
            synchronized(snapshotLock) {
                activeSnapshot = null
                pendingReadyLabel = ""
                pendingReadySourceKey = ""
                lastInitError = err
            }
            emitInitProgress(EngineInitProgress.STAGE_FAILED)
            Log.e(TAG, "Bellbird native libraries unavailable: $nativeLoadError")
            return false
        }
        Diagnostics.updateEngine { EngineFacts(init = InitState.LOADING, initStep = InitStep.VOICES_DIR) }
        var nativeOpened = false
        return try {
            initializeLockedBody(appCtx, setNativeOpened = { nativeOpened = it })
        } catch (t: Throwable) {
            if (nativeOpened) {
                rollbackOpenedNativeEngine()
            } else {
                synchronized(snapshotLock) {
                    activeSnapshot = null
                    pendingReadyLabel = ""
                    pendingReadySourceKey = ""
                }
            }
            Diagnostics.recordInitThrowable(t, markOpenFailed = true)
            val err = "引擎初始化异常（${t.javaClass.simpleName}）"
            synchronized(snapshotLock) {
                activeSnapshot = null
                pendingReadyLabel = ""
                pendingReadySourceKey = ""
                lastInitError = err
            }
            emitInitProgress(EngineInitProgress.STAGE_FAILED)
            Log.e(TAG, "Bellbird native engine initialization failed: ${t.javaClass.simpleName}")
            false
        }
    }

    private fun initializeLockedBody(
        appCtx: Context,
        setNativeOpened: (Boolean) -> Unit,
    ): Boolean {
        emitInitProgress(EngineInitProgress.STAGE_DISCOVERING)
        val bundledBackends = resolveBundledAccelBackends(appCtx)
        Diagnostics.updateEngine {
            it.copy(
                qnnPlugin = "qnn" in bundledBackends,
                litertPlugin = "litert" in bundledBackends,
            )
        }

        // Register durable custom-voice storage (`filesDir/voices`, never `cacheDir`) before
        // loading the model so persisted `.bbvoice` characters and built-in anchors are available immediately.
        val voicesDir = voicesDirectory(appCtx)
        val anchorBefore = hasPersistedVoiceAnchor(voicesDir, VoicePreferences.DEFAULT_VOICE_ID)
        Diagnostics.updateEngine { it.copy(anchorBefore = anchorBefore) }
        if (!voicesDir.exists()) {
            voicesDir.mkdirs()
        }
        val voicesDirStatus = nativeSetVoicesDir(voicesDir.absolutePath)
        if (voicesDirStatus != STATUS_OK) {
            Log.w(TAG, "Failed to register custom voices dir ${voicesDir.absolutePath}: status=$voicesDirStatus")
        }

        // Build self-contained per-source bundles: each model source is coupled strictly to its
        // OWN accelerator graphs & anchors (filesystem sources strictly stage empty accel map).
        Diagnostics.updateEngine { it.copy(initStep = InitStep.SCAN_PACKS) }
        val localApkModels = EngineAccelCoordinator.listQttsAssets(appCtx.assets, "APK asset")
        val localApkSource = ModelSourceBundle<ModelSourcePayload>(
            tier = ModelSourceTier.LOCAL_APK,
            sourceLabel = "APK asset",
            modelNames = localApkModels,
            allowsSourceAccel = true,
            payload = ModelSourcePayload.AssetPayload(appCtx.assets, sourceStampSuffix = null),
            sourceKey = "local_apk",
        )
        val preferredLocal = VoicePreferences.getPreferredLocalModel(appCtx)
        val modelsRoot = File(appCtx.filesDir, "models")
        val appVersionCode = DeviceModelGuide.appVersionCode(appCtx)
        val deviceHw = DeviceModelGuide.hardware()
        val deviceArch = deviceHw.hexagonArch
        val installedBbpacks = BbpackInstaller.listInstalledPacks(
            modelsDir = modelsRoot,
            boundaryDir = appCtx.filesDir,
            trustedPublicKeys = BbpackInstaller.defaultTrustedPublicKeys(),
            currentAppVersionCode = appVersionCode,
            deviceHexagonArch = deviceArch,
            deviceNativeFp16 = deviceHw.nativeFp16,
            devicePhysicalVtcmMb = deviceHw.physicalVtcmMb,
        )
        val bbpackSources = installedBbpacks
            .filter { it.compatible }
            .map { pack ->
                ModelSourceBundle<ModelSourcePayload>(
                    tier = ModelSourceTier.PRIVATE_FILES_DIR,
                    sourceLabel = "bbpack ${pack.manifest.packId}",
                    modelNames = listOf(pack.manifest.modelFile),
                    allowsSourceAccel = pack.allowsSourceAccel,
                    payload = ModelSourcePayload.BbpackPayload(pack),
                    sourceKey = pack.sourceKey,
                )
            }
        val packState = when {
            installedBbpacks.any { it.compatible && it.allowsSourceAccel } -> PackState.VERIFIED
            installedBbpacks.isEmpty() -> PackState.NONE
            else -> PackState.UNVERIFIED
        }
        val packCode = installedBbpacks.singleOrNull()?.manifest?.minAppVersionCode?.takeIf { it > 0L }
        Diagnostics.updateEngine {
            it.copy(
                pack = packState,
                signatureRejected = installedBbpacks.any { p -> p.isSignatureRejected },
                packCode = packCode,
            )
        }
        val privateFiles = EngineAccelCoordinator.listQttsFilesInDir(modelsRoot, preferredLocal)
        val privateSource = ModelSourceBundle<ModelSourcePayload>(
            tier = ModelSourceTier.PRIVATE_FILES_DIR,
            sourceLabel = "local file (filesDir/models)",
            modelNames = privateFiles.map { it.name },
            allowsSourceAccel = false,
            payload = ModelSourcePayload.DirectoryPayload(privateFiles.associateBy { it.name }),
            sourceKey = "private_files",
        )
        val externalFiles = EngineAccelCoordinator.listQttsFilesInDir(appCtx.getExternalFilesDir("models"))
        val externalSource = ModelSourceBundle<ModelSourcePayload>(
            tier = ModelSourceTier.EXTERNAL_FILES_DIR,
            sourceLabel = "local file (externalFilesDir/models)",
            modelNames = externalFiles.map { it.name },
            allowsSourceAccel = false,
            payload = ModelSourcePayload.DirectoryPayload(externalFiles.associateBy { it.name }),
            sourceKey = "external_files",
        )

        val lastWinnerKey = VoicePreferences.getLastModelSourceKey(appCtx)
        val lastUiModality = VoicePreferences.getLastUiAppearance(appCtx).modality
        val baseOrderedSources = prioritizeLastWinner(
            sources = buildOrderedModelSources(
                localApk = localApkSource,
                privateFilesDir = privateSource,
                externalFilesDir = externalSource,
                privateBbpacks = bbpackSources,
            ),
            lastWinnerKey = lastWinnerKey,
        )
        val orderedSources = prioritizeExplicitLocalModel(baseOrderedSources, preferredLocal)

        if (orderedSources.isEmpty()) {
            // Still clean up any stale accel caches when no model source exists.
            EngineAccelCoordinator.syncAccelForSource(
                appCtx = appCtx,
                bundledBackends = bundledBackends,
                sourceAssets = null,
                sourceStampSuffix = null,
                sourceLabel = "empty",
            )
            Diagnostics.updateEngine { it.progress(InitState.MISSING) }
            val missingErr = "未找到模型文件（.qtts），请安装配套模型包或导入本地模型"
            synchronized(snapshotLock) {
                activeSnapshot = null
                lastInitError = missingErr
            }
            emitInitProgress(EngineInitProgress.STAGE_MISSING)
            Log.w(TAG, "Bellbird native engine unavailable: $lastInitError")
            return false
        }

        var firstFailure: String? = null
        var lastOpenedLocalStamp = ""
        var sourceAttempt = 0
        var modelAttempt = 0
        val outcome = tryInitializeOrderedModelSources(
            sources = orderedSources,
            wrapSource = { source, block ->
                // Hold the shared .bbpack read lock across re-verification, prepareSource
                // (syncAccelFromDirectory), openModel (nativeInitFromPath), and anchor seeding
                // so concurrent install/delete cannot swap model.qtts or accel/ between discovery
                // and native open.
                val bbPayload = source.payload as? ModelSourcePayload.BbpackPayload
                if (bbPayload != null) {
                    BbpackInstaller.packStoreLock.readLock().withLock {
                        val expected = bbPayload.installed
                        val fresh = BbpackInstaller.verifyInstalledPackDirLocked(
                            packDir = expected.packDir,
                            boundaryDir = appCtx.filesDir,
                            trustedPublicKeys = BbpackInstaller.defaultTrustedPublicKeys(),
                            currentAppVersionCode = appVersionCode,
                            deviceHexagonArch = deviceArch,
                            deviceNativeFp16 = deviceHw.nativeFp16,
                            devicePhysicalVtcmMb = deviceHw.physicalVtcmMb,
                        )
                        if (fresh == null ||
                            !fresh.compatible ||
                            fresh.sourceKey != expected.sourceKey ||
                            fresh.allowsSourceAccel != expected.allowsSourceAccel ||
                            fresh.signedAccelFiles != expected.signedAccelFiles ||
                            fresh.manifest.modelFile != expected.manifest.modelFile
                        ) {
                            Log.w(
                                TAG,
                                "Skipping stale or modified .bbpack source ${expected.manifest.packId} " +
                                    "(expected=${expected.sourceKey}, actual=${fresh?.sourceKey})",
                            )
                            return@withLock null
                        }
                        block()
                    }
                } else {
                    block()
                }
            },
            prepareSource = { source ->
                val isFallback = sourceAttempt > 0 || modelAttempt > 0
                sourceAttempt += 1
                emitInitProgress(
                    EngineInitProgress.STAGE_VERIFYING,
                    EngineAccelCoordinator.displayModelLabel(source),
                    resolveCandidateModality(source.sourceKey, lastWinnerKey, lastUiModality, isFallback = isFallback),
                )
                val bbPack = (source.payload as? ModelSourcePayload.BbpackPayload)?.installed
                val packCode = bbPack?.manifest?.minAppVersionCode?.takeIf { it > 0L }
                Diagnostics.updateEngine {
                    it.preparing(
                        tier = source.tier,
                        version = packCode,
                        isPack = bbPack != null,
                    ).copy(initStep = InitStep.STAGE_ACCEL)
                }
                when (val payload = source.payload) {
                    is ModelSourcePayload.AssetPayload -> {
                        // Do NOT seed bundled voice anchors here: defer until openModel succeeds
                        // so a failed candidate never pollutes voicesDir for the eventual winner.
                        EngineAccelCoordinator.syncAccelForSource(
                            appCtx = appCtx,
                            bundledBackends = bundledBackends,
                            sourceAssets = if (source.allowsSourceAccel) payload.assets else null,
                            sourceStampSuffix = payload.sourceStampSuffix,
                            sourceLabel = source.sourceLabel,
                        )?.absolutePath
                    }
                    is ModelSourcePayload.BbpackPayload -> {
                        val pack = payload.installed
                        if (source.allowsSourceAccel && pack.allowsSourceAccel) {
                            EngineAccelCoordinator.syncAccelFromDirectory(
                                appCtx = appCtx,
                                bundledBackends = bundledBackends,
                                packDir = pack.packDir,
                                accelBackend = pack.manifest.accelBackend,
                                signedAccelFiles = pack.signedAccelFiles,
                                sourceStampSuffix = pack.sourceKey,
                                sourceLabel = source.sourceLabel,
                            )?.absolutePath
                        } else {
                            EngineAccelCoordinator.syncAccelForSource(
                                appCtx = appCtx,
                                bundledBackends = bundledBackends,
                                sourceAssets = null,
                                sourceStampSuffix = null,
                                sourceLabel = source.sourceLabel,
                            )?.absolutePath
                        }
                    }
                    is ModelSourcePayload.DirectoryPayload -> {
                        // Filesystem models strictly stage empty accel map (clean stale cache, CPU-only).
                        EngineAccelCoordinator.syncAccelForSource(
                            appCtx = appCtx,
                            bundledBackends = bundledBackends,
                            sourceAssets = null,
                            sourceStampSuffix = null,
                            sourceLabel = source.sourceLabel,
                        )?.absolutePath
                    }
                }
            },
            openModel = { source, modelName, cacheDir ->
                Diagnostics.updateEngine {
                    it.progress(InitState.LOADING).copy(initStep = InitStep.OPEN_NATIVE)
                }
                val initStage = if (
                    "litert" in bundledBackends &&
                    isFirstRunLiteRtCompile(File(cacheDir))
                ) {
                    EngineInitProgress.STAGE_COMPILING_NPU
                } else {
                    EngineInitProgress.STAGE_LOADING_ENGINE
                }
                val isFallback = modelAttempt > 0
                modelAttempt += 1
                emitInitProgress(
                    initStage,
                    EngineAccelCoordinator.displayModelLabel(source, modelName),
                    resolveCandidateModality(source.sourceKey, lastWinnerKey, lastUiModality, isFallback = isFallback),
                )
                when (val payload = source.payload) {
                    is ModelSourcePayload.AssetPayload -> {
                        tryInitFromAssetManager(
                            assets = payload.assets,
                            assetName = modelName,
                            sourceLabel = source.sourceLabel,
                            cacheDir = cacheDir,
                            setNativeOpened = setNativeOpened,
                        )
                    }
                    is ModelSourcePayload.BbpackPayload -> {
                        val modelFile = payload.installed.modelFileHandle
                        val status = nativeInitFromPath(modelFile.absolutePath, cacheDir)
                        if (status == STATUS_OK) {
                            setNativeOpened(true)
                        }
                        if (status == STATUS_ERR_INVALID_MODEL) {
                            Diagnostics.updateEngine { it.progress(InitState.INVALID_MODEL) }
                        }
                        if (status == STATUS_OK) {
                            Log.i(TAG, "Bellbird native engine opened from .bbpack: ${modelFile.absolutePath}")
                            null
                        } else {
                            val err = "模型包加载失败（${payload.installed.manifest.packId}，错误码 $status）"
                            Log.e(TAG, err)
                            err
                        }
                    }
                    is ModelSourcePayload.DirectoryPayload -> {
                        val modelFile = payload.filesByName[modelName]
                        if (modelFile == null) {
                            "本地模型文件缺失（$modelName）"
                        } else {
                            openLocalModelWithStampCheck(
                                computeStamp = { BbpackInstaller.computeLocalQttsStamp(modelFile).orEmpty() },
                                openNative = { nativeInitFromPath(modelFile.absolutePath, cacheDir) },
                                resetNative = { nativeResetEngine() },
                                setNativeOpened = setNativeOpened,
                                onInvalidModel = {
                                    Diagnostics.updateEngine { it.progress(InitState.INVALID_MODEL) }
                                },
                                onStampMismatch = {
                                    val err = "本地模型在加载期间已变更（${modelFile.name}）"
                                    Log.w(TAG, err)
                                    err
                                },
                                onOpenSuccess = { stampBefore ->
                                    lastOpenedLocalStamp = stampBefore
                                    Log.i(TAG, "Bellbird native engine opened from local file: ${modelFile.absolutePath}")
                                    null
                                },
                                onOpenFailure = { status ->
                                    val err = "本地模型加载失败（${modelFile.name}，错误码 $status）"
                                    Log.e(TAG, err)
                                    err
                                },
                            )
                        }
                    }
                }.also { error ->
                    if (error == null) {
                        if (initStage == EngineInitProgress.STAGE_COMPILING_NPU) {
                            markLiteRtCompileComplete(File(cacheDir))
                        }
                    } else {
                        Diagnostics.updateEngine { cur ->
                            if (cur.init == InitState.LOADING) cur.progress(InitState.OPEN_FAILED) else cur
                        }
                    }
                }
            },
            onFirstError = { err -> firstFailure = err },
            onModelOpened = { source, modelName ->
                Diagnostics.updateEngine { it.copy(initStep = InitStep.SEED_ANCHORS) }
                // Sync bundled built-in voice anchors only for TTS models; music models skip
                // speaker-anchor seeding and voicesDir reload so empty voices never warn or fail.
                val loadedModality = nativeModelModality()
                val isMusic = loadedModality == MODALITY_MUSIC
                if (!isMusic) {
                    when (val payload = source.payload) {
                        is ModelSourcePayload.AssetPayload -> {
                            EngineAccelCoordinator.seedBundledBuiltinAnchorsFromSource(
                                assets = payload.assets,
                                voicesDir = voicesDir,
                                sourceLabel = source.sourceLabel,
                            )
                        }
                        is ModelSourcePayload.BbpackPayload -> {
                            EngineAccelCoordinator.seedBundledBuiltinAnchorsFromDir(
                                sourceVoicesDir = File(payload.installed.packDir, "voices"),
                                voicesDir = voicesDir,
                                sourceLabel = source.sourceLabel,
                            )
                        }
                        is ModelSourcePayload.DirectoryPayload -> {
                            seedBundledBuiltinAnchors(
                                voicesDir = voicesDir,
                                assetNames = emptyList(),
                                openAsset = { throw IOException("no bundled assets for local model") },
                                logInfo = { Log.i(TAG, "[${source.sourceLabel}] $it") },
                                logWarn = { Log.w(TAG, "[${source.sourceLabel}] $it") },
                            )
                        }
                    }
                    val reloadStatus = nativeSetVoicesDir(voicesDir.absolutePath)
                    Diagnostics.updateEngine { it.copy(anchorReload = reloadStatus == STATUS_OK) }
                    if (reloadStatus != STATUS_OK) {
                        Log.w(TAG, "Failed to reload custom voices dir after anchor sync: status=$reloadStatus")
                    }
                } else {
                    Diagnostics.updateEngine { it.copy(anchorReload = null) }
                }
                // Finalize atomic engine snapshot before EngineInitGate refreshes cachedVoices and releases initialized=true.
                Diagnostics.updateEngine { it.copy(initStep = InitStep.FINALIZE) }
                val loadedOutputHz = nativeOutputSampleRate().takeIf { it > 0 } ?: 0
                val localStamp = when (source.payload) {
                    is ModelSourcePayload.DirectoryPayload -> lastOpenedLocalStamp
                    else -> ""
                }
                val loadedHtpActive = nativeIsHtpActive()
                val loadedBatch4 = nativeSupportsBatch4()
                val loadedStyleControl = nativeSupportsStyleControl()
                val loadedVoiceCloning = nativeSupportsVoiceCloning()
                val loadedSupportedLanguages = parseSupportedLanguagesJson(nativeListSupportedLanguagesJson())
                    ?: LanguageRegistryGen.DEFAULT_SUPPORTED_LANGUAGES
                val loadedVoices = cachedVoices.refresh()
                val loadedVoiceRev = voiceRevisionSeq.incrementAndGet()
                synchronized(presetCacheLock) {
                    cachedBuiltinStylePresets = null
                }
                synchronized(snapshotLock) {
                    activeSnapshot = EngineSnapshot(
                        generation = generationSeq.incrementAndGet(),
                        outputHz = loadedOutputHz,
                        modelName = modelName,
                        modelSourceKey = source.sourceKey,
                        localFileStamp = localStamp,
                        htpActive = loadedHtpActive,
                        supportsBatch4 = loadedBatch4,
                        supportsStyleControl = loadedStyleControl,
                        supportsVoiceCloning = loadedVoiceCloning,
                        voices = loadedVoices,
                        voiceRevision = loadedVoiceRev,
                        modality = loadedModality,
                        supportedLanguages = loadedSupportedLanguages,
                    )
                    lastInitError = null
                }
                registerThermalObserver(appCtx)
                SupportedLanguagesCache.publish(loadedSupportedLanguages, appCtx)
                // READY + DONE are published by EngineInitGate.onInitReady strictly AFTER
                // voices.refresh() succeeds and initialized becomes true.
                Log.i(TAG, "Bellbird native engine initialized from ${source.sourceLabel}: $modelName")
            },
        )

        if (outcome != null) {
            val label = EngineAccelCoordinator.displayModelLabel(outcome.source, outcome.modelName)
            synchronized(snapshotLock) {
                pendingReadyLabel = label
                pendingReadySourceKey = outcome.source.sourceKey
            }
            return true
        }

        Diagnostics.updateEngine { cur ->
            if (cur.init == InitState.LOADING) cur.progress(InitState.STAGE_FAILED) else cur
        }
        val failureErr = firstFailure ?: "未找到模型文件（.qtts），请安装配套模型包或导入本地模型"
        synchronized(snapshotLock) {
            activeSnapshot = null
            pendingReadyLabel = ""
            pendingReadySourceKey = ""
            lastInitError = failureErr
        }
        emitInitProgress(EngineInitProgress.STAGE_FAILED)
        Log.w(TAG, "Bellbird native engine unavailable: $lastInitError")
        return false
    }

    fun voicesDirectory(context: Context): File =
        File(context.applicationContext.filesDir, "voices")

    fun isInitialized(): Boolean = initGate.initialized

    /** Triggers background native initialization once without blocking the calling thread. */
    fun triggerAsyncInit(context: Context) {
        val appCtx = context.applicationContext
        initGate.triggerAsyncInit {
            installBreadcrumb(appCtx)
            if (CrashLoopGuard.isDeferred()) {
                false
            } else {
                ensureInitialized(appCtx)
            }
        }
    }

    /** Non-blocking status snapshot safe for Binder/UI threads (never triggers model load). */
    fun getCachedEngineStatus(): Map<String, Any?> = readStatusSnapshot(
        lock = snapshotLock,
        readInitialized = initGate::initialized,
        readSnapshot = { activeSnapshot },
        readError = { lastInitError },
    )

    /** Non-blocking voice list snapshot safe for Binder threads (zero locks, zero JNI). */
    fun listCachedVoices(): List<VoiceEntry> = initGate.listCachedVoices()

    /**
     * Single source of truth for the active model's default built-in speaker ID
     * (never returns a cloned `custom_*` voice ID).
     */
    fun defaultBaseSpeakerId(): String =
        initGate.listCachedVoices().firstOrNull { !isSafeCustomVoiceId(it.voiceId) }?.voiceId
            ?: VoicePreferences.DEFAULT_VOICE_ID

    /**
     * Non-blocking voice snapshot for Binder metadata callbacks: reads the lock-free snapshot
     * without ever acquiring `initLock` or `VoiceCatalog`'s monitor, and kicks off background
     * initialization if the engine is not yet ready (enabling self-recovery after model install).
     */
    fun listCachedVoicesOrTriggerInit(context: Context): List<VoiceEntry> {
        if (initGate.initialized) return initGate.listCachedVoices()
        val appCtx = context.applicationContext
        return initGate.readCachedVoicesOrTriggerInit { ensureInitialized(appCtx) }
    }

    /**
     * Refreshes runtime accelerator capabilities (`htpActive`, `supportsBatch4`) for the active
     * snapshot under `streamResetLock.read` -> `snapshotLock` so fallback from NPU to CPU is
     * reflected atomically without racing hot-reload reset.
     */
    internal fun refreshRuntimeCapabilities(expectedGeneration: Long = 0L): EngineSnapshot? =
        streamResetLock.read {
            val snap = activeSnapshot ?: return@read null
            val gen = snap.generation
            if (expectedGeneration > 0L && gen != expectedGeneration) return@read null
            if (!nativeLoaded || !initGate.initialized) return@read null
            val liveHtp = nativeIsHtpActive()
            val liveBatch4 = nativeSupportsBatch4()
            synchronized(snapshotLock) {
                val cur = activeSnapshot ?: return@read null
                if (cur.generation != gen) return@read null
                if (cur.htpActive == liveHtp && cur.supportsBatch4 == liveBatch4) {
                    cur
                } else {
                    cur.copy(htpActive = liveHtp, supportsBatch4 = liveBatch4).also {
                        activeSnapshot = it
                    }
                }
            }
        }

    /**
     * Refreshes the voice catalog under `streamResetLock.read` -> `snapshotLock`, updating the
     * active snapshot only if the generation still matches and the revision is monotonically newer.
     */
    internal fun refreshVoicesInSnapshot(): List<VoiceEntry> = streamResetLock.read {
        val snap = activeSnapshot ?: return@read emptyList()
        val gen = snap.generation
        val rev = voiceRevisionSeq.incrementAndGet()
        val refreshed = cachedVoices.refresh()
        synchronized(snapshotLock) {
            val cur = activeSnapshot ?: return@read refreshed
            if (cur.generation == gen && rev > cur.voiceRevision) {
                activeSnapshot = cur.copy(voices = refreshed, voiceRevision = rev)
            }
        }
        refreshed
    }

    /** Non-blocking HTP active check reflecting actual runtime execution profile & poison state. */
    fun isHtpActiveIfInitialized(): Boolean =
        if (!nativeLoaded || !initGate.initialized) false else refreshRuntimeCapabilities()?.htpActive == true

    /** Non-blocking Batch=4 capability check. */
    fun supportsBatch4IfInitialized(): Boolean =
        if (!nativeLoaded || !initGate.initialized) false else refreshRuntimeCapabilities()?.supportsBatch4 == true

    fun getEngineStatus(context: Context): Map<String, Any?> {
        ensureInitialized(context)
        refreshRuntimeCapabilities()
        return readStatusSnapshot(
            lock = snapshotLock,
            readInitialized = initGate::initialized,
            readSnapshot = { activeSnapshot },
            readError = { lastInitError },
        )
    }

    fun supportsVoiceCloning(context: Context): Boolean {
        if (!ensureInitialized(context)) return false
        val snap = activeSnapshot ?: return false
        return !snap.isMusic && snap.supportsVoiceCloning
    }

    internal fun currentInitError(): String? = lastInitError

    internal fun afterVoiceMutation(status: Int) {
        if (status != STATUS_OK) return
        refreshVoicesInSnapshot()
    }

    fun listCustomVoicesJson(context: Context): String =
        CustomVoiceBridge.listCustomVoicesJson(context)

    fun listCustomVoices(context: Context): List<CustomVoiceEntry> =
        CustomVoiceBridge.listCustomVoices(context)

    fun createVoiceFromPcm(
        context: Context,
        displayName: String,
        pcm: ShortArray,
        sampleRate: Int,
        languageTag: String? = "zh-CN",
        cancelTokenPtr: Long = 0L,
    ): VoiceOperationResult = CustomVoiceBridge.createVoiceFromPcm(
        context = context,
        displayName = displayName,
        pcm = pcm,
        sampleRate = sampleRate,
        languageTag = languageTag,
        cancelTokenPtr = cancelTokenPtr,
    )

    fun createVoiceFromStyle(
        context: Context,
        displayName: String,
        controlPrompt: String,
        languageTag: String? = null,
        cancelTokenPtr: Long = 0L,
    ): VoiceOperationResult = CustomVoiceBridge.createVoiceFromStyle(
        context = context,
        displayName = displayName,
        controlPrompt = controlPrompt,
        languageTag = languageTag,
        cancelTokenPtr = cancelTokenPtr,
    )

    fun createVoiceFromAudioUri(
        context: Context,
        displayName: String,
        uri: Uri,
        languageTag: String? = "zh-CN",
        isCancelled: () -> Boolean = { false },
        cancelTokenPtr: Long = 0L,
    ): VoiceOperationResult = CustomVoiceBridge.createVoiceFromAudioUri(
        context = context,
        displayName = displayName,
        uri = uri,
        languageTag = languageTag,
        isCancelled = isCancelled,
        cancelTokenPtr = cancelTokenPtr,
    )

    fun createVoiceFromAudioFile(
        context: Context,
        displayName: String,
        filePath: String,
        languageTag: String? = "zh-CN",
        isCancelled: () -> Boolean = { false },
        cancelTokenPtr: Long = 0L,
    ): VoiceOperationResult = CustomVoiceBridge.createVoiceFromAudioFile(
        context = context,
        displayName = displayName,
        filePath = filePath,
        languageTag = languageTag,
        isCancelled = isCancelled,
        cancelTokenPtr = cancelTokenPtr,
    )

    fun deleteCustomVoice(context: Context, voiceId: String): Int =
        CustomVoiceBridge.deleteCustomVoice(context, voiceId)

    fun renameCustomVoice(
        context: Context,
        voiceId: String,
        displayName: String,
    ): VoiceOperationResult = CustomVoiceBridge.renameCustomVoice(context, voiceId, displayName)

    fun importAnchorWav(
        context: Context,
        wavBytes: ByteArray,
        displayNameOverride: String? = null,
        cancelTokenPtr: Long = 0L,
    ): VoiceOperationResult = CustomVoiceBridge.importAnchorWav(
        context = context,
        wavBytes = wavBytes,
        displayNameOverride = displayNameOverride,
        cancelTokenPtr = cancelTokenPtr,
    )

    fun exportAnchorWav(
        context: Context,
        voiceId: String,
        includeTranscript: Boolean = false,
    ): ByteArray? = CustomVoiceBridge.exportAnchorWav(context, voiceId, includeTranscript)

    internal fun mapStatusToErrorCode(status: Int): String =
        CustomVoiceBridge.mapStatusToErrorCode(status)

    internal fun mapStatusToMessage(status: Int, isAudioCreate: Boolean = false): String =
        CustomVoiceBridge.mapStatusToMessage(status, isAudioCreate)

    fun supportsStyleControl(context: Context): Boolean {
        if (!ensureInitialized(context)) return false
        val snap = activeSnapshot ?: return false
        return !snap.isMusic && snap.supportsStyleControl
    }

    /** Non-blocking check for callers already on the UI thread (e.g. initial duration estimate). */
    fun isStyleControlActiveIfInitialized(): Boolean {
        val snap = activeSnapshot
        return initGate.initialized && snap != null && !snap.isMusic && snap.supportsStyleControl
    }

    fun listBuiltinStylePresetsJson(): String = if (!nativeLoaded) "[]" else nativeListStylePresetsJson()

    /**
     * Return curated built-in style presets from Rust (cached once per process; reads a static
     * constant array in native code with zero disk I/O and no model initialization).
     */
    fun listBuiltinStylePresets(): List<StylePresetEntry> {
        cachedBuiltinStylePresets?.let { return it }
        synchronized(presetCacheLock) {
            cachedBuiltinStylePresets?.let { return it }
            val raw = listBuiltinStylePresetsJson()
            val result = mutableListOf<StylePresetEntry>()
            try {
                val arr = JSONArray(raw)
                for (i in 0 until arr.length()) {
                    val obj = arr.getJSONObject(i)
                    val id = obj.optString("id").trim()
                    if (id.isEmpty()) continue
                    result.add(
                        StylePresetEntry(
                            id = id,
                            displayName = obj.optString("display_name", id),
                            controlPrompt = obj.optString("control_prompt", ""),
                            description = obj.optString("description", ""),
                            isCustom = false,
                        )
                    )
                }
            } catch (e: Exception) {
                Log.w(TAG, "Failed to parse style presets JSON: ${e.message}")
            }
            if (result.isNotEmpty()) {
                val immutable = result.toList()
                cachedBuiltinStylePresets = immutable
                return immutable
            }
            return emptyList()
        }
    }

    fun listVoicesJson(context: Context): String {
        if (!ensureInitialized(context)) return "[]"
        return nativeListVoicesJson()
    }

    internal fun parseSupportedLanguagesJson(raw: String?): List<String>? {
        if (raw.isNullOrBlank()) return null
        return try {
            val arr = io.bellbird.tts.engine.StrictJsonParser(raw).parseRootArray()
            val codes = arr.mapNotNull { item ->
                (item as? String)?.trim()?.takeIf { it.isNotEmpty() }
            }
            if (codes.isEmpty()) null else LanguageRegistryGen.normalizeRuntimeLanguageCodes(codes).takeIf { it.isNotEmpty() }
        } catch (e: Exception) {
            runCatching { Log.w(TAG, "Failed to parse supported languages JSON: ${e.message}") }
            null
        }
    }

    private fun parseVoicesJson(raw: String): List<VoiceEntry>? {
        val result = mutableListOf<VoiceEntry>()
        try {
            val arr = JSONArray(raw)
            for (i in 0 until arr.length()) {
                val obj = arr.getJSONObject(i)
                result.add(
                    VoiceEntry(
                        voiceId = obj.optString("voice_id"),
                        displayName = obj.optString("display_name"),
                        languageTag = obj.optString("language_tag", "zh-CN"),
                        previewText = obj.optString("preview_text"),
                    )
                )
            }
        } catch (e: Exception) {
            Log.w(TAG, "Failed to parse voices JSON: ${e.message}")
            return null
        }
        return result
    }

    fun listVoices(context: Context): List<VoiceEntry> {
        if (!ensureInitialized(context)) return emptyList()
        return cachedVoices.refresh()
    }

    fun readBatteryTemperatureTenthsC(context: Context): Int = runCatching {
        val intent = context.applicationContext.registerReceiver(
            null,
            IntentFilter(Intent.ACTION_BATTERY_CHANGED),
        )
        intent?.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, -1) ?: -1
    }.getOrDefault(-1)

    /**
     * Updates the combined native NPU thermal level as `max(osLevel, batteryLevel)` under a
     * single serialized publisher lock. Safe to call before native init completes.
     */
    fun updateThermalInputs(
        osStatus: Int,
        batteryTenthsC: Int,
        isLiveOs: Boolean = true,
        isLiveBattery: Boolean = true,
    ) {
        thermalPublisher.updateInputs(
            osLevel = mapThermalLevel(osStatus),
            batteryTenthsC = batteryTenthsC,
            isLiveOs = isLiveOs,
            isLiveBattery = isLiveBattery,
        )
    }

    /** Updates only the OS thermal status input without overwriting live battery temperature. */
    fun updateOsThermalStatus(osStatus: Int) {
        thermalPublisher.updateOsLevel(mapThermalLevel(osStatus))
    }

    /** Updates only the live battery temperature input without overwriting OS thermal status. */
    fun updateBatteryTemperatureTenthsC(batteryTenthsC: Int) {
        thermalPublisher.updateBatteryTemperature(batteryTenthsC)
    }

    private fun registerThermalObserver(context: Context) {
        if (thermalRegistered) return
        val initialBatteryTenths = readBatteryTemperatureTenthsC(context)
        var initialOsLevel: Int? = null
        var osPm: PowerManager? = null
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            runCatching {
                val pm = context.getSystemService(Context.POWER_SERVICE) as? PowerManager
                if (pm != null) {
                    osPm = pm
                    initialOsLevel = mapThermalLevel(pm.currentThermalStatus)
                }
            }.onFailure { e ->
                Log.w(TAG, "OS thermal query skipped: ${e.message}")
            }
        }
        // Always initialize battery thermal publication regardless of API level (minSdk 28)
        // or OS PowerManager availability.
        thermalPublisher.initialize(
            initialOsLevel = initialOsLevel,
            initialBatteryTenthsC = initialBatteryTenths,
        )
        if (osPm != null && Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            runCatching {
                osPm.addThermalStatusListener { status ->
                    updateOsThermalStatus(status)
                }
            }.onFailure { e ->
                Log.w(TAG, "Thermal listener registration skipped: ${e.message}")
            }
        }
        thermalRegistered = true
    }

    private fun mapThermalLevel(androidStatus: Int): Int = when {
        androidStatus <= PowerManager.THERMAL_STATUS_NONE -> 0
        androidStatus == PowerManager.THERMAL_STATUS_LIGHT -> 1
        androidStatus == PowerManager.THERMAL_STATUS_MODERATE -> 2
        androidStatus == PowerManager.THERMAL_STATUS_SEVERE -> 3
        else -> 4
    }
}
