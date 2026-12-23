package io.bellbird.tts

import android.app.Service
import android.content.Context
import android.content.Intent
import android.os.Binder
import android.os.DeadObjectException
import android.os.IBinder
import android.os.ParcelFileDescriptor
import android.os.PowerManager
import android.os.RemoteException
import android.util.Log
import io.bellbird.tts.api.IBellbirdCallback
import io.bellbird.tts.api.IBellbirdEngine
import io.bellbird.tts.api.IBellbirdSession
import io.bellbird.tts.diagnostics.Diagnostics
import io.bellbird.tts.diagnostics.Outcome
import io.bellbird.tts.diagnostics.Route
import io.bellbird.tts.engine.PlaybackAdmission
import io.bellbird.tts.roles.StylePresetEntry
import io.bellbird.tts.roles.hasPersistedVoiceAnchor
import io.bellbird.tts.speech.BatchMode
import io.bellbird.tts.speech.BatchStreamLimits
import io.bellbird.tts.speech.BatchStreamValidator
import io.bellbird.tts.speech.BatchValidationResult
import io.bellbird.tts.speech.PackedAlignmentEncoder
import io.bellbird.tts.speech.PlaybackRunwayTracker
import io.bellbird.tts.speech.RawBatchItem
import io.bellbird.tts.speech.RawBatchRequest
import io.bellbird.tts.speech.RmsPauseScanner
import io.bellbird.tts.speech.SafeCancelToken
import io.bellbird.tts.speech.SlicePcmWriter
import io.bellbird.tts.speech.ValidatedBatchRequest
import io.bellbird.tts.speech.SupportedLanguagesCache
import io.bellbird.tts.speech.VoicePreferences
import io.bellbird.tts.speech.WarmedVoiceTracker
import io.bellbird.tts.speech.resolveEffectiveSpeechRate
import io.bellbird.tts.speech.resolveVoiceId
import io.bellbird.tts.speech.spokenText
import io.bellbird.tts.speech.toBatchStylePresetMeta
import io.bellbird.tts.speech.useStream
import java.nio.ByteBuffer
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.Executors
import java.util.concurrent.RejectedExecutionException
import java.util.concurrent.ScheduledFuture
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import org.json.JSONArray
import org.json.JSONObject

/**
 * Pure-native exported AIDL Local Voice Engine Service (`io.bellbird.tts.action.ENGINE_SERVICE`).
 *
 * Key invariants:
 * - Zero network I/O (100% offline inference), zero `FlutterEngine` startup overhead.
 * - Single-copy `.qtts` model & Hexagon HTP NPU graph residency inside `io.bellbird.tts`.
 * - Non-blocking Binder API (`getEngineInfoJson` reads cached snapshots; `warmupVoice` dispatches
 *   asynchronously on the serialized engine executor).
 * - Cross-UID isolation (`ERR_BUSY` when another UID owns an active session) and single-executor
 *   serialization for same-UID replacements.
 * - Adaptive B=1 / Hybrid B=4 wave scheduling gated by real playback runway from
 *   `IBellbirdSession.reportPlaybackProgress` and per-item style boundaries.
 */
internal data class AidlTtsReadiness(
    val ready: Boolean,
    val isMusic: Boolean,
    val error: String?,
)

internal fun evaluateAidlTtsReadiness(
    initialized: Boolean,
    snap: EngineSnapshot?,
    initError: String?,
): AidlTtsReadiness {
    val rawReady = initialized && snap != null && snap.outputHz > 0
    val isMusic = rawReady && snap.isMusic
    return AidlTtsReadiness(
        ready = rawReady && !isMusic,
        isMusic = isMusic,
        error = when {
            rawReady && !isMusic -> null
            isMusic -> "Loaded model is music-only and does not support TTS"
            else -> initError
        },
    )
}

internal sealed class WaveDispatchPlan {
    object GenerationChanged : WaveDispatchPlan()
    data class Batch(val range: IntRange) : WaveDispatchPlan()
    object Single : WaveDispatchPlan()
}

internal fun selectWaveDispatchPlan(
    refreshedSnap: EngineSnapshot?,
    expectedGeneration: Long,
    planBatchRange: () -> IntRange,
): WaveDispatchPlan {
    if (refreshedSnap == null || refreshedSnap.generation != expectedGeneration || refreshedSnap.isMusic) {
        return WaveDispatchPlan.GenerationChanged
    }
    if (!refreshedSnap.supportsBatch4) {
        return WaveDispatchPlan.Single
    }
    val range = planBatchRange()
    return if (!range.isEmpty()) WaveDispatchPlan.Batch(range) else WaveDispatchPlan.Single
}

class BellbirdEngineService : Service() {
    companion object {
        private const val TAG = "BellbirdEngineService"
        const val API_VERSION = BatchStreamLimits.API_VERSION
        const val MAX_BATCH_ITEMS = BatchStreamLimits.MAX_BATCH_ITEMS
        const val MAX_ITEM_CHARS = BatchStreamLimits.MAX_ITEM_CHARS
        const val MAX_TOTAL_CHARS = BatchStreamLimits.MAX_TOTAL_CHARS

        const val ERR_INVALID_REQUEST = IBellbirdCallback.ERR_INVALID_REQUEST
        const val ERR_TOO_MANY_ITEMS = IBellbirdCallback.ERR_TOO_MANY_ITEMS
        const val ERR_ENGINE_NOT_READY = IBellbirdCallback.ERR_ENGINE_NOT_READY
        const val ERR_SYNTHESIS_FAILED = IBellbirdCallback.ERR_SYNTHESIS_FAILED
        const val ERR_STREAM_READ_FAILED = IBellbirdCallback.ERR_STREAM_READ_FAILED
        const val ERR_UNAUTHORIZED = IBellbirdCallback.ERR_UNAUTHORIZED
        const val ERR_BUSY = IBellbirdCallback.ERR_BUSY
        const val ERR_INTERNAL = IBellbirdCallback.ERR_INTERNAL

        private const val FRAME_BYTES = 2 // 16-bit signed LE PCM mono
        // Minimal single-character trigger used only on a true first-ever background `warmupVoice`
        // before any anchor exists on disk; Rust's `ensure_builtin_prompt_locked` deterministically
        // generates and persists the full canonical built-in anchor before synthesizing this token.
        private const val WARMUP_ANCHOR_TRIGGER_TEXT = "好"
        private const val WAVE_WAKE_LOCK_TIMEOUT_MS = 5 * 60 * 1000L
        private const val TEARDOWN_TIMEOUT_MS = 5_000L
    }

    private val warmedTracker = WarmedVoiceTracker { EngineBridge.currentSnapshot()?.generation ?: 0L }

    private fun isVoiceWarmedForGeneration(gen: Long, voiceId: String): Boolean =
        warmedTracker.isWarmed(gen, voiceId)

    private fun markVoiceWarmedIfGenerationMatches(gen: Long, voiceId: String) {
        warmedTracker.markIfMatches(gen, voiceId)
    }

    private fun snapshotWarmedVoices(currentGen: Long): List<String> =
        warmedTracker.snapshot(currentGen)

    private val engineExecutor = Executors.newSingleThreadExecutor { runnable ->
        Thread(runnable, "BellbirdAidlEngine").apply { isDaemon = true }
    }
    private val teardownWatchdog = Executors.newSingleThreadScheduledExecutor { runnable ->
        Thread(runnable, "BellbirdAidlWatchdog").apply { isDaemon = true }
    }

    private val sessionLock = Any()
    private val generation = AtomicInteger(0)

    @Volatile
    private var activeSession: ActiveBatchSession? = null

    @Volatile
    private var activeWarmup: WarmupTask? = null

    private inner class WarmupTask(
        val voiceId: String,
    ) {
        val cancelToken = SafeCancelToken(
            cancelFn = { tok ->
                try {
                    EngineBridge.nativeCancel(tok)
                } catch (_: Exception) {
                }
            },
            freeFn = { tok ->
                try {
                    EngineBridge.nativeCancelTokenFree(tok)
                } catch (_: Exception) {
                }
            },
        )

        fun cancel() {
            cancelToken.cancel()
        }
    }

    private inner class ActiveBatchSession(
        val gen: Int,
        val ownerUid: Int,
        val sessionId: String,
        val pipe: ParcelFileDescriptor,
        val runway: PlaybackRunwayTracker,
        val expectedGeneration: Long,
        val expectedSampleRate: Int,
    ) : IBellbirdSession.Stub() {
        val startedRunning = AtomicBoolean(false)
        val cancelToken = SafeCancelToken(
            cancelFn = { tok ->
                try {
                    EngineBridge.nativeCancel(tok)
                } catch (_: Exception) {
                }
            },
            freeFn = { tok ->
                try {
                    EngineBridge.nativeCancelTokenFree(tok)
                } catch (_: Exception) {
                }
            },
        )

        @Volatile
        var workerThread: Thread? = null

        @Volatile
        var watchdogFuture: ScheduledFuture<*>? = null

        override fun cancel() {
            watchdogFuture?.cancel(false)
            if (!cancelToken.cancel()) return
            closeQuietly(pipe)
            workerThread?.interrupt()
        }

        override fun reportPlaybackProgress(consumedSamples: Long, playbackRate: Float) {
            runway.reportProgress(consumedSamples, playbackRate)
        }
    }

    private val binder = object : IBellbirdEngine.Stub() {
        override fun getApiVersion(): Int = API_VERSION

        override fun getEngineInfoJson(): String {
            // Non-blocking on Binder threads: trigger background init if needed, then read ONE atomic snapshot.
            EngineBridge.triggerAsyncInit(applicationContext)
            val snap = EngineBridge.currentSnapshot()
            val readiness = evaluateAidlTtsReadiness(
                initialized = EngineBridge.isInitialized(),
                snap = snap,
                initError = EngineBridge.currentInitError(),
            )
            val ready = readiness.ready
            val currentGen = if (ready) snap!!.generation else 0L
            val modelName = if (ready || readiness.isMusic) snap?.modelName.orEmpty() else ""
            val error = readiness.error
            val htpActive = ready && snap!!.htpActive
            val supportsBatch4 = ready && snap!!.supportsBatch4
            val supportsStyleControl = ready && snap!!.supportsStyleControl
            val sampleRate = if (ready) snap!!.outputHz else 0
            val voices = if (ready) snap!!.voices else emptyList()

            val voicesArr = JSONArray()
            for (v in voices) {
                voicesArr.put(
                    JSONObject()
                        .put("id", v.voiceId)
                        .put("displayName", v.displayName)
                        .put("locale", v.languageTag)
                        .put("previewText", v.previewText)
                )
            }

            val presetsArr = JSONArray()
            val presets = listStylePresetsSafe()
            for (p in presets) {
                presetsArr.put(
                    JSONObject()
                        .put("id", p.id)
                        .put("displayName", p.displayName)
                        .put("controlPrompt", p.backing.effectiveDeliveryPrompt ?: "")
                        .put("description", p.description)
                        .put("isCustom", p.isCustom)
                )
            }

            val warmedArr = JSONArray()
            for (voiceId in snapshotWarmedVoices(currentGen)) {
                warmedArr.put(voiceId)
            }

            val supportedLanguagesArr = JSONArray()
            val supportedLanguages = if (ready) {
                snap!!.supportedLanguages
            } else {
                SupportedLanguagesCache.get(applicationContext)
            }
            for (code in supportedLanguages) {
                supportedLanguagesArr.put(code)
            }

            return JSONObject()
                .put("ok", ready)
                .put("apiVersion", API_VERSION)
                .put("engineGeneration", currentGen)
                .put("modelName", modelName)
                .put("htpActive", htpActive)
                .apply { if (ready) put("sampleRate", sampleRate) }
                .put("pcmEncoding", "pcm_s16le")
                .put("channels", EngineBridge.CHANNELS)
                .put("maxBatchItems", MAX_BATCH_ITEMS)
                .put("maxItemChars", MAX_ITEM_CHARS)
                .put("maxTotalChars", MAX_TOTAL_CHARS)
                .put("supportsBatchSynthesis", true)
                .put("supportsBatch4", supportsBatch4)
                .put("supportsStyleControl", supportsStyleControl)
                .put(
                    "alignmentCapabilities",
                    JSONObject()
                        .put("protocolVersion", 1)
                        .put("modes", JSONArray().put("pause").put(PackedAlignmentEncoder.MODE))
                        .put("encodings", JSONArray().put(PackedAlignmentEncoder.ENCODING))
                        .put("unit", "utf16")
                        .put("maxTokensPerItem", PackedAlignmentEncoder.MAX_TOKENS)
                        .put("maxPausesPerItem", PackedAlignmentEncoder.MAX_PAUSES)
                        .put("maxPackedInts", PackedAlignmentEncoder.MAX_PACKED_INTS),
                )
                .put("warmedVoices", warmedArr)
                .put("supportedLanguages", supportedLanguagesArr)
                .put("stylePresets", presetsArr)
                .put("voices", voicesArr)
                .put("defaultVoiceId", voices.resolveVoiceId(VoicePreferences.getDefaultVoiceId(applicationContext)))
                .put("error", error ?: JSONObject.NULL)
                .toString()
        }

        override fun warmupVoice(voiceId: String?, optionsJson: String?): Boolean {
            val callingUid = Binder.getCallingUid()
            val requested = voiceId?.trim().orEmpty()
            val currentSnap = EngineBridge.currentSnapshot()
            if (currentSnap?.isMusic == true) {
                return false
            }
            val currentGen = currentSnap?.generation ?: 0L
            if (requested.isNotEmpty() && isVoiceWarmedForGeneration(currentGen, requested)) {
                return true
            }

            val task = WarmupTask(requested)
            val prevWarmup: WarmupTask?
            synchronized(sessionLock) {
                val active = activeSession
                if (active != null && !active.cancelToken.isCancelled() && active.ownerUid != callingUid) {
                    return false
                }
                prevWarmup = activeWarmup
                activeWarmup = task
            }
            prevWarmup?.cancel()

            return try {
                engineExecutor.execute {
                    runWarmupTask(task)
                }
                true
            } catch (_: RejectedExecutionException) {
                synchronized(sessionLock) {
                    if (activeWarmup === task) activeWarmup = null
                }
                false
            }
        }

        override fun openBatchStream(
            requestJson: String?,
            pcmWritePipe: ParcelFileDescriptor?,
            callback: IBellbirdCallback?,
        ): IBellbirdSession? {
            if (callback == null || pcmWritePipe == null || requestJson.isNullOrBlank()) {
                closeQuietly(pcmWritePipe)
                safeCallback {
                    callback?.onSessionError(
                        "",
                        ERR_INVALID_REQUEST,
                        "Request JSON, output pipe, and callback are required",
                    )
                }
                return null
            }

            val callingUid = Binder.getCallingUid()
            val callerPkg = resolveCallerPackage(callingUid)

            val parsed = runCatching { JSONObject(requestJson) }.getOrNull()
            val sessionId = parsed?.optString("sessionId").orEmpty().trim()
            fun reject(code: Int, message: String): Nothing? {
                closeQuietly(pcmWritePipe)
                safeCallback { callback.onSessionError(sessionId, code, message) }
                return null
            }
            if (parsed == null) return reject(ERR_INVALID_REQUEST, "Malformed request JSON")
            if (!EngineBridge.isInitialized()) {
                EngineBridge.triggerAsyncInit(applicationContext)
                return reject(ERR_ENGINE_NOT_READY, "Wait for engine metadata before opening a stream")
            }
            val openSnap = EngineBridge.currentSnapshot()?.takeIf { it.outputHz > 0 }
                ?: return reject(ERR_ENGINE_NOT_READY, "Voice engine is reloading")
            if (openSnap.isMusic) {
                return reject(ERR_ENGINE_NOT_READY, "Loaded model is music-only and does not support TTS")
            }
            val currentSampleRate = openSnap.outputHz
            if (parsed.has("expectedSampleRate") && parsed.opt("expectedSampleRate") != currentSampleRate) {
                return reject(ERR_INVALID_REQUEST, "Output rate does not match expectedSampleRate")
            }
            val rawRequest = parseRawBatchRequest(parsed)
                ?: return reject(ERR_INVALID_REQUEST, "Invalid batch request")

            val knownPresets = listStylePresetsSafe().associate {
                it.id to it.toBatchStylePresetMeta()
            }
            val validated = when (
                val res = BatchStreamValidator.validate(
                    raw = rawRequest,
                    knownPresets = knownPresets,
                    extractSpokenText = { text -> spokenText(text) },
                )
            ) {
                is BatchValidationResult.Invalid -> {
                    Log.w(TAG, "Rejected ${rawRequest.sessionId} from $callerPkg: ${res.message}")
                    closeQuietly(pcmWritePipe)
                    safeCallback {
                        callback.onSessionError(rawRequest.sessionId, res.errorCode, res.message)
                    }
                    return null
                }
                is BatchValidationResult.Valid -> res.request
            }

            // Fast cross-UID check before linking DeathRecipient.
            synchronized(sessionLock) {
                val existing = activeSession
                if (existing != null && !existing.cancelToken.isCancelled() && existing.ownerUid != callingUid) {
                    Log.i(
                        TAG,
                        "Rejecting ${validated.sessionId} ($callerPkg): busy with uid=${existing.ownerUid}",
                    )
                    closeQuietly(pcmWritePipe)
                    safeCallback {
                        callback.onSessionError(
                            validated.sessionId,
                            ERR_BUSY,
                            "Engine is busy with another active client session",
                        )
                    }
                    return null
                }
            }

            val myGen = generation.incrementAndGet()
            val runway = PlaybackRunwayTracker(
                sampleRate = currentSampleRate,
            )
            val session = ActiveBatchSession(
                gen = myGen,
                ownerUid = callingUid,
                sessionId = validated.sessionId,
                pipe = pcmWritePipe,
                runway = runway,
                expectedGeneration = openSnap.generation,
                expectedSampleRate = currentSampleRate,
            )

            val cbBinder = callback.asBinder()
            val deathRecipient = IBinder.DeathRecipient {
                Log.i(TAG, "Client binder died ($callerPkg); cancelling session ${validated.sessionId}")
                session.cancel()
            }
            try {
                cbBinder.linkToDeath(deathRecipient, 0)
            } catch (e: DeadObjectException) {
                Log.w(TAG, "Client already dead before session start ($callerPkg)")
                closeQuietly(pcmWritePipe)
                return null
            } catch (e: RemoteException) {
                Log.w(TAG, "Failed to link DeathRecipient ($callerPkg): ${e.message}")
                closeQuietly(pcmWritePipe)
                return null
            }

            val previous: ActiveBatchSession?
            val priorWarmup: WarmupTask?
            synchronized(sessionLock) {
                val existing = activeSession
                if (existing != null && !existing.cancelToken.isCancelled() && existing.ownerUid != callingUid) {
                    unlinkDeathQuietly(cbBinder, deathRecipient)
                    closeQuietly(pcmWritePipe)
                    safeCallback {
                        callback.onSessionError(
                            validated.sessionId,
                            ERR_BUSY,
                            "Engine is busy with another active client session",
                        )
                    }
                    return null
                }
                previous = existing
                activeSession = session
                priorWarmup = activeWarmup
                activeWarmup = null
            }
            priorWarmup?.cancel()
            previous?.cancel()

            if (previous != null) {
                session.watchdogFuture = try {
                    teardownWatchdog.schedule({
                        if (session.startedRunning.compareAndSet(false, true)) {
                            Log.w(TAG, "Previous session teardown timed out for ${validated.sessionId}")
                            session.cancel()
                            unlinkDeathQuietly(cbBinder, deathRecipient)
                            closeQuietly(session.pipe)
                            synchronized(sessionLock) {
                                if (activeSession === session) {
                                    activeSession = null
                                }
                            }
                            safeCallback {
                                callback.onSessionError(
                                    validated.sessionId,
                                    ERR_BUSY,
                                    "Timed out waiting for previous session teardown",
                                )
                            }
                        }
                    }, TEARDOWN_TIMEOUT_MS, TimeUnit.MILLISECONDS)
                } catch (_: RejectedExecutionException) {
                    null
                }
            }

            try {
                engineExecutor.execute {
                    session.watchdogFuture?.cancel(false)
                    if (!session.startedRunning.compareAndSet(false, true)) {
                        return@execute
                    }
                    session.workerThread = Thread.currentThread()
                    try {
                        runBatchSession(
                            session = session,
                            request = validated,
                            callback = callback,
                            cbBinder = cbBinder,
                            deathRecipient = deathRecipient,
                        )
                    } finally {
                        session.workerThread = null
                        // Clear any stray interrupt flag left from cancellation before executor reuse.
                        Thread.interrupted()
                    }
                }
            } catch (e: RejectedExecutionException) {
                session.watchdogFuture?.cancel(false)
                unlinkDeathQuietly(cbBinder, deathRecipient)
                closeQuietly(pcmWritePipe)
                synchronized(sessionLock) {
                    if (activeSession === session) {
                        activeSession = null
                    }
                }
                safeCallback {
                    callback.onSessionError(
                        validated.sessionId,
                        ERR_INTERNAL,
                        "Engine executor unavailable",
                    )
                }
                return null
            }

            return session
        }
    }

    override fun onCreate() {
        super.onCreate()
        EngineBridge.triggerAsyncInit(applicationContext)
    }

    override fun onBind(intent: Intent?): IBinder = binder

    override fun onDestroy() {
        val current: ActiveBatchSession?
        val warmup: WarmupTask?
        synchronized(sessionLock) {
            current = activeSession
            activeSession = null
            warmup = activeWarmup
            activeWarmup = null
        }
        warmup?.cancel()
        current?.cancel()
        teardownWatchdog.shutdownNow()
        engineExecutor.shutdownNow()
        super.onDestroy()
    }

    private fun parseRawBatchRequest(parsed: JSONObject): RawBatchRequest? {
        val sessionId = parsed.optString("sessionId", "").trim()
            .ifEmpty { "s_${System.nanoTime()}" }
        val voiceId = parsed.optString("voiceId", "").trim()
        val speechRate = if (!parsed.has("speechRate") || parsed.isNull("speechRate")) {
            1.0
        } else {
            try {
                parsed.getDouble("speechRate")
            } catch (_: Exception) {
                Double.NaN
            }
        }
        val stylePresetId = parsed.optString("stylePresetId", "").trim()
        val controlPrompt = parsed.optString("controlPrompt", "").trim()
        fun JSONObject.optionalPause(key: String): Int? {
            val value = opt(key) as? Number ?: return null
            if (value !is Int && value !is Long) return null
            return value.toLong().coerceIn(0L, BatchStreamLimits.MAX_INTER_ITEM_PAUSE_MS.toLong()).toInt()
        }
        val interItemPauseMs = parsed.optLong("interItemPauseMs", 0L)
        val detectPauses = parsed.optBoolean("detectPauses", false)
        val batchMode = parsed.optString("batchMode", "").trim()
            .ifEmpty { parsed.optString("priority", "").trim() }
        val legacyPreferBatch4 = if (parsed.has("preferBatch4") && !parsed.isNull("preferBatch4")) {
            parsed.optBoolean("preferBatch4", true)
        } else {
            null
        }
        val warmupVoiceFirst = if (parsed.has("warmupVoiceFirst") && !parsed.isNull("warmupVoiceFirst")) {
            parsed.optBoolean("warmupVoiceFirst", true)
        } else {
            parsed.optBoolean("lockVoiceFirst", true)
        }

        val itemsJson = parsed.optJSONArray("items") ?: return null
        val items = ArrayList<RawBatchItem>(itemsJson.length())
        for (i in 0 until itemsJson.length()) {
            val obj = itemsJson.optJSONObject(i) ?: return null
            val uttId = if (obj.has("id") && !obj.isNull("id")) {
                obj.optInt("id", i + 1)
            } else {
                obj.optInt("utteranceId", i + 1)
            }
            val token = obj.optString("token", "")
                .ifEmpty {
                    val rawId = obj.opt("id")
                    if (rawId is String) rawId else ""
                }
            val text = obj.optString("text", "")
            val style = obj.optString("style", "")
            items.add(RawBatchItem(uttId, token, text, style, obj.optionalPause("pauseAfterMs")))
        }

        return RawBatchRequest(
            sessionId = sessionId,
            voiceId = voiceId,
            speechRate = speechRate,
            stylePresetId = stylePresetId,
            controlPrompt = controlPrompt,
            interItemPauseMs = interItemPauseMs,
            detectPauses = detectPauses,
            batchMode = batchMode,
            legacyPreferBatch4 = legacyPreferBatch4,
            warmupVoiceFirst = warmupVoiceFirst,
            items = items,
            leadingPauseMs = parsed.optionalPause("leadingPauseMs"),
            alignmentMode = parsed.opt("alignmentMode") as? String,
            alignmentEncoding = parsed.opt("alignmentEncoding") as? String,
            alignmentPolicy = parsed.opt("alignmentPolicy") as? String,
        )
    }

    private fun runWarmupTask(task: WarmupTask) {
        var taskGeneration = 0L
        try {
            if (task.cancelToken.isCancelled()) return
            EngineBridge.installBreadcrumb(applicationContext)
            if (EngineBridge.isCrashLoopDeferred() || !EngineBridge.ensureInitialized(applicationContext)) return
            if (task.cancelToken.isCancelled()) return
            val startSnap = EngineBridge.currentSnapshot()?.takeIf { it.outputHz > 0 && !it.isMusic } ?: return
            taskGeneration = startSnap.generation
            val resolvedVoice = startSnap.voices.resolveVoiceId(
                VoicePreferences.getDefaultVoiceId(applicationContext),
                task.voiceId,
            )
            warmupVoiceInternal(resolvedVoice, task.cancelToken, startSnap)
        } catch (t: Throwable) {
            Diagnostics.recordInitThrowable(t)
            Log.w(TAG, "Warmup task error: ${t.javaClass.simpleName}")
        } finally {
            runCatching {
                if (taskGeneration > 0L) {
                    EngineBridge.refreshRuntimeCapabilities(expectedGeneration = taskGeneration)
                }
            }
            synchronized(sessionLock) {
                if (activeWarmup === task) {
                    activeWarmup = null
                }
            }
        }
    }

    private fun runBatchSession(
        session: ActiveBatchSession,
        request: ValidatedBatchRequest,
        callback: IBellbirdCallback,
        cbBinder: IBinder,
        deathRecipient: IBinder.DeathRecipient,
    ) {
        var wakeLock: PowerManager.WakeLock? = null
        var sessionGeneration = 0L
        val statusBuf = IntArray(1)
        val metaBuf = IntArray(2)
        val batchMetaBuf = IntArray(4)

        // Recheck on each stream and at publication in case the screen turned off mid-wave.
        fun alignmentAllowed() = request.enablesAlignment {
            runCatching { getSystemService(PowerManager::class.java)?.isInteractive == true }.getOrDefault(false)
        }

        try {
            if (isSessionStopped(session)) return
            wakeLock = createWakeLock()
            renewWakeLock(wakeLock)

            EngineBridge.installBreadcrumb(applicationContext)
            if (EngineBridge.isCrashLoopDeferred() || !EngineBridge.ensureInitialized(applicationContext)) {
                safeCallback {
                    callback.onSessionError(
                        session.sessionId,
                        ERR_ENGINE_NOT_READY,
                        "Voice engine is not initialized",
                    )
                }
                return
            }
            if (isSessionStopped(session)) return
            val activeSnap = EngineBridge.currentSnapshot()?.takeIf { it.outputHz > 0 }
            if (activeSnap == null ||
                activeSnap.isMusic ||
                (session.expectedGeneration > 0L && activeSnap.generation != session.expectedGeneration) ||
                (session.expectedSampleRate > 0 && activeSnap.outputHz != session.expectedSampleRate)
            ) {
                safeCallback {
                    callback.onSessionError(
                        session.sessionId,
                        ERR_ENGINE_NOT_READY,
                        if (activeSnap?.isMusic == true) {
                            "Loaded model is music-only and does not support TTS"
                        } else {
                            "Engine reloaded before session started"
                        },
                    )
                }
                return
            }
            sessionGeneration = activeSnap.generation
            val sessionOutputHz = activeSnap.outputHz
            val sessionChunkBytes = activeSnap.chunkBytes
            val directBuf = ByteBuffer.allocateDirect(sessionChunkBytes)
            val pcmBytes = ByteArray(sessionChunkBytes)

            val resolvedVoice = activeSnap.voices.resolveVoiceId(
                VoicePreferences.getDefaultVoiceId(applicationContext),
                request.voiceId,
            )
            val resolvedItems = BatchStreamValidator.suppressBakedDesignedPrompts(
                items = request.items,
                resolvedVoiceId = resolvedVoice,
                knownPresets = listStylePresetsSafe().map { it.toBatchStylePresetMeta() },
            )
            // Note: `request.warmupVoiceFirst` is preserved in the parsed AIDL v1 payload for
            // backward compatibility, but is a no-op here because the Rust engine deterministically
            // anchors & persists built-in voices before sentence #0 (and custom voices load from
            // `.bbvoice` at init), so batch streaming never needs a throwaway warmup sentence.
            if (hasPersistedVoiceAnchor(EngineBridge.voicesDirectory(applicationContext), resolvedVoice)) {
                markVoiceWarmedIfGenerationMatches(sessionGeneration, resolvedVoice)
            }
            if (isSessionStopped(session)) return

            safeCallback {
                callback.onSessionStarted(
                    session.sessionId,
                    sessionOutputHz,
                    EngineBridge.CHANNELS,
                )
            }

            val batchMode = request.batchMode.forVoice(resolvedVoice)
            val supportsStyle = activeSnap.supportsStyleControl

            val writer = SlicePcmWriter(
                request, ParcelFileDescriptor.AutoCloseOutputStream(session.pipe), session.runway, sessionOutputHz,
            )
            writer.stream(
                isStopped = { isSessionStopped(session) },
                onError = { code, error ->
                    safeCallback {
                        callback.onSessionError(session.sessionId, code, error.message ?: "PCM pipe failed")
                    }
                },
                onCompleted = { samples ->
                    EngineBridge.refreshRuntimeCapabilities(expectedGeneration = sessionGeneration)
                    if (samples > 0L &&
                        hasPersistedVoiceAnchor(EngineBridge.voicesDirectory(applicationContext), resolvedVoice)
                    ) {
                        markVoiceWarmedIfGenerationMatches(sessionGeneration, resolvedVoice)
                    }
                    safeCallback { callback.onSessionCompleted(session.sessionId, samples) }
                },
            ) {
                var itemIdx = 0
                while (itemIdx < resolvedItems.size) {
                    if (isSessionStopped(session)) return
                    if (EngineBridge.currentSnapshot()?.generation != sessionGeneration) {
                        safeCallback {
                            callback.onSessionError(
                                session.sessionId,
                                ERR_ENGINE_NOT_READY,
                                "Engine reloaded during batch session",
                            )
                        }
                        return
                    }
                    renewWakeLock(wakeLock)

                    val currentItem = resolvedItems[itemIdx]
                    if (currentItem.spokenText.isEmpty()) {
                        val startSample = writer.totalSamplesWritten
                        safeCallback {
                            callback.onUtteranceStarted(
                                session.sessionId,
                                currentItem.utteranceId,
                                currentItem.token,
                                startSample,
                            )
                            callback.onUtteranceMapped(
                                session.sessionId,
                                currentItem.utteranceId,
                                currentItem.token,
                                startSample,
                                0L,
                                IntArray(0),
                            )
                        }
                        itemIdx++
                        continue
                    }

                    // Refresh live capabilities before choosing each wave path so mid-session
                    // B4 poison/fallback on the same generation cleanly routes to single-item.
                    val waveSnap = EngineBridge.refreshRuntimeCapabilities(expectedGeneration = sessionGeneration)
                    val dispatchPlan = selectWaveDispatchPlan(
                        refreshedSnap = waveSnap,
                        expectedGeneration = sessionGeneration,
                        planBatchRange = { BatchStreamValidator.planStreamRange(resolvedItems, itemIdx, batchMode) },
                    )
                    if (dispatchPlan is WaveDispatchPlan.GenerationChanged) {
                        safeCallback {
                            callback.onSessionError(
                                session.sessionId,
                                ERR_ENGINE_NOT_READY,
                                "Engine reloaded during batch session",
                            )
                        }
                        return
                    }
                    if (dispatchPlan is WaveDispatchPlan.Batch) {
                        val waveRange = dispatchPlan.range
                        val waveStart = waveRange.first
                        val waveEndExclusive = waveRange.last + 1
                        val waveItems = resolvedItems.subList(waveStart, waveEndExclusive)
                        val waveTexts = Array(waveItems.size) { i -> waveItems[i].spokenText }
                        val waveControl = if (supportsStyle) waveItems[0].effectiveControl else null
                        val waveRate = resolveEffectiveSpeechRate(
                            request.speechRate,
                            supportsStyle,
                            BatchStreamLimits.MAX_SPEECH_RATE,
                        )

                        Log.i(
                            TAG,
                            "Streaming ${session.sessionId} range [$waveStart..${waveEndExclusive - 1}] mode=$batchMode " +
                                "(runway=${"%.1f".format(session.runway.bufferedSeconds())}s)",
                        )

                        var fallbackToSingle = false
                        var generationChangedAfterPermit = false
                        PlaybackAdmission.npu.withPermit(
                            enabled = waveSnap?.htpActive == true,
                            cancelled = { isSessionStopped(session) },
                            onTimeout = {
                                if (!isSessionStopped(session)) {
                                    safeCallback {
                                        callback.onSessionError(
                                            session.sessionId,
                                            ERR_BUSY,
                                            "Engine busy waiting for NPU permit",
                                        )
                                    }
                                }
                            },
                        ) {
                            // Re-confirm live B4 support and generation after waiting on the NPU permit.
                            val postPermitSnap = EngineBridge.refreshRuntimeCapabilities(expectedGeneration = sessionGeneration)
                            when (selectWaveDispatchPlan(postPermitSnap, sessionGeneration) { waveRange }) {
                                WaveDispatchPlan.GenerationChanged -> {
                                    generationChangedAfterPermit = true
                                    return@withPermit
                                }
                                WaveDispatchPlan.Single -> {
                                    fallbackToSingle = true
                                    return@withPermit
                                }
                                is WaveDispatchPlan.Batch -> Unit
                            }
                            val rawToken = EngineBridge.nativeCancelTokenNew()
                            session.cancelToken.useStream(
                                token = rawToken,
                                open = {
                                    if (isSessionStopped(session)) {
                                        statusBuf[0] = EngineBridge.STATUS_ERR_CANCELLED
                                        0L
                                    } else {
                                        EngineBridge.openSynthesizeBatchStream(
                                            waveTexts,
                                            resolvedVoice,
                                            waveRate,
                                            waveControl,
                                            rawToken,
                                            statusBuf,
                                            expectedGeneration = sessionGeneration,
                                        )
                                    }
                                },
                                free = EngineBridge::nativeBatchStreamFree,
                            ) { batchHandle ->
                                val startedFlags = BooleanArray(waveItems.size)
                                val mappedFlags = BooleanArray(waveItems.size)
                                val uttStartSamples = LongArray(waveItems.size)
                                val uttSampleCounts = LongArray(waveItems.size)
                                val scanners = if (request.detectPauses) {
                                    Array(waveItems.size) { RmsPauseScanner(sessionOutputHz) }
                                } else {
                                    null
                                }

                                fun ensureStarted(localIdx: Int) {
                                    if (localIdx !in waveItems.indices || startedFlags[localIdx]) return
                                    startedFlags[localIdx] = true
                                    uttStartSamples[localIdx] = writer.totalSamplesWritten
                                    val item = waveItems[localIdx]
                                    safeCallback {
                                        callback.onUtteranceStarted(
                                            session.sessionId,
                                            item.utteranceId,
                                            item.token,
                                            uttStartSamples[localIdx],
                                        )
                                    }
                                }

                                fun finishMapped(localIdx: Int, tokens: IntArray? = null) {
                                    if (localIdx !in waveItems.indices || mappedFlags[localIdx]) return
                                    ensureStarted(localIdx)
                                    mappedFlags[localIdx] = true
                                    val item = waveItems[localIdx]
                                    val samples = uttSampleCounts[localIdx]
                                    val pauses = scanners?.get(localIdx)?.finish() ?: IntArray(0)
                                    val payload = PackedAlignmentEncoder.encode(pauses, tokens, item.rawText.length, samples, sessionOutputHz)
                                    safeCallback {
                                        callback.onUtteranceMapped(
                                            session.sessionId,
                                            item.utteranceId,
                                            item.token,
                                            uttStartSamples[localIdx],
                                            samples,
                                            payload,
                                        )
                                    }
                                    writer.afterMapped(waveStart + localIdx, samples)
                                }

                                if (statusBuf[0] == EngineBridge.STATUS_ERR_CANCELLED || isSessionStopped(session)) {
                                    return
                                }
                                if (batchHandle == 0L || statusBuf[0] != EngineBridge.STATUS_OK) {
                                    safeCallback {
                                        callback.onSessionError(
                                            session.sessionId,
                                            ERR_SYNTHESIS_FAILED,
                                            "Batch synthesis failed (native status ${statusBuf[0]})",
                                        )
                                    }
                                    return
                                }

                                val aligned = alignmentAllowed() && runCatching {
                                    EngineBridge.nativeBatchStreamEnableAlignment(
                                        batchHandle,
                                        Array(waveItems.size) { waveItems[it].rawText },
                                        IntArray(waveItems.size) { waveItems[it].leadingTrimUtf16 },
                                    ) == EngineBridge.STATUS_OK
                                }.getOrDefault(false)

                                while (!isSessionStopped(session)) {
                                    val readStatus = EngineBridge.nativeBatchReadPcmInto(
                                        batchHandle,
                                        directBuf,
                                        batchMetaBuf,
                                        if (batchMode == BatchMode.AUTO) session.runway.bufferedSeconds() else -1.0,
                                    )
                                    if (readStatus == EngineBridge.STATUS_ERR_CANCELLED || isSessionStopped(session)) {
                                        return
                                    }
                                    if (readStatus != EngineBridge.STATUS_OK) {
                                        safeCallback {
                                            callback.onSessionError(
                                                session.sessionId,
                                                ERR_STREAM_READ_FAILED,
                                                "Batch PCM read failed (native status $readStatus)",
                                            )
                                        }
                                        return
                                    }

                                    val bytesWritten = batchMetaBuf[0]
                                    val localIdx = batchMetaBuf[1]
                                    val sentenceDone = batchMetaBuf[2] != 0
                                    val isFinal = batchMetaBuf[3] != 0

                                    // A bare isFinal marker has a dummy owner 0.
                                    if (localIdx in waveItems.indices && !mappedFlags[localIdx]) {
                                        if (bytesWritten > 0) {
                                            if (!startedFlags[localIdx]) writer.beforeFirstPcm()
                                            ensureStarted(localIdx)
                                            directBuf.position(0)
                                            directBuf.get(pcmBytes, 0, bytesWritten)
                                            scanners?.get(localIdx)?.feed(pcmBytes, 0, bytesWritten)
                                            writer.write(pcmBytes, bytesWritten)
                                            uttSampleCounts[localIdx] += bytesWritten / FRAME_BYTES
                                        } else if (!request.hasExplicitPausePolicy && !isFinal) {
                                            ensureStarted(localIdx)
                                        }
                                        if (sentenceDone) {
                                            val tokens = if (aligned && uttSampleCounts[localIdx] > 0 && alignmentAllowed()) {
                                                runCatching {
                                                    EngineBridge.nativeBatchStreamTakeAlignmentTokens(
                                                        batchHandle, localIdx, PackedAlignmentEncoder.MAX_TOKEN_INTS,
                                                    )
                                                }.getOrNull()
                                            } else null
                                            if (isSessionStopped(session)) return
                                            finishMapped(localIdx, tokens)
                                        }
                                    }

                                    if (isFinal) {
                                        for (k in waveItems.indices) {
                                            finishMapped(k)
                                        }
                                        break
                                    }
                                }
                                Unit
                            }
                        } ?: return

                        if (generationChangedAfterPermit) {
                            safeCallback {
                                callback.onSessionError(
                                    session.sessionId,
                                    ERR_ENGINE_NOT_READY,
                                    "Engine reloaded during batch session",
                                )
                            }
                            return
                        }
                        if (!fallbackToSingle) {
                            itemIdx = waveEndExclusive
                            continue
                        }
                    }

                    // Low-latency B=1 single-item path (initial runway builder, low_latency mode, or style boundary).
                    val itemControl = if (supportsStyle) currentItem.effectiveControl else null
                    val itemRate = resolveEffectiveSpeechRate(
                        request.speechRate,
                        supportsStyle,
                        BatchStreamLimits.MAX_SPEECH_RATE,
                    )
                    var uttStartSample = -1L
                    fun startSingle() {
                        uttStartSample = writer.totalSamplesWritten
                        safeCallback {
                            callback.onUtteranceStarted(
                                session.sessionId,
                                currentItem.utteranceId,
                                currentItem.token,
                                uttStartSample,
                            )
                        }
                    }

                    var uttSamples = 0L
                    val scanner = if (request.detectPauses) RmsPauseScanner(sessionOutputHz) else null

                    val measurement = Diagnostics.streams.begin(Route.AIDL_SINGLE, sessionOutputHz)
                    var enteredPermit = false
                    var permitTimedOut = false
                    val payload = PlaybackAdmission.npu.withPermit(
                        enabled = EngineBridge.isHtpActiveIfInitialized(),
                        cancelled = { isSessionStopped(session) },
                        onTimeout = {
                            permitTimedOut = true
                            measurement.outcome = Outcome.OPEN_FAILED
                            measurement.finish(false)
                            if (!isSessionStopped(session)) {
                                safeCallback {
                                    callback.onSessionError(
                                        session.sessionId,
                                        ERR_BUSY,
                                        "Engine busy waiting for NPU permit",
                                    )
                                }
                            }
                        },
                    ) {
                        enteredPermit = true
                        val rawToken = EngineBridge.nativeCancelTokenNew()
                        session.cancelToken.useStream(
                            token = rawToken,
                            open = {
                                if (isSessionStopped(session)) {
                                    statusBuf[0] = EngineBridge.STATUS_ERR_CANCELLED
                                    0L
                                } else if (itemControl != null) {
                                    EngineBridge.openSynthesizeStreamWithControl(
                                        currentItem.spokenText,
                                        resolvedVoice,
                                        itemRate,
                                        itemControl,
                                        rawToken,
                                        statusBuf,
                                        expectedGeneration = sessionGeneration,
                                    )
                                } else {
                                    EngineBridge.openSynthesizeStream(
                                        currentItem.spokenText,
                                        resolvedVoice,
                                        itemRate,
                                        rawToken,
                                        statusBuf,
                                        expectedGeneration = sessionGeneration,
                                    )
                                }
                            },
                            free = { handle ->
                                try {
                                    measurement.capture(handle)
                                } finally {
                                    EngineBridge.nativeStreamFree(handle)
                                }
                            },
                            onFinish = { measurement.finish(isSessionStopped(session)) },
                        ) { streamHandle ->
                            if (statusBuf[0] == EngineBridge.STATUS_ERR_CANCELLED || isSessionStopped(session)) {
                                measurement.outcome = Outcome.CANCELLED
                                return
                            }
                            if (streamHandle == 0L || statusBuf[0] != EngineBridge.STATUS_OK) {
                                safeCallback {
                                    callback.onSessionError(
                                        session.sessionId,
                                        ERR_SYNTHESIS_FAILED,
                                        "Synthesis failed (native status ${statusBuf[0]})",
                                    )
                                }
                                return
                            }

                            measurement.outcome = Outcome.READ_FAILED
                            val aligned = alignmentAllowed() && runCatching {
                                EngineBridge.nativeStreamEnableAlignment(
                                    streamHandle, currentItem.rawText, currentItem.leadingTrimUtf16,
                                ) == EngineBridge.STATUS_OK
                            }.getOrDefault(false)

                            while (!isSessionStopped(session)) {
                                val readStatus = EngineBridge.nativeReadPcmInto(streamHandle, directBuf, metaBuf)
                                if (readStatus == EngineBridge.STATUS_ERR_CANCELLED || isSessionStopped(session)) {
                                    measurement.outcome = Outcome.CANCELLED
                                    return
                                }
                                if (readStatus != EngineBridge.STATUS_OK) {
                                    safeCallback {
                                        callback.onSessionError(
                                            session.sessionId,
                                            ERR_STREAM_READ_FAILED,
                                            "PCM read failed (native status $readStatus)",
                                        )
                                    }
                                    return
                                }

                                val bytesWritten = metaBuf[0]
                                val isFinal = metaBuf[1] != 0
                                if (bytesWritten > 0) {
                                    if (uttStartSample < 0L) {
                                        writer.beforeFirstPcm()
                                        startSingle()
                                    }
                                    directBuf.position(0)
                                    directBuf.get(pcmBytes, 0, bytesWritten)
                                    measurement.add(pcmBytes, bytesWritten)
                                    scanner?.feed(pcmBytes, 0, bytesWritten)
                                    writer.write(pcmBytes, bytesWritten)
                                    uttSamples += bytesWritten / FRAME_BYTES
                                }
                                if (isFinal) break
                            }
                            if (isSessionStopped(session)) {
                                measurement.outcome = Outcome.CANCELLED
                                return
                            }
                            measurement.outcome = Outcome.DONE
                            val tokens = if (aligned && uttSamples > 0 && alignmentAllowed()) {
                                runCatching {
                                    EngineBridge.nativeStreamTakeAlignmentTokens(
                                        streamHandle, PackedAlignmentEncoder.MAX_TOKEN_INTS,
                                    )
                                }.getOrNull()
                            } else null
                            val pauses = scanner?.finish() ?: IntArray(0)
                            PackedAlignmentEncoder.encode(pauses, tokens, currentItem.rawText.length, uttSamples, sessionOutputHz)
                        }
                    } ?: run {
                        if (!enteredPermit && !permitTimedOut) {
                            measurement.outcome = Outcome.CANCELLED
                            measurement.finish(true)
                        }
                        return
                    }

                    if (isSessionStopped(session)) return

                    if (uttStartSample < 0L) startSingle() // zero-frame synthesis
                    safeCallback {
                        callback.onUtteranceMapped(
                            session.sessionId,
                            currentItem.utteranceId,
                            currentItem.token,
                            uttStartSample,
                            uttSamples,
                            payload,
                        )
                    }
                    writer.afterMapped(itemIdx, uttSamples)
                    itemIdx++
                }
            }
        } catch (e: Exception) {
            if (!isSessionStopped(session)) {
                Log.w(TAG, "Batch stream error (${session.sessionId}): ${e.message}")
                safeCallback {
                    callback.onSessionError(
                        session.sessionId,
                        ERR_INTERNAL,
                        e.message ?: "Internal stream error",
                    )
                }
            }
        } finally {
            runCatching {
                if (sessionGeneration > 0L) {
                    EngineBridge.refreshRuntimeCapabilities(expectedGeneration = sessionGeneration)
                }
            }
            unlinkDeathQuietly(cbBinder, deathRecipient)
            closeQuietly(session.pipe)
            synchronized(sessionLock) {
                if (activeSession === session) {
                    activeSession = null
                }
            }
            releaseWakeLock(wakeLock)
        }
    }

    /**
     * Ensures [voiceId] has an active canonical anchor in the Rust engine.
     *
     * Fast path (0ms): if [voiceId] is already marked warmed or has a persisted `.bbvoice` anchor
     * on disk (loaded into Rust at `set_voices_dir`), skips redundant synthesis immediately.
     * Cold first-ever path: triggers a minimal single-character synthesis so Rust's
     * `ensure_builtin_prompt_locked` deterministically generates, caches, and persists the voice's
     * canonical anchor without vocoding a full throwaway paragraph.
     */
    private fun warmupVoiceInternal(
        voiceId: String,
        cancelToken: SafeCancelToken,
        taskSnap: EngineSnapshot,
    ): Boolean {
        val taskStartGen = taskSnap.generation
        if (isVoiceWarmedForGeneration(taskStartGen, voiceId)) return true
        if (cancelToken.isCancelled()) return false
        if (hasPersistedVoiceAnchor(EngineBridge.voicesDirectory(applicationContext), voiceId)) {
            markVoiceWarmedIfGenerationMatches(taskStartGen, voiceId)
            Log.i(TAG, "Voice already anchored on disk; skipping redundant warmup for voice=$voiceId")
            return true
        }

        val completed = PlaybackAdmission.npu.withPermit(
            enabled = EngineBridge.isHtpActiveIfInitialized(),
            cancelled = cancelToken::isCancelled,
            onTimeout = {
                Log.w(TAG, "Voice warmup waiting for NPU permit timed out for voice=$voiceId")
            },
        ) {
            try {
                val statusBuf = IntArray(1)
                val metaBuf = IntArray(2)
                val directBuf = ByteBuffer.allocateDirect(taskSnap.chunkBytes)
                val rawToken = EngineBridge.nativeCancelTokenNew()
                cancelToken.useStream(
                    token = rawToken,
                    open = {
                        EngineBridge.openSynthesizeStream(
                            WARMUP_ANCHOR_TRIGGER_TEXT,
                            voiceId,
                            1.0f,
                            rawToken,
                            statusBuf,
                            expectedGeneration = taskStartGen,
                        )
                    },
                    free = EngineBridge::nativeStreamFree,
                ) { streamHandle ->
                    if (streamHandle == 0L || statusBuf[0] != EngineBridge.STATUS_OK) {
                        return@useStream false
                    }
                    while (!cancelToken.isCancelled()) {
                        val readStatus = EngineBridge.nativeReadPcmInto(streamHandle, directBuf, metaBuf)
                        if (readStatus != EngineBridge.STATUS_OK) {
                            return@useStream false
                        }
                        if (metaBuf[1] != 0) {
                            markVoiceWarmedIfGenerationMatches(taskStartGen, voiceId)
                            Log.i(TAG, "Anchored canonical built-in voice on cold start for voice=$voiceId")
                            return@useStream true
                        }
                    }
                    false
                } ?: false
            } catch (e: Exception) {
                Log.w(TAG, "Voice warmup failed: ${e.message}")
                false
            } finally {
                runCatching {
                    EngineBridge.refreshRuntimeCapabilities(expectedGeneration = taskStartGen)
                }
            }
        }
        return completed == true
    }

    private fun isSessionStopped(session: ActiveBatchSession): Boolean =
        session.cancelToken.isCancelled() || generation.get() != session.gen

    private fun listStylePresetsSafe(): List<StylePresetEntry> = try {
        VoicePreferences.listAllStylePresets(
            applicationContext,
            EngineBridge.listBuiltinStylePresets(),
        )
    } catch (_: Exception) {
        emptyList()
    }

    private fun resolveCallerPackage(callingUid: Int): String = try {
        packageManager.getPackagesForUid(callingUid)?.firstOrNull() ?: "uid=$callingUid"
    } catch (_: Exception) {
        "uid=$callingUid"
    }

    private fun createWakeLock(): PowerManager.WakeLock? = try {
        val pm = getSystemService(Context.POWER_SERVICE) as? PowerManager
        pm?.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "Bellbird:AidlBatchStream")?.apply {
            setReferenceCounted(false)
        }
    } catch (_: Exception) {
        null
    }

    private fun renewWakeLock(wakeLock: PowerManager.WakeLock?) {
        try {
            wakeLock?.acquire(WAVE_WAKE_LOCK_TIMEOUT_MS)
        } catch (_: Exception) {
        }
    }

    private fun releaseWakeLock(wakeLock: PowerManager.WakeLock?) {
        try {
            if (wakeLock?.isHeld == true) wakeLock.release()
        } catch (_: Exception) {
        }
    }

    private fun closeQuietly(pfd: ParcelFileDescriptor?) {
        try {
            pfd?.close()
        } catch (_: Exception) {
        }
    }

    private fun unlinkDeathQuietly(binder: IBinder, recipient: IBinder.DeathRecipient) {
        try {
            binder.unlinkToDeath(recipient, 0)
        } catch (_: Exception) {
        }
    }

    private inline fun safeCallback(block: () -> Unit) {
        try {
            block()
        } catch (_: Exception) {
            // Client process may have unbound or died; ignore safely.
        }
    }
}
