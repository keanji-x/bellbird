package io.bellbird.tts.music

import android.content.Context
import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioTrack
import android.os.Build
import android.os.Handler
import android.os.Looper
import android.os.PowerManager
import android.os.SystemClock
import android.util.Log
import io.bellbird.tts.EngineBridge
import io.bellbird.tts.MusicPlaybackService
import io.bellbird.tts.engine.PlaybackAdmission
import java.io.ByteArrayOutputStream
import java.io.File
import java.nio.ByteBuffer
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.RejectedExecutionException
import java.util.concurrent.ScheduledFuture
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong

/** 48 kHz Stereo `AudioTrack` player with serialized generation, prebuffering, 2 s equal-power crossfade, and 30 s ring buffer. */
internal class StereoMusicPlayer(
    private val appContext: Context,
    private val emitEvent: (Map<String, Any?>) -> Unit,
) : MusicMediaCallback {
    private val mainHandler = Handler(Looper.getMainLooper())
    private val favorites = MusicFavoritesStore(File(appContext.filesDir, "music_favorites"))
    private val rolling = RollingStereoPcmBuffer()
    private val genExecutor = Executors.newSingleThreadExecutor { Thread(it, "BellbirdMusicGen").apply { isDaemon = true } }
    private val prebufferExecutor = Executors.newSingleThreadExecutor { Thread(it, "BellbirdMusicPrebuf").apply { isDaemon = true } }
    private val playExecutor = Executors.newSingleThreadExecutor { Thread(it, "BellbirdMusicPlay").apply { isDaemon = true } }
    private val pollExecutor = Executors.newSingleThreadScheduledExecutor { Thread(it, "BellbirdMusicPoll").apply { isDaemon = true } }

    private val genGuard = MusicGenerationGuard()
    private val producerGen = AtomicLong(0L)
    private val prebufferNpuHandoff = PrebufferNpuHandoff()
    private val pauseSignal = PauseCrossfadeSignal()
    private val thermalGate = MusicPrebufferThermalGate()
    private val activeToken = NativeCancelTokenSlot(EngineBridge::nativeCancel, EngineBridge::nativeCancelTokenFree)
    private val prebufferToken = NativeCancelTokenSlot(EngineBridge::nativeCancel, EngineBridge::nativeCancelTokenFree)
    private val activeStream = ActiveStreamSlot(EngineBridge::nativeMusicStreamFree)
    private val prebufferStreamSlot = ActiveStreamSlot(EngineBridge::nativeMusicStreamFree)
    private val activePlayLoop = AtomicBoolean(false)
    private val destroyed = AtomicBoolean(false)
    private val remoteActionSeq = AtomicLong(0L)
    private var snapshotSeq: Long = 0L
    @Volatile private var lastDispatchedStateSeq: Long = 0L
    @Volatile private var lastServiceDispatchedStateSeq: Long = 0L
    private val stateLock = Any()
    private val warmupCoord = MusicWarmupCoordinator(stateLock)
    private var powerManager: PowerManager? = null
    private var thermalListener: Any? = null
    private var lastServiceSyncMs: Long = 0L
    private var lastServiceState: String = ""
    private var lastServiceSegment: String = ""

    init {
        MusicMediaHost.register(this)
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            runCatching {
                val pm = appContext.getSystemService(PowerManager::class.java)
                if (pm != null) {
                    powerManager = pm
                    val initialStatus = pm.currentThermalStatus
                    thermalGate.updateStatus(initialStatus)
                    val listener = PowerManager.OnThermalStatusChangedListener { status ->
                        handleThermalStatusChanged(status)
                    }
                    pm.addThermalStatusListener(listener)
                    thermalListener = listener
                }
            }
        }
    }

    private fun submitSafe(executor: ExecutorService, block: () -> Unit): Boolean =
        synchronized(stateLock) { submitIfNotDestroyed(destroyed, executor, block) }

    @Volatile private var state: String = "idle"
    @Volatile private var stage: String = "done"
    @Volatile private var stageCurrent: Long = 0L
    @Volatile private var stageTotal: Long = 0L
    @Volatile private var positionMs: Long = 0L
    @Volatile private var durationMs: Long = 0L
    @Volatile private var amplitude: Double = 0.0
    @Volatile private var activeSegmentId: String = ""
    @Volatile private var activePresetId: String = ""
    @Volatile private var activeSeed: Long = 0L
    @Volatile private var bufferedNext: BufferedMusicSegment? = null
    @Volatile private var prebufferInFlight: Boolean = false
    @Volatile private var activePrebufferSegmentId: String = ""
    @Volatile private var prebufferStage: String = ""
    @Volatile private var prebufferStageCurrent: Long = 0L
    @Volatile private var prebufferStageTotal: Long = 0L
    @Volatile private var activePrebufferTask: PrebufferTaskState? = null

    private fun resetPrebufferProgressLocked() {
        prebufferStage = ""
        prebufferStageCurrent = 0L
        prebufferStageTotal = 0L
    }

    private fun clearPrebufferLocked(clearBufferedNext: Boolean = true) {
        activePrebufferTask = null
        prebufferInFlight = false
        activePrebufferSegmentId = ""
        resetPrebufferProgressLocked()
        if (clearBufferedNext) {
            bufferedNext = null
            bufferingPaused = false
        }
    }
    @Volatile private var bufferingPaused: Boolean = false
    @Volatile private var launchingBufferedNext: Boolean = false
    @Volatile private var npuReleased: Boolean = false
    @Volatile private var lastError: String? = null
    @Volatile private var currentTrack: AudioTrack? = null
    @Volatile private var activeStreamingSeg: StreamingMusicSegment? = null
    private var explicitlyStopped: Boolean = false
    private var playLoopExiting: Boolean = false

    /** P1-6 / R2 P1-4 / R3 P1-1: Atomically verify playback generation, optional producer generation,
     *  and optional streaming segment identity under `stateLock` before transitioning to `error`
     *  and cancelling tokens/prebuffers so late A producers can never abort B or C. */
    private fun abortPlaybackFailure(
        myPlayGen: Long,
        errorCode: String,
        streaming: StreamingMusicSegment? = null,
        expectedProducerGen: Long? = null,
        requireStreamingMatch: Boolean = false,
    ) {
        val (errorGen, cancelledPrebuf) = synchronized(stateLock) {
            if (destroyed.get() ||
                !genGuard.isPlaybackCurrent(myPlayGen) ||
                (expectedProducerGen != null && producerGen.get() != expectedProducerGen) ||
                (requireStreamingMatch && streaming != null && activeStreamingSeg !== streaming)
            ) {
                return@synchronized (null to null)
            }
            producerGen.incrementAndGet()
            launchingBufferedNext = false
            npuReleased = false
            lastError = errorCode
            state = "error"
            amplitude = 0.0
            val task = activePrebufferTask
            val newGen = abortPlaybackFailureState(
                activeToken = activeToken,
                prebufferToken = prebufferToken,
                streamingSeg = streaming,
                genGuard = genGuard,
                pauseSignal = pauseSignal,
            )
            prebufferNpuHandoff.wakeAll()
            if (streaming != null && activeStreamingSeg === streaming) {
                activeStreamingSeg = null
            }
            clearPrebufferLocked()
            newGen to task
        }
        if (cancelledPrebuf != null && errorGen != null) {
            emitPrebufferCancelledOnce(cancelledPrebuf, "playback_error", expectedGenOverride = errorGen)
        }
        if (errorGen != null) {
            pushState(expectedPlaybackGen = errorGen, forceServiceSync = true)
        }
    }

    // R3 P1-4: Serialize thermal status updates, active prebuffer invalidation,
    // and bufferedNext commits under the SAME stateLock.
    private fun handleThermalStatusChanged(status: Int) {
        val (cancelledTask, isCritical, syncIdle) = synchronized(stateLock) {
            if (destroyed.get()) return
            val advice = thermalGate.updateStatus(status)
            if (advice.perfDegraded) {
                warmupCoord.cancelActive()
            }
            if (!advice.allowPrebuffer) {
                val task = activePrebufferTask
                if (task != null) {
                    genGuard.nextPrebuffer()
                    prebufferToken.cancel()
                    clearPrebufferLocked()
                }
                Triple(task, true, state == "idle")
            } else {
                Triple(null, false, false)
            }
        }
        if (cancelledTask != null) {
            emitPrebufferCancelledOnce(cancelledTask, "thermal_critical")
        } else {
            pushState(forceServiceSync = (isCritical && syncIdle))
        }
    }

    private fun emitPrebufferCancelledOnce(
        task: PrebufferTaskState,
        reason: String,
        expectedGenOverride: Long? = null,
    ) {
        if (!task.claimCancellationEmit()) return
        val syncIdle = synchronized(stateLock) {
            if (activePrebufferTask === task) {
                clearPrebufferLocked()
            }
            !destroyed.get() && state == "idle" && !explicitlyStopped
        }
        if (!destroyed.get()) {
            pushState(
                prebufferCancelled = true,
                prebufferSegmentId = task.segmentId,
                prebufferCancelReason = reason,
                expectedPlaybackGen = expectedGenOverride ?: task.playGen,
                forceServiceSync = syncIdle,
            )
        }
    }

    private fun stageName(code: Long): String = when (code.toInt()) {
        0 -> "encoding_text"
        1 -> "composing_lm"
        2 -> "rendering_flow"
        3 -> "decoding_audio"
        else -> "done"
    }

    private fun pushState(
        remoteAction: String? = null,
        remoteHandled: Boolean = false,
        prebufferCancelled: Boolean = false,
        prebufferSegmentId: String = "",
        prebufferCancelReason: String? = null,
        expectedPlaybackGen: Long? = null,
        expectedPrebufferGen: Long? = null,
        forceServiceSync: Boolean = false,
        onlyIfGenerating: Boolean = false,
    ): Long? {
        // R2 P1-1 / R3 P2-2 / R3 P1-2: Verify playback/prebuffer generations, build snapshots,
        // allocate state-only monotonic eventSeq, and enqueue mainHandler.post strictly inside
        // stateLock so state snapshots never overtake each other in the main Looper.
        // One-shot commands (remoteAction, prebufferCancelled) carry no state eventSeq and are
        // never dropped by late-arriving regular state snapshots.
        val isOneShot = remoteAction != null || prebufferCancelled
        return synchronized(stateLock) {
            if (destroyed.get()) return@synchronized null
            if (expectedPlaybackGen != null && !genGuard.isPlaybackCurrent(expectedPlaybackGen)) {
                return@synchronized null
            }
            if (expectedPrebufferGen != null &&
                (expectedPlaybackGen == null || !genGuard.isPrebufferCurrent(expectedPlaybackGen, expectedPrebufferGen))
            ) {
                return@synchronized null
            }
            if (onlyIfGenerating && state != "generating") {
                return@synchronized null
            }
            val currentGen = genGuard.currentPlayback()
            val stateSeq: Long? = if (isOneShot) null else ++snapshotSeq
            val snapshot = getState().toMutableMap()
            if (stateSeq != null) {
                snapshot["eventSeq"] = stateSeq
            }
            if (remoteAction != null) {
                snapshot["remoteAction"] = remoteAction
                snapshot["remoteHandled"] = remoteHandled
                snapshot["remoteActionSeq"] = remoteActionSeq.incrementAndGet()
            }
            if (prebufferCancelled) {
                snapshot["prebufferCancelled"] = true
                snapshot["prebufferSegmentId"] = prebufferSegmentId
                if (prebufferCancelReason != null) {
                    snapshot["reason"] = prebufferCancelReason
                }
            }
            val mediaSnap = MusicServiceSnapshotPolicy.resolve(
                title = activePresetId,
                playerState = state,
                prebufferInFlight = prebufferInFlight,
                hasBufferedNext = bufferedNext != null,
                positionMs = positionMs,
                durationMs = durationMs,
                bufferingPaused = bufferingPaused,
                launchingBufferedNext = launchingBufferedNext,
            )
            val now = System.currentTimeMillis()
            val shouldSyncService = !explicitlyStopped && (
                forceServiceSync ||
                    mediaSnap.state != lastServiceState ||
                    activeSegmentId != lastServiceSegment ||
                    (state == "playing" && now - lastServiceSyncMs >= 2_000L)
                )
            if (shouldSyncService) {
                lastServiceSyncMs = now
                lastServiceState = mediaSnap.state
                lastServiceSegment = activeSegmentId
            }
            if (shouldSyncService) {
                mainHandler.post {
                    val allowed = synchronized(stateLock) {
                        val ok = shouldDispatchSnapshot(
                            capturedPlaybackGen = currentGen,
                            currentPlaybackGen = genGuard.currentPlayback(),
                            destroyed = destroyed.get(),
                            onlyIfGenerating = onlyIfGenerating,
                            currentState = state,
                            capturedPrebufferGen = expectedPrebufferGen,
                            currentPrebufferGen = genGuard.currentPrebuffer(),
                            eventSeq = stateSeq,
                            lastDispatchedSeq = lastServiceDispatchedStateSeq,
                        )
                        if (ok && stateSeq != null) {
                            lastServiceDispatchedStateSeq = stateSeq
                        }
                        ok
                    }
                    if (allowed) {
                        MusicPlaybackService.syncState(appContext, mediaSnap)
                    }
                }
            }
            mainHandler.post {
                val allowed = synchronized(stateLock) {
                    val ok = shouldDispatchSnapshot(
                        capturedPlaybackGen = currentGen,
                        currentPlaybackGen = genGuard.currentPlayback(),
                        destroyed = destroyed.get(),
                        onlyIfGenerating = onlyIfGenerating,
                        currentState = state,
                        capturedPrebufferGen = expectedPrebufferGen,
                        currentPrebufferGen = genGuard.currentPrebuffer(),
                        eventSeq = stateSeq,
                        lastDispatchedSeq = lastDispatchedStateSeq,
                    )
                    if (ok && stateSeq != null) {
                        lastDispatchedStateSeq = stateSeq
                    }
                    ok
                }
                if (allowed) {
                    emitEvent(snapshot)
                }
            }
            stateSeq
        }
    }

    override fun onRemotePlay() {
        resumeUnified(remoteAction = "play", emitEvent = true)
    }

    // R4 P1-1: Single unified resume path shared by Android remote MediaSession and Flutter UI.
    private fun resumeUnified(remoteAction: String?, emitEvent: Boolean): Long? {
        if (destroyed.get()) return null
        var launchBuffered = false
        var remoteHandled = false
        var changedToWait = false
        synchronized(stateLock) {
            when (
                resolveMusicResumeAction(
                    bufferingPaused = bufferingPaused,
                    hasBufferedNext = bufferedNext != null,
                    prebufferInFlight = prebufferInFlight,
                    state = state,
                    launchingBufferedNext = launchingBufferedNext,
                    pauseSignalPaused = pauseSignal.paused,
                )
            ) {
                MusicResumeAction.LAUNCH_BUFFERED -> {
                    bufferingPaused = false
                    launchBuffered = true
                    remoteHandled = true
                }
                MusicResumeAction.WAIT_FOR_PREBUFFER -> {
                    bufferingPaused = false
                    remoteHandled = true
                    changedToWait = true
                }
                MusicResumeAction.CLEAR_LAUNCHING_PAUSE -> {
                    // B is already committed onto playExecutor for this playback generation:
                    // clear pauseSignal without calling track.play() on any retiring track.
                    pauseSignal.resume()
                    remoteHandled = true
                    changedToWait = true
                }
                MusicResumeAction.RESUME_TRACK -> {
                    pauseSignal.resume()
                    runCatching { currentTrack?.play() }
                    state = "playing"
                    remoteHandled = true
                }
                MusicResumeAction.NONE -> {
                    if (bufferingPaused) {
                        bufferingPaused = false
                        remoteHandled = false
                    } else if (state == "idle" || state == "error") {
                        remoteHandled = false
                    } else if (remoteAction != null) {
                        return null
                    }
                }
            }
        }
        if (launchBuffered) {
            crossfadeToNext()
        }
        return if (emitEvent) {
            pushState(
                remoteAction = remoteAction,
                remoteHandled = remoteHandled,
                forceServiceSync = (remoteAction != null || launchBuffered || changedToWait),
            )
        } else {
            synchronized(stateLock) { snapshotSeq }
        }
    }

    override fun onRemotePause() {
        pauseUnified(remoteAction = "pause", emitEvent = true)
    }

    private fun pauseUnified(remoteAction: String?, emitEvent: Boolean) {
        if (destroyed.get()) return
        val isLatePrebufferPause: Boolean
        synchronized(stateLock) {
            isLatePrebufferPause = shouldEnterBufferingPaused(
                state = state,
                prebufferInFlight = prebufferInFlight,
                hasBufferedNext = bufferedNext != null,
            )
            if (isLatePrebufferPause) {
                // R3 P1-3: bufferingPaused is ONLY true when pausing during idle late-prebuffer wait.
                bufferingPaused = true
            } else {
                bufferingPaused = false
                pauseSignal.pause()
                runCatching { currentTrack?.pause() }
                if (state == "playing") {
                    state = "paused"
                    amplitude = 0.0
                }
            }
        }
        if (emitEvent) {
            pushState(
                remoteAction = remoteAction,
                remoteHandled = remoteAction != null,
                forceServiceSync = (remoteAction != null || isLatePrebufferPause),
            )
        }
    }

    override fun onRemoteSkipNext() {
        if (destroyed.get()) return
        // P1-7: Always delegate remote skip_next to Flutter so rolling_session_id rotation
        // and stale prebuffer invalidation stay under a single authority.
        MusicServiceSnapshotPolicy.delegateRemoteSkipNext { action, handled, sync ->
            pushState(remoteAction = action, remoteHandled = handled, forceServiceSync = sync)
        }
    }

    override fun onRemoteStop() {
        if (destroyed.get()) return
        stop(emitIdle = false)
        pushState(remoteAction = "stop", remoteHandled = true, forceServiceSync = true)
    }

    fun getState(): Map<String, Any?> = synchronized(stateLock) {
        val next = bufferedNext
        val isBufferingPaused = state == "idle" && bufferingPaused && (prebufferInFlight || next != null)
        val effectiveState = when {
            isBufferingPaused -> "paused"
            state == "idle" && launchingBufferedNext -> "generating"
            else -> state
        }
        linkedMapOf(
            "state" to effectiveState,
            "bufferingPaused" to isBufferingPaused,
            "stage" to stage,
            "stageCurrent" to stageCurrent,
            "stageTotal" to stageTotal,
            "positionMs" to positionMs,
            "durationMs" to durationMs,
            "bufferedNext" to (next != null),
            "bufferedMs" to (next?.durationMs ?: 0L),
            "prebufferSegmentId" to activePrebufferSegmentId,
            "prebufferStage" to prebufferStage,
            "prebufferStageCurrent" to prebufferStageCurrent,
            "prebufferStageTotal" to prebufferStageTotal,
            "amplitude" to amplitude,
            "segmentId" to activeSegmentId,
            "presetId" to activePresetId,
            "seed" to activeSeed,
            "thermalLevel" to thermalGate.currentAdvice().levelName,
            "npuReleased" to npuReleased,
            "error" to lastError,
        )
    }

    fun warmup(requestJson: String, presetId: String) {
        if (requestJson.isBlank()) return
        val initialModelGen = EngineBridge.currentSnapshot()?.generation ?: 0L
        val tokenSlot = NativeCancelTokenSlot(EngineBridge::nativeCancel, EngineBridge::nativeCancelTokenFree)
        val ticket = warmupCoord.tryBegin(
            requestJson = requestJson,
            presetId = presetId,
            modelGeneration = initialModelGen,
            canStart = {
                !destroyed.get() &&
                    state == "idle" &&
                    !thermalGate.currentAdvice().perfDegraded
            },
            cancelFn = { tokenSlot.cancel() },
        ) ?: return
        val warmupTask = WarmupRunnable(ticket) {
            val startMs = SystemClock.elapsedRealtime()
            var outcome = "skipped"
            var succeeded = false
            var finishModelGen = initialModelGen
            try {
                val stillIdle = synchronized(stateLock) {
                    !destroyed.get() &&
                        state == "idle" &&
                        !thermalGate.currentAdvice().perfDegraded &&
                        warmupCoord.isCurrent(ticket)
                }
                if (!stillIdle) {
                    outcome = "superseded"
                    return@WarmupRunnable
                }
                if (!EngineBridge.ensureInitialized(appContext)) {
                    outcome = "not_ready"
                    return@WarmupRunnable
                }
                val snapshotGen = EngineBridge.currentSnapshot()?.generation ?: 0L
                finishModelGen = snapshotGen
                if (!EngineBridge.isMusicModalityActive() || snapshotGen <= 0L) {
                    outcome = "not_music"
                    return@WarmupRunnable
                }
                val cancelledCheck = {
                    destroyed.get() ||
                        ticket.cancelled.get() ||
                        thermalGate.currentAdvice().perfDegraded ||
                        !warmupCoord.isCurrent(ticket)
                }
                val tryResult = PlaybackAdmission.npu.withTryPermit(
                    enabled = EngineBridge.isHtpActiveIfInitialized(),
                    cancelled = cancelledCheck,
                ) {
                    val cancelPtr = EngineBridge.nativeCancelTokenNew()
                    if (cancelPtr == 0L) {
                        outcome = "token_failed"
                        return@withTryPermit
                    }
                    var streamPtr = 0L
                    try {
                        tokenSlot.publish(cancelPtr)
                        if (cancelledCheck()) {
                            outcome = "cancelled"
                            return@withTryPermit
                        }
                        val statusOut = IntArray(1)
                        streamPtr = EngineBridge.openMusicStream(
                            requestJson = requestJson,
                            cancelTokenPtr = cancelPtr,
                            outStatus = statusOut,
                            expectedGeneration = snapshotGen,
                        )
                        if (streamPtr == 0L || statusOut[0] != EngineBridge.STATUS_OK) {
                            outcome = "open_failed_${statusOut[0]}"
                            return@withTryPermit
                        }
                        val drainBuf = ByteBuffer.allocateDirect(4096)
                        val meta = IntArray(2)
                        while (!cancelledCheck()) {
                            val st = EngineBridge.nativeMusicReadPcmInto(streamPtr, drainBuf, meta)
                            if (st == EngineBridge.STATUS_ERR_CANCELLED) {
                                outcome = "cancelled"
                                return@withTryPermit
                            }
                            if (st != EngineBridge.STATUS_OK) {
                                outcome = "read_failed_$st"
                                return@withTryPermit
                            }
                            if (meta[1] != 0) {
                                succeeded = !cancelledCheck()
                                outcome = if (succeeded) "ok" else "cancelled"
                                return@withTryPermit
                            }
                        }
                        outcome = "cancelled"
                    } finally {
                        if (streamPtr != 0L) {
                            EngineBridge.nativeMusicStreamFree(streamPtr)
                        }
                        tokenSlot.detachAndFree()
                    }
                }
                if (tryResult == null && outcome == "skipped") {
                    outcome = if (cancelledCheck()) "cancelled" else "busy"
                }
            } catch (_: Throwable) {
                outcome = "error"
            } finally {
                // Count down strictly AFTER withTryPermit has released the NPU permit.
                warmupCoord.finish(ticket, succeeded = succeeded, currentModelGeneration = finishModelGen)
                val elapsedMs = SystemClock.elapsedRealtime() - startMs
                Log.i("BellbirdMusic", "warmup_done elapsed_ms=$elapsedMs outcome=$outcome")
            }
        }
        val submitted = synchronized(stateLock) {
            if (destroyed.get() || prebufferExecutor.isShutdown) {
                false
            } else {
                try {
                    prebufferExecutor.execute(warmupTask)
                    true
                } catch (_: RejectedExecutionException) {
                    false
                }
            }
        }
        if (!submitted) {
            warmupCoord.finish(ticket, succeeded = false)
        }
    }

    fun startSegment(requestJson: String, segmentId: String, presetId: String, seed: Long) {
        val myPlayGen: Long
        val myProducerGen: Long
        synchronized(stateLock) {
            if (destroyed.get()) return
            explicitlyStopped = false
            myPlayGen = genGuard.nextPlayback()
            myProducerGen = producerGen.incrementAndGet()
            pauseSignal.reset()
            thermalGate.wakeAll()
            prebufferNpuHandoff.wakeAll()
            activeToken.cancel()
            prebufferToken.cancel()
            activeStreamingSeg?.cancel()
            activeStreamingSeg = null
            clearPrebufferLocked()
            launchingBufferedNext = false
            npuReleased = false
            rolling.clear()
            runCatching { currentTrack?.pause() }
            activeSegmentId = segmentId
            activePresetId = presetId
            activeSeed = seed
            lastError = null
            state = "generating"
            stage = "encoding_text"
            stageCurrent = 0L
            stageTotal = 0L
            positionMs = 0L
            durationMs = 0L
            amplitude = 0.0
        }
        val estimatedMs = parseEstimatedDurationMs(requestJson)
        val hasRollingRef = parseContinueRolling(requestJson)
        val streamingSeg = StreamingMusicSegment(
            segmentId = segmentId,
            presetId = presetId,
            seed = seed,
            estimatedDurationMs = estimatedMs,
            hasRollingReference = hasRollingRef,
        )
        synchronized(stateLock) {
            if (!destroyed.get() && genGuard.isPlaybackCurrent(myPlayGen) && producerGen.get() == myProducerGen) {
                activeStreamingSeg = streamingSeg
            }
        }
        pushState(expectedPlaybackGen = myPlayGen)

        // All foreground generation calls are serialized on genExecutor.
        submitSafe(genExecutor) {
            val isProducerCurrent = {
                !destroyed.get() &&
                    genGuard.isPlaybackCurrent(myPlayGen) &&
                    producerGen.get() == myProducerGen
            }
            val proceed = synchronized(stateLock) {
                if (!isProducerCurrent()) return@synchronized false
                activeToken.reset()
                true
            }
            if (!proceed) {
                streamingSeg.cancel()
                return@submitSafe
            }
            if (!warmupCoord.awaitOrCancelForStart(
                    presetId = presetId,
                    shouldAbort = { !isProducerCurrent() },
                )
            ) {
                streamingSeg.cancel()
                return@submitSafe
            }
            runForegroundProducer(
                seg = streamingSeg,
                isCurrent = isProducerCurrent,
                produce = {
                    streamIntoSegment(
                        requestJson = requestJson,
                        seg = streamingSeg,
                        tokenSlot = activeToken,
                        streamSlot = activeStream,
                        expectedPlaybackGen = myPlayGen,
                        expectedProducerGen = myProducerGen,
                        onFirstChunk = {
                            val shouldLaunch = synchronized(stateLock) {
                                if (!isProducerCurrent()) {
                                    false
                                } else {
                                    durationMs = streamingSeg.estimatedDurationMs
                                    state = if (pauseSignal.paused) "paused" else "playing"
                                    stage = "done"
                                    stageCurrent = stageTotal
                                    true
                                }
                            }
                            if (shouldLaunch) {
                                pushState(expectedPlaybackGen = myPlayGen, forceServiceSync = true)
                                submitSafe(playExecutor) { playStreamingLoop(streamingSeg, myPlayGen) }
                            }
                        },
                    ) { !isProducerCurrent() }
                },
                onEof = {
                    val updateDur = synchronized(stateLock) {
                        if (isProducerCurrent()) {
                            durationMs = streamingSeg.exactDurationMs
                            true
                        } else {
                            false
                        }
                    }
                    if (updateDur) pushState(expectedPlaybackGen = myPlayGen)
                },
                onError = { code ->
                    abortPlaybackFailure(
                        myPlayGen = myPlayGen,
                        errorCode = code,
                        streaming = streamingSeg,
                        expectedProducerGen = myProducerGen,
                        requireStreamingMatch = true,
                    )
                },
            )
        }
    }

    fun prebufferNext(requestJson: String, segmentId: String, presetId: String, seed: Long) {
        var rejectedImmediately: PrebufferTaskState? = null
        var rejectedReason = "error"
        val triple = synchronized(stateLock) {
            when (
                evaluatePrebufferAdmission(
                    destroyed = destroyed.get(),
                    state = state,
                    thermalAllowed = thermalGate.canStartPrebuffer(),
                    explicitlyStopped = explicitlyStopped,
                )
            ) {
                PrebufferAdmissionResult.REJECT_DESTROYED -> return
                PrebufferAdmissionResult.REJECT_STOPPED -> {
                    val t = PrebufferTaskState(genGuard.currentPlayback(), genGuard.nextPrebuffer().second, segmentId)
                    clearPrebufferLocked()
                    rejectedImmediately = t
                    rejectedReason = "stopped"
                    return@synchronized null
                }
                PrebufferAdmissionResult.REJECT_ERROR -> {
                    val t = PrebufferTaskState(genGuard.currentPlayback(), genGuard.nextPrebuffer().second, segmentId)
                    clearPrebufferLocked()
                    rejectedImmediately = t
                    rejectedReason = "error"
                    return@synchronized null
                }
                PrebufferAdmissionResult.REJECT_THERMAL -> {
                    val t = PrebufferTaskState(genGuard.currentPlayback(), genGuard.nextPrebuffer().second, segmentId)
                    clearPrebufferLocked()
                    rejectedImmediately = t
                    rejectedReason = "thermal_critical"
                    return@synchronized null
                }
                PrebufferAdmissionResult.ACCEPT -> {
                    thermalGate.wakeAll()
                    prebufferToken.cancel()
                    bufferedNext = null
                    resetPrebufferProgressLocked()
                    val (pg, bg) = genGuard.nextPrebuffer()
                    val t = PrebufferTaskState(pg, bg, segmentId)
                    activePrebufferTask = t
                    prebufferInFlight = true
                    activePrebufferSegmentId = segmentId
                    Triple(pg, bg, t)
                }
            }
        }
        val rejected = rejectedImmediately
        if (rejected != null) {
            emitPrebufferCancelledOnce(rejected, rejectedReason)
            return
        }
        val (myPlayGen, myPrebufGen, task) = triple ?: return
        val submitted = submitSafe(prebufferExecutor) {
            val proceedCooldown = thermalGate.awaitCooldown {
                destroyed.get() || task.notified.get() || !genGuard.isPrebufferCurrent(myPlayGen, myPrebufGen)
            }
            if (!proceedCooldown) {
                val isCritical = !thermalGate.currentAdvice().allowPrebuffer
                if (isCritical && !destroyed.get()) {
                    emitPrebufferCancelledOnce(task, "thermal_critical")
                } else {
                    val syncIdle = synchronized(stateLock) {
                        if (activePrebufferTask === task) {
                            clearPrebufferLocked(clearBufferedNext = false)
                        }
                        !destroyed.get() && state == "idle" && genGuard.isPlaybackCurrent(myPlayGen)
                    }
                    if (syncIdle) pushState(expectedPlaybackGen = myPlayGen, forceServiceSync = true)
                }
                return@submitSafe
            }
            var thermalRejectReason: String? = null
            val proceed = synchronized(stateLock) {
                if (destroyed.get() || task.notified.get() || !genGuard.isPrebufferCurrent(myPlayGen, myPrebufGen)) {
                    return@synchronized false
                }
                val advice = thermalGate.currentAdvice()
                // R3 P2-1: Enforce normal-thermal gate during generating and 50%/70% thresholds during playing.
                val rejectReason = prebufferThermalRejectionReason(
                    allowPrebuffer = advice.allowPrebuffer,
                    levelName = advice.levelName,
                    playerState = state,
                    positionMs = positionMs,
                    durationMs = durationMs,
                )
                if (rejectReason != null) {
                    thermalRejectReason = rejectReason
                    return@synchronized false
                }
                prebufferToken.reset()
                true
            }
            if (!proceed) {
                val reason = thermalRejectReason
                if (reason != null && !destroyed.get()) {
                    emitPrebufferCancelledOnce(task, reason)
                }
                return@submitSafe
            }
            var postPermitThermalRejectReason: String? = null
            val seg = try {
                generateIntoMemory(
                    requestJson = requestJson,
                    segmentId = segmentId,
                    presetId = presetId,
                    seed = seed,
                    tokenSlot = prebufferToken,
                    streamSlot = prebufferStreamSlot,
                    emitProgress = false,
                    isBackgroundPrebuffer = true,
                    preOpenThermalReject = {
                        // R4 P2-2: Re-check thermal gate right after acquiring NPU permit, before openMusicStream.
                        synchronized(stateLock) {
                            if (destroyed.get() || task.notified.get() || !genGuard.isPrebufferCurrent(myPlayGen, myPrebufGen)) {
                                null
                            } else {
                                val advice = thermalGate.currentAdvice()
                                prebufferThermalRejectionReason(
                                    allowPrebuffer = advice.allowPrebuffer,
                                    levelName = advice.levelName,
                                    playerState = state,
                                    positionMs = positionMs,
                                    durationMs = durationMs,
                                )?.also { postPermitThermalRejectReason = it }
                            }
                        }
                    },
                    prebufferHeartbeat = { hbStage, hbCur, hbTot ->
                        val shouldPush = synchronized(stateLock) {
                            if (destroyed.get() ||
                                task.notified.get() ||
                                !genGuard.isPrebufferCurrent(myPlayGen, myPrebufGen)
                            ) {
                                false
                            } else {
                                val changed = hbStage != prebufferStage ||
                                    hbCur != prebufferStageCurrent ||
                                    hbTot != prebufferStageTotal
                                prebufferStage = hbStage
                                prebufferStageCurrent = hbCur
                                prebufferStageTotal = hbTot
                                changed
                            }
                        }
                        if (shouldPush) {
                            pushState(
                                expectedPlaybackGen = myPlayGen,
                                expectedPrebufferGen = myPrebufGen,
                            )
                        }
                    },
                ) { destroyed.get() || task.notified.get() || !genGuard.isPrebufferCurrent(myPlayGen, myPrebufGen) }
            } catch (_: Throwable) {
                null
            }
            if (seg == null) {
                // R2 P1-5 / P2: Emit exactly one cancellation/error receipt if this task is still current (or hit critical).
                val shouldEmit = synchronized(stateLock) {
                    genGuard.isPrebufferCurrent(myPlayGen, myPrebufGen) && !destroyed.get()
                }
                if (shouldEmit) {
                    val reason = postPermitThermalRejectReason
                        ?: if (!thermalGate.currentAdvice().allowPrebuffer) "thermal_critical" else "error"
                    emitPrebufferCancelledOnce(task, reason)
                } else if (!thermalGate.currentAdvice().allowPrebuffer && !destroyed.get()) {
                    emitPrebufferCancelledOnce(task, "thermal_critical")
                }
                return@submitSafe
            }
            var stored = false
            var blockedByCritical = false
            synchronized(stateLock) {
                // R3 P1-4: Check BOTH prebufferGen AND thermal state under stateLock before committing bufferedNext.
                if (MusicServiceSnapshotPolicy.canCommitPrebuffer(
                        isPrebufferCurrent = genGuard.isPrebufferCurrent(myPlayGen, myPrebufGen),
                        taskAlreadyNotified = task.notified.get(),
                        allowPrebuffer = true,
                        destroyed = destroyed.get(),
                    )
                ) {
                    if (!thermalGate.canStartPrebuffer()) {
                        clearPrebufferLocked()
                        blockedByCritical = true
                    } else {
                        clearPrebufferLocked(clearBufferedNext = false)
                        bufferedNext = seg
                        stored = true
                    }
                }
            }
            if (blockedByCritical) {
                emitPrebufferCancelledOnce(task, "thermal_critical")
            } else if (stored) {
                pushState(expectedPlaybackGen = myPlayGen)
            }
        }
        if (!submitted) {
            val shouldEmitReject = synchronized(stateLock) {
                if (activePrebufferTask === task) {
                    clearPrebufferLocked()
                    true
                } else {
                    false
                }
            }
            if (shouldEmitReject && !destroyed.get()) {
                emitPrebufferCancelledOnce(task, "error")
            }
        }
    }

    fun crossfadeToNext(): Pair<Boolean, String> {
        var launchSeg: BufferedMusicSegment? = null
        var launchGen = 0L
        synchronized(stateLock) {
            if (destroyed.get()) return false to "DESTROYED"
            if (bufferedNext == null) return false to "NO_BUFFERED_SEGMENT"
            // P2-2 / R3 P1-1: Atomically retire the current foreground producer (if any) under stateLock.
            val oldSeg = activeStreamingSeg
            if (oldSeg != null) {
                retireForegroundProducerIfCurrent(
                    lock = stateLock,
                    genGuard = genGuard,
                    producerGen = producerGen,
                    expectedPlayGen = genGuard.currentPlayback(),
                    expectedSeg = oldSeg,
                    currentSeg = { activeStreamingSeg },
                    clearCurrentSeg = { activeStreamingSeg = null },
                    activeToken = activeToken,
                    cancelSeg = false,
                )
            }
            bufferingPaused = false
            pauseSignal.requestCrossfadeAndWake()
            runCatching { currentTrack?.play() }
            if (!activePlayLoop.get() || playLoopExiting) {
                launchSeg = bufferedNext
                bufferedNext = null
                // R4 P2-1 / P2-3: Keep service in STATE_BUFFERING and launch directly if loop is absent or exiting.
                launchingBufferedNext = true
                playLoopExiting = false
                launchGen = genGuard.nextPlayback()
            }
        }
        val seg = launchSeg
        if (seg != null) {
            if (!submitSafe(playExecutor) { playLoop(seg, launchGen, isPrebufferedRadio = true) }) {
                synchronized(stateLock) { launchingBufferedNext = false }
                return false to "DESTROYED"
            }
        }
        return true to "OK"
    }

    fun pause(emitEvent: Boolean = true) {
        pauseUnified(remoteAction = null, emitEvent = emitEvent)
    }

    fun resume(emitEvent: Boolean = true): Long? =
        resumeUnified(remoteAction = null, emitEvent = emitEvent)

    fun stop(emitIdle: Boolean = true) {
        synchronized(stateLock) {
            explicitlyStopped = true
            genGuard.invalidateAll()
            producerGen.incrementAndGet()
            pauseSignal.reset()
            thermalGate.wakeAll()
            prebufferNpuHandoff.wakeAll()
            warmupCoord.cancelActive()
            activeToken.cancel()
            prebufferToken.cancel()
            activeStreamingSeg?.cancel()
            activeStreamingSeg = null
            clearPrebufferLocked()
            launchingBufferedNext = false
            npuReleased = false
            rolling.clear()
            // Never call track.release() concurrently; owning playLoop releases it in finally.
            runCatching { currentTrack?.pause() }
            state = "idle"
            amplitude = 0.0
            positionMs = 0L
            durationMs = 0L
        }
        MusicPlaybackService.stopService(appContext)
        if (emitIdle) pushState(forceServiceSync = true)
    }

    fun saveFavoriteWav(
        title: String,
        presetId: String,
        seed: Long,
        bpm: Int?,
        caption: String,
        seconds: Int = 30,
    ): MusicFavoriteMeta? {
        val pcm = rolling.snapshotLastSeconds(seconds)
        if (pcm.isEmpty()) return null
        return runCatching {
            favorites.saveFavorite(pcm, title, presetId, seed, bpm, caption)
        }.getOrNull()
    }

    fun listFavorites(): List<Map<String, Any?>> = favorites.listFavorites().map { it.toMap() }

    fun deleteFavorite(id: String): Boolean = favorites.deleteFavorite(id)

    /** Reserve a fresh playback generation synchronously before reading a favorite WAV off disk. */
    fun reservePlaybackGeneration(): Long = synchronized(stateLock) {
        if (destroyed.get()) return@synchronized -1L
        explicitlyStopped = false
        val myPlayGen = genGuard.nextPlayback()
        producerGen.incrementAndGet()
        pauseSignal.reset()
        prebufferNpuHandoff.wakeAll()
        warmupCoord.cancelActive()
        activeToken.cancel()
        prebufferToken.cancel()
        activeStreamingSeg?.cancel()
        activeStreamingSeg = null
        clearPrebufferLocked()
        npuReleased = false
        rolling.clear()
        runCatching { currentTrack?.pause() }
        lastError = null
        state = "idle"
        amplitude = 0.0
        positionMs = 0L
        durationMs = 0L
        myPlayGen
    }

    fun loadFavoritePcm(id: String): ByteArray? {
        val wav = favorites.favoriteFile(id) ?: return null
        val bytes = runCatching { wav.readBytes() }.getOrNull() ?: return null
        if (bytes.size <= StereoWavWriter.HEADER_BYTES) return null
        val pcmLen = ((bytes.size - StereoWavWriter.HEADER_BYTES) / StereoCrossfadeMixer.FRAME_BYTES) *
            StereoCrossfadeMixer.FRAME_BYTES
        if (pcmLen <= 0) return null
        return bytes.copyOfRange(StereoWavWriter.HEADER_BYTES, StereoWavWriter.HEADER_BYTES + pcmLen)
    }

    /** Commit a pre-loaded favorite PCM clip only if [reservedGen] is still the latest active generation. */
    fun playPcmForGeneration(
        reservedGen: Long,
        segmentId: String,
        pcm: ByteArray,
        presetId: String = "favorite",
        seed: Long = 0L,
    ): Boolean {
        if (reservedGen <= 0L || pcm.size < StereoCrossfadeMixer.FRAME_BYTES) return false
        val alignedLen = (pcm.size / StereoCrossfadeMixer.FRAME_BYTES) * StereoCrossfadeMixer.FRAME_BYTES
        val alignedPcm = if (alignedLen == pcm.size) pcm else pcm.copyOf(alignedLen)
        val seg = BufferedMusicSegment(segmentId = segmentId, presetId = presetId, seed = seed, pcm = alignedPcm)
        return synchronized(stateLock) {
            if (destroyed.get() || !genGuard.isPlaybackCurrent(reservedGen)) {
                false
            } else {
                explicitlyStopped = false
                submitIfNotDestroyed(destroyed, playExecutor) { playLoop(seg, reservedGen, isPrebufferedRadio = false) }
            }
        }
    }

    fun playFavorite(id: String): Boolean {
        val reservedGen = reservePlaybackGeneration()
        if (reservedGen <= 0L) return false
        val pcm = loadFavoritePcm(id) ?: return false
        return playPcmForGeneration(reservedGen, id, pcm)
    }

    fun destroy() {
        synchronized(stateLock) {
            if (destroyed.getAndSet(true)) return
            explicitlyStopped = true
            genGuard.invalidateAll()
            producerGen.incrementAndGet()
            pauseSignal.reset()
            thermalGate.wakeAll()
            prebufferNpuHandoff.wakeAll()
            warmupCoord.cancelActive()
            warmupCoord.clearWarmed()
            activeToken.cancel()
            prebufferToken.cancel()
            activeStreamingSeg?.cancel()
            activeStreamingSeg = null
            clearPrebufferLocked()
            rolling.clear()
            // Never call track.release() concurrently; owning playLoop releases it in finally.
            runCatching { currentTrack?.pause() }
            npuReleased = false
            state = "idle"
            amplitude = 0.0
            positionMs = 0L
            durationMs = 0L
            pollExecutor.shutdownNow()
            genExecutor.shutdownNow()
            val drainedPrebuffer = prebufferExecutor.shutdownNow()
            playExecutor.shutdownNow()
            warmupCoord.finishDrainedRunnables(drainedPrebuffer)
        }
        // Only detach here if prebufferExecutor has already exited; otherwise its finally owns
        // freeing the native handle after prebufferToken.cancel() unwinds read_pcm_into (no UAF).
        if (prebufferExecutor.isTerminated) {
            prebufferStreamSlot.detachAndFree()
        }
        MusicMediaHost.unregister(this)
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            val pm = powerManager
            val listener = thermalListener
            if (pm != null && listener is PowerManager.OnThermalStatusChangedListener) {
                runCatching { pm.removeThermalStatusListener(listener) }
            }
            thermalListener = null
            powerManager = null
        }
        MusicPlaybackService.stopService(appContext)
    }

    private sealed class NativeStreamOutcome {
        object Completed : NativeStreamOutcome()
        object Aborted : NativeStreamOutcome()
        data class Failed(val errorCode: String) : NativeStreamOutcome()
    }

    /**
     * Unified native music stream orchestration shared by foreground streaming and background prebuffer.
     * Allocates PCM transfer buffers BEFORE creating the native cancel token so OOM never leaks a token,
     * and tears down poller -> stream -> cancel token strictly before releasing the NPU permit.
     */
    private fun runNativeMusicStream(
        requestJson: String,
        tokenSlot: NativeCancelTokenSlot,
        streamSlot: ActiveStreamSlot,
        emitProgress: Boolean,
        expectedPlaybackGen: Long?,
        expectedProducerGen: Long? = null,
        requireGeneratingForProgress: Boolean,
        isBackgroundPrebuffer: Boolean = false,
        preOpenThermalReject: (() -> String?)? = null,
        prebufferHeartbeat: ((stage: String, cur: Long, tot: Long) -> Unit)? = null,
        isStale: () -> Boolean,
        onNpuActive: ((Long) -> Unit)? = null,
        onNpuReleased: (() -> Unit)? = null,
        onChunk: (tmp: ByteArray, length: Int, readStartMs: Long, readEndMs: Long, eof: Boolean, stopPoller: () -> Unit) -> Unit,
        onEof: (readStartMs: Long, readEndMs: Long, stopPoller: () -> Unit) -> Unit = { _, _, _ -> },
        onError: (errorCode: String) -> Unit = {},
    ): NativeStreamOutcome {
        if (!EngineBridge.ensureInitialized(appContext)) {
            onError("MUSIC_ENGINE_NOT_READY")
            return NativeStreamOutcome.Failed("MUSIC_ENGINE_NOT_READY")
        }
        val snapshotGen = EngineBridge.currentSnapshot()?.generation ?: 0L
        if (!EngineBridge.isMusicModalityActive() || snapshotGen <= 0L) {
            onError("MUSIC_ENGINE_NOT_READY")
            return NativeStreamOutcome.Failed("MUSIC_ENGINE_NOT_READY")
        }
        // R3 P1-2: Wait for this player's own cancelled prebuffer to finish unwinding native open/init
        // so user skips never trip the 1,500 ms external-caller NPU_BUSY timeout.
        // Distinguish internal handoff timeout ("PREBUFFER_HANDOFF_TIMEOUT") from external "NPU_BUSY".
        if (!isBackgroundPrebuffer) {
            val handoffError = runAfterPrebufferHandoff(
                handoff = prebufferNpuHandoff,
                isStale = isStale,
                onStale = { return NativeStreamOutcome.Aborted },
                onHandoffTimeout = { err ->
                    onError(err)
                    err
                },
                block = { null },
            )
            if (handoffError != null) {
                return NativeStreamOutcome.Failed(handoffError)
            }
        }
        var timedOut = false
        val npuReleaseSignal = NpuReleaseSignal(EngineBridge.MUSIC_FLAG_NPU_RELEASED)
        val releasedMarked = AtomicBoolean(false)
        val result = try {
            PlaybackAdmission.npu.withReleasablePermit(
                enabled = EngineBridge.isHtpActiveIfInitialized(),
                cancelled = isStale,
                onTimeout = {
                    timedOut = true
                    onError("NPU_BUSY")
                },
            ) { releaseEarly ->
                if (isBackgroundPrebuffer) {
                    prebufferNpuHandoff.markAcquired()
                }
                val handleNpuReleased: () -> Unit = {
                    releaseEarly()
                    if (isBackgroundPrebuffer && releasedMarked.compareAndSet(false, true)) {
                        prebufferNpuHandoff.markReleased()
                    }
                    onNpuReleased?.invoke()
                }
            val chunkBytes = StereoCrossfadeMixer.SAMPLE_RATE / 5 * StereoCrossfadeMixer.FRAME_BYTES
            val directBuf = ByteBuffer.allocateDirect(chunkBytes)
            val tmp = ByteArray(chunkBytes)
            val meta = IntArray(2)
            val statusOut = IntArray(1)
            val readProg = LongArray(5)
            var poller: ScheduledFuture<*>? = null
            val progressStopped = AtomicBoolean(false)
            fun stopPoller() {
                synchronized(stateLock) {
                    progressStopped.set(true)
                }
                poller?.cancel(false)
                poller = null
            }
            val cancelPtr = EngineBridge.nativeCancelTokenNew()
            if (cancelPtr == 0L) {
                onError("CANCEL_TOKEN_FAILED")
                return@withReleasablePermit NativeStreamOutcome.Failed("CANCEL_TOKEN_FAILED")
            }
            try {
                tokenSlot.publish(cancelPtr)
                if (isStale()) return@withReleasablePermit NativeStreamOutcome.Aborted
                if (isBackgroundPrebuffer && preOpenThermalReject != null) {
                    val rejectReason = preOpenThermalReject()
                    if (rejectReason != null) {
                        onError(rejectReason)
                        return@withReleasablePermit NativeStreamOutcome.Failed(rejectReason)
                    }
                }
                val streamPtr = EngineBridge.openMusicStream(
                    requestJson = requestJson,
                    cancelTokenPtr = cancelPtr,
                    outStatus = statusOut,
                    expectedGeneration = snapshotGen,
                )
                if (streamPtr == 0L || statusOut[0] != EngineBridge.STATUS_OK) {
                    val err = "MUSIC_OPEN_FAILED:${statusOut[0]}"
                    onError(err)
                    return@withReleasablePermit NativeStreamOutcome.Failed(err)
                }
                val streamOpenMs = SystemClock.elapsedRealtime()
                val lastLoggedStage = java.util.concurrent.atomic.AtomicReference("")
                val streamRole = if (isBackgroundPrebuffer) "bg" else "fg"
                Log.i("BellbirdMusic", "stream_open role=$streamRole")
                streamSlot.publish(streamPtr)
                if (emitProgress || prebufferHeartbeat != null) {
                    val pollProg = LongArray(5)
                    val intervalMs = if (emitProgress) 200L else 500L
                    poller = synchronized(stateLock) {
                        if (destroyed.get() || pollExecutor.isShutdown) {
                            null
                        } else {
                            try {
                                pollExecutor.scheduleAtFixedRate({
                                    if (!destroyed.get() && !progressStopped.get() && !isStale()) {
                                        var pollOk = false
                                        var pollStage = ""
                                        var pollCur = 0L
                                        var pollTot = 0L
                                        var pollFlags = 0L
                                        streamSlot.poll { ptr ->
                                            if (EngineBridge.nativeMusicGetProgress(ptr, pollProg) == EngineBridge.STATUS_OK) {
                                                pollOk = true
                                                pollStage = stageName(pollProg[0])
                                                pollCur = pollProg[1]
                                                pollTot = pollProg[2]
                                                pollFlags = pollProg[4]
                                            }
                                        }
                                        if (pollOk) {
                                            val prevStage = lastLoggedStage.getAndSet(pollStage)
                                            if (prevStage != pollStage) {
                                                val elapsed = SystemClock.elapsedRealtime() - streamOpenMs
                                                Log.i(
                                                    "BellbirdMusic",
                                                    "stage=$pollStage role=$streamRole elapsed_ms=$elapsed cur=$pollCur tot=$pollTot",
                                                )
                                            }
                                            if (pollProg[0] >= 1L) {
                                                onNpuActive?.invoke(SystemClock.elapsedRealtime())
                                            }
                                            if (!npuReleaseSignal.isSignaled) {
                                                npuReleaseSignal.checkFlags(pollFlags, handleNpuReleased)
                                            }
                                            if (emitProgress) {
                                                // R2 P2-2: Never overwrite stage/state once playback starts.
                                                // R3 P1-1: Re-verify playbackGen under stateLock before mutating progress or pushing.
                                                val stillCurrent = synchronized(stateLock) {
                                                    if (destroyed.get() ||
                                                        progressStopped.get() ||
                                                        (requireGeneratingForProgress && state != "generating") ||
                                                        (expectedPlaybackGen != null && !genGuard.isPlaybackCurrent(expectedPlaybackGen)) ||
                                                        (expectedProducerGen != null && producerGen.get() != expectedProducerGen)
                                                    ) {
                                                        false
                                                    } else {
                                                        stage = pollStage
                                                        stageCurrent = pollCur
                                                        stageTotal = pollTot
                                                        true
                                                    }
                                                }
                                                if (stillCurrent) {
                                                    pushState(expectedPlaybackGen = expectedPlaybackGen, onlyIfGenerating = true)
                                                }
                                            } else {
                                                prebufferHeartbeat?.invoke(pollStage, pollCur, pollTot)
                                            }
                                        }
                                    }
                                }, 0L, intervalMs, TimeUnit.MILLISECONDS)
                            } catch (_: RejectedExecutionException) {
                                null
                            }
                        }
                    }
                }
                val loopOutcome = runMusicStreamLoop(
                    npuReleaseSignal = npuReleaseSignal,
                    readProgress = readProg,
                    statusOk = EngineBridge.STATUS_OK,
                    statusCancelled = EngineBridge.STATUS_ERR_CANCELLED,
                    isStale = isStale,
                    readOnce = {
                        val readStartMs = SystemClock.elapsedRealtime()
                        val st = EngineBridge.nativeMusicReadPcmInto(streamPtr, directBuf, meta)
                        val readEndMs = SystemClock.elapsedRealtime()
                        MusicReadResult(
                            status = st,
                            bytesRead = meta[0],
                            eof = meta[1] != 0,
                            readStartMs = readStartMs,
                            readEndMs = readEndMs,
                        )
                    },
                    pollProgress = { prog ->
                        val st = EngineBridge.nativeMusicGetProgress(streamPtr, prog)
                        if (st == EngineBridge.STATUS_OK && prog[0] >= 1L) {
                            onNpuActive?.invoke(SystemClock.elapsedRealtime())
                        }
                        st
                    },
                    onNpuReleased = handleNpuReleased,
                    onChunk = { n, readStartMs, readEndMs, eof ->
                        directBuf.position(0)
                        directBuf.get(tmp, 0, n)
                        onChunk(tmp, n, readStartMs, readEndMs, eof, ::stopPoller)
                    },
                    onEof = { readStartMs, readEndMs -> onEof(readStartMs, readEndMs, ::stopPoller) },
                    onError = onError,
                )
                val totalElapsedMs = SystemClock.elapsedRealtime() - streamOpenMs
                Log.i("BellbirdMusic", "stream_end role=$streamRole elapsed_ms=$totalElapsedMs outcome=${loopOutcome.javaClass.simpleName}")
                when (loopOutcome) {
                    MusicStreamLoopResult.Completed -> NativeStreamOutcome.Completed
                    MusicStreamLoopResult.Aborted -> NativeStreamOutcome.Aborted
                    is MusicStreamLoopResult.Failed -> NativeStreamOutcome.Failed(loopOutcome.errorCode)
                }
            } finally {
                // Stop periodic poller and detach/free stream BEFORE freeing cancel token,
                // and complete all native cleanup before withReleasablePermit's finally fallback.
                poller?.cancel(false)
                streamSlot.detachAndFree()
                synchronized(stateLock) {
                    tokenSlot.detachAndFree()
                }
            }
        }
        } finally {
            if (isBackgroundPrebuffer && releasedMarked.compareAndSet(false, true)) {
                prebufferNpuHandoff.markReleased()
            }
        }
        return when {
            timedOut -> NativeStreamOutcome.Failed("NPU_BUSY")
            result != null -> result
            else -> NativeStreamOutcome.Aborted
        }
    }

    private fun streamIntoSegment(
        requestJson: String,
        seg: StreamingMusicSegment,
        tokenSlot: NativeCancelTokenSlot,
        streamSlot: ActiveStreamSlot,
        expectedPlaybackGen: Long,
        expectedProducerGen: Long,
        onFirstChunk: () -> Unit,
        isStale: () -> Boolean,
    ): String? {
        val npuReleasedSignaled = AtomicBoolean(false)
        val startGate = StreamingStartGate(
            estimatedDurationMs = seg.estimatedDurationMs,
            hasRollingReference = seg.hasRollingReference,
            streamStartMs = SystemClock.elapsedRealtime(),
        )
        var startTriggered = false
        fun maybeTriggerStart(readStartMs: Long, readEndMs: Long, eof: Boolean, stopPoller: () -> Unit) {
            if (startTriggered || isStale()) return
            val appendedTotalMs = bytesToDurationMs(seg.totalAppendedBytes())
            if (startGate.onReadResult(
                    readStartMs = readStartMs,
                    readEndMs = readEndMs,
                    appendedTotalMs = appendedTotalMs,
                    eof = eof,
                    npuReleased = npuReleasedSignaled.get(),
                ) || (eof && seg.hasFirstChunk)
            ) {
                startTriggered = true
                stopPoller()
                onFirstChunk()
            }
        }
        val outcome = runNativeMusicStream(
            requestJson = requestJson,
            tokenSlot = tokenSlot,
            streamSlot = streamSlot,
            emitProgress = true,
            expectedPlaybackGen = expectedPlaybackGen,
            expectedProducerGen = expectedProducerGen,
            requireGeneratingForProgress = true,
            isStale = isStale,
            onNpuActive = { nowMs -> startGate.onNpuActive(nowMs) },
            onNpuReleased = {
                npuReleasedSignaled.set(true)
                val shouldPush = synchronized(stateLock) {
                    if (destroyed.get() ||
                        !genGuard.isPlaybackCurrent(expectedPlaybackGen) ||
                        producerGen.get() != expectedProducerGen
                    ) {
                        false
                    } else if (!npuReleased) {
                        npuReleased = true
                        true
                    } else {
                        false
                    }
                }
                if (shouldPush) {
                    pushState(expectedPlaybackGen = expectedPlaybackGen)
                }
            },
            onChunk = { tmp, n, readStartMs, readEndMs, eof, stopPoller ->
                seg.append(tmp, 0, n)
                maybeTriggerStart(readStartMs, readEndMs, eof, stopPoller)
            },
            onEof = { readStartMs, readEndMs, stopPoller ->
                maybeTriggerStart(readStartMs, readEndMs, true, stopPoller)
            },
        )
        return (outcome as? NativeStreamOutcome.Failed)?.errorCode
    }

    private fun generateIntoMemory(
        requestJson: String,
        segmentId: String,
        presetId: String,
        seed: Long,
        tokenSlot: NativeCancelTokenSlot,
        streamSlot: ActiveStreamSlot,
        emitProgress: Boolean,
        expectedPlaybackGen: Long? = null,
        isBackgroundPrebuffer: Boolean = false,
        preOpenThermalReject: (() -> String?)? = null,
        prebufferHeartbeat: ((stage: String, cur: Long, tot: Long) -> Unit)? = null,
        isStale: () -> Boolean,
    ): BufferedMusicSegment? {
        val recordError: (String) -> Unit = { err ->
            commitMusicErrorIfCurrent(
                lock = stateLock,
                destroyed = destroyed::get,
                genGuard = genGuard,
                expectedPlaybackGen = expectedPlaybackGen,
                emitProgress = emitProgress,
                isStale = isStale,
                setError = { lastError = it },
                error = err,
            )
        }
        var pcmOut: ByteArrayOutputStream? = null
        val outcome = runNativeMusicStream(
            requestJson = requestJson,
            tokenSlot = tokenSlot,
            streamSlot = streamSlot,
            emitProgress = emitProgress,
            expectedPlaybackGen = expectedPlaybackGen,
            requireGeneratingForProgress = false,
            isBackgroundPrebuffer = isBackgroundPrebuffer,
            preOpenThermalReject = preOpenThermalReject,
            prebufferHeartbeat = prebufferHeartbeat,
            isStale = isStale,
            onChunk = { tmp, n, _, _, _, _ ->
                val out = pcmOut ?: ByteArrayOutputStream(
                    StereoCrossfadeMixer.SAMPLE_RATE * StereoCrossfadeMixer.FRAME_BYTES * 8,
                ).also { pcmOut = it }
                out.write(tmp, 0, n)
            },
            onError = recordError,
        )
        if (outcome !is NativeStreamOutcome.Completed || isStale()) return null
        if (emitProgress) {
            stage = "done"
            stageCurrent = stageTotal
        }
        val pcm = pcmOut?.toByteArray() ?: ByteArray(0)
        return if (pcm.size >= StereoCrossfadeMixer.FRAME_BYTES) {
            BufferedMusicSegment(segmentId, presetId, seed, pcm)
        } else {
            recordError("EMPTY_AUDIO")
            null
        }
    }

    private fun openTrack(): AudioTrack {
        val minBuf = AudioTrack.getMinBufferSize(
            StereoCrossfadeMixer.SAMPLE_RATE,
            AudioFormat.CHANNEL_OUT_STEREO,
            AudioFormat.ENCODING_PCM_16BIT,
        ).coerceAtLeast(StereoCrossfadeMixer.SAMPLE_RATE / 2 * StereoCrossfadeMixer.FRAME_BYTES)
        return AudioTrack.Builder()
            .setAudioAttributes(
                AudioAttributes.Builder()
                    .setUsage(AudioAttributes.USAGE_MEDIA)
                    .setContentType(AudioAttributes.CONTENT_TYPE_MUSIC)
                    .build(),
            )
            .setAudioFormat(
                AudioFormat.Builder()
                    .setEncoding(AudioFormat.ENCODING_PCM_16BIT)
                    .setSampleRate(StereoCrossfadeMixer.SAMPLE_RATE)
                    .setChannelMask(AudioFormat.CHANNEL_OUT_STEREO)
                    .build(),
            )
            .setBufferSizeInBytes(minBuf)
            .setTransferMode(AudioTrack.MODE_STREAM)
            .build()
    }

    private fun playStreamingLoop(streaming: StreamingMusicSegment, myPlayGen: Long) {
        if (!genGuard.isPlaybackCurrent(myPlayGen)) return
        val track = runCatching { openTrack() }.getOrElse {
            abortPlaybackFailure(myPlayGen, "AUDIO_TRACK_FAILED", streaming)
            return
        }
        val registered = synchronized(stateLock) {
            if (genGuard.isPlaybackCurrent(myPlayGen)) {
                currentTrack = track
                activePlayLoop.set(true)
                playLoopExiting = false
                true
            } else {
                false
            }
        }
        if (!registered) {
            runCatching { track.release() }
            return
        }
        val stepBytes = StereoCrossfadeMixer.SAMPLE_RATE / 50 * StereoCrossfadeMixer.FRAME_BYTES // 20 ms
        var writeFailed = false
        var streamErrorCode: String? = null
        var nextSeg: BufferedMusicSegment? = null
        var nextOffset = 0
        var lastEmitMs = 0L
        try {
            val stillCurrent = synchronized(stateLock) {
                beginInitialTrackLocked(
                    isPlaybackCurrent = genGuard.isPlaybackCurrent(myPlayGen),
                    isSameTrack = currentTrack === track,
                    isDestroyed = destroyed.get(),
                    isPaused = pauseSignal.paused,
                    currentState = state,
                    onPublish = { nextState ->
                        launchingBufferedNext = false
                        activeSegmentId = streaming.segmentId
                        activePresetId = streaming.presetId
                        activeSeed = streaming.seed
                        durationMs = streaming.exactDurationMs
                        state = nextState
                        stage = "done"
                    },
                    onPlay = {
                        runCatching { track.play() }
                    },
                ).isCurrent
            }
            if (stillCurrent) {
                pushState(expectedPlaybackGen = myPlayGen)
                val outcome = runStreamingSegmentLoop(
                    seg = streaming,
                    stepBytes = stepBytes,
                    crossfadeBytes = StereoCrossfadeMixer.DEFAULT_CROSSFADE_BYTES,
                    isCurrent = { genGuard.isPlaybackCurrent(myPlayGen) },
                    awaitIfPaused = {
                        pauseSignal.awaitIfPaused {
                            !genGuard.isPlaybackCurrent(myPlayGen) || streaming.isError() || streaming.isCancelled()
                        }
                    },
                    consumeCrossfade = { pauseSignal.consumeCrossfade() },
                    takeBufferedNext = {
                        synchronized(stateLock) {
                            val b = bufferedNext
                            bufferedNext = null
                            b
                        }
                    },
                    writeChunk = { data, off, len -> writeChunkExact(track, data, off, len, myPlayGen) },
                    onProgress = { posMs, durMs ->
                        val updated = synchronized(stateLock) {
                            if (!destroyed.get() && genGuard.isPlaybackCurrent(myPlayGen)) {
                                positionMs = posMs
                                durationMs = durMs
                                true
                            } else {
                                false
                            }
                        }
                        if (updated) {
                            val now = System.currentTimeMillis()
                            if (now - lastEmitMs >= 120L) {
                                lastEmitMs = now
                                pushState(expectedPlaybackGen = myPlayGen)
                            }
                        }
                    },
                    onStartCrossfade = {
                        // R3 P2-1: Serialize track.play() inside stateLock against concurrent pause()/stop().
                        startCrossfadeTrackIfAllowed(
                            lock = stateLock,
                            canStart = {
                                canTransitionCrossfadeToPlaying(
                                    isPlaybackCurrent = genGuard.isPlaybackCurrent(myPlayGen),
                                    isSameTrack = currentTrack === track,
                                    isDestroyed = destroyed.get(),
                                    isPaused = pauseSignal.paused,
                                    currentState = state,
                                )
                            },
                            onStart = {
                                state = "playing"
                                runCatching { track.play() }
                            },
                        )
                    },
                )
                writeFailed = outcome.writeFailed
                streamErrorCode = outcome.streamErrorCode
                nextSeg = outcome.nextSegment
                nextOffset = outcome.nextOffset
            }
            if (nextSeg != null && !writeFailed) {
                val stillLive = synchronized(stateLock) {
                    if (!genGuard.isPlaybackCurrent(myPlayGen)) {
                        false
                    } else {
                        retireForegroundProducerIfCurrent(
                            lock = stateLock,
                            genGuard = genGuard,
                            producerGen = producerGen,
                            expectedPlayGen = myPlayGen,
                            expectedSeg = streaming,
                            currentSeg = { activeStreamingSeg },
                            clearCurrentSeg = { activeStreamingSeg = null },
                            activeToken = activeToken,
                            cancelSeg = true,
                        )
                        true
                    }
                }
                if (stillLive) {
                    streaming.cancel()
                    playLoopBody(track, nextSeg, nextOffset, myPlayGen, isPrebufferedRadio = true)
                }
                return
            }
            if (writeFailed) {
                val err = synchronized(stateLock) {
                    if (genGuard.isPlaybackCurrent(myPlayGen)) {
                        playLoopExiting = true
                    }
                    lastError ?: "AUDIO_WRITE_FAILED"
                }
                abortPlaybackFailure(myPlayGen, err, streaming, requireStreamingMatch = false)
                return
            }
            // R4 P1 / R5 P1: Resolve exit atomically under stateLock so a confirmed manual
            // crossfadeToNext() handoff always wins over a racing cancel/error from A, and any
            // non-handoff exit marks playLoopExiting = true under the same lock so a later
            // crossfadeToNext() directly launches bufferedNext instead of stranding B.
            when (
                val exit = resolveStreamingLoopExit(
                    lock = stateLock,
                    destroyed = destroyed::get,
                    genGuard = genGuard,
                    expectedPlayGen = myPlayGen,
                    expectedSeg = streaming,
                    currentSeg = { activeStreamingSeg },
                    streamErrorCode = streamErrorCode,
                    pauseSignal = pauseSignal,
                    takeBufferedNext = {
                        val b = bufferedNext
                        bufferedNext = null
                        b
                    },
                    onMarkExiting = { playLoopExiting = true },
                    onEmitIdle = {
                        npuReleased = false
                        state = "idle"
                        amplitude = 0.0
                    },
                )
            ) {
                is StreamingExitAction.HandOffToBuffered -> {
                    val stillLive = synchronized(stateLock) {
                        if (!genGuard.isPlaybackCurrent(myPlayGen)) {
                            false
                        } else {
                            retireForegroundProducerIfCurrent(
                                lock = stateLock,
                                genGuard = genGuard,
                                producerGen = producerGen,
                                expectedPlayGen = myPlayGen,
                                expectedSeg = streaming,
                                currentSeg = { activeStreamingSeg },
                                clearCurrentSeg = { activeStreamingSeg = null },
                                activeToken = activeToken,
                                cancelSeg = true,
                            )
                            true
                        }
                    }
                    if (stillLive) {
                        streaming.cancel()
                        playLoopBody(track, exit.segment, 0, myPlayGen, isPrebufferedRadio = true)
                    }
                    return
                }
                is StreamingExitAction.AbortError -> {
                    abortPlaybackFailure(myPlayGen, exit.errorCode, streaming, requireStreamingMatch = true)
                    return
                }
                StreamingExitAction.EmitIdle -> {
                    runCatching { track.stop() }
                    pushState(expectedPlaybackGen = myPlayGen, forceServiceSync = true)
                }
                StreamingExitAction.ExitSilent -> return
            }
        } finally {
            synchronized(stateLock) {
                if (activeStreamingSeg === streaming) {
                    activeStreamingSeg = null
                }
                if (currentTrack === track) {
                    currentTrack = null
                    activePlayLoop.set(false)
                    playLoopExiting = false
                }
            }
            runCatching { track.stop() }
            runCatching { track.release() }
        }
    }

    private fun playLoop(
        initial: BufferedMusicSegment,
        myPlayGen: Long,
        isPrebufferedRadio: Boolean = true,
    ) {
        if (!genGuard.isPlaybackCurrent(myPlayGen)) return
        val track = runCatching { openTrack() }.getOrElse {
            abortPlaybackFailure(myPlayGen, "AUDIO_TRACK_FAILED", null)
            return
        }
        val registered = synchronized(stateLock) {
            if (genGuard.isPlaybackCurrent(myPlayGen)) {
                currentTrack = track
                activePlayLoop.set(true)
                playLoopExiting = false
                true
            } else {
                false
            }
        }
        if (!registered) {
            runCatching { track.release() }
            return
        }
        try {
            playLoopBody(
                track = track,
                initial = initial,
                initialOffset = 0,
                myPlayGen = myPlayGen,
                isPrebufferedRadio = isPrebufferedRadio,
                startTrackInitially = true,
            )
        } finally {
            synchronized(stateLock) {
                if (currentTrack === track) {
                    currentTrack = null
                    activePlayLoop.set(false)
                    playLoopExiting = false
                }
            }
            // Sole owner releases AudioTrack exactly once.
            runCatching { track.stop() }
            runCatching { track.release() }
        }
    }

    private fun playLoopBody(
        track: AudioTrack,
        initial: BufferedMusicSegment,
        initialOffset: Int,
        myPlayGen: Long,
        isPrebufferedRadio: Boolean = true,
        startTrackInitially: Boolean = false,
    ) {
        val stepBytes = StereoCrossfadeMixer.SAMPLE_RATE / 50 * StereoCrossfadeMixer.FRAME_BYTES
        var writeFailed = false
        var current: BufferedMusicSegment? = initial
        var offset = initialOffset
        var currentIsPrebuffered = isPrebufferedRadio
        var needInitialPlay = startTrackInitially
        while (current != null && genGuard.isPlaybackCurrent(myPlayGen) && !writeFailed) {
            val activeSeg = current
            val shouldStartTrack = needInitialPlay
            needInitialPlay = false
            val publish: (String) -> Unit = { nextState ->
                launchingBufferedNext = false
                npuReleased = currentIsPrebuffered
                activeSegmentId = activeSeg.segmentId
                activePresetId = activeSeg.presetId
                activeSeed = activeSeg.seed
                durationMs = activeSeg.durationMs
                state = nextState
                stage = "done"
            }
            val stillCurrent = synchronized(stateLock) {
                val decision = if (shouldStartTrack) {
                    beginInitialTrackLocked(
                        isPlaybackCurrent = genGuard.isPlaybackCurrent(myPlayGen),
                        isSameTrack = currentTrack === track,
                        isDestroyed = destroyed.get(),
                        isPaused = pauseSignal.paused,
                        currentState = state,
                        onPublish = publish,
                        onPlay = { runCatching { track.play() } },
                    )
                } else {
                    reuseTrackHandoffLocked(
                        isPlaybackCurrent = genGuard.isPlaybackCurrent(myPlayGen),
                        isSameTrack = currentTrack === track,
                        isDestroyed = destroyed.get(),
                        isPaused = pauseSignal.paused,
                        currentState = state,
                        onPublish = publish,
                        onPauseTrack = { runCatching { track.pause() } },
                    )
                }
                decision.isCurrent
            }
            if (!stillCurrent) break
            pushState(expectedPlaybackGen = myPlayGen)

            var nextSeg: BufferedMusicSegment? = null
            var nextOffset = 0
            val pcm = current.pcm
            val fadeBytes = minOf(StereoCrossfadeMixer.DEFAULT_CROSSFADE_BYTES, pcm.size / 2)
            var lastEmitMs = 0L

            while (offset < pcm.size && genGuard.isPlaybackCurrent(myPlayGen) && !writeFailed) {
                pauseSignal.awaitIfPaused { !genGuard.isPlaybackCurrent(myPlayGen) }
                if (!genGuard.isPlaybackCurrent(myPlayGen)) break

                if (pauseSignal.consumeCrossfade() ||
                    (pcm.size - offset <= fadeBytes && bufferedNext != null)
                ) {
                    val candidate = synchronized(stateLock) {
                        val b = bufferedNext
                        bufferedNext = null
                        b
                    }
                    if (candidate != null) {
                        // R3 P2-1: Serialize track.play() inside stateLock against concurrent pause()/stop().
                        startCrossfadeTrackIfAllowed(
                            lock = stateLock,
                            canStart = {
                                canTransitionCrossfadeToPlaying(
                                    isPlaybackCurrent = genGuard.isPlaybackCurrent(myPlayGen),
                                    isSameTrack = currentTrack === track,
                                    isDestroyed = destroyed.get(),
                                    isPaused = pauseSignal.paused,
                                    currentState = state,
                                )
                            },
                            onStart = {
                                state = "playing"
                                runCatching { track.play() }
                            },
                        )
                        val remain = (pcm.size - offset).coerceAtMost(StereoCrossfadeMixer.DEFAULT_CROSSFADE_BYTES)
                        val blendLen = minOf(remain, candidate.pcm.size)
                        val prefixLen = remain - blendLen
                        if (prefixLen > 0 && !writePcmRange(track, pcm, offset, prefixLen, stepBytes, myPlayGen)) {
                            writeFailed = true
                            break
                        }
                        val tailA = pcm.copyOfRange(offset + prefixLen, offset + remain)
                        val headB = candidate.pcm.copyOfRange(0, blendLen)
                        val blended = StereoCrossfadeMixer.crossfadeBytes(tailA, headB)
                        if (!writePcmRange(track, blended, 0, blended.size, stepBytes, myPlayGen)) {
                            writeFailed = true
                            break
                        }
                        nextSeg = candidate
                        nextOffset = blended.size
                        break
                    }
                }

                val writeLen = minOf(stepBytes, pcm.size - offset)
                val written = writeChunkExact(track, pcm, offset, writeLen, myPlayGen)
                if (written < 0) {
                    writeFailed = true
                    break
                }
                if (written == 0) break
                offset += written
                val posUpdated = synchronized(stateLock) {
                    if (!destroyed.get() && genGuard.isPlaybackCurrent(myPlayGen)) {
                        positionMs = bytesToDurationMs(offset.toLong())
                        true
                    } else {
                        false
                    }
                }
                if (posUpdated) {
                    val now = System.currentTimeMillis()
                    if (now - lastEmitMs >= 120L) {
                        lastEmitMs = now
                        pushState(expectedPlaybackGen = myPlayGen)
                    }
                }
            }
            if (nextSeg == null && !writeFailed && genGuard.isPlaybackCurrent(myPlayGen)) {
                synchronized(stateLock) {
                    if (genGuard.isPlaybackCurrent(myPlayGen) && pauseSignal.consumeCrossfade() && bufferedNext != null) {
                        nextSeg = bufferedNext
                        bufferedNext = null
                        nextOffset = 0
                    } else if (genGuard.isPlaybackCurrent(myPlayGen)) {
                        playLoopExiting = true
                    }
                }
            }
            current = nextSeg
            offset = nextOffset
            currentIsPrebuffered = true
        }
        if (writeFailed) {
            val err = synchronized(stateLock) { lastError ?: "AUDIO_WRITE_FAILED" }
            abortPlaybackFailure(myPlayGen, err, null)
            return
        }
        if (genGuard.isPlaybackCurrent(myPlayGen)) {
            runCatching { track.stop() }
            var shouldEmit = false
            synchronized(stateLock) {
                if (genGuard.isPlaybackCurrent(myPlayGen)) {
                    npuReleased = false
                    state = "idle"
                    amplitude = 0.0
                    shouldEmit = true
                }
            }
            if (shouldEmit) {
                pushState(expectedPlaybackGen = myPlayGen, forceServiceSync = true)
            }
        }
    }

    private fun writeChunkExact(
        track: AudioTrack,
        data: ByteArray,
        start: Int,
        length: Int,
        myPlayGen: Long,
    ): Int {
        var done = 0
        var zeroRetries = 0
        while (done < length && genGuard.isPlaybackCurrent(myPlayGen)) {
            pauseSignal.awaitIfPaused { !genGuard.isPlaybackCurrent(myPlayGen) }
            if (!genGuard.isPlaybackCurrent(myPlayGen)) break
            val written = writeAudioSafely(
                writeBlock = { track.write(data, start + done, length - done) },
                onException = { err ->
                    synchronized(stateLock) {
                        if (genGuard.isPlaybackCurrent(myPlayGen)) {
                            lastError = err
                        }
                    }
                },
            )
            when {
                written < 0 -> {
                    synchronized(stateLock) {
                        if (genGuard.isPlaybackCurrent(myPlayGen)) {
                            lastError = "AUDIO_WRITE_FAILED:$written"
                        }
                    }
                    return -1
                }
                written == 0 -> {
                    if (destroyed.get() || !genGuard.isPlaybackCurrent(myPlayGen)) return done
                    // P2-1: Persistent zero-byte writes are fatal playback errors per P1-6.
                    if (++zeroRetries > MAX_ZERO_WRITE_RETRIES) {
                        synchronized(stateLock) {
                            if (genGuard.isPlaybackCurrent(myPlayGen)) {
                                lastError = "AUDIO_WRITE_STALLED"
                            }
                        }
                        return -1
                    }
                    try { Thread.sleep(10L) } catch (_: InterruptedException) { return done }
                }
                else -> {
                    zeroRetries = 0
                    val rms = StereoCrossfadeMixer.rmsAmplitude(data, start + done, written)
                    synchronized(stateLock) {
                        if (!destroyed.get() && genGuard.isPlaybackCurrent(myPlayGen)) {
                            rolling.append(data, start + done, written)
                            amplitude = rms
                        }
                    }
                    done += written
                }
            }
        }
        return done
    }

    private fun writePcmRange(
        track: AudioTrack,
        data: ByteArray,
        start: Int,
        length: Int,
        stepBytes: Int,
        myPlayGen: Long,
    ): Boolean {
        var off = start
        val end = (start + length).coerceAtMost(data.size)
        while (off < end && genGuard.isPlaybackCurrent(myPlayGen)) {
            val n = minOf(stepBytes, end - off)
            val written = writeChunkExact(track, data, off, n, myPlayGen)
            if (written < 0) return false
            if (written == 0) break
            off += written
        }
        return true
    }
}
