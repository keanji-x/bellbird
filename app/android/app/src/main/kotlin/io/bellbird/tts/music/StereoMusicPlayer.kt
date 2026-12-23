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
import java.io.File
import java.nio.ByteBuffer
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.RejectedExecutionException
import java.util.concurrent.ScheduledFuture
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong

internal enum class StartSegmentOutcome {
    STARTED,
    RELOADING,
    FAILED,
}

/** 48 kHz Stereo `AudioTrack` player with serialized generation, prebuffering, 2 s equal-power crossfade, and 30 s ring buffer. */
internal class StereoMusicPlayer(
    private val appContext: Context,
    private val emitEvent: (Map<String, Any?>) -> Unit,
) : MusicMediaCallback {
    private val mainHandler = Handler(Looper.getMainLooper())
    private val favorites = MusicFavoritesStore(File(appContext.filesDir, "music_favorites"))
    private val rolling = RollingStereoPcmBuffer()
    private val genExecutor = Executors.newSingleThreadExecutor { Thread(it, "BellbirdMusicGen").apply { isDaemon = true } }
    private val warmupExecutor = Executors.newSingleThreadExecutor { Thread(it, "BellbirdMusicWarmup").apply { isDaemon = true } }
    private val prebufferExecutor = Executors.newFixedThreadPool(2) { Thread(it, "BellbirdMusicPrebuf").apply { isDaemon = true } }
    private val playExecutor = Executors.newSingleThreadExecutor { Thread(it, "BellbirdMusicPlay").apply { isDaemon = true } }
    private val pollExecutor = Executors.newSingleThreadScheduledExecutor { Thread(it, "BellbirdMusicPoll").apply { isDaemon = true } }

    private val genGuard = MusicGenerationGuard()
    private val producerGen = AtomicLong(0L)
    private val livenessTransitionSeq = AtomicLong(0L)
    private val prebufferNpuHandoff = PrebufferNpuHandoff()
    private val pauseSignal = PauseCrossfadeSignal()
    private val thermalGate = MusicPrebufferThermalGate()
    private val activePlayLoop = AtomicBoolean(false)
    private val destroyed = AtomicBoolean(false)
    private val remoteActionSeq = AtomicLong(0L)
    private var snapshotSeq: Long = 0L
    @Volatile private var lastDispatchedStateSeq: Long = 0L
    @Volatile private var lastServiceDispatchedStateSeq: Long = 0L
    private val stateLock = Any()
    private val warmupCoord = MusicWarmupCoordinator(stateLock)
    private val inFlightHandles = HashSet<StreamProducerHandle>()
    private val streamDrainTracker = InFlightStreamTracker()
    private val reloadDrainGate = ReloadDrainGate()
    @Volatile private var activeForegroundHandle: StreamProducerHandle? = null
    private var activePrebufferHandle: StreamProducerHandle? = null
    @Volatile private var pendingStreamingHandoff: StreamProducerHandle? = null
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

    private fun submitTaskSafe(executor: ExecutorService, task: Runnable): Boolean =
        synchronized(stateLock) { submitRunnableIfNotDestroyed(destroyed, executor, task) }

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
        activePrebufferHandle = null
        activePrebufferTask = null
        prebufferInFlight = false
        activePrebufferSegmentId = ""
        resetPrebufferProgressLocked()
        if (clearBufferedNext) {
            bufferedNext = null
            if (shouldClearBufferingPausedOnPrebufferClear(
                    clearBufferedNext = true,
                    awaitingForegroundStart = isAwaitingForegroundStartLocked(),
                )
            ) {
                bufferingPaused = false
            }
        }
    }

    /** Lock-free cancel marks safe to invoke inside `withLivenessTransition`. */
    private fun markAllHandlesCancelledLocked() {
        pendingStreamingHandoff?.markCancelled()
        activeForegroundHandle?.markCancelled()
        activePrebufferHandle?.markCancelled()
        for (h in inFlightHandles) {
            h.markCancelled()
        }
    }

    private fun cancelAllHandlesLocked() {
        pendingStreamingHandoff?.cancel()
        pendingStreamingHandoff = null
        activeForegroundHandle?.cancel()
        activeForegroundHandle = null
        activePrebufferHandle?.cancel()
        activePrebufferHandle = null
        for (h in inFlightHandles) {
            h.cancel()
        }
    }

    private fun isPrebufferReadyForStreamingHandoffLocked(): Boolean {
        val prebuf = activePrebufferHandle ?: return false
        return prebuf.readyForStreamingHandoff &&
            !prebuf.promotedToForeground &&
            !prebuf.isCancelled &&
            !prebuf.isRetired
    }

    /** Caller must hold `stateLock`. Validates `activePrebufferHandle` against the current
     *  generation FIRST, then atomically advances `playGen` (when [advancePlaybackGen] is true),
     *  advances `producerGen`, retires any old foreground handle, and promotes inside a single
     *  [withLivenessTransition] seqlock bracket. */
    private fun promotePrebufferToForegroundLocked(
        advancePlaybackGen: Boolean,
        retireOldForeground: Boolean = true,
    ): PromotionCommitResult? {
        val committed = promoteActivePrebufferAtomicLocked(
            destroyed = destroyed.get(),
            thermalAllowed = thermalGate.canStartPrebuffer(),
            prebuf = activePrebufferHandle,
            activeForeground = activeForegroundHandle,
            genGuard = genGuard,
            producerGen = producerGen,
            livenessTransitionSeq = livenessTransitionSeq,
            advancePlaybackGen = advancePlaybackGen,
            retireOldForeground = retireOldForeground,
        ) ?: return null
        activeForegroundHandle = committed.handle
        clearPrebufferLocked(clearBufferedNext = false)
        launchingBufferedNext = false
        bufferingPaused = false
        npuReleased = committed.handle.npuReleased
        thermalGate.wakeAll()
        return committed
    }

    private fun takeOrPromoteStreamingHandoffLocked(
        myPlayGen: Long,
        allowPromoteFromPrebuffer: Boolean,
    ): StreamProducerHandle? {
        val pending = pendingStreamingHandoff
        if (pending != null) {
            pendingStreamingHandoff = null
            return if (!destroyed.get() && genGuard.isPlaybackCurrent(myPlayGen) && !pending.isCancelled) {
                pending
            } else {
                null
            }
        }
        if (!allowPromoteFromPrebuffer) return null
        return promotePrebufferToForegroundLocked(advancePlaybackGen = false)?.handle
    }

    private fun isAwaitingForegroundStartLocked(): Boolean =
        state == "generating" && activeForegroundHandle?.awaitingForegroundStart == true

    /** Caller must hold `stateLock`. Eagerly promotes an active un-gated background prebuffer
     *  into foreground buffering (`state="generating"`) on natural EOF so its background slot is
     *  freed immediately and its NPU release advertises `npuReleased=true` with zero bubble. */
    private fun tryEagerPromoteToBufferingLocked(): StreamProducerHandle? {
        if (destroyed.get() ||
            explicitlyStopped ||
            bufferingPaused ||
            pauseSignal.paused ||
            !thermalGate.canStartPrebuffer()
        ) {
            return null
        }
        val promotedStage = prebufferStage.takeIf { it.isNotBlank() && it != "done" }
        val promotedCur = prebufferStageCurrent
        val promotedTot = prebufferStageTotal
        val committed = promoteActivePrebufferAtomicLocked(
            destroyed = destroyed.get(),
            thermalAllowed = thermalGate.canStartPrebuffer(),
            prebuf = activePrebufferHandle,
            activeForeground = activeForegroundHandle,
            genGuard = genGuard,
            producerGen = producerGen,
            livenessTransitionSeq = livenessTransitionSeq,
            advancePlaybackGen = true,
            retireOldForeground = true,
            requireReadyForHandoff = false,
            awaitForegroundStart = true,
        ) ?: return null
        val h = committed.handle
        activeForegroundHandle = h
        clearPrebufferLocked(clearBufferedNext = false)
        launchingBufferedNext = false
        bufferingPaused = false
        playLoopExiting = true
        lastError = null
        activeSegmentId = h.segment.segmentId
        activePresetId = h.segment.presetId
        activeSeed = h.segment.seed
        durationMs = h.segment.estimatedDurationMs
        positionMs = 0L
        amplitude = 0.0
        state = "generating"
        stage = promotedStage ?: if (h.npuReleased) "decoding_audio" else "encoding_text"
        stageCurrent = if (promotedStage != null) promotedCur else 0L
        stageTotal = if (promotedStage != null) promotedTot else 0L
        npuReleased = h.npuReleased
        lastForegroundEofMs = SystemClock.elapsedRealtime()
        thermalGate.wakeAll()
        return h
    }

    private fun consumeForegroundEofGapMs(): Long {
        val eofMs = synchronized(stateLock) {
            val v = lastForegroundEofMs
            lastForegroundEofMs = 0L
            v
        }
        if (eofMs <= 0L) return -1L
        return (SystemClock.elapsedRealtime() - eofMs).coerceAtLeast(0L)
    }

    private fun launchEagerPromotedForeground(
        handle: StreamProducerHandle,
        stopPoller: () -> Unit,
    ) {
        stopPoller()
        val gapMs = consumeForegroundEofGapMs()
        if (gapMs >= 0L) {
            Log.i("BellbirdMusic", "handoff_gap_ms seg=${handle.segment.segmentId} gap_ms=$gapMs")
        }
        pushState(expectedPlaybackGen = handle.activePlayGen, forceServiceSync = true)
        if (!submitSafe(playExecutor) { launchTrackLoop(ActivePlayItem.Streaming(handle), handle.activePlayGen) }) {
            synchronized(stateLock) {
                if (activeForegroundHandle === handle) {
                    activeForegroundHandle = null
                }
            }
            handle.cancel()
        }
    }

    private fun handleEagerPromotedExit(track: AudioTrack, eager: StreamProducerHandle) {
        runCatching { track.stop() }
        Log.i(
            "BellbirdMusic",
            "promote_buffering seg=${eager.segment.segmentId} npu_released=${eager.npuReleased} gate_opened=${eager.startGateOpened}",
        )
        val launchNow = synchronized(stateLock) {
            if (eager.startGateOpened &&
                eager.awaitingForegroundStart &&
                !eager.isStaleLocked(destroyed.get(), genGuard, producerGen.get()) &&
                eager.claimForegroundStart()
            ) {
                val paused = pauseSignal.paused || bufferingPaused
                bufferingPaused = false
                durationMs = eager.segment.estimatedDurationMs
                npuReleased = eager.npuReleased
                state = if (paused) "paused" else "playing"
                stage = "done"
                stageCurrent = stageTotal
                true
            } else {
                false
            }
        }
        if (launchNow) {
            launchEagerPromotedForeground(eager, stopPoller = {})
        } else {
            pushState(expectedPlaybackGen = eager.activePlayGen, forceServiceSync = true)
        }
    }

    @Volatile private var bufferingPaused: Boolean = false
    @Volatile private var launchingBufferedNext: Boolean = false
    @Volatile private var npuReleased: Boolean = false
    @Volatile private var lastForegroundEofMs: Long = 0L
    @Volatile private var lastError: String? = null
    @Volatile private var currentTrack: AudioTrack? = null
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
                (requireStreamingMatch && streaming != null && activeForegroundHandle?.segment !== streaming)
            ) {
                return@synchronized (null to null)
            }
            val (newGen, task) = run {
                val t = activePrebufferTask
                val g = withLivenessTransition(livenessTransitionSeq) {
                    producerGen.incrementAndGet()
                    val inv = genGuard.invalidateAll()
                    markAllHandlesCancelledLocked()
                    inv
                }
                launchingBufferedNext = false
                bufferingPaused = false
                npuReleased = false
                lastError = errorCode
                state = "error"
                amplitude = 0.0
                pauseSignal.reset()
                cancelAllHandlesLocked()
                streaming?.cancel()
                prebufferNpuHandoff.wakeAll()
                clearPrebufferLocked()
                g to t
            }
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
        var levelName = "normal"
        val (cancelledTask, isCritical, syncIdle) = synchronized(stateLock) {
            if (destroyed.get()) return
            val advice = thermalGate.updateStatus(status)
            levelName = advice.levelName
            if (advice.perfDegraded) {
                warmupCoord.cancelActive()
            }
            if (!advice.allowPrebuffer) {
                val prebuf = activePrebufferHandle
                val task = activePrebufferTask
                if (prebuf != null && !prebuf.promotedToForeground) {
                    withLivenessTransition(livenessTransitionSeq) {
                        genGuard.nextPrebuffer()
                        prebuf.markCancelled()
                    }
                    prebuf.cancel()
                    clearPrebufferLocked()
                    Triple(task, true, state == "idle")
                } else if (task != null) {
                    withLivenessTransition(livenessTransitionSeq) {
                        genGuard.nextPrebuffer()
                    }
                    clearPrebufferLocked()
                    Triple(task, true, state == "idle")
                } else {
                    Triple(null, true, state == "idle")
                }
            } else {
                Triple(null, false, false)
            }
        }
        Log.i("BellbirdMusic", "thermal_change status=$status level=$levelName allow_prebuf=${!isCritical}")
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
                activePrebufferHandle?.takeIf { !it.promotedToForeground }?.cancel()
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
                hasBufferedNext = bufferedNext != null || isPrebufferReadyForStreamingHandoffLocked(),
                positionMs = positionMs,
                durationMs = durationMs,
                bufferingPaused = bufferingPaused,
                launchingBufferedNext = launchingBufferedNext,
                awaitingForegroundStart = isAwaitingForegroundStartLocked(),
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
                postStateSnapshot(
                    capturedPlaybackGen = currentGen,
                    capturedPrebufferGen = expectedPrebufferGen,
                    onlyIfGenerating = onlyIfGenerating,
                    stateSeq = stateSeq,
                    readLastDispatched = { lastServiceDispatchedStateSeq },
                    writeLastDispatched = { lastServiceDispatchedStateSeq = it },
                    dispatch = { MusicPlaybackService.syncState(appContext, mediaSnap) },
                )
            }
            postStateSnapshot(
                capturedPlaybackGen = currentGen,
                capturedPrebufferGen = expectedPrebufferGen,
                onlyIfGenerating = onlyIfGenerating,
                stateSeq = stateSeq,
                readLastDispatched = { lastDispatchedStateSeq },
                writeLastDispatched = { lastDispatchedStateSeq = it },
                dispatch = { emitEvent(snapshot) },
            )
            stateSeq
        }
    }

    private fun postStateSnapshot(
        capturedPlaybackGen: Long,
        capturedPrebufferGen: Long?,
        onlyIfGenerating: Boolean,
        stateSeq: Long?,
        readLastDispatched: () -> Long,
        writeLastDispatched: (Long) -> Unit,
        dispatch: () -> Unit,
    ) {
        mainHandler.post {
            val allowed = synchronized(stateLock) {
                val ok = shouldDispatchSnapshot(
                    capturedPlaybackGen = capturedPlaybackGen,
                    currentPlaybackGen = genGuard.currentPlayback(),
                    destroyed = destroyed.get(),
                    onlyIfGenerating = onlyIfGenerating,
                    currentState = state,
                    capturedPrebufferGen = capturedPrebufferGen,
                    currentPrebufferGen = genGuard.currentPrebuffer(),
                    eventSeq = stateSeq,
                    lastDispatchedSeq = readLastDispatched(),
                )
                if (ok && stateSeq != null) {
                    writeLastDispatched(stateSeq)
                }
                ok
            }
            if (allowed) {
                dispatch()
            }
        }
    }

    override fun onRemotePlay() {
        resumeUnified(remoteAction = "play", emitEvent = true)
    }

    private sealed class CrossfadePlan {
        data class LaunchBuffered(val segment: BufferedMusicSegment, val playGen: Long) : CrossfadePlan()
        data class LaunchStreaming(val handle: StreamProducerHandle, val playGen: Long) : CrossfadePlan()
        object SignaledLoop : CrossfadePlan()
        data class Rejected(val code: String) : CrossfadePlan()
    }

    /** Caller must hold `stateLock`. Atomically checks stop/pause/candidate and reserves any launch. */
    private fun prepareCrossfadeOrPromotionLocked(automatic: Boolean): CrossfadePlan {
        if (destroyed.get()) return CrossfadePlan.Rejected("DESTROYED")
        if (isAutomaticHandoffBlockedByStop(automatic, explicitlyStopped)) {
            return CrossfadePlan.Rejected("STOPPED")
        }
        if (isAutomaticHandoffBlockedByPause(
                automatic = automatic,
                bufferingPaused = bufferingPaused,
                pauseSignalPaused = pauseSignal.paused,
                state = state,
            )
        ) {
            return CrossfadePlan.Rejected("PAUSED")
        }
        val hasBuffered = bufferedNext != null
        val hasStreamingReady = isPrebufferReadyForStreamingHandoffLocked()
        if (!hasBuffered && !hasStreamingReady) {
            if (isAutomaticHandoffAlreadyActive(
                    automatic = automatic,
                    launchingBufferedNext = launchingBufferedNext,
                    state = state,
                    activePlayLoop = activePlayLoop.get(),
                    playLoopExiting = playLoopExiting,
                )
            ) {
                return CrossfadePlan.Rejected("ALREADY_PLAYING")
            }
            return CrossfadePlan.Rejected("NO_BUFFERED_SEGMENT")
        }

        if (hasBuffered) {
            val loopAbsent = !activePlayLoop.get() || playLoopExiting
            val oldFg = activeForegroundHandle
            var launchGen = 0L
            withLivenessTransition(livenessTransitionSeq) {
                if (oldFg != null) {
                    producerGen.incrementAndGet()
                    oldFg.markRetired()
                }
                if (loopAbsent) {
                    launchGen = genGuard.nextPlayback()
                }
            }
            if (oldFg != null) {
                oldFg.retire()
                activeForegroundHandle = null
            }
            bufferingPaused = false
            if (loopAbsent) {
                val seg = bufferedNext ?: return CrossfadePlan.Rejected("NO_BUFFERED_SEGMENT")
                bufferedNext = null
                launchingBufferedNext = true
                playLoopExiting = false
                if (state == "paused") state = "idle"
                applyCrossfadePauseSignal(pauseSignal, loopAbsent = true)
                return CrossfadePlan.LaunchBuffered(seg, launchGen)
            }
            applyCrossfadePauseSignal(pauseSignal, loopAbsent = false) {
                runCatching { currentTrack?.play() }
            }
            return CrossfadePlan.SignaledLoop
        }

        val loopAbsent = !activePlayLoop.get() || playLoopExiting
        val committed = promotePrebufferToForegroundLocked(
            advancePlaybackGen = loopAbsent,
            retireOldForeground = true,
        ) ?: return CrossfadePlan.Rejected("NO_BUFFERED_SEGMENT")
        return if (loopAbsent) {
            if (state == "paused") state = "idle"
            applyCrossfadePauseSignal(pauseSignal, loopAbsent = true)
            launchingBufferedNext = true
            playLoopExiting = false
            CrossfadePlan.LaunchStreaming(committed.handle, committed.playGen)
        } else {
            pendingStreamingHandoff = committed.handle
            applyCrossfadePauseSignal(pauseSignal, loopAbsent = false) {
                runCatching { currentTrack?.play() }
            }
            CrossfadePlan.SignaledLoop
        }
    }

    private fun executeCrossfadePlan(plan: CrossfadePlan): Pair<Boolean, String> = when (plan) {
        is CrossfadePlan.Rejected -> false to plan.code
        CrossfadePlan.SignaledLoop -> true to "OK"
        is CrossfadePlan.LaunchBuffered -> {
            val item = ActivePlayItem.Buffered(plan.segment, 0, isPrebuffered = true)
            if (!submitSafe(playExecutor) { launchTrackLoop(item, plan.playGen) }) {
                synchronized(stateLock) { launchingBufferedNext = false }
                false to "DESTROYED"
            } else {
                true to "OK"
            }
        }
        is CrossfadePlan.LaunchStreaming -> {
            val item = ActivePlayItem.Streaming(plan.handle)
            if (!submitSafe(playExecutor) { launchTrackLoop(item, plan.playGen) }) {
                synchronized(stateLock) {
                    launchingBufferedNext = false
                    if (activeForegroundHandle === plan.handle) {
                        activeForegroundHandle = null
                    }
                }
                plan.handle.cancel()
                false to "DESTROYED"
            } else {
                true to "OK"
            }
        }
    }

    // R4 P1-1 / R2 P2-1: Single unified resume path selecting and reserving any LAUNCH_BUFFERED
    // candidate atomically inside the same stateLock critical section.
    private fun resumeUnified(remoteAction: String?, emitEvent: Boolean): Long? {
        if (destroyed.get()) return null
        var launchPlan: CrossfadePlan? = null
        var remoteHandled = false
        var changedToWait = false
        synchronized(stateLock) {
            when (
                resolveMusicResumeAction(
                    bufferingPaused = bufferingPaused,
                    hasBufferedNext = bufferedNext != null || isPrebufferReadyForStreamingHandoffLocked(),
                    prebufferInFlight = prebufferInFlight,
                    state = state,
                    launchingBufferedNext = launchingBufferedNext,
                    pauseSignalPaused = pauseSignal.paused,
                    awaitingForegroundStart = isAwaitingForegroundStartLocked(),
                )
            ) {
                MusicResumeAction.LAUNCH_BUFFERED -> {
                    bufferingPaused = false
                    val plan = prepareCrossfadeOrPromotionLocked(automatic = false)
                    if (plan is CrossfadePlan.Rejected) {
                        if (!destroyed.get() && prebufferInFlight) {
                            pauseSignal.resume()
                            changedToWait = true
                            remoteHandled = true
                        } else {
                            remoteHandled = false
                        }
                    } else {
                        launchPlan = plan
                        remoteHandled = true
                    }
                }
                MusicResumeAction.WAIT_FOR_PREBUFFER -> {
                    bufferingPaused = false
                    pauseSignal.resume()
                    remoteHandled = true
                    changedToWait = true
                }
                MusicResumeAction.CLEAR_LAUNCHING_PAUSE -> {
                    // B is already committed onto playExecutor for this playback generation
                    // (or eagerly promoted and awaiting StartGate): clear bufferingPaused and
                    // pauseSignal without calling track.play() on any retiring track.
                    bufferingPaused = false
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
                    val outcome = handleResumeNoneLocked(
                        bufferingPaused = bufferingPaused,
                        state = state,
                        remoteAction = remoteAction,
                        pauseSignal = pauseSignal,
                        onClearBufferingPaused = { bufferingPaused = false },
                    )
                    if (outcome.shouldReturnNull) return null
                    remoteHandled = outcome.remoteHandled
                }
            }
        }
        val planToRun = launchPlan
        if (planToRun != null) {
            val (ok, _) = executeCrossfadePlan(planToRun)
            if (!ok) {
                synchronized(stateLock) {
                    if (!destroyed.get() && prebufferInFlight) {
                        changedToWait = true
                        remoteHandled = true
                    } else {
                        remoteHandled = false
                    }
                }
            }
        }
        return if (emitEvent) {
            pushState(
                remoteAction = remoteAction,
                remoteHandled = remoteHandled,
                forceServiceSync = (remoteAction != null || planToRun != null || changedToWait),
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
            val awaitingFgStart = isAwaitingForegroundStartLocked()
            isLatePrebufferPause = shouldEnterBufferingPaused(
                state = state,
                prebufferInFlight = prebufferInFlight,
                hasBufferedNext = bufferedNext != null || isPrebufferReadyForStreamingHandoffLocked(),
                awaitingForegroundStart = awaitingFgStart,
            )
            if (isLatePrebufferPause) {
                // R3 P1-3 / P1-2: bufferingPaused is true during idle late-prebuffer wait
                // or promoted foreground StartGate wait; hold pauseSignal so StartGate
                // opening while paused launches the AudioTrack paused.
                bufferingPaused = true
                if (awaitingFgStart) {
                    pauseSignal.pause()
                    runCatching { currentTrack?.pause() }
                    amplitude = 0.0
                }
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
        val prebufReady = isPrebufferReadyForStreamingHandoffLocked()
        val effectiveBufferedNext = (next != null) || prebufReady
        val effectiveBufferedMs = when {
            next != null -> next.durationMs
            prebufReady -> activePrebufferHandle?.segment?.appendedDurationMs ?: 0L
            else -> 0L
        }
        val isBufferingPaused = resolveEffectiveBufferingPaused(
            state = state,
            bufferingPaused = bufferingPaused,
            prebufferInFlight = prebufferInFlight,
            hasBufferedNext = effectiveBufferedNext,
            awaitingForegroundStart = isAwaitingForegroundStartLocked(),
        )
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
            "bufferedNext" to effectiveBufferedNext,
            "bufferedMs" to effectiveBufferedMs,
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
                    !reloadDrainGate.isDraining() &&
                    state == "idle" &&
                    !thermalGate.currentAdvice().perfDegraded
            },
            cancelFn = { tokenSlot.cancel() },
        ) ?: return
        val warmupTask = WarmupRunnable(
            ticket = ticket,
            onSkipped = { warmupCoord.finish(ticket, succeeded = false) },
        ) {
            val startMs = SystemClock.elapsedRealtime()
            var outcome = "skipped"
            var succeeded = false
            var finishModelGen = initialModelGen
            try {
                val stillIdle = synchronized(stateLock) {
                    !destroyed.get() &&
                        !reloadDrainGate.isDraining() &&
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
                        try {
                            if (streamPtr != 0L) {
                                EngineBridge.nativeMusicStreamFree(streamPtr)
                            }
                        } finally {
                            tokenSlot.detachAndFree()
                        }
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
            if (destroyed.get() || warmupExecutor.isShutdown) {
                false
            } else {
                try {
                    warmupExecutor.execute(warmupTask)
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

    fun startSegment(requestJson: String, segmentId: String, presetId: String, seed: Long): StartSegmentOutcome {
        val myPlayGen: Long
        val myProducerGen: Long
        val estimatedMs = parseEstimatedDurationMs(requestJson)
        val hasRollingRef = parseContinueRolling(requestJson)
        val streamingSeg = StreamingMusicSegment(
            segmentId = segmentId,
            presetId = presetId,
            seed = seed,
            estimatedDurationMs = estimatedMs,
            hasRollingReference = hasRollingRef,
        )
        val fgHandle: StreamProducerHandle
        synchronized(stateLock) {
            if (destroyed.get()) return StartSegmentOutcome.FAILED
            if (reloadDrainGate.isDraining()) return StartSegmentOutcome.RELOADING
            val (pg, prg) = withLivenessTransition(livenessTransitionSeq) {
                val nextPlayGen = genGuard.nextPlayback()
                val nextProdGen = producerGen.incrementAndGet()
                markAllHandlesCancelledLocked()
                nextPlayGen to nextProdGen
            }
            explicitlyStopped = false
            pauseSignal.reset()
            thermalGate.wakeAll()
            prebufferNpuHandoff.wakeAll()
            cancelAllHandlesLocked()
            clearPrebufferLocked()
            bufferingPaused = false
            launchingBufferedNext = false
            npuReleased = false
            lastForegroundEofMs = 0L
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
            val handle = StreamProducerHandle(
                segment = streamingSeg,
                tokenSlot = NativeCancelTokenSlot(EngineBridge::nativeCancel, EngineBridge::nativeCancelTokenFree),
                streamSlot = ActiveStreamSlot(EngineBridge::nativeMusicStreamFree),
                initialPlayGen = pg,
                initialProducerGen = prg,
                isBackgroundInitial = false,
            )
            activeForegroundHandle = handle
            if (inFlightHandles.add(handle)) {
                streamDrainTracker.enter()
            }
            myPlayGen = pg
            myProducerGen = prg
            fgHandle = handle
        }
        pushState(expectedPlaybackGen = myPlayGen)

        // All foreground generation calls are serialized on genExecutor.
        val fgTask = TrackedStreamRunnable(
            onCleanup = {
                synchronized(stateLock) {
                    if (inFlightHandles.remove(fgHandle)) {
                        streamDrainTracker.leave()
                    }
                }
            },
        ) {
            val isProducerCurrent = {
                !fgHandle.isStale(destroyed::get, genGuard, producerGen::get, livenessTransitionSeq)
            }
            val proceed = synchronized(stateLock) {
                if (!isProducerCurrent()) return@synchronized false
                fgHandle.tokenSlot.reset()
                true
            }
            if (!proceed) {
                streamingSeg.cancel()
                return@TrackedStreamRunnable
            }
            if (!warmupCoord.awaitOrCancelForStart(
                    presetId = presetId,
                    shouldAbort = { !isProducerCurrent() },
                )
            ) {
                streamingSeg.cancel()
                return@TrackedStreamRunnable
            }
            runForegroundProducer(
                seg = streamingSeg,
                isCurrent = isProducerCurrent,
                produce = {
                    streamIntoSegment(
                        requestJson = requestJson,
                        handle = fgHandle,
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
                                submitSafe(playExecutor) { launchTrackLoop(ActivePlayItem.Streaming(fgHandle), myPlayGen) }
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
        val submitted = submitTaskSafe(genExecutor, fgTask)
        if (!submitted) {
            fgTask.cancelBeforeStart()
            synchronized(stateLock) {
                if (activeForegroundHandle === fgHandle) {
                    activeForegroundHandle = null
                }
            }
            fgHandle.cancel()
            return StartSegmentOutcome.FAILED
        }
        return StartSegmentOutcome.STARTED
    }

    fun prebufferNext(requestJson: String, segmentId: String, presetId: String, seed: Long) {
        var rejectedImmediately: PrebufferTaskState? = null
        var rejectedReason = "error"
        val estimatedMs = parseEstimatedDurationMs(requestJson)
        val hasRollingRef = parseContinueRolling(requestJson)
        val quad = synchronized(stateLock) {
            fun rejectLocked(reason: String): Array<Any>? {
                val t = PrebufferTaskState(genGuard.currentPlayback(), genGuard.nextPrebuffer().second, segmentId)
                activePrebufferHandle?.takeIf { !it.promotedToForeground }?.cancel()
                clearPrebufferLocked()
                rejectedImmediately = t
                rejectedReason = reason
                return null
            }
            when (
                evaluatePrebufferAdmission(
                    destroyed = destroyed.get(),
                    state = state,
                    thermalAllowed = thermalGate.canStartPrebuffer(),
                    explicitlyStopped = explicitlyStopped || reloadDrainGate.isDraining(),
                )
            ) {
                PrebufferAdmissionResult.REJECT_DESTROYED -> return
                PrebufferAdmissionResult.REJECT_STOPPED -> rejectLocked("stopped")
                PrebufferAdmissionResult.REJECT_ERROR -> rejectLocked("error")
                PrebufferAdmissionResult.REJECT_THERMAL -> rejectLocked("thermal_critical")
                PrebufferAdmissionResult.ACCEPT -> {
                    thermalGate.wakeAll()
                    // Cancel ONLY an unpromoted prior prebuffer; a promoted handle now lives on
                    // `activeForegroundHandle` with its own token/stream slots and continues draining GPU.
                    activePrebufferHandle?.takeIf { !it.promotedToForeground }?.cancel()
                    bufferedNext = null
                    resetPrebufferProgressLocked()
                    val (pg, bg) = withLivenessTransition(livenessTransitionSeq) {
                        genGuard.nextPrebuffer()
                    }
                    val t = PrebufferTaskState(pg, bg, segmentId)
                    val seg = StreamingMusicSegment(
                        segmentId = segmentId,
                        presetId = presetId,
                        seed = seed,
                        estimatedDurationMs = estimatedMs,
                        hasRollingReference = hasRollingRef,
                    )
                    val h = StreamProducerHandle(
                        segment = seg,
                        tokenSlot = NativeCancelTokenSlot(EngineBridge::nativeCancel, EngineBridge::nativeCancelTokenFree),
                        streamSlot = ActiveStreamSlot(EngineBridge::nativeMusicStreamFree),
                        initialPlayGen = pg,
                        initialProducerGen = 0L,
                        initialPrebufferGen = bg,
                        prebufferTask = t,
                        isBackgroundInitial = true,
                    )
                    activePrebufferHandle = h
                    if (inFlightHandles.add(h)) {
                        streamDrainTracker.enter()
                    }
                    activePrebufferTask = t
                    prebufferInFlight = true
                    activePrebufferSegmentId = segmentId
                    arrayOf(pg, bg, t, h)
                }
            }
        }
        val rejected = rejectedImmediately
        if (rejected != null) {
            emitPrebufferCancelledOnce(rejected, rejectedReason)
            return
        }
        if (quad == null) return
        val myPlayGen = quad[0] as Long
        val myPrebufGen = quad[1] as Long
        val task = quad[2] as PrebufferTaskState
        val handle = quad[3] as StreamProducerHandle
        val isHandleStale = {
            handle.isStale(destroyed::get, genGuard, producerGen::get, livenessTransitionSeq)
        }
        val prebufTask = TrackedStreamRunnable(
            onCleanup = {
                synchronized(stateLock) {
                    if (inFlightHandles.remove(handle)) {
                        streamDrainTracker.leave()
                    }
                }
            },
        ) {
            val proceedCooldown = thermalGate.awaitCooldown(
                isCancelled = isHandleStale,
                shouldBypass = { handle.promotedToForeground },
            )
            var thermalRejectReason: String? = null
            var promotedAbort: Pair<Long, Long>? = null
            var syncIdle = false
            var emitCriticalOnCooldownExit = false
            val postAction = synchronized(stateLock) {
                val isStaleNow = handle.isStaleLocked(destroyed.get(), genGuard, producerGen.get())
                val promoted = handle.promotedToForeground
                if (proceedCooldown && !isStaleNow && !promoted) {
                    val advice = thermalGate.currentAdvice()
                    // R3 P2-1: Enforce normal-thermal gate during generating and 50%/70% thresholds during playing.
                    thermalRejectReason = prebufferThermalRejectionReason(
                        allowPrebuffer = advice.allowPrebuffer,
                        levelName = advice.levelName,
                        playerState = state,
                        positionMs = positionMs,
                        durationMs = durationMs,
                    )
                }
                val action = resolvePostCooldownAction(
                    proceedCooldown = proceedCooldown,
                    promotedToForeground = promoted,
                    isStale = isStaleNow,
                    thermalRejectReason = thermalRejectReason,
                )
                when (action) {
                    PostCooldownAction.PROCEED_AS_FOREGROUND,
                    PostCooldownAction.PROCEED_AS_BACKGROUND,
                    -> handle.tokenSlot.reset()
                    PostCooldownAction.ABORT_PROMOTED_FOREGROUND -> {
                        handle.segment.markError("MUSIC_CANCELLED")
                        promotedAbort = handle.activePlayGen to handle.activeProducerGen
                    }
                    PostCooldownAction.SKIP_STALE -> {
                        if (promoted) {
                            handle.segment.cancel()
                        }
                    }
                    PostCooldownAction.REJECT_BACKGROUND_THERMAL -> {
                        if (!proceedCooldown) {
                            val isCritical = !thermalGate.currentAdvice().allowPrebuffer
                            if (isCritical && !destroyed.get()) {
                                emitCriticalOnCooldownExit = true
                            } else {
                                if (activePrebufferTask === task) {
                                    handle.cancel()
                                    clearPrebufferLocked(clearBufferedNext = false)
                                }
                                syncIdle = !destroyed.get() && state == "idle" && genGuard.isPlaybackCurrent(myPlayGen)
                            }
                        }
                    }
                }
                action
            }
            when (postAction) {
                PostCooldownAction.ABORT_PROMOTED_FOREGROUND -> {
                    val abort = promotedAbort
                    if (abort != null) {
                        abortPlaybackFailure(
                            myPlayGen = abort.first,
                            errorCode = "MUSIC_CANCELLED",
                            streaming = handle.segment,
                            expectedProducerGen = abort.second,
                            requireStreamingMatch = true,
                        )
                    }
                    return@TrackedStreamRunnable
                }
                PostCooldownAction.SKIP_STALE -> return@TrackedStreamRunnable
                PostCooldownAction.REJECT_BACKGROUND_THERMAL -> {
                    if (!proceedCooldown) {
                        if (emitCriticalOnCooldownExit) {
                            emitPrebufferCancelledOnce(task, "thermal_critical")
                        } else if (syncIdle) {
                            pushState(expectedPlaybackGen = myPlayGen, forceServiceSync = true)
                        }
                    } else {
                        val reason = thermalRejectReason
                        if (reason != null && !destroyed.get()) {
                            emitPrebufferCancelledOnce(task, reason)
                        }
                    }
                    return@TrackedStreamRunnable
                }
                PostCooldownAction.PROCEED_AS_FOREGROUND,
                PostCooldownAction.PROCEED_AS_BACKGROUND,
                -> Unit
            }
            var postPermitThermalRejectReason: String? = null
            val startGateCoord = StartGateCoordinator(
                estimatedDurationMs = handle.segment.estimatedDurationMs,
                hasRollingReference = handle.segment.hasRollingReference,
                streamStartMs = SystemClock.elapsedRealtime(),
                nowMs = SystemClock::elapsedRealtime,
            )

            fun dispatchPromotedOrBackgroundGate(
                openedNow: Boolean,
                onNpuReleasedNow: Boolean,
                eof: Boolean,
                stopPoller: () -> Unit,
            ) {
                var readyInBg = false
                var launchFgNow = false
                var pushFgNpuReleased = false
                var pushFgGen = 0L
                synchronized(stateLock) {
                    if (handle.isStaleLocked(destroyed.get(), genGuard, producerGen.get())) {
                        return@synchronized
                    }
                    if (!handle.promotedToForeground) {
                        if (openedNow || onNpuReleasedNow) {
                            readyInBg = handle.tryMarkReadyForStreamingHandoffLocked(
                                destroyed = destroyed.get(),
                                genGuard = genGuard,
                                currentProducerGen = producerGen.get(),
                                thermalAllowed = thermalGate.canStartPrebuffer(),
                            )
                        }
                    } else {
                        if (onNpuReleasedNow && !npuReleased) {
                            npuReleased = true
                            pushFgNpuReleased = true
                            pushFgGen = handle.activePlayGen
                        }
                        if (handle.awaitingForegroundStart &&
                            (handle.startGateOpened || (eof && handle.segment.hasFirstChunk)) &&
                            handle.claimForegroundStart()
                        ) {
                            val paused = pauseSignal.paused || bufferingPaused
                            bufferingPaused = false
                            durationMs = handle.segment.estimatedDurationMs
                            npuReleased = handle.npuReleased
                            state = if (paused) "paused" else "playing"
                            stage = "done"
                            stageCurrent = stageTotal
                            launchFgNow = true
                            pushFgNpuReleased = false
                        }
                    }
                }
                when {
                    launchFgNow -> launchEagerPromotedForeground(handle, stopPoller)
                    readyInBg -> {
                        stopPoller()
                        pushState(
                            expectedPlaybackGen = myPlayGen,
                            expectedPrebufferGen = myPrebufGen,
                        )
                    }
                    pushFgNpuReleased -> {
                        pushState(expectedPlaybackGen = pushFgGen)
                    }
                }
            }

            val outcome = try {
                runNativeMusicStream(
                    requestJson = requestJson,
                    tokenSlot = handle.tokenSlot,
                    streamSlot = handle.streamSlot,
                    emitProgress = false,
                    expectedPlaybackGen = null,
                    requireGeneratingForProgress = false,
                    isBackgroundPrebuffer = true,
                    preOpenThermalReject = {
                        // R4 P2-2: Re-check thermal gate right after acquiring NPU permit, before openMusicStream.
                        synchronized(stateLock) {
                            if (handle.isStaleLocked(destroyed.get(), genGuard, producerGen.get()) ||
                                handle.promotedToForeground
                            ) {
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
                        var pushMode = 0 // 0=none, 1=bg, 2=fg
                        var fgGen = 0L
                        synchronized(stateLock) {
                            if (handle.isStaleLocked(destroyed.get(), genGuard, producerGen.get())) {
                                return@synchronized
                            }
                            if (handle.promotedToForeground) {
                                if (handle.awaitingForegroundStart && state == "generating") {
                                    val changed = hbStage != stage ||
                                        hbCur != stageCurrent ||
                                        hbTot != stageTotal
                                    stage = hbStage
                                    stageCurrent = hbCur
                                    stageTotal = hbTot
                                    if (changed && !pauseSignal.paused && !bufferingPaused) {
                                        pushMode = 2
                                        fgGen = handle.activePlayGen
                                    }
                                }
                            } else if (!handle.readyForStreamingHandoff) {
                                val changed = hbStage != prebufferStage ||
                                    hbCur != prebufferStageCurrent ||
                                    hbTot != prebufferStageTotal
                                prebufferStage = hbStage
                                prebufferStageCurrent = hbCur
                                prebufferStageTotal = hbTot
                                if (changed) pushMode = 1
                            }
                        }
                        when (pushMode) {
                            1 -> pushState(
                                expectedPlaybackGen = myPlayGen,
                                expectedPrebufferGen = myPrebufGen,
                            )
                            2 -> pushState(
                                expectedPlaybackGen = fgGen,
                                onlyIfGenerating = true,
                            )
                        }
                    },
                    isStale = isHandleStale,
                    onNpuActive = startGateCoord::onNpuActive,
                    onNpuReleased = { stopPoller ->
                        handle.npuReleased = true
                        val openedNow = if (!handle.promotedToForeground || handle.awaitingForegroundStart) {
                            startGateCoord.onNpuReleased(
                                npuReleased = handle.npuReleased,
                                onOpened = { handle.startGateOpened = true },
                            )
                        } else {
                            false
                        }
                        dispatchPromotedOrBackgroundGate(
                            openedNow = openedNow,
                            onNpuReleasedNow = true,
                            eof = false,
                            stopPoller = stopPoller,
                        )
                    },
                    onChunk = { tmp, n, readStartMs, readEndMs, eof, stopPoller ->
                        handle.segment.append(tmp, 0, n)
                        val appendedMs = handle.segment.appendedDurationMs
                        if (!handle.promotedToForeground || handle.awaitingForegroundStart) {
                            val openedNow = if (!eof || handle.awaitingForegroundStart) {
                                startGateCoord.onChunk(
                                    readStartMs = readStartMs,
                                    readEndMs = readEndMs,
                                    appendedTotalMs = appendedMs,
                                    eof = eof,
                                    npuReleased = handle.npuReleased,
                                    onOpened = { handle.startGateOpened = true },
                                )
                            } else {
                                startGateCoord.recordChunk(
                                    readStartMs = readStartMs,
                                    readEndMs = readEndMs,
                                    appendedTotalMs = appendedMs,
                                )
                                false
                            }
                            dispatchPromotedOrBackgroundGate(
                                openedNow = openedNow,
                                onNpuReleasedNow = false,
                                eof = eof,
                                stopPoller = stopPoller,
                            )
                        } else {
                            startGateCoord.recordChunk(
                                readStartMs = readStartMs,
                                readEndMs = readEndMs,
                                appendedTotalMs = appendedMs,
                            )
                        }
                    },
                )
            } catch (t: Throwable) {
                NativeStreamOutcome.Failed("MUSIC_PRODUCER_FAILED:${t::class.simpleName ?: "Throwable"}")
            }

            when (outcome) {
                NativeStreamOutcome.Completed -> {
                    var promotedEofPlayGen: Long? = null
                    var launchPromotedOnEof = false
                    var abortPromotedEmpty: Pair<Long, Long>? = null
                    var committedBuffered = false
                    var blockedByCritical = false
                    var emptyBuffered = false
                    synchronized(stateLock) {
                        if (handle.promotedToForeground) {
                            // Promoted stream reached EOF: wake consumer via markEof(), never commit into bufferedNext.
                            handle.segment.markEof()
                            if (!handle.isStaleLocked(destroyed.get(), genGuard, producerGen.get())) {
                                durationMs = handle.segment.exactDurationMs
                                if (handle.awaitingForegroundStart) {
                                    if (handle.segment.hasFirstChunk && handle.claimForegroundStart()) {
                                        val paused = pauseSignal.paused || bufferingPaused
                                        bufferingPaused = false
                                        npuReleased = handle.npuReleased
                                        state = if (paused) "paused" else "playing"
                                        stage = "done"
                                        stageCurrent = stageTotal
                                        launchPromotedOnEof = true
                                    } else if (!handle.segment.hasFirstChunk) {
                                        abortPromotedEmpty = handle.activePlayGen to handle.activeProducerGen
                                    }
                                } else {
                                    promotedEofPlayGen = handle.activePlayGen
                                }
                            }
                        } else if (MusicServiceSnapshotPolicy.canCommitPrebuffer(
                                isPrebufferCurrent = genGuard.isPrebufferCurrent(myPlayGen, myPrebufGen),
                                taskAlreadyNotified = task.notified.get(),
                                allowPrebuffer = true,
                                destroyed = destroyed.get(),
                            )
                        ) {
                            if (!thermalGate.canStartPrebuffer()) {
                                handle.cancel()
                                clearPrebufferLocked()
                                blockedByCritical = true
                            } else {
                                // Fast path: drain full PCM into BufferedMusicSegment for 2 s equal-power crossfade.
                                val pcm = handle.segment.drainAllBytes()
                                clearPrebufferLocked(clearBufferedNext = false)
                                handle.segment.cancel()
                                if (pcm.size >= StereoCrossfadeMixer.FRAME_BYTES) {
                                    bufferedNext = BufferedMusicSegment(segmentId, presetId, seed, pcm)
                                    committedBuffered = true
                                } else {
                                    emptyBuffered = true
                                }
                            }
                        } else {
                            handle.segment.cancel()
                        }
                    }
                    when {
                        launchPromotedOnEof -> launchEagerPromotedForeground(handle, stopPoller = {})
                        abortPromotedEmpty != null -> {
                            val (pg, prg) = abortPromotedEmpty
                            abortPlaybackFailure(
                                myPlayGen = pg,
                                errorCode = "EMPTY_AUDIO",
                                streaming = handle.segment,
                                expectedProducerGen = prg,
                                requireStreamingMatch = true,
                            )
                        }
                        promotedEofPlayGen != null -> pushState(expectedPlaybackGen = promotedEofPlayGen)
                        blockedByCritical -> emitPrebufferCancelledOnce(task, "thermal_critical")
                        emptyBuffered -> emitPrebufferCancelledOnce(task, "error")
                        committedBuffered -> pushState(expectedPlaybackGen = myPlayGen)
                    }
                }
                is NativeStreamOutcome.Failed -> {
                    var promotedInfo: Triple<Long, Long, Boolean>? = null
                    var cancelReason: String? = null
                    synchronized(stateLock) {
                        if (handle.promotedToForeground) {
                            handle.segment.markError(outcome.errorCode)
                            promotedInfo = Triple(handle.activePlayGen, handle.activeProducerGen, true)
                        } else {
                            cancelReason = handleUnpromotedPrebufferCancelLocked(
                                handle = handle,
                                myPlayGen = myPlayGen,
                                myPrebufGen = myPrebufGen,
                                postPermitThermalRejectReason = postPermitThermalRejectReason,
                            )
                        }
                    }
                    val info = promotedInfo
                    if (info != null) {
                        abortPlaybackFailure(
                            myPlayGen = info.first,
                            errorCode = outcome.errorCode,
                            streaming = handle.segment,
                            expectedProducerGen = info.second,
                            requireStreamingMatch = true,
                        )
                    } else if (cancelReason != null) {
                        emitPrebufferCancelledOnce(task, cancelReason)
                    }
                }
                NativeStreamOutcome.Aborted -> {
                    val cancelReason = synchronized(stateLock) {
                        if (handle.promotedToForeground) {
                            handle.segment.cancel()
                            null
                        } else {
                            handleUnpromotedPrebufferCancelLocked(
                                handle = handle,
                                myPlayGen = myPlayGen,
                                myPrebufGen = myPrebufGen,
                                postPermitThermalRejectReason = postPermitThermalRejectReason,
                            )
                        }
                    }
                    if (cancelReason != null) {
                        emitPrebufferCancelledOnce(task, cancelReason)
                    }
                }
            }
        }
        val submitted = submitTaskSafe(prebufferExecutor, prebufTask)
        if (!submitted) {
            prebufTask.cancelBeforeStart()
            val shouldEmitReject = synchronized(stateLock) {
                if (activePrebufferTask === task) {
                    handle.cancel()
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

    fun crossfadeToNext(automatic: Boolean = false): Pair<Boolean, String> {
        val plan = synchronized(stateLock) {
            prepareCrossfadeOrPromotionLocked(automatic = automatic)
        }
        return executeCrossfadePlan(plan)
    }

    fun pause(emitEvent: Boolean = true) {
        pauseUnified(remoteAction = null, emitEvent = emitEvent)
    }

    fun resume(emitEvent: Boolean = true): Long? =
        resumeUnified(remoteAction = null, emitEvent = emitEvent)

    fun stop(emitIdle: Boolean = true) {
        synchronized(stateLock) {
            withLivenessTransition(livenessTransitionSeq) {
                genGuard.invalidateAll()
                producerGen.incrementAndGet()
                markAllHandlesCancelledLocked()
            }
            explicitlyStopped = true
            pauseSignal.reset()
            thermalGate.wakeAll()
            prebufferNpuHandoff.wakeAll()
            warmupCoord.cancelActive()
            cancelAllHandlesLocked()
            clearPrebufferLocked()
            bufferingPaused = false
            launchingBufferedNext = false
            npuReleased = false
            lastForegroundEofMs = 0L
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

    /** Acquires a ref-counted hot-reload drain/reload barrier (pair with [endReloadDrain] in `finally`). */
    fun beginReloadDrain() {
        synchronized(stateLock) { reloadDrainGate.begin() }
    }

    /** Releases a hot-reload drain/reload barrier acquired via [beginReloadDrain]. */
    fun endReloadDrain() {
        synchronized(stateLock) { reloadDrainGate.end() }
    }

    /**
     * Stops playback and waits up to [timeoutMs] for all in-flight warmup tickets and
     * foreground/prebuffer native streams to finish tearing down native handles before
     * returning (never holds `stateLock` across waits; preserves interrupt flag).
     */
    fun stopAndAwaitStreamsIdle(emitIdle: Boolean = true, timeoutMs: Long = 2_000L): Boolean {
        val deadlineNs = System.nanoTime() + TimeUnit.MILLISECONDS.toNanos(timeoutMs.coerceAtLeast(0L))
        beginReloadDrain()
        try {
            stop(emitIdle = false)
            if (emitIdle) {
                // Emit explicit remoteAction="stop" so Flutter sets _explicitlyStopped=true and
                // _continuousRadioActive=false instead of treating plain "idle" as natural EOF.
                pushState(remoteAction = "stop", remoteHandled = true, forceServiceSync = true)
            }
            val warmupWaitMs = TimeUnit.NANOSECONDS.toMillis((deadlineNs - System.nanoTime()).coerceAtLeast(0L))
            val warmupIdle = warmupCoord.awaitAllIdle(warmupWaitMs)
            val streamsWaitMs = TimeUnit.NANOSECONDS.toMillis((deadlineNs - System.nanoTime()).coerceAtLeast(0L))
            val streamsIdle = streamDrainTracker.awaitIdle(streamsWaitMs)
            return warmupIdle && streamsIdle
        } finally {
            endReloadDrain()
        }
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
        if (destroyed.get() || reloadDrainGate.isDraining()) return@synchronized -1L
        val myPlayGen = withLivenessTransition(livenessTransitionSeq) {
            val g = genGuard.nextPlayback()
            producerGen.incrementAndGet()
            markAllHandlesCancelledLocked()
            g
        }
        explicitlyStopped = false
        pauseSignal.reset()
        prebufferNpuHandoff.wakeAll()
        warmupCoord.cancelActive()
        cancelAllHandlesLocked()
        clearPrebufferLocked()
        bufferingPaused = false
        npuReleased = false
        lastForegroundEofMs = 0L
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
                submitIfNotDestroyed(destroyed, playExecutor) {
                    launchTrackLoop(ActivePlayItem.Buffered(seg, 0, isPrebuffered = false), reservedGen)
                }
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
            withLivenessTransition(livenessTransitionSeq) {
                genGuard.invalidateAll()
                producerGen.incrementAndGet()
                markAllHandlesCancelledLocked()
            }
            explicitlyStopped = true
            pauseSignal.reset()
            thermalGate.wakeAll()
            prebufferNpuHandoff.wakeAll()
            warmupCoord.cancelActive()
            warmupCoord.clearWarmed()
            cancelAllHandlesLocked()
            clearPrebufferLocked()
            bufferingPaused = false
            rolling.clear()
            // Never call track.release() concurrently; owning playLoop releases it in finally.
            runCatching { currentTrack?.pause() }
            npuReleased = false
            lastForegroundEofMs = 0L
            state = "idle"
            amplitude = 0.0
            positionMs = 0L
            durationMs = 0L
            pollExecutor.shutdownNow()
            val drainedGen = genExecutor.shutdownNow()
            val drainedWarmup = warmupExecutor.shutdownNow()
            val drainedPrebuffer = prebufferExecutor.shutdownNow()
            playExecutor.shutdownNow()
            warmupCoord.finishDrainedRunnables(drainedWarmup)
            warmupCoord.finishDrainedRunnables(drainedPrebuffer)
            cleanupDrainedStreamRunnables(drainedGen)
            cleanupDrainedStreamRunnables(drainedPrebuffer)
        }
        // Each producer handle owns and frees its own native stream & cancel token in finally
        // once cancel() unwinds read_pcm_into (zero UAF / double-free).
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
        onNpuReleased: ((stopPoller: () -> Unit) -> Unit)? = null,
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
        // so user skips (or a replacement prebuffer) never trip the 1,500 ms external-caller NPU_BUSY timeout.
        // Distinguish internal handoff timeout ("PREBUFFER_HANDOFF_TIMEOUT") from external "NPU_BUSY".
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
        var timedOut = false
        val npuReleaseSignal = NpuReleaseSignal(EngineBridge.MUSIC_FLAG_NPU_RELEASED)
        val handoffHold = ScopedPrebufferHandoffHold(prebufferNpuHandoff, enabled = isBackgroundPrebuffer)
        val result = try {
            PlaybackAdmission.npu.withReleasablePermit(
                enabled = EngineBridge.isHtpActiveIfInitialized(),
                cancelled = isStale,
                onTimeout = {
                    timedOut = true
                    onError("NPU_BUSY")
                },
            ) { releaseEarly ->
                handoffHold.acquire()
            var poller: ScheduledFuture<*>? = null
            val progressStopped = AtomicBoolean(false)
            fun stopPoller() {
                val toCancel = synchronized(stateLock) {
                    progressStopped.set(true)
                    val cur = poller
                    poller = null
                    cur
                }
                toCancel?.cancel(false)
            }
            val handleNpuReleased: () -> Unit = {
                releaseEarly()
                handoffHold.releaseIfAcquired()
                onNpuReleased?.invoke(::stopPoller)
            }
            val chunkBytes = StereoCrossfadeMixer.SAMPLE_RATE / 5 * StereoCrossfadeMixer.FRAME_BYTES
            val directBuf = ByteBuffer.allocateDirect(chunkBytes)
            val tmp = ByteArray(chunkBytes)
            val meta = IntArray(2)
            val statusOut = IntArray(1)
            val readProg = LongArray(5)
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
                // Publish immediately before any allocation or logging so cancellation/cleanup never leaks streamPtr.
                streamSlot.publish(streamPtr)
                val streamOpenMs = SystemClock.elapsedRealtime()
                val lastLoggedStage = java.util.concurrent.atomic.AtomicReference("")
                val streamRole = if (isBackgroundPrebuffer) "bg" else "fg"
                Log.i("BellbirdMusic", "stream_open role=$streamRole")
                val handleNpuReleasedWithLog: () -> Unit = {
                    val elapsed = SystemClock.elapsedRealtime() - streamOpenMs
                    Log.i("BellbirdMusic", "npu_early_release role=$streamRole elapsed_ms=$elapsed")
                    handleNpuReleased()
                }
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
                                                npuReleaseSignal.checkFlags(pollFlags, handleNpuReleasedWithLog)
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
                    onNpuReleased = handleNpuReleasedWithLog,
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
                // using nested finally blocks so a throw during stream cleanup still frees token.
                cleanupMusicStreamSlots(
                    cancelPoller = { poller?.cancel(false) },
                    streamSlot = streamSlot,
                    tokenSlot = tokenSlot,
                    tokenLock = stateLock,
                )
            }
        }
        } finally {
            handoffHold.releaseIfAcquired()
        }
        return when {
            timedOut -> NativeStreamOutcome.Failed("NPU_BUSY")
            result != null -> result
            else -> NativeStreamOutcome.Aborted
        }
    }

    private fun handleUnpromotedPrebufferCancelLocked(
        handle: StreamProducerHandle,
        myPlayGen: Long,
        myPrebufGen: Long,
        postPermitThermalRejectReason: String?,
    ): String? {
        val wasActive = detachFailedUnpromotedPrebufferLocked(
            handle = handle,
            activePrebufferHandle = { activePrebufferHandle },
            clearPrebuffer = { clearPrebufferLocked() },
        )
        if (destroyed.get()) return null
        return when {
            wasActive || genGuard.isPrebufferCurrent(myPlayGen, myPrebufGen) ->
                postPermitThermalRejectReason
                    ?: if (!thermalGate.currentAdvice().allowPrebuffer) "thermal_critical" else "error"
            !thermalGate.currentAdvice().allowPrebuffer -> "thermal_critical"
            else -> null
        }
    }

    private fun streamIntoSegment(
        requestJson: String,
        handle: StreamProducerHandle,
        expectedPlaybackGen: Long,
        expectedProducerGen: Long,
        onFirstChunk: () -> Unit,
        isStale: () -> Boolean,
    ): String? {
        val seg = handle.segment
        val startGateCoord = StartGateCoordinator(
            estimatedDurationMs = seg.estimatedDurationMs,
            hasRollingReference = seg.hasRollingReference,
            streamStartMs = SystemClock.elapsedRealtime(),
        )
        var startTriggered = false
        fun maybeTriggerStart(readStartMs: Long, readEndMs: Long, eof: Boolean, stopPoller: () -> Unit) {
            if (startTriggered || isStale()) return
            val appendedTotalMs = seg.appendedDurationMs
            val opened = startGateCoord.onChunk(
                readStartMs = readStartMs,
                readEndMs = readEndMs,
                appendedTotalMs = appendedTotalMs,
                eof = eof,
                npuReleased = handle.npuReleased,
                onOpened = { handle.startGateOpened = true },
            )
            if (opened || (eof && seg.hasFirstChunk)) {
                startTriggered = true
                stopPoller()
                onFirstChunk()
            }
        }
        val outcome = runNativeMusicStream(
            requestJson = requestJson,
            tokenSlot = handle.tokenSlot,
            streamSlot = handle.streamSlot,
            emitProgress = true,
            expectedPlaybackGen = expectedPlaybackGen,
            expectedProducerGen = expectedProducerGen,
            requireGeneratingForProgress = true,
            isStale = isStale,
            onNpuActive = startGateCoord::onNpuActive,
            onNpuReleased = { _ ->
                handle.npuReleased = true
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

    private sealed class ActivePlayItem {
        data class Buffered(
            val seg: BufferedMusicSegment,
            val offset: Int,
            val isPrebuffered: Boolean,
        ) : ActivePlayItem()

        data class Streaming(val handle: StreamProducerHandle) : ActivePlayItem()
    }

    private fun launchTrackLoop(initialItem: ActivePlayItem, myPlayGen: Long) {
        if (!genGuard.isPlaybackCurrent(myPlayGen)) return
        val streamingSeg = (initialItem as? ActivePlayItem.Streaming)?.handle?.segment
        val track = runCatching { openTrack() }.getOrElse {
            abortPlaybackFailure(myPlayGen, "AUDIO_TRACK_FAILED", streamingSeg)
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
            playTrackLoop(
                track = track,
                initialItem = initialItem,
                myPlayGen = myPlayGen,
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

    /** Caller must hold `stateLock`. */
    private fun attachTrackItemLocked(
        track: AudioTrack,
        myPlayGen: Long,
        shouldStartTrack: Boolean,
        onPublish: (String) -> Unit,
    ): Boolean {
        val decision = if (shouldStartTrack) {
            beginInitialTrackLocked(
                isPlaybackCurrent = genGuard.isPlaybackCurrent(myPlayGen),
                isSameTrack = currentTrack === track,
                isDestroyed = destroyed.get(),
                isPaused = pauseSignal.paused,
                currentState = state,
                onPublish = onPublish,
                onPlay = { runCatching { track.play() } },
            )
        } else {
            reuseTrackHandoffLocked(
                isPlaybackCurrent = genGuard.isPlaybackCurrent(myPlayGen),
                isSameTrack = currentTrack === track,
                isDestroyed = destroyed.get(),
                isPaused = pauseSignal.paused,
                currentState = state,
                onPublish = onPublish,
                onPauseTrack = { runCatching { track.pause() } },
            )
        }
        return decision.isCurrent
    }

    /** Caller must hold `stateLock`. Preserves exact `withLivenessTransition` seqlock bracket. */
    private fun retireForegroundHandleLocked(handle: StreamProducerHandle) {
        if (activeForegroundHandle === handle) {
            withLivenessTransition(livenessTransitionSeq) {
                producerGen.incrementAndGet()
                handle.markRetired()
            }
            handle.retire()
            activeForegroundHandle = null
        }
    }

    private fun handOffToBuffered(
        handle: StreamProducerHandle,
        myPlayGen: Long,
        nextSeg: BufferedMusicSegment,
        nextOffset: Int,
    ): ActivePlayItem? {
        val stillLive = synchronized(stateLock) {
            if (!genGuard.isPlaybackCurrent(myPlayGen)) {
                false
            } else {
                retireForegroundHandleLocked(handle)
                true
            }
        }
        return if (stillLive) {
            handle.segment.cancel()
            ActivePlayItem.Buffered(nextSeg, nextOffset, isPrebuffered = true)
        } else {
            null
        }
    }

    private fun handOffToStreaming(
        oldHandle: StreamProducerHandle,
        newHandle: StreamProducerHandle,
    ): ActivePlayItem {
        synchronized(stateLock) {
            if (activeForegroundHandle === oldHandle) {
                activeForegroundHandle = null
            }
        }
        if (newHandle !== oldHandle) {
            oldHandle.retire()
            oldHandle.segment.cancel()
        }
        return ActivePlayItem.Streaming(newHandle)
    }

    private fun startCrossfadeIfAllowed(track: AudioTrack, myPlayGen: Long) {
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
    }

    private fun playTrackLoop(
        track: AudioTrack,
        initialItem: ActivePlayItem,
        myPlayGen: Long,
        startTrackInitially: Boolean,
    ) {
        val stepBytes = StereoCrossfadeMixer.SAMPLE_RATE / 50 * StereoCrossfadeMixer.FRAME_BYTES // 20 ms
        var writeFailed = false
        var current: ActivePlayItem? = initialItem
        var needInitialPlay = startTrackInitially
        while (current != null && genGuard.isPlaybackCurrent(myPlayGen) && !writeFailed) {
            val shouldStartTrack = needInitialPlay
            needInitialPlay = false
            when (val item = current) {
                is ActivePlayItem.Streaming -> {
                    val handle = item.handle
                    val streaming = handle.segment
                    val stillCurrent = synchronized(stateLock) {
                        attachTrackItemLocked(track, myPlayGen, shouldStartTrack) { nextState ->
                            launchingBufferedNext = false
                            npuReleased = handle.npuReleased
                            activeSegmentId = streaming.segmentId
                            activePresetId = streaming.presetId
                            activeSeed = streaming.seed
                            durationMs = streaming.exactDurationMs
                            positionMs = 0L
                            state = nextState
                            stage = "done"
                        }
                    }
                    if (!stillCurrent) {
                        synchronized(stateLock) {
                            if (activeForegroundHandle === handle) {
                                activeForegroundHandle = null
                            }
                        }
                        return
                    }
                    pushState(expectedPlaybackGen = myPlayGen)
                    var lastEmitMs = 0L
                    val outcome = runStreamingSegmentLoop(
                        seg = streaming,
                        stepBytes = stepBytes,
                        crossfadeBytes = StereoCrossfadeMixer.DEFAULT_CROSSFADE_BYTES,
                        isCurrent = { genGuard.isPlaybackCurrent(myPlayGen) },
                        awaitIfPaused = {
                            pauseSignal.awaitIfPaused {
                                !genGuard.isPlaybackCurrent(myPlayGen) ||
                                    streaming.isError() ||
                                    streaming.isCancelled() ||
                                    pendingStreamingHandoff != null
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
                        takeStreamingHandoff = {
                            synchronized(stateLock) {
                                takeOrPromoteStreamingHandoffLocked(
                                    myPlayGen = myPlayGen,
                                    allowPromoteFromPrebuffer = true,
                                )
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
                        onStartCrossfade = { startCrossfadeIfAllowed(track, myPlayGen) },
                    )
                    writeFailed = outcome.writeFailed
                    val handoffStream = outcome.handoffStreaming
                    val nextSeg = outcome.nextSegment
                    if (handoffStream != null && !writeFailed) {
                        current = handOffToStreaming(handle, handoffStream)
                        continue
                    }
                    if (nextSeg != null && !writeFailed) {
                        current = handOffToBuffered(handle, myPlayGen, nextSeg, outcome.nextOffset) ?: return
                        continue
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
                    // crossfadeToNext() handoff or promoted streaming prebuffer always wins over a
                    // racing cancel/error from A.
                    when (
                        val exit = resolveStreamingLoopExit(
                            lock = stateLock,
                            destroyed = destroyed::get,
                            genGuard = genGuard,
                            expectedPlayGen = myPlayGen,
                            expectedSeg = streaming,
                            currentSeg = { activeForegroundHandle?.segment },
                            streamErrorCode = outcome.streamErrorCode,
                            pauseSignal = pauseSignal,
                            takeBufferedNext = {
                                val b = bufferedNext
                                bufferedNext = null
                                b
                            },
                            takeStreamingHandoff = {
                                takeOrPromoteStreamingHandoffLocked(
                                    myPlayGen = myPlayGen,
                                    allowPromoteFromPrebuffer = true,
                                )
                            },
                            tryEagerPromoteToBuffering = {
                                tryEagerPromoteToBufferingLocked()
                            },
                            onMarkExiting = {
                                playLoopExiting = true
                            },
                            onEmitIdle = {
                                if (activeForegroundHandle === handle) {
                                    activeForegroundHandle = null
                                }
                                npuReleased = false
                                state = "idle"
                                amplitude = 0.0
                            },
                        )
                    ) {
                        is StreamingExitAction.HandOffToBuffered -> {
                            current = handOffToBuffered(handle, myPlayGen, exit.segment, 0) ?: return
                            continue
                        }
                        is StreamingExitAction.HandOffToStreaming -> {
                            current = handOffToStreaming(handle, exit.handle)
                            continue
                        }
                        is StreamingExitAction.PromotedToBuffering -> {
                            handleEagerPromotedExit(track, exit.handle)
                            return
                        }
                        is StreamingExitAction.AbortError -> {
                            abortPlaybackFailure(myPlayGen, exit.errorCode, streaming, requireStreamingMatch = true)
                            return
                        }
                        StreamingExitAction.EmitIdle -> {
                            runCatching { track.stop() }
                            pushState(expectedPlaybackGen = myPlayGen, forceServiceSync = true)
                            return
                        }
                        StreamingExitAction.ExitSilent -> return
                    }
                }
                is ActivePlayItem.Buffered -> {
                    val activeSeg = item.seg
                    val stillCurrent = synchronized(stateLock) {
                        attachTrackItemLocked(track, myPlayGen, shouldStartTrack) { nextState ->
                            launchingBufferedNext = false
                            npuReleased = item.isPrebuffered
                            activeSegmentId = activeSeg.segmentId
                            activePresetId = activeSeg.presetId
                            activeSeed = activeSeg.seed
                            durationMs = activeSeg.durationMs
                            if (item.offset == 0) positionMs = 0L
                            state = nextState
                            stage = "done"
                        }
                    }
                    if (!stillCurrent) return
                    pushState(expectedPlaybackGen = myPlayGen)

                    var lastEmitMs = 0L
                    val outcome = runBufferedSegmentLoop(
                        activeSeg = activeSeg,
                        startOffset = item.offset,
                        stepBytes = stepBytes,
                        crossfadeBytes = StereoCrossfadeMixer.DEFAULT_CROSSFADE_BYTES,
                        isCurrent = { genGuard.isPlaybackCurrent(myPlayGen) },
                        awaitIfPaused = {
                            pauseSignal.awaitIfPaused {
                                !genGuard.isPlaybackCurrent(myPlayGen) || pendingStreamingHandoff != null
                            }
                        },
                        consumeCrossfade = { pauseSignal.consumeCrossfade() },
                        hasBufferedNext = { bufferedNext != null },
                        takeCrossfadeCandidate = {
                            synchronized(stateLock) {
                                val b = bufferedNext
                                if (b != null) {
                                    bufferedNext = null
                                    b to null
                                } else {
                                    null to takeOrPromoteStreamingHandoffLocked(
                                        myPlayGen = myPlayGen,
                                        allowPromoteFromPrebuffer = false,
                                    )
                                }
                            }
                        },
                        writeChunk = { data, off, len -> writeChunkExact(track, data, off, len, myPlayGen) },
                        onProgress = { posMs ->
                            val posUpdated = synchronized(stateLock) {
                                if (!destroyed.get() && genGuard.isPlaybackCurrent(myPlayGen)) {
                                    positionMs = posMs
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
                        },
                        onStartCrossfade = { startCrossfadeIfAllowed(track, myPlayGen) },
                    )
                    writeFailed = outcome.writeFailed
                    var nextItem: ActivePlayItem? = when {
                        outcome.nextBuffered != null ->
                            ActivePlayItem.Buffered(outcome.nextBuffered, outcome.nextOffset, isPrebuffered = true)
                        outcome.nextStreaming != null ->
                            ActivePlayItem.Streaming(outcome.nextStreaming)
                        else -> null
                    }
                    var eagerPromoted: StreamProducerHandle? = null
                    if (nextItem == null && !writeFailed && genGuard.isPlaybackCurrent(myPlayGen)) {
                        synchronized(stateLock) {
                            if (genGuard.isPlaybackCurrent(myPlayGen)) {
                                val crossed = pauseSignal.consumeCrossfade()
                                val b = bufferedNext
                                if ((crossed || !pauseSignal.paused) && b != null) {
                                    bufferedNext = null
                                    nextItem = ActivePlayItem.Buffered(b, 0, isPrebuffered = true)
                                } else {
                                    val promoted = takeOrPromoteStreamingHandoffLocked(
                                        myPlayGen = myPlayGen,
                                        allowPromoteFromPrebuffer = crossed || !pauseSignal.paused,
                                    )
                                    if (promoted != null) {
                                        nextItem = ActivePlayItem.Streaming(promoted)
                                    } else {
                                        val eager = if (!crossed && !pauseSignal.paused) {
                                            tryEagerPromoteToBufferingLocked()
                                        } else {
                                            null
                                        }
                                        if (eager != null) {
                                            eagerPromoted = eager
                                        } else {
                                            playLoopExiting = true
                                        }
                                    }
                                }
                            }
                        }
                    }
                    val eager = eagerPromoted
                    if (eager != null) {
                        handleEagerPromotedExit(track, eager)
                        return
                    }
                    current = nextItem
                }
            }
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
}
