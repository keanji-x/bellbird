package io.bellbird.tts.music

import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong

/**
 * Pure JVM dual-slot (Foreground + Background Prebuffer) playback state machine
 * and snapshot projector extracted from `StereoMusicPlayer`.
 *
 * Holds zero Android framework dependencies (`AudioTrack`, `Handler`, `PowerManager`,
 * `SystemClock`, `Log`, `Context`, or `EngineBridge`). All `*Locked` methods require
 * the caller to hold [stateLock] and return pure data decisions/plans so OS side
 * effects stay strictly in `StereoMusicPlayer`.
 */
internal class DualSlotPlaybackCoordinator(
    private val stateLock: Any,
    private val genGuard: MusicGenerationGuard,
    private val producerGen: AtomicLong,
    private val livenessTransitionSeq: AtomicLong,
    private val pauseSignal: PauseCrossfadeSignal,
    private val thermalGate: MusicPrebufferThermalGate,
    private val destroyed: AtomicBoolean,
    private val nowMs: () -> Long,
) {
    // --- Dual-slot handle & prebuffer tracking state (guarded by stateLock) ---
    @Volatile var activeForegroundHandle: StreamProducerHandle? = null
    var activePrebufferHandle: StreamProducerHandle? = null
    @Volatile var pendingStreamingHandoff: StreamProducerHandle? = null
    @Volatile var bufferedNext: BufferedMusicSegment? = null
    @Volatile var activePrebufferTask: PrebufferTaskState? = null
    @Volatile var prebufferInFlight: Boolean = false
    @Volatile var activePrebufferSegmentId: String = ""
    @Volatile var prebufferStage: String = ""
    @Volatile var prebufferStageCurrent: Long = 0L
    @Volatile var prebufferStageTotal: Long = 0L

    // --- Playback control & snapshot state (guarded by stateLock) ---
    @Volatile var state: String = "idle"
    @Volatile var stage: String = "done"
    @Volatile var stageCurrent: Long = 0L
    @Volatile var stageTotal: Long = 0L
    @Volatile var positionMs: Long = 0L
    @Volatile var durationMs: Long = 0L
    @Volatile var amplitude: Double = 0.0
    @Volatile var activeSegmentId: String = ""
    @Volatile var activePresetId: String = ""
    @Volatile var activeSeed: Long = 0L
    @Volatile var bufferingPaused: Boolean = false
    @Volatile var launchingBufferedNext: Boolean = false
    @Volatile var npuReleased: Boolean = false
    @Volatile var renderComplete: Boolean = false
    @Volatile var seekableMs: Long = 0L
    @Volatile var waveformPeaks: List<Double> = emptyList()
    @Volatile var lastForegroundEofMs: Long = 0L
    @Volatile var lastError: String? = null
    var explicitlyStopped: Boolean = false
    var playLoopExiting: Boolean = false

    sealed class CrossfadePlan {
        data class LaunchBuffered(val segment: BufferedMusicSegment, val playGen: Long) : CrossfadePlan()
        data class LaunchStreaming(val handle: StreamProducerHandle, val playGen: Long) : CrossfadePlan()
        object SignaledLoop : CrossfadePlan()
        data class Rejected(val code: String) : CrossfadePlan()
    }

    enum class GateDispatchKind {
        NONE,
        LAUNCH_FOREGROUND,
        READY_IN_BG,
        PUSH_FG_NPU_RELEASED,
    }

    data class GateDispatchDecision(
        val kind: GateDispatchKind,
        val fgPlayGen: Long = 0L,
    )

    enum class HeartbeatDispatchKind {
        NONE,
        PUSH_BG,
        PUSH_FG,
    }

    data class HeartbeatDispatchDecision(
        val kind: HeartbeatDispatchKind,
        val fgPlayGen: Long = 0L,
    )

    data class PauseResolution(
        val isLatePrebufferPause: Boolean,
    )

    data class ResumeResolution(
        val launchPlan: CrossfadePlan? = null,
        val remoteHandled: Boolean = false,
        val changedToWait: Boolean = false,
        val shouldReturnNull: Boolean = false,
    )

    data class AbortFailureResult(
        val errorGen: Long,
        val cancelledTask: PrebufferTaskState?,
    )

    data class ThermalChangeDecision(
        val ignored: Boolean,
        val levelName: String = "normal",
        val cancelledTask: PrebufferTaskState? = null,
        val isCritical: Boolean = false,
        val syncIdle: Boolean = false,
    )

    fun resetPrebufferProgressLocked() {
        prebufferStage = ""
        prebufferStageCurrent = 0L
        prebufferStageTotal = 0L
    }

    fun clearPrebufferLocked(clearBufferedNext: Boolean = true) {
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

    /** Lock-free cancel marks for the three slot handles, safe inside `withLivenessTransition`. */
    fun markSlotHandlesCancelledLocked() {
        pendingStreamingHandoff?.markCancelled()
        activeForegroundHandle?.markCancelled()
        activePrebufferHandle?.markCancelled()
    }

    fun cancelSlotHandlesLocked() {
        pendingStreamingHandoff?.cancel()
        pendingStreamingHandoff = null
        activeForegroundHandle?.cancel()
        activeForegroundHandle = null
        activePrebufferHandle?.cancel()
        activePrebufferHandle = null
    }

    /** Caller must hold [stateLock]. Preserves exact `withLivenessTransition` seqlock bracket. */
    fun retireForegroundHandleLocked(handle: StreamProducerHandle) {
        if (activeForegroundHandle === handle) {
            withLivenessTransition(livenessTransitionSeq) {
                producerGen.incrementAndGet()
                handle.markRetired()
            }
            handle.retire()
            activeForegroundHandle = null
        }
    }

    fun isPrebufferReadyForStreamingHandoffLocked(): Boolean {
        val prebuf = activePrebufferHandle ?: return false
        return prebuf.readyForStreamingHandoff &&
            !prebuf.promotedToForeground &&
            !prebuf.isCancelled &&
            !prebuf.isRetired
    }

    fun isAwaitingForegroundStartLocked(): Boolean =
        state == "generating" && activeForegroundHandle?.awaitingForegroundStart == true

    /**
     * Caller must hold [stateLock]. Validates `activePrebufferHandle` against the current
     * generation FIRST, then atomically advances `playGen` (when [advancePlaybackGen] is true),
     * advances `producerGen`, retires any old foreground handle, and promotes inside a single
     * [withLivenessTransition] seqlock bracket.
     */
    fun promotePrebufferToForegroundLocked(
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
        renderComplete = false
        thermalGate.wakeAll()
        return committed
    }

    fun takeOrPromoteStreamingHandoffLocked(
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

    /**
     * Caller must hold [stateLock]. Eagerly promotes an active un-gated background prebuffer
     * into foreground buffering (`state="generating"`) on natural EOF so its background slot is
     * freed immediately and its NPU release advertises `npuReleased=true` with zero bubble.
     */
    fun tryEagerPromoteToBufferingLocked(): StreamProducerHandle? {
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
        renderComplete = false
        lastForegroundEofMs = nowMs()
        thermalGate.wakeAll()
        return h
    }

    /** Caller must hold [stateLock]. Reads and clears [lastForegroundEofMs], returning elapsed gap ms or -1. */
    fun consumeForegroundEofGapMsLocked(): Long {
        val eofMs = lastForegroundEofMs
        lastForegroundEofMs = 0L
        if (eofMs <= 0L) return -1L
        return (nowMs() - eofMs).coerceAtLeast(0L)
    }

    /**
     * Caller must hold [stateLock]. Single unified claim path for transitioning an eagerly
     * promoted foreground handle out of `awaitingForegroundStart` into `playing` or `paused`.
     * Enforces one-shot `claimForegroundStart()`, `pauseSignal.paused || bufferingPaused`
     * resolution, `durationMs` selection, and `npuReleased` propagation.
     */
    fun tryClaimEagerForegroundStartLocked(
        handle: StreamProducerHandle,
        useExactDuration: Boolean = false,
        requireFirstChunk: Boolean = false,
        eof: Boolean = false,
    ): Boolean {
        if (handle.isStaleLocked(destroyed.get(), genGuard, producerGen.get())) return false
        if (!handle.awaitingForegroundStart) return false
        val ready = if (requireFirstChunk) {
            handle.segment.hasFirstChunk
        } else {
            handle.startGateOpened || (eof && handle.segment.hasFirstChunk)
        }
        if (!ready || !handle.claimForegroundStart()) return false
        val paused = pauseSignal.paused || bufferingPaused
        bufferingPaused = false
        durationMs = if (useExactDuration) {
            handle.segment.exactDurationMs
        } else {
            handle.segment.estimatedDurationMs
        }
        npuReleased = handle.npuReleased
        state = if (paused) "paused" else "playing"
        stage = "done"
        stageCurrent = stageTotal
        return true
    }

    /** Caller must hold [stateLock]. Evaluates a StartGate / NPU-release / EOF event for a prebuffer or promoted handle. */
    fun evaluateGateEventLocked(
        handle: StreamProducerHandle,
        openedNow: Boolean,
        onNpuReleasedNow: Boolean,
        eof: Boolean,
    ): GateDispatchDecision {
        if (handle.isStaleLocked(destroyed.get(), genGuard, producerGen.get())) {
            return GateDispatchDecision(GateDispatchKind.NONE)
        }
        if (!handle.promotedToForeground) {
            if (openedNow || onNpuReleasedNow) {
                val readyInBg = handle.tryMarkReadyForStreamingHandoffLocked(
                    destroyed = destroyed.get(),
                    genGuard = genGuard,
                    currentProducerGen = producerGen.get(),
                    thermalAllowed = thermalGate.canStartPrebuffer(),
                )
                if (readyInBg) {
                    return GateDispatchDecision(GateDispatchKind.READY_IN_BG)
                }
            }
            return GateDispatchDecision(GateDispatchKind.NONE)
        }
        var pushFgNpuReleased = false
        var pushFgGen = 0L
        if (onNpuReleasedNow && !npuReleased) {
            npuReleased = true
            pushFgNpuReleased = true
            pushFgGen = handle.activePlayGen
        }
        if (tryClaimEagerForegroundStartLocked(
                handle = handle,
                useExactDuration = false,
                requireFirstChunk = false,
                eof = eof,
            )
        ) {
            return GateDispatchDecision(
                kind = GateDispatchKind.LAUNCH_FOREGROUND,
                fgPlayGen = handle.activePlayGen,
            )
        }
        return if (pushFgNpuReleased) {
            GateDispatchDecision(
                kind = GateDispatchKind.PUSH_FG_NPU_RELEASED,
                fgPlayGen = pushFgGen,
            )
        } else {
            GateDispatchDecision(GateDispatchKind.NONE)
        }
    }

    /** Caller must hold [stateLock]. Applies a prebuffer progress heartbeat to either the foreground or background slot. */
    fun applyPrebufferHeartbeatLocked(
        handle: StreamProducerHandle,
        hbStage: String,
        hbCur: Long,
        hbTot: Long,
    ): HeartbeatDispatchDecision {
        if (handle.isStaleLocked(destroyed.get(), genGuard, producerGen.get())) {
            return HeartbeatDispatchDecision(HeartbeatDispatchKind.NONE)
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
                    return HeartbeatDispatchDecision(
                        kind = HeartbeatDispatchKind.PUSH_FG,
                        fgPlayGen = handle.activePlayGen,
                    )
                }
            }
            return HeartbeatDispatchDecision(HeartbeatDispatchKind.NONE)
        }
        if (!handle.readyForStreamingHandoff) {
            val changed = hbStage != prebufferStage ||
                hbCur != prebufferStageCurrent ||
                hbTot != prebufferStageTotal
            prebufferStage = hbStage
            prebufferStageCurrent = hbCur
            prebufferStageTotal = hbTot
            if (changed) {
                return HeartbeatDispatchDecision(HeartbeatDispatchKind.PUSH_BG)
            }
        }
        return HeartbeatDispatchDecision(HeartbeatDispatchKind.NONE)
    }

    /** Caller must hold [stateLock]. Atomically checks stop/pause/candidate and reserves any launch. */
    fun prepareCrossfadeOrPromotionLocked(
        automatic: Boolean,
        activePlayLoop: Boolean,
        onPlayExistingTrack: () -> Unit = {},
    ): CrossfadePlan {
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
                    activePlayLoop = activePlayLoop,
                    playLoopExiting = playLoopExiting,
                )
            ) {
                return CrossfadePlan.Rejected("ALREADY_PLAYING")
            }
            return CrossfadePlan.Rejected("NO_BUFFERED_SEGMENT")
        }

        if (hasBuffered) {
            val loopAbsent = !activePlayLoop || playLoopExiting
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
            applyCrossfadePauseSignal(pauseSignal, loopAbsent = false, onPlayExistingTrack = onPlayExistingTrack)
            return CrossfadePlan.SignaledLoop
        }

        val loopAbsent = !activePlayLoop || playLoopExiting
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
            applyCrossfadePauseSignal(pauseSignal, loopAbsent = false, onPlayExistingTrack = onPlayExistingTrack)
            CrossfadePlan.SignaledLoop
        }
    }

    /** Caller must hold [stateLock]. Applies pause transition and invokes [onPauseTrack] when required. */
    fun resolvePauseLocked(onPauseTrack: () -> Unit = {}): PauseResolution {
        val awaitingFgStart = isAwaitingForegroundStartLocked()
        val isLatePrebufferPause = shouldEnterBufferingPaused(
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
                onPauseTrack()
                amplitude = 0.0
            }
        } else {
            bufferingPaused = false
            pauseSignal.pause()
            onPauseTrack()
            if (state == "playing") {
                state = "paused"
                amplitude = 0.0
            }
        }
        return PauseResolution(isLatePrebufferPause = isLatePrebufferPause)
    }

    /**
     * Caller must hold [stateLock]. Single unified resume path selecting and reserving any
     * `LAUNCH_BUFFERED` candidate atomically inside the same `stateLock` critical section.
     */
    fun resolveResumeLocked(
        remoteAction: String?,
        activePlayLoop: Boolean,
        onPlayTrack: () -> Unit = {},
    ): ResumeResolution {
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
                val plan = prepareCrossfadeOrPromotionLocked(
                    automatic = false,
                    activePlayLoop = activePlayLoop,
                    onPlayExistingTrack = onPlayTrack,
                )
                return if (plan is CrossfadePlan.Rejected) {
                    if (!destroyed.get() && prebufferInFlight) {
                        pauseSignal.resume()
                        ResumeResolution(remoteHandled = true, changedToWait = true)
                    } else {
                        ResumeResolution(remoteHandled = false)
                    }
                } else {
                    ResumeResolution(launchPlan = plan, remoteHandled = true)
                }
            }
            MusicResumeAction.WAIT_FOR_PREBUFFER,
            MusicResumeAction.CLEAR_LAUNCHING_PAUSE,
            -> {
                bufferingPaused = false
                pauseSignal.resume()
                return ResumeResolution(remoteHandled = true, changedToWait = true)
            }
            MusicResumeAction.RESUME_TRACK -> {
                pauseSignal.resume()
                onPlayTrack()
                state = "playing"
                return ResumeResolution(remoteHandled = true)
            }
            MusicResumeAction.NONE -> {
                val outcome = handleResumeNoneLocked(
                    bufferingPaused = bufferingPaused,
                    state = state,
                    remoteAction = remoteAction,
                    pauseSignal = pauseSignal,
                    onClearBufferingPaused = { bufferingPaused = false },
                )
                return ResumeResolution(
                    remoteHandled = outcome.remoteHandled,
                    shouldReturnNull = outcome.shouldReturnNull,
                )
            }
        }
    }

    /**
     * Caller must hold [stateLock]. Atomically verifies playback generation, optional producer
     * generation, and optional streaming segment identity before transitioning to `error`.
     */
    fun abortPlaybackFailureLocked(
        myPlayGen: Long,
        errorCode: String,
        streaming: StreamingMusicSegment? = null,
        expectedProducerGen: Long? = null,
        requireStreamingMatch: Boolean = false,
        onMarkExtraHandlesCancelled: () -> Unit = {},
        onCancelExtraHandles: () -> Unit = {},
    ): AbortFailureResult? {
        if (destroyed.get() ||
            !genGuard.isPlaybackCurrent(myPlayGen) ||
            (expectedProducerGen != null && producerGen.get() != expectedProducerGen) ||
            (requireStreamingMatch && streaming != null && activeForegroundHandle?.segment !== streaming)
        ) {
            return null
        }
        val task = activePrebufferTask
        val errorGen = withLivenessTransition(livenessTransitionSeq) {
            producerGen.incrementAndGet()
            val inv = genGuard.invalidateAll()
            markSlotHandlesCancelledLocked()
            onMarkExtraHandlesCancelled()
            inv
        }
        launchingBufferedNext = false
        bufferingPaused = false
        npuReleased = false
        renderComplete = false
        lastError = errorCode
        state = "error"
        amplitude = 0.0
        pauseSignal.reset()
        cancelSlotHandlesLocked()
        onCancelExtraHandles()
        streaming?.cancel()
        clearPrebufferLocked()
        return AbortFailureResult(errorGen = errorGen, cancelledTask = task)
    }

    /** Caller must hold [stateLock]. Serializes thermal status updates and unpromoted prebuffer invalidation. */
    fun handleThermalStatusChangedLocked(
        status: Int,
        onPerfDegraded: () -> Unit = {},
    ): ThermalChangeDecision = handleThermalStateChangedLocked(
        osStatus = status,
        batteryTenthsC = -1,
        onPerfDegraded = onPerfDegraded,
    )

    /**
     * Caller must hold [stateLock]. Updates prebuffer thermal gate from `(osStatus, batteryTenthsC)`
     * so battery-driven soft-landing below `46.5 °C` keeps prebuffering flowing smoothly while
     * battery `>= 46.5 °C` or OS `CRITICAL` cancels unpromoted prebuffers for safety.
     */
    fun handleThermalStateChangedLocked(
        osStatus: Int,
        batteryTenthsC: Int,
        onPerfDegraded: () -> Unit = {},
    ): ThermalChangeDecision {
        if (destroyed.get()) return ThermalChangeDecision(ignored = true)
        val advice = thermalGate.updateState(osStatus, batteryTenthsC)
        if (advice.perfDegraded) {
            onPerfDegraded()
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
                return ThermalChangeDecision(
                    ignored = false,
                    levelName = advice.levelName,
                    cancelledTask = task,
                    isCritical = true,
                    syncIdle = state == "idle",
                )
            } else if (task != null) {
                withLivenessTransition(livenessTransitionSeq) {
                    genGuard.nextPrebuffer()
                }
                clearPrebufferLocked()
                return ThermalChangeDecision(
                    ignored = false,
                    levelName = advice.levelName,
                    cancelledTask = task,
                    isCritical = true,
                    syncIdle = state == "idle",
                )
            }
            return ThermalChangeDecision(
                ignored = false,
                levelName = advice.levelName,
                isCritical = true,
                syncIdle = state == "idle",
            )
        }
        return ThermalChangeDecision(
            ignored = false,
            levelName = advice.levelName,
        )
    }

    /** Caller must hold [stateLock]. Detaches a failed/aborted unpromoted prebuffer and resolves its cancel reason. */
    fun handleUnpromotedPrebufferCancelLocked(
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

    /** Caller must hold [stateLock]. Builds the immutable EventChannel / `getState()` snapshot map. */
    fun buildStateSnapshotLocked(): MutableMap<String, Any?> {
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
        return linkedMapOf(
            "state" to effectiveState,
            "bufferingPaused" to isBufferingPaused,
            "stage" to stage,
            "stageCurrent" to stageCurrent,
            "stageTotal" to stageTotal,
            "positionMs" to positionMs,
            "durationMs" to durationMs,
            "bufferedNext" to effectiveBufferedNext,
            "bufferedMs" to effectiveBufferedMs,
            "prebufferSegmentId" to activePrebufferSegmentId.ifBlank { next?.segmentId.orEmpty() },
            "prebufferStage" to prebufferStage,
            "prebufferStageCurrent" to prebufferStageCurrent,
            "prebufferStageTotal" to prebufferStageTotal,
            "amplitude" to amplitude,
            "segmentId" to activeSegmentId,
            "presetId" to activePresetId,
            "seed" to activeSeed,
            "thermalLevel" to thermalGate.currentAdvice().levelName,
            "npuReleased" to npuReleased,
            "renderComplete" to renderComplete,
            "seekableMs" to seekableMs,
            "waveformPeaks" to waveformPeaks,
            "error" to lastError,
        )
    }

    /** Caller must hold [stateLock]. Builds the media notification snapshot via [MusicServiceSnapshotPolicy]. */
    fun buildServiceSnapshotLocked(): MusicNowPlayingSnapshot = MusicServiceSnapshotPolicy.resolve(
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
}
