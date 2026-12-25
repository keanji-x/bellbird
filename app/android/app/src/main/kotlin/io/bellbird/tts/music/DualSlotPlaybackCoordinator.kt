package io.bellbird.tts.music

import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong

/**
 * Pure JVM foreground + staged local-replay playback coordinator and snapshot projector.
 *
 * Background NPU production runs exclusively inside [BackgroundCacheProducer] (disk queue)
 * and never cuts or mutates the active foreground handle. All `*Locked` methods require
 * the caller to hold [stateLock].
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
    private val backgroundJobActive: () -> Boolean = { false },
) {
    // --- Active foreground handle (guarded by stateLock) ---
    @Volatile var activeForegroundHandle: StreamProducerHandle? = null

    // --- Independent local-replay slot for zero-gap EOF / manual skip (guarded by stateLock) ---
    val stageGen = AtomicLong(0L)
    @Volatile var stagedReplayNext: StagedReplaySlot? = null
    @Volatile var stagedReplayState: String = "idle"
    @Volatile var stagedReplayFailedGen: Long = 0L
    @Volatile var stagedReplayFailedSegmentId: String = ""
    @Volatile var pendingReplayHandoffSegmentId: String = ""
    @Volatile var pendingReplayHandoffSource: String = ""
    @Volatile var activeTrackSource: String = "fresh"
    @Volatile var playbackInstanceId: Long = 0L
    @Volatile var continuousRadioMode: Boolean = false
    var activeContinuousRadio: Boolean
        get() = continuousRadioMode
        set(value) { continuousRadioMode = value }

    data class StagedReplaySlot(
        val segment: BufferedMusicSegment,
        val source: String,
        val transitionStyle: TrackTransitionStyle,
        val presetId: String,
        val stageGen: Long,
    )

    data class StageReservation(
        val stageGen: Long,
        val playGen: Long,
        val presetId: String,
    )

    /** Caller must hold [stateLock]. Clears [stagedReplayNext] and bumps [stageGen]. */
    fun clearStagedReplayLocked(clearHandoff: Boolean = true) {
        stageGen.incrementAndGet()
        stagedReplayNext = null
        stagedReplayState = "idle"
        stagedReplayFailedSegmentId = ""
        if (clearHandoff) {
            pendingReplayHandoffSegmentId = ""
            pendingReplayHandoffSource = ""
        }
    }

    /** Caller must hold [stateLock]. Records confirmed active segment identity, source, and monotonic instance ID. */
    fun markActiveTrackMetaLocked(
        source: String,
        continuousRadio: Boolean,
        incrementInstance: Boolean = true,
    ) {
        if (incrementInstance) {
            playbackInstanceId += 1L
        }
        activeTrackSource = source.ifBlank { "fresh" }
        activeContinuousRadio = continuousRadio
        if (pendingReplayHandoffSegmentId.isNotEmpty() && activeSegmentId == pendingReplayHandoffSegmentId) {
            pendingReplayHandoffSegmentId = ""
            pendingReplayHandoffSource = ""
        }
    }

    /** Caller must hold [stateLock]. Reserves a monotonic [stageGen] before async disk read. */
    fun beginStageLocalNextLocked(expectedPresetId: String): StageReservation? {
        if (destroyed.get() || explicitlyStopped) return null
        val nextStageGen = stageGen.incrementAndGet()
        stagedReplayNext = null
        stagedReplayState = "loading"
        stagedReplayFailedSegmentId = ""
        return StageReservation(
            stageGen = nextStageGen,
            playGen = genGuard.currentPlayback(),
            presetId = expectedPresetId.trim().ifEmpty { activePresetId.trim() },
        )
    }

    /** Caller must hold [stateLock]. Marks a failed async stage attempt iff its [stageGen] is current. */
    fun failStageLocalNextLocked(
        reservation: StageReservation,
        failedSegmentId: String = "",
    ): Boolean {
        if (destroyed.get() || explicitlyStopped) return false
        if (stageGen.get() != reservation.stageGen) return false
        if (!genGuard.isPlaybackCurrent(reservation.playGen)) return false
        stagedReplayNext = null
        stagedReplayState = "failed"
        stagedReplayFailedGen = reservation.stageGen
        stagedReplayFailedSegmentId = failedSegmentId.trim()
        return true
    }

    /** Caller must hold [stateLock]. Commits a pre-loaded local replay WAV iff reservation is still valid. */
    fun commitStagedReplayLocked(
        reservation: StageReservation,
        segment: BufferedMusicSegment,
        source: String,
        transitionStyle: TrackTransitionStyle,
    ): Boolean {
        if (destroyed.get() || explicitlyStopped) return false
        if (stageGen.get() != reservation.stageGen) return false
        if (!genGuard.isPlaybackCurrent(reservation.playGen)) return false
        val curPreset = activePresetId.trim()
        if (curPreset.isNotEmpty() &&
            reservation.presetId.isNotEmpty() &&
            curPreset != reservation.presetId
        ) {
            return false
        }
        stagedReplayNext = StagedReplaySlot(
            segment = segment.copy(originStageGen = reservation.stageGen),
            source = source,
            transitionStyle = transitionStyle,
            presetId = reservation.presetId,
            stageGen = reservation.stageGen,
        )
        stagedReplayState = "ready"
        stagedReplayFailedSegmentId = ""
        return true
    }

    /** Caller must hold [stateLock]. Restores a popped local replay back after seek interrupts transition. */
    fun restoreStagedReplayLocked(segment: BufferedMusicSegment): Boolean {
        if (destroyed.get() || explicitlyStopped || !segment.isLocalReplay) return false
        if (segment.originStageGen <= 0L || stageGen.get() != segment.originStageGen) return false
        if (stagedReplayNext != null) return false
        val style = segment.preferredTransitionStyle ?: TrackTransitionStyle.ALBUM_BREATHING_GAP
        stagedReplayNext = StagedReplaySlot(
            segment = segment,
            source = segment.sourceKind,
            transitionStyle = style,
            presetId = segment.presetId,
            stageGen = segment.originStageGen,
        )
        stagedReplayState = "ready"
        pendingReplayHandoffSegmentId = ""
        pendingReplayHandoffSource = ""
        return true
    }

    /** Caller must hold [stateLock]. Pops [stagedReplayNext] for zero-gap EOF or manual skip. */
    fun popStagedReplayForEofGapFillLocked(): BufferedMusicSegment? {
        if (destroyed.get() || explicitlyStopped || pauseSignal.paused) return null
        val slot = stagedReplayNext ?: return null
        val curPreset = activePresetId.trim()
        if (curPreset.isNotEmpty() &&
            slot.presetId.isNotEmpty() &&
            curPreset != slot.presetId
        ) {
            stagedReplayNext = null
            stagedReplayState = "idle"
            return null
        }
        stagedReplayNext = null
        stagedReplayState = "idle"
        pendingReplayHandoffSegmentId = slot.segment.segmentId
        pendingReplayHandoffSource = slot.source
        return slot.segment
    }

    /** Caller must hold [stateLock]. True when a preset-compatible staged replay is ready. */
    fun hasEligibleStagedReplayLocked(): Boolean {
        if (destroyed.get() || explicitlyStopped) return false
        val slot = stagedReplayNext ?: return false
        val curPreset = activePresetId.trim()
        return curPreset.isEmpty() || slot.presetId.isEmpty() || curPreset == slot.presetId
    }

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
    @Volatile var lastError: String? = null
    @Volatile var transitionInProgress: Boolean = false
    @Volatile var lastHandoffCompletedAtMs: Long = 0L
    var explicitlyStopped: Boolean = false
    var playLoopExiting: Boolean = false

    private fun isTransitionActiveOrJustCompletedLocked(): Boolean {
        if (transitionInProgress || launchingBufferedNext) return true
        val completedAt = lastHandoffCompletedAtMs
        if (completedAt > 0L) {
            val elapsed = nowMs() - completedAt
            if (elapsed in 0L..2_000L) return true
        }
        return false
    }

    sealed class CrossfadePlan {
        data class LaunchBuffered(val segment: BufferedMusicSegment, val playGen: Long) : CrossfadePlan()
        object SignaledLoop : CrossfadePlan()
        data class Rejected(val code: String) : CrossfadePlan()
    }

    data class PauseResolution(val isLatePrebufferPause: Boolean)

    data class ResumeResolution(
        val launchPlan: CrossfadePlan? = null,
        val remoteHandled: Boolean = false,
        val changedToWait: Boolean = false,
        val shouldReturnNull: Boolean = false,
    )

    data class ThermalChangeDecision(
        val ignored: Boolean,
        val levelName: String = "normal",
        val isCritical: Boolean = false,
        val syncIdle: Boolean = false,
    )

    /** Lock-free cancel mark for the active foreground handle, safe inside `withLivenessTransition`. */
    fun markSlotHandlesCancelledLocked() {
        activeForegroundHandle?.markCancelled()
    }

    fun cancelSlotHandlesLocked() {
        activeForegroundHandle?.cancel()
        activeForegroundHandle = null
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

    /** Caller must hold [stateLock]. Atomically checks stop/pause/staged replay and reserves launch. */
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
        // Hard invariant: AUTOMATIC handoffs NEVER retire or interrupt an active foreground loop.
        if (automatic && activePlayLoop && !playLoopExiting) {
            return CrossfadePlan.Rejected("ALREADY_PLAYING")
        }
        if (!hasEligibleStagedReplayLocked()) {
            if (isAutomaticHandoffAlreadyActive(
                    automatic = automatic,
                    launchingNext = launchingBufferedNext,
                    state = state,
                    activePlayLoop = activePlayLoop,
                    playLoopExiting = playLoopExiting,
                )
            ) {
                return CrossfadePlan.Rejected("ALREADY_PLAYING")
            }
            if (!automatic && isTransitionActiveOrJustCompletedLocked()) {
                return CrossfadePlan.Rejected("ALREADY_TRANSITIONING")
            }
            return CrossfadePlan.Rejected("NO_BUFFERED_SEGMENT")
        }

        val loopAbsent = !activePlayLoop || playLoopExiting
        val oldFg = activeForegroundHandle
        var launchGen = genGuard.currentPlayback()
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
            val seg = popStagedReplayForEofGapFillLocked()
                ?: return CrossfadePlan.Rejected("NO_BUFFERED_SEGMENT")
            activeSegmentId = seg.segmentId
            activePresetId = seg.presetId
            activeSeed = seg.seed
            activeTrackSource = seg.sourceKind
            activeContinuousRadio = seg.continuousRadio
            positionMs = 0L
            durationMs = seg.durationMs
            amplitude = 0.0
            npuReleased = true
            renderComplete = false
            launchingBufferedNext = true
            playLoopExiting = false
            if (state == "paused") state = "idle"
            applyCrossfadePauseSignal(pauseSignal, loopAbsent = true, manual = !automatic)
            return CrossfadePlan.LaunchBuffered(seg, launchGen)
        }
        applyCrossfadePauseSignal(
            pauseSignal,
            loopAbsent = false,
            manual = !automatic,
            onPlayExistingTrack = onPlayExistingTrack,
        )
        return CrossfadePlan.SignaledLoop
    }

    /** Caller must hold [stateLock]. Applies pause transition and invokes [onPauseTrack] when required. */
    fun resolvePauseLocked(onPauseTrack: () -> Unit = {}): PauseResolution {
        val isLatePrebufferPause = shouldEnterBufferingPaused(
            state = state,
            hasStagedNext = hasEligibleStagedReplayLocked(),
            backgroundJobActive = backgroundJobActive(),
            stagedReplayLoading = stagedReplayState == "loading",
        )
        if (isLatePrebufferPause) {
            bufferingPaused = true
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

    /** Caller must hold [stateLock]. Single unified resume path. */
    fun resolveResumeLocked(
        remoteAction: String?,
        activePlayLoop: Boolean,
        onPlayTrack: () -> Unit = {},
    ): ResumeResolution {
        val stagedLoading = stagedReplayState == "loading"
        val bgActive = backgroundJobActive()
        when (
            resolveMusicResumeAction(
                bufferingPaused = bufferingPaused,
                hasStagedNext = hasEligibleStagedReplayLocked(),
                state = state,
                launchingNext = launchingBufferedNext,
                pauseSignalPaused = pauseSignal.paused,
                backgroundJobActive = bgActive,
                stagedReplayLoading = stagedLoading,
            )
        ) {
            MusicResumeAction.LAUNCH_STAGED -> {
                bufferingPaused = false
                val plan = prepareCrossfadeOrPromotionLocked(
                    automatic = false,
                    activePlayLoop = activePlayLoop,
                    onPlayExistingTrack = onPlayTrack,
                )
                return if (plan is CrossfadePlan.Rejected) {
                    if (!destroyed.get() && (bgActive || stagedLoading)) {
                        pauseSignal.resume()
                        ResumeResolution(remoteHandled = true, changedToWait = true)
                    } else {
                        ResumeResolution(remoteHandled = false)
                    }
                } else {
                    ResumeResolution(launchPlan = plan, remoteHandled = true)
                }
            }
            MusicResumeAction.WAIT_FOR_BACKGROUND,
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

    /** Caller must hold [stateLock]. Atomically verifies playback generation before transitioning to `error`. */
    fun abortPlaybackFailureLocked(
        myPlayGen: Long,
        errorCode: String,
        streaming: StreamingMusicSegment? = null,
        expectedProducerGen: Long? = null,
        requireStreamingMatch: Boolean = false,
        onMarkExtraHandlesCancelled: () -> Unit = {},
        onCancelExtraHandles: () -> Unit = {},
    ): Long? {
        if (destroyed.get() ||
            !genGuard.isPlaybackCurrent(myPlayGen) ||
            (expectedProducerGen != null && producerGen.get() != expectedProducerGen) ||
            (requireStreamingMatch && streaming != null && activeForegroundHandle?.segment !== streaming)
        ) {
            return null
        }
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
        transitionInProgress = false
        lastHandoffCompletedAtMs = 0L
        lastError = errorCode
        state = "error"
        amplitude = 0.0
        pauseSignal.reset()
        cancelSlotHandlesLocked()
        onCancelExtraHandles()
        streaming?.cancel()
        clearStagedReplayLocked()
        return errorGen
    }

    /** Caller must hold [stateLock]. Updates thermal gate from OS status. */
    fun handleThermalStatusChangedLocked(
        status: Int,
        onPerfDegraded: () -> Unit = {},
    ): ThermalChangeDecision = handleThermalStateChangedLocked(
        osStatus = status,
        batteryTenthsC = -1,
        onPerfDegraded = onPerfDegraded,
    )

    /** Caller must hold [stateLock]. Updates thermal gate from `(osStatus, batteryTenthsC)`. */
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
        return ThermalChangeDecision(
            ignored = false,
            levelName = advice.levelName,
            isCritical = !advice.allowPrebuffer,
            syncIdle = state == "idle",
        )
    }

    /** Caller must hold [stateLock]. Builds the EventChannel / `getState()` snapshot map. */
    fun buildStateSnapshotLocked(): MutableMap<String, Any?> {
        val hasStaged = hasEligibleStagedReplayLocked()
        val stagedLoading = stagedReplayState == "loading"
        val isBufferingPaused = resolveEffectiveBufferingPaused(
            state = state,
            bufferingPaused = bufferingPaused,
            hasStagedNext = hasStaged,
            backgroundJobActive = backgroundJobActive(),
            stagedReplayLoading = stagedLoading,
        )
        val effectiveState = when {
            isBufferingPaused -> "paused"
            state == "idle" && launchingBufferedNext -> "generating"
            else -> state
        }
        val snapshotStagedId = when {
            stagedReplayNext != null -> stagedReplayNext!!.segment.segmentId
            pendingReplayHandoffSegmentId.isNotEmpty() -> pendingReplayHandoffSegmentId
            stagedReplayState == "failed" -> stagedReplayFailedSegmentId
            else -> ""
        }
        val snapshotStagedGen = if (stagedReplayState == "failed" && stagedReplayFailedGen > 0L) {
            stagedReplayFailedGen
        } else {
            stageGen.get()
        }
        return linkedMapOf(
            "state" to effectiveState,
            "bufferingPaused" to isBufferingPaused,
            "stage" to stage,
            "stageCurrent" to stageCurrent,
            "stageTotal" to stageTotal,
            "positionMs" to positionMs,
            "durationMs" to durationMs,
            "amplitude" to amplitude,
            "segmentId" to activeSegmentId,
            "presetId" to activePresetId,
            "seed" to activeSeed,
            "thermalLevel" to thermalGate.currentAdvice().levelName,
            "npuReleased" to npuReleased,
            "renderComplete" to renderComplete,
            "seekableMs" to seekableMs,
            "waveformPeaks" to waveformPeaks,
            "activeTrackSource" to activeTrackSource,
            "playbackInstanceId" to playbackInstanceId,
            "activeContinuousRadio" to continuousRadioMode,
            "continuousRadioMode" to continuousRadioMode,
            "stagedReplayReady" to (stagedReplayNext != null),
            "stagedReplayState" to stagedReplayState,
            "stagedReplayGen" to snapshotStagedGen,
            "stagedReplaySource" to (stagedReplayNext?.source ?: pendingReplayHandoffSource),
            "stagedReplaySegmentId" to snapshotStagedId,
            "stagedReplayTrackId" to snapshotStagedId,
            "handoffTargetSegmentId" to pendingReplayHandoffSegmentId,
            "handoffTargetSource" to pendingReplayHandoffSource,
            "stagedReplayHandoff" to pendingReplayHandoffSegmentId.isNotEmpty(),
            "error" to lastError,
        )
    }

    /** Caller must hold [stateLock]. Builds the media notification snapshot via [MusicServiceSnapshotPolicy]. */
    fun buildServiceSnapshotLocked(): MusicNowPlayingSnapshot = MusicServiceSnapshotPolicy.resolve(
        title = activePresetId,
        playerState = state,
        hasStagedNext = hasEligibleStagedReplayLocked(),
        positionMs = positionMs,
        durationMs = durationMs,
        bufferingPaused = bufferingPaused,
        launchingNext = launchingBufferedNext,
        backgroundJobActive = backgroundJobActive() && activeContinuousRadio && !explicitlyStopped,
        stagedReplayLoading = stagedReplayState == "loading" && activeContinuousRadio && !explicitlyStopped,
    )
}

internal data class StreamEofCacheCursor(
    val positionMs: Long,
    val updateCursor: Boolean,
)

/** Caller must hold `stateLock`. Updates persistent resume cursor only for the active segment. */
internal fun resolveStreamEofCacheCursor(
    activeSegmentId: String,
    streamSegmentId: String,
    currentPositionMs: Long,
): StreamEofCacheCursor =
    if (activeSegmentId.isNotEmpty() && activeSegmentId == streamSegmentId) {
        StreamEofCacheCursor(
            positionMs = currentPositionMs.coerceAtLeast(0L),
            updateCursor = true,
        )
    } else {
        StreamEofCacheCursor(
            positionMs = 0L,
            updateCursor = false,
        )
    }
