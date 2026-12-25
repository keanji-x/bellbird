package io.bellbird.tts.music

import java.util.concurrent.ExecutorService
import java.util.concurrent.RejectedExecutionException
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.atomic.AtomicReference

internal data class BufferedMusicSegment(
    val segmentId: String,
    val presetId: String,
    val seed: Long,
    val pcm: ByteArray,
    val hasRollingReference: Boolean = false,
    val rollingSessionId: String = "",
    val sourceKind: String = "fresh",
    val preferredTransitionStyle: TrackTransitionStyle? = null,
    val originStageGen: Long = 0L,
    val continuousRadio: Boolean = true,
) {
    val isLocalReplay: Boolean
        get() = sourceKind == "favorite" || sourceKind == "cached"

    val durationMs: Long
        get() = pcm.size.toLong() * 1000L /
            (StereoCrossfadeMixer.SAMPLE_RATE.toLong() * StereoCrossfadeMixer.FRAME_BYTES)
}

/** Thread-safe slot ensuring `cancelFn(ptr)` never races with `freeFn(ptr)` (zero UAF / double-free). */
internal class NativeCancelTokenSlot(
    private val cancelFn: (Long) -> Unit,
    private val freeFn: (Long) -> Unit,
) {
    private val lock = Any()
    private var ptr: Long = 0L
    private var cancelled: Boolean = false

    fun reset() = synchronized(lock) {
        cancelled = false
    }

    fun publish(newPtr: Long) {
        require(newPtr != 0L)
        synchronized(lock) {
            ptr = newPtr
            if (cancelled) {
                cancelFn(newPtr)
            }
        }
    }

    fun cancel() = synchronized(lock) {
        cancelled = true
        val p = ptr
        if (p != 0L) {
            cancelFn(p)
        }
    }

    fun detachAndFree() {
        val toFree = synchronized(lock) {
            val p = ptr
            ptr = 0L
            p
        }
        if (toFree != 0L) {
            freeFn(toFree)
        }
    }
}

/** Thread-safe slot synchronizing progress polling with stream handle release. */
internal class ActiveStreamSlot(
    private val freeFn: (Long) -> Unit,
) {
    private val lock = Any()
    private var streamPtr: Long = 0L

    fun publish(ptr: Long) = synchronized(lock) {
        streamPtr = ptr
    }

    fun poll(pollFn: (Long) -> Unit) = synchronized(lock) {
        val p = streamPtr
        if (p != 0L) pollFn(p)
    }

    fun detachAndFree() {
        val toFree = synchronized(lock) {
            val p = streamPtr
            streamPtr = 0L
            p
        }
        if (toFree != 0L) {
            freeFn(toFree)
        }
    }
}

/**
 * Seqlock bracket guarding atomic updates to `(genGuard, producerGen, handle.liveness)`
 * under `stateLock` so lock-free `StreamProducerHandle.isStale(...)` readers never
 * observe a torn snapshot across promotion transitions.
 */
internal inline fun <T> withLivenessTransition(
    seq: AtomicLong,
    block: () -> T,
): T {
    seq.incrementAndGet() // even -> odd
    return try {
        block()
    } finally {
        seq.incrementAndGet() // odd -> even
    }
}

/**
 * Returns `true` when an automatic (non-user-initiated) handoff must be suppressed
 * to respect an explicit stop without clearing stop state or touching tracks.
 */
internal fun isAutomaticHandoffBlockedByStop(
    automatic: Boolean,
    explicitlyStopped: Boolean,
): Boolean = automatic && explicitlyStopped

/**
 * Returns `true` when an automatic (non-user-initiated) handoff must be suppressed
 * to respect pause flags without clearing pause state or discarding buffered audio.
 */
internal fun isAutomaticHandoffBlockedByPause(
    automatic: Boolean,
    bufferingPaused: Boolean,
    pauseSignalPaused: Boolean,
    state: String,
): Boolean = automatic && (bufferingPaused || pauseSignalPaused || state == "paused")

/**
 * Returns `true` when an automatic handoff finds no queued candidate because playback
 * is already active or launching (e.g., remote Play already promoted segment B before
 * its `playing` snapshot reached Flutter).
 */
internal fun isAutomaticHandoffAlreadyActive(
    automatic: Boolean,
    launchingBufferedNext: Boolean,
    state: String,
    activePlayLoop: Boolean,
    playLoopExiting: Boolean = false,
): Boolean = automatic && (launchingBufferedNext || state == "playing" || (activePlayLoop && !playLoopExiting))

/** Immutable liveness tuple enabling lock-free staleness checks across promotion transitions. */
internal data class HandleLiveness(
    val isForeground: Boolean,
    val playGen: Long,
    val producerGen: Long,
    val prebufferGen: Long?,
    val retired: Boolean = false,
    val cancelled: Boolean = false,
)

/**
 * Per-stream ownership handle encapsulating a native stream's cancel token,
 * progress polling slot, streaming PCM buffer, and background->foreground
 * promotion state. Moving a promoted prebuffer handle from `activePrebufferHandle`
 * to `activeForegroundHandle` transfers its liveness check from `prebufferGen`
 * to `(promotedPlayGen, promotedProducerGen)` so launching the next prebuffer
 * never cancels or stales out the promoted segment.
 */
internal class StreamProducerHandle(
    val segment: StreamingMusicSegment,
    val tokenSlot: NativeCancelTokenSlot,
    val streamSlot: ActiveStreamSlot,
    val initialPlayGen: Long,
    initialProducerGen: Long = 0L,
    val initialPrebufferGen: Long? = null,
    val prebufferTask: PrebufferTaskState? = null,
    val isBackgroundInitial: Boolean = false,
    val seekBuffer: SeekablePcmBuffer = SeekablePcmBuffer(),
) {
    private val livenessRef = AtomicReference(
        HandleLiveness(
            isForeground = !isBackgroundInitial,
            playGen = initialPlayGen,
            producerGen = initialProducerGen,
            prebufferGen = if (isBackgroundInitial) initialPrebufferGen else null,
        ),
    )

    @Volatile var npuReleased: Boolean = false
    @Volatile var startGateOpened: Boolean = false
    @Volatile var readyForStreamingHandoff: Boolean = false
        private set
    @Volatile var promotedToForeground: Boolean = false
        private set
    @Volatile var awaitingForegroundStart: Boolean = false
        private set
    private val foregroundStartClaimed = AtomicBoolean(true)

    fun claimForegroundStart(): Boolean {
        if (!foregroundStartClaimed.compareAndSet(false, true)) return false
        awaitingForegroundStart = false
        return true
    }

    val isForeground: Boolean
        get() = livenessRef.get().isForeground

    val activePlayGen: Long
        get() = livenessRef.get().playGen

    val activeProducerGen: Long
        get() = livenessRef.get().producerGen

    val isCancelled: Boolean
        get() = livenessRef.get().cancelled

    val isRetired: Boolean
        get() = livenessRef.get().retired

    /**
     * Direct staleness check for callers already holding `stateLock` (outside any
     * concurrent `withLivenessTransition` spin). Do NOT use lock-free.
     */
    fun isStaleLocked(
        destroyed: Boolean,
        genGuard: MusicGenerationGuard,
        currentProducerGen: Long,
    ): Boolean {
        if (destroyed) return true
        val l = livenessRef.get()
        if (l.retired || l.cancelled) return true
        if (l.isForeground) {
            return !genGuard.isPlaybackCurrent(l.playGen) || currentProducerGen != l.producerGen
        }
        val pbGen = l.prebufferGen ?: return true
        return (prebufferTask?.notified?.get() == true) ||
            !genGuard.isPrebufferCurrent(l.playGen, pbGen)
    }

    /**
     * Lock-free seqlock staleness check safe to invoke from `StreamingMusicSegment.readFrame`,
     * pollers, and producer loops without acquiring `stateLock`.
     * Reads `(liveness, genGuard, producerGen)` consistently between matching even values
     * of [transitionSeq], eliminating torn snapshots during promotion.
     */
    fun isStale(
        destroyed: () -> Boolean,
        genGuard: MusicGenerationGuard,
        currentProducerGen: () -> Long,
        transitionSeq: AtomicLong,
        afterReadLivenessForTest: (() -> Unit)? = null,
    ): Boolean {
        if (destroyed()) return true
        var spins = 0
        while (true) {
            val s1 = transitionSeq.get()
            if ((s1 and 1L) != 0L) {
                if (++spins > 64) Thread.yield()
                continue
            }
            val l = livenessRef.get()
            if (l.retired || l.cancelled) return true
            afterReadLivenessForTest?.invoke()
            val stale = if (l.isForeground) {
                !genGuard.isPlaybackCurrent(l.playGen) || currentProducerGen() != l.producerGen
            } else {
                val pbGen = l.prebufferGen
                if (pbGen == null) {
                    true
                } else {
                    (prebufferTask?.notified?.get() == true) ||
                        !genGuard.isPrebufferCurrent(l.playGen, pbGen)
                }
            }
            if (transitionSeq.get() == s1) {
                return stale
            }
            if (++spins > 64) Thread.yield()
        }
    }

    /** Caller must hold `stateLock`. Marks this unpromoted prebuffer ready for streaming handoff iff `(npuReleased && startGateOpened)` and live. */
    fun tryMarkReadyForStreamingHandoffLocked(
        destroyed: Boolean,
        genGuard: MusicGenerationGuard,
        currentProducerGen: Long,
        thermalAllowed: Boolean,
    ): Boolean {
        if (destroyed || !thermalAllowed || promotedToForeground || readyForStreamingHandoff) {
            return false
        }
        if (!npuReleased || !startGateOpened) {
            return false
        }
        if (isStaleLocked(destroyed, genGuard, currentProducerGen)) {
            return false
        }
        readyForStreamingHandoff = true
        return true
    }

    /**
     * Caller must hold `stateLock` and MUST already have advanced `genGuard` and
     * `producerGen` to `(newPlayGen, newProducerGen)` before calling this method.
     */
    fun promoteToForegroundLocked(
        newPlayGen: Long,
        newProducerGen: Long,
        thermalAllowed: Boolean = true,
        requireReadyForHandoff: Boolean = true,
        awaitForegroundStart: Boolean = false,
    ): Boolean {
        val cur = livenessRef.get()
        if (!thermalAllowed ||
            promotedToForeground ||
            (requireReadyForHandoff && !readyForStreamingHandoff) ||
            cur.retired ||
            cur.cancelled
        ) {
            return false
        }
        promotedToForeground = true
        readyForStreamingHandoff = false
        awaitingForegroundStart = awaitForegroundStart
        foregroundStartClaimed.set(!awaitForegroundStart)
        livenessRef.set(
            HandleLiveness(
                isForeground = true,
                playGen = newPlayGen,
                producerGen = newProducerGen,
                prebufferGen = null,
                retired = false,
                cancelled = false,
            ),
        )
        return true
    }

    /** Lock-free state mark safe to invoke inside `withLivenessTransition` (acquires zero monitors). */
    fun markRetired() {
        while (true) {
            val cur = livenessRef.get()
            if (cur.retired) break
            if (livenessRef.compareAndSet(cur, cur.copy(retired = true))) break
        }
        readyForStreamingHandoff = false
        awaitingForegroundStart = false
    }

    /** Lock-free state mark safe to invoke inside `withLivenessTransition` (acquires zero monitors). */
    fun markCancelled() {
        while (true) {
            val cur = livenessRef.get()
            if (cur.cancelled) break
            if (livenessRef.compareAndSet(cur, cur.copy(cancelled = true))) break
        }
        readyForStreamingHandoff = false
        awaitingForegroundStart = false
    }

    fun retire() {
        markRetired()
        tokenSlot.cancel()
    }

    fun cancel() {
        markCancelled()
        tokenSlot.cancel()
        segment.cancel()
    }
}

/** Result of an atomic prebuffer-to-foreground promotion under `stateLock`. */
internal data class PromotionCommitResult(
    val handle: StreamProducerHandle,
    val playGen: Long,
    val producerGen: Long,
)

/**
 * Caller must hold `stateLock`. Validates [prebuf] against the CURRENT generation
 * FIRST (before mutating `genGuard` or `producerGen`), then atomically advances
 * `playGen` (when [advancePlaybackGen] is true), advances `producerGen`, retires
 * any prior foreground handle, and flips [prebuf] to foreground inside a single
 * [withLivenessTransition] seqlock bracket.
 */
internal fun promoteActivePrebufferAtomicLocked(
    destroyed: Boolean,
    thermalAllowed: Boolean,
    prebuf: StreamProducerHandle?,
    activeForeground: StreamProducerHandle?,
    genGuard: MusicGenerationGuard,
    producerGen: AtomicLong,
    livenessTransitionSeq: AtomicLong,
    advancePlaybackGen: Boolean,
    retireOldForeground: Boolean = true,
    requireReadyForHandoff: Boolean = true,
    awaitForegroundStart: Boolean = false,
    onCommitted: (PromotionCommitResult) -> Unit = {},
): PromotionCommitResult? {
    if (destroyed || !thermalAllowed || prebuf == null) return null
    if (prebuf.promotedToForeground || (requireReadyForHandoff && !prebuf.readyForStreamingHandoff)) return null
    if (prebuf.isStaleLocked(destroyed, genGuard, producerGen.get())) return null

    val oldFgToRetire = if (retireOldForeground && activeForeground != null && activeForeground !== prebuf) {
        activeForeground
    } else {
        null
    }
    val committed = withLivenessTransition(livenessTransitionSeq) {
        oldFgToRetire?.markRetired()
        val targetPlayGen = if (advancePlaybackGen) {
            genGuard.nextPlayback()
        } else {
            genGuard.currentPlayback()
        }
        val targetProdGen = producerGen.incrementAndGet()
        if (!prebuf.promoteToForegroundLocked(
                newPlayGen = targetPlayGen,
                newProducerGen = targetProdGen,
                thermalAllowed = true,
                requireReadyForHandoff = requireReadyForHandoff,
                awaitForegroundStart = awaitForegroundStart,
            )
        ) {
            return@withLivenessTransition null
        }
        PromotionCommitResult(
            handle = prebuf,
            playGen = targetPlayGen,
            producerGen = targetProdGen,
        )
    } ?: return null
    // Cancel native token & segment strictly AFTER exiting withLivenessTransition so the
    // seqlock sequence is even before touching any external monitor.
    oldFgToRetire?.retire()
    oldFgToRetire?.segment?.cancel()
    onCommitted(committed)
    return committed
}

/**
 * Caller must hold `stateLock`. Atomically cancels and detaches a failed/aborted
 * unpromoted prebuffer so Segment A cannot promote it before `prebufferCancelled`
 * is emitted outside `stateLock`. Returns `true` if [handle] was the active prebuffer.
 */
internal fun detachFailedUnpromotedPrebufferLocked(
    handle: StreamProducerHandle,
    activePrebufferHandle: () -> StreamProducerHandle?,
    clearPrebuffer: () -> Unit,
): Boolean {
    if (handle.promotedToForeground) return false
    handle.cancel()
    return if (activePrebufferHandle() === handle) {
        clearPrebuffer()
        true
    } else {
        false
    }
}

/** Lock-free monotonic generation guard backed by an immutable [GenPair] in an [AtomicReference]. */
internal class MusicGenerationGuard {
    private data class GenPair(val playback: Long, val prebuffer: Long)

    private val state = AtomicReference(GenPair(0L, 0L))

    fun nextPlayback(): Long =
        state.updateAndGet { GenPair(it.playback + 1L, it.prebuffer + 1L) }.playback

    fun nextPrebuffer(): Pair<Long, Long> {
        val next = state.updateAndGet { GenPair(it.playback, it.prebuffer + 1L) }
        return next.playback to next.prebuffer
    }

    fun invalidateAll(): Long =
        state.updateAndGet { GenPair(it.playback + 1L, it.prebuffer + 1L) }.playback

    fun currentPlayback(): Long = state.get().playback

    fun currentPrebuffer(): Long = state.get().prebuffer

    fun isPlaybackCurrent(gen: Long): Boolean = state.get().playback == gen

    fun isPrebufferCurrent(playGen: Long, prebufGen: Long): Boolean {
        val cur = state.get()
        return cur.playback == playGen && cur.prebuffer == prebufGen
    }
}

/** Wait/notify coordinator allowing `crossfadeToNext()` / `resume()` / `stop()` to wake a paused loop immediately. */
internal class PauseCrossfadeSignal {
    private val monitor = Object()
    @Volatile var paused: Boolean = false
        private set
    private var crossfadeRequested: Boolean = false
    private var crossfadeManual: Boolean = false

    fun pause() = synchronized(monitor) {
        paused = true
    }

    fun resume() = synchronized(monitor) {
        paused = false
        monitor.notifyAll()
    }

    fun requestCrossfadeAndWake(manual: Boolean = true) = synchronized(monitor) {
        crossfadeRequested = true
        crossfadeManual = manual
        paused = false
        monitor.notifyAll()
    }

    fun reset() = synchronized(monitor) {
        paused = false
        crossfadeRequested = false
        crossfadeManual = false
        monitor.notifyAll()
    }

    val isCrossfadeRequested: Boolean
        get() = synchronized(monitor) { crossfadeRequested }

    /** Consumes any pending crossfade request and returns its kind (`MANUAL`, `AUTOMATIC`, or `NONE`). */
    fun consumeCrossfadeRequest(): CrossfadeTrigger = synchronized(monitor) {
        if (!crossfadeRequested) {
            CrossfadeTrigger.NONE
        } else {
            val trigger = if (crossfadeManual) CrossfadeTrigger.MANUAL else CrossfadeTrigger.AUTOMATIC
            crossfadeRequested = false
            crossfadeManual = false
            trigger
        }
    }

    fun consumeCrossfade(): Boolean = consumeCrossfadeRequest() != CrossfadeTrigger.NONE

    fun wake() = synchronized(monitor) {
        monitor.notifyAll()
    }

    fun awaitIfPaused(shouldAbort: () -> Boolean) = synchronized(monitor) {
        while (paused && !crossfadeRequested && !shouldAbort()) {
            try {
                monitor.wait(100L)
            } catch (_: InterruptedException) {
                return@synchronized
            }
        }
    }
}

internal enum class CrossfadeTrigger {
    NONE,
    MANUAL,
    AUTOMATIC,
}

/** Returns `true` when pausing should enter `bufferingPaused` (idle late-prebuffer or promoted StartGate wait). */
internal fun shouldEnterBufferingPaused(
    state: String,
    prebufferInFlight: Boolean,
    hasBufferedNext: Boolean,
    awaitingForegroundStart: Boolean = false,
    backgroundJobActive: Boolean = false,
): Boolean =
    (state == "idle" && (prebufferInFlight || hasBufferedNext || backgroundJobActive)) ||
        (state == "generating" && awaitingForegroundStart)

/** Returns `true` while snapshots must consistently report `state="paused"` with `bufferingPaused=true`. */
internal fun resolveEffectiveBufferingPaused(
    state: String,
    bufferingPaused: Boolean,
    prebufferInFlight: Boolean,
    hasBufferedNext: Boolean,
    awaitingForegroundStart: Boolean = false,
    backgroundJobActive: Boolean = false,
): Boolean =
    bufferingPaused &&
        ((state == "idle" && (prebufferInFlight || hasBufferedNext || backgroundJobActive)) ||
            (state == "generating" && awaitingForegroundStart))

/**
 * Returns `true` when clearing the background prebuffer slot may also clear `bufferingPaused`.
 * Foreground StartGate waits own `bufferingPaused` independently so background `seg_3`
 * cancellation/failure can never clobber foreground `seg_2`'s paused state.
 */
internal fun shouldClearBufferingPausedOnPrebufferClear(
    clearBufferedNext: Boolean,
    awaitingForegroundStart: Boolean,
): Boolean = clearBufferedNext && !awaitingForegroundStart

/**
 * Resolves how a prebuffer worker must behave after thermal cooldown completes
 * or exits early, ensuring promoted foreground handles never drop into
 * background thermal rejection or silently stall in `generating`.
 */
internal enum class PostCooldownAction {
    PROCEED_AS_FOREGROUND,
    PROCEED_AS_BACKGROUND,
    SKIP_STALE,
    ABORT_PROMOTED_FOREGROUND,
    REJECT_BACKGROUND_THERMAL,
}

internal fun resolvePostCooldownAction(
    proceedCooldown: Boolean,
    promotedToForeground: Boolean,
    isStale: Boolean,
    thermalRejectReason: String?,
): PostCooldownAction = when {
    !proceedCooldown -> when {
        promotedToForeground && !isStale -> PostCooldownAction.ABORT_PROMOTED_FOREGROUND
        promotedToForeground -> PostCooldownAction.SKIP_STALE
        else -> PostCooldownAction.REJECT_BACKGROUND_THERMAL
    }
    isStale -> PostCooldownAction.SKIP_STALE
    promotedToForeground -> PostCooldownAction.PROCEED_AS_FOREGROUND
    thermalRejectReason != null -> PostCooldownAction.REJECT_BACKGROUND_THERMAL
    else -> PostCooldownAction.PROCEED_AS_BACKGROUND
}

internal enum class MusicResumeAction {
    NONE,
    LAUNCH_BUFFERED,
    WAIT_FOR_PREBUFFER,
    CLEAR_LAUNCHING_PAUSE,
    RESUME_TRACK,
}

internal data class InitialTrackStartDecision(
    val isCurrent: Boolean,
    val shouldPlay: Boolean,
    val nextState: String,
)

/** Atomically checks generation/track/pause, publishes state, and starts initial `track.play()`. */
internal fun beginInitialTrackLocked(
    isPlaybackCurrent: Boolean,
    isSameTrack: Boolean,
    isDestroyed: Boolean,
    isPaused: Boolean,
    currentState: String,
    onPublish: (nextState: String) -> Unit,
    onPlay: () -> Unit,
): InitialTrackStartDecision {
    if (!isPlaybackCurrent || isDestroyed) {
        return InitialTrackStartDecision(isCurrent = false, shouldPlay = false, nextState = currentState)
    }
    val shouldPlay = canTransitionCrossfadeToPlaying(
        isPlaybackCurrent = true,
        isSameTrack = isSameTrack,
        isDestroyed = false,
        isPaused = isPaused,
        currentState = currentState,
    )
    val nextState = if (shouldPlay) "playing" else "paused"
    onPublish(nextState)
    if (shouldPlay) {
        onPlay()
    }
    return InitialTrackStartDecision(isCurrent = true, shouldPlay = shouldPlay, nextState = nextState)
}

/**
 * Atomically handles track-reuse handoff (`startTrackInitially == false`):
 * derives published state strictly from [isPaused] (`pauseSignal.paused`), never stale
 * `currentState == "paused"`, and pauses the reused track if a pause raced in.
 */
internal fun reuseTrackHandoffLocked(
    isPlaybackCurrent: Boolean,
    isSameTrack: Boolean,
    isDestroyed: Boolean,
    isPaused: Boolean,
    currentState: String,
    onPublish: (nextState: String) -> Unit,
    onPauseTrack: () -> Unit,
): InitialTrackStartDecision {
    if (!isPlaybackCurrent || isDestroyed || !isSameTrack) {
        return InitialTrackStartDecision(isCurrent = false, shouldPlay = false, nextState = currentState)
    }
    val nextState = if (isPaused) "paused" else "playing"
    onPublish(nextState)
    if (isPaused) {
        onPauseTrack()
    }
    return InitialTrackStartDecision(isCurrent = true, shouldPlay = !isPaused, nextState = nextState)
}

/** Resolves unified resume action under `stateLock`, including committed-but-unstarted launches. */
internal fun resolveMusicResumeAction(
    bufferingPaused: Boolean,
    hasBufferedNext: Boolean,
    prebufferInFlight: Boolean,
    state: String,
    launchingBufferedNext: Boolean,
    pauseSignalPaused: Boolean,
    awaitingForegroundStart: Boolean = false,
    backgroundJobActive: Boolean = false,
): MusicResumeAction = when {
    bufferingPaused && awaitingForegroundStart && state == "generating" ->
        MusicResumeAction.CLEAR_LAUNCHING_PAUSE
    bufferingPaused && hasBufferedNext -> MusicResumeAction.LAUNCH_BUFFERED
    bufferingPaused && (prebufferInFlight || backgroundJobActive) -> MusicResumeAction.WAIT_FOR_PREBUFFER
    bufferingPaused -> MusicResumeAction.NONE
    state == "paused" -> MusicResumeAction.RESUME_TRACK
    launchingBufferedNext && state == "idle" && pauseSignalPaused -> MusicResumeAction.CLEAR_LAUNCHING_PAUSE
    state == "generating" && pauseSignalPaused -> MusicResumeAction.CLEAR_LAUNCHING_PAUSE
    state == "idle" && (prebufferInFlight || backgroundJobActive) && !hasBufferedNext && !launchingBufferedNext ->
        MusicResumeAction.WAIT_FOR_PREBUFFER
    else -> MusicResumeAction.NONE
}

internal data class ResumeNoneOutcome(
    val shouldReturnNull: Boolean,
    val remoteHandled: Boolean,
)

/**
 * Handles [MusicResumeAction.NONE] under `stateLock`: clears stale pause flags
 * (`bufferingPaused` and [pauseSignal]) even when idle/error with no active or
 * prebuffered stream (for example, resuming during critical thermal recovery wait),
 * while leaving `explicitlyStopped` untouched.
 */
internal fun handleResumeNoneLocked(
    bufferingPaused: Boolean,
    state: String,
    remoteAction: String?,
    pauseSignal: PauseCrossfadeSignal,
    onClearBufferingPaused: () -> Unit,
): ResumeNoneOutcome = when {
    bufferingPaused -> {
        onClearBufferingPaused()
        pauseSignal.resume()
        ResumeNoneOutcome(shouldReturnNull = false, remoteHandled = false)
    }
    state == "idle" || state == "error" -> {
        pauseSignal.resume()
        ResumeNoneOutcome(shouldReturnNull = false, remoteHandled = false)
    }
    remoteAction != null -> {
        ResumeNoneOutcome(shouldReturnNull = true, remoteHandled = false)
    }
    else -> {
        pauseSignal.resume()
        ResumeNoneOutcome(shouldReturnNull = false, remoteHandled = false)
    }
}

/**
 * Updates [pauseSignal] for a crossfade/promotion handoff:
 * - When [loopAbsent] is true (launching a fresh `playLoop`), resets both `paused` and
 *   `crossfadeRequested` so the new loop neither starts paused nor consumes a stale
 *   crossfade flag on frame 0.
 * - When [loopAbsent] is false (signaling an active loop), requests crossfade, clears
 *   `paused`, wakes waiters, and resumes the active track.
 */
internal fun applyCrossfadePauseSignal(
    pauseSignal: PauseCrossfadeSignal,
    loopAbsent: Boolean,
    manual: Boolean = true,
    onPlayExistingTrack: () -> Unit = {},
) {
    if (loopAbsent) {
        pauseSignal.reset()
    } else {
        pauseSignal.requestCrossfadeAndWake(manual = manual)
        onPlayExistingTrack()
    }
}

/**
 * Pure JVM leaf-lock tracker allowing `stopAndAwaitStreamsIdle()` to wait for all
 * active foreground/prebuffer native streams to finish freeing native handles without
 * holding `stateLock` across waits.
 */
internal class InFlightStreamTracker {
    private val monitor = Object()
    private var count = 0

    fun enter() = synchronized(monitor) {
        count++
    }

    fun leave() = synchronized(monitor) {
        if (count > 0) {
            count--
            if (count == 0) {
                monitor.notifyAll()
            }
        }
    }

    fun activeCount(): Int = synchronized(monitor) { count }

    fun awaitIdle(timeoutMs: Long): Boolean {
        val deadlineNs = System.nanoTime() + TimeUnit.MILLISECONDS.toNanos(timeoutMs.coerceAtLeast(0L))
        synchronized(monitor) {
            while (count > 0) {
                val leftNs = deadlineNs - System.nanoTime()
                if (leftNs <= 0L) return false
                val waitMs = TimeUnit.NANOSECONDS.toMillis(leftNs).coerceAtLeast(1L)
                try {
                    monitor.wait(waitMs)
                } catch (_: InterruptedException) {
                    Thread.currentThread().interrupt()
                    return count == 0
                }
            }
            return true
        }
    }
}

/**
 * Guard tracking active hot-reload stream-drain windows (caller holds `stateLock`) so
 * `startSegment`, `prebufferNext`, `warmup`, and `reservePlaybackGeneration` cannot open
 * new streams on the old model while `stopAndAwaitStreamsIdle()` is waiting for teardown.
 */
internal class ReloadDrainGate {
    private var depth: Int = 0

    fun isDraining(): Boolean = depth > 0

    fun begin() {
        depth++
    }

    fun end() {
        if (depth > 0) depth--
    }
}

/**
 * Named Runnable wrapping foreground/prebuffer stream tasks so `shutdownNow()` can
 * invoke [cancelBeforeStart] on queued unstarted tasks and release their in-flight
 * handle/tracker slot strictly once (zero counter leak).
 */
internal class TrackedStreamRunnable(
    private val onCleanup: () -> Unit,
    private val body: () -> Unit,
) : Runnable {
    private val cleaned = AtomicBoolean(false)

    fun cancelBeforeStart() {
        if (cleaned.compareAndSet(false, true)) {
            onCleanup()
        }
    }

    override fun run() {
        if (cleaned.get()) return
        try {
            body()
        } finally {
            if (cleaned.compareAndSet(false, true)) {
                onCleanup()
            }
        }
    }
}

internal fun cleanupDrainedStreamRunnables(drained: List<Runnable>) {
    for (task in drained) {
        if (task is TrackedStreamRunnable) {
            task.cancelBeforeStart()
        }
    }
}

/** Safely submit work to an executor that may be concurrently shut down during `destroy()`. */
internal fun submitIfNotDestroyed(
    destroyed: AtomicBoolean,
    executor: ExecutorService,
    block: () -> Unit,
): Boolean {
    if (destroyed.get() || executor.isShutdown) return false
    return try {
        executor.execute(block)
        true
    } catch (_: RejectedExecutionException) {
        false
    }
}

/** Safely submit a [Runnable] (e.g. [TrackedStreamRunnable]) to an executor that may shut down. */
internal fun submitRunnableIfNotDestroyed(
    destroyed: AtomicBoolean,
    executor: ExecutorService,
    task: Runnable,
): Boolean {
    if (destroyed.get() || executor.isShutdown) return false
    return try {
        executor.execute(task)
        true
    } catch (_: RejectedExecutionException) {
        false
    }
}
