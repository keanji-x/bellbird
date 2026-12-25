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
 * observe a torn snapshot across retirement or cancellation transitions.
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

/** Returns `true` when an automatic (non-user-initiated) handoff must be suppressed due to stop. */
internal fun isAutomaticHandoffBlockedByStop(
    automatic: Boolean,
    explicitlyStopped: Boolean,
): Boolean = automatic && explicitlyStopped

/** Returns `true` when an automatic (non-user-initiated) handoff must be suppressed due to pause. */
internal fun isAutomaticHandoffBlockedByPause(
    automatic: Boolean,
    bufferingPaused: Boolean,
    pauseSignalPaused: Boolean,
    state: String,
): Boolean = automatic && (bufferingPaused || pauseSignalPaused || state == "paused")

/** Returns `true` when an automatic handoff finds no queued candidate because playback is already active. */
internal fun isAutomaticHandoffAlreadyActive(
    automatic: Boolean,
    launchingNext: Boolean,
    state: String,
    activePlayLoop: Boolean,
    playLoopExiting: Boolean = false,
): Boolean = automatic && (launchingNext || state == "playing" || (activePlayLoop && !playLoopExiting))

/** Immutable liveness tuple enabling lock-free staleness checks on the active foreground handle. */
internal data class HandleLiveness(
    val playGen: Long,
    val producerGen: Long,
    val retired: Boolean = false,
    val cancelled: Boolean = false,
)

/**
 * Per-stream ownership handle encapsulating a foreground native stream's cancel token,
 * progress polling slot, and lock-free generation-guarded liveness state.
 */
internal class StreamProducerHandle(
    val segment: StreamingMusicSegment,
    val tokenSlot: NativeCancelTokenSlot,
    val streamSlot: ActiveStreamSlot,
    val initialPlayGen: Long,
    initialProducerGen: Long = 0L,
) {
    private val livenessRef = AtomicReference(
        HandleLiveness(
            playGen = initialPlayGen,
            producerGen = initialProducerGen,
        ),
    )

    @Volatile var npuReleased: Boolean = false

    val activePlayGen: Long
        get() = livenessRef.get().playGen

    val activeProducerGen: Long
        get() = livenessRef.get().producerGen

    val isCancelled: Boolean
        get() = livenessRef.get().cancelled

    val isRetired: Boolean
        get() = livenessRef.get().retired

    /** Direct staleness check for callers already holding `stateLock`. */
    fun isStaleLocked(
        destroyed: Boolean,
        genGuard: MusicGenerationGuard,
        currentProducerGen: Long,
    ): Boolean {
        if (destroyed) return true
        val l = livenessRef.get()
        if (l.retired || l.cancelled) return true
        return !genGuard.isPlaybackCurrent(l.playGen) || currentProducerGen != l.producerGen
    }

    /** Lock-free seqlock staleness check safe without acquiring `stateLock`. */
    fun isStale(
        destroyed: () -> Boolean,
        genGuard: MusicGenerationGuard,
        currentProducerGen: () -> Long,
        transitionSeq: AtomicLong,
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
            val stale = !genGuard.isPlaybackCurrent(l.playGen) || currentProducerGen() != l.producerGen
            if (transitionSeq.get() == s1) {
                return stale
            }
            if (++spins > 64) Thread.yield()
        }
    }

    /** Lock-free state mark safe to invoke inside `withLivenessTransition`. */
    fun markRetired() {
        while (true) {
            val cur = livenessRef.get()
            if (cur.retired) break
            if (livenessRef.compareAndSet(cur, cur.copy(retired = true))) break
        }
    }

    /** Lock-free state mark safe to invoke inside `withLivenessTransition`. */
    fun markCancelled() {
        while (true) {
            val cur = livenessRef.get()
            if (cur.cancelled) break
            if (livenessRef.compareAndSet(cur, cur.copy(cancelled = true))) break
        }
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

/** Lock-free monotonic playback generation guard backed by an [AtomicLong]. */
internal class MusicGenerationGuard {
    private val playback = AtomicLong(0L)

    fun nextPlayback(): Long = playback.incrementAndGet()

    fun invalidateAll(): Long = playback.incrementAndGet()

    fun currentPlayback(): Long = playback.get()

    fun isPlaybackCurrent(gen: Long): Boolean = playback.get() == gen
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

/** Returns `true` when pausing while idle should enter `bufferingPaused` for background disk production, commit, or staged replay. */
internal fun shouldEnterBufferingPaused(
    state: String,
    hasStagedNext: Boolean = false,
    backgroundJobActive: Boolean = false,
    stagedReplayLoading: Boolean = false,
): Boolean = state == "idle" && (hasStagedNext || backgroundJobActive || stagedReplayLoading)

/** Returns `true` while snapshots must consistently report `state="paused"` with `bufferingPaused=true`. */
internal fun resolveEffectiveBufferingPaused(
    state: String,
    bufferingPaused: Boolean,
    hasStagedNext: Boolean = false,
    backgroundJobActive: Boolean = false,
    stagedReplayLoading: Boolean = false,
): Boolean = bufferingPaused && state == "idle" && (hasStagedNext || backgroundJobActive || stagedReplayLoading)

internal enum class MusicResumeAction {
    NONE,
    LAUNCH_STAGED,
    WAIT_FOR_BACKGROUND,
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

/** Atomically handles track-reuse handoff (`startTrackInitially == false`). */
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

/** Resolves unified resume action under `stateLock`. */
internal fun resolveMusicResumeAction(
    bufferingPaused: Boolean,
    hasStagedNext: Boolean = false,
    state: String,
    launchingNext: Boolean = false,
    pauseSignalPaused: Boolean,
    backgroundJobActive: Boolean = false,
    stagedReplayLoading: Boolean = false,
): MusicResumeAction = when {
    bufferingPaused && hasStagedNext -> MusicResumeAction.LAUNCH_STAGED
    bufferingPaused && (backgroundJobActive || stagedReplayLoading) -> MusicResumeAction.WAIT_FOR_BACKGROUND
    bufferingPaused -> MusicResumeAction.NONE
    state == "paused" -> MusicResumeAction.RESUME_TRACK
    launchingNext && state == "idle" && pauseSignalPaused -> MusicResumeAction.CLEAR_LAUNCHING_PAUSE
    state == "generating" && pauseSignalPaused -> MusicResumeAction.CLEAR_LAUNCHING_PAUSE
    state == "idle" && (backgroundJobActive || stagedReplayLoading) && !hasStagedNext && !launchingNext ->
        MusicResumeAction.WAIT_FOR_BACKGROUND
    else -> MusicResumeAction.NONE
}

internal data class ResumeNoneOutcome(
    val shouldReturnNull: Boolean,
    val remoteHandled: Boolean,
)

/** Handles [MusicResumeAction.NONE] under `stateLock`, clearing stale pause flags while leaving `explicitlyStopped` untouched. */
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

/** Updates [pauseSignal] for a crossfade/handoff transition. */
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
 * active foreground/background native streams to finish freeing native handles without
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

/** Guard tracking active hot-reload stream-drain windows (caller holds `stateLock`). */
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

/** Named Runnable wrapping native stream tasks so `shutdownNow()` releases slots strictly once. */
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
