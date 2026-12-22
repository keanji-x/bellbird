package io.bellbird.tts.music

import java.util.concurrent.ExecutorService
import java.util.concurrent.RejectedExecutionException
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicReference

internal data class BufferedMusicSegment(
    val segmentId: String,
    val presetId: String,
    val seed: Long,
    val pcm: ByteArray,
) {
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

    /** Lock-free staleness check safe to invoke from `StreamingMusicSegment.readFrame` and pollers. */
    fun isStale(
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
        val prebufValid = (prebufferTask?.notified?.get() != true) &&
            genGuard.isPrebufferCurrent(l.playGen, pbGen)
        if (prebufValid) return false
        // Re-read once in case promotion switched this handle to foreground between
        // reading livenessRef and checking genGuard (e.g. Seg 3 incremented prebufferGen).
        val after = livenessRef.get()
        if (after.retired || after.cancelled) return true
        if (after.isForeground) {
            return !genGuard.isPlaybackCurrent(after.playGen) || currentProducerGen != after.producerGen
        }
        return true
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
        if (isStale(destroyed, genGuard, currentProducerGen)) {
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
    ): Boolean {
        val cur = livenessRef.get()
        if (!thermalAllowed || promotedToForeground || !readyForStreamingHandoff || cur.retired || cur.cancelled) {
            return false
        }
        promotedToForeground = true
        readyForStreamingHandoff = false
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

    fun retire() {
        while (true) {
            val cur = livenessRef.get()
            if (cur.retired) break
            if (livenessRef.compareAndSet(cur, cur.copy(retired = true))) break
        }
        readyForStreamingHandoff = false
        tokenSlot.cancel()
    }

    fun cancel() {
        while (true) {
            val cur = livenessRef.get()
            if (cur.cancelled) break
            if (livenessRef.compareAndSet(cur, cur.copy(cancelled = true))) break
        }
        readyForStreamingHandoff = false
        tokenSlot.cancel()
        segment.cancel()
    }
}

/** Monotonic generation guard for serialized foreground playback and background prebuffering. */
internal class MusicGenerationGuard {
    private val lock = Any()
    private var playbackGen: Long = 0L
    private var prebufferGen: Long = 0L

    fun nextPlayback(): Long = synchronized(lock) {
        prebufferGen++
        ++playbackGen
    }

    fun nextPrebuffer(): Pair<Long, Long> = synchronized(lock) {
        playbackGen to ++prebufferGen
    }

    fun invalidateAll(): Long = synchronized(lock) {
        prebufferGen++
        ++playbackGen
    }

    fun currentPlayback(): Long = synchronized(lock) { playbackGen }

    fun currentPrebuffer(): Long = synchronized(lock) { prebufferGen }

    fun isPlaybackCurrent(gen: Long): Boolean = synchronized(lock) { gen == playbackGen }

    fun isPrebufferCurrent(playGen: Long, prebufGen: Long): Boolean = synchronized(lock) {
        playGen == playbackGen && prebufGen == prebufferGen
    }
}

/** Wait/notify coordinator allowing `crossfadeToNext()` / `resume()` / `stop()` to wake a paused loop immediately. */
internal class PauseCrossfadeSignal {
    private val monitor = Object()
    @Volatile var paused: Boolean = false
        private set
    private var crossfadeRequested: Boolean = false

    fun pause() = synchronized(monitor) {
        paused = true
    }

    fun resume() = synchronized(monitor) {
        paused = false
        monitor.notifyAll()
    }

    fun requestCrossfadeAndWake() = synchronized(monitor) {
        crossfadeRequested = true
        paused = false
        monitor.notifyAll()
    }

    fun reset() = synchronized(monitor) {
        paused = false
        crossfadeRequested = false
        monitor.notifyAll()
    }

    val isCrossfadeRequested: Boolean
        get() = synchronized(monitor) { crossfadeRequested }

    fun consumeCrossfade(): Boolean = synchronized(monitor) {
        val v = crossfadeRequested
        crossfadeRequested = false
        v
    }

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

/** Returns `true` when pausing should enter `bufferingPaused` without setting `pauseSignal.paused`. */
internal fun shouldEnterBufferingPaused(
    state: String,
    prebufferInFlight: Boolean,
    hasBufferedNext: Boolean,
): Boolean = state == "idle" && (prebufferInFlight || hasBufferedNext)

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
): MusicResumeAction = when {
    bufferingPaused && hasBufferedNext -> MusicResumeAction.LAUNCH_BUFFERED
    bufferingPaused && prebufferInFlight -> MusicResumeAction.WAIT_FOR_PREBUFFER
    bufferingPaused -> MusicResumeAction.NONE
    state == "paused" -> MusicResumeAction.RESUME_TRACK
    launchingBufferedNext && state == "idle" && pauseSignalPaused -> MusicResumeAction.CLEAR_LAUNCHING_PAUSE
    else -> MusicResumeAction.NONE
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

/**
 * Atomically verifies that a music generation request is still foreground, undestroyed,
 * generation-current, and non-stale under [lock] before updating `lastError`.
 */
internal fun commitMusicErrorIfCurrent(
    lock: Any,
    destroyed: () -> Boolean,
    genGuard: MusicGenerationGuard,
    expectedPlaybackGen: Long?,
    emitProgress: Boolean,
    isStale: () -> Boolean,
    setError: (String) -> Unit,
    error: String,
): Boolean = synchronized(lock) {
    if (!emitProgress || destroyed()) return@synchronized false
    if (expectedPlaybackGen != null && !genGuard.isPlaybackCurrent(expectedPlaybackGen)) {
        return@synchronized false
    }
    if (isStale()) return@synchronized false
    setError(error)
    true
}
