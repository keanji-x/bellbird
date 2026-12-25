package io.bellbird.tts.music

import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean

internal const val MAX_ZERO_WRITE_RETRIES = 20

internal fun bytesToDurationMs(bytes: Long): Long =
    bytes.coerceAtLeast(0L) * 1000L /
        (StereoCrossfadeMixer.SAMPLE_RATE.toLong() * StereoCrossfadeMixer.FRAME_BYTES)

/** R2 P1-3: Guard crossfade state transition with gen, track identity, destroy, and pause. */
internal fun canTransitionCrossfadeToPlaying(
    isPlaybackCurrent: Boolean,
    isSameTrack: Boolean,
    isDestroyed: Boolean,
    isPaused: Boolean,
    currentState: String,
): Boolean = isPlaybackCurrent && isSameTrack && !isDestroyed && !isPaused && currentState != "paused"

/** R3 P1 / R4 P1: Prebuffer admission decision separating destroyed, stopped, error, thermal-critical, and accept cases. */
internal enum class PrebufferAdmissionResult {
    ACCEPT,
    REJECT_DESTROYED,
    REJECT_STOPPED,
    REJECT_ERROR,
    REJECT_THERMAL,
}

internal fun evaluatePrebufferAdmission(
    destroyed: Boolean,
    state: String,
    thermalAllowed: Boolean,
    explicitlyStopped: Boolean = false,
): PrebufferAdmissionResult = when {
    destroyed -> PrebufferAdmissionResult.REJECT_DESTROYED
    explicitlyStopped -> PrebufferAdmissionResult.REJECT_STOPPED
    state == "error" -> PrebufferAdmissionResult.REJECT_ERROR
    !thermalAllowed -> PrebufferAdmissionResult.REJECT_THERMAL
    else -> PrebufferAdmissionResult.ACCEPT
}

internal fun evaluateStartSegmentAdmission(
    destroyed: Boolean,
    reloading: Boolean,
    isProbe: Boolean,
    thermalAllowed: Boolean,
): StartSegmentOutcome = when {
    destroyed -> StartSegmentOutcome.FAILED
    reloading -> StartSegmentOutcome.RELOADING
    !isProbe && !thermalAllowed -> StartSegmentOutcome.THERMAL_BLOCKED
    else -> StartSegmentOutcome.STARTED
}

/** Pre-open thermal check applied even when a prebuffer has been promoted to foreground. */
internal fun evaluatePreOpenThermalReject(
    isStale: Boolean,
    promotedToForeground: Boolean,
    allowPrebuffer: Boolean,
    levelName: String,
    playerState: String,
    positionMs: Long,
    durationMs: Long,
): String? = when {
    isStale -> null
    !allowPrebuffer -> if (promotedToForeground) "THERMAL_CRITICAL" else "thermal_critical"
    promotedToForeground -> null
    else -> prebufferThermalRejectionReason(allowPrebuffer, levelName, playerState, positionMs, durationMs)
}

/** R3 P2-2: Re-check generation, destroy, optional generating/prebuffer state, and state-only eventSeq on main-thread dispatch. */
internal fun shouldDispatchSnapshot(
    capturedPlaybackGen: Long,
    currentPlaybackGen: Long,
    destroyed: Boolean,
    onlyIfGenerating: Boolean,
    currentState: String,
    capturedPrebufferGen: Long? = null,
    currentPrebufferGen: Long? = null,
    eventSeq: Long? = null,
    lastDispatchedSeq: Long = 0L,
): Boolean {
    if (onlyIfGenerating && currentState != "generating") return false
    if (destroyed || capturedPlaybackGen != currentPlaybackGen) return false
    if (capturedPrebufferGen != null && capturedPrebufferGen != currentPrebufferGen) return false
    if (eventSeq != null && eventSeq <= lastDispatchedSeq) return false
    return true
}

/** R3 P2-1: Execute crossfade state update and track.play() together under the caller's lock. */
internal inline fun startCrossfadeTrackIfAllowed(
    lock: Any,
    canStart: () -> Boolean,
    onStart: () -> Unit,
): Boolean = synchronized(lock) {
    if (canStart()) {
        onStart()
        true
    } else {
        false
    }
}

internal data class ResolvedMusicRequest(
    val requestJson: String,
    val estimatedDurationMs: Long,
)

/**
 * Ensures the engine is initialized and music modality is active before resolving
 * the authoritative aligned music request payload and estimated duration.
 */
internal fun ensureInitializedAndResolveMusicRequest(
    rawRequestJson: String,
    ensureInitialized: () -> Boolean,
    isMusicActive: () -> Boolean,
    currentModelGeneration: () -> Long,
    resolveDurationMs: (String) -> Long,
): Pair<ResolvedMusicRequest, Long>? {
    if (!ensureInitialized()) return null
    val snapshotGen = currentModelGeneration()
    if (!isMusicActive() || snapshotGen <= 0L) return null
    val (alignedJson, alignedMs) = resolveAlignedRequestDuration(
        requestJson = rawRequestJson,
        resolvedDurationMs = resolveDurationMs(rawRequestJson),
    )
    return ResolvedMusicRequest(alignedJson, alignedMs) to snapshotGen
}

/**
 * Caller must hold the lock guarding [slotCoord] and generation state.
 * Refreshes [handle]'s segment duration estimate and (when [handle] is the active
 * foreground handle) [slotCoord]'s duration. Returns `null` if [handle] is stale
 * (caller must abort), `0L` if updated without needing a foreground metadata push,
 * or the active foreground playback generation if `slotCoord.durationMs` changed.
 */
internal fun refreshHandleEstimatedDurationLocked(
    handle: StreamProducerHandle,
    resolvedDurationMs: Long,
    destroyed: Boolean,
    genGuard: MusicGenerationGuard,
    currentProducerGen: Long,
    slotCoord: DualSlotPlaybackCoordinator,
): Long? {
    if (handle.isStaleLocked(destroyed, genGuard, currentProducerGen)) return null
    var pushGen = 0L
    if (resolvedDurationMs > 0L) {
        handle.segment.updateEstimatedDurationMs(resolvedDurationMs)
        if (slotCoord.activeForegroundHandle === handle &&
            slotCoord.durationMs != resolvedDurationMs
        ) {
            slotCoord.durationMs = resolvedDurationMs
            pushGen = handle.activePlayGen
        }
    }
    return pushGen
}

/**
 * P1-4 / R2 P1-2: Runs foreground streaming producer guaranteeing terminal `markError()`,
 * paused-consumer wakeup, and error-state emission on any thrown exception or error
 * (both before and after chunk #1).
 */
internal fun runForegroundProducer(
    seg: StreamingMusicSegment,
    isCurrent: () -> Boolean,
    produce: () -> String?,
    onEof: () -> Unit,
    onError: (errCode: String) -> Unit,
) {
    val errCode = try {
        produce()
    } catch (t: Throwable) {
        "MUSIC_PRODUCER_FAILED:${t::class.simpleName ?: "Throwable"}"
    }
    if (!isCurrent()) {
        seg.cancel()
        return
    }
    if (!seg.hasFirstChunk) {
        val code = errCode ?: "EMPTY_AUDIO"
        seg.markError(code)
        onError(code)
        return
    }
    if (errCode != null) {
        seg.markError(errCode)
        // R2 P1-2: Wake paused playLoop immediately and enter terminal error state.
        onError(errCode)
    } else {
        seg.markEof()
        onEof()
    }
}

/**
 * Tracks whether this player's background prebuffer currently holds the NPU
 * permit so a foreground `startSegment()` can wait for its own cancelled
 * prebuffer to finish unwinding native open/init without tripping the
 * external-caller 1,500 ms `NPU_BUSY` timeout.
 */
internal class PrebufferNpuHandoff(
    private val maxWaitMs: Long = DEFAULT_MAX_WAIT_MS,
) {
    private val lock = Object()
    @Volatile private var holdingCount = 0

    val isHolding: Boolean
        get() = holdingCount > 0

    fun markAcquired() = synchronized(lock) {
        holdingCount++
    }

    fun markReleased() = synchronized(lock) {
        if (holdingCount > 0) {
            holdingCount--
        }
        if (holdingCount == 0) {
            lock.notifyAll()
        }
    }

    fun wakeAll() = synchronized(lock) {
        lock.notifyAll()
    }

    /**
     * Waits until the cancelled background prebuffer releases the NPU permit,
     * [isStale] becomes `true`, or [maxWaitMs] elapses. Returns `true` if the
     * permit was released before timeout/stale.
     */
    fun awaitRelease(isStale: () -> Boolean): Boolean {
        if (holdingCount == 0) return true
        val deadline = System.nanoTime() + TimeUnit.MILLISECONDS.toNanos(maxWaitMs)
        synchronized(lock) {
            while (holdingCount > 0 && !isStale()) {
                val leftNs = deadline - System.nanoTime()
                if (leftNs <= 0L) return false
                val waitMs = minOf(TimeUnit.NANOSECONDS.toMillis(leftNs).coerceAtLeast(1L), 25L)
                try {
                    lock.wait(waitMs)
                } catch (_: InterruptedException) {
                    Thread.currentThread().interrupt()
                    return holdingCount == 0
                }
            }
            return holdingCount == 0
        }
    }

    companion object {
        const val DEFAULT_MAX_WAIT_MS = 20_000L
    }
}

/**
 * Evaluates whether a background prebuffer should be rejected after cooldown due to
 * thermal escalation relative to the current foreground playback state and position.
 */
internal fun prebufferThermalRejectionReason(
    allowPrebuffer: Boolean,
    levelName: String,
    playerState: String,
    positionMs: Long,
    durationMs: Long,
): String? {
    if (!allowPrebuffer) return "thermal_critical"
    if (playerState == "generating" && levelName != "normal") {
        return "thermal_$levelName"
    }
    if (playerState == "playing" && durationMs > 0L) {
        if (levelName == "moderate" && positionMs * 100L < durationMs * 50L) {
            return "thermal_moderate"
        }
        if (levelName == "severe" && positionMs * 100L < durationMs * 70L) {
            return "thermal_severe"
        }
    }
    return null
}

/**
 * Waits for this player's cancelled background prebuffer to release the NPU permit
 * before entering [PlaybackAdmission.npu]. Distinguishes internal handoff timeout
 * (`"PREBUFFER_HANDOFF_TIMEOUT"`) from external-caller `"NPU_BUSY"`.
 */
internal inline fun <T> runAfterPrebufferHandoff(
    handoff: PrebufferNpuHandoff,
    noinline isStale: () -> Boolean,
    onStale: () -> T,
    onHandoffTimeout: (errorCode: String) -> T,
    block: () -> T,
): T {
    val released = handoff.awaitRelease(isStale)
    if (isStale()) return onStale()
    if (!released) return onHandoffTimeout("PREBUFFER_HANDOFF_TIMEOUT")
    return block()
}

/**
 * One-shot detector for `BELLBIRD_MUSIC_FLAG_NPU_RELEASED` (`1L`) shared across
 * concurrent poller and read-loop observers so early NPU permit release and
 * `npuReleased` snapshot notifications fire strictly once per stream.
 */
internal class NpuReleaseSignal(
    private val flagMask: Long = 1L,
) {
    private val signaled = AtomicBoolean(false)

    val isSignaled: Boolean
        get() = signaled.get()

    fun checkFlags(flags: Long, onReleased: () -> Unit): Boolean {
        if ((flags and flagMask) == 0L) return false
        if (!signaled.compareAndSet(false, true)) return false
        onReleased()
        return true
    }

    fun checkProgress(prog: LongArray, onReleased: () -> Unit): Boolean {
        if (prog.size < 5) return false
        return checkFlags(prog[4], onReleased)
    }
}

internal data class MusicReadResult(
    val status: Int,
    val bytesRead: Int,
    val eof: Boolean,
    val readStartMs: Long,
    val readEndMs: Long,
)

internal sealed class MusicStreamLoopResult {
    object Completed : MusicStreamLoopResult()
    object Aborted : MusicStreamLoopResult()
    data class Failed(val errorCode: String) : MusicStreamLoopResult()
}

/**
 * Pure-JVM pull loop driving a native music stream.
 * Checks [npuReleaseSignal] after every successful read while not yet signaled so
 * `NPU_RELEASED` is observed immediately even if the periodic poller stopped on
 * first chunk or missed the transition on a fast / multi-window stream.
 */
internal fun runMusicStreamLoop(
    npuReleaseSignal: NpuReleaseSignal,
    readProgress: LongArray,
    statusOk: Int,
    statusCancelled: Int,
    isStale: () -> Boolean,
    readOnce: () -> MusicReadResult,
    pollProgress: (LongArray) -> Int,
    onNpuReleased: () -> Unit,
    onChunk: (bytesRead: Int, readStartMs: Long, readEndMs: Long, eof: Boolean) -> Unit,
    onEof: (readStartMs: Long, readEndMs: Long) -> Unit,
    onError: (errorCode: String) -> Unit,
    decoder256FlagMask: Long = 2L,
    onDecoderChunkMode: ((Boolean) -> Unit)? = null,
): MusicStreamLoopResult {
    var reachedEof = false
    while (!isStale()) {
        val r = readOnce()
        if (isStale()) {
            return MusicStreamLoopResult.Aborted
        }
        if (r.status != statusOk) {
            val err = if (r.status == statusCancelled) {
                "MUSIC_CANCELLED"
            } else {
                "MUSIC_READ_FAILED:${r.status}"
            }
            onError(err)
            return MusicStreamLoopResult.Failed(err)
        }
        if ((!npuReleaseSignal.isSignaled || onDecoderChunkMode != null) &&
            pollProgress(readProgress) == statusOk
        ) {
            if (readProgress.size >= 5) {
                onDecoderChunkMode?.invoke((readProgress[4] and decoder256FlagMask) != 0L)
            }
            if (!npuReleaseSignal.isSignaled) {
                npuReleaseSignal.checkProgress(readProgress, onNpuReleased)
            }
        }
        if (r.bytesRead > 0) {
            onChunk(r.bytesRead, r.readStartMs, r.readEndMs, r.eof)
        } else if (r.eof) {
            onEof(r.readStartMs, r.readEndMs)
        }
        if (isStale()) {
            return MusicStreamLoopResult.Aborted
        }
        if (r.eof) {
            reachedEof = true
            break
        }
    }
    return if (reachedEof && !isStale()) {
        MusicStreamLoopResult.Completed
    } else {
        MusicStreamLoopResult.Aborted
    }
}

/**
 * Nested RAII cleanup ensuring a throw while cancelling the poller or freeing
 * the stream handle still detaches and frees the native cancel token under [tokenLock].
 */
internal fun cleanupMusicStreamSlots(
    cancelPoller: () -> Unit,
    streamSlot: ActiveStreamSlot,
    tokenSlot: NativeCancelTokenSlot,
    tokenLock: Any,
) {
    try {
        try {
            cancelPoller()
        } finally {
            streamSlot.detachAndFree()
        }
    } finally {
        synchronized(tokenLock) {
            tokenSlot.detachAndFree()
        }
    }
}

/**
 * Tracks whether this specific background prebuffer invocation actually called
 * [PrebufferNpuHandoff.markAcquired] so a cancelled/timed-out invocation that never
 * acquired the permit never decrements a replacement prebuffer's hold count.
 */
internal class ScopedPrebufferHandoffHold(
    private val handoff: PrebufferNpuHandoff,
    private val enabled: Boolean,
) {
    private val acquired = AtomicBoolean(false)

    fun acquire() {
        if (enabled && acquired.compareAndSet(false, true)) {
            handoff.markAcquired()
        }
    }

    fun releaseIfAcquired() {
        if (acquired.compareAndSet(true, false)) {
            handoff.markReleased()
        }
    }
}

/** R2 P1-4: Wrap write invocation converting thrown exceptions into fatal error code `-1`. */
internal fun writeAudioSafely(
    writeBlock: () -> Int,
    onException: (errCode: String) -> Unit,
): Int = try {
    writeBlock()
} catch (t: Throwable) {
    onException("AUDIO_WRITE_EXCEPTION:${t::class.simpleName ?: "Throwable"}")
    -1
}
