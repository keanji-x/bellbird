package io.bellbird.tts.music

import java.util.concurrent.atomic.AtomicBoolean

internal const val MAX_ZERO_WRITE_RETRIES = 20

internal fun bytesToDurationMs(bytes: Long): Long =
    bytes.coerceAtLeast(0L) * 1000L /
        (StereoCrossfadeMixer.SAMPLE_RATE.toLong() * StereoCrossfadeMixer.FRAME_BYTES)

/** Guard crossfade state transition with gen, track identity, destroy, and pause. */
internal fun canTransitionCrossfadeToPlaying(
    isPlaybackCurrent: Boolean,
    isSameTrack: Boolean,
    isDestroyed: Boolean,
    isPaused: Boolean,
    currentState: String,
): Boolean = isPlaybackCurrent && isSameTrack && !isDestroyed && !isPaused && currentState != "paused"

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

/** Re-check generation, destroy, optional generating state, and state-only eventSeq on main-thread dispatch. */
internal fun shouldDispatchSnapshot(
    capturedPlaybackGen: Long,
    currentPlaybackGen: Long,
    destroyed: Boolean,
    onlyIfGenerating: Boolean,
    currentState: String,
    eventSeq: Long? = null,
    lastDispatchedSeq: Long = 0L,
): Boolean {
    if (onlyIfGenerating && currentState != "generating") return false
    if (destroyed || capturedPlaybackGen != currentPlaybackGen) return false
    if (eventSeq != null && eventSeq <= lastDispatchedSeq) return false
    return true
}

/** Execute crossfade state update and track.play() together under the caller's lock. */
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

/** Ensures the engine is initialized and music modality is active before resolving the request. */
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
 * Refreshes [handle]'s segment duration estimate and [slotCoord]'s duration when current.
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

/** Runs foreground streaming producer guaranteeing terminal `markError()` and error-state emission. */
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
        onError(errCode)
    } else {
        seg.markEof()
        onEof()
    }
}

/**
 * One-shot detector for `BELLBIRD_MUSIC_FLAG_NPU_RELEASED` (`1L`) shared across
 * concurrent poller and read-loop observers so early NPU permit release fires once.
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

/** Pure-JVM pull loop driving a native music stream. */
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

/** Nested RAII cleanup ensuring poller -> stream -> cancel token teardown order. */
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

/** Wrap write invocation converting thrown exceptions into fatal error code `-1`. */
internal fun writeAudioSafely(
    writeBlock: () -> Int,
    onException: (errCode: String) -> Unit,
): Int = try {
    writeBlock()
} catch (t: Throwable) {
    onException("AUDIO_WRITE_EXCEPTION:${t::class.simpleName ?: "Throwable"}")
    -1
}
