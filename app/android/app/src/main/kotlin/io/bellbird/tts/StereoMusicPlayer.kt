package io.bellbird.tts

import android.content.Context
import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioTrack
import android.os.Build
import android.os.Handler
import android.os.Looper
import android.os.PowerManager
import java.io.ByteArrayOutputStream
import java.io.File
import java.nio.ByteBuffer
import java.util.ArrayDeque
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.RejectedExecutionException
import java.util.concurrent.ScheduledFuture
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.locks.ReentrantLock
import kotlin.concurrent.withLock

internal const val MAX_ZERO_WRITE_RETRIES = 20

internal fun bytesToDurationMs(bytes: Long): Long =
    bytes.coerceAtLeast(0L) * 1000L /
        (StereoCrossfadeMixer.SAMPLE_RATE.toLong() * StereoCrossfadeMixer.FRAME_BYTES)

internal fun parseEstimatedDurationMs(requestJson: String): Long {
    val obj = runCatching { VoicePreferences.parseJsonObject(requestJson) }.getOrNull() ?: return 0L
    val raw = obj["duration_secs"]
    val secs = when (raw) {
        is Number -> raw.toDouble()
        is String -> raw.toDoubleOrNull()
        else -> null
    } ?: return 0L
    if (!secs.isFinite() || secs <= 0.0) return 0L
    return (secs * 1000.0).toLong().coerceIn(1_000L, 600_000L)
}

/** R2 P1-3: Guard crossfade state transition with gen, track identity, destroy, and pause. */
internal fun canTransitionCrossfadeToPlaying(
    isPlaybackCurrent: Boolean,
    isSameTrack: Boolean,
    isDestroyed: Boolean,
    isPaused: Boolean,
    currentState: String,
): Boolean = isPlaybackCurrent && isSameTrack && !isDestroyed && !isPaused && currentState != "paused"

/** R4 P1: Reject prebuffers when destroyed, explicitly stopped, or in terminal error state;
 *  allow playing, paused, and natural-EOF/thermal-recovery idle. */
internal fun canAcceptPrebuffer(
    destroyed: Boolean,
    state: String,
    explicitlyStopped: Boolean = false,
): Boolean = !destroyed && !explicitlyStopped && state != "error"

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

/** R3 P2-2: Re-check generation, destroy, and optional generating state on main-thread dispatch. */
internal fun shouldDispatchSnapshot(
    capturedPlaybackGen: Long,
    currentPlaybackGen: Long,
    destroyed: Boolean,
    onlyIfGenerating: Boolean,
    currentState: String,
): Boolean {
    if (onlyIfGenerating && currentState != "generating") return false
    return !destroyed && capturedPlaybackGen == currentPlaybackGen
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

/** P1-5: Preserve paused state if pause was requested before or during crossfade handoff. */
internal fun shouldResumeOnCrossfade(pauseSignal: PauseCrossfadeSignal, currentState: String): Boolean =
    !pauseSignal.paused && currentState != "paused"

/**
 * Thread-safe streaming PCM16 stereo queue enabling immediate playback on chunk #1.
 * P1-3: [pollOrStatus] checks available bytes and EOF/error/cancelled atomically under
 * the same lock so a final tail chunk appended before `markEof()` can never be skipped.
 */
internal class StreamingMusicSegment(
    val segmentId: String,
    val presetId: String,
    val seed: Long,
    val estimatedDurationMs: Long = 0L,
) {
    sealed class PollResult {
        data class Data(val bytes: Int) : PollResult()
        object EmptyActive : PollResult()
        object Eof : PollResult()
        data class Error(val code: String?) : PollResult()
        object Cancelled : PollResult()
    }

    companion object {
        const val READ_EOF = 0
        const val READ_ERROR = -1
        const val READ_ABORTED = -2
    }

    private val lock = ReentrantLock()
    private val notEmpty = lock.newCondition()
    private val chunks = ArrayDeque<ByteArray>()
    private var headOffset = 0
    private var available = 0
    private var totalAppended = 0L
    private var eof = false
    private var error = false
    private var errorCode: String? = null
    private var cancelled = false

    val hasFirstChunk: Boolean
        get() = lock.withLock { totalAppended >= StereoCrossfadeMixer.FRAME_BYTES }

    val exactDurationMs: Long
        get() = lock.withLock {
            val appendedMs = bytesToDurationMs(totalAppended)
            if (eof) appendedMs else maxOf(estimatedDurationMs, appendedMs)
        }

    /** Append frame-aligned PCM bytes. Returns `true` if this was the very first non-empty chunk. */
    fun append(data: ByteArray, offset: Int = 0, length: Int = data.size - offset): Boolean {
        val safeOff = offset.coerceIn(0, data.size)
        val avail = (data.size - safeOff).coerceAtMost(length.coerceAtLeast(0))
        val aligned = (avail / StereoCrossfadeMixer.FRAME_BYTES) * StereoCrossfadeMixer.FRAME_BYTES
        if (aligned <= 0) return false
        val copy = data.copyOfRange(safeOff, safeOff + aligned)
        return lock.withLock {
            if (cancelled || eof || error) return@withLock false
            val wasEmpty = totalAppended == 0L
            chunks.addLast(copy)
            available += aligned
            totalAppended += aligned.toLong()
            notEmpty.signalAll()
            wasEmpty
        }
    }

    fun markEof() = lock.withLock {
        if (!eof && !cancelled && !error) {
            eof = true
            notEmpty.signalAll()
        }
    }

    fun markError(code: String? = null) = lock.withLock {
        if (!error && !cancelled) {
            error = true
            errorCode = code
            notEmpty.signalAll()
        }
    }

    fun cancel() = lock.withLock {
        cancelled = true
        chunks.clear()
        headOffset = 0
        available = 0
        notEmpty.signalAll()
    }

    fun isEof(): Boolean = lock.withLock { eof }
    fun isError(): Boolean = lock.withLock { error }
    fun errorCode(): String? = lock.withLock { errorCode }
    fun isCancelled(): Boolean = lock.withLock { cancelled }
    fun availableBytes(): Int = lock.withLock { available }
    fun totalAppendedBytes(): Long = lock.withLock { totalAppended }

    private fun drainLocked(dst: ByteArray, safeOff: Int, maxLen: Int): Int {
        val toRead = (minOf(maxLen, available) / StereoCrossfadeMixer.FRAME_BYTES) *
            StereoCrossfadeMixer.FRAME_BYTES
        var copied = 0
        while (copied < toRead) {
            val head = chunks.first()
            val headAvail = head.size - headOffset
            val take = minOf(headAvail, toRead - copied)
            head.copyInto(dst, destinationOffset = safeOff + copied, startIndex = headOffset, endIndex = headOffset + take)
            headOffset += take
            available -= take
            copied += take
            if (headOffset >= head.size) {
                chunks.removeFirst()
                headOffset = 0
            }
        }
        return copied
    }

    /** Atomically drain ready bytes or return EOF/error/cancelled under one lock acquisition. */
    fun pollOrStatus(dst: ByteArray, offset: Int = 0, len: Int = dst.size - offset): PollResult {
        val safeOff = offset.coerceIn(0, dst.size)
        val maxLen = ((dst.size - safeOff).coerceAtMost(len.coerceAtLeast(0)) / StereoCrossfadeMixer.FRAME_BYTES) *
            StereoCrossfadeMixer.FRAME_BYTES
        lock.withLock {
            if (cancelled) return PollResult.Cancelled
            if (maxLen > 0 && available >= StereoCrossfadeMixer.FRAME_BYTES) {
                return PollResult.Data(drainLocked(dst, safeOff, maxLen))
            }
            if (error) return PollResult.Error(errorCode)
            if (eof) return PollResult.Eof
            return PollResult.EmptyActive
        }
    }

    /** Blocking frame-aligned read. Returns `> 0` bytes read, [READ_EOF], [READ_ERROR], or [READ_ABORTED]. */
    fun readFrame(
        dst: ByteArray,
        offset: Int = 0,
        len: Int = dst.size - offset,
        shouldAbort: () -> Boolean = { false },
    ): Int {
        val safeOff = offset.coerceIn(0, dst.size)
        val maxLen = ((dst.size - safeOff).coerceAtMost(len.coerceAtLeast(0)) / StereoCrossfadeMixer.FRAME_BYTES) *
            StereoCrossfadeMixer.FRAME_BYTES
        if (maxLen <= 0) return 0
        lock.withLock {
            while (true) {
                if (cancelled || shouldAbort()) return READ_ABORTED
                if (available >= StereoCrossfadeMixer.FRAME_BYTES) {
                    return drainLocked(dst, safeOff, maxLen)
                }
                if (error) return READ_ERROR
                if (eof) return READ_EOF
                try {
                    notEmpty.await(50L, TimeUnit.MILLISECONDS)
                } catch (_: InterruptedException) {
                    return READ_ABORTED
                }
            }
        }
    }

    /** Non-blocking read of any immediately ready frame-aligned bytes. */
    fun pollAvailable(dst: ByteArray, offset: Int = 0, len: Int = dst.size - offset): Int {
        val safeOff = offset.coerceIn(0, dst.size)
        val maxLen = ((dst.size - safeOff).coerceAtMost(len.coerceAtLeast(0)) / StereoCrossfadeMixer.FRAME_BYTES) *
            StereoCrossfadeMixer.FRAME_BYTES
        if (maxLen <= 0) return 0
        lock.withLock {
            if (cancelled || available < StereoCrossfadeMixer.FRAME_BYTES) return 0
            return drainLocked(dst, safeOff, maxLen)
        }
    }
}

internal data class StreamingLoopOutcome(
    val nextSegment: BufferedMusicSegment?,
    val nextOffset: Int,
    val writeFailed: Boolean,
    val streamErrorCode: String?,
)

private fun writeAllStreaming(
    data: ByteArray,
    start: Int,
    length: Int,
    stepBytes: Int,
    isCurrent: () -> Boolean,
    writeChunk: (data: ByteArray, offset: Int, len: Int) -> Int,
): Boolean {
    var off = start
    val end = (start + length).coerceAtMost(data.size)
    while (off < end && isCurrent()) {
        val n = minOf(stepBytes, end - off)
        val written = writeChunk(data, off, n)
        if (written < 0) return false
        if (written == 0) break
        off += written
    }
    return true
}

/**
 * Pure JVM driver for streaming playback with a sliding crossfade lookahead tail.
 * P1-3: Uses atomic [StreamingMusicSegment.pollOrStatus] so tail chunks appended immediately
 * before `markEof()` are never lost.
 */
internal fun runStreamingSegmentLoop(
    seg: StreamingMusicSegment,
    stepBytes: Int,
    crossfadeBytes: Int = StereoCrossfadeMixer.DEFAULT_CROSSFADE_BYTES,
    isCurrent: () -> Boolean,
    awaitIfPaused: () -> Unit,
    consumeCrossfade: () -> Boolean,
    takeBufferedNext: () -> BufferedMusicSegment?,
    writeChunk: (data: ByteArray, offset: Int, len: Int) -> Int,
    onProgress: (positionMs: Long, durationMs: Long) -> Unit,
    onStartCrossfade: () -> Unit = {},
): StreamingLoopOutcome {
    val alignedStep = (stepBytes / StereoCrossfadeMixer.FRAME_BYTES).coerceAtLeast(1) *
        StereoCrossfadeMixer.FRAME_BYTES
    val alignedFade = (crossfadeBytes.coerceAtLeast(0) / StereoCrossfadeMixer.FRAME_BYTES) *
        StereoCrossfadeMixer.FRAME_BYTES
    val tail = ByteArray(alignedFade)
    var tailLen = 0
    val readBuf = ByteArray(alignedStep)
    var playedBytes = 0L
    var eofReached = false
    var streamErr: String? = null

    fun flushTailFront(maxBytes: Int): Boolean {
        val take = minOf(maxBytes, tailLen)
        if (take <= 0) return true
        val written = writeChunk(tail, 0, take)
        if (written < 0) return false
        if (written == 0) return true
        playedBytes += written.toLong()
        val remain = tailLen - written
        if (remain > 0) {
            tail.copyInto(tail, destinationOffset = 0, startIndex = written, endIndex = tailLen)
        }
        tailLen = remain
        onProgress(bytesToDurationMs(playedBytes), seg.exactDurationMs)
        return true
    }

    fun appendToTail(src: ByteArray, len: Int): Boolean {
        if (alignedFade == 0) {
            if (!writeAllStreaming(src, 0, len, alignedStep, isCurrent, writeChunk)) return false
            playedBytes += len.toLong()
            onProgress(bytesToDurationMs(playedBytes), seg.exactDurationMs)
            return true
        }
        val overflow = (tailLen + len) - alignedFade
        if (overflow > 0) {
            val fromTail = minOf(overflow, tailLen)
            if (fromTail > 0 && !flushTailFront(fromTail)) return false
            val stillOverflow = (tailLen + len) - alignedFade
            if (stillOverflow > 0) {
                if (!writeAllStreaming(src, 0, stillOverflow, alignedStep, isCurrent, writeChunk)) return false
                playedBytes += stillOverflow.toLong()
                val keep = len - stillOverflow
                if (keep > 0) {
                    src.copyInto(tail, destinationOffset = tailLen, startIndex = stillOverflow, endIndex = len)
                    tailLen += keep
                }
                onProgress(bytesToDurationMs(playedBytes), seg.exactDurationMs)
                return true
            }
        }
        src.copyInto(tail, destinationOffset = tailLen, startIndex = 0, endIndex = len)
        tailLen += len
        return true
    }

    fun performCrossfade(candidate: BufferedMusicSegment): StreamingLoopOutcome {
        onStartCrossfade()
        val remain = tailLen.coerceAtMost(alignedFade)
        val blendLen = minOf(remain, candidate.pcm.size)
        val prefixLen = remain - blendLen
        if (prefixLen > 0 && !writeAllStreaming(tail, 0, prefixLen, alignedStep, isCurrent, writeChunk)) {
            return StreamingLoopOutcome(null, 0, true, null)
        }
        val tailA = if (blendLen > 0) tail.copyOfRange(prefixLen, remain) else ByteArray(0)
        val headB = if (blendLen > 0) candidate.pcm.copyOfRange(0, blendLen) else ByteArray(0)
        val blended = StereoCrossfadeMixer.crossfadeBytes(tailA, headB)
        if (blended.isNotEmpty() && !writeAllStreaming(blended, 0, blended.size, alignedStep, isCurrent, writeChunk)) {
            return StreamingLoopOutcome(null, 0, true, null)
        }
        return StreamingLoopOutcome(candidate, blended.size, false, null)
    }

    while (isCurrent()) {
        awaitIfPaused()
        if (!isCurrent()) break

        if (consumeCrossfade()) {
            val candidate = takeBufferedNext()
            if (candidate != null) return performCrossfade(candidate)
        }

        if (!eofReached && alignedFade > 0 && tailLen < alignedFade) {
            when (val r = seg.pollOrStatus(tail, tailLen, alignedFade - tailLen)) {
                is StreamingMusicSegment.PollResult.Data -> tailLen += r.bytes
                StreamingMusicSegment.PollResult.Eof -> eofReached = true
                is StreamingMusicSegment.PollResult.Error -> {
                    streamErr = r.code ?: "MUSIC_READ_FAILED"
                    break
                }
                StreamingMusicSegment.PollResult.Cancelled -> break
                StreamingMusicSegment.PollResult.EmptyActive -> {}
            }
        }

        if (!eofReached) {
            when (val r = seg.pollOrStatus(readBuf, 0, alignedStep)) {
                is StreamingMusicSegment.PollResult.Data -> {
                    if (!appendToTail(readBuf, r.bytes)) {
                        return StreamingLoopOutcome(null, 0, true, null)
                    }
                }
                StreamingMusicSegment.PollResult.Eof -> eofReached = true
                is StreamingMusicSegment.PollResult.Error -> {
                    streamErr = r.code ?: "MUSIC_READ_FAILED"
                    break
                }
                StreamingMusicSegment.PollResult.Cancelled -> break
                StreamingMusicSegment.PollResult.EmptyActive -> {
                    if (tailLen > 0) {
                        if (!flushTailFront(alignedStep)) {
                            return StreamingLoopOutcome(null, 0, true, null)
                        }
                    } else {
                        val n = seg.readFrame(readBuf, 0, alignedStep) { !isCurrent() }
                        when {
                            n > 0 -> if (!appendToTail(readBuf, n)) {
                                return StreamingLoopOutcome(null, 0, true, null)
                            }
                            n == StreamingMusicSegment.READ_EOF -> eofReached = true
                            n == StreamingMusicSegment.READ_ERROR -> {
                                streamErr = seg.errorCode() ?: "MUSIC_READ_FAILED"
                                break
                            }
                            else -> break
                        }
                    }
                }
            }
        } else {
            val candidate = takeBufferedNext()
            if (candidate != null) {
                return performCrossfade(candidate)
            }
            if (tailLen > 0) {
                if (!flushTailFront(alignedStep)) {
                    return StreamingLoopOutcome(null, 0, true, null)
                }
            } else {
                break
            }
        }
    }
    return StreamingLoopOutcome(null, 0, false, streamErr)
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
 * P1-6 / R2 P1-4: Pure helper ensuring fatal playback failure invalidates playback
 * generation (so stale workers/pollers die immediately), wakes paused playLoop,
 * cancels foreground producer, and cancels/invalidates any active or queued prebuffer.
 */
internal fun abortPlaybackFailureState(
    activeToken: NativeCancelTokenSlot,
    prebufferToken: NativeCancelTokenSlot,
    streamingSeg: StreamingMusicSegment?,
    genGuard: MusicGenerationGuard,
    pauseSignal: PauseCrossfadeSignal,
): Long {
    val errorGen = genGuard.invalidateAll()
    pauseSignal.reset()
    activeToken.cancel()
    streamingSeg?.cancel()
    prebufferToken.cancel()
    return errorGen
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

/** 48 kHz Stereo `AudioTrack` player with serialized generation, prebuffering, 2 s equal-power crossfade, and 30 s ring buffer. */
internal class StereoMusicPlayer(
    private val appContext: Context,
    private val emitEvent: (Map<String, Any?>) -> Unit,
) : MusicMediaCallback {
    private val mainHandler = Handler(Looper.getMainLooper())
    private val favorites = MusicFavoritesStore(File(appContext.filesDir, "music_favorites"))
    private val rolling = RollingStereoPcmBuffer()
    private val genExecutor = Executors.newSingleThreadExecutor { Thread(it, "BellbirdMusicGen").apply { isDaemon = true } }
    private val playExecutor = Executors.newSingleThreadExecutor { Thread(it, "BellbirdMusicPlay").apply { isDaemon = true } }
    private val pollExecutor = Executors.newSingleThreadScheduledExecutor { Thread(it, "BellbirdMusicPoll").apply { isDaemon = true } }

    private val genGuard = MusicGenerationGuard()
    private val pauseSignal = PauseCrossfadeSignal()
    private val thermalGate = MusicPrebufferThermalGate()
    private val activeToken = NativeCancelTokenSlot(EngineBridge::nativeCancel, EngineBridge::nativeCancelTokenFree)
    private val prebufferToken = NativeCancelTokenSlot(EngineBridge::nativeCancel, EngineBridge::nativeCancelTokenFree)
    private val activeStream = ActiveStreamSlot(EngineBridge::nativeMusicStreamFree)
    private val activePlayLoop = AtomicBoolean(false)
    private val destroyed = AtomicBoolean(false)
    private val remoteActionSeq = AtomicLong(0L)
    private val stateLock = Any()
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
                    EngineBridge.nativeNotifyThermalStatus(initialStatus)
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
    @Volatile private var activePrebufferTask: PrebufferTaskState? = null
    @Volatile private var bufferingPaused: Boolean = false
    @Volatile private var launchingBufferedNext: Boolean = false
    @Volatile private var lastError: String? = null
    @Volatile private var currentTrack: AudioTrack? = null
    @Volatile private var activeStreamingSeg: StreamingMusicSegment? = null
    private var explicitlyStopped: Boolean = false
    private var playLoopExiting: Boolean = false

    /** P1-6 / R2 P1-4: Abort foreground producer, invalidate genGuard, wake paused playLoop, and cancel prebuffer on fatal error. */
    private fun abortPlaybackFailure(
        myPlayGen: Long,
        errorCode: String,
        streaming: StreamingMusicSegment? = null,
    ) {
        val (errorGen, cancelledPrebuf) = synchronized(stateLock) {
            if (destroyed.get() || !genGuard.isPlaybackCurrent(myPlayGen)) {
                return@synchronized (null to null)
            }
            launchingBufferedNext = false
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
            if (streaming != null && activeStreamingSeg === streaming) {
                activeStreamingSeg = null
            }
            activePrebufferTask = null
            prebufferInFlight = false
            activePrebufferSegmentId = ""
            bufferedNext = null
            bufferingPaused = false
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
            if (!advice.allowPrebuffer) {
                val task = activePrebufferTask
                if (task != null) {
                    genGuard.nextPrebuffer()
                    prebufferToken.cancel()
                    activePrebufferTask = null
                    prebufferInFlight = false
                    activePrebufferSegmentId = ""
                    bufferedNext = null
                    bufferingPaused = false
                }
                Triple(task, true, state == "idle")
            } else {
                Triple(null, false, false)
            }
        }
        runCatching { EngineBridge.nativeNotifyThermalStatus(status) }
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
                activePrebufferTask = null
                prebufferInFlight = false
                activePrebufferSegmentId = ""
                bufferedNext = null
                bufferingPaused = false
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
        forceServiceSync: Boolean = false,
        onlyIfGenerating: Boolean = false,
    ) {
        // R2 P1-1 / R3 P2-2: Atomically verify expected playback generation (and optional generating state)
        // and build EventChannel + FGS snapshots under stateLock.
        val payload = synchronized(stateLock) {
            if (destroyed.get()) return@synchronized null
            if (expectedPlaybackGen != null && !genGuard.isPlaybackCurrent(expectedPlaybackGen)) {
                return@synchronized null
            }
            if (onlyIfGenerating && state != "generating") {
                return@synchronized null
            }
            val currentGen = genGuard.currentPlayback()
            val snapshot = getState().toMutableMap()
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
            ServiceSyncPayload(currentGen, shouldSyncService, mediaSnap, snapshot)
        } ?: return

        if (payload.shouldSyncService) {
            mainHandler.post {
                val allowed = synchronized(stateLock) {
                    shouldDispatchSnapshot(
                        capturedPlaybackGen = payload.capturedGen,
                        currentPlaybackGen = genGuard.currentPlayback(),
                        destroyed = destroyed.get(),
                        onlyIfGenerating = onlyIfGenerating,
                        currentState = state,
                    )
                }
                if (allowed) {
                    MusicPlaybackService.syncState(appContext, payload.snapshot)
                }
            }
        }
        mainHandler.post {
            val allowed = synchronized(stateLock) {
                shouldDispatchSnapshot(
                    capturedPlaybackGen = payload.capturedGen,
                    currentPlaybackGen = genGuard.currentPlayback(),
                    destroyed = destroyed.get(),
                    onlyIfGenerating = onlyIfGenerating,
                    currentState = state,
                )
            }
            if (allowed) {
                emitEvent(payload.eventSnapshot)
            }
        }
    }

    private data class ServiceSyncPayload(
        val capturedGen: Long,
        val shouldSyncService: Boolean,
        val snapshot: MusicNowPlayingSnapshot,
        val eventSnapshot: Map<String, Any?>,
    )

    override fun onRemotePlay() {
        resumeUnified(remoteAction = "play", emitEvent = true)
    }

    // R4 P1-1: Single unified resume path shared by Android remote MediaSession and Flutter UI.
    private fun resumeUnified(remoteAction: String?, emitEvent: Boolean) {
        if (destroyed.get()) return
        var launchBuffered = false
        var remoteHandled = false
        var changedToWait = false
        synchronized(stateLock) {
            when {
                bufferingPaused -> {
                    bufferingPaused = false
                    if (bufferedNext != null) {
                        launchBuffered = true
                        remoteHandled = true
                    } else if (prebufferInFlight) {
                        remoteHandled = true
                        changedToWait = true
                    }
                }
                state == "paused" -> {
                    pauseSignal.resume()
                    runCatching { currentTrack?.play() }
                    state = "playing"
                    remoteHandled = true
                }
                state == "idle" || state == "error" -> {
                    remoteHandled = false
                }
                else -> if (remoteAction != null) return
            }
        }
        if (launchBuffered) {
            crossfadeToNext()
        }
        if (emitEvent) {
            pushState(
                remoteAction = remoteAction,
                remoteHandled = remoteHandled,
                forceServiceSync = (remoteAction != null || launchBuffered || changedToWait),
            )
        }
    }

    override fun onRemotePause() {
        if (destroyed.get()) return
        synchronized(stateLock) {
            if (state == "idle" && (prebufferInFlight || bufferedNext != null)) {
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
        pushState(remoteAction = "pause", remoteHandled = true, forceServiceSync = true)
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

    fun getState(): Map<String, Any?> {
        val next = bufferedNext
        val isBufferingPaused = state == "idle" && bufferingPaused && (prebufferInFlight || next != null)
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
            "bufferedNext" to (next != null),
            "bufferedMs" to (next?.durationMs ?: 0L),
            "amplitude" to amplitude,
            "segmentId" to activeSegmentId,
            "presetId" to activePresetId,
            "seed" to activeSeed,
            "thermalLevel" to thermalGate.currentAdvice().levelName,
            "error" to lastError,
        )
    }

    fun startSegment(requestJson: String, segmentId: String, presetId: String, seed: Long) {
        val myPlayGen: Long
        synchronized(stateLock) {
            if (destroyed.get()) return
            explicitlyStopped = false
            myPlayGen = genGuard.nextPlayback()
            pauseSignal.reset()
            thermalGate.wakeAll()
            activeToken.cancel()
            prebufferToken.cancel()
            activeStreamingSeg?.cancel()
            activeStreamingSeg = null
            bufferedNext = null
            activePrebufferTask = null
            prebufferInFlight = false
            activePrebufferSegmentId = ""
            bufferingPaused = false
            launchingBufferedNext = false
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
        val streamingSeg = StreamingMusicSegment(
            segmentId = segmentId,
            presetId = presetId,
            seed = seed,
            estimatedDurationMs = estimatedMs,
        )
        synchronized(stateLock) {
            if (!destroyed.get() && genGuard.isPlaybackCurrent(myPlayGen)) {
                activeStreamingSeg = streamingSeg
            }
        }
        pushState(expectedPlaybackGen = myPlayGen)

        // All native generation calls are serialized on genExecutor to avoid single-entry pipeline races.
        submitSafe(genExecutor) {
            val proceed = synchronized(stateLock) {
                if (destroyed.get() || !genGuard.isPlaybackCurrent(myPlayGen)) return@synchronized false
                activeToken.reset()
                true
            }
            if (!proceed) {
                streamingSeg.cancel()
                return@submitSafe
            }
            runForegroundProducer(
                seg = streamingSeg,
                isCurrent = { !destroyed.get() && genGuard.isPlaybackCurrent(myPlayGen) },
                produce = {
                    streamIntoSegment(
                        requestJson = requestJson,
                        seg = streamingSeg,
                        tokenSlot = activeToken,
                        streamSlot = activeStream,
                        expectedPlaybackGen = myPlayGen,
                        onFirstChunk = {
                            val shouldLaunch = synchronized(stateLock) {
                                if (destroyed.get() || !genGuard.isPlaybackCurrent(myPlayGen)) {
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
                    ) { destroyed.get() || !genGuard.isPlaybackCurrent(myPlayGen) }
                },
                onEof = {
                    val updateDur = synchronized(stateLock) {
                        if (!destroyed.get() && genGuard.isPlaybackCurrent(myPlayGen)) {
                            durationMs = streamingSeg.exactDurationMs
                            true
                        } else {
                            false
                        }
                    }
                    if (updateDur) pushState(expectedPlaybackGen = myPlayGen)
                },
                onError = { code ->
                    abortPlaybackFailure(myPlayGen, code, streamingSeg)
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
                    activePrebufferTask = null
                    bufferedNext = null
                    prebufferInFlight = false
                    activePrebufferSegmentId = ""
                    bufferingPaused = false
                    rejectedImmediately = t
                    rejectedReason = "stopped"
                    return@synchronized null
                }
                PrebufferAdmissionResult.REJECT_ERROR -> {
                    val t = PrebufferTaskState(genGuard.currentPlayback(), genGuard.nextPrebuffer().second, segmentId)
                    activePrebufferTask = null
                    bufferedNext = null
                    prebufferInFlight = false
                    activePrebufferSegmentId = ""
                    bufferingPaused = false
                    rejectedImmediately = t
                    rejectedReason = "error"
                    return@synchronized null
                }
                PrebufferAdmissionResult.REJECT_THERMAL -> {
                    val t = PrebufferTaskState(genGuard.currentPlayback(), genGuard.nextPrebuffer().second, segmentId)
                    activePrebufferTask = null
                    bufferedNext = null
                    prebufferInFlight = false
                    activePrebufferSegmentId = ""
                    bufferingPaused = false
                    rejectedImmediately = t
                    rejectedReason = "thermal_critical"
                    return@synchronized null
                }
                PrebufferAdmissionResult.ACCEPT -> {
                    thermalGate.wakeAll()
                    prebufferToken.cancel()
                    bufferedNext = null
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
        val submitted = submitSafe(genExecutor) {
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
                            activePrebufferTask = null
                            prebufferInFlight = false
                            activePrebufferSegmentId = ""
                        }
                        !destroyed.get() && state == "idle" && genGuard.isPlaybackCurrent(myPlayGen)
                    }
                    if (syncIdle) pushState(expectedPlaybackGen = myPlayGen, forceServiceSync = true)
                }
                return@submitSafe
            }
            var rejectedByThermal = false
            val proceed = synchronized(stateLock) {
                if (destroyed.get() || task.notified.get() || !genGuard.isPrebufferCurrent(myPlayGen, myPrebufGen)) {
                    return@synchronized false
                }
                if (!thermalGate.canStartPrebuffer()) {
                    rejectedByThermal = true
                    return@synchronized false
                }
                prebufferToken.reset()
                true
            }
            if (!proceed) {
                if (rejectedByThermal && !destroyed.get()) {
                    emitPrebufferCancelledOnce(task, "thermal_critical")
                }
                return@submitSafe
            }
            val seg = try {
                generateIntoMemory(
                    requestJson = requestJson,
                    segmentId = segmentId,
                    presetId = presetId,
                    seed = seed,
                    tokenSlot = prebufferToken,
                    streamSlot = ActiveStreamSlot(EngineBridge::nativeMusicStreamFree),
                    emitProgress = false,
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
                    val reason = if (!thermalGate.currentAdvice().allowPrebuffer) "thermal_critical" else "error"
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
                        activePrebufferTask = null
                        prebufferInFlight = false
                        activePrebufferSegmentId = ""
                        bufferedNext = null
                        bufferingPaused = false
                        blockedByCritical = true
                    } else {
                        activePrebufferTask = null
                        prebufferInFlight = false
                        activePrebufferSegmentId = ""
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
                    activePrebufferTask = null
                    prebufferInFlight = false
                    activePrebufferSegmentId = ""
                    bufferedNext = null
                    bufferingPaused = false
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
            if (!submitSafe(playExecutor) { playLoop(seg, launchGen) }) {
                synchronized(stateLock) { launchingBufferedNext = false }
                return false to "DESTROYED"
            }
        }
        return true to "OK"
    }

    fun pause(emitEvent: Boolean = true) {
        synchronized(stateLock) {
            pauseSignal.pause()
            runCatching { currentTrack?.pause() }
            if (state == "playing") {
                state = "paused"
                amplitude = 0.0
            }
        }
        if (emitEvent) pushState()
    }

    fun resume(emitEvent: Boolean = true) {
        resumeUnified(remoteAction = null, emitEvent = emitEvent)
    }

    fun stop(emitIdle: Boolean = true) {
        synchronized(stateLock) {
            explicitlyStopped = true
            genGuard.invalidateAll()
            pauseSignal.reset()
            thermalGate.wakeAll()
            activeToken.cancel()
            prebufferToken.cancel()
            activeStreamingSeg?.cancel()
            activeStreamingSeg = null
            bufferedNext = null
            activePrebufferTask = null
            prebufferInFlight = false
            activePrebufferSegmentId = ""
            bufferingPaused = false
            launchingBufferedNext = false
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
        pauseSignal.reset()
        activeToken.cancel()
        prebufferToken.cancel()
        activeStreamingSeg?.cancel()
        activeStreamingSeg = null
        bufferedNext = null
        activePrebufferTask = null
        prebufferInFlight = false
        activePrebufferSegmentId = ""
        bufferingPaused = false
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
                submitIfNotDestroyed(destroyed, playExecutor) { playLoop(seg, reservedGen) }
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
            pauseSignal.reset()
            thermalGate.wakeAll()
            activeToken.cancel()
            prebufferToken.cancel()
            activeStreamingSeg?.cancel()
            activeStreamingSeg = null
            bufferedNext = null
            activePrebufferTask = null
            prebufferInFlight = false
            activePrebufferSegmentId = ""
            bufferingPaused = false
            rolling.clear()
            // Never call track.release() concurrently; owning playLoop releases it in finally.
            runCatching { currentTrack?.pause() }
            state = "idle"
            amplitude = 0.0
            positionMs = 0L
            durationMs = 0L
            pollExecutor.shutdownNow()
            genExecutor.shutdownNow()
            playExecutor.shutdownNow()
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

    private fun streamIntoSegment(
        requestJson: String,
        seg: StreamingMusicSegment,
        tokenSlot: NativeCancelTokenSlot,
        streamSlot: ActiveStreamSlot,
        expectedPlaybackGen: Long,
        onFirstChunk: () -> Unit,
        isStale: () -> Boolean,
    ): String? {
        if (!EngineBridge.ensureInitialized(appContext)) {
            return "MUSIC_ENGINE_NOT_READY"
        }
        val snapshotGen = EngineBridge.currentSnapshot()?.generation ?: 0L
        if (!EngineBridge.isMusicModalityActive() || snapshotGen <= 0L) {
            return "MUSIC_ENGINE_NOT_READY"
        }
        var permitError: String? = null
        val result = PlaybackAdmission.npu.withPermit(
            enabled = EngineBridge.isHtpActiveIfInitialized(),
            cancelled = isStale,
            onTimeout = { permitError = "NPU_BUSY" },
        ) {
            val cancelPtr = EngineBridge.nativeCancelTokenNew()
            if (cancelPtr == 0L) return@withPermit "CANCEL_TOKEN_FAILED"
            var poller: ScheduledFuture<*>? = null
            try {
                tokenSlot.publish(cancelPtr)
                if (isStale()) return@withPermit null
                val statusOut = IntArray(1)
                val streamPtr = EngineBridge.openMusicStream(
                    requestJson = requestJson,
                    cancelTokenPtr = cancelPtr,
                    outStatus = statusOut,
                    expectedGeneration = snapshotGen,
                )
                if (streamPtr == 0L || statusOut[0] != EngineBridge.STATUS_OK) {
                    return@withPermit "MUSIC_OPEN_FAILED:${statusOut[0]}"
                }
                streamSlot.publish(streamPtr)
                val prog = LongArray(4)
                val firstChunkStarted = AtomicBoolean(false)
                poller = synchronized(stateLock) {
                    if (destroyed.get() || pollExecutor.isShutdown) {
                        null
                    } else {
                        try {
                            pollExecutor.scheduleAtFixedRate({
                                if (!destroyed.get() && !firstChunkStarted.get() && !isStale()) {
                                    streamSlot.poll { ptr ->
                                        if (EngineBridge.nativeMusicGetProgress(ptr, prog) == EngineBridge.STATUS_OK) {
                                            val stillCurrent = synchronized(stateLock) {
                                                // R2 P2-2: Never overwrite stage/state once chunk #1 has started playing.
                                                if (destroyed.get() ||
                                                    firstChunkStarted.get() ||
                                                    state != "generating" ||
                                                    !genGuard.isPlaybackCurrent(expectedPlaybackGen)
                                                ) {
                                                    false
                                                } else {
                                                    stage = stageName(prog[0])
                                                    stageCurrent = prog[1]
                                                    stageTotal = prog[2]
                                                    true
                                                }
                                            }
                                            if (stillCurrent) {
                                                pushState(expectedPlaybackGen = expectedPlaybackGen, onlyIfGenerating = true)
                                            }
                                        }
                                    }
                                }
                            }, 0L, 200L, TimeUnit.MILLISECONDS)
                        } catch (_: RejectedExecutionException) {
                            null
                        }
                    }
                }
                val chunkBytes = StereoCrossfadeMixer.SAMPLE_RATE / 5 * StereoCrossfadeMixer.FRAME_BYTES
                val directBuf = ByteBuffer.allocateDirect(chunkBytes)
                val tmp = ByteArray(chunkBytes)
                val meta = IntArray(2)
                while (!isStale()) {
                    val st = EngineBridge.nativeMusicReadPcmInto(streamPtr, directBuf, meta)
                    if (st != EngineBridge.STATUS_OK) {
                        return@withPermit if (st == EngineBridge.STATUS_ERR_CANCELLED) null else "MUSIC_READ_FAILED:$st"
                    }
                    val n = meta[0]
                    if (n > 0) {
                        directBuf.position(0)
                        directBuf.get(tmp, 0, n)
                        val isFirst = seg.append(tmp, 0, n)
                        if (isFirst) {
                            synchronized(stateLock) {
                                firstChunkStarted.set(true)
                            }
                            poller?.cancel(false)
                            poller = null
                            onFirstChunk()
                        }
                    }
                    if (meta[1] != 0) break
                }
                null
            } finally {
                poller?.cancel(false)
                streamSlot.detachAndFree()
                synchronized(stateLock) {
                    tokenSlot.detachAndFree()
                }
            }
        }
        return permitError ?: result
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
        if (!EngineBridge.ensureInitialized(appContext)) {
            recordError("MUSIC_ENGINE_NOT_READY")
            return null
        }
        val snapshotGen = EngineBridge.currentSnapshot()?.generation ?: 0L
        if (!EngineBridge.isMusicModalityActive() || snapshotGen <= 0L) {
            recordError("MUSIC_ENGINE_NOT_READY")
            return null
        }
        return PlaybackAdmission.npu.withPermit(
            enabled = EngineBridge.isHtpActiveIfInitialized(),
            cancelled = isStale,
            onTimeout = { recordError("NPU_BUSY") },
        ) {
            val chunkBytes = StereoCrossfadeMixer.SAMPLE_RATE / 5 * StereoCrossfadeMixer.FRAME_BYTES
            val directBuf = ByteBuffer.allocateDirect(chunkBytes)
            val tmp = ByteArray(chunkBytes)
            val meta = IntArray(2)
            val pcmOut = ByteArrayOutputStream(StereoCrossfadeMixer.SAMPLE_RATE * StereoCrossfadeMixer.FRAME_BYTES * 8)
            val cancelPtr = EngineBridge.nativeCancelTokenNew()
            if (cancelPtr == 0L) {
                recordError("CANCEL_TOKEN_FAILED")
                return@withPermit null
            }
            var poller: ScheduledFuture<*>? = null
            try {
                tokenSlot.publish(cancelPtr)
                if (isStale()) return@withPermit null
                val statusOut = IntArray(1)
                val streamPtr = EngineBridge.openMusicStream(
                    requestJson = requestJson,
                    cancelTokenPtr = cancelPtr,
                    outStatus = statusOut,
                    expectedGeneration = snapshotGen,
                )
                if (streamPtr == 0L || statusOut[0] != EngineBridge.STATUS_OK) {
                    recordError("MUSIC_OPEN_FAILED:${statusOut[0]}")
                    return@withPermit null
                }
                streamSlot.publish(streamPtr)
                if (emitProgress) {
                    val prog = LongArray(4)
                    poller = synchronized(stateLock) {
                        if (destroyed.get() || pollExecutor.isShutdown) {
                            null
                        } else {
                            try {
                                pollExecutor.scheduleAtFixedRate({
                                    if (!destroyed.get() && !isStale()) {
                                        streamSlot.poll { ptr ->
                                            if (EngineBridge.nativeMusicGetProgress(ptr, prog) == EngineBridge.STATUS_OK) {
                                                // R3 P1-1: Re-verify playbackGen under stateLock before mutating progress or pushing.
                                                val stillCurrent = synchronized(stateLock) {
                                                    if (destroyed.get() ||
                                                        (expectedPlaybackGen != null && !genGuard.isPlaybackCurrent(expectedPlaybackGen))
                                                    ) {
                                                        false
                                                    } else {
                                                        stage = stageName(prog[0])
                                                        stageCurrent = prog[1]
                                                        stageTotal = prog[2]
                                                        true
                                                    }
                                                }
                                                if (stillCurrent) {
                                                    pushState(expectedPlaybackGen = expectedPlaybackGen, onlyIfGenerating = true)
                                                }
                                            }
                                        }
                                    }
                                }, 0L, 200L, TimeUnit.MILLISECONDS)
                            } catch (_: RejectedExecutionException) {
                                null
                            }
                        }
                    }
                }
                while (!isStale()) {
                    val st = EngineBridge.nativeMusicReadPcmInto(streamPtr, directBuf, meta)
                    if (st != EngineBridge.STATUS_OK) {
                        if (st != EngineBridge.STATUS_ERR_CANCELLED) {
                            recordError("MUSIC_READ_FAILED:$st")
                        }
                        return@withPermit null
                    }
                    val n = meta[0]
                    if (n > 0) {
                        directBuf.position(0)
                        directBuf.get(tmp, 0, n)
                        pcmOut.write(tmp, 0, n)
                    }
                    if (meta[1] != 0) break
                }
                if (isStale()) return@withPermit null
                if (emitProgress) {
                    stage = "done"
                    stageCurrent = stageTotal
                }
                val pcm = pcmOut.toByteArray()
                if (pcm.size >= StereoCrossfadeMixer.FRAME_BYTES) {
                    BufferedMusicSegment(segmentId, presetId, seed, pcm)
                } else {
                    recordError("EMPTY_AUDIO")
                    null
                }
            } finally {
                // Stop periodic poller and detach/free stream BEFORE freeing cancel token,
                // and complete all native cleanup BEFORE withPermit releases the NPU permit.
                poller?.cancel(false)
                streamSlot.detachAndFree()
                synchronized(stateLock) {
                    tokenSlot.detachAndFree()
                }
            }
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
            runCatching { track.play() }
            val stillCurrent = synchronized(stateLock) {
                if (!genGuard.isPlaybackCurrent(myPlayGen)) {
                    false
                } else {
                    launchingBufferedNext = false
                    activeSegmentId = streaming.segmentId
                    activePresetId = streaming.presetId
                    activeSeed = streaming.seed
                    durationMs = streaming.exactDurationMs
                    state = if (pauseSignal.paused) "paused" else "playing"
                    stage = "done"
                    true
                }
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
            if (nextSeg != null && !writeFailed && genGuard.isPlaybackCurrent(myPlayGen)) {
                playLoopBody(track, nextSeg, nextOffset, myPlayGen)
                return
            }
            if (writeFailed) {
                val err = synchronized(stateLock) { lastError ?: "AUDIO_WRITE_FAILED" }
                abortPlaybackFailure(myPlayGen, err, streaming)
                return
            }
            if (streamErrorCode != null) {
                abortPlaybackFailure(myPlayGen, streamErrorCode, streaming)
                return
            }
            var lateNext: BufferedMusicSegment? = null
            var shouldEmitIdle = false
            synchronized(stateLock) {
                if (genGuard.isPlaybackCurrent(myPlayGen)) {
                    // P2-3: Atomically inspect late bufferedNext before marking exiting.
                    if (pauseSignal.consumeCrossfade() && bufferedNext != null) {
                        lateNext = bufferedNext
                        bufferedNext = null
                    } else {
                        playLoopExiting = true
                        state = "idle"
                        amplitude = 0.0
                        shouldEmitIdle = true
                    }
                }
            }
            val late = lateNext
            if (late != null && genGuard.isPlaybackCurrent(myPlayGen)) {
                playLoopBody(track, late, 0, myPlayGen)
                return
            }
            if (shouldEmitIdle) {
                runCatching { track.stop() }
                pushState(expectedPlaybackGen = myPlayGen, forceServiceSync = true)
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

    private fun playLoop(initial: BufferedMusicSegment, myPlayGen: Long) {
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
            runCatching { track.play() }
            playLoopBody(track, initial, 0, myPlayGen)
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

    private fun playLoopBody(track: AudioTrack, initial: BufferedMusicSegment, initialOffset: Int, myPlayGen: Long) {
        val stepBytes = StereoCrossfadeMixer.SAMPLE_RATE / 50 * StereoCrossfadeMixer.FRAME_BYTES
        var writeFailed = false
        var current: BufferedMusicSegment? = initial
        var offset = initialOffset
        while (current != null && genGuard.isPlaybackCurrent(myPlayGen) && !writeFailed) {
            val stillCurrent = synchronized(stateLock) {
                if (!genGuard.isPlaybackCurrent(myPlayGen)) {
                    false
                } else {
                    launchingBufferedNext = false
                    activeSegmentId = current.segmentId
                    activePresetId = current.presetId
                    activeSeed = current.seed
                    durationMs = current.durationMs
                    state = if (pauseSignal.paused) "paused" else "playing"
                    stage = "done"
                    true
                }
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
