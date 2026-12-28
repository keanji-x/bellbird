package io.bellbird.tts.music

import android.content.Context
import android.os.Handler
import android.os.SystemClock
import io.bellbird.tts.EngineBridge
import io.bellbird.tts.engine.PlaybackAdmission
import java.io.ByteArrayOutputStream
import java.nio.ByteBuffer
import java.util.UUID
import java.util.concurrent.Executors
import java.util.concurrent.RejectedExecutionException
import java.util.concurrent.atomic.AtomicBoolean

internal data class BackgroundJobEvent(
    val jobId: String, val segmentId: String, val presetId: String, val seed: Long,
    val state: String, val sessionEpoch: Long, val cacheCommitted: Boolean = false,
    val producedMs: Long = 0L, val reason: String? = null, val error: String? = null,
    val stage: String = "done", val stageCurrent: Long = 0L, val stageTotal: Long = 0L,
) {
    fun toMap(): Map<String, Any?> = linkedMapOf(
        "productionJobEvent" to true, "productionJobId" to jobId,
        "segmentId" to segmentId, "presetId" to presetId, "seed" to seed,
        "productionJobState" to state, "productionSessionEpoch" to sessionEpoch,
        "productionCacheCommitted" to cacheCommitted, "productionProducedMs" to producedMs,
        "reason" to reason, "error" to error,
        "stage" to stage, "stageCurrent" to stageCurrent, "stageTotal" to stageTotal,
    )
}

internal class BackgroundJobSlot(
    val token: Long, val jobId: String, val segmentId: String, val presetId: String,
    val seed: Long, val sessionEpoch: Long,
    val cancelled: AtomicBoolean = AtomicBoolean(false),
    val terminalEmitted: AtomicBoolean = AtomicBoolean(false),
) {
    fun event(
        state: String, cacheCommitted: Boolean = false, producedMs: Long = 0L,
        reason: String? = null, error: String? = null,
        stage: String = "done", stageCurrent: Long = 0L, stageTotal: Long = 0L,
    ) = BackgroundJobEvent(
        jobId, segmentId, presetId, seed, state, sessionEpoch,
        cacheCommitted, producedMs, reason, error, stage, stageCurrent, stageTotal,
    )
}

/**
 * Pure JVM epoch/token fencer: at most one active job, strictly ordered events (emitted under lock),
 * non-blocking final-commit claim (zero disk I/O under lock), and at most one terminal event per job.
 */
internal class BackgroundCacheJobState(private val emit: (BackgroundJobEvent) -> Unit = {}) {
    sealed class StartResult {
        data class Accepted(val job: BackgroundJobSlot) : StartResult()
        data class Rejected(val code: String) : StartResult()
    }
    data class CancelResult(val cancelled: Boolean, val job: BackgroundJobSlot? = null)

    private val lock = Any()
    private var currentEpoch = 0L
    private var nextToken = 0L
    private var activeJob: BackgroundJobSlot? = null
    private var committingToken: Long? = null

    fun currentEpoch(): Long = synchronized(lock) { currentEpoch }
    fun isActive(): Boolean = synchronized(lock) { activeJob != null }
    fun isCommitting(): Boolean = synchronized(lock) { committingToken != null }
    fun isActiveOrCommitting(): Boolean = synchronized(lock) { activeJob != null || committingToken != null }
    fun activeSegmentId(): String? = synchronized(lock) { activeJob?.segmentId }
    fun isCurrentToken(token: Long): Boolean = synchronized(lock) {
        val cur = activeJob
        cur != null && cur.token == token && !cur.cancelled.get()
    }

    fun tryStart(
        jobId: String,
        segmentId: String,
        presetId: String,
        seed: Long,
        sessionEpoch: Long,
    ): Pair<StartResult, BackgroundJobSlot?> = synchronized(lock) {
        if (sessionEpoch < 0L || (currentEpoch > 0L && (sessionEpoch == 0L || sessionEpoch < currentEpoch))) {
            val code = if (sessionEpoch < 0L) "INVALID_REQUEST" else "STALE_EPOCH"
            val emittedEpoch = if (code == "STALE_EPOCH") currentEpoch else sessionEpoch
            emit(BackgroundJobEvent(jobId, segmentId, presetId, seed, "cancelled", emittedEpoch, reason = "stale_epoch"))
            return@synchronized StartResult.Rejected(code) to null
        }
        if (sessionEpoch > currentEpoch) currentEpoch = sessionEpoch
        val prev = activeJob
        if (prev != null) {
            prev.cancelled.set(true)
            if (prev.terminalEmitted.compareAndSet(false, true)) emit(prev.event("cancelled", reason = "superseded"))
        }
        val job = BackgroundJobSlot(++nextToken, jobId, segmentId, presetId, seed, sessionEpoch)
        activeJob = job
        emit(job.event("warming"))
        StartResult.Accepted(job) to prev
    }

    fun markGenerating(token: Long): Boolean = synchronized(lock) {
        val cur = activeJob
        if (cur == null || cur.token != token || cur.cancelled.get() || cur.terminalEmitted.get()) false
        else { emit(cur.event("generating", stage = "encoding_text")); true }
    }

    fun updateProgress(token: Long, stage: String, current: Long, total: Long): Boolean = synchronized(lock) {
        val cur = activeJob
        if (cur == null || cur.token != token || cur.cancelled.get() || cur.terminalEmitted.get()) false
        else { emit(cur.event("generating", stage = stage, stageCurrent = current, stageTotal = total)); true }
    }

    /** Atomically claims final commit right before rename (<1us, no disk I/O under lock). */
    fun tryClaimFinalCommit(token: Long): Boolean = synchronized(lock) {
        val cur = activeJob
        if (cur == null || cur.token != token || cur.cancelled.get() || cur.terminalEmitted.get()) false
        else {
            activeJob = null
            committingToken = token
            true
        }
    }

    fun emitFinalAfterCommit(
        job: BackgroundJobSlot, state: String, cacheCommitted: Boolean = false,
        producedMs: Long = 0L, reason: String? = null, error: String? = null,
    ): Boolean = synchronized(lock) {
        if (committingToken == job.token) committingToken = null
        emitFinalLocked(job, state, cacheCommitted, producedMs, reason, error)
    }

    /** Atomically reports cached/failed/already-cancelled after recordProducedAsset returns (zero TOCTOU). */
    fun finishWriteResult(job: BackgroundJobSlot, finalClaimed: Boolean, producedMs: Long?): Boolean = synchronized(lock) {
        if (committingToken == job.token) committingToken = null
        when {
            finalClaimed && producedMs != null -> emitFinalLocked(job, "cached", cacheCommitted = true, producedMs = producedMs)
            finalClaimed -> emitFinalLocked(job, "failed", reason = "cache_write_failed", error = "CACHE_COMMIT_FAILED")
            activeJob === job && !job.cancelled.get() -> {
                activeJob = null
                emitFinalLocked(job, "failed", reason = "cache_write_failed", error = "CACHE_COMMIT_FAILED")
            }
            else -> false
        }
    }

    private fun emitFinalLocked(
        job: BackgroundJobSlot, state: String, cacheCommitted: Boolean = false,
        producedMs: Long = 0L, reason: String? = null, error: String? = null,
    ): Boolean = if (job.terminalEmitted.compareAndSet(false, true)) {
        emit(job.event(state, cacheCommitted, producedMs, reason, error)); true
    } else false

    fun cancel(jobId: String? = null, minSessionEpoch: Long = 0L, reason: String = "cancelled"): CancelResult = synchronized(lock) {
        if (minSessionEpoch > currentEpoch) currentEpoch = minSessionEpoch
        val cur = activeJob ?: return@synchronized CancelResult(false)
        val filterId = jobId?.trim()?.takeIf { it.isNotEmpty() }
        if (filterId != null && cur.jobId != filterId && !(minSessionEpoch > 0L && cur.sessionEpoch < currentEpoch)) {
            return@synchronized CancelResult(false)
        }
        cur.cancelled.set(true)
        activeJob = null
        if (cur.terminalEmitted.compareAndSet(false, true)) emit(cur.event("cancelled", reason = reason))
        CancelResult(true, cur)
    }

    fun claimTerminal(
        job: BackgroundJobSlot, state: String, cacheCommitted: Boolean = false,
        producedMs: Long = 0L, reason: String? = null, error: String? = null,
    ): Boolean = synchronized(lock) {
        if (activeJob === job) activeJob = null
        if (job.terminalEmitted.compareAndSet(false, true)) {
            emit(job.event(state, cacheCommitted, producedMs, reason, error))
            true
        } else false
    }
}

internal enum class BackgroundPreOpenDecision {
    PROCEED,
    ABORT_STALE,
    ABORT_THERMAL,
}

internal fun evaluateBackgroundPreOpen(
    isStale: Boolean,
    thermalAllowed: Boolean,
): BackgroundPreOpenDecision = when {
    isStale -> BackgroundPreOpenDecision.ABORT_STALE
    !thermalAllowed -> BackgroundPreOpenDecision.ABORT_THERMAL
    else -> BackgroundPreOpenDecision.PROCEED
}

/**
 * Pure JVM bounded waiter for the same player's [BackgroundCacheProducer] NPU permit.
 * Lets foreground wait past the external 1,500 ms `PlaybackAdmission` timeout when its own
 * cancelled background job is unwinding a native call, while keeping external TTS contention
 * strictly fail-fast.
 */
internal class BackgroundNpuHandoff(
    private val maxWaitMs: Long = 5_000L,
) {
    private val lock = Any()
    private var holding = false

    val isHolding: Boolean
        get() = synchronized(lock) { holding }

    fun markAcquired() = synchronized(lock) {
        holding = true
    }

    fun markReleased() = synchronized(lock) {
        holding = false
        (lock as Object).notifyAll()
    }

    fun wakeAll() = synchronized(lock) {
        (lock as Object).notifyAll()
    }

    fun awaitRelease(cancelled: () -> Boolean): Boolean {
        val deadlineNs = System.nanoTime() + maxWaitMs.coerceAtLeast(0L) * 1_000_000L
        synchronized(lock) {
            while (holding) {
                if (cancelled()) return false
                val remainingMs = (deadlineNs - System.nanoTime()) / 1_000_000L
                if (remainingMs <= 0L) return false
                try {
                    (lock as Object).wait(minOf(remainingMs, 25L))
                } catch (_: InterruptedException) {
                    Thread.currentThread().interrupt()
                    return false
                }
            }
            return !cancelled()
        }
    }
}

/**
 * Exception-safe bracket guaranteeing [cleanup], [releaseEarly], and [BackgroundNpuHandoff.markReleased]
 * all run even when allocation, init, or free throws; isolates errors so none skips releasing `holding`.
 */
internal inline fun <T> runWithBackgroundNpuHandoff(
    handoff: BackgroundNpuHandoff,
    releaseEarly: () -> Unit,
    cleanup: () -> Unit = {},
    block: () -> T,
): T {
    handoff.markAcquired()
    var primary: Throwable? = null
    try {
        return block()
    } catch (t: Throwable) {
        primary = t
        throw t
    } finally {
        var cleanupErr: Throwable? = null
        try {
            cleanup()
        } catch (t: Throwable) {
            if (primary != null) primary.addSuppressed(t) else cleanupErr = t
        }
        try {
            releaseEarly()
        } catch (t: Throwable) {
            when {
                primary != null -> primary.addSuppressed(t)
                cleanupErr != null -> cleanupErr.addSuppressed(t)
                else -> cleanupErr = t
            }
        }
        handoff.markReleased()
        if (cleanupErr != null) throw cleanupErr
    }
}

internal data class BackgroundStartOutcome(
    val ok: Boolean, val code: String, val jobId: String = "", val segmentId: String = "", val sessionEpoch: Long = 0L,
)

/** Independent background cache-only producer; never touches foreground playback, playGen, or MediaSession. */
internal class BackgroundCacheProducer(
    private val appContext: Context,
    private val mainHandler: Handler,
    private val stateLock: Any,
    private val sessionCache: MusicSessionCache,
    private val warmupCoord: MusicWarmupCoordinator,
    private val streamDrainTracker: InFlightStreamTracker,
    private val admitLocked: () -> String?,
    private val thermalAllowed: () -> Boolean = { true },
    private val onEvent: (Map<String, Any?>) -> Unit,
) {
    private val destroyed = AtomicBoolean(false)
    private val npuHandoff = BackgroundNpuHandoff()
    private val jobState = BackgroundCacheJobState { evt ->
        if (!destroyed.get()) {
            val map = evt.toMap()
            mainHandler.post { if (!destroyed.get()) onEvent(map) }
        }
    }
    private val executor = Executors.newSingleThreadExecutor { Thread(it, "BellbirdMusicBgCache").apply { isDaemon = true } }
    private val slotMapLock = Any()
    private val slotsByToken = HashMap<Long, Pair<NativeCancelTokenSlot, ActiveStreamSlot>>()

    fun isActive(): Boolean = jobState.isActive()
    fun isActiveOrCommitting(): Boolean = jobState.isActiveOrCommitting()
    fun activeSegmentId(): String? = jobState.activeSegmentId()
    fun awaitNpuReleased(cancelled: () -> Boolean): Boolean = npuHandoff.awaitRelease(cancelled)
    fun wakeNpuWaiters() = npuHandoff.wakeAll()

    fun start(
        requestJson: String, segmentId: String, presetId: String, seed: Long,
        lyricId: String? = null, jobId: String? = null, sessionEpoch: Long = 0L,
        lyricRevision: Int? = null,
    ): BackgroundStartOutcome {
        val cleanId = segmentId.trim()
        if (requestJson.isBlank() || !MusicSessionCache.isSafeId(cleanId)) {
            return BackgroundStartOutcome(false, "INVALID_REQUEST")
        }
        val resolvedJobId = jobId?.trim()?.takeIf { it.isNotEmpty() } ?: "job_${System.currentTimeMillis()}_${UUID.randomUUID().toString().take(8)}"
        val safeLyricId = lyricId?.trim()?.takeIf { it.isNotEmpty() && MusicSessionCache.isSafeId(it) }
        // Single stateLock -> jobState.lock section: admission, activeJob publish, and drain enter are atomic.
        val (result, prevJob) = synchronized(stateLock) {
            if (destroyed.get()) return BackgroundStartOutcome(false, "DESTROYED")
            admitLocked()?.let { return BackgroundStartOutcome(false, it) }
            jobState.tryStart(resolvedJobId, cleanId, presetId, seed, sessionEpoch).also { (res, _) ->
                if (res is BackgroundCacheJobState.StartResult.Accepted) streamDrainTracker.enter()
            }
        }
        return when (result) {
            is BackgroundCacheJobState.StartResult.Rejected ->
                BackgroundStartOutcome(false, result.code, resolvedJobId, cleanId, sessionEpoch)
            is BackgroundCacheJobState.StartResult.Accepted -> {
                prevJob?.let { cancelSlotsForToken(it.token) }
                val job = result.job
                val tokenSlot = NativeCancelTokenSlot(EngineBridge::nativeCancel, EngineBridge::nativeCancelTokenFree)
                val streamSlot = ActiveStreamSlot(EngineBridge::nativeMusicStreamFree)
                synchronized(slotMapLock) { slotsByToken[job.token] = tokenSlot to streamSlot }
                val meta = parseMetaFromRequest(
                    requestJson, presetId, seed, lyricId = safeLyricId, lyricRevision = lyricRevision,
                )
                val task = TrackedStreamRunnable(onCleanup = { streamDrainTracker.leave() }) {
                    runWorker(job, requestJson, meta, tokenSlot, streamSlot)
                }
                try {
                    executor.execute(task)
                    BackgroundStartOutcome(true, "OK", resolvedJobId, cleanId, sessionEpoch)
                } catch (_: RejectedExecutionException) {
                    task.cancelBeforeStart()
                    synchronized(slotMapLock) { slotsByToken.remove(job.token) }
                    jobState.claimTerminal(job, "failed", error = "EXECUTOR_SHUTDOWN")
                    BackgroundStartOutcome(false, "DESTROYED", resolvedJobId, cleanId, sessionEpoch)
                }
            }
        }
    }

    /**
     * Caller must hold `stateLock` (preserving `stateLock -> jobState.lock` order).
     * Invalidates the active background job atomically; caller invokes [cancelSlots] outside lock.
     */
    fun invalidateLocked(reason: String = "cancelled"): BackgroundJobSlot? =
        jobState.cancel(reason = reason).job

    fun cancelSlots(job: BackgroundJobSlot) = cancelSlotsForToken(job.token)

    fun cancel(jobId: String? = null, minSessionEpoch: Long = 0L, reason: String = "cancelled"): Boolean {
        val res = jobState.cancel(jobId, minSessionEpoch, reason)
        res.job?.let { cancelSlotsForToken(it.token) }
        return res.cancelled
    }

    fun destroy() {
        if (destroyed.getAndSet(true)) return
        cancel(reason = "stopped")
        npuHandoff.wakeAll()
        cleanupDrainedStreamRunnables(executor.shutdownNow())
    }

    private fun cancelSlotsForToken(token: Long) {
        synchronized(slotMapLock) { slotsByToken[token] }?.first?.cancel()
    }

    private fun executeStream(
        job: BackgroundJobSlot, rawRequestJson: String, pcmOut: ByteArrayOutputStream,
        tokenSlot: NativeCancelTokenSlot, streamSlot: ActiveStreamSlot, isStale: () -> Boolean,
    ): String? {
        if (isStale()) return null
        when (warmupCoord.awaitOrCancelForStartResult(job.presetId, isStale, cancelOnAbort = false)) {
            MusicWarmupCoordinator.WarmupJoinResult.READY -> Unit
            MusicWarmupCoordinator.WarmupJoinResult.ABORTED -> return null
            MusicWarmupCoordinator.WarmupJoinResult.TIMED_OUT -> return "WARMUP_TIMEOUT"
        }
        val init = ensureInitializedAndResolveMusicRequest(
            rawRequestJson, { EngineBridge.ensureInitialized(appContext) },
            EngineBridge::isMusicModalityActive, { EngineBridge.currentSnapshot()?.generation ?: 0L },
            EngineBridge::musicResolveDurationMs,
        )
        if (isStale()) return null
        if (init == null) return "MUSIC_ENGINE_NOT_READY"
        val maxPcmBytes = (MusicSessionCache.MAX_STAGED_WAV_BYTES - StereoWavWriter.HEADER_BYTES).toInt()
        val budgetDurationMs = parseStartGateBudgetDurationMs(
            init.first.requestJson,
            init.first.estimatedDurationMs,
            wasClampedDown = false,
        )
        val estimatedBudgetPcmBytes =
            budgetDurationMs * (StereoCrossfadeMixer.SAMPLE_RATE.toLong() / 1000L) *
                StereoCrossfadeMixer.FRAME_BYTES.toLong()
        if (budgetDurationMs > 0L && estimatedBudgetPcmBytes > maxPcmBytes.toLong()) {
            return "ASSET_TOO_LARGE"
        }
        var timedOut = false; var overflowed = false
        val streamErr = PlaybackAdmission.npu.withReleasablePermit(
            enabled = EngineBridge.isHtpActiveIfInitialized(), cancelled = isStale, onTimeout = { timedOut = true },
        ) { releaseEarly ->
            runWithBackgroundNpuHandoff(
                handoff = npuHandoff,
                releaseEarly = releaseEarly,
                cleanup = { cleanupMusicStreamSlots({}, streamSlot, tokenSlot, stateLock) },
            ) {
                val chunkBytes = StereoCrossfadeMixer.SAMPLE_RATE / 5 * StereoCrossfadeMixer.FRAME_BYTES
                val directBuf = ByteBuffer.allocateDirect(chunkBytes)
                val tmp = ByteArray(chunkBytes)
                val metaOut = IntArray(2); val statusOut = IntArray(1); val readProg = LongArray(5)
                val cancelPtr = EngineBridge.nativeCancelTokenNew()
                if (cancelPtr == 0L) return@runWithBackgroundNpuHandoff "CANCEL_TOKEN_FAILED"
                tokenSlot.publish(cancelPtr)
                when (evaluateBackgroundPreOpen(isStale(), thermalAllowed())) {
                    BackgroundPreOpenDecision.ABORT_STALE -> return@runWithBackgroundNpuHandoff null
                    BackgroundPreOpenDecision.ABORT_THERMAL -> return@runWithBackgroundNpuHandoff "THERMAL_CRITICAL"
                    BackgroundPreOpenDecision.PROCEED -> Unit
                }
                val streamPtr = EngineBridge.openMusicStream(withIsBackgroundFlag(init.first.requestJson, true), cancelPtr, statusOut, init.second)
                if (streamPtr == 0L || statusOut[0] != EngineBridge.STATUS_OK) return@runWithBackgroundNpuHandoff "MUSIC_OPEN_FAILED:${statusOut[0]}"
                streamSlot.publish(streamPtr)
                if (!jobState.markGenerating(job.token)) return@runWithBackgroundNpuHandoff null
                var lastProgStage = ""
                var lastProgCur = -1L
                var lastProgTot = -1L
                var lastProgEmitMs = 0L
                val res = runMusicStreamLoop(
                    NpuReleaseSignal(EngineBridge.MUSIC_FLAG_NPU_RELEASED), readProg,
                    EngineBridge.STATUS_OK, EngineBridge.STATUS_ERR_CANCELLED, isStale,
                    readOnce = {
                        val t0 = SystemClock.elapsedRealtime()
                        val st = EngineBridge.nativeMusicReadPcmInto(streamPtr, directBuf, metaOut)
                        MusicReadResult(st, metaOut[0], metaOut[1] != 0, t0, SystemClock.elapsedRealtime())
                    },
                    pollProgress = { prog ->
                        val st = EngineBridge.nativeMusicGetProgress(streamPtr, prog)
                        if (st == EngineBridge.STATUS_OK && prog.size >= 3) {
                            val sName = stageName(prog[0])
                            val cur = prog[1]
                            val tot = prog[2]
                            val now = SystemClock.elapsedRealtime()
                            val stageChanged = sName != lastProgStage
                            val countsChanged = cur != lastProgCur || tot != lastProgTot
                            if (stageChanged || (countsChanged && now - lastProgEmitMs >= 200L)) {
                                lastProgStage = sName
                                lastProgCur = cur
                                lastProgTot = tot
                                lastProgEmitMs = now
                                jobState.updateProgress(job.token, sName, cur, tot)
                            }
                        }
                        st
                    },
                    onNpuReleased = {
                        releaseEarly()
                        npuHandoff.markReleased()
                    },
                    onChunk = { n, _, _, _ ->
                        if (pcmOut.size() + n > maxPcmBytes) { overflowed = true; tokenSlot.cancel() }
                        else { directBuf.position(0); directBuf.get(tmp, 0, n); pcmOut.write(tmp, 0, n) }
                    },
                    onEof = { _, _ -> }, onError = {},
                    onDecoderChunkMode = {},
                )
                (res as? MusicStreamLoopResult.Failed)?.errorCode
            }
        }
        return when { overflowed -> "ASSET_TOO_LARGE"; timedOut -> "NPU_BUSY"; else -> streamErr }
    }

    private fun runWorker(
        job: BackgroundJobSlot, rawRequestJson: String, meta: TrackMetaSnapshot,
        tokenSlot: NativeCancelTokenSlot, streamSlot: ActiveStreamSlot,
    ) {
        val isStale = { destroyed.get() || job.cancelled.get() || !jobState.isCurrentToken(job.token) }
        val finalClaimed = AtomicBoolean(false)
        try {
            val pcmOut = ByteArrayOutputStream()
            val errorCode = executeStream(job, rawRequestJson, pcmOut, tokenSlot, streamSlot, isStale)
            if (errorCode != null) {
                if (isStale()) jobState.claimTerminal(job, "cancelled", reason = "cancelled")
                else jobState.claimTerminal(job, "failed", error = errorCode)
                return
            }
            if (isStale()) { jobState.claimTerminal(job, "cancelled", reason = "cancelled"); return }
            val pcm = pcmOut.toByteArray()
            if (pcm.size < StereoCrossfadeMixer.FRAME_BYTES) { jobState.claimTerminal(job, "failed", error = "EMPTY_AUDIO"); return }
            // Disk write + fsync run outside jobState.lock; tryClaimFinalCommit runs right before rename.
            val saved = sessionCache.recordProducedAsset(
                pcm, meta.title, meta.presetId, meta.seed, meta.bpm, meta.caption,
                id = job.segmentId, lyricId = meta.lyricId, isVocal = meta.isVocal, keyscale = meta.keyscale,
                pin = true,
                shouldCommit = {
                    if (destroyed.get()) false
                    else jobState.tryClaimFinalCommit(job.token).also { if (it) finalClaimed.set(true) }
                },
                lyricRevision = meta.lyricRevision,
            )
            jobState.finishWriteResult(job, finalClaimed.get(), saved?.durationMs)
        } catch (t: Throwable) {
            val err = "BG_PRODUCER_FAILED:${t::class.simpleName ?: "Throwable"}"
            if (finalClaimed.get()) jobState.emitFinalAfterCommit(job, "failed", reason = "cache_write_failed", error = err)
            else if (isStale()) jobState.claimTerminal(job, "cancelled", reason = "cancelled")
            else jobState.claimTerminal(job, "failed", error = err)
        } finally {
            synchronized(slotMapLock) { slotsByToken.remove(job.token) }
        }
    }
}
