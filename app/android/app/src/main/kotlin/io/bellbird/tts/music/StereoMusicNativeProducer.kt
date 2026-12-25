package io.bellbird.tts.music

import android.os.SystemClock
import android.util.Log
import io.bellbird.tts.EngineBridge
import io.bellbird.tts.diagnostics.BellbirdPerfLog
import io.bellbird.tts.engine.PlaybackAdmission
import java.nio.ByteBuffer
import java.util.concurrent.RejectedExecutionException
import java.util.concurrent.ScheduledFuture
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean

private sealed class NativeStreamOutcome {
    object Completed : NativeStreamOutcome()
    object Aborted : NativeStreamOutcome()
    data class Failed(val errorCode: String) : NativeStreamOutcome()
}

internal fun stageName(code: Long): String = when (code.toInt()) {
    0 -> "encoding_text"
    1 -> "composing_lm"
    2 -> "rendering_flow"
    3 -> "decoding_audio"
    else -> "done"
}

internal fun StereoMusicPlayer.runWarmup(requestJson: String, presetId: String) {
    if (requestJson.isBlank()) return
    val (alignedWarmupJson, _) = resolveAlignedRequestDuration(
        requestJson = requestJson,
        resolvedDurationMs = EngineBridge.musicResolveDurationMs(requestJson),
    )
    val initialModelGen = EngineBridge.currentSnapshot()?.generation ?: 0L
    val tokenSlot = NativeCancelTokenSlot(EngineBridge::nativeCancel, EngineBridge::nativeCancelTokenFree)
    val ticket = warmupCoord.tryBegin(
        requestJson = alignedWarmupJson,
        presetId = presetId,
        modelGeneration = initialModelGen,
        canStart = {
            !destroyed.get() &&
                !reloadDrainGate.isDraining() &&
                slotCoord.state == "idle" &&
                !backgroundCacheProducer.isActive() &&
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
                    slotCoord.state == "idle" &&
                    !backgroundCacheProducer.isActive() &&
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
            warmupCoord.resolveModelGeneration(ticket, snapshotGen)
            if (!EngineBridge.isMusicModalityActive() || snapshotGen <= 0L) {
                outcome = "not_music"
                return@WarmupRunnable
            }
            val (postInitAlignedJson, _) = resolveAlignedRequestDuration(
                requestJson = requestJson,
                resolvedDurationMs = EngineBridge.musicResolveDurationMs(requestJson),
            )
            warmupCoord.resolveAlignedKey(ticket, postInitAlignedJson)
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
                    val warmupNativeJson = withIsBackgroundFlag(postInitAlignedJson, isBackground = true)
                    streamPtr = EngineBridge.openMusicStream(
                        requestJson = warmupNativeJson,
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
            warmupCoord.finish(ticket, succeeded = succeeded, currentModelGeneration = finishModelGen)
            val elapsedMs = SystemClock.elapsedRealtime() - startMs
            Log.i("BellbirdMusic", "warmup_done elapsed_ms=$elapsedMs outcome=$outcome")
            BellbirdPerfLog.emit {
                "ev=warmup_done t_ms=${BellbirdPerfLog.nowMs()} wall_ms=$elapsedMs reused=0 outcome=${StereoMusicPlayer.normalizeWarmupPerfOutcome(outcome)}"
            }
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

internal fun StereoMusicPlayer.runStartSegment(
    requestJson: String,
    segmentId: String,
    presetId: String,
    seed: Long,
    lyricId: String? = null,
    lyricRevision: Int? = null,
): StartSegmentOutcome {
    val myPlayGen: Long
    val myProducerGen: Long
    val isProbe = MusicSessionCache.isProbeSegmentId(segmentId)
    val initialEstimatedMs = resolveAlignedRequestDuration(
        requestJson = requestJson,
        resolvedDurationMs = EngineBridge.musicResolveDurationMs(requestJson),
    ).second
    val safeLyricId = lyricId?.trim()?.takeIf { it.isNotEmpty() && MusicSessionCache.isSafeId(it) }
    val meta = parseMetaFromRequest(
        requestJson, presetId, seed, lyricId = safeLyricId, lyricRevision = lyricRevision,
    )
    val streamingSeg = StreamingMusicSegment(
        segmentId = segmentId,
        presetId = presetId,
        seed = seed,
        estimatedDurationMs = initialEstimatedMs,
    )
    val fgHandle: StreamProducerHandle
    synchronized(stateLock) {
        val admission = evaluateStartSegmentAdmission(
            destroyed = destroyed.get(),
            reloading = reloadDrainGate.isDraining(),
            isProbe = isProbe,
            thermalAllowed = thermalGate.canStartPrebuffer(),
        )
        if (admission != StartSegmentOutcome.STARTED) return admission
        val (pg, prg) = withLivenessTransition(livenessTransitionSeq) {
            val nextPlayGen = genGuard.nextPlayback()
            val nextProdGen = producerGen.incrementAndGet()
            markAllHandlesCancelledLocked()
            nextPlayGen to nextProdGen
        }
        slotCoord.explicitlyStopped = false
        pauseSignal.reset()
        thermalGate.wakeAll()
        cancelAllHandlesLocked()
        slotCoord.clearStagedReplayLocked()
        slotCoord.bufferingPaused = false
        slotCoord.launchingBufferedNext = false
        slotCoord.npuReleased = false
        slotCoord.renderComplete = false
        slotCoord.transitionInProgress = false
        slotCoord.lastHandoffCompletedAtMs = 0L
        rolling.clear()
        resetSeekBufferLocked(pg, segmentId)
        putSegmentMetaLocked(segmentId, meta)
        runCatching { currentTrack?.pause() }
        slotCoord.activeSegmentId = segmentId
        slotCoord.activePresetId = presetId
        slotCoord.activeSeed = seed
        slotCoord.markActiveTrackMetaLocked(
            source = "fresh",
            continuousRadio = !isProbe,
        )
        slotCoord.lastError = null
        slotCoord.state = "generating"
        slotCoord.stage = "encoding_text"
        slotCoord.stageCurrent = 0L
        slotCoord.stageTotal = 0L
        slotCoord.positionMs = 0L
        slotCoord.durationMs = 0L
        slotCoord.amplitude = 0.0
        val handle = StreamProducerHandle(
            segment = streamingSeg,
            tokenSlot = NativeCancelTokenSlot(EngineBridge::nativeCancel, EngineBridge::nativeCancelTokenFree),
            streamSlot = ActiveStreamSlot(EngineBridge::nativeMusicStreamFree),
            initialPlayGen = pg,
            initialProducerGen = prg,
        )
        slotCoord.activeForegroundHandle = handle
        if (inFlightHandles.add(handle)) {
            streamDrainTracker.enter()
        }
        myPlayGen = pg
        myProducerGen = prg
        fgHandle = handle
    }
    backgroundCacheProducer.cancel(reason = "superseded")
    pushState(expectedPlaybackGen = myPlayGen)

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
        when (
            warmupCoord.awaitOrCancelForStartResult(
                presetId = presetId,
                shouldAbort = { !isProducerCurrent() },
            )
        ) {
            MusicWarmupCoordinator.WarmupJoinResult.READY -> Unit
            MusicWarmupCoordinator.WarmupJoinResult.ABORTED -> {
                streamingSeg.cancel()
                return@TrackedStreamRunnable
            }
            MusicWarmupCoordinator.WarmupJoinResult.TIMED_OUT -> {
                streamingSeg.markError("WARMUP_TIMEOUT")
                abortPlaybackFailure(
                    myPlayGen = myPlayGen,
                    errorCode = "WARMUP_TIMEOUT",
                    streaming = streamingSeg,
                    expectedProducerGen = myProducerGen,
                    requireStreamingMatch = true,
                )
                return@TrackedStreamRunnable
            }
        }
        if (!isProbe && !thermalGate.canStartPrebuffer()) {
            streamingSeg.markError("THERMAL_CRITICAL")
            abortPlaybackFailure(
                myPlayGen = myPlayGen,
                errorCode = "THERMAL_CRITICAL",
                streaming = streamingSeg,
                expectedProducerGen = myProducerGen,
                requireStreamingMatch = true,
            )
            return@TrackedStreamRunnable
        }
        runForegroundProducer(
            seg = streamingSeg,
            isCurrent = isProducerCurrent,
            produce = {
                streamIntoSegment(
                    rawRequestJson = requestJson,
                    handle = fgHandle,
                    expectedPlaybackGen = myPlayGen,
                    expectedProducerGen = myProducerGen,
                    onFirstChunk = {
                        val shouldLaunch = synchronized(stateLock) {
                            if (!isProducerCurrent()) {
                                false
                            } else {
                                slotCoord.durationMs = streamingSeg.estimatedDurationMs
                                slotCoord.state = if (pauseSignal.paused) "paused" else "playing"
                                slotCoord.stage = "done"
                                slotCoord.stageCurrent = slotCoord.stageTotal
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
                        slotCoord.durationMs = streamingSeg.exactDurationMs
                        slotCoord.renderComplete = true
                        activeSeekBuffer.markCompleteForGeneration(
                            playGen = myPlayGen,
                            currentPlayGen = genGuard.currentPlayback(),
                            segmentId = streamingSeg.segmentId,
                        )
                        refreshPeaksLocked(myPlayGen, streamingSeg.segmentId)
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
            if (slotCoord.activeForegroundHandle === fgHandle) {
                slotCoord.activeForegroundHandle = null
            }
        }
        fgHandle.cancel()
        return StartSegmentOutcome.FAILED
    }
    return StartSegmentOutcome.STARTED
}

/** Pulls a foreground native music stream with NPU-release signaling and progress polling. */
private fun StereoMusicPlayer.runNativeMusicStream(
    requestJson: String,
    expectedSnapshotGen: Long,
    tokenSlot: NativeCancelTokenSlot,
    streamSlot: ActiveStreamSlot,
    expectedPlaybackGen: Long,
    expectedProducerGen: Long,
    preOpenThermalReject: (() -> String?)? = null,
    isStale: () -> Boolean,
    onNpuActive: ((Long) -> Unit)? = null,
    onDecoderChunkMode: ((Boolean) -> Unit)? = null,
    onProgressSample: ((stageCode: Long, stageCurrent: Long, nowMs: Long, stageTotal: Long) -> Unit)? = null,
    onNpuReleased: ((stopPoller: () -> Unit) -> Unit)? = null,
    onChunk: (tmp: ByteArray, length: Int, readStartMs: Long, readEndMs: Long, eof: Boolean, stopPoller: () -> Unit) -> Unit,
    onEof: (readStartMs: Long, readEndMs: Long, stopPoller: () -> Unit) -> Unit = { _, _, _ -> },
    onError: (errorCode: String) -> Unit = {},
): NativeStreamOutcome {
    var timedOut = false
    val npuReleaseSignal = NpuReleaseSignal(EngineBridge.MUSIC_FLAG_NPU_RELEASED)
    if (!backgroundCacheProducer.awaitNpuReleased(isStale)) {
        return if (isStale()) {
            NativeStreamOutcome.Aborted
        } else {
            onError("BACKGROUND_HANDOFF_TIMEOUT")
            NativeStreamOutcome.Failed("BACKGROUND_HANDOFF_TIMEOUT")
        }
    }
    val result = PlaybackAdmission.npu.withReleasablePermit(
        enabled = EngineBridge.isHtpActiveIfInitialized(),
        cancelled = isStale,
        onTimeout = {
            timedOut = true
            onError("NPU_BUSY")
        },
    ) { releaseEarly ->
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
            if (preOpenThermalReject != null) {
                val rejectReason = preOpenThermalReject()
                if (rejectReason != null) {
                    onError(rejectReason)
                    return@withReleasablePermit NativeStreamOutcome.Failed(rejectReason)
                }
            }
            val nativeRequestJson = withIsBackgroundFlag(requestJson, isBackground = false)
            val streamPtr = EngineBridge.openMusicStream(
                requestJson = nativeRequestJson,
                cancelTokenPtr = cancelPtr,
                outStatus = statusOut,
                expectedGeneration = expectedSnapshotGen,
            )
            if (streamPtr == 0L || statusOut[0] != EngineBridge.STATUS_OK) {
                val err = "MUSIC_OPEN_FAILED:${statusOut[0]}"
                onError(err)
                return@withReleasablePermit NativeStreamOutcome.Failed(err)
            }
            streamSlot.publish(streamPtr)
            val streamOpenMs = SystemClock.elapsedRealtime()
            val lastLoggedStage = java.util.concurrent.atomic.AtomicReference("")
            Log.i("BellbirdMusic", "stream_open role=fg")
            val handleNpuReleasedWithLog: () -> Unit = {
                val elapsed = SystemClock.elapsedRealtime() - streamOpenMs
                Log.i("BellbirdMusic", "npu_early_release role=fg elapsed_ms=$elapsed")
                handleNpuReleased()
            }
            val pollProg = LongArray(5)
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
                                var pollSampleMs = 0L
                                streamSlot.poll { ptr ->
                                    val beforeMs = SystemClock.elapsedRealtime()
                                    if (EngineBridge.nativeMusicGetProgress(ptr, pollProg) == EngineBridge.STATUS_OK) {
                                        pollOk = true
                                        pollSampleMs = beforeMs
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
                                        Log.i("BellbirdMusic", "stage=$pollStage role=fg elapsed_ms=$elapsed cur=$pollCur tot=$pollTot")
                                    }
                                    onDecoderChunkMode?.invoke((pollFlags and EngineBridge.MUSIC_FLAG_DECODER_256) != 0L)
                                    onProgressSample?.invoke(pollProg[0], pollProg[1], pollSampleMs, pollProg[2])
                                    if (isLmActiveProgress(pollProg[0], pollProg[1])) {
                                        onNpuActive?.invoke(pollSampleMs)
                                    }
                                    if (!npuReleaseSignal.isSignaled) {
                                        npuReleaseSignal.checkFlags(pollFlags, handleNpuReleasedWithLog)
                                    }
                                    val stillCurrent = synchronized(stateLock) {
                                        if (destroyed.get() ||
                                            progressStopped.get() ||
                                            slotCoord.state != "generating" ||
                                            !genGuard.isPlaybackCurrent(expectedPlaybackGen) ||
                                            producerGen.get() != expectedProducerGen
                                        ) {
                                            false
                                        } else {
                                            slotCoord.stage = pollStage
                                            slotCoord.stageCurrent = pollCur
                                            slotCoord.stageTotal = pollTot
                                            true
                                        }
                                    }
                                    if (stillCurrent) {
                                        pushState(expectedPlaybackGen = expectedPlaybackGen, onlyIfGenerating = true)
                                    }
                                }
                            }
                        }, 0L, 200L, TimeUnit.MILLISECONDS)
                    } catch (_: RejectedExecutionException) {
                        null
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
                    val sampleBeforeMs = SystemClock.elapsedRealtime()
                    val st = EngineBridge.nativeMusicGetProgress(streamPtr, prog)
                    if (st == EngineBridge.STATUS_OK) {
                        if (prog.size >= 5) {
                            onDecoderChunkMode?.invoke((prog[4] and EngineBridge.MUSIC_FLAG_DECODER_256) != 0L)
                        }
                        onProgressSample?.invoke(prog[0], prog[1], sampleBeforeMs, prog[2])
                        if (isLmActiveProgress(prog[0], prog[1])) {
                            onNpuActive?.invoke(sampleBeforeMs)
                        }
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
                decoder256FlagMask = EngineBridge.MUSIC_FLAG_DECODER_256,
                onDecoderChunkMode = onDecoderChunkMode,
            )
            val totalElapsedMs = SystemClock.elapsedRealtime() - streamOpenMs
            Log.i("BellbirdMusic", "stream_end role=fg elapsed_ms=$totalElapsedMs outcome=${loopOutcome.javaClass.simpleName}")
            when (loopOutcome) {
                MusicStreamLoopResult.Completed -> NativeStreamOutcome.Completed
                MusicStreamLoopResult.Aborted -> NativeStreamOutcome.Aborted
                is MusicStreamLoopResult.Failed -> NativeStreamOutcome.Failed(loopOutcome.errorCode)
            }
        } finally {
            cleanupMusicStreamSlots(
                cancelPoller = { poller?.cancel(false) },
                streamSlot = streamSlot,
                tokenSlot = tokenSlot,
                tokenLock = stateLock,
            )
        }
    }
    return when {
        timedOut -> NativeStreamOutcome.Failed("NPU_BUSY")
        result != null -> result
        else -> NativeStreamOutcome.Aborted
    }
}

private fun StereoMusicPlayer.streamIntoSegment(
    rawRequestJson: String,
    handle: StreamProducerHandle,
    expectedPlaybackGen: Long,
    expectedProducerGen: Long,
    onFirstChunk: () -> Unit,
    isStale: () -> Boolean,
): String? {
    if (isStale()) return null
    val rawRequestedMs = parseEstimatedDurationMs(rawRequestJson)
    val initAndResolved = ensureInitializedAndResolveMusicRequest(
        rawRequestJson = rawRequestJson,
        ensureInitialized = { EngineBridge.ensureInitialized(appContext) },
        isMusicActive = EngineBridge::isMusicModalityActive,
        currentModelGeneration = { EngineBridge.currentSnapshot()?.generation ?: 0L },
        resolveDurationMs = EngineBridge::musicResolveDurationMs,
    ) ?: return "MUSIC_ENGINE_NOT_READY"
    if (isStale()) return null
    val (resolved, snapshotGen) = initAndResolved
    val seg = handle.segment
    val durationPushGen = synchronized(stateLock) {
        refreshHandleEstimatedDurationLocked(
            handle = handle,
            resolvedDurationMs = resolved.estimatedDurationMs,
            destroyed = destroyed.get(),
            genGuard = genGuard,
            currentProducerGen = producerGen.get(),
            slotCoord = slotCoord,
        )
    } ?: return null
    if (durationPushGen > 0L) {
        pushState(expectedPlaybackGen = durationPushGen, onlyIfGenerating = true)
    }
    val caps = EngineBridge.musicCapabilities()
    val wasClampedDown = rawRequestedMs > 0L && resolved.estimatedDurationMs < rawRequestedMs
    val startGateBudgetMs = parseStartGateBudgetDurationMs(
        requestJson = resolved.requestJson,
        alignedDurationMs = resolved.estimatedDurationMs,
        wasClampedDown = wasClampedDown,
        maxCapMs = caps?.maxDurationMs ?: 0L,
    )
    val singleWindowMaxMs = if (caps?.supportsIntraSongStreaming == true) {
        maxOf(StreamingStartGate.DEFAULT_SINGLE_WINDOW_MAX_MS, caps.maxDurationMs)
    } else {
        StreamingStartGate.DEFAULT_SINGLE_WINDOW_MAX_MS
    }
    val startGateCoord = StartGateCoordinator(
        estimatedDurationMs = startGateBudgetMs,
        hasRollingReference = false,
        singleWindowMaxMs = singleWindowMaxMs,
        streamStartMs = SystemClock.elapsedRealtime(),
        nowMs = SystemClock::elapsedRealtime,
        autoDetectChunk256 = true,
        usesNpuDecoder = caps?.usesNpuDecoder == true,
    )
    val startTriggered = AtomicBoolean(false)
    val firstChunkLogged = AtomicBoolean(false)
    fun maybeTriggerStart(readStartMs: Long, readEndMs: Long, eof: Boolean, stopPoller: () -> Unit) {
        if (startTriggered.get() || isStale()) return
        val appendedTotalMs = seg.appendedDurationMs
        val opened = startGateCoord.onChunk(
            readStartMs = readStartMs,
            readEndMs = readEndMs,
            appendedTotalMs = appendedTotalMs,
            eof = eof,
            npuReleased = handle.npuReleased,
            onOpened = {
                BellbirdPerfLog.emit {
                    "ev=play_state t_ms=${BellbirdPerfLog.nowMs()} state=gate_open role=fg${StereoMusicPlayer.segField(seg.segmentId)} gap_ms=-1 buf_ms=$appendedTotalMs"
                }
            },
        )
        if ((opened || (eof && seg.hasFirstChunk)) && startTriggered.compareAndSet(false, true)) {
            stopPoller()
            onFirstChunk()
        }
    }
    val outcome = runNativeMusicStream(
        requestJson = resolved.requestJson,
        expectedSnapshotGen = snapshotGen,
        tokenSlot = handle.tokenSlot,
        streamSlot = handle.streamSlot,
        expectedPlaybackGen = expectedPlaybackGen,
        expectedProducerGen = expectedProducerGen,
        preOpenThermalReject = if (!MusicSessionCache.isProbeSegmentId(seg.segmentId)) {
            { if (!thermalGate.canStartPrebuffer()) "THERMAL_CRITICAL" else null }
        } else null,
        isStale = isStale,
        onNpuActive = startGateCoord::onNpuActive,
        onDecoderChunkMode = startGateCoord::onDecoderChunkMode,
        onProgressSample = startGateCoord::onProgress,
        onNpuReleased = { stopPoller ->
            handle.npuReleased = true
            val openedNow = startGateCoord.onNpuReleased(
                npuReleased = true,
                onOpened = {
                    BellbirdPerfLog.emit {
                        "ev=play_state t_ms=${BellbirdPerfLog.nowMs()} state=gate_open role=fg${StereoMusicPlayer.segField(seg.segmentId)} gap_ms=-1 buf_ms=${seg.appendedDurationMs}"
                    }
                },
            )
            val shouldPush = synchronized(stateLock) {
                if (destroyed.get() ||
                    !genGuard.isPlaybackCurrent(expectedPlaybackGen) ||
                    producerGen.get() != expectedProducerGen
                ) {
                    false
                } else if (!slotCoord.npuReleased) {
                    slotCoord.npuReleased = true
                    true
                } else {
                    false
                }
            }
            if (openedNow && !isStale() && seg.hasFirstChunk && startTriggered.compareAndSet(false, true)) {
                stopPoller()
                onFirstChunk()
            } else if (shouldPush) {
                pushState(expectedPlaybackGen = expectedPlaybackGen)
            }
        },
        onChunk = { tmp, n, readStartMs, readEndMs, eof, stopPoller ->
            seg.append(tmp, 0, n)
            if (n > 0 && firstChunkLogged.compareAndSet(false, true)) {
                BellbirdPerfLog.emit {
                    "ev=play_state t_ms=${BellbirdPerfLog.nowMs()} state=first_chunk role=fg${StereoMusicPlayer.segField(seg.segmentId)} gap_ms=-1 buf_ms=${seg.appendedDurationMs}"
                }
            }
            synchronized(stateLock) {
                appendToSeekBufferLocked(expectedPlaybackGen, seg.segmentId, tmp, 0, n)
            }
            seg.wake()
            maybeTriggerStart(readStartMs, readEndMs, eof, stopPoller)
        },
        onEof = { readStartMs, readEndMs, stopPoller ->
            maybeTriggerStart(readStartMs, readEndMs, true, stopPoller)
        },
    )
    return (outcome as? NativeStreamOutcome.Failed)?.errorCode
}
