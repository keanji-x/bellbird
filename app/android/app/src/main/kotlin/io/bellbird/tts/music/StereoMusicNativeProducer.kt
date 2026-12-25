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

internal fun StereoMusicPlayer.emitPrebufferCancelledOnce(
    task: PrebufferTaskState,
    reason: String,
    expectedGenOverride: Long? = null,
) {
    if (!task.claimCancellationEmit()) return
    val syncIdle = synchronized(stateLock) {
        val expectedGen = expectedGenOverride ?: task.playGen
        if (genGuard.isPlaybackCurrent(expectedGen) && slotCoord.activePrebufferTask === task) {
            slotCoord.activePrebufferHandle?.takeIf { !it.promotedToForeground }?.let {
                it.seekBuffer.release()
                it.cancel()
            }
            if (task.segmentId.isNotBlank() && task.segmentId != slotCoord.activeSegmentId) {
                segmentMetaById.remove(task.segmentId)
            }
            slotCoord.clearPrebufferLocked()
        }
        !destroyed.get() && slotCoord.state == "idle" && !slotCoord.explicitlyStopped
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
            // Count down strictly AFTER withTryPermit has released the NPU permit.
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
    val hasRollingRef = parseContinueRolling(requestJson)
    val rollingSessionId = parseRollingSessionId(requestJson)
    val safeLyricId = lyricId?.trim()?.takeIf { it.isNotEmpty() && MusicSessionCache.isSafeId(it) }
    val meta = parseMetaFromRequest(
        requestJson, presetId, seed, lyricId = safeLyricId, lyricRevision = lyricRevision,
    )
    val streamingSeg = StreamingMusicSegment(
        segmentId = segmentId,
        presetId = presetId,
        seed = seed,
        estimatedDurationMs = initialEstimatedMs,
        hasRollingReference = hasRollingRef,
        rollingSessionId = rollingSessionId,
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
        prebufferNpuHandoff.wakeAll()
        cancelAllHandlesLocked()
        slotCoord.clearPrebufferLocked()
        slotCoord.clearStagedReplayLocked()
        slotCoord.bufferingPaused = false
        slotCoord.promotedBuffering = false
        slotCoord.launchingBufferedNext = false
        slotCoord.npuReleased = false
        slotCoord.renderComplete = false
        slotCoord.transitionInProgress = false
        slotCoord.lastHandoffCompletedAtMs = 0L
        slotCoord.lastForegroundEofMs = 0L
        rolling.clear()
        resetSeekBufferLocked(pg, segmentId)
        putSegmentMetaLocked(segmentId, meta)
        runCatching { currentTrack?.pause() }
        slotCoord.activeSegmentId = segmentId
        slotCoord.activePresetId = presetId
        slotCoord.activeSeed = seed
        slotCoord.markActiveTrackMetaLocked(
            source = "fresh",
            continuousRadio = !MusicSessionCache.isProbeSegmentId(segmentId),
        )
        slotCoord.lastError = null
        slotCoord.beginRollingOrResetLocked(rollingSessionId)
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
            isBackgroundInitial = false,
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

    // All foreground generation calls are serialized on genExecutor.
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
                                slotCoord.promotedBuffering = false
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
                // Archiving happens solely in playTrackLoop exit using actual written audio
                // frames + complete-generation gate (never on render EOF alone).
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

internal fun StereoMusicPlayer.runPrebufferNext(
    requestJson: String,
    segmentId: String,
    presetId: String,
    seed: Long,
    lyricId: String? = null,
    lyricRevision: Int? = null,
) {
    var rejectedImmediately: PrebufferTaskState? = null
    var rejectedReason = "error"
    val initialEstimatedMs = resolveAlignedRequestDuration(
        requestJson = requestJson,
        resolvedDurationMs = EngineBridge.musicResolveDurationMs(requestJson),
    ).second
    val hasRollingRef = parseContinueRolling(requestJson)
    val rollingSessionId = parseRollingSessionId(requestJson)
    val safeLyricId = lyricId?.trim()?.takeIf { it.isNotEmpty() && MusicSessionCache.isSafeId(it) }
    val prebufMeta = parseMetaFromRequest(
        requestJson, presetId, seed, lyricId = safeLyricId, lyricRevision = lyricRevision,
    )
    val quad = synchronized(stateLock) {
        putSegmentMetaLocked(segmentId, prebufMeta)
        fun rejectLocked(reason: String): Array<Any>? {
            val t = PrebufferTaskState(genGuard.currentPlayback(), genGuard.nextPrebuffer().second, segmentId)
            slotCoord.activePrebufferHandle?.takeIf { !it.promotedToForeground }?.cancel()
            slotCoord.clearPrebufferLocked()
            rejectedImmediately = t
            rejectedReason = reason
            return null
        }
        when (
            evaluatePrebufferAdmission(
                destroyed = destroyed.get(),
                state = slotCoord.state,
                thermalAllowed = thermalGate.canStartPrebuffer(),
                explicitlyStopped = slotCoord.explicitlyStopped || reloadDrainGate.isDraining(),
            )
        ) {
            PrebufferAdmissionResult.REJECT_DESTROYED -> return
            PrebufferAdmissionResult.REJECT_STOPPED -> {
                BellbirdPerfLog.emit {
                    "ev=prebuf_req t_ms=${BellbirdPerfLog.nowMs()}${StereoMusicPlayer.segField(segmentId)} reason=stopped"
                }
                rejectLocked("stopped")
            }
            PrebufferAdmissionResult.REJECT_ERROR -> {
                BellbirdPerfLog.emit {
                    "ev=prebuf_req t_ms=${BellbirdPerfLog.nowMs()}${StereoMusicPlayer.segField(segmentId)} reason=error"
                }
                rejectLocked("error")
            }
            PrebufferAdmissionResult.REJECT_THERMAL -> {
                BellbirdPerfLog.emit {
                    "ev=prebuf_req t_ms=${BellbirdPerfLog.nowMs()}${StereoMusicPlayer.segField(segmentId)} reason=thermal_critical"
                }
                rejectLocked("thermal_critical")
            }
            PrebufferAdmissionResult.ACCEPT -> {
                BellbirdPerfLog.emit {
                    "ev=prebuf_req t_ms=${BellbirdPerfLog.nowMs()}${StereoMusicPlayer.segField(segmentId)} reason=ok"
                }
                thermalGate.wakeAll()
                // Cancel ONLY an unpromoted prior prebuffer; a promoted handle now lives on
                // `activeForegroundHandle` with its own token/stream slots and continues draining GPU.
                slotCoord.activePrebufferHandle?.takeIf { !it.promotedToForeground }?.cancel()
                slotCoord.bufferedNext = null
                slotCoord.resetPrebufferProgressLocked()
                val (pg, bg) = withLivenessTransition(livenessTransitionSeq) {
                    genGuard.nextPrebuffer()
                }
                val t = PrebufferTaskState(pg, bg, segmentId)
                val seg = StreamingMusicSegment(
                    segmentId = segmentId,
                    presetId = presetId,
                    seed = seed,
                    estimatedDurationMs = initialEstimatedMs,
                    hasRollingReference = hasRollingRef,
                    rollingSessionId = rollingSessionId,
                )
                val h = StreamProducerHandle(
                    segment = seg,
                    tokenSlot = NativeCancelTokenSlot(EngineBridge::nativeCancel, EngineBridge::nativeCancelTokenFree),
                    streamSlot = ActiveStreamSlot(EngineBridge::nativeMusicStreamFree),
                    initialPlayGen = pg,
                    initialProducerGen = 0L,
                    initialPrebufferGen = bg,
                    prebufferTask = t,
                    isBackgroundInitial = true,
                )
                slotCoord.activePrebufferHandle = h
                if (inFlightHandles.add(h)) {
                    streamDrainTracker.enter()
                }
                slotCoord.activePrebufferTask = t
                slotCoord.prebufferInFlight = true
                slotCoord.activePrebufferSegmentId = segmentId
                arrayOf(pg, bg, t, h)
            }
        }
    }
    val rejected = rejectedImmediately
    if (rejected != null) {
        emitPrebufferCancelledOnce(rejected, rejectedReason)
        return
    }
    if (quad == null) return
    backgroundCacheProducer.cancel(reason = "superseded")
    val myPlayGen = quad[0] as Long
    val myPrebufGen = quad[1] as Long
    val task = quad[2] as PrebufferTaskState
    val handle = quad[3] as StreamProducerHandle
    val isHandleStale = {
        handle.isStale(destroyed::get, genGuard, producerGen::get, livenessTransitionSeq)
    }
    val prebufTask = TrackedStreamRunnable(
        onCleanup = {
            synchronized(stateLock) {
                if (!handle.promotedToForeground) {
                    handle.seekBuffer.release()
                }
                if (inFlightHandles.remove(handle)) {
                    streamDrainTracker.leave()
                }
            }
        },
    ) {
        val proceedCooldown = thermalGate.awaitCooldown(
            isCancelled = isHandleStale,
            shouldBypass = { handle.promotedToForeground },
        )
        var thermalRejectReason: String? = null
        var promotedAbort: Pair<Long, Long>? = null
        var syncIdle = false
        var emitCriticalOnCooldownExit = false
        val postAction = synchronized(stateLock) {
            val isStaleNow = handle.isStaleLocked(destroyed.get(), genGuard, producerGen.get())
            val promoted = handle.promotedToForeground
            if (proceedCooldown && !isStaleNow && !promoted) {
                val advice = thermalGate.currentAdvice()
                // R3 P2-1: Enforce normal-thermal gate during generating and 50%/70% thresholds during playing.
                thermalRejectReason = prebufferThermalRejectionReason(
                    allowPrebuffer = advice.allowPrebuffer,
                    levelName = advice.levelName,
                    playerState = slotCoord.state,
                    positionMs = slotCoord.positionMs,
                    durationMs = slotCoord.durationMs,
                )
            }
            val action = resolvePostCooldownAction(
                proceedCooldown = proceedCooldown,
                promotedToForeground = promoted,
                isStale = isStaleNow,
                thermalRejectReason = thermalRejectReason,
            )
            when (action) {
                PostCooldownAction.PROCEED_AS_FOREGROUND,
                PostCooldownAction.PROCEED_AS_BACKGROUND,
                -> handle.tokenSlot.reset()
                PostCooldownAction.ABORT_PROMOTED_FOREGROUND -> {
                    handle.segment.markError("MUSIC_CANCELLED")
                    promotedAbort = handle.activePlayGen to handle.activeProducerGen
                }
                PostCooldownAction.SKIP_STALE -> {
                    if (promoted) {
                        handle.segment.cancel()
                    }
                }
                PostCooldownAction.REJECT_BACKGROUND_THERMAL -> {
                    if (!proceedCooldown) {
                        val isCritical = !thermalGate.currentAdvice().allowPrebuffer
                        if (isCritical && !destroyed.get()) {
                            emitCriticalOnCooldownExit = true
                        } else {
                            if (slotCoord.activePrebufferTask === task) {
                                handle.cancel()
                                slotCoord.clearPrebufferLocked(clearBufferedNext = false)
                            }
                            syncIdle = !destroyed.get() && slotCoord.state == "idle" && genGuard.isPlaybackCurrent(myPlayGen)
                        }
                    }
                }
            }
            action
        }
        when (postAction) {
            PostCooldownAction.ABORT_PROMOTED_FOREGROUND -> {
                val abort = promotedAbort
                if (abort != null) {
                    abortPlaybackFailure(
                        myPlayGen = abort.first,
                        errorCode = "MUSIC_CANCELLED",
                        streaming = handle.segment,
                        expectedProducerGen = abort.second,
                        requireStreamingMatch = true,
                    )
                }
                return@TrackedStreamRunnable
            }
            PostCooldownAction.SKIP_STALE -> return@TrackedStreamRunnable
            PostCooldownAction.REJECT_BACKGROUND_THERMAL -> {
                if (!proceedCooldown) {
                    if (emitCriticalOnCooldownExit) {
                        emitPrebufferCancelledOnce(task, "thermal_critical")
                    } else if (syncIdle) {
                        pushState(expectedPlaybackGen = myPlayGen, forceServiceSync = true)
                    }
                } else {
                    val reason = thermalRejectReason
                    if (reason != null && !destroyed.get()) {
                        emitPrebufferCancelledOnce(task, reason)
                    }
                }
                return@TrackedStreamRunnable
            }
            PostCooldownAction.PROCEED_AS_FOREGROUND,
            PostCooldownAction.PROCEED_AS_BACKGROUND,
            -> Unit
        }
        var postPermitThermalRejectReason: String? = null

        val outcome = try {
            if (isHandleStale()) {
                NativeStreamOutcome.Aborted
            } else {
                val initAndResolved = ensureInitializedAndResolveMusicRequest(
                    rawRequestJson = requestJson,
                    ensureInitialized = { EngineBridge.ensureInitialized(appContext) },
                    isMusicActive = EngineBridge::isMusicModalityActive,
                    currentModelGeneration = { EngineBridge.currentSnapshot()?.generation ?: 0L },
                    resolveDurationMs = EngineBridge::musicResolveDurationMs,
                )
                if (initAndResolved == null) {
                    NativeStreamOutcome.Failed("MUSIC_ENGINE_NOT_READY")
                } else if (isHandleStale()) {
                    NativeStreamOutcome.Aborted
                } else {
                    val (resolved, snapshotGen) = initAndResolved
                    val durationPushGen = synchronized(stateLock) {
                        refreshHandleEstimatedDurationLocked(
                            handle = handle,
                            resolvedDurationMs = resolved.estimatedDurationMs,
                            destroyed = destroyed.get(),
                            genGuard = genGuard,
                            currentProducerGen = producerGen.get(),
                            slotCoord = slotCoord,
                        )
                    }
                    if (durationPushGen == null) {
                        NativeStreamOutcome.Aborted
                    } else {
                        if (durationPushGen > 0L) {
                            pushState(expectedPlaybackGen = durationPushGen, onlyIfGenerating = true)
                        }
                        val caps = EngineBridge.musicCapabilities()
                        val singleWindowMaxMs = if (caps?.supportsIntraSongStreaming == true) {
                            maxOf(StreamingStartGate.DEFAULT_SINGLE_WINDOW_MAX_MS, caps.maxDurationMs)
                        } else {
                            StreamingStartGate.DEFAULT_SINGLE_WINDOW_MAX_MS
                        }
                        val startGateCoord = StartGateCoordinator(
                            estimatedDurationMs = resolved.estimatedDurationMs,
                            hasRollingReference = handle.segment.hasRollingReference,
                            singleWindowMaxMs = singleWindowMaxMs,
                            streamStartMs = SystemClock.elapsedRealtime(),
                            nowMs = SystemClock::elapsedRealtime,
                            autoDetectChunk256 = true,
                            usesNpuDecoder = caps?.usesNpuDecoder == true,
                        )

                        fun dispatchPromotedOrBackgroundGate(
                            openedNow: Boolean,
                            onNpuReleasedNow: Boolean,
                            eof: Boolean,
                            stopPoller: () -> Unit,
                        ) {
                            val decision = synchronized(stateLock) {
                                slotCoord.evaluateGateEventLocked(
                                    handle = handle,
                                    openedNow = openedNow,
                                    onNpuReleasedNow = onNpuReleasedNow,
                                    eof = eof,
                                )
                            }
                            when (decision.kind) {
                                DualSlotPlaybackCoordinator.GateDispatchKind.LAUNCH_FOREGROUND ->
                                    launchEagerPromotedForeground(handle, stopPoller)
                                DualSlotPlaybackCoordinator.GateDispatchKind.READY_IN_BG -> {
                                    stopPoller()
                                    pushState(
                                        expectedPlaybackGen = myPlayGen,
                                        expectedPrebufferGen = myPrebufGen,
                                    )
                                }
                                DualSlotPlaybackCoordinator.GateDispatchKind.PUSH_FG_NPU_RELEASED ->
                                    pushState(expectedPlaybackGen = decision.fgPlayGen)
                                DualSlotPlaybackCoordinator.GateDispatchKind.NONE -> Unit
                            }
                        }
                        runNativeMusicStream(
                            requestJson = resolved.requestJson,
                            expectedSnapshotGen = snapshotGen,
                            tokenSlot = handle.tokenSlot,
                            streamSlot = handle.streamSlot,
                            emitProgress = false,
                            expectedPlaybackGen = null,
                            requireGeneratingForProgress = false,
                            isBackgroundPrebuffer = true,
                            preOpenThermalReject = {
                                // R4 P2-2 + F12 P0: Re-check critical thermal unconditionally even if promoted to foreground.
                                synchronized(stateLock) {
                                    val advice = thermalGate.currentAdvice()
                                    val promoted = handle.promotedToForeground
                                    evaluatePreOpenThermalReject(
                                        isStale = handle.isStaleLocked(destroyed.get(), genGuard, producerGen.get()),
                                        promotedToForeground = promoted,
                                        allowPrebuffer = advice.allowPrebuffer,
                                        levelName = advice.levelName,
                                        playerState = slotCoord.state,
                                        positionMs = slotCoord.positionMs,
                                        durationMs = slotCoord.durationMs,
                                    )?.also { if (!promoted) postPermitThermalRejectReason = it }
                                }
                            },
                            prebufferHeartbeat = { hbStage, hbCur, hbTot ->
                                val decision = synchronized(stateLock) {
                                    slotCoord.applyPrebufferHeartbeatLocked(handle, hbStage, hbCur, hbTot)
                                }
                                when (decision.kind) {
                                    DualSlotPlaybackCoordinator.HeartbeatDispatchKind.PUSH_BG -> pushState(
                                        expectedPlaybackGen = myPlayGen,
                                        expectedPrebufferGen = myPrebufGen,
                                    )
                                    DualSlotPlaybackCoordinator.HeartbeatDispatchKind.PUSH_FG -> pushState(
                                        expectedPlaybackGen = decision.fgPlayGen,
                                        onlyIfGenerating = true,
                                    )
                                    DualSlotPlaybackCoordinator.HeartbeatDispatchKind.NONE -> Unit
                                }
                            },
                            isStale = isHandleStale,
                            onNpuActive = startGateCoord::onNpuActive,
                            onDecoderChunkMode = startGateCoord::onDecoderChunkMode,
                            onProgressSample = startGateCoord::onProgress,
                            onNpuReleased = { stopPoller ->
                                handle.npuReleased = true
                                val openedNow = if (!handle.promotedToForeground || handle.awaitingForegroundStart) {
                                    startGateCoord.onNpuReleased(
                                        npuReleased = handle.npuReleased,
                                        onOpened = {
                                            handle.startGateOpened = true
                                            BellbirdPerfLog.emit {
                                                "ev=play_state t_ms=${BellbirdPerfLog.nowMs()} state=gate_open role=bg${StereoMusicPlayer.segField(handle.segment.segmentId)} gap_ms=-1 buf_ms=${handle.segment.appendedDurationMs}"
                                            }
                                        },
                                    )
                                } else {
                                    false
                                }
                                dispatchPromotedOrBackgroundGate(
                                    openedNow = openedNow,
                                    onNpuReleasedNow = true,
                                    eof = false,
                                    stopPoller = stopPoller,
                                )
                            },
                            onChunk = { tmp, n, readStartMs, readEndMs, eof, stopPoller ->
                                val wasFirstChunk = !handle.segment.hasFirstChunk && n > 0
                                handle.segment.append(tmp, 0, n)
                                var wakeReplay = false
                                synchronized(stateLock) {
                                    if (handle.isStaleLocked(destroyed.get(), genGuard, producerGen.get())) {
                                        // Late producer from a superseded/cancelled generation — drop write.
                                    } else if (handle.promotedToForeground &&
                                        activeSeekBuffer.activeSegmentId() == handle.segment.segmentId
                                    ) {
                                        appendToSeekBufferLocked(
                                            expectedPlayGen = handle.activePlayGen,
                                            segmentId = handle.segment.segmentId,
                                            data = tmp,
                                            offset = 0,
                                            length = n,
                                        )
                                        wakeReplay = true
                                    } else if (!handle.seekBuffer.isClosedOrTransferred()) {
                                        handle.seekBuffer.append(tmp, 0, n)
                                    }
                                }
                                if (wakeReplay) handle.segment.wake()
                                val appendedMs = handle.segment.appendedDurationMs
                                if (wasFirstChunk) {
                                    BellbirdPerfLog.emit {
                                        "ev=play_state t_ms=${BellbirdPerfLog.nowMs()} state=first_chunk role=bg${StereoMusicPlayer.segField(handle.segment.segmentId)} gap_ms=-1 buf_ms=$appendedMs"
                                    }
                                }
                                if (!handle.promotedToForeground || handle.awaitingForegroundStart) {
                                    val openedNow = if (!eof || handle.awaitingForegroundStart) {
                                        startGateCoord.onChunk(
                                            readStartMs = readStartMs,
                                            readEndMs = readEndMs,
                                            appendedTotalMs = appendedMs,
                                            eof = eof,
                                            npuReleased = handle.npuReleased,
                                            onOpened = {
                                                handle.startGateOpened = true
                                                BellbirdPerfLog.emit {
                                                    "ev=play_state t_ms=${BellbirdPerfLog.nowMs()} state=gate_open role=bg${StereoMusicPlayer.segField(handle.segment.segmentId)} gap_ms=-1 buf_ms=$appendedMs"
                                                }
                                            },
                                        )
                                    } else {
                                        startGateCoord.recordChunk(
                                            readStartMs = readStartMs,
                                            readEndMs = readEndMs,
                                            appendedTotalMs = appendedMs,
                                        )
                                        false
                                    }
                                    dispatchPromotedOrBackgroundGate(
                                        openedNow = openedNow,
                                        onNpuReleasedNow = false,
                                        eof = eof,
                                        stopPoller = stopPoller,
                                    )
                                } else {
                                    startGateCoord.recordChunk(
                                        readStartMs = readStartMs,
                                        readEndMs = readEndMs,
                                        appendedTotalMs = appendedMs,
                                    )
                                }
                            },
                        )
                    }
                }
            }
        } catch (t: Throwable) {
            NativeStreamOutcome.Failed("MUSIC_PRODUCER_FAILED:${t::class.simpleName ?: "Throwable"}")
        }

        when (outcome) {
            NativeStreamOutcome.Completed -> {
                var promotedEofPlayGen: Long? = null
                var launchPromotedOnEof = false
                var abortPromotedEmpty: Pair<Long, Long>? = null
                var committedBuffered = false
                var blockedByCritical = false
                var emptyBuffered = false
                var promotedCompletedSnap: Triple<String, ByteArray, TrackMetaSnapshot>? = null
                var promotedCompletedCursor = StreamEofCacheCursor(positionMs = 0L, updateCursor = false)
                synchronized(stateLock) {
                    if (handle.promotedToForeground) {
                        // Promoted stream reached EOF: wake consumer via markEof(), never commit into bufferedNext.
                        handle.segment.markEof()
                        if (!handle.isStaleLocked(destroyed.get(), genGuard, producerGen.get())) {
                            if (slotCoord.activeSegmentId == handle.segment.segmentId) {
                                slotCoord.durationMs = handle.segment.exactDurationMs
                            }
                            activeSeekBuffer.markCompleteForGeneration(
                                playGen = handle.activePlayGen,
                                currentPlayGen = genGuard.currentPlayback(),
                                segmentId = handle.segment.segmentId,
                            )
                            refreshPeaksLocked(handle.activePlayGen, handle.segment.segmentId)
                            val snapMeta = segmentMetaById[handle.segment.segmentId]
                            if (snapMeta != null) {
                                val snapBytes = if (activeSeekBuffer.activeSegmentId() == handle.segment.segmentId) {
                                    activeSeekBuffer.snapshotBytesForSegment(handle.segment.segmentId)
                                } else {
                                    handle.seekBuffer.snapshotBytes()
                                }
                                if (snapBytes.size >= StereoCrossfadeMixer.FRAME_BYTES) {
                                    promotedCompletedSnap = Triple(handle.segment.segmentId, snapBytes, snapMeta)
                                    promotedCompletedCursor = resolveStreamEofCacheCursor(
                                        activeSegmentId = slotCoord.activeSegmentId,
                                        streamSegmentId = handle.segment.segmentId,
                                        currentPositionMs = slotCoord.positionMs,
                                    )
                                }
                            }
                            if (handle.awaitingForegroundStart) {
                                if (slotCoord.tryClaimEagerForegroundStartLocked(
                                        handle = handle,
                                        useExactDuration = true,
                                        requireFirstChunk = true,
                                    )
                                ) {
                                    launchPromotedOnEof = true
                                } else if (!handle.segment.hasFirstChunk) {
                                    abortPromotedEmpty = handle.activePlayGen to handle.activeProducerGen
                                }
                            } else {
                                promotedEofPlayGen = handle.activePlayGen
                            }
                        }
                    } else if (MusicServiceSnapshotPolicy.canCommitPrebuffer(
                            isPrebufferCurrent = genGuard.isPrebufferCurrent(myPlayGen, myPrebufGen),
                            taskAlreadyNotified = task.notified.get(),
                            allowPrebuffer = true,
                            destroyed = destroyed.get(),
                        )
                    ) {
                        if (!thermalGate.canStartPrebuffer()) {
                            handle.seekBuffer.release()
                            handle.cancel()
                            slotCoord.clearPrebufferLocked()
                            blockedByCritical = true
                        } else {
                            // Fast path: drain full PCM into BufferedMusicSegment for Wave 4 transitions.
                            val pcm = handle.segment.drainAllBytes()
                            handle.seekBuffer.release()
                            slotCoord.clearPrebufferLocked(clearBufferedNext = false)
                            handle.segment.cancel()
                            if (pcm.size >= StereoCrossfadeMixer.FRAME_BYTES) {
                                slotCoord.bufferedNext = BufferedMusicSegment(
                                    segmentId = segmentId,
                                    presetId = presetId,
                                    seed = seed,
                                    pcm = pcm,
                                    hasRollingReference = hasRollingRef,
                                    rollingSessionId = rollingSessionId,
                                )
                                // Fresh won the race: release any redundant staged replay copy
                                // while preserving any unpublished Replay handoff identity.
                                slotCoord.clearStagedReplayLocked(clearHandoff = false)
                                committedBuffered = true
                            } else {
                                emptyBuffered = true
                            }
                        }
                    } else {
                        handle.seekBuffer.release()
                        handle.segment.cancel()
                    }
                }
                promotedCompletedSnap?.let { _ ->
                    // Promoted streams archive solely on playTrackLoop exit using actual
                    // AudioTrack-written frames + complete-generation gate.
                }
                when {
                    launchPromotedOnEof -> launchEagerPromotedForeground(handle, stopPoller = {})
                    abortPromotedEmpty != null -> {
                        val (pg, prg) = abortPromotedEmpty
                        abortPlaybackFailure(
                            myPlayGen = pg,
                            errorCode = "EMPTY_AUDIO",
                            streaming = handle.segment,
                            expectedProducerGen = prg,
                            requireStreamingMatch = true,
                        )
                    }
                    promotedEofPlayGen != null -> pushState(expectedPlaybackGen = promotedEofPlayGen)
                    blockedByCritical -> emitPrebufferCancelledOnce(task, "thermal_critical")
                    emptyBuffered -> emitPrebufferCancelledOnce(task, "error")
                    committedBuffered -> pushState(expectedPlaybackGen = myPlayGen)
                }
            }
            is NativeStreamOutcome.Failed -> {
                var promotedInfo: Triple<Long, Long, String>? = null
                var cancelReason: String? = null
                synchronized(stateLock) {
                    if (handle.promotedToForeground) {
                        val fgCode = if (outcome.errorCode == "thermal_critical") "THERMAL_CRITICAL" else outcome.errorCode
                        handle.segment.markError(fgCode)
                        promotedInfo = Triple(handle.activePlayGen, handle.activeProducerGen, fgCode)
                    } else {
                        cancelReason = slotCoord.handleUnpromotedPrebufferCancelLocked(
                            handle = handle,
                            myPlayGen = myPlayGen,
                            myPrebufGen = myPrebufGen,
                            postPermitThermalRejectReason = postPermitThermalRejectReason,
                        )
                    }
                }
                val info = promotedInfo
                if (info != null) {
                    abortPlaybackFailure(
                        myPlayGen = info.first,
                        errorCode = info.third,
                        streaming = handle.segment,
                        expectedProducerGen = info.second,
                        requireStreamingMatch = true,
                    )
                } else if (cancelReason != null) {
                    emitPrebufferCancelledOnce(task, cancelReason)
                }
            }
            NativeStreamOutcome.Aborted -> {
                val cancelReason = synchronized(stateLock) {
                    if (handle.promotedToForeground) {
                        handle.segment.cancel()
                        null
                    } else {
                        slotCoord.handleUnpromotedPrebufferCancelLocked(
                            handle = handle,
                            myPlayGen = myPlayGen,
                            myPrebufGen = myPrebufGen,
                            postPermitThermalRejectReason = postPermitThermalRejectReason,
                        )
                    }
                }
                if (cancelReason != null) {
                    emitPrebufferCancelledOnce(task, cancelReason)
                }
            }
        }
    }
    val submitted = submitTaskSafe(prebufferExecutor, prebufTask)
    if (!submitted) {
        prebufTask.cancelBeforeStart()
        val shouldEmitReject = synchronized(stateLock) {
            if (slotCoord.activePrebufferTask === task) {
                handle.cancel()
                slotCoord.clearPrebufferLocked()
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

/**
 * Unified native music stream orchestration shared by foreground streaming and background prebuffer.
 * Allocates PCM transfer buffers BEFORE creating the native cancel token so OOM never leaks a token,
 * and tears down poller -> stream -> cancel token strictly before releasing the NPU permit.
 */
private fun StereoMusicPlayer.runNativeMusicStream(
    requestJson: String,
    expectedSnapshotGen: Long,
    tokenSlot: NativeCancelTokenSlot,
    streamSlot: ActiveStreamSlot,
    emitProgress: Boolean,
    expectedPlaybackGen: Long?,
    expectedProducerGen: Long? = null,
    requireGeneratingForProgress: Boolean,
    isBackgroundPrebuffer: Boolean = false,
    preOpenThermalReject: (() -> String?)? = null,
    prebufferHeartbeat: ((stage: String, cur: Long, tot: Long) -> Unit)? = null,
    isStale: () -> Boolean,
    onNpuActive: ((Long) -> Unit)? = null,
    onDecoderChunkMode: ((Boolean) -> Unit)? = null,
    onProgressSample: ((stageCode: Long, stageCurrent: Long, nowMs: Long, stageTotal: Long) -> Unit)? = null,
    onNpuReleased: ((stopPoller: () -> Unit) -> Unit)? = null,
    onChunk: (tmp: ByteArray, length: Int, readStartMs: Long, readEndMs: Long, eof: Boolean, stopPoller: () -> Unit) -> Unit,
    onEof: (readStartMs: Long, readEndMs: Long, stopPoller: () -> Unit) -> Unit = { _, _, _ -> },
    onError: (errorCode: String) -> Unit = {},
): NativeStreamOutcome {
    val snapshotGen = expectedSnapshotGen
    // R3 P1-2: Wait for this player's own cancelled prebuffer to finish unwinding native open/init
    // so user skips (or a replacement prebuffer) never trip the 1,500 ms external-caller NPU_BUSY timeout.
    // Distinguish internal handoff timeout ("PREBUFFER_HANDOFF_TIMEOUT") from external "NPU_BUSY".
    val handoffError = runAfterPrebufferHandoff(
        handoff = prebufferNpuHandoff,
        isStale = isStale,
        onStale = { return NativeStreamOutcome.Aborted },
        onHandoffTimeout = { err ->
            onError(err)
            err
        },
        block = { null },
    )
    if (handoffError != null) {
        return NativeStreamOutcome.Failed(handoffError)
    }
    var timedOut = false
    val npuReleaseSignal = NpuReleaseSignal(EngineBridge.MUSIC_FLAG_NPU_RELEASED)
    val handoffHold = ScopedPrebufferHandoffHold(prebufferNpuHandoff, enabled = isBackgroundPrebuffer)
    val result = try {
        PlaybackAdmission.npu.withReleasablePermit(
            enabled = EngineBridge.isHtpActiveIfInitialized(),
            cancelled = isStale,
            onTimeout = {
                timedOut = true
                onError("NPU_BUSY")
            },
        ) { releaseEarly ->
            handoffHold.acquire()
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
            handoffHold.releaseIfAcquired()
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
            val nativeRequestJson = withIsBackgroundFlag(requestJson, isBackground = isBackgroundPrebuffer)
            val streamPtr = EngineBridge.openMusicStream(
                requestJson = nativeRequestJson,
                cancelTokenPtr = cancelPtr,
                outStatus = statusOut,
                expectedGeneration = snapshotGen,
            )
            if (streamPtr == 0L || statusOut[0] != EngineBridge.STATUS_OK) {
                val err = "MUSIC_OPEN_FAILED:${statusOut[0]}"
                onError(err)
                return@withReleasablePermit NativeStreamOutcome.Failed(err)
            }
            // Publish immediately before any allocation or logging so cancellation/cleanup never leaks streamPtr.
            streamSlot.publish(streamPtr)
            val streamOpenMs = SystemClock.elapsedRealtime()
            val lastLoggedStage = java.util.concurrent.atomic.AtomicReference("")
            val streamRole = if (isBackgroundPrebuffer) "bg" else "fg"
            Log.i("BellbirdMusic", "stream_open role=$streamRole")
            val handleNpuReleasedWithLog: () -> Unit = {
                val elapsed = SystemClock.elapsedRealtime() - streamOpenMs
                Log.i("BellbirdMusic", "npu_early_release role=$streamRole elapsed_ms=$elapsed")
                handleNpuReleased()
            }
            if (emitProgress || prebufferHeartbeat != null) {
                val pollProg = LongArray(5)
                val intervalMs = if (emitProgress) 200L else 500L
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
                                            Log.i(
                                                "BellbirdMusic",
                                                "stage=$pollStage role=$streamRole elapsed_ms=$elapsed cur=$pollCur tot=$pollTot",
                                            )
                                        }
                                        onDecoderChunkMode?.invoke((pollFlags and EngineBridge.MUSIC_FLAG_DECODER_256) != 0L)
                                        onProgressSample?.invoke(pollProg[0], pollProg[1], pollSampleMs, pollProg[2])
                                        if (isLmActiveProgress(pollProg[0], pollProg[1])) {
                                            onNpuActive?.invoke(pollSampleMs)
                                        }
                                        if (!npuReleaseSignal.isSignaled) {
                                            npuReleaseSignal.checkFlags(pollFlags, handleNpuReleasedWithLog)
                                        }
                                        if (emitProgress) {
                                            // R2 P2-2: Never overwrite stage/state once playback starts.
                                            // R3 P1-1: Re-verify playbackGen under stateLock before mutating progress or pushing.
                                            val stillCurrent = synchronized(stateLock) {
                                                if (destroyed.get() ||
                                                    progressStopped.get() ||
                                                    (requireGeneratingForProgress && slotCoord.state != "generating") ||
                                                    (expectedPlaybackGen != null && !genGuard.isPlaybackCurrent(expectedPlaybackGen)) ||
                                                    (expectedProducerGen != null && producerGen.get() != expectedProducerGen)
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
                                        } else {
                                            prebufferHeartbeat?.invoke(pollStage, pollCur, pollTot)
                                        }
                                    }
                                }
                            }, 0L, intervalMs, TimeUnit.MILLISECONDS)
                        } catch (_: RejectedExecutionException) {
                            null
                        }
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
            Log.i("BellbirdMusic", "stream_end role=$streamRole elapsed_ms=$totalElapsedMs outcome=${loopOutcome.javaClass.simpleName}")
            when (loopOutcome) {
                MusicStreamLoopResult.Completed -> NativeStreamOutcome.Completed
                MusicStreamLoopResult.Aborted -> NativeStreamOutcome.Aborted
                is MusicStreamLoopResult.Failed -> NativeStreamOutcome.Failed(loopOutcome.errorCode)
            }
        } finally {
            // Stop periodic poller and detach/free stream BEFORE freeing cancel token,
            // using nested finally blocks so a throw during stream cleanup still frees token.
            cleanupMusicStreamSlots(
                cancelPoller = { poller?.cancel(false) },
                streamSlot = streamSlot,
                tokenSlot = tokenSlot,
                tokenLock = stateLock,
            )
        }
    }
    } finally {
        handoffHold.releaseIfAcquired()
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
    val singleWindowMaxMs = if (caps?.supportsIntraSongStreaming == true) {
        maxOf(StreamingStartGate.DEFAULT_SINGLE_WINDOW_MAX_MS, caps.maxDurationMs)
    } else {
        StreamingStartGate.DEFAULT_SINGLE_WINDOW_MAX_MS
    }
    val startGateCoord = StartGateCoordinator(
        estimatedDurationMs = resolved.estimatedDurationMs,
        hasRollingReference = seg.hasRollingReference,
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
                handle.startGateOpened = true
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
        emitProgress = true,
        expectedPlaybackGen = expectedPlaybackGen,
        expectedProducerGen = expectedProducerGen,
        requireGeneratingForProgress = true,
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
                    handle.startGateOpened = true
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
            // Wake replay consumers strictly after activeSeekBuffer reflects the appended chunk.
            seg.wake()
            maybeTriggerStart(readStartMs, readEndMs, eof, stopPoller)
        },
        onEof = { readStartMs, readEndMs, stopPoller ->
            maybeTriggerStart(readStartMs, readEndMs, true, stopPoller)
        },
    )
    return (outcome as? NativeStreamOutcome.Failed)?.errorCode
}
