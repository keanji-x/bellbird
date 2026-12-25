package io.bellbird.tts.music

import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioTrack
import android.os.SystemClock
import android.util.Log
import io.bellbird.tts.diagnostics.BellbirdPerfLog

internal fun StereoMusicPlayer.launchEagerPromotedForeground(
    handle: StreamProducerHandle,
    stopPoller: () -> Unit,
) {
    stopPoller()
    val gapMs = consumeForegroundEofGapMs()
    val segPart = StereoMusicPlayer.segField(handle.segment.segmentId)
    if (gapMs >= 0L) {
        Log.i("BellbirdMusic", "handoff_gap_ms seg=${handle.segment.segmentId} gap_ms=$gapMs")
        BellbirdPerfLog.emit {
            "ev=play_state t_ms=${BellbirdPerfLog.nowMs()} state=gap role=fg$segPart gap_ms=$gapMs buf_ms=${handle.segment.appendedDurationMs}"
        }
    }
    BellbirdPerfLog.emit {
        "ev=play_state t_ms=${BellbirdPerfLog.nowMs()} state=promote role=fg$segPart gap_ms=$gapMs buf_ms=${handle.segment.appendedDurationMs}"
    }
    pushState(expectedPlaybackGen = handle.activePlayGen, forceServiceSync = true)
    if (!submitSafe(playExecutor) { launchTrackLoop(ActivePlayItem.Streaming(handle), handle.activePlayGen) }) {
        synchronized(stateLock) {
            if (genGuard.isPlaybackCurrent(handle.activePlayGen) &&
                slotCoord.activeForegroundHandle === handle
            ) {
                slotCoord.activeForegroundHandle = null
            }
        }
        handle.cancel()
    }
}

private fun StereoMusicPlayer.handleEagerPromotedExit(track: AudioTrack, eager: StreamProducerHandle) {
    runCatching { track.stop() }
    Log.i(
        "BellbirdMusic",
        "promote_buffering seg=${eager.segment.segmentId} npu_released=${eager.npuReleased} gate_opened=${eager.startGateOpened}",
    )
    BellbirdPerfLog.emit {
        "ev=play_state t_ms=${BellbirdPerfLog.nowMs()} state=promote role=bg${StereoMusicPlayer.segField(eager.segment.segmentId)} gap_ms=-1 buf_ms=${eager.segment.appendedDurationMs}"
    }
    val launchNow = synchronized(stateLock) {
        slotCoord.tryClaimEagerForegroundStartLocked(
            handle = eager,
            useExactDuration = false,
            requireFirstChunk = false,
        )
    }
    if (launchNow) {
        launchEagerPromotedForeground(eager, stopPoller = {})
    } else {
        pushState(expectedPlaybackGen = eager.activePlayGen, forceServiceSync = true)
    }
}

/** P1-6 / R2 P1-4 / R3 P1-1: Atomically verify playback generation, optional producer generation,
 *  and optional streaming segment identity under `stateLock` before transitioning to `error`
 *  and cancelling tokens/prebuffers so late A producers can never abort B or C. */
internal fun StereoMusicPlayer.abortPlaybackFailure(
    myPlayGen: Long,
    errorCode: String,
    streaming: StreamingMusicSegment? = null,
    expectedProducerGen: Long? = null,
    requireStreamingMatch: Boolean = false,
) {
    val result = synchronized(stateLock) {
        slotCoord.abortPlaybackFailureLocked(
            myPlayGen = myPlayGen,
            errorCode = errorCode,
            streaming = streaming,
            expectedProducerGen = expectedProducerGen,
            requireStreamingMatch = requireStreamingMatch,
            onMarkExtraHandlesCancelled = {
                for (h in inFlightHandles) h.markCancelled()
            },
            onCancelExtraHandles = {
                for (h in inFlightHandles) h.cancel()
                prebufferNpuHandoff.wakeAll()
            },
        )
    } ?: return
    val cancelledPrebuf = result.cancelledTask
    if (cancelledPrebuf != null) {
        emitPrebufferCancelledOnce(cancelledPrebuf, "playback_error", expectedGenOverride = result.errorGen)
    }
    pushState(expectedPlaybackGen = result.errorGen, forceServiceSync = true)
}

private fun StereoMusicPlayer.flushSeekTrack(track: AudioTrack, myPlayGen: Long) {
    synchronized(stateLock) {
        if (destroyed.get() || !genGuard.isPlaybackCurrent(myPlayGen) || currentTrack !== track) {
            return
        }
        runCatching {
            flushAudioTrackSafely(
                isPlaying = { track.playState == AudioTrack.PLAYSTATE_PLAYING },
                pause = { track.pause() },
                flush = { track.flush() },
                play = {
                    if (!pauseSignal.paused && slotCoord.state == "playing") {
                        track.play()
                    }
                },
            )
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

internal data class RollingHandoffCommit(
    val fromRollingSessionId: String,
    val toRollingSessionId: String,
    val toHasRollingReference: Boolean,
    val fromDurationMs: Long,
    val overlapMs: Long,
)

internal sealed class ActivePlayItem {
    data class Buffered(
        val seg: BufferedMusicSegment,
        val offset: Int,
        val isPrebuffered: Boolean,
        val pendingRolling: RollingHandoffCommit? = null,
    ) : ActivePlayItem()

    data class Streaming(
        val handle: StreamProducerHandle,
        val applyHeadFadeIn: Boolean = false,
        val initialPlayedBytes: Long = 0L,
        val pendingRolling: RollingHandoffCommit? = null,
    ) : ActivePlayItem()
}

internal fun StereoMusicPlayer.launchTrackLoop(initialItem: ActivePlayItem, myPlayGen: Long) {
    if (!genGuard.isPlaybackCurrent(myPlayGen)) return
    val streamingSeg = (initialItem as? ActivePlayItem.Streaming)?.handle?.segment
    val track = runCatching { openTrack() }.getOrElse {
        abortPlaybackFailure(myPlayGen, "AUDIO_TRACK_FAILED", streamingSeg)
        return
    }
    val registered = synchronized(stateLock) {
        if (genGuard.isPlaybackCurrent(myPlayGen)) {
            currentTrack = track
            activePlayLoop.set(true)
            slotCoord.playLoopExiting = false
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
        playTrackLoop(
            track = track,
            initialItem = initialItem,
            myPlayGen = myPlayGen,
            startTrackInitially = true,
        )
    } finally {
        synchronized(stateLock) {
            if (currentTrack === track) {
                currentTrack = null
                activePlayLoop.set(false)
                slotCoord.playLoopExiting = false
            }
        }
        // Sole owner releases AudioTrack exactly once.
        runCatching { track.stop() }
        runCatching { track.release() }
    }
}

/** Caller must hold `stateLock`. */
private fun StereoMusicPlayer.attachTrackItemLocked(
    track: AudioTrack,
    myPlayGen: Long,
    shouldStartTrack: Boolean,
    onPublish: (String) -> Unit,
): Boolean {
    val decision = if (shouldStartTrack) {
        beginInitialTrackLocked(
            isPlaybackCurrent = genGuard.isPlaybackCurrent(myPlayGen),
            isSameTrack = currentTrack === track,
            isDestroyed = destroyed.get(),
            isPaused = pauseSignal.paused,
            currentState = slotCoord.state,
            onPublish = onPublish,
            onPlay = { runCatching { track.play() } },
        )
    } else {
        reuseTrackHandoffLocked(
            isPlaybackCurrent = genGuard.isPlaybackCurrent(myPlayGen),
            isSameTrack = currentTrack === track,
            isDestroyed = destroyed.get(),
            isPaused = pauseSignal.paused,
            currentState = slotCoord.state,
            onPublish = onPublish,
            onPauseTrack = { runCatching { track.pause() } },
        )
    }
    return decision.isCurrent
}

private fun StereoMusicPlayer.handOffToBuffered(
    handle: StreamProducerHandle,
    myPlayGen: Long,
    nextSeg: BufferedMusicSegment,
    nextOffset: Int,
    fromDurationMs: Long = handle.segment.exactDurationMs,
    overlapMs: Long = 0L,
): ActivePlayItem? {
    val stillLive = synchronized(stateLock) {
        if (!genGuard.isPlaybackCurrent(myPlayGen)) {
            false
        } else {
            slotCoord.retireForegroundHandleLocked(handle)
            true
        }
    }
    return if (stillLive) {
        handle.segment.cancel()
        ActivePlayItem.Buffered(
            nextSeg,
            nextOffset,
            isPrebuffered = true,
            pendingRolling = RollingHandoffCommit(
                fromRollingSessionId = handle.segment.rollingSessionId,
                toRollingSessionId = nextSeg.rollingSessionId,
                toHasRollingReference = nextSeg.hasRollingReference,
                fromDurationMs = fromDurationMs,
                overlapMs = overlapMs,
            ),
        )
    } else {
        null
    }
}

private fun StereoMusicPlayer.handOffToStreaming(
    oldHandle: StreamProducerHandle,
    myPlayGen: Long,
    newHandle: StreamProducerHandle,
    applyHeadFadeIn: Boolean = false,
    initialPlayedBytes: Long = 0L,
    fromDurationMs: Long = oldHandle.segment.exactDurationMs,
    overlapMs: Long = 0L,
): ActivePlayItem? {
    val stillLive = synchronized(stateLock) {
        if (!genGuard.isPlaybackCurrent(myPlayGen)) {
            false
        } else {
            if (slotCoord.activeForegroundHandle === oldHandle) {
                slotCoord.activeForegroundHandle = null
            }
            true
        }
    }
    if (!stillLive) return null
    if (newHandle !== oldHandle) {
        oldHandle.retire()
        oldHandle.segment.cancel()
    }
    return ActivePlayItem.Streaming(
        newHandle,
        applyHeadFadeIn = applyHeadFadeIn,
        initialPlayedBytes = initialPlayedBytes,
        pendingRolling = RollingHandoffCommit(
            fromRollingSessionId = oldHandle.segment.rollingSessionId,
            toRollingSessionId = newHandle.segment.rollingSessionId,
            toHasRollingReference = newHandle.segment.hasRollingReference,
            fromDurationMs = fromDurationMs,
            overlapMs = overlapMs,
        ),
    )
}

private fun StereoMusicPlayer.startCrossfadeIfAllowed(track: AudioTrack, myPlayGen: Long) {
    // R3 P2-1: Serialize track.play() inside stateLock against concurrent pause()/stop().
    startCrossfadeTrackIfAllowed(
        lock = stateLock,
        canStart = {
            if (genGuard.isPlaybackCurrent(myPlayGen)) {
                slotCoord.transitionInProgress = true
            }
            canTransitionCrossfadeToPlaying(
                isPlaybackCurrent = genGuard.isPlaybackCurrent(myPlayGen),
                isSameTrack = currentTrack === track,
                isDestroyed = destroyed.get(),
                isPaused = pauseSignal.paused,
                currentState = slotCoord.state,
            )
        },
        onStart = {
            slotCoord.state = "playing"
            runCatching { track.play() }
        },
    )
}

private fun StereoMusicPlayer.playTrackLoop(
    track: AudioTrack,
    initialItem: ActivePlayItem,
    myPlayGen: Long,
    startTrackInitially: Boolean,
) {
    val stepBytes = StereoCrossfadeMixer.SAMPLE_RATE / 50 * StereoCrossfadeMixer.FRAME_BYTES // 20 ms
    val loopCrossfadeBytes = maxOf(
        StereoCrossfadeMixer.ALBUM_TAIL_FADE_BYTES,
        StereoCrossfadeMixer.HARMONIC_SOFT_BLEND_BYTES,
    )
    var writeFailed = false
    var current: ActivePlayItem? = initialItem
    var needInitialPlay = startTrackInitially
    while (current != null && genGuard.isPlaybackCurrent(myPlayGen) && !writeFailed) {
        val shouldStartTrack = needInitialPlay
        needInitialPlay = false
        when (val item = current) {
            is ActivePlayItem.Streaming -> {
                val handle = item.handle
                val streaming = handle.segment
                val stillCurrent = synchronized(stateLock) {
                    if (!genGuard.isPlaybackCurrent(myPlayGen)) {
                        false
                    } else {
                        if (activeSeekBuffer.activeSegmentId() != streaming.segmentId) {
                            if (handle.promotedToForeground) {
                                adoptSeekBufferLocked(myPlayGen, handle)
                            } else {
                                resetSeekBufferLocked(myPlayGen, streaming.segmentId)
                            }
                        }
                        attachTrackItemLocked(track, myPlayGen, shouldStartTrack) { nextState ->
                            item.pendingRolling?.let { commit ->
                                slotCoord.commitRollingHandoffIfCurrentLocked(
                                    expectedPlayGen = myPlayGen,
                                    fromRollingSessionId = commit.fromRollingSessionId,
                                    toRollingSessionId = commit.toRollingSessionId,
                                    toHasRollingReference = commit.toHasRollingReference,
                                    fromDurationMs = commit.fromDurationMs,
                                    overlapMs = commit.overlapMs,
                                )
                            }
                            slotCoord.transitionInProgress = false
                            if (!shouldStartTrack) {
                                slotCoord.lastHandoffCompletedAtMs = SystemClock.elapsedRealtime()
                            }
                            slotCoord.launchingBufferedNext = false
                            slotCoord.promotedBuffering = false
                            slotCoord.npuReleased = handle.npuReleased
                            val isSameActiveTrack = slotCoord.activeSegmentId == streaming.segmentId
                            slotCoord.activeSegmentId = streaming.segmentId
                            slotCoord.activePresetId = streaming.presetId
                            slotCoord.activeSeed = streaming.seed
                            slotCoord.markActiveTrackMetaLocked(
                                source = "fresh",
                                continuousRadio = true,
                                incrementInstance = !isSameActiveTrack,
                            )
                            slotCoord.durationMs = streaming.exactDurationMs
                            slotCoord.positionMs = bytesToDurationMs(item.initialPlayedBytes)
                            slotCoord.state = nextState
                            slotCoord.stage = "done"
                        }
                    }
                }
                if (!stillCurrent) {
                    synchronized(stateLock) {
                        if (slotCoord.activeForegroundHandle === handle) {
                            slotCoord.activeForegroundHandle = null
                        }
                    }
                    return
                }
                var maxStreamPlayedMs = bytesToDurationMs(item.initialPlayedBytes)
                pushState(expectedPlaybackGen = myPlayGen)
                BellbirdPerfLog.emit {
                    "ev=play_state t_ms=${BellbirdPerfLog.nowMs()} state=start role=fg${StereoMusicPlayer.segField(streaming.segmentId)} gap_ms=-1 buf_ms=${streaming.appendedDurationMs}"
                }
                var lastEmitMs = 0L
                var lastUnderruns = if (BellbirdPerfLog.isEnabled()) {
                    runCatching { track.underrunCount }.getOrDefault(0)
                } else {
                    -1
                }
                val recordRawInRolling: (ByteArray, Int, Int) -> Unit = { data, off, len ->
                    synchronized(stateLock) {
                        if (!destroyed.get() && genGuard.isPlaybackCurrent(myPlayGen)) {
                            rolling.append(data, off, len)
                        }
                    }
                }
                val headFadeIn = StatefulHeadFadeIn(
                    totalFadeFrames = StereoCrossfadeMixer.ALBUM_HEAD_FADE_FRAMES,
                    initialCursor = if (item.applyHeadFadeIn) 0 else StereoCrossfadeMixer.ALBUM_HEAD_FADE_FRAMES,
                )
                var actualStreamListenedBytes = 0L
                var streamingArchived = false
                fun tryArchiveStreamingFresh(actualListenedMs: Long) {
                    if (streamingArchived ||
                        !streaming.isEof() ||
                        streaming.isCancelled() ||
                        streaming.isError() ||
                        MusicSessionCache.isProbeSegmentId(streaming.segmentId) ||
                        !genGuard.isPlaybackCurrent(myPlayGen)
                    ) {
                        return
                    }
                    if (!MusicSessionCache.meetsCacheListenGate(
                            playedMs = actualListenedMs,
                            durationMs = streaming.exactDurationMs,
                            minDurationMs = MusicSessionCache.MIN_CACHED_DURATION_MS,
                        )
                    ) {
                        return
                    }
                    var snap: Triple<String, ByteArray, TrackMetaSnapshot>? = null
                    synchronized(stateLock) {
                        val meta = segmentMetaById.remove(streaming.segmentId)
                        if (meta != null && activeSeekBuffer.activeSegmentId() == streaming.segmentId) {
                            val bytes = activeSeekBuffer.snapshotBytesForSegment(streaming.segmentId)
                            if (bytes.size >= StereoCrossfadeMixer.FRAME_BYTES) {
                                snap = Triple(streaming.segmentId, bytes, meta)
                            }
                        }
                    }
                    snap?.let { (id, pcm, m) ->
                        streamingArchived = true
                        recordActiveTrackToCacheAsync(
                            segmentId = id,
                            pcm = pcm,
                            meta = m,
                            positionMs = actualListenedMs,
                            playedMs = actualListenedMs,
                            updateCursor = true,
                        )
                    }
                }
                val writeTransitionChunk: (ByteArray, Int, Int) -> Int = { data, off, len ->
                    val w = writeChunkExact(track, data, off, len, myPlayGen, recordInRolling = false)
                    if (w > 0) actualStreamListenedBytes += w.toLong()
                    w
                }
                // Head fade-in writes are counted once by writeStreamingChunk below (no double counting).
                val writeHeadFadeChunk: (ByteArray, Int, Int) -> Int = { data, off, len ->
                    writeChunkExact(track, data, off, len, myPlayGen, recordInRolling = false)
                }
                val writeStreamingChunk: (ByteArray, Int, Int) -> Int = { data, off, len ->
                    val w = headFadeIn.write(
                        data = data,
                        off = off,
                        len = len,
                        writeFaded = writeHeadFadeChunk,
                        writeRaw = { d, o, l -> writeChunkExact(track, d, o, l, myPlayGen) },
                        onRawWrittenForFaded = recordRawInRolling,
                    )
                    if (w > 0) actualStreamListenedBytes += w.toLong()
                    w
                }
                val outcome = runStreamingSegmentLoop(
                    seg = streaming,
                    stepBytes = stepBytes,
                    crossfadeBytes = loopCrossfadeBytes,
                    initialPlayedBytes = item.initialPlayedBytes,
                    isCurrent = { genGuard.isPlaybackCurrent(myPlayGen) },
                    awaitIfPaused = {
                        pauseSignal.awaitIfPaused {
                            !genGuard.isPlaybackCurrent(myPlayGen) ||
                                streaming.isError() ||
                                streaming.isCancelled() ||
                                pendingSeekOffset.get() >= 0 ||
                                slotCoord.pendingStreamingHandoff != null
                        }
                    },
                    consumeCrossfade = { pauseSignal.consumeCrossfade() },
                    consumeCrossfadeTrigger = { pauseSignal.consumeCrossfadeRequest() },
                    consumeSeekOffset = {
                        val v = pendingSeekOffset.getAndSet(-1)
                        if (v >= 0) v else null
                    },
                    hasPendingSeek = { pendingSeekOffset.get() >= 0 },
                    readSeekedAt = { offset, dst, maxLen ->
                        activeSeekBuffer.readAt(offset, dst, 0, maxLen)
                    },
                    onSeekFlush = {
                        flushSeekTrack(track, myPlayGen)
                    },
                    takeBufferedNext = {
                        synchronized(stateLock) {
                            if (destroyed.get() || !genGuard.isPlaybackCurrent(myPlayGen)) {
                                return@synchronized null
                            }
                            val b = slotCoord.bufferedNext
                            slotCoord.bufferedNext = null
                            b
                        }
                    },
                    takeStreamingHandoff = {
                        synchronized(stateLock) {
                            if (destroyed.get() || !genGuard.isPlaybackCurrent(myPlayGen)) {
                                return@synchronized null
                            }
                            slotCoord.takeOrPromoteStreamingHandoffLocked(
                                myPlayGen = myPlayGen,
                                allowPromoteFromPrebuffer = true,
                                fromRollingSessionId = streaming.rollingSessionId,
                                allowRollingUnEofSplice = true,
                            )
                        }
                    },
                    takeStagedReplay = {
                        synchronized(stateLock) {
                            if (destroyed.get() || !genGuard.isPlaybackCurrent(myPlayGen)) {
                                return@synchronized null
                            }
                            slotCoord.popStagedReplayForEofGapFillLocked()
                        }
                    },
                    restoreBufferedNext = { candidate ->
                        synchronized(stateLock) {
                            if (destroyed.get() || !genGuard.isPlaybackCurrent(myPlayGen)) {
                                return@synchronized
                            }
                            slotCoord.transitionInProgress = false
                            if (candidate.isLocalReplay) {
                                slotCoord.restoreStagedReplayLocked(candidate)
                            } else if (slotCoord.bufferedNext == null) {
                                slotCoord.bufferedNext = candidate
                            }
                        }
                    },
                    restoreStreamingHandoff = { promoted ->
                        synchronized(stateLock) {
                            if (destroyed.get() || !genGuard.isPlaybackCurrent(myPlayGen)) {
                                return@synchronized
                            }
                            slotCoord.transitionInProgress = false
                            if (!promoted.isCancelled && slotCoord.pendingStreamingHandoff == null) {
                                slotCoord.pendingStreamingHandoff = promoted
                            }
                        }
                    },
                    writeChunk = writeStreamingChunk,
                    writeTransitionChunk = writeTransitionChunk,
                    onRawRollingChunk = recordRawInRolling,
                    onProgress = { posMs, durMs ->
                        if (posMs > maxStreamPlayedMs) maxStreamPlayedMs = posMs
                        val updated = synchronized(stateLock) {
                            if (!destroyed.get() && genGuard.isPlaybackCurrent(myPlayGen)) {
                                slotCoord.positionMs = posMs
                                slotCoord.durationMs = durMs
                                true
                            } else {
                                false
                            }
                        }
                        if (updated) {
                            if (BellbirdPerfLog.isEnabled()) {
                                val curUnderruns = runCatching { track.underrunCount }
                                    .getOrDefault(lastUnderruns.coerceAtLeast(0))
                                if (lastUnderruns < 0) {
                                    lastUnderruns = curUnderruns
                                } else if (curUnderruns > lastUnderruns) {
                                    val delta = curUnderruns - lastUnderruns
                                    BellbirdPerfLog.emit {
                                        "ev=play_state t_ms=${BellbirdPerfLog.nowMs()} state=underrun role=fg${StereoMusicPlayer.segField(streaming.segmentId)} gap_ms=0 underruns=$delta buf_ms=${streaming.appendedDurationMs}"
                                    }
                                    lastUnderruns = curUnderruns
                                }
                            }
                            val now = System.currentTimeMillis()
                            if (now - lastCursorPersistMs >= 3_000L) {
                                lastCursorPersistMs = now
                                persistCursorAsync(streaming.segmentId, posMs)
                            }
                            tryArchiveStreamingFresh(bytesToDurationMs(actualStreamListenedBytes))
                            if (now - lastEmitMs >= 120L) {
                                lastEmitMs = now
                                pushState(expectedPlaybackGen = myPlayGen)
                            }
                        }
                    },
                    onStartCrossfade = { startCrossfadeIfAllowed(track, myPlayGen) },
                )
                writeFailed = outcome.writeFailed
                // Archive Fresh streaming segment ONLY once (in-flight or on exit)
                // strictly when generation completed cleanly and real written frames >= gate.
                if (!writeFailed) {
                    tryArchiveStreamingFresh(bytesToDurationMs(actualStreamListenedBytes))
                }
                if (!writeFailed && outcome.completedNaturally) {
                    BellbirdPerfLog.emit {
                        "ev=play_state t_ms=${BellbirdPerfLog.nowMs()} state=eof role=fg${StereoMusicPlayer.segField(streaming.segmentId)} gap_ms=-1 buf_ms=${streaming.appendedDurationMs}"
                    }
                }
                val handoffStream = outcome.handoffStreaming
                val nextSeg = outcome.nextSegment
                if (handoffStream != null && !writeFailed) {
                    current = handOffToStreaming(
                        oldHandle = handle,
                        myPlayGen = myPlayGen,
                        newHandle = handoffStream,
                        applyHeadFadeIn = outcome.handoffApplyHeadFadeIn,
                        initialPlayedBytes = outcome.handoffOverlapBytes.toLong(),
                        fromDurationMs = if (outcome.handoffFromPlayedMs > 0L) {
                            outcome.handoffFromPlayedMs
                        } else {
                            streaming.exactDurationMs
                        },
                        overlapMs = outcome.handoffOverlapMs,
                    ) ?: return
                    continue
                }
                if (nextSeg != null && !writeFailed) {
                    current = handOffToBuffered(
                        handle = handle,
                        myPlayGen = myPlayGen,
                        nextSeg = nextSeg,
                        nextOffset = outcome.nextOffset,
                        fromDurationMs = if (outcome.handoffFromPlayedMs > 0L) {
                            outcome.handoffFromPlayedMs
                        } else {
                            streaming.exactDurationMs
                        },
                        overlapMs = outcome.handoffOverlapMs,
                    ) ?: return
                    continue
                }
                if (writeFailed) {
                    val err = synchronized(stateLock) {
                        if (genGuard.isPlaybackCurrent(myPlayGen)) {
                            slotCoord.playLoopExiting = true
                            slotCoord.transitionInProgress = false
                        }
                        slotCoord.lastError ?: "AUDIO_WRITE_FAILED"
                    }
                    abortPlaybackFailure(myPlayGen, err, streaming, requireStreamingMatch = false)
                    return
                }
                // R4 P1 / R5 P1: Resolve exit atomically under stateLock so a confirmed manual
                // crossfadeToNext() handoff or promoted streaming prebuffer always wins over a
                // racing cancel/error from A.
                when (
                    val exit = resolveStreamingLoopExit(
                        lock = stateLock,
                        destroyed = destroyed::get,
                        genGuard = genGuard,
                        expectedPlayGen = myPlayGen,
                        expectedSeg = streaming,
                        currentSeg = { slotCoord.activeForegroundHandle?.segment },
                        streamErrorCode = outcome.streamErrorCode,
                        pauseSignal = pauseSignal,
                        takeBufferedNext = {
                            if (destroyed.get() || !genGuard.isPlaybackCurrent(myPlayGen)) {
                                null
                            } else {
                                val b = slotCoord.bufferedNext
                                slotCoord.bufferedNext = null
                                b
                            }
                        },
                        takeStreamingHandoff = {
                            if (destroyed.get() || !genGuard.isPlaybackCurrent(myPlayGen)) {
                                null
                            } else {
                                slotCoord.takeOrPromoteStreamingHandoffLocked(
                                    myPlayGen = myPlayGen,
                                    allowPromoteFromPrebuffer = true,
                                    fromRollingSessionId = streaming.rollingSessionId,
                                    allowRollingUnEofSplice = true,
                                )
                            }
                        },
                        takeStagedReplay = {
                            if (destroyed.get() || !genGuard.isPlaybackCurrent(myPlayGen)) {
                                null
                            } else {
                                slotCoord.popStagedReplayForEofGapFillLocked()
                            }
                        },
                        tryEagerPromoteToBuffering = {
                            if (destroyed.get() || !genGuard.isPlaybackCurrent(myPlayGen)) {
                                null
                            } else {
                                slotCoord.tryEagerPromoteToBufferingLocked()
                            }
                        },
                        onMarkExiting = {
                            slotCoord.playLoopExiting = true
                            slotCoord.transitionInProgress = false
                        },
                        onEmitIdle = {
                            if (slotCoord.activeForegroundHandle === handle) {
                                slotCoord.activeForegroundHandle = null
                            }
                            slotCoord.npuReleased = false
                            slotCoord.transitionInProgress = false
                            slotCoord.lastHandoffCompletedAtMs = 0L
                            slotCoord.resetRollingIfNoPendingContinuationLocked(backgroundCacheProducer.activeRollingSessionId())
                            slotCoord.state = "idle"
                            slotCoord.amplitude = 0.0
                        },
                    )
                ) {
                    is StreamingExitAction.HandOffToBuffered -> {
                        current = handOffToBuffered(handle, myPlayGen, exit.segment, 0) ?: return
                        continue
                    }
                    is StreamingExitAction.HandOffToStreaming -> {
                        val hStyle = resolveTrackTransitionStyle(
                            manualSkip = false,
                            fromRollingSessionId = streaming.rollingSessionId,
                            toHasRollingReference = exit.handle.segment.hasRollingReference,
                            toRollingSessionId = exit.handle.segment.rollingSessionId,
                        )
                        current = handOffToStreaming(
                            oldHandle = handle,
                            myPlayGen = myPlayGen,
                            newHandle = exit.handle,
                            applyHeadFadeIn = hStyle == TrackTransitionStyle.ALBUM_BREATHING_GAP,
                        ) ?: return
                        continue
                    }
                    is StreamingExitAction.PromotedToBuffering -> {
                        synchronized(stateLock) { slotCoord.transitionInProgress = false }
                        handleEagerPromotedExit(track, exit.handle)
                        return
                    }
                    is StreamingExitAction.AbortError -> {
                        abortPlaybackFailure(myPlayGen, exit.errorCode, streaming, requireStreamingMatch = true)
                        return
                    }
                    is StreamingExitAction.EmitIdle -> {
                        runCatching { track.stop() }
                        pushState(expectedPlaybackGen = myPlayGen, forceServiceSync = true)
                        return
                    }
                    StreamingExitAction.ExitSilent -> return
                }
            }
            is ActivePlayItem.Buffered -> {
                val activeSeg = item.seg
                var prebufMetaToCache: TrackMetaSnapshot? = null
                val stillCurrent = synchronized(stateLock) {
                    if (!genGuard.isPlaybackCurrent(myPlayGen)) {
                        false
                    } else {
                        resetSeekBufferLocked(myPlayGen, activeSeg.segmentId, activeSeg.pcm)
                        if (item.isPrebuffered && activeSeg.sourceKind == "fresh") {
                            prebufMetaToCache = segmentMetaById[activeSeg.segmentId]
                        }
                        attachTrackItemLocked(track, myPlayGen, shouldStartTrack) { nextState ->
                            item.pendingRolling?.let { commit ->
                                slotCoord.commitRollingHandoffIfCurrentLocked(
                                    expectedPlayGen = myPlayGen,
                                    fromRollingSessionId = commit.fromRollingSessionId,
                                    toRollingSessionId = commit.toRollingSessionId,
                                    toHasRollingReference = commit.toHasRollingReference,
                                    fromDurationMs = commit.fromDurationMs,
                                    overlapMs = commit.overlapMs,
                                )
                            }
                            slotCoord.transitionInProgress = false
                            if (!shouldStartTrack) {
                                slotCoord.lastHandoffCompletedAtMs = SystemClock.elapsedRealtime()
                            }
                            slotCoord.launchingBufferedNext = false
                            slotCoord.promotedBuffering = false
                            slotCoord.npuReleased = item.isPrebuffered || activeSeg.isLocalReplay
                            slotCoord.activeSegmentId = activeSeg.segmentId
                            slotCoord.activePresetId = activeSeg.presetId
                            slotCoord.activeSeed = activeSeg.seed
                            slotCoord.markActiveTrackMetaLocked(
                                source = activeSeg.sourceKind,
                                continuousRadio = activeSeg.continuousRadio,
                            )
                            slotCoord.durationMs = activeSeg.durationMs
                            slotCoord.positionMs = bytesToDurationMs(item.offset.toLong())
                            slotCoord.state = nextState
                            slotCoord.stage = "done"
                        }
                    }
                }
                if (!stillCurrent) return
                var maxPlayedMs = bytesToDurationMs(item.offset.toLong())
                var actualBufferedListenedBytes = 0L
                var bufferedArchived = false
                fun tryArchiveBufferedFresh(actualListenedMs: Long, cursorPosMs: Long) {
                    if (bufferedArchived ||
                        activeSeg.sourceKind != "fresh" ||
                        MusicSessionCache.isProbeSegmentId(activeSeg.segmentId) ||
                        !genGuard.isPlaybackCurrent(myPlayGen)
                    ) {
                        return
                    }
                    if (!MusicSessionCache.meetsCacheListenGate(
                            playedMs = actualListenedMs,
                            durationMs = activeSeg.durationMs,
                            minDurationMs = MusicSessionCache.MIN_CACHED_DURATION_MS,
                        )
                    ) {
                        return
                    }
                    val metaToArchive = synchronized(stateLock) {
                        if (prebufMetaToCache != null) segmentMetaById.remove(activeSeg.segmentId) else null
                    }
                    metaToArchive?.let { m ->
                        bufferedArchived = true
                        recordActiveTrackToCacheAsync(
                            activeSeg.segmentId,
                            activeSeg.pcm,
                            m,
                            positionMs = cursorPosMs,
                            playedMs = actualListenedMs,
                            updateCursor = true,
                        )
                    }
                }
                pushState(expectedPlaybackGen = myPlayGen)
                BellbirdPerfLog.emit {
                    "ev=play_state t_ms=${BellbirdPerfLog.nowMs()} state=start role=buf${StereoMusicPlayer.segField(activeSeg.segmentId)} gap_ms=-1 buf_ms=${activeSeg.durationMs}"
                }

                var lastEmitMs = 0L
                val recordRawInRolling: (ByteArray, Int, Int) -> Unit = { data, off, len ->
                    synchronized(stateLock) {
                        if (!destroyed.get() && genGuard.isPlaybackCurrent(myPlayGen)) {
                            rolling.append(data, off, len)
                        }
                    }
                }
                val writeTransitionChunk: (ByteArray, Int, Int) -> Int = { data, off, len ->
                    val w = writeChunkExact(track, data, off, len, myPlayGen, recordInRolling = false)
                    if (w > 0) actualBufferedListenedBytes += w.toLong()
                    w
                }
                val outcome = runBufferedSegmentLoop(
                    activeSeg = activeSeg,
                    startOffset = item.offset,
                    stepBytes = stepBytes,
                    crossfadeBytes = loopCrossfadeBytes,
                    isCurrent = { genGuard.isPlaybackCurrent(myPlayGen) },
                    awaitIfPaused = {
                        pauseSignal.awaitIfPaused {
                            !genGuard.isPlaybackCurrent(myPlayGen) ||
                                pendingSeekOffset.get() >= 0 ||
                                slotCoord.pendingStreamingHandoff != null
                        }
                    },
                    consumeCrossfade = { pauseSignal.consumeCrossfade() },
                    consumeCrossfadeTrigger = { pauseSignal.consumeCrossfadeRequest() },
                    consumeSeekOffset = {
                        val v = pendingSeekOffset.getAndSet(-1)
                        if (v >= 0) v else null
                    },
                    hasPendingSeek = { pendingSeekOffset.get() >= 0 },
                    onSeekFlush = {
                        flushSeekTrack(track, myPlayGen)
                    },
                    hasBufferedNext = {
                        synchronized(stateLock) {
                            if (destroyed.get() || !genGuard.isPlaybackCurrent(myPlayGen)) {
                                false
                            } else {
                                slotCoord.bufferedNext != null ||
                                    slotCoord.pendingStreamingHandoff != null ||
                                    slotCoord.isPrebufferReadyForStreamingHandoffLocked() ||
                                    slotCoord.canPromoteRollingUnEofForSpliceLocked(activeSeg.rollingSessionId) ||
                                    slotCoord.hasEligibleStagedReplayLocked()
                            }
                        }
                    },
                    takeCrossfadeCandidate = {
                        synchronized(stateLock) {
                            if (destroyed.get() || !genGuard.isPlaybackCurrent(myPlayGen)) {
                                return@synchronized (null to null)
                            }
                            val b = slotCoord.bufferedNext
                            if (b != null) {
                                slotCoord.bufferedNext = null
                                b to null
                            } else {
                                val streamNext = slotCoord.takeOrPromoteStreamingHandoffLocked(
                                    myPlayGen = myPlayGen,
                                    allowPromoteFromPrebuffer = true,
                                    fromRollingSessionId = activeSeg.rollingSessionId,
                                    allowRollingUnEofSplice = true,
                                )
                                if (streamNext != null) {
                                    null to streamNext
                                } else {
                                    slotCoord.popStagedReplayForEofGapFillLocked() to null
                                }
                            }
                        }
                    },
                    restoreCandidate = { candidate, pendingHandoff ->
                        synchronized(stateLock) {
                            if (destroyed.get() || !genGuard.isPlaybackCurrent(myPlayGen)) {
                                return@synchronized
                            }
                            slotCoord.transitionInProgress = false
                            if (candidate != null) {
                                if (candidate.isLocalReplay) {
                                    slotCoord.restoreStagedReplayLocked(candidate)
                                } else if (slotCoord.bufferedNext == null) {
                                    slotCoord.bufferedNext = candidate
                                }
                            }
                            if (pendingHandoff != null &&
                                !pendingHandoff.isCancelled &&
                                slotCoord.pendingStreamingHandoff == null
                            ) {
                                slotCoord.pendingStreamingHandoff = pendingHandoff
                            }
                        }
                    },
                    writeChunk = { data, off, len ->
                        val w = writeChunkExact(track, data, off, len, myPlayGen)
                        if (w > 0) actualBufferedListenedBytes += w.toLong()
                        w
                    },
                    writeTransitionChunk = writeTransitionChunk,
                    onRawRollingChunk = recordRawInRolling,
                    onProgress = { posMs ->
                        if (posMs > maxPlayedMs) maxPlayedMs = posMs
                        val posUpdated = synchronized(stateLock) {
                            if (!destroyed.get() && genGuard.isPlaybackCurrent(myPlayGen)) {
                                slotCoord.positionMs = posMs
                                true
                            } else {
                                false
                            }
                        }
                        if (posUpdated) {
                            val now = System.currentTimeMillis()
                            if (now - lastCursorPersistMs >= 3_000L) {
                                lastCursorPersistMs = now
                                persistCursorAsync(activeSeg.segmentId, posMs)
                            }
                            tryArchiveBufferedFresh(
                                actualListenedMs = bytesToDurationMs(actualBufferedListenedBytes),
                                cursorPosMs = posMs,
                            )
                            if (now - lastEmitMs >= 120L) {
                                lastEmitMs = now
                                pushState(expectedPlaybackGen = myPlayGen)
                            }
                        }
                    },
                    onStartCrossfade = { startCrossfadeIfAllowed(track, myPlayGen) },
                )
                writeFailed = outcome.writeFailed
                // Archive completed/listened Fresh prebuffered segments ONLY once (in-flight or on exit).
                if (!writeFailed) {
                    tryArchiveBufferedFresh(
                        actualListenedMs = bytesToDurationMs(actualBufferedListenedBytes),
                        cursorPosMs = maxPlayedMs,
                    )
                }
                if (!writeFailed && outcome.completedNaturally) {
                    BellbirdPerfLog.emit {
                        "ev=play_state t_ms=${BellbirdPerfLog.nowMs()} state=eof role=buf${StereoMusicPlayer.segField(activeSeg.segmentId)} gap_ms=-1 buf_ms=${activeSeg.durationMs}"
                    }
                }
                val streamingNext = outcome.nextStreaming
                val bufferedNextOut = outcome.nextBuffered
                var nextItem: ActivePlayItem? = when {
                    bufferedNextOut != null ->
                        ActivePlayItem.Buffered(
                            bufferedNextOut,
                            outcome.nextOffset,
                            isPrebuffered = true,
                            pendingRolling = RollingHandoffCommit(
                                fromRollingSessionId = activeSeg.rollingSessionId,
                                toRollingSessionId = bufferedNextOut.rollingSessionId,
                                toHasRollingReference = bufferedNextOut.hasRollingReference,
                                fromDurationMs = if (outcome.handoffFromPlayedMs > 0L) {
                                    outcome.handoffFromPlayedMs
                                } else {
                                    activeSeg.durationMs
                                },
                                overlapMs = outcome.handoffOverlapMs,
                            ),
                        )
                    streamingNext != null ->
                        ActivePlayItem.Streaming(
                            streamingNext,
                            applyHeadFadeIn = outcome.handoffApplyHeadFadeIn,
                            initialPlayedBytes = outcome.handoffOverlapBytes.toLong(),
                            pendingRolling = RollingHandoffCommit(
                                fromRollingSessionId = activeSeg.rollingSessionId,
                                toRollingSessionId = streamingNext.segment.rollingSessionId,
                                toHasRollingReference = streamingNext.segment.hasRollingReference,
                                fromDurationMs = if (outcome.handoffFromPlayedMs > 0L) {
                                    outcome.handoffFromPlayedMs
                                } else {
                                    activeSeg.durationMs
                                },
                                overlapMs = outcome.handoffOverlapMs,
                            ),
                        )
                    else -> null
                }
                var eagerPromoted: StreamProducerHandle? = null
                if (nextItem == null && !writeFailed && genGuard.isPlaybackCurrent(myPlayGen)) {
                    synchronized(stateLock) {
                        if (!destroyed.get() && genGuard.isPlaybackCurrent(myPlayGen)) {
                            val crossed = pauseSignal.consumeCrossfade()
                            val b = slotCoord.bufferedNext
                            if ((crossed || !pauseSignal.paused) && b != null) {
                                slotCoord.bufferedNext = null
                                nextItem = ActivePlayItem.Buffered(
                                    b,
                                    0,
                                    isPrebuffered = true,
                                    pendingRolling = RollingHandoffCommit(
                                        fromRollingSessionId = activeSeg.rollingSessionId,
                                        toRollingSessionId = b.rollingSessionId,
                                        toHasRollingReference = b.hasRollingReference,
                                        fromDurationMs = activeSeg.durationMs,
                                        overlapMs = 0L,
                                    ),
                                )
                            } else {
                                val promoted = slotCoord.takeOrPromoteStreamingHandoffLocked(
                                    myPlayGen = myPlayGen,
                                    allowPromoteFromPrebuffer = crossed || !pauseSignal.paused,
                                    fromRollingSessionId = activeSeg.rollingSessionId,
                                    allowRollingUnEofSplice = true,
                                )
                                if (promoted != null) {
                                    val hStyle = resolveTrackTransitionStyle(
                                        manualSkip = false,
                                        fromRollingSessionId = activeSeg.rollingSessionId,
                                        toHasRollingReference = promoted.segment.hasRollingReference,
                                        toRollingSessionId = promoted.segment.rollingSessionId,
                                    )
                                    nextItem = ActivePlayItem.Streaming(
                                        promoted,
                                        applyHeadFadeIn = hStyle == TrackTransitionStyle.ALBUM_BREATHING_GAP,
                                        pendingRolling = RollingHandoffCommit(
                                            fromRollingSessionId = activeSeg.rollingSessionId,
                                            toRollingSessionId = promoted.segment.rollingSessionId,
                                            toHasRollingReference = promoted.segment.hasRollingReference,
                                            fromDurationMs = activeSeg.durationMs,
                                            overlapMs = 0L,
                                        ),
                                    )
                                } else {
                                    val staged = if (!crossed && !pauseSignal.paused) {
                                        slotCoord.popStagedReplayForEofGapFillLocked()
                                    } else {
                                        null
                                    }
                                    if (staged != null) {
                                        nextItem = ActivePlayItem.Buffered(
                                            staged,
                                            0,
                                            isPrebuffered = true,
                                        )
                                    } else {
                                        val eager = if (!crossed && !pauseSignal.paused) {
                                            slotCoord.tryEagerPromoteToBufferingLocked()
                                        } else {
                                            null
                                        }
                                        if (eager != null) {
                                            slotCoord.transitionInProgress = false
                                            eagerPromoted = eager
                                        } else {
                                            slotCoord.playLoopExiting = true
                                            slotCoord.transitionInProgress = false
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                val eager = eagerPromoted
                if (eager != null) {
                    handleEagerPromotedExit(track, eager)
                    return
                }
                current = nextItem
            }
        }
    }
    if (writeFailed) {
        val err = synchronized(stateLock) {
            if (genGuard.isPlaybackCurrent(myPlayGen)) {
                slotCoord.transitionInProgress = false
            }
            slotCoord.lastError ?: "AUDIO_WRITE_FAILED"
        }
        abortPlaybackFailure(myPlayGen, err, null)
        return
    }
    if (genGuard.isPlaybackCurrent(myPlayGen)) {
        runCatching { track.stop() }
        var shouldEmit = false
        synchronized(stateLock) {
            if (genGuard.isPlaybackCurrent(myPlayGen)) {
                slotCoord.npuReleased = false
                slotCoord.transitionInProgress = false
                slotCoord.lastHandoffCompletedAtMs = 0L
                slotCoord.state = "idle"
                slotCoord.amplitude = 0.0
                slotCoord.resetRollingIfNoPendingContinuationLocked(backgroundCacheProducer.activeRollingSessionId())
                shouldEmit = true
            }
        }
        if (shouldEmit) {
            pushState(expectedPlaybackGen = myPlayGen, forceServiceSync = true)
        }
    }
}

private fun StereoMusicPlayer.writeChunkExact(
    track: AudioTrack,
    data: ByteArray,
    start: Int,
    length: Int,
    myPlayGen: Long,
    recordInRolling: Boolean = true,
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
                        slotCoord.lastError = err
                    }
                }
            },
        )
        when {
            written < 0 -> {
                synchronized(stateLock) {
                    if (genGuard.isPlaybackCurrent(myPlayGen)) {
                        slotCoord.lastError = "AUDIO_WRITE_FAILED:$written"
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
                            slotCoord.lastError = "AUDIO_WRITE_STALLED"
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
                        if (recordInRolling) {
                            rolling.append(data, start + done, written)
                        }
                        slotCoord.amplitude = rms
                    }
                }
                done += written
            }
        }
    }
    return done
}
