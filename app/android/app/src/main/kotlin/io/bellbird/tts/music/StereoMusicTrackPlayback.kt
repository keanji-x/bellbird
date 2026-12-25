package io.bellbird.tts.music

import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioTrack
import android.os.SystemClock
import io.bellbird.tts.diagnostics.BellbirdPerfLog

/** Atomically verify generation and streaming segment identity before transitioning to `error`. */
internal fun StereoMusicPlayer.abortPlaybackFailure(
    myPlayGen: Long,
    errorCode: String,
    streaming: StreamingMusicSegment? = null,
    expectedProducerGen: Long? = null,
    requireStreamingMatch: Boolean = false,
) {
    val errorGen = synchronized(stateLock) {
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
            },
        )
    } ?: return
    pushState(expectedPlaybackGen = errorGen, forceServiceSync = true)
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

internal sealed class ActivePlayItem {
    data class Buffered(
        val seg: BufferedMusicSegment,
        val offset: Int,
        val isPrebuffered: Boolean,
    ) : ActivePlayItem()

    data class Streaming(
        val handle: StreamProducerHandle,
        val applyHeadFadeIn: Boolean = false,
        val initialPlayedBytes: Long = 0L,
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
        ActivePlayItem.Buffered(nextSeg, nextOffset, isPrebuffered = true)
    } else {
        null
    }
}

private fun StereoMusicPlayer.startCrossfadeIfAllowed(track: AudioTrack, myPlayGen: Long) {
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
                            resetSeekBufferLocked(myPlayGen, streaming.segmentId)
                        }
                        attachTrackItemLocked(track, myPlayGen, shouldStartTrack) { nextState ->
                            slotCoord.transitionInProgress = false
                            if (!shouldStartTrack) {
                                slotCoord.lastHandoffCompletedAtMs = SystemClock.elapsedRealtime()
                            }
                            slotCoord.launchingBufferedNext = false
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
                                pendingSeekOffset.get() >= 0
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
                    takeStagedReplay = {
                        synchronized(stateLock) {
                            if (destroyed.get() || !genGuard.isPlaybackCurrent(myPlayGen)) {
                                return@synchronized null
                            }
                            slotCoord.popStagedReplayForEofGapFillLocked()
                        }
                    },
                    restoreStagedReplay = { candidate ->
                        synchronized(stateLock) {
                            if (destroyed.get() || !genGuard.isPlaybackCurrent(myPlayGen)) {
                                return@synchronized
                            }
                            slotCoord.transitionInProgress = false
                            slotCoord.restoreStagedReplayLocked(candidate)
                        }
                    },
                    writeChunk = writeStreamingChunk,
                    writeTransitionChunk = writeTransitionChunk,
                    onRawRollingChunk = recordRawInRolling,
                    onProgress = { posMs, durMs ->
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
                if (!writeFailed) {
                    tryArchiveStreamingFresh(bytesToDurationMs(actualStreamListenedBytes))
                }
                if (!writeFailed && outcome.completedNaturally) {
                    BellbirdPerfLog.emit {
                        "ev=play_state t_ms=${BellbirdPerfLog.nowMs()} state=eof role=fg${StereoMusicPlayer.segField(streaming.segmentId)} gap_ms=-1 buf_ms=${streaming.appendedDurationMs}"
                    }
                }
                val nextSeg = outcome.nextSegment
                if (nextSeg != null && !writeFailed) {
                    current = handOffToBuffered(handle, myPlayGen, nextSeg, outcome.nextOffset) ?: return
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
                        takeStagedReplay = {
                            if (destroyed.get() || !genGuard.isPlaybackCurrent(myPlayGen)) {
                                null
                            } else {
                                slotCoord.popStagedReplayForEofGapFillLocked()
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
                            slotCoord.state = "idle"
                            slotCoord.amplitude = 0.0
                        },
                    )
                ) {
                    is StreamingExitAction.HandOffToBuffered -> {
                        current = handOffToBuffered(handle, myPlayGen, exit.segment, 0) ?: return
                        continue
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
                val stillCurrent = synchronized(stateLock) {
                    if (!genGuard.isPlaybackCurrent(myPlayGen)) {
                        false
                    } else {
                        resetSeekBufferLocked(myPlayGen, activeSeg.segmentId, activeSeg.pcm)
                        attachTrackItemLocked(track, myPlayGen, shouldStartTrack) { nextState ->
                            slotCoord.transitionInProgress = false
                            if (!shouldStartTrack) {
                                slotCoord.lastHandoffCompletedAtMs = SystemClock.elapsedRealtime()
                            }
                            slotCoord.launchingBufferedNext = false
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
                    writeChunkExact(track, data, off, len, myPlayGen, recordInRolling = false)
                }
                val outcome = runBufferedSegmentLoop(
                    activeSeg = activeSeg,
                    startOffset = item.offset,
                    stepBytes = stepBytes,
                    crossfadeBytes = loopCrossfadeBytes,
                    isCurrent = { genGuard.isPlaybackCurrent(myPlayGen) },
                    awaitIfPaused = {
                        pauseSignal.awaitIfPaused {
                            !genGuard.isPlaybackCurrent(myPlayGen) || pendingSeekOffset.get() >= 0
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
                    hasStagedNext = {
                        synchronized(stateLock) {
                            !destroyed.get() &&
                                genGuard.isPlaybackCurrent(myPlayGen) &&
                                slotCoord.hasEligibleStagedReplayLocked()
                        }
                    },
                    takeStagedReplay = {
                        synchronized(stateLock) {
                            if (destroyed.get() || !genGuard.isPlaybackCurrent(myPlayGen)) {
                                null
                            } else {
                                slotCoord.popStagedReplayForEofGapFillLocked()
                            }
                        }
                    },
                    restoreStagedReplay = { candidate ->
                        synchronized(stateLock) {
                            if (destroyed.get() || !genGuard.isPlaybackCurrent(myPlayGen)) {
                                return@synchronized
                            }
                            slotCoord.transitionInProgress = false
                            slotCoord.restoreStagedReplayLocked(candidate)
                        }
                    },
                    writeChunk = { data, off, len ->
                        writeChunkExact(track, data, off, len, myPlayGen)
                    },
                    writeTransitionChunk = writeTransitionChunk,
                    onRawRollingChunk = recordRawInRolling,
                    onProgress = { posMs ->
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
                            if (now - lastEmitMs >= 120L) {
                                lastEmitMs = now
                                pushState(expectedPlaybackGen = myPlayGen)
                            }
                        }
                    },
                    onStartCrossfade = { startCrossfadeIfAllowed(track, myPlayGen) },
                )
                writeFailed = outcome.writeFailed
                if (!writeFailed && outcome.completedNaturally) {
                    BellbirdPerfLog.emit {
                        "ev=play_state t_ms=${BellbirdPerfLog.nowMs()} state=eof role=buf${StereoMusicPlayer.segField(activeSeg.segmentId)} gap_ms=-1 buf_ms=${activeSeg.durationMs}"
                    }
                }
                val nextStaged = outcome.nextBuffered
                var nextItem: ActivePlayItem? = if (nextStaged != null) {
                    ActivePlayItem.Buffered(nextStaged, outcome.nextOffset, isPrebuffered = true)
                } else {
                    null
                }
                if (nextItem == null && !writeFailed && genGuard.isPlaybackCurrent(myPlayGen)) {
                    synchronized(stateLock) {
                        if (!destroyed.get() && genGuard.isPlaybackCurrent(myPlayGen)) {
                            val crossed = pauseSignal.consumeCrossfade()
                            val staged = if (!crossed && !pauseSignal.paused) {
                                slotCoord.popStagedReplayForEofGapFillLocked()
                            } else {
                                null
                            }
                            if (staged != null) {
                                nextItem = ActivePlayItem.Buffered(staged, 0, isPrebuffered = true)
                            } else {
                                slotCoord.playLoopExiting = true
                                slotCoord.transitionInProgress = false
                            }
                        }
                    }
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
