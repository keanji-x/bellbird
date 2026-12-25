package io.bellbird.tts.music

import android.os.SystemClock

internal data class TrackMetaSnapshot(
    val title: String,
    val presetId: String,
    val seed: Long,
    val bpm: Int?,
    val caption: String,
    val lyricId: String?,
    val isVocal: Boolean = false,
    val keyscale: String = "",
    val lyricRevision: Int? = null,
)

internal fun parseMetaFromRequest(
    requestJson: String,
    presetId: String,
    seed: Long,
    title: String? = null,
    lyricId: String? = null,
    lyricRevision: Int? = null,
): TrackMetaSnapshot {
    val obj = runCatching { io.bellbird.tts.speech.VoicePreferences.parseJsonObject(requestJson) }.getOrNull()
    val caption = (obj?.get("caption") as? String).orEmpty().take(512)
    val lyrics = (obj?.get("lyrics") as? String).orEmpty().trim()
    val keyscale = (obj?.get("keyscale") as? String).orEmpty().trim().take(32)
    val bpm = when (val raw = obj?.get("bpm")) {
        is Number -> raw.toInt()
        is String -> raw.toIntOrNull()
        else -> null
    }
    val resolvedTitle = title?.trim()?.takeIf { it.isNotEmpty() } ?: presetId.ifBlank { "Track" }
    return TrackMetaSnapshot(
        title = resolvedTitle,
        presetId = presetId,
        seed = seed,
        bpm = bpm,
        caption = caption,
        lyricId = lyricId,
        isVocal = lyrics.isNotEmpty(),
        keyscale = keyscale,
        lyricRevision = if (lyricId != null) lyricRevision?.takeIf { it >= 1 } else null,
    )
}

internal fun StereoMusicPlayer.recordActiveTrackToCacheAsync(
    segmentId: String,
    pcm: ByteArray,
    meta: TrackMetaSnapshot,
    positionMs: Long = 0L,
    playedMs: Long = -1L,
    updateCursor: Boolean = true,
) {
    if (segmentId.isBlank() ||
        !MusicSessionCache.isSafeId(segmentId) ||
        MusicSessionCache.isProbeSegmentId(segmentId)
    ) {
        return
    }
    if (pcm.size < StereoCrossfadeMixer.FRAME_BYTES) return
    val copy = pcm.copyOf()
    runCatching {
        if (!cacheExecutor.isShutdown) {
            cacheExecutor.execute {
                sessionCache.recordTrack(
                    pcm = copy,
                    title = meta.title,
                    presetId = meta.presetId,
                    seed = meta.seed,
                    bpm = meta.bpm,
                    caption = meta.caption,
                    id = segmentId,
                    lyricId = meta.lyricId,
                    isVocal = meta.isVocal,
                    keyscale = meta.keyscale,
                    positionMs = positionMs,
                    playedMs = playedMs,
                    updateCursor = updateCursor,
                    lyricRevision = meta.lyricRevision,
                )
            }
        }
    }
}

internal fun StereoMusicPlayer.persistCursorAsync(trackId: String?, positionMs: Long) {
    if (trackId.isNullOrBlank()) return
    runCatching {
        if (!cacheExecutor.isShutdown) {
            cacheExecutor.execute {
                sessionCache.updatePlaybackCursor(trackId, positionMs)
            }
        }
    }
}

internal fun StereoMusicPlayer.putSegmentMetaLocked(segmentId: String, meta: TrackMetaSnapshot) {
    if (segmentId.isBlank()) return
    segmentMetaById[segmentId] = meta
    if (segmentMetaById.size <= maxSegmentMetaEntries) return
    val iter = segmentMetaById.entries.iterator()
    while (iter.hasNext() && segmentMetaById.size > maxSegmentMetaEntries) {
        val key = iter.next().key
        if (key != slotCoord.activeSegmentId && key != slotCoord.activePrebufferSegmentId) {
            iter.remove()
        }
    }
}

internal fun StereoMusicPlayer.resetSeekBufferLocked(
    expectedPlayGen: Long,
    segmentId: String,
    initialPcm: ByteArray? = null,
): Boolean {
    val currentGen = genGuard.currentPlayback()
    if (!activeSeekBuffer.resetForGeneration(expectedPlayGen, currentGen, segmentId, initialPcm)) {
        return false
    }
    pendingSeekOffset.set(-1)
    if (initialPcm != null) {
        slotCoord.seekableMs = activeSeekBuffer.bufferedMs()
        slotCoord.waveformPeaks = activeSeekBuffer.waveformPeaks()
    } else {
        slotCoord.seekableMs = 0L
        slotCoord.waveformPeaks = emptyList()
    }
    lastPeaksUpdateMs = SystemClock.elapsedRealtime()
    return true
}

internal fun StereoMusicPlayer.adoptSeekBufferLocked(
    expectedPlayGen: Long,
    handle: StreamProducerHandle,
): Boolean {
    val currentGen = genGuard.currentPlayback()
    val alreadyComplete = handle.segment.isEof() &&
        !handle.segment.isError() &&
        !handle.segment.isCancelled()
    if (!activeSeekBuffer.adoptFromForGeneration(
            playGen = expectedPlayGen,
            currentPlayGen = currentGen,
            segmentId = handle.segment.segmentId,
            source = handle.seekBuffer,
            alreadyComplete = alreadyComplete,
        )
    ) {
        return false
    }
    pendingSeekOffset.set(-1)
    slotCoord.seekableMs = activeSeekBuffer.bufferedMs()
    slotCoord.waveformPeaks = activeSeekBuffer.waveformPeaks()
    lastPeaksUpdateMs = SystemClock.elapsedRealtime()
    return true
}

internal fun StereoMusicPlayer.appendToSeekBufferLocked(
    expectedPlayGen: Long,
    segmentId: String,
    data: ByteArray,
    offset: Int,
    length: Int,
) {
    if (segmentId.isBlank()) return
    val currentGen = genGuard.currentPlayback()
    if (!activeSeekBuffer.appendForGeneration(expectedPlayGen, currentGen, segmentId, data, offset, length)) {
        return
    }
    slotCoord.seekableMs = activeSeekBuffer.bufferedMs()
    val now = SystemClock.elapsedRealtime()
    if (now - lastPeaksUpdateMs >= 450L) {
        lastPeaksUpdateMs = now
        slotCoord.waveformPeaks = activeSeekBuffer.waveformPeaks()
    }
}

internal fun StereoMusicPlayer.refreshPeaksLocked(expectedPlayGen: Long, segmentId: String) {
    if (!genGuard.isPlaybackCurrent(expectedPlayGen)) return
    if (activeSeekBuffer.activeSegmentId() != segmentId) return
    slotCoord.seekableMs = activeSeekBuffer.bufferedMs()
    slotCoord.waveformPeaks = activeSeekBuffer.waveformPeaks()
    lastPeaksUpdateMs = SystemClock.elapsedRealtime()
}

/**
 * Stages a local favorite or cached track into the independent [DualSlotPlaybackCoordinator.stagedReplayNext]
 * slot on `cacheExecutor` (outside `stateLock`). Validates `isSafeId`, non-symlink,
 * RIFF/WAVE header, 4-byte alignment, and `<= 24 MiB` before committing under `stateLock`
 * with `stageGen`, `playGen`, `activePresetId`, `!destroyed`, and `!explicitlyStopped` guards.
 */
internal fun StereoMusicPlayer.runStageLocalNext(
    id: String,
    source: String,
    presetId: String,
    transitionStyleWire: String = "ALBUM_BREATHING_GAP",
): Pair<Boolean, String> {
    val cleanId = id.trim()
    if (cleanId.isEmpty()) {
        val playGen = synchronized(stateLock) {
            slotCoord.clearStagedReplayLocked()
            genGuard.currentPlayback()
        }
        pushState(expectedPlaybackGen = playGen)
        return true to "CLEARED"
    }
    val cleanSource = source.trim().lowercase()
    if (!MusicSessionCache.isSafeId(cleanId)) return false to "REJECTED"
    if (cleanSource != "favorite" && cleanSource != "cached") return false to "REJECTED"
    val style = when (transitionStyleWire.trim().uppercase()) {
        "HARMONIC_SOFT_BLEND" -> TrackTransitionStyle.HARMONIC_SOFT_BLEND
        else -> TrackTransitionStyle.ALBUM_BREATHING_GAP
    }
    val reservation = synchronized(stateLock) {
        slotCoord.beginStageLocalNextLocked(expectedPresetId = presetId)
    } ?: return false to "REJECTED"
    val submitted = submitSafe(cacheExecutor) {
        val loaded: Pair<Long, ByteArray>? = if (cleanSource == "favorite") {
            val meta = favorites.listFavorites().firstOrNull { it.id == cleanId }
            val pcm = if (meta != null) {
                favorites.loadFavoritePcmBounded(cleanId, MusicSessionCache.MAX_STAGED_WAV_BYTES)
            } else {
                null
            }
            if (meta != null && pcm != null) meta.seed to pcm else null
        } else {
            sessionCache.loadTrackPcmBounded(cleanId, MusicSessionCache.MAX_STAGED_WAV_BYTES)
                ?.let { (meta, pcm) -> meta.seed to pcm }
        }
        if (loaded == null) {
            val failed = synchronized(stateLock) {
                slotCoord.failStageLocalNextLocked(reservation, failedSegmentId = cleanId)
            }
            if (failed) {
                pushState(expectedPlaybackGen = reservation.playGen)
            }
            return@submitSafe
        }
        val (seed, pcm) = loaded
        val committed = synchronized(stateLock) {
            val activeSid = slotCoord.rollingSessionId.trim()
            val curPreset = slotCoord.activePresetId.trim()
            val samePreset = curPreset.isEmpty() ||
                reservation.presetId.isEmpty() ||
                curPreset == reservation.presetId
            val keepRolling = activeSid.isNotEmpty() && samePreset
            val seg = BufferedMusicSegment(
                segmentId = cleanId,
                presetId = reservation.presetId,
                seed = seed,
                pcm = pcm,
                rollingSessionId = if (keepRolling) activeSid else "",
                hasRollingReference = keepRolling,
                sourceKind = cleanSource,
                preferredTransitionStyle = style,
            )
            slotCoord.commitStagedReplayLocked(
                reservation = reservation,
                segment = seg,
                source = cleanSource,
                transitionStyle = style,
            )
        }
        if (committed) {
            pushState(expectedPlaybackGen = reservation.playGen)
        }
    }
    return if (submitted) true to "OK" else false to "REJECTED"
}

/** Records discrete listening feedback (`complete`, `replay`, `early_skip`) asynchronously on `cacheExecutor`. */
internal fun StereoMusicPlayer.runRecordTrackFeedback(id: String, source: String, event: String): Boolean {
    val cleanId = id.trim()
    val cleanEvent = event.trim().lowercase()
    if (!MusicSessionCache.isSafeId(cleanId)) return false
    if (cleanEvent != "complete" && cleanEvent != "replay" && cleanEvent != "early_skip") return false
    val cleanSource = source.trim().lowercase()
    return submitSafe(cacheExecutor) {
        when (cleanSource) {
            "favorite" -> favorites.recordFeedback(cleanId, cleanEvent)
            "cached" -> sessionCache.recordFeedback(cleanId, cleanEvent)
            else -> {
                if (!sessionCache.recordFeedback(cleanId, cleanEvent)) {
                    favorites.recordFeedback(cleanId, cleanEvent)
                }
            }
        }
    }
}

internal data class SaveFavoriteOutcome(
    val favorite: MusicFavoriteMeta?,
    val code: String,
)

private sealed class SaveFavoriteSource {
    data class PromoteCached(val cachedId: String) : SaveFavoriteSource()
    data class SavePcm(val pcm: ByteArray) : SaveFavoriteSource()
    data class Unavailable(val code: String) : SaveFavoriteSource()
}

internal fun StereoMusicPlayer.runSaveFavoriteWav(
    title: String,
    presetId: String,
    seed: Long,
    bpm: Int?,
    caption: String,
    seconds: Int = 30,
    lyricId: String? = null,
    fullSegment: Boolean = false,
    expectedSegmentId: String? = null,
    lyricRevision: Int? = null,
): SaveFavoriteOutcome {
    val cleanTarget = if (expectedSegmentId != null) {
        expectedSegmentId.trim().takeIf { it.isNotEmpty() && MusicSessionCache.isSafeId(it) }
            ?: return SaveFavoriteOutcome(null, "INVALID_TARGET")
    } else null
    if (cleanTarget != null) {
        if (backgroundCacheProducer.activeSegmentId() == cleanTarget) {
            return SaveFavoriteOutcome(null, "NOT_READY")
        }
        if (sessionCache.hasValidAsset(cleanTarget)) {
            val saved = sessionCache.promoteToFavorite(cleanTarget, favorites, titleOverride = title)
            return if (saved != null) SaveFavoriteOutcome(saved, "OK")
            else SaveFavoriteOutcome(null, "WRITE_FAILED")
        }
    }
    val source = synchronized(stateLock) {
        when {
            destroyed.get() -> SaveFavoriteSource.Unavailable("DESTROYED")
            cleanTarget != null -> {
                val bufNext = slotCoord.bufferedNext
                val live = sequenceOf(slotCoord.activeForegroundHandle, slotCoord.activePrebufferHandle)
                    .firstOrNull { it != null && it.segment.segmentId == cleanTarget }
                when {
                    bufNext?.segmentId == cleanTarget && bufNext.pcm.isNotEmpty() ->
                        SaveFavoriteSource.SavePcm(bufNext.pcm.copyOf())
                    live != null && (live.segment.isError() || live.segment.isCancelled()) ->
                        SaveFavoriteSource.Unavailable("STREAM_FAILED")
                    live != null && !live.segment.isEof() ->
                        SaveFavoriteSource.Unavailable("NOT_READY")
                    live != null -> {
                        val bytes = if (activeSeekBuffer.activeSegmentId() == cleanTarget) {
                            activeSeekBuffer.snapshotBytesForSegment(cleanTarget)
                        } else {
                            live.seekBuffer.snapshotBytes()
                        }
                        if (bytes.size >= StereoCrossfadeMixer.FRAME_BYTES) SaveFavoriteSource.SavePcm(bytes)
                        else SaveFavoriteSource.Unavailable("EMPTY_BUFFER")
                    }
                    slotCoord.activeSegmentId == cleanTarget -> when {
                        slotCoord.activeTrackSource == "cached" -> SaveFavoriteSource.PromoteCached(cleanTarget)
                        slotCoord.state == "error" -> SaveFavoriteSource.Unavailable("STREAM_FAILED")
                        else -> {
                            val pg = genGuard.currentPlayback()
                            val segPcm = activeSeekBuffer.snapshotCompleteBytesForSegment(pg, pg, cleanTarget)
                            if (segPcm.isNotEmpty()) SaveFavoriteSource.SavePcm(segPcm)
                            else SaveFavoriteSource.Unavailable("NOT_READY")
                        }
                    }
                    else -> SaveFavoriteSource.Unavailable("NOT_FOUND")
                }
            }
            else -> {
                val activeId = slotCoord.activeSegmentId
                if (slotCoord.activeTrackSource == "cached" && activeId.isNotBlank()) {
                    SaveFavoriteSource.PromoteCached(activeId)
                } else if (fullSegment) {
                    val pg = genGuard.currentPlayback()
                    val fgHandle = slotCoord.activeForegroundHandle
                    val fgIncomplete = fgHandle != null &&
                        fgHandle.segment.segmentId == activeId &&
                        (!fgHandle.segment.isEof() || fgHandle.segment.isError() || fgHandle.segment.isCancelled())
                    if (slotCoord.state == "generating" || slotCoord.state == "error" || fgIncomplete) {
                        SaveFavoriteSource.Unavailable("EMPTY_BUFFER")
                    } else {
                        val segPcm = activeSeekBuffer.snapshotCompleteBytesForSegment(pg, pg, activeId)
                        if (segPcm.isNotEmpty()) SaveFavoriteSource.SavePcm(segPcm)
                        else SaveFavoriteSource.Unavailable("EMPTY_BUFFER")
                    }
                } else {
                    val clip = rolling.snapshotLastSeconds(seconds.coerceIn(1, RollingStereoPcmBuffer.DEFAULT_SECONDS))
                    if (clip.isNotEmpty()) SaveFavoriteSource.SavePcm(clip)
                    else SaveFavoriteSource.Unavailable("EMPTY_BUFFER")
                }
            }
        }
    }
    return when (source) {
        is SaveFavoriteSource.PromoteCached -> {
            val saved = sessionCache.promoteToFavorite(source.cachedId, favorites, titleOverride = title)
            if (saved != null) SaveFavoriteOutcome(saved, "OK")
            else SaveFavoriteOutcome(null, if (cleanTarget != null) "WRITE_FAILED" else "NOT_FOUND")
        }
        is SaveFavoriteSource.SavePcm -> {
            val resolvedRev = lyricRevision?.takeIf { it >= 1 }
                ?: cleanTarget?.let { synchronized(stateLock) { segmentMetaById[it]?.lyricRevision } }
            val saved = runCatching {
                favorites.saveFavorite(
                    source.pcm, title, presetId, seed, bpm, caption,
                    lyricId = lyricId, lyricRevision = resolvedRev,
                )
            }.getOrNull()
            if (saved != null) SaveFavoriteOutcome(saved, "OK") else SaveFavoriteOutcome(null, "WRITE_FAILED")
        }
        is SaveFavoriteSource.Unavailable -> SaveFavoriteOutcome(null, source.code)
    }
}

internal fun StereoMusicPlayer.runLoadFavoriteMetaAndPcm(id: String): Pair<MusicFavoriteMeta, ByteArray>? {
    val meta = favorites.listFavorites().firstOrNull { it.id == id } ?: return null
    val pcm = favorites.loadFavoritePcmBounded(id, MusicSessionCache.MAX_STAGED_WAV_BYTES) ?: return null
    return meta to pcm
}
