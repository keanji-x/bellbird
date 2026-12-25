package io.bellbird.tts.music

import android.content.Context
import android.media.AudioTrack
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import io.bellbird.tts.MusicPlaybackService
import java.io.File
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong

internal fun parseNumericSegId(raw: String): Long? =
    raw.removePrefix("seg_").toLongOrNull() ?: raw.toLongOrNull()

internal enum class StartSegmentOutcome {
    STARTED,
    RELOADING,
    THERMAL_BLOCKED,
    FAILED,
}

/** 48 kHz Stereo `AudioTrack` player with serialized generation, prebuffering, 2 s equal-power crossfade, and 30 s ring buffer. */
internal class StereoMusicPlayer(
    internal val appContext: Context,
    private val emitEvent: (Map<String, Any?>) -> Unit,
) : MusicMediaCallback {
    private val mainHandler = Handler(Looper.getMainLooper())
    internal val favorites = MusicFavoritesStore(File(appContext.filesDir, "music_favorites"))
    internal val sessionCache = MusicSessionCache(File(appContext.filesDir, "music_session_cache"))
    internal val rolling = RollingStereoPcmBuffer()
    internal val activeSeekBuffer = GenerationGuardedSeekBuffer()
    internal val pendingSeekOffset = AtomicInteger(-1)
    internal val segmentMetaById = LinkedHashMap<String, TrackMetaSnapshot>(32, 0.75f, true)
    internal val maxSegmentMetaEntries = 16
    internal var lastPeaksUpdateMs: Long = 0L
    internal var lastCursorPersistMs: Long = 0L
    internal val cacheExecutor = Executors.newSingleThreadExecutor { Thread(it, "BellbirdMusicCache").apply { isDaemon = true } }
    internal val genExecutor = Executors.newSingleThreadExecutor { Thread(it, "BellbirdMusicGen").apply { isDaemon = true } }
    internal val warmupExecutor = Executors.newSingleThreadExecutor { Thread(it, "BellbirdMusicWarmup").apply { isDaemon = true } }
    internal val prebufferExecutor = Executors.newFixedThreadPool(2) { Thread(it, "BellbirdMusicPrebuf").apply { isDaemon = true } }
    internal val playExecutor = Executors.newSingleThreadExecutor { Thread(it, "BellbirdMusicPlay").apply { isDaemon = true } }
    internal val pollExecutor = Executors.newSingleThreadScheduledExecutor { Thread(it, "BellbirdMusicPoll").apply { isDaemon = true } }

    internal val genGuard = MusicGenerationGuard()
    internal val producerGen = AtomicLong(0L)
    internal val livenessTransitionSeq = AtomicLong(0L)
    internal val prebufferNpuHandoff = PrebufferNpuHandoff()
    internal val pauseSignal = PauseCrossfadeSignal()
    internal val thermalGate = MusicPrebufferThermalGate()
    internal val activePlayLoop = AtomicBoolean(false)
    internal val destroyed = AtomicBoolean(false)
    private val remoteActionSeq = AtomicLong(0L)
    private var snapshotSeq: Long = 0L
    @Volatile private var lastDispatchedStateSeq: Long = 0L
    @Volatile private var lastServiceDispatchedStateSeq: Long = 0L
    internal val stateLock = Any()
    internal val slotCoord: DualSlotPlaybackCoordinator = DualSlotPlaybackCoordinator(
        stateLock = stateLock,
        genGuard = genGuard,
        producerGen = producerGen,
        livenessTransitionSeq = livenessTransitionSeq,
        pauseSignal = pauseSignal,
        thermalGate = thermalGate,
        destroyed = destroyed,
        nowMs = SystemClock::elapsedRealtime,
        backgroundJobActive = { backgroundCacheProducer.isActive() },
    )
    internal val warmupCoord = MusicWarmupCoordinator(stateLock)
    internal val inFlightHandles = HashSet<StreamProducerHandle>()
    internal val streamDrainTracker = InFlightStreamTracker()
    internal val reloadDrainGate = ReloadDrainGate()
    internal val thermalHandles = ThermalMonitorHandles()
    internal val backgroundCacheProducer: BackgroundCacheProducer = BackgroundCacheProducer(
        appContext = appContext,
        mainHandler = mainHandler,
        stateLock = stateLock,
        sessionCache = sessionCache,
        warmupCoord = warmupCoord,
        prebufferNpuHandoff = prebufferNpuHandoff,
        streamDrainTracker = streamDrainTracker,
        admitLocked = {
            when {
                destroyed.get() -> "DESTROYED"
                reloadDrainGate.isDraining() -> "ENGINE_RELOADING"
                !thermalGate.canStartPrebuffer() -> "THERMAL_CRITICAL"
                slotCoord.transitionInProgress ||
                    slotCoord.launchingBufferedNext ||
                    slotCoord.pendingStreamingHandoff != null -> "ROLLING_ACTIVE"
                foregroundHoldsNpuLocked() -> "NPU_BUSY"
                else -> null
            }
        },
        onEvent = emitEvent,
    )
    internal var lastOsThermalStatus: Int = MusicThermalPolicy.STATUS_NONE
    internal var lastBatteryTenthsC: Int = -1
    internal var lastLoggedPrebufferLevel: String = ""
    internal var lastLoggedNpuThermalLevel: Int = -1
    private var lastServiceSyncMs: Long = 0L
    private var lastServiceState: String = ""
    private var lastServiceSegment: String = ""
    @Volatile internal var currentTrack: AudioTrack? = null

    init {
        MusicMediaHost.register(this)
        registerThermalMonitor()
    }

    internal fun submitSafe(executor: ExecutorService, block: () -> Unit): Boolean =
        synchronized(stateLock) { submitIfNotDestroyed(destroyed, executor, block) }

    internal fun submitTaskSafe(executor: ExecutorService, task: Runnable): Boolean =
        synchronized(stateLock) { submitRunnableIfNotDestroyed(destroyed, executor, task) }

    /** Lock-free cancel marks safe to invoke inside `withLivenessTransition`. */
    internal fun markAllHandlesCancelledLocked() {
        slotCoord.markSlotHandlesCancelledLocked()
        for (h in inFlightHandles) {
            h.markCancelled()
        }
    }

    internal fun cancelAllHandlesLocked() {
        slotCoord.cancelSlotHandlesLocked()
        for (h in inFlightHandles) {
            h.cancel()
        }
    }

    internal fun consumeForegroundEofGapMs(): Long =
        synchronized(stateLock) { slotCoord.consumeForegroundEofGapMsLocked() }

    internal fun pushState(
        remoteAction: String? = null,
        remoteHandled: Boolean = false,
        prebufferCancelled: Boolean = false,
        prebufferSegmentId: String = "",
        prebufferCancelReason: String? = null,
        expectedPlaybackGen: Long? = null,
        expectedPrebufferGen: Long? = null,
        forceServiceSync: Boolean = false,
        onlyIfGenerating: Boolean = false,
    ): Long? {
        // R2 P1-1 / R3 P2-2 / R3 P1-2: Verify playback/prebuffer generations, build snapshots,
        // allocate state-only monotonic eventSeq, and enqueue mainHandler.post strictly inside
        // stateLock so state snapshots never overtake each other in the main Looper.
        // One-shot commands (remoteAction, prebufferCancelled) carry no state eventSeq and are
        // never dropped by late-arriving regular state snapshots.
        val isOneShot = remoteAction != null || prebufferCancelled
        return synchronized(stateLock) {
            if (destroyed.get()) return@synchronized null
            if (expectedPlaybackGen != null && !genGuard.isPlaybackCurrent(expectedPlaybackGen)) {
                return@synchronized null
            }
            if (expectedPrebufferGen != null &&
                (expectedPlaybackGen == null || !genGuard.isPrebufferCurrent(expectedPlaybackGen, expectedPrebufferGen))
            ) {
                return@synchronized null
            }
            if (onlyIfGenerating && slotCoord.state != "generating") {
                return@synchronized null
            }
            val currentGen = genGuard.currentPlayback()
            val stateSeq: Long? = if (isOneShot) null else ++snapshotSeq
            val snapshot = slotCoord.buildStateSnapshotLocked()
            if (stateSeq != null) {
                snapshot["eventSeq"] = stateSeq
            }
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
            val mediaSnap = slotCoord.buildServiceSnapshotLocked()
            val now = System.currentTimeMillis()
            val shouldSyncService = !slotCoord.explicitlyStopped && (
                forceServiceSync ||
                    mediaSnap.state != lastServiceState ||
                    slotCoord.activeSegmentId != lastServiceSegment ||
                    (slotCoord.state == "playing" && now - lastServiceSyncMs >= 2_000L)
                )
            if (shouldSyncService) {
                lastServiceSyncMs = now
                lastServiceState = mediaSnap.state
                lastServiceSegment = slotCoord.activeSegmentId
                postStateSnapshot(
                    capturedPlaybackGen = currentGen,
                    capturedPrebufferGen = expectedPrebufferGen,
                    onlyIfGenerating = onlyIfGenerating,
                    stateSeq = stateSeq,
                    readLastDispatched = { lastServiceDispatchedStateSeq },
                    writeLastDispatched = { lastServiceDispatchedStateSeq = it },
                    dispatch = { MusicPlaybackService.syncState(appContext, mediaSnap) },
                )
            }
            postStateSnapshot(
                capturedPlaybackGen = currentGen,
                capturedPrebufferGen = expectedPrebufferGen,
                onlyIfGenerating = onlyIfGenerating,
                stateSeq = stateSeq,
                readLastDispatched = { lastDispatchedStateSeq },
                writeLastDispatched = { lastDispatchedStateSeq = it },
                dispatch = { emitEvent(snapshot) },
            )
            stateSeq
        }
    }

    private fun postStateSnapshot(
        capturedPlaybackGen: Long,
        capturedPrebufferGen: Long?,
        onlyIfGenerating: Boolean,
        stateSeq: Long?,
        readLastDispatched: () -> Long,
        writeLastDispatched: (Long) -> Unit,
        dispatch: () -> Unit,
    ) {
        mainHandler.post {
            val allowed = synchronized(stateLock) {
                val ok = shouldDispatchSnapshot(
                    capturedPlaybackGen = capturedPlaybackGen,
                    currentPlaybackGen = genGuard.currentPlayback(),
                    destroyed = destroyed.get(),
                    onlyIfGenerating = onlyIfGenerating,
                    currentState = slotCoord.state,
                    capturedPrebufferGen = capturedPrebufferGen,
                    currentPrebufferGen = genGuard.currentPrebuffer(),
                    eventSeq = stateSeq,
                    lastDispatchedSeq = readLastDispatched(),
                )
                if (ok && stateSeq != null) {
                    writeLastDispatched(stateSeq)
                }
                ok
            }
            if (allowed) {
                dispatch()
            }
        }
    }

    override fun onRemotePlay() {
        resumeUnified(remoteAction = "play", emitEvent = true)
    }

    private fun executeCrossfadePlan(plan: DualSlotPlaybackCoordinator.CrossfadePlan): Pair<Boolean, String> = when (plan) {
        is DualSlotPlaybackCoordinator.CrossfadePlan.Rejected -> false to plan.code
        DualSlotPlaybackCoordinator.CrossfadePlan.SignaledLoop -> {
            synchronized(stateLock) { slotCoord.activeForegroundHandle?.segment }?.wake()
            true to "OK"
        }
        is DualSlotPlaybackCoordinator.CrossfadePlan.LaunchBuffered -> {
            val item = ActivePlayItem.Buffered(plan.segment, 0, isPrebuffered = true)
            if (!submitSafe(playExecutor) { launchTrackLoop(item, plan.playGen) }) {
                synchronized(stateLock) { slotCoord.launchingBufferedNext = false }
                false to "DESTROYED"
            } else {
                true to "OK"
            }
        }
        is DualSlotPlaybackCoordinator.CrossfadePlan.LaunchStreaming -> {
            val item = ActivePlayItem.Streaming(plan.handle)
            if (!submitSafe(playExecutor) { launchTrackLoop(item, plan.playGen) }) {
                synchronized(stateLock) {
                    slotCoord.launchingBufferedNext = false
                    if (slotCoord.activeForegroundHandle === plan.handle) {
                        slotCoord.activeForegroundHandle = null
                    }
                }
                plan.handle.cancel()
                false to "DESTROYED"
            } else {
                true to "OK"
            }
        }
    }

    // R4 P1-1 / R2 P2-1: Single unified resume path selecting and reserving any LAUNCH_BUFFERED
    // candidate atomically inside the same stateLock critical section.
    private fun resumeUnified(remoteAction: String?, emitEvent: Boolean): Long? {
        if (destroyed.get()) return null
        val resolution = synchronized(stateLock) {
            slotCoord.resolveResumeLocked(
                remoteAction = remoteAction,
                activePlayLoop = activePlayLoop.get(),
                onPlayTrack = { runCatching { currentTrack?.play() } },
            )
        }
        if (resolution.shouldReturnNull) return null
        var remoteHandled = resolution.remoteHandled
        var changedToWait = resolution.changedToWait
        val planToRun = resolution.launchPlan
        if (planToRun != null) {
            val (ok, _) = executeCrossfadePlan(planToRun)
            if (!ok) {
                synchronized(stateLock) {
                    if (!destroyed.get() && (slotCoord.prebufferInFlight || backgroundCacheProducer.isActive())) {
                        changedToWait = true
                        remoteHandled = true
                    } else {
                        remoteHandled = false
                    }
                }
            }
        }
        return if (emitEvent) {
            pushState(
                remoteAction = remoteAction,
                remoteHandled = remoteHandled,
                forceServiceSync = (remoteAction != null || planToRun != null || changedToWait),
            )
        } else {
            synchronized(stateLock) { snapshotSeq }
        }
    }

    override fun onRemotePause() {
        pauseUnified(remoteAction = "pause", emitEvent = true)
    }

    private fun pauseUnified(remoteAction: String?, emitEvent: Boolean) {
        if (destroyed.get()) return
        val cursorPair: Pair<String, Long>?
        val pauseRes = synchronized(stateLock) {
            cursorPair = if (slotCoord.activeSegmentId.isNotBlank()) {
                slotCoord.activeSegmentId to slotCoord.positionMs
            } else null
            slotCoord.resolvePauseLocked(
                onPauseTrack = { runCatching { currentTrack?.pause() } },
            )
        }
        cursorPair?.let { persistCursorAsync(it.first, it.second) }
        if (emitEvent) {
            pushState(
                remoteAction = remoteAction,
                remoteHandled = remoteAction != null,
                forceServiceSync = (remoteAction != null || pauseRes.isLatePrebufferPause),
            )
        }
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

    fun getState(): Map<String, Any?> = synchronized(stateLock) {
        slotCoord.buildStateSnapshotLocked()
    }

    internal fun foregroundHoldsNpuLocked(): Boolean {
        val fg = slotCoord.activeForegroundHandle
        if (fg != null && !fg.npuReleased && !fg.segment.isEof() && !fg.segment.isError() && !fg.segment.isCancelled()) {
            return true
        }
        val pb = slotCoord.activePrebufferHandle
        return pb != null && !pb.npuReleased && !pb.segment.isEof() && !pb.segment.isError() && !pb.segment.isCancelled()
    }

    fun renderToCache(
        requestJson: String, segmentId: String, presetId: String, seed: Long,
        lyricId: String? = null, jobId: String? = null, sessionEpoch: Long = 0L,
        lyricRevision: Int? = null,
    ): BackgroundStartOutcome =
        backgroundCacheProducer.start(requestJson, segmentId, presetId, seed, lyricId, jobId, sessionEpoch, lyricRevision)

    fun cancelBackgroundJob(jobId: String? = null, minSessionEpoch: Long = 0L): Boolean =
        backgroundCacheProducer.cancel(jobId = jobId, minSessionEpoch = minSessionEpoch, reason = "cancelled")

    fun warmup(requestJson: String, presetId: String) = runWarmup(requestJson, presetId)

    fun startSegment(
        requestJson: String,
        segmentId: String,
        presetId: String,
        seed: Long,
        lyricId: String? = null,
        lyricRevision: Int? = null,
    ): StartSegmentOutcome = runStartSegment(requestJson, segmentId, presetId, seed, lyricId, lyricRevision)

    fun prebufferNext(
        requestJson: String,
        segmentId: String,
        presetId: String,
        seed: Long,
        lyricId: String? = null,
        lyricRevision: Int? = null,
    ) = runPrebufferNext(requestJson, segmentId, presetId, seed, lyricId, lyricRevision)

    fun crossfadeToNext(automatic: Boolean = false): Pair<Boolean, String> {
        val plan = synchronized(stateLock) {
            slotCoord.prepareCrossfadeOrPromotionLocked(
                automatic = automatic,
                activePlayLoop = activePlayLoop.get(),
                onPlayExistingTrack = { runCatching { currentTrack?.play() } },
            )
        }
        return executeCrossfadePlan(plan)
    }

    fun pause(emitEvent: Boolean = true) {
        pauseUnified(remoteAction = null, emitEvent = emitEvent)
    }

    fun resume(emitEvent: Boolean = true): Long? =
        resumeUnified(remoteAction = null, emitEvent = emitEvent)

    fun stop(emitIdle: Boolean = true) {
        val cursorPair: Pair<String, Long>?
        synchronized(stateLock) {
            cursorPair = if (slotCoord.activeSegmentId.isNotBlank() && slotCoord.positionMs > 0L) {
                slotCoord.activeSegmentId to slotCoord.positionMs
            } else null
            withLivenessTransition(livenessTransitionSeq) {
                genGuard.invalidateAll()
                producerGen.incrementAndGet()
                markAllHandlesCancelledLocked()
            }
            slotCoord.explicitlyStopped = true
            pauseSignal.reset()
            thermalGate.wakeAll()
            prebufferNpuHandoff.wakeAll()
            warmupCoord.cancelActive()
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
            // Keep seek buffer cursor clean only when explicitly stopping foreground.
            pendingSeekOffset.set(-1)
            // Never call track.release() concurrently; owning playLoop releases it in finally.
            runCatching { currentTrack?.pause() }
            slotCoord.state = "idle"
            slotCoord.amplitude = 0.0
            slotCoord.positionMs = 0L
            slotCoord.durationMs = 0L
            slotCoord.resetRollingStateLocked()
        }
        cursorPair?.let { persistCursorAsync(it.first, it.second) }
        backgroundCacheProducer.cancel(reason = "stopped")
        MusicPlaybackService.stopService(appContext)
        if (emitIdle) pushState(forceServiceSync = true)
    }

    /** Seeks within the active seekable PCM buffer (or updates cached session cursor when idle). */
    fun seekToMs(positionMs: Long): Boolean {
        var cursorToPersist: Pair<String, Long>? = null
        val ok = synchronized(stateLock) {
            if (destroyed.get()) return@synchronized false
            if (activeSeekBuffer.bufferedBytes() >= StereoCrossfadeMixer.FRAME_BYTES &&
                slotCoord.activeSegmentId.isNotBlank() &&
                activeSeekBuffer.activeSegmentId() == slotCoord.activeSegmentId &&
                slotCoord.state != "idle" &&
                slotCoord.state != "error"
            ) {
                val maxMs = activeSeekBuffer.bufferedMs()
                val clampedMs = positionMs.coerceIn(0L, maxMs)
                val targetOffset = activeSeekBuffer.seekToMs(clampedMs)
                pendingSeekOffset.set(targetOffset)
                slotCoord.positionMs = clampedMs
                cursorToPersist = slotCoord.activeSegmentId to clampedMs
                pauseSignal.wake()
                slotCoord.activeForegroundHandle?.segment?.wake()
                true
            } else {
                if (slotCoord.state == "generating") {
                    return@synchronized false
                }
                val history = sessionCache.loadHistory()
                val lastId = history.lastTrackId
                if (lastId != null) {
                    val track = history.tracks.firstOrNull { it.id == lastId }
                    val clampedMs = if (track != null && track.durationMs > 0L) {
                        positionMs.coerceIn(0L, track.durationMs)
                    } else {
                        positionMs.coerceAtLeast(0L)
                    }
                    slotCoord.positionMs = clampedMs
                    cursorToPersist = lastId to clampedMs
                    true
                } else {
                    cursorToPersist = null
                    false
                }
            }
        }
        if (ok) {
            cursorToPersist?.let { persistCursorAsync(it.first, it.second) }
            pushState(forceServiceSync = true)
        }
        return ok
    }

    fun getSessionHistory(): Map<String, Any?> = sessionCache.loadHistory().toMap()

    fun loadCachedTrackPcm(id: String): Pair<CachedTrackMeta, ByteArray>? =
        sessionCache.loadTrackPcmBounded(id, MusicSessionCache.MAX_STAGED_WAV_BYTES)

    fun touchCachedTrack(id: String) {
        if (id.isNotBlank()) {
            sessionCache.touch(id)
        }
    }

    fun promoteCachedToFavorite(id: String): MusicFavoriteMeta? =
        sessionCache.promoteToFavorite(id, favorites)


    fun stageLocalNext(
        id: String,
        source: String,
        presetId: String,
        transitionStyleWire: String = "ALBUM_BREATHING_GAP",
    ): Pair<Boolean, String> = runStageLocalNext(id, source, presetId, transitionStyleWire)

    fun recordTrackFeedback(id: String, source: String, event: String): Boolean =
        runRecordTrackFeedback(id, source, event)

    /** Acquires a ref-counted hot-reload drain/reload barrier (pair with [endReloadDrain] in `finally`). */
    fun beginReloadDrain() {
        synchronized(stateLock) { reloadDrainGate.begin() }
    }

    /** Releases a hot-reload drain/reload barrier acquired via [beginReloadDrain]. */
    fun endReloadDrain() {
        synchronized(stateLock) { reloadDrainGate.end() }
    }

    /**
     * Stops playback and waits up to [timeoutMs] for all in-flight warmup tickets and
     * foreground/prebuffer native streams to finish tearing down native handles before
     * returning (never holds `stateLock` across waits; preserves interrupt flag).
     */
    fun stopAndAwaitStreamsIdle(emitIdle: Boolean = true, timeoutMs: Long = 2_000L): Boolean {
        val deadlineNs = System.nanoTime() + TimeUnit.MILLISECONDS.toNanos(timeoutMs.coerceAtLeast(0L))
        synchronized(stateLock) {
            reloadDrainGate.begin()
            backgroundCacheProducer.cancel(reason = "reloading")
        }
        try {
            stop(emitIdle = false)
            if (emitIdle) {
                // Emit explicit remoteAction="stop" so Flutter sets _explicitlyStopped=true and
                // _continuousRadioActive=false instead of treating plain "idle" as natural EOF.
                pushState(remoteAction = "stop", remoteHandled = true, forceServiceSync = true)
            }
            val warmupWaitMs = TimeUnit.NANOSECONDS.toMillis((deadlineNs - System.nanoTime()).coerceAtLeast(0L))
            val warmupIdle = warmupCoord.awaitAllIdle(warmupWaitMs)
            val streamsWaitMs = TimeUnit.NANOSECONDS.toMillis((deadlineNs - System.nanoTime()).coerceAtLeast(0L))
            val streamsIdle = streamDrainTracker.awaitIdle(streamsWaitMs)
            return warmupIdle && streamsIdle
        } finally {
            endReloadDrain()
        }
    }

    fun saveFavoriteWav(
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
    ): SaveFavoriteOutcome = runSaveFavoriteWav(
        title, presetId, seed, bpm, caption, seconds, lyricId, fullSegment, expectedSegmentId, lyricRevision,
    )

    fun listFavorites(): List<Map<String, Any?>> = favorites.listFavorites().map { it.toMap() }

    fun deleteFavorite(id: String): Boolean = favorites.deleteFavorite(id)

    /** Reserve a fresh playback generation synchronously before reading a favorite/cached WAV off disk. */
    fun reservePlaybackGeneration(preserveRolling: Boolean = false): Long = synchronized(stateLock) {
        if (destroyed.get() || reloadDrainGate.isDraining()) return@synchronized -1L
        val myPlayGen = withLivenessTransition(livenessTransitionSeq) {
            val g = genGuard.nextPlayback()
            producerGen.incrementAndGet()
            markAllHandlesCancelledLocked()
            g
        }
        val keepRolling = preserveRolling && slotCoord.rollingSessionId.trim().isNotEmpty()
        val prevRollingDurMs = if (keepRolling) {
            slotCoord.pendingRollingFromDurationMs.takeIf { it > 0L }
                ?: slotCoord.durationMs.takeIf { it > 0L }
                ?: slotCoord.positionMs
        } else 0L
        slotCoord.explicitlyStopped = false
        pauseSignal.reset()
        prebufferNpuHandoff.wakeAll()
        warmupCoord.cancelActive()
        cancelAllHandlesLocked()
        slotCoord.clearPrebufferLocked()
        slotCoord.clearStagedReplayLocked()
        slotCoord.bufferingPaused = false
        slotCoord.promotedBuffering = false
        slotCoord.npuReleased = false
        slotCoord.renderComplete = false
        slotCoord.transitionInProgress = false
        slotCoord.lastHandoffCompletedAtMs = 0L
        slotCoord.lastForegroundEofMs = 0L
        rolling.clear()
        pendingSeekOffset.set(-1)
        slotCoord.seekableMs = 0L
        slotCoord.waveformPeaks = emptyList()
        runCatching { currentTrack?.pause() }
        slotCoord.lastError = null
        slotCoord.state = "idle"
        slotCoord.amplitude = 0.0
        slotCoord.positionMs = 0L
        slotCoord.durationMs = 0L
        if (keepRolling) {
            slotCoord.pendingRollingFromDurationMs = prevRollingDurMs
        } else {
            slotCoord.resetRollingStateLocked()
        }
        myPlayGen
    }

    fun loadFavoritePcm(id: String): ByteArray? =
        favorites.loadFavoritePcmBounded(id, MusicSessionCache.MAX_STAGED_WAV_BYTES)

    fun loadFavoriteMetaAndPcm(id: String): Pair<MusicFavoriteMeta, ByteArray>? =
        runLoadFavoriteMetaAndPcm(id)

    /** Commit a pre-loaded favorite or cached PCM clip only if [reservedGen] is still active. */
    fun playPcmForGeneration(
        reservedGen: Long,
        segmentId: String,
        pcm: ByteArray,
        presetId: String = "favorite",
        seed: Long = 0L,
        startPositionMs: Long = 0L,
        sourceKind: String = "favorite",
        continuousRadio: Boolean = false,
    ): Boolean {
        if (reservedGen <= 0L || pcm.size < StereoCrossfadeMixer.FRAME_BYTES) return false
        val alignedLen = (pcm.size / StereoCrossfadeMixer.FRAME_BYTES) * StereoCrossfadeMixer.FRAME_BYTES
        val alignedPcm = if (alignedLen == pcm.size) pcm else pcm.copyOf(alignedLen)
        val maxOffset = (alignedLen - StereoCrossfadeMixer.FRAME_BYTES).coerceAtLeast(0)
        val rawOffset = (startPositionMs.coerceAtLeast(0L) *
            StereoCrossfadeMixer.SAMPLE_RATE.toLong() *
            StereoCrossfadeMixer.FRAME_BYTES / 1000L)
            .coerceIn(0L, maxOffset.toLong())
            .toInt()
        val alignedOffset = (rawOffset / StereoCrossfadeMixer.FRAME_BYTES) * StereoCrossfadeMixer.FRAME_BYTES
        return synchronized(stateLock) {
            if (destroyed.get() || !genGuard.isPlaybackCurrent(reservedGen)) {
                false
            } else {
                val activeSid = slotCoord.rollingSessionId.trim()
                val curPreset = slotCoord.activePresetId.trim()
                val samePreset = curPreset.isEmpty() || presetId.isBlank() || curPreset == presetId.trim()
                val keepRolling = continuousRadio && activeSid.isNotEmpty() && samePreset
                val fromMs = slotCoord.pendingRollingFromDurationMs
                slotCoord.pendingRollingFromDurationMs = 0L
                backgroundCacheProducer.clearLastCommittedRollingSession()
                val pendingRolling = if (keepRolling) {
                    RollingHandoffCommit(
                        fromRollingSessionId = activeSid,
                        toRollingSessionId = activeSid,
                        toHasRollingReference = true,
                        fromDurationMs = fromMs,
                        overlapMs = 0L,
                    )
                } else {
                    slotCoord.resetRollingStateLocked()
                    null
                }
                val seg = BufferedMusicSegment(
                    segmentId = segmentId,
                    presetId = presetId,
                    seed = seed,
                    pcm = alignedPcm,
                    rollingSessionId = if (keepRolling) activeSid else "",
                    hasRollingReference = keepRolling,
                    sourceKind = sourceKind,
                    continuousRadio = continuousRadio,
                )
                slotCoord.explicitlyStopped = false
                slotCoord.activeTrackSource = sourceKind
                slotCoord.activeContinuousRadio = continuousRadio
                resetSeekBufferLocked(reservedGen, segmentId, alignedPcm)
                slotCoord.positionMs = bytesToDurationMs(alignedOffset.toLong())
                submitIfNotDestroyed(destroyed, playExecutor) {
                    launchTrackLoop(
                        ActivePlayItem.Buffered(
                            seg,
                            alignedOffset,
                            isPrebuffered = false,
                            pendingRolling = pendingRolling,
                        ),
                        reservedGen,
                    )
                }
            }
        }
    }

    fun playFavorite(
        id: String,
        presetId: String? = null,
        continuousRadio: Boolean = false,
    ): Boolean {
        val reservedGen = reservePlaybackGeneration()
        if (reservedGen <= 0L) return false
        val loaded = loadFavoriteMetaAndPcm(id) ?: return false
        val resolvedPreset = presetId?.trim()?.takeIf { it.isNotEmpty() }
            ?: loaded.first.presetId.ifBlank { "favorite" }
        return playPcmForGeneration(
            reservedGen = reservedGen,
            segmentId = id,
            pcm = loaded.second,
            presetId = resolvedPreset,
            seed = loaded.first.seed,
            sourceKind = "favorite",
            continuousRadio = continuousRadio,
        )
    }

    fun destroy() {
        synchronized(stateLock) {
            if (destroyed.getAndSet(true)) return
            withLivenessTransition(livenessTransitionSeq) {
                genGuard.invalidateAll()
                producerGen.incrementAndGet()
                markAllHandlesCancelledLocked()
            }
            slotCoord.explicitlyStopped = true
            pauseSignal.reset()
            thermalGate.wakeAll()
            prebufferNpuHandoff.wakeAll()
            warmupCoord.cancelActive()
            warmupCoord.clearWarmed()
            cancelAllHandlesLocked()
            slotCoord.clearPrebufferLocked()
            slotCoord.clearStagedReplayLocked()
            slotCoord.bufferingPaused = false
            slotCoord.promotedBuffering = false
            rolling.clear()
            // Never call track.release() concurrently; owning playLoop releases it in finally.
            runCatching { currentTrack?.pause() }
            slotCoord.npuReleased = false
            slotCoord.renderComplete = false
            slotCoord.transitionInProgress = false
            slotCoord.lastHandoffCompletedAtMs = 0L
            slotCoord.lastForegroundEofMs = 0L
            slotCoord.state = "idle"
            slotCoord.amplitude = 0.0
            slotCoord.positionMs = 0L
            slotCoord.durationMs = 0L
            slotCoord.resetRollingStateLocked()
            pollExecutor.shutdownNow()
            val drainedGen = genExecutor.shutdownNow()
            val drainedWarmup = warmupExecutor.shutdownNow()
            val drainedPrebuffer = prebufferExecutor.shutdownNow()
            playExecutor.shutdownNow()
            cacheExecutor.shutdown()
            warmupCoord.finishDrainedRunnables(drainedWarmup)
            warmupCoord.finishDrainedRunnables(drainedPrebuffer)
            cleanupDrainedStreamRunnables(drainedGen)
            cleanupDrainedStreamRunnables(drainedPrebuffer)
        }
        // Each producer handle owns and frees its own native stream & cancel token in finally
        // once cancel() unwinds read_pcm_into (zero UAF / double-free).
        backgroundCacheProducer.destroy()
        MusicMediaHost.unregister(this)
        unregisterThermalMonitor()
        MusicPlaybackService.stopService(appContext)
    }

    internal companion object {
        fun segField(segmentId: String): String =
            parseNumericSegId(segmentId)?.takeIf { it >= 0L }?.let { " seg=$it" }.orEmpty()

        fun normalizeWarmupPerfOutcome(raw: String): String = when {
            raw == "ok" -> "ok"
            raw == "done" -> "done"
            raw == "cancelled" || raw == "cancel" -> "cancel"
            raw == "skipped" || raw == "busy" || raw == "superseded" ||
                raw == "not_ready" || raw == "not_music" -> "rejected"
            raw == "error" || raw == "token_failed" ||
                raw.startsWith("open_failed_") || raw.startsWith("read_failed_") -> "error"
            else -> "incomplete"
        }
    }
}
