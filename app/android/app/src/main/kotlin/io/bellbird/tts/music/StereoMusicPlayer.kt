package io.bellbird.tts.music

import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioTrack
import android.os.BatteryManager
import android.os.Build
import android.os.Handler
import android.os.Looper
import android.os.PowerManager
import android.os.SystemClock
import android.util.Log
import io.bellbird.tts.EngineBridge
import io.bellbird.tts.MusicPlaybackService
import io.bellbird.tts.diagnostics.BellbirdPerfLog
import io.bellbird.tts.engine.PlaybackAdmission
import java.io.File
import java.nio.ByteBuffer
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.RejectedExecutionException
import java.util.concurrent.ScheduledFuture
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong

internal fun parseNumericSegId(raw: String): Long? =
    raw.removePrefix("seg_").toLongOrNull() ?: raw.toLongOrNull()

internal enum class StartSegmentOutcome {
    STARTED,
    RELOADING,
    FAILED,
}

/** 48 kHz Stereo `AudioTrack` player with serialized generation, prebuffering, 2 s equal-power crossfade, and 30 s ring buffer. */
internal class StereoMusicPlayer(
    private val appContext: Context,
    private val emitEvent: (Map<String, Any?>) -> Unit,
) : MusicMediaCallback {
    private val mainHandler = Handler(Looper.getMainLooper())
    private val favorites = MusicFavoritesStore(File(appContext.filesDir, "music_favorites"))
    private val sessionCache = MusicSessionCache(File(appContext.filesDir, "music_session_cache"))
    private val rolling = RollingStereoPcmBuffer()
    private val activeSeekBuffer = GenerationGuardedSeekBuffer()
    private val pendingSeekOffset = AtomicInteger(-1)
    private val segmentMetaById = LinkedHashMap<String, TrackMetaSnapshot>(32, 0.75f, true)
    private val maxSegmentMetaEntries = 16
    private var lastPeaksUpdateMs: Long = 0L
    private var lastCursorPersistMs: Long = 0L
    private val cacheExecutor = Executors.newSingleThreadExecutor { Thread(it, "BellbirdMusicCache").apply { isDaemon = true } }
    private val genExecutor = Executors.newSingleThreadExecutor { Thread(it, "BellbirdMusicGen").apply { isDaemon = true } }
    private val warmupExecutor = Executors.newSingleThreadExecutor { Thread(it, "BellbirdMusicWarmup").apply { isDaemon = true } }
    private val prebufferExecutor = Executors.newFixedThreadPool(2) { Thread(it, "BellbirdMusicPrebuf").apply { isDaemon = true } }
    private val playExecutor = Executors.newSingleThreadExecutor { Thread(it, "BellbirdMusicPlay").apply { isDaemon = true } }
    private val pollExecutor = Executors.newSingleThreadScheduledExecutor { Thread(it, "BellbirdMusicPoll").apply { isDaemon = true } }

    private val genGuard = MusicGenerationGuard()
    private val producerGen = AtomicLong(0L)
    private val livenessTransitionSeq = AtomicLong(0L)
    private val prebufferNpuHandoff = PrebufferNpuHandoff()
    private val pauseSignal = PauseCrossfadeSignal()
    private val thermalGate = MusicPrebufferThermalGate()
    private val activePlayLoop = AtomicBoolean(false)
    private val destroyed = AtomicBoolean(false)
    private val remoteActionSeq = AtomicLong(0L)
    private var snapshotSeq: Long = 0L
    @Volatile private var lastDispatchedStateSeq: Long = 0L
    @Volatile private var lastServiceDispatchedStateSeq: Long = 0L
    private val stateLock = Any()
    private val slotCoord = DualSlotPlaybackCoordinator(
        stateLock = stateLock,
        genGuard = genGuard,
        producerGen = producerGen,
        livenessTransitionSeq = livenessTransitionSeq,
        pauseSignal = pauseSignal,
        thermalGate = thermalGate,
        destroyed = destroyed,
        nowMs = SystemClock::elapsedRealtime,
    )
    private val warmupCoord = MusicWarmupCoordinator(stateLock)
    private val inFlightHandles = HashSet<StreamProducerHandle>()
    private val streamDrainTracker = InFlightStreamTracker()
    private val reloadDrainGate = ReloadDrainGate()
    private var powerManager: PowerManager? = null
    private var thermalListener: Any? = null
    private var batteryReceiver: BroadcastReceiver? = null
    private var lastOsThermalStatus: Int = MusicThermalPolicy.STATUS_NONE
    private var lastBatteryTenthsC: Int = -1
    private var lastLoggedPrebufferLevel: String = ""
    private var lastLoggedNpuThermalLevel: Int = -1
    private var lastServiceSyncMs: Long = 0L
    private var lastServiceState: String = ""
    private var lastServiceSegment: String = ""

    init {
        MusicMediaHost.register(this)
        val initialBatteryTenths = EngineBridge.readBatteryTemperatureTenthsC(appContext)
        var initialOsStatus = MusicThermalPolicy.STATUS_NONE
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            runCatching {
                val pm = appContext.getSystemService(PowerManager::class.java)
                if (pm != null) {
                    powerManager = pm
                    initialOsStatus = pm.currentThermalStatus
                    val listener = PowerManager.OnThermalStatusChangedListener { status ->
                        handleOsThermalStatusChanged(status)
                    }
                    pm.addThermalStatusListener(listener)
                    thermalListener = listener
                }
            }
        }
        handleThermalInputsChanged(initialOsStatus, initialBatteryTenths, emitUpdate = false)
        runCatching {
            val receiver = object : BroadcastReceiver() {
                override fun onReceive(context: Context?, intent: Intent?) {
                    if (intent?.action != Intent.ACTION_BATTERY_CHANGED) return
                    val temp = intent.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, -1)
                    if (temp > 0) {
                        handleBatteryTemperatureChanged(temp)
                    }
                }
            }
            val filter = IntentFilter(Intent.ACTION_BATTERY_CHANGED)
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                appContext.registerReceiver(receiver, filter, Context.RECEIVER_NOT_EXPORTED)
            } else {
                appContext.registerReceiver(receiver, filter)
            }
            batteryReceiver = receiver
        }
    }

    private fun submitSafe(executor: ExecutorService, block: () -> Unit): Boolean =
        synchronized(stateLock) { submitIfNotDestroyed(destroyed, executor, block) }

    private fun submitTaskSafe(executor: ExecutorService, task: Runnable): Boolean =
        synchronized(stateLock) { submitRunnableIfNotDestroyed(destroyed, executor, task) }

    /** Lock-free cancel marks safe to invoke inside `withLivenessTransition`. */
    private fun markAllHandlesCancelledLocked() {
        slotCoord.markSlotHandlesCancelledLocked()
        for (h in inFlightHandles) {
            h.markCancelled()
        }
    }

    private fun cancelAllHandlesLocked() {
        slotCoord.cancelSlotHandlesLocked()
        for (h in inFlightHandles) {
            h.cancel()
        }
    }

    private fun consumeForegroundEofGapMs(): Long =
        synchronized(stateLock) { slotCoord.consumeForegroundEofGapMsLocked() }

    private fun launchEagerPromotedForeground(
        handle: StreamProducerHandle,
        stopPoller: () -> Unit,
    ) {
        stopPoller()
        val gapMs = consumeForegroundEofGapMs()
        val segPart = segField(handle.segment.segmentId)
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

    private fun handleEagerPromotedExit(track: AudioTrack, eager: StreamProducerHandle) {
        runCatching { track.stop() }
        Log.i(
            "BellbirdMusic",
            "promote_buffering seg=${eager.segment.segmentId} npu_released=${eager.npuReleased} gate_opened=${eager.startGateOpened}",
        )
        BellbirdPerfLog.emit {
            "ev=play_state t_ms=${BellbirdPerfLog.nowMs()} state=promote role=bg${segField(eager.segment.segmentId)} gap_ms=-1 buf_ms=${eager.segment.appendedDurationMs}"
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

    @Volatile private var currentTrack: AudioTrack? = null

    /** P1-6 / R2 P1-4 / R3 P1-1: Atomically verify playback generation, optional producer generation,
     *  and optional streaming segment identity under `stateLock` before transitioning to `error`
     *  and cancelling tokens/prebuffers so late A producers can never abort B or C. */
    private fun abortPlaybackFailure(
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

    private enum class ThermalUpdateSource { INIT, OS, BATTERY }

    // R3 P1-4: Serialize thermal status updates, active prebuffer invalidation,
    // and bufferedNext commits under the SAME stateLock.
    private fun handleOsThermalStatusChanged(osStatus: Int) {
        val batteryTenths = synchronized(stateLock) { lastBatteryTenthsC }
        handleThermalInputsChanged(osStatus, batteryTenths, source = ThermalUpdateSource.OS)
    }

    private fun handleBatteryTemperatureChanged(batteryTenthsC: Int) {
        val osStatus = synchronized(stateLock) { lastOsThermalStatus }
        handleThermalInputsChanged(osStatus, batteryTenthsC, source = ThermalUpdateSource.BATTERY)
    }

    private fun handleThermalInputsChanged(
        osStatus: Int,
        batteryTenthsC: Int,
        emitUpdate: Boolean = true,
        source: ThermalUpdateSource = ThermalUpdateSource.INIT,
    ) {
        val effectiveNpuLevel: Int
        val resolvedBatteryTenths: Int
        val shouldLog: Boolean
        val decision = synchronized(stateLock) {
            lastOsThermalStatus = osStatus
            if (batteryTenthsC > 0) {
                lastBatteryTenthsC = batteryTenthsC
            }
            resolvedBatteryTenths = lastBatteryTenthsC
            effectiveNpuLevel = MusicThermalPolicy.effectiveThermalLevel(osStatus, resolvedBatteryTenths)
            val d = slotCoord.handleThermalStateChangedLocked(
                osStatus = osStatus,
                batteryTenthsC = resolvedBatteryTenths,
                onPerfDegraded = { warmupCoord.cancelActive() },
            )
            shouldLog = !d.ignored && (
                d.levelName != lastLoggedPrebufferLevel ||
                    effectiveNpuLevel != lastLoggedNpuThermalLevel
                )
            if (shouldLog) {
                lastLoggedPrebufferLevel = d.levelName
                lastLoggedNpuThermalLevel = effectiveNpuLevel
            }
            d
        }
        if (decision.ignored) return
        when (source) {
            ThermalUpdateSource.OS -> EngineBridge.updateOsThermalStatus(osStatus)
            ThermalUpdateSource.BATTERY -> EngineBridge.updateBatteryTemperatureTenthsC(batteryTenthsC)
            ThermalUpdateSource.INIT -> EngineBridge.updateThermalInputs(
                osStatus = osStatus,
                batteryTenthsC = resolvedBatteryTenths,
                isLiveOs = false,
                isLiveBattery = false,
            )
        }
        if (shouldLog) {
            val tempLabel = if (resolvedBatteryTenths > 0) {
                "${resolvedBatteryTenths / 10}.${resolvedBatteryTenths % 10}"
            } else {
                "na"
            }
            Log.i(
                "BellbirdMusic",
                "thermal_change os_status=$osStatus batt_c=$tempLabel npu_level=$effectiveNpuLevel level=${decision.levelName} allow_prebuf=${!decision.isCritical}",
            )
            BellbirdPerfLog.emit {
                val batPart = if (resolvedBatteryTenths > 0) " bat_c=$tempLabel" else ""
                val effPart = if (effectiveNpuLevel in 0..3) " eff=$effectiveNpuLevel" else ""
                "ev=thermal t_ms=${BellbirdPerfLog.nowMs()} os=$osStatus$batPart$effPart"
            }
        }
        if (!emitUpdate) return
        val cancelledTask = decision.cancelledTask
        if (cancelledTask != null) {
            emitPrebufferCancelledOnce(cancelledTask, "thermal_critical")
        } else if (shouldLog) {
            pushState(forceServiceSync = (decision.isCritical && decision.syncIdle))
        }
    }

    private fun emitPrebufferCancelledOnce(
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
                    if (!destroyed.get() && slotCoord.prebufferInFlight) {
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

    private data class TrackMetaSnapshot(
        val title: String,
        val presetId: String,
        val seed: Long,
        val bpm: Int?,
        val caption: String,
        val lyricId: String?,
        val isVocal: Boolean = false,
        val keyscale: String = "",
    )

    private fun parseMetaFromRequest(
        requestJson: String,
        presetId: String,
        seed: Long,
        title: String? = null,
        lyricId: String? = null,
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
        )
    }

    private fun recordActiveTrackToCacheAsync(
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
                    )
                }
            }
        }
    }

    private fun persistCursorAsync(trackId: String?, positionMs: Long) {
        if (trackId.isNullOrBlank()) return
        runCatching {
            if (!cacheExecutor.isShutdown) {
                cacheExecutor.execute {
                    sessionCache.updatePlaybackCursor(trackId, positionMs)
                }
            }
        }
    }

    private fun putSegmentMetaLocked(segmentId: String, meta: TrackMetaSnapshot) {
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

    private fun resetSeekBufferLocked(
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

    private fun adoptSeekBufferLocked(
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

    private fun appendToSeekBufferLocked(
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

    private fun refreshPeaksLocked(expectedPlayGen: Long, segmentId: String) {
        if (!genGuard.isPlaybackCurrent(expectedPlayGen)) return
        if (activeSeekBuffer.activeSegmentId() != segmentId) return
        slotCoord.seekableMs = activeSeekBuffer.bufferedMs()
        slotCoord.waveformPeaks = activeSeekBuffer.waveformPeaks()
        lastPeaksUpdateMs = SystemClock.elapsedRealtime()
    }

    private fun flushSeekTrack(track: AudioTrack, myPlayGen: Long) {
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

    fun warmup(requestJson: String, presetId: String) {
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
                    "ev=warmup_done t_ms=${BellbirdPerfLog.nowMs()} wall_ms=$elapsedMs reused=0 outcome=${normalizeWarmupPerfOutcome(outcome)}"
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

    fun startSegment(
        requestJson: String,
        segmentId: String,
        presetId: String,
        seed: Long,
        lyricId: String? = null,
    ): StartSegmentOutcome {
        val myPlayGen: Long
        val myProducerGen: Long
        val initialEstimatedMs = resolveAlignedRequestDuration(
            requestJson = requestJson,
            resolvedDurationMs = EngineBridge.musicResolveDurationMs(requestJson),
        ).second
        val hasRollingRef = parseContinueRolling(requestJson)
        val rollingSessionId = parseRollingSessionId(requestJson)
        val safeLyricId = lyricId?.trim()?.takeIf { it.isNotEmpty() && MusicSessionCache.isSafeId(it) }
        val meta = parseMetaFromRequest(requestJson, presetId, seed, lyricId = safeLyricId)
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
            if (destroyed.get()) return StartSegmentOutcome.FAILED
            if (reloadDrainGate.isDraining()) return StartSegmentOutcome.RELOADING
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

    fun prebufferNext(
        requestJson: String,
        segmentId: String,
        presetId: String,
        seed: Long,
        lyricId: String? = null,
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
        val prebufMeta = parseMetaFromRequest(requestJson, presetId, seed, lyricId = safeLyricId)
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
                        "ev=prebuf_req t_ms=${BellbirdPerfLog.nowMs()}${segField(segmentId)} reason=stopped"
                    }
                    rejectLocked("stopped")
                }
                PrebufferAdmissionResult.REJECT_ERROR -> {
                    BellbirdPerfLog.emit {
                        "ev=prebuf_req t_ms=${BellbirdPerfLog.nowMs()}${segField(segmentId)} reason=error"
                    }
                    rejectLocked("error")
                }
                PrebufferAdmissionResult.REJECT_THERMAL -> {
                    BellbirdPerfLog.emit {
                        "ev=prebuf_req t_ms=${BellbirdPerfLog.nowMs()}${segField(segmentId)} reason=thermal_critical"
                    }
                    rejectLocked("thermal_critical")
                }
                PrebufferAdmissionResult.ACCEPT -> {
                    BellbirdPerfLog.emit {
                        "ev=prebuf_req t_ms=${BellbirdPerfLog.nowMs()}${segField(segmentId)} reason=ok"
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
                                    // R4 P2-2: Re-check thermal gate right after acquiring NPU permit, before openMusicStream.
                                    synchronized(stateLock) {
                                        if (handle.isStaleLocked(destroyed.get(), genGuard, producerGen.get()) ||
                                            handle.promotedToForeground
                                        ) {
                                            null
                                        } else {
                                            val advice = thermalGate.currentAdvice()
                                            prebufferThermalRejectionReason(
                                                allowPrebuffer = advice.allowPrebuffer,
                                                levelName = advice.levelName,
                                                playerState = slotCoord.state,
                                                positionMs = slotCoord.positionMs,
                                                durationMs = slotCoord.durationMs,
                                            )?.also { postPermitThermalRejectReason = it }
                                        }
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
                                                    "ev=play_state t_ms=${BellbirdPerfLog.nowMs()} state=gate_open role=bg${segField(handle.segment.segmentId)} gap_ms=-1 buf_ms=${handle.segment.appendedDurationMs}"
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
                                            "ev=play_state t_ms=${BellbirdPerfLog.nowMs()} state=first_chunk role=bg${segField(handle.segment.segmentId)} gap_ms=-1 buf_ms=$appendedMs"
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
                                                        "ev=play_state t_ms=${BellbirdPerfLog.nowMs()} state=gate_open role=bg${segField(handle.segment.segmentId)} gap_ms=-1 buf_ms=$appendedMs"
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
                    var promotedInfo: Triple<Long, Long, Boolean>? = null
                    var cancelReason: String? = null
                    synchronized(stateLock) {
                        if (handle.promotedToForeground) {
                            handle.segment.markError(outcome.errorCode)
                            promotedInfo = Triple(handle.activePlayGen, handle.activeProducerGen, true)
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
                            errorCode = outcome.errorCode,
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

    /**
     * Stages a local favorite or cached track into the independent [DualSlotPlaybackCoordinator.stagedReplayNext]
     * slot on `cacheExecutor` (outside `stateLock`). Validates `isSafeId`, non-symlink,
     * RIFF/WAVE header, 4-byte alignment, and `<= 24 MiB` before committing under `stateLock`
     * with `stageGen`, `playGen`, `activePresetId`, `!destroyed`, and `!explicitlyStopped` guards.
     */
    fun stageLocalNext(
        id: String,
        source: String,
        presetId: String,
        transitionStyleWire: String = "ALBUM_BREATHING_GAP",
    ): Boolean {
        val cleanId = id.trim()
        val cleanSource = source.trim().lowercase()
        if (!MusicSessionCache.isSafeId(cleanId)) return false
        if (cleanSource != "favorite" && cleanSource != "cached") return false
        val style = when (transitionStyleWire.trim().uppercase()) {
            "HARMONIC_SOFT_BLEND" -> TrackTransitionStyle.HARMONIC_SOFT_BLEND
            else -> TrackTransitionStyle.ALBUM_BREATHING_GAP
        }
        val reservation = synchronized(stateLock) {
            slotCoord.beginStageLocalNextLocked(expectedPresetId = presetId)
        } ?: return false
        return submitSafe(cacheExecutor) {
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
            val seg = BufferedMusicSegment(
                segmentId = cleanId,
                presetId = reservation.presetId,
                seed = seed,
                pcm = pcm,
                sourceKind = cleanSource,
                preferredTransitionStyle = style,
            )
            val committed = synchronized(stateLock) {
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
    }

    /** Records discrete listening feedback (`complete`, `replay`, `early_skip`) asynchronously on `cacheExecutor`. */
    fun recordTrackFeedback(id: String, source: String, event: String): Boolean {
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
        beginReloadDrain()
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

    private sealed class SaveFavoriteSource {
        data class PromoteCached(val cachedId: String) : SaveFavoriteSource()
        data class SavePcm(val pcm: ByteArray) : SaveFavoriteSource()
        object Unavailable : SaveFavoriteSource()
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
    ): MusicFavoriteMeta? {
        val source = synchronized(stateLock) {
            if (destroyed.get()) {
                SaveFavoriteSource.Unavailable
            } else {
                val activeId = slotCoord.activeSegmentId
                if (slotCoord.activeTrackSource == "cached" && activeId.isNotBlank()) {
                    SaveFavoriteSource.PromoteCached(activeId)
                } else if (fullSegment) {
                    val currentPlayGen = genGuard.currentPlayback()
                    val fgHandle = slotCoord.activeForegroundHandle
                    val fgIncomplete = fgHandle != null &&
                        fgHandle.segment.segmentId == activeId &&
                        (!fgHandle.segment.isEof() || fgHandle.segment.isError() || fgHandle.segment.isCancelled())
                    if (slotCoord.state == "generating" || slotCoord.state == "error" || fgIncomplete) {
                        SaveFavoriteSource.Unavailable
                    } else {
                        val segPcm = activeSeekBuffer.snapshotCompleteBytesForSegment(
                            playGen = currentPlayGen,
                            currentPlayGen = currentPlayGen,
                            segmentId = activeId,
                        )
                        if (segPcm.isNotEmpty()) SaveFavoriteSource.SavePcm(segPcm) else SaveFavoriteSource.Unavailable
                    }
                } else {
                    val clip = rolling.snapshotLastSeconds(seconds.coerceIn(1, RollingStereoPcmBuffer.DEFAULT_SECONDS))
                    if (clip.isNotEmpty()) SaveFavoriteSource.SavePcm(clip) else SaveFavoriteSource.Unavailable
                }
            }
        }
        return when (source) {
            is SaveFavoriteSource.PromoteCached ->
                sessionCache.promoteToFavorite(source.cachedId, favorites, titleOverride = title)
            is SaveFavoriteSource.SavePcm -> runCatching {
                favorites.saveFavorite(source.pcm, title, presetId, seed, bpm, caption, lyricId = lyricId)
            }.getOrNull()
            SaveFavoriteSource.Unavailable -> null
        }
    }

    fun listFavorites(): List<Map<String, Any?>> = favorites.listFavorites().map { it.toMap() }

    fun deleteFavorite(id: String): Boolean = favorites.deleteFavorite(id)

    /** Reserve a fresh playback generation synchronously before reading a favorite WAV off disk. */
    fun reservePlaybackGeneration(): Long = synchronized(stateLock) {
        if (destroyed.get() || reloadDrainGate.isDraining()) return@synchronized -1L
        val myPlayGen = withLivenessTransition(livenessTransitionSeq) {
            val g = genGuard.nextPlayback()
            producerGen.incrementAndGet()
            markAllHandlesCancelledLocked()
            g
        }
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
        slotCoord.resetRollingStateLocked()
        myPlayGen
    }

    fun loadFavoritePcm(id: String): ByteArray? =
        favorites.loadFavoritePcmBounded(id, MusicSessionCache.MAX_STAGED_WAV_BYTES)

    fun loadFavoriteMetaAndPcm(id: String): Pair<MusicFavoriteMeta, ByteArray>? {
        val meta = favorites.listFavorites().firstOrNull { it.id == id } ?: return null
        val pcm = favorites.loadFavoritePcmBounded(id, MusicSessionCache.MAX_STAGED_WAV_BYTES) ?: return null
        return meta to pcm
    }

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
        val seg = BufferedMusicSegment(
            segmentId = segmentId,
            presetId = presetId,
            seed = seed,
            pcm = alignedPcm,
            sourceKind = sourceKind,
            continuousRadio = continuousRadio,
        )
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
                slotCoord.explicitlyStopped = false
                slotCoord.activeTrackSource = sourceKind
                slotCoord.activeContinuousRadio = continuousRadio
                resetSeekBufferLocked(reservedGen, segmentId, alignedPcm)
                slotCoord.positionMs = bytesToDurationMs(alignedOffset.toLong())
                submitIfNotDestroyed(destroyed, playExecutor) {
                    launchTrackLoop(ActivePlayItem.Buffered(seg, alignedOffset, isPrebuffered = false), reservedGen)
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
        MusicMediaHost.unregister(this)
        val receiver = batteryReceiver
        if (receiver != null) {
            runCatching { appContext.unregisterReceiver(receiver) }
            batteryReceiver = null
        }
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

    private sealed class NativeStreamOutcome {
        object Completed : NativeStreamOutcome()
        object Aborted : NativeStreamOutcome()
        data class Failed(val errorCode: String) : NativeStreamOutcome()
    }

    /**
     * Unified native music stream orchestration shared by foreground streaming and background prebuffer.
     * Allocates PCM transfer buffers BEFORE creating the native cancel token so OOM never leaks a token,
     * and tears down poller -> stream -> cancel token strictly before releasing the NPU permit.
     */
    private fun runNativeMusicStream(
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
                if (isBackgroundPrebuffer && preOpenThermalReject != null) {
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

    private fun streamIntoSegment(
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
                        "ev=play_state t_ms=${BellbirdPerfLog.nowMs()} state=gate_open role=fg${segField(seg.segmentId)} gap_ms=-1 buf_ms=$appendedTotalMs"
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
                            "ev=play_state t_ms=${BellbirdPerfLog.nowMs()} state=gate_open role=fg${segField(seg.segmentId)} gap_ms=-1 buf_ms=${seg.appendedDurationMs}"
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
                        "ev=play_state t_ms=${BellbirdPerfLog.nowMs()} state=first_chunk role=fg${segField(seg.segmentId)} gap_ms=-1 buf_ms=${seg.appendedDurationMs}"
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

    private data class RollingHandoffCommit(
        val fromRollingSessionId: String,
        val toRollingSessionId: String,
        val toHasRollingReference: Boolean,
        val fromDurationMs: Long,
        val overlapMs: Long,
    )

    private sealed class ActivePlayItem {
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

    private fun launchTrackLoop(initialItem: ActivePlayItem, myPlayGen: Long) {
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
    private fun attachTrackItemLocked(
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

    private fun handOffToBuffered(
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

    private fun handOffToStreaming(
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

    private fun startCrossfadeIfAllowed(track: AudioTrack, myPlayGen: Long) {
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

    private fun playTrackLoop(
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
                        "ev=play_state t_ms=${BellbirdPerfLog.nowMs()} state=start role=fg${segField(streaming.segmentId)} gap_ms=-1 buf_ms=${streaming.appendedDurationMs}"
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
                                            "ev=play_state t_ms=${BellbirdPerfLog.nowMs()} state=underrun role=fg${segField(streaming.segmentId)} gap_ms=0 underruns=$delta buf_ms=${streaming.appendedDurationMs}"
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
                            "ev=play_state t_ms=${BellbirdPerfLog.nowMs()} state=eof role=fg${segField(streaming.segmentId)} gap_ms=-1 buf_ms=${streaming.appendedDurationMs}"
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
                                slotCoord.resetRollingIfNoPendingContinuationLocked()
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
                        "ev=play_state t_ms=${BellbirdPerfLog.nowMs()} state=start role=buf${segField(activeSeg.segmentId)} gap_ms=-1 buf_ms=${activeSeg.durationMs}"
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
                            "ev=play_state t_ms=${BellbirdPerfLog.nowMs()} state=eof role=buf${segField(activeSeg.segmentId)} gap_ms=-1 buf_ms=${activeSeg.durationMs}"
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
                    slotCoord.resetRollingIfNoPendingContinuationLocked()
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

    private companion object {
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
