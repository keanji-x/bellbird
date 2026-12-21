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
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.RejectedExecutionException
import java.util.concurrent.ScheduledFuture
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong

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

    private fun emitPrebufferCancelledOnce(task: PrebufferTaskState, reason: String) {
        if (!task.claimCancellationEmit()) return
        val syncIdle = synchronized(stateLock) {
            if (activePrebufferTask === task) {
                activePrebufferTask = null
                prebufferInFlight = false
                activePrebufferSegmentId = ""
                bufferedNext = null
                bufferingPaused = false
            }
            !destroyed.get() && state == "idle"
        }
        if (!destroyed.get()) {
            pushState(
                prebufferCancelled = true,
                prebufferSegmentId = task.segmentId,
                prebufferCancelReason = reason,
                expectedPlaybackGen = task.playGen,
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
    ) {
        // R2 P1-1: Atomically verify expected playback generation and build EventChannel + FGS snapshots under stateLock.
        val payload = synchronized(stateLock) {
            if (destroyed.get()) return@synchronized null
            if (expectedPlaybackGen != null && !genGuard.isPlaybackCurrent(expectedPlaybackGen)) {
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
            val shouldSyncService = forceServiceSync ||
                mediaSnap.state != lastServiceState ||
                activeSegmentId != lastServiceSegment ||
                (state == "playing" && now - lastServiceSyncMs >= 2_000L)
            if (shouldSyncService) {
                lastServiceSyncMs = now
                lastServiceState = mediaSnap.state
                lastServiceSegment = activeSegmentId
            }
            ServiceSyncPayload(currentGen, shouldSyncService, mediaSnap, snapshot)
        } ?: return

        if (payload.shouldSyncService) {
            mainHandler.post {
                MusicServiceSnapshotPolicy.dispatchIfCurrent(
                    capturedPlaybackGen = payload.capturedGen,
                    currentPlaybackGen = genGuard.currentPlayback(),
                    destroyed = destroyed.get(),
                ) {
                    MusicPlaybackService.syncState(appContext, payload.snapshot)
                }
            }
        }
        mainHandler.post {
            MusicServiceSnapshotPolicy.dispatchIfCurrent(
                capturedPlaybackGen = payload.capturedGen,
                currentPlaybackGen = genGuard.currentPlayback(),
                destroyed = destroyed.get(),
            ) {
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
            myPlayGen = genGuard.nextPlayback()
            pauseSignal.reset()
            thermalGate.wakeAll()
            activeToken.cancel()
            prebufferToken.cancel()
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
        pushState(expectedPlaybackGen = myPlayGen)

        // All native generation calls are serialized on genExecutor to avoid single-entry pipeline races.
        submitSafe(genExecutor) {
            val proceed = synchronized(stateLock) {
                if (destroyed.get() || !genGuard.isPlaybackCurrent(myPlayGen)) return@synchronized false
                activeToken.reset()
                true
            }
            if (!proceed) return@submitSafe
            val seg = generateIntoMemory(
                requestJson = requestJson,
                segmentId = segmentId,
                presetId = presetId,
                seed = seed,
                tokenSlot = activeToken,
                streamSlot = activeStream,
                emitProgress = true,
                expectedPlaybackGen = myPlayGen,
            ) { destroyed.get() || !genGuard.isPlaybackCurrent(myPlayGen) }
            if (destroyed.get() || !genGuard.isPlaybackCurrent(myPlayGen)) return@submitSafe
            if (seg == null) {
                var shouldEmit = false
                synchronized(stateLock) {
                    if (!destroyed.get() && genGuard.isPlaybackCurrent(myPlayGen) && state != "idle") {
                        state = "error"
                        shouldEmit = true
                    }
                }
                if (shouldEmit) pushState(expectedPlaybackGen = myPlayGen)
                return@submitSafe
            }
            submitSafe(playExecutor) { playLoop(seg, myPlayGen) }
        }
    }

    fun prebufferNext(requestJson: String, segmentId: String, presetId: String, seed: Long) {
        var rejectedImmediately: PrebufferTaskState? = null
        val triple = synchronized(stateLock) {
            if (destroyed.get()) return
            if (!thermalGate.canStartPrebuffer()) {
                val t = PrebufferTaskState(genGuard.currentPlayback(), genGuard.nextPrebuffer().second, segmentId)
                activePrebufferTask = null
                bufferedNext = null
                prebufferInFlight = false
                activePrebufferSegmentId = ""
                bufferingPaused = false
                rejectedImmediately = t
                return@synchronized null
            }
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
        val rejected = rejectedImmediately
        if (rejected != null) {
            emitPrebufferCancelledOnce(rejected, "thermal_critical")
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
            synchronized(stateLock) {
                if (activePrebufferTask === task) {
                    activePrebufferTask = null
                    prebufferInFlight = false
                    activePrebufferSegmentId = ""
                }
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
            if (!activePlayLoop.get()) {
                launchSeg = bufferedNext
                bufferedNext = null
                // R4 P2-1: Keep service in STATE_BUFFERING across the native handoff until playLoop starts.
                launchingBufferedNext = true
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
            genGuard.invalidateAll()
            pauseSignal.reset()
            thermalGate.wakeAll()
            activeToken.cancel()
            prebufferToken.cancel()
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
        val myPlayGen = genGuard.nextPlayback()
        pauseSignal.reset()
        activeToken.cancel()
        prebufferToken.cancel()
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
            genGuard.invalidateAll()
            pauseSignal.reset()
            thermalGate.wakeAll()
            activeToken.cancel()
            prebufferToken.cancel()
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
                                                    pushState(expectedPlaybackGen = expectedPlaybackGen)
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

    private fun playLoop(initial: BufferedMusicSegment, myPlayGen: Long) {
        if (!genGuard.isPlaybackCurrent(myPlayGen)) return
        val track = runCatching { openTrack() }.getOrElse {
            var shouldEmit = false
            synchronized(stateLock) {
                if (genGuard.isPlaybackCurrent(myPlayGen)) {
                    launchingBufferedNext = false
                    lastError = "AUDIO_TRACK_FAILED"
                    state = "error"
                    shouldEmit = true
                }
            }
            if (shouldEmit) pushState(expectedPlaybackGen = myPlayGen, forceServiceSync = true)
            return
        }
        val registered = synchronized(stateLock) {
            if (genGuard.isPlaybackCurrent(myPlayGen)) {
                currentTrack = track
                activePlayLoop.set(true)
                true
            } else {
                false
            }
        }
        if (!registered) {
            runCatching { track.release() }
            return
        }
        val stepBytes = StereoCrossfadeMixer.SAMPLE_RATE / 10 * StereoCrossfadeMixer.FRAME_BYTES
        var writeFailed = false
        try {
            runCatching { track.play() }
            var current: BufferedMusicSegment? = initial
            var offset = 0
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
                            synchronized(stateLock) {
                                if (state == "paused") state = "playing"
                            }
                            runCatching { track.play() }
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
                    positionMs = offset.toLong() * 1000L /
                        (StereoCrossfadeMixer.SAMPLE_RATE.toLong() * StereoCrossfadeMixer.FRAME_BYTES)
                    val now = System.currentTimeMillis()
                    if (now - lastEmitMs >= 120L) {
                        lastEmitMs = now
                        pushState(expectedPlaybackGen = myPlayGen)
                    }
                }
                current = nextSeg
                offset = nextOffset
            }
            if (genGuard.isPlaybackCurrent(myPlayGen)) {
                if (!writeFailed) {
                    runCatching { track.stop() }
                }
                var shouldEmit = false
                synchronized(stateLock) {
                    if (genGuard.isPlaybackCurrent(myPlayGen)) {
                        state = if (writeFailed) "error" else "idle"
                        amplitude = 0.0
                        shouldEmit = true
                    }
                }
                if (shouldEmit) {
                    pushState(expectedPlaybackGen = myPlayGen, forceServiceSync = true)
                }
            }
        } finally {
            synchronized(stateLock) {
                if (currentTrack === track) {
                    currentTrack = null
                    activePlayLoop.set(false)
                }
            }
            // Sole owner releases AudioTrack exactly once.
            runCatching { track.stop() }
            runCatching { track.release() }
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
            val written = track.write(data, start + done, length - done)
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
                    if (++zeroRetries > 20) return done
                    try { Thread.sleep(10L) } catch (_: InterruptedException) { return done }
                }
                else -> {
                    zeroRetries = 0
                    rolling.append(data, start + done, written)
                    amplitude = StereoCrossfadeMixer.rmsAmplitude(data, start + done, written)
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
