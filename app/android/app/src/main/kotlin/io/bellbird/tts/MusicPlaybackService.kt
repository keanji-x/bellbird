package io.bellbird.tts

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.content.pm.ServiceInfo
import android.media.AudioManager
import android.media.MediaMetadata
import android.media.session.MediaSession
import android.media.session.PlaybackState
import android.os.Build
import android.os.IBinder
import java.lang.ref.WeakReference

/** Immutable now-playing snapshot shared between `StereoMusicPlayer` and `MusicPlaybackService`. */
internal data class MusicNowPlayingSnapshot(
    val title: String = "Infinity FM",
    val subtitle: String = "Bellbird",
    val state: String = "idle",
    val positionMs: Long = 0L,
    val durationMs: Long = 0L,
) {
    val isActive: Boolean
        get() = state == "playing" || state == "paused" || state == "generating"
}

/** Pure JVM policy keeping foreground service in `STATE_BUFFERING` during late prebuffer (P1-5). */
internal object MusicServiceSnapshotPolicy {
    /** P1-7: Always delegate remote skip_next to Flutter as single authority. */
    fun delegateRemoteSkipNext(
        emit: (remoteAction: String, remoteHandled: Boolean, forceServiceSync: Boolean) -> Unit,
    ) {
        emit("skip_next", false, true)
    }
    fun resolve(
        title: String,
        playerState: String,
        prebufferInFlight: Boolean,
        hasBufferedNext: Boolean,
        positionMs: Long,
        durationMs: Long,
        bufferingPaused: Boolean = false,
        launchingBufferedNext: Boolean = false,
    ): MusicNowPlayingSnapshot {
        val effectiveState = when {
            playerState == "idle" && bufferingPaused && (prebufferInFlight || hasBufferedNext) -> "paused"
            playerState == "idle" && (prebufferInFlight || hasBufferedNext || launchingBufferedNext) -> "generating" // STATE_BUFFERING
            else -> playerState
        }
        val subtitle = when (effectiveState) {
            "generating" -> "Bellbird · Preparing"
            "paused" -> "Bellbird · Paused"
            else -> "Bellbird · Infinity FM"
        }
        return MusicNowPlayingSnapshot(
            title = title.ifBlank { "Infinity FM" },
            subtitle = subtitle,
            state = effectiveState,
            positionMs = positionMs,
            durationMs = durationMs,
        )
    }

    /** P2-1: Guarantee full teardown when `startForeground` fails (API 31+ FGS restrictions). */
    fun promoteForegroundOrTeardown(
        promote: () -> Unit,
        teardown: () -> Unit,
    ): Boolean {
        return try {
            promote()
            true
        } catch (_: Throwable) {
            teardown()
            false
        }
    }

    /** R2 P1-1 / P2-2: Reject stale EventChannel or service sync snapshots after generation changes or destroy. */
    fun shouldApplySync(capturedPlaybackGen: Long, currentPlaybackGen: Long, destroyed: Boolean): Boolean =
        !destroyed && capturedPlaybackGen == currentPlaybackGen

    fun dispatchIfCurrent(
        capturedPlaybackGen: Long,
        currentPlaybackGen: Long,
        destroyed: Boolean,
        action: () -> Unit,
    ): Boolean {
        if (!shouldApplySync(capturedPlaybackGen, currentPlaybackGen, destroyed)) return false
        action()
        return true
    }

    /** R3 P1-4: Commit `bufferedNext` only when prebuffer generation matches AND thermal is not critical. */
    fun canCommitPrebuffer(
        isPrebufferCurrent: Boolean,
        taskAlreadyNotified: Boolean,
        allowPrebuffer: Boolean,
        destroyed: Boolean,
    ): Boolean = !destroyed && !taskAlreadyNotified && isPrebufferCurrent && allowPrebuffer
}

/** Per-prebuffer task tracking with exactly-once cancellation/failure notification (R2 P1-5 / P2). */
internal class PrebufferTaskState(
    val playGen: Long,
    val prebufGen: Long,
    val segmentId: String,
) {
    val notified = java.util.concurrent.atomic.AtomicBoolean(false)

    fun claimCancellationEmit(): Boolean = notified.compareAndSet(false, true)
}

/** Remote transport callback implemented by `StereoMusicPlayer`. */
internal interface MusicMediaCallback {
    fun onRemotePlay()
    fun onRemotePause()
    fun onRemoteSkipNext()
    fun onRemoteStop()
}

/**
 * Pure JVM, leak-free, thread-safe in-process bridge decoupling Android `MediaSession`
 * from `StereoMusicPlayer` lifecycle. Uses `WeakReference` + identity-checked unregister
 * so destroying an old player can never clear a newly registered player.
 */
internal object MusicMediaHost {
    private val lock = Any()
    private var callbackRef: WeakReference<MusicMediaCallback>? = null
    @Volatile private var snapshot: MusicNowPlayingSnapshot = MusicNowPlayingSnapshot()

    fun register(callback: MusicMediaCallback) = synchronized(lock) {
        callbackRef = WeakReference(callback)
    }

    fun unregister(callback: MusicMediaCallback) = synchronized(lock) {
        if (callbackRef?.get() === callback) {
            callbackRef = null
        }
    }

    fun clearForTest() = synchronized(lock) {
        callbackRef = null
        snapshot = MusicNowPlayingSnapshot()
    }

    fun updateSnapshot(next: MusicNowPlayingSnapshot) {
        snapshot = next
    }

    fun currentSnapshot(): MusicNowPlayingSnapshot = snapshot

    private fun currentCallback(): MusicMediaCallback? = synchronized(lock) {
        callbackRef?.get()
    }

    fun dispatchPlay(): Boolean {
        val cb = currentCallback() ?: return false
        cb.onRemotePlay()
        return true
    }

    fun dispatchPause(): Boolean {
        val cb = currentCallback() ?: return false
        cb.onRemotePause()
        return true
    }

    fun dispatchSkipNext(): Boolean {
        val cb = currentCallback() ?: return false
        cb.onRemoteSkipNext()
        return true
    }

    fun dispatchStop(): Boolean {
        val cb = currentCallback() ?: return false
        cb.onRemoteStop()
        return true
    }
}

/**
 * Offline Android Framework `MediaSession` foreground service for Infinity FM Walkman playback.
 * Handles lockscreen controls, Bluetooth/headset media keys, and `ACTION_AUDIO_BECOMING_NOISY`
 * headphone unplug auto-pause with zero external Gradle/Maven dependencies.
 */
class MusicPlaybackService : Service() {
    companion object {
        const val CHANNEL_ID = "bellbird_infinity_fm"
        const val NOTIFICATION_ID = 0xB311
        const val ACTION_UPDATE = "io.bellbird.tts.music.ACTION_UPDATE"
        const val ACTION_PLAY = "io.bellbird.tts.music.ACTION_PLAY"
        const val ACTION_PAUSE = "io.bellbird.tts.music.ACTION_PAUSE"
        const val ACTION_SKIP_NEXT = "io.bellbird.tts.music.ACTION_SKIP_NEXT"
        const val ACTION_STOP = "io.bellbird.tts.music.ACTION_STOP"

        @Volatile
        private var liveInstance: MusicPlaybackService? = null

        internal fun syncState(context: Context, snapshot: MusicNowPlayingSnapshot) {
            MusicMediaHost.updateSnapshot(snapshot)
            val inst = liveInstance
            if (snapshot.isActive) {
                if (inst != null) {
                    inst.applySnapshot(snapshot)
                } else {
                    val intent = Intent(context.applicationContext, MusicPlaybackService::class.java).apply {
                        action = ACTION_UPDATE
                    }
                    // API 31+ may throw ForegroundServiceStartNotAllowedException (subclass of IllegalStateException)
                    // or SecurityException when started from background; never crash audio playback.
                    runCatching {
                        context.applicationContext.startForegroundService(intent)
                    }
                }
            } else {
                stopService(context)
            }
        }

        internal fun stopService(context: Context) {
            MusicMediaHost.updateSnapshot(MusicNowPlayingSnapshot(state = "idle"))
            val inst = liveInstance
            if (inst != null) {
                inst.stopForegroundAndSelf()
            } else {
                runCatching {
                    context.applicationContext.stopService(
                        Intent(context.applicationContext, MusicPlaybackService::class.java),
                    )
                }
            }
        }
    }

    private var mediaSession: MediaSession? = null
    private var noisyReceiverRegistered = false
    private val noisyReceiver = object : BroadcastReceiver() {
        override fun onReceive(context: Context?, intent: Intent?) {
            if (intent?.action == AudioManager.ACTION_AUDIO_BECOMING_NOISY) {
                MusicMediaHost.dispatchPause()
            }
        }
    }

    override fun onCreate() {
        super.onCreate()
        liveInstance = this
        ensureNotificationChannel()

        val session = MediaSession(this, "BellbirdInfinityFm").apply {
            setCallback(object : MediaSession.Callback() {
                override fun onPlay() {
                    MusicMediaHost.dispatchPlay()
                }

                override fun onPause() {
                    MusicMediaHost.dispatchPause()
                }

                override fun onSkipToNext() {
                    MusicMediaHost.dispatchSkipNext()
                }

                override fun onStop() {
                    MusicMediaHost.dispatchStop()
                    stopForegroundAndSelf()
                }
            })
            isActive = true
        }
        mediaSession = session

        val filter = IntentFilter(AudioManager.ACTION_AUDIO_BECOMING_NOISY)
        runCatching {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                registerReceiver(noisyReceiver, filter, RECEIVER_NOT_EXPORTED)
            } else {
                registerReceiver(noisyReceiver, filter)
            }
            noisyReceiverRegistered = true
        }
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        when (intent?.action) {
            ACTION_PLAY -> MusicMediaHost.dispatchPlay()
            ACTION_PAUSE -> MusicMediaHost.dispatchPause()
            ACTION_SKIP_NEXT -> MusicMediaHost.dispatchSkipNext()
            ACTION_STOP -> {
                MusicMediaHost.dispatchStop()
                stopForegroundAndSelf()
                return START_NOT_STICKY
            }
        }
        val snap = MusicMediaHost.currentSnapshot()
        if (snap.isActive) {
            applySnapshot(snap)
            return START_NOT_STICKY
        }
        // Fulfill foreground contract cleanly if started just as playback went idle.
        stopForegroundAndSelf()
        return START_NOT_STICKY
    }

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onDestroy() {
        cleanupAndRelease()
        super.onDestroy()
    }

    private fun cleanupAndRelease() {
        if (liveInstance === this) {
            liveInstance = null
        }
        if (noisyReceiverRegistered) {
            runCatching { unregisterReceiver(noisyReceiver) }
            noisyReceiverRegistered = false
        }
        mediaSession?.let { session ->
            runCatching { session.isActive = false }
            runCatching { session.release() }
        }
        mediaSession = null
    }

    private fun stopForegroundAndSelf() {
        runCatching { stopForeground(STOP_FOREGROUND_REMOVE) }
        runCatching { stopSelf() }
    }

    private fun teardownAndStopSelf() {
        cleanupAndRelease()
        stopForegroundAndSelf()
    }

    private fun ensureNotificationChannel() {
        val nm = getSystemService(NotificationManager::class.java) ?: return
        val channel = NotificationChannel(
            CHANNEL_ID,
            "Bellbird Infinity FM",
            NotificationManager.IMPORTANCE_LOW,
        ).apply {
            setShowBadge(false)
            setSound(null, null)
            enableVibration(false)
        }
        runCatching { nm.createNotificationChannel(channel) }
    }

    private fun actionPendingIntent(action: String, requestCode: Int): PendingIntent {
        val intent = Intent(this, MusicPlaybackService::class.java).apply {
            this.action = action
        }
        return PendingIntent.getService(
            this,
            requestCode,
            intent,
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE,
        )
    }

    private fun contentPendingIntent(): PendingIntent {
        val launch = Intent(this, MainActivity::class.java).apply {
            flags = Intent.FLAG_ACTIVITY_SINGLE_TOP or Intent.FLAG_ACTIVITY_CLEAR_TOP
        }
        return PendingIntent.getActivity(
            this,
            100,
            launch,
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE,
        )
    }

    private fun applySnapshot(snap: MusicNowPlayingSnapshot) {
        val session = mediaSession ?: return
        val playbackStateCode = when (snap.state) {
            "playing" -> PlaybackState.STATE_PLAYING
            "paused" -> PlaybackState.STATE_PAUSED
            "generating" -> PlaybackState.STATE_BUFFERING
            "error" -> PlaybackState.STATE_ERROR
            else -> PlaybackState.STATE_STOPPED
        }
        val actions = PlaybackState.ACTION_PLAY or
            PlaybackState.ACTION_PAUSE or
            PlaybackState.ACTION_PLAY_PAUSE or
            PlaybackState.ACTION_SKIP_TO_NEXT or
            PlaybackState.ACTION_STOP
        val state = PlaybackState.Builder()
            .setActions(actions)
            .setState(
                playbackStateCode,
                snap.positionMs.coerceAtLeast(0L),
                if (snap.state == "playing") 1.0f else 0.0f,
            )
            .build()
        runCatching { session.setPlaybackState(state) }

        val metadata = MediaMetadata.Builder()
            .putString(MediaMetadata.METADATA_KEY_TITLE, snap.title)
            .putString(MediaMetadata.METADATA_KEY_ARTIST, snap.subtitle)
            .putLong(MediaMetadata.METADATA_KEY_DURATION, snap.durationMs.coerceAtLeast(0L))
            .build()
        runCatching { session.setMetadata(metadata) }

        val playPauseAction = if (snap.state == "playing") {
            Notification.Action.Builder(
                android.R.drawable.ic_media_pause,
                "Pause",
                actionPendingIntent(ACTION_PAUSE, 1),
            ).build()
        } else {
            Notification.Action.Builder(
                android.R.drawable.ic_media_play,
                "Play",
                actionPendingIntent(ACTION_PLAY, 2),
            ).build()
        }
        val nextAction = Notification.Action.Builder(
            android.R.drawable.ic_media_next,
            "Next",
            actionPendingIntent(ACTION_SKIP_NEXT, 3),
        ).build()

        val notification = Notification.Builder(this, CHANNEL_ID)
            .setSmallIcon(R.drawable.ic_launcher_monochrome)
            .setContentTitle(snap.title)
            .setContentText(snap.subtitle)
            .setContentIntent(contentPendingIntent())
            .setOngoing(snap.state == "playing" || snap.state == "generating")
            .setOnlyAlertOnce(true)
            .setVisibility(Notification.VISIBILITY_PUBLIC)
            .addAction(playPauseAction)
            .addAction(nextAction)
            .setStyle(
                Notification.MediaStyle()
                    .setMediaSession(session.sessionToken)
                    .setShowActionsInCompactView(0, 1),
            )
            .build()

        // P2-1: If startForeground fails (SecurityException / ForegroundServiceStartNotAllowedException),
        // release MediaSession and stopSelf() immediately to avoid FGS start timeout crashes.
        MusicServiceSnapshotPolicy.promoteForegroundOrTeardown(
            promote = {
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                    startForeground(
                        NOTIFICATION_ID,
                        notification,
                        ServiceInfo.FOREGROUND_SERVICE_TYPE_MEDIA_PLAYBACK,
                    )
                } else {
                    startForeground(NOTIFICATION_ID, notification)
                }
            },
            teardown = ::teardownAndStopSelf,
        )
    }
}
