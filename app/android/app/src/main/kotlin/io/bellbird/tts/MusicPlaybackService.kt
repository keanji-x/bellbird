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
import io.bellbird.tts.music.MusicMediaHost
import io.bellbird.tts.music.MusicNowPlayingSnapshot
import io.bellbird.tts.music.MusicServiceSnapshotPolicy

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
                inst.ensureForegroundBeforeStop()
            } else {
                runCatching {
                    context.applicationContext.stopService(
                        Intent(context.applicationContext, MusicPlaybackService::class.java),
                    )
                }
            }
        }
    }

    @Volatile
    private var foregroundPromoted = false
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
                    val alreadyPromoted = foregroundPromoted
                    MusicMediaHost.dispatchStop()
                    if (alreadyPromoted) {
                        stopForegroundAndSelf()
                    } else {
                        ensureForegroundBeforeStop()
                    }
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
                val alreadyPromoted = foregroundPromoted
                MusicMediaHost.dispatchStop()
                if (alreadyPromoted) {
                    stopForegroundAndSelf()
                } else {
                    ensureForegroundBeforeStop()
                }
                return START_NOT_STICKY
            }
        }
        val snap = MusicMediaHost.currentSnapshot()
        if (snap.isActive) {
            applySnapshot(snap)
            return START_NOT_STICKY
        }
        // Fulfill foreground contract cleanly if started just as playback went idle.
        ensureForegroundBeforeStop()
        return START_NOT_STICKY
    }

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onDestroy() {
        cleanupAndRelease()
        super.onDestroy()
    }

    private fun cleanupAndRelease() {
        foregroundPromoted = false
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
        foregroundPromoted = false
        runCatching { stopForeground(STOP_FOREGROUND_REMOVE) }
        runCatching { stopSelf() }
    }

    private fun ensureForegroundBeforeStop() {
        MusicServiceSnapshotPolicy.stopWithForegroundContract(
            alreadyPromoted = foregroundPromoted,
            promoteMinimal = {
                val notification = Notification.Builder(this, CHANNEL_ID)
                    .setSmallIcon(R.drawable.ic_launcher_monochrome)
                    .setContentTitle("Bellbird")
                    .setOnlyAlertOnce(true)
                    .setVisibility(Notification.VISIBILITY_PUBLIC)
                    .build()
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                    startForeground(
                        NOTIFICATION_ID,
                        notification,
                        ServiceInfo.FOREGROUND_SERVICE_TYPE_MEDIA_PLAYBACK,
                    )
                } else {
                    startForeground(NOTIFICATION_ID, notification)
                }
                foregroundPromoted = true
            },
            stopAndSelf = ::stopForegroundAndSelf,
        )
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
                foregroundPromoted = true
            },
            teardown = ::teardownAndStopSelf,
        )
    }
}
