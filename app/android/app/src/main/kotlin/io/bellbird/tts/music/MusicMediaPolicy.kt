package io.bellbird.tts.music

import java.lang.ref.WeakReference
import java.util.concurrent.atomic.AtomicBoolean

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
        awaitingForegroundStart: Boolean = false,
    ): MusicNowPlayingSnapshot {
        val isBufferingPaused = resolveEffectiveBufferingPaused(
            state = playerState,
            bufferingPaused = bufferingPaused,
            prebufferInFlight = prebufferInFlight,
            hasBufferedNext = hasBufferedNext,
            awaitingForegroundStart = awaitingForegroundStart,
        )
        val effectiveState = when {
            isBufferingPaused -> "paused"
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

    /**
     * Fulfill Android 8+/15's mandatory `startForegroundService()` -> `startForeground()`
     * contract before stopping a service that has not yet been promoted.
     */
    fun stopWithForegroundContract(
        alreadyPromoted: Boolean,
        promoteMinimal: () -> Unit,
        stopAndSelf: () -> Unit,
    ): Boolean {
        var promoted = alreadyPromoted
        if (!promoted) {
            promoted = try {
                promoteMinimal()
                true
            } catch (_: Throwable) {
                false
            }
        }
        stopAndSelf()
        return promoted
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
    val notified = AtomicBoolean(false)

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
