package io.bellbird.tts.music

import android.content.Context
import java.util.concurrent.CopyOnWriteArraySet

/**
 * Pure JVM testable lifecycle controller decoupling the single music player instance
 * from `MainActivity` destruction/recreation.
 *
 * Detaching an emitter (e.g. Activity rotation, backgrounding, or Flutter route rebuild)
 * never destroys or stops the active player.
 */
internal class MusicSessionHostController<P : Any>(
    private val createPlayer: (dispatch: (Map<String, Any?>) -> Unit) -> P,
    private val destroyPlayer: (P) -> Unit,
) {
    private val lock = Any()
    private val emitters = CopyOnWriteArraySet<(Map<String, Any?>) -> Unit>()
    private var player: P? = null

    fun attachEmitter(emitter: (Map<String, Any?>) -> Unit) {
        emitters.add(emitter)
    }

    fun detachEmitter(emitter: (Map<String, Any?>) -> Unit) {
        emitters.remove(emitter)
    }

    fun emitterCount(): Int = emitters.size

    fun dispatch(payload: Map<String, Any?>) {
        for (listener in emitters) {
            runCatching { listener(payload) }
        }
    }

    fun getOrCreate(): P = synchronized(lock) {
        player ?: createPlayer(::dispatch).also { player = it }
    }

    fun currentOrNull(): P? = synchronized(lock) { player }

    /** Releases the hosted player (intended strictly for explicit teardown / unit tests). */
    fun release() {
        val toDestroy = synchronized(lock) {
            val current = player
            player = null
            current
        }
        emitters.clear()
        if (toDestroy != null) {
            destroyPlayer(toDestroy)
        }
    }
}

/**
 * Process-level singleton host for [StereoMusicPlayer].
 * Keeps audio streaming, seekable PCM buffers, and EventChannel listeners decoupled
 * from `MainActivity` recreation so backgrounding or rebuilding never drops playback.
 */
internal object MusicSessionHost {
    private val controller = MusicSessionHostController<StereoMusicPlayer>(
        createPlayer = { _ -> error("use getOrCreate(context)") },
        destroyPlayer = { it.destroy() },
    )
    private val playerLock = Any()
    @Volatile private var hostedPlayer: StereoMusicPlayer? = null

    fun getOrCreate(context: Context): StereoMusicPlayer {
        hostedPlayer?.let { return it }
        return synchronized(playerLock) {
            hostedPlayer ?: StereoMusicPlayer(
                appContext = context.applicationContext,
                emitEvent = controller::dispatch,
            ).also { hostedPlayer = it }
        }
    }

    fun currentOrNull(): StereoMusicPlayer? = hostedPlayer

    fun attachEmitter(emitter: (Map<String, Any?>) -> Unit) {
        controller.attachEmitter(emitter)
    }

    fun detachEmitter(emitter: (Map<String, Any?>) -> Unit) {
        controller.detachEmitter(emitter)
    }

    /** Acquires a ref-counted hot-reload drain barrier independent of Activity lifecycle. */
    fun beginReloadDrain() {
        hostedPlayer?.beginReloadDrain()
    }

    /** Releases a ref-counted hot-reload drain barrier independent of Activity lifecycle. */
    fun endReloadDrain() {
        hostedPlayer?.endReloadDrain()
    }

    /** Stops and drains active streams for model hot-reload without destroying the host. */
    fun stopForModelReload(emitIdle: Boolean = true, timeoutMs: Long = 2_000L): Boolean =
        hostedPlayer?.stopAndAwaitStreamsIdle(emitIdle = emitIdle, timeoutMs = timeoutMs) ?: true
}

/**
 * Pure-JVM helper enforcing that Activity-scoped preview stop respects [activityDestroyed]
 * while process-scoped music hot-reload drain ALWAYS executes unconditionally.
 */
internal fun stopForModelReloadUnconditionally(
    activityDestroyed: Boolean,
    stopActivityPreview: () -> Unit,
    stopProcessMusic: () -> Boolean,
): Boolean {
    if (!activityDestroyed) {
        stopActivityPreview()
    }
    return stopProcessMusic()
}
