package io.bellbird.tts

import android.content.Intent
import android.os.Handler
import android.os.Looper
import io.bellbird.tts.channels.DiagnosticsChannelHandler
import io.bellbird.tts.channels.ModelsChannelHandler
import io.bellbird.tts.channels.MusicChannelHandler
import io.bellbird.tts.channels.VoicesChannelHandler
import io.bellbird.tts.diagnostics.Diagnostics
import io.bellbird.tts.diagnostics.JvmCrashBreadcrumb
import io.bellbird.tts.engine.EngineInitProgress
import io.bellbird.tts.engine.MonotonicInitEventGate
import io.bellbird.tts.music.MusicPosterBridge
import io.bellbird.tts.music.MusicSessionHost
import io.bellbird.tts.music.StereoMusicPlayer
import io.bellbird.tts.music.stopForModelReloadUnconditionally
import io.bellbird.tts.packaging.ActiveDownloadTracker
import io.bellbird.tts.roles.RoleMedia
import io.bellbird.tts.roles.VoiceRecorder
import io.bellbird.tts.speech.PreviewPlayer
import io.flutter.embedding.android.FlutterActivity
import io.flutter.embedding.engine.FlutterEngine
import io.flutter.plugin.common.EventChannel
import io.flutter.plugin.common.MethodCall
import io.flutter.plugin.common.MethodChannel
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.RejectedExecutionException
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger

internal interface TtsMethodHandler {
    fun handle(call: MethodCall, result: MethodChannel.Result): Boolean
    fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?): Boolean = false
    fun onRequestPermissionsResult(requestCode: Int, grantResults: IntArray): Boolean = false
    fun onDestroy() {}
}

internal class PendingReply(
    private val result: MethodChannel.Result,
    val cancelPayload: Any?,
) {
    private val replied = AtomicBoolean(false)

    fun complete(payload: Any?): Boolean {
        if (!replied.compareAndSet(false, true)) return false
        runCatching { result.success(payload) }
        return true
    }
}

internal fun ExecutorService.submitOrCancel(
    isDestroyed: () -> Boolean,
    onRejected: () -> Unit,
    block: () -> Unit,
) {
    if (isDestroyed()) {
        onRejected()
        return
    }
    try {
        execute(block)
    } catch (_: Throwable) {
        onRejected()
    }
}

class MainActivity : FlutterActivity() {
    companion object {
        private const val METHOD_CHANNEL = "io.bellbird.tts/tts"
        private const val EVENT_CHANNEL = "io.bellbird.tts/preview_events"
        private const val RECORDING_EVENT_CHANNEL = "io.bellbird.tts/voice_recording_events"
        private const val MODEL_DOWNLOAD_EVENT_CHANNEL = "io.bellbird.tts/model_download_events"
        private const val ENGINE_INIT_EVENT_CHANNEL = "io.bellbird.tts/engine_init_events"
        private const val MUSIC_EVENT_CHANNEL = "io.bellbird.tts/music_events"
    }

    private var eventSink: EventChannel.EventSink? = null
    private var recordingEventSink: EventChannel.EventSink? = null
    private var modelDownloadEventSink: EventChannel.EventSink? = null
    private var downloadProgressUnsubscribe: (() -> Unit)? = null
    private var engineInitEventSink: EventChannel.EventSink? = null
    private var musicEventSink: EventChannel.EventSink? = null
    private val musicEventEmitter: (Map<String, Any?>) -> Unit = { payload ->
        musicEventSink?.success(payload)
    }
    private var initProgressUnsubscribe: (() -> Unit)? = null
    private val mainHandler = Handler(Looper.getMainLooper())
    private lateinit var roleMedia: RoleMedia
    private lateinit var previewPlayer: PreviewPlayer
    private lateinit var voiceRecorder: VoiceRecorder
    private lateinit var musicPlayer: StereoMusicPlayer
    private lateinit var musicPosterBridge: MusicPosterBridge
    private var mainMethodChannel: MethodChannel? = null
    private val activityDestroyed = AtomicBoolean(false)
    private val workerSeq = AtomicInteger(1)
    private val workerExecutor: ExecutorService = Executors.newCachedThreadPool { task ->
        Thread(task, "BellbirdWorker-${workerSeq.getAndIncrement()}").apply { isDaemon = true }
    }
    private var methodHandlers: List<TtsMethodHandler> = emptyList()

    override fun configureFlutterEngine(flutterEngine: FlutterEngine) {
        super.configureFlutterEngine(flutterEngine)
        JvmCrashBreadcrumb.installHandler(applicationContext)
        // Warm up native .qtts mmap off the Android UI thread.
        workerExecutor.submitOrCancel(
            isDestroyed = activityDestroyed::get,
            onRejected = {},
        ) {
            try {
                EngineBridge.installBreadcrumb(applicationContext)
                if (!EngineBridge.isCrashLoopDeferred()) {
                    EngineBridge.ensureInitialized(applicationContext)
                }
            } catch (t: Throwable) {
                Diagnostics.recordInitThrowable(t)
                android.util.Log.e("MainActivity", "Cold-start init error: ${t.javaClass.simpleName}")
            }
        }

        previewPlayer = PreviewPlayer(applicationContext) { payload ->
            eventSink?.success(payload)
        }
        voiceRecorder = VoiceRecorder { payload ->
            recordingEventSink?.success(payload)
        }
        musicPlayer = MusicSessionHost.getOrCreate(applicationContext)
        MusicSessionHost.attachEmitter(musicEventEmitter)
        musicPosterBridge = MusicPosterBridge(
            activity = this,
            executor = workerExecutor,
            activityDestroyed = activityDestroyed,
            onPendingImported = {
                mainMethodChannel?.invokeMethod("musicPosterImported", null)
            },
            onImportQueueBusy = {
                mainMethodChannel?.invokeMethod("musicPosterImportBusy", null)
            },
        )
        val musicHandler = MusicChannelHandler(
            activity = this,
            executor = workerExecutor,
            activityDestroyed = activityDestroyed,
            musicPlayer = musicPlayer,
            posterBridge = musicPosterBridge,
        )
        val diagnosticsHandler = DiagnosticsChannelHandler(
            activity = this,
            appContext = applicationContext,
            executor = workerExecutor,
            activityDestroyed = activityDestroyed,
        )
        val voicesHandler = VoicesChannelHandler(
            activity = this,
            appContext = applicationContext,
            executor = workerExecutor,
            activityDestroyed = activityDestroyed,
            previewPlayer = previewPlayer,
        )
        val modelsHandler = ModelsChannelHandler(
            activity = this,
            appContext = applicationContext,
            executor = workerExecutor,
            activityDestroyed = activityDestroyed,
            stopPreview = {
                stopForModelReloadUnconditionally(
                    activityDestroyed = activityDestroyed.get(),
                    stopActivityPreview = { previewPlayer.stop(emitIdle = true) },
                    stopProcessMusic = { MusicSessionHost.stopForModelReload(emitIdle = true) },
                )
            },
            beginReloadDrain = { MusicSessionHost.beginReloadDrain() },
            endReloadDrain = { MusicSessionHost.endReloadDrain() },
        )
        methodHandlers = listOf(diagnosticsHandler, voicesHandler, modelsHandler, musicHandler)

        roleMedia = RoleMedia(
            activity = this,
            voiceRecorder = voiceRecorder,
            stopPreview = { previewPlayer.stop(emitIdle = true) },
            openAppSettings = {
                diagnosticsHandler.launchFirstResolvable(listOf(diagnosticsHandler.appDetailsIntent()))
            },
        )
        roleMedia.register(flutterEngine.dartExecutor.binaryMessenger)

        EventChannel(flutterEngine.dartExecutor.binaryMessenger, EVENT_CHANNEL)
            .setStreamHandler(object : EventChannel.StreamHandler {
                override fun onListen(arguments: Any?, events: EventChannel.EventSink?) {
                    eventSink = events
                }

                override fun onCancel(arguments: Any?) {
                    eventSink = null
                }
            })

        EventChannel(flutterEngine.dartExecutor.binaryMessenger, RECORDING_EVENT_CHANNEL)
            .setStreamHandler(object : EventChannel.StreamHandler {
                override fun onListen(arguments: Any?, events: EventChannel.EventSink?) {
                    recordingEventSink = events
                }

                override fun onCancel(arguments: Any?) {
                    recordingEventSink = null
                }
            })

        EventChannel(flutterEngine.dartExecutor.binaryMessenger, MUSIC_EVENT_CHANNEL)
            .setStreamHandler(object : EventChannel.StreamHandler {
                override fun onListen(arguments: Any?, events: EventChannel.EventSink?) {
                    musicEventSink = events
                    MusicSessionHost.attachEmitter(musicEventEmitter)
                    events?.success(musicPlayer.getState())
                }

                override fun onCancel(arguments: Any?) {
                    musicEventSink = null
                    MusicSessionHost.detachEmitter(musicEventEmitter)
                }
            })

        EventChannel(flutterEngine.dartExecutor.binaryMessenger, MODEL_DOWNLOAD_EVENT_CHANNEL)
            .setStreamHandler(object : EventChannel.StreamHandler {
                override fun onListen(arguments: Any?, events: EventChannel.EventSink?) {
                    downloadProgressUnsubscribe?.invoke()
                    downloadProgressUnsubscribe = null
                    val targetSink = events
                    modelDownloadEventSink = targetSink
                    if (targetSink == null) return
                    val sequenceGate = MonotonicInitEventGate()
                    val listener: (Long, Map<String, Any?>) -> Unit = { seq, progress ->
                        if (!activityDestroyed.get()) {
                            mainHandler.post {
                                if (!activityDestroyed.get() &&
                                    modelDownloadEventSink === targetSink &&
                                    sequenceGate.shouldDeliver(seq)
                                ) {
                                    targetSink.success(progress)
                                }
                            }
                        }
                    }
                    downloadProgressUnsubscribe =
                        ActiveDownloadTracker.shared.addOrderedListener(listener)
                }

                override fun onCancel(arguments: Any?) {
                    downloadProgressUnsubscribe?.invoke()
                    downloadProgressUnsubscribe = null
                    modelDownloadEventSink = null
                }
            })

        EventChannel(flutterEngine.dartExecutor.binaryMessenger, ENGINE_INIT_EVENT_CHANNEL)
            .setStreamHandler(object : EventChannel.StreamHandler {
                override fun onListen(arguments: Any?, events: EventChannel.EventSink?) {
                    initProgressUnsubscribe?.invoke()
                    initProgressUnsubscribe = null
                    val targetSink = events
                    engineInitEventSink = targetSink
                    if (targetSink == null) return
                    val sequenceGate = MonotonicInitEventGate()
                    val listener: (Long, EngineInitProgress) -> Unit = { seq, progress ->
                        if (!activityDestroyed.get()) {
                            mainHandler.post {
                                if (!activityDestroyed.get() &&
                                    engineInitEventSink === targetSink &&
                                    sequenceGate.shouldDeliver(seq)
                                ) {
                                    targetSink.success(progress.toMap())
                                }
                            }
                        }
                    }
                    initProgressUnsubscribe = EngineBridge.addOrderedInitProgressListener(listener)
                }

                override fun onCancel(arguments: Any?) {
                    initProgressUnsubscribe?.invoke()
                    initProgressUnsubscribe = null
                    engineInitEventSink = null
                }
            })

        val channel = MethodChannel(flutterEngine.dartExecutor.binaryMessenger, METHOD_CHANNEL)
        mainMethodChannel = channel
        channel.setMethodCallHandler { call, result ->
            for (handler in methodHandlers) {
                if (handler.handle(call, result)) return@setMethodCallHandler
            }
            result.notImplemented()
        }
        // Handle cold-start ACTION_SEND image/* share intent once the bridge is ready.
        musicPosterBridge.handleIncomingSendIntent(intent)
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        setIntent(intent)
        if (::musicPosterBridge.isInitialized) {
            musicPosterBridge.handleIncomingSendIntent(intent)
        }
    }

    override fun onRequestPermissionsResult(
        requestCode: Int,
        permissions: Array<out String>,
        grantResults: IntArray,
    ) {
        if (::roleMedia.isInitialized && roleMedia.onRequestPermissionsResult(requestCode, grantResults)) {
            return
        }
        for (handler in methodHandlers) {
            if (handler.onRequestPermissionsResult(requestCode, grantResults)) return
        }
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
    }

    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        if (::roleMedia.isInitialized && roleMedia.onResult(requestCode, resultCode, data)) return
        for (handler in methodHandlers) {
            if (handler.onActivityResult(requestCode, resultCode, data)) return
        }
        super.onActivityResult(requestCode, resultCode, data)
    }

    override fun onPause() {
        super.onPause()
        if (::roleMedia.isInitialized) {
            roleMedia.stop()
        }
        if (::previewPlayer.isInitialized) {
            previewPlayer.stop(emitIdle = true)
        }
        if (::voiceRecorder.isInitialized && voiceRecorder.isRecording()) {
            voiceRecorder.cancelAsync()
        }
    }

    override fun onDestroy() {
        activityDestroyed.set(true)
        downloadProgressUnsubscribe?.invoke()
        downloadProgressUnsubscribe = null
        modelDownloadEventSink = null
        initProgressUnsubscribe?.invoke()
        initProgressUnsubscribe = null
        musicEventSink = null
        MusicSessionHost.detachEmitter(musicEventEmitter)
        engineInitEventSink = null
        for (handler in methodHandlers) {
            handler.onDestroy()
        }
        if (::roleMedia.isInitialized) {
            roleMedia.destroy()
        } else if (::voiceRecorder.isInitialized) {
            voiceRecorder.cancelAsync()
        }
        if (::previewPlayer.isInitialized) {
            previewPlayer.stop(emitIdle = false)
        }
        workerExecutor.shutdown()
        super.onDestroy()
    }
}
