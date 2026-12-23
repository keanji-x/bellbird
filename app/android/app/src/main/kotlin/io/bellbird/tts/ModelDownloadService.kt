package io.bellbird.tts

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.Build
import android.os.IBinder
import android.os.SystemClock
import android.util.Log
import java.util.concurrent.atomic.AtomicLong
import kotlin.math.roundToInt

/**
 * Lightweight `dataSync` foreground service keeping active model downloads exempt from
 * background network firewall restrictions (e.g. HyperOS / Doze) when the user switches apps.
 *
 * Uses a [Controller] with strict lock ordering (`opLock` -> `lock`), monotonic session tokens,
 * and per-instance `instanceId` ownership so:
 * - State never transitions to `FOREGROUND` before `startForeground()` returns.
 * - `stop()` and `start()` (including their async Binder IPC calls) are serialized under
 *   `opLock` so a finishing request's `stopService()` can never stop a newer session.
 * - Updates arriving while `startForeground()` is in flight return a `catchUpSnapshot` posted
 *   immediately after promotion (guarded by `opLock` and active-token check).
 * - A stale service instance's `onDestroy()` can never reset a newer session.
 */
class ModelDownloadService : Service() {
    internal enum class LifecycleState {
        IDLE,
        STARTING,
        FOREGROUND,
    }

    internal data class Snapshot(
        val fileName: String,
        val progressPct: Int,
        val state: String,
    )

    internal data class PromotionResult(
        val shouldStopImmediately: Boolean,
        val token: Long = 0L,
        val catchUpSnapshot: Snapshot? = null,
    )

    internal class Controller(
        private val clockMs: () -> Long,
        private val throttleMs: Long = UPDATE_THROTTLE_MS,
    ) {
        // Lock ordering: opLock -> lock (never reverse).
        private val opLock = Any()
        private val lock = Any()
        private var nextToken = 1L
        private var activeToken = 0L
        private var activeInstanceId = 0L
        private var lifecycle = LifecycleState.IDLE
        private var pendingStop = false
        private var lastFileName = ""
        private var lastProgressPct = 0
        private var lastState = "downloading"
        private var hasNotified = false
        private var lastNotifyElapsedMs = 0L
        private var lastNotifiedPct = -1
        private var lastNotifiedState = ""

        fun start(
            fileName: String,
            initialState: String = "downloading",
            launchForegroundService: () -> Unit,
            notifyImmediate: (Long, Snapshot) -> Unit = { _, _ -> },
        ): Long = synchronized(opLock) {
            val normalizedState = when (initialState) {
                "copying", "verifying", "extracting", "initializing" -> initialState
                else -> "downloading"
            }
            val token: Long
            val needLaunch: Boolean
            val immediateSnapshot: Snapshot?
            synchronized(lock) {
                token = nextToken++
                activeToken = token
                pendingStop = false
                lastFileName = fileName
                lastProgressPct = 0
                lastState = normalizedState
                hasNotified = false
                lastNotifyElapsedMs = 0L
                lastNotifiedPct = -1
                lastNotifiedState = ""
                if (lifecycle == LifecycleState.IDLE) {
                    lifecycle = LifecycleState.STARTING
                    needLaunch = true
                    immediateSnapshot = null
                } else {
                    needLaunch = false
                    immediateSnapshot = if (lifecycle == LifecycleState.FOREGROUND) {
                        val snap = Snapshot(fileName, 0, normalizedState)
                        hasNotified = true
                        lastNotifyElapsedMs = clockMs()
                        lastNotifiedPct = 0
                        lastNotifiedState = normalizedState
                        snap
                    } else {
                        null
                    }
                }
            }
            if (needLaunch) {
                try {
                    launchForegroundService()
                } catch (t: Throwable) {
                    synchronized(lock) {
                        if (activeToken == token) {
                            activeToken = 0L
                            pendingStop = false
                            hasNotified = false
                            lastNotifyElapsedMs = 0L
                            lastNotifiedPct = -1
                            lastNotifiedState = ""
                        }
                        if (lifecycle == LifecycleState.STARTING) {
                            lifecycle = LifecycleState.IDLE
                            activeInstanceId = 0L
                        }
                    }
                    throw t
                }
            } else if (immediateSnapshot != null) {
                notifyImmediate(token, immediateSnapshot)
            }
            token
        }

        fun isTokenActive(token: Long): Boolean =
            token != 0L && synchronized(lock) { token == activeToken }

        fun updateProgress(
            token: Long,
            fileName: String,
            progress: Double,
            state: String = "downloading",
            onNotify: (Snapshot) -> Unit = {},
        ): Snapshot? {
            if (token == 0L) return null
            val normalizedState = when (state) {
                "copying", "verifying", "extracting", "initializing" -> state
                else -> "downloading"
            }
            val pct = (progress.coerceIn(0.0, 1.0) * 100.0).roundToInt()
            return synchronized(opLock) {
                val snap = synchronized(lock) {
                    if (token != activeToken) return@synchronized null
                    lastFileName = fileName
                    lastProgressPct = pct
                    lastState = normalizedState
                    if (lifecycle != LifecycleState.FOREGROUND) {
                        return@synchronized null
                    }
                    val now = clockMs()
                    val stateChanged = !hasNotified || normalizedState != lastNotifiedState
                    if (!stateChanged) {
                        if (pct == lastNotifiedPct && now - lastNotifyElapsedMs < throttleMs) {
                            return@synchronized null
                        }
                        if (now - lastNotifyElapsedMs < throttleMs && pct < 100) {
                            return@synchronized null
                        }
                    }
                    hasNotified = true
                    lastNotifyElapsedMs = now
                    lastNotifiedPct = pct
                    lastNotifiedState = normalizedState
                    Snapshot(fileName, pct, normalizedState)
                }
                if (snap != null) {
                    onNotify(snap)
                }
                snap
            }
        }

        /**
         * Stops the session matching [token], serializing state transition with [cancelNotification]
         * and [stopService] under [opLock] so a finishing session's `stopService()` can never race
         * after a newer session's `startForegroundService()`.
         */
        fun stop(
            token: Long,
            cancelNotification: () -> Unit = {},
            stopService: () -> Unit = {},
        ): Boolean {
            if (token == 0L) return false
            synchronized(opLock) {
                val shouldStopNow = synchronized(lock) {
                    if (token != activeToken) return@synchronized false
                    activeToken = 0L
                    hasNotified = false
                    lastNotifyElapsedMs = 0L
                    lastNotifiedPct = -1
                    lastNotifiedState = ""
                    when (lifecycle) {
                        LifecycleState.STARTING -> {
                            pendingStop = true
                            false
                        }
                        LifecycleState.FOREGROUND -> {
                            pendingStop = false
                            lifecycle = LifecycleState.IDLE
                            activeInstanceId = 0L
                            true
                        }
                        LifecycleState.IDLE -> {
                            pendingStop = false
                            activeInstanceId = 0L
                            false
                        }
                    }
                }
                if (shouldStopNow) {
                    cancelNotification()
                    stopService()
                }
                return shouldStopNow
            }
        }

        /**
         * Captures the latest snapshot for `startForeground()` WITHOUT promoting state to
         * `FOREGROUND` yet. Call [onForegroundPromoted] or [onForegroundFailed] after
         * `startForeground()` returns.
         */
        fun prepareStartCommand(
            instanceId: Long,
            intentFileName: String,
            intentPct: Int,
            intentState: String,
        ): Snapshot {
            synchronized(lock) {
                activeInstanceId = instanceId
                return Snapshot(
                    fileName = lastFileName.ifEmpty { intentFileName },
                    progressPct = if (lastFileName.isNotEmpty() || activeToken != 0L) {
                        lastProgressPct
                    } else {
                        intentPct.coerceIn(0, 100)
                    },
                    state = if (lastFileName.isNotEmpty() || activeToken != 0L) {
                        lastState
                    } else {
                        intentState.ifEmpty { "downloading" }
                    },
                )
            }
        }

        /**
         * Completes promotion after `startForeground()` succeeds.
         * - Returns `shouldStopImmediately = true` when `stop()` raced ahead before/during promotion.
         * - Returns a non-null `catchUpSnapshot` when updates (e.g. `verifying`/`initializing`)
         *   arrived between [prepareStartCommand] and promotion completion.
         */
        fun onForegroundPromoted(
            instanceId: Long,
            renderedSnapshot: Snapshot,
            onNotify: (Snapshot) -> Unit = {},
        ): PromotionResult = synchronized(opLock) {
            val result = synchronized(lock) {
                if (pendingStop || activeToken == 0L) {
                    pendingStop = false
                    if (activeInstanceId == instanceId) {
                        activeInstanceId = 0L
                        lifecycle = LifecycleState.IDLE
                    }
                    hasNotified = false
                    lastNotifyElapsedMs = 0L
                    lastNotifiedPct = -1
                    lastNotifiedState = ""
                    return@synchronized PromotionResult(shouldStopImmediately = true)
                }
                activeInstanceId = instanceId
                lifecycle = LifecycleState.FOREGROUND
                val latest = Snapshot(lastFileName, lastProgressPct, lastState)
                val catchUp = if (latest != renderedSnapshot) latest else null
                hasNotified = true
                lastNotifyElapsedMs = clockMs()
                lastNotifiedPct = latest.progressPct
                lastNotifiedState = latest.state
                PromotionResult(
                    shouldStopImmediately = false,
                    token = activeToken,
                    catchUpSnapshot = catchUp,
                )
            }
            if (result.catchUpSnapshot != null) {
                onNotify(result.catchUpSnapshot)
            }
            result
        }

        /**
         * Rolls back cleanly if `startForeground()` threw an exception.
         */
        fun onForegroundFailed(instanceId: Long) {
            synchronized(lock) {
                if (activeInstanceId == instanceId) {
                    activeInstanceId = 0L
                    activeToken = 0L
                    pendingStop = false
                    lifecycle = LifecycleState.IDLE
                    hasNotified = false
                    lastNotifyElapsedMs = 0L
                    lastNotifiedPct = -1
                    lastNotifiedState = ""
                }
            }
        }

        /**
         * Resets controller state ONLY when called by the currently owning service instance,
         * preventing a stale `onDestroy()` from clearing a newer session.
         */
        fun onTimeoutOrDestroy(instanceId: Long): Boolean {
            synchronized(lock) {
                if (instanceId == 0L || instanceId != activeInstanceId) {
                    return false
                }
                activeInstanceId = 0L
                activeToken = 0L
                pendingStop = false
                lifecycle = LifecycleState.IDLE
                hasNotified = false
                lastNotifyElapsedMs = 0L
                lastNotifiedPct = -1
                lastNotifiedState = ""
                return true
            }
        }

        internal fun lifecycleForTest(): LifecycleState = synchronized(lock) { lifecycle }
        internal fun activeInstanceIdForTest(): Long = synchronized(lock) { activeInstanceId }
    }

    companion object {
        private const val TAG = "BellbirdDownloadSvc"
        private const val CHANNEL_ID = "bellbird_model_download"
        private const val NOTIFICATION_ID = 4107
        private const val ACTION_START = "io.bellbird.tts.action.MODEL_DOWNLOAD_START"
        private const val EXTRA_FILE_NAME = "file_name"
        private const val EXTRA_PROGRESS_PCT = "progress_pct"
        private const val EXTRA_STATE = "state"
        internal const val UPDATE_THROTTLE_MS = 500L

        private val nextInstanceId = AtomicLong(0L)
        private val controller = Controller(clockMs = { SystemClock.elapsedRealtime() })

        fun start(
            context: Context,
            fileName: String,
            initialState: String = "downloading",
        ): Long {
            val normalizedState = when (initialState) {
                "copying", "verifying", "extracting", "initializing" -> initialState
                else -> "downloading"
            }
            val appCtx = context.applicationContext
            val intent = Intent(appCtx, ModelDownloadService::class.java).apply {
                action = ACTION_START
                putExtra(EXTRA_FILE_NAME, fileName)
                putExtra(EXTRA_PROGRESS_PCT, 0)
                putExtra(EXTRA_STATE, normalizedState)
            }
            return runCatching {
                controller.start(
                    fileName = fileName,
                    initialState = normalizedState,
                    launchForegroundService = {
                        launchForegroundWithChannelCheck(
                            ensureChannel = { ensureChannel(appCtx) },
                            startService = {
                                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                                    appCtx.startForegroundService(intent)
                                } else {
                                    appCtx.startService(intent)
                                }
                            },
                        )
                    },
                    notifyImmediate = { _, snap ->
                        postNotificationRaw(appCtx, snap)
                    },
                )
            }.onFailure { e ->
                Log.w(TAG, "Unable to start foreground download service: ${e.javaClass.simpleName}")
            }.getOrDefault(0L)
        }

        fun updateProgress(
            context: Context,
            token: Long,
            fileName: String,
            progress: Double,
            state: String = "downloading",
        ) {
            val appCtx = context.applicationContext
            controller.updateProgress(
                token = token,
                fileName = fileName,
                progress = progress,
                state = state,
                onNotify = { snap -> postNotificationRaw(appCtx, snap) },
            )
        }

        fun stop(context: Context, token: Long) {
            val appCtx = context.applicationContext
            controller.stop(
                token = token,
                cancelNotification = {
                    runCatching {
                        appCtx.getSystemService(NotificationManager::class.java)?.cancel(NOTIFICATION_ID)
                    }
                },
                stopService = {
                    runCatching {
                        appCtx.stopService(Intent(appCtx, ModelDownloadService::class.java))
                    }
                },
            )
        }

        private fun postNotificationRaw(appCtx: Context, snapshot: Snapshot) {
            runCatching {
                if (!ensureChannel(appCtx)) return@runCatching
                val nm = appCtx.getSystemService(NotificationManager::class.java) ?: return@runCatching
                nm.notify(
                    NOTIFICATION_ID,
                    buildNotification(appCtx, snapshot.fileName, snapshot.progressPct, snapshot.state),
                )
            }
        }

        private fun ensureChannel(context: Context): Boolean {
            if (Build.VERSION.SDK_INT < Build.VERSION_CODES.O) return true
            return try {
                val nm = context.getSystemService(NotificationManager::class.java) ?: return false
                if (nm.getNotificationChannel(CHANNEL_ID) != null) return true
                val channel = NotificationChannel(
                    CHANNEL_ID,
                    "模型下载",
                    NotificationManager.IMPORTANCE_LOW,
                ).apply {
                    description = "保持离线语音模型包在后台稳定下载"
                    setSound(null, null)
                    enableVibration(false)
                }
                nm.createNotificationChannel(channel)
                true
            } catch (t: Throwable) {
                Log.w(TAG, "ensureChannel failed: ${t.javaClass.simpleName}")
                false
            }
        }

        private fun buildNotification(
            context: Context,
            fileName: String,
            progressPct: Int,
            state: String = "downloading",
        ): Notification {
            val launchIntent = Intent(context, MainActivity::class.java).apply {
                flags = Intent.FLAG_ACTIVITY_SINGLE_TOP or Intent.FLAG_ACTIVITY_CLEAR_TOP
            }
            val piFlags = PendingIntent.FLAG_UPDATE_CURRENT or
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.M) PendingIntent.FLAG_IMMUTABLE else 0
            val contentIntent = PendingIntent.getActivity(context, 0, launchIntent, piFlags)

            val copy = when (state) {
                "copying" -> NotificationCopy(
                    title = if (fileName.isNotEmpty()) "正在导入 $fileName" else "正在导入语音模型",
                    text = "读取中 $progressPct%",
                    progress = progressPct,
                    indeterminate = progressPct == 0,
                )
                "verifying" -> NotificationCopy(
                    title = if (fileName.isNotEmpty()) "正在校验 $fileName" else "正在校验语音模型",
                    text = "正在校验文件完整性…",
                    progress = 0,
                    indeterminate = true,
                )
                "extracting" -> NotificationCopy(
                    title = if (fileName.isNotEmpty()) "正在解压 $fileName" else "正在解压语音模型",
                    text = "解压中 $progressPct%",
                    progress = progressPct,
                    indeterminate = progressPct == 0,
                )
                "initializing" -> NotificationCopy(
                    title = if (fileName.isNotEmpty()) "正在加载 $fileName" else "正在加载语音模型",
                    text = "正在初始化语音引擎…",
                    progress = 100,
                    indeterminate = true,
                )
                else -> NotificationCopy(
                    title = if (fileName.isNotEmpty()) "正在下载 $fileName" else "正在下载语音模型",
                    text = "$progressPct%",
                    progress = progressPct,
                    indeterminate = progressPct == 0,
                )
            }

            val builder = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                Notification.Builder(context, CHANNEL_ID)
            } else {
                @Suppress("DEPRECATION")
                Notification.Builder(context)
            }
            return builder
                .setSmallIcon(android.R.drawable.stat_sys_download)
                .setContentTitle(copy.title)
                .setContentText(copy.text)
                .setProgress(100, copy.progress, copy.indeterminate)
                .setOngoing(true)
                .setOnlyAlertOnce(true)
                .setContentIntent(contentIntent)
                .build()
        }

        internal fun launchForegroundWithChannelCheck(
            ensureChannel: () -> Boolean,
            startService: () -> Unit,
        ) {
            if (!ensureChannel()) {
                throw IllegalStateException("notification channel unavailable")
            }
            startService()
        }

        internal fun <T> buildNotificationWithFallback(
            ensureChannel: () -> Boolean,
            buildPrimary: () -> T,
            buildFallback: () -> T,
            onError: (Throwable) -> Unit = {},
        ): T? {
            val channelReady = runCatching { ensureChannel() }
                .onFailure(onError)
                .getOrDefault(false)
            if (!channelReady) {
                return null
            }
            return runCatching { buildPrimary() }
                .onFailure(onError)
                .getOrElse {
                    runCatching { buildFallback() }
                        .onFailure(onError)
                        .getOrNull()
                }
        }

        private fun buildFallbackNotification(context: Context, fileName: String): Notification {
            val builder = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                Notification.Builder(context, CHANNEL_ID)
            } else {
                @Suppress("DEPRECATION")
                Notification.Builder(context)
            }
            return builder
                .setSmallIcon(android.R.drawable.stat_sys_download)
                .setContentTitle(if (fileName.isNotEmpty()) fileName else "Bellbird")
                .build()
        }

        private data class NotificationCopy(
            val title: String,
            val text: String,
            val progress: Int,
            val indeterminate: Boolean,
        )
    }

    private val instanceId = nextInstanceId.incrementAndGet()

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        val intentFileName = intent?.getStringExtra(EXTRA_FILE_NAME).orEmpty()
        val intentPct = (intent?.getIntExtra(EXTRA_PROGRESS_PCT, 0) ?: 0).coerceIn(0, 100)
        val intentState = intent?.getStringExtra(EXTRA_STATE).orEmpty().ifEmpty { "downloading" }
        val snapshot = controller.prepareStartCommand(instanceId, intentFileName, intentPct, intentState)
        // Android 14+ requires startForeground() even when stop() raced ahead before
        // onStartCommand was dispatched, otherwise ForegroundServiceDidNotStartInTimeException.
        val notification = buildNotificationWithFallback(
            ensureChannel = { ensureChannel(this) },
            buildPrimary = {
                buildNotification(this, snapshot.fileName, snapshot.progressPct, snapshot.state)
            },
            buildFallback = { buildFallbackNotification(this, snapshot.fileName) },
            onError = { e -> Log.w(TAG, "Notification prep failed: ${e.javaClass.simpleName}") },
        )
        if (notification == null) {
            controller.onForegroundFailed(instanceId)
            stopSelf(startId)
            return START_NOT_STICKY
        }
        val promoted = startForegroundCompat(notification)
        if (!promoted) {
            controller.onForegroundFailed(instanceId)
            stopSelf(startId)
            return START_NOT_STICKY
        }
        val result = controller.onForegroundPromoted(
            instanceId = instanceId,
            renderedSnapshot = snapshot,
            onNotify = { snap -> postNotificationRaw(applicationContext, snap) },
        )
        if (result.shouldStopImmediately) {
            stopForegroundCompat()
            stopSelf(startId)
        }
        return START_NOT_STICKY
    }

    override fun onTimeout(startId: Int, fgsType: Int) {
        Log.w(TAG, "dataSync foreground service timeout reached (startId=$startId, fgsType=$fgsType)")
        controller.onTimeoutOrDestroy(instanceId)
        stopForegroundCompat()
        stopSelf(startId)
    }

    override fun onDestroy() {
        controller.onTimeoutOrDestroy(instanceId)
        stopForegroundCompat()
        super.onDestroy()
    }

    private fun startForegroundCompat(notification: Notification): Boolean {
        return runCatching {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                startForeground(
                    NOTIFICATION_ID,
                    notification,
                    ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC,
                )
            } else {
                startForeground(NOTIFICATION_ID, notification)
            }
            true
        }.onFailure { e ->
            Log.w(TAG, "startForeground failed: ${e.javaClass.simpleName}")
        }.getOrDefault(false)
    }

    private fun stopForegroundCompat() {
        runCatching {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.N) {
                stopForeground(STOP_FOREGROUND_REMOVE)
            } else {
                @Suppress("DEPRECATION")
                stopForeground(true)
            }
        }
    }
}
