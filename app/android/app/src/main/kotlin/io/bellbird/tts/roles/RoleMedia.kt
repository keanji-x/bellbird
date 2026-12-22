package io.bellbird.tts.roles

import android.Manifest
import android.app.Activity
import android.content.Intent
import android.content.pm.PackageManager
import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioTrack
import android.net.Uri
import android.os.Handler
import android.os.Looper
import android.provider.OpenableColumns
import io.bellbird.tts.EngineBridge
import io.bellbird.tts.speech.VoicePreferences
import io.bellbird.tts.speech.streamPreviewSamples
import io.flutter.plugin.common.BinaryMessenger
import io.flutter.plugin.common.MethodCall
import io.flutter.plugin.common.MethodChannel
import java.io.ByteArrayOutputStream
import java.io.InputStream
import java.io.OutputStream
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean

/** A session keeps decoded or recorded audio on Android. Flutter receives only peaks and times. */
class RoleMedia(
    private val activity: Activity,
    private val voiceRecorder: VoiceRecorder,
    private val stopPreview: () -> Unit = {},
    private val openAppSettings: () -> Unit = {},
) {
    companion object {
        private const val REQ_PICK_MEDIA = 4120
        private const val REQ_RECORD_AUDIO = 4121
        private const val REQ_IMPORT_ANCHOR = 4122
        private const val REQ_EXPORT_ANCHOR = 4123
        private const val MAX_ANCHOR_IMPORT_BYTES = 1_310_720
        private const val ANCHOR_READ_TIMEOUT_MS = 10_000L
    }

    private val context = activity.applicationContext
    private val main = Handler(Looper.getMainLooper())
    private val worker = Executors.newSingleThreadExecutor()
    private val managed = context.getSharedPreferences("role_sources", 0)
    private val tokenLock = Any()
    private var token = 0L
    private var activeAnchorInput: InputStream? = null
    private var cancelActiveAnchorImport: (() -> Unit)? = null
    @Volatile private var closed = false
    @Volatile private var playRevision = 0
    @Volatile private var playingClipId: Int? = null
    @Volatile private var workRevision = 0
    private var nextClipId = 0
    private var pendingPick: MethodChannel.Result? = null
    private var pendingImportAnchor: Pair<MethodChannel.Result, String?>? = null
    private var pendingExportAnchor: Pair<MethodChannel.Result, ByteArray>? = null
    private var exportPreparing = false
    private var pendingRecordPermission: MethodChannel.Result? = null
    private data class Window(val uri: Uri?, val pcm: DecodedPcm)
    private val clips = mutableMapOf<Int, Window>()

    fun register(messenger: BinaryMessenger) {
        MethodChannel(messenger, "io.bellbird.tts/role_media").setMethodCallHandler(::handle)
    }

    private fun handle(call: MethodCall, result: MethodChannel.Result) {
        when (call.method) {
            "pick" -> {
                if (hasPendingPicker()) return result.error("BUSY", null, null)
                pendingPick = result
                val intent = Intent(Intent.ACTION_OPEN_DOCUMENT).apply {
                    addCategory(Intent.CATEGORY_OPENABLE)
                    type = "*/*"
                    putExtra(Intent.EXTRA_MIME_TYPES, arrayOf("video/*", "audio/*"))
                }
                try {
                    @Suppress("DEPRECATION")
                    activity.startActivityForResult(intent, REQ_PICK_MEDIA)
                } catch (_: Exception) {
                    pendingPick = null
                    result.error("PICK_FAILED", null, null)
                }
            }
            "importAnchor" -> {
                if (hasPendingPicker()) return result.error("BUSY", null, null)
                val name = call.argument<String>("name")?.trim()?.takeIf { it.isNotEmpty() }
                pendingImportAnchor = result to name
                val intent = Intent(Intent.ACTION_OPEN_DOCUMENT).apply {
                    addCategory(Intent.CATEGORY_OPENABLE)
                    type = "*/*"
                    putExtra(
                        Intent.EXTRA_MIME_TYPES,
                        arrayOf("audio/wav", "audio/x-wav", "audio/wave", "application/octet-stream"),
                    )
                }
                try {
                    @Suppress("DEPRECATION")
                    activity.startActivityForResult(intent, REQ_IMPORT_ANCHOR)
                } catch (_: Exception) {
                    pendingImportAnchor = null
                    result.error("PICK_FAILED", null, null)
                }
            }
            "exportAnchor" -> {
                if (hasPendingPicker()) return result.error("BUSY", null, null)
                val voiceId = call.argument<String>("voiceId").orEmpty().trim()
                if (!isSafeCustomVoiceId(voiceId)) {
                    return result.error("INVALID_ARG", null, null)
                }
                val includeTranscript = call.argument<Boolean>("includeTranscript") == true
                val rawName = call.argument<String>("suggestedName").orEmpty().trim()
                val safeTitle = rawName
                    .replace(Regex("[\\\\/:*?\"<>|\\p{Cntrl}]"), "_")
                    .trim('_', '.', ' ')
                    .take(40)
                    .ifEmpty { "bellbird_voice" }
                exportPreparing = true
                // Build WAV bytes BEFORE opening SAF so export failure never creates/deletes a user file.
                worker.execute {
                    val bytes = runCatching {
                        EngineBridge.exportAnchorWav(context, voiceId, includeTranscript)
                    }.getOrNull()
                    main.post {
                        exportPreparing = false
                        if (closed) {
                            result.error("CANCELLED", null, null)
                        } else if (bytes == null) {
                            result.error("EXPORT", null, null)
                        } else if (hasPendingPicker()) {
                            result.error("BUSY", null, null)
                        } else {
                            pendingExportAnchor = result to bytes
                            val intent = Intent(Intent.ACTION_CREATE_DOCUMENT).apply {
                                addCategory(Intent.CATEGORY_OPENABLE)
                                type = "audio/wav"
                                putExtra(Intent.EXTRA_TITLE, "$safeTitle.wav")
                            }
                            try {
                                @Suppress("DEPRECATION")
                                activity.startActivityForResult(intent, REQ_EXPORT_ANCHOR)
                            } catch (_: Exception) {
                                pendingExportAnchor = null
                                result.error("EXPORT", null, null)
                            }
                        }
                    }
                }
            }
            "recordStart" -> {
                if (pendingRecordPermission != null) {
                    return result.error("BUSY", null, null)
                }
                stop()
                stopPreview()
                if (activity.checkSelfPermission(Manifest.permission.RECORD_AUDIO) ==
                    PackageManager.PERMISSION_GRANTED
                ) {
                    startRecorderOnWorker(result)
                } else {
                    pendingRecordPermission = result
                    try {
                        activity.requestPermissions(
                            arrayOf(Manifest.permission.RECORD_AUDIO),
                            REQ_RECORD_AUDIO,
                        )
                    } catch (_: Exception) {
                        pendingRecordPermission = null
                        result.error("RECORD_ERROR", null, null)
                    }
                }
            }
            "recordStop" -> {
                val name = call.argument<String>("name").orEmpty().trim().ifEmpty { "本地录音" }
                finishRecording(name, result)
            }
            "recordCancel" -> {
                // Immediately unblock blocking AudioRecord.read(), then join teardown on worker so
                // an immediate retry of recordStart never hits BUSY.
                voiceRecorder.cancelAsync()
                worker.execute { voiceRecorder.cancel() }
                result.success(null)
            }
            "openAppSettings" -> {
                runCatching { openAppSettings() }
                result.success(null)
            }
            "seek" -> {
                val window = clips[call.argument<Int>("clip")] ?: return result.error("EXPIRED", null, null)
                val uri = window.uri ?: return result.error("INVALID_RANGE", null, null)
                val offset = call.argument<Number>("offsetMs")?.toLong() ?: 0L
                if (offset < 0 || offset >= window.pcm.totalMs) return result.error("INVALID_RANGE", null, null)
                stop()
                decode(uri, offset, result)
            }
            "play", "enroll" -> {
                if (call.method == "enroll") cancel() else stop()
                val id = call.argument<Int>("clip")
                val pcm = clips[id]?.pcm ?: return result.error("EXPIRED", null, null)
                val start = call.argument<Int>("startMs") ?: -1
                val end = call.argument<Int>("endMs") ?: -1
                if (start < 0 || end <= start || end > pcm.durationMs) {
                    return result.error("INVALID_RANGE", null, null)
                }
                if (call.method == "enroll" && end - start > VoiceRecorder.MAX_RECORD_SECONDS * 1_000) {
                    return result.error("INVALID_RANGE", null, null)
                }
                val isFullClip = start == 0 && end.toLong() == pcm.durationMs
                val first = if (isFullClip) 0 else (start.toLong() * pcm.sampleRate / 1000).toInt()
                val last = if (isFullClip) pcm.samples.size else (end.toLong() * pcm.sampleRate / 1000).toInt().coerceAtMost(pcm.samples.size)
                if (call.method == "play") {
                    val rev = ++playRevision
                    playingClipId = id
                    worker.execute { play(pcm, first, last, rev, result) }
                } else {
                    if (call.argument<Boolean>("authorized") != true) {
                        return result.error("UNAUTHORIZED", null, null)
                    }
                    val name = call.argument<String>("name").orEmpty().ifBlank { "新角色" }
                    val rev = ++workRevision
                    worker.execute { enroll(pcm, first, last, name, rev, result) }
                }
            }
            "design" -> {
                cancel()
                val prompt = call.argument<String>("prompt").orEmpty().trim()
                if (prompt.isEmpty()) {
                    return result.error("INVALID_ARG", null, null)
                }
                val name = call.argument<String>("name").orEmpty().ifBlank { "新角色" }
                val rev = ++workRevision
                worker.execute { design(prompt, name, rev, result) }
            }
            "release" -> {
                val id = call.argument<Int>("clip")
                if (id != null && id == playingClipId) {
                    stop()
                }
                clips.remove(id)
                result.success(null)
            }
            "cleanup" -> worker.execute {
                try {
                    reclaimUnusedSources()
                    main.post { result.success(null) }
                } catch (_: Exception) {
                    main.post { result.error("CLEANUP", null, null) }
                }
            }
            "stop" -> {
                stop()
                result.success(null)
            }
            "cancel" -> {
                cancel()
                result.success(null)
            }
            else -> result.notImplemented()
        }
    }

    private fun reclaimUnusedSources() {
        val saved = VoicePreferences.getCustomStylePresets(context).map { it.sourceId }.toSet()
        val sources = managed.getStringSet("owned", emptySet()).orEmpty().toMutableSet()
        // Only files enrolled by this editor are ours to reclaim. Copies share a source.
        for (id in sources.toList()) {
            if (id in saved || id == VoicePreferences.getDefaultVoiceId(context)) continue
            val status = EngineBridge.deleteCustomVoice(context, id)
            if (status == EngineBridge.STATUS_OK || status == EngineBridge.STATUS_ERR_UNKNOWN_VOICE) {
                sources.remove(id)
            }
        }
        managed.edit().putStringSet("owned", sources).apply()
    }

    private fun hasPendingPicker(): Boolean =
        pendingPick != null || pendingImportAnchor != null || pendingExportAnchor != null || exportPreparing

    fun onResult(request: Int, code: Int, data: Intent?): Boolean {
        when (request) {
            REQ_PICK_MEDIA -> {
                val reply = pendingPick ?: return true
                pendingPick = null
                val uri = data?.data
                if (code != Activity.RESULT_OK || uri == null) {
                    reply.success(null)
                    return true
                }
                decode(uri, 0, reply)
                return true
            }
            REQ_IMPORT_ANCHOR -> {
                val pending = pendingImportAnchor ?: return true
                pendingImportAnchor = null
                val (reply, nameOverride) = pending
                val uri = data?.data
                if (code != Activity.RESULT_OK || uri == null) {
                    reply.success(null)
                    return true
                }
                importAnchorFromUri(uri, nameOverride, reply)
                return true
            }
            REQ_EXPORT_ANCHOR -> {
                val pending = pendingExportAnchor ?: return true
                pendingExportAnchor = null
                val (reply, bytes) = pending
                val uri = data?.data
                if (code != Activity.RESULT_OK || uri == null) {
                    reply.success(false)
                    return true
                }
                exportAnchorBytesToUri(uri, bytes, reply)
                return true
            }
            else -> return false
        }
    }

    private fun importAnchorFromUri(uri: Uri, nameOverride: String?, reply: MethodChannel.Result) {
        cancel()
        val rev = workRevision
        val replied = AtomicBoolean(false)
        fun replySuccess(payload: Map<String, Any>) {
            if (replied.compareAndSet(false, true)) main.post { reply.success(payload) }
        }
        fun replyError(code: String, message: String? = null) {
            if (replied.compareAndSet(false, true)) main.post { reply.error(code, message, null) }
        }
        // Isolate potentially slow/stalled cloud SAF reads off the single `worker` thread with
        // an explicit timeout and one-shot reply guard so hung providers never wedge role management.
        var timeoutTask: Runnable? = null
        val readThread = Thread({
            val bytesResult = readBoundedBytesCancellable(uri, MAX_ANCHOR_IMPORT_BYTES, rev)
            timeoutTask?.let { main.removeCallbacks(it) }
            if (closed || rev != workRevision || replied.get()) {
                replyError("CANCELLED")
                return@Thread
            }
            val bytes = bytesResult.getOrElse { err ->
                val code = if (err.message == "TOO_LARGE") "TOO_LARGE" else "IMPORT_ANCHOR"
                replyError(code)
                return@Thread
            }
            try {
                worker.execute {
                    try {
                        val activeToken = synchronized(tokenLock) {
                            if (closed || rev != workRevision || replied.get()) throw InterruptedException()
                            val fresh = EngineBridge.nativeCancelTokenNew()
                            check(fresh != 0L)
                            token = fresh
                            fresh
                        }
                        val op = EngineBridge.importAnchorWav(
                            context = context,
                            wavBytes = bytes,
                            displayNameOverride = nameOverride,
                            cancelTokenPtr = activeToken,
                        )
                        val voice = op.voice
                        if (op.isOk && voice != null) {
                            val owned = managed.getStringSet("owned", emptySet()).orEmpty() + voice.voiceId
                            managed.edit().putStringSet("owned", owned).apply()
                        }
                        if (closed || workRevision != rev) replyError("CANCELLED")
                        else if (op.isOk && voice != null) {
                            replySuccess(
                                mapOf(
                                    "voiceId" to voice.voiceId,
                                    "displayName" to voice.displayName,
                                ),
                            )
                        } else {
                            replyError(op.errorCode ?: "IMPORT_ANCHOR", op.errorMessage)
                        }
                    } catch (_: Exception) {
                        replyError(if (closed || rev != workRevision) "CANCELLED" else "IMPORT_ANCHOR")
                    } finally {
                        synchronized(tokenLock) {
                            if (token != 0L) EngineBridge.nativeCancelTokenFree(token)
                            token = 0L
                        }
                    }
                }
            } catch (_: Exception) {
                replyError("CANCELLED")
            }
        }, "BellbirdAnchorRead").apply { isDaemon = true }
        val onTimeout = Runnable {
            if (replied.compareAndSet(false, true)) {
                workRevision++
                val toClose = synchronized(tokenLock) {
                    cancelActiveAnchorImport = null
                    val s = activeAnchorInput
                    activeAnchorInput = null
                    s
                }
                if (toClose != null) {
                    Thread({ runCatching { toClose.close() } }, "BellbirdCloseIn").apply { isDaemon = true }.start()
                }
                readThread.interrupt()
                reply.error("TIMEOUT", null, null)
            }
        }
        timeoutTask = onTimeout
        synchronized(tokenLock) {
            cancelActiveAnchorImport = {
                main.removeCallbacks(onTimeout)
                if (replied.compareAndSet(false, true)) {
                    main.post { reply.error("CANCELLED", null, null) }
                }
                readThread.interrupt()
            }
        }
        main.postDelayed(onTimeout, ANCHOR_READ_TIMEOUT_MS)
        readThread.start()
    }

    private fun readBoundedBytesCancellable(uri: Uri, maxBytes: Int, rev: Int): Result<ByteArray> {
        var opened: InputStream? = null
        return try {
            if (closed || rev != workRevision) return Result.failure(InterruptedException("CANCELLED"))
            val input = context.contentResolver.openInputStream(uri)
                ?: return Result.failure(IllegalStateException("Cannot open anchor WAV URI"))
            opened = input
            synchronized(tokenLock) {
                if (closed || rev != workRevision) {
                    runCatching { input.close() }
                    return Result.failure(InterruptedException("CANCELLED"))
                }
                activeAnchorInput = input
            }
            val out = ByteArrayOutputStream()
            val buf = ByteArray(16 * 1024)
            var total = 0
            while (true) {
                if (closed || rev != workRevision || Thread.currentThread().isInterrupted) {
                    return Result.failure(InterruptedException("CANCELLED"))
                }
                val n = input.read(buf)
                if (n <= 0) break
                total += n
                if (total > maxBytes) {
                    return Result.failure(IllegalArgumentException("TOO_LARGE"))
                }
                out.write(buf, 0, n)
            }
            Result.success(out.toByteArray())
        } catch (e: Exception) {
            Result.failure(e)
        } finally {
            synchronized(tokenLock) {
                if (activeAnchorInput === opened) {
                    activeAnchorInput = null
                }
            }
            opened?.let { runCatching { it.close() } }
        }
    }

    private fun exportAnchorBytesToUri(
        uri: Uri,
        bytes: ByteArray,
        reply: MethodChannel.Result,
    ) {
        // Isolate SAF write off `worker` with an explicit timeout and one-shot reply guard so a
        // stalled cloud provider cannot lock role management, and never delete the SAF URI on error.
        val replied = AtomicBoolean(false)
        val outLock = Any()
        var activeOut: OutputStream? = null
        var timeoutTask: Runnable? = null
        val writeThread = Thread({
            var opened: OutputStream? = null
            try {
                val stream = context.contentResolver.openOutputStream(uri, "wt")
                    ?: throw IllegalStateException("Cannot open output stream for anchor export")
                opened = stream
                synchronized(outLock) {
                    if (replied.get() || closed) {
                        runCatching { stream.close() }
                        return@Thread
                    }
                    activeOut = stream
                }
                stream.write(bytes)
                stream.flush()
                synchronized(outLock) {
                    if (activeOut === opened) activeOut = null
                }
                opened = null
                stream.close()
                timeoutTask?.let { main.removeCallbacks(it) }
                if (replied.compareAndSet(false, true)) {
                    main.post { reply.success(true) }
                }
            } catch (_: Exception) {
                timeoutTask?.let { main.removeCallbacks(it) }
                if (replied.compareAndSet(false, true)) {
                    main.post { reply.error("EXPORT", null, null) }
                }
            } finally {
                synchronized(outLock) {
                    if (activeOut === opened) activeOut = null
                }
                opened?.let { runCatching { it.close() } }
            }
        }, "BellbirdAnchorWrite").apply { isDaemon = true }
        val onTimeout = Runnable {
            if (replied.compareAndSet(false, true)) {
                val toClose = synchronized(outLock) {
                    val s = activeOut
                    activeOut = null
                    s
                }
                if (toClose != null) {
                    Thread({ runCatching { toClose.close() } }, "BellbirdCloseOut").apply { isDaemon = true }.start()
                }
                writeThread.interrupt()
                reply.error("TIMEOUT", null, null)
            }
        }
        timeoutTask = onTimeout
        main.postDelayed(onTimeout, ANCHOR_READ_TIMEOUT_MS)
        writeThread.start()
    }

    fun onRequestPermissionsResult(requestCode: Int, grantResults: IntArray): Boolean {
        if (requestCode != REQ_RECORD_AUDIO) return false
        val reply = pendingRecordPermission ?: return true
        pendingRecordPermission = null
        val granted = grantResults.isNotEmpty() && grantResults[0] == PackageManager.PERMISSION_GRANTED
        if (granted) {
            startRecorderOnWorker(reply)
        } else {
            val code = classifyMicPermissionDenial(
                activity.shouldShowRequestPermissionRationale(Manifest.permission.RECORD_AUDIO),
            )
            reply.error(code, null, null)
        }
        return true
    }

    private fun startRecorderOnWorker(reply: MethodChannel.Result) {
        worker.execute {
            if (closed) {
                main.post { reply.error("CANCELLED", null, null) }
                return@execute
            }
            if (voiceRecorder.isRecording()) {
                main.post { reply.error("BUSY", null, null) }
                return@execute
            }
            val started = voiceRecorder.start()
            main.post {
                if (closed) {
                    if (started.isSuccess) voiceRecorder.cancelAsync()
                    reply.error("CANCELLED", null, null)
                } else if (started.isSuccess) {
                    reply.success(
                        mapOf(
                            "recording" to true,
                            "sampleRate" to started.getOrThrow(),
                            "maxDurationMs" to (VoiceRecorder.MAX_RECORD_SECONDS * 1_000),
                        ),
                    )
                } else {
                    val err = started.exceptionOrNull()
                    val code = if (err is SecurityException) "PERMISSION_DENIED" else "RECORD_ERROR"
                    reply.error(code, err?.message, null)
                }
            }
        }
    }

    private fun finishRecording(name: String, reply: MethodChannel.Result) {
        stop()
        val rev = ++workRevision
        worker.execute {
            try {
                val recorded = voiceRecorder.stop()
                if (closed || rev != workRevision) {
                    main.post { reply.error("CANCELLED", null, null) }
                    return@execute
                }
                if (recorded == null || recorded.samples.isEmpty()) {
                    main.post { reply.error("NO_SPEECH", null, null) }
                    return@execute
                }
                val pcm = DecodedPcm(
                    samples = recorded.samples,
                    sampleRate = recorded.sampleRate,
                    offsetMs = 0L,
                    totalMs = recorded.durationMs,
                )
                val peaks = computeWaveformPeaks(pcm.samples)
                main.post {
                    if (closed || rev != workRevision) {
                        reply.error("CANCELLED", null, null)
                    } else if (!hasUsableSpeech(pcm, peaks)) {
                        reply.error("NO_SPEECH", null, null)
                    } else {
                        val clipId = ++nextClipId
                        clips[clipId] = Window(null, pcm)
                        reply.success(buildClipPayload(clipId, name, pcm, peaks, isRecording = true))
                    }
                }
            } catch (_: Exception) {
                main.post { reply.error(if (closed || rev != workRevision) "CANCELLED" else "RECORD_ERROR", null, null) }
            }
        }
    }

    private fun decode(uri: Uri, offsetMs: Long, reply: MethodChannel.Result) {
        val rev = ++workRevision
        worker.execute {
            try {
                val name = runCatching {
                    context.contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)
                        ?.use { if (it.moveToFirst()) it.getString(0) else null }
                }.getOrNull() ?: "参考声音"
                val pcm = AudioImportDecoder.decodeUri(context, uri, { closed || workRevision != rev }, offsetMs)
                val peaks = computeWaveformPeaks(pcm.samples)
                main.post {
                    if (closed || rev != workRevision) {
                        reply.error("CANCELLED", null, null)
                    } else if (!hasUsableSpeech(pcm, peaks)) {
                        reply.error("NO_SPEECH", null, null)
                    } else {
                        val clipId = ++nextClipId
                        clips[clipId] = Window(uri, pcm)
                        reply.success(buildClipPayload(clipId, name, pcm, peaks, isRecording = false))
                    }
                }
            } catch (_: Exception) {
                main.post { reply.error(if (closed || rev != workRevision) "CANCELLED" else "DECODE", null, null) }
            }
        }
    }

    private fun play(pcm: DecodedPcm, first: Int, last: Int, rev: Int, reply: MethodChannel.Result) {
        // The worker owns the track throughout. stop() only invalidates playRevision.
        fun cancelled() = closed || playRevision != rev
        var track: AudioTrack? = null
        try {
            val minBytes = AudioTrack.getMinBufferSize(
                pcm.sampleRate, AudioFormat.CHANNEL_OUT_MONO, AudioFormat.ENCODING_PCM_16BIT,
            )
            check(minBytes > 0)
            val output = AudioTrack.Builder()
                .setAudioAttributes(AudioAttributes.Builder().setUsage(AudioAttributes.USAGE_MEDIA)
                    .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH).build())
                .setAudioFormat(AudioFormat.Builder().setSampleRate(pcm.sampleRate)
                    .setEncoding(AudioFormat.ENCODING_PCM_16BIT)
                    .setChannelMask(AudioFormat.CHANNEL_OUT_MONO).build())
                .setTransferMode(AudioTrack.MODE_STREAM)
                .setBufferSizeInBytes(maxOf(minBytes * 2, 16384))
                .build()
            track = output
            if (!cancelled()) output.play()
            val written = streamPreviewSamples(first, last, ::cancelled) { offset, count ->
                output.write(pcm.samples, offset, count, AudioTrack.WRITE_NON_BLOCKING)
            }
            // Keep the tail audible, but remain cancellable during drain.
            val drainMs = output.bufferSizeInFrames * 1000L / pcm.sampleRate + 2000L
            val deadline = android.os.SystemClock.elapsedRealtime() + drainMs
            while (written && !cancelled() && output.playbackHeadPosition < last - first) {
                check(android.os.SystemClock.elapsedRealtime() < deadline)
                Thread.sleep(8)
            }
            main.post { reply.success(written && !cancelled()) }
        } catch (_: Exception) {
            main.post { reply.error("PLAY", null, null) }
        } finally {
            track?.let {
                runCatching { it.pause(); it.flush() }
                it.release()
            }
        }
    }

    private fun enroll(pcm: DecodedPcm, first: Int, last: Int, name: String, rev: Int, reply: MethodChannel.Result) {
        try {
            val activeToken = synchronized(tokenLock) {
                if (closed || rev != workRevision) throw InterruptedException()
                val fresh = EngineBridge.nativeCancelTokenNew()
                check(fresh != 0L)
                token = fresh
                fresh
            }
            val op = EngineBridge.createVoiceFromPcm(context, name, pcm.samples.copyOfRange(first, last),
                pcm.sampleRate, cancelTokenPtr = activeToken)
            val voice = op.voice
            if (op.isOk && voice != null) {
                val owned = managed.getStringSet("owned", emptySet()).orEmpty() + voice.voiceId
                managed.edit().putStringSet("owned", owned).apply()
            }
            main.post {
                if (closed || workRevision != rev) reply.error("CANCELLED", null, null)
                else if (op.isOk && voice != null) reply.success(voice.voiceId)
                else reply.error(op.errorCode ?: "ENROLL", null, null)
            }
        } catch (_: Exception) {
            main.post { reply.error(if (closed || rev != workRevision) "CANCELLED" else "ENROLL", null, null) }
        } finally {
            synchronized(tokenLock) {
                if (token != 0L) EngineBridge.nativeCancelTokenFree(token)
                token = 0L
            }
        }
    }

    private fun design(prompt: String, name: String, rev: Int, reply: MethodChannel.Result) {
        try {
            val activeToken = synchronized(tokenLock) {
                if (closed || rev != workRevision) throw InterruptedException()
                val fresh = EngineBridge.nativeCancelTokenNew()
                check(fresh != 0L)
                token = fresh
                fresh
            }
            val op = EngineBridge.createVoiceFromStyle(
                context = context,
                displayName = name,
                controlPrompt = prompt,
                languageTag = null,
                cancelTokenPtr = activeToken,
            )
            val voice = op.voice
            if (op.isOk && voice != null) {
                val owned = managed.getStringSet("owned", emptySet()).orEmpty() + voice.voiceId
                managed.edit().putStringSet("owned", owned).apply()
            }
            main.post {
                if (closed || workRevision != rev) reply.error("CANCELLED", null, null)
                else if (op.isOk && voice != null) reply.success(voice.voiceId)
                else reply.error(op.errorCode ?: "DESIGN", op.errorMessage, null)
            }
        } catch (_: Exception) {
            main.post { reply.error(if (closed || rev != workRevision) "CANCELLED" else "DESIGN", null, null) }
        } finally {
            synchronized(tokenLock) {
                if (token != 0L) EngineBridge.nativeCancelTokenFree(token)
                token = 0L
            }
        }
    }

    fun stop() {
        playRevision++
        playingClipId = null
    }

    private fun cancel() {
        stop()
        workRevision++
        voiceRecorder.cancelAsync()
        var toClose: InputStream? = null
        var onCancelImport: (() -> Unit)? = null
        synchronized(tokenLock) {
            if (token != 0L) EngineBridge.nativeCancel(token)
            toClose = activeAnchorInput
            activeAnchorInput = null
            onCancelImport = cancelActiveAnchorImport
            cancelActiveAnchorImport = null
        }
        onCancelImport?.invoke()
        val streamToClose = toClose
        if (streamToClose != null) {
            Thread({ runCatching { streamToClose.close() } }, "BellbirdCloseIn").apply { isDaemon = true }.start()
        }
    }

    fun destroy() {
        closed = true
        cancel()
        pendingPick?.error("CANCELLED", null, null)
        pendingPick = null
        pendingImportAnchor?.first?.error("CANCELLED", null, null)
        pendingImportAnchor = null
        pendingExportAnchor?.first?.error("CANCELLED", null, null)
        pendingExportAnchor = null
        pendingRecordPermission?.error("CANCELLED", null, null)
        pendingRecordPermission = null
        clips.clear()
        worker.shutdown()
    }
}
