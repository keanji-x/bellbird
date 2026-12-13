package io.bellbird.tts

import android.app.Activity
import android.content.Intent
import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioTrack
import android.net.Uri
import android.os.Handler
import android.os.Looper
import android.provider.OpenableColumns
import io.flutter.plugin.common.BinaryMessenger
import io.flutter.plugin.common.MethodCall
import io.flutter.plugin.common.MethodChannel
import java.util.concurrent.Executors
import kotlin.math.abs
import kotlin.math.sqrt

/** A session keeps decoded audio on Android. Flutter receives only peaks and times. */
class RoleMedia(private val activity: Activity) {
    private val context = activity.applicationContext
    private val main = Handler(Looper.getMainLooper())
    private val worker = Executors.newSingleThreadExecutor()
    private val managed = context.getSharedPreferences("role_sources", 0)
    private val tokenLock = Any()
    private var token = 0L
    @Volatile private var closed = false
    @Volatile private var revision = 0
    private var pending: MethodChannel.Result? = null
    private data class Window(val uri: Uri, val pcm: DecodedPcm)
    private val clips = mutableMapOf<Int, Window>()

    fun register(messenger: BinaryMessenger) {
        MethodChannel(messenger, "io.bellbird.tts/role_media").setMethodCallHandler(::handle)
    }

    private fun handle(call: MethodCall, result: MethodChannel.Result) {
        when (call.method) {
            "pick" -> {
                if (pending != null) return result.error("BUSY", null, null)
                pending = result
                val intent = Intent(Intent.ACTION_OPEN_DOCUMENT).apply {
                    addCategory(Intent.CATEGORY_OPENABLE)
                    type = "*/*"
                    putExtra(Intent.EXTRA_MIME_TYPES, arrayOf("video/*", "audio/*"))
                }
                try {
                    @Suppress("DEPRECATION")
                    activity.startActivityForResult(intent, 4120)
                } catch (_: Exception) {
                    pending = null
                    result.error("PICK_FAILED", null, null)
                }
            }
            "seek" -> {
                val window = clips[call.argument<Int>("clip")] ?: return result.error("EXPIRED", null, null)
                val offset = call.argument<Number>("offsetMs")?.toLong() ?: 0L
                if (offset < 0 || offset >= window.pcm.totalMs) return result.error("INVALID_RANGE", null, null)
                stop()
                decode(window.uri, offset, result)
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
                val first = (start.toLong() * pcm.sampleRate / 1000).toInt()
                val last = (end.toLong() * pcm.sampleRate / 1000).toInt()
                val rev = ++revision
                if (call.method == "play") {
                    worker.execute { play(pcm, first, last, rev, result) }
                } else {
                    if (call.argument<Boolean>("authorized") != true) {
                        return result.error("UNAUTHORIZED", null, null)
                    }
                    val name = call.argument<String>("name").orEmpty().ifBlank { "新角色" }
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
                val rev = ++revision
                worker.execute { design(prompt, name, rev, result) }
            }
            "release" -> {
                stop()
                clips.remove(call.argument<Int>("clip"))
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

    fun onResult(request: Int, code: Int, data: Intent?): Boolean {
        if (request != 4120) return false
        val reply = pending ?: return true
        pending = null
        val uri = data?.data
        if (code != Activity.RESULT_OK || uri == null) {
            reply.success(null)
            return true
        }
        decode(uri, 0, reply)
        return true
    }

    private fun decode(uri: Uri, offsetMs: Long, reply: MethodChannel.Result) {
        val rev = ++revision
        worker.execute {
            try {
                val name = runCatching {
                    context.contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)
                        ?.use { if (it.moveToFirst()) it.getString(0) else null }
                }.getOrNull() ?: "参考声音"
                val pcm = AudioImportDecoder.decodeUri(context, uri, { closed || revision != rev }, offsetMs)
                val peaks = DoubleArray(112) { i ->
                    var max = 0
                    for (j in i * pcm.samples.size / 112 until (i + 1) * pcm.samples.size / 112) {
                        max = maxOf(max, abs(pcm.samples[j].toInt()))
                    }
                    sqrt(max / 32768.0)
                }
                main.post {
                    if (closed || rev != revision) {
                        reply.error("CANCELLED", null, null)
                    } else if (pcm.durationMs < 1000 || (pcm.totalMs <= pcm.durationMs && peaks.maxOrNull()!! < 0.05)) {
                        reply.error("NO_SPEECH", null, null)
                    } else {
                        clips[rev] = Window(uri, pcm)
                        reply.success(mapOf("clip" to rev, "name" to name,
                            "durationMs" to pcm.durationMs, "peaks" to peaks,
                            "offsetMs" to pcm.offsetMs, "totalMs" to pcm.totalMs))
                    }
                }
            } catch (_: Exception) {
                main.post { reply.error(if (closed || rev != revision) "CANCELLED" else "DECODE", null, null) }
            }
        }
    }

    private fun play(pcm: DecodedPcm, first: Int, last: Int, rev: Int, reply: MethodChannel.Result) {
        // The worker owns the track throughout. stop() only invalidates its revision.
        fun cancelled() = closed || revision != rev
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
                if (closed || rev != revision) throw InterruptedException()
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
                if (closed || revision != rev) reply.error("CANCELLED", null, null)
                else if (op.isOk && voice != null) reply.success(voice.voiceId)
                else reply.error(op.errorCode ?: "ENROLL", null, null)
            }
        } catch (_: Exception) {
            main.post { reply.error(if (closed || rev != revision) "CANCELLED" else "ENROLL", null, null) }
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
                if (closed || rev != revision) throw InterruptedException()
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
                if (closed || revision != rev) reply.error("CANCELLED", null, null)
                else if (op.isOk && voice != null) reply.success(voice.voiceId)
                else reply.error(op.errorCode ?: "DESIGN", op.errorMessage, null)
            }
        } catch (_: Exception) {
            main.post { reply.error(if (closed || rev != revision) "CANCELLED" else "DESIGN", null, null) }
        } finally {
            synchronized(tokenLock) {
                if (token != 0L) EngineBridge.nativeCancelTokenFree(token)
                token = 0L
            }
        }
    }

    fun stop() {
        revision++
    }

    private fun cancel() {
        stop()
        synchronized(tokenLock) { if (token != 0L) EngineBridge.nativeCancel(token) }
    }

    fun destroy() {
        closed = true
        cancel()
        pending?.error("CANCELLED", null, null)
        pending = null
        clips.clear()
        worker.shutdown()
    }
}
