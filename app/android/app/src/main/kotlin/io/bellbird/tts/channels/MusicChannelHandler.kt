package io.bellbird.tts.channels

import android.app.Activity
import android.content.Context
import io.bellbird.tts.TtsMethodHandler
import io.bellbird.tts.music.MusicStudioStore
import io.bellbird.tts.music.StartSegmentOutcome
import io.bellbird.tts.music.StereoMusicPlayer
import io.bellbird.tts.submitOrCancel
import io.flutter.plugin.common.MethodCall
import io.flutter.plugin.common.MethodChannel
import java.io.File
import java.util.concurrent.ExecutorService
import java.util.concurrent.atomic.AtomicBoolean

internal class MusicChannelHandler(
    private val activity: Activity,
    private val executor: ExecutorService,
    private val activityDestroyed: AtomicBoolean,
    private val musicPlayer: StereoMusicPlayer,
    private val studioStore: MusicStudioStore =
        MusicStudioStore(File(activity.applicationContext.filesDir, "music_studio.json")),
) : TtsMethodHandler {
    override fun handle(call: MethodCall, result: MethodChannel.Result): Boolean {
        when (call.method) {
            "musicWarmup" -> {
                val requestJson = call.argument<String>("requestJson").orEmpty()
                val presetId = call.argument<String>("presetId").orEmpty()
                if (requestJson.isBlank()) {
                    result.success(mapOf("ok" to false, "code" to "INVALID_REQUEST"))
                } else {
                    musicPlayer.warmup(requestJson, presetId)
                    result.success(mapOf("ok" to true, "code" to "OK"))
                }
            }
            "musicStartSegment" -> {
                val requestJson = call.argument<String>("requestJson").orEmpty()
                val segmentId = call.argument<String>("segmentId").orEmpty()
                val presetId = call.argument<String>("presetId").orEmpty()
                val seed = (call.argument<Number>("seed")?.toLong() ?: 0L)
                if (requestJson.isBlank()) {
                    result.success(mapOf("ok" to false, "code" to "INVALID_REQUEST"))
                } else {
                    when (musicPlayer.startSegment(requestJson, segmentId, presetId, seed)) {
                        StartSegmentOutcome.STARTED -> result.success(mapOf("ok" to true, "code" to "OK"))
                        StartSegmentOutcome.RELOADING -> result.success(mapOf("ok" to false, "code" to "ENGINE_RELOADING"))
                        StartSegmentOutcome.FAILED -> result.success(mapOf("ok" to false, "code" to "START_FAILED"))
                    }
                }
            }
            "musicPrebufferNext" -> {
                val requestJson = call.argument<String>("requestJson").orEmpty()
                val segmentId = call.argument<String>("segmentId").orEmpty()
                val presetId = call.argument<String>("presetId").orEmpty()
                val seed = (call.argument<Number>("seed")?.toLong() ?: 0L)
                if (requestJson.isBlank()) {
                    result.success(mapOf("ok" to false, "code" to "INVALID_REQUEST"))
                } else {
                    musicPlayer.prebufferNext(requestJson, segmentId, presetId, seed)
                    result.success(mapOf("ok" to true, "code" to "OK"))
                }
            }
            "musicCrossfadeToNext" -> {
                val automatic = call.argument<Boolean>("automatic") ?: false
                val (ok, code) = musicPlayer.crossfadeToNext(automatic = automatic)
                result.success(mapOf("ok" to ok, "code" to code))
            }
            "musicPause" -> {
                musicPlayer.pause()
                result.success(mapOf("ok" to true, "code" to "OK"))
            }
            "musicResume" -> {
                val eventSeq = musicPlayer.resume()
                val payload = buildMap<String, Any?> {
                    put("ok", true)
                    put("code", "OK")
                    if (eventSeq != null) put("eventSeq", eventSeq)
                }
                result.success(payload)
            }
            "musicStop" -> {
                musicPlayer.stop(emitIdle = true)
                result.success(mapOf("ok" to true, "code" to "OK"))
            }
            "musicGetState" -> result.success(musicPlayer.getState())
            "musicSaveFavoriteWav" -> {
                val title = call.argument<String>("title").orEmpty()
                val presetId = call.argument<String>("presetId").orEmpty()
                val seed = call.argument<Number>("seed")?.toLong() ?: 0L
                val bpm = call.argument<Number>("bpm")?.toInt()
                val caption = call.argument<String>("caption").orEmpty()
                val seconds = (call.argument<Number>("seconds")?.toInt() ?: 30).coerceIn(1, 30)
                val lyricId = call.argument<String>("lyricId")
                executor.submitOrCancel(
                    isDestroyed = activityDestroyed::get,
                    onRejected = { result.success(mapOf("ok" to false, "code" to "CANCELLED")) },
                ) {
                    val saved = musicPlayer.saveFavoriteWav(title, presetId, seed, bpm, caption, seconds, lyricId)
                    val payload = if (saved != null) {
                        mapOf("ok" to true, "code" to "OK", "favorite" to saved.toMap())
                    } else {
                        mapOf("ok" to false, "code" to "EMPTY_BUFFER")
                    }
                    activity.runOnUiThread { result.success(payload) }
                }
            }
            "musicLoadStudioJson" -> {
                executor.submitOrCancel(
                    isDestroyed = activityDestroyed::get,
                    onRejected = { result.success(null) },
                ) {
                    val json = studioStore.loadJson()
                    activity.runOnUiThread { result.success(json) }
                }
            }
            "musicSaveStudioJson" -> {
                val json = call.argument<String>("json").orEmpty()
                executor.submitOrCancel(
                    isDestroyed = activityDestroyed::get,
                    onRejected = { result.success(mapOf("ok" to false, "code" to "CANCELLED")) },
                ) {
                    val ok = studioStore.saveJson(json)
                    activity.runOnUiThread {
                        result.success(mapOf("ok" to ok, "code" to if (ok) "OK" else "WRITE_FAILED"))
                    }
                }
            }
            "musicListFavorites" -> {
                executor.submitOrCancel(
                    isDestroyed = activityDestroyed::get,
                    onRejected = { result.success(emptyList<Map<String, Any?>>()) },
                ) {
                    val list = musicPlayer.listFavorites()
                    activity.runOnUiThread { result.success(list) }
                }
            }
            "musicDeleteFavorite" -> {
                val id = call.argument<String>("id").orEmpty()
                executor.submitOrCancel(
                    isDestroyed = activityDestroyed::get,
                    onRejected = { result.success(mapOf("ok" to false, "code" to "CANCELLED")) },
                ) {
                    val deleted = musicPlayer.deleteFavorite(id)
                    activity.runOnUiThread { result.success(mapOf("ok" to deleted, "code" to if (deleted) "OK" else "NOT_FOUND")) }
                }
            }
            "musicClearFavoriteLyricId" -> {
                val lyricId = call.argument<String>("lyricId").orEmpty()
                executor.submitOrCancel(
                    isDestroyed = activityDestroyed::get,
                    onRejected = { result.success(mapOf("ok" to false, "cleared" to 0)) },
                ) {
                    val cleared = musicPlayer.clearFavoriteLyricId(lyricId)
                    activity.runOnUiThread { result.success(mapOf("ok" to true, "cleared" to cleared)) }
                }
            }
            "musicPlayFavorite" -> {
                val id = call.argument<String>("id").orEmpty()
                val reservedGen = musicPlayer.reservePlaybackGeneration()
                if (reservedGen <= 0L) {
                    result.success(mapOf("ok" to false, "code" to "DESTROYED"))
                } else {
                    executor.submitOrCancel(
                        isDestroyed = activityDestroyed::get,
                        onRejected = { result.success(mapOf("ok" to false, "code" to "CANCELLED")) },
                    ) {
                        val pcm = musicPlayer.loadFavoritePcm(id)
                        val ok = pcm != null && musicPlayer.playPcmForGeneration(reservedGen, id, pcm)
                        activity.runOnUiThread {
                            val code = when {
                                pcm == null -> "NOT_FOUND"
                                ok -> "OK"
                                else -> "SUPERSEDED"
                            }
                            result.success(mapOf("ok" to ok, "code" to code))
                        }
                    }
                }
            }
            else -> return false
        }
        return true
    }

    override fun onDestroy() {
        musicPlayer.destroy()
    }
}
