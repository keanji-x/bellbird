package io.bellbird.tts.channels

import android.app.Activity
import android.content.Intent
import io.bellbird.tts.EngineBridge
import io.bellbird.tts.TtsMethodHandler
import io.bellbird.tts.music.BraunPunchCodec
import io.bellbird.tts.music.MusicPosterBridge
import io.bellbird.tts.music.MusicStudioStore
import io.bellbird.tts.music.StartSegmentOutcome
import io.bellbird.tts.music.StereoMusicPlayer
import io.bellbird.tts.submitOrCancel
import io.flutter.plugin.common.MethodCall
import io.flutter.plugin.common.MethodChannel
import java.io.File
import java.util.concurrent.ExecutorService
import java.util.concurrent.atomic.AtomicBoolean

internal fun parseLyricRevisionValue(raw: Any?): Int? {
    val v = when (raw) {
        is Int -> raw.toLong()
        is Long -> raw
        else -> return null
    }
    return v.takeIf { it in 1L..Int.MAX_VALUE.toLong() }?.toInt()
}

internal class MusicChannelHandler(
    private val activity: Activity,
    private val executor: ExecutorService,
    private val activityDestroyed: AtomicBoolean,
    private val musicPlayer: StereoMusicPlayer,
    private val posterBridge: MusicPosterBridge? = null,
    private val studioStore: MusicStudioStore =
        MusicStudioStore(File(activity.applicationContext.filesDir, "music_studio.json")),
) : TtsMethodHandler {
    private fun parseLyricRevision(call: MethodCall): Int? =
        parseLyricRevisionValue(call.argument<Any>("lyricRevision"))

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
                val lyricId = call.argument<String>("lyricId")?.trim()?.takeIf { it.isNotEmpty() }
                if (requestJson.isBlank()) {
                    result.success(mapOf("ok" to false, "code" to "INVALID_REQUEST"))
                } else {
                    when (musicPlayer.startSegment(requestJson, segmentId, presetId, seed, lyricId = lyricId, lyricRevision = parseLyricRevision(call))) {
                        StartSegmentOutcome.STARTED -> result.success(mapOf("ok" to true, "code" to "OK"))
                        StartSegmentOutcome.RELOADING -> result.success(mapOf("ok" to false, "code" to "ENGINE_RELOADING"))
                        StartSegmentOutcome.THERMAL_BLOCKED -> result.success(mapOf("ok" to false, "code" to "THERMAL_CRITICAL"))
                        StartSegmentOutcome.FAILED -> result.success(mapOf("ok" to false, "code" to "START_FAILED"))
                    }
                }
            }
            "musicPrebufferNext" -> {
                val requestJson = call.argument<String>("requestJson").orEmpty()
                val segmentId = call.argument<String>("segmentId").orEmpty()
                val presetId = call.argument<String>("presetId").orEmpty()
                val seed = (call.argument<Number>("seed")?.toLong() ?: 0L)
                val lyricId = call.argument<String>("lyricId")?.trim()?.takeIf { it.isNotEmpty() }
                if (requestJson.isBlank()) {
                    result.success(mapOf("ok" to false, "code" to "INVALID_REQUEST"))
                } else {
                    musicPlayer.prebufferNext(requestJson, segmentId, presetId, seed, lyricId = lyricId, lyricRevision = parseLyricRevision(call))
                    result.success(mapOf("ok" to true, "code" to "OK"))
                }
            }
            "musicRenderToCache" -> {
                val out = musicPlayer.renderToCache(
                    call.argument<String>("requestJson").orEmpty(), call.argument<String>("segmentId").orEmpty(),
                    call.argument<String>("presetId").orEmpty(), call.argument<Number>("seed")?.toLong() ?: 0L,
                    call.argument<String>("lyricId"), call.argument<String>("jobId"),
                    call.argument<Number>("sessionEpoch")?.toLong() ?: 0L,
                    parseLyricRevision(call),
                )
                result.success(mapOf("ok" to out.ok, "code" to out.code, "jobId" to out.jobId, "segmentId" to out.segmentId, "sessionEpoch" to out.sessionEpoch))
            }
            "musicCancelBackgroundJob" -> {
                val cancelled = musicPlayer.cancelBackgroundJob(call.argument<String>("jobId"), call.argument<Number>("minSessionEpoch")?.toLong() ?: 0L)
                result.success(mapOf("ok" to true, "code" to "OK", "cancelled" to cancelled))
            }
            "musicCrossfadeToNext" -> {
                val automatic = call.argument<Boolean>("automatic") ?: false
                val (ok, code) = musicPlayer.crossfadeToNext(automatic = automatic)
                result.success(mapOf("ok" to ok, "code" to code))
            }
            "musicStageLocalNext" -> {
                val id = call.argument<String>("id").orEmpty()
                val source = call.argument<String>("source").orEmpty()
                val presetId = call.argument<String>("presetId").orEmpty()
                val transitionStyle = call.argument<String>("transitionStyle") ?: "ALBUM_BREATHING_GAP"
                val (ok, code) = musicPlayer.stageLocalNext(
                    id = id,
                    source = source,
                    presetId = presetId,
                    transitionStyleWire = transitionStyle,
                )
                result.success(mapOf("ok" to ok, "code" to code))
            }
            "musicRecordTrackFeedback" -> {
                val id = call.argument<String>("id").orEmpty()
                val source = call.argument<String>("source").orEmpty()
                val event = call.argument<String>("event").orEmpty()
                val ok = musicPlayer.recordTrackFeedback(
                    id = id,
                    source = source,
                    event = event,
                )
                result.success(mapOf("ok" to ok, "code" to if (ok) "OK" else "REJECTED"))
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
            "musicGetCapabilities" -> result.success(EngineBridge.musicCapabilities()?.toMap())
            "musicGetState" -> result.success(musicPlayer.getState())
            "musicSeek" -> {
                val positionMs = (call.argument<Number>("positionMs")?.toLong() ?: 0L).coerceAtLeast(0L)
                val ok = musicPlayer.seekToMs(positionMs)
                result.success(mapOf("ok" to ok, "code" to if (ok) "OK" else "UNAVAILABLE"))
            }
            "musicGetSessionHistory" -> {
                executor.submitOrCancel(
                    isDestroyed = activityDestroyed::get,
                    onRejected = { result.success(emptyMap<String, Any?>()) },
                ) {
                    val history = musicPlayer.getSessionHistory()
                    activity.runOnUiThread { result.success(history) }
                }
            }
            "musicPlayCachedTrack" -> {
                val id = call.argument<String>("id").orEmpty()
                val startPositionMs = (call.argument<Number>("startPositionMs")?.toLong() ?: 0L).coerceAtLeast(0L)
                val continuousRadio = call.argument<Boolean>("continuousRadio") ?: false
                val reservedGen = musicPlayer.reservePlaybackGeneration(preserveRolling = continuousRadio)
                if (reservedGen <= 0L) {
                    result.success(mapOf("ok" to false, "code" to "DESTROYED"))
                } else {
                    executor.submitOrCancel(
                        isDestroyed = activityDestroyed::get,
                        onRejected = { result.success(mapOf("ok" to false, "code" to "CANCELLED")) },
                    ) {
                        val loaded = musicPlayer.loadCachedTrackPcm(id)
                        val ok = loaded != null && musicPlayer.playPcmForGeneration(
                            reservedGen = reservedGen,
                            segmentId = loaded.first.id,
                            pcm = loaded.second,
                            presetId = loaded.first.presetId,
                            seed = loaded.first.seed,
                            startPositionMs = startPositionMs,
                            sourceKind = "cached",
                            continuousRadio = continuousRadio,
                        )
                        if (ok) {
                            musicPlayer.touchCachedTrack(loaded.first.id)
                        }
                        activity.runOnUiThread {
                            val code = when {
                                loaded == null -> "NOT_FOUND"
                                ok -> "OK"
                                else -> "SUPERSEDED"
                            }
                            result.success(mapOf("ok" to ok, "code" to code))
                        }
                    }
                }
            }
            "musicPromoteCachedToFavorite" -> {
                val id = call.argument<String>("id").orEmpty()
                executor.submitOrCancel(
                    isDestroyed = activityDestroyed::get,
                    onRejected = { result.success(mapOf("ok" to false, "code" to "CANCELLED")) },
                ) {
                    val saved = musicPlayer.promoteCachedToFavorite(id)
                    val payload = if (saved != null) {
                        mapOf("ok" to true, "code" to "OK", "favorite" to saved.toMap())
                    } else {
                        mapOf("ok" to false, "code" to "NOT_FOUND")
                    }
                    activity.runOnUiThread { result.success(payload) }
                }
            }
            "musicSaveFavoriteWav" -> {
                val title = call.argument<String>("title").orEmpty()
                val presetId = call.argument<String>("presetId").orEmpty()
                val seed = call.argument<Number>("seed")?.toLong() ?: 0L
                val bpm = call.argument<Number>("bpm")?.toInt()
                val caption = call.argument<String>("caption").orEmpty()
                val seconds = (call.argument<Number>("seconds")?.toInt() ?: 30).coerceIn(1, 30)
                val lyricId = call.argument<String>("lyricId")
                val fullSegment = call.argument<Boolean>("fullSegment") ?: false
                val expectedSegmentId = call.argument<String>("expectedSegmentId")
                val lyricRevision = parseLyricRevision(call)
                executor.submitOrCancel(
                    isDestroyed = activityDestroyed::get,
                    onRejected = { result.success(mapOf("ok" to false, "code" to "CANCELLED")) },
                ) {
                    val res = musicPlayer.saveFavoriteWav(
                        title, presetId, seed, bpm, caption, seconds, lyricId, fullSegment, expectedSegmentId, lyricRevision,
                    )
                    val payload = buildMap<String, Any?> {
                        put("ok", res.favorite != null)
                        put("code", res.code)
                        if (res.favorite != null) put("favorite", res.favorite.toMap())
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
            "musicPlayFavorite" -> {
                val id = call.argument<String>("id").orEmpty()
                val reqPresetId = call.argument<String>("presetId")?.trim().orEmpty()
                val continuousRadio = call.argument<Boolean>("continuousRadio") ?: false
                val reservedGen = musicPlayer.reservePlaybackGeneration()
                if (reservedGen <= 0L) {
                    result.success(mapOf("ok" to false, "code" to "DESTROYED"))
                } else {
                    executor.submitOrCancel(
                        isDestroyed = activityDestroyed::get,
                        onRejected = { result.success(mapOf("ok" to false, "code" to "CANCELLED")) },
                    ) {
                        val loaded = musicPlayer.loadFavoriteMetaAndPcm(id)
                        val resolvedPreset = reqPresetId.ifBlank { loaded?.first?.presetId.orEmpty() }
                        val ok = loaded != null && musicPlayer.playPcmForGeneration(
                            reservedGen = reservedGen,
                            segmentId = id,
                            pcm = loaded.second,
                            presetId = resolvedPreset.ifBlank { "favorite" },
                            seed = loaded.first.seed,
                            startPositionMs = 0L,
                            sourceKind = "favorite",
                            continuousRadio = continuousRadio,
                        )
                        activity.runOnUiThread {
                            val code = when {
                                loaded == null -> "NOT_FOUND"
                                ok -> "OK"
                                else -> "SUPERSEDED"
                            }
                            result.success(mapOf("ok" to ok, "code" to code))
                        }
                    }
                }
            }
            "musicSharePosterPng" -> {
                val bytes = call.argument<ByteArray>("pngBytes")
                val hint = call.argument<String>("fileNameHint").orEmpty()
                val bridge = posterBridge
                if (bytes == null || bridge == null) {
                    result.success(mapOf("ok" to false, "code" to "UNAVAILABLE"))
                } else {
                    executor.submitOrCancel(
                        isDestroyed = activityDestroyed::get,
                        onRejected = { result.success(mapOf("ok" to false, "code" to "CANCELLED")) },
                    ) {
                        val (ok, code) = bridge.sharePosterPng(bytes, hint)
                        activity.runOnUiThread { result.success(mapOf("ok" to ok, "code" to code)) }
                    }
                }
            }
            "musicSavePosterToGallery" -> {
                val bytes = call.argument<ByteArray>("pngBytes")
                val displayName = call.argument<String>("displayName").orEmpty()
                val bridge = posterBridge
                if (bytes == null || bridge == null) {
                    result.success(mapOf("ok" to false, "code" to "UNAVAILABLE"))
                } else {
                    executor.submitOrCancel(
                        isDestroyed = activityDestroyed::get,
                        onRejected = { result.success(mapOf("ok" to false, "code" to "CANCELLED")) },
                    ) {
                        val (ok, code) = bridge.savePosterToGallery(bytes, displayName)
                        activity.runOnUiThread { result.success(mapOf("ok" to ok, "code" to code)) }
                    }
                }
            }
            "musicShareTrackWav" -> {
                val kind = call.argument<String>("kind").orEmpty()
                val id = call.argument<String>("id").orEmpty()
                val title = call.argument<String>("displayTitle").orEmpty()
                val bridge = posterBridge
                if (bridge == null) {
                    result.success(mapOf("ok" to false, "code" to "UNAVAILABLE"))
                } else {
                    executor.submitOrCancel(
                        isDestroyed = activityDestroyed::get,
                        onRejected = { result.success(mapOf("ok" to false, "code" to "CANCELLED")) },
                    ) {
                        val (ok, code) = bridge.shareTrackWav(kind, id, title)
                        activity.runOnUiThread { result.success(mapOf("ok" to ok, "code" to code)) }
                    }
                }
            }
            "musicPickAndDecodePoster" -> {
                val bridge = posterBridge
                if (bridge == null) {
                    result.success(mapOf("ok" to false, "code" to "UNAVAILABLE"))
                } else {
                    bridge.launchPosterPicker(result)
                }
            }
            "musicEncodePunchPoster" -> {
                val args = call.arguments as? Map<*, *>
                if (args == null) {
                    result.success(mapOf("ok" to false, "reason" to "invalidPayload"))
                } else {
                    val cancelled = mapOf("ok" to false, "reason" to "cancelled")
                    val replied = AtomicBoolean(false)
                    fun replyOnce(payload: Map<String, Any?>) {
                        if (replied.compareAndSet(false, true)) {
                            result.success(payload)
                        }
                    }
                    executor.submitOrCancel(
                        isDestroyed = activityDestroyed::get,
                        onRejected = { replyOnce(cancelled) },
                    ) {
                        if (activityDestroyed.get()) {
                            activity.runOnUiThread { replyOnce(cancelled) }
                            return@submitOrCancel
                        }
                        val encoded = BraunPunchCodec.encodePayloadMap(args)
                        activity.runOnUiThread {
                            replyOnce(if (activityDestroyed.get()) cancelled else encoded)
                        }
                    }
                }
            }
            else -> return false
        }
        return true
    }

    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?): Boolean =
        posterBridge?.onActivityResult(requestCode, resultCode, data) ?: false

    override fun onDestroy() {
        posterBridge?.onDestroy()
        // MusicSessionHost owns StereoMusicPlayer across Activity recreation.
        // Only explicit model reload (ModelsChannelHandler) or TTS switch stops playback.
    }
}
