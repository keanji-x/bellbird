package io.bellbird.tts

import android.content.Context
import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioTrack
import android.os.Handler
import android.os.Looper
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.OutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.file.Files
import java.util.UUID
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.RejectedExecutionException
import java.util.concurrent.ScheduledFuture
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.sqrt

/** Pure JVM DSP: 2-second equal-power crossfade for 48 kHz stereo PCM16 LE. */
internal object StereoCrossfadeMixer {
    const val SAMPLE_RATE = 48_000
    const val CHANNELS = 2
    const val FRAME_BYTES = 4
    const val DEFAULT_CROSSFADE_FRAMES = SAMPLE_RATE * 2
    const val DEFAULT_CROSSFADE_BYTES = DEFAULT_CROSSFADE_FRAMES * FRAME_BYTES

    /**
     * Blend the tail of [tailA] with the head of [headB] using equal-power `cos/sin` curves.
     * Automatically shortens the blend window when either input is shorter than [maxFrames].
     */
    fun crossfadeBytes(
        tailA: ByteArray,
        headB: ByteArray,
        maxFrames: Int = DEFAULT_CROSSFADE_FRAMES,
    ): ByteArray {
        val framesA = tailA.size / FRAME_BYTES
        val framesB = headB.size / FRAME_BYTES
        val frames = minOf(framesA, framesB, maxFrames.coerceAtLeast(0))
        if (frames <= 0) return ByteArray(0)
        val startA = (framesA - frames) * FRAME_BYTES
        val out = ByteArray(frames * FRAME_BYTES)
        val denom = if (frames > 1) (frames - 1).toDouble() else 1.0
        for (i in 0 until frames) {
            val t = if (frames > 1) i.toDouble() / denom else 0.5
            val angle = t * (PI * 0.5)
            val gainA = cos(angle)
            val gainB = sin(angle)
            for (ch in 0 until CHANNELS) {
                val off = i * FRAME_BYTES + ch * 2
                val sA = readLeShort(tailA, startA + off).toDouble()
                val sB = readLeShort(headB, off).toDouble()
                val mixed = Math.round(sA * gainA + sB * gainB).coerceIn(-32768L, 32767L).toInt()
                writeLeShort(out, off, mixed)
            }
        }
        return out
    }

    fun rmsAmplitude(pcm: ByteArray, offset: Int = 0, length: Int = pcm.size - offset): Double {
        val safeOff = offset.coerceIn(0, pcm.size)
        val avail = (pcm.size - safeOff).coerceAtMost(length.coerceAtLeast(0))
        val aligned = (avail / 2) * 2
        if (aligned <= 0) return 0.0
        var sumSq = 0.0
        val samples = aligned / 2
        var i = safeOff
        val end = safeOff + aligned
        while (i < end) {
            val v = readLeShort(pcm, i).toDouble() / 32768.0
            sumSq += v * v
            i += 2
        }
        return sqrt(sumSq / samples).coerceIn(0.0, 1.0)
    }

    private fun readLeShort(buf: ByteArray, off: Int): Int {
        val lo = buf[off].toInt() and 0xFF
        val hi = buf[off + 1].toInt()
        return (hi shl 8) or lo
    }

    private fun writeLeShort(buf: ByteArray, off: Int, value: Int) {
        buf[off] = (value and 0xFF).toByte()
        buf[off + 1] = ((value ushr 8) and 0xFF).toByte()
    }
}

/** Frame-aligned circular ring buffer retaining the latest 30 seconds of stereo PCM16 LE. */
internal class RollingStereoPcmBuffer(
    capacityBytes: Int = DEFAULT_CAPACITY_BYTES,
) {
    companion object {
        const val DEFAULT_SECONDS = 30
        const val DEFAULT_CAPACITY_BYTES =
            DEFAULT_SECONDS * StereoCrossfadeMixer.SAMPLE_RATE * StereoCrossfadeMixer.FRAME_BYTES
    }

    private val alignedCap = (capacityBytes / StereoCrossfadeMixer.FRAME_BYTES) * StereoCrossfadeMixer.FRAME_BYTES
    private val ring = ByteArray(alignedCap.coerceAtLeast(StereoCrossfadeMixer.FRAME_BYTES))
    private var writePos = 0
    private var filled = 0

    @Synchronized
    fun append(data: ByteArray, offset: Int = 0, length: Int = data.size - offset) {
        val safeOff = offset.coerceIn(0, data.size)
        val avail = (data.size - safeOff).coerceAtMost(length.coerceAtLeast(0))
        val alignedLen = (avail / StereoCrossfadeMixer.FRAME_BYTES) * StereoCrossfadeMixer.FRAME_BYTES
        if (alignedLen <= 0) return
        val start = if (alignedLen > ring.size) safeOff + (alignedLen - ring.size) else safeOff
        var remaining = alignedLen.coerceAtMost(ring.size)
        var src = start
        while (remaining > 0) {
            val chunk = minOf(remaining, ring.size - writePos)
            data.copyInto(ring, destinationOffset = writePos, startIndex = src, endIndex = src + chunk)
            writePos = (writePos + chunk) % ring.size
            src += chunk
            remaining -= chunk
            filled = (filled + chunk).coerceAtMost(ring.size)
        }
    }

    @Synchronized
    fun snapshotLastBytes(maxBytes: Int): ByteArray {
        val alignedMax = (maxBytes.coerceAtLeast(0) / StereoCrossfadeMixer.FRAME_BYTES) * StereoCrossfadeMixer.FRAME_BYTES
        val take = minOf(filled, alignedMax)
        if (take <= 0) return ByteArray(0)
        val out = ByteArray(take)
        val start = (writePos - take + ring.size) % ring.size
        val first = minOf(take, ring.size - start)
        ring.copyInto(out, destinationOffset = 0, startIndex = start, endIndex = start + first)
        if (first < take) {
            ring.copyInto(out, destinationOffset = first, startIndex = 0, endIndex = take - first)
        }
        return out
    }

    fun snapshotLastSeconds(seconds: Int): ByteArray {
        val bytes = seconds.coerceIn(1, 300) * StereoCrossfadeMixer.SAMPLE_RATE * StereoCrossfadeMixer.FRAME_BYTES
        return snapshotLastBytes(bytes)
    }

    @Synchronized
    fun sizeBytes(): Int = filled

    @Synchronized
    fun clear() {
        writePos = 0
        filled = 0
    }
}

/** Standard 48 kHz / 2-channel / 16-bit PCM RIFF WAVE writer with strict bounds checks. */
internal object StereoWavWriter {
    const val HEADER_BYTES = 44

    fun wavHeader(
        dataBytes: Int,
        sampleRate: Int = StereoCrossfadeMixer.SAMPLE_RATE,
    ): ByteArray {
        require(sampleRate > 0) { "sampleRate must be > 0" }
        require(dataBytes >= 0 && dataBytes % StereoCrossfadeMixer.FRAME_BYTES == 0) {
            "dataBytes must be non-negative and 4-byte aligned"
        }
        require(dataBytes <= Int.MAX_VALUE - 36) { "WAV payload exceeds 32-bit RIFF limit" }
        val byteRate = sampleRate.toLong() * StereoCrossfadeMixer.FRAME_BYTES
        require(byteRate <= Int.MAX_VALUE) { "byteRate overflow" }
        return ByteBuffer.allocate(HEADER_BYTES).order(ByteOrder.LITTLE_ENDIAN)
            .put("RIFF".toByteArray(Charsets.US_ASCII))
            .putInt(36 + dataBytes)
            .put("WAVEfmt ".toByteArray(Charsets.US_ASCII))
            .putInt(16)
            .putShort(1) // PCM
            .putShort(StereoCrossfadeMixer.CHANNELS.toShort())
            .putInt(sampleRate)
            .putInt(byteRate.toInt())
            .putShort(StereoCrossfadeMixer.FRAME_BYTES.toShort())
            .putShort(16)
            .put("data".toByteArray(Charsets.US_ASCII))
            .putInt(dataBytes)
            .array()
    }

    fun writeTo(output: OutputStream, pcm: ByteArray, sampleRate: Int = StereoCrossfadeMixer.SAMPLE_RATE) {
        output.write(wavHeader(pcm.size, sampleRate))
        if (pcm.isNotEmpty()) output.write(pcm)
    }
}

internal data class MusicFavoriteMeta(
    val id: String,
    val title: String,
    val presetId: String,
    val seed: Long,
    val bpm: Int?,
    val caption: String,
    val durationMs: Long,
    val sizeBytes: Long,
    val createdAtMs: Long,
) {
    fun toMap(): Map<String, Any?> = linkedMapOf(
        "id" to id,
        "title" to title,
        "presetId" to presetId,
        "seed" to seed,
        "bpm" to bpm,
        "caption" to caption,
        "durationMs" to durationMs,
        "sizeBytes" to sizeBytes,
        "createdAtMs" to createdAtMs,
    )

    fun toJson(): String = buildString {
        append('{')
        append("\"id\":"); VoicePreferences.appendJsonString(this, id)
        append(",\"title\":"); VoicePreferences.appendJsonString(this, title)
        append(",\"presetId\":"); VoicePreferences.appendJsonString(this, presetId)
        append(",\"seed\":").append(seed)
        append(",\"bpm\":").append(bpm?.toString() ?: "null")
        append(",\"caption\":"); VoicePreferences.appendJsonString(this, caption)
        append(",\"durationMs\":").append(durationMs)
        append(",\"sizeBytes\":").append(sizeBytes)
        append(",\"createdAtMs\":").append(createdAtMs)
        append('}')
    }
}

/** Manages saved favorite 48 kHz stereo WAV clips and JSON sidecars under `music_favorites/`. */
internal class MusicFavoritesStore(private val rootDir: File) {
    companion object {
        private val SAFE_ID_REGEX = Regex("^[A-Za-z0-9_-]{1,64}$")

        fun isSafeId(id: String): Boolean = SAFE_ID_REGEX.matches(id)
    }

    private fun ensureDir(): File {
        if (!rootDir.exists()) rootDir.mkdirs()
        check(rootDir.isDirectory && !isSymlink(rootDir)) { "unsafe favorites dir" }
        return rootDir
    }

    private fun isSymlink(file: File): Boolean =
        try { Files.isSymbolicLink(file.toPath()) } catch (_: Exception) { true }

    private fun safeChild(id: String, ext: String): File {
        require(isSafeId(id)) { "invalid favorite id" }
        val dir = ensureDir()
        val child = File(dir, "$id.$ext")
        require(child.parentFile == dir && !isSymlink(child)) { "unsafe favorite path" }
        return child
    }

    fun saveFavorite(
        pcm: ByteArray,
        title: String,
        presetId: String,
        seed: Long,
        bpm: Int?,
        caption: String,
        id: String = "fav_${System.currentTimeMillis()}_${UUID.randomUUID().toString().take(8)}",
        createdAtMs: Long = System.currentTimeMillis(),
    ): MusicFavoriteMeta {
        require(pcm.isNotEmpty() && pcm.size % StereoCrossfadeMixer.FRAME_BYTES == 0) {
            "PCM payload must be non-empty and 4-byte aligned"
        }
        val wavFile = safeChild(id, "wav")
        val jsonFile = safeChild(id, "json")
        val wavTmp = File(wavFile.parentFile, "${wavFile.name}.tmp")
        val jsonTmp = File(jsonFile.parentFile, "${jsonFile.name}.tmp")
        var committedWav = false
        try {
            wavTmp.outputStream().use { StereoWavWriter.writeTo(it, pcm) }
            val durationMs = pcm.size.toLong() * 1000L /
                (StereoCrossfadeMixer.SAMPLE_RATE.toLong() * StereoCrossfadeMixer.FRAME_BYTES)
            val meta = MusicFavoriteMeta(
                id = id,
                title = title.trim().ifEmpty { "Untitled" }.take(80),
                presetId = presetId.trim().take(64),
                seed = seed,
                bpm = bpm,
                caption = caption.trim().take(512),
                durationMs = durationMs,
                sizeBytes = wavTmp.length(),
                createdAtMs = createdAtMs,
            )
            jsonTmp.writeText(meta.toJson(), Charsets.UTF_8)
            check(wavTmp.renameTo(wavFile)) { "failed to commit favorite WAV" }
            committedWav = true
            check(jsonTmp.renameTo(jsonFile)) { "failed to commit favorite metadata" }
            return meta
        } catch (t: Throwable) {
            wavTmp.delete()
            jsonTmp.delete()
            if (committedWav && !jsonFile.exists()) {
                wavFile.delete()
            }
            throw t
        }
    }

    fun listFavorites(): List<MusicFavoriteMeta> {
        if (!rootDir.exists() || !rootDir.isDirectory || isSymlink(rootDir)) return emptyList()
        val files = rootDir.listFiles { f -> f.isFile && f.name.endsWith(".json") && !isSymlink(f) }
            .orEmpty()
        return files.mapNotNull { file ->
            val id = file.name.removeSuffix(".json")
            if (!isSafeId(id)) return@mapNotNull null
            val wav = File(rootDir, "$id.wav")
            if (!wav.isFile || isSymlink(wav)) return@mapNotNull null
            runCatching {
                val obj = VoicePreferences.parseJsonObject(file.readText(Charsets.UTF_8))
                fun parseLong(raw: Any?): Long? = when (raw) {
                    is Number -> raw.toLong()
                    is String -> raw.toLongOrNull()
                    else -> null
                }
                MusicFavoriteMeta(
                    id = id,
                    title = (obj["title"] as? String) ?: "Untitled",
                    presetId = (obj["presetId"] as? String).orEmpty(),
                    seed = parseLong(obj["seed"]) ?: 0L,
                    bpm = parseLong(obj["bpm"])?.toInt(),
                    caption = (obj["caption"] as? String).orEmpty(),
                    durationMs = parseLong(obj["durationMs"]) ?: 0L,
                    sizeBytes = wav.length(),
                    createdAtMs = parseLong(obj["createdAtMs"]) ?: 0L,
                )
            }.getOrNull()
        }.sortedByDescending { it.createdAtMs }
    }

    fun deleteFavorite(id: String): Boolean {
        if (!isSafeId(id)) return false
        val wav = safeChild(id, "wav")
        val json = safeChild(id, "json")
        val deletedWav = if (wav.exists()) wav.delete() else false
        val deletedJson = if (json.exists()) json.delete() else false
        return deletedWav || deletedJson
    }

    fun favoriteFile(id: String): File? {
        if (!isSafeId(id)) return null
        val wav = safeChild(id, "wav")
        return wav.takeIf { it.isFile && !isSymlink(it) }
    }
}

internal data class BufferedMusicSegment(
    val segmentId: String,
    val presetId: String,
    val seed: Long,
    val pcm: ByteArray,
) {
    val durationMs: Long
        get() = pcm.size.toLong() * 1000L /
            (StereoCrossfadeMixer.SAMPLE_RATE.toLong() * StereoCrossfadeMixer.FRAME_BYTES)
}

/** Thread-safe slot ensuring `cancelFn(ptr)` never races with `freeFn(ptr)` (zero UAF / double-free). */
internal class NativeCancelTokenSlot(
    private val cancelFn: (Long) -> Unit,
    private val freeFn: (Long) -> Unit,
) {
    private val lock = Any()
    private var ptr: Long = 0L
    private var cancelled: Boolean = false

    fun reset() = synchronized(lock) {
        cancelled = false
    }

    fun publish(newPtr: Long) {
        require(newPtr != 0L)
        synchronized(lock) {
            ptr = newPtr
            if (cancelled) {
                cancelFn(newPtr)
            }
        }
    }

    fun cancel() = synchronized(lock) {
        cancelled = true
        val p = ptr
        if (p != 0L) {
            cancelFn(p)
        }
    }

    fun detachAndFree() {
        val toFree = synchronized(lock) {
            val p = ptr
            ptr = 0L
            p
        }
        if (toFree != 0L) {
            freeFn(toFree)
        }
    }
}

/** Thread-safe slot synchronizing progress polling with stream handle release. */
internal class ActiveStreamSlot(
    private val freeFn: (Long) -> Unit,
) {
    private val lock = Any()
    private var streamPtr: Long = 0L

    fun publish(ptr: Long) = synchronized(lock) {
        streamPtr = ptr
    }

    fun poll(pollFn: (Long) -> Unit) = synchronized(lock) {
        val p = streamPtr
        if (p != 0L) pollFn(p)
    }

    fun detachAndFree() {
        val toFree = synchronized(lock) {
            val p = streamPtr
            streamPtr = 0L
            p
        }
        if (toFree != 0L) {
            freeFn(toFree)
        }
    }
}

/** Monotonic generation guard for serialized foreground playback and background prebuffering. */
internal class MusicGenerationGuard {
    private val lock = Any()
    private var playbackGen: Long = 0L
    private var prebufferGen: Long = 0L

    fun nextPlayback(): Long = synchronized(lock) {
        prebufferGen++
        ++playbackGen
    }

    fun nextPrebuffer(): Pair<Long, Long> = synchronized(lock) {
        playbackGen to ++prebufferGen
    }

    fun invalidateAll(): Long = synchronized(lock) {
        prebufferGen++
        ++playbackGen
    }

    fun currentPlayback(): Long = synchronized(lock) { playbackGen }

    fun isPlaybackCurrent(gen: Long): Boolean = synchronized(lock) { gen == playbackGen }

    fun isPrebufferCurrent(playGen: Long, prebufGen: Long): Boolean = synchronized(lock) {
        playGen == playbackGen && prebufGen == prebufferGen
    }
}

/** Wait/notify coordinator allowing `crossfadeToNext()` / `resume()` / `stop()` to wake a paused loop immediately. */
internal class PauseCrossfadeSignal {
    private val monitor = Object()
    @Volatile var paused: Boolean = false
        private set
    private var crossfadeRequested: Boolean = false

    fun pause() = synchronized(monitor) {
        paused = true
    }

    fun resume() = synchronized(monitor) {
        paused = false
        monitor.notifyAll()
    }

    fun requestCrossfadeAndWake() = synchronized(monitor) {
        crossfadeRequested = true
        paused = false
        monitor.notifyAll()
    }

    fun reset() = synchronized(monitor) {
        paused = false
        crossfadeRequested = false
        monitor.notifyAll()
    }

    fun consumeCrossfade(): Boolean = synchronized(monitor) {
        val v = crossfadeRequested
        crossfadeRequested = false
        v
    }

    fun wake() = synchronized(monitor) {
        monitor.notifyAll()
    }

    fun awaitIfPaused(shouldAbort: () -> Boolean) = synchronized(monitor) {
        while (paused && !crossfadeRequested && !shouldAbort()) {
            try {
                monitor.wait(100L)
            } catch (_: InterruptedException) {
                return@synchronized
            }
        }
    }
}

/** Safely submit work to an executor that may be concurrently shut down during `destroy()`. */
internal fun submitIfNotDestroyed(
    destroyed: AtomicBoolean,
    executor: ExecutorService,
    block: () -> Unit,
): Boolean {
    if (destroyed.get() || executor.isShutdown) return false
    return try {
        executor.execute(block)
        true
    } catch (_: RejectedExecutionException) {
        false
    }
}

/** 48 kHz Stereo `AudioTrack` player with serialized generation, prebuffering, 2 s equal-power crossfade, and 30 s ring buffer. */
internal class StereoMusicPlayer(
    private val appContext: Context,
    private val emitEvent: (Map<String, Any?>) -> Unit,
) {
    private val mainHandler = Handler(Looper.getMainLooper())
    private val favorites = MusicFavoritesStore(File(appContext.filesDir, "music_favorites"))
    private val rolling = RollingStereoPcmBuffer()
    private val genExecutor = Executors.newSingleThreadExecutor { Thread(it, "BellbirdMusicGen").apply { isDaemon = true } }
    private val playExecutor = Executors.newSingleThreadExecutor { Thread(it, "BellbirdMusicPlay").apply { isDaemon = true } }
    private val pollExecutor = Executors.newSingleThreadScheduledExecutor { Thread(it, "BellbirdMusicPoll").apply { isDaemon = true } }

    private val genGuard = MusicGenerationGuard()
    private val pauseSignal = PauseCrossfadeSignal()
    private val activeToken = NativeCancelTokenSlot(EngineBridge::nativeCancel, EngineBridge::nativeCancelTokenFree)
    private val prebufferToken = NativeCancelTokenSlot(EngineBridge::nativeCancel, EngineBridge::nativeCancelTokenFree)
    private val activeStream = ActiveStreamSlot(EngineBridge::nativeMusicStreamFree)
    private val activePlayLoop = AtomicBoolean(false)
    private val destroyed = AtomicBoolean(false)
    private val stateLock = Any()

    private fun submitSafe(executor: ExecutorService, block: () -> Unit): Boolean =
        synchronized(stateLock) { submitIfNotDestroyed(destroyed, executor, block) }

    @Volatile private var state: String = "idle"
    @Volatile private var stage: String = "done"
    @Volatile private var stageCurrent: Long = 0L
    @Volatile private var stageTotal: Long = 0L
    @Volatile private var positionMs: Long = 0L
    @Volatile private var durationMs: Long = 0L
    @Volatile private var amplitude: Double = 0.0
    @Volatile private var activeSegmentId: String = ""
    @Volatile private var activePresetId: String = ""
    @Volatile private var activeSeed: Long = 0L
    @Volatile private var bufferedNext: BufferedMusicSegment? = null
    @Volatile private var lastError: String? = null
    @Volatile private var currentTrack: AudioTrack? = null

    private fun stageName(code: Long): String = when (code.toInt()) {
        0 -> "encoding_text"
        1 -> "composing_lm"
        2 -> "rendering_flow"
        3 -> "decoding_audio"
        else -> "done"
    }

    private fun pushState() {
        val snapshot = getState()
        mainHandler.post { emitEvent(snapshot) }
    }

    fun getState(): Map<String, Any?> {
        val next = bufferedNext
        return linkedMapOf(
            "state" to state,
            "stage" to stage,
            "stageCurrent" to stageCurrent,
            "stageTotal" to stageTotal,
            "positionMs" to positionMs,
            "durationMs" to durationMs,
            "bufferedNext" to (next != null),
            "bufferedMs" to (next?.durationMs ?: 0L),
            "amplitude" to amplitude,
            "segmentId" to activeSegmentId,
            "presetId" to activePresetId,
            "seed" to activeSeed,
            "error" to lastError,
        )
    }

    fun startSegment(requestJson: String, segmentId: String, presetId: String, seed: Long) {
        val myPlayGen: Long
        synchronized(stateLock) {
            if (destroyed.get()) return
            myPlayGen = genGuard.nextPlayback()
            pauseSignal.reset()
            activeToken.cancel()
            prebufferToken.cancel()
            bufferedNext = null
            rolling.clear()
            runCatching { currentTrack?.pause() }
            activeSegmentId = segmentId
            activePresetId = presetId
            activeSeed = seed
            lastError = null
            state = "generating"
            stage = "encoding_text"
            stageCurrent = 0L
            stageTotal = 0L
            positionMs = 0L
            durationMs = 0L
            amplitude = 0.0
        }
        pushState()

        // All native generation calls are serialized on genExecutor to avoid single-entry pipeline races.
        submitSafe(genExecutor) {
            val proceed = synchronized(stateLock) {
                if (destroyed.get() || !genGuard.isPlaybackCurrent(myPlayGen)) return@synchronized false
                activeToken.reset()
                true
            }
            if (!proceed) return@submitSafe
            val seg = generateIntoMemory(
                requestJson = requestJson,
                segmentId = segmentId,
                presetId = presetId,
                seed = seed,
                tokenSlot = activeToken,
                streamSlot = activeStream,
                emitProgress = true,
            ) { destroyed.get() || !genGuard.isPlaybackCurrent(myPlayGen) }
            if (destroyed.get() || !genGuard.isPlaybackCurrent(myPlayGen)) return@submitSafe
            if (seg == null) {
                synchronized(stateLock) {
                    if (!destroyed.get() && genGuard.isPlaybackCurrent(myPlayGen) && state != "idle") {
                        state = "error"
                    }
                }
                pushState()
                return@submitSafe
            }
            submitSafe(playExecutor) { playLoop(seg, myPlayGen) }
        }
    }

    fun prebufferNext(requestJson: String, segmentId: String, presetId: String, seed: Long) {
        val (myPlayGen, myPrebufGen) = synchronized(stateLock) {
            if (destroyed.get()) return
            prebufferToken.cancel()
            bufferedNext = null
            genGuard.nextPrebuffer()
        }
        submitSafe(genExecutor) {
            val proceed = synchronized(stateLock) {
                if (destroyed.get() || !genGuard.isPrebufferCurrent(myPlayGen, myPrebufGen)) return@synchronized false
                prebufferToken.reset()
                true
            }
            if (!proceed) return@submitSafe
            val seg = generateIntoMemory(
                requestJson = requestJson,
                segmentId = segmentId,
                presetId = presetId,
                seed = seed,
                tokenSlot = prebufferToken,
                streamSlot = ActiveStreamSlot(EngineBridge::nativeMusicStreamFree),
                emitProgress = false,
            ) { destroyed.get() || !genGuard.isPrebufferCurrent(myPlayGen, myPrebufGen) } ?: return@submitSafe
            val stored = synchronized(stateLock) {
                if (!destroyed.get() && genGuard.isPrebufferCurrent(myPlayGen, myPrebufGen)) {
                    bufferedNext = seg
                    true
                } else {
                    false
                }
            }
            if (stored) pushState()
        }
    }

    fun crossfadeToNext(): Pair<Boolean, String> {
        var launchSeg: BufferedMusicSegment? = null
        var launchGen = 0L
        synchronized(stateLock) {
            if (destroyed.get()) return false to "DESTROYED"
            if (bufferedNext == null) return false to "NO_BUFFERED_SEGMENT"
            pauseSignal.requestCrossfadeAndWake()
            runCatching { currentTrack?.play() }
            if (!activePlayLoop.get()) {
                launchSeg = bufferedNext
                bufferedNext = null
                launchGen = genGuard.nextPlayback()
            }
        }
        val seg = launchSeg
        if (seg != null) {
            if (!submitSafe(playExecutor) { playLoop(seg, launchGen) }) {
                return false to "DESTROYED"
            }
        }
        return true to "OK"
    }

    fun pause() {
        synchronized(stateLock) {
            pauseSignal.pause()
            runCatching { currentTrack?.pause() }
            if (state == "playing") {
                state = "paused"
                amplitude = 0.0
            }
        }
        pushState()
    }

    fun resume() {
        synchronized(stateLock) {
            pauseSignal.resume()
            runCatching { currentTrack?.play() }
            if (state == "paused") {
                state = "playing"
            }
        }
        pushState()
    }

    fun stop(emitIdle: Boolean = true) {
        synchronized(stateLock) {
            genGuard.invalidateAll()
            pauseSignal.reset()
            activeToken.cancel()
            prebufferToken.cancel()
            bufferedNext = null
            rolling.clear()
            // Never call track.release() concurrently; owning playLoop releases it in finally.
            runCatching { currentTrack?.pause() }
            state = "idle"
            amplitude = 0.0
            positionMs = 0L
            durationMs = 0L
        }
        if (emitIdle) pushState()
    }

    fun saveFavoriteWav(
        title: String,
        presetId: String,
        seed: Long,
        bpm: Int?,
        caption: String,
        seconds: Int = 30,
    ): MusicFavoriteMeta? {
        val pcm = rolling.snapshotLastSeconds(seconds)
        if (pcm.isEmpty()) return null
        return runCatching {
            favorites.saveFavorite(pcm, title, presetId, seed, bpm, caption)
        }.getOrNull()
    }

    fun listFavorites(): List<Map<String, Any?>> = favorites.listFavorites().map { it.toMap() }

    fun deleteFavorite(id: String): Boolean = favorites.deleteFavorite(id)

    /** Reserve a fresh playback generation synchronously before reading a favorite WAV off disk. */
    fun reservePlaybackGeneration(): Long = synchronized(stateLock) {
        if (destroyed.get()) return@synchronized -1L
        val myPlayGen = genGuard.nextPlayback()
        pauseSignal.reset()
        activeToken.cancel()
        prebufferToken.cancel()
        bufferedNext = null
        rolling.clear()
        runCatching { currentTrack?.pause() }
        lastError = null
        state = "idle"
        amplitude = 0.0
        positionMs = 0L
        durationMs = 0L
        myPlayGen
    }

    fun loadFavoritePcm(id: String): ByteArray? {
        val wav = favorites.favoriteFile(id) ?: return null
        val bytes = runCatching { wav.readBytes() }.getOrNull() ?: return null
        if (bytes.size <= StereoWavWriter.HEADER_BYTES) return null
        val pcmLen = ((bytes.size - StereoWavWriter.HEADER_BYTES) / StereoCrossfadeMixer.FRAME_BYTES) *
            StereoCrossfadeMixer.FRAME_BYTES
        if (pcmLen <= 0) return null
        return bytes.copyOfRange(StereoWavWriter.HEADER_BYTES, StereoWavWriter.HEADER_BYTES + pcmLen)
    }

    /** Commit a pre-loaded favorite PCM clip only if [reservedGen] is still the latest active generation. */
    fun playPcmForGeneration(
        reservedGen: Long,
        segmentId: String,
        pcm: ByteArray,
        presetId: String = "favorite",
        seed: Long = 0L,
    ): Boolean {
        if (reservedGen <= 0L || pcm.size < StereoCrossfadeMixer.FRAME_BYTES) return false
        val alignedLen = (pcm.size / StereoCrossfadeMixer.FRAME_BYTES) * StereoCrossfadeMixer.FRAME_BYTES
        val alignedPcm = if (alignedLen == pcm.size) pcm else pcm.copyOf(alignedLen)
        val seg = BufferedMusicSegment(segmentId = segmentId, presetId = presetId, seed = seed, pcm = alignedPcm)
        return synchronized(stateLock) {
            if (destroyed.get() || !genGuard.isPlaybackCurrent(reservedGen)) {
                false
            } else {
                submitIfNotDestroyed(destroyed, playExecutor) { playLoop(seg, reservedGen) }
            }
        }
    }

    fun playFavorite(id: String): Boolean {
        val reservedGen = reservePlaybackGeneration()
        if (reservedGen <= 0L) return false
        val pcm = loadFavoritePcm(id) ?: return false
        return playPcmForGeneration(reservedGen, id, pcm)
    }

    fun destroy() {
        synchronized(stateLock) {
            if (destroyed.getAndSet(true)) return
            genGuard.invalidateAll()
            pauseSignal.reset()
            activeToken.cancel()
            prebufferToken.cancel()
            bufferedNext = null
            rolling.clear()
            // Never call track.release() concurrently; owning playLoop releases it in finally.
            runCatching { currentTrack?.pause() }
            state = "idle"
            amplitude = 0.0
            positionMs = 0L
            durationMs = 0L
            pollExecutor.shutdownNow()
            genExecutor.shutdownNow()
            playExecutor.shutdownNow()
        }
    }

    private fun generateIntoMemory(
        requestJson: String,
        segmentId: String,
        presetId: String,
        seed: Long,
        tokenSlot: NativeCancelTokenSlot,
        streamSlot: ActiveStreamSlot,
        emitProgress: Boolean,
        isStale: () -> Boolean,
    ): BufferedMusicSegment? {
        if (!EngineBridge.ensureInitialized(appContext) || !EngineBridge.isMusicModalityActive()) {
            if (emitProgress) lastError = "MUSIC_ENGINE_NOT_READY"
            return null
        }
        val cancelPtr = EngineBridge.nativeCancelTokenNew()
        if (cancelPtr == 0L) {
            if (emitProgress) lastError = "CANCEL_TOKEN_FAILED"
            return null
        }
        tokenSlot.publish(cancelPtr)
        var poller: ScheduledFuture<*>? = null
        try {
            if (isStale()) return null
            val statusOut = IntArray(1)
            val streamPtr = EngineBridge.nativeMusicOpenStream(requestJson, cancelPtr, statusOut)
            if (streamPtr == 0L || statusOut[0] != EngineBridge.STATUS_OK) {
                if (emitProgress) lastError = "MUSIC_OPEN_FAILED:${statusOut[0]}"
                return null
            }
            streamSlot.publish(streamPtr)
            if (emitProgress) {
                val prog = LongArray(4)
                poller = synchronized(stateLock) {
                    if (destroyed.get() || pollExecutor.isShutdown) {
                        null
                    } else {
                        try {
                            pollExecutor.scheduleAtFixedRate({
                                if (!destroyed.get() && !isStale()) {
                                    streamSlot.poll { ptr ->
                                        if (EngineBridge.nativeMusicGetProgress(ptr, prog) == EngineBridge.STATUS_OK) {
                                            stage = stageName(prog[0])
                                            stageCurrent = prog[1]
                                            stageTotal = prog[2]
                                            pushState()
                                        }
                                    }
                                }
                            }, 0L, 200L, TimeUnit.MILLISECONDS)
                        } catch (_: RejectedExecutionException) {
                            null
                        }
                    }
                }
            }
            val chunkBytes = StereoCrossfadeMixer.SAMPLE_RATE / 5 * StereoCrossfadeMixer.FRAME_BYTES
            val directBuf = ByteBuffer.allocateDirect(chunkBytes)
            val tmp = ByteArray(chunkBytes)
            val meta = IntArray(2)
            val pcmOut = ByteArrayOutputStream(StereoCrossfadeMixer.SAMPLE_RATE * StereoCrossfadeMixer.FRAME_BYTES * 8)
            while (!isStale()) {
                val st = EngineBridge.nativeMusicReadPcmInto(streamPtr, directBuf, meta)
                if (st != EngineBridge.STATUS_OK) {
                    if (st != EngineBridge.STATUS_ERR_CANCELLED && emitProgress) {
                        lastError = "MUSIC_READ_FAILED:$st"
                    }
                    return null
                }
                val n = meta[0]
                if (n > 0) {
                    directBuf.position(0)
                    directBuf.get(tmp, 0, n)
                    pcmOut.write(tmp, 0, n)
                }
                if (meta[1] != 0) break
            }
            if (isStale()) return null
            if (emitProgress) {
                stage = "done"
                stageCurrent = stageTotal
            }
            val pcm = pcmOut.toByteArray()
            return if (pcm.size >= StereoCrossfadeMixer.FRAME_BYTES) {
                BufferedMusicSegment(segmentId, presetId, seed, pcm)
            } else {
                if (emitProgress) lastError = "EMPTY_AUDIO"
                null
            }
        } finally {
            // Stop periodic poller and detach/free stream BEFORE freeing cancel token.
            poller?.cancel(false)
            streamSlot.detachAndFree()
            synchronized(stateLock) {
                tokenSlot.detachAndFree()
            }
        }
    }

    private fun openTrack(): AudioTrack {
        val minBuf = AudioTrack.getMinBufferSize(
            StereoCrossfadeMixer.SAMPLE_RATE,
            AudioFormat.CHANNEL_OUT_STEREO,
            AudioFormat.ENCODING_PCM_16BIT,
        ).coerceAtLeast(StereoCrossfadeMixer.SAMPLE_RATE / 2 * StereoCrossfadeMixer.FRAME_BYTES)
        return AudioTrack.Builder()
            .setAudioAttributes(
                AudioAttributes.Builder()
                    .setUsage(AudioAttributes.USAGE_MEDIA)
                    .setContentType(AudioAttributes.CONTENT_TYPE_MUSIC)
                    .build(),
            )
            .setAudioFormat(
                AudioFormat.Builder()
                    .setEncoding(AudioFormat.ENCODING_PCM_16BIT)
                    .setSampleRate(StereoCrossfadeMixer.SAMPLE_RATE)
                    .setChannelMask(AudioFormat.CHANNEL_OUT_STEREO)
                    .build(),
            )
            .setBufferSizeInBytes(minBuf)
            .setTransferMode(AudioTrack.MODE_STREAM)
            .build()
    }

    private fun playLoop(initial: BufferedMusicSegment, myPlayGen: Long) {
        if (!genGuard.isPlaybackCurrent(myPlayGen)) return
        val track = runCatching { openTrack() }.getOrElse {
            synchronized(stateLock) {
                if (genGuard.isPlaybackCurrent(myPlayGen)) {
                    lastError = "AUDIO_TRACK_FAILED"
                    state = "error"
                }
            }
            pushState()
            return
        }
        val registered = synchronized(stateLock) {
            if (genGuard.isPlaybackCurrent(myPlayGen)) {
                currentTrack = track
                activePlayLoop.set(true)
                true
            } else {
                false
            }
        }
        if (!registered) {
            runCatching { track.release() }
            return
        }
        val stepBytes = StereoCrossfadeMixer.SAMPLE_RATE / 10 * StereoCrossfadeMixer.FRAME_BYTES
        var writeFailed = false
        try {
            runCatching { track.play() }
            var current: BufferedMusicSegment? = initial
            var offset = 0
            while (current != null && genGuard.isPlaybackCurrent(myPlayGen) && !writeFailed) {
                synchronized(stateLock) {
                    activeSegmentId = current.segmentId
                    activePresetId = current.presetId
                    activeSeed = current.seed
                    durationMs = current.durationMs
                    state = if (pauseSignal.paused) "paused" else "playing"
                    stage = "done"
                }
                pushState()

                var nextSeg: BufferedMusicSegment? = null
                var nextOffset = 0
                val pcm = current.pcm
                val fadeBytes = minOf(StereoCrossfadeMixer.DEFAULT_CROSSFADE_BYTES, pcm.size / 2)
                var lastEmitMs = 0L

                while (offset < pcm.size && genGuard.isPlaybackCurrent(myPlayGen) && !writeFailed) {
                    pauseSignal.awaitIfPaused { !genGuard.isPlaybackCurrent(myPlayGen) }
                    if (!genGuard.isPlaybackCurrent(myPlayGen)) break

                    if (pauseSignal.consumeCrossfade() ||
                        (pcm.size - offset <= fadeBytes && bufferedNext != null)
                    ) {
                        val candidate = synchronized(stateLock) {
                            val b = bufferedNext
                            bufferedNext = null
                            b
                        }
                        if (candidate != null) {
                            synchronized(stateLock) {
                                if (state == "paused") state = "playing"
                            }
                            runCatching { track.play() }
                            val remain = (pcm.size - offset).coerceAtMost(StereoCrossfadeMixer.DEFAULT_CROSSFADE_BYTES)
                            val blendLen = minOf(remain, candidate.pcm.size)
                            val prefixLen = remain - blendLen
                            if (prefixLen > 0 && !writePcmRange(track, pcm, offset, prefixLen, stepBytes, myPlayGen)) {
                                writeFailed = true
                                break
                            }
                            val tailA = pcm.copyOfRange(offset + prefixLen, offset + remain)
                            val headB = candidate.pcm.copyOfRange(0, blendLen)
                            val blended = StereoCrossfadeMixer.crossfadeBytes(tailA, headB)
                            if (!writePcmRange(track, blended, 0, blended.size, stepBytes, myPlayGen)) {
                                writeFailed = true
                                break
                            }
                            nextSeg = candidate
                            nextOffset = blended.size
                            break
                        }
                    }

                    val writeLen = minOf(stepBytes, pcm.size - offset)
                    val written = writeChunkExact(track, pcm, offset, writeLen, myPlayGen)
                    if (written < 0) {
                        writeFailed = true
                        break
                    }
                    if (written == 0) break
                    offset += written
                    positionMs = offset.toLong() * 1000L /
                        (StereoCrossfadeMixer.SAMPLE_RATE.toLong() * StereoCrossfadeMixer.FRAME_BYTES)
                    val now = System.currentTimeMillis()
                    if (now - lastEmitMs >= 120L) {
                        lastEmitMs = now
                        pushState()
                    }
                }
                current = nextSeg
                offset = nextOffset
            }
            if (genGuard.isPlaybackCurrent(myPlayGen)) {
                if (!writeFailed) {
                    runCatching { track.stop() }
                }
                synchronized(stateLock) {
                    if (genGuard.isPlaybackCurrent(myPlayGen)) {
                        state = if (writeFailed) "error" else "idle"
                        amplitude = 0.0
                    }
                }
                pushState()
            }
        } finally {
            synchronized(stateLock) {
                if (currentTrack === track) {
                    currentTrack = null
                    activePlayLoop.set(false)
                }
            }
            // Sole owner releases AudioTrack exactly once.
            runCatching { track.stop() }
            runCatching { track.release() }
        }
    }

    private fun writeChunkExact(
        track: AudioTrack,
        data: ByteArray,
        start: Int,
        length: Int,
        myPlayGen: Long,
    ): Int {
        var done = 0
        var zeroRetries = 0
        while (done < length && genGuard.isPlaybackCurrent(myPlayGen)) {
            pauseSignal.awaitIfPaused { !genGuard.isPlaybackCurrent(myPlayGen) }
            if (!genGuard.isPlaybackCurrent(myPlayGen)) break
            val written = track.write(data, start + done, length - done)
            when {
                written < 0 -> {
                    synchronized(stateLock) {
                        if (genGuard.isPlaybackCurrent(myPlayGen)) {
                            lastError = "AUDIO_WRITE_FAILED:$written"
                        }
                    }
                    return -1
                }
                written == 0 -> {
                    if (destroyed.get() || !genGuard.isPlaybackCurrent(myPlayGen)) return done
                    if (++zeroRetries > 20) return done
                    try { Thread.sleep(10L) } catch (_: InterruptedException) { return done }
                }
                else -> {
                    zeroRetries = 0
                    rolling.append(data, start + done, written)
                    amplitude = StereoCrossfadeMixer.rmsAmplitude(data, start + done, written)
                    done += written
                }
            }
        }
        return done
    }

    private fun writePcmRange(
        track: AudioTrack,
        data: ByteArray,
        start: Int,
        length: Int,
        stepBytes: Int,
        myPlayGen: Long,
    ): Boolean {
        var off = start
        val end = (start + length).coerceAtMost(data.size)
        while (off < end && genGuard.isPlaybackCurrent(myPlayGen)) {
            val n = minOf(stepBytes, end - off)
            val written = writeChunkExact(track, data, off, n, myPlayGen)
            if (written < 0) return false
            if (written == 0) break
            off += written
        }
        return true
    }
}
