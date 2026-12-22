package io.bellbird.tts

import android.os.Looper
import io.bellbird.tts.speech.PreviewPlayer
import java.nio.ByteBuffer
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit

// Shell-only test. Exercise production stop methods and JNI without installing an APK.
// A synthetic owner publishes/detaches the handle just like the Kotlin synthesis worker.
fun main(args: Array<String>) {
    @Suppress("DEPRECATION")
    if (Looper.getMainLooper() == null) Looper.prepareMainLooper()
    check(EngineBridge.nativeInitFromPath(args[0], args[1]) == 0)
    val service = BellbirdTtsService()
    val preview = PreviewPlayer(service) {}
    val stopService = service.javaClass.getDeclaredMethod("onStop").apply { isAccessible = true }
    val pool = Executors.newSingleThreadExecutor()
    val status = IntArray(1)
    val buffer = ByteBuffer.allocateDirect(EngineBridge.chunkBytes)
    val meta = IntArray(2)
    val voices = org.json.JSONArray(EngineBridge.nativeListVoicesJson())
    val ids = List(voices.length()) { voices.getJSONObject(it).getString("voice_id") }
    fun start(token: Long, i: Int): Long {
        val stream = EngineBridge.nativeSynthesizeStream("微风吹过窗台。", ids[i % ids.size], 1.25f, token, status)
        check(stream != 0L && status[0] == 0) { "open status ${status[0]}" }
        return stream
    }
    try {
        for (owner in listOf<Any>(service, preview)) {
            fun field(name: String) = owner.javaClass.getDeclaredField(name).apply { isAccessible = true }
            val lock = field(if (owner === service) "cancelLock" else "stateLock").get(owner)!!
            val active = field("activeCancelToken")
            val times = LongArray(1000)
            var cancelled = 0
            for (i in times.indices) {
                val token = EngineBridge.nativeCancelTokenNew()
                check(token != 0L)
                synchronized(lock) { active.setLong(owner, token) }
                val stream = start(token, i)
                if (owner === preview) check(EngineBridge.nativeEnableAudiobookBuffer(stream) == 0)
                if (i % 100 == 0) Thread.sleep(30) // also cancel after the worker has begun prefill
                val t = System.nanoTime()
                val stop = pool.submit {
                    if (owner === service) stopService.invoke(service) else preview.stop(false)
                }
                if (i % 2 == 0) {
                    stop.get(5, TimeUnit.SECONDS)
                    check(EngineBridge.nativeReadPcmInto(stream, buffer, meta) == EngineBridge.STATUS_ERR_CANCELLED)
                    cancelled++
                }
                synchronized(lock) { if (active.getLong(owner) == token) active.setLong(owner, 0L) }
                EngineBridge.nativeStreamFree(stream)
                EngineBridge.nativeCancelTokenFree(token)
                stop.get(5, TimeUnit.SECONDS)
                times[i] = (System.nanoTime() - t) / 1000
            }
            times.sort()
            println("${owner.javaClass.simpleName} n=${times.size} verified_cancel=$cancelled teardown_us p50=${times[499]} p95=${times[949]} max=${times.last()}")
        }
        val token = EngineBridge.nativeCancelTokenNew()
        val stream = start(token, 0)
        var bytes = 0
        do {
            check(EngineBridge.nativeReadPcmInto(stream, buffer, meta) == 0)
            bytes += meta[0]
        } while (meta[1] == 0)
        EngineBridge.nativeStreamFree(stream)
        EngineBridge.nativeCancelTokenFree(token)
        check(bytes > 0)
        println("PASS final EOF bytes=$bytes")
    } finally {
        pool.shutdownNow()
    }
}
