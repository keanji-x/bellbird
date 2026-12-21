package io.bellbird.tts

import java.util.concurrent.ArrayBlockingQueue
import java.util.concurrent.Semaphore
import java.util.concurrent.ThreadPoolExecutor
import java.util.concurrent.TimeUnit

/** Native stream free joins the old worker. Never open its replacement before that returns. */
internal class PreviewQueue {
    private val worker = ThreadPoolExecutor(
        1, 1, 15, TimeUnit.SECONDS, ArrayBlockingQueue(1),
        { job -> Thread(job, "bellbird-preview").apply { isDaemon = true } },
        ThreadPoolExecutor.DiscardOldestPolicy(),
    ).apply { allowCoreThreadTimeOut(true) }

    // Pending jobs own no native resources. Recheck generation even if just dequeued.
    fun submit(current: () -> Boolean, play: () -> Unit) {
        worker.execute { if (current()) play() }
    }
}

/** Preview and Android TTS share one stateful NPU. Only synthesis threads may wait here. */
internal class PlaybackAdmission(private val waitMs: Long = 1500) {
    private val slot = Semaphore(1, true)

    fun enter(cancelled: () -> Boolean): Boolean {
        val deadline = System.nanoTime() + TimeUnit.MILLISECONDS.toNanos(waitMs)
        try {
            while (!cancelled()) {
                val left = deadline - System.nanoTime()
                if (left <= 0) return false
                if (slot.tryAcquire(minOf(left, 20_000_000L), TimeUnit.NANOSECONDS)) return true
            }
        } catch (_: InterruptedException) {
            Thread.currentThread().interrupt()
        }
        return false
    }

    fun leave() = slot.release()

    /**
     * Runs [block] while holding this admission permit if [enabled] is `true`.
     * - Returns `null` without calling [onTimeout] if [cancelled] becomes `true` before entering.
     * - Calls [onTimeout] and returns `null` if acquiring times out while not cancelled.
     * - Always calls [leave] in `finally` after [block] finishes or throws.
     */
    inline fun <T> withPermit(
        enabled: Boolean,
        noinline cancelled: () -> Boolean,
        onTimeout: () -> Unit = {},
        block: () -> T,
    ): T? {
        if (!enabled) {
            return if (cancelled()) null else block()
        }
        if (!enter(cancelled)) {
            if (!cancelled()) onTimeout()
            return null
        }
        try {
            if (cancelled()) return null
            return block()
        } finally {
            leave()
        }
    }

    companion object {
        val npu = PlaybackAdmission()
    }
}
