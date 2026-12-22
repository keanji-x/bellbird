package io.bellbird.tts.engine

import java.util.concurrent.ArrayBlockingQueue
import java.util.concurrent.Semaphore
import java.util.concurrent.ThreadPoolExecutor
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean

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

    fun tryEnter(): Boolean = slot.tryAcquire()

    fun leave() = slot.release()

    /**
     * Non-blocking variant of [withPermit] for opportunistic background warmup.
     * Immediately returns `null` without waiting if the slot is currently busy.
     */
    inline fun <T> withTryPermit(
        enabled: Boolean,
        noinline cancelled: () -> Boolean,
        block: () -> T,
    ): T? {
        if (!enabled) {
            return if (cancelled()) null else block()
        }
        if (cancelled() || !tryEnter()) return null
        try {
            if (cancelled()) return null
            return block()
        } finally {
            leave()
        }
    }

    /**
     * Runs [block] while holding this admission permit if [enabled] is `true`, passing an
     * idempotent `releaseEarly()` callback so callers can hand off the NPU slot as soon as
     * NPU stages finish (e.g., while GPU decoding continues).
     * - Returns `null` without calling [onTimeout] if [cancelled] becomes `true` before entering.
     * - Calls [onTimeout] and returns `null` if acquiring times out while not cancelled.
     * - Guarantees [leave] is called at most once across repeated `releaseEarly()` calls and
     *   the `finally` fallback (normal return or thrown exception).
     */
    inline fun <T> withReleasablePermit(
        enabled: Boolean,
        noinline cancelled: () -> Boolean,
        onTimeout: () -> Unit = {},
        block: (releaseEarly: () -> Unit) -> T,
    ): T? {
        if (!enabled) {
            return if (cancelled()) null else block {}
        }
        // Pre-allocate before acquiring the permit so an OOM can never strand a held slot.
        val released = AtomicBoolean(false)
        val releaseOnce: () -> Unit = {
            if (released.compareAndSet(false, true)) {
                leave()
            }
        }
        if (!enter(cancelled)) {
            if (!cancelled()) onTimeout()
            return null
        }
        try {
            if (cancelled()) return null
            return block(releaseOnce)
        } finally {
            releaseOnce()
        }
    }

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
    ): T? = withReleasablePermit(enabled, cancelled, onTimeout) { _ -> block() }

    companion object {
        val npu = PlaybackAdmission()
    }
}
