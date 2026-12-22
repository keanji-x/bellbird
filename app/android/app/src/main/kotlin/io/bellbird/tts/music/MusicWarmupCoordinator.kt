package io.bellbird.tts.music

import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean

internal class WarmupTicket(
    val key: String,
    val presetId: String,
    val modelGeneration: Long,
    private val cancelFn: () -> Unit,
    val done: CountDownLatch = CountDownLatch(1),
    val cancelled: AtomicBoolean = AtomicBoolean(false),
) {
    fun cancel() {
        if (cancelled.compareAndSet(false, true)) {
            cancelFn()
        }
    }
}

/** Named Runnable so `shutdownNow()` can reliably finish unstarted queued warmup tickets. */
internal class WarmupRunnable(
    val ticket: WarmupTicket,
    private val body: () -> Unit,
) : Runnable {
    override fun run() = body()
}

/**
 * Pure JVM coordinator for opportunistic background music warmup.
 * Serialized on the caller's lock so warmup, `startSegment`, `stop`, thermal
 * escalation, model hot-reload, and `destroy` never race or strand latches.
 */
internal class MusicWarmupCoordinator(private val lock: Any) {
    private var active: WarmupTicket? = null
    private var warmedKey: String? = null
    private var warmedPresetId: String? = null
    private var warmedModelGen: Long = 0L

    fun tryBegin(
        requestJson: String,
        presetId: String,
        modelGeneration: Long = 1L,
        canStart: () -> Boolean,
        cancelFn: () -> Unit,
    ): WarmupTicket? = synchronized(lock) {
        if (!canStart()) return@synchronized null
        if (warmedKey != null && warmedModelGen != modelGeneration) {
            warmedKey = null
            warmedPresetId = null
            warmedModelGen = 0L
        }
        val cur = active
        if (cur != null &&
            cur.key == requestJson &&
            cur.modelGeneration == modelGeneration &&
            !cur.cancelled.get()
        ) {
            return@synchronized null
        }
        if (modelGeneration > 0L &&
            warmedKey == requestJson &&
            warmedModelGen == modelGeneration
        ) {
            return@synchronized null
        }
        cur?.cancel()
        val ticket = WarmupTicket(
            key = requestJson,
            presetId = presetId,
            modelGeneration = modelGeneration,
            cancelFn = cancelFn,
        )
        active = ticket
        ticket
    }

    fun isCurrent(ticket: WarmupTicket): Boolean = synchronized(lock) {
        active === ticket && !ticket.cancelled.get()
    }

    fun finish(
        ticket: WarmupTicket,
        succeeded: Boolean,
        currentModelGeneration: Long = ticket.modelGeneration,
    ) {
        synchronized(lock) {
            if (succeeded &&
                active === ticket &&
                !ticket.cancelled.get() &&
                currentModelGeneration > 0L &&
                currentModelGeneration == ticket.modelGeneration
            ) {
                warmedKey = ticket.key
                warmedPresetId = ticket.presetId
                warmedModelGen = currentModelGeneration
            }
            if (active === ticket) {
                active = null
            }
        }
        ticket.done.countDown()
    }

    /**
     * Cancels and finishes any unstarted [WarmupRunnable] tasks drained from `shutdownNow()`.
     * Leaves a genuinely executing warmup's latch untouched so its `finally` still signals
     * completion strictly after releasing the NPU permit.
     */
    fun finishDrainedRunnables(drained: List<Runnable>) {
        for (task in drained) {
            if (task is WarmupRunnable) {
                task.ticket.cancel()
                finish(task.ticket, succeeded = false)
            }
        }
    }

    fun cancelActive() {
        val toCancel = synchronized(lock) { active }
        toCancel?.cancel()
    }

    fun clearWarmed() = synchronized(lock) {
        warmedKey = null
        warmedPresetId = null
        warmedModelGen = 0L
    }

    fun currentWarmedKey(): String? = synchronized(lock) { warmedKey }

    fun currentWarmedPresetId(): String? = synchronized(lock) { warmedPresetId }

    fun currentWarmedModelGen(): Long = synchronized(lock) { warmedModelGen }

    fun hasActiveWarmup(): Boolean = synchronized(lock) { active != null }

    /**
     * Coordinates `startSegment` with an in-flight warmup before acquiring `PlaybackAdmission`:
     * - Same `presetId`: awaits completion WITHOUT cancelling (preserving completed Text/LM opens),
     *   cancelling immediately if [shouldAbort] becomes true mid-wait.
     * - Different `presetId`: cancels warmup immediately and waits for exit so its NPU permit is
     *   released before `startSegment` proceeds.
     */
    fun awaitOrCancelForStart(
        presetId: String,
        shouldAbort: () -> Boolean,
        pollMs: Long = 10L,
    ): Boolean {
        val ticket = synchronized(lock) {
            val cur = active ?: return@synchronized null
            if (cur.presetId != presetId) {
                cur.cancel()
            }
            cur
        } ?: return !shouldAbort()

        while (true) {
            if (shouldAbort()) {
                ticket.cancel()
                return false
            }
            val finished = try {
                ticket.done.await(pollMs, TimeUnit.MILLISECONDS)
            } catch (_: InterruptedException) {
                ticket.cancel()
                Thread.currentThread().interrupt()
                return false
            }
            if (finished) {
                return !shouldAbort()
            }
        }
    }
}
