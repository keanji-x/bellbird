package io.bellbird.tts.music

import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean

internal class WarmupTicket(
    val key: String,
    val presetId: String,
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

/**
 * Pure JVM coordinator for opportunistic background music warmup.
 * Serialized on the caller's lock so warmup, `startSegment`, `stop`, thermal
 * escalation, and `destroy` never race or double-acquire NPU permits.
 */
internal class MusicWarmupCoordinator(private val lock: Any) {
    private var active: WarmupTicket? = null
    private var warmedKey: String? = null
    private var warmedPresetId: String? = null

    fun tryBegin(
        requestJson: String,
        presetId: String,
        canStart: () -> Boolean,
        cancelFn: () -> Unit,
    ): WarmupTicket? = synchronized(lock) {
        if (!canStart()) return@synchronized null
        val cur = active
        if (cur != null && cur.key == requestJson && !cur.cancelled.get()) {
            return@synchronized null
        }
        if (warmedKey == requestJson) {
            return@synchronized null
        }
        cur?.cancel()
        val ticket = WarmupTicket(
            key = requestJson,
            presetId = presetId,
            cancelFn = cancelFn,
        )
        active = ticket
        ticket
    }

    fun isCurrent(ticket: WarmupTicket): Boolean = synchronized(lock) {
        active === ticket && !ticket.cancelled.get()
    }

    fun finish(ticket: WarmupTicket, succeeded: Boolean) {
        synchronized(lock) {
            if (succeeded && active === ticket && !ticket.cancelled.get()) {
                warmedKey = ticket.key
                warmedPresetId = ticket.presetId
            }
            if (active === ticket) {
                active = null
            }
        }
        ticket.done.countDown()
    }

    fun cancelActive() {
        val toCancel = synchronized(lock) { active }
        toCancel?.cancel()
    }

    fun clearWarmed() = synchronized(lock) {
        warmedKey = null
        warmedPresetId = null
    }

    fun currentWarmedKey(): String? = synchronized(lock) { warmedKey }

    fun currentWarmedPresetId(): String? = synchronized(lock) { warmedPresetId }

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
