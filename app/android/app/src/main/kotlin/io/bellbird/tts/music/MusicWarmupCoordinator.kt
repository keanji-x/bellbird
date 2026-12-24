package io.bellbird.tts.music

import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean

internal class WarmupTicket(
    @Volatile var key: String,
    val presetId: String,
    @Volatile var modelGeneration: Long,
    private val cancelFn: () -> Unit,
    val done: CountDownLatch = CountDownLatch(1),
    val cancelled: AtomicBoolean = AtomicBoolean(false),
    val started: AtomicBoolean = AtomicBoolean(false),
) {
    /** Atomically transitions queued -> started. Returns false if already cancelled or started. */
    fun markStartedIfNotCancelled(): Boolean = synchronized(this) {
        if (cancelled.get() || started.get()) {
            false
        } else {
            started.set(true)
            true
        }
    }

    /**
     * Cancels this ticket once. If cancelled before it ever started running on an executor
     * thread, counts down [done] immediately so callers never block behind a busy queue.
     */
    fun cancel(): Boolean {
        val wasFirst: Boolean
        val cancelledBeforeStart: Boolean
        synchronized(this) {
            wasFirst = cancelled.compareAndSet(false, true)
            cancelledBeforeStart = wasFirst && !started.get()
        }
        if (wasFirst) {
            cancelFn()
        }
        if (cancelledBeforeStart) {
            done.countDown()
        }
        return cancelledBeforeStart
    }
}

/** Named Runnable so `shutdownNow()` can reliably finish unstarted queued warmup tickets. */
internal class WarmupRunnable(
    val ticket: WarmupTicket,
    private val onSkipped: () -> Unit = { ticket.done.countDown() },
    private val body: () -> Unit,
) : Runnable {
    override fun run() {
        if (!ticket.markStartedIfNotCancelled()) {
            onSkipped()
            return
        }
        body()
    }
}

/**
 * Pure JVM coordinator for opportunistic background music warmup.
 * Serialized on the caller's lock so warmup, `startSegment`, `stop`, thermal
 * escalation, model hot-reload, and `destroy` never race or strand latches.
 * Tracks every in-flight (including superseded/unwinding) ticket until its
 * `done` latch completes strictly after releasing any held NPU permit.
 */
internal class MusicWarmupCoordinator(private val lock: Any) {
    private var active: WarmupTicket? = null
    private val inFlight = LinkedHashSet<WarmupTicket>()
    private var warmedKey: String? = null
    private var warmedPresetId: String? = null
    private var warmedModelGen: Long = 0L

    fun tryBegin(
        requestJson: String,
        presetId: String,
        modelGeneration: Long = 1L,
        canStart: () -> Boolean,
        cancelFn: () -> Unit,
    ): WarmupTicket? {
        val (ticket, toCancel) = synchronized(lock) {
            if (!canStart()) return null
            if (warmedKey != null && warmedModelGen != modelGeneration) {
                warmedKey = null
                warmedPresetId = null
                warmedModelGen = 0L
            }
            val cur = active
            if (cur != null &&
                cur.key == requestJson &&
                !cur.cancelled.get() &&
                (cur.modelGeneration == modelGeneration ||
                    (cur.modelGeneration == 0L && modelGeneration > 0L))
            ) {
                return null
            }
            if (modelGeneration > 0L &&
                warmedKey == requestJson &&
                warmedModelGen == modelGeneration
            ) {
                return null
            }
            val newTicket = WarmupTicket(
                key = requestJson,
                presetId = presetId,
                modelGeneration = modelGeneration,
                cancelFn = cancelFn,
            )
            active = newTicket
            inFlight.add(newTicket)
            newTicket to cur
        }
        toCancel?.cancel()
        return ticket
    }

    fun isCurrent(ticket: WarmupTicket): Boolean = synchronized(lock) {
        active === ticket && !ticket.cancelled.get()
    }

    /** Updates an active cold-start ticket's generation once `ensureInitialized` completes. */
    fun resolveModelGeneration(ticket: WarmupTicket, modelGeneration: Long) {
        if (modelGeneration <= 0L) return
        synchronized(lock) {
            if (active === ticket && ticket.modelGeneration <= 0L) {
                ticket.modelGeneration = modelGeneration
            }
        }
    }

    /** Updates an active cold-start ticket's key once duration resolution runs after init. */
    fun resolveAlignedKey(ticket: WarmupTicket, alignedKey: String) {
        if (alignedKey.isBlank()) return
        synchronized(lock) {
            if (active === ticket && !ticket.cancelled.get()) {
                ticket.key = alignedKey
            }
        }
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
            inFlight.remove(ticket)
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
        val toCancel = synchronized(lock) { inFlight.toList() }
        for (ticket in toCancel) {
            ticket.cancel()
        }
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
     * Waits up to [timeoutMs] for every in-flight (active or superseded/unwinding) warmup ticket
     * to reach `done == 0`. Never holds [lock] while waiting and preserves the thread interrupt
     * flag if interrupted.
     */
    fun awaitAllIdle(timeoutMs: Long): Boolean {
        val deadlineNs = System.nanoTime() + TimeUnit.MILLISECONDS.toNanos(timeoutMs.coerceAtLeast(0L))
        val pending = synchronized(lock) { inFlight.toList() }
        for (ticket in pending) {
            if (ticket.done.count == 0L) continue
            val leftNs = deadlineNs - System.nanoTime()
            if (leftNs <= 0L) return false
            val finished = try {
                ticket.done.await(leftNs, TimeUnit.NANOSECONDS)
            } catch (_: InterruptedException) {
                Thread.currentThread().interrupt()
                return false
            }
            if (!finished) return false
        }
        return true
    }

    enum class WarmupJoinResult {
        READY,
        ABORTED,
        TIMED_OUT,
    }

    /**
     * Coordinates `startSegment` with all in-flight warmups before acquiring `PlaybackAdmission`:
     * - Same `presetId` active warmup: awaits completion WITHOUT cancelling (preserving completed
     *   Text/LM opens), cancelling immediately if [shouldAbort] becomes true mid-wait.
     * - Different `presetId` active warmup: cancels it immediately.
     * - Superseded/unwinding warmups: always awaited until their `done` latch completes so any
     *   NPU permit is released before `startSegment` proceeds. Unstarted cancelled tickets already
     *   counted down `done` immediately in [WarmupTicket.cancel].
     * - Enforces a monotonic [timeoutMs] deadline across all awaited tickets; on timeout, cancels
     *   every awaited ticket and returns [WarmupJoinResult.TIMED_OUT] without admitting a new
     *   producer while the NPU permit may still be held.
     */
    fun awaitOrCancelForStartResult(
        presetId: String,
        shouldAbort: () -> Boolean,
        timeoutMs: Long = DEFAULT_START_JOIN_TIMEOUT_MS,
        pollMs: Long = 10L,
        cancelOnAbort: Boolean = true,
    ): WarmupJoinResult {
        val (ticketsToAwait, activeToCancel) = synchronized(lock) {
            if (shouldAbort()) return WarmupJoinResult.ABORTED
            if (inFlight.isEmpty()) return@synchronized emptyList<WarmupTicket>() to null
            val curActive = active
            val toCancel = if (curActive != null && curActive.presetId != presetId) curActive else null
            inFlight.toList() to toCancel
        }
        if (ticketsToAwait.isEmpty()) {
            return if (shouldAbort()) WarmupJoinResult.ABORTED else WarmupJoinResult.READY
        }
        activeToCancel?.cancel()

        val deadlineNs = System.nanoTime() + TimeUnit.MILLISECONDS.toNanos(timeoutMs.coerceAtLeast(0L))
        val pollNs = TimeUnit.MILLISECONDS.toNanos(pollMs.coerceAtLeast(1L))
        for (ticket in ticketsToAwait) {
            while (ticket.done.count > 0L) {
                if (shouldAbort()) {
                    if (cancelOnAbort) {
                        for (t in ticketsToAwait) {
                            t.cancel()
                        }
                    }
                    return WarmupJoinResult.ABORTED
                }
                val leftNs = deadlineNs - System.nanoTime()
                if (leftNs <= 0L) {
                    for (t in ticketsToAwait) {
                        t.cancel()
                    }
                    return WarmupJoinResult.TIMED_OUT
                }
                val finished = try {
                    ticket.done.await(minOf(pollNs, leftNs), TimeUnit.NANOSECONDS)
                } catch (_: InterruptedException) {
                    if (cancelOnAbort) {
                        for (t in ticketsToAwait) {
                            t.cancel()
                        }
                    }
                    Thread.currentThread().interrupt()
                    return WarmupJoinResult.ABORTED
                }
                if (finished) break
            }
        }
        return if (shouldAbort()) WarmupJoinResult.ABORTED else WarmupJoinResult.READY
    }

    fun awaitOrCancelForStart(
        presetId: String,
        shouldAbort: () -> Boolean,
        pollMs: Long = 10L,
        timeoutMs: Long = DEFAULT_START_JOIN_TIMEOUT_MS,
    ): Boolean = awaitOrCancelForStartResult(
        presetId = presetId,
        shouldAbort = shouldAbort,
        timeoutMs = timeoutMs,
        pollMs = pollMs,
    ) == WarmupJoinResult.READY

    companion object {
        const val DEFAULT_START_JOIN_TIMEOUT_MS = 20_000L
    }
}
