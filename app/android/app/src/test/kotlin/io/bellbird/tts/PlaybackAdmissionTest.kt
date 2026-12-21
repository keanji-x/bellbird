package io.bellbird.tts

import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import org.junit.Assert.*
import org.junit.Test

class PlaybackAdmissionTest {
    @Test fun replacementWaitsForCleanupAndKeepsOnlyNewestRequest() {
        val queue = PreviewQueue()
        val ready = CountDownLatch(1)
        val release = CountDownLatch(1)
        val finished = CountDownLatch(1)
        val cleaned = AtomicBoolean(false)
        val overlap = AtomicBoolean(false)
        val calls = AtomicInteger()
        queue.submit({ true }) {
            ready.countDown()
            release.await(3, TimeUnit.SECONDS)
            cleaned.set(true)
        }
        assertTrue(ready.await(2, TimeUnit.SECONDS))
        repeat(100) { queue.submit({ true }) { calls.incrementAndGet() } }
        queue.submit({ true }) {
            overlap.set(!cleaned.get())
            finished.countDown()
        }
        release.countDown()
        assertTrue(finished.await(2, TimeUnit.SECONDS))
        assertFalse(overlap.get())
        assertEquals(0, calls.get())
    }

    @Test fun cancelledQueuedJobIsDropped() {
        val queue = PreviewQueue()
        val ran = AtomicBoolean()
        val finished = CountDownLatch(1)
        queue.submit({ false }) { ran.set(true) }
        queue.submit({ true }) { finished.countDown() }
        assertTrue(finished.await(2, TimeUnit.SECONDS))
        assertFalse(ran.get())
    }

    @Test fun busyAndCancelledRequestsNeverStealTheSlot() {
        val gate = PlaybackAdmission(50)
        assertTrue(gate.enter { false })
        assertFalse(gate.enter { true })
        assertFalse(gate.enter { false })
        gate.leave()
        assertFalse(gate.enter { true })
        assertTrue(gate.enter { false })
        gate.leave()
    }

    @Test fun systemAndPreviewHandoff() {
        val gate = PlaybackAdmission()
        assertTrue(gate.enter { false })
        val waiting = CountDownLatch(1)
        val acquired = AtomicBoolean()
        val thread = Thread {
            acquired.set(gate.enter { waiting.countDown(); false })
            if (acquired.get()) gate.leave()
        }
        thread.start()
        assertTrue(waiting.await(2, TimeUnit.SECONDS))
        gate.leave()
        thread.join(2500)
        assertTrue(acquired.get())
    }

    @Test fun withPermitSerializesMutuallyExclusiveAccess() {
        val gate = PlaybackAdmission(1_000)
        val firstEntered = CountDownLatch(1)
        val releaseFirst = CountDownLatch(1)
        val secondEntered = AtomicBoolean(false)
        val firstDidEnter = AtomicBoolean(false)
        val activeCount = AtomicInteger(0)
        val maxConcurrent = AtomicInteger(0)

        val t1 = Thread({
            val res = gate.withPermit(
                enabled = true,
                cancelled = { false },
            ) {
                firstDidEnter.set(true)
                val cur = activeCount.incrementAndGet()
                maxConcurrent.accumulateAndGet(cur, ::maxOf)
                firstEntered.countDown()
                assertTrue(releaseFirst.await(2, TimeUnit.SECONDS))
                activeCount.decrementAndGet()
                "first"
            }
            assertEquals("first", res)
        }, "worker-1")

        val t2 = Thread({
            val res = gate.withPermit(
                enabled = true,
                cancelled = { false },
            ) {
                secondEntered.set(true)
                val cur = activeCount.incrementAndGet()
                maxConcurrent.accumulateAndGet(cur, ::maxOf)
                activeCount.decrementAndGet()
                "second"
            }
            assertEquals("second", res)
        }, "worker-2")

        t1.start()
        assertTrue(firstEntered.await(2, TimeUnit.SECONDS))
        t2.start()
        // Hold first worker briefly so t2 blocks on the permit before release.
        releaseFirst.countDown()
        t1.join(2_000)
        t2.join(2_000)
        assertFalse(t1.isAlive)
        assertFalse(t2.isAlive)
        assertTrue("first worker must enter critical section", firstDidEnter.get())
        assertTrue("second worker must enter critical section", secondEntered.get())
        assertEquals(1, maxConcurrent.get())
        assertEquals(0, activeCount.get())
    }

    @Test fun withPermitCancellationWakesEarlyWithoutCallingOnTimeout() {
        val gate = PlaybackAdmission(5_000)
        val holderReady = CountDownLatch(1)
        val releaseHolder = CountDownLatch(1)
        val waiterStarted = CountDownLatch(1)
        val cancelled = AtomicBoolean(false)
        val timeoutCalled = AtomicBoolean(false)
        val blockCalled = AtomicBoolean(false)
        val resultRef = AtomicBoolean(true)

        val holder = Thread({
            gate.withPermit(enabled = true, cancelled = { false }) {
                holderReady.countDown()
                assertTrue(releaseHolder.await(5, TimeUnit.SECONDS))
            }
        }, "holder")
        holder.start()
        assertTrue(holderReady.await(2, TimeUnit.SECONDS))

        val waiter = Thread({
            val res = gate.withPermit(
                enabled = true,
                cancelled = {
                    waiterStarted.countDown()
                    cancelled.get()
                },
                onTimeout = { timeoutCalled.set(true) },
            ) {
                blockCalled.set(true)
                "ok"
            }
            resultRef.set(res != null)
        }, "waiter")

        val startNs = System.nanoTime()
        waiter.start()
        assertTrue("waiter must enter permit wait loop", waiterStarted.await(2, TimeUnit.SECONDS))
        cancelled.set(true)
        waiter.join(1_000)
        val elapsedMs = TimeUnit.NANOSECONDS.toMillis(System.nanoTime() - startNs)
        releaseHolder.countDown()
        holder.join(2_000)

        assertFalse("waiter must wake early on cancel", waiter.isAlive)
        assertTrue("cancellation should finish well before 5s timeout (took ${elapsedMs}ms)", elapsedMs < 1_000)
        assertFalse(resultRef.get())
        assertFalse(timeoutCalled.get())
        assertFalse(blockCalled.get())
    }

    @Test fun withPermitTimeoutInvokesCallbackWithoutEnteringBlock() {
        val gate = PlaybackAdmission(50)
        assertTrue(gate.enter { false })
        try {
            val timeoutCalled = AtomicBoolean(false)
            val blockCalled = AtomicBoolean(false)
            val res = gate.withPermit(
                enabled = true,
                cancelled = { false },
                onTimeout = { timeoutCalled.set(true) },
            ) {
                blockCalled.set(true)
                "never"
            }
            assertNull(res)
            assertTrue(timeoutCalled.get())
            assertFalse(blockCalled.get())
        } finally {
            gate.leave()
        }
    }

    @Test fun withPermitReleasesOnExceptionAndSkipsWaitWhenDisabled() {
        val gate = PlaybackAdmission(50)
        var threw = false
        try {
            gate.withPermit(enabled = true, cancelled = { false }) {
                throw IllegalStateException("boom")
            }
        } catch (_: IllegalStateException) {
            threw = true
        }
        assertTrue(threw)

        // Permit must have been released exactly once (never double-released) despite exception.
        val next = gate.withPermit(enabled = true, cancelled = { false }) {
            assertFalse("permit count must stay 1 (no double release)", gate.enter { false })
            "recovered"
        }
        assertEquals("recovered", next)

        // Disabled mode bypasses the semaphore even while held.
        assertTrue(gate.enter { false })
        try {
            assertEquals("bypass", gate.withPermit(enabled = false, cancelled = { false }) { "bypass" })
            val cancelledBypass = gate.withPermit(enabled = false, cancelled = { true }) { "never" }
            assertNull(cancelledBypass)
        } finally {
            gate.leave()
        }
    }
}
