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
        val gate = PlaybackAdmission(500)
        val firstEntered = CountDownLatch(1)
        val releaseFirst = CountDownLatch(1)
        val activeCount = AtomicInteger(0)
        val maxConcurrent = AtomicInteger(0)

        fun runWorker() {
            gate.withPermit(
                enabled = true,
                cancelled = { false },
            ) {
                val cur = activeCount.incrementAndGet()
                maxConcurrent.accumulateAndGet(cur, ::maxOf)
                if (firstEntered.count > 0) {
                    firstEntered.countDown()
                    assertTrue(releaseFirst.await(2, TimeUnit.SECONDS))
                }
                Thread.sleep(20)
                activeCount.decrementAndGet()
            }
        }

        val t1 = Thread(::runWorker, "worker-1")
        val t2 = Thread(::runWorker, "worker-2")
        t1.start()
        assertTrue(firstEntered.await(2, TimeUnit.SECONDS))
        t2.start()
        Thread.sleep(40)
        releaseFirst.countDown()
        t1.join(2_000)
        t2.join(2_000)
        assertEquals(1, maxConcurrent.get())
        assertEquals(0, activeCount.get())
    }

    @Test fun withPermitCancellationWakesEarlyWithoutCallingOnTimeout() {
        val gate = PlaybackAdmission(5_000)
        assertTrue(gate.enter { false })
        val cancelled = AtomicBoolean(false)
        val timeoutCalled = AtomicBoolean(false)
        val blockCalled = AtomicBoolean(false)
        val resultRef = AtomicBoolean(true)

        val waiter = Thread {
            val res = gate.withPermit(
                enabled = true,
                cancelled = cancelled::get,
                onTimeout = { timeoutCalled.set(true) },
            ) {
                blockCalled.set(true)
                "ok"
            }
            resultRef.set(res != null)
        }
        val startNs = System.nanoTime()
        waiter.start()
        Thread.sleep(40)
        cancelled.set(true)
        waiter.join(1_000)
        val elapsedMs = TimeUnit.NANOSECONDS.toMillis(System.nanoTime() - startNs)
        gate.leave()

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

        // Permit must have been released despite exception.
        val next = gate.withPermit(enabled = true, cancelled = { false }) { "recovered" }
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
