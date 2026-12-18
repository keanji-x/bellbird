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
}
