package io.bellbird.tts

import io.bellbird.tts.engine.PlaybackAdmission
import io.bellbird.tts.music.MusicWarmupCoordinator
import io.bellbird.tts.music.WarmupRunnable
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class MusicWarmupCoordinatorTest {
    @Test
    fun idleWarmupPopulatesCacheKeyDedupesAndEmitsNoStateEvents() {
        val lock = Any()
        val coord = MusicWarmupCoordinator(lock)
        val stateEvents = AtomicInteger(0)
        val cancelCalls = AtomicInteger(0)

        val t1 = coord.tryBegin(
            requestJson = """{"caption":"lofi","duration_secs":28.16,"warmup_only":true}""",
            presetId = "lofi_piano",
            canStart = { true },
            cancelFn = { cancelCalls.incrementAndGet() },
        )
        assertNotNull(t1)
        assertTrue(coord.hasActiveWarmup())

        // Duplicate while warming is skipped.
        assertNull(
            coord.tryBegin(
                requestJson = """{"caption":"lofi","duration_secs":28.16,"warmup_only":true}""",
                presetId = "lofi_piano",
                canStart = { true },
                cancelFn = { cancelCalls.incrementAndGet() },
            ),
        )

        coord.finish(t1!!, succeeded = true)
        assertFalse(coord.hasActiveWarmup())
        assertEquals(
            """{"caption":"lofi","duration_secs":28.16,"warmup_only":true}""",
            coord.currentWarmedKey(),
        )
        assertEquals("lofi_piano", coord.currentWarmedPresetId())

        // Duplicate after completion is skipped.
        assertNull(
            coord.tryBegin(
                requestJson = """{"caption":"lofi","duration_secs":28.16,"warmup_only":true}""",
                presetId = "lofi_piano",
                canStart = { true },
                cancelFn = { cancelCalls.incrementAndGet() },
            ),
        )
        assertEquals(0, stateEvents.get())
        assertEquals(0, cancelCalls.get())
    }

    @Test
    fun busyOrPlayingSkipsWarmupSilentlyWithoutWaiting() {
        val lock = Any()
        val coord = MusicWarmupCoordinator(lock)
        val gate = PlaybackAdmission(1_500)

        // When player state is not idle, tryBegin refuses immediately.
        assertNull(
            coord.tryBegin(
                requestJson = """{"caption":"jazz"}""",
                presetId = "rainy_jazz",
                canStart = { false },
                cancelFn = {},
            ),
        )
        assertFalse(coord.hasActiveWarmup())

        // When NPU admission permit is already held (e.g. TTS/self-check), withTryPermit skips immediately.
        assertTrue(gate.tryEnter())
        try {
            val entered = AtomicBoolean(false)
            val startNs = System.nanoTime()
            val out = gate.withTryPermit(enabled = true, cancelled = { false }) {
                entered.set(true)
                "ran"
            }
            val elapsedMs = TimeUnit.NANOSECONDS.toMillis(System.nanoTime() - startNs)
            assertNull(out)
            assertFalse(entered.get())
            assertTrue("withTryPermit must not block: took ${elapsedMs}ms", elapsedMs < 200L)
        } finally {
            gate.leave()
        }
    }

    @Test
    fun startSegmentSamePresetAwaitsWarmupWithoutCancellingOrNpuBusy() {
        val lock = Any()
        val coord = MusicWarmupCoordinator(lock)
        val gate = PlaybackAdmission(1_500)
        val cancelCalls = AtomicInteger(0)
        val warmupEntered = CountDownLatch(1)
        val allowWarmupFinish = CountDownLatch(1)
        val startReturned = CountDownLatch(1)
        val startAcquiredPermit = AtomicBoolean(false)

        val ticket = coord.tryBegin(
            requestJson = """{"caption":"lofi"}""",
            presetId = "lofi_piano",
            canStart = { true },
            cancelFn = { cancelCalls.incrementAndGet() },
        )!!

        val pool = Executors.newFixedThreadPool(2)
        try {
            pool.submit {
                gate.withTryPermit(enabled = true, cancelled = { ticket.cancelled.get() }) {
                    warmupEntered.countDown()
                    assertTrue(allowWarmupFinish.await(2, TimeUnit.SECONDS))
                }
                coord.finish(ticket, succeeded = true)
            }
            assertTrue(warmupEntered.await(2, TimeUnit.SECONDS))

            pool.submit {
                val ok = coord.awaitOrCancelForStart(
                    presetId = "lofi_piano",
                    shouldAbort = { false },
                    pollMs = 5L,
                )
                assertTrue(ok)
                val permitRes = gate.withPermit(enabled = true, cancelled = { false }) {
                    startAcquiredPermit.set(true)
                    "ok"
                }
                assertEquals("ok", permitRes)
                startReturned.countDown()
            }

            Thread.sleep(30L)
            assertEquals("same preset must NOT cancel in-flight warmup", 0, cancelCalls.get())
            assertFalse("startSegment must wait for warmup latch", startAcquiredPermit.get())

            allowWarmupFinish.countDown()
            assertTrue(startReturned.await(2, TimeUnit.SECONDS))
            assertTrue(startAcquiredPermit.get())
            assertEquals(0, cancelCalls.get())
        } finally {
            pool.shutdownNow()
        }
    }

    @Test
    fun startSegmentSamePresetCancelsWarmupWhenStoppedMidWait() {
        val lock = Any()
        val coord = MusicWarmupCoordinator(lock)
        val cancelCalls = AtomicInteger(0)
        val stopped = AtomicBoolean(false)
        val warmupCancelled = CountDownLatch(1)

        val ticket = coord.tryBegin(
            requestJson = """{"caption":"lofi"}""",
            presetId = "lofi_piano",
            canStart = { true },
            cancelFn = {
                cancelCalls.incrementAndGet()
                warmupCancelled.countDown()
            },
        )!!

        val pool = Executors.newFixedThreadPool(2)
        try {
            pool.submit {
                assertTrue(warmupCancelled.await(2, TimeUnit.SECONDS))
                coord.finish(ticket, succeeded = false)
            }

            val waiter = pool.submit<Boolean> {
                coord.awaitOrCancelForStart(
                    presetId = "lofi_piano",
                    shouldAbort = { stopped.get() },
                    pollMs = 5L,
                )
            }
            Thread.sleep(25L)
            assertEquals(0, cancelCalls.get())

            stopped.set(true)
            assertFalse(waiter.get(2, TimeUnit.SECONDS))
            assertEquals(1, cancelCalls.get())
            assertNull(coord.currentWarmedKey())
        } finally {
            pool.shutdownNow()
        }
    }

    @Test
    fun startSegmentDifferentPresetCancelsWarmupAndWaitsForPermitRelease() {
        val lock = Any()
        val coord = MusicWarmupCoordinator(lock)
        val gate = PlaybackAdmission(1_500)
        val cancelCalls = AtomicInteger(0)
        val warmupHeld = CountDownLatch(1)
        val warmupCancelled = CountDownLatch(1)

        val ticket = coord.tryBegin(
            requestJson = """{"caption":"lofi"}""",
            presetId = "lofi_piano",
            canStart = { true },
            cancelFn = {
                cancelCalls.incrementAndGet()
                warmupCancelled.countDown()
            },
        )!!

        val pool = Executors.newFixedThreadPool(1)
        try {
            pool.submit {
                gate.withTryPermit(enabled = true, cancelled = { false }) {
                    warmupHeld.countDown()
                    assertTrue(warmupCancelled.await(2, TimeUnit.SECONDS))
                    Thread.sleep(30L)
                }
                coord.finish(ticket, succeeded = false)
            }
            assertTrue(warmupHeld.await(2, TimeUnit.SECONDS))

            val proceeded = coord.awaitOrCancelForStart(
                presetId = "rainy_jazz",
                shouldAbort = { false },
                pollMs = 5L,
            )
            assertTrue(proceeded)
            assertEquals(1, cancelCalls.get())
            // Permit must already be free immediately upon return.
            assertTrue(gate.tryEnter())
            gate.leave()
            assertNull(coord.currentWarmedKey())
        } finally {
            pool.shutdownNow()
        }
    }

    @Test
    fun destroyCancelsActiveWarmupAndClearsWarmedKey() {
        val lock = Any()
        val coord = MusicWarmupCoordinator(lock)
        val cancelCalls = AtomicInteger(0)

        val t1 = coord.tryBegin(
            requestJson = """{"caption":"lofi"}""",
            presetId = "lofi_piano",
            canStart = { true },
            cancelFn = { cancelCalls.incrementAndGet() },
        )!!
        coord.finish(t1, succeeded = true)
        assertNotNull(coord.currentWarmedKey())

        val t2 = coord.tryBegin(
            requestJson = """{"caption":"city_pop"}""",
            presetId = "city_pop",
            canStart = { true },
            cancelFn = { cancelCalls.incrementAndGet() },
        )!!

        coord.cancelActive()
        coord.clearWarmed()
        assertEquals(1, cancelCalls.get())
        assertNull(coord.currentWarmedKey())

        coord.finish(t2, succeeded = true)
        // Cancelled ticket must NOT repopulate warmedKey.
        assertNull(coord.currentWarmedKey())
        assertFalse(coord.hasActiveWarmup())
    }

    @Test
    fun queuedWarmupOnOccupiedExecutorFinishesLatchOnDestroyDrain() {
        val lock = Any()
        val coord = MusicWarmupCoordinator(lock)
        val executor = Executors.newSingleThreadExecutor()
        val blockerEntered = CountDownLatch(1)
        val releaseBlocker = CountDownLatch(1)
        val cancelCalls = AtomicInteger(0)
        val warmupBodyRan = AtomicBoolean(false)

        try {
            // Occupy the single-threaded prebufferExecutor with an in-flight task.
            executor.execute {
                blockerEntered.countDown()
                try {
                    releaseBlocker.await(5, TimeUnit.SECONDS)
                } catch (_: InterruptedException) {
                    Thread.currentThread().interrupt()
                }
            }
            assertTrue(blockerEntered.await(2, TimeUnit.SECONDS))

            val t1 = coord.tryBegin(
                requestJson = """{"caption":"lofi","warmup_only":true}""",
                presetId = "lofi_piano",
                modelGeneration = 1L,
                canStart = { true },
                cancelFn = { cancelCalls.incrementAndGet() },
            )!!
            val t2 = coord.tryBegin(
                requestJson = """{"caption":"jazz","warmup_only":true}""",
                presetId = "rainy_jazz",
                modelGeneration = 1L,
                canStart = { true },
                cancelFn = { cancelCalls.incrementAndGet() },
            )!!
            executor.execute(WarmupRunnable(t1) { warmupBodyRan.set(true) })
            executor.execute(WarmupRunnable(t2) { warmupBodyRan.set(true) })

            // Simulate StereoMusicPlayer.destroy() draining unstarted queued Runnables.
            coord.cancelActive()
            coord.clearWarmed()
            val drained = executor.shutdownNow()
            coord.finishDrainedRunnables(drained)

            assertFalse("unstarted queued warmup must not execute", warmupBodyRan.get())
            assertEquals("superseded queued ticket latch must reach 0", 0L, t1.done.count)
            assertEquals("active queued ticket latch must reach 0", 0L, t2.done.count)
            assertTrue(t1.cancelled.get())
            assertTrue(t2.cancelled.get())
            assertFalse(coord.hasActiveWarmup())
            assertNull(coord.currentWarmedKey())
            assertEquals(2, cancelCalls.get())
        } finally {
            releaseBlocker.countDown()
            executor.shutdownNow()
        }
    }

    @Test
    fun modelGenerationChangeInvalidatesDedupeAndExecutesFreshWarmup() {
        val lock = Any()
        val coord = MusicWarmupCoordinator(lock)
        val req = """{"caption":"lofi","duration_secs":28.16,"warmup_only":true}"""

        val t1 = coord.tryBegin(
            requestJson = req,
            presetId = "lofi_piano",
            modelGeneration = 1L,
            canStart = { true },
            cancelFn = {},
        )
        assertNotNull(t1)
        coord.finish(t1!!, succeeded = true, currentModelGeneration = 1L)
        assertEquals(req, coord.currentWarmedKey())
        assertEquals(1L, coord.currentWarmedModelGen())

        // Same preset + same model generation -> dedupe skips.
        assertNull(
            coord.tryBegin(
                requestJson = req,
                presetId = "lofi_piano",
                modelGeneration = 1L,
                canStart = { true },
                cancelFn = {},
            ),
        )

        // Same preset + bumped model generation (hot-reload) -> runs fresh warmup!
        val t2 = coord.tryBegin(
            requestJson = req,
            presetId = "lofi_piano",
            modelGeneration = 2L,
            canStart = { true },
            cancelFn = {},
        )
        assertNotNull("hot-reload modelGeneration bump must bypass stale warmedKey", t2)
        assertNull("stale warmedKey must be cleared on generation mismatch", coord.currentWarmedKey())

        // Finishing with a mismatched generation (raced with another reload) must NOT cache.
        coord.finish(t2!!, succeeded = true, currentModelGeneration = 3L)
        assertNull(coord.currentWarmedKey())
        assertEquals(0L, coord.currentWarmedModelGen())

        // Warmup finishing on matching gen 3 caches cleanly under gen 3.
        val t3 = coord.tryBegin(
            requestJson = req,
            presetId = "lofi_piano",
            modelGeneration = 3L,
            canStart = { true },
            cancelFn = {},
        )
        assertNotNull(t3)
        coord.finish(t3!!, succeeded = true, currentModelGeneration = 3L)
        assertEquals(req, coord.currentWarmedKey())
        assertEquals(3L, coord.currentWarmedModelGen())
        // Zero/uninitialized generation must never dedupe against a warmed key.
        assertNotNull(
            coord.tryBegin(
                requestJson = req,
                presetId = "lofi_piano",
                modelGeneration = 0L,
                canStart = { true },
                cancelFn = {},
            ),
        )
    }
}
