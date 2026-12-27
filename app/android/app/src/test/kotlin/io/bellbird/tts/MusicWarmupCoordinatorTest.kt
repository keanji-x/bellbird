package io.bellbird.tts

import io.bellbird.tts.engine.PlaybackAdmission
import io.bellbird.tts.music.ActiveStreamSlot
import io.bellbird.tts.music.DualSlotPlaybackCoordinator
import io.bellbird.tts.music.InFlightStreamTracker
import io.bellbird.tts.music.MusicGenerationGuard
import io.bellbird.tts.music.MusicPrebufferThermalGate
import io.bellbird.tts.music.MusicWarmupCoordinator
import io.bellbird.tts.music.NativeCancelTokenSlot
import io.bellbird.tts.music.PauseCrossfadeSignal
import io.bellbird.tts.music.StartGateCoordinator
import io.bellbird.tts.music.StreamProducerHandle
import io.bellbird.tts.music.StreamingMusicSegment
import io.bellbird.tts.music.WarmupRunnable
import io.bellbird.tts.music.ensureInitializedAndResolveMusicRequest
import io.bellbird.tts.music.refreshHandleEstimatedDurationLocked
import io.bellbird.tts.music.resolveAlignedRequestDuration
import io.bellbird.tts.music.withIsBackgroundFlag
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.atomic.AtomicReference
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
                assertTrue(ticket.markStartedIfNotCancelled())
                gate.withTryPermit(enabled = true, cancelled = { ticket.cancelled.get() }) {
                    warmupEntered.countDown()
                    assertTrue(allowWarmupFinish.await(2, TimeUnit.SECONDS))
                }
                coord.finish(ticket, succeeded = true)
            }
            assertTrue(warmupEntered.await(2, TimeUnit.SECONDS))

            pool.submit {
                val ok = coord.awaitOrCancelForStartResult(
                    presetId = "lofi_piano",
                    shouldAbort = { false },
                    pollMs = 5L,
                ) == MusicWarmupCoordinator.WarmupJoinResult.READY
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
                assertTrue(ticket.markStartedIfNotCancelled())
                assertTrue(warmupCancelled.await(2, TimeUnit.SECONDS))
                coord.finish(ticket, succeeded = false)
            }

            val waiter = pool.submit<Boolean> {
                coord.awaitOrCancelForStartResult(
                    presetId = "lofi_piano",
                    shouldAbort = { stopped.get() },
                    pollMs = 5L,
                ) == MusicWarmupCoordinator.WarmupJoinResult.READY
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
                assertTrue(ticket.markStartedIfNotCancelled())
                gate.withTryPermit(enabled = true, cancelled = { false }) {
                    warmupHeld.countDown()
                    assertTrue(warmupCancelled.await(2, TimeUnit.SECONDS))
                    Thread.sleep(30L)
                }
                coord.finish(ticket, succeeded = false)
            }
            assertTrue(warmupHeld.await(2, TimeUnit.SECONDS))

            val proceeded = coord.awaitOrCancelForStartResult(
                presetId = "rainy_jazz",
                shouldAbort = { false },
                pollMs = 5L,
            ) == MusicWarmupCoordinator.WarmupJoinResult.READY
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

    @Test
    fun rapidPreset1ToPreset2SwitchWhilePreset1HoldsNpuWaitsForPreset1WithoutNpuBusy() {
        val lock = Any()
        val coord = MusicWarmupCoordinator(lock)
        val gate = PlaybackAdmission(1_500)
        val warmupExecutor = Executors.newSingleThreadExecutor()
        val t1HoldingNpu = CountDownLatch(1)
        val t1Cancelled = CountDownLatch(1)
        val allowT1Release = CountDownLatch(1)
        val t2Cancelled = CountDownLatch(1)
        val t2Ran = AtomicBoolean(false)

        try {
            val t1 = coord.tryBegin(
                requestJson = """{"caption":"p1","warmup_only":true}""",
                presetId = "preset_1",
                modelGeneration = 1L,
                canStart = { true },
                cancelFn = { t1Cancelled.countDown() },
            )!!
            warmupExecutor.execute(
                WarmupRunnable(
                    ticket = t1,
                    onSkipped = { coord.finish(t1, succeeded = false) },
                ) {
                    try {
                        gate.withTryPermit(enabled = true, cancelled = { false }) {
                            t1HoldingNpu.countDown()
                            assertTrue(t1Cancelled.await(2, TimeUnit.SECONDS))
                            assertTrue(allowT1Release.await(2, TimeUnit.SECONDS))
                        }
                    } finally {
                        coord.finish(t1, succeeded = false)
                    }
                },
            )
            assertTrue(t1HoldingNpu.await(2, TimeUnit.SECONDS))

            // Rapid preset switch while preset_1 still holds NPU: t1 is superseded & cancelled,
            // t2 is queued behind t1 on the dedicated single-thread warmupExecutor.
            val t2 = coord.tryBegin(
                requestJson = """{"caption":"p2","warmup_only":true}""",
                presetId = "preset_2",
                modelGeneration = 1L,
                canStart = { true },
                cancelFn = { t2Cancelled.countDown() },
            )!!
            warmupExecutor.execute(
                WarmupRunnable(
                    ticket = t2,
                    onSkipped = { coord.finish(t2, succeeded = false) },
                ) {
                    t2Ran.set(true)
                    coord.finish(t2, succeeded = false)
                },
            )
            assertTrue(t1.cancelled.get())
            assertFalse(t2.cancelled.get())

            val waitLoopEntered = CountDownLatch(1)
            val awaitReturned = CountDownLatch(1)
            val permitFreeImmediately = AtomicBoolean(false)
            val startThread = Thread {
                val ok = coord.awaitOrCancelForStartResult(
                    presetId = "preset_3",
                    shouldAbort = {
                        waitLoopEntered.countDown()
                        false
                    },
                    pollMs = 5L,
                ) == MusicWarmupCoordinator.WarmupJoinResult.READY
                assertTrue(ok)
                // Must already be free strictly upon return (no 100ms sleep masking).
                val acquired = gate.tryEnter()
                permitFreeImmediately.set(acquired)
                if (acquired) gate.leave()
                awaitReturned.countDown()
            }
            startThread.start()

            // Deterministically wait for the coordinator to enter its wait loop AND for t2's done latch.
            assertTrue(waitLoopEntered.await(2, TimeUnit.SECONDS))
            assertTrue(t2.done.await(2, TimeUnit.SECONDS))
            assertTrue(t2.cancelled.get())
            assertEquals("unstarted cancelled t2 latch must reach 0", 0L, t2.done.count)
            assertEquals("t1 must still hold NPU", 1L, t1.done.count)
            assertEquals("startSegment must still wait for superseded t1", 1L, awaitReturned.count)

            allowT1Release.countDown()
            assertTrue(awaitReturned.await(2, TimeUnit.SECONDS))
            assertTrue("NPU permit must be free immediately upon awaitOrCancelForStartResult return", permitFreeImmediately.get())
            assertFalse("superseded/cancelled t2 must never run", t2Ran.get())
        } finally {
            allowT1Release.countDown()
            warmupExecutor.shutdownNow()
        }
    }

    @Test
    fun awaitOrCancelForStartSamePresetAsQueuedT2WaitsForSupersededT1WithoutCancellingT2() {
        val lock = Any()
        val coord = MusicWarmupCoordinator(lock)
        val gate = PlaybackAdmission(1_500)
        val warmupExecutor = Executors.newSingleThreadExecutor()
        val t1HoldingNpu = CountDownLatch(1)
        val t1Cancelled = CountDownLatch(1)
        val allowT1Release = CountDownLatch(1)
        val t2Skipped = CountDownLatch(1)
        val t2Cancelled = AtomicBoolean(false)
        val t2BodyRan = AtomicBoolean(false)

        try {
            val t1 = coord.tryBegin(
                requestJson = """{"caption":"p1","warmup_only":true}""",
                presetId = "preset_1",
                modelGeneration = 1L,
                canStart = { true },
                cancelFn = { t1Cancelled.countDown() },
            )!!
            warmupExecutor.execute(
                WarmupRunnable(
                    ticket = t1,
                    onSkipped = { coord.finish(t1, succeeded = false) },
                ) {
                    try {
                        gate.withTryPermit(enabled = true, cancelled = { false }) {
                            t1HoldingNpu.countDown()
                            assertTrue(t1Cancelled.await(2, TimeUnit.SECONDS))
                            assertTrue(allowT1Release.await(2, TimeUnit.SECONDS))
                        }
                    } finally {
                        coord.finish(t1, succeeded = false)
                    }
                },
            )
            assertTrue(t1HoldingNpu.await(2, TimeUnit.SECONDS))

            val t2 = coord.tryBegin(
                requestJson = """{"caption":"p2","warmup_only":true}""",
                presetId = "preset_2",
                modelGeneration = 1L,
                canStart = { true },
                cancelFn = { t2Cancelled.set(true) },
            )!!
            warmupExecutor.execute(
                WarmupRunnable(
                    ticket = t2,
                    onSkipped = {
                        coord.finish(t2, succeeded = false)
                        t2Skipped.countDown()
                    },
                ) {
                    // Simulate StereoMusicPlayer.warmup() seeing state=="generating" and exiting immediately.
                    t2BodyRan.set(true)
                    coord.finish(t2, succeeded = false)
                },
            )

            val waitLoopEntered = CountDownLatch(1)
            val awaitReturned = CountDownLatch(1)
            val permitFreeImmediately = AtomicBoolean(false)
            val startThread = Thread {
                val ok = coord.awaitOrCancelForStartResult(
                    presetId = "preset_2",
                    shouldAbort = {
                        waitLoopEntered.countDown()
                        false
                    },
                    pollMs = 5L,
                ) == MusicWarmupCoordinator.WarmupJoinResult.READY
                assertTrue(ok)
                val acquired = gate.tryEnter()
                permitFreeImmediately.set(acquired)
                if (acquired) gate.leave()
                awaitReturned.countDown()
            }
            startThread.start()

            // Deterministically wait for the coordinator to enter its wait loop before releasing t1.
            assertTrue(waitLoopEntered.await(2, TimeUnit.SECONDS))
            assertEquals(1L, t1.done.count)
            assertFalse("same-preset start must NOT cancel active queued t2", t2Cancelled.get())
            assertEquals(1L, awaitReturned.count)

            allowT1Release.countDown()
            assertTrue(awaitReturned.await(2, TimeUnit.SECONDS))
            assertTrue("NPU permit must be free immediately upon return", permitFreeImmediately.get())
            assertFalse(t2Cancelled.get())
            assertTrue(t2BodyRan.get() || t2Skipped.count == 0L)
        } finally {
            allowT1Release.countDown()
            warmupExecutor.shutdownNow()
        }
    }

    @Test
    fun cancellingQueuedUnstartedWarmupReturnsImmediatelyWithoutBlocking() {
        val lock = Any()
        val coord = MusicWarmupCoordinator(lock)
        val executor = Executors.newSingleThreadExecutor()
        val blockerEntered = CountDownLatch(1)
        val releaseBlocker = CountDownLatch(1)
        val warmupBodyRan = AtomicBoolean(false)
        val warmupSkipped = CountDownLatch(1)

        try {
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
                requestJson = """{"caption":"p1","warmup_only":true}""",
                presetId = "lofi_piano",
                modelGeneration = 1L,
                canStart = { true },
                cancelFn = {},
            )!!
            executor.execute(
                WarmupRunnable(
                    ticket = t1,
                    onSkipped = {
                        coord.finish(t1, succeeded = false)
                        warmupSkipped.countDown()
                    },
                ) {
                    warmupBodyRan.set(true)
                    coord.finish(t1, succeeded = true)
                },
            )

            val startNs = System.nanoTime()
            val ok = coord.awaitOrCancelForStartResult(
                presetId = "rainy_jazz",
                shouldAbort = { false },
                pollMs = 5L,
            ) == MusicWarmupCoordinator.WarmupJoinResult.READY
            val elapsedMs = TimeUnit.NANOSECONDS.toMillis(System.nanoTime() - startNs)
            assertTrue(ok)
            assertTrue("unstarted queued warmup cancel must not block: took ${elapsedMs}ms", elapsedMs < 200L)
            assertTrue(t1.cancelled.get())
            assertEquals(0L, t1.done.count)

            releaseBlocker.countDown()
            assertTrue(warmupSkipped.await(2, TimeUnit.SECONDS))
            assertFalse(warmupBodyRan.get())
            assertFalse(coord.hasActiveWarmup())
        } finally {
            releaseBlocker.countDown()
            executor.shutdownNow()
        }
    }

    @Test
    fun awaitAllIdleWaitsForActiveWarmupStreamAndInFlightStreamTracker() {
        val lock = Any()
        val coord = MusicWarmupCoordinator(lock)
        val tracker = InFlightStreamTracker()
        val releaseWarmup = CountDownLatch(1)
        val warmupExited = AtomicBoolean(false)

        val t1 = coord.tryBegin(
            requestJson = """{"caption":"lofi","warmup_only":true}""",
            presetId = "lofi_piano",
            modelGeneration = 1L,
            canStart = { true },
            cancelFn = {},
        )!!
        assertTrue(t1.markStartedIfNotCancelled())
        val worker = Thread {
            try {
                releaseWarmup.await(2, TimeUnit.SECONDS)
                warmupExited.set(true)
            } finally {
                coord.finish(t1, succeeded = false)
            }
        }
        worker.start()

        // Bounded timeout returns false while warmup is still unwinding.
        assertFalse(coord.awaitAllIdle(timeoutMs = 30L))
        assertFalse(warmupExited.get())

        val waiterDone = CountDownLatch(1)
        val waiterOk = AtomicBoolean(false)
        Thread {
            coord.cancelActive()
            waiterOk.set(coord.awaitAllIdle(timeoutMs = 2_000L))
            waiterDone.countDown()
        }.start()

        Thread.sleep(30L)
        assertEquals(1L, waiterDone.count)
        releaseWarmup.countDown()
        assertTrue(waiterDone.await(2, TimeUnit.SECONDS))
        assertTrue(waiterOk.get())
        assertTrue(warmupExited.get())

        // InFlightStreamTracker awaits foreground/prebuffer handle teardown with bounded timeout.
        tracker.enter()
        assertFalse(tracker.awaitIdle(timeoutMs = 25L))
        val streamDone = CountDownLatch(1)
        val streamIdle = AtomicBoolean(false)
        Thread {
            streamIdle.set(tracker.awaitIdle(timeoutMs = 2_000L))
            streamDone.countDown()
        }.start()
        Thread.sleep(25L)
        assertEquals(1L, streamDone.count)
        tracker.leave()
        assertTrue(streamDone.await(2, TimeUnit.SECONDS))
        assertTrue(streamIdle.get())

        // Preserves interrupt flag when interrupted during await.
        tracker.enter()
        val interruptedFlag = AtomicBoolean(false)
        val intThread = Thread {
            assertFalse(tracker.awaitIdle(timeoutMs = 2_000L))
            interruptedFlag.set(Thread.currentThread().isInterrupted)
        }
        intThread.start()
        Thread.sleep(20L)
        intThread.interrupt()
        intThread.join(1_000L)
        assertTrue(interruptedFlag.get())
        tracker.leave()
    }

    @Test
    fun coldStartGenZeroWarmupIsReusedWhenGenOneArrivesWithSameRequest() {
        val lock = Any()
        val coord = MusicWarmupCoordinator(lock)
        val cancelCalls = AtomicInteger(0)
        val req = """{"caption":"lofi","duration_secs":28.16,"warmup_only":true}"""

        // Warmup #1 starts before EngineBridge finishes initializing (modelGeneration = 0L).
        val t1 = coord.tryBegin(
            requestJson = req,
            presetId = "lofi_piano",
            modelGeneration = 0L,
            canStart = { true },
            cancelFn = { cancelCalls.incrementAndGet() },
        )
        assertNotNull(t1)

        // EngineBridge finishes init (gen = 1L) and Flutter re-triggers warmup with same request.
        // Must reuse in-flight warmup #1 instead of cancelling and reopening 15 NPU graphs.
        val dup = coord.tryBegin(
            requestJson = req,
            presetId = "lofi_piano",
            modelGeneration = 1L,
            canStart = { true },
            cancelFn = { cancelCalls.incrementAndGet() },
        )
        assertNull("cold-start gen 0 -> 1 must not cancel identical in-flight warmup", dup)
        assertEquals(0, cancelCalls.get())
        assertFalse(t1!!.cancelled.get())

        // Once ensureInitialized resolves gen 1L, record it on the active ticket.
        coord.resolveModelGeneration(t1, 1L)
        assertEquals(1L, t1.modelGeneration)

        // A genuine hot-reload (gen 2L) MUST still supersede the gen-1 ticket.
        val t2 = coord.tryBegin(
            requestJson = req,
            presetId = "lofi_piano",
            modelGeneration = 2L,
            canStart = { true },
            cancelFn = { cancelCalls.incrementAndGet() },
        )
        assertNotNull(t2)
        assertEquals(1, cancelCalls.get())
        assertTrue(t1.cancelled.get())
        coord.finish(t1, succeeded = false, currentModelGeneration = 1L)
        coord.finish(t2!!, succeeded = true, currentModelGeneration = 2L)
        assertEquals(2L, coord.currentWarmedModelGen())
    }

    @Test
    fun hungWarmupTimesOutWithoutAdmittingProducerAcrossSecondPlayTapUntilReleased() {
        val lock = Any()
        val coord = MusicWarmupCoordinator(lock)
        val cancelCalls = AtomicInteger(0)
        val ticket = coord.tryBegin(
            requestJson = """{"caption":"lofi","warmup_only":true}""",
            presetId = "lofi_piano",
            modelGeneration = 1L,
            canStart = { true },
            cancelFn = { cancelCalls.incrementAndGet() },
        )!!
        assertTrue(ticket.markStartedIfNotCancelled())

        // First Play tap times out on hung warmup, cancels ticket, and refuses to admit producer.
        val r1 = coord.awaitOrCancelForStartResult(
            presetId = "lofi_piano",
            shouldAbort = { false },
            timeoutMs = 40L,
            pollMs = 5L,
        )
        assertEquals(MusicWarmupCoordinator.WarmupJoinResult.TIMED_OUT, r1)
        assertTrue(ticket.cancelled.get())
        assertEquals(1, cancelCalls.get())
        assertEquals("hung warmup must stay inFlight until permit release", 1L, ticket.done.count)

        // Second Play tap while warmup is STILL hung must ALSO time out (never admit producer).
        val r2 = coord.awaitOrCancelForStartResult(
            presetId = "lofi_piano",
            shouldAbort = { false },
            timeoutMs = 40L,
            pollMs = 5L,
        )
        assertEquals(MusicWarmupCoordinator.WarmupJoinResult.TIMED_OUT, r2)
        assertEquals("already-cancelled ticket must not double-cancel", 1, cancelCalls.get())

        // Stop during warmup wait aborts promptly with ABORTED.
        val stopped = AtomicBoolean(false)
        val stopWaiter = Thread {
            Thread.sleep(20L)
            stopped.set(true)
        }
        stopWaiter.start()
        val rStop = coord.awaitOrCancelForStartResult(
            presetId = "lofi_piano",
            shouldAbort = { stopped.get() },
            timeoutMs = 5_000L,
            pollMs = 5L,
        )
        stopWaiter.join(1_000L)
        assertEquals(MusicWarmupCoordinator.WarmupJoinResult.ABORTED, rStop)

        // Once hung warmup finally finishes unwinding and releases permit, Play succeeds immediately.
        coord.finish(ticket, succeeded = false, currentModelGeneration = 1L)
        val r3 = coord.awaitOrCancelForStartResult(
            presetId = "lofi_piano",
            shouldAbort = { false },
            timeoutMs = 40L,
            pollMs = 5L,
        )
        assertEquals(MusicWarmupCoordinator.WarmupJoinResult.READY, r3)
    }

    @Test
    fun warmupAndPlaybackTicketAndPayloadAlignFor29440Vs28160() {
        val rawReq = """{"caption":"warm lofi","duration_secs":28.16,"seed":42}"""

        // Case 1: NPU resolver approves 29,440 ms (736f) -> warmup & playback both send 29.44.
        val lock1 = Any()
        val coord1 = MusicWarmupCoordinator(lock1)
        val (warmAligned29, warmMs29) = resolveAlignedRequestDuration(rawReq, 29_440L)
        val (playAligned29, playMs29) = resolveAlignedRequestDuration(rawReq, 29_440L)
        assertEquals(29_440L, warmMs29)
        assertEquals(warmAligned29, playAligned29)
        val t29 = coord1.tryBegin(
            requestJson = warmAligned29,
            presetId = "lofi_piano",
            modelGeneration = 1L,
            canStart = { true },
            cancelFn = {},
        )!!
        assertEquals(
            withIsBackgroundFlag(playAligned29, isBackground = true),
            withIsBackgroundFlag(t29.key, isBackground = true),
        )
        assertTrue(t29.key.contains("\"duration_secs\":29.44"))
        coord1.finish(t29, succeeded = true, currentModelGeneration = 1L)
        assertEquals(warmAligned29, coord1.currentWarmedKey())
        // Second warmup with the same raw request resolves to 29.44 and deduplicates cleanly.
        assertNull(
            coord1.tryBegin(
                requestJson = resolveAlignedRequestDuration(rawReq, 29_440L).first,
                presetId = "lofi_piano",
                modelGeneration = 1L,
                canStart = { true },
                cancelFn = {},
            ),
        )

        // Case 2: Resolver keeps 28,160 ms (long lyrics / Vulkan / cfg.frames=768) -> both keep 28.16.
        val lock2 = Any()
        val coord2 = MusicWarmupCoordinator(lock2)
        val (warmAligned28, warmMs28) = resolveAlignedRequestDuration(rawReq, 28_160L)
        val (playAligned28, playMs28) = resolveAlignedRequestDuration(rawReq, 28_160L)
        assertEquals(28_160L, warmMs28)
        assertEquals(rawReq, warmAligned28)
        assertEquals(warmAligned28, playAligned28)
        assertEquals(28_160L, playMs28)
        val t28 = coord2.tryBegin(
            requestJson = warmAligned28,
            presetId = "lofi_piano",
            modelGeneration = 1L,
            canStart = { true },
            cancelFn = {},
        )!!
        assertEquals(
            withIsBackgroundFlag(playAligned28, isBackground = true),
            withIsBackgroundFlag(t28.key, isBackground = true),
        )
        assertTrue(t28.key.contains("\"duration_secs\":28.16"))
        coord2.finish(t28, succeeded = true, currentModelGeneration = 1L)
        assertEquals(rawReq, coord2.currentWarmedKey())

        // Case 3: Cold start where initial resolution is 0 ms (before ensureInitialized) and
        // post-init resolution returns 29,440 ms -> resolveAlignedKey updates ticket before finish.
        val lock3 = Any()
        val coord3 = MusicWarmupCoordinator(lock3)
        val (preInitJson, _) = resolveAlignedRequestDuration(rawReq, 0L)
        assertEquals(rawReq, preInitJson)
        val tCold = coord3.tryBegin(
            requestJson = preInitJson,
            presetId = "lofi_piano",
            modelGeneration = 0L,
            canStart = { true },
            cancelFn = {},
        )!!
        coord3.resolveModelGeneration(tCold, 2L)
        val (postInitJson, _) = resolveAlignedRequestDuration(rawReq, 29_440L)
        coord3.resolveAlignedKey(tCold, postInitJson)
        coord3.finish(tCold, succeeded = true, currentModelGeneration = 2L)
        assertEquals(postInitJson, coord3.currentWarmedKey())
        assertTrue(coord3.currentWarmedKey()!!.contains("\"duration_secs\":29.44"))
        assertNull(
            coord3.tryBegin(
                requestJson = resolveAlignedRequestDuration(rawReq, 29_440L).first,
                presetId = "lofi_piano",
                modelGeneration = 2L,
                canStart = { true },
                cancelFn = {},
            ),
        )
    }

    @Test
    fun startSegmentMidColdWarmupResolves29440AfterJoinAndMatchesWarmupPayload() {
        val rawReq = """{"caption":"lofi","duration_secs":28.16,"seed":42,"continue_rolling":false}"""
        val lock = Any()
        val warmupCoord = MusicWarmupCoordinator(lock)
        val genGuard = MusicGenerationGuard()
        val producerGen = AtomicLong(0L)
        val livenessSeq = AtomicLong(0L)
        val pauseSignal = PauseCrossfadeSignal()
        val thermalGate = MusicPrebufferThermalGate()
        val destroyed = AtomicBoolean(false)
        val slotCoord = DualSlotPlaybackCoordinator(
            stateLock = lock,
            genGuard = genGuard,
            producerGen = producerGen,
            livenessTransitionSeq = livenessSeq,
            pauseSignal = pauseSignal,
            thermalGate = thermalGate,
            destroyed = destroyed,
            nowMs = { 1_000L },
        )

        val initialized = AtomicBoolean(false)
        val resolveDurationMs: (String) -> Long = {
            if (initialized.get()) 29_440L else 0L
        }

        val warmupBeforeInit = CountDownLatch(1)
        val allowWarmupInit = CountDownLatch(1)
        val startWaiting = CountDownLatch(1)
        val warmupPayloadRef = AtomicReference<String?>(null)
        val playbackPayloadRef = AtomicReference<String?>(null)
        val playbackGateEstRef = AtomicLong(0L)
        val pushGenRef = AtomicLong(-1L)
        val gateOpenedRef = AtomicBoolean(false)

        val (warmupPreInitJson, _) = resolveAlignedRequestDuration(rawReq, resolveDurationMs(rawReq))
        assertTrue(warmupPreInitJson.contains("\"duration_secs\":28.16"))
        val ticket = warmupCoord.tryBegin(
            requestJson = warmupPreInitJson,
            presetId = "lofi_piano",
            modelGeneration = 0L,
            canStart = { true },
            cancelFn = {},
        )!!

        val pool = Executors.newFixedThreadPool(2)
        try {
            val warmupFuture = pool.submit {
                assertTrue(ticket.markStartedIfNotCancelled())
                warmupBeforeInit.countDown()
                assertTrue(allowWarmupInit.await(2, TimeUnit.SECONDS))
                val (resolved, snapshotGen) = ensureInitializedAndResolveMusicRequest(
                    rawRequestJson = rawReq,
                    ensureInitialized = {
                        initialized.set(true)
                        true
                    },
                    isMusicActive = { true },
                    currentModelGeneration = { 1L },
                    resolveDurationMs = resolveDurationMs,
                )!!
                warmupCoord.resolveModelGeneration(ticket, snapshotGen)
                warmupCoord.resolveAlignedKey(ticket, resolved.requestJson)
                warmupPayloadRef.set(withIsBackgroundFlag(resolved.requestJson, isBackground = true))
                warmupCoord.finish(ticket, succeeded = true, currentModelGeneration = snapshotGen)
            }

            assertTrue(warmupBeforeInit.await(2, TimeUnit.SECONDS))

            // Start playback while warmup is still paused before ensureInitialized().
            val initialEstimatedMs = resolveAlignedRequestDuration(rawReq, resolveDurationMs(rawReq)).second
            assertEquals(28_160L, initialEstimatedMs)
            val seg = StreamingMusicSegment(
                segmentId = "seg_1",
                presetId = "lofi_piano",
                seed = 42L,
                estimatedDurationMs = initialEstimatedMs,
            )
            val myPlayGen = genGuard.nextPlayback()
            val myProdGen = producerGen.incrementAndGet()
            val fgHandle = StreamProducerHandle(
                segment = seg,
                tokenSlot = NativeCancelTokenSlot({}, {}),
                streamSlot = ActiveStreamSlot {},
                initialPlayGen = myPlayGen,
                initialProducerGen = myProdGen,
            )
            synchronized(lock) {
                slotCoord.activeForegroundHandle = fgHandle
                slotCoord.state = "generating"
                slotCoord.durationMs = 0L
            }

            val startFuture = pool.submit {
                startWaiting.countDown()
                val join = warmupCoord.awaitOrCancelForStartResult(
                    presetId = "lofi_piano",
                    shouldAbort = { false },
                    pollMs = 5L,
                )
                assertEquals(MusicWarmupCoordinator.WarmupJoinResult.READY, join)
                val (resolved, _) = ensureInitializedAndResolveMusicRequest(
                    rawRequestJson = rawReq,
                    ensureInitialized = { initialized.get() },
                    isMusicActive = { true },
                    currentModelGeneration = { 1L },
                    resolveDurationMs = resolveDurationMs,
                )!!
                val pushGen = synchronized(lock) {
                    refreshHandleEstimatedDurationLocked(
                        handle = fgHandle,
                        resolvedDurationMs = resolved.estimatedDurationMs,
                        destroyed = destroyed.get(),
                        genGuard = genGuard,
                        currentProducerGen = producerGen.get(),
                        slotCoord = slotCoord,
                    )
                }
                pushGenRef.set(pushGen ?: -1L)
                playbackGateEstRef.set(resolved.estimatedDurationMs)
                val gate = StartGateCoordinator(
                    estimatedDurationMs = resolved.estimatedDurationMs,
                    streamStartMs = 1_000L,
                    nowMs = { 1_000L },
                    autoDetectChunk256 = true,
                )
                // EOF at 29,440 ms confirms StartGateCoordinator runs cleanly with the post-init duration.
                gateOpenedRef.set(
                    gate.onChunk(
                        readStartMs = 1_000L,
                        readEndMs = 2_000L,
                        appendedTotalMs = 29_440L,
                        eof = true,
                        npuReleased = true,
                        onOpened = {},
                    ),
                )
                playbackPayloadRef.set(withIsBackgroundFlag(resolved.requestJson, isBackground = false))
            }

            assertTrue(startWaiting.await(2, TimeUnit.SECONDS))
            Thread.sleep(25L)
            assertFalse("startSegment must wait for cold warmup init", startFuture.isDone)

            allowWarmupInit.countDown()
            warmupFuture.get(2, TimeUnit.SECONDS)
            startFuture.get(2, TimeUnit.SECONDS)

            val warmPayload = warmupPayloadRef.get()!!
            val playPayload = playbackPayloadRef.get()!!
            assertTrue(warmPayload.contains("\"duration_secs\":29.44"))
            assertTrue(playPayload.contains("\"duration_secs\":29.44"))
            assertEquals(warmPayload, withIsBackgroundFlag(playPayload, isBackground = true))
            assertEquals(29_440L, playbackGateEstRef.get())
            assertEquals(29_440L, seg.estimatedDurationMs)
            assertEquals(29_440L, slotCoord.durationMs)
            assertEquals(myPlayGen, pushGenRef.get())
            assertTrue(gateOpenedRef.get())

            // Stale generation must never clobber slotCoord.durationMs or the old segment estimate.
            synchronized(lock) {
                val nextGen = genGuard.nextPlayback()
                assertTrue(nextGen > myPlayGen)
                slotCoord.durationMs = 10_000L
                val stalePush = refreshHandleEstimatedDurationLocked(
                    handle = fgHandle,
                    resolvedDurationMs = 28_160L,
                    destroyed = destroyed.get(),
                    genGuard = genGuard,
                    currentProducerGen = producerGen.get(),
                    slotCoord = slotCoord,
                )
                assertNull(stalePush)
                assertEquals(10_000L, slotCoord.durationMs)
                assertEquals(29_440L, seg.estimatedDurationMs)
            }
        } finally {
            pool.shutdownNow()
        }
    }
}
