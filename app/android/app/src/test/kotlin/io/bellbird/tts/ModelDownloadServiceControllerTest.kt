package io.bellbird.tts

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.util.Collections
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit

class ModelDownloadServiceControllerTest {

    @Test
    fun fastStopDuringStartingDefersStopUntilOnStartCommandPromotes() {
        var nowMs = 0L
        var launchCount = 0
        val controller = ModelDownloadService.Controller(clockMs = { nowMs })

        val token = controller.start("voxcpm2.qtts", launchForegroundService = { launchCount++ })
        assertEquals(1, launchCount)
        assertEquals(ModelDownloadService.LifecycleState.STARTING, controller.lifecycleForTest())

        assertNull(controller.updateProgress(token, "voxcpm2.qtts", 0.42, "downloading"))

        assertFalse(controller.stop(token))
        assertEquals(ModelDownloadService.LifecycleState.STARTING, controller.lifecycleForTest())

        val snap = controller.prepareStartCommand(instanceId = 1L, "voxcpm2.qtts", 0, "downloading")
        assertEquals(ModelDownloadService.LifecycleState.STARTING, controller.lifecycleForTest())
        assertEquals("voxcpm2.qtts", snap.fileName)
        assertEquals(42, snap.progressPct)
        assertEquals("downloading", snap.state)

        val result = controller.onForegroundPromoted(instanceId = 1L, snap)
        assertTrue(result.shouldStopImmediately)
        assertNull(result.catchUpSnapshot)
        assertEquals(ModelDownloadService.LifecycleState.IDLE, controller.lifecycleForTest())
    }

    @Test
    fun stopDuringStartForegroundPromotionStopsImmediatelyAfterPromotion() {
        val controller = ModelDownloadService.Controller(clockMs = { 0L })

        val token = controller.start("big.bbpack", launchForegroundService = {})
        val snap = controller.prepareStartCommand(instanceId = 10L, "big.bbpack", 0, "downloading")
        assertEquals(ModelDownloadService.LifecycleState.STARTING, controller.lifecycleForTest())

        assertFalse(controller.stop(token))
        assertEquals(ModelDownloadService.LifecycleState.STARTING, controller.lifecycleForTest())

        val result = controller.onForegroundPromoted(instanceId = 10L, snap)
        assertTrue(result.shouldStopImmediately)
        assertEquals(ModelDownloadService.LifecycleState.IDLE, controller.lifecycleForTest())
        assertEquals(0L, controller.activeInstanceIdForTest())
    }

    @Test
    fun staleInstanceDestroyDoesNotClearNewerSession() {
        val controller = ModelDownloadService.Controller(clockMs = { 100L })

        val t1 = controller.start("a.qtts", launchForegroundService = {})
        val snap1 = controller.prepareStartCommand(instanceId = 1L, "a.qtts", 0, "downloading")
        assertFalse(controller.onForegroundPromoted(instanceId = 1L, snap1).shouldStopImmediately)
        assertEquals(ModelDownloadService.LifecycleState.FOREGROUND, controller.lifecycleForTest())
        assertTrue(controller.stop(t1))

        val t2 = controller.start("b.qtts", launchForegroundService = {})
        assertNotEquals(t1, t2)
        val snap2 = controller.prepareStartCommand(instanceId = 2L, "b.qtts", 0, "downloading")
        assertFalse(controller.onForegroundPromoted(instanceId = 2L, snap2).shouldStopImmediately)
        assertEquals(2L, controller.activeInstanceIdForTest())

        assertFalse(controller.onTimeoutOrDestroy(instanceId = 1L))
        assertEquals(ModelDownloadService.LifecycleState.FOREGROUND, controller.lifecycleForTest())
        assertEquals(2L, controller.activeInstanceIdForTest())
        assertTrue(controller.isTokenActive(t2))

        assertTrue(controller.onTimeoutOrDestroy(instanceId = 2L))
        assertEquals(ModelDownloadService.LifecycleState.IDLE, controller.lifecycleForTest())
        assertFalse(controller.isTokenActive(t2))
    }

    @Test
    fun delayedOnStartCommandUsesLatestSnapshotAndStaleTokenIsIgnored() {
        var nowMs = 100L
        var launchCount = 0
        val immediateNotifications = mutableListOf<ModelDownloadService.Snapshot>()
        val controller = ModelDownloadService.Controller(clockMs = { nowMs })

        val t1 = controller.start("a.qtts", launchForegroundService = { launchCount++ })
        assertNull(controller.updateProgress(t1, "a.qtts", 0.65, "verifying"))
        assertFalse(controller.stop(t1))

        val t2 = controller.start(
            "b.qtts",
            launchForegroundService = { launchCount++ },
            notifyImmediate = { _, snap -> immediateNotifications.add(snap) },
        )
        assertNotEquals(t1, t2)
        assertEquals(1, launchCount)
        assertTrue(immediateNotifications.isEmpty())

        assertNull(controller.updateProgress(t1, "a.qtts", 0.99, "initializing"))
        assertFalse(controller.stop(t1))

        assertNull(controller.updateProgress(t2, "b.qtts", 0.78, "extracting"))
        val snap = controller.prepareStartCommand(instanceId = 5L, "a.qtts", 0, "downloading")
        val promoted = controller.onForegroundPromoted(instanceId = 5L, snap)
        assertFalse(promoted.shouldStopImmediately)
        assertNull(promoted.catchUpSnapshot)
        assertEquals("b.qtts", snap.fileName)
        assertEquals(78, snap.progressPct)
        assertEquals("extracting", snap.state)
        assertEquals(ModelDownloadService.LifecycleState.FOREGROUND, controller.lifecycleForTest())

        nowMs += 100L
        assertNull(controller.updateProgress(t2, "b.qtts", 0.80, "extracting"))
        val initSnap = controller.updateProgress(t2, "b.qtts", 1.0, "initializing")
        assertNotNull(initSnap)
        assertEquals("initializing", initSnap!!.state)
        assertEquals(100, initSnap.progressPct)
        assertEquals("b.qtts", initSnap.fileName)

        assertTrue(controller.stop(t2))
        assertEquals(ModelDownloadService.LifecycleState.IDLE, controller.lifecycleForTest())
    }

    @Test
    fun startLaunchAndForegroundFailuresRollBackCleanlyToIdle() {
        val controller = ModelDownloadService.Controller(clockMs = { 0L })

        var threw = false
        try {
            controller.start(
                "fail.qtts",
                launchForegroundService = { throw IllegalStateException("background start blocked") },
            )
        } catch (_: IllegalStateException) {
            threw = true
        }
        assertTrue(threw)
        assertEquals(ModelDownloadService.LifecycleState.IDLE, controller.lifecycleForTest())

        val t = controller.start("fgfail.qtts", launchForegroundService = {})
        controller.prepareStartCommand(instanceId = 9L, "fgfail.qtts", 0, "downloading")
        controller.onForegroundFailed(instanceId = 9L)
        assertEquals(ModelDownloadService.LifecycleState.IDLE, controller.lifecycleForTest())
        assertFalse(controller.isTokenActive(t))
        assertFalse(controller.stop(t))
    }

    @Test
    fun concurrentStopAAndStartBSerializeStopServiceBeforeStartForegroundService() {
        val controller = ModelDownloadService.Controller(clockMs = { 0L })
        val ops = Collections.synchronizedList(mutableListOf<String>())
        val stopEnteredCancel = CountDownLatch(1)
        val allowStopFinish = CountDownLatch(1)
        val startBFinished = CountDownLatch(1)

        val tA = controller.start("a.qtts", launchForegroundService = { ops.add("startFgs:A") })
        val snapA = controller.prepareStartCommand(instanceId = 1L, "a.qtts", 0, "downloading")
        assertFalse(controller.onForegroundPromoted(instanceId = 1L, snapA).shouldStopImmediately)

        val exec = Executors.newFixedThreadPool(2)
        try {
            val stopFuture = exec.submit<Boolean> {
                controller.stop(
                    token = tA,
                    cancelNotification = {
                        ops.add("cancel:A")
                        stopEnteredCancel.countDown()
                        allowStopFinish.await(5, TimeUnit.SECONDS)
                    },
                    stopService = {
                        ops.add("stopService:A")
                    },
                )
            }
            assertTrue(stopEnteredCancel.await(5, TimeUnit.SECONDS))

            val startBFuture = exec.submit<Long> {
                controller.start(
                    fileName = "b.qtts",
                    launchForegroundService = {
                        ops.add("startFgs:B")
                    },
                ).also { startBFinished.countDown() }
            }
            // Request B MUST block on opLock until Request A completes stopService:A.
            assertFalse(startBFinished.await(100, TimeUnit.MILLISECONDS))

            allowStopFinish.countDown()
            assertTrue(stopFuture.get(5, TimeUnit.SECONDS))
            val tB = startBFuture.get(5, TimeUnit.SECONDS)
            assertTrue(tB > tA)
            assertEquals(
                listOf("startFgs:A", "cancel:A", "stopService:A", "startFgs:B"),
                ops,
            )
            assertTrue(controller.isTokenActive(tB))
        } finally {
            allowStopFinish.countDown()
            exec.shutdownNow()
        }
    }

    @Test
    fun updatesDuringStartForegroundPromotionReturnCatchUpSnapshot() {
        var nowMs = 0L
        val controller = ModelDownloadService.Controller(clockMs = { nowMs })

        val token = controller.start("model.bbpack", launchForegroundService = {})
        val rendered = controller.prepareStartCommand(instanceId = 7L, "model.bbpack", 0, "downloading")
        assertEquals(ModelDownloadService.Snapshot("model.bbpack", 0, "downloading"), rendered)

        // Stage advances while startForeground() is still executing.
        assertNull(controller.updateProgress(token, "model.bbpack", 0.0, "verifying"))
        assertNull(controller.updateProgress(token, "model.bbpack", 1.0, "initializing"))

        // Promotion must emit catchUpSnapshot with the latest stage (initializing 100%).
        val result = controller.onForegroundPromoted(instanceId = 7L, rendered)
        assertFalse(result.shouldStopImmediately)
        assertEquals(token, result.token)
        assertEquals(
            ModelDownloadService.Snapshot("model.bbpack", 100, "initializing"),
            result.catchUpSnapshot,
        )

        // Same stage/pct right after catch-up is throttled (no duplicate notification).
        nowMs += 50L
        assertNull(controller.updateProgress(token, "model.bbpack", 1.0, "initializing"))

        // Once stopped, postIfActive drops any delayed catch-up notify.
        assertTrue(controller.stop(token))
        var notifiedAfterStop = false
        controller.updateProgress(token, "model.bbpack", 1.0, "initializing") { notifiedAfterStop = true }
        assertFalse(notifiedAfterStop)
    }

    @Test
    fun concurrentCatchUpVerifyingAndInitializingDeliverInMonotonicOrder() {
        val controller = ModelDownloadService.Controller(clockMs = { 0L })
        val delivered = Collections.synchronizedList(mutableListOf<String>())
        val enteredVerifyingNotify = CountDownLatch(1)
        val allowVerifyingFinish = CountDownLatch(1)
        val initFinished = CountDownLatch(1)

        val token = controller.start("model.bbpack", launchForegroundService = {})
        val rendered = controller.prepareStartCommand(instanceId = 12L, "model.bbpack", 0, "downloading")
        delivered.add(rendered.state)

        // Stage advances to verifying before promotion finishes.
        assertNull(controller.updateProgress(token, "model.bbpack", 0.0, "verifying"))

        val exec = Executors.newFixedThreadPool(2)
        try {
            val promoteFuture = exec.submit<ModelDownloadService.PromotionResult> {
                controller.onForegroundPromoted(instanceId = 12L, rendered) { snap ->
                    enteredVerifyingNotify.countDown()
                    allowVerifyingFinish.await(5, TimeUnit.SECONDS)
                    delivered.add(snap.state)
                }
            }
            assertTrue(enteredVerifyingNotify.await(5, TimeUnit.SECONDS))

            // Concurrent initializing update MUST wait on opLock until verifying catch-up delivers,
            // guaranteeing strict monotonic order: downloading -> verifying -> initializing.
            val initFuture = exec.submit {
                controller.updateProgress(token, "model.bbpack", 1.0, "initializing") { snap ->
                    delivered.add(snap.state)
                }
                initFinished.countDown()
            }
            assertFalse(initFinished.await(100, TimeUnit.MILLISECONDS))

            allowVerifyingFinish.countDown()
            assertFalse(promoteFuture.get(5, TimeUnit.SECONDS).shouldStopImmediately)
            initFuture.get(5, TimeUnit.SECONDS)
            assertEquals(listOf("downloading", "verifying", "initializing"), delivered)
        } finally {
            allowVerifyingFinish.countDown()
            exec.shutdownNow()
        }
    }

    @Test
    fun controllerSupportsCopyingStageForLocalImport() {
        var nowMs = 0L
        val controller = ModelDownloadService.Controller(clockMs = { nowMs })

        val token = controller.start(
            fileName = "",
            initialState = "copying",
            launchForegroundService = {},
        )
        val initial = controller.prepareStartCommand(instanceId = 20L, "", 0, "copying")
        assertEquals("copying", initial.state)
        assertEquals(0, initial.progressPct)
        assertFalse(controller.onForegroundPromoted(instanceId = 20L, initial).shouldStopImmediately)

        // Advance past throttle window to emit copying progress.
        nowMs += ModelDownloadService.UPDATE_THROTTLE_MS
        val copyMid = controller.updateProgress(token, "", 0.45, "copying")
        assertNotNull(copyMid)
        assertEquals("copying", copyMid!!.state)
        assertEquals(45, copyMid.progressPct)

        // Stage change to verifying/extracting/initializing bypasses throttle immediately.
        val verifying = controller.updateProgress(token, "", 0.0, "verifying")
        assertNotNull(verifying)
        assertEquals("verifying", verifying!!.state)

        val extracting = controller.updateProgress(token, "", 0.72, "extracting")
        assertNotNull(extracting)
        assertEquals("extracting", extracting!!.state)
        assertEquals(72, extracting.progressPct)

        val initSnap = controller.updateProgress(token, "", 1.0, "initializing")
        assertNotNull(initSnap)
        assertEquals("initializing", initSnap!!.state)
        assertEquals(100, initSnap.progressPct)

        assertTrue(controller.stop(token))
        assertEquals(ModelDownloadService.LifecycleState.IDLE, controller.lifecycleForTest())
    }

    @Test
    fun notificationBuilderFallsBackCleanlyWhenChannelOrPrimaryThrows() {
        val errors = mutableListOf<Throwable>()
        var primaryCalled = false
        var fallbackCalled = false

        // Channel returning false aborts notification prep without calling primary or fallback.
        val nullOnChannelFalse = ModelDownloadService.buildNotificationWithFallback(
            ensureChannel = { false },
            buildPrimary = {
                primaryCalled = true
                "primary"
            },
            buildFallback = {
                fallbackCalled = true
                "fallback"
            },
            onError = { errors.add(it) },
        )
        assertNull(nullOnChannelFalse)
        assertFalse(primaryCalled)
        assertFalse(fallbackCalled)
        assertEquals(0, errors.size)

        // Channel throwing aborts notification prep without calling primary or fallback.
        val nullOnChannelError = ModelDownloadService.buildNotificationWithFallback(
            ensureChannel = { throw SecurityException("channel blocked") },
            buildPrimary = {
                primaryCalled = true
                "primary"
            },
            buildFallback = {
                fallbackCalled = true
                "fallback"
            },
            onError = { errors.add(it) },
        )
        assertNull(nullOnChannelError)
        assertFalse(primaryCalled)
        assertFalse(fallbackCalled)
        assertEquals(1, errors.size)

        // Valid channel + primary failure returns minimal fallback without throwing.
        val fallbackOnPrimaryError = ModelDownloadService.buildNotificationWithFallback(
            ensureChannel = { true },
            buildPrimary = { throw IllegalStateException("pending intent failed") },
            buildFallback = { "fallback" },
            onError = { errors.add(it) },
        )
        assertEquals("fallback", fallbackOnPrimaryError)
        assertEquals(2, errors.size)

        // Valid channel + both primary and fallback failing returns null cleanly.
        val nullOnBothBuildersFailed = ModelDownloadService.buildNotificationWithFallback(
            ensureChannel = { true },
            buildPrimary = { throw RuntimeException("primary err") },
            buildFallback = { throw RuntimeException("fallback err") },
            onError = { errors.add(it) },
        )
        assertNull(nullOnBothBuildersFailed)
        assertEquals(4, errors.size)

        // Valid channel + healthy primary returns primary.
        val primaryOk = ModelDownloadService.buildNotificationWithFallback(
            ensureChannel = { true },
            buildPrimary = { "primary" },
            buildFallback = { "fallback" },
            onError = { errors.add(it) },
        )
        assertEquals("primary", primaryOk)
        assertEquals(4, errors.size)
    }

    @Test
    fun launchForegroundWithChannelCheckAbortsBeforeStartServiceAndRollsBackController() {
        val controller = ModelDownloadService.Controller(clockMs = { 0L })
        var startCalls = 0

        val rejectedOnFalse = runCatching {
            controller.start(
                fileName = "model.bbpack",
                launchForegroundService = {
                    ModelDownloadService.launchForegroundWithChannelCheck(
                        ensureChannel = { false },
                        startService = { startCalls++ },
                    )
                },
            )
        }
        assertTrue(rejectedOnFalse.isFailure)
        assertEquals(0, startCalls)
        assertEquals(ModelDownloadService.LifecycleState.IDLE, controller.lifecycleForTest())

        val rejectedOnThrow = runCatching {
            controller.start(
                fileName = "model.bbpack",
                launchForegroundService = {
                    ModelDownloadService.launchForegroundWithChannelCheck(
                        ensureChannel = { throw SecurityException("channel blocked") },
                        startService = { startCalls++ },
                    )
                },
            )
        }
        assertTrue(rejectedOnThrow.exceptionOrNull() is SecurityException)
        assertEquals(0, startCalls)
        assertEquals(ModelDownloadService.LifecycleState.IDLE, controller.lifecycleForTest())

        val token = controller.start(
            fileName = "model.bbpack",
            launchForegroundService = {
                ModelDownloadService.launchForegroundWithChannelCheck(
                    ensureChannel = { true },
                    startService = { startCalls++ },
                )
            },
        )
        assertTrue(token > 0L)
        assertEquals(1, startCalls)
        assertEquals(ModelDownloadService.LifecycleState.STARTING, controller.lifecycleForTest())
    }
}
