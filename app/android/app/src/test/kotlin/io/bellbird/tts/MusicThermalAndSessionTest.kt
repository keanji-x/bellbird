package io.bellbird.tts

import io.bellbird.tts.music.MusicGenerationGuard
import io.bellbird.tts.music.MusicMediaCallback
import io.bellbird.tts.music.MusicMediaHost
import io.bellbird.tts.music.MusicNowPlayingSnapshot
import io.bellbird.tts.music.MusicPrebufferThermalGate
import io.bellbird.tts.music.MusicServiceDispatchAction
import io.bellbird.tts.music.MusicServiceLifecyclePolicy
import io.bellbird.tts.music.MusicServiceReconcileAction
import io.bellbird.tts.music.MusicServiceSnapshotPolicy
import io.bellbird.tts.music.MusicServiceStartAction
import io.bellbird.tts.music.MusicThermalPolicy
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class MusicThermalAndSessionTest {
    @After
    fun tearDown() {
        MusicMediaHost.clearForTest()
    }

    @Test
    fun thermalPolicyCoversAllBoundariesIncludingNegativeAndOverflow() {
        val cases = listOf(
            Int.MIN_VALUE to MusicThermalPolicy.NORMAL,
            -1 to MusicThermalPolicy.NORMAL,
            0 to MusicThermalPolicy.NORMAL,
            1 to MusicThermalPolicy.NORMAL,
            2 to MusicThermalPolicy.MODERATE,
            3 to MusicThermalPolicy.SEVERE,
            4 to MusicThermalPolicy.CRITICAL,
            5 to MusicThermalPolicy.CRITICAL,
            Int.MAX_VALUE to MusicThermalPolicy.CRITICAL,
        )
        for ((status, expected) in cases) {
            val actual = MusicThermalPolicy.fromStatus(status)
            assertEquals("status=$status", expected, actual)
        }

        assertEquals("normal", MusicThermalPolicy.NORMAL.levelName)
        assertEquals(0.30, MusicThermalPolicy.NORMAL.prebufferTriggerRatio, 1e-9)
        assertEquals(0L, MusicThermalPolicy.NORMAL.prebufferCooldownMs)
        assertTrue(MusicThermalPolicy.NORMAL.allowPrebuffer)
        assertFalse(MusicThermalPolicy.NORMAL.perfDegraded)

        assertEquals("moderate", MusicThermalPolicy.MODERATE.levelName)
        assertEquals(0.30, MusicThermalPolicy.MODERATE.prebufferTriggerRatio, 1e-9)
        assertEquals(0L, MusicThermalPolicy.MODERATE.prebufferCooldownMs)
        assertTrue(MusicThermalPolicy.MODERATE.allowPrebuffer)
        assertFalse(MusicThermalPolicy.MODERATE.perfDegraded)

        assertEquals("severe", MusicThermalPolicy.SEVERE.levelName)
        assertEquals(0.70, MusicThermalPolicy.SEVERE.prebufferTriggerRatio, 1e-9)
        assertEquals(6_000L, MusicThermalPolicy.SEVERE.prebufferCooldownMs)
        assertTrue(MusicThermalPolicy.SEVERE.allowPrebuffer)
        assertTrue(MusicThermalPolicy.SEVERE.perfDegraded)

        assertEquals("critical", MusicThermalPolicy.CRITICAL.levelName)
        assertEquals(1.0, MusicThermalPolicy.CRITICAL.prebufferTriggerRatio, 1e-9)
        assertEquals(10_000L, MusicThermalPolicy.CRITICAL.prebufferCooldownMs)
        assertFalse(MusicThermalPolicy.CRITICAL.allowPrebuffer)
        assertTrue(MusicThermalPolicy.CRITICAL.perfDegraded)
    }

    @Test
    fun prebufferThermalGateBlocksCriticalAndWakesCooldownImmediatelyOnCancel() {
        val gate = MusicPrebufferThermalGate(MusicThermalPolicy.STATUS_NONE)
        assertTrue(gate.canStartPrebuffer())
        assertTrue(gate.awaitCooldown { false })

        // Critical immediately rejects prebuffer without waiting.
        gate.updateStatus(MusicThermalPolicy.STATUS_CRITICAL)
        assertFalse(gate.canStartPrebuffer())
        assertFalse(gate.awaitCooldown { false })

        // Severe cooldown wakes immediately when cancelled / wakeAll is triggered.
        gate.updateStatus(MusicThermalPolicy.STATUS_SEVERE)
        assertTrue(gate.canStartPrebuffer())
        val cancelled = AtomicBoolean(false)
        val started = CountDownLatch(1)
        val finished = CountDownLatch(1)
        var result = true
        val worker = Thread {
            started.countDown()
            result = gate.awaitCooldown { cancelled.get() }
            finished.countDown()
        }
        worker.start()
        assertTrue(started.await(1, TimeUnit.SECONDS))
        Thread.sleep(30L)
        val t0 = System.nanoTime()
        cancelled.set(true)
        gate.wakeAll()
        assertTrue(finished.await(1, TimeUnit.SECONDS))
        val elapsedMs = (System.nanoTime() - t0) / 1_000_000L
        assertFalse(result)
        assertTrue("expected immediate wakeup, took ${elapsedMs}ms", elapsedMs < 500L)

        // Transitioning from severe -> critical mid-cooldown aborts prebuffer immediately.
        gate.updateStatus(MusicThermalPolicy.STATUS_SEVERE)
        val modStarted = CountDownLatch(1)
        val modDone = CountDownLatch(1)
        var modResult = true
        Thread {
            modStarted.countDown()
            modResult = gate.awaitCooldown { false }
            modDone.countDown()
        }.start()
        assertTrue(modStarted.await(1, TimeUnit.SECONDS))
        Thread.sleep(30L)
        gate.updateStatus(MusicThermalPolicy.STATUS_CRITICAL)
        assertTrue(modDone.await(1, TimeUnit.SECONDS))
        assertFalse(modResult)
    }

    @Test
    fun mediaHostDispatchesCallbacksAndGuardsIdentityUnregister() {
        val eventsA = mutableListOf<String>()
        val eventsB = mutableListOf<String>()
        val cbA = object : MusicMediaCallback {
            override fun onRemotePlay() { eventsA.add("play") }
            override fun onRemotePause() { eventsA.add("pause") }
            override fun onRemoteSkipNext() { eventsA.add("skip") }
            override fun onRemoteStop() { eventsA.add("stop") }
        }
        val cbB = object : MusicMediaCallback {
            override fun onRemotePlay() { eventsB.add("play") }
            override fun onRemotePause() { eventsB.add("pause") }
            override fun onRemoteSkipNext() { eventsB.add("skip") }
            override fun onRemoteStop() { eventsB.add("stop") }
        }

        // Unregistered returns false cleanly.
        assertFalse(MusicMediaHost.dispatchPlay())

        MusicMediaHost.register(cbA)
        assertTrue(MusicMediaHost.dispatchPlay())
        assertTrue(MusicMediaHost.dispatchPause())
        assertTrue(MusicMediaHost.dispatchSkipNext())
        assertTrue(MusicMediaHost.dispatchStop())
        assertEquals(listOf("play", "pause", "skip", "stop"), eventsA)

        // Registering cbB replaces cbA; late unregister of cbA MUST NOT clear cbB.
        MusicMediaHost.register(cbB)
        MusicMediaHost.unregister(cbA)
        assertTrue(MusicMediaHost.dispatchSkipNext())
        assertEquals(listOf("skip"), eventsB)

        MusicMediaHost.unregister(cbB)
        assertFalse(MusicMediaHost.dispatchPause())

        val snap = MusicNowPlayingSnapshot(title = "Rainy Jazz", subtitle = "Bellbird", state = "playing")
        MusicMediaHost.updateSnapshot(snap)
        assertTrue(MusicMediaHost.currentSnapshot().isActive)
        assertEquals("Rainy Jazz", MusicMediaHost.currentSnapshot().title)
        assertFalse(MusicNowPlayingSnapshot(state = "idle").isActive)
        assertFalse(MusicNowPlayingSnapshot(state = "error").isActive)
        assertTrue(MusicNowPlayingSnapshot(state = "paused").isActive)
        assertTrue(MusicNowPlayingSnapshot(state = "generating").isActive)
    }

    @Test
    fun serviceSnapshotPolicyKeepsBufferingDuringBackgroundJobOrStagedNextAndGuardsStaleGen() {
        val buffering = MusicServiceSnapshotPolicy.resolve(
            title = "lofi_piano",
            playerState = "idle",
            hasStagedNext = false,
            positionMs = 30_000L,
            durationMs = 30_000L,
            backgroundJobActive = true,
        )
        assertEquals("generating", buffering.state)
        assertTrue(buffering.isActive)

        val readyNext = MusicServiceSnapshotPolicy.resolve(
            title = "lofi_piano",
            playerState = "idle",
            hasStagedNext = true,
            positionMs = 30_000L,
            durationMs = 30_000L,
            backgroundJobActive = false,
        )
        assertEquals("generating", readyNext.state)
        assertTrue(readyNext.isActive)

        val stopped = MusicServiceSnapshotPolicy.resolve(
            title = "lofi_piano",
            playerState = "idle",
            hasStagedNext = false,
            positionMs = 0L,
            durationMs = 0L,
            backgroundJobActive = false,
        )
        assertEquals("idle", stopped.state)
        assertFalse(stopped.isActive)

        // P2-2: Stale playback generation is rejected after stop()/invalidateAll().
        val guard = MusicGenerationGuard()
        val activeGen = guard.nextPlayback()
        assertTrue(MusicServiceSnapshotPolicy.shouldApplySync(activeGen, guard.currentPlayback(), false))
        guard.invalidateAll()
        assertFalse(MusicServiceSnapshotPolicy.shouldApplySync(activeGen, guard.currentPlayback(), false))
        assertFalse(MusicServiceSnapshotPolicy.shouldApplySync(guard.currentPlayback(), guard.currentPlayback(), true))
    }

    @Test
    fun promoteForegroundOrTeardownReleasesResourcesOnFailure() {
        // P2-1: startForeground exception must trigger immediate teardown.
        var tornDown = false
        val ok = MusicServiceSnapshotPolicy.promoteForegroundOrTeardown(
            promote = { throw SecurityException("FGS blocked") },
            teardown = { tornDown = true },
        )
        assertFalse(ok)
        assertTrue(tornDown)

        var okTornDown = false
        assertTrue(
            MusicServiceSnapshotPolicy.promoteForegroundOrTeardown(
                promote = {},
                teardown = { okTornDown = true },
            ),
        )
        assertFalse(okTornDown)
    }

    @Test
    fun stopWithForegroundContractPromotesBeforeStopOnlyWhenNeeded() {
        // Unpromoted service must call startForeground() strictly BEFORE stopForeground()/stopSelf().
        val order = mutableListOf<String>()
        val promoted = MusicServiceSnapshotPolicy.stopWithForegroundContract(
            alreadyPromoted = false,
            promoteMinimal = { order.add("promote") },
            stopAndSelf = { order.add("stop") },
        )
        assertTrue(promoted)
        assertEquals(listOf("promote", "stop"), order)

        // Already-promoted service must skip minimal promotion and go straight to stop.
        val alreadyOrder = mutableListOf<String>()
        val alreadyResult = MusicServiceSnapshotPolicy.stopWithForegroundContract(
            alreadyPromoted = true,
            promoteMinimal = { alreadyOrder.add("promote") },
            stopAndSelf = { alreadyOrder.add("stop") },
        )
        assertTrue(alreadyResult)
        assertEquals(listOf("stop"), alreadyOrder)

        // Promotion exception must still stop cleanly without rethrowing.
        val failOrder = mutableListOf<String>()
        val failResult = MusicServiceSnapshotPolicy.stopWithForegroundContract(
            alreadyPromoted = false,
            promoteMinimal = {
                failOrder.add("promote_throw")
                throw SecurityException("FGS blocked")
            },
            stopAndSelf = { failOrder.add("stop") },
        )
        assertFalse(failResult)
        assertEquals(listOf("promote_throw", "stop"), failOrder)
    }

    @Test
    fun criticalThermalEscalationEmitsCancellationReceiptForPrebuffer() {
        // P1-6: Simulate cooldown aborted by critical thermal status.
        val gate = MusicPrebufferThermalGate(MusicThermalPolicy.STATUS_SEVERE)
        val cancelled = AtomicBoolean(false)
        val done = CountDownLatch(1)
        var emittedCancelled = false
        Thread {
            val proceed = gate.awaitCooldown { cancelled.get() }
            if (!proceed && !gate.currentAdvice().allowPrebuffer) {
                emittedCancelled = true
            }
            done.countDown()
        }.start()
        Thread.sleep(30L)
        gate.updateStatus(MusicThermalPolicy.STATUS_CRITICAL)
        assertTrue(done.await(1, TimeUnit.SECONDS))
        assertTrue(emittedCancelled)
        assertEquals("critical", gate.currentAdvice().levelName)
        // P1-7: Remote skip_next always delegates to Flutter with remoteHandled=false.
        var delegatedAction = ""
        var delegatedHandled = true
        var delegatedSync = false
        MusicServiceSnapshotPolicy.delegateRemoteSkipNext { action, handled, sync ->
            delegatedAction = action
            delegatedHandled = handled
            delegatedSync = sync
        }
        assertEquals("skip_next", delegatedAction)
        assertFalse(delegatedHandled)
        assertTrue(delegatedSync)
    }

    @Test
    fun r2GenerationGuardBlocksStaleWorkerEventAndServiceUpdateAfterStop() {
        val guard = MusicGenerationGuard()
        val myPlayGen = guard.nextPlayback()
        var emittedEvent = false
        var syncedService = false

        // Simulate stop() arriving before queued worker idle event / service sync executes.
        guard.invalidateAll()
        assertFalse(
            MusicServiceSnapshotPolicy.dispatchIfCurrent(
                capturedPlaybackGen = myPlayGen,
                currentPlaybackGen = guard.currentPlayback(),
                destroyed = false,
            ) { emittedEvent = true },
        )
        assertFalse(
            MusicServiceSnapshotPolicy.dispatchIfCurrent(
                capturedPlaybackGen = myPlayGen,
                currentPlaybackGen = guard.currentPlayback(),
                destroyed = false,
            ) { syncedService = true },
        )
        assertFalse(emittedEvent)
        assertFalse(syncedService)

        // Matching current generation dispatches normally.
        val liveGen = guard.nextPlayback()
        assertTrue(
            MusicServiceSnapshotPolicy.dispatchIfCurrent(
                capturedPlaybackGen = liveGen,
                currentPlaybackGen = guard.currentPlayback(),
                destroyed = false,
            ) { emittedEvent = true },
        )
        assertTrue(emittedEvent)
    }

    @Test
    fun r2BufferingPausedKeepsPausedSnapshotUntilResume() {
        val pausedWaiting = MusicServiceSnapshotPolicy.resolve(
            title = "lofi_piano",
            playerState = "idle",
            hasStagedNext = false,
            positionMs = 30_000L,
            durationMs = 30_000L,
            bufferingPaused = true,
            backgroundJobActive = true,
        )
        assertEquals("paused", pausedWaiting.state)
        assertTrue(pausedWaiting.isActive)

        val pausedReady = MusicServiceSnapshotPolicy.resolve(
            title = "lofi_piano",
            playerState = "idle",
            hasStagedNext = true,
            positionMs = 30_000L,
            durationMs = 30_000L,
            bufferingPaused = true,
            backgroundJobActive = false,
        )
        assertEquals("paused", pausedReady.state)
        assertTrue(pausedReady.isActive)

        val resumed = MusicServiceSnapshotPolicy.resolve(
            title = "lofi_piano",
            playerState = "idle",
            hasStagedNext = false,
            positionMs = 30_000L,
            durationMs = 30_000L,
            bufferingPaused = false,
            backgroundJobActive = true,
        )
        assertEquals("generating", resumed.state)
    }

    @Test
    fun r3StalePollerAndPlaybackTickEmitNothingAfterStopAndNewGen() {
        val guard = MusicGenerationGuard()
        val oldPlayGen = guard.nextPlayback()
        guard.invalidateAll()
        val newPlayGen = guard.nextPlayback()

        var pollerEvents = 0
        var loopEvents = 0
        var serviceUpdates = 0

        // Stale progress poller & playback loop tick from oldPlayGen after stop + newPlayGen.
        assertFalse(
            MusicServiceSnapshotPolicy.dispatchIfCurrent(oldPlayGen, guard.currentPlayback(), false) {
                pollerEvents++
            },
        )
        assertFalse(
            MusicServiceSnapshotPolicy.dispatchIfCurrent(oldPlayGen, guard.currentPlayback(), false) {
                loopEvents++
                serviceUpdates++
            },
        )
        assertEquals(0, pollerEvents)
        assertEquals(0, loopEvents)
        assertEquals(0, serviceUpdates)

        // Active newPlayGen still dispatches cleanly.
        assertTrue(
            MusicServiceSnapshotPolicy.dispatchIfCurrent(newPlayGen, guard.currentPlayback(), false) {
                loopEvents++
            },
        )
        assertEquals(1, loopEvents)
    }

    @Test
    fun r4HandoffKeepsBufferingAndUnifiedResumeClearsBufferingPaused() {
        val handoff = MusicServiceSnapshotPolicy.resolve(
            title = "lofi_piano",
            playerState = "idle",
            hasStagedNext = false,
            positionMs = 30_000L,
            durationMs = 30_000L,
            bufferingPaused = false,
            launchingNext = true,
            backgroundJobActive = false,
        )
        assertEquals("generating", handoff.state)
        assertTrue(handoff.isActive)

        val finished = MusicServiceSnapshotPolicy.resolve(
            title = "lofi_piano",
            playerState = "idle",
            hasStagedNext = false,
            positionMs = 0L,
            durationMs = 0L,
            bufferingPaused = false,
            launchingNext = false,
            backgroundJobActive = false,
        )
        assertEquals("idle", finished.state)
        assertFalse(finished.isActive)

        val resumedWait = MusicServiceSnapshotPolicy.resolve(
            title = "lofi_piano",
            playerState = "idle",
            hasStagedNext = false,
            positionMs = 30_000L,
            durationMs = 30_000L,
            bufferingPaused = false,
            backgroundJobActive = true,
        )
        assertEquals("generating", resumedWait.state)
        assertTrue(resumedWait.isActive)
    }

    @Test
    fun batteryTemperatureSoftLandingScalesNpuWithoutStallingPrebuffer() {
        val batteryCases = listOf(
            -1 to MusicThermalPolicy.STATUS_NONE,
            0 to MusicThermalPolicy.STATUS_NONE,
            354 to MusicThermalPolicy.STATUS_NONE,
            355 to MusicThermalPolicy.STATUS_LIGHT,
            379 to MusicThermalPolicy.STATUS_LIGHT,
            380 to MusicThermalPolicy.STATUS_MODERATE,
            409 to MusicThermalPolicy.STATUS_MODERATE,
            410 to MusicThermalPolicy.STATUS_SEVERE,
            439 to MusicThermalPolicy.STATUS_SEVERE,
            440 to MusicThermalPolicy.STATUS_CRITICAL,
            500 to MusicThermalPolicy.STATUS_CRITICAL,
        )
        for ((tenthsC, expected) in batteryCases) {
            assertEquals("tenthsC=$tenthsC", expected, MusicThermalPolicy.batteryTenthsCToThermalLevel(tenthsC))
        }

        // Combined native NPU level takes max(osStatus, batteryLevel).
        assertEquals(0, MusicThermalPolicy.effectiveThermalLevel(0, 354))
        assertEquals(1, MusicThermalPolicy.effectiveThermalLevel(0, 355))
        assertEquals(2, MusicThermalPolicy.effectiveThermalLevel(0, 380))
        assertEquals(3, MusicThermalPolicy.effectiveThermalLevel(0, 410))
        assertEquals(4, MusicThermalPolicy.effectiveThermalLevel(0, 440))
        assertEquals(3, MusicThermalPolicy.effectiveThermalLevel(3, 370))
        assertEquals(4, MusicThermalPolicy.effectiveThermalLevel(2, 445))

        // fromPrebufferStatus faithfully propagates MODERATE / SEVERE / CRITICAL from
        // max(osStatus, batteryLevel), while keeping MODERATE at 0 ms cooldown / 0.30 ratio
        // so Dart shifts smoothly toward local tracks with no artificial stall.
        assertEquals(MusicThermalPolicy.NORMAL, MusicThermalPolicy.fromPrebufferStatus(0, 354))
        assertEquals(MusicThermalPolicy.NORMAL, MusicThermalPolicy.fromPrebufferStatus(0, 355))
        assertEquals(MusicThermalPolicy.MODERATE, MusicThermalPolicy.fromPrebufferStatus(0, 380))
        assertEquals(MusicThermalPolicy.MODERATE, MusicThermalPolicy.fromPrebufferStatus(1, 409))
        assertEquals(MusicThermalPolicy.SEVERE, MusicThermalPolicy.fromPrebufferStatus(0, 410))
        assertEquals(MusicThermalPolicy.CRITICAL, MusicThermalPolicy.fromPrebufferStatus(0, 440))

        assertEquals(MusicThermalPolicy.MODERATE, MusicThermalPolicy.fromPrebufferStatus(2, 350))
        assertEquals(MusicThermalPolicy.STATUS_MODERATE, MusicThermalPolicy.effectiveThermalLevel(2, 350))
        assertEquals(MusicThermalPolicy.SEVERE, MusicThermalPolicy.fromPrebufferStatus(3, 350))
        assertEquals(MusicThermalPolicy.CRITICAL, MusicThermalPolicy.fromPrebufferStatus(4, 350))

        // DualSlotPlaybackCoordinator surfaces real MODERATE (0 ms cooldown, 0.30 ratio)
        // and SEVERE levels from battery temperature, and cancels at 44.0 C.
        val lock = Any()
        val guard = MusicGenerationGuard()
        val gate = MusicPrebufferThermalGate(MusicThermalPolicy.STATUS_NONE)
        val coord = io.bellbird.tts.music.DualSlotPlaybackCoordinator(
            stateLock = lock,
            genGuard = guard,
            producerGen = java.util.concurrent.atomic.AtomicLong(0L),
            livenessTransitionSeq = java.util.concurrent.atomic.AtomicLong(0L),
            pauseSignal = io.bellbird.tts.music.PauseCrossfadeSignal(),
            thermalGate = gate,
            destroyed = AtomicBoolean(false),
            nowMs = { 0L },
        )
        synchronized(lock) {
            val osModerate = coord.handleThermalStateChangedLocked(osStatus = 2, batteryTenthsC = 350)
            assertFalse(osModerate.isCritical)
            assertEquals("moderate", osModerate.levelName)
            assertEquals(0L, gate.currentAdvice().prebufferCooldownMs)
            assertEquals(0.30, gate.currentAdvice().prebufferTriggerRatio, 1e-9)

            val battModerate = coord.handleThermalStateChangedLocked(osStatus = 0, batteryTenthsC = 385)
            assertFalse(battModerate.isCritical)
            assertEquals("moderate", battModerate.levelName)

            val battSevere = coord.handleThermalStateChangedLocked(osStatus = 0, batteryTenthsC = 415)
            assertFalse(battSevere.isCritical)
            assertEquals("severe", battSevere.levelName)

            val critical = coord.handleThermalStateChangedLocked(osStatus = 0, batteryTenthsC = 440)
            assertTrue(critical.isCritical)
            assertEquals("critical", critical.levelName)
        }
    }

    @Test
    fun thermalStatusPublisherSerializesInitAndReceiverAndSupportsApi28BatteryOnly() {
        // 1. Interleaving barrier test: init worker delivering level 0 cannot be overtaken by
        // receiver sending 4 and then overwritten by stale 0.
        val delivered = java.util.Collections.synchronizedList(mutableListOf<Int>())
        val initInsideNotify = CountDownLatch(1)
        val allowInitReturn = CountDownLatch(1)
        val firstCall = AtomicBoolean(true)
        val pub = io.bellbird.tts.music.ThermalStatusPublisher { level ->
            delivered.add(level)
            if (firstCall.compareAndSet(true, false)) {
                initInsideNotify.countDown()
                allowInitReturn.await(2, TimeUnit.SECONDS)
            }
            true
        }

        val initThread = Thread { pub.initialize(initialOsLevel = 0, initialBatteryTenthsC = 350) }
        val rxThread = Thread {
            assertTrue(initInsideNotify.await(2, TimeUnit.SECONDS))
            pub.updateBatteryTemperature(470) // level 4
        }
        initThread.start()
        rxThread.start()
        assertTrue(initInsideNotify.await(2, TimeUnit.SECONDS))
        Thread.sleep(25L)
        // Receiver must remain serialized behind init's publish; last delivered stays 0 -> 4.
        assertEquals(listOf(0), delivered.toList())
        allowInitReturn.countDown()
        initThread.join(2_000L)
        rxThread.join(2_000L)
        assertEquals(listOf(0, 4), delivered.toList())

        // 2. Stale sticky sample passed to initialize() must NOT overwrite an earlier live reading.
        val staleTestOut = mutableListOf<Int>()
        val stalePub = io.bellbird.tts.music.ThermalStatusPublisher { level ->
            staleTestOut.add(level)
            true
        }
        stalePub.updateBatteryTemperature(470) // live reading before native ready
        stalePub.initialize(initialOsLevel = 0, initialBatteryTenthsC = 350) // stale sticky read
        assertEquals(470, stalePub.currentBatteryTenthsC())
        assertEquals(listOf(4), staleTestOut)

        // 3. API 28 / null PowerManager: initialOsLevel=null still enables battery-only publication.
        val api28Out = mutableListOf<Int>()
        val api28Pub = io.bellbird.tts.music.ThermalStatusPublisher { level ->
            api28Out.add(level)
            true
        }
        api28Pub.initialize(initialOsLevel = null, initialBatteryTenthsC = 395)
        api28Pub.updateBatteryTemperature(470)
        assertEquals(listOf(2, 4), api28Out)

        // 4. Failed native delivery does NOT mark lastDeliveredLevel, so next update retries cleanly.
        val attempts = mutableListOf<Int>()
        var failFirst = true
        val retryPub = io.bellbird.tts.music.ThermalStatusPublisher { level ->
            attempts.add(level)
            if (failFirst) {
                failFirst = false
                false
            } else {
                true
            }
        }
        retryPub.initialize(initialOsLevel = 0, initialBatteryTenthsC = 395)
        retryPub.updateBatteryTemperature(395) // same level retries because prior call returned false
        retryPub.updateBatteryTemperature(395) // deduped once delivered
        assertEquals(listOf(2, 2), attempts)

        // 5. Pre-init live updateOsLevel(4) must NOT be overwritten by stale initialize(0, 350)
        // or non-live updateInputs(0, 350, isLiveOs=false, isLiveBattery=false).
        val staleOsOut = mutableListOf<Int>()
        val staleOsPub = io.bellbird.tts.music.ThermalStatusPublisher { level ->
            staleOsOut.add(level)
            true
        }
        staleOsPub.updateOsLevel(4)
        staleOsPub.initialize(initialOsLevel = 0, initialBatteryTenthsC = 350)
        staleOsPub.updateInputs(osLevel = 0, batteryTenthsC = 350, isLiveOs = false, isLiveBattery = false)
        assertEquals(4, staleOsPub.currentOsLevel())
        assertEquals(listOf(4), staleOsOut)

        // 6. Genuine live OS cooldown (4 -> 0) still transitions cleanly to 0.
        staleOsPub.updateOsLevel(0)
        assertEquals(0, staleOsPub.currentOsLevel())
        assertEquals(listOf(4, 0), staleOsOut)
    }

    /** Lightweight simulator wired directly to `MusicServiceLifecyclePolicy` + `MusicMediaHost`. */
    private class FakeMusicServiceHarness {
        var liveInstance: FakeInstance? = null
        val events = mutableListOf<String>()

        inner class FakeInstance {
            var foregroundPromoted = false
            var destroyed = false

            fun onCreate() {
                destroyed = false
                liveInstance = this
                events.add("onCreate")
            }

            fun onStartCommand(isStopAction: Boolean = false) {
                if (destroyed) {
                    events.add("onStartCommand:ignoredDestroyed")
                    return
                }
                if (isStopAction) {
                    handleExplicitStop()
                    return
                }
                val snap = MusicMediaHost.currentSnapshot()
                when (
                    MusicServiceLifecyclePolicy.decideOnStartCommand(
                        destroyed = destroyed,
                        isStopAction = false,
                        snapshotActive = snap.isActive,
                        foregroundPromoted = foregroundPromoted,
                    )
                ) {
                    MusicServiceStartAction.APPLY_ACTIVE -> {
                        liveInstance = this
                        foregroundPromoted = true
                        events.add("onStartCommand:applyActive(${snap.state})")
                    }
                    MusicServiceStartAction.STOP_FOREGROUND_AND_SELF -> stopForegroundAndSelf()
                    MusicServiceStartAction.ENSURE_FOREGROUND_AND_STOP -> ensureForegroundBeforeStop()
                    MusicServiceStartAction.NO_OP -> Unit
                }
            }

            fun handleExplicitStop() {
                if (destroyed) return
                val wasAlreadyPromoted = foregroundPromoted
                MusicMediaHost.dispatchStop()
                when (
                    MusicServiceLifecyclePolicy.decideExplicitStopAfterDispatch(
                        destroyed = destroyed,
                        wasAlreadyPromoted = wasAlreadyPromoted,
                        isCurrentlyPromoted = foregroundPromoted,
                    )
                ) {
                    MusicServiceStartAction.STOP_FOREGROUND_AND_SELF -> stopForegroundAndSelf()
                    MusicServiceStartAction.ENSURE_FOREGROUND_AND_STOP -> ensureForegroundBeforeStop()
                    MusicServiceStartAction.APPLY_ACTIVE,
                    MusicServiceStartAction.NO_OP,
                    -> events.add("explicitStop:noOp")
                }
            }

            fun reconcileFromHost() {
                val snap = MusicMediaHost.currentSnapshot()
                when (
                    MusicServiceLifecyclePolicy.decideReconcile(
                        destroyed = destroyed,
                        isLiveInstance = liveInstance === this,
                        hasOtherLiveInstance = liveInstance != null && liveInstance !== this,
                        snapshotActive = snap.isActive,
                        foregroundPromoted = foregroundPromoted,
                    )
                ) {
                    MusicServiceReconcileAction.NO_OP -> events.add("reconcile:noOp")
                    MusicServiceReconcileAction.APPLY_ACTIVE -> {
                        foregroundPromoted = true
                        events.add("reconcile:applyActive(${snap.state})")
                    }
                    MusicServiceReconcileAction.START_FOREGROUND_SERVICE -> {
                        events.add("context.startForegroundService")
                    }
                    MusicServiceReconcileAction.STOP_FOREGROUND_AND_SELF -> stopForegroundAndSelf()
                }
            }

            fun stopForegroundAndSelf() {
                foregroundPromoted = false
                if (liveInstance === this) {
                    liveInstance = null
                }
                events.add("stopForegroundAndSelf")
            }

            fun ensureForegroundBeforeStop() {
                if (destroyed) return
                MusicServiceSnapshotPolicy.stopWithForegroundContract(
                    alreadyPromoted = foregroundPromoted,
                    promoteMinimal = {
                        foregroundPromoted = true
                        events.add("startForeground:minimal")
                    },
                    stopAndSelf = ::stopForegroundAndSelf,
                )
            }

            fun onDestroy() {
                destroyed = true
                foregroundPromoted = false
                if (liveInstance === this) {
                    liveInstance = null
                }
                events.add("onDestroy")
            }
        }

        fun syncState(snapshot: MusicNowPlayingSnapshot) {
            MusicMediaHost.updateSnapshot(snapshot)
            val inst = liveInstance
            when (
                MusicServiceLifecyclePolicy.decideSyncDispatch(
                    snapshotActive = snapshot.isActive,
                    hasLiveInstance = inst != null,
                )
            ) {
                MusicServiceDispatchAction.RECONCILE_LIVE_INSTANCE -> inst?.reconcileFromHost()
                MusicServiceDispatchAction.START_FOREGROUND_SERVICE -> events.add("context.startForegroundService")
                MusicServiceDispatchAction.NO_OP -> events.add("sync:noOp")
            }
        }

        fun stopService() {
            MusicMediaHost.updateSnapshot(MusicNowPlayingSnapshot(state = "idle"))
            val inst = liveInstance
            when (
                MusicServiceLifecyclePolicy.decideStopDispatch(
                    hasLiveInstance = inst != null,
                )
            ) {
                MusicServiceDispatchAction.RECONCILE_LIVE_INSTANCE -> inst?.reconcileFromHost()
                MusicServiceDispatchAction.START_FOREGROUND_SERVICE -> error("unreachable")
                MusicServiceDispatchAction.NO_OP -> events.add("stop:noOp")
            }
        }
    }

    @Test
    fun lifecycleStopBeforeOnCreateNeverCallsContextStopService() {
        val harness = FakeMusicServiceHarness()
        val inst = harness.FakeInstance()

        // startForegroundService -> stopService BEFORE onCreate
        harness.syncState(MusicNowPlayingSnapshot(state = "generating"))
        harness.stopService()
        assertFalse(harness.events.any { it.contains("context.stopService") })

        // Subsequent onCreate + onStartCommand observes idle, promotes minimal, then stops.
        inst.onCreate()
        inst.onStartCommand()

        assertEquals(
            listOf(
                "context.startForegroundService",
                "stop:noOp",
                "onCreate",
                "startForeground:minimal",
                "stopForegroundAndSelf",
            ),
            harness.events,
        )
        assertEquals(null, harness.liveInstance)
        assertFalse(inst.foregroundPromoted)
    }

    @Test
    fun lifecycleStopThenRestartBeforeOnCreatePromotesActiveWithoutStopping() {
        val harness = FakeMusicServiceHarness()
        val inst = harness.FakeInstance()

        harness.syncState(MusicNowPlayingSnapshot(state = "generating"))
        harness.stopService()
        harness.syncState(MusicNowPlayingSnapshot(state = "playing"))
        inst.onCreate()
        inst.onStartCommand()

        assertEquals(
            listOf(
                "context.startForegroundService",
                "stop:noOp",
                "context.startForegroundService",
                "onCreate",
                "onStartCommand:applyActive(playing)",
            ),
            harness.events,
        )
        assertTrue(inst.foregroundPromoted)
        assertTrue(harness.liveInstance === inst)
    }

    @Test
    fun lifecycleStopAfterOnCreateBeforeOnStartCommandDefersPromotionToOnStartCommand() {
        val harness = FakeMusicServiceHarness()
        val inst = harness.FakeInstance()

        harness.syncState(MusicNowPlayingSnapshot(state = "generating"))
        inst.onCreate()
        harness.stopService()
        // reconcile MUST NOT call startForeground or stopSelf before onStartCommand runs.
        assertEquals(
            listOf("context.startForegroundService", "onCreate", "reconcile:noOp"),
            harness.events,
        )
        assertFalse(inst.foregroundPromoted)

        // onStartCommand fulfills the FGS contract cleanly.
        inst.onStartCommand()
        assertEquals(
            listOf(
                "context.startForegroundService",
                "onCreate",
                "reconcile:noOp",
                "startForeground:minimal",
                "stopForegroundAndSelf",
            ),
            harness.events,
        )
        assertEquals(null, harness.liveInstance)
    }

    @Test
    fun lifecycleDuplicateStopBeforeOnDestroyDoesNotRePromote() {
        val harness = FakeMusicServiceHarness()
        val inst = harness.FakeInstance()

        harness.syncState(MusicNowPlayingSnapshot(state = "playing"))
        inst.onCreate()
        inst.onStartCommand()
        harness.stopService()
        harness.stopService()

        assertEquals(
            listOf(
                "context.startForegroundService",
                "onCreate",
                "onStartCommand:applyActive(playing)",
                "stopForegroundAndSelf",
                "stop:noOp",
            ),
            harness.events,
        )
        assertFalse(harness.events.contains("startForeground:minimal"))
        assertEquals(null, harness.liveInstance)
    }

    @Test
    fun lifecycleStopWhenNeverStartedIsNoOp() {
        val harness = FakeMusicServiceHarness()
        harness.stopService()
        harness.syncState(MusicNowPlayingSnapshot(state = "idle"))
        assertEquals(listOf("stop:noOp", "sync:noOp"), harness.events)
    }

    @Test
    fun lifecycleSyncActiveAfterStopBeforeOnDestroyTriggersFreshStartForegroundServiceAndReRegisters() {
        val harness = FakeMusicServiceHarness()
        val inst = harness.FakeInstance()

        harness.syncState(MusicNowPlayingSnapshot(state = "playing"))
        inst.onCreate()
        inst.onStartCommand()
        inst.stopForegroundAndSelf()
        assertEquals(null, harness.liveInstance)

        // User presses Play before onDestroy(): liveInstance is null, so syncState calls startForegroundService().
        harness.syncState(MusicNowPlayingSnapshot(state = "generating"))
        // If Android delivers the start to the existing not-yet-destroyed instance, it re-registers liveInstance.
        inst.onStartCommand()

        assertEquals(
            listOf(
                "context.startForegroundService",
                "onCreate",
                "onStartCommand:applyActive(playing)",
                "stopForegroundAndSelf",
                "context.startForegroundService",
                "onStartCommand:applyActive(generating)",
            ),
            harness.events,
        )
        assertTrue(harness.liveInstance === inst)
        assertTrue(inst.foregroundPromoted)
    }

    @Test
    fun lifecycleQueuedReconcileAfterStopForegroundAndSelfRestartsActiveAndIgnoresIdle() {
        val harness = FakeMusicServiceHarness()
        val inst = harness.FakeInstance()

        harness.syncState(MusicNowPlayingSnapshot(state = "playing"))
        inst.onCreate()
        inst.onStartCommand()
        inst.stopForegroundAndSelf()

        // Queued idle reconcile on dying instance is a no-op (no duplicate stop/promote).
        MusicMediaHost.updateSnapshot(MusicNowPlayingSnapshot(state = "idle"))
        inst.reconcileFromHost()
        assertEquals("reconcile:noOp", harness.events.last())

        // Queued active reconcile posted before stopForegroundAndSelf cleared liveInstance restarts FGS cleanly.
        MusicMediaHost.updateSnapshot(MusicNowPlayingSnapshot(state = "playing"))
        inst.reconcileFromHost()
        assertEquals("context.startForegroundService", harness.events.last())

        // If another instance already owns liveInstance, the dying instance stays silent.
        val replacement = harness.FakeInstance()
        harness.liveInstance = replacement
        inst.reconcileFromHost()
        assertEquals("reconcile:noOp", harness.events.last())
    }

    @Test
    fun lifecycleExplicitStopAfterInlineDispatchStopSkipsDuplicateStopAndMinimalPromote() {
        val harness = FakeMusicServiceHarness()
        val inst = harness.FakeInstance()
        val cb = object : MusicMediaCallback {
            override fun onRemotePlay() {}
            override fun onRemotePause() {}
            override fun onRemoteSkipNext() {}
            override fun onRemoteStop() { harness.stopService() }
        }
        MusicMediaHost.register(cb)

        // Promoted service: inline dispatchStop() stops it; outer handleExplicitStop() does not duplicate.
        harness.syncState(MusicNowPlayingSnapshot(state = "playing"))
        inst.onCreate()
        inst.onStartCommand()
        inst.onStartCommand(isStopAction = true)
        assertEquals(
            listOf(
                "context.startForegroundService",
                "onCreate",
                "onStartCommand:applyActive(playing)",
                "stopForegroundAndSelf",
                "explicitStop:noOp",
            ),
            harness.events,
        )

        // Unpromoted service: inline dispatchStop() is a no-op; outer handleExplicitStop() fulfills FGS contract.
        harness.events.clear()
        val inst2 = harness.FakeInstance()
        inst2.onCreate()
        inst2.onStartCommand(isStopAction = true)
        assertEquals(
            listOf(
                "onCreate",
                "reconcile:noOp",
                "startForeground:minimal",
                "stopForegroundAndSelf",
            ),
            harness.events,
        )
    }

    @Test
    fun lifecycleDestroyedInstanceIgnoresAllMutations() {
        assertEquals(
            MusicServiceReconcileAction.NO_OP,
            MusicServiceLifecyclePolicy.decideReconcile(
                destroyed = true,
                isLiveInstance = true,
                snapshotActive = true,
                foregroundPromoted = true,
            ),
        )
        assertEquals(
            MusicServiceStartAction.NO_OP,
            MusicServiceLifecyclePolicy.decideOnStartCommand(
                destroyed = true,
                isStopAction = false,
                snapshotActive = true,
                foregroundPromoted = false,
            ),
        )
        assertEquals(
            MusicServiceStartAction.NO_OP,
            MusicServiceLifecyclePolicy.decideExplicitStopAfterDispatch(
                destroyed = true,
                wasAlreadyPromoted = false,
                isCurrentlyPromoted = false,
            ),
        )
    }
}
