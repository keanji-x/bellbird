package io.bellbird.tts

import io.bellbird.tts.roles.VoiceEntry
import io.bellbird.tts.speech.EngineInitGate
import io.bellbird.tts.speech.ModelSwitchCoordinator
import io.bellbird.tts.speech.VoiceCatalog
import io.bellbird.tts.speech.WarmedVoiceTracker
import io.bellbird.tts.speech.isLocalQttsTargetActive
import io.bellbird.tts.speech.resolveVoiceId
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertSame
import org.junit.Assert.assertTrue
import org.junit.Test

class VoiceCatalogTest {
    private val builtin = VoiceEntry("voxcpm_default", "内置", "zh-CN", "")
    private val custom = VoiceEntry("custom_1", "初始", "zh-CN", "")

    @Test
    fun createRenameImportAndDeletePublishImmediatelyWithoutAnotherListRead() {
        val voices = mutableListOf(builtin)
        val catalog = VoiceCatalog { voices }
        val original = catalog.refresh()

        voices.add(custom)
        catalog.afterMutation(EngineBridge.STATUS_OK)
        val created = catalog.snapshot
        assertEquals(listOf(builtin, custom), created)
        assertEquals(listOf(builtin), original)

        voices[1] = custom.copy(displayName = "改名")
        catalog.afterMutation(EngineBridge.STATUS_OK)
        assertEquals("改名", catalog.snapshot.last().displayName)
        assertEquals("初始", created.last().displayName)

        val imported = custom.copy(voiceId = "custom_2", displayName = "导入")
        voices.add(imported)
        catalog.afterMutation(EngineBridge.STATUS_OK)
        assertEquals(imported, catalog.snapshot.last())

        voices.removeAt(1)
        catalog.afterMutation(EngineBridge.STATUS_OK)
        assertEquals(listOf(builtin, imported), catalog.snapshot)
        assertEquals(builtin.voiceId, catalog.snapshot.resolveVoiceId(custom.voiceId))
    }

    @Test
    fun failedMutationsAndUnreadableListsKeepTheLastCompleteSnapshot() {
        var loaded: List<VoiceEntry>? = listOf(builtin)
        val catalog = VoiceCatalog { loaded }
        val before = catalog.refresh()
        loaded = listOf(custom)
        catalog.afterMutation(EngineBridge.STATUS_ERR_INTERNAL)
        assertSame(before, catalog.snapshot)
        loaded = null
        assertSame(before, catalog.refresh())
        loaded = emptyList()
        assertEquals(emptyList<VoiceEntry>(), catalog.refresh())
    }

    @Test
    fun engineDefaultMatchesImplicitAndUnknownRequestsEvenWhenNotFirst() {
        val voices = listOf(builtin, custom)
        assertEquals(custom.voiceId, voices.resolveVoiceId(custom.voiceId))
        assertEquals(custom.voiceId, voices.resolveVoiceId(custom.voiceId, "unknown"))
        assertEquals(builtin.voiceId, voices.resolveVoiceId(custom.voiceId, builtin.voiceId))
        assertEquals(builtin.voiceId, voices.resolveVoiceId("missing"))
        assertEquals("voxcpm_default", emptyList<VoiceEntry>().resolveVoiceId("missing"))
    }

    @Test
    fun initGateReloadSwapsCatalogWhenIdleAndPreservesOldStateWhenResetBusy() {
        var currentVoices = listOf(builtin)
        val catalog = VoiceCatalog { currentVoices }
        val gate = EngineInitGate(catalog)

        assertEquals(true, gate.ensureInitialized { true })
        assertEquals(listOf(builtin), gate.listCachedVoices())

        // Busy reset refuses unload and leaves existing initialized state + snapshot intact.
        assertEquals(
            false,
            gate.reload(
                resetLocked = { clearState ->
                    // Must NOT call clearState on busy reset.
                    assertEquals(true, gate.initialized)
                    clearState.hashCode() // keep param referenced without invoking
                    false
                },
                initializeLocked = { true },
            ),
        )
        assertEquals(true, gate.initialized)
        assertEquals(listOf(builtin), gate.listCachedVoices())

        // Idle reset clears state inside resetLocked and swaps cleanly to the new model's voice list.
        val mingVoice = VoiceEntry("ming_ip_1", "明音", "zh-CN", "")
        var clearedInsideReset = false
        val reloaded = gate.reload(
            resetLocked = { clearState ->
                clearState()
                clearedInsideReset = !gate.initialized && gate.listCachedVoices().isEmpty()
                true
            },
            initializeLocked = {
                currentVoices = listOf(mingVoice)
                true
            },
        )
        assertEquals(true, clearedInsideReset)
        assertEquals(true, reloaded)
        assertEquals(true, gate.initialized)
        assertEquals(listOf(mingVoice), gate.listCachedVoices())
    }

    @Test
    fun initGateReloadFailureClearsCatalogAndAppliesCooldownBeforeRetry() {
        var nowMs = 1_000L
        var asyncLaunches = 0
        var currentVoices = listOf(builtin)
        val catalog = VoiceCatalog { currentVoices }
        val gate = EngineInitGate(
            voices = catalog,
            retryCooldownMs = 2_000L,
            clockMs = { nowMs },
            launchAsync = { task ->
                asyncLaunches += 1
                task.run()
            },
        )

        assertEquals(true, gate.ensureInitialized { true })
        assertEquals(listOf(builtin), gate.listCachedVoices())

        // Busy reset must NOT start a failure cooldown or clear the active snapshot.
        assertEquals(false, gate.reload(resetLocked = { false }, initializeLocked = { false }))
        assertEquals(true, gate.initialized)
        assertEquals(listOf(builtin), gate.listCachedVoices())

        // Reset succeeded but loading the new model failed: state is cleared and cooldown active.
        val failed = gate.reload(
            resetLocked = { clearState ->
                clearState()
                true
            },
            initializeLocked = { false },
        )
        assertEquals(false, failed)
        assertEquals(false, gate.initialized)
        assertEquals(emptyList<VoiceEntry>(), gate.listCachedVoices())

        // Async retry is suppressed during cooldown window.
        nowMs += 500L
        assertEquals(false, gate.triggerAsyncInit { true })
        assertEquals(0, asyncLaunches)

        // Once cooldown elapses, async recovery succeeds and repopulates catalog.
        val recoveredVoice = VoiceEntry("recovered_1", "恢复音色", "zh-CN", "")
        nowMs += 2_000L
        assertEquals(
            true,
            gate.triggerAsyncInit {
                gate.ensureInitialized {
                    currentVoices = listOf(recoveredVoice)
                    true
                }
            },
        )
        assertEquals(1, asyncLaunches)
        assertEquals(true, gate.initialized)
        assertEquals(listOf(recoveredVoice), gate.listCachedVoices())
    }

    @Test
    fun engineSnapshotChunkBytesAndWarmedVoiceTrackerIsolateGenerationsAndAba() {
        val voxSnap = EngineSnapshot(1L, 48_000, "vox.qtts", "bbpack:vox:1", "")
        val mingSnap = EngineSnapshot(2L, 44_100, "ming.qtts", "bbpack:ming:2", "")
        val voxReloadSnap = EngineSnapshot(3L, 48_000, "vox.qtts", "bbpack:vox:1", "")
        assertEquals(19_200, voxSnap.chunkBytes)
        assertEquals(17_640, mingSnap.chunkBytes)
        assertEquals(19_200, voxReloadSnap.chunkBytes)

        // Bidirectional buffer sizing 48k -> 44.1k -> 48k
        var buf = ByteArray(0)
        for (expected in listOf(voxSnap.chunkBytes, mingSnap.chunkBytes, voxReloadSnap.chunkBytes)) {
            if (buf.size != expected) buf = ByteArray(expected)
            assertEquals(expected, buf.size)
        }

        // Generation-scoped warmed voice cache invalidates across A -> B -> A and ignores stale warmup.
        var activeGen = 1L
        val tracker = WarmedVoiceTracker { activeGen }
        assertEquals(true, tracker.markIfMatches(1L, "vox_a"))
        assertEquals(true, tracker.isWarmed(1L, "vox_a"))

        // Switch to B (gen 2)
        activeGen = 2L
        assertEquals(false, tracker.isWarmed(2L, "vox_a"))
        assertEquals(emptyList<String>(), tracker.snapshot(2L))
        // Stale warmup from gen 1 cannot pollute gen 2
        assertEquals(false, tracker.markIfMatches(1L, "stale_vox"))
        assertEquals(emptyList<String>(), tracker.snapshot(2L))

        // Switch back to A (gen 3): still fresh/cold for gen 3!
        activeGen = 3L
        assertEquals(false, tracker.isWarmed(3L, "vox_a"))
        assertEquals(true, tracker.markIfMatches(3L, "vox_a"))
        assertEquals(listOf("vox_a"), tracker.snapshot(3L))
    }

    @Test
    fun localQttsTargetActiveChecksFileStampForSameNameOverwrite() {
        assertEquals(
            true,
            isLocalQttsTargetActive(
                ready = true,
                activeSourceKey = "private_files",
                activeModelName = "model.qtts",
                activeLocalFileStamp = "1024:100",
                targetFileName = "model.qtts",
                expectedStamp = "1024:100",
            ),
        )
        // Same filename overwritten with new content/stamp must NOT report already active.
        assertEquals(
            false,
            isLocalQttsTargetActive(
                ready = true,
                activeSourceKey = "private_files",
                activeModelName = "model.qtts",
                activeLocalFileStamp = "1024:100",
                targetFileName = "model.qtts",
                expectedStamp = "2048:200",
            ),
        )
        // Empty expected stamp fails closed.
        assertEquals(
            false,
            isLocalQttsTargetActive(
                ready = true,
                activeSourceKey = "private_files",
                activeModelName = "model.qtts",
                activeLocalFileStamp = "",
                targetFileName = "model.qtts",
                expectedStamp = "",
            ),
        )
    }

    @Test
    fun initGateReloadWithConcurrentReadersNeverExposesClearedStateOnBusyReset() {
        val catalog = VoiceCatalog { listOf(builtin) }
        val gate = EngineInitGate(catalog)
        assertEquals(true, gate.ensureInitialized { true })

        val readerErrors = java.util.concurrent.atomic.AtomicInteger(0)
        val stop = java.util.concurrent.atomic.AtomicBoolean(false)
        val readers = (0 until 4).map {
            Thread {
                while (!stop.get()) {
                    if (!gate.initialized || gate.listCachedVoices().isEmpty()) {
                        readerErrors.incrementAndGet()
                    }
                }
            }.apply { start() }
        }
        repeat(100) {
            val ok = gate.reload(resetLocked = { false }, initializeLocked = { true })
            assertEquals(false, ok)
        }
        stop.set(true)
        readers.forEach { it.join() }
        assertEquals(0, readerErrors.get())
    }

    @Test
    fun warmedVoiceTrackerStaleReadDoesNotClearNewerGenerationCache() {
        var activeGen = 5L
        val tracker = WarmedVoiceTracker { activeGen }
        assertEquals(true, tracker.markIfMatches(5L, "ming_voice"))
        assertEquals(listOf("ming_voice"), tracker.snapshot(5L))

        // Stale snapshot() and isWarmed() calls from older generations must NOT wipe gen 5.
        assertEquals(emptyList<String>(), tracker.snapshot(4L))
        assertEquals(false, tracker.isWarmed(4L, "ming_voice"))
        assertEquals(emptyList<String>(), tracker.snapshot(0L))
        assertEquals(false, tracker.isWarmed(0L, "ming_voice"))

        // Gen 5 cache remains intact.
        assertEquals(true, tracker.isWarmed(5L, "ming_voice"))
        assertEquals(listOf("ming_voice"), tracker.snapshot(5L))

        // Advancing to gen 6 clears gen 5 as expected.
        activeGen = 6L
        assertEquals(emptyList<String>(), tracker.snapshot(6L))
        assertEquals(false, tracker.isWarmed(6L, "ming_voice"))
        // Old gen 5 read still does not affect gen 6.
        assertEquals(emptyList<String>(), tracker.snapshot(5L))
    }

    @Test
    fun engineSnapshotHoldsAtomicCapabilitiesAndVoicesAcrossVoiceMutationAndBenchmarkCapture() {
        val initialVoices = listOf(builtin)
        val snapA = EngineSnapshot(
            generation = 10L,
            outputHz = 48_000,
            modelName = "vox.qtts",
            modelSourceKey = "private_files",
            localFileStamp = "100:10",
            htpActive = true,
            supportsBatch4 = true,
            supportsStyleControl = true,
            supportsVoiceCloning = true,
            voices = initialVoices,
        )
        // Benchmark/self-check captures snapA at open time; later mutation or reload to B
        // never mutates the captured record.
        val updatedA = snapA.copy(voices = listOf(builtin, custom))
        val snapB = EngineSnapshot(
            generation = 11L,
            outputHz = 44_100,
            modelName = "ming.qtts",
            modelSourceKey = "bbpack:ming:2",
            localFileStamp = "",
            htpActive = false,
            supportsBatch4 = false,
            supportsStyleControl = false,
            supportsVoiceCloning = false,
            voices = listOf(VoiceEntry("ming_1", "明音", "zh-CN", "")),
        )

        assertEquals(10L, snapA.generation)
        assertEquals("vox.qtts", snapA.modelName)
        assertEquals("100:10", snapA.localFileStamp)
        assertEquals(true, snapA.htpActive)
        assertEquals(true, snapA.supportsBatch4)
        assertEquals(true, snapA.supportsStyleControl)
        assertEquals(true, snapA.supportsVoiceCloning)
        assertEquals(listOf(builtin), snapA.voices)
        assertEquals(listOf(builtin, custom), updatedA.voices)
        assertEquals(10L, updatedA.generation)
        assertEquals(44_100, snapB.outputHz)
        assertEquals(false, snapB.htpActive)
    }

    @Test
    fun serializedModelSwitchLockEnsuresFinalTargetWinsForSequentialBThenC() {
        val switchLock = Any()
        var preferred = "A"
        var active = "A"
        val bEntered = java.util.concurrent.CountDownLatch(1)
        val allowBFinish = java.util.concurrent.CountDownLatch(1)
        val cDone = java.util.concurrent.CountDownLatch(1)
        val history = java.util.Collections.synchronizedList(mutableListOf<String>())

        val tB = Thread {
            synchronized(switchLock) {
                preferred = "B"
                bEntered.countDown()
                allowBFinish.await()
                active = preferred
                history.add("loaded:$active")
            }
        }
        val tC = Thread {
            bEntered.await()
            synchronized(switchLock) {
                preferred = "C"
                if (active != preferred) {
                    active = preferred
                }
                history.add("loaded:$active")
            }
            cDone.countDown()
        }

        tB.start()
        tC.start()
        Thread.sleep(30)
        allowBFinish.countDown()
        tB.join()
        cDone.await()
        tC.join()

        assertEquals("C", preferred)
        assertEquals("C", active)
        assertEquals(listOf("loaded:B", "loaded:C"), history)
    }

    @Test
    fun modelSwitchCoordinatorEliminatesOutOfOrderSlowRequestBWhenCAllocatedAfterB() {
        val coordinator = ModelSwitchCoordinator()
        var preferred = "A"
        var active = "A"
        val executed = java.util.Collections.synchronizedList(mutableListOf<String>())

        // Caller thread allocates B (seq=1), then C (seq=2).
        val seqB = coordinator.allocateSeq()
        val seqC = coordinator.allocateSeq()

        // C validates faster and enters the lock first.
        val resC = coordinator.runIfLatest(
            requestSeq = seqC,
            onSuperseded = { "CANCELLED" },
        ) {
            preferred = "C"
            active = "C"
            executed.add("C")
            "OK:C"
        }

        // B finishes slow validation later and reaches the lock AFTER C.
        val resB = coordinator.runIfLatest(
            requestSeq = seqB,
            onSuperseded = { "CANCELLED" },
        ) {
            preferred = "B"
            active = "B"
            executed.add("B")
            "OK:B"
        }

        assertEquals("OK:C", resC)
        assertEquals("CANCELLED", resB)
        assertEquals("C", preferred)
        assertEquals("C", active)
        assertEquals(listOf("C"), executed)
    }

    @Test
    fun engineSnapshotVoiceRevisionAndRuntimeCapabilitiesStayAtomic() {
        val snap = EngineSnapshot(
            generation = 2L,
            outputHz = 48_000,
            modelName = "vox.qtts",
            modelSourceKey = "private_files",
            localFileStamp = "10:1",
            htpActive = true,
            supportsBatch4 = true,
            supportsStyleControl = true,
            supportsVoiceCloning = true,
            voices = listOf(builtin),
            voiceRevision = 5L,
        )
        // Runtime fallback from HTP to CPU updates capabilities while preserving generation & voices.
        val fallback = snap.copy(htpActive = false, supportsBatch4 = false)
        assertEquals(2L, fallback.generation)
        assertEquals(false, fallback.htpActive)
        assertEquals(false, fallback.supportsBatch4)
        assertEquals(listOf(builtin), fallback.voices)
        assertEquals(5L, fallback.voiceRevision)
    }

    @Test
    fun downloadModelAllocatedSeqSupersededByUserSelectCDoesNotOverwriteC() {
        val coordinator = ModelSwitchCoordinator()
        var preferred = "A"
        var active = "A"

        // Download B captures switch sequence at acceptance (before transfer completes).
        val downloadSeqB = coordinator.allocateSeq()

        // While B is downloading, user explicitly selects C and activates C.
        val selectSeqC = coordinator.allocateSeq()
        val selectOutcomeC = coordinator.runIfLatest(
            requestSeq = selectSeqC,
            onSuperseded = { false to false },
        ) {
            preferred = "C"
            active = "C"
            true to false
        }
        assertEquals(true to false, selectOutcomeC)

        // Later, B finishes downloading and enters activation with its acceptance sequence.
        val downloadOutcomeB = coordinator.runIfLatest(
            requestSeq = downloadSeqB,
            onSuperseded = { false to false },
        ) {
            preferred = "B"
            active = "B"
            true to false
        }
        assertEquals(false to false, downloadOutcomeB)
        assertEquals("C", preferred)
        assertEquals("C", active)
    }

    @Test
    fun engineSnapshotModalityStatusMapSymmetryAndAidlMusicGuard() {
        val ttsSnap = EngineSnapshot(
            generation = 7L,
            outputHz = 48_000,
            modelName = "voxcpm2.qtts",
            modelSourceKey = "bbpack:vox:7",
            localFileStamp = "",
            htpActive = true,
            supportsBatch4 = true,
            supportsStyleControl = true,
            supportsVoiceCloning = true,
            voices = listOf(builtin),
            voiceRevision = 2L,
            modality = EngineBridge.MODALITY_TTS,
        )
        assertFalse(ttsSnap.isMusic)
        assertEquals("tts", ttsSnap.modalityString)
        val ttsMap = buildEngineStatusMap(ready = true, snap = ttsSnap, error = null)
        assertEquals(true, ttsMap["ready"])
        assertEquals("tts", ttsMap["modality"])
        assertEquals(true, ttsMap["htpActive"])
        assertEquals(true, ttsMap["supportsBatch4"])
        assertEquals(true, ttsMap["supportsStyleControl"])
        assertEquals(true, ttsMap["supportsVoiceCloning"])
        val ttsReadiness = evaluateAidlTtsReadiness(initialized = true, snap = ttsSnap, initError = null)
        assertTrue(ttsReadiness.ready)
        assertFalse(ttsReadiness.isMusic)
        assertNull(ttsReadiness.error)

        val musicSnap = ttsSnap.copy(
            generation = 8L,
            modelName = "ace-flash.qtts",
            modality = EngineBridge.MODALITY_MUSIC,
        )
        assertTrue(musicSnap.isMusic)
        assertEquals("music", musicSnap.modalityString)
        val musicMap = buildEngineStatusMap(ready = true, snap = musicSnap, error = null)
        assertEquals(true, musicMap["ready"])
        assertEquals("music", musicMap["modality"])
        assertEquals(true, musicMap["htpActive"])
        assertEquals(false, musicMap["supportsBatch4"])
        assertEquals(false, musicMap["supportsStyleControl"])
        assertEquals(false, musicMap["supportsVoiceCloning"])
        val musicReadiness = evaluateAidlTtsReadiness(initialized = true, snap = musicSnap, initError = null)
        assertFalse(musicReadiness.ready)
        assertTrue(musicReadiness.isMusic)
        assertNotNull(musicReadiness.error)

        // Both cold/unready and ready maps carry the exact same key set (including supportsBatch4).
        val coldMap = buildEngineStatusMap(ready = false, snap = null, error = "missing")
        assertEquals("unknown", coldMap["modality"])
        assertEquals(false, coldMap["ready"])
        assertEquals(false, coldMap["supportsBatch4"])
        assertEquals(ttsMap.keys, musicMap.keys)
        assertEquals(ttsMap.keys, coldMap.keys)

        // readStatusSnapshot never leaks an error alongside ready=true, and returns unknown when cold.
        val lock = Any()
        val mixed = readStatusSnapshot(
            lock = lock,
            readInitialized = { true },
            readSnapshot = { ttsSnap },
            readError = { "stale-reload-error" },
        )
        assertEquals(true, mixed["ready"])
        assertEquals("tts", mixed["modality"])
        assertNull(mixed["error"])
        val failed = readStatusSnapshot(
            lock = lock,
            readInitialized = { false },
            readSnapshot = { ttsSnap },
            readError = { "reload-failed" },
        )
        assertEquals(false, failed["ready"])
        assertEquals("unknown", failed["modality"])
        assertEquals("reload-failed", failed["error"])
    }

    @Test
    fun selectWaveDispatchPlanDowngradesPoisonedB4AndRejectsReloadedGeneration() {
        val b4Snap = EngineSnapshot(
            generation = 4L,
            outputHz = 48_000,
            modelName = "vox.qtts",
            modelSourceKey = "bbpack:vox:4",
            localFileStamp = "",
            htpActive = true,
            supportsBatch4 = true,
            modality = EngineBridge.MODALITY_TTS,
        )
        assertEquals(
            WaveDispatchPlan.Batch(0..3),
            selectWaveDispatchPlan(b4Snap, expectedGeneration = 4L) { 0..3 },
        )
        assertEquals(
            WaveDispatchPlan.Single,
            selectWaveDispatchPlan(b4Snap, expectedGeneration = 4L) { IntRange.EMPTY },
        )
        // Same-generation B4 poison/fallback -> downgrade cleanly to single-sentence wave.
        val poisonedSnap = b4Snap.copy(supportsBatch4 = false, htpActive = false)
        assertEquals(
            WaveDispatchPlan.Single,
            selectWaveDispatchPlan(poisonedSnap, expectedGeneration = 4L) { 0..3 },
        )
        // Generation changed, null, or switched to music -> reject wave.
        assertEquals(
            WaveDispatchPlan.GenerationChanged,
            selectWaveDispatchPlan(null, expectedGeneration = 4L) { 0..3 },
        )
        assertEquals(
            WaveDispatchPlan.GenerationChanged,
            selectWaveDispatchPlan(b4Snap.copy(generation = 5L), expectedGeneration = 4L) { 0..3 },
        )
        assertEquals(
            WaveDispatchPlan.GenerationChanged,
            selectWaveDispatchPlan(b4Snap.copy(modality = EngineBridge.MODALITY_MUSIC), expectedGeneration = 4L) { 0..3 },
        )
    }

    @Test
    fun initGateCatchesThrowablesInEnsureReloadAndAsyncInitAndAppliesCooldown() {
        var nowMs = 1_000L
        var shouldThrowRefresh = false
        val captured = mutableListOf<Throwable>()
        val catalog = VoiceCatalog {
            if (shouldThrowRefresh) error("refresh boom")
            listOf(builtin)
        }
        val gate = EngineInitGate(
            voices = catalog,
            retryCooldownMs = 2_000L,
            clockMs = { nowMs },
            launchAsync = { task -> task.run() },
            onInitThrowable = { captured.add(it) },
        )

        // ensureInitialized catches Throwable from initializeLocked and starts cooldown.
        assertFalse(gate.ensureInitialized { throw IllegalStateException("init boom") })
        assertFalse(gate.initialized)
        assertEquals(1, captured.size)
        assertTrue(captured.last() is IllegalStateException)
        assertFalse(gate.triggerAsyncInit { true }) // suppressed by cooldown

        // triggerAsyncInit catches Throwable from runInit after cooldown elapses.
        nowMs += 2_500L
        assertTrue(gate.triggerAsyncInit { throw UnsatisfiedLinkError("missing so") })
        assertFalse(gate.initialized)
        assertEquals(2, captured.size)
        assertTrue(captured.last() is UnsatisfiedLinkError)
        assertFalse(gate.triggerAsyncInit { true }) // suppressed by cooldown again

        // Throwable from voices.refresh() leaves initialized=false and triggers callback + cooldown.
        shouldThrowRefresh = true
        assertFalse(gate.ensureInitialized { true })
        assertFalse(gate.initialized)
        assertEquals(3, captured.size)
        assertFalse(gate.triggerAsyncInit { true })

        // reload catches Throwable without leaking it.
        shouldThrowRefresh = false
        assertFalse(
            gate.reload(
                resetLocked = { true },
                initializeLocked = { throw RuntimeException("reload boom") },
            ),
        )
        assertFalse(gate.initialized)
        assertEquals(4, captured.size)

        // Once recovered, initialization succeeds cleanly.
        assertTrue(gate.ensureInitialized { true })
        assertTrue(gate.initialized)
        assertEquals(listOf(builtin), gate.listCachedVoices())
    }

    @Test
    fun initGateHandlesLaunchAsyncFailureAndPostInitRollbackAndReadyOrder() {
        var nowMs = 5_000L
        var failLaunch = true
        var failRefresh = false
        var rollbackCount = 0
        var readyCount = 0
        var initializedAtReady = false
        val captured = mutableListOf<Throwable>()

        val catalog = VoiceCatalog {
            if (failRefresh) throw IllegalStateException("refresh failed")
            listOf(builtin)
        }
        lateinit var gate: EngineInitGate
        gate = EngineInitGate(
            voices = catalog,
            retryCooldownMs = 2_000L,
            clockMs = { nowMs },
            launchAsync = { task ->
                if (failLaunch) throw OutOfMemoryError("pthread_create failed")
                task.run()
            },
            onInitThrowable = { captured.add(it) },
            onInitReady = {
                initializedAtReady = gate.initialized
                readyCount += 1
            },
            onPostInitRollback = {
                rollbackCount += 1
            },
        )

        // Thread creation failure does not escape, records cooldown, and resets asyncInFlight.
        assertFalse(gate.triggerAsyncInit { true })
        assertFalse(gate.initialized)
        assertEquals(1, captured.size)
        assertTrue(captured.last() is OutOfMemoryError)

        // Cooldown suppresses immediate retry even after thread creation recovers.
        failLaunch = false
        nowMs += 500L
        assertFalse(gate.triggerAsyncInit { true })

        // Post-open refresh failure in ensureInitialized rolls back without marking READY.
        nowMs += 2_000L
        failRefresh = true
        assertFalse(gate.ensureInitialized { true })
        assertFalse(gate.initialized)
        assertEquals(1, rollbackCount)
        assertEquals(0, readyCount)

        // Post-open refresh failure in reload also rolls back without marking READY.
        assertFalse(gate.reload(resetLocked = { true }, initializeLocked = { true }))
        assertFalse(gate.initialized)
        assertEquals(2, rollbackCount)
        assertEquals(0, readyCount)

        // Once refresh succeeds, cooldown still suppresses immediate async retry; after cooldown
        // elapses, onInitReady fires strictly AFTER initialized becomes true.
        failRefresh = false
        assertFalse(gate.triggerAsyncInit { gate.ensureInitialized { true } })
        nowMs += 2_500L
        assertTrue(gate.triggerAsyncInit { gate.ensureInitialized { true } })
        assertTrue(gate.initialized)
        assertEquals(1, readyCount)
        assertTrue(initializedAtReady)
    }

    @Test
    fun prosodySafeReadAndFallbackPayloadNeverThrowOnCorruptPrefs() {
        val safe = io.bellbird.tts.speech.ProsodyModelManager.readProsodySettingsSafe {
            throw ClassCastException("corrupt pref type")
        }
        assertEquals(io.bellbird.tts.speech.VoicePreferences.PROSODY_MODE_OFF, safe.mode)
        assertEquals(io.bellbird.tts.speech.VoicePreferences.PROSODY_INTENSITY_STANDARD, safe.intensity)
        assertNull(safe.modelPath)

        val fallback = io.bellbird.tts.speech.ProsodyModelManager.buildFallbackStatusPayload(overrideError = "boom")
        assertEquals(io.bellbird.tts.speech.VoicePreferences.PROSODY_MODE_OFF, fallback["mode"])
        assertEquals(io.bellbird.tts.speech.VoicePreferences.PROSODY_INTENSITY_STANDARD, fallback["intensity"])
        assertEquals("off", fallback["state"])
        assertEquals("boom", fallback["lastError"])
        assertEquals(emptyList<Map<String, Any?>>(), fallback["models"])
    }

    @Test
    fun openLocalModelWithStampCheckTracksNativeOpenedBeforePostOpenWorkAndResetsOnMismatch() {
        var nativeOpened = false
        var stampCalls = 0
        var resetCalls = 0
        var invalidCalls = 0

        // Exception during post-open stamp verification sees nativeOpened == true.
        val boom = runCatching {
            EngineBridge.openLocalModelWithStampCheck(
                computeStamp = {
                    stampCalls += 1
                    if (stampCalls == 1) "s1" else error("stat failed")
                },
                openNative = { EngineBridge.STATUS_OK },
                resetNative = { resetCalls += 1 },
                setNativeOpened = { nativeOpened = it },
                onInvalidModel = { invalidCalls += 1 },
                onStampMismatch = { "mismatch" },
                onOpenSuccess = { null },
                onOpenFailure = { "fail:$it" },
            )
        }
        assertTrue(boom.isFailure)
        assertTrue(nativeOpened)
        assertEquals(0, resetCalls)

        // Stamp mismatch resets native engine and clears nativeOpened back to false.
        nativeOpened = false
        stampCalls = 0
        val mismatchErr = EngineBridge.openLocalModelWithStampCheck(
            computeStamp = {
                stampCalls += 1
                if (stampCalls == 1) "s1" else "s2"
            },
            openNative = { EngineBridge.STATUS_OK },
            resetNative = {
                assertTrue(nativeOpened)
                resetCalls += 1
            },
            setNativeOpened = { nativeOpened = it },
            onInvalidModel = { invalidCalls += 1 },
            onStampMismatch = { "mismatch" },
            onOpenSuccess = { null },
            onOpenFailure = { "fail:$it" },
        )
        assertEquals("mismatch", mismatchErr)
        assertEquals(1, resetCalls)
        assertFalse(nativeOpened)

        // Invalid model status never marks nativeOpened and invokes onInvalidModel.
        val invalidErr = EngineBridge.openLocalModelWithStampCheck(
            computeStamp = { "s1" },
            openNative = { EngineBridge.STATUS_ERR_INVALID_MODEL },
            resetNative = { resetCalls += 1 },
            setNativeOpened = { nativeOpened = it },
            onInvalidModel = { invalidCalls += 1 },
            onStampMismatch = { "mismatch" },
            onOpenSuccess = { null },
            onOpenFailure = { "fail:$it" },
        )
        assertEquals("fail:${EngineBridge.STATUS_ERR_INVALID_MODEL}", invalidErr)
        assertFalse(nativeOpened)
        assertEquals(1, invalidCalls)

        // Exception during onOpenSuccess preserves nativeOpened == true so caller rolls back.
        stampCalls = 0
        val postOpenBoom = runCatching {
            EngineBridge.openLocalModelWithStampCheck(
                computeStamp = { "s1" },
                openNative = { EngineBridge.STATUS_OK },
                resetNative = { resetCalls += 1 },
                setNativeOpened = { nativeOpened = it },
                onInvalidModel = { invalidCalls += 1 },
                onStampMismatch = { "mismatch" },
                onOpenSuccess = { error("log failed") },
                onOpenFailure = { "fail:$it" },
            )
        }
        assertTrue(postOpenBoom.isFailure)
        assertTrue(nativeOpened)
    }

    @Test
    fun completeReloadResetClearsStateAndDiagnosticsBeforeNonFatalCacheInvalidation() {
        val steps = mutableListOf<String>()

        // Failed native reset leaves caches, state, and diagnostics untouched.
        val busyOk = EngineBridge.completeReloadReset(
            resetNative = {
                steps.add("resetNative")
                EngineBridge.STATUS_ERR_INTERNAL
            },
            clearCaches = { steps.add("clearCaches") },
            clearState = { steps.add("clearState") },
            resetDiagnostics = { steps.add("resetDiagnostics") },
            invalidateLanguagesCache = { steps.add("invalidateLanguagesCache") },
        )
        assertFalse(busyOk)
        assertEquals(listOf("resetNative"), steps)

        // Successful native reset clears state & diagnostics before calling cache invalidation,
        // and swallows any exception thrown by invalidateLanguagesCache.
        steps.clear()
        val ok = EngineBridge.completeReloadReset(
            resetNative = {
                steps.add("resetNative")
                EngineBridge.STATUS_OK
            },
            clearCaches = { steps.add("clearCaches") },
            clearState = { steps.add("clearState") },
            resetDiagnostics = { steps.add("resetDiagnostics") },
            invalidateLanguagesCache = {
                steps.add("invalidateLanguagesCache")
                throw IllegalStateException("prefs corrupt")
            },
        )
        assertTrue(ok)
        assertEquals(
            listOf("resetNative", "clearCaches", "clearState", "resetDiagnostics", "invalidateLanguagesCache"),
            steps,
        )
    }

    @Test
    fun prosodySubmitTaskSafeCatchesRejectedExecutionAndCallbackFailure() {
        var failedWith: Throwable? = null
        val rejected = io.bellbird.tts.speech.ProsodyModelManager.submitTaskSafe(
            submit = { throw java.util.concurrent.RejectedExecutionException("pool closed") },
            onFailure = { err ->
                failedWith = err
                throw RuntimeException("callback boom")
            },
        )
        assertFalse(rejected)
        assertTrue(failedWith is java.util.concurrent.RejectedExecutionException)

        var ran = false
        val accepted = io.bellbird.tts.speech.ProsodyModelManager.submitTaskSafe(
            submit = { ran = true },
            onFailure = { error("should not fail") },
        )
        assertTrue(accepted)
        assertTrue(ran)
    }
}
