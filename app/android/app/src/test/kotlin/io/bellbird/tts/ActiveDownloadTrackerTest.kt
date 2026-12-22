package io.bellbird.tts

import io.bellbird.tts.channels.DownloadTerminalOutcome
import io.bellbird.tts.channels.runDownloadWithOrderedFinalization
import io.bellbird.tts.channels.runUnifiedLocalImport
import io.bellbird.tts.engine.MonotonicInitEventGate
import io.bellbird.tts.packaging.ActiveDownloadTracker
import io.bellbird.tts.packaging.LocalModelImporter
import io.bellbird.tts.packaging.ModelDownloadManager
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class ActiveDownloadTrackerTest {

    @Test
    fun lifecycleTracksStagesWithMonotonicSeqAndClearsOnTerminal() {
        val tracker = ActiveDownloadTracker()
        val token = Any()
        val events = mutableListOf<Pair<Long, Map<String, Any?>>>()
        val unsubscribe = tracker.addOrderedListener { seq, event ->
            events.add(seq to event)
        }

        // Idle tracker never replays anything.
        assertNull(tracker.currentSnapshot())
        assertTrue(events.isEmpty())

        val initial = tracker.begin(
            token = token,
            fileName = "voxcpm2-v79.bbpack",
            expectedBytes = 1000L,
            requestId = 42,
        )
        assertEquals(1L, initial["seq"])
        assertEquals("downloading", initial["state"])
        assertEquals("voxcpm2-v79.bbpack", initial["fileName"])
        assertEquals(1000L, initial["totalBytes"])
        assertEquals(42, initial["requestId"])
        assertEquals(initial, tracker.currentSnapshot())

        val mid = tracker.update(
            token,
            ActiveDownloadTracker.buildEvent(
                state = "downloading",
                fileName = "voxcpm2-v79.bbpack",
                downloadedBytes = 500L,
                totalBytes = 1000L,
                progress = 0.5,
                bytesPerSecond = 250L,
                requestId = 42,
            ),
        )
        assertNotNull(mid)
        assertEquals(2L, mid!!["seq"])
        assertEquals(mid, tracker.currentSnapshot())

        val verifying = tracker.update(
            token,
            ActiveDownloadTracker.buildEvent(
                state = "verifying",
                fileName = "voxcpm2-v79.bbpack",
                downloadedBytes = 1000L,
                totalBytes = 1000L,
                progress = 0.0,
                requestId = 42,
            ),
        )
        assertEquals(3L, verifying!!["seq"])
        assertEquals("verifying", tracker.currentSnapshot()?.get("state"))

        val extracting = tracker.update(
            token,
            ActiveDownloadTracker.buildEvent(
                state = "extracting",
                fileName = "voxcpm2-v79.bbpack",
                downloadedBytes = 750L,
                totalBytes = 1500L,
                progress = 0.5,
                requestId = 42,
            ),
        )
        assertEquals(4L, extracting!!["seq"])
        assertEquals("extracting", tracker.currentSnapshot()?.get("state"))

        val initializing = tracker.update(
            token,
            ActiveDownloadTracker.buildEvent(
                state = "initializing",
                fileName = "voxcpm2-v79.bbpack",
                downloadedBytes = 1000L,
                totalBytes = 1000L,
                progress = 1.0,
                requestId = 42,
            ),
        )
        assertEquals(5L, initializing!!["seq"])
        assertEquals("initializing", tracker.currentSnapshot()?.get("state"))

        val terminal = tracker.clear(
            token,
            ActiveDownloadTracker.buildEvent(
                state = "completed",
                fileName = "voxcpm2-v79.bbpack",
                downloadedBytes = 1000L,
                totalBytes = 1000L,
                progress = 1.0,
                requestId = 42,
                code = "OK",
                initialized = true,
                requiresRestart = false,
            ),
        )
        assertEquals(6L, terminal!!["seq"])
        assertEquals("completed", terminal["state"])
        assertEquals("OK", terminal["code"])
        assertEquals(true, terminal["initialized"])
        assertEquals(false, terminal["requiresRestart"])
        assertNull(tracker.currentSnapshot())

        // Redundant finally clear is a safe no-op.
        assertNull(tracker.clear(token))
        assertEquals(listOf(1L, 2L, 3L, 4L, 5L, 6L), events.map { it.first })
        unsubscribe()
    }

    @Test
    fun staleTokenCannotUpdateOrClearNewerDownloadSnapshot() {
        val tracker = ActiveDownloadTracker()
        val oldToken = Any()
        val newToken = Any()

        val first = tracker.begin(oldToken, fileName = "old.qtts", expectedBytes = 100L, requestId = 1)
        assertEquals(1L, first["seq"])

        val second = tracker.begin(newToken, fileName = "new.bbpack", expectedBytes = 200L, requestId = 2)
        assertEquals(2L, second["seq"])

        // Old token update and clear must both be rejected without mutating new download.
        assertNull(
            tracker.update(
                oldToken,
                ActiveDownloadTracker.buildEvent(
                    state = "failed",
                    fileName = "old.qtts",
                    requestId = 1,
                    code = "NETWORK_ERROR",
                ),
            ),
        )
        assertNull(
            tracker.clear(
                oldToken,
                ActiveDownloadTracker.buildEvent(
                    state = "cancelled",
                    fileName = "old.qtts",
                    requestId = 1,
                    code = "CANCELLED",
                ),
            ),
        )

        val current = tracker.currentSnapshot()
        assertNotNull(current)
        assertEquals("new.bbpack", current!!["fileName"])
        assertEquals(2, current["requestId"])
        assertEquals(2L, current["seq"])

        // Terminal update with newToken clears cleanly and advances seq monotonically.
        val done = tracker.update(
            newToken,
            ActiveDownloadTracker.buildEvent(
                state = "failed",
                fileName = "new.bbpack",
                requestId = 2,
                code = "OK",
                initialized = false,
                requiresRestart = true,
            ),
        )
        assertEquals(3L, done!!["seq"])
        assertEquals(false, done["initialized"])
        assertEquals(true, done["requiresRestart"])
        assertNull(tracker.currentSnapshot())
    }

    @Test
    fun lateSubscriberReplaysOnlyActiveSnapshotAndGateDropsOutOfOrderEvents() {
        val tracker = ActiveDownloadTracker()
        val token = Any()

        tracker.begin(token, fileName = "ming.bbpack", expectedBytes = 500L, requestId = 7)
        tracker.update(
            token,
            ActiveDownloadTracker.buildEvent(
                state = "extracting",
                fileName = "ming.bbpack",
                downloadedBytes = 250L,
                totalBytes = 500L,
                progress = 0.5,
                requestId = 7,
            ),
        )

        val queued = mutableListOf<Pair<Long, Map<String, Any?>>>()
        val unsub = tracker.addOrderedListener { seq, event ->
            queued.add(seq to event)
        }
        tracker.clear(
            token,
            ActiveDownloadTracker.buildEvent(
                state = "cancelled",
                fileName = "ming.bbpack",
                progress = 0.5,
                requestId = 7,
                code = "CANCELLED",
                initialized = false,
                requiresRestart = false,
            ),
        )
        unsub()

        // Simulate async main-thread delivery where terminal (seq=3) arrives before replay (seq=2).
        assertEquals(2, queued.size)
        val gate = MonotonicInitEventGate()
        val delivered = mutableListOf<Map<String, Any?>>()
        for ((seq, event) in queued.reversed()) {
            if (gate.shouldDeliver(seq)) {
                delivered.add(event)
            }
        }
        assertEquals(1, delivered.size)
        assertEquals("cancelled", delivered[0]["state"])
        assertEquals(3L, delivered[0]["seq"])

        // After clear, a brand-new subscriber receives no replay.
        val afterEvents = mutableListOf<Map<String, Any?>>()
        val unsubAfter = tracker.addOrderedListener { _, event -> afterEvents.add(event) }
        unsubAfter()
        assertTrue(afterEvents.isEmpty())
    }

    @Test
    fun releaseTokenOnExitFalseKeepsSingleFlightBusyThroughInitializingAndExceptionCleanup() {
        val manager = ModelDownloadManager()
        val tracker = ActiveDownloadTracker()
        val modelsDir = java.nio.file.Files.createTempDirectory("bellbird_token_hold_test").toFile()
        try {
            val tokenA = manager.acquireDownloadToken()!!
            tracker.begin(tokenA, fileName = "model_a.qtts", expectedBytes = 100L, requestId = 10)

            // Early validation failure with releaseTokenOnExit = false must NOT release tokenA.
            val badRes = manager.downloadModel(
                url = "https://evil.example.com/model_a.qtts",
                fileName = "model_a.qtts",
                expectedSha256 = "0".repeat(64),
                modelsDir = modelsDir,
                preAcquiredToken = tokenA,
                emitCompletedOnFinish = false,
                releaseTokenOnExit = false,
                requestId = 10,
                onProgress = {},
            )
            assertEquals(false, badRes["ok"])
            assertEquals("INVALID_URL", badRes["code"])

            // While caller is still in initializing/finalizing phase, a concurrent request is BUSY.
            tracker.update(
                tokenA,
                ActiveDownloadTracker.buildEvent(
                    state = "initializing",
                    fileName = "model_a.qtts",
                    progress = 1.0,
                    requestId = 10,
                ),
            )
            assertNull(manager.acquireDownloadToken())
            assertEquals("initializing", tracker.currentSnapshot()?.get("state"))
            assertEquals(10, tracker.currentSnapshot()?.get("requestId"))

            // Simulate outermost exception catch/finally clearing tracker before releasing token.
            try {
                throw IllegalStateException("simulated init boom")
            } catch (_: Throwable) {
                tracker.clear(
                    tokenA,
                    ActiveDownloadTracker.buildEvent(
                        state = "failed",
                        fileName = "model_a.qtts",
                        progress = 1.0,
                        requestId = 10,
                        code = "INTERNAL_ERROR",
                        initialized = false,
                        requiresRestart = false,
                    ),
                )
            } finally {
                manager.releaseDownloadToken(tokenA)
            }

            assertNull(tracker.currentSnapshot())

            // After finally releases tokenA, a new request acquires cleanly and continues seq.
            val tokenB = manager.acquireDownloadToken()
            assertNotNull(tokenB)
            val snapB = tracker.begin(tokenB!!, fileName = "model_b.qtts", expectedBytes = 200L, requestId = 11)
            assertEquals(4L, snapB["seq"])
            assertEquals("model_b.qtts", tracker.currentSnapshot()?.get("fileName"))
            tracker.clear(tokenB)
            manager.releaseDownloadToken(tokenB)
        } finally {
            modelsDir.deleteRecursively()
        }
    }

    @Test
    fun runDownloadWithOrderedFinalizationStopsFgsClearsAndReleasesBeforeEventAndReply() {
        val manager = ModelDownloadManager()
        val tracker = ActiveDownloadTracker()
        val order = mutableListOf<String>()
        val token = manager.acquireDownloadToken()!!
        tracker.begin(token, fileName = "model_ok.bbpack", expectedBytes = 100L, requestId = 21)

        var nextTokenFromListener: ModelDownloadManager.CancelToken? = null
        var nextTokenFromReply: ModelDownloadManager.CancelToken? = null
        var replyCount = 0
        val unsub = tracker.addOrderedListener { _, event ->
            if (event["state"] == "completed") {
                order.add("terminal_event")
                assertNull(tracker.currentSnapshot())
                nextTokenFromListener = manager.acquireDownloadToken()
                if (nextTokenFromListener != null) {
                    manager.releaseDownloadToken(nextTokenFromListener!!)
                }
            }
        }
        try {
            runDownloadWithOrderedFinalization(
                token = token,
                tracker = tracker,
                isCancelled = token::isCancelled,
                isEngineInitialized = { true },
                buildFallbackEvent = { state, code, init ->
                    ActiveDownloadTracker.buildEvent(state = state, fileName = "model_ok.bbpack", requestId = 21, code = code, initialized = init)
                },
                fileName = "model_ok.bbpack",
                stopService = { order.add("stop_fgs") },
                releaseToken = {
                    order.add("release_token")
                    manager.releaseDownloadToken(token)
                },
                completeReply = { payload ->
                    replyCount++
                    order.add("complete_reply")
                    assertEquals(true, payload["ok"])
                    assertNull(tracker.currentSnapshot())
                    nextTokenFromReply = manager.acquireDownloadToken()
                    if (nextTokenFromReply != null) {
                        manager.releaseDownloadToken(nextTokenFromReply!!)
                    }
                },
            ) {
                DownloadTerminalOutcome(
                    terminalEvent = ActiveDownloadTracker.buildEvent(
                        state = "completed",
                        fileName = "model_ok.bbpack",
                        progress = 1.0,
                        requestId = 21,
                        code = "OK",
                        initialized = true,
                        requiresRestart = false,
                    ),
                    replyPayload = mapOf("ok" to true, "code" to "OK", "fileName" to "model_ok.bbpack"),
                )
            }
        } finally {
            unsub()
        }

        assertEquals(listOf("stop_fgs", "terminal_event", "complete_reply"), order.filterNot { it == "release_token" })
        assertTrue(order.indexOf("stop_fgs") < order.indexOf("release_token"))
        assertTrue(order.indexOf("release_token") < order.indexOf("terminal_event"))
        assertTrue(order.indexOf("terminal_event") < order.indexOf("complete_reply"))
        assertEquals(1, replyCount)
        assertNotNull(nextTokenFromListener)
        assertNotNull(nextTokenFromReply)
        assertNull(tracker.currentSnapshot())
    }

    @Test
    fun runDownloadWithOrderedFinalizationRepliesOnceAndReleasesBeforeEventOnThrowable() {
        val manager = ModelDownloadManager()
        val tracker = ActiveDownloadTracker()
        val order = mutableListOf<String>()
        val token = manager.acquireDownloadToken()!!
        tracker.begin(token, fileName = "model_err.bbpack", expectedBytes = 100L, requestId = 22)

        var replyCount = 0
        var replyPayload: Map<String, Any?>? = null
        var retryInListenerOk = false
        val unsub = tracker.addOrderedListener { _, event ->
            if (event["state"] == "failed") {
                order.add("terminal_event")
                assertEquals("INTERNAL_ERROR", event["code"])
                assertNull(tracker.currentSnapshot())
                val next = manager.acquireDownloadToken()
                retryInListenerOk = next != null
                if (next != null) manager.releaseDownloadToken(next)
            }
        }
        try {
            runDownloadWithOrderedFinalization(
                token = token,
                tracker = tracker,
                isCancelled = token::isCancelled,
                isEngineInitialized = { false },
                buildFallbackEvent = { state, code, init ->
                    ActiveDownloadTracker.buildEvent(
                        state = state,
                        fileName = "model_err.bbpack",
                        requestId = 22,
                        code = code,
                        initialized = init,
                        requiresRestart = false,
                    )
                },
                fileName = "model_err.bbpack",
                stopService = { order.add("stop_fgs") },
                releaseToken = {
                    order.add("release_token")
                    manager.releaseDownloadToken(token)
                },
                completeReply = { payload ->
                    replyCount++
                    replyPayload = payload
                    order.add("complete_reply")
                },
            ) {
                throw IllegalStateException("boom")
            }
        } finally {
            unsub()
        }

        assertEquals(1, replyCount)
        assertEquals(false, replyPayload?.get("ok"))
        assertEquals("INTERNAL_ERROR", replyPayload?.get("code"))
        assertTrue(retryInListenerOk)
        assertNull(tracker.currentSnapshot())
        assertEquals(listOf("stop_fgs", "release_token", "terminal_event", "complete_reply"), order)
    }

    @Test
    fun localImportTracksSourceCopyingStagesAndInheritsMetadataOnTerminal() {
        val tracker = ActiveDownloadTracker()
        val token = Any()
        val events = mutableListOf<Pair<Long, Map<String, Any?>>>()
        val unsub = tracker.addOrderedListener { seq, event -> events.add(seq to event) }
        try {
            val initial = tracker.begin(
                token = token,
                fileName = "secret_local.bbpack",
                expectedBytes = 2048L,
                requestId = 88,
                source = "local_import",
                initialState = "copying",
                sessionId = "imp_88",
                currentFileIndex = 1,
                totalFiles = 2,
            )
            assertEquals(1L, initial["seq"])
            assertEquals("local_import", initial["source"])
            assertEquals("copying", initial["state"])
            assertEquals("imp_88", initial["sessionId"])
            assertEquals(88, initial["requestId"])
            assertEquals(1, initial["currentFileIndex"])
            assertEquals(2, initial["totalFiles"])
            // Privacy: local import snapshots omit fileName and downloadedBytes.
            assertTrue(!initial.containsKey("fileName"))
            assertTrue(!initial.containsKey("downloadedBytes"))
            assertEquals(initial, tracker.currentSnapshot())

            val extracting = tracker.update(
                token,
                LocalModelImporter.buildLocalImportProgressEvent(
                    sessionId = "imp_88",
                    stage = "extracting",
                    progress = 0.6,
                    currentFileIndex = 2,
                    totalFiles = 2,
                    requestId = 88,
                ),
            )
            assertEquals(2L, extracting!!["seq"])
            assertEquals("extracting", tracker.currentSnapshot()?.get("state"))
            assertEquals(2, tracker.currentSnapshot()?.get("currentFileIndex"))

            // Terminal omits source/sessionId/requestId/file indices — must inherit all from previous.
            val prepared = tracker.clearAndPrepareTerminal(
                token,
                mapOf("state" to "failed", "code" to "INTERNAL_ERROR"),
            )
            assertNotNull(prepared)
            val (seq, term) = prepared!!
            assertEquals(3L, seq)
            assertEquals("local_import", term["source"])
            assertEquals("imp_88", term["sessionId"])
            assertEquals(88, term["requestId"])
            assertEquals(2, term["currentFileIndex"])
            assertEquals(2, term["totalFiles"])
            assertEquals("failed", term["state"])
            assertEquals("INTERNAL_ERROR", term["code"])
            assertNull(tracker.currentSnapshot())

            tracker.dispatchEvent(seq, term)
            assertEquals(listOf(1L, 2L, 3L), events.map { it.first })
        } finally {
            unsub()
        }
    }

    @Test
    fun runUnifiedLocalImportEnforcesSingleFlightBusyCancelAndOrderedFinalization() {
        val manager = ModelDownloadManager()
        val tracker = ActiveDownloadTracker()
        val ownedRef = java.util.concurrent.atomic.AtomicReference<ModelDownloadManager.CancelToken?>(null)

        // 1. When an online download holds the token, local import immediately replies BUSY.
        val dlToken = manager.acquireDownloadToken()!!
        tracker.begin(dlToken, fileName = "online.bbpack", expectedBytes = 500L, requestId = 1)
        var busyReply: Map<String, Any?>? = null
        val acceptedWhileBusy = runUnifiedLocalImport(
            downloader = manager,
            tracker = tracker,
            ownedTokenRef = ownedRef,
            sessionId = "imp_busy",
            requestId = 2,
            startService = { error("must not start FGS when BUSY") },
            updateService = { _, _, _ -> },
            stopService = {},
            isEngineInitialized = { false },
            dispatchReply = { busyReply = it },
            importWork = { _, _ -> error("must not run import when BUSY") },
        )
        assertTrue(!acceptedWhileBusy)
        assertEquals(false, busyReply?.get("ok"))
        assertEquals("BUSY", busyReply?.get("code"))
        assertEquals("online.bbpack", tracker.currentSnapshot()?.get("fileName"))
        tracker.clear(dlToken)
        manager.releaseDownloadToken(dlToken)

        // 2. While local import runs, online download sees BUSY and cancel() stops local import.
        val order = mutableListOf<String>()
        val fgsStates = mutableListOf<String>()
        var cancelReply: Map<String, Any?>? = null
        var retryFromListenerOk = false
        val unsub = tracker.addOrderedListener { _, event ->
            if (event["state"] == "cancelled") {
                order.add("terminal_event")
                assertEquals("local_import", event["source"])
                assertEquals("imp_cancel", event["sessionId"])
                assertNull(tracker.currentSnapshot())
                val next = manager.acquireDownloadToken()
                retryFromListenerOk = next != null
                if (next != null) manager.releaseDownloadToken(next)
            }
        }
        try {
            runUnifiedLocalImport(
                downloader = manager,
                tracker = tracker,
                ownedTokenRef = ownedRef,
                sessionId = "imp_cancel",
                requestId = 3,
                startService = {
                    order.add("start_fgs")
                    99L
                },
                updateService = { _, _, stage -> fgsStates.add(stage) },
                stopService = { order.add("stop_fgs") },
                isEngineInitialized = { false },
                dispatchReply = { payload ->
                    cancelReply = payload
                    order.add("complete_reply")
                },
                importWork = { token, emitProgress ->
                    // Online download must be blocked while local import owns the token.
                    assertNull(manager.acquireDownloadToken())
                    emitProgress("copying", 0.3, 1, 1)
                    // Cancel via shared downloader.cancel(ownedToken).
                    assertTrue(manager.cancel(ownedRef.get()))
                    assertTrue(token.isCancelled())
                    mapOf("ok" to false, "importedFiles" to emptyList<String>(), "errorCode" to "CANCELLED")
                },
            )
        } finally {
            unsub()
        }
        assertEquals(listOf("copying"), fgsStates)
        assertEquals(false, cancelReply?.get("ok"))
        assertEquals("CANCELLED", cancelReply?.get("code"))
        assertTrue(retryFromListenerOk)
        assertNull(ownedRef.get())
        assertEquals(listOf("start_fgs", "stop_fgs", "terminal_event", "complete_reply"), order)

        // 3. Success runs activate (emitting initializing), updates tracker & FGS, and releases token cleanly.
        val successStages = mutableListOf<String>()
        var successReply: Map<String, Any?>? = null
        var activateCalled = false
        runUnifiedLocalImport(
            downloader = manager,
            tracker = tracker,
            ownedTokenRef = ownedRef,
            sessionId = "imp_ok",
            requestId = 4,
            startService = { 100L },
            updateService = { _, _, stage -> successStages.add(stage) },
            stopService = {},
            isEngineInitialized = { false },
            dispatchReply = { successReply = it },
            activate = { imported, _, emitInitializing ->
                activateCalled = true
                assertEquals(listOf("pack_demo"), imported)
                emitInitializing()
                true to false
            },
            importWork = { _, emitProgress ->
                emitProgress("copying", 0.5, 1, 1)
                emitProgress("verifying", 0.0, 1, 1)
                emitProgress("extracting", 1.0, 1, 1)
                mapOf("ok" to true, "importedFiles" to listOf("pack_demo"), "errorCode" to null)
            },
        )
        assertTrue(activateCalled)
        assertEquals(listOf("copying", "verifying", "extracting", "initializing"), successStages)
        assertEquals(true, successReply?.get("ok"))
        assertEquals(true, successReply?.get("initialized"))
        assertEquals(false, successReply?.get("requiresRestart"))
        assertNull(tracker.currentSnapshot())
        assertNull(ownedRef.get())

        // 4. Unexpected Throwable releases token before terminal event and replies once.
        var errReply: Map<String, Any?>? = null
        var errReplyCount = 0
        var errRetryOk = false
        val unsubErr = tracker.addOrderedListener { _, event ->
            if (event["state"] == "failed" && event["sessionId"] == "imp_err") {
                val next = manager.acquireDownloadToken()
                errRetryOk = next != null
                if (next != null) manager.releaseDownloadToken(next)
            }
        }
        try {
            runUnifiedLocalImport(
                downloader = manager,
                tracker = tracker,
                ownedTokenRef = ownedRef,
                sessionId = "imp_err",
                requestId = 5,
                startService = { 101L },
                updateService = { _, _, _ -> },
                stopService = {},
                isEngineInitialized = { false },
                dispatchReply = {
                    errReplyCount++
                    errReply = it
                },
                importWork = { _, _ -> throw IllegalStateException("unexpected boom") },
            )
        } finally {
            unsubErr()
        }
        assertEquals(1, errReplyCount)
        assertEquals(false, errReply?.get("ok"))
        assertEquals("INTERNAL_ERROR", errReply?.get("code"))
        assertEquals(emptyList<String>(), errReply?.get("importedFiles"))
        assertTrue(errRetryOk)
        assertNull(tracker.currentSnapshot())
        assertNull(ownedRef.get())

        // 5. Rejected executor submit releases token BEFORE terminal event and replies CANCELLED.
        var rejectedReply: Map<String, Any?>? = null
        var retryInRejectedListenerOk = false
        val rejectedOrder = mutableListOf<String>()
        val unsubRej = tracker.addOrderedListener { _, event ->
            if (event["state"] == "cancelled" && event["sessionId"] == "imp_rej") {
                rejectedOrder.add("terminal_event")
                assertNull(ownedRef.get())
                assertNull(tracker.currentSnapshot())
                val next = manager.acquireDownloadToken()
                retryInRejectedListenerOk = next != null
                if (next != null) manager.releaseDownloadToken(next)
            }
        }
        val acceptedRejected = try {
            runUnifiedLocalImport(
                downloader = manager,
                tracker = tracker,
                ownedTokenRef = ownedRef,
                sessionId = "imp_rej",
                requestId = 6,
                startService = { error("must not start FGS when rejected") },
                updateService = { _, _, _ -> },
                stopService = {},
                isEngineInitialized = { false },
                dispatchReply = {
                    rejectedOrder.add("complete_reply")
                    rejectedReply = it
                },
                onRejectedSubmit = { false },
                importWork = { _, _ -> error("must not run when rejected") },
            )
        } finally {
            unsubRej()
        }
        assertTrue(!acceptedRejected)
        assertTrue(retryInRejectedListenerOk)
        assertEquals(listOf("terminal_event", "complete_reply"), rejectedOrder)
        assertEquals(false, rejectedReply?.get("ok"))
        assertEquals("CANCELLED", rejectedReply?.get("code"))
        assertNull(tracker.currentSnapshot())
        assertNull(ownedRef.get())
        val finalToken = manager.acquireDownloadToken()
        assertNotNull(finalToken)
        manager.releaseDownloadToken(finalToken!!)
    }

    @Test
    fun busyLocalImportDoesNotAllocateSwitchSeqAndPartialCancelCleansBenchmarksAndNoTargetIsNotInitialized() {
        val manager = ModelDownloadManager()
        val tracker = ActiveDownloadTracker()
        val ownedRef = java.util.concurrent.atomic.AtomicReference<ModelDownloadManager.CancelToken?>(null)
        var switchSeqCalls = 0

        // 1. Busy import MUST NOT allocate switchSeq.
        val activeDownload = manager.acquireDownloadToken()!!
        var busyReply: Map<String, Any?>? = null
        val accepted = runUnifiedLocalImport(
            downloader = manager,
            tracker = tracker,
            ownedTokenRef = ownedRef,
            sessionId = "imp_busy_seq",
            requestId = 10,
            allocateSwitchSeq = { ++switchSeqCalls; 100L },
            startService = { 0L },
            updateService = { _, _, _ -> },
            stopService = {},
            isEngineInitialized = { true },
            dispatchReply = { busyReply = it },
            importWork = { _, _ -> error("must not execute") },
        )
        assertTrue(!accepted)
        assertEquals("BUSY", busyReply?.get("code"))
        assertEquals(0, switchSeqCalls)
        manager.releaseDownloadToken(activeDownload)

        // 2. Partial-success folder import cancelled midway MUST still clean benchmarks for saved files.
        val cleaned = mutableListOf<String>()
        var partialReply: Map<String, Any?>? = null
        var partialTerminalEvent: Map<String, Any?>? = null
        val unsubPartial = tracker.addOrderedListener { _, event ->
            if (event["sessionId"] == "imp_partial" && ActiveDownloadTracker.isTerminalState(event["state"] as? String)) {
                partialTerminalEvent = event
            }
        }
        try {
            runUnifiedLocalImport(
                downloader = manager,
                tracker = tracker,
                ownedTokenRef = ownedRef,
                sessionId = "imp_partial",
                requestId = 11,
                allocateSwitchSeq = { ++switchSeqCalls; 101L },
                startService = { 1L },
                updateService = { _, _, _ -> },
                stopService = {},
                isEngineInitialized = { true },
                dispatchReply = { partialReply = it },
                cleanupImportedBenchmarks = { cleaned.addAll(it) },
                importWork = { _, _ ->
                    mapOf(
                        "ok" to false,
                        "importedFiles" to listOf("saved_first.qtts"),
                        "errorCode" to "CANCELLED",
                    )
                },
            )
        } finally {
            unsubPartial()
        }
        assertEquals(1, switchSeqCalls)
        assertEquals(listOf("saved_first.qtts"), cleaned)
        assertEquals(false, partialReply?.get("ok"))
        assertEquals("CANCELLED", partialReply?.get("code"))
        assertEquals(false, partialReply?.get("initialized"))
        assertEquals(1, partialTerminalEvent?.get("importedCount"))

        // 3. When import succeeds with no compatible activation target, initialized MUST be false
        // even if an older engine was already initialized.
        var noTargetReply: Map<String, Any?>? = null
        runUnifiedLocalImport(
            downloader = manager,
            tracker = tracker,
            ownedTokenRef = ownedRef,
            sessionId = "imp_no_target",
            requestId = 12,
            allocateSwitchSeq = { ++switchSeqCalls; 102L },
            startService = { 2L },
            updateService = { _, _, _ -> },
            stopService = {},
            isEngineInitialized = { true },
            dispatchReply = { noTargetReply = it },
            activate = { _, _, _ -> false to false },
            importWork = { _, _ ->
                mapOf(
                    "ok" to true,
                    "importedFiles" to listOf("incompat_pack"),
                    "errorCode" to null,
                )
            },
        )
        assertEquals(2, switchSeqCalls)
        assertEquals(true, noTargetReply?.get("ok"))
        assertEquals(false, noTargetReply?.get("initialized"))
        assertEquals(false, noTargetReply?.get("requiresRestart"))

        // 4. Cancel racing right before folder activation: sealCommittedIfNotCancelled returns false,
        // skips activate, cleans benchmarks for already-saved files, and terminates as CANCELLED.
        val raceCleaned = mutableListOf<String>()
        var raceActivateCalled = false
        var raceReply: Map<String, Any?>? = null
        var raceTerminal: Map<String, Any?>? = null
        val unsubRace = tracker.addOrderedListener { _, event ->
            if (event["sessionId"] == "imp_pre_activate_cancel" &&
                ActiveDownloadTracker.isTerminalState(event["state"] as? String)
            ) {
                raceTerminal = event
            }
        }
        try {
            runUnifiedLocalImport(
                downloader = manager,
                tracker = tracker,
                ownedTokenRef = ownedRef,
                sessionId = "imp_pre_activate_cancel",
                requestId = 13,
                allocateSwitchSeq = { ++switchSeqCalls; 103L },
                startService = { 3L },
                updateService = { _, _, _ -> },
                stopService = {},
                isEngineInitialized = { true },
                dispatchReply = { raceReply = it },
                cleanupImportedBenchmarks = { raceCleaned.addAll(it) },
                activate = { _, _, _ ->
                    raceActivateCalled = true
                    true to false
                },
                importWork = { token, _ ->
                    assertTrue(manager.cancel(token))
                    mapOf(
                        "ok" to true,
                        "importedFiles" to listOf("saved_before_cancel.qtts"),
                        "errorCode" to null,
                    )
                },
            )
        } finally {
            unsubRace()
        }
        assertFalse(raceActivateCalled)
        assertEquals(listOf("saved_before_cancel.qtts"), raceCleaned)
        assertEquals(false, raceReply?.get("ok"))
        assertEquals("CANCELLED", raceReply?.get("code"))
        assertEquals(false, raceReply?.get("initialized"))
        assertEquals("cancelled", raceTerminal?.get("state"))
        assertEquals("CANCELLED", raceTerminal?.get("code"))

        // 5. Once sealCommittedIfNotCancelled succeeds, cancel() inside activate returns false.
        var cancelDuringActivate: Boolean? = null
        runUnifiedLocalImport(
            downloader = manager,
            tracker = tracker,
            ownedTokenRef = ownedRef,
            sessionId = "imp_sealed_activate",
            requestId = 14,
            allocateSwitchSeq = { ++switchSeqCalls; 104L },
            startService = { 4L },
            updateService = { _, _, _ -> },
            stopService = {},
            isEngineInitialized = { false },
            dispatchReply = {},
            activate = { _, _, _ ->
                cancelDuringActivate = manager.cancel(ownedRef.get())
                true to false
            },
            importWork = { _, _ ->
                mapOf("ok" to true, "importedFiles" to listOf("ok.qtts"), "errorCode" to null)
            },
        )
        assertEquals(false, cancelDuringActivate)
    }
}
