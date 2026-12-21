package io.bellbird.tts

import org.junit.Assert.assertEquals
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
}
