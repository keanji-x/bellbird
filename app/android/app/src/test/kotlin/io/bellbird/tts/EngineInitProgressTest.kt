package io.bellbird.tts

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class EngineInitProgressTest {
    @Test
    fun emitsOrderedStagesAndUpdatesLatest() {
        val bus = EngineInitProgressBus()
        val seen = mutableListOf<EngineInitProgress>()
        val unsubscribe = bus.addListener { seen.add(it) }

        assertNull(bus.latest)
        val expected = listOf(
            EngineInitProgress(EngineInitProgress.STAGE_DISCOVERING),
            EngineInitProgress(EngineInitProgress.STAGE_VERIFYING, "bellbird-ming-v79"),
            EngineInitProgress(EngineInitProgress.STAGE_LOADING_ENGINE, "bellbird-ming-v79"),
            EngineInitProgress(EngineInitProgress.STAGE_READY, "bellbird-ming-v79"),
        )
        expected.forEach(bus::emit)

        assertEquals(expected, seen)
        assertEquals(expected.last(), bus.latest)
        assertEquals(
            mapOf("stage" to "ready", "modelName" to "bellbird-ming-v79"),
            bus.latest?.toMap(),
        )
        unsubscribe()
    }

    @Test
    fun lateSubscriberImmediatelyReplaysLatestSnapshot() {
        val bus = EngineInitProgressBus()
        bus.emit(EngineInitProgress(EngineInitProgress.STAGE_DISCOVERING))
        val verifying = EngineInitProgress(EngineInitProgress.STAGE_VERIFYING, "voxcpm2-npu-v79")
        bus.emit(verifying)

        val seen = mutableListOf<EngineInitProgress>()
        val unsubscribe = bus.addListener { seen.add(it) }

        assertEquals(listOf(verifying), seen)
        val loading = EngineInitProgress(EngineInitProgress.STAGE_LOADING_ENGINE, "voxcpm2-npu-v79")
        bus.emit(loading)
        assertEquals(listOf(verifying, loading), seen)
        unsubscribe()
    }

    @Test
    fun unsubscribeStopsDeliveryAndIsolatesThrowingListeners() {
        val bus = EngineInitProgressBus()
        val firstSeen = mutableListOf<EngineInitProgress>()
        val secondSeen = mutableListOf<EngineInitProgress>()

        val unsubFirst = bus.addListener { firstSeen.add(it) }
        val unsubThrowing = bus.addListener { throw IllegalStateException("boom") }
        val unsubSecond = bus.addListener { secondSeen.add(it) }

        val first = EngineInitProgress(EngineInitProgress.STAGE_VERIFYING, "ming")
        bus.emit(first)
        assertEquals(listOf(first), firstSeen)
        assertEquals(listOf(first), secondSeen)

        unsubFirst()
        val missing = EngineInitProgress(EngineInitProgress.STAGE_MISSING)
        bus.emit(missing)
        assertEquals(listOf(first), firstSeen)
        assertEquals(listOf(first, missing), secondSeen)

        unsubThrowing()
        unsubSecond()
        bus.emit(EngineInitProgress(EngineInitProgress.STAGE_FAILED))
        assertEquals(listOf(first, missing), secondSeen)
    }

    @Test
    fun cleanModelDisplayLabelStripsPathsAndQttsSuffix() {
        assertEquals("bellbird-ming-v79", cleanModelDisplayLabel("bellbird-ming-v79"))
        assertEquals("model", cleanModelDisplayLabel("/data/user/0/io.bellbird.tts/files/models/model.qtts"))
        assertEquals("voxcpm2", cleanModelDisplayLabel("C:\\models\\voxcpm2.QTTS"))
        assertEquals("", cleanModelDisplayLabel("   "))
        assertEquals("", cleanModelDisplayLabel(null))
    }

    @Test
    fun resolveSafeInitModelLabelEnforcesPrivacyPolicy() {
        val officialAssets = listOf("model.qtts", "voxcpm2.qtts", "voxcpm_1.5.qtts")

        // Verified .bbpack prefers packId, then falls back to modelId.
        assertEquals(
            "bellbird-ming-v79",
            resolveSafeInitModelLabel(
                bbpackId = "bellbird-ming-v79",
                bbpackModelId = "ming_dense",
            ),
        )
        assertEquals(
            "ming_dense",
            resolveSafeInitModelLabel(
                bbpackId = "  ",
                bbpackModelId = "ming_dense",
            ),
        )

        // Official bundled APK assets emit clean stem (case-insensitive exact match).
        assertEquals(
            "voxcpm2",
            resolveSafeInitModelLabel(
                assetModelName = "VOXCPM2.QTTS",
                allowedAssetNames = officialAssets,
            ),
        )
        // Non-official or path-prefixed asset names are suppressed.
        assertEquals(
            "",
            resolveSafeInitModelLabel(
                assetModelName = "john_doe_custom_voice.qtts",
                allowedAssetNames = officialAssets,
            ),
        )
        assertEquals(
            "",
            resolveSafeInitModelLabel(
                assetModelName = "../model.qtts",
                allowedAssetNames = officialAssets,
            ),
        )

        // Bare local DirectoryPayload resolves to empty string (never emits user filename).
        assertEquals("", resolveSafeInitModelLabel())
    }

    @Test
    fun monotonicGatePreventsOutOfOrderReplayFromOverwritingNewerTerminalStage() {
        val bus = EngineInitProgressBus()
        val queued = mutableListOf<Pair<Long, EngineInitProgress>>()
        bus.emit(EngineInitProgress(EngineInitProgress.STAGE_VERIFYING, "ming"))

        val unsub = bus.addOrderedListener { seq, progress ->
            queued.add(seq to progress)
        }
        bus.emit(EngineInitProgress(EngineInitProgress.STAGE_READY, "ming"))
        unsub()

        // Simulate async main-thread delivery where the newer terminal event runs
        // before the older replayed snapshot.
        assertEquals(2, queued.size)
        val gate = MonotonicInitEventGate()
        val delivered = mutableListOf<EngineInitProgress>()
        for ((seq, progress) in queued.reversed()) {
            if (gate.shouldDeliver(seq)) {
                delivered.add(progress)
            }
        }
        assertEquals(
            listOf(EngineInitProgress(EngineInitProgress.STAGE_READY, "ming")),
            delivered,
        )
    }
}
