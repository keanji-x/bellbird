package io.bellbird.tts

import io.bellbird.tts.music.StartGateCoordinator
import io.bellbird.tts.music.StreamingStartGate
import io.bellbird.tts.music.isLmActiveProgress
import io.bellbird.tts.music.parseMusicCapabilitiesJson
import io.bellbird.tts.music.parseStartGateBudgetDurationMs
import io.bellbird.tts.music.resolveAlignedRequestDuration
import io.bellbird.tts.music.shouldDispatchSnapshot
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class StreamingStartGateTest {
    @Test
    fun fastGpuOpensImmediatelyAfterFirstPostFirstMeasurementAndOnlyOnce() {
        val gate = StreamingStartGate(estimatedDurationMs = 30_000L)
        // First 104f finalized block (4.16s) latches baseline without opening yet.
        assertFalse(gate.onReadResult(readStartMs = 0L, readEndMs = 1_600L, appendedTotalMs = 4_160L, eof = false))
        assertFalse(gate.isOpened)

        // Second stride-96 block (3.84s) decodes in 1.80s (decodeRtf = 0.469 <= 0.85) -> opens immediately.
        assertTrue(gate.onReadResult(readStartMs = 1_600L, readEndMs = 3_400L, appendedTotalMs = 8_000L, eof = false))
        assertTrue(gate.isOpened)

        // Subsequent reads and EOF never re-trigger opening.
        assertFalse(gate.onReadResult(readStartMs = 3_400L, readEndMs = 5_200L, appendedTotalMs = 11_840L, eof = false))
        assertFalse(gate.onReadResult(readStartMs = 5_200L, readEndMs = 6_000L, appendedTotalMs = 14_000L, eof = true))
    }

    @Test
    fun fastGpuMockWithZeroElapsedTimeOpensPromptly() {
        val gate = StreamingStartGate(estimatedDurationMs = 30_000L)
        assertFalse(gate.onReadResult(readStartMs = 100L, readEndMs = 100L, appendedTotalMs = 4_160L, eof = false))
        assertTrue(gate.onReadResult(readStartMs = 100L, readEndMs = 100L, appendedTotalMs = 8_000L, eof = false))
        assertFalse(gate.onReadResult(readStartMs = 100L, readEndMs = 100L, appendedTotalMs = 11_840L, eof = false))
    }

    @Test
    fun xiaomi15HotDevice17sDiscreteTimelineWithFullFinalBlockHasZeroUnderruns() {
        // Real audio.rs output: 104f (4,160ms) first block, then stride-96 (3,840ms) blocks,
        // and even the final short tail (1,320ms) pays a full 128-frame Vulkan decode (5,750ms).
        val totalDurationMs = 17_000L
        val firstBlockAudioMs = 4_160L
        val strideAudioMs = 3_840L
        val firstBlockDecodeMs = 4_900L
        val fullBlockDecodeMs = 5_750L
        val gate = StreamingStartGate(estimatedDurationMs = totalDurationMs)

        data class BlockArrival(val readyMs: Long, val audioMs: Long)

        val arrivals = mutableListOf<BlockArrival>()
        var clockMs = firstBlockDecodeMs
        var appendedMs = firstBlockAudioMs
        arrivals.add(BlockArrival(clockMs, appendedMs))

        var openTimeMs = -1L
        var openAudioMs = 0L
        var openCount = 0
        if (gate.onReadResult(0L, clockMs, appendedMs, eof = false)) {
            openCount++
            openTimeMs = clockMs
            openAudioMs = appendedMs
        }

        while (appendedMs < totalDurationMs) {
            val readStart = clockMs
            // Full 128f decode time even on the final partial block.
            clockMs += fullBlockDecodeMs
            appendedMs = (appendedMs + strideAudioMs).coerceAtMost(totalDurationMs)
            val eof = appendedMs >= totalDurationMs
            arrivals.add(BlockArrival(clockMs, appendedMs))
            if (gate.onReadResult(readStart, clockMs, appendedMs, eof)) {
                openCount++
                openTimeMs = clockMs
                openAudioMs = appendedMs
            }
        }

        assertEquals(1, openCount)
        assertTrue("Gate must open before EOF on 17s hot device stream", openTimeMs > 0L)
        assertTrue("Must buffer >= 11,840ms before playing (got $openAudioMs)", openAudioMs >= 11_840L)

        // Verify zero underruns at every discrete block arrival through the full 128f final block.
        var availableBeforeBlock = openAudioMs
        for (arrival in arrivals) {
            if (arrival.readyMs <= openTimeMs) continue
            val consumedMs = arrival.readyMs - openTimeMs
            assertTrue(
                "Underrun at t=${arrival.readyMs}ms: consumed=${consumedMs}ms >= available=${availableBeforeBlock}ms",
                consumedMs < availableBeforeBlock,
            )
            availableBeforeBlock = arrival.audioMs
        }
        val totalConsumedAtEof = arrivals.last().readyMs - openTimeMs
        assertTrue("EOF must arrive before playback ends: $totalConsumedAtEof < $totalDurationMs", totalConsumedAtEof < totalDurationMs)
    }

    @Test
    fun xiaomi15HotDevice30sDiscreteSimulationHasZeroUnderruns() {
        val totalDurationMs = 30_000L
        val firstBlockAudioMs = 4_160L
        val strideAudioMs = 3_840L
        val firstBlockDecodeMs = 4_900L
        val fullBlockDecodeMs = 5_750L
        val gate = StreamingStartGate(estimatedDurationMs = totalDurationMs)

        data class BlockArrival(val readyMs: Long, val audioMs: Long)

        val arrivals = mutableListOf<BlockArrival>()
        var clockMs = firstBlockDecodeMs
        var appendedMs = firstBlockAudioMs
        arrivals.add(BlockArrival(clockMs, appendedMs))

        var openTimeMs = -1L
        var openAudioMs = 0L
        if (gate.onReadResult(0L, clockMs, appendedMs, eof = false)) {
            openTimeMs = clockMs
            openAudioMs = appendedMs
        }

        while (appendedMs < totalDurationMs) {
            val readStart = clockMs
            clockMs += fullBlockDecodeMs
            appendedMs = (appendedMs + strideAudioMs).coerceAtMost(totalDurationMs)
            val eof = appendedMs >= totalDurationMs
            arrivals.add(BlockArrival(clockMs, appendedMs))
            if (gate.onReadResult(readStart, clockMs, appendedMs, eof)) {
                openTimeMs = clockMs
                openAudioMs = appendedMs
            }
        }

        assertTrue("Gate must open during hot 30s stream", openTimeMs > 0L)
        assertTrue("Discrete max-deficit gate must buffer >= 19,520ms (got $openAudioMs)", openAudioMs >= 19_520L)

        var availableBeforeBlock = openAudioMs
        for (arrival in arrivals) {
            if (arrival.readyMs <= openTimeMs) continue
            val consumedMs = arrival.readyMs - openTimeMs
            assertTrue(
                "Underrun at t=${arrival.readyMs}ms: consumed=${consumedMs}ms >= available=${availableBeforeBlock}ms",
                consumedMs < availableBeforeBlock,
            )
            availableBeforeBlock = arrival.audioMs
        }
        assertTrue(arrivals.last().readyMs - openTimeMs < totalDurationMs)
    }

    @Test
    fun xiaomi15HotDevice200msSliceDeliveryPreventsUnderruns() {
        val totalDurationMs = 30_000L
        val gate = StreamingStartGate(estimatedDurationMs = totalDurationMs)
        val blockSizes = listOf(4_160L, 3_840L, 3_840L, 3_840L, 3_840L, 3_840L, 3_840L, 2_800L)
        val blockTimes = listOf(4_900L, 5_750L, 5_750L, 5_750L, 5_750L, 5_750L, 5_750L, 5_750L)

        var clockMs = 0L
        var appendedMs = 0L
        var openedAtMs = -1L
        var openCount = 0

        for (i in blockSizes.indices) {
            val blockTarget = (appendedMs + blockSizes[i]).coerceAtMost(totalDurationMs)
            val blockReady = clockMs + blockTimes[i]
            var firstSlice = true
            while (appendedMs < blockTarget) {
                val readStart = if (firstSlice) clockMs else blockReady
                val readEnd = blockReady
                firstSlice = false
                appendedMs = (appendedMs + 200L).coerceAtMost(blockTarget)
                val eof = appendedMs >= totalDurationMs
                if (gate.onReadResult(readStart, readEnd, appendedMs, eof)) {
                    openCount++
                    openedAtMs = readEnd
                }
            }
            clockMs = blockReady
            if (openedAtMs > 0L && i < blockSizes.lastIndex) {
                val consumedBeforeNext = (clockMs + blockTimes[i + 1]) - openedAtMs
                assertTrue(
                    "Underrun before block ${i + 1}: consumed=${consumedBeforeNext}ms >= appended=${appendedMs}ms",
                    consumedBeforeNext < appendedMs,
                )
            }
        }
        assertEquals(1, openCount)
    }

    @Test
    fun nearRealtimeDecodeWithHeadroomUsesDiscreteMaxDeficit() {
        // decodeRtf = 0.88 -> blockTimeMs = 0.88 * 3840 * 1.15 = 3,886.08ms (> 3,840ms stride!)
        // Wait at least 3,886 + 1,500 margin; check zero underruns on 30s stream.
        val gate = StreamingStartGate(estimatedDurationMs = 30_000L)
        assertFalse(gate.onReadResult(0L, 3_500L, 4_160L, eof = false))
        // 3.84s * 0.88 = 3,379ms. At 8,000ms: rem=22,000ms, remBlocks=6,
        // maxDeficit = 6*3886.08 - 5*3840 = 4,116.48ms, req = 4,117 + 1,500 = 5,617ms <= 8,000ms -> opens!
        assertTrue(gate.onReadResult(3_500L, 6_879L, 8_000L, eof = false))
    }

    @Test
    fun slowGpuRtf3BuffersUntilDiscreteMaxDeficitFitsAndShortClipWaitsForEof() {
        val rtf3Gate = StreamingStartGate(estimatedDurationMs = 30_000L)
        // decodeRtf = 3.0 -> blockTimeMs = 3.0 * 3840 * 1.15 = 13,248ms
        assertFalse(rtf3Gate.onReadResult(0L, 10_000L, 4_160L, eof = false))
        assertFalse(rtf3Gate.onReadResult(10_000L, 21_520L, 8_000L, eof = false))   // rem=6 blocks
        assertFalse(rtf3Gate.onReadResult(21_520L, 33_040L, 11_840L, eof = false)) // rem=5 blocks
        assertFalse(rtf3Gate.onReadResult(33_040L, 44_560L, 15_680L, eof = false)) // rem=4 blocks
        assertFalse(rtf3Gate.onReadResult(44_560L, 56_080L, 19_520L, eof = false)) // rem=3 blocks, req=33,564
        // At 23,360ms: rem=6,640ms -> 2 blocks, maxDeficit = 2*13248 - 3840 = 22,656ms, req = 24,156ms > 23,360 -> WAIT!
        assertFalse(rtf3Gate.onReadResult(56_080L, 67_600L, 23_360L, eof = false))
        // At 27,200ms: rem=2,800ms -> 1 block, maxDeficit = 13,248ms, req = 14,748ms <= 27,200 -> OPEN!
        assertTrue(rtf3Gate.onReadResult(67_600L, 79_120L, 27_200L, eof = false))
        assertFalse(rtf3Gate.onReadResult(79_120L, 90_640L, 30_000L, eof = true))

        // On a 11.84s clip with decodeRtf = 3.0, non-EOF chunks stay below watermark until EOF.
        val eofGate = StreamingStartGate(estimatedDurationMs = 11_840L)
        assertFalse(eofGate.onReadResult(0L, 10_000L, 4_160L, eof = false))
        assertFalse(eofGate.onReadResult(10_000L, 21_520L, 8_000L, eof = false)) // rem=1 block, req=14,748 > 8,000
        assertTrue(eofGate.onReadResult(21_520L, 33_040L, 11_840L, eof = true))
        assertFalse(eofGate.onReadResult(33_040L, 33_040L, 11_840L, eof = true))
    }

    @Test
    fun short4160msClipOpensImmediatelyOnEof() {
        val gate = StreamingStartGate(estimatedDurationMs = 4_160L)
        assertTrue(gate.onReadResult(0L, 4_900L, 4_160L, eof = true))
        assertFalse(gate.onReadResult(4_900L, 4_900L, 4_160L, eof = true))

        val emptyGate = StreamingStartGate(estimatedDurationMs = 4_160L)
        assertFalse(emptyGate.onReadResult(0L, 500L, 0L, eof = true))
    }

    @Test
    fun multiWindow32sWaitsForEofAcrossWindow2DitGap() {
        val gate = StreamingStartGate(estimatedDurationMs = 32_000L)
        // Even with a very fast GPU (0.5x RTF), window 1 ends at 27.20s and window 2 DiT takes 56s.
        assertFalse(gate.onReadResult(0L, 1_500L, 4_160L, eof = false))
        assertFalse(gate.onReadResult(1_500L, 3_420L, 8_000L, eof = false))
        assertFalse(gate.onReadResult(3_420L, 5_340L, 11_840L, eof = false))
        assertFalse(gate.onReadResult(5_340L, 7_260L, 15_680L, eof = false))
        assertFalse(gate.onReadResult(7_260L, 9_180L, 19_520L, eof = false))
        assertFalse(gate.onReadResult(9_180L, 11_100L, 23_360L, eof = false))
        // End of window 1 (27.20s), still waiting for window 2 (56s DiT gap).
        assertFalse(gate.onReadResult(11_100L, 13_020L, 27_200L, eof = false))
        assertFalse(gate.onReadResult(13_020L, 69_020L, 31_040L, eof = false))
        assertFalse(gate.isOpened)
        // Opens strictly on EOF with zero cross-window underruns.
        assertTrue(gate.onReadResult(69_020L, 70_940L, 32_000L, eof = true))
        assertTrue(gate.isOpened)
        assertFalse(gate.onReadResult(70_940L, 70_940L, 32_000L, eof = true))
    }

    @Test
    fun inBlockSchedulingStallDoesNotFalseLatchOrOpenEarly() {
        // Hot GPU (5.75s per 3.84s block): block 1 delivers 200ms slices with 300ms and 500ms
        // scheduler stalls mid-block. Gate MUST NOT latch until appendedTotalMs >= 4,000ms.
        val gate = StreamingStartGate(estimatedDurationMs = 30_000L)
        assertFalse(gate.onReadResult(0L, 4_900L, 200L, eof = false))
        assertFalse(gate.onReadResult(4_900L, 5_200L, 400L, eof = false)) // 300ms stall inside block 1
        assertFalse(gate.onReadResult(5_200L, 5_700L, 600L, eof = false)) // 500ms stall inside block 1
        // Remaining slices of block 1 drain immediately to 4,160ms -> latches here.
        var appended = 600L
        while (appended < 4_160L) {
            appended = (appended + 200L).coerceAtMost(4_160L)
            assertFalse(gate.onReadResult(5_700L, 5_700L, appended, eof = false))
        }
        // Real slow block 2 (5.75s for 3.84s audio) -> stays closed and measures real RTF ~ 1.50.
        assertFalse(gate.onReadResult(5_700L, 11_450L, 8_000L, eof = false))
        assertFalse(gate.onReadResult(11_450L, 17_200L, 11_840L, eof = false))
        assertFalse(gate.onReadResult(17_200L, 22_950L, 15_680L, eof = false))
        // At 19,520ms (rem=10,480ms -> 3 blocks, req=13,658ms <= 19,520) -> opens safely.
        assertTrue(gate.onReadResult(22_950L, 28_700L, 19_520L, eof = false))
        assertFalse(gate.onReadResult(28_700L, 34_450L, 23_360L, eof = false))
    }

    @Test
    fun rollingTrimmedFirstBlockLatchesAt4000msAndMeasuresNextBlockCleanly() {
        // Without time heuristics, a trimmed 1.28s first block naturally latches when cumulative
        // audio reaches 5.12s (>= 4,000ms), and block 3 (5.12s -> 8.96s) measures exact decodeRtf.
        val slowGate = StreamingStartGate(estimatedDurationMs = 30_000L)
        assertFalse(slowGate.onReadResult(0L, 4_900L, 1_280L, eof = false))
        assertFalse(slowGate.onReadResult(4_900L, 10_650L, 5_120L, eof = false)) // latches at (10650, 5120)
        assertFalse(slowGate.onReadResult(10_650L, 16_400L, 8_960L, eof = false)) // req=21,975
        assertFalse(slowGate.onReadResult(16_400L, 22_150L, 12_800L, eof = false)) // req=19,203
        assertTrue(slowGate.onReadResult(22_150L, 27_900L, 16_640L, eof = false)) // req=16,430 <= 16,640 -> OPEN
        assertFalse(slowGate.onReadResult(27_900L, 33_650L, 20_480L, eof = false))
        // Fast GPU rolling trimmed: latches at 5.12s, opens immediately on block 3 (8.96s).
        val fastRollingGate = StreamingStartGate(estimatedDurationMs = 30_000L)
        assertFalse(fastRollingGate.onReadResult(0L, 1_800L, 1_280L, eof = false))
        assertFalse(fastRollingGate.onReadResult(1_800L, 3_300L, 5_120L, eof = false))
        assertTrue(fastRollingGate.onReadResult(3_300L, 4_800L, 8_960L, eof = false))
        assertFalse(fastRollingGate.onReadResult(4_800L, 6_300L, 12_800L, eof = false))
    }

    @Test
    fun unknownDurationSlowGpuUsesFallback16sBuffer() {
        val gate = StreamingStartGate(estimatedDurationMs = 0L)
        assertFalse(gate.onReadResult(0L, 4_900L, 4_160L, eof = false))
        assertFalse(gate.onReadResult(4_900L, 10_650L, 8_000L, eof = false))
        assertFalse(gate.onReadResult(10_650L, 16_400L, 11_840L, eof = false))
        assertFalse(gate.onReadResult(16_400L, 22_150L, 15_680L, eof = false))
        assertTrue(gate.onReadResult(22_150L, 27_900L, 19_520L, eof = false))
    }

    @Test
    fun rollingContinuation200msSlicesWaitsForEofWithZeroUnderruns() {
        // 128-frame rolling reference trims block 1 down to 2,880ms, followed by
        // stride-96 (3,840ms) blocks taking 5.75s each. With hasRollingReference = true,
        // the gate MUST wait conservatively for EOF instead of latching mid-block at 4,080ms.
        val totalDurationMs = 24_880L
        val blockSizes = listOf(2_880L, 3_840L, 3_840L, 3_840L, 3_840L, 3_840L, 2_800L)
        val blockTimes = listOf(4_900L, 5_750L, 5_750L, 5_750L, 5_750L, 5_750L, 5_750L)
        val gate = StreamingStartGate(
            estimatedDurationMs = totalDurationMs,
            hasRollingReference = true,
        )

        var clockMs = 0L
        var appendedMs = 0L
        var openedOnEof = false
        for (i in blockSizes.indices) {
            val blockTarget = (appendedMs + blockSizes[i]).coerceAtMost(totalDurationMs)
            val blockReady = clockMs + blockTimes[i]
            var firstSlice = true
            while (appendedMs < blockTarget) {
                val readStart = if (firstSlice) clockMs else blockReady
                val readEnd = blockReady
                firstSlice = false
                appendedMs = (appendedMs + 200L).coerceAtMost(blockTarget)
                val eof = appendedMs >= totalDurationMs
                val opened = gate.onReadResult(readStart, readEnd, appendedMs, eof)
                if (!eof) {
                    assertFalse("Rolling continuation must never open before EOF (appended=$appendedMs)", opened)
                } else {
                    assertTrue(opened)
                    openedOnEof = true
                }
            }
            clockMs = blockReady
        }
        assertTrue(openedOnEof)
    }

    @Test
    fun customSingleWindowMaxMsAppliesToShortWindowModels() {
        // E.g. 256-frame short window = 10,240ms.
        val shortWindowMs = 10_240L
        // 12s exceeds 10.24s -> must wait for EOF even on a fast GPU.
        val multiWinGate = StreamingStartGate(
            estimatedDurationMs = 12_000L,
            hasRollingReference = false,
            singleWindowMaxMs = shortWindowMs,
        )
        assertFalse(multiWinGate.onReadResult(0L, 1_000L, 4_160L, eof = false))
        assertFalse(multiWinGate.onReadResult(1_000L, 2_000L, 8_000L, eof = false))
        assertFalse(multiWinGate.onReadResult(2_000L, 3_000L, 11_840L, eof = false))
        assertTrue(multiWinGate.onReadResult(3_000L, 3_500L, 12_000L, eof = true))

        // 10s fits within 10.24s -> uses discrete fast watermark and opens before EOF.
        val singleWinGate = StreamingStartGate(
            estimatedDurationMs = 10_000L,
            hasRollingReference = false,
            singleWindowMaxMs = shortWindowMs,
        )
        assertFalse(singleWinGate.onReadResult(0L, 1_000L, 4_160L, eof = false))
        assertTrue(singleWinGate.onReadResult(1_000L, 2_000L, 8_000L, eof = false))
    }

    @Test
    fun shouldDispatchSnapshotDropsOutOfOrderSameGenEventSeq() {
        // Same generation: idle (seq=11) dispatched first, late playing heartbeat (seq=10) dropped.
        assertTrue(
            shouldDispatchSnapshot(
                capturedPlaybackGen = 4L,
                currentPlaybackGen = 4L,
                destroyed = false,
                onlyIfGenerating = false,
                currentState = "idle",
                eventSeq = 11L,
                lastDispatchedSeq = 9L,
            ),
        )
        assertFalse(
            shouldDispatchSnapshot(
                capturedPlaybackGen = 4L,
                currentPlaybackGen = 4L,
                destroyed = false,
                onlyIfGenerating = false,
                currentState = "idle",
                eventSeq = 10L,
                lastDispatchedSeq = 11L,
            ),
        )
        assertFalse(
            shouldDispatchSnapshot(
                capturedPlaybackGen = 4L,
                currentPlaybackGen = 4L,
                destroyed = false,
                onlyIfGenerating = false,
                currentState = "idle",
                eventSeq = 11L,
                lastDispatchedSeq = 11L,
            ),
        )
        // One-shot commands (remoteAction / prebufferCancelled) pass eventSeq = null
        // and MUST never be dropped by higher regular state eventSeq values.
        assertTrue(
            shouldDispatchSnapshot(
                capturedPlaybackGen = 4L,
                currentPlaybackGen = 4L,
                destroyed = false,
                onlyIfGenerating = false,
                currentState = "idle",
                eventSeq = null,
                lastDispatchedSeq = 100L,
            ),
        )
    }

    @Test
    fun aceV3BackToBackChunk1And2WhileNpuActiveDoesNotOpenPrematurely() {
        val gate = StreamingStartGate(
            estimatedDurationMs = 30_000L,
            streamStartMs = 1_000L,
        )
        // Cold text encode finishes at 1,500ms, ComposingLm starts.
        gate.onNpuActive(1_500L)
        // Window 1 NPU takes ~10s, then chunks 1 & 2 arrive back-to-back in 0ms while !npuReleased.
        assertFalse(gate.onReadResult(1_500L, 11_500L, 4_160L, eof = false, npuReleased = false))
        assertFalse(gate.onReadResult(11_500L, 11_500L, 8_000L, eof = false, npuReleased = false))
        assertFalse(gate.isOpened)
        // Once NPU releases (fast GPU), gate opens immediately.
        assertTrue(gate.onReadResult(11_500L, 11_500L, 8_000L, eof = false, npuReleased = true))
        assertTrue(gate.isOpened)
    }

    @Test
    fun aceV3FastMultiWindowStreamingSimulatesAll8BlocksWithZeroUnderrun() {
        // Exact discrete 256f/16ov/8lock 30s (750f) simulation:
        // onNpuActive=2s, windowNpu=10s (windows ready at 12s, 22s, 32s, 42s), Vulkan block=3.5s.
        val totalDurationMs = 30_000L
        val winReadyMs = longArrayOf(12_000L, 22_000L, 32_000L, 42_000L)
        val blockUnlockWin = intArrayOf(0, 0, 1, 1, 2, 2, 2, 3)
        val blockAudioAfter = longArrayOf(4_160L, 8_000L, 11_840L, 15_680L, 19_520L, 23_360L, 27_200L, 30_000L)
        val blockDecodeMs = 3_500L

        val gate = StreamingStartGate(estimatedDurationMs = totalDurationMs, streamStartMs = 1_000L)
        gate.onNpuActive(2_000L)

        var gpuFreeMs = 0L
        var openTimeMs = -1L
        var openAudioMs = 0L
        var openCount = 0
        val arrivals = ArrayList<Pair<Long, Long>>()

        for (i in blockAudioAfter.indices) {
            val startMs = maxOf(gpuFreeMs, winReadyMs[blockUnlockWin[i]])
            val endMs = startMs + blockDecodeMs
            gpuFreeMs = endMs
            val audioMs = blockAudioAfter[i]
            val eof = (i == blockAudioAfter.lastIndex)
            val npuRel = (blockUnlockWin[i] == winReadyMs.lastIndex)
            arrivals.add(endMs to audioMs)
            if (gate.onReadResult(startMs, endMs, audioMs, eof = eof, npuReleased = npuRel)) {
                openCount++
                openTimeMs = endMs
                openAudioMs = audioMs
            }
            if (i == 1) {
                // Must NOT prematurely open at 19s with 8,000ms buffered (would underrun at block 5!).
                assertFalse("Must NOT open at 19s with 8s buffered", gate.isOpened)
            }
        }

        assertEquals(1, openCount)
        assertTrue("Gate must open before EOF on fast ace-v3 stream", openTimeMs > 0L && openTimeMs < arrivals.last().first)

        // Verify zero underrun at every single one of the 8 discrete block arrivals through 30s EOF.
        var availableBeforeBlock = openAudioMs
        for ((readyMs, audioMs) in arrivals) {
            if (readyMs <= openTimeMs) continue
            val consumedMs = readyMs - openTimeMs
            assertTrue(
                "Underrun at t=${readyMs}ms: consumed=${consumedMs}ms >= available=${availableBeforeBlock}ms",
                consumedMs < availableBeforeBlock,
            )
            availableBeforeBlock = audioMs
        }
        assertTrue(arrivals.last().first - openTimeMs < totalDurationMs)
    }

    @Test
    fun aceV3SlowStudioMultiWindowWaitsSafelyWhileNpuActive() {
        val gate = StreamingStartGate(
            estimatedDurationMs = 30_000L,
            streamStartMs = 1_000L,
        )
        gate.onNpuActive(1_000L)
        // Studio window 1 NPU ~22s + first Vulkan block 4s -> ready at 27,000ms.
        assertFalse(gate.onReadResult(1_000L, 27_000L, 4_160L, eof = false, npuReleased = false))
        assertFalse(gate.onReadResult(27_000L, 31_000L, 8_000L, eof = false, npuReleased = false))
        assertFalse(gate.onReadResult(31_000L, 35_000L, 11_840L, eof = false, npuReleased = false))
        assertFalse(gate.isOpened)
        // Once final window finishes (npuReleased = true), GPU-only deficit allows opening safely.
        assertTrue(gate.onReadResult(35_000L, 39_000L, 15_680L, eof = false, npuReleased = true))
    }

    @Test
    fun aceV2SingleWindowNpuReleasedTrueAndMissingTimestampRefusesEarlyOpen() {
        // ace-v2 single-window (npuReleased = true) keeps exact existing GPU-only behavior.
        val v2Gate = StreamingStartGate(estimatedDurationMs = 30_000L, streamStartMs = 1_000L)
        assertFalse(v2Gate.onReadResult(0L, 1_600L, 4_160L, eof = false, npuReleased = true))
        assertTrue(v2Gate.onReadResult(1_600L, 3_400L, 8_000L, eof = false, npuReleased = true))

        // Missing streamStartMs / onNpuActive while !npuReleased refuses early open until npuReleased || eof.
        val noStartGate = StreamingStartGate(estimatedDurationMs = 30_000L, streamStartMs = 0L)
        assertFalse(noStartGate.onReadResult(0L, 1_600L, 4_160L, eof = false, npuReleased = false))
        assertFalse(noStartGate.onReadResult(1_600L, 3_400L, 8_000L, eof = false, npuReleased = false))
        assertTrue(noStartGate.onReadResult(3_400L, 3_400L, 8_000L, eof = true, npuReleased = false))
    }

    @Test
    fun aceV3CrossWindowNpuStallDoesNotShrinkEstWindowNpuMsOrOpenAtBlock4() {
        // Under ov16/redo8 (b6 unlocks on w2, b7 on w3), use window=15.5s so opening at
        // Block 4 (39.0s) genuinely underruns b7 (67.0s - 39.0s = 28.0s >= 27.2s available):
        // onNpuActive=2s, window=15.5s (windows ready at 17.5 / 33.0 / 48.5 / 64.0s), block=3.0s.
        val totalDurationMs = 30_000L
        val winReadyMs = longArrayOf(17_500L, 33_000L, 48_500L, 64_000L)
        val blockUnlockWin = intArrayOf(0, 0, 1, 1, 2, 2, 2, 3)
        val blockAudioAfter = longArrayOf(4_160L, 8_000L, 11_840L, 15_680L, 19_520L, 23_360L, 27_200L, 30_000L)
        val blockDecodeMs = 3_000L

        val gate = StreamingStartGate(estimatedDurationMs = totalDurationMs, streamStartMs = 1_000L)
        gate.onNpuActive(2_000L)

        var gpuFreeMs = 0L
        var openTimeMs = -1L
        var openAudioMs = 0L
        var openCount = 0
        val arrivals = ArrayList<Pair<Long, Long>>()

        for (i in blockAudioAfter.indices) {
            val startMs = maxOf(gpuFreeMs, winReadyMs[blockUnlockWin[i]])
            val endMs = startMs + blockDecodeMs
            gpuFreeMs = endMs
            val audioMs = blockAudioAfter[i]
            val eof = (i == blockAudioAfter.lastIndex)
            val npuRel = (blockUnlockWin[i] == winReadyMs.lastIndex)
            arrivals.add(endMs to audioMs)
            if (gate.onReadResult(startMs, endMs, audioMs, eof = eof, npuReleased = npuRel)) {
                openCount++
                openTimeMs = endMs
                openAudioMs = audioMs
            }
            if (i == 3) {
                assertFalse("Must NOT prematurely open at 39s (Block 4)", gate.isOpened)
            }
        }

        assertEquals(1, openCount)
        assertTrue("Gate must open before EOF", openTimeMs > 39_000L && openTimeMs < arrivals.last().first)

        // Verify zero underrun across all 8 discrete block arrivals through 62s EOF.
        var availableBeforeBlock = openAudioMs
        for ((readyMs, audioMs) in arrivals) {
            if (readyMs <= openTimeMs) continue
            val consumedMs = readyMs - openTimeMs
            assertTrue(
                "Underrun at t=${readyMs}ms: consumed=${consumedMs}ms >= available=${availableBeforeBlock}ms",
                consumedMs < availableBeforeBlock,
            )
            availableBeforeBlock = audioMs
        }
        assertTrue(arrivals.last().first - openTimeMs < totalDurationMs)
    }

    @Test
    fun aceV3Exact320FrameAlignmentBudgets3DecodesNot4() {
        // Discriminating Astra R4 case: 320f = 12,800ms, onNpuActive=1s, w0=11.3s, w1=21.6s,
        // block=4.8s (inflated=5.52s). Exact 3-block deadline at 20.9s:
        // (21,600 + 5,520 - 20,900) + 1,500 = 7,720ms <= 8,000ms -> MUST open (true).
        // Both a phantom 4th decode AND approximate requiredGpuBufferMs=8,700ms would fail!
        val gate = StreamingStartGate(estimatedDurationMs = 12_800L, streamStartMs = 1_000L)
        gate.onNpuActive(1_000L)
        assertFalse(gate.onReadResult(11_300L, 16_100L, 4_160L, eof = false, npuReleased = false))
        assertTrue(gate.onReadResult(16_100L, 20_900L, 8_000L, eof = false, npuReleased = false))
        assertTrue(gate.isOpened)
        // 3rd (final) block arrives at 21,600 + 4,800 = 26,400ms: consumed=5,500ms < 8,000ms.
        val block3ReadyMs = 21_600L + 4_800L
        assertTrue(block3ReadyMs - 20_900L < 8_000L)
        assertFalse(gate.onReadResult(21_600L, block3ReadyMs, 12_800L, eof = true, npuReleased = true))
    }

    @Test
    fun startGateCoordinatorLatchesNpuReleasedAcrossStaleOnChunkSample() {
        // Unknown duration requires BOTH npuReleased == true AND post-first PCM to open.
        val coord = StartGateCoordinator(estimatedDurationMs = 0L, streamStartMs = 0L)
        var openCount = 0

        // Block 1 latches first-block baseline (not enough post-first PCM yet).
        assertFalse(
            coord.onChunk(
                readStartMs = 1_000L,
                readEndMs = 5_000L,
                appendedTotalMs = 4_160L,
                eof = false,
                npuReleased = false,
                onOpened = { openCount++ },
            ),
        )

        // Poller delivers NPU release before Block 2 arrives: cannot open yet on 4,160ms,
        // but must monotonically latch npuReleased inside the coordinator lock.
        assertFalse(coord.onNpuReleased(onOpened = { openCount++ }))
        assertFalse(coord.isOpened)
        assertEquals(0, openCount)

        // Block 2 enters lock with a stale pre-lock sample npuReleased = false:
        // must still open via latched npuReleased and invoke onOpened strictly once.
        assertTrue(
            coord.onChunk(
                readStartMs = 5_000L,
                readEndMs = 6_500L,
                appendedTotalMs = 8_000L,
                eof = false,
                npuReleased = false,
                onOpened = { openCount++ },
            ),
        )
        assertTrue(coord.isOpened)
        assertEquals(1, openCount)

        // Subsequent calls must not re-fire onOpened.
        assertFalse(coord.onNpuReleased(onOpened = { openCount++ }))
        assertFalse(
            coord.onChunk(
                readStartMs = 6_500L,
                readEndMs = 8_000L,
                appendedTotalMs = 11_840L,
                eof = true,
                npuReleased = true,
                onOpened = { openCount++ },
            ),
        )
        assertEquals(1, openCount)
    }

    @Test
    fun startGateCoordinatorOpensWhenNpuReleasedAfterSufficientChunk() {
        val coord = StartGateCoordinator(estimatedDurationMs = 0L, streamStartMs = 0L)
        var openCount = 0

        assertFalse(
            coord.onChunk(
                readStartMs = 1_000L,
                readEndMs = 5_000L,
                appendedTotalMs = 4_160L,
                eof = false,
                npuReleased = false,
                onOpened = { openCount++ },
            ),
        )
        assertFalse(
            coord.onChunk(
                readStartMs = 5_000L,
                readEndMs = 6_500L,
                appendedTotalMs = 8_000L,
                eof = false,
                npuReleased = false,
                onOpened = { openCount++ },
            ),
        )
        assertEquals(0, openCount)

        // NPU release re-evaluates using atomically latched chunk timing/duration.
        assertTrue(coord.onNpuReleased(onOpened = { openCount++ }))
        assertTrue(coord.isOpened)
        assertEquals(1, openCount)
    }

    @Test
    fun isLmActiveProgressAcceptsOnlyActiveComposingLmStage() {
        assertFalse(isLmActiveProgress(stageCode = 0L, stageCurrent = 0L))
        assertFalse(isLmActiveProgress(stageCode = 0L, stageCurrent = 2L))
        assertFalse(isLmActiveProgress(stageCode = 1L, stageCurrent = 0L))
        assertTrue(isLmActiveProgress(stageCode = 1L, stageCurrent = 1L))
        assertTrue(isLmActiveProgress(stageCode = 1L, stageCurrent = 240L))
        assertFalse(isLmActiveProgress(stageCode = 2L, stageCurrent = 1L))
        assertFalse(isLmActiveProgress(stageCode = 3L, stageCurrent = 1L))
        assertFalse(isLmActiveProgress(stageCode = 4L, stageCurrent = 1L))
    }

    @Test
    fun rc16ColdStartAndCrossWindowIdleDoNotInflateWindowOrGpuEstimate() {
        // Real rc.16 timeline (704f = 28,160ms):
        //   5.5s cold text_enc + 1.3s prefill = 6.8s (must NOT pollute estWindowNpuMs)
        //   3 x 11.0s NPU windows (ready at 17.8s, 28.8s, 39.8s)
        //   2.5s/block Vulkan GPU decode (blocks: 20.3, 22.8, 31.3, 33.8, 42.3, 44.8, 47.3s)
        val totalDurationMs = 28_160L
        val coldStartMs = 6_800L
        val winReadyMs = longArrayOf(17_800L, 28_800L, 39_800L)
        val blockUnlockWin = intArrayOf(0, 0, 1, 1, 2, 2, 2)
        val blockAudioAfter = longArrayOf(4_160L, 8_000L, 11_840L, 15_680L, 19_520L, 23_360L, 28_160L)
        val blockDecodeMs = 2_500L

        val gate = StreamingStartGate(estimatedDurationMs = totalDurationMs, streamStartMs = 1L)
        // Only ComposingLm (stage=1, cur>0) invokes onNpuActive after 5.5s text_enc + 1.3s prefill.
        gate.onNpuActive(coldStartMs)

        var gpuFreeMs = 0L
        var openTimeMs = -1L
        var openAudioMs = 0L
        var openBlock = -1
        var openCount = 0
        val arrivals = ArrayList<Pair<Long, Long>>()

        for (i in blockAudioAfter.indices) {
            val startMs = maxOf(gpuFreeMs, winReadyMs[blockUnlockWin[i]])
            val endMs = startMs + blockDecodeMs
            gpuFreeMs = endMs
            val audioMs = blockAudioAfter[i]
            val eof = (i == blockAudioAfter.lastIndex)
            val npuRel = (blockUnlockWin[i] == winReadyMs.lastIndex)
            arrivals.add(endMs to audioMs)
            if (gate.onReadResult(startMs, endMs, audioMs, eof = eof, npuReleased = npuRel)) {
                openCount++
                openTimeMs = endMs
                openAudioMs = audioMs
                openBlock = i
            }
        }

        assertEquals(1, openCount)
        // Must open at blk 2 (31.3s) — NOT blk 1 (would underrun at 30.8s) and NOT blk 4 (42.3s)!
        assertEquals("Should open at blk 2 once win 1 completes", 2, openBlock)
        assertEquals(31_300L, openTimeMs)

        // Zero underruns across all remaining discrete arrivals through 28.16s EOF.
        var availableBeforeBlock = openAudioMs
        for ((readyMs, audioMs) in arrivals) {
            if (readyMs <= openTimeMs) continue
            val consumedMs = readyMs - openTimeMs
            assertTrue(
                "Underrun at t=${readyMs}ms: consumed=${consumedMs}ms >= available=${availableBeforeBlock}ms",
                consumedMs < availableBeforeBlock,
            )
            availableBeforeBlock = audioMs
        }
        assertTrue(arrivals.last().first - openTimeMs < totalDurationMs)
    }

    @Test
    fun prewarmedRc16OpensAt25800msWithZeroUnderrun() {
        // With channel text_enc prewarmed (0ms), only 1.3s prefill + 3x11s windows + 2.5s/blk GPU:
        //   winReadyMs = [12.3s, 23.3s, 34.3s], blk 2 arrives at 25.8s -> TTFA 25.8s (vs 45.3s!).
        val totalDurationMs = 28_160L
        val winReadyMs = longArrayOf(12_300L, 23_300L, 34_300L)
        val blockUnlockWin = intArrayOf(0, 0, 1, 1, 2, 2, 2)
        val blockAudioAfter = longArrayOf(4_160L, 8_000L, 11_840L, 15_680L, 19_520L, 23_360L, 28_160L)
        val blockDecodeMs = 2_500L

        val gate = StreamingStartGate(estimatedDurationMs = totalDurationMs, streamStartMs = 1L)
        gate.onNpuActive(1_300L)

        var gpuFreeMs = 0L
        var openTimeMs = -1L
        var openAudioMs = 0L
        val arrivals = ArrayList<Pair<Long, Long>>()

        for (i in blockAudioAfter.indices) {
            val startMs = maxOf(gpuFreeMs, winReadyMs[blockUnlockWin[i]])
            val endMs = startMs + blockDecodeMs
            gpuFreeMs = endMs
            val audioMs = blockAudioAfter[i]
            arrivals.add(endMs to audioMs)
            if (gate.onReadResult(startMs, endMs, audioMs, eof = i == blockAudioAfter.lastIndex, npuReleased = blockUnlockWin[i] == winReadyMs.lastIndex)) {
                openTimeMs = endMs
                openAudioMs = audioMs
            }
        }

        assertEquals(25_800L, openTimeMs)
        var availableBeforeBlock = openAudioMs
        for ((readyMs, audioMs) in arrivals) {
            if (readyMs <= openTimeMs) continue
            assertTrue(readyMs - openTimeMs < availableBeforeBlock)
            availableBeforeBlock = audioMs
        }
    }

    @Test
    fun multiWindowThermalSlowdownExpandsWindowEstimateAndPreventsUnderrun() {
        // win 0 = 11.0s (12.3s), win 1 slows down to 13.0s (25.3s), win 2 = 13.0s (38.3s),
        // GPU = 2.5s/blk. Gate must incorporate the observed 13.0s window delta.
        val totalDurationMs = 28_160L
        val winReadyMs = longArrayOf(12_300L, 25_300L, 38_300L)
        val blockUnlockWin = intArrayOf(0, 0, 1, 1, 2, 2, 2)
        val blockAudioAfter = longArrayOf(4_160L, 8_000L, 11_840L, 15_680L, 19_520L, 23_360L, 28_160L)
        val blockDecodeMs = 2_500L

        val gate = StreamingStartGate(estimatedDurationMs = totalDurationMs, streamStartMs = 1L)
        gate.onNpuActive(1_300L)

        var gpuFreeMs = 0L
        var openTimeMs = -1L
        var openAudioMs = 0L
        val arrivals = ArrayList<Pair<Long, Long>>()

        for (i in blockAudioAfter.indices) {
            val startMs = maxOf(gpuFreeMs, winReadyMs[blockUnlockWin[i]])
            val endMs = startMs + blockDecodeMs
            gpuFreeMs = endMs
            val audioMs = blockAudioAfter[i]
            arrivals.add(endMs to audioMs)
            if (gate.onReadResult(startMs, endMs, audioMs, eof = i == blockAudioAfter.lastIndex, npuReleased = blockUnlockWin[i] == winReadyMs.lastIndex)) {
                openTimeMs = endMs
                openAudioMs = audioMs
            }
        }

        assertTrue("Gate must open before EOF under thermal slowdown", openTimeMs > 0L && openTimeMs < arrivals.last().first)
        var availableBeforeBlock = openAudioMs
        for ((readyMs, audioMs) in arrivals) {
            if (readyMs <= openTimeMs) continue
            val consumedMs = readyMs - openTimeMs
            assertTrue(
                "Underrun at t=${readyMs}ms: consumed=${consumedMs}ms >= available=${availableBeforeBlock}ms",
                consumedMs < availableBeforeBlock,
            )
            availableBeforeBlock = audioMs
        }
    }

    @Test
    fun rc16Warm12sWindowsOpenAtBlk2NotBlk4() {
        // Warm 12s windows + 5.5s text_enc + 1.3s prefill + 2.5s GPU:
        // Previously blk 2/3 failed because cross-window NPU wait inflated rawBlockMs from 2.5s to 6.0s/4.83s!
        val totalDurationMs = 28_160L
        val winReadyMs = longArrayOf(18_800L, 30_800L, 42_800L)
        val blockUnlockWin = intArrayOf(0, 0, 1, 1, 2, 2, 2)
        val blockAudioAfter = longArrayOf(4_160L, 8_000L, 11_840L, 15_680L, 19_520L, 23_360L, 28_160L)
        val blockDecodeMs = 2_500L

        val gate = StreamingStartGate(estimatedDurationMs = totalDurationMs, streamStartMs = 1L)
        gate.onNpuActive(6_800L)

        var gpuFreeMs = 0L
        var openTimeMs = -1L
        var openAudioMs = 0L
        var openBlock = -1
        val arrivals = ArrayList<Pair<Long, Long>>()

        for (i in blockAudioAfter.indices) {
            val startMs = maxOf(gpuFreeMs, winReadyMs[blockUnlockWin[i]])
            val endMs = startMs + blockDecodeMs
            gpuFreeMs = endMs
            val audioMs = blockAudioAfter[i]
            arrivals.add(endMs to audioMs)
            if (gate.onReadResult(startMs, endMs, audioMs, eof = i == blockAudioAfter.lastIndex, npuReleased = blockUnlockWin[i] == winReadyMs.lastIndex)) {
                openTimeMs = endMs
                openAudioMs = audioMs
                openBlock = i
            }
        }

        assertEquals(2, openBlock)
        assertEquals(33_300L, openTimeMs)
        var availableBeforeBlock = openAudioMs
        for ((readyMs, audioMs) in arrivals) {
            if (readyMs <= openTimeMs) continue
            assertTrue(readyMs - openTimeMs < availableBeforeBlock)
            availableBeforeBlock = audioMs
        }
    }

    private fun runSlicedMultiWindowSimulation(
        totalDurationMs: Long,
        onNpuActiveMs: Long,
        winReadyMs: LongArray,
        blockUnlockWin: IntArray,
        blockAudioAfter: LongArray,
        blockDecodeMs: Long,
        sliceMs: Long = 200L,
    ): Triple<Int, Long, List<Pair<Long, Long>>> {
        val gate = StreamingStartGate(estimatedDurationMs = totalDurationMs, streamStartMs = 1L)
        gate.onNpuActive(onNpuActiveMs)

        var gpuFreeMs = 0L
        var appendedMs = 0L
        var openBlock = -1
        var openTimeMs = -1L
        var openAudioMs = 0L
        var openCount = 0
        val arrivals = ArrayList<Pair<Long, Long>>()

        for (i in blockAudioAfter.indices) {
            val blockStart = maxOf(gpuFreeMs, winReadyMs[blockUnlockWin[i]])
            val blockReady = blockStart + blockDecodeMs
            gpuFreeMs = blockReady
            val blockTarget = blockAudioAfter[i]
            val npuRel = (blockUnlockWin[i] == winReadyMs.lastIndex)
            arrivals.add(blockReady to blockTarget)

            // Match real JNI 200 ms max reads: blocking first slice carries (blockStart, blockReady),
            // subsequent buffered slices (including the 160 ms block-0 tail and 40 ms stride tails)
            // drain immediately at blockReady.
            var firstSlice = true
            while (appendedMs < blockTarget) {
                val readStart = if (firstSlice) blockStart else blockReady
                firstSlice = false
                appendedMs = (appendedMs + sliceMs).coerceAtMost(blockTarget)
                val eof = (i == blockAudioAfter.lastIndex && appendedMs >= blockTarget)
                if (gate.onReadResult(readStart, blockReady, appendedMs, eof = eof, npuReleased = npuRel)) {
                    openCount++
                    openBlock = i
                    openTimeMs = blockReady
                    openAudioMs = appendedMs
                }
            }
        }

        assertEquals("Gate must open strictly once", 1, openCount)
        var availableBeforeBlock = openAudioMs
        for ((readyMs, audioMs) in arrivals) {
            if (readyMs <= openTimeMs) continue
            val consumedMs = readyMs - openTimeMs
            assertTrue(
                "Underrun at t=${readyMs}ms: consumed=${consumedMs}ms >= available=${availableBeforeBlock}ms",
                consumedMs < availableBeforeBlock,
            )
            availableBeforeBlock = audioMs
        }
        assertTrue(
            "EOF must arrive before playback ends: ${arrivals.last().first - openTimeMs}ms < ${totalDurationMs}ms",
            arrivals.last().first - openTimeMs < totalDurationMs,
        )
        return Triple(openBlock, openTimeMs, arrivals)
    }

    @Test
    fun slice200msWith160msTailFastGpuMeasuresExactBlockAndOpensAtBlk2() {
        // Real 704f (28,160 ms) rc.16 timeline with 200 ms JNI reads + 160 ms tail on block 0
        // and 40 ms tails on stride blocks 1..5. Fast GPU = 2.5 s/block.
        val (openBlock, openTimeMs, _) = runSlicedMultiWindowSimulation(
            totalDurationMs = 28_160L,
            onNpuActiveMs = 6_800L,
            winReadyMs = longArrayOf(17_800L, 28_800L, 39_800L),
            blockUnlockWin = intArrayOf(0, 0, 1, 1, 2, 2, 2),
            blockAudioAfter = longArrayOf(4_160L, 8_000L, 11_840L, 15_680L, 19_520L, 23_360L, 28_160L),
            blockDecodeMs = 2_500L,
        )
        assertEquals("Must open at blk 2 (31.3s) under 200 ms slicing", 2, openBlock)
        assertEquals(31_300L, openTimeMs)
    }

    @Test
    fun slice200msWith160msTailSlowGpu704f11sWindowDoesNotOpenAt23sOrUnderrun() {
        // Regression for Astra R1 P1: 704f / 11s NPU windows / 6s slow GPU with 200 ms JNI slices
        // + 160 ms tail on block 0. Previously 4,160 ms was skipped during the early return after
        // latching at 4,000 ms, corrupting maxSameWindowBlockMs to 0 ms and falsely opening at 23s
        // (underrunning at blk 3 at 35s).
        val (openBlock, openTimeMs, _) = runSlicedMultiWindowSimulation(
            totalDurationMs = 28_160L,
            onNpuActiveMs = 1L,
            winReadyMs = longArrayOf(11_000L, 22_000L, 33_000L),
            blockUnlockWin = intArrayOf(0, 0, 1, 1, 2, 2, 2),
            blockAudioAfter = longArrayOf(4_160L, 8_000L, 11_840L, 15_680L, 19_520L, 23_360L, 28_160L),
            blockDecodeMs = 6_000L,
        )
        assertTrue("Must NOT falsely open at 23s (blk 1), got blk=$openBlock t=${openTimeMs}ms", openTimeMs > 23_000L)
        assertTrue("Must open after blk 2+, got blk=$openBlock", openBlock >= 2)
    }

    @Test
    fun withIsBackgroundFlagInsertsOverridesAndPreservesTypesAndEscaping() {
        val base = """{"caption":"warm \"lofi\"\nbeat","duration_secs":28.16,"seed":18446744073709551615,"continue_rolling":false}"""
        val bg = io.bellbird.tts.music.withIsBackgroundFlag(base, isBackground = true)
        assertTrue(bg.contains("\"is_background\":true"))
        assertTrue(bg.contains("\"seed\":18446744073709551615"))
        assertTrue(bg.contains("\"caption\":\"warm \\\"lofi\\\"\\nbeat\""))

        val fg = io.bellbird.tts.music.withIsBackgroundFlag(bg, isBackground = false)
        assertTrue(fg.contains("\"is_background\":false"))
        assertFalse(fg.contains("\"is_background\":true"))
        assertTrue(fg.contains("\"seed\":18446744073709551615"))

        // Nested object containing matching key must remain untouched.
        val nested = """{"meta":{"is_background":false},"seed":18446744073709551615}"""
        val nestedOut = io.bellbird.tts.music.withIsBackgroundFlag(nested, isBackground = true)
        assertTrue(nestedOut.contains("\"meta\":{\"is_background\":false}"))
        assertTrue(nestedOut.endsWith(",\"is_background\":true}"))

        // Duplicate top-level keys are both updated so every parser observes the target flag.
        val dup = """{"is_background":false,"seed":18446744073709551615,"is_background":true}"""
        assertEquals(
            """{"is_background":false,"seed":18446744073709551615,"is_background":false}""",
            io.bellbird.tts.music.withIsBackgroundFlag(dup, isBackground = false),
        )

        // Empty object inserts cleanly.
        assertEquals("""{"is_background":true}""", io.bellbird.tts.music.withIsBackgroundFlag("{}", isBackground = true))

        // Idempotent when flag already matches.
        assertEquals(bg, io.bellbird.tts.music.withIsBackgroundFlag(bg, isBackground = true))

        // Malformed JSON passes through untouched.
        assertEquals("{bad", io.bellbird.tts.music.withIsBackgroundFlag("{bad", isBackground = true))
    }

    private data class ProgressPoll(
        val timeMs: Long,
        val stageCode: Long,
        val stageCurrent: Long,
        val stageTotal: Long = 0L,
    )

    private fun runSliced256Simulation(
        totalDurationMs: Long,
        onNpuActiveMs: Long,
        winReadyMs: LongArray,
        blockDecodeMs: Long,
        autoDetect: Boolean,
        sliceMs: Long = 200L,
        explicitFlag256: Boolean = false,
        reportWin1Progress: Boolean = true,
        customPolls: List<ProgressPoll>? = null,
        stallAtAudioMs: Long = -1L,
        stallDurationMs: Long = 0L,
    ): Triple<Int, Long, List<Pair<Long, Long>>> {
        // Under ov16/redo8 on 704f (fin=[248, 488, 704]), Vulkan 256f unlocks BOTH chunk 0 (256f)
        // and chunk 1 (480f) on window 1!
        val blockUnlockWin = intArrayOf(1, 1, 2)
        val blockAudioAfter = longArrayOf(9_280L, 18_240L, totalDurationMs)
        val coord = StartGateCoordinator(
            estimatedDurationMs = totalDurationMs,
            streamStartMs = 1L,
            nowMs = { 0L },
            decoderChunkFrames = if (autoDetect) StreamingStartGate.DECODER_CHUNK_FRAMES else StreamingStartGate.DECODER_CHUNK_FRAMES_256,
            autoDetectChunk256 = autoDetect,
        )
        if (explicitFlag256) {
            coord.onDecoderChunkMode(true)
        }
        coord.onNpuActive(onNpuActiveMs)

        // Merge block arrivals, progress polls, and NPU release chronologically.
        data class Event(val timeMs: Long, val kind: String, val blockIdx: Int = -1, val poll: ProgressPoll? = null)
        val events = ArrayList<Event>()
        if (customPolls != null) {
            for (p in customPolls) {
                events.add(Event(p.timeMs, "poll", poll = p))
            }
        } else if (reportWin1Progress) {
            events.add(Event(winReadyMs[1], "poll", poll = ProgressPoll(winReadyMs[1], stageCode = 1L, stageCurrent = 496L)))
        }
        var gpuFreeMs = 0L
        val blockStarts = LongArray(blockAudioAfter.size)
        for (i in blockAudioAfter.indices) {
            val bs = maxOf(gpuFreeMs, winReadyMs[blockUnlockWin[i]])
            val be = bs + blockDecodeMs
            gpuFreeMs = be
            blockStarts[i] = bs
            events.add(Event(be, "block", i))
        }
        val npuRelMs = winReadyMs.last()
        events.add(Event(npuRelMs, "npu_rel"))
        events.sortWith(
            compareBy<Event> { it.timeMs }.thenBy {
                when (it.kind) {
                    "poll" -> 0
                    "block" -> 1
                    else -> 2
                }
            },
        )

        var appendedMs = 0L
        var npuReleased = false
        var openBlock = -1
        var openTimeMs = -1L
        var openAudioMs = 0L
        var openCount = 0
        var stallApplied = false
        val arrivals = ArrayList<Pair<Long, Long>>()

        for (ev in events) {
            when (ev.kind) {
                "poll" -> {
                    val p = ev.poll!!
                    coord.onProgress(p.stageCode, p.stageCurrent, p.timeMs, p.stageTotal)
                }
                "npu_rel" -> {
                    npuReleased = true
                    if (coord.onNpuReleased(npuReleased = true, fallbackReadEndMs = ev.timeMs)) {
                        openCount++
                        openTimeMs = ev.timeMs
                        openAudioMs = appendedMs
                    }
                }
                else -> {
                    val i = ev.blockIdx
                    val blockTarget = blockAudioAfter[i]
                    var stallShift = 0L
                    var firstSlice = true
                    var lastSliceEnd = ev.timeMs
                    while (appendedMs < blockTarget) {
                        val readStart = if (firstSlice) blockStarts[i] else lastSliceEnd
                        firstSlice = false
                        val nextAppended = (appendedMs + sliceMs).coerceAtMost(blockTarget)
                        if (!stallApplied && stallAtAudioMs in (appendedMs + 1)..nextAppended && stallDurationMs > 0L) {
                            stallApplied = true
                            stallShift += stallDurationMs
                        }
                        appendedMs = nextAppended
                        lastSliceEnd = ev.timeMs + stallShift
                        val eof = (i == blockAudioAfter.lastIndex && appendedMs >= blockTarget)
                        if (coord.onChunk(readStart, lastSliceEnd, appendedMs, eof = eof, npuReleased = npuReleased)) {
                            openCount++
                            openBlock = i
                            openTimeMs = lastSliceEnd
                            openAudioMs = appendedMs
                        }
                    }
                    arrivals.add(ev.timeMs to blockTarget)
                }
            }
        }

        assertEquals("Gate must open strictly once", 1, openCount)
        var availableBeforeBlock = openAudioMs
        for ((readyMs, audioMs) in arrivals) {
            if (readyMs <= openTimeMs) continue
            val consumedMs = readyMs - openTimeMs
            assertTrue(
                "Underrun at t=${readyMs}ms: consumed=${consumedMs}ms >= available=${availableBeforeBlock}ms",
                consumedMs < availableBeforeBlock,
            )
            availableBeforeBlock = audioMs
        }
        assertTrue(
            "EOF must arrive before playback ends: ${arrivals.last().first - openTimeMs}ms < ${totalDurationMs}ms",
            arrivals.last().first - openTimeMs < totalDurationMs,
        )
        return Triple(openBlock, openTimeMs, arrivals)
    }

    @Test
    fun vocoder256f704fColdAndWarmAceV4OpenAtNpuReleaseWithZeroUnderrun() {
        // Cold ace-v4 with normal windows [9.5, 18.5, 27.5]s and 5.75s/block GPU:
        // opens immediately at npuReleased = 27.5s (saves 5.75s vs waiting for blk1) with 0 underrun.
        val (_, coldOpenMs, _) = runSliced256Simulation(
            totalDurationMs = 28_160L,
            onNpuActiveMs = 1_000L,
            winReadyMs = longArrayOf(9_500L, 18_500L, 27_500L),
            blockDecodeMs = 5_750L,
            autoDetect = true,
            explicitFlag256 = true,
            reportWin1Progress = true,
        )
        assertEquals(27_500L, coldOpenMs)

        // Warm ace-v4: w=[11, 21, 31]s, GPU 6.5s/block -> opens at 31.0s with zero underrun.
        val (_, warmOpenMs, _) = runSliced256Simulation(
            totalDurationMs = 28_160L,
            onNpuActiveMs = 1_000L,
            winReadyMs = longArrayOf(11_000L, 21_000L, 31_000L),
            blockDecodeMs = 6_500L,
            autoDetect = true,
            explicitFlag256 = true,
            reportWin1Progress = true,
        )
        assertEquals(31_000L, warmOpenMs)
    }

    @Test
    fun vocoder256f704fSlowGpuWaitsForBlock1WithZeroUnderrun() {
        // Under ov16/redo8, blk1 unlocks on window 1 (21s) so it starts immediately at 29.0s -> 37.0s
        // (2s faster than ov32/redo16 where blk1 waited for window 2 at 31s -> 39s).
        val (blk8, open8, _) = runSliced256Simulation(
            totalDurationMs = 28_160L,
            onNpuActiveMs = 1_000L,
            winReadyMs = longArrayOf(11_000L, 21_000L, 31_000L),
            blockDecodeMs = 8_000L,
            autoDetect = false,
            reportWin1Progress = true,
        )
        assertEquals(1, blk8)
        assertEquals(37_000L, open8)

        // Very slow GPU 10.0s/block -> blk0 arrives at 29.0s (after NPU release at 28.0s) -> waits for blk1 (39.0s).
        val (blk10, open10, _) = runSliced256Simulation(
            totalDurationMs = 28_160L,
            onNpuActiveMs = 1_000L,
            winReadyMs = longArrayOf(10_000L, 19_000L, 28_000L),
            blockDecodeMs = 10_000L,
            autoDetect = true,
            explicitFlag256 = true,
            reportWin1Progress = true,
        )
        assertEquals(1, blk10)
        assertEquals(39_000L, open10)
    }

    @Test
    fun vocoder256f201msJitterAt4000msNeverMisclassifiesAs128fOrUnderruns() {
        // Astra R1 P1 #3 exact counterexample: [10000, 19000, 28000], 10s GPU, 201 ms stall at 4000 ms.
        // Without explicit flag (auto-detect fallback): must NOT misclassify as 128f or open at 29201 ms.
        val (blkAuto, openAuto, _) = runSliced256Simulation(
            totalDurationMs = 28_160L,
            onNpuActiveMs = 1_000L,
            winReadyMs = longArrayOf(10_000L, 19_000L, 28_000L),
            blockDecodeMs = 10_000L,
            autoDetect = true,
            explicitFlag256 = false,
            reportWin1Progress = false,
            stallAtAudioMs = 4_200L,
            stallDurationMs = 201L,
        )
        assertEquals(1, blkAuto)
        assertTrue("Must not open before blk1 (39s), got ${openAuto}ms", openAuto >= 39_000L)

        // With explicit BELLBIRD_MUSIC_FLAG_DECODER_256: even a 3,000 ms OS stall at 4,000 ms cannot misclassify.
        val (blkExplicit, openExplicit, _) = runSliced256Simulation(
            totalDurationMs = 28_160L,
            onNpuActiveMs = 1_000L,
            winReadyMs = longArrayOf(10_000L, 19_000L, 28_000L),
            blockDecodeMs = 10_000L,
            autoDetect = true,
            explicitFlag256 = true,
            reportWin1Progress = true,
            stallAtAudioMs = 4_200L,
            stallDurationMs = 3_000L,
        )
        assertEquals(1, blkExplicit)
        assertTrue("Must wait for blk1 (39s), got ${openExplicit}ms", openExplicit >= 39_000L)
    }

    @Test
    fun vocoder256fUnevenWindowsSlowGpuNeverUnderruns() {
        // Uneven windows [10000, 19000, 34000], 10s GPU.
        // Under ov16/redo8, blk1 unlocks on window 1 (19s) so it completes at 39s (5s faster than 44s!)
        // with zero underrun (blk2 completes at 49s, consumed=10s < 18.24s).
        val (blkObs, openObs, _) = runSliced256Simulation(
            totalDurationMs = 28_160L,
            onNpuActiveMs = 1_000L,
            winReadyMs = longArrayOf(10_000L, 19_000L, 34_000L),
            blockDecodeMs = 10_000L,
            autoDetect = true,
            explicitFlag256 = true,
            reportWin1Progress = true,
        )
        assertEquals(1, blkObs)
        assertEquals(39_000L, openObs)

        // Without observed win1 timestamp: refuses linear extrapolation and waits safely for blk1 (39000).
        val (blkUnobs, openUnobs, _) = runSliced256Simulation(
            totalDurationMs = 28_160L,
            onNpuActiveMs = 1_000L,
            winReadyMs = longArrayOf(10_000L, 19_000L, 34_000L),
            blockDecodeMs = 10_000L,
            autoDetect = true,
            explicitFlag256 = true,
            reportWin1Progress = false,
        )
        assertEquals(1, blkUnobs)
        assertEquals(39_000L, openUnobs)
    }

    @Test
    fun vocoder256fDelayedPollCounterexampleNeverUnderruns() {
        // Case 1: With prior pre-unlock LM poll at 18000ms (current=450 <= 496) -> waits safely for blk1 (39000ms).
        val (blkWithPre, openWithPre, _) = runSliced256Simulation(
            totalDurationMs = 28_160L,
            onNpuActiveMs = 1_000L,
            winReadyMs = longArrayOf(10_000L, 19_000L, 34_000L),
            blockDecodeMs = 10_000L,
            autoDetect = true,
            explicitFlag256 = true,
            customPolls = listOf(
                ProgressPoll(18_000L, stageCode = 1L, stageCurrent = 450L),
                ProgressPoll(23_000L, stageCode = 1L, stageCurrent = 570L),
            ),
        )
        assertEquals(1, blkWithPre)
        assertEquals(39_000L, openWithPre)

        // Case 2: With prior pre-unlock RenderingFlow poll at 18500ms (10/18 < 2/3) -> waits safely for blk1 (39000ms).
        val (blkFlowPre, openFlowPre, _) = runSliced256Simulation(
            totalDurationMs = 28_160L,
            onNpuActiveMs = 1_000L,
            winReadyMs = longArrayOf(10_000L, 19_000L, 34_000L),
            blockDecodeMs = 10_000L,
            autoDetect = true,
            explicitFlag256 = true,
            customPolls = listOf(
                ProgressPoll(18_500L, stageCode = 2L, stageCurrent = 10L, stageTotal = 18L),
                ProgressPoll(23_000L, stageCode = 1L, stageCurrent = 570L),
            ),
        )
        assertEquals(1, blkFlowPre)
        assertEquals(39_000L, openFlowPre)

        // Case 3: Without ANY prior pre-unlock poll (only delayed LM current=570 at 23000ms):
        // refuses to guess from 23000ms -> waits safely for blk1 (39000ms) with 0 underrun.
        val (blkNoPre, openNoPre, _) = runSliced256Simulation(
            totalDurationMs = 28_160L,
            onNpuActiveMs = 1_000L,
            winReadyMs = longArrayOf(10_000L, 19_000L, 34_000L),
            blockDecodeMs = 10_000L,
            autoDetect = true,
            explicitFlag256 = true,
            customPolls = listOf(
                ProgressPoll(23_000L, stageCode = 1L, stageCurrent = 570L),
            ),
        )
        assertEquals(1, blkNoPre)
        assertEquals(39_000L, openNoPre)
    }

    @Test
    fun vocoder256fFinalWindowUnlockNeverUsesDelayedReleaseAsGpuStart() {
        // Astra R3 P1 exact counterexample: 16s / 400f non-Rolling explicit 256f clip.
        // Two windows ready at 10s / 19s (first block unlocks on final window 1 at 19s).
        // GPU takes 10s/block -> blk0 arrives at 29s, blk1 (EOF) arrives at 39s.
        // Delayed NPU release poll is observed at 23s. Falling back to releasedAt=23s
        // estimated 6s GPU and opened at 29s, starving 720ms before blk1 at 39s!
        fun run400fTwoWindowSimulation(polls: List<ProgressPoll>): Pair<Int, Long> {
            val totalDurationMs = 16_000L
            val winReadyMs = longArrayOf(10_000L, 19_000L)
            val blockUnlockWin = intArrayOf(1, 1)
            val blockAudioAfter = longArrayOf(9_280L, totalDurationMs)
            val blockDecodeMs = 10_000L
            val delayedReleaseObservedMs = 23_000L

            val coord = StartGateCoordinator(
                estimatedDurationMs = totalDurationMs,
                hasRollingReference = false,
                streamStartMs = 1L,
                nowMs = { 0L },
                decoderChunkFrames = StreamingStartGate.DECODER_CHUNK_FRAMES,
                autoDetectChunk256 = true,
            )
            coord.onDecoderChunkMode(true)
            coord.onNpuActive(1_000L)

            data class Event(val timeMs: Long, val kind: String, val blockIdx: Int = -1, val poll: ProgressPoll? = null)
            val events = ArrayList<Event>()
            for (p in polls) {
                events.add(Event(p.timeMs, "poll", poll = p))
            }
            events.add(Event(delayedReleaseObservedMs, "npu_rel"))
            var gpuFreeMs = 0L
            val blockStarts = LongArray(blockAudioAfter.size)
            for (i in blockAudioAfter.indices) {
                val bs = maxOf(gpuFreeMs, winReadyMs[blockUnlockWin[i]])
                val be = bs + blockDecodeMs
                gpuFreeMs = be
                blockStarts[i] = bs
                events.add(Event(be, "block", i))
            }
            events.sortWith(
                compareBy<Event> { it.timeMs }.thenBy {
                    when (it.kind) {
                        "poll" -> 0
                        "block" -> 1
                        else -> 2
                    }
                },
            )

            var appendedMs = 0L
            var npuReleased = false
            var openBlock = -1
            var openTimeMs = -1L
            var openAudioMs = 0L
            var openCount = 0
            val arrivals = ArrayList<Pair<Long, Long>>()

            for (ev in events) {
                when (ev.kind) {
                    "poll" -> {
                        val p = ev.poll!!
                        coord.onProgress(p.stageCode, p.stageCurrent, p.timeMs, p.stageTotal)
                    }
                    "npu_rel" -> {
                        npuReleased = true
                        if (coord.onNpuReleased(npuReleased = true, fallbackReadEndMs = ev.timeMs)) {
                            openCount++
                            openTimeMs = ev.timeMs
                            openAudioMs = appendedMs
                        }
                    }
                    else -> {
                        val i = ev.blockIdx
                        val blockTarget = blockAudioAfter[i]
                        var firstSlice = true
                        while (appendedMs < blockTarget) {
                            val readStart = if (firstSlice) blockStarts[i] else ev.timeMs
                            firstSlice = false
                            appendedMs = (appendedMs + 200L).coerceAtMost(blockTarget)
                            val eof = (i == blockAudioAfter.lastIndex && appendedMs >= blockTarget)
                            if (coord.onChunk(readStart, ev.timeMs, appendedMs, eof = eof, npuReleased = npuReleased)) {
                                openCount++
                                openBlock = i
                                openTimeMs = ev.timeMs
                                openAudioMs = appendedMs
                            }
                        }
                        arrivals.add(ev.timeMs to blockTarget)
                    }
                }
            }

            assertEquals("Gate must open strictly once", 1, openCount)
            var availableBeforeBlock = openAudioMs
            for ((readyMs, audioMs) in arrivals) {
                if (readyMs <= openTimeMs) continue
                val consumedMs = readyMs - openTimeMs
                assertTrue(
                    "Underrun at t=${readyMs}ms: consumed=${consumedMs}ms >= available=${availableBeforeBlock}ms",
                    consumedMs < availableBeforeBlock,
                )
                availableBeforeBlock = audioMs
            }
            assertTrue(
                "EOF must arrive before playback ends: ${arrivals.last().first - openTimeMs}ms < ${totalDurationMs}ms",
                arrivals.last().first - openTimeMs < totalDurationMs,
            )
            return openBlock to openTimeMs
        }

        // Case 1: With confirmed pre-unlock LM poll at 18s (current=380 <= 400) before delayed release at 23s.
        val (blkLmPre, openLmPre) = run400fTwoWindowSimulation(
            polls = listOf(
                ProgressPoll(18_000L, stageCode = 1L, stageCurrent = 380L),
                ProgressPoll(23_000L, stageCode = 3L, stageCurrent = 0L),
            ),
        )
        assertEquals(1, blkLmPre)
        assertEquals(39_000L, openLmPre)

        // Case 2: With confirmed pre-unlock RenderingFlow poll at 18.5s (10/12 < 2/2) before delayed release at 23s.
        val (blkFlowPre, openFlowPre) = run400fTwoWindowSimulation(
            polls = listOf(
                ProgressPoll(18_500L, stageCode = 2L, stageCurrent = 10L, stageTotal = 12L),
                ProgressPoll(23_000L, stageCode = 2L, stageCurrent = 12L, stageTotal = 12L),
            ),
        )
        assertEquals(1, blkFlowPre)
        assertEquals(39_000L, openFlowPre)

        // Case 3: Without ANY pre-unlock poll (only delayed release poll at 23s):
        // must NOT fall back to releasedAt=23s -> waits safely for blk1/EOF (39s) with 0 underrun.
        val (blkNoPre, openNoPre) = run400fTwoWindowSimulation(
            polls = emptyList(),
        )
        assertEquals(1, blkNoPre)
        assertEquals(39_000L, openNoPre)
    }

    @Test
    fun autoDetectChunk256FallsBackCleanlyTo128fSchedule() {
        val totalDurationMs = 28_160L
        val winReadyMs = longArrayOf(17_800L, 28_800L, 39_800L)
        val blockUnlockWin = intArrayOf(0, 0, 1, 1, 2, 2, 2)
        val blockAudioAfter = longArrayOf(4_160L, 8_000L, 11_840L, 15_680L, 19_520L, 23_360L, 28_160L)
        val blockDecodeMs = 2_500L

        val gate = StreamingStartGate(
            estimatedDurationMs = totalDurationMs,
            streamStartMs = 1L,
            autoDetectChunk256 = true,
        )
        gate.onNpuActive(6_800L)

        var gpuFreeMs = 0L
        var appendedMs = 0L
        var openBlock = -1
        var openTimeMs = -1L
        var openAudioMs = 0L
        var openCount = 0
        val arrivals = ArrayList<Pair<Long, Long>>()

        for (i in blockAudioAfter.indices) {
            val blockStart = maxOf(gpuFreeMs, winReadyMs[blockUnlockWin[i]])
            val blockReady = blockStart + blockDecodeMs
            gpuFreeMs = blockReady
            val blockTarget = blockAudioAfter[i]
            val npuRel = (blockUnlockWin[i] == winReadyMs.lastIndex)
            arrivals.add(blockReady to blockTarget)
            var firstSlice = true
            while (appendedMs < blockTarget) {
                val readStart = if (firstSlice) blockStart else blockReady
                firstSlice = false
                appendedMs = (appendedMs + 200L).coerceAtMost(blockTarget)
                val eof = (i == blockAudioAfter.lastIndex && appendedMs >= blockTarget)
                if (gate.onReadResult(readStart, blockReady, appendedMs, eof = eof, npuReleased = npuRel)) {
                    openCount++
                    openBlock = i
                    openTimeMs = blockReady
                    openAudioMs = appendedMs
                }
            }
        }
        assertEquals(1, openCount)
        assertEquals("Legacy 128f stream must fall back to opening at blk 2 (31.3s)", 2, openBlock)
        assertEquals(31_300L, openTimeMs)
        var availableBeforeBlock = openAudioMs
        for ((readyMs, audioMs) in arrivals) {
            if (readyMs <= openTimeMs) continue
            assertTrue(readyMs - openTimeMs < availableBeforeBlock)
            availableBeforeBlock = audioMs
        }
    }

    private data class AceV5TileEvent(
        val windowIdx: Int,
        val cumTiles: Int,
        val readyMs: Long,
        val audioMs: Long,
        val isFinal: Boolean,
    )

    /**
     * Exact ace-v5 NpuAceDecoder streaming tile schedule under `ov16/redo8`:
     *   - 704f (28,160 ms): window finalized locks `[248, 488, 704]`
     *   - 736f (29,440 ms): window finalized locks `[248, 488, 736]`
     *   - pre:   128f, halo 2, stride 124
     *   - front: 64f,  halo 5, stride 54 (x4 STFT)
     *   - tail:  64,   halo 9, stride 46
     *   - center crop 2048 samples at 48 kHz (hop=480)
     *   - optional `skipFrames` mirrors `NpuAceDecoder::apply_skip_decode_base` (halo_latents = 14)
     */
    private fun buildRealAceV5TileArrivals(
        winNpuEndMs: LongArray,
        preMs: Long,
        frontPairMs: Long,
        tailPairMs: Long,
        availByWin: IntArray = intArrayOf(248, 488, 704),
        skipFrames: Int = 0,
        tailT: Int = 64,
        tailStride: Int = 46,
        sequentialWinLmDitMs: Long = 0L,
        streamStartMs: Long = 1_000L,
    ): List<AceV5TileEvent> {
        require(availByWin.size == winNpuEndMs.size)
        val tailHalo = (tailT - tailStride) / 2
        val haloLatents = 14 // pre_halo(2) + front_halo(5) + ceil(tail_halo(9)/4)(3) + 4
        val baseLat = if (skipFrames > 0) (skipFrames - haloLatents).coerceAtLeast(0) else 0
        val baseStft = baseLat * 4
        val skipSamples = (skipFrames - baseLat).coerceAtLeast(0).toLong() * 1920L * 2L
        val events = ArrayList<AceV5TileEvent>()
        var preNext = baseLat; var preValid = baseLat; var preDone = false
        var frontNext = baseLat; var frontValid = baseStft; var frontDone = false
        var tailNext = baseStft; var tailDone = false
        var emittedStft = 0
        var cumTiles = 0
        var npuClockMs = streamStartMs

        for (wIdx in availByWin.indices) {
            val avail = availByWin[wIdx]
            val isFin = (wIdx == availByWin.lastIndex)
            var t = if (sequentialWinLmDitMs > 0L) {
                npuClockMs + sequentialWinLmDitMs
            } else {
                winNpuEndMs[wIdx]
            }
            while (!preDone && preNext < avail) {
                if (!isFin && preNext + 128 > avail) break
                t += preMs
                val isPreLast = isFin && preNext + 128 >= avail
                val localHi = if (isPreLast) avail - preNext else 126
                preValid = preNext + localHi
                if (isPreLast) preDone = true else preNext += 124
                while (!frontDone && frontNext < preValid) {
                    if (!preDone && frontNext + 64 > preValid) break
                    t += frontPairMs
                    val isFrontLast = preDone && frontNext + 64 >= preValid
                    val localLatHi = if (isFrontLast) preValid - frontNext else 59
                    frontValid = (frontNext + localLatHi) * 4
                    if (isFrontLast) frontDone = true else frontNext += 54
                    while (!tailDone && tailNext < frontValid) {
                        if (!frontDone && tailNext + tailT > frontValid) break
                        t += tailPairMs
                        val isTailLast = frontDone && tailNext + tailT >= frontValid
                        val localTLo = if (tailNext == baseStft) 0 else tailHalo
                        val localTHi = if (isTailLast) frontValid - tailNext else tailT - tailHalo
                        emittedStft += (localTHi - localTLo)
                        val decodedSamples = emittedStft.toLong() * 480L * 2L - (if (isTailLast) 0L else 4096L)
                        val emittedSamples = (decodedSamples - skipSamples).coerceAtLeast(0L)
                        val audioMs = emittedSamples / 96L // 48 kHz * 2 ch = 96 samples/ms
                        cumTiles++
                        events.add(AceV5TileEvent(wIdx, cumTiles, t, audioMs, isTailLast))
                        if (isTailLast) tailDone = true else tailNext += tailStride
                    }
                }
            }
            npuClockMs = t
        }
        return events
    }

    private fun replayAceV5With200msReads(
        events: List<AceV5TileEvent>,
        explicitFalse: Boolean,
        autoDetect: Boolean = true,
        streamStartMs: Long = 1_000L,
        npuActiveMs: Long = 1_000L,
        estimatedDurationMs: Long = 28_160L,
        hasRollingReference: Boolean = false,
        singleWindowMaxMs: Long = 30_720L,
        usesNpuDecoder: Boolean = false,
    ): Pair<Long, Long> {
        val gate = StreamingStartGate(
            estimatedDurationMs = estimatedDurationMs,
            singleWindowMaxMs = singleWindowMaxMs,
            hasRollingReference = hasRollingReference,
            streamStartMs = streamStartMs,
            autoDetectChunk256 = autoDetect,
            usesNpuDecoder = usesNpuDecoder,
        )
        gate.onNpuActive(npuActiveMs)
        if (explicitFalse) {
            gate.onDecoderChunkMode(false)
        }
        var openTimeMs = -1L
        var openAudioMs = 0L
        var openCount = 0
        var appendedMs = 0L
        var prevReadyMs = streamStartMs
        for (ev in events) {
            var firstSlice = true
            while (appendedMs < ev.audioMs || (ev.isFinal && appendedMs == 0L)) {
                val readStart = if (firstSlice) prevReadyMs else ev.readyMs
                firstSlice = false
                appendedMs = (appendedMs + 200L).coerceAtMost(ev.audioMs)
                val eof = ev.isFinal && appendedMs >= ev.audioMs
                // Keep npuReleased strictly false until final NPU decode EOF.
                if (gate.onReadResult(readStart, ev.readyMs, appendedMs, eof = eof, npuReleased = eof)) {
                    openCount++
                    openTimeMs = ev.readyMs
                    openAudioMs = appendedMs
                }
                if (eof) break
            }
            prevReadyMs = ev.readyMs
        }
        assertEquals("Gate must open strictly once", 1, openCount)
        assertTrue("Gate must open with positive audio", openTimeMs > 0L && openAudioMs > 0L)
        var available = openAudioMs
        for (ev in events) {
            if (ev.readyMs <= openTimeMs) {
                available = maxOf(available, ev.audioMs)
                continue
            }
            val consumed = ev.readyMs - openTimeMs
            assertTrue(
                "Underrun at t=${ev.readyMs}ms (open=$openTimeMs, tile=${ev.cumTiles}): consumed=$consumed >= available=$available",
                consumed < available,
            )
            available = ev.audioMs
        }
        return openTimeMs to openAudioMs
    }

    @Test
    fun allNpuCold28sExactTileCadenceHasZeroUnderrun() {
        val events = buildRealAceV5TileArrivals(
            winNpuEndMs = longArrayOf(6_500L, 14_500L, 22_500L),
            preMs = 130L,
            frontPairMs = 260L,
            tailPairMs = 90L,
        )
        // Verify exact ace-v5 ov16/redo8 cumulative tile counts and cropped audio durations per window.
        val afterW0 = events.last { it.windowIdx == 0 }
        val afterW1 = events.last { it.windowIdx == 1 }
        val afterW2 = events.last { it.windowIdx == 2 }
        assertEquals(9, afterW0.cumTiles)
        assertEquals(4_187L, afterW0.audioMs) // 4,187.33 ms
        assertEquals(28, afterW1.cumTiles)
        assertEquals(12_927L, afterW1.audioMs) // 12,927.33 ms
        assertEquals(61, afterW2.cumTiles)
        assertEquals(28_160L, afterW2.audioMs)

        val eofMs = afterW2.readyMs
        val (openTimeMs, openAudioMs) = replayAceV5With200msReads(events, explicitFalse = true)
        assertTrue(
            "Cold ~28s All-NPU must open pre-EOF (open=${openTimeMs}ms, eof=${eofMs}ms)",
            openTimeMs < eofMs,
        )
        // Cross-window 4160 -> 8000 jump is treated conservatively (never opens prematurely at Win1).
        assertTrue(
            "Expected conservative pre-EOF start after Win2 begins streaming (openAudio=${openAudioMs}ms)",
            openAudioMs >= 19_000L,
        )
    }

    @Test
    fun allNpuWarm36sExactTileCadenceHasZeroUnderrun() {
        val events = buildRealAceV5TileArrivals(
            winNpuEndMs = longArrayOf(8_500L, 19_000L, 29_500L),
            preMs = 160L,
            frontPairMs = 340L,
            tailPairMs = 110L,
        )
        assertEquals(9, events.last { it.windowIdx == 0 }.cumTiles)
        assertEquals(28, events.last { it.windowIdx == 1 }.cumTiles)
        assertEquals(61, events.last { it.windowIdx == 2 }.cumTiles)
        val eofMs = events.last().readyMs
        val (openTimeMs, _) = replayAceV5With200msReads(events, explicitFalse = true)
        assertTrue(
            "Warm ~36s All-NPU must open pre-EOF (open=${openTimeMs}ms, eof=${eofMs}ms)",
            openTimeMs < eofMs,
        )
    }

    @Test
    fun allNpuAutoDetectAndUnevenSlowWin2HaveZeroUnderrun() {
        // Without explicit onDecoderChunkMode(false), auto-detect fallback still yields 0 underrun.
        val cold = buildRealAceV5TileArrivals(
            winNpuEndMs = longArrayOf(6_500L, 14_500L, 22_500L),
            preMs = 130L,
            frontPairMs = 260L,
            tailPairMs = 90L,
        )
        val (openAuto, _) = replayAceV5With200msReads(cold, explicitFalse = false, autoDetect = true)
        assertTrue("Auto-detect cold All-NPU should open pre-EOF", openAuto < cold.last().readyMs)

        // Uneven slow Win2 (still opens pre-EOF safely with 0 underrun).
        val uneven = buildRealAceV5TileArrivals(
            winNpuEndMs = longArrayOf(6_500L, 14_500L, 34_000L),
            preMs = 130L,
            frontPairMs = 260L,
            tailPairMs = 90L,
        )
        replayAceV5With200msReads(uneven, explicitFalse = true)

        // Extreme Win2 stall (fast Win0/Win1, very slow Win2) waits cleanly for EOF with 0 underrun.
        val extreme = buildRealAceV5TileArrivals(
            winNpuEndMs = longArrayOf(5_500L, 11_500L, 42_000L),
            preMs = 110L,
            frontPairMs = 220L,
            tailPairMs = 80L,
        )
        replayAceV5With200msReads(extreme, explicitFalse = true)
    }

    @Test
    fun ov16Redo8ConstantsAnd736fAllNpuTileCadenceReplays() {
        assertEquals(16, StreamingStartGate.WINDOW_OVERLAP)
        assertEquals(8, StreamingStartGate.WINDOW_LOCK_MARGIN)

        val locks736 = intArrayOf(248, 488, 736)

        // (a) Cold and warm 736f (29,440 ms) real ace-v5 NPU tile cadence replays (npuReleased=false until EOF).
        val cold736 = buildRealAceV5TileArrivals(
            winNpuEndMs = longArrayOf(6_500L, 14_500L, 22_500L),
            preMs = 130L,
            frontPairMs = 260L,
            tailPairMs = 90L,
            availByWin = locks736,
        )
        assertEquals(9, cold736.last { it.windowIdx == 0 }.cumTiles)
        assertEquals(28, cold736.last { it.windowIdx == 1 }.cumTiles)
        assertEquals(29_440L, cold736.last().audioMs)
        val (coldOpenMs, _) = replayAceV5With200msReads(
            events = cold736,
            explicitFalse = true,
            estimatedDurationMs = 29_440L,
        )
        assertTrue(
            "Cold 736f All-NPU must open pre-EOF (open=${coldOpenMs}ms, eof=${cold736.last().readyMs}ms)",
            coldOpenMs < cold736.last().readyMs,
        )

        val warm736 = buildRealAceV5TileArrivals(
            winNpuEndMs = longArrayOf(8_500L, 19_000L, 29_500L),
            preMs = 160L,
            frontPairMs = 340L,
            tailPairMs = 110L,
            availByWin = locks736,
        )
        assertEquals(29_440L, warm736.last().audioMs)
        val (warmOpenMs, _) = replayAceV5With200msReads(
            events = warm736,
            explicitFalse = true,
            estimatedDurationMs = 29_440L,
        )
        assertTrue(
            "Warm 736f All-NPU must open pre-EOF (open=${warmOpenMs}ms, eof=${warm736.last().readyMs}ms)",
            warmOpenMs < warm736.last().readyMs,
        )

        // (b) Slow final window 736f All-NPU replay has 0 underrun.
        val slowWin2 = buildRealAceV5TileArrivals(
            winNpuEndMs = longArrayOf(6_500L, 14_500L, 38_000L),
            preMs = 130L,
            frontPairMs = 260L,
            tailPairMs = 90L,
            availByWin = locks736,
        )
        assertEquals(29_440L, slowWin2.last().audioMs)
        replayAceV5With200msReads(
            events = slowWin2,
            explicitFalse = true,
            estimatedDurationMs = 29_440L,
        )

        // (c) Rolling Latent 736f replay (skipFrames=64 -> rendered starts at 64,
        //     window ends [304, 544, 736], finalized locks [296, 536, 736],
        //     exact playable EOF = (736 - 64) * 40 = 26,880 ms) waits for EOF with 0 underrun.
        val rollingLocks736 = intArrayOf(296, 536, 736)
        val rolling736 = buildRealAceV5TileArrivals(
            winNpuEndMs = longArrayOf(6_500L, 14_500L, 22_500L),
            preMs = 130L,
            frontPairMs = 260L,
            tailPairMs = 90L,
            availByWin = rollingLocks736,
            skipFrames = 64,
        )
        assertEquals(9, rolling736.count { it.windowIdx == 0 })
        assertEquals(19, rolling736.count { it.windowIdx == 1 })
        assertEquals(32, rolling736.count { it.windowIdx == 2 })
        assertEquals(60, rolling736.size)
        assertEquals(3_627L, rolling736.last { it.windowIdx == 0 }.audioMs)
        assertEquals(12_367L, rolling736.last { it.windowIdx == 1 }.audioMs)
        assertEquals(26_880L, rolling736.last().audioMs)
        val (rollingOpenMs, rollingOpenAudioMs) = replayAceV5With200msReads(
            events = rolling736,
            explicitFalse = true,
            estimatedDurationMs = 29_440L,
            hasRollingReference = true,
        )
        assertEquals("Rolling 736f must wait cleanly until EOF", rolling736.last().readyMs, rollingOpenMs)
        assertEquals(26_880L, rollingOpenAudioMs)
    }

    @Test
    fun resolveAlignedRequestDurationRewritesOnlyDefault2816Requests() {
        val base = """{"caption":"warm \"lofi\"","duration_secs":28.16,"seed":18446744073709551615,"continue_rolling":false}"""
        val (npuJson, npuMs) = resolveAlignedRequestDuration(base, 29_440L)
        assertEquals(29_440L, npuMs)
        assertTrue(npuJson.contains("\"duration_secs\":29.44"))
        assertTrue(npuJson.contains("\"seed\":18446744073709551615"))
        assertTrue(npuJson.contains("\"caption\":\"warm \\\"lofi\\\"\""))

        // Scientific notation equal to 28.16 within 1e-6 is accepted.
        val sci = """{"caption":"x","duration_secs":2.816e1,"seed":7}"""
        assertEquals(
            """{"caption":"x","duration_secs":29.44,"seed":7}""" to 29_440L,
            resolveAlignedRequestDuration(sci, 29_440L),
        )

        // Strict equality: 28.15, 28.17, 28.1601, 28.13, 28.19 MUST remain untouched.
        for ((dur, expectedMs) in listOf(
            "28.15" to 28_150L,
            "28.17" to 28_170L,
            "28.1601" to 28_160L,
            "28.13" to 28_130L,
            "28.19" to 28_190L,
        )) {
            val req = """{"duration_secs":$dur}"""
            assertEquals(req to expectedMs, resolveAlignedRequestDuration(req, 29_440L))
        }

        // Non-numeric values (quoted string, boolean, null) and missing key MUST remain untouched.
        for (req in listOf(
            """{"caption":"x","duration_secs":"28.16"}""",
            """{"caption":"x","duration_secs":true}""",
            """{"caption":"x","duration_secs":null}""",
            """{"caption":"x"}""",
        )) {
            assertEquals(req, resolveAlignedRequestDuration(req, 29_440L).first)
        }

        // Duplicate top-level "duration_secs" keys MUST stay untouched so serde_json rejects them.
        val dup = """{"caption":"x","duration_secs":28.16,"duration_secs":28.16}"""
        assertEquals(dup, resolveAlignedRequestDuration(dup, 29_440L).first)

        // When resolved duration is 28,160 ms, 0 ms, or anything other than 29,440 ms, stay untouched.
        assertEquals(base to 28_160L, resolveAlignedRequestDuration(base, 28_160L))
        assertEquals(base to 28_160L, resolveAlignedRequestDuration(base, 0L))
        assertEquals(base to 28_160L, resolveAlignedRequestDuration(base, 30_000L))

        // Explicit self-check (10.0) and fast-start (5.12) refuse upward expansion;
        // custom (60.0) safely clamps downward to 29_440 ms.
        for ((dur, expectedMs) in listOf("10.0" to 10_000L, "5.12" to 5_120L)) {
            val req = """{"caption":"x","duration_secs":$dur,"seed":42}"""
            assertEquals(req to expectedMs, resolveAlignedRequestDuration(req, 29_440L))
        }
        val req60 = """{"caption":"x","duration_secs":60.0,"seed":42}"""
        assertEquals(
            """{"caption":"x","duration_secs":29.44,"seed":42}""" to 29_440L,
            resolveAlignedRequestDuration(req60, 29_440L),
        )
        // Downward clamp to 39.04s preserves u64 seed verbatim; sub-2s and 0L fail closed.
        val req100 = """{"caption":"x","duration_secs":100.0,"seed":18446744073709551615}"""
        assertEquals(
            """{"caption":"x","duration_secs":39.04,"seed":18446744073709551615}""" to 39_040L,
            resolveAlignedRequestDuration(req100, 39_040L),
        )
        assertEquals(req60 to 60_000L, resolveAlignedRequestDuration(req60, 1_999L))
        assertEquals(req60 to 60_000L, resolveAlignedRequestDuration(req60, 0L))
        assertEquals(req60 to 60_000L, resolveAlignedRequestDuration(req60, 60_000L))
        assertEquals(req60 to 60_000L, resolveAlignedRequestDuration(req60, 65_000L))
        val dup60 = """{"duration_secs":60.0,"duration_secs":60.0}"""
        assertEquals(dup60 to 60_000L, resolveAlignedRequestDuration(dup60, 39_040L))

        // Nested key must remain untouched while top-level default is rewritten.
        val nested = """{"meta":{"duration_secs":28.16},"duration_secs":28.16,"seed":18446744073709551615}"""
        val (nestedOut, nestedMs) = resolveAlignedRequestDuration(nested, 29_440L)
        assertEquals(29_440L, nestedMs)
        assertEquals(
            """{"meta":{"duration_secs":28.16},"duration_secs":29.44,"seed":18446744073709551615}""",
            nestedOut,
        )

        // Malformed JSON and trailing tokens fail closed without throwing.
        assertEquals("{bad" to 0L, resolveAlignedRequestDuration("{bad", 29_440L))
        val trailing = """{"duration_secs":28.16} garbage"""
        assertEquals(trailing, resolveAlignedRequestDuration(trailing, 29_440L).first)
    }

    @Test
    fun parseMusicCapabilitiesJsonValidatesFieldsAndTypes() {
        val validJson = """{
            "capacity":3072,
            "windowFrames":256,
            "windowOverlapFrames":16,
            "windowStrideFrames":240,
            "recommendedSegmentMs":29440,
            "maxDurationMs":115840,
            "promptMaxTokens":256,
            "lyricsMaxTokens":384,
            "textBudgetTokens":510,
            "shortDitTextBudgetTokens":126,
            "usesNpuDecoder":true,
            "supportsIntraSongStreaming":true
        }"""
        val caps = parseMusicCapabilitiesJson(validJson)!!
        assertEquals(3072, caps.capacity)
        assertEquals(256, caps.windowFrames)
        assertEquals(16, caps.windowOverlapFrames)
        assertEquals(240, caps.windowStrideFrames)
        assertEquals(29_440L, caps.recommendedSegmentMs)
        assertEquals(115_840L, caps.maxDurationMs)
        assertEquals(256, caps.promptMaxTokens)
        assertEquals(384, caps.lyricsMaxTokens)
        assertEquals(510, caps.textBudgetTokens)
        assertEquals(126, caps.shortDitTextBudgetTokens)
        assertTrue(caps.usesNpuDecoder)
        assertTrue(caps.supportsIntraSongStreaming)
        assertEquals(115_840L, caps.toMap()["maxDurationMs"])

        val nullShort = validJson.replace("126", "null")
        assertEquals(null, parseMusicCapabilitiesJson(nullShort)!!.shortDitTextBudgetTokens)

        // Reject null/blank, malformed, duplicate keys, missing required fields, wrong types, negatives.
        assertEquals(null, parseMusicCapabilitiesJson(null))
        assertEquals(null, parseMusicCapabilitiesJson("   "))
        assertEquals(null, parseMusicCapabilitiesJson("{bad"))
        assertEquals(null, parseMusicCapabilitiesJson(validJson.replace("3072,", "3072,\"capacity\":3072,")))
        assertEquals(null, parseMusicCapabilitiesJson(validJson.replace("3072", "-1")))
        assertEquals(null, parseMusicCapabilitiesJson(validJson.replace("true", "\"true\"")))
        assertEquals(null, parseMusicCapabilitiesJson("""{"capacity":3072}"""))
    }

    private fun simulateRealAllNpuTileCadence(
        windowCount: Int,
        win0AudioMs: Long,
        tileAudioMs: Long,
        sliceReadMs: Long = 200L,
        earlyEosAtWin: Int? = null,
        thermalCliffAtWin: Int? = null,
    ) {
        val totalFrames = 256 + (windowCount - 1) * 240
        val totalDurationMs = totalFrames * 40L
        val baseMs = 1_000L
        val gate = StreamingStartGate(
            estimatedDurationMs = totalDurationMs,
            singleWindowMaxMs = 115_840L,
            streamStartMs = baseMs,
            usesNpuDecoder = true,
        )
        gate.onNpuActive(baseMs)

        data class Arrival(val readyMs: Long, val audioMs: Long, val winIdx: Int)
        val arrivals = mutableListOf<Arrival>()
        var clockMs = baseMs
        var deliveredMs = 0L
        var openTimeMs = -1L
        var openWinIdx = -1
        var openAudioMs = 0L
        var openCount = 0

        val effectiveLastWin = earlyEosAtWin ?: (windowCount - 1)
        for (w in 0..effectiveLastWin) {
            // Real All-NPU cycle: LM + DiT silent gap (~7.0–8.5 s), then NPU vocoder tile burst
            // (~3.2–3.8 s) emitting 460 ms (v5 46-STFT) or 620 ms (v6/v7 62-STFT) tiles.
            val frac = w.toDouble() / (windowCount - 1).coerceAtLeast(1)
            val baseCycleMs = if (w == 0) {
                10_400L
            } else {
                (10_500.0 + frac * (12_200.0 - 10_500.0)).toLong()
            }
            val cycleMs = if (thermalCliffAtWin != null && w >= thermalCliffAtWin) {
                baseCycleMs + 3_500L
            } else {
                baseCycleMs
            }
            val isFinalWin = (w == effectiveLastWin)
            val targetWinAudioMs = when {
                isFinalWin && earlyEosAtWin == null -> totalDurationMs
                w == 0 -> minOf(totalDurationMs, win0AudioMs)
                else -> minOf(totalDurationMs, win0AudioMs + w.toLong() * 9_600L)
            }
            val winDeltaMs = (targetWinAudioMs - deliveredMs).coerceAtLeast(0L)
            val tileCount = ((winDeltaMs + tileAudioMs - 1L) / tileAudioMs).toInt().coerceAtLeast(1)
            val totalDecMs = if (w == 0) 1_900L else 3_400L
            val lmDitGapMs = (cycleMs - totalDecMs).coerceAtLeast(2_000L)
            clockMs += lmDitGapMs

            val perTileMs = (totalDecMs / tileCount).coerceAtLeast(50L)
            for (t in 0 until tileCount) {
                val tileStartMs = clockMs
                clockMs += perTileMs
                val tileEndAudio = if (t == tileCount - 1) {
                    targetWinAudioMs
                } else {
                    minOf(targetWinAudioMs, deliveredMs + tileAudioMs)
                }
                var cursor = deliveredMs
                var firstSlice = true
                while (cursor < tileEndAudio) {
                    val nextCursor = minOf(tileEndAudio, cursor + sliceReadMs)
                    val isEof = isFinalWin && t == tileCount - 1 && nextCursor >= tileEndAudio
                    val rStart = if (firstSlice) tileStartMs else clockMs
                    firstSlice = false
                    arrivals.add(Arrival(clockMs, nextCursor, w))
                    if (gate.onReadResult(rStart, clockMs, nextCursor, eof = isEof, npuReleased = isEof)) {
                        openCount++
                        openTimeMs = clockMs
                        openWinIdx = w
                        openAudioMs = nextCursor
                    }
                    cursor = nextCursor
                }
                deliveredMs = tileEndAudio
            }
        }

        assertEquals("gate must open strictly once", 1, openCount)
        assertTrue("All-NPU multi-window must never open on win 0 (got win $openWinIdx)", openWinIdx >= 1)
        if (earlyEosAtWin == null && thermalCliffAtWin == null && windowCount >= 10) {
            assertTrue(
                "expected mid-song open (win 2..5) for $windowCount windows (win0=${win0AudioMs}ms, tile=${tileAudioMs}ms), got win $openWinIdx",
                openWinIdx in 2..5,
            )
        }
        // Verify ZERO underrun at every single tile/slice arrival from openTimeMs to EOF.
        for (idx in arrivals.indices) {
            val a = arrivals[idx]
            if (a.readyMs <= openTimeMs) continue
            val consumedAtArrival = a.readyMs - openTimeMs
            val bufferedBeforeArrival = if (idx > 0) arrivals[idx - 1].audioMs else openAudioMs
            assertTrue(
                "underrun at win=${a.winIdx} ready=${a.readyMs}ms (win0=${win0AudioMs}, tile=${tileAudioMs}): consumed=${consumedAtArrival}ms > buffered=${bufferedBeforeArrival}ms",
                consumedAtArrival <= bufferedBeforeArrival,
            )
        }
    }

    @Test
    fun allNpuRealV5AndV6TileCadencesOpenMidSongWithZeroUnderrun() {
        // Real ace-v5 tile cadence: win 0 = 423 STFT frames (~4,187 ms), 46-STFT = 460 ms/tile.
        simulateRealAllNpuTileCadence(windowCount = 3, win0AudioMs = 4_187L, tileAudioMs = 460L)
        simulateRealAllNpuTileCadence(windowCount = 10, win0AudioMs = 4_187L, tileAudioMs = 460L)
        simulateRealAllNpuTileCadence(windowCount = 11, win0AudioMs = 4_187L, tileAudioMs = 460L)

        // Real ace-v6/v7 micro-kernel tile cadence: win 0 = 381 STFT frames (~3,767 ms < 4,000 ms), 62-STFT = 620 ms/tile.
        simulateRealAllNpuTileCadence(windowCount = 3, win0AudioMs = 3_767L, tileAudioMs = 620L)
        simulateRealAllNpuTileCadence(windowCount = 10, win0AudioMs = 3_767L, tileAudioMs = 620L)
        simulateRealAllNpuTileCadence(windowCount = 11, win0AudioMs = 3_767L, tileAudioMs = 620L)

        // Early EOS while still buffering and sudden mid-song thermal cliff on win 2.
        simulateRealAllNpuTileCadence(windowCount = 10, win0AudioMs = 3_767L, tileAudioMs = 620L, earlyEosAtWin = 1)
        simulateRealAllNpuTileCadence(windowCount = 10, win0AudioMs = 3_767L, tileAudioMs = 620L, thermalCliffAtWin = 2)
    }

    @Test
    fun allNpuExactPhysicalGeometryReplayCovers2_3_6_10_11WindowsColdAndHot() {
        // Exact NpuAceDecoder physical tile geometry (pre=128/124, front=64/54,
        // tail=64/46 for ace-v5 and tail=80/62 for ace-v6/v7 micro-kernel) across
        // all 5 product window counts (2, 3, 6, 10, 11) under BOTH cold and 41C hot profiles.
        val windowCounts = listOf(2, 3, 6, 10, 11)
        data class Profile(val label: String, val tailT: Int, val tailStride: Int, val winLmDitMs: Long, val preMs: Long, val frontMs: Long, val tailMs: Long)
        val profiles = listOf(
            Profile("v6_cold", tailT = 80, tailStride = 62, winLmDitMs = 7_600L, preMs = 120L, frontMs = 240L, tailMs = 95L),
            Profile("v6_hot", tailT = 80, tailStride = 62, winLmDitMs = 9_100L, preMs = 150L, frontMs = 310L, tailMs = 120L),
            Profile("v5_cold", tailT = 64, tailStride = 46, winLmDitMs = 7_800L, preMs = 130L, frontMs = 260L, tailMs = 90L),
            Profile("v5_hot", tailT = 64, tailStride = 46, winLmDitMs = 9_200L, preMs = 160L, frontMs = 340L, tailMs = 110L),
        )

        val openLatency = mutableMapOf<Pair<String, Int>, Long>()
        for (p in profiles) {
            for (w in windowCounts) {
                val totalFrames = 256 + (w - 1) * 240
                val availByWin = IntArray(w) { idx ->
                    if (idx == w - 1) totalFrames else 248 + idx * 240
                }
                val streamStartMs = 1_000L
                val events = buildRealAceV5TileArrivals(
                    winNpuEndMs = LongArray(w),
                    preMs = p.preMs,
                    frontPairMs = p.frontMs,
                    tailPairMs = p.tailMs,
                    availByWin = availByWin,
                    tailT = p.tailT,
                    tailStride = p.tailStride,
                    sequentialWinLmDitMs = p.winLmDitMs,
                    streamStartMs = streamStartMs,
                )
                // Cross-check exact physical geometry on ace-v5 win 0 (4,187ms) & win 1 (12,927ms).
                if (p.tailT == 64 && w >= 3) {
                    assertEquals(4_187L, events.last { it.windowIdx == 0 }.audioMs)
                    assertEquals(12_927L, events.last { it.windowIdx == 1 }.audioMs)
                }
                val (openTimeMs, _) = replayAceV5With200msReads(
                    events = events,
                    explicitFalse = true,
                    streamStartMs = streamStartMs,
                    npuActiveMs = streamStartMs,
                    estimatedDurationMs = totalFrames * 40L,
                    singleWindowMaxMs = 115_840L,
                    usesNpuDecoder = true,
                )
                val openWin = events.first { it.readyMs >= openTimeMs }.windowIdx
                assertTrue("${p.label} w=$w must never open on win 0 (got $openWin)", openWin >= 1)
                val latency = openTimeMs - streamStartMs
                assertTrue("${p.label} w=$w honest open latency must exceed 16s (got ${latency}ms)", latency > 16_000L)
                openLatency[p.label to w] = latency
            }
        }
        // Verify hot latency >= cold latency for every window count and monotonic growth into 10/11-win songs.
        for (w in windowCounts) {
            assertTrue(openLatency["v6_hot" to w]!! >= openLatency["v6_cold" to w]!!)
            assertTrue(openLatency["v5_hot" to w]!! >= openLatency["v5_cold" to w]!!)
        }
        assertTrue(openLatency["v6_cold" to 10]!! >= openLatency["v6_cold" to 6]!!)
        assertTrue(openLatency["v6_hot" to 11]!! >= openLatency["v6_hot" to 3]!!)
    }

    @Test
    fun parseStartGateBudgetDurationMsValidatesAndClampsFailClosed() {
        val req = """{"caption":"lofi","duration_secs":48.64,"max_duration_secs":77.44}"""
        assertEquals(77_440L, parseStartGateBudgetDurationMs(req, 48_640L, wasClampedDown = false, maxCapMs = 115_840L))
        assertEquals(77_440L, parseStartGateBudgetDurationMs(req, 48_640L, wasClampedDown = false, maxCapMs = 0L))
        // Clamped down or non-positive alignedDurationMs always returns alignedDurationMs.
        assertEquals(48_640L, parseStartGateBudgetDurationMs(req, 48_640L, wasClampedDown = true, maxCapMs = 115_840L))
        assertEquals(0L, parseStartGateBudgetDurationMs(req, 0L, wasClampedDown = false, maxCapMs = 115_840L))
        // maxCapMs clamps downward but never below alignedDurationMs.
        assertEquals(60_000L, parseStartGateBudgetDurationMs(req, 48_640L, wasClampedDown = false, maxCapMs = 60_000L))
        assertEquals(48_640L, parseStartGateBudgetDurationMs(req, 48_640L, wasClampedDown = false, maxCapMs = 30_000L))
        // Malformed, duplicate, non-numeric, out-of-range, or <= alignedDurationMs fail closed.
        for (bad in listOf(
            """{"caption":"lofi","duration_secs":48.64}""",
            """{"caption":"lofi","duration_secs":48.64,"max_duration_secs":48.64}""",
            """{"caption":"lofi","duration_secs":48.64,"max_duration_secs":40.0}""",
            """{"caption":"lofi","duration_secs":48.64,"max_duration_secs":120.1}""",
            """{"caption":"lofi","duration_secs":48.64,"max_duration_secs":"77.44"}""",
            """{"caption":"lofi","duration_secs":48.64,"max_duration_secs":null}""",
            """{"caption":"lofi","duration_secs":48.64,"max_duration_secs":77.44,"max_duration_secs":77.44}""",
            """{malformed""",
        )) {
            assertEquals(48_640L, parseStartGateBudgetDurationMs(bad, 48_640L, wasClampedDown = false, maxCapMs = 115_840L))
        }
    }

    @Test
    fun allNpuDecoupledEosBudget48sMax77sEos63sHasZeroUnderrun() {
        val softDurMs = 48_640L
        val maxDurMs = 77_440L
        val eosAudioMs = 63_160L
        val req = """{"caption":"lofi","duration_secs":48.64,"max_duration_secs":77.44}"""
        val budgetMs = parseStartGateBudgetDurationMs(req, softDurMs, wasClampedDown = false, maxCapMs = 115_840L)
        assertEquals(maxDurMs, budgetMs)

        // Real ace-v6/v7 hot micro-kernel cadence continuing past 48.64s to natural EOS at 63.16s (7 windows).
        val streamStartMs = 1_000L
        val availByWin = intArrayOf(248, 488, 728, 968, 1208, 1448, 1579)
        val events = buildRealAceV5TileArrivals(
            winNpuEndMs = LongArray(availByWin.size),
            preMs = 150L,
            frontPairMs = 310L,
            tailPairMs = 120L,
            availByWin = availByWin,
            tailT = 80,
            tailStride = 62,
            sequentialWinLmDitMs = 9_100L,
            streamStartMs = streamStartMs,
        )
        assertEquals(eosAudioMs, events.last().audioMs)
        val (openTimeMs, _) = replayAceV5With200msReads(
            events = events,
            explicitFalse = true,
            streamStartMs = streamStartMs,
            npuActiveMs = streamStartMs,
            estimatedDurationMs = budgetMs,
            singleWindowMaxMs = 115_840L,
            usesNpuDecoder = true,
        )
        assertTrue("Gate must open before natural EOS at 63.16s", openTimeMs < events.last().readyMs)
    }

    @Test
    fun resolveAlignedRequestDurationGuardsDefaultUpgradeAndClampsMaxDurationSecs() {
        // P1 #1: explicit max_duration_secs < 29.44 (or non-numeric) suppresses 28.16 -> 29.44 upgrade.
        val def29 = """{"caption":"lofi","duration_secs":28.16,"max_duration_secs":29.0}"""
        val (def29Json, def29Ms) = resolveAlignedRequestDuration(def29, 29_440L)
        assertEquals(def29, def29Json)
        assertEquals(28_160L, def29Ms)
        assertEquals(
            29_000L,
            parseStartGateBudgetDurationMs(def29Json, def29Ms, wasClampedDown = false, maxCapMs = 115_840L),
        )
        for (badMax in listOf("\"29.0\"", "null", "true")) {
            val bad = """{"caption":"lofi","duration_secs":28.16,"max_duration_secs":$badMax}"""
            assertEquals(bad to 28_160L, resolveAlignedRequestDuration(bad, 29_440L))
        }
        // Valid max_duration_secs >= 29.44 still upgrades default 28.16 -> 29.44 and preserves max.
        val def77 = """{"caption":"lofi","duration_secs":28.16,"max_duration_secs":77.44}"""
        val (def77Json, def77Ms) = resolveAlignedRequestDuration(def77, 29_440L)
        assertEquals("""{"caption":"lofi","duration_secs":29.44,"max_duration_secs":77.44}""", def77Json)
        assertEquals(29_440L, def77Ms)
        assertEquals(
            77_440L,
            parseStartGateBudgetDurationMs(def77Json, def77Ms, wasClampedDown = false, maxCapMs = 115_840L),
        )

        // P1 #2: non-window-aligned 1900 usable frames -> 77.44/106.24 clamped to 67.84/67.84 in either key order.
        val req1 = """{"caption":"lofi","duration_secs":77.44,"max_duration_secs":106.24,"seed":18446744073709551615}"""
        val (out1, ms1) = resolveAlignedRequestDuration(req1, 67_840L)
        assertEquals(67_840L, ms1)
        assertEquals(
            """{"caption":"lofi","duration_secs":67.84,"max_duration_secs":67.84,"seed":18446744073709551615}""",
            out1,
        )
        assertEquals(
            67_840L,
            parseStartGateBudgetDurationMs(out1, ms1, wasClampedDown = true, maxCapMs = 115_840L),
        )

        val rev = """{"max_duration_secs":106.24,"meta":{"max_duration_secs":106.24},"duration_secs":77.44}"""
        val (outRev, msRev) = resolveAlignedRequestDuration(rev, 67_840L)
        assertEquals(67_840L, msRev)
        assertEquals(
            """{"max_duration_secs":67.84,"meta":{"max_duration_secs":106.24},"duration_secs":67.84}""",
            outRev,
        )

        // Non-numeric or duplicate max_duration_secs fails closed untouched on downward clamp.
        val nonNum = """{"duration_secs":77.44,"max_duration_secs":"106.24"}"""
        assertEquals(nonNum to 77_440L, resolveAlignedRequestDuration(nonNum, 67_840L))
        val dupMax = """{"duration_secs":77.44,"max_duration_secs":106.24,"max_duration_secs":106.24}"""
        assertEquals(dupMax to 77_440L, resolveAlignedRequestDuration(dupMax, 67_840L))
    }
}
