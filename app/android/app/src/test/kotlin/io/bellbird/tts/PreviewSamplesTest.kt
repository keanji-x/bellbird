package io.bellbird.tts

import io.bellbird.tts.speech.drainAudioTrackPlayback
import io.bellbird.tts.speech.previewDrainSilencePadBytes
import io.bellbird.tts.speech.streamPreviewSamples
import org.junit.Assert.*
import org.junit.Test

class PreviewSamplesTest {
    @Test fun longClipUsesBoundedWritesWithoutSkippingPartialBuffers() {
        val end = 120 + 30 * 192000
        var cursor = 120
        var busy = true
        assertTrue(streamPreviewSamples(cursor, end, { false }) { offset, count ->
            assertEquals(cursor, offset)
            assertTrue(count <= 4096 && offset + count <= end)
            if (busy) {
                busy = false
                0
            } else {
                minOf(count, 2011).also { cursor += it }
            }
        })
        assertEquals(end, cursor)
    }

    @Test fun cancellationStopsBeforeAnotherWrite() {
        var writes = 0
        assertFalse(streamPreviewSamples(0, 1440000, { writes > 0 }) { _, count ->
            writes++
            count
        })
        assertEquals(1, writes)
    }

    @Test(expected = IllegalStateException::class)
    fun failedWriteIsNotCompletion() {
        streamPreviewSamples(0, 100, { false }) { _, _ -> -1 }
    }

    @Test fun drainWaitsForFull800msTailAndAppliesGrace() {
        var now = 1_000L
        var head = 450_388L
        val totalFrames = 469_588L // 19,200 frames = 800ms remaining @ 24kHz
        val progressUpdates = mutableListOf<Long>()

        val ok = drainAudioTrackPlayback(
            totalFrames = totalFrames,
            sampleRate = 24_000,
            bufferFrames = 19_200,
            cancelled = { false },
            headPosition = { head },
            onProgress = { progressUpdates.add(it) },
            nowMs = { now },
            sleepMs = { dt ->
                now += dt
                head = minOf(totalFrames, head + dt * 24L)
            },
        )

        assertTrue(ok)
        assertEquals(totalFrames, head)
        assertEquals(totalFrames, progressUpdates.last())
        assertTrue("expected smooth progress updates during 800ms drain", progressUpdates.size >= 10)
        // 800ms playback + 80ms HAL tail grace = 880ms
        assertEquals(880L, now - 1_000L)
    }

    @Test fun drainCancelsImmediatelyWithoutWaitingForTailOrGrace() {
        var now = 0L
        var head = 10_000L
        var cancel = false

        val ok = drainAudioTrackPlayback(
            totalFrames = 29_200L,
            sampleRate = 24_000,
            bufferFrames = 19_200,
            cancelled = { cancel },
            headPosition = { head },
            nowMs = { now },
            sleepMs = { dt ->
                now += dt
                head += dt * 24L
                if (now >= 30L) cancel = true
            },
        )

        assertFalse(ok)
        assertEquals(30L, now)
    }

    @Test fun drainExitsOnStalledHalAfterProgressWithoutHanging() {
        var now = 0L
        var head = 10_000L

        val ok = drainAudioTrackPlayback(
            totalFrames = 20_000L,
            sampleRate = 24_000,
            bufferFrames = 19_200,
            cancelled = { false },
            headPosition = { head },
            nowMs = { now },
            sleepMs = { dt ->
                now += dt
                // Advances to 19,952 (48 frames short of total) and stalls as on some OEM resamplers.
                head = minOf(19_952L, head + dt * 240L)
            },
        )

        assertTrue(ok)
        // ~50ms to reach 19,952 + 350ms stallTimeoutMs (no extra tailGrace needed)
        assertTrue("expected bounded exit on stall, got ${now}ms", now in 390L..420L)
    }

    @Test fun drainToleratesSlowStartupBeforeFirstHeadAdvance() {
        var now = 0L
        var head = 0L
        val totalFrames = 4_800L // 200ms short utterance

        val ok = drainAudioTrackPlayback(
            totalFrames = totalFrames,
            sampleRate = 24_000,
            bufferFrames = 19_200,
            cancelled = { false },
            headPosition = { head },
            nowMs = { now },
            sleepMs = { dt ->
                now += dt
                // Simulate 700ms Bluetooth A2DP startup latency before head begins advancing.
                if (now > 700L) {
                    head = minOf(totalFrames, (now - 700L) * 24L)
                }
            },
        )

        assertTrue(ok)
        assertEquals(totalFrames, head)
        assertEquals(980L, now) // 700ms startup + 200ms audio + 80ms grace
    }

    @Test fun drainAlreadyPastTotalFramesEmitsProgressAndAppliesGrace() {
        var now = 5_000L
        val progressUpdates = mutableListOf<Long>()

        val ok = drainAudioTrackPlayback(
            totalFrames = 24_000L,
            sampleRate = 24_000,
            bufferFrames = 19_200,
            cancelled = { false },
            headPosition = { 24_100L },
            onProgress = { progressUpdates.add(it) },
            nowMs = { now },
            sleepMs = { dt -> now += dt },
        )

        assertTrue(ok)
        assertEquals(listOf(24_000L), progressUpdates)
        assertEquals(80L, now - 5_000L)
    }

    @Test fun drainCancelsDuringTailGraceWindow() {
        var now = 0L
        var cancel = false

        val ok = drainAudioTrackPlayback(
            totalFrames = 10_000L,
            sampleRate = 24_000,
            bufferFrames = 19_200,
            cancelled = { cancel },
            headPosition = { 10_000L },
            nowMs = { now },
            sleepMs = { dt ->
                now += dt
                if (now >= 20L) cancel = true
            },
        )

        assertFalse(ok)
        assertEquals(20L, now)
    }

    @Test fun drainRespectsHardDeadlineWhenHeadCreepsWithoutStalling() {
        var now = 0L
        var head = 0L

        val ok = drainAudioTrackPlayback(
            totalFrames = 24_000L, // 1000ms audio
            sampleRate = 24_000,
            bufferFrames = 19_200, // 800ms buffer -> maxDrainMs = 2500ms
            cancelled = { false },
            headPosition = { head },
            nowMs = { now },
            sleepMs = { dt ->
                now += dt
                head += 1L // Creeps continuously so stallTimeout never triggers.
            },
        )

        assertTrue(ok)
        assertEquals(2_500L, now)
    }

    @Test fun silencePadCalculationCoversShortAndLongClips() {
        assertEquals(0L, previewDrainSilencePadBytes(0L, 38_400, 9_600))
        // Short 200ms clip (9,600B) in 800ms buffer (38,400B) -> pad 28,800B to clear FS_FILLING.
        assertEquals(28_800L, previewDrainSilencePadBytes(9_600L, 38_400, 9_600))
        // Nearly-full clip (38,000B) -> pad at least minBufSize (9,600B).
        assertEquals(9_600L, previewDrainSilencePadBytes(38_000L, 38_400, 9_600))
        // Long clip (400,000B) -> pad minBufSize (9,600B) so final speech frame clears mixer without underrun.
        assertEquals(9_600L, previewDrainSilencePadBytes(400_000L, 38_400, 9_600))
        // Odd byte input rounds down to 2-byte PCM16 frame alignment.
        assertEquals(9_600L, previewDrainSilencePadBytes(38_400L, 38_400, 9_601))
    }

    @Test fun drainZeroFramesReturnsImmediately() {
        var sleeps = 0
        val ok = drainAudioTrackPlayback(
            totalFrames = 0L,
            sampleRate = 24_000,
            bufferFrames = 19_200,
            cancelled = { false },
            headPosition = { 0L },
            sleepMs = { sleeps++ },
        )
        assertTrue(ok)
        assertEquals(0, sleeps)
    }
}
