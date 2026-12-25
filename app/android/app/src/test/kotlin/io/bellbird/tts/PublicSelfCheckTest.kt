package io.bellbird.tts

import io.bellbird.tts.diagnostics.Outcome
import io.bellbird.tts.diagnostics.PublicSelfCheck
import io.bellbird.tts.diagnostics.SelfCheckGate
import io.bellbird.tts.diagnostics.SelfCheckModality
import io.bellbird.tts.diagnostics.classifyMusicOpenOutcome
import io.bellbird.tts.diagnostics.classifyMusicReadOutcome
import io.bellbird.tts.engine.PlaybackAdmission
import java.lang.reflect.Modifier
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import org.junit.Assert.*
import org.junit.Test

class PublicSelfCheckTest {
    @Test fun noPublicPcmOrStreamFactory() {
        val clip = PublicSelfCheck::class.java
        assertTrue(clip.declaredConstructors.filterNot { it.isSynthetic }.all {
            Modifier.isPrivate(it.modifiers)
        })
        val factories = PublicSelfCheck.Companion::class.java.declaredMethods.filter {
            Modifier.isPublic(it.modifiers) && !it.isSynthetic && it.returnType == clip
        }
        assertTrue(factories.isNotEmpty())
        for (factory in factories) {
            assertTrue(
                "Unexpected public factory: ${factory.name}",
                factory.name == "run" || factory.name.startsWith("runForActiveModality\$"),
            )
            assertEquals(listOf("android.content.Context"), factory.parameterTypes.map { it.name })
        }
    }

    @Test fun selfCheckModalityMapsKnownCodesAndRejectsUnknown() {
        assertEquals(SelfCheckModality.TTS, SelfCheckModality.fromCode(EngineBridge.MODALITY_TTS))
        assertEquals(SelfCheckModality.MUSIC, SelfCheckModality.fromCode(EngineBridge.MODALITY_MUSIC))
        assertNull(SelfCheckModality.fromCode(EngineBridge.MODALITY_UNKNOWN))
        assertNull(SelfCheckModality.fromCode(99))
    }

    @Test fun musicOpenAndReadStatusesMapToOutcomes() {
        assertEquals(Outcome.OPEN_FAILED, classifyMusicOpenOutcome(EngineBridge.STATUS_ERR_NOT_INIT))
        assertEquals(Outcome.CANCELLED, classifyMusicOpenOutcome(EngineBridge.STATUS_ERR_CANCELLED))
        assertEquals(Outcome.REJECTED, classifyMusicOpenOutcome(EngineBridge.STATUS_ERR_INTERNAL))
        assertEquals(Outcome.CANCELLED, classifyMusicReadOutcome(EngineBridge.STATUS_ERR_CANCELLED))
        assertEquals(Outcome.READ_FAILED, classifyMusicReadOutcome(EngineBridge.STATUS_ERR_INTERNAL))
    }

    @Test fun stereoWavHeaderValidatesAlignmentAndBounds() {
        val rate = 48_000
        val maxBytes = rate * 2 * 2 * 5
        for (size in listOf(-4, 0, 2, 6, maxBytes + 4)) {
            assertTrue(runCatching { PublicSelfCheck.wavHeader(size, rate, channels = 2) }.isFailure)
        }
        for (ch in listOf(0, 3)) {
            assertTrue(runCatching { PublicSelfCheck.wavHeader(4, rate, channels = ch) }.isFailure)
        }
        for (size in listOf(4, maxBytes)) {
            val h = ByteBuffer.wrap(PublicSelfCheck.wavHeader(size, rate, channels = 2)).order(ByteOrder.LITTLE_ENDIAN)
            assertEquals(44, h.capacity())
            assertEquals(36 + size, h.getInt(4))
            assertEquals(2, h.getShort(22).toInt())
            assertEquals(rate, h.getInt(24))
            assertEquals(rate * 4, h.getInt(28))
            assertEquals(4, h.getShort(32).toInt())
            assertEquals(16, h.getShort(34).toInt())
            assertEquals(size, h.getInt(40))
        }
    }

    @Test fun exportRequiresLatestSuccessfulRunAndIsExclusive() {
        val gate = SelfCheckGate()
        assertFalse(gate.beginExport(0))
        val first = gate.begin()!!
        assertNull(gate.begin())
        assertFalse(gate.beginExport(first))
        gate.complete(true)
        assertTrue(gate.beginExport(first))
        assertFalse(gate.beginExport(first))
        assertNull(gate.begin())
        gate.endExport()
        val second = gate.begin()!!
        gate.complete(false)
        assertFalse(gate.beginExport(first))
        assertFalse(gate.beginExport(second))
        val third = gate.begin()!!
        gate.complete(true)
        assertFalse(gate.beginExport(first))
        assertTrue(gate.beginExport(third))
    }

    @Test fun wavIsBoundedMonoPcmWithoutMetadata() {
        for (rate in listOf(24_000, 44_100, 48_000)) checkHeader(rate)
    }

    @Test fun executeWithAdmissionSerializesTimesOutAndHonorsCancellation() {
        val gate = PlaybackAdmission(waitMs = 50L)
        assertTrue(gate.enter { false })
        try {
            val timeoutCalled = AtomicBoolean(false)
            val blockCalled = AtomicBoolean(false)
            val busy = PublicSelfCheck.executeWithAdmission(
                admission = gate,
                enabled = true,
                cancelled = { false },
                onTimeout = { timeoutCalled.set(true) },
            ) {
                blockCalled.set(true)
                "should-not-run"
            }
            assertNull(busy)
            assertTrue(timeoutCalled.get())
            assertFalse(blockCalled.get())

            val cancelTimeout = AtomicBoolean(false)
            val cancelBlock = AtomicBoolean(false)
            val cancelled = PublicSelfCheck.executeWithAdmission(
                admission = gate,
                enabled = true,
                cancelled = { true },
                onTimeout = { cancelTimeout.set(true) },
            ) {
                cancelBlock.set(true)
                "should-not-run"
            }
            assertNull(cancelled)
            assertFalse(cancelTimeout.get())
            assertFalse(cancelBlock.get())
        } finally {
            gate.leave()
        }

        val longGate = PlaybackAdmission(waitMs = 1_500L)
        val firstEntered = CountDownLatch(1)
        val releaseFirst = CountDownLatch(1)
        val secondRanAfterFirst = AtomicBoolean(false)
        val firstDone = AtomicBoolean(false)
        val t1 = Thread {
            PublicSelfCheck.executeWithAdmission(
                admission = longGate,
                enabled = true,
                cancelled = { false },
            ) {
                firstEntered.countDown()
                assertTrue(releaseFirst.await(2, TimeUnit.SECONDS))
                firstDone.set(true)
                "first"
            }
        }
        t1.start()
        assertTrue(firstEntered.await(2, TimeUnit.SECONDS))
        val t2 = Thread {
            val res = PublicSelfCheck.executeWithAdmission(
                admission = longGate,
                enabled = true,
                cancelled = { false },
            ) {
                secondRanAfterFirst.set(firstDone.get())
                "second"
            }
            assertEquals("second", res)
        }
        t2.start()
        Thread.sleep(30L)
        releaseFirst.countDown()
        t1.join(2_000)
        t2.join(2_000)
        assertFalse(t1.isAlive)
        assertFalse(t2.isAlive)
        assertTrue(secondRanAfterFirst.get())
    }

    private fun checkHeader(rate: Int) {
        val maxBytes = rate * 10
        for (size in listOf(-2, 0, 3, maxBytes + 2)) {
            assertTrue(runCatching { PublicSelfCheck.wavHeader(size, rate) }.isFailure)
        }
        for (size in listOf(2, maxBytes)) {
            val header = ByteBuffer.wrap(PublicSelfCheck.wavHeader(size, rate)).order(ByteOrder.LITTLE_ENDIAN)
            assertEquals(44, header.capacity())
            assertEquals("RIFF", String(header.array(), 0, 4))
            assertEquals(36 + size, header.getInt(4))
            assertEquals("WAVEfmt ", String(header.array(), 8, 8))
            assertEquals(16, header.getInt(16))
            assertEquals(1, header.getShort(20).toInt())
            assertEquals(1, header.getShort(22).toInt())
            assertEquals(rate, header.getInt(24))
            assertEquals(rate * 2, header.getInt(28))
            assertEquals(2, header.getShort(32).toInt())
            assertEquals(16, header.getShort(34).toInt())
            assertEquals("data", String(header.array(), 36, 4))
            assertEquals(size, header.getInt(40))
        }
    }
}
