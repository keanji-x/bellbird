package io.bellbird.tts

import io.bellbird.tts.diagnostics.PublicSelfCheck
import io.bellbird.tts.diagnostics.SelfCheckGate
import java.lang.reflect.Modifier
import java.nio.ByteBuffer
import java.nio.ByteOrder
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
        val factory = factories.single()
        assertEquals("run", factory.name)
        assertEquals(listOf("android.content.Context"), factory.parameterTypes.map { it.name })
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
