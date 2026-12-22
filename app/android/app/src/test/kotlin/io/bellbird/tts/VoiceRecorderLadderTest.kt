package io.bellbird.tts

import io.bellbird.tts.roles.VoiceRecorder
import io.bellbird.tts.roles.selectPreferredSampleRate
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class VoiceRecorderLadderTest {

    @Test
    fun selectPreferredSampleRate_prefers48kAndFallsBackTo44k1Then16k() {
        assertEquals(10, VoiceRecorder.MAX_RECORD_SECONDS)
        assertEquals(listOf(48_000, 44_100, 16_000), VoiceRecorder.PREFERRED_SAMPLE_RATES.toList())

        val triedAll = mutableListOf<Int>()
        val picked48 = selectPreferredSampleRate { rate ->
            triedAll.add(rate)
            true
        }
        assertEquals(48_000, picked48)
        assertEquals(listOf(48_000), triedAll)

        val triedFallback = mutableListOf<Int>()
        val picked44 = selectPreferredSampleRate { rate ->
            triedFallback.add(rate)
            rate == 44_100
        }
        assertEquals(44_100, picked44)
        assertEquals(listOf(48_000, 44_100), triedFallback)

        val tried16 = mutableListOf<Int>()
        val picked16 = selectPreferredSampleRate { rate ->
            tried16.add(rate)
            rate == 16_000
        }
        assertEquals(16_000, picked16)
        assertEquals(listOf(48_000, 44_100, 16_000), tried16)

        assertNull(selectPreferredSampleRate { false })
    }
}
