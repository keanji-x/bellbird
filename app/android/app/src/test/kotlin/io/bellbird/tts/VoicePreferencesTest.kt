package io.bellbird.tts

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class VoicePreferencesTest {

    @Test
    fun customStylePresetsJson_roundTripsSourceIsDesignedAndHandlesBackwardCompat() {
        val designed = StylePresetEntry(
            id = "custom_role_1",
            displayName = "甜美少女",
            controlPrompt = "年轻甜美少女，嗓音清脆软萌",
            description = "设计角色",
            isCustom = true,
            sourceId = "custom_18f01234_00",
            sourceIsDesigned = true,
        )
        val cloned = StylePresetEntry(
            id = "custom_role_2",
            displayName = "克隆角色",
            controlPrompt = "语速偏快",
            description = "",
            isCustom = true,
            sourceId = "custom_18f05678_01",
            sourceIsDesigned = false,
        )
        val styleOnly = StylePresetEntry(
            id = "custom_role_3",
            displayName = "纯风格",
            controlPrompt = "温柔舒缓",
            description = "",
            isCustom = true,
            sourceId = "",
            sourceIsDesigned = true, // Empty sourceId must normalize to false
        )

        val json = VoicePreferences.serializeCustomStylePresetsJson(listOf(designed, cloned, styleOnly))
        val parsed = VoicePreferences.parseCustomStylePresetsJson(json)
        assertEquals(3, parsed.size)

        assertEquals("custom_role_1", parsed[0].id)
        assertEquals("custom_18f01234_00", parsed[0].sourceId)
        assertTrue(parsed[0].sourceIsDesigned)
        assertEquals(true, parsed[0].toMap()["sourceIsDesigned"])

        assertEquals("custom_role_2", parsed[1].id)
        assertEquals("custom_18f05678_01", parsed[1].sourceId)
        assertFalse(parsed[1].sourceIsDesigned)
        assertEquals(false, parsed[1].toMap()["sourceIsDesigned"])

        assertEquals("custom_role_3", parsed[2].id)
        assertEquals("", parsed[2].sourceId)
        assertFalse(parsed[2].sourceIsDesigned)

        // Legacy JSON missing `sourceIsDesigned` defaults cleanly to false.
        val legacyJson = """[{"id":"custom_legacy","displayName":"旧角色","controlPrompt":"沉稳克制","description":"","sourceId":"custom_old_01"}]"""
        val legacyParsed = VoicePreferences.parseCustomStylePresetsJson(legacyJson)
        assertEquals(1, legacyParsed.size)
        assertEquals("custom_legacy", legacyParsed[0].id)
        assertEquals("custom_old_01", legacyParsed[0].sourceId)
        assertFalse(legacyParsed[0].sourceIsDesigned)

        // Escaped quotes, backslashes, extra unknown fields, and malformed JSON resilience.
        val special = StylePresetEntry(
            id = "custom_esc",
            displayName = "引号\"测试\\名",
            controlPrompt = "温柔舒缓",
            description = "带\"引号\"与\\斜杠",
            isCustom = true,
            sourceId = "custom_esc_01",
            sourceIsDesigned = true,
        )
        val specialRoundTrip = VoicePreferences.parseCustomStylePresetsJson(
            VoicePreferences.serializeCustomStylePresetsJson(listOf(special)),
        )
        assertEquals(1, specialRoundTrip.size)
        assertEquals(special.displayName, specialRoundTrip[0].displayName)
        assertEquals(special.description, specialRoundTrip[0].description)
        assertTrue(specialRoundTrip[0].sourceIsDesigned)

        assertTrue(VoicePreferences.parseCustomStylePresetsJson("not json").isEmpty())
        assertTrue(VoicePreferences.parseCustomStylePresetsJson("[]").isEmpty())
    }
}
