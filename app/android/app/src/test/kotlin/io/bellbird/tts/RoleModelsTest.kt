package io.bellbird.tts

import io.bellbird.tts.roles.RoleBacking
import io.bellbird.tts.roles.StylePresetEntry
import io.bellbird.tts.speech.VoicePreferences
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class RoleModelsTest {

    @Test
    fun fromRawProducesAllFourVariants() {
        val builtin = RoleBacking.fromRaw(
            sourceId = "   ",
            sourceIsDesigned = false,
            controlPrompt = " ( ) ",
        )
        assertEquals(RoleBacking.BuiltinDefault, builtin)
        assertNull(builtin.effectiveDeliveryPrompt)
        assertEquals(VoicePreferences.DEFAULT_VOICE_ID, builtin.speakerVoiceId)
        assertFalse(builtin.isDesignedAnchor)
        assertFalse(builtin.isBakedDesignPromptFor(VoicePreferences.DEFAULT_VOICE_ID, "calm"))

        val textStyle = RoleBacking.fromRaw(
            sourceId = "",
            sourceIsDesigned = false,
            controlPrompt = "  (语速轻快，明亮自然)  ",
        )
        assertEquals(RoleBacking.TextOnlyStyle("语速轻快，明亮自然"), textStyle)
        assertEquals("语速轻快，明亮自然", textStyle.effectiveDeliveryPrompt)
        assertEquals(VoicePreferences.DEFAULT_VOICE_ID, textStyle.speakerVoiceId)
        assertFalse(textStyle.isDesignedAnchor)
        assertFalse(textStyle.isBakedDesignPromptFor(VoicePreferences.DEFAULT_VOICE_ID, "语速轻快，明亮自然"))

        val cloned = RoleBacking.fromRaw(
            sourceId = " custom_clone_01 ",
            sourceIsDesigned = false,
            controlPrompt = " (沉稳低声) ",
        )
        assertEquals(RoleBacking.ClonedAnchor("custom_clone_01", "沉稳低声"), cloned)
        assertEquals("沉稳低声", cloned.effectiveDeliveryPrompt)
        assertEquals("custom_clone_01", cloned.speakerVoiceId)
        assertFalse(cloned.isDesignedAnchor)

        val clonedNeutral = RoleBacking.fromRaw(
            sourceId = "custom_clone_02",
            sourceIsDesigned = false,
            controlPrompt = "",
        )
        assertEquals(RoleBacking.ClonedAnchor("custom_clone_02", null), clonedNeutral)
        assertNull(clonedNeutral.effectiveDeliveryPrompt)
        assertEquals("custom_clone_02", clonedNeutral.speakerVoiceId)
        assertFalse(clonedNeutral.isDesignedAnchor)

        val designed = RoleBacking.fromRaw(
            sourceId = " custom_design_01 ",
            sourceIsDesigned = true,
            controlPrompt = " (年轻甜美少女) ",
        )
        assertEquals(RoleBacking.DesignedAnchor("custom_design_01", "年轻甜美少女"), designed)
        assertEquals("custom_design_01", designed.speakerVoiceId)
        assertTrue(designed.isDesignedAnchor)
    }

    @Test
    fun designedAnchorSuppressesDeliveryPromptAndMatchesOnlyExactVoiceAndPrompt() {
        val entry = StylePresetEntry(
            id = "role_design_1",
            displayName = "甜美旁白",
            controlPrompt = " (年轻甜美少女) ",
            sourceId = "custom_design_01",
            sourceIsDesigned = true,
            isCustom = true,
        )
        val backing = entry.backing
        assertTrue(backing is RoleBacking.DesignedAnchor)
        assertNull(backing.effectiveDeliveryPrompt)
        assertNull(VoicePreferences.effectiveDeliveryPrompt(entry))
        assertTrue(backing.isBakedDesignPromptFor("custom_design_01", "年轻甜美少女"))
        assertFalse(backing.isBakedDesignPromptFor("custom_design_02", "年轻甜美少女"))
        assertFalse(backing.isBakedDesignPromptFor("custom_design_01", "沉稳男声"))
        assertFalse(backing.isBakedDesignPromptFor("custom_design_01", ""))

        val emptyBaked = RoleBacking.fromRaw(
            sourceId = "custom_design_empty",
            sourceIsDesigned = true,
            controlPrompt = "   ",
        )
        assertTrue(emptyBaked is RoleBacking.DesignedAnchor)
        assertNull(emptyBaked.effectiveDeliveryPrompt)
        assertFalse(emptyBaked.isBakedDesignPromptFor("custom_design_empty", ""))
    }

    @Test
    fun clonedAnchorPreservesDistinctDeliveryPromptAndNeverMatchesBakedCheck() {
        val cloned = RoleBacking.fromRaw(
            sourceId = "custom_clone_01",
            sourceIsDesigned = false,
            controlPrompt = "温柔低语",
        )
        assertEquals("温柔低语", cloned.effectiveDeliveryPrompt)
        assertEquals("custom_clone_01", cloned.speakerVoiceId)
        assertFalse(cloned.isDesignedAnchor)
        assertFalse(cloned.isBakedDesignPromptFor("custom_clone_01", "温柔低语"))
        assertFalse(cloned.isBakedDesignPromptFor("custom_clone_01", ""))
    }

    @Test
    fun emptySourceWithDesignedFlagNormalizesToTextOnlyOrBuiltinDefault() {
        val textOnly = RoleBacking.fromRaw(
            sourceId = "",
            sourceIsDesigned = true,
            controlPrompt = "温柔舒缓，娓娓道来",
        )
        assertEquals(RoleBacking.TextOnlyStyle("温柔舒缓，娓娓道来"), textOnly)
        assertFalse(textOnly.isDesignedAnchor)
        assertEquals("温柔舒缓，娓娓道来", textOnly.effectiveDeliveryPrompt)
        assertEquals(VoicePreferences.DEFAULT_VOICE_ID, textOnly.speakerVoiceId)

        val builtin = RoleBacking.fromRaw(
            sourceId = "  ",
            sourceIsDesigned = true,
            controlPrompt = "<|()|>",
        )
        assertEquals(RoleBacking.BuiltinDefault, builtin)
        assertFalse(builtin.isDesignedAnchor)
        assertNull(builtin.effectiveDeliveryPrompt)
        assertEquals(VoicePreferences.DEFAULT_VOICE_ID, builtin.speakerVoiceId)
    }

    @Test
    fun stylePresetEntryBackingRespectsCustomSanitizer() {
        val entry = StylePresetEntry(
            id = "custom_sanitized",
            displayName = "自定义",
            controlPrompt = "RAW_PROMPT",
            sourceId = "custom_design_99",
            sourceIsDesigned = true,
        )
        val backing = entry.backing { it.lowercase() }
        assertEquals(RoleBacking.DesignedAnchor("custom_design_99", "raw_prompt"), backing)
        assertTrue(backing.isBakedDesignPromptFor("custom_design_99", "raw_prompt"))
        assertFalse(backing.isBakedDesignPromptFor("custom_design_99", "RAW_PROMPT"))
    }
}
