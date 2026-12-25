package io.bellbird.tts

import io.bellbird.tts.speech.LanguageRegistryGen
import io.bellbird.tts.speech.spokenText
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class MultilingualSpokenTextTest {
    @Test
    fun allThirtyRegistrySampleTextsPassThroughSpokenTextUnchanged() {
        assertEquals(30, LanguageRegistryGen.ALL.size)
        for (spec in LanguageRegistryGen.ALL) {
            val result = spokenText(spec.sampleText)
            assertTrue(
                "spokenText returned empty for ${spec.code} (${spec.endonym})",
                result.isNotEmpty(),
            )
            assertEquals(
                "spokenText mutated sampleText for ${spec.code}",
                spec.sampleText.trim(),
                result,
            )
        }
    }

    @Test
    fun runtimeLanguageNormalizationPreservesValidFutureBcp47PrimarySubtags() {
        assertEquals(
            listOf("uk"),
            LanguageRegistryGen.normalizeRuntimeLanguageCodes(listOf("uk")),
        )
        assertEquals(
            listOf("zh", "uk", "quz"),
            LanguageRegistryGen.normalizeRuntimeLanguageCodes(
                listOf("cmn-Hans", "zh", "uk_UA", "quz", "UK", "bad!!", "123", "a", "abcd", ""),
            ),
        )
        assertEquals(
            emptyList<String>(),
            LanguageRegistryGen.normalizeRuntimeLanguageCodes(listOf("bad!!", "", "1234")),
        )
        // Legacy normalizeSupportedLanguages contract stays unchanged (drops unknown & falls back to zh/en).
        assertEquals(
            LanguageRegistryGen.DEFAULT_SUPPORTED_LANGUAGES,
            LanguageRegistryGen.normalizeSupportedLanguages(listOf("uk")),
        )
    }

    @Test
    fun parseSupportedLanguagesJsonPreservesFutureCodesWithoutForcingZhEnFallback() {
        assertEquals(
            listOf("uk"),
            EngineBridge.parseSupportedLanguagesJson("""["uk"]"""),
        )
        assertEquals(
            listOf("zh", "uk"),
            EngineBridge.parseSupportedLanguagesJson("""["cmn-CN", "uk", "bad!!", "zh"]"""),
        )
        assertNull(EngineBridge.parseSupportedLanguagesJson("""["bad!!", "1234"]"""))
        assertNull(EngineBridge.parseSupportedLanguagesJson("""[]"""))
        assertNull(EngineBridge.parseSupportedLanguagesJson("not-json"))
    }
}
