package io.bellbird.tts

import android.speech.tts.TextToSpeech
import io.bellbird.tts.roles.VoiceEntry
import io.bellbird.tts.speech.EngineInitGate
import io.bellbird.tts.speech.LanguageRegistryGen
import io.bellbird.tts.speech.SupportedLanguagesCache
import io.bellbird.tts.speech.VoiceCatalog
import io.bellbird.tts.speech.VoicePreferences
import java.util.Locale
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.atomic.AtomicReference
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class BellbirdTtsMetadataTest {
    private val zhStory = VoiceEntry("zh_story_warm", "温润说书", "zh-CN", "")
    private val zhCalm = VoiceEntry("zh_narrator_calm", "沉稳旁白", "zh-CN", "")
    private val enStudio = VoiceEntry("en_narrator_studio", "Studio EN", "en-US", "")
    private val customZh = VoiceEntry("custom_18f0_00", "自定义朗读者", "zh-CN", "")
    private val customEn = VoiceEntry("custom_en_01", "Custom EN", "en-US", "")
    private val voxDefault = VoiceEntry("voxcpm_default", "默认", "zh-CN", "")

    private fun assertAospLanguageConsistency(
        voices: List<VoiceEntry>,
        preferred: String,
        lang: String?,
        expectedLocale: Locale,
        postLoadVoices: List<VoiceEntry> = voices,
    ): String {
        if (lang != null) {
            assertTrue(
                "onIsLanguageAvailable must accept lang=$lang",
                TtsMetadataResolver.isSupportedLanguage(lang),
            )
        }
        val defaultName = TtsMetadataResolver.resolveDefaultVoiceName(voices, preferred, lang)
        assertTrue("default voice name for lang=$lang must not be blank", defaultName.isNotBlank())
        assertTrue(
            "onLoadVoice/onIsValidVoiceName must accept default voice '$defaultName' for lang=$lang",
            TtsMetadataResolver.isValidVoiceName(postLoadVoices, preferred, defaultName),
        )
        val exposed = TtsMetadataResolver.resolveVoices(postLoadVoices, preferred)
        val matchingEntry = exposed.firstOrNull { it.voiceId == defaultName }
        assertTrue(
            "onGetVoices must expose default voice '$defaultName' for lang=$lang (got ${exposed.map { it.voiceId }})",
            matchingEntry != null,
        )
        assertEquals(
            "voice '$defaultName' for lang=$lang must match exact locale $expectedLocale",
            expectedLocale,
            Locale.forLanguageTag(matchingEntry!!.languageTag),
        )
        return defaultName
    }

    private fun assertAospSetLanguageAndSynthesize(
        defaultLookupVoices: List<VoiceEntry>,
        postLoadVoices: List<VoiceEntry>,
        warmCatalog: List<VoiceEntry>,
        setLanguagePreferred: String,
        synthesisPreferred: String,
        lang: String?,
        expectedDefaultName: String,
        expectedLocale: Locale,
        expectedSynthesizedVoiceId: String,
    ) {
        val defaultName = assertAospLanguageConsistency(
            voices = defaultLookupVoices,
            preferred = setLanguagePreferred,
            lang = lang,
            expectedLocale = expectedLocale,
            postLoadVoices = postLoadVoices,
        )
        assertEquals(expectedDefaultName, defaultName)
        val synthesized = TtsMetadataResolver.resolveSynthesisVoiceName(
            initializedVoices = warmCatalog,
            preferredVoiceId = synthesisPreferred,
            requestedVoiceName = defaultName,
            lang = lang,
        )
        assertEquals(expectedSynthesizedVoiceId, synthesized)
        assertFalse(
            "synthetic alias '$synthesized' must never reach Rust synthesis",
            synthesized == TtsMetadataResolver.DEFAULT_CHINESE_VOICE_ID ||
                synthesized == TtsMetadataResolver.COLD_START_ENGLISH_VOICE_ID,
        )
        assertTrue(
            "synthesized voice '$synthesized' must exist in warm catalog ${warmCatalog.map { it.voiceId }}",
            warmCatalog.any { it.voiceId == synthesized },
        )
    }

    @Test
    fun coldStartMetadata_handlesFreshLegacyCustomAndEnglishPreferencesWithoutFalseRejectsOrPinning() {
        // 1. Fresh install default (`voxcpm_default`): ZH gets `zh_default`, EN gets `en_default`.
        assertEquals("voxcpm_default", VoicePreferences.DEFAULT_VOICE_ID)
        assertEquals(
            TtsMetadataResolver.DEFAULT_CHINESE_VOICE_ID,
            assertAospLanguageConsistency(emptyList(), VoicePreferences.DEFAULT_VOICE_ID, "zho", Locale.SIMPLIFIED_CHINESE),
        )
        assertEquals(
            TtsMetadataResolver.DEFAULT_CHINESE_VOICE_ID,
            assertAospLanguageConsistency(emptyList(), VoicePreferences.DEFAULT_VOICE_ID, "cmn", Locale.SIMPLIFIED_CHINESE),
        )
        assertEquals(
            TtsMetadataResolver.DEFAULT_CHINESE_VOICE_ID,
            assertAospLanguageConsistency(emptyList(), VoicePreferences.DEFAULT_VOICE_ID, "zh-CN", Locale.SIMPLIFIED_CHINESE),
        )
        assertEquals(
            TtsMetadataResolver.DEFAULT_CHINESE_VOICE_ID,
            assertAospLanguageConsistency(emptyList(), VoicePreferences.DEFAULT_VOICE_ID, null, Locale.SIMPLIFIED_CHINESE),
        )
        assertEquals(
            TtsMetadataResolver.COLD_START_ENGLISH_VOICE_ID,
            assertAospLanguageConsistency(emptyList(), VoicePreferences.DEFAULT_VOICE_ID, "eng", Locale.US),
        )
        assertEquals(
            TtsMetadataResolver.COLD_START_ENGLISH_VOICE_ID,
            assertAospLanguageConsistency(emptyList(), VoicePreferences.DEFAULT_VOICE_ID, "en", Locale.US),
        )
        assertEquals(
            TtsMetadataResolver.COLD_START_ENGLISH_VOICE_ID,
            assertAospLanguageConsistency(emptyList(), VoicePreferences.DEFAULT_VOICE_ID, " en_US ", Locale.US),
        )
        assertFalse(TtsMetadataResolver.isSupportedLanguage(null))
        assertFalse(TtsMetadataResolver.isSupportedLanguage(""))
        assertFalse(TtsMetadataResolver.isSupportedLanguage("   "))
        assertFalse(TtsMetadataResolver.isSupportedLanguage("fra"))

        // 2. Legacy Qwen3 saved default (`zh_story_warm`): cold defaults stay on stable dynamic
        //    aliases (`zh_default` / `en_default`), while legacy & custom IDs remain accepted.
        assertEquals(
            TtsMetadataResolver.DEFAULT_CHINESE_VOICE_ID,
            assertAospLanguageConsistency(emptyList(), "zh_story_warm", "zho", Locale.SIMPLIFIED_CHINESE),
        )
        val legacyEn = assertAospLanguageConsistency(emptyList(), "zh_story_warm", "eng", Locale.US)
        assertEquals(TtsMetadataResolver.COLD_START_ENGLISH_VOICE_ID, legacyEn)
        assertFalse(legacyEn.startsWith("zh"))
        assertTrue(TtsMetadataResolver.isValidVoiceName(emptyList(), "zh_story_warm", "voxcpm_default"))
        assertTrue(TtsMetadataResolver.isValidVoiceName(emptyList(), "zh_story_warm", "zh_story_warm"))
        assertTrue(TtsMetadataResolver.isValidVoiceName(emptyList(), "zh_story_warm", "custom_18f01234_00"))
        assertTrue(TtsMetadataResolver.isValidVoiceName(emptyList(), "zh_story_warm", "en_narrator_studio"))

        // 3. Saved custom voice preference (`custom_18f0_00`): dynamic aliases avoid pinning,
        //    and explicit custom_* voices remain accepted during cold start.
        assertEquals(
            TtsMetadataResolver.DEFAULT_CHINESE_VOICE_ID,
            assertAospLanguageConsistency(emptyList(), "custom_18f0_00", "zho", Locale.SIMPLIFIED_CHINESE),
        )
        assertEquals(
            TtsMetadataResolver.COLD_START_ENGLISH_VOICE_ID,
            assertAospLanguageConsistency(emptyList(), "custom_18f0_00", "eng", Locale.US),
        )
        assertTrue(TtsMetadataResolver.isValidVoiceName(emptyList(), "custom_18f0_00", "custom_18f0_00"))
        assertTrue(TtsMetadataResolver.isValidVoiceName(emptyList(), "custom_18f0_00", "custom_other_99"))
        assertTrue(TtsMetadataResolver.isValidVoiceName(emptyList(), "custom_18f0_00", "voxcpm_default"))

        // 4. Saved English preference (`en_narrator_studio`): cold defaults use dynamic aliases so
        //    a cold -> warm VoxCPM2 upgrade never fails AOSP `setLanguage()`, while explicit
        //    `en_narrator_studio` remains exposed and valid during cold start.
        assertEquals(
            TtsMetadataResolver.COLD_START_ENGLISH_VOICE_ID,
            assertAospLanguageConsistency(emptyList(), "en_narrator_studio", "eng", Locale.US),
        )
        assertEquals(
            TtsMetadataResolver.DEFAULT_CHINESE_VOICE_ID,
            assertAospLanguageConsistency(emptyList(), "en_narrator_studio", "zho", Locale.SIMPLIFIED_CHINESE),
        )
        val enVoices = TtsMetadataResolver.resolveVoices(emptyList(), "en_narrator_studio")
        assertEquals(
            listOf(
                TtsMetadataResolver.DEFAULT_CHINESE_VOICE_ID,
                TtsMetadataResolver.COLD_START_ENGLISH_VOICE_ID,
                "en_narrator_studio",
                "voxcpm_default",
            ),
            enVoices.map { it.voiceId },
        )
        assertEquals(Locale.SIMPLIFIED_CHINESE, Locale.forLanguageTag(enVoices[0].languageTag))
        assertEquals(Locale.US, Locale.forLanguageTag(enVoices[1].languageTag))
        assertEquals(Locale.US, Locale.forLanguageTag(enVoices[2].languageTag))
        assertEquals(Locale.SIMPLIFIED_CHINESE, Locale.forLanguageTag(enVoices[3].languageTag))

        // 5. Blank or hostile preference normalizes cleanly to dynamic aliases + `voxcpm_default`.
        for (badPref in listOf("", "   ", "../evil", "bad voice")) {
            assertEquals(
                TtsMetadataResolver.DEFAULT_CHINESE_VOICE_ID,
                assertAospLanguageConsistency(emptyList(), badPref, "zho", Locale.SIMPLIFIED_CHINESE),
            )
            assertEquals(
                TtsMetadataResolver.COLD_START_ENGLISH_VOICE_ID,
                assertAospLanguageConsistency(emptyList(), badPref, "eng", Locale.US),
            )
        }

        // 6. Blank, unknown, and malformed voice names are rejected even during cold start.
        val rejected = listOf(
            null,
            "",
            "   ",
            "nonexistent_voice",
            "custom_",
            "custom_../escape",
            "custom_UPPER",
            "custom_with space",
            "../voxcpm_default",
            "voxcpm_default ",
            "a".repeat(49),
        )
        for (badName in rejected) {
            assertFalse(
                "cold-start must reject malformed/unknown voice '$badName'",
                TtsMetadataResolver.isValidVoiceName(emptyList(), VoicePreferences.DEFAULT_VOICE_ID, badName),
            )
        }
    }

    @Test
    fun initializedMetadata_switchesToExactCatalogAndResolvesColdStartSynthesisHandoff() {
        val multiLangVoices = listOf(zhCalm, zhStory, enStudio, customZh)

        // Warm legacy multi-speaker catalog keeps all native voices plus dynamic aliases (`zh_default`,
        // `en_default`) so cold-issued defaults survive cold -> warm AOSP `getVoices()` lookups.
        assertEquals(
            multiLangVoices.map { it.voiceId } + listOf(
                TtsMetadataResolver.DEFAULT_CHINESE_VOICE_ID,
                TtsMetadataResolver.COLD_START_ENGLISH_VOICE_ID,
            ),
            TtsMetadataResolver.resolveVoices(multiLangVoices, zhStory.voiceId).map { it.voiceId },
        )
        assertEquals(customZh.voiceId, TtsMetadataResolver.resolveDefaultVoiceName(multiLangVoices, customZh.voiceId, "zho"))
        assertEquals(customZh.voiceId, TtsMetadataResolver.resolveDefaultVoiceName(multiLangVoices, customZh.voiceId, "zh"))
        assertEquals(customZh.voiceId, TtsMetadataResolver.resolveDefaultVoiceName(multiLangVoices, customZh.voiceId, null))
        assertEquals(enStudio.voiceId, TtsMetadataResolver.resolveDefaultVoiceName(multiLangVoices, customZh.voiceId, "eng"))
        assertEquals(enStudio.voiceId, TtsMetadataResolver.resolveDefaultVoiceName(multiLangVoices, customZh.voiceId, "en"))
        assertEquals(enStudio.voiceId, TtsMetadataResolver.resolveDefaultVoiceName(multiLangVoices, enStudio.voiceId, "eng"))
        assertEquals(zhCalm.voiceId, TtsMetadataResolver.resolveDefaultVoiceName(multiLangVoices, enStudio.voiceId, "zho"))

        // Warm VoxCPM2 catalog honors active catalog entries AND engine-issued dynamic / legacy
        // built-in aliases (`zh_default`, `en_default`, `zh_story_warm`) while strictly rejecting
        // deleted custom or unknown voice names.
        val voxVoices = listOf(voxDefault, customZh)
        assertTrue(TtsMetadataResolver.isValidVoiceName(voxVoices, voxDefault.voiceId, voxDefault.voiceId))
        assertTrue(TtsMetadataResolver.isValidVoiceName(voxVoices, voxDefault.voiceId, customZh.voiceId))
        assertTrue(TtsMetadataResolver.isValidVoiceName(voxVoices, voxDefault.voiceId, "zh_story_warm"))
        assertTrue(TtsMetadataResolver.isValidVoiceName(voxVoices, voxDefault.voiceId, TtsMetadataResolver.DEFAULT_CHINESE_VOICE_ID))
        assertTrue(TtsMetadataResolver.isValidVoiceName(voxVoices, voxDefault.voiceId, TtsMetadataResolver.COLD_START_ENGLISH_VOICE_ID))
        assertFalse(TtsMetadataResolver.isValidVoiceName(voxVoices, voxDefault.voiceId, "custom_deleted"))
        assertFalse(TtsMetadataResolver.isValidVoiceName(voxVoices, voxDefault.voiceId, "nonexistent_voice"))
        assertFalse(TtsMetadataResolver.isValidVoiceName(voxVoices, voxDefault.voiceId, ""))
        assertFalse(TtsMetadataResolver.isValidVoiceName(voxVoices, voxDefault.voiceId, null))

        // Cold -> warm AOSP `setLanguage()` race transitions: default voice returned while cold
        // MUST pass warm `isValidVoiceName`, appear in warm `resolveVoices` with exact locale, and
        // synthesize with the right concrete voice on BOTH legacy Qwen3 and VoxCPM2 catalogs.
        assertAospSetLanguageAndSynthesize(
            defaultLookupVoices = emptyList(),
            postLoadVoices = multiLangVoices,
            warmCatalog = multiLangVoices,
            setLanguagePreferred = zhStory.voiceId,
            synthesisPreferred = zhStory.voiceId,
            lang = "eng",
            expectedDefaultName = TtsMetadataResolver.COLD_START_ENGLISH_VOICE_ID,
            expectedLocale = Locale.US,
            expectedSynthesizedVoiceId = enStudio.voiceId,
        )
        assertAospSetLanguageAndSynthesize(
            defaultLookupVoices = emptyList(),
            postLoadVoices = multiLangVoices,
            warmCatalog = multiLangVoices,
            setLanguagePreferred = enStudio.voiceId,
            synthesisPreferred = enStudio.voiceId,
            lang = "zho",
            expectedDefaultName = TtsMetadataResolver.DEFAULT_CHINESE_VOICE_ID,
            expectedLocale = Locale.SIMPLIFIED_CHINESE,
            expectedSynthesizedVoiceId = zhCalm.voiceId,
        )
        assertAospSetLanguageAndSynthesize(
            defaultLookupVoices = emptyList(),
            postLoadVoices = voxVoices,
            warmCatalog = voxVoices,
            setLanguagePreferred = "en_narrator_studio",
            synthesisPreferred = "en_narrator_studio",
            lang = "eng",
            expectedDefaultName = TtsMetadataResolver.COLD_START_ENGLISH_VOICE_ID,
            expectedLocale = Locale.US,
            expectedSynthesizedVoiceId = voxDefault.voiceId,
        )
        assertAospSetLanguageAndSynthesize(
            defaultLookupVoices = emptyList(),
            postLoadVoices = voxVoices,
            warmCatalog = voxVoices,
            setLanguagePreferred = customZh.voiceId,
            synthesisPreferred = customZh.voiceId,
            lang = "zho",
            expectedDefaultName = TtsMetadataResolver.DEFAULT_CHINESE_VOICE_ID,
            expectedLocale = Locale.SIMPLIFIED_CHINESE,
            expectedSynthesizedVoiceId = customZh.voiceId,
        )

        // Legacy cached aliases (`zh_story_warm`, `en_default`, `zh_default`) resolve cleanly even
        // when `request.language` is omitted. On VoxCPM2, a missing/stale preference falls back to
        // `voxcpm_default` instead of hijacking an unrelated custom clone.
        assertEquals(
            voxDefault.voiceId,
            TtsMetadataResolver.resolveSynthesisVoiceName(
                initializedVoices = listOf(voxDefault, customZh, customEn),
                preferredVoiceId = "zh_story_warm",
                requestedVoiceName = TtsMetadataResolver.COLD_START_ENGLISH_VOICE_ID,
                lang = null,
            ),
        )
        assertEquals(
            voxDefault.voiceId,
            TtsMetadataResolver.resolveSynthesisVoiceName(
                initializedVoices = voxVoices,
                preferredVoiceId = "zh_story_warm",
                requestedVoiceName = "zh_story_warm",
                lang = null,
            ),
        )
        assertEquals(
            enStudio.voiceId,
            TtsMetadataResolver.resolveSynthesisVoiceName(
                initializedVoices = multiLangVoices,
                preferredVoiceId = zhStory.voiceId,
                requestedVoiceName = TtsMetadataResolver.COLD_START_ENGLISH_VOICE_ID,
                lang = null,
            ),
        )

        // Explicit custom voice accepted during cold start is honored once present, or falls back if deleted.
        assertEquals(
            customZh.voiceId,
            TtsMetadataResolver.resolveSynthesisVoiceName(
                initializedVoices = voxVoices,
                preferredVoiceId = voxDefault.voiceId,
                requestedVoiceName = customZh.voiceId,
                lang = "zho",
            ),
        )
        assertEquals(
            voxDefault.voiceId,
            TtsMetadataResolver.resolveSynthesisVoiceName(
                initializedVoices = voxVoices,
                preferredVoiceId = voxDefault.voiceId,
                requestedVoiceName = "custom_deleted_01",
                lang = "zho",
            ),
        )
    }

    @Test
    fun warmVoxCpmCatalog_routesBothLanguagesToActiveClonedVoiceAndPreservesAospContract() {
        val voxVoices = listOf(voxDefault, customZh)
        val multiCustomVoxVoices = listOf(voxDefault, customZh, customEn)
        val enOnlyCustomVoxVoices = listOf(voxDefault, customEn)

        // Warm VoxCPM2 exposes both dynamic aliases (`zh_default` -> zh-CN, `en_default` -> en-US)
        // alongside concrete voices so AOSP `setLanguage()` always sees exact locale matches
        // without pinning a concrete speaker into `mParams`.
        assertEquals(
            listOf(
                voxDefault.voiceId,
                customZh.voiceId,
                TtsMetadataResolver.DEFAULT_CHINESE_VOICE_ID,
                TtsMetadataResolver.COLD_START_ENGLISH_VOICE_ID,
            ),
            TtsMetadataResolver.resolveVoices(voxVoices, customZh.voiceId).map { it.voiceId },
        )

        // Issue #35 regression: full AOSP `setLanguage()` + `onSynthesizeText()` sequence with a
        // cloned `custom_*` voice (tagged `zh-CN` by default) routes English AND Chinese to `customZh`.
        for (lang in listOf("eng", "en", "en-US")) {
            assertAospSetLanguageAndSynthesize(
                defaultLookupVoices = voxVoices,
                postLoadVoices = voxVoices,
                warmCatalog = voxVoices,
                setLanguagePreferred = customZh.voiceId,
                synthesisPreferred = customZh.voiceId,
                lang = lang,
                expectedDefaultName = TtsMetadataResolver.COLD_START_ENGLISH_VOICE_ID,
                expectedLocale = Locale.US,
                expectedSynthesizedVoiceId = customZh.voiceId,
            )
        }
        for (lang in listOf("zho", "zh", "cmn", "zh-CN", null)) {
            assertAospSetLanguageAndSynthesize(
                defaultLookupVoices = voxVoices,
                postLoadVoices = voxVoices,
                warmCatalog = voxVoices,
                setLanguagePreferred = customZh.voiceId,
                synthesisPreferred = customZh.voiceId,
                lang = lang,
                expectedDefaultName = TtsMetadataResolver.DEFAULT_CHINESE_VOICE_ID,
                expectedLocale = Locale.SIMPLIFIED_CHINESE,
                expectedSynthesizedVoiceId = customZh.voiceId,
            )
        }

        // Symmetric case: active `en-US`-tagged clone (`customEn`) is ALSO honored for Chinese
        // `setLanguage(Locale.CHINA)` -> `zh_default` -> synthesis (`customEn`), never hijacked
        // by `voxcpm_default`.
        assertAospSetLanguageAndSynthesize(
            defaultLookupVoices = enOnlyCustomVoxVoices,
            postLoadVoices = enOnlyCustomVoxVoices,
            warmCatalog = enOnlyCustomVoxVoices,
            setLanguagePreferred = customEn.voiceId,
            synthesisPreferred = customEn.voiceId,
            lang = "zho",
            expectedDefaultName = TtsMetadataResolver.DEFAULT_CHINESE_VOICE_ID,
            expectedLocale = Locale.SIMPLIFIED_CHINESE,
            expectedSynthesizedVoiceId = customEn.voiceId,
        )
        assertAospSetLanguageAndSynthesize(
            defaultLookupVoices = enOnlyCustomVoxVoices,
            postLoadVoices = enOnlyCustomVoxVoices,
            warmCatalog = enOnlyCustomVoxVoices,
            setLanguagePreferred = customEn.voiceId,
            synthesisPreferred = customEn.voiceId,
            lang = "eng",
            expectedDefaultName = TtsMetadataResolver.COLD_START_ENGLISH_VOICE_ID,
            expectedLocale = Locale.US,
            expectedSynthesizedVoiceId = customEn.voiceId,
        )

        // Direct synthesis calls with omitted/blank voice name or language still route to active clone.
        for ((requested, lang) in listOf(
            TtsMetadataResolver.COLD_START_ENGLISH_VOICE_ID to null,
            TtsMetadataResolver.DEFAULT_CHINESE_VOICE_ID to null,
            null to "eng",
            "" to "eng",
            null to "zho",
            "" to "zho",
        )) {
            assertEquals(
                "requested=$requested lang=$lang must honor active cloned voice",
                customZh.voiceId,
                TtsMetadataResolver.resolveSynthesisVoiceName(
                    initializedVoices = voxVoices,
                    preferredVoiceId = customZh.voiceId,
                    requestedVoiceName = requested,
                    lang = lang,
                ),
            )
        }

        // Dynamic role switching: a reader client initialized BEFORE cloning (`voxcpm_default`)
        // holds `zh_default` or `en_default` and automatically tracks subsequent role switches
        // (`voxcpm_default` -> `customZh` -> `customEn`) in BOTH Chinese and English.
        for ((lang, alias, locale) in listOf(
            Triple("eng", TtsMetadataResolver.COLD_START_ENGLISH_VOICE_ID, Locale.US),
            Triple("zho", TtsMetadataResolver.DEFAULT_CHINESE_VOICE_ID, Locale.SIMPLIFIED_CHINESE),
        )) {
            for (nextPreferred in listOf(voxDefault.voiceId, customZh.voiceId, customEn.voiceId)) {
                assertAospSetLanguageAndSynthesize(
                    defaultLookupVoices = listOf(voxDefault),
                    postLoadVoices = listOf(voxDefault),
                    warmCatalog = multiCustomVoxVoices,
                    setLanguagePreferred = voxDefault.voiceId,
                    synthesisPreferred = nextPreferred,
                    lang = lang,
                    expectedDefaultName = alias,
                    expectedLocale = locale,
                    expectedSynthesizedVoiceId = nextPreferred,
                )
            }
        }

        // Explicit `setVoice` concrete voice requests always override the preferred role.
        assertEquals(
            customEn.voiceId,
            TtsMetadataResolver.resolveSynthesisVoiceName(
                initializedVoices = multiCustomVoxVoices,
                preferredVoiceId = customZh.voiceId,
                requestedVoiceName = customEn.voiceId,
                lang = "eng",
            ),
        )
        assertEquals(
            voxDefault.voiceId,
            TtsMetadataResolver.resolveSynthesisVoiceName(
                initializedVoices = voxVoices,
                preferredVoiceId = customZh.voiceId,
                requestedVoiceName = voxDefault.voiceId,
                lang = "eng",
            ),
        )

        // Deleted preferred voice on VoxCPM2 falls back deterministically to `voxcpm_default`,
        // never picking an unrelated custom clone by language tag or list order.
        assertEquals(
            voxDefault.voiceId,
            TtsMetadataResolver.resolveSynthesisVoiceName(
                initializedVoices = voxVoices,
                preferredVoiceId = "custom_deleted_01",
                requestedVoiceName = TtsMetadataResolver.COLD_START_ENGLISH_VOICE_ID,
                lang = "eng",
            ),
        )
        assertEquals(
            voxDefault.voiceId,
            TtsMetadataResolver.resolveSynthesisVoiceName(
                initializedVoices = multiCustomVoxVoices,
                preferredVoiceId = "custom_deleted_01",
                requestedVoiceName = TtsMetadataResolver.COLD_START_ENGLISH_VOICE_ID,
                lang = "eng",
            ),
        )
        assertEquals(
            voxDefault.voiceId,
            TtsMetadataResolver.resolveSynthesisVoiceName(
                initializedVoices = listOf(customEn, customZh, voxDefault),
                preferredVoiceId = "custom_deleted_01",
                requestedVoiceName = TtsMetadataResolver.COLD_START_ENGLISH_VOICE_ID,
                lang = "eng",
            ),
        )

        // Empty-catalog synthesis policy (e.g. voice JSON parse failure after init):
        // - Preserve explicit safe concrete requests.
        // - Never leak synthetic aliases (`zh_default`, `en_default`) to Rust.
        // - Reject malformed/whitespace-padded requests and fall back to concrete preferred/default.
        assertEquals(
            customEn.voiceId,
            TtsMetadataResolver.resolveSynthesisVoiceName(
                initializedVoices = emptyList(),
                preferredVoiceId = customZh.voiceId,
                requestedVoiceName = customEn.voiceId,
                lang = "eng",
            ),
        )
        assertEquals(
            customZh.voiceId,
            TtsMetadataResolver.resolveSynthesisVoiceName(
                initializedVoices = emptyList(),
                preferredVoiceId = customZh.voiceId,
                requestedVoiceName = TtsMetadataResolver.COLD_START_ENGLISH_VOICE_ID,
                lang = "eng",
            ),
        )
        assertEquals(
            customZh.voiceId,
            TtsMetadataResolver.resolveSynthesisVoiceName(
                initializedVoices = emptyList(),
                preferredVoiceId = customZh.voiceId,
                requestedVoiceName = TtsMetadataResolver.DEFAULT_CHINESE_VOICE_ID,
                lang = "zho",
            ),
        )
        assertEquals(
            customZh.voiceId,
            TtsMetadataResolver.resolveSynthesisVoiceName(
                initializedVoices = emptyList(),
                preferredVoiceId = customZh.voiceId,
                requestedVoiceName = "voxcpm_default ",
                lang = "zho",
            ),
        )
        assertEquals(
            voxDefault.voiceId,
            TtsMetadataResolver.resolveSynthesisVoiceName(
                initializedVoices = emptyList(),
                preferredVoiceId = TtsMetadataResolver.COLD_START_ENGLISH_VOICE_ID,
                requestedVoiceName = TtsMetadataResolver.COLD_START_ENGLISH_VOICE_ID,
                lang = "eng",
            ),
        )
        assertEquals(
            voxDefault.voiceId,
            TtsMetadataResolver.resolveSynthesisVoiceName(
                initializedVoices = emptyList(),
                preferredVoiceId = TtsMetadataResolver.DEFAULT_CHINESE_VOICE_ID,
                requestedVoiceName = TtsMetadataResolver.DEFAULT_CHINESE_VOICE_ID,
                lang = "zho",
            ),
        )
        assertEquals(
            voxDefault.voiceId,
            TtsMetadataResolver.resolveSynthesisVoiceName(
                initializedVoices = listOf(voxDefault),
                preferredVoiceId = voxDefault.voiceId,
                requestedVoiceName = TtsMetadataResolver.COLD_START_ENGLISH_VOICE_ID,
                lang = "eng",
            ),
        )
    }

    @Test
    fun engineInitGate_lockFreeReadsNeverBlockOnInitLockOrCatalogRefreshAndPublishBeforeInitialized() {
        val initEntered = CountDownLatch(1)
        val releaseInit = CountDownLatch(1)
        val initDone = CountDownLatch(1)
        val mutationEntered = CountDownLatch(1)
        val releaseMutation = CountDownLatch(1)
        val mutationDone = CountDownLatch(1)

        val loadCalls = AtomicInteger(0)
        val asyncLaunches = AtomicInteger(0)
        val blockNextLoad = AtomicBoolean(false)
        val observedInitializedDuringFirstLoad = AtomicBoolean(true)

        val initialVoices = listOf(voxDefault, enStudio, customZh)
        val mutatedVoices = listOf(voxDefault, enStudio, customZh, customEn)
        val nativeVoices = AtomicReference(initialVoices)

        lateinit var gate: EngineInitGate
        val catalog = VoiceCatalog {
            val call = loadCalls.incrementAndGet()
            if (call == 1) {
                // Must publish voices BEFORE `@Volatile initialized = true` is flipped.
                observedInitializedDuringFirstLoad.set(gate.initialized)
            }
            if (blockNextLoad.compareAndSet(true, false)) {
                mutationEntered.countDown()
                assertTrue("mutation load should be released", releaseMutation.await(5, TimeUnit.SECONDS))
            }
            nativeVoices.get()
        }
        gate = EngineInitGate(
            voices = catalog,
            launchAsync = {
                asyncLaunches.incrementAndGet()
                Thread(it, "TestAsyncInit").start()
            },
        )

        val initThread = Thread({
            assertTrue(
                gate.ensureInitialized {
                    initEntered.countDown()
                    // Hold real EngineInitGate.initLock to simulate slow ~10s Hexagon NPU cold start.
                    assertTrue(releaseInit.await(5, TimeUnit.SECONDS))
                    true
                },
            )
            initDone.countDown()
        }, "TestColdInit")
        initThread.start()

        try {
            assertTrue("init thread should acquire initLock", initEntered.await(2, TimeUnit.SECONDS))

            // Phase 1: While real initLock is held, Binder metadata reads complete immediately,
            // do not invoke VoiceCatalog.load(), and do not spawn duplicate async init threads.
            val startNs = System.nanoTime()
            val coldSnapshot = gate.readCachedVoicesOrTriggerInit {
                gate.ensureInitialized { true }
            }
            val coldDefaultEn = TtsMetadataResolver.resolveDefaultVoiceName(coldSnapshot, "zh_story_warm", "eng")
            val coldValidVox = TtsMetadataResolver.isValidVoiceName(coldSnapshot, "zh_story_warm", "voxcpm_default")
            val coldValidCustom = TtsMetadataResolver.isValidVoiceName(coldSnapshot, "zh_story_warm", customZh.voiceId)
            val elapsedMs = TimeUnit.NANOSECONDS.toMillis(System.nanoTime() - startNs)

            assertTrue("cold-start read must not block on initLock (took ${elapsedMs}ms)", elapsedMs < 200)
            assertTrue(coldSnapshot.isEmpty())
            assertEquals(0, loadCalls.get())
            assertEquals(0, asyncLaunches.get())
            assertEquals(TtsMetadataResolver.COLD_START_ENGLISH_VOICE_ID, coldDefaultEn)
            assertTrue(coldValidVox)
            assertTrue(coldValidCustom)

            // Phase 2: Release initLock and verify exact publication ordering & 0-JNI warm reads.
            releaseInit.countDown()
            assertTrue("init thread should finish", initDone.await(2, TimeUnit.SECONDS))

            assertTrue(gate.initialized)
            assertFalse(
                "VoiceCatalog.refresh() must run BEFORE initialized=true is published",
                observedInitializedDuringFirstLoad.get(),
            )
            assertEquals(1, loadCalls.get())

            val warmSnapshot = gate.readCachedVoicesOrTriggerInit {
                error("already initialized; must never re-enter init")
            }
            assertEquals(initialVoices, warmSnapshot)
            assertEquals(
                "Binder metadata reads after init must read volatile snapshot without calling refresh()/JNI",
                1,
                loadCalls.get(),
            )
            assertEquals(
                enStudio.voiceId,
                TtsMetadataResolver.resolveDefaultVoiceName(warmSnapshot, customZh.voiceId, "eng"),
            )

            // Phase 3: While a custom-voice mutation holds VoiceCatalog's @Synchronized monitor,
            // Binder metadata reads MUST still return the last complete immutable snapshot without blocking.
            nativeVoices.set(mutatedVoices)
            blockNextLoad.set(true)
            val mutationThread = Thread({
                catalog.afterMutation(EngineBridge.STATUS_OK)
                mutationDone.countDown()
            }, "TestVoiceMutation")
            mutationThread.start()
            try {
                assertTrue("mutation should enter VoiceCatalog.refresh()", mutationEntered.await(2, TimeUnit.SECONDS))

                val readDuringMutationStartNs = System.nanoTime()
                val duringMutation = gate.readCachedVoicesOrTriggerInit {
                    error("already initialized")
                }
                val readDuringMutationMs = TimeUnit.NANOSECONDS.toMillis(System.nanoTime() - readDuringMutationStartNs)

                assertTrue(
                    "Binder read must not block on VoiceCatalog monitor (took ${readDuringMutationMs}ms)",
                    readDuringMutationMs < 200,
                )
                assertEquals(initialVoices, duringMutation)
                assertEquals(2, loadCalls.get())

                releaseMutation.countDown()
                assertTrue("mutation should complete", mutationDone.await(2, TimeUnit.SECONDS))

                val afterMutation = gate.listCachedVoices()
                assertEquals(mutatedVoices, afterMutation)
                assertEquals(2, loadCalls.get())
            } finally {
                releaseMutation.countDown()
                mutationThread.join(2_000)
            }
        } finally {
            releaseInit.countDown()
            initThread.join(2_000)
        }
    }

    @Test
    fun engineInitGate_failedColdStartAutoRecoversAfterCooldownWhenModelBecomesAvailable() {
        val fakeClockMs = AtomicLong(1_000L)
        val modelAvailable = AtomicBoolean(false)
        val launches = AtomicInteger(0)
        val firstAttemptDone = CountDownLatch(1)
        val allowSecondAttempt = CountDownLatch(1)
        val secondAttemptDone = CountDownLatch(1)

        val catalog = VoiceCatalog {
            if (modelAvailable.get()) listOf(voxDefault, customZh) else emptyList()
        }
        val gate = EngineInitGate(
            voices = catalog,
            retryCooldownMs = 2_000L,
            clockMs = { fakeClockMs.get() },
            launchAsync = { task ->
                val attempt = launches.incrementAndGet()
                Thread({
                    if (attempt == 2) {
                        allowSecondAttempt.await(2, TimeUnit.SECONDS)
                    }
                    task.run()
                    if (attempt == 1) firstAttemptDone.countDown() else secondAttemptDone.countDown()
                }, "TestRecoveryInit-$attempt").start()
            },
        )

        val runInit = {
            gate.ensureInitialized { modelAvailable.get() }
        }

        // First metadata callback kicks off async init #1, which fails because model-v1 isn't installed yet.
        assertTrue(gate.readCachedVoicesOrTriggerInit(runInit).isEmpty())
        assertTrue("first async init should finish", firstAttemptDone.await(2, TimeUnit.SECONDS))
        assertEquals(1, launches.get())
        assertFalse(gate.initialized)
        assertTrue(gate.listCachedVoices().isEmpty())

        // Burst of metadata callbacks during retry cooldown does NOT hammer init.
        fakeClockMs.set(2_500L)
        repeat(5) {
            assertTrue(gate.readCachedVoicesOrTriggerInit(runInit).isEmpty())
        }
        assertEquals(1, launches.get())

        // User installs model-v1 and cooldown elapses -> next metadata callback self-recovers.
        // Gate the background worker until after the non-blocking snapshot read returns so
        // 2-core scheduling cannot let refresh() complete before `readCachedVoicesOrTriggerInit` reads snapshot.
        modelAvailable.set(true)
        fakeClockMs.set(3_000L)
        try {
            assertTrue(gate.readCachedVoicesOrTriggerInit(runInit).isEmpty())
        } finally {
            allowSecondAttempt.countDown()
        }
        assertTrue("second async init should finish", secondAttemptDone.await(2, TimeUnit.SECONDS))
        assertEquals(2, launches.get())
        assertTrue(gate.initialized)

        // Once ready, metadata callbacks immediately see the full voice list and never trigger init again.
        val recovered = gate.readCachedVoicesOrTriggerInit(runInit)
        assertEquals(listOf(voxDefault, customZh), recovered)
        assertEquals(2, launches.get())
    }

    @Test
    fun engineInitGate_directEnsureInitializedFailureAppliesCooldownToFollowupMetadataReads() {
        val fakeClockMs = AtomicLong(1_000L)
        val modelAvailable = AtomicBoolean(false)
        val launches = AtomicInteger(0)
        val allowRecovery = CountDownLatch(1)
        val recoveryDone = CountDownLatch(1)

        val catalog = VoiceCatalog {
            if (modelAvailable.get()) listOf(voxDefault) else emptyList()
        }
        val gate = EngineInitGate(
            voices = catalog,
            retryCooldownMs = 2_000L,
            clockMs = { fakeClockMs.get() },
            launchAsync = { task ->
                launches.incrementAndGet()
                Thread({
                    allowRecovery.await(2, TimeUnit.SECONDS)
                    task.run()
                    recoveryDone.countDown()
                }, "TestDirectFailureRecovery").start()
            },
        )

        // Direct synchronous ensureInitialized() failure (e.g. from MainActivity or onSynthesizeText)
        // must record the failure timestamp so immediate metadata callbacks respect the cooldown.
        assertFalse(gate.ensureInitialized { modelAvailable.get() })
        assertFalse(gate.initialized)

        val runInit = { gate.ensureInitialized { modelAvailable.get() } }
        assertTrue(gate.readCachedVoicesOrTriggerInit(runInit).isEmpty())
        fakeClockMs.set(2_999L)
        assertTrue(gate.readCachedVoicesOrTriggerInit(runInit).isEmpty())
        assertEquals(0, launches.get())

        // Once cooldown elapses and the model is installed, the next metadata read recovers automatically.
        modelAvailable.set(true)
        fakeClockMs.set(3_000L)
        try {
            assertTrue(gate.readCachedVoicesOrTriggerInit(runInit).isEmpty())
        } finally {
            allowRecovery.countDown()
        }
        assertTrue("recovery async init should complete", recoveryDone.await(2, TimeUnit.SECONDS))
        assertEquals(1, launches.get())
        assertTrue(gate.initialized)
        assertEquals(listOf(voxDefault), gate.listCachedVoices())
    }

    @Test
    fun mingCatalog_routesBothLanguagesViaDynamicAliasesWithoutVoxCpmDefaultHardcoding() {
        val mingDefault = VoiceEntry("ming_default", "默认", "zh-CN", "")
        val mingVoices = listOf(mingDefault)
        val mingWithClone = listOf(mingDefault, customZh)

        // Ming 3.0 ships `ming_default` (`zh-CN`) without a dedicated built-in English voice.
        // Both zh-CN and en-US must expose dynamic aliases and synthesize with `ming_default`,
        // even if the persisted preference is still `voxcpm_default` or a deleted custom voice.
        for ((lang, alias, locale) in listOf(
            Triple("zh-CN", TtsMetadataResolver.DEFAULT_CHINESE_VOICE_ID, Locale.SIMPLIFIED_CHINESE),
            Triple("zho", TtsMetadataResolver.DEFAULT_CHINESE_VOICE_ID, Locale.SIMPLIFIED_CHINESE),
            Triple("en-US", TtsMetadataResolver.COLD_START_ENGLISH_VOICE_ID, Locale.US),
            Triple("eng", TtsMetadataResolver.COLD_START_ENGLISH_VOICE_ID, Locale.US),
        )) {
            assertAospSetLanguageAndSynthesize(
                defaultLookupVoices = mingVoices,
                postLoadVoices = mingVoices,
                warmCatalog = mingVoices,
                setLanguagePreferred = VoicePreferences.DEFAULT_VOICE_ID,
                synthesisPreferred = VoicePreferences.DEFAULT_VOICE_ID,
                lang = lang,
                expectedDefaultName = alias,
                expectedLocale = locale,
                expectedSynthesizedVoiceId = mingDefault.voiceId,
            )
            assertAospSetLanguageAndSynthesize(
                defaultLookupVoices = mingWithClone,
                postLoadVoices = mingWithClone,
                warmCatalog = mingWithClone,
                setLanguagePreferred = customZh.voiceId,
                synthesisPreferred = customZh.voiceId,
                lang = lang,
                expectedDefaultName = alias,
                expectedLocale = locale,
                expectedSynthesizedVoiceId = customZh.voiceId,
            )
        }

        // Deleted preference falls back cleanly to `ming_default` (never hijacking a clone).
        assertEquals(
            mingDefault.voiceId,
            TtsMetadataResolver.resolveSynthesisVoiceName(
                initializedVoices = listOf(mingDefault, customZh),
                preferredVoiceId = "custom_deleted_01",
                requestedVoiceName = TtsMetadataResolver.COLD_START_ENGLISH_VOICE_ID,
                lang = "eng",
            ),
        )
    }

    @Test
    fun multilingualProjection_supportsVoxCpm2ThaiSpanishAndDropsThaiOnSwitchToMing() {
        val voxSupported = listOf("zh", "en", "th", "es", "ja", "ko", "de", "fr")
        val mingSupported = listOf("zh", "en", "de", "es", "fr", "ko", "ja")
        val voxVoices = listOf(voxDefault, customZh)
        val mingDefault = VoiceEntry("ming_default", "默认", "zh-CN", "")
        val mingVoices = listOf(mingDefault)

        // LanguageRegistryGen lookups across ISO-639-1, ISO-639-3, aliases, and BCP-47.
        assertEquals("tha-THA", LanguageRegistryGen.androidVoiceTagFor("th"))
        assertEquals("th_default", LanguageRegistryGen.syntheticAliasIdFor("th"))
        assertEquals("th", LanguageRegistryGen.canonicalCode("tha"))
        assertEquals("zh", LanguageRegistryGen.canonicalCode("cmn"))
        assertEquals("tl", LanguageRegistryGen.canonicalCode("fil"))
        assertEquals("he", LanguageRegistryGen.canonicalCode("iw"))
        assertEquals("id", LanguageRegistryGen.canonicalCode("in"))
        assertEquals("no", LanguageRegistryGen.canonicalCode("nb-NO"))
        assertTrue(LanguageRegistryGen.sampleTextFor("th").contains("สายลม"))
        assertTrue(LanguageRegistryGen.sampleTextFor("es-MX").startsWith("La brisa"))
        assertEquals(30, LanguageRegistryGen.ALL.size)

        // VoxCPM2 exposes zh, en, th, es consistently and routes every synthetic alias to active voice.
        for ((lang, expectedAlias, expectedLocale) in listOf(
            Triple("zh-CN", "zh_default", Locale.SIMPLIFIED_CHINESE),
            Triple("en-US", "en_default", Locale.US),
            Triple("th-TH", "th_default", Locale.forLanguageTag("th-TH")),
            Triple("tha", "th_default", Locale.forLanguageTag("th-TH")),
            Triple("es-ES", "es_default", Locale.forLanguageTag("es-ES")),
            Triple("es-MX", "es_default", Locale.forLanguageTag("es-ES")),
        )) {
            assertTrue(TtsMetadataResolver.isSupportedLanguage(lang, voxSupported))
            val defaultName = TtsMetadataResolver.resolveDefaultVoiceName(
                voxVoices,
                customZh.voiceId,
                lang,
                voxSupported,
            )
            assertEquals(expectedAlias, defaultName)
            assertTrue(
                TtsMetadataResolver.isValidVoiceName(
                    voxVoices,
                    customZh.voiceId,
                    defaultName,
                    voxSupported,
                ),
            )
            val exposed = TtsMetadataResolver.resolveVoices(voxVoices, customZh.voiceId, voxSupported)
            val entry = exposed.firstOrNull { it.voiceId == defaultName }
            assertTrue("expected $defaultName in exposed voices", entry != null)
            assertEquals(expectedLocale, Locale.forLanguageTag(entry!!.languageTag))
            assertEquals(
                customZh.voiceId,
                TtsMetadataResolver.resolveSynthesisVoiceName(
                    initializedVoices = voxVoices,
                    preferredVoiceId = customZh.voiceId,
                    requestedVoiceName = defaultName,
                    lang = lang,
                ),
            )
        }

        // Exact vs regional variant vs unsupported availability codes.
        assertEquals(
            TextToSpeech.LANG_COUNTRY_AVAILABLE,
            TtsMetadataResolver.languageAvailability("th", "TH", null, voxSupported),
        )
        assertEquals(
            TextToSpeech.LANG_COUNTRY_AVAILABLE,
            TtsMetadataResolver.languageAvailability("tha", "THA", null, voxSupported),
        )
        assertEquals(
            TextToSpeech.LANG_COUNTRY_AVAILABLE,
            TtsMetadataResolver.languageAvailability("es", "", null, voxSupported),
        )
        assertEquals(
            TextToSpeech.LANG_AVAILABLE,
            TtsMetadataResolver.languageAvailability("es", "MX", null, voxSupported),
        )
        assertEquals(
            TextToSpeech.LANG_AVAILABLE,
            TtsMetadataResolver.languageAvailability("es-MX", null, null, voxSupported),
        )
        assertEquals(
            TextToSpeech.LANG_NOT_SUPPORTED,
            TtsMetadataResolver.languageAvailability("th", "TH", null, mingSupported),
        )
        assertEquals(
            TextToSpeech.LANG_NOT_SUPPORTED,
            TtsMetadataResolver.languageAvailability("tha", "THA", null, mingSupported),
        )

        // Model switch VoxCPM2 -> Ming 3.0 via single-source SupportedLanguagesCache clears
        // stale `th` and `th_default` immediately on both successful and failed reloads.
        SupportedLanguagesCache.publish(voxSupported)
        assertTrue("th" in SupportedLanguagesCache.getSnapshotOrDefault())
        assertTrue(
            TtsMetadataResolver.isValidVoiceName(
                voxVoices,
                customZh.voiceId,
                "th_default",
                SupportedLanguagesCache.getSnapshotOrDefault(),
            ),
        )

        // Switch to Ming 3.0 (no Thai).
        SupportedLanguagesCache.invalidate()
        SupportedLanguagesCache.publish(mingSupported)
        assertFalse("th" in SupportedLanguagesCache.getSnapshotOrDefault())
        assertEquals(
            TextToSpeech.LANG_NOT_SUPPORTED,
            TtsMetadataResolver.languageAvailability("th", "TH", null, SupportedLanguagesCache.getSnapshotOrDefault()),
        )
        assertFalse(
            TtsMetadataResolver.isValidVoiceName(
                mingVoices,
                mingDefault.voiceId,
                "th_default",
                SupportedLanguagesCache.getSnapshotOrDefault(),
            ),
        )
        assertTrue(
            TtsMetadataResolver.isValidVoiceName(
                mingVoices,
                mingDefault.voiceId,
                "es_default",
                SupportedLanguagesCache.getSnapshotOrDefault(),
            ),
        )
        assertEquals(
            TextToSpeech.LANG_COUNTRY_AVAILABLE,
            TtsMetadataResolver.languageAvailability("es", "ES", null, SupportedLanguagesCache.getSnapshotOrDefault()),
        )

        // Failed reload invalidates stale VoxCPM2 cache back to conservative default (`zh`, `en`).
        SupportedLanguagesCache.publish(voxSupported)
        assertTrue("th" in SupportedLanguagesCache.getSnapshotOrDefault())
        SupportedLanguagesCache.invalidate()
        assertFalse("th" in SupportedLanguagesCache.getSnapshotOrDefault())
        assertEquals(
            LanguageRegistryGen.DEFAULT_SUPPORTED_LANGUAGES,
            SupportedLanguagesCache.getSnapshotOrDefault(),
        )
        assertEquals(
            TextToSpeech.LANG_NOT_SUPPORTED,
            TtsMetadataResolver.languageAvailability("th", "TH", null, SupportedLanguagesCache.getSnapshotOrDefault()),
        )
        assertFalse(
            TtsMetadataResolver.isValidVoiceName(
                emptyList(),
                VoicePreferences.DEFAULT_VOICE_ID,
                "th_default",
                SupportedLanguagesCache.getSnapshotOrDefault(),
            ),
        )
        assertTrue(
            TtsMetadataResolver.isValidVoiceName(
                emptyList(),
                VoicePreferences.DEFAULT_VOICE_ID,
                "voxcpm_default",
                SupportedLanguagesCache.getSnapshotOrDefault(),
            ),
        )
    }
}
