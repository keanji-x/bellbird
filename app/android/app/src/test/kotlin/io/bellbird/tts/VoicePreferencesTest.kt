package io.bellbird.tts

import android.content.SharedPreferences
import io.bellbird.tts.engine.StrictJsonParser
import io.bellbird.tts.roles.StylePresetEntry
import io.bellbird.tts.speech.VoicePreferences
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class VoicePreferencesTest {

    private class InMemorySharedPreferences(
        private val values: MutableMap<String, Any?> = mutableMapOf(),
    ) : SharedPreferences {
        override fun getAll(): MutableMap<String, *> = values.toMutableMap()
        override fun getString(key: String?, defValue: String?): String? =
            (values[key] as? String) ?: defValue
        @Suppress("UNCHECKED_CAST")
        override fun getStringSet(key: String?, defValues: MutableSet<String>?): MutableSet<String>? =
            (values[key] as? MutableSet<String>) ?: defValues
        override fun getInt(key: String?, defValue: Int): Int = (values[key] as? Int) ?: defValue
        override fun getLong(key: String?, defValue: Long): Long = (values[key] as? Long) ?: defValue
        override fun getFloat(key: String?, defValue: Float): Float = (values[key] as? Float) ?: defValue
        override fun getBoolean(key: String?, defValue: Boolean): Boolean =
            (values[key] as? Boolean) ?: defValue
        override fun contains(key: String?): Boolean = values.containsKey(key)
        override fun edit(): SharedPreferences.Editor = object : SharedPreferences.Editor {
            private val pending = linkedMapOf<String, Any?>()
            private var clearAll = false
            override fun putString(key: String?, value: String?): SharedPreferences.Editor = apply {
                if (key != null) pending[key] = value
            }
            override fun putStringSet(key: String?, values: MutableSet<String>?): SharedPreferences.Editor = apply {
                if (key != null) pending[key] = values
            }
            override fun putInt(key: String?, value: Int): SharedPreferences.Editor = apply {
                if (key != null) pending[key] = value
            }
            override fun putLong(key: String?, value: Long): SharedPreferences.Editor = apply {
                if (key != null) pending[key] = value
            }
            override fun putFloat(key: String?, value: Float): SharedPreferences.Editor = apply {
                if (key != null) pending[key] = value
            }
            override fun putBoolean(key: String?, value: Boolean): SharedPreferences.Editor = apply {
                if (key != null) pending[key] = value
            }
            override fun remove(key: String?): SharedPreferences.Editor = apply {
                if (key != null) pending[key] = null
            }
            override fun clear(): SharedPreferences.Editor = apply { clearAll = true }
            override fun commit(): Boolean {
                apply()
                return true
            }
            override fun apply() {
                if (clearAll) values.clear()
                for ((k, v) in pending) {
                    if (v == null) values.remove(k) else values[k] = v
                }
            }
        }
        override fun registerOnSharedPreferenceChangeListener(
            listener: SharedPreferences.OnSharedPreferenceChangeListener?,
        ) {}
        override fun unregisterOnSharedPreferenceChangeListener(
            listener: SharedPreferences.OnSharedPreferenceChangeListener?,
        ) {}
    }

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

    @Test
    fun resolveActiveControlPrompt_suppressesSavedDesignedRoleAndPreservesBuiltinsAndClones() {
        val builtins = listOf(
            StylePresetEntry(
                id = "natural",
                displayName = "标准自然",
                controlPrompt = "",
                description = "",
                isCustom = false,
            ),
            StylePresetEntry(
                id = "calm_low",
                displayName = "沉稳低声",
                controlPrompt = "沉稳克制，语调低沉舒缓",
                description = "",
                isCustom = false,
            ),
        )
        val savedDesigned = StylePresetEntry(
            id = "custom_designed_role",
            displayName = "清甜旁白",
            controlPrompt = "年轻甜美少女，嗓音清脆软萌",
            description = "",
            isCustom = true,
            sourceId = "custom_18f01234_00",
            sourceIsDesigned = true,
        )
        val clonedWithDelivery = StylePresetEntry(
            id = "custom_cloned_role",
            displayName = "克隆主播",
            controlPrompt = " (语速偏快，自然流畅) ",
            description = "",
            isCustom = true,
            sourceId = "custom_18f05678_01",
            sourceIsDesigned = false,
        )
        val unanchoredTextRole = StylePresetEntry(
            id = "custom_text_only",
            displayName = "无锚点角色",
            controlPrompt = "温柔舒缓，娓娓道来",
            description = "",
            isCustom = true,
            sourceId = "",
            sourceIsDesigned = true, // Empty sourceId normalizes to false
        )
        val customJson = VoicePreferences.serializeCustomStylePresetsJson(
            listOf(savedDesigned, clonedWithDelivery, unanchoredTextRole),
        )

        // 1. Saved Voice-Designed role (sourceIsDesigned=true && sourceId non-empty) -> MUST return null
        //    so its baked-in design prompt is NEVER double-applied.
        val designedPrefs = InMemorySharedPreferences(
            mutableMapOf(
                "default_style_preset_id" to "custom_designed_role",
                "custom_style_presets_json" to customJson,
            ),
        )
        assertNull(
            VoicePreferences.resolveActiveControlPrompt(designedPrefs, builtins, savedDesigned.sourceId),
        )
        assertNull(VoicePreferences.effectiveDeliveryPrompt(savedDesigned))

        // 2. Built-in preset -> returns sanitized controlPrompt only for its backing default voice.
        val builtinPrefs = InMemorySharedPreferences(
            mutableMapOf(
                "default_style_preset_id" to "calm_low",
                "custom_style_presets_json" to customJson,
            ),
        )
        assertEquals(
            "沉稳克制，语调低沉舒缓",
            VoicePreferences.resolveActiveControlPrompt(
                builtinPrefs,
                builtins,
                VoicePreferences.DEFAULT_VOICE_ID,
            ),
        )
        assertNull(
            VoicePreferences.resolveActiveControlPrompt(
                builtinPrefs,
                builtins,
                clonedWithDelivery.sourceId,
            ),
        )

        // 3. Built-in neutral ("natural") -> null.
        val naturalPrefs = InMemorySharedPreferences(
            mutableMapOf(
                "default_style_preset_id" to "natural",
                "custom_style_presets_json" to customJson,
            ),
        )
        assertNull(
            VoicePreferences.resolveActiveControlPrompt(
                naturalPrefs,
                builtins,
                VoicePreferences.DEFAULT_VOICE_ID,
            ),
        )

        // 4. Cloned reference role (sourceIsDesigned=false) -> preserves sanitized delivery prompt
        //    only when the requested voice matches its sourceId.
        val clonedPrefs = InMemorySharedPreferences(
            mutableMapOf(
                "default_style_preset_id" to "custom_cloned_role",
                "custom_style_presets_json" to customJson,
            ),
        )
        assertEquals(
            "语速偏快，自然流畅",
            VoicePreferences.resolveActiveControlPrompt(clonedPrefs, builtins, clonedWithDelivery.sourceId),
        )
        assertNull(
            VoicePreferences.resolveActiveControlPrompt(clonedPrefs, builtins, savedDesigned.sourceId),
        )

        // 5. Text-only role without saved sourceId -> resolves sanitized prompt only on default voice.
        val unanchoredPrefs = InMemorySharedPreferences(
            mutableMapOf(
                "default_style_preset_id" to "custom_text_only",
                "custom_style_presets_json" to customJson,
            ),
        )
        assertEquals(
            "温柔舒缓，娓娓道来",
            VoicePreferences.resolveActiveControlPrompt(
                unanchoredPrefs,
                builtins,
                VoicePreferences.DEFAULT_VOICE_ID,
            ),
        )
        assertNull(
            VoicePreferences.resolveActiveControlPrompt(
                unanchoredPrefs,
                builtins,
                clonedWithDelivery.sourceId,
            ),
        )
    }

    @Test
    fun appLanguage_normalizesValidRegionTagsAndUnknownValues() {
        assertEquals(VoicePreferences.APP_LANGUAGE_SYSTEM, VoicePreferences.normalizeAppLanguage(null))
        assertEquals(VoicePreferences.APP_LANGUAGE_SYSTEM, VoicePreferences.normalizeAppLanguage(""))
        assertEquals(VoicePreferences.APP_LANGUAGE_SYSTEM, VoicePreferences.normalizeAppLanguage("system"))
        assertEquals(VoicePreferences.APP_LANGUAGE_SYSTEM, VoicePreferences.normalizeAppLanguage("ja"))
        assertEquals(VoicePreferences.APP_LANGUAGE_SYSTEM, VoicePreferences.normalizeAppLanguage("fr-FR"))
        assertEquals(VoicePreferences.APP_LANGUAGE_EN, VoicePreferences.normalizeAppLanguage("en"))
        assertEquals(VoicePreferences.APP_LANGUAGE_EN, VoicePreferences.normalizeAppLanguage(" EN "))
        assertEquals(VoicePreferences.APP_LANGUAGE_EN, VoicePreferences.normalizeAppLanguage("en-US"))
        assertEquals(VoicePreferences.APP_LANGUAGE_ES, VoicePreferences.normalizeAppLanguage("es"))
        assertEquals(VoicePreferences.APP_LANGUAGE_ES, VoicePreferences.normalizeAppLanguage(" ES "))
        assertEquals(VoicePreferences.APP_LANGUAGE_ES, VoicePreferences.normalizeAppLanguage("es-MX"))
        assertEquals(VoicePreferences.APP_LANGUAGE_ES, VoicePreferences.normalizeAppLanguage("es-419"))
        assertEquals(VoicePreferences.APP_LANGUAGE_ZH, VoicePreferences.normalizeAppLanguage("zh"))
        assertEquals(VoicePreferences.APP_LANGUAGE_ZH, VoicePreferences.normalizeAppLanguage("ZH"))
        assertEquals(VoicePreferences.APP_LANGUAGE_ZH, VoicePreferences.normalizeAppLanguage("zh-Hans-CN"))
        assertEquals(VoicePreferences.APP_LANGUAGE_ZH, VoicePreferences.normalizeAppLanguage("zh_CN"))
        assertEquals(VoicePreferences.APP_LANGUAGE_TH, VoicePreferences.normalizeAppLanguage("th"))
        assertEquals(VoicePreferences.APP_LANGUAGE_TH, VoicePreferences.normalizeAppLanguage(" TH "))
        assertEquals(VoicePreferences.APP_LANGUAGE_TH, VoicePreferences.normalizeAppLanguage("th-TH"))
        assertEquals(VoicePreferences.APP_LANGUAGE_TH, VoicePreferences.normalizeAppLanguage("th_TH"))
    }

    @Test
    fun resolveAppLanguageState_handlesLocaleManagerSyncMigrationAndResetToSystem() {
        // 1. System per-app tag always wins (with or without prior migration or stale pref).
        val sysWins = VoicePreferences.resolveAppLanguageState(
            systemPerAppTag = "th-TH",
            storedPref = "zh",
            migratedToLocaleManager = false,
        )
        assertEquals(VoicePreferences.APP_LANGUAGE_TH, sysWins.language)
        assertFalse(sysWins.shouldMigrateToLocaleManager)
        assertEquals(
            VoicePreferences.APP_LANGUAGE_ES,
            VoicePreferences.resolveAppLanguage("es-419", "en", migratedToLocaleManager = true),
        )

        // 2. Non-blank unsupported system tag resolves to system and must NOT migrate stale pref.
        val unsupportedSys = VoicePreferences.resolveAppLanguageState(
            systemPerAppTag = "ja-JP",
            storedPref = "zh",
            migratedToLocaleManager = false,
        )
        assertEquals(VoicePreferences.APP_LANGUAGE_SYSTEM, unsupportedSys.language)
        assertFalse(unsupportedSys.shouldMigrateToLocaleManager)

        // 3. Upgrade path: empty system tag + unmigrated + explicit storedPref -> migrate once.
        for (lang in listOf("en", "es", "zh", "th")) {
            val migrated = VoicePreferences.resolveAppLanguageState(
                systemPerAppTag = "",
                storedPref = lang,
                migratedToLocaleManager = false,
            )
            assertEquals(lang, migrated.language)
            assertTrue("Expected one-time migration for $lang", migrated.shouldMigrateToLocaleManager)
        }

        // 4. Reset to System in Android Settings: empty system tag + already migrated -> system wins.
        val resetToSystem = VoicePreferences.resolveAppLanguageState(
            systemPerAppTag = "",
            storedPref = "th",
            migratedToLocaleManager = true,
        )
        assertEquals(VoicePreferences.APP_LANGUAGE_SYSTEM, resetToSystem.language)
        assertFalse(resetToSystem.shouldMigrateToLocaleManager)

        // 5. Fresh install with no explicit preference -> stays system, no migration needed.
        val fresh = VoicePreferences.resolveAppLanguageState(
            systemPerAppTag = null,
            storedPref = null,
            migratedToLocaleManager = false,
        )
        assertEquals(VoicePreferences.APP_LANGUAGE_SYSTEM, fresh.language)
        assertFalse(fresh.shouldMigrateToLocaleManager)
    }

    @Test
    fun defaultVoiceId_defaultsToVoxcpmDefaultAndPreservesExplicitOrLegacyValues() {
        assertEquals("voxcpm_default", VoicePreferences.DEFAULT_VOICE_ID)
        assertEquals(
            "voxcpm_default",
            VoicePreferences.getDefaultVoiceId(InMemorySharedPreferences()),
        )
        assertEquals(
            "voxcpm_default",
            VoicePreferences.getDefaultVoiceId(
                InMemorySharedPreferences(mutableMapOf("default_voice_id" to "   ")),
            ),
        )
        assertEquals(
            "custom_18f0_00",
            VoicePreferences.getDefaultVoiceId(
                InMemorySharedPreferences(mutableMapOf("default_voice_id" to " custom_18f0_00 ")),
            ),
        )
        assertEquals(
            "zh_story_warm",
            VoicePreferences.getDefaultVoiceId(
                InMemorySharedPreferences(mutableMapOf("default_voice_id" to "zh_story_warm")),
            ),
        )
    }

    @Test
    fun lastUiAppearance_roundTripsTrimsTruncatesAndClearsBlanks() {
        val prefs = InMemorySharedPreferences()
        assertNull(VoicePreferences.getLastUiPalette(prefs))
        assertNull(VoicePreferences.getLastUiTitle(prefs))

        VoicePreferences.saveLastUiAppearance(prefs, " lilac_smoke ", "  沉稳低声  ")
        assertEquals("lilac_smoke", VoicePreferences.getLastUiPalette(prefs))
        assertEquals("沉稳低声", VoicePreferences.getLastUiTitle(prefs))

        val longTitle = "😀".repeat(30)
        VoicePreferences.saveLastUiAppearance(prefs, "slate_mist", longTitle)
        assertEquals("slate_mist", VoicePreferences.getLastUiPalette(prefs))
        assertEquals("😀".repeat(VoicePreferences.MAX_DISPLAY_NAME_CHARS), VoicePreferences.getLastUiTitle(prefs))

        VoicePreferences.saveLastUiAppearance(prefs, "   ", "")
        assertNull(VoicePreferences.getLastUiPalette(prefs))
        assertNull(VoicePreferences.getLastUiTitle(prefs))
    }

    @Test
    fun lastUiModalityAndModelLabel_persistNormalizeAndRejectUnsafePaths() {
        val prefs = InMemorySharedPreferences()
        assertNull(VoicePreferences.getLastUiModality(prefs))
        assertNull(VoicePreferences.getLastUiModelLabel(prefs))

        // Persist valid music modality & safe short model label.
        VoicePreferences.saveLastUiAppearance(
            sharedPrefs = prefs,
            paletteKey = "slate_mist",
            title = "深夜钢琴 · Lo-Fi",
            modality = "  MUSIC  ",
            modelLabel = "  ACE Flash  ",
        )
        assertEquals("music", VoicePreferences.getLastUiModality(prefs))
        assertEquals("ACE Flash", VoicePreferences.getLastUiModelLabel(prefs))

        // Legacy 3-arg save must NOT clobber persisted modality or model label.
        VoicePreferences.saveLastUiAppearance(prefs, "sage_ash", "自然")
        assertEquals("sage_ash", VoicePreferences.getLastUiPalette(prefs))
        assertEquals("自然", VoicePreferences.getLastUiTitle(prefs))
        assertEquals("music", VoicePreferences.getLastUiModality(prefs))
        assertEquals("ACE Flash", VoicePreferences.getLastUiModelLabel(prefs))

        // Explicitly invalid modality clears stored value; unsafe paths/filenames are rejected.
        VoicePreferences.saveLastUiModality(prefs, "video", "/data/user/0/io.bellbird.tts/model.qtts")
        assertNull(VoicePreferences.getLastUiModality(prefs))
        assertNull(VoicePreferences.getLastUiModelLabel(prefs))

        VoicePreferences.saveLastUiModality(prefs, "tts", "C:\\models\\private.qtts")
        assertEquals("tts", VoicePreferences.getLastUiModality(prefs))
        assertNull(VoicePreferences.getLastUiModelLabel(prefs))

        VoicePreferences.saveLastUiModality(prefs, "tts", "custom_private_voice.qtts")
        assertNull(VoicePreferences.getLastUiModelLabel(prefs))

        VoicePreferences.saveLastUiModality(prefs, "tts", "pack.bbpack")
        assertNull(VoicePreferences.getLastUiModelLabel(prefs))

        VoicePreferences.saveLastUiModality(prefs, "tts", "../secret")
        assertNull(VoicePreferences.getLastUiModelLabel(prefs))

        // Truncates safe label to MAX_DISPLAY_NAME_CHARS code points.
        val longSafe = "M".repeat(40)
        VoicePreferences.saveLastUiModality(prefs, "tts", longSafe)
        assertEquals("M".repeat(VoicePreferences.MAX_DISPLAY_NAME_CHARS), VoicePreferences.getLastUiModelLabel(prefs))

        // Same-modality saveLastUiModality preserves cached title and palette.
        VoicePreferences.saveLastUiAppearance(
            sharedPrefs = prefs,
            paletteKey = "lilac_smoke",
            title = "雨夜爵士",
            modality = "music",
            modelLabel = "ACE Flash",
        )
        VoicePreferences.saveLastUiModality(prefs, "music", "ACE Flash v2")
        assertEquals("music", VoicePreferences.getLastUiModality(prefs))
        assertEquals("ACE Flash v2", VoicePreferences.getLastUiModelLabel(prefs))
        assertEquals("lilac_smoke", VoicePreferences.getLastUiPalette(prefs))
        assertEquals("雨夜爵士", VoicePreferences.getLastUiTitle(prefs))

        // Cross-modality saveLastUiModality atomically clears stale title and palette.
        VoicePreferences.saveLastUiModality(prefs, "tts", "bellbird-ming-v79")
        assertEquals("tts", VoicePreferences.getLastUiModality(prefs))
        assertEquals("bellbird-ming-v79", VoicePreferences.getLastUiModelLabel(prefs))
        assertNull(VoicePreferences.getLastUiPalette(prefs))
        assertNull(VoicePreferences.getLastUiTitle(prefs))

        // Explicit updateModality=false leaves modality untouched.
        VoicePreferences.saveLastUiAppearance(
            sharedPrefs = prefs,
            paletteKey = "oat_khaki",
            title = "晨光木吉他",
            modality = "music",
            modelLabel = null,
            updateModality = false,
            updateModelLabel = false,
        )
        assertEquals("tts", VoicePreferences.getLastUiModality(prefs))
        assertEquals("bellbird-ming-v79", VoicePreferences.getLastUiModelLabel(prefs))

        // Atomic snapshot read returns all 4 consistent fields together.
        val snap = VoicePreferences.getLastUiAppearance(prefs)
        assertEquals(
            VoicePreferences.UiAppearanceSnapshot(
                paletteKey = "oat_khaki",
                title = "晨光木吉他",
                modality = "tts",
                modelLabel = "bellbird-ming-v79",
            ),
            snap,
        )

        // Switching to music via saveLastUiModality atomically clears title & palette in snapshot.
        VoicePreferences.saveLastUiModality(prefs, "music", "ACE Flash")
        assertEquals(
            VoicePreferences.UiAppearanceSnapshot(
                paletteKey = null,
                title = null,
                modality = "music",
                modelLabel = "ACE Flash",
            ),
            VoicePreferences.getLastUiAppearance(prefs),
        )
    }

    @Test
    fun legacyPreferencesJson_toleratesOverflowIntsAndDepthUpTo32WhileStrictDefaultRejectsThem() {
        val deepNested = "{\"x\":".repeat(20) + "1" + "}".repeat(20)
        val mixedBenchmarks = """
            [
              {"modelName":"bad_overflow","modelSourceKey":"private_files","rtf":1.0,"testedAtMs":99999999999999999999999999999,"extra":$deepNested},
              {"modelName":"good_model.qtts","modelSourceKey":"private_files","rtf":0.75,"testedAtMs":123456}
            ]
        """.trimIndent()
        val decoded = VoicePreferences.decodeBenchmarkRecordsJson(mixedBenchmarks)
        assertEquals(1, decoded.size)
        val good = decoded["private_files:good_model.qtts"]
        assertNotNull(good)
        assertEquals(123456L, good?.get("testedAtMs"))

        // Strict defaults MUST reject both oversized integers (> Long.MAX_VALUE) and depth > 16.
        var rejectedOverflow = false
        try {
            StrictJsonParser("""{"n":99999999999999999999999999999}""").parseRootObject()
        } catch (_: IllegalArgumentException) {
            rejectedOverflow = true
        }
        assertTrue("StrictJsonParser default must reject integer overflow", rejectedOverflow)

        var rejectedDepth = false
        try {
            StrictJsonParser(deepNested).parseRootObject()
        } catch (_: IllegalArgumentException) {
            rejectedDepth = true
        }
        assertTrue("StrictJsonParser default must reject nesting deeper than 16", rejectedDepth)
    }

    @Test
    fun benchmarkRecords_rejects2Pow63AndPreservesExactLongMaxAndDepth32ContainerCompat() {
        val exactMax = Long.MAX_VALUE.toString() // 9223372036854775807
        val twoPow63 = "9223372036854775808" // 2^63 (equals Long.MAX_VALUE.toDouble() in IEEE-754)
        // Root array wrapper does not consume depth in legacy compat mode:
        // 1 (record obj) + 31 nested objects = 32 containers + trailing scalar `1`.
        val nested31WithScalar = "{\"x\":".repeat(31) + "1" + "}".repeat(31)
        val json = """
            [
              {"modelName":"overflow_2p63.qtts","modelSourceKey":"private_files","rtf":1.0,"testedAtMs":$twoPow63},
              {"modelName":"exact_max.qtts","modelSourceKey":"private_files","rtf":0.9,"testedAtMs":$exactMax,"extra":$nested31WithScalar}
            ]
        """.trimIndent()
        val decoded = VoicePreferences.decodeBenchmarkRecordsJson(json)
        assertEquals(1, decoded.size)
        assertNull(decoded["private_files:overflow_2p63.qtts"])
        val exact = decoded["private_files:exact_max.qtts"]
        assertNotNull(exact)
        assertEquals(Long.MAX_VALUE, exact?.get("testedAtMs"))

        // 33 nested containers (1 record obj + 32 nested objects) must be rejected in compat mode.
        val nested32WithScalar = "{\"x\":".repeat(32) + "1" + "}".repeat(32)
        val tooDeep = """[{"modelName":"too_deep.qtts","modelSourceKey":"private_files","rtf":0.9,"testedAtMs":1,"extra":$nested32WithScalar}]"""
        assertTrue(VoicePreferences.decodeBenchmarkRecordsJson(tooDeep).isEmpty())
    }

    @Test
    fun strictJsonParserDefaultDepthMatchesBbpackPyExactly() {
        // 8 nested empty objects under root: root=0 -> ... -> innermost empty {}=16 (allowed).
        val depth16Empty = "{\"a\":".repeat(8) + "{}" + "}".repeat(8)
        StrictJsonParser(depth16Empty).parseRootObject()

        // 8 nested objects with a scalar inside the innermost object: val_depth=17 > 16 (rejected).
        var rejectedScalar17 = false
        try {
            StrictJsonParser("{\"a\":".repeat(8) + "{\"b\":1}" + "}".repeat(8)).parseRootObject()
        } catch (_: IllegalArgumentException) {
            rejectedScalar17 = true
        }
        assertTrue("8 nested objects containing scalar (val_depth=17) must be rejected", rejectedScalar17)

        // 9 nested empty objects under root: innermost empty {}=18 > 16 (rejected).
        var rejectedDepth18 = false
        try {
            StrictJsonParser("{\"a\":".repeat(9) + "{}" + "}".repeat(9)).parseRootObject()
        } catch (_: IllegalArgumentException) {
            rejectedDepth18 = true
        }
        assertTrue("9 nested empty objects (depth=18) must be rejected", rejectedDepth18)
    }
}
