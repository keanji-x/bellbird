package io.bellbird.tts.speech

import android.app.LocaleManager
import android.content.Context
import android.os.Build
import android.os.LocaleList
import android.provider.Settings
import io.bellbird.tts.engine.StrictJsonParser
import io.bellbird.tts.packaging.BbpackInstaller
import io.bellbird.tts.roles.RoleBacking
import io.bellbird.tts.roles.StylePresetEntry
import java.util.UUID

/**
 * Lightweight SharedPreferences shared between foreground Flutter UI and background BellbirdTtsService.
 */
object VoicePreferences {
    private const val PREF_NAME = "bellbird_voice_prefs"
    private const val KEY_DEFAULT_VOICE_ID = "default_voice_id"
    private const val KEY_SPEECH_RATE = "speech_rate"
    private const val KEY_DEFAULT_STYLE_PRESET_ID = "default_style_preset_id"
    private const val KEY_CUSTOM_STYLE_PRESETS_JSON = "custom_style_presets_json"
    private const val KEY_PROSODY_MODE = "prosody_mode"
    private const val KEY_PROSODY_INTENSITY = "prosody_intensity"
    private const val KEY_PROSODY_MODEL_PATH = "prosody_model_path"
    private const val KEY_BUNDLED_PROSODY_SEEDED_STAMP = "bundled_prosody_seeded_stamp"
    private const val KEY_LAST_MODEL_SOURCE_KEY = "last_model_source_key"
    private const val KEY_LAST_SUPPORTED_LANGUAGES_CSV = "last_supported_languages_csv"
    private const val KEY_PREFERRED_LOCAL_MODEL = "preferred_local_model"
    private const val KEY_MODEL_BENCHMARKS_JSON = "model_benchmarks_json"
    private const val KEY_APP_LANGUAGE = "app_language"
    private const val KEY_LOCALE_MANAGER_MIGRATED = "locale_manager_migrated"
    private const val KEY_LAST_UI_PALETTE = "last_ui_palette"
    private const val KEY_LAST_UI_TITLE = "last_ui_title"
    private const val KEY_LAST_UI_MODALITY = "last_ui_modality"
    private const val KEY_LAST_UI_MODEL_LABEL = "last_ui_model_label"
    const val APP_LANGUAGE_SYSTEM = "system"
    const val APP_LANGUAGE_EN = "en"
    const val APP_LANGUAGE_ES = "es"
    const val APP_LANGUAGE_ZH = "zh"
    const val APP_LANGUAGE_TH = "th"
    const val DEFAULT_VOICE_ID = "voxcpm_default"

    const val PROSODY_MODE_OFF = 0
    const val PROSODY_MODE_RULES_ONLY = 1
    const val PROSODY_MODE_AUTO_MODEL = 2

    const val PROSODY_INTENSITY_SUBTLE = 0
    const val PROSODY_INTENSITY_STANDARD = 1
    const val PROSODY_INTENSITY_DRAMATIC = 2
    const val DEFAULT_STYLE_PRESET_ID = "natural"
    const val MAX_CONTROL_PROMPT_CHARS = 64
    const val MAX_CUSTOM_PRESETS = 24
    const val MAX_DISPLAY_NAME_CHARS = 24
    const val MAX_DESCRIPTION_CHARS = 48
    const val MAX_MODEL_BENCHMARKS = 32

    private val stylePrefsLock = Any()
    private val benchmarkPrefsLock = Any()
    private val uiAppearanceLock = Any()

    data class UiAppearanceSnapshot(
        val paletteKey: String?,
        val title: String?,
        val modality: String?,
        val modelLabel: String?,
    )

    private fun prefs(context: Context) =
        context.applicationContext.getSharedPreferences(PREF_NAME, Context.MODE_PRIVATE)

    fun getDefaultVoiceId(context: Context): String =
        getDefaultVoiceId(prefs(context))

    internal fun getDefaultVoiceId(sharedPrefs: android.content.SharedPreferences): String =
        sharedPrefs.getString(KEY_DEFAULT_VOICE_ID, null)
            ?.trim()
            ?.takeIf { it.isNotEmpty() }
            ?: DEFAULT_VOICE_ID

    fun setDefaultVoiceId(context: Context, voiceId: String) {
        prefs(context).edit().putString(KEY_DEFAULT_VOICE_ID, voiceId).apply()
    }

    fun getSpeechRate(context: Context): Float =
        prefs(context).getFloat(KEY_SPEECH_RATE, 1.0f).coerceIn(0.5f, 2.5f)

    fun setSpeechRate(context: Context, rate: Float) {
        prefs(context).edit().putFloat(KEY_SPEECH_RATE, rate.coerceIn(0.5f, 2.5f)).apply()
    }

    internal data class AppLanguageResolution(
        val language: String,
        val shouldMigrateToLocaleManager: Boolean,
    )

    internal fun normalizeAppLanguage(raw: String?): String {
        val trimmed = raw?.trim()?.lowercase().orEmpty()
        if (trimmed.isEmpty() || trimmed == APP_LANGUAGE_SYSTEM) return APP_LANGUAGE_SYSTEM
        val primary = trimmed.substringBefore('-').substringBefore('_')
        return when (primary) {
            APP_LANGUAGE_EN -> APP_LANGUAGE_EN
            APP_LANGUAGE_ES -> APP_LANGUAGE_ES
            APP_LANGUAGE_ZH -> APP_LANGUAGE_ZH
            APP_LANGUAGE_TH -> APP_LANGUAGE_TH
            else -> APP_LANGUAGE_SYSTEM
        }
    }

    internal fun resolveAppLanguageState(
        systemPerAppTag: String?,
        storedPref: String?,
        migratedToLocaleManager: Boolean,
    ): AppLanguageResolution {
        if (!systemPerAppTag.isNullOrBlank()) {
            return AppLanguageResolution(
                language = normalizeAppLanguage(systemPerAppTag),
                shouldMigrateToLocaleManager = false,
            )
        }
        val storedNormalized = normalizeAppLanguage(storedPref)
        if (!migratedToLocaleManager && storedNormalized != APP_LANGUAGE_SYSTEM) {
            return AppLanguageResolution(
                language = storedNormalized,
                shouldMigrateToLocaleManager = true,
            )
        }
        return AppLanguageResolution(
            language = APP_LANGUAGE_SYSTEM,
            shouldMigrateToLocaleManager = false,
        )
    }

    internal fun resolveAppLanguage(
        systemPerAppTag: String?,
        storedPref: String?,
        migratedToLocaleManager: Boolean,
    ): String = resolveAppLanguageState(
        systemPerAppTag = systemPerAppTag,
        storedPref = storedPref,
        migratedToLocaleManager = migratedToLocaleManager,
    ).language

    fun getAppLanguage(context: Context): String {
        val p = prefs(context)
        val storedPref = p.getString(KEY_APP_LANGUAGE, APP_LANGUAGE_SYSTEM)
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            val localeManager = context.applicationContext.getSystemService(LocaleManager::class.java)
            val systemTag = localeManager?.applicationLocales
                ?.takeIf { !it.isEmpty }
                ?.get(0)
                ?.toLanguageTag()
            val migrated = p.getBoolean(KEY_LOCALE_MANAGER_MIGRATED, false)
            val resolution = resolveAppLanguageState(
                systemPerAppTag = systemTag,
                storedPref = storedPref,
                migratedToLocaleManager = migrated,
            )
            if (resolution.shouldMigrateToLocaleManager && localeManager != null) {
                localeManager.applicationLocales = LocaleList.forLanguageTags(resolution.language)
                p.edit().putBoolean(KEY_LOCALE_MANAGER_MIGRATED, true).apply()
            } else if (!migrated && !systemTag.isNullOrBlank()) {
                p.edit().putBoolean(KEY_LOCALE_MANAGER_MIGRATED, true).apply()
            }
            return resolution.language
        }
        return normalizeAppLanguage(storedPref)
    }

    fun setAppLanguage(context: Context, language: String?) {
        val normalized = normalizeAppLanguage(language)
        val editor = prefs(context).edit().putString(KEY_APP_LANGUAGE, normalized)
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            val localeManager = context.applicationContext.getSystemService(LocaleManager::class.java)
            if (localeManager != null) {
                localeManager.applicationLocales = if (normalized == APP_LANGUAGE_SYSTEM) {
                    LocaleList.getEmptyLocaleList()
                } else {
                    LocaleList.forLanguageTags(normalized)
                }
                editor.putBoolean(KEY_LOCALE_MANAGER_MIGRATED, true)
            }
        }
        editor.apply()
    }

    internal fun normalizeUiModality(raw: String?): String? =
        when (raw?.trim()?.lowercase()) {
            "tts" -> "tts"
            "music" -> "music"
            else -> null
        }

    internal fun sanitizeLastUiModelLabel(raw: String?): String? {
        val trimmed = raw?.trim().orEmpty()
        if (trimmed.isEmpty()) return null
        // Never persist filesystem paths, parent traversals, or raw model package filenames.
        if ('/' in trimmed || '\\' in trimmed || ".." in trimmed) return null
        if (trimmed.endsWith(".qtts", ignoreCase = true) ||
            trimmed.endsWith(".bbpack", ignoreCase = true)
        ) {
            return null
        }
        return truncateCodePoints(trimmed, MAX_DISPLAY_NAME_CHARS).takeIf { it.isNotEmpty() }
    }

    internal fun getLastUiPalette(sharedPrefs: android.content.SharedPreferences): String? =
        sharedPrefs.getString(KEY_LAST_UI_PALETTE, null)?.trim()?.takeIf { it.isNotEmpty() }

    fun getLastUiPalette(context: Context): String? = getLastUiPalette(prefs(context))

    internal fun getLastUiTitle(sharedPrefs: android.content.SharedPreferences): String? =
        sharedPrefs.getString(KEY_LAST_UI_TITLE, null)?.trim()?.takeIf { it.isNotEmpty() }

    fun getLastUiTitle(context: Context): String? = getLastUiTitle(prefs(context))

    internal fun getLastUiModality(sharedPrefs: android.content.SharedPreferences): String? =
        normalizeUiModality(sharedPrefs.getString(KEY_LAST_UI_MODALITY, null))

    fun getLastUiModality(context: Context): String? = getLastUiModality(prefs(context))

    internal fun getLastUiModelLabel(sharedPrefs: android.content.SharedPreferences): String? =
        sanitizeLastUiModelLabel(sharedPrefs.getString(KEY_LAST_UI_MODEL_LABEL, null))

    fun getLastUiModelLabel(context: Context): String? = getLastUiModelLabel(prefs(context))

    internal fun getLastUiAppearance(sharedPrefs: android.content.SharedPreferences): UiAppearanceSnapshot =
        synchronized(uiAppearanceLock) {
            UiAppearanceSnapshot(
                paletteKey = getLastUiPalette(sharedPrefs),
                title = getLastUiTitle(sharedPrefs),
                modality = getLastUiModality(sharedPrefs),
                modelLabel = getLastUiModelLabel(sharedPrefs),
            )
        }

    fun getLastUiAppearance(context: Context): UiAppearanceSnapshot =
        getLastUiAppearance(prefs(context))

    fun saveLastUiAppearance(context: Context, paletteKey: String?, title: String?) =
        saveLastUiAppearance(prefs(context), paletteKey, title)

    internal fun saveLastUiAppearance(
        sharedPrefs: android.content.SharedPreferences,
        paletteKey: String?,
        title: String?,
    ) = synchronized(uiAppearanceLock) {
        val cleanKey = paletteKey?.trim().orEmpty()
        val cleanTitle = truncateCodePoints(title?.trim().orEmpty(), MAX_DISPLAY_NAME_CHARS)
        val editor = sharedPrefs.edit()
        if (cleanKey.isEmpty()) {
            editor.remove(KEY_LAST_UI_PALETTE)
        } else {
            editor.putString(KEY_LAST_UI_PALETTE, cleanKey)
        }
        if (cleanTitle.isEmpty()) {
            editor.remove(KEY_LAST_UI_TITLE)
        } else {
            editor.putString(KEY_LAST_UI_TITLE, cleanTitle)
        }
        editor.apply()
    }

    fun saveLastUiAppearance(
        context: Context,
        paletteKey: String?,
        title: String?,
        modality: String?,
        modelLabel: String?,
        updateModality: Boolean = modality != null,
        updateModelLabel: Boolean = modelLabel != null,
    ) = saveLastUiAppearance(
        sharedPrefs = prefs(context),
        paletteKey = paletteKey,
        title = title,
        modality = modality,
        modelLabel = modelLabel,
        updateModality = updateModality,
        updateModelLabel = updateModelLabel,
    )

    internal fun saveLastUiAppearance(
        sharedPrefs: android.content.SharedPreferences,
        paletteKey: String?,
        title: String?,
        modality: String?,
        modelLabel: String?,
        updateModality: Boolean = modality != null,
        updateModelLabel: Boolean = modelLabel != null,
    ) = synchronized(uiAppearanceLock) {
        val cleanKey = paletteKey?.trim().orEmpty()
        val cleanTitle = truncateCodePoints(title?.trim().orEmpty(), MAX_DISPLAY_NAME_CHARS)
        val editor = sharedPrefs.edit()
        if (cleanKey.isEmpty()) {
            editor.remove(KEY_LAST_UI_PALETTE)
        } else {
            editor.putString(KEY_LAST_UI_PALETTE, cleanKey)
        }
        if (cleanTitle.isEmpty()) {
            editor.remove(KEY_LAST_UI_TITLE)
        } else {
            editor.putString(KEY_LAST_UI_TITLE, cleanTitle)
        }
        if (updateModality) {
            val cleanModality = normalizeUiModality(modality)
            if (cleanModality == null) {
                editor.remove(KEY_LAST_UI_MODALITY)
            } else {
                editor.putString(KEY_LAST_UI_MODALITY, cleanModality)
            }
        }
        if (updateModelLabel) {
            val cleanLabel = sanitizeLastUiModelLabel(modelLabel)
            if (cleanLabel == null) {
                editor.remove(KEY_LAST_UI_MODEL_LABEL)
            } else {
                editor.putString(KEY_LAST_UI_MODEL_LABEL, cleanLabel)
            }
        }
        editor.apply()
    }

    fun saveLastUiModality(context: Context, modality: String?, modelLabel: String?) =
        saveLastUiModality(prefs(context), modality, modelLabel)

    internal fun saveLastUiModality(
        sharedPrefs: android.content.SharedPreferences,
        modality: String?,
        modelLabel: String?,
    ) = synchronized(uiAppearanceLock) {
        val editor = sharedPrefs.edit()
        val prevModality = getLastUiModality(sharedPrefs)
        val cleanModality = normalizeUiModality(modality)
        if (cleanModality == null) {
            editor.remove(KEY_LAST_UI_MODALITY)
        } else {
            editor.putString(KEY_LAST_UI_MODALITY, cleanModality)
        }
        // Clear stale title/palette atomically whenever the modality changes so
        // cross-modality launches never pair a new modality icon with an old title.
        if (prevModality != cleanModality) {
            editor.remove(KEY_LAST_UI_TITLE)
            editor.remove(KEY_LAST_UI_PALETTE)
        }
        val cleanLabel = sanitizeLastUiModelLabel(modelLabel)
        if (cleanLabel == null) {
            editor.remove(KEY_LAST_UI_MODEL_LABEL)
        } else {
            editor.putString(KEY_LAST_UI_MODEL_LABEL, cleanLabel)
        }
        editor.apply()
    }

    fun getLastModelSourceKey(context: Context): String? =
        prefs(context).getString(KEY_LAST_MODEL_SOURCE_KEY, null)?.takeIf { it.isNotBlank() }

    fun setLastModelSourceKey(context: Context, sourceKey: String?) {
        val editor = prefs(context).edit()
        if (sourceKey.isNullOrBlank()) {
            editor.remove(KEY_LAST_MODEL_SOURCE_KEY)
        } else {
            editor.putString(KEY_LAST_MODEL_SOURCE_KEY, sourceKey)
        }
        editor.apply()
    }

    internal fun getLastSupportedLanguages(sharedPrefs: android.content.SharedPreferences): List<String>? =
        sharedPrefs.getString(KEY_LAST_SUPPORTED_LANGUAGES_CSV, null)
            ?.split(',')
            ?.map { it.trim() }
            ?.filter { it.isNotEmpty() }
            ?.takeIf { it.isNotEmpty() }
            ?.let(LanguageRegistryGen::normalizeSupportedLanguages)

    fun getLastSupportedLanguages(context: Context): List<String>? =
        getLastSupportedLanguages(prefs(context))

    internal fun setLastSupportedLanguages(
        sharedPrefs: android.content.SharedPreferences,
        languages: Iterable<String>?,
    ) {
        val editor = sharedPrefs.edit()
        val normalized = languages
            ?.let(LanguageRegistryGen::normalizeSupportedLanguages)
            ?.takeIf { it.isNotEmpty() }
        if (normalized == null) {
            editor.remove(KEY_LAST_SUPPORTED_LANGUAGES_CSV)
        } else {
            editor.putString(KEY_LAST_SUPPORTED_LANGUAGES_CSV, normalized.joinToString(","))
        }
        editor.apply()
    }

    fun setLastSupportedLanguages(context: Context, languages: Iterable<String>?) =
        setLastSupportedLanguages(prefs(context), languages)

    /**
     * Truncate a string by Unicode code points (never splitting a UTF-16 surrogate pair).
     */
    fun truncateCodePoints(raw: String, maxCodePoints: Int): String {
        if (maxCodePoints <= 0 || raw.isEmpty()) return ""
        val sb = StringBuilder(raw.length.coerceAtMost(maxCodePoints * 2))
        var count = 0
        var i = 0
        while (i < raw.length && count < maxCodePoints) {
            val cp = raw.codePointAt(i)
            i += Character.charCount(cp)
            sb.appendCodePoint(cp)
            count += 1
        }
        return sb.toString()
    }

    /**
     * Sanitize a semantic style/pace control instruction identically to Rust's
     * `voice_models::style::sanitize_control_prompt`:
     * - Strips ASCII/CJK parentheses (`(`, `)`, `（`, `）`), special-token delimiters (`<`, `>`, `|`),
     *   and ISO control characters.
     * - Collapses Unicode whitespace (including NBSP `\u00A0` via `isSpaceChar`) into single spaces.
     * - Caps at [MAX_CONTROL_PROMPT_CHARS] Unicode code points.
     */
    fun sanitizeControlPrompt(raw: String?): String {
        if (raw.isNullOrEmpty()) return ""
        val sb = StringBuilder(raw.length.coerceAtMost(MAX_CONTROL_PROMPT_CHARS * 2))
        var codePointsWritten = 0
        var pendingSpace = false
        var i = 0
        while (i < raw.length) {
            val cp = raw.codePointAt(i)
            i += Character.charCount(cp)
            val isForbidden = cp == '('.code || cp == ')'.code ||
                cp == '（'.code || cp == '）'.code ||
                cp == '<'.code || cp == '>'.code || cp == '|'.code
            val isControl = Character.isISOControl(cp)
            val isSpace = Character.isWhitespace(cp) || Character.isSpaceChar(cp)
            if (isForbidden || isControl || isSpace) {
                if (codePointsWritten > 0) {
                    pendingSpace = true
                }
                continue
            }
            if (pendingSpace) {
                if (codePointsWritten + 1 >= MAX_CONTROL_PROMPT_CHARS) break
                sb.append(' ')
                codePointsWritten += 1
                pendingSpace = false
            }
            if (codePointsWritten >= MAX_CONTROL_PROMPT_CHARS) break
            sb.appendCodePoint(cp)
            codePointsWritten += 1
        }
        return sb.toString()
    }

    private fun getDefaultStylePresetIdLocked(context: Context): String =
        prefs(context).getString(KEY_DEFAULT_STYLE_PRESET_ID, DEFAULT_STYLE_PRESET_ID)
            ?.takeIf { it.isNotBlank() }
            ?: DEFAULT_STYLE_PRESET_ID

    fun getDefaultStylePresetId(context: Context): String =
        synchronized(stylePrefsLock) { getDefaultStylePresetIdLocked(context) }

    fun getValidDefaultStylePresetId(
        context: Context,
        builtins: List<StylePresetEntry>,
    ): String = synchronized(stylePrefsLock) {
        val saved = getDefaultStylePresetIdLocked(context)
        val all = listAllStylePresetsLocked(context, builtins)
        if (all.any { it.id == saved }) saved else DEFAULT_STYLE_PRESET_ID
    }

    fun setDefaultStylePresetId(context: Context, presetId: String) {
        val clean = presetId.trim().ifEmpty { DEFAULT_STYLE_PRESET_ID }
        synchronized(stylePrefsLock) {
            prefs(context).edit().putString(KEY_DEFAULT_STYLE_PRESET_ID, clean).apply()
        }
    }

    /**
     * Atomically validate that [presetId] exists in built-ins or saved custom presets and persist
     * it as the active default. Prevents TOCTOU races against concurrent [deleteCustomStylePreset].
     */
    fun setDefaultStylePresetIfExists(
        context: Context,
        presetId: String,
        builtins: List<StylePresetEntry>,
    ): Boolean {
        val clean = presetId.trim()
        if (clean.isEmpty()) return false
        return synchronized(stylePrefsLock) {
            val item = listAllStylePresetsLocked(context, builtins).firstOrNull { it.id == clean }
                ?: return@synchronized false
            prefs(context).edit().select(item).apply()
            true
        }
    }

    // Commit the source and its delivery together for background TTS.
    private fun android.content.SharedPreferences.Editor.select(item: StylePresetEntry) =
        putString(KEY_DEFAULT_STYLE_PRESET_ID, item.id)
            .putString(KEY_DEFAULT_VOICE_ID, item.backing.speakerVoiceId)

    fun parseCustomStylePresetsJson(raw: String?): List<StylePresetEntry> {
        if (raw.isNullOrBlank()) return emptyList()
        val items = try {
            StrictJsonParser(
                raw,
                allowDuplicateKeys = true,
                maxDepth = 32,
                overflowIntToDouble = true,
                countContainerDepthOnly = true,
            ).parseRootArrayOfObjects()
        } catch (_: Exception) {
            return emptyList()
        }
        val result = mutableListOf<StylePresetEntry>()
        for (obj in items) {
            val id = (obj["id"] as? String).orEmpty().trim()
            val prompt = sanitizeControlPrompt(obj["controlPrompt"] as? String)
            val source = (obj["sourceId"] as? String).orEmpty().trim()
            val backing = RoleBacking.fromRaw(
                sourceId = source,
                sourceIsDesigned = obj["sourceIsDesigned"] as? Boolean == true,
                controlPrompt = prompt,
            )
            if (id.isEmpty() || backing is RoleBacking.BuiltinDefault) continue
            val displayName = truncateCodePoints((obj["displayName"] as? String).orEmpty().trim(), MAX_DISPLAY_NAME_CHARS)
                .ifEmpty { truncateCodePoints(prompt, 12) }
            val description = truncateCodePoints((obj["description"] as? String).orEmpty().trim(), MAX_DESCRIPTION_CHARS)
            result.add(
                StylePresetEntry(
                    id = id,
                    displayName = displayName,
                    controlPrompt = prompt,
                    sourceId = backing.anchoredVoiceId.orEmpty(),
                    sourceIsDesigned = backing.isDesignedAnchor,
                    description = description,
                    isCustom = true,
                )
            )
        }
        return result
    }

    fun serializeCustomStylePresetsJson(presets: List<StylePresetEntry>): String {
        val sb = StringBuilder(presets.size * 128 + 2)
        sb.append('[')
        for ((index, p) in presets.withIndex()) {
            if (index > 0) sb.append(',')
            sb.append('{')
            sb.append("\"id\":")
            appendJsonString(sb, p.id)
            sb.append(",\"displayName\":")
            appendJsonString(sb, p.displayName)
            sb.append(",\"controlPrompt\":")
            appendJsonString(sb, p.controlPrompt)
            sb.append(",\"description\":")
            appendJsonString(sb, p.description)
            sb.append(",\"sourceId\":")
            appendJsonString(sb, p.sourceId)
            sb.append(",\"sourceIsDesigned\":")
            sb.append(p.backing.isDesignedAnchor)
            sb.append('}')
        }
        sb.append(']')
        return sb.toString()
    }

    internal fun appendJsonString(sb: StringBuilder, value: String) {
        sb.append('"')
        for (ch in value) {
            when (ch) {
                '"' -> sb.append("\\\"")
                '\\' -> sb.append("\\\\")
                '\b' -> sb.append("\\b")
                '\u000C' -> sb.append("\\f")
                '\n' -> sb.append("\\n")
                '\r' -> sb.append("\\r")
                '\t' -> sb.append("\\t")
                else -> if (ch.code < 0x20) {
                    sb.append("\\u%04x".format(ch.code))
                } else {
                    sb.append(ch)
                }
            }
        }
        sb.append('"')
    }

    internal fun parseJsonObject(src: String): Map<String, Any?> =
        StrictJsonParser(
            src,
            allowDuplicateKeys = true,
            maxDepth = 32,
            overflowIntToDouble = true,
            countContainerDepthOnly = true,
        ).parseRootObject()

    private fun getCustomStylePresetsLocked(context: Context): List<StylePresetEntry> =
        parseCustomStylePresetsJson(prefs(context).getString(KEY_CUSTOM_STYLE_PRESETS_JSON, null))

    fun getCustomStylePresets(context: Context): List<StylePresetEntry> =
        synchronized(stylePrefsLock) { getCustomStylePresetsLocked(context) }

    /** A cloned voice may use neutral delivery. Never evict a user-created role. */
    fun saveCustomStylePreset(
        context: Context,
        displayName: String,
        controlPrompt: String,
        builtinIds: Set<String>,
        description: String = "",
        id: String? = null,
        setAsDefault: Boolean = false,
        sourceId: String = "",
        sourceIsDesigned: Boolean = false,
    ): StylePresetEntry? {
        val cleanPrompt = sanitizeControlPrompt(controlPrompt)
        val cleanSource = sourceId.trim()
        val backing = RoleBacking.fromRaw(
            sourceId = cleanSource,
            sourceIsDesigned = sourceIsDesigned,
            controlPrompt = cleanPrompt,
        )
        if (backing is RoleBacking.BuiltinDefault) return null
        val cleanId = id?.trim()?.takeIf { it.isNotEmpty() }
            ?: "custom_${UUID.randomUUID().toString().replace("-", "").take(12)}"
        if (cleanId == DEFAULT_STYLE_PRESET_ID || cleanId in builtinIds) return null
        val cleanName = truncateCodePoints(displayName.trim(), MAX_DISPLAY_NAME_CHARS)
            .ifEmpty { truncateCodePoints(cleanPrompt, 12) }
        val cleanDesc = truncateCodePoints(description.trim(), MAX_DESCRIPTION_CHARS)

        return synchronized(stylePrefsLock) {
            val activeId = getDefaultStylePresetIdLocked(context)
            val current = getCustomStylePresetsLocked(context).toMutableList()
            val entry = StylePresetEntry(
                id = cleanId,
                displayName = cleanName,
                controlPrompt = cleanPrompt,
                sourceId = backing.anchoredVoiceId.orEmpty(),
                sourceIsDesigned = backing.isDesignedAnchor,
                description = cleanDesc,
                isCustom = true,
            )
            val index = current.indexOfFirst { it.id == cleanId }
            if (index < 0) {
                if (current.size >= MAX_CUSTOM_PRESETS) return@synchronized null
                current.add(entry)
            } else {
                current[index] = entry
            }
            val editor = prefs(context).edit()
                .putString(KEY_CUSTOM_STYLE_PRESETS_JSON, serializeCustomStylePresetsJson(current))
            if (setAsDefault || activeId == cleanId) editor.select(entry)
            editor.apply()
            entry
        }
    }

    /**
     * Atomically delete a user-defined style preset by ID. If it was active, resets default to
     * [DEFAULT_STYLE_PRESET_ID]. Returns `true` if a custom preset was removed.
     */
    fun deleteCustomStylePreset(context: Context, presetId: String): Boolean {
        return synchronized(stylePrefsLock) {
            val current = getCustomStylePresetsLocked(context)
            val updated = current.filterNot { it.id == presetId }
            if (updated.size == current.size) return@synchronized false

            val editor = prefs(context).edit()
                .putString(KEY_CUSTOM_STYLE_PRESETS_JSON, serializeCustomStylePresetsJson(updated))
            if (getDefaultStylePresetIdLocked(context) == presetId) {
                editor.putString(KEY_DEFAULT_STYLE_PRESET_ID, DEFAULT_STYLE_PRESET_ID)
                    .putString(KEY_DEFAULT_VOICE_ID, DEFAULT_VOICE_ID)
            }
            editor.apply()
            true
        }
    }

    private fun listAllStylePresetsLocked(
        context: Context,
        builtins: List<StylePresetEntry>,
    ): List<StylePresetEntry> {
        val builtinIds = builtins.mapTo(HashSet()) { it.id }
        val customs = getCustomStylePresetsLocked(context).filterNot { it.id in builtinIds }
        return builtins + customs
    }

    fun listAllStylePresets(
        context: Context,
        builtins: List<StylePresetEntry>,
    ): List<StylePresetEntry> = synchronized(stylePrefsLock) {
        listAllStylePresetsLocked(context, builtins)
    }

    /**
     * Look up [presetId] among built-ins and custom presets. Returns `null` if unknown, or the
     * matching [StylePresetEntry] (whose `controlPrompt` is `""` for neutral `"natural"`).
     */
    fun findStylePresetById(
        context: Context,
        presetId: String,
        builtins: List<StylePresetEntry>,
    ): StylePresetEntry? = synchronized(stylePrefsLock) {
        listAllStylePresetsLocked(context, builtins).firstOrNull { it.id == presetId }
    }

    /**
     * Effective delivery control prompt for a saved preset, derived from [RoleBacking].
     *
     * Saved Voice-Designed `.bbvoice` roles (`RoleBacking.DesignedAnchor`) ALREADY have their
     * design prompt baked into their acoustic anchor; re-applying it on top of
     * `[103, ref_patches, 104]` causes double-application buzz and timbre drift.
     */
    internal fun effectiveDeliveryPrompt(entry: StylePresetEntry): String? =
        entry.backing.effectiveDeliveryPrompt

    /**
     * Resolve a preset ID to its sanitized semantic control prompt, or `null` for neutral/unknown
     * or a saved Voice-Designed role whose prompt is already baked into its `.bbvoice` anchor.
     */
    fun resolveControlPromptById(
        context: Context,
        presetId: String,
        builtins: List<StylePresetEntry>,
    ): String? {
        val match = findStylePresetById(context, presetId, builtins) ?: return null
        return effectiveDeliveryPrompt(match)
    }

    /**
     * Resolve the currently selected default style preset to its control prompt for [voiceId]
     * (`null` = neutral, saved Voice-Designed role whose prompt is already baked into its `.bbvoice`
     * anchor, or a client request targeting a different speaker than the active role).
     */
    fun resolveActiveControlPrompt(
        context: Context,
        builtins: List<StylePresetEntry>,
        voiceId: String,
    ): String? = synchronized(stylePrefsLock) {
        resolveActiveControlPrompt(prefs(context), builtins, voiceId)
    }

    internal fun resolveActiveControlPrompt(
        sharedPrefs: android.content.SharedPreferences,
        builtins: List<StylePresetEntry>,
        voiceId: String,
    ): String? {
        val activeId = sharedPrefs.getString(KEY_DEFAULT_STYLE_PRESET_ID, DEFAULT_STYLE_PRESET_ID)
            ?.takeIf { it.isNotBlank() }
            ?: DEFAULT_STYLE_PRESET_ID
        val builtinIds = builtins.mapTo(HashSet()) { it.id }
        val customs = parseCustomStylePresetsJson(
            sharedPrefs.getString(KEY_CUSTOM_STYLE_PRESETS_JSON, null),
        ).filterNot { it.id in builtinIds }
        val match = (builtins + customs).firstOrNull { it.id == activeId } ?: return null
        // A client may pin a different voice. A speaker can back multiple roles,
        // so never infer a delivery style from the speaker alone.
        val backing = match.backing
        val targetVoice = voiceId.trim().ifEmpty { DEFAULT_VOICE_ID }
        if (targetVoice != backing.speakerVoiceId) return null
        return backing.effectiveDeliveryPrompt
    }

    fun hasOpenedSetup(context: Context): Boolean =
        prefs(context).getBoolean("opened_tts_setup", false)

    data class ProsodySettingsSnapshot(
        val mode: Int,
        val intensity: Int,
        val modelPath: String?,
    )

    private val prosodyPrefsLock = Any()

    fun getProsodySettings(context: Context): ProsodySettingsSnapshot = synchronized(prosodyPrefsLock) {
        val p = prefs(context)
        ProsodySettingsSnapshot(
            mode = p.getInt(KEY_PROSODY_MODE, PROSODY_MODE_OFF).coerceIn(0, 2),
            intensity = p.getInt(KEY_PROSODY_INTENSITY, PROSODY_INTENSITY_STANDARD).coerceIn(0, 2),
            modelPath = p.getString(KEY_PROSODY_MODEL_PATH, null)?.takeIf { it.isNotBlank() },
        )
    }

    /**
     * Atomically persist `(mode, intensity, modelPath)` in a single SharedPreferences edit.
     */
    fun setProsodySettings(context: Context, mode: Int, intensity: Int, modelPath: String?) {
        synchronized(prosodyPrefsLock) {
            val editor = prefs(context).edit()
                .putInt(KEY_PROSODY_MODE, mode.coerceIn(0, 2))
                .putInt(KEY_PROSODY_INTENSITY, intensity.coerceIn(0, 2))
            if (modelPath.isNullOrBlank()) {
                editor.remove(KEY_PROSODY_MODEL_PATH)
            } else {
                editor.putString(KEY_PROSODY_MODEL_PATH, modelPath)
            }
            editor.apply()
        }
    }

    fun getProsodyMode(context: Context): Int = getProsodySettings(context).mode

    fun setProsodyMode(context: Context, mode: Int) {
        synchronized(prosodyPrefsLock) {
            prefs(context).edit().putInt(KEY_PROSODY_MODE, mode.coerceIn(0, 2)).apply()
        }
    }

    fun getProsodyIntensity(context: Context): Int = getProsodySettings(context).intensity

    fun setProsodyIntensity(context: Context, intensity: Int) {
        synchronized(prosodyPrefsLock) {
            prefs(context).edit().putInt(KEY_PROSODY_INTENSITY, intensity.coerceIn(0, 2)).apply()
        }
    }

    fun getProsodyModelPath(context: Context): String? = getProsodySettings(context).modelPath

    fun setProsodyModelPath(context: Context, path: String?) {
        synchronized(prosodyPrefsLock) {
            val editor = prefs(context).edit()
            if (path.isNullOrBlank()) {
                editor.remove(KEY_PROSODY_MODEL_PATH)
            } else {
                editor.putString(KEY_PROSODY_MODEL_PATH, path)
            }
            editor.apply()
        }
    }

    fun hasExplicitProsodyConfig(context: Context): Boolean = synchronized(prosodyPrefsLock) {
        val p = prefs(context)
        p.contains(KEY_PROSODY_MODE) || p.contains(KEY_PROSODY_MODEL_PATH)
    }

    fun getBundledProsodySeededStamp(context: Context): String? = synchronized(prosodyPrefsLock) {
        prefs(context).getString(KEY_BUNDLED_PROSODY_SEEDED_STAMP, null)
    }

    fun setBundledProsodySeededStamp(context: Context, stamp: String) {
        synchronized(prosodyPrefsLock) {
            prefs(context).edit().putString(KEY_BUNDLED_PROSODY_SEEDED_STAMP, stamp).apply()
        }
    }

    fun getPreferredLocalModel(context: Context): String? =
        prefs(context).getString(KEY_PREFERRED_LOCAL_MODEL, null)
            ?.trim()
            ?.takeIf { BbpackInstaller.isSafePreferredLocalModel(it) }

    fun setPreferredLocalModel(context: Context, fileName: String?) {
        val editor = prefs(context).edit()
        val trimmed = fileName?.trim()
        if (trimmed == null || !BbpackInstaller.isSafePreferredLocalModel(trimmed)) {
            editor.remove(KEY_PREFERRED_LOCAL_MODEL)
        } else {
            editor.putString(KEY_PREFERRED_LOCAL_MODEL, trimmed)
        }
        editor.apply()
    }

    internal fun benchmarkRecordKey(modelSourceKey: String, modelName: String): String {
        val source = modelSourceKey.trim()
        val name = modelName.trim()
        return if (source.isEmpty()) name else "$source:$name"
    }

    private fun parseFinitePositiveDouble(raw: Any?): Double? {
        val value = when (raw) {
            is Number -> raw.toDouble()
            is String -> raw.toDoubleOrNull()
            else -> return null
        } ?: return null
        return value.takeIf { it.isFinite() && it > 0.0 }
    }

    private fun parseNonNegativeLong(raw: Any?): Long? {
        return when (raw) {
            is Long -> raw.takeIf { it >= 0L }
            is Int -> raw.toLong().takeIf { it >= 0L }
            is Number -> {
                val d = raw.toDouble()
                if (d.isFinite() && d >= 0.0 && d < Long.MAX_VALUE.toDouble() && d % 1.0 == 0.0) {
                    d.toLong()
                } else {
                    null
                }
            }
            is String -> raw.toLongOrNull()?.takeIf { it >= 0L }
            else -> null
        }
    }

    internal fun encodeBenchmarkRecordsJson(records: Map<String, Map<String, Any?>>): String {
        val normalized = ArrayList<Map<String, Any?>>()
        for ((mapKey, raw) in records) {
            val modelName = (raw["modelName"] as? String)?.trim().orEmpty()
            val modelSourceKey = (raw["modelSourceKey"] as? String)?.trim().orEmpty()
            val rtf = parseFinitePositiveDouble(raw["rtf"]) ?: continue
            val testedAtMs = parseNonNegativeLong(raw["testedAtMs"]) ?: continue
            if (modelName.isEmpty()) continue
            val key = (raw["modelKey"] as? String)?.trim()?.takeIf { it.isNotEmpty() }
                ?: mapKey.trim().takeIf { it.isNotEmpty() }
                ?: benchmarkRecordKey(modelSourceKey, modelName)
            val rawFirstPcm = raw["firstPcmMs"]
            val firstPcmMs = if (rawFirstPcm == null) null else parseNonNegativeLong(rawFirstPcm) ?: continue
            val rawHtp = raw["htpActive"]
            val htpActive = when (rawHtp) {
                is Boolean -> rawHtp
                null -> null
                else -> continue
            }
            val chipCode = (raw["chipCode"] as? String)?.trim().orEmpty()
            val hexagonArch = (raw["hexagonArch"] as? String)?.trim().orEmpty()
            normalized.add(
                linkedMapOf(
                    "modelKey" to key,
                    "modelName" to modelName,
                    "modelSourceKey" to modelSourceKey,
                    "rtf" to rtf,
                    "firstPcmMs" to firstPcmMs,
                    "htpActive" to htpActive,
                    "chipCode" to chipCode,
                    "hexagonArch" to hexagonArch,
                    "testedAtMs" to testedAtMs,
                ),
            )
        }
        val bounded = normalized
            .sortedByDescending { (it["testedAtMs"] as Long) }
            .take(MAX_MODEL_BENCHMARKS)
        val sb = StringBuilder(bounded.size * 160 + 2)
        sb.append('[')
        for ((index, item) in bounded.withIndex()) {
            if (index > 0) sb.append(',')
            sb.append('{')
            sb.append("\"modelKey\":")
            appendJsonString(sb, item["modelKey"] as String)
            sb.append(",\"modelName\":")
            appendJsonString(sb, item["modelName"] as String)
            sb.append(",\"modelSourceKey\":")
            appendJsonString(sb, item["modelSourceKey"] as String)
            sb.append(",\"rtf\":")
            sb.append((item["rtf"] as Double).toString())
            sb.append(",\"firstPcmMs\":")
            val firstPcm = item["firstPcmMs"] as Long?
            sb.append(firstPcm?.toString() ?: "null")
            sb.append(",\"htpActive\":")
            val htp = item["htpActive"] as Boolean?
            sb.append(htp?.toString() ?: "null")
            sb.append(",\"chipCode\":")
            appendJsonString(sb, item["chipCode"] as String)
            sb.append(",\"hexagonArch\":")
            appendJsonString(sb, item["hexagonArch"] as String)
            sb.append(",\"testedAtMs\":")
            sb.append((item["testedAtMs"] as Long).toString())
            sb.append('}')
        }
        sb.append(']')
        return sb.toString()
    }

    internal fun decodeBenchmarkRecordsJson(raw: String?): Map<String, Map<String, Any?>> {
        if (raw.isNullOrBlank()) return emptyMap()
        val items = try {
            StrictJsonParser(
                raw,
                allowDuplicateKeys = true,
                maxDepth = 32,
                overflowIntToDouble = true,
                countContainerDepthOnly = true,
            ).parseRootArrayOfObjects()
        } catch (_: Exception) {
            return emptyMap()
        }
        val decoded = ArrayList<Pair<String, Map<String, Any?>>>()
        for (obj in items) {
            val rawName = obj["modelName"]
            if (rawName !is String) continue
            val modelName = rawName.trim()
            if (modelName.isEmpty()) continue
            val rawSource = obj["modelSourceKey"]
            val modelSourceKey = when (rawSource) {
                is String -> rawSource.trim()
                null -> ""
                else -> continue
            }
            val expectedKey = benchmarkRecordKey(modelSourceKey, modelName)
            val rawKey = obj["modelKey"]
            val modelKey = when (rawKey) {
                is String -> {
                    val trimmed = rawKey.trim()
                    if (trimmed.isEmpty()) expectedKey
                    else if (trimmed == expectedKey) trimmed
                    else continue
                }
                null -> expectedKey
                else -> continue
            }
            val rtf = parseFinitePositiveDouble(obj["rtf"]) ?: continue
            val rawFirstPcm = obj["firstPcmMs"]
            val firstPcmMs = if (rawFirstPcm == null) null else parseNonNegativeLong(rawFirstPcm) ?: continue
            val rawHtp = obj["htpActive"]
            val htpActive = when (rawHtp) {
                is Boolean -> rawHtp
                null -> null
                else -> continue
            }
            val rawChip = obj["chipCode"]
            val chipCode = when (rawChip) {
                is String -> rawChip.trim()
                null -> ""
                else -> continue
            }
            val rawArch = obj["hexagonArch"]
            val hexagonArch = when (rawArch) {
                is String -> rawArch.trim()
                null -> ""
                else -> continue
            }
            val testedAtMs = parseNonNegativeLong(obj["testedAtMs"]) ?: continue
            decoded.add(
                modelKey to linkedMapOf(
                    "modelKey" to modelKey,
                    "modelName" to modelName,
                    "modelSourceKey" to modelSourceKey,
                    "rtf" to rtf,
                    "firstPcmMs" to firstPcmMs,
                    "htpActive" to htpActive,
                    "chipCode" to chipCode,
                    "hexagonArch" to hexagonArch,
                    "testedAtMs" to testedAtMs,
                ),
            )
        }
        val out = LinkedHashMap<String, Map<String, Any?>>()
        for ((key, value) in decoded.sortedByDescending { (it.second["testedAtMs"] as Long) }) {
            if (!out.containsKey(key) && out.size < MAX_MODEL_BENCHMARKS) {
                out[key] = value
            }
        }
        return out
    }

    fun loadModelBenchmarks(context: Context): Map<String, Map<String, Any?>> =
        synchronized(benchmarkPrefsLock) {
            decodeBenchmarkRecordsJson(prefs(context).getString(KEY_MODEL_BENCHMARKS_JSON, null))
        }

    fun saveModelBenchmark(
        context: Context,
        modelSourceKey: String,
        modelName: String,
        rtf: Double,
        firstPcmMs: Long?,
        htpActive: Boolean?,
        chipCode: String,
        hexagonArch: String,
        testedAtMs: Long,
    ): Map<String, Any?>? {
        val cleanName = modelName.trim()
        val cleanSource = modelSourceKey.trim()
        if (cleanName.isEmpty() || !rtf.isFinite() || rtf <= 0.0 || testedAtMs < 0L) return null
        val key = benchmarkRecordKey(cleanSource, cleanName)
        val record = linkedMapOf<String, Any?>(
            "modelKey" to key,
            "modelName" to cleanName,
            "modelSourceKey" to cleanSource,
            "rtf" to rtf,
            "firstPcmMs" to firstPcmMs?.takeIf { it >= 0L },
            "htpActive" to htpActive,
            "chipCode" to chipCode.trim(),
            "hexagonArch" to hexagonArch.trim(),
            "testedAtMs" to testedAtMs,
        )
        synchronized(benchmarkPrefsLock) {
            val current = decodeBenchmarkRecordsJson(
                prefs(context).getString(KEY_MODEL_BENCHMARKS_JSON, null),
            ).toMutableMap()
            current[key] = record
            prefs(context).edit()
                .putString(KEY_MODEL_BENCHMARKS_JSON, encodeBenchmarkRecordsJson(current))
                .apply()
        }
        return record
    }

    internal fun filterBenchmarkRecordsForRemoval(
        records: Map<String, Map<String, Any?>>,
        modelSourceKey: String? = null,
        modelName: String? = null,
        packId: String? = null,
    ): Map<String, Map<String, Any?>> {
        val cleanSource = modelSourceKey?.trim().orEmpty()
        val cleanName = modelName?.trim().orEmpty()
        val cleanPackId = packId?.trim().orEmpty()
        val exactKey = if (cleanSource.isNotEmpty() && cleanName.isNotEmpty()) {
            benchmarkRecordKey(cleanSource, cleanName)
        } else {
            null
        }
        val packPrefix = if (cleanPackId.isNotEmpty()) "bbpack:$cleanPackId:" else null
        if (exactKey == null && packPrefix == null) return records

        val kept = LinkedHashMap<String, Map<String, Any?>>(records.size)
        for ((key, value) in records) {
            val recSource = (value["modelSourceKey"] as? String)?.trim().orEmpty()
            val remove = (exactKey != null && key == exactKey) ||
                (packPrefix != null && recSource.startsWith(packPrefix))
            if (!remove) {
                kept[key] = value
            }
        }
        return kept
    }

    fun removeModelBenchmarks(
        context: Context,
        modelSourceKey: String? = null,
        modelName: String? = null,
        packId: String? = null,
    ) {
        synchronized(benchmarkPrefsLock) {
            val current = decodeBenchmarkRecordsJson(
                prefs(context).getString(KEY_MODEL_BENCHMARKS_JSON, null),
            )
            val filtered = filterBenchmarkRecordsForRemoval(
                records = current,
                modelSourceKey = modelSourceKey,
                modelName = modelName,
                packId = packId,
            )
            if (filtered.size != current.size) {
                prefs(context).edit()
                    .putString(KEY_MODEL_BENCHMARKS_JSON, encodeBenchmarkRecordsJson(filtered))
                    .apply()
            }
        }
    }

    fun markSetupOpened(context: Context) {
        prefs(context).edit().putBoolean("opened_tts_setup", true).apply()
    }

    fun isDefaultSystemTts(context: Context): Boolean? {
        return try {
            val defaultEngine = Settings.Secure.getString(
                context.contentResolver,
                "tts_default_synth",
            )
            defaultEngine?.takeIf { it.isNotBlank() }?.let { it == context.packageName }
        } catch (_: Exception) {
            null
        }
    }
}
