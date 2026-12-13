package io.bellbird.tts

import android.content.Context
import android.provider.Settings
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
    private const val FALLBACK_VOICE_ID = "zh_story_warm"

    private const val BASE_VOX_VOICE = "voxcpm_default"

    const val PROSODY_MODE_OFF = 0
    const val PROSODY_MODE_RULES_ONLY = 1
    const val PROSODY_MODE_AUTO_MODEL = 2

    const val PROSODY_INTENSITY_SUBTLE = 0
    const val PROSODY_INTENSITY_STANDARD = 1
    const val PROSODY_INTENSITY_DRAMATIC = 2
    const val DEFAULT_STYLE_PRESET_ID = "natural"
    const val MAX_CONTROL_PROMPT_CHARS = 32
    const val MAX_CUSTOM_PRESETS = 24
    const val MAX_DISPLAY_NAME_CHARS = 24
    const val MAX_DESCRIPTION_CHARS = 48

    private val stylePrefsLock = Any()

    private fun prefs(context: Context) =
        context.applicationContext.getSharedPreferences(PREF_NAME, Context.MODE_PRIVATE)

    fun getDefaultVoiceId(context: Context): String =
        prefs(context).getString(KEY_DEFAULT_VOICE_ID, FALLBACK_VOICE_ID) ?: FALLBACK_VOICE_ID

    fun setDefaultVoiceId(context: Context, voiceId: String) {
        prefs(context).edit().putString(KEY_DEFAULT_VOICE_ID, voiceId).apply()
    }

    fun getSpeechRate(context: Context): Float =
        prefs(context).getFloat(KEY_SPEECH_RATE, 1.0f).coerceIn(0.5f, 2.5f)

    fun setSpeechRate(context: Context, rate: Float) {
        prefs(context).edit().putFloat(KEY_SPEECH_RATE, rate.coerceIn(0.5f, 2.5f)).apply()
    }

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
            .putString(KEY_DEFAULT_VOICE_ID, item.sourceId.ifEmpty { BASE_VOX_VOICE })

    fun parseCustomStylePresetsJson(raw: String?): List<StylePresetEntry> {
        if (raw.isNullOrBlank()) return emptyList()
        val items = try {
            SimpleJsonParser(raw).parseArrayOfObjects()
        } catch (_: Exception) {
            return emptyList()
        }
        val result = mutableListOf<StylePresetEntry>()
        for (obj in items) {
            val id = (obj["id"] as? String).orEmpty().trim()
            val prompt = sanitizeControlPrompt(obj["controlPrompt"] as? String)
            val source = (obj["sourceId"] as? String).orEmpty().trim()
            if (id.isEmpty() || (prompt.isEmpty() && source.isEmpty())) continue
            val sourceIsDesigned = source.isNotEmpty() && (obj["sourceIsDesigned"] as? Boolean == true)
            val displayName = truncateCodePoints((obj["displayName"] as? String).orEmpty().trim(), MAX_DISPLAY_NAME_CHARS)
                .ifEmpty { truncateCodePoints(prompt, 12) }
            val description = truncateCodePoints((obj["description"] as? String).orEmpty().trim(), MAX_DESCRIPTION_CHARS)
            result.add(
                StylePresetEntry(
                    id = id,
                    displayName = displayName,
                    controlPrompt = prompt,
                    sourceId = source,
                    sourceIsDesigned = sourceIsDesigned,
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
            sb.append(p.sourceIsDesigned && p.sourceId.isNotEmpty())
            sb.append('}')
        }
        sb.append(']')
        return sb.toString()
    }

    private fun appendJsonString(sb: StringBuilder, value: String) {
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

    private class SimpleJsonParser(private val src: String) {
        private var pos = 0

        fun parseArrayOfObjects(): List<Map<String, Any?>> {
            skipWs()
            expect('[')
            skipWs()
            val out = mutableListOf<Map<String, Any?>>()
            if (peek() == ']') {
                pos++
                skipWs()
                if (pos != src.length) throw IllegalArgumentException("trailing garbage")
                return out
            }
            while (true) {
                skipWs()
                val elem = parseValue()
                @Suppress("UNCHECKED_CAST")
                if (elem is Map<*, *>) {
                    out.add(elem as Map<String, Any?>)
                }
                skipWs()
                when (peek()) {
                    ',' -> pos++
                    ']' -> {
                        pos++
                        break
                    }
                    else -> throw IllegalArgumentException("expected ',' or ']'")
                }
            }
            skipWs()
            if (pos != src.length) throw IllegalArgumentException("trailing garbage")
            return out
        }

        private fun parseValue(): Any? {
            skipWs()
            return when (peek()) {
                '"' -> parseString()
                '{' -> parseObject()
                '[' -> parseArray()
                't' -> {
                    expectLiteral("true")
                    true
                }
                'f' -> {
                    expectLiteral("false")
                    false
                }
                'n' -> {
                    expectLiteral("null")
                    null
                }
                '-', in '0'..'9' -> parseNumber()
                else -> throw IllegalArgumentException("unexpected char at $pos")
            }
        }

        private fun parseObject(): Map<String, Any?> {
            expect('{')
            skipWs()
            val map = LinkedHashMap<String, Any?>()
            if (peek() == '}') {
                pos++
                return map
            }
            while (true) {
                skipWs()
                val key = parseString()
                skipWs()
                expect(':')
                val value = parseValue()
                map[key] = value
                skipWs()
                when (peek()) {
                    ',' -> pos++
                    '}' -> {
                        pos++
                        return map
                    }
                    else -> throw IllegalArgumentException("expected ',' or '}'")
                }
            }
        }

        private fun parseArray(): List<Any?> {
            expect('[')
            skipWs()
            val list = mutableListOf<Any?>()
            if (peek() == ']') {
                pos++
                return list
            }
            while (true) {
                list.add(parseValue())
                skipWs()
                when (peek()) {
                    ',' -> pos++
                    ']' -> {
                        pos++
                        return list
                    }
                    else -> throw IllegalArgumentException("expected ',' or ']'")
                }
            }
        }

        private fun parseString(): String {
            expect('"')
            val sb = StringBuilder()
            while (pos < src.length) {
                val ch = src[pos++]
                if (ch == '"') return sb.toString()
                if (ch == '\\') {
                    if (pos >= src.length) throw IllegalArgumentException("unterminated escape")
                    when (val esc = src[pos++]) {
                        '"' -> sb.append('"')
                        '\\' -> sb.append('\\')
                        '/' -> sb.append('/')
                        'b' -> sb.append('\b')
                        'f' -> sb.append('\u000C')
                        'n' -> sb.append('\n')
                        'r' -> sb.append('\r')
                        't' -> sb.append('\t')
                        'u' -> {
                            if (pos + 4 > src.length) throw IllegalArgumentException("bad unicode escape")
                            val hex = src.substring(pos, pos + 4)
                            sb.append(hex.toInt(16).toChar())
                            pos += 4
                        }
                        else -> throw IllegalArgumentException("invalid escape \\$esc")
                    }
                } else {
                    if (ch.code < 0x20) throw IllegalArgumentException("unescaped control char")
                    sb.append(ch)
                }
            }
            throw IllegalArgumentException("unterminated string")
        }

        private fun parseNumber(): String {
            val start = pos
            if (peek() == '-') pos++
            var digits = 0
            while (pos < src.length && src[pos] in '0'..'9') {
                pos++
                digits++
            }
            if (digits == 0) throw IllegalArgumentException("invalid number")
            if (peek() == '.') {
                pos++
                var fracDigits = 0
                while (pos < src.length && src[pos] in '0'..'9') {
                    pos++
                    fracDigits++
                }
                if (fracDigits == 0) throw IllegalArgumentException("invalid fraction")
            }
            if (peek() == 'e' || peek() == 'E') {
                pos++
                if (peek() == '+' || peek() == '-') pos++
                var expDigits = 0
                while (pos < src.length && src[pos] in '0'..'9') {
                    pos++
                    expDigits++
                }
                if (expDigits == 0) throw IllegalArgumentException("invalid exponent")
            }
            return src.substring(start, pos)
        }

        private fun expect(expected: Char) {
            if (pos >= src.length || src[pos] != expected) {
                throw IllegalArgumentException("expected '$expected' at $pos")
            }
            pos++
        }

        private fun expectLiteral(literal: String) {
            if (!src.startsWith(literal, pos)) {
                throw IllegalArgumentException("expected '$literal' at $pos")
            }
            pos += literal.length
        }

        private fun peek(): Char = if (pos < src.length) src[pos] else '\u0000'

        private fun skipWs() {
            while (pos < src.length && (src[pos] == ' ' || src[pos] == '\t' || src[pos] == '\r' || src[pos] == '\n')) {
                pos++
            }
        }
    }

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
        if (cleanPrompt.isEmpty() && cleanSource.isEmpty()) return null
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
                sourceId = cleanSource,
                sourceIsDesigned = sourceIsDesigned && cleanSource.isNotEmpty(),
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
                    .putString(KEY_DEFAULT_VOICE_ID, BASE_VOX_VOICE)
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
     * Resolve a preset ID to its sanitized semantic control prompt, or `null` for neutral/unknown.
     */
    fun resolveControlPromptById(
        context: Context,
        presetId: String,
        builtins: List<StylePresetEntry>,
    ): String? {
        val match = findStylePresetById(context, presetId, builtins) ?: return null
        return sanitizeControlPrompt(match.controlPrompt).takeIf { it.isNotEmpty() }
    }

    /**
     * Resolve the currently selected default style preset to its control prompt (`null` = neutral).
     */
    fun resolveActiveControlPrompt(
        context: Context,
        builtins: List<StylePresetEntry>,
    ): String? = synchronized(stylePrefsLock) {
        val activeId = getDefaultStylePresetIdLocked(context)
        val match = listAllStylePresetsLocked(context, builtins).firstOrNull { it.id == activeId }
            ?: return@synchronized null
        sanitizeControlPrompt(match.controlPrompt).takeIf { it.isNotEmpty() }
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
