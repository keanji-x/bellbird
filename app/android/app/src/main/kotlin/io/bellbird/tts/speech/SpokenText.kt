package io.bellbird.tts.speech

import android.icu.text.BreakIterator
import java.util.Locale

/**
 * Slices display/seek offsets safely at UTF-16 grapheme cluster boundaries and short-circuits
 * non-speakable requests (whitespace, punctuation, emoji, keycaps) before native engine
 * initialization. All linguistic preprocessing lives in Rust `voice-models::text_frontend`.
 */
internal fun spokenText(text: String, from: Int = 0): String {
    if (from >= text.length) return ""
    val start = if (from <= 0) {
        0
    } else if (text.all { it.code < 128 }) {
        from
    } else {
        val boundaries = BreakIterator.getCharacterInstance(Locale.ROOT)
        boundaries.setText(text)
        if (boundaries.isBoundary(from)) from else boundaries.following(from)
    }
    if (start == BreakIterator.DONE || start >= text.length) return ""
    val slice = text.substring(start).trim()
    if (slice.isEmpty() || !hasSpeakableCodePoint(slice)) return ""
    return slice
}

private fun hasSpeakableCodePoint(s: String): Boolean {
    var i = 0
    while (i < s.length) {
        val cp = s.codePointAt(i)
        val step = Character.charCount(cp)
        // Skip ASCII keycap emoji (`[0-9#*] \uFE0F? \u20E3`) to match Rust UTS #51 handling.
        if (cp < 128 && (cp in '0'.code..'9'.code || cp == '#'.code || cp == '*'.code)) {
            val next = i + step
            if (next < s.length && s[next] == '\u20E3') {
                i = next + 1
                continue
            }
            if (next + 1 < s.length && s[next] == '\uFE0F' && s[next + 1] == '\u20E3') {
                i = next + 2
                continue
            }
        }
        val type = Character.getType(cp)
        if (Character.isLetter(cp) ||
            type == Character.DECIMAL_DIGIT_NUMBER.toInt() ||
            type == Character.LETTER_NUMBER.toInt() ||
            type == Character.OTHER_NUMBER.toInt()
        ) {
            return true
        }
        i += step
    }
    return false
}
