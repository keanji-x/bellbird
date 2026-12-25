package io.bellbird.tts.engine


/**
 * Pure-JVM strict RFC 8259 JSON parser shared by security-critical manifests/catalogs and
 * persisted preferences.
 *
 * - Rejects duplicate object keys at EVERY nesting level when [allowDuplicateKeys] is `false`.
 * - Enforces strict RFC 8259 number syntax (rejects leading zeros such as `01`, `-01`, `+1`,
 *   trailing/leading dots, or malformed exponents).
 * - Preserves exact JSON value types (`Long` for integers, `Double` for floats, `String`,
 *   `Boolean`, `null`, `Map`, `List`) so `"1"` is never confused with integer `1`.
 * - Rejects unescaped control characters, non-RFC whitespace, trailing commas, and trailing tokens.
 */
internal class StrictJsonParser(
    private val text: String,
    private val allowDuplicateKeys: Boolean = false,
    private val maxDepth: Int = 16,
    private val overflowIntToDouble: Boolean = false,
    private val countContainerDepthOnly: Boolean = false,
    private val rejectNegativeZeroInt: Boolean = false,
) {
    private var pos = 0

    fun parseRootObject(): Map<String, Any?> {
        skipWs()
        val obj = parseObject(depth = 0)
        skipWs()
        if (pos != text.length) {
            throw IllegalArgumentException("Unexpected trailing JSON content at index $pos")
        }
        return obj
    }

    fun parseRootArray(): List<Any?> {
        skipWs()
        val arr = parseArray(depth = 0)
        skipWs()
        if (pos != text.length) {
            throw IllegalArgumentException("Unexpected trailing JSON content at index $pos")
        }
        return arr
    }

    fun parseRootArrayOfObjects(): List<Map<String, Any?>> {
        if (!countContainerDepthOnly) {
            return parseRootArray().mapNotNull { elem ->
                @Suppress("UNCHECKED_CAST")
                if (elem is Map<*, *>) elem as Map<String, Any?> else null
            }
        }
        // Match legacy SimpleJsonParser: the outer root array wrapper does not consume depth.
        skipWs()
        if (pos >= text.length || text[pos] != '[') {
            throw IllegalArgumentException("Expected '[' at $pos")
        }
        pos += 1
        skipWs()
        val out = mutableListOf<Map<String, Any?>>()
        if (pos < text.length && text[pos] == ']') {
            pos += 1
            skipWs()
            if (pos != text.length) {
                throw IllegalArgumentException("Unexpected trailing JSON content at index $pos")
            }
            return out
        }
        while (true) {
            skipWs()
            val elem = parseValue(depth = 0)
            @Suppress("UNCHECKED_CAST")
            if (elem is Map<*, *>) {
                out.add(elem as Map<String, Any?>)
            }
            skipWs()
            if (pos >= text.length) throw IllegalArgumentException("Unterminated JSON array")
            when (text[pos]) {
                ',' -> pos += 1
                ']' -> {
                    pos += 1
                    break
                }
                else -> throw IllegalArgumentException("Expected ',' or ']' at $pos")
            }
        }
        skipWs()
        if (pos != text.length) {
            throw IllegalArgumentException("Unexpected trailing JSON content at index $pos")
        }
        return out
    }

    private fun skipWs() {
        while (pos < text.length) {
            when (text[pos]) {
                ' ', '\t', '\n', '\r' -> pos += 1
                else -> return
            }
        }
    }

    private fun parseValue(depth: Int): Any? {
        if (!countContainerDepthOnly && depth > maxDepth) {
            throw IllegalArgumentException("JSON nesting too deep")
        }
        skipWs()
        if (pos >= text.length) throw IllegalArgumentException("Unexpected end of JSON")
        return when (val ch = text[pos]) {
            '{' -> parseObject(if (countContainerDepthOnly) depth else depth + 1)
            '[' -> parseArray(if (countContainerDepthOnly) depth else depth + 1)
            '"' -> parseString()
            't' -> parseLiteral("true", true)
            'f' -> parseLiteral("false", false)
            'n' -> parseLiteral("null", null)
            '-', in '0'..'9' -> parseNumber()
            else -> throw IllegalArgumentException("Unexpected JSON char '$ch' at $pos")
        }
    }

    private fun parseLiteral(expected: String, value: Any?): Any? {
        if (!text.startsWith(expected, pos)) {
            throw IllegalArgumentException("Invalid JSON literal at $pos")
        }
        pos += expected.length
        return value
    }

    private fun parseObject(depth: Int): Map<String, Any?> {
        val curDepth = if (countContainerDepthOnly) depth + 1 else depth
        if (curDepth > maxDepth) throw IllegalArgumentException("JSON nesting too deep")
        if (pos >= text.length || text[pos] != '{') {
            throw IllegalArgumentException("Expected '{' at $pos")
        }
        pos += 1
        skipWs()
        val out = linkedMapOf<String, Any?>()
        if (pos < text.length && text[pos] == '}') {
            pos += 1
            return out
        }
        while (true) {
            skipWs()
            if (pos >= text.length || text[pos] != '"') {
                throw IllegalArgumentException("Expected string key at $pos")
            }
            val key = parseString()
            if (!allowDuplicateKeys && out.containsKey(key)) {
                throw IllegalArgumentException("Duplicate JSON key: $key")
            }
            skipWs()
            if (pos >= text.length || text[pos] != ':') {
                throw IllegalArgumentException("Expected ':' after key '$key' at $pos")
            }
            pos += 1
            out[key] = parseValue(if (countContainerDepthOnly) curDepth else curDepth + 1)
            skipWs()
            if (pos >= text.length) throw IllegalArgumentException("Unterminated JSON object")
            when (text[pos]) {
                ',' -> pos += 1
                '}' -> {
                    pos += 1
                    return out
                }
                else -> throw IllegalArgumentException("Expected ',' or '}' at $pos")
            }
        }
    }

    private fun parseArray(depth: Int): List<Any?> {
        val curDepth = if (countContainerDepthOnly) depth + 1 else depth
        if (curDepth > maxDepth) throw IllegalArgumentException("JSON nesting too deep")
        if (pos >= text.length || text[pos] != '[') {
            throw IllegalArgumentException("Expected '[' at $pos")
        }
        pos += 1
        skipWs()
        val out = mutableListOf<Any?>()
        if (pos < text.length && text[pos] == ']') {
            pos += 1
            return out
        }
        while (true) {
            out.add(parseValue(if (countContainerDepthOnly) curDepth else curDepth + 1))
            skipWs()
            if (pos >= text.length) throw IllegalArgumentException("Unterminated JSON array")
            when (text[pos]) {
                ',' -> pos += 1
                ']' -> {
                    pos += 1
                    return out
                }
                else -> throw IllegalArgumentException("Expected ',' or ']' at $pos")
            }
        }
    }

    private fun parseString(): String {
        if (pos >= text.length || text[pos] != '"') {
            throw IllegalArgumentException("Expected '\"' at $pos")
        }
        pos += 1
        val sb = StringBuilder()
        while (pos < text.length) {
            val c = text[pos]
            pos += 1
            when {
                c == '"' -> return sb.toString()
                c.code < 0x20 -> throw IllegalArgumentException("Unescaped control char in JSON string")
                c == '\\' -> {
                    if (pos >= text.length) throw IllegalArgumentException("Unterminated escape in JSON string")
                    val esc = text[pos]
                    pos += 1
                    when (esc) {
                        '"', '\\', '/' -> sb.append(esc)
                        'b' -> sb.append('\b')
                        'f' -> sb.append('\u000C')
                        'n' -> sb.append('\n')
                        'r' -> sb.append('\r')
                        't' -> sb.append('\t')
                        'u' -> {
                            if (pos + 4 > text.length) {
                                throw IllegalArgumentException("Incomplete \\u escape in JSON string")
                            }
                            val hex = text.substring(pos, pos + 4)
                            if (!hex.all { it in '0'..'9' || it in 'a'..'f' || it in 'A'..'F' }) {
                                throw IllegalArgumentException("Invalid \\u escape: $hex")
                            }
                            sb.append(hex.toInt(16).toChar())
                            pos += 4
                        }
                        else -> throw IllegalArgumentException("Invalid escape '\\$esc' in JSON string")
                    }
                }
                else -> sb.append(c)
            }
        }
        throw IllegalArgumentException("Unterminated JSON string")
    }

    private fun parseNumber(): Number {
        val start = pos
        if (pos < text.length && text[pos] == '-') {
            pos += 1
        }
        if (pos >= text.length) throw IllegalArgumentException("Invalid JSON number at $start")
        if (text[pos] == '0') {
            pos += 1
            // RFC 8259 forbids leading zeros such as `01` or `-01`.
            if (pos < text.length && text[pos] in '0'..'9') {
                throw IllegalArgumentException("Leading zero not allowed in JSON number at $start")
            }
        } else if (text[pos] in '1'..'9') {
            while (pos < text.length && text[pos] in '0'..'9') {
                pos += 1
            }
        } else {
            throw IllegalArgumentException("Invalid JSON number at $start")
        }

        var isFloat = false
        if (pos < text.length && text[pos] == '.') {
            isFloat = true
            pos += 1
            val fracStart = pos
            while (pos < text.length && text[pos] in '0'..'9') {
                pos += 1
            }
            if (pos == fracStart) {
                throw IllegalArgumentException("Missing fractional digits in JSON number at $start")
            }
        }
        if (pos < text.length && (text[pos] == 'e' || text[pos] == 'E')) {
            isFloat = true
            pos += 1
            if (pos < text.length && (text[pos] == '+' || text[pos] == '-')) {
                pos += 1
            }
            val expStart = pos
            while (pos < text.length && text[pos] in '0'..'9') {
                pos += 1
            }
            if (pos == expStart) {
                throw IllegalArgumentException("Missing exponent digits in JSON number at $start")
            }
        }

        val token = text.substring(start, pos)
        return if (isFloat) {
            val d = token.toDoubleOrNull()
                ?: throw IllegalArgumentException("Invalid JSON float: $token")
            if (!d.isFinite()) throw IllegalArgumentException("Non-finite JSON float: $token")
            d
        } else {
            if (rejectNegativeZeroInt && token == "-0") {
                throw IllegalArgumentException("Negative zero integer not allowed: $token")
            }
            token.toLongOrNull() ?: if (overflowIntToDouble) {
                val d = token.toDoubleOrNull()
                    ?: throw IllegalArgumentException("Invalid JSON integer: $token")
                if (!d.isFinite()) throw IllegalArgumentException("Non-finite JSON integer: $token")
                d
            } else {
                throw IllegalArgumentException("Invalid JSON integer: $token")
            }
        }
    }
}
