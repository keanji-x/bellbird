package io.bellbird.tts

import java.io.ByteArrayOutputStream
import java.net.URI
import java.nio.ByteBuffer
import java.nio.charset.CharacterCodingException
import java.nio.charset.CodingErrorAction
import java.nio.charset.StandardCharsets
import java.util.Locale

const val MODELSCOPE_CN_MANIFEST_URL =
    "https://modelscope.cn/models/KeanjiX/bellbird/resolve/master/models.json"
const val MODELSCOPE_AI_MANIFEST_URL =
    "https://modelscope.ai/models/KeanjiX/bellbird/resolve/master/models.json"
const val GITHUB_PAGES_MANIFEST_URL =
    "https://keanji-x.github.io/bellbird/models.json"

private const val MODELSCOPE_CN_RESOLVE_BASE =
    "https://modelscope.cn/models/KeanjiX/bellbird/resolve/master/"
private const val MAX_URL_LENGTH = 1024
private const val MAX_RELATIVE_PATH_LENGTH = 512

private val SHA256_HEX_REGEX = Regex("^[0-9a-f]{64}$")
private val SAFE_FILENAME_REGEX = Regex("^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
private val FORBIDDEN_PERCENT_ESCAPE_REGEX = Regex("%(00|25|2e|2f|5c)", RegexOption.IGNORE_CASE)
private val MALFORMED_PERCENT_ESCAPE_REGEX = Regex("%(?![0-9A-Fa-f]{2})")

private val GITHUB_DOWNLOAD_REDIRECT_HOSTS = setOf(
    "objects.githubusercontent.com",
    "release-assets.githubusercontent.com",
)

/**
 * Pure JVM-testable security policy for Bellbird model catalog URLs, download redirects,
 * filenames, relative repo paths, and SHA-256 digests.
 */
private fun decodeStrictPercentUtf8(rawPath: String): String? {
    val out = ByteArrayOutputStream(rawPath.length)
    var i = 0
    while (i < rawPath.length) {
        val ch = rawPath[i]
        if (ch == '%') {
            if (i + 2 >= rawPath.length) return null
            val hi = rawPath[i + 1].digitToIntOrNull(16) ?: return null
            val lo = rawPath[i + 2].digitToIntOrNull(16) ?: return null
            out.write((hi shl 4) or lo)
            i += 3
        } else {
            val bytes = ch.toString().toByteArray(StandardCharsets.UTF_8)
            out.write(bytes)
            i += 1
        }
    }
    return try {
        StandardCharsets.UTF_8.newDecoder()
            .onMalformedInput(CodingErrorAction.REPORT)
            .onUnmappableCharacter(CodingErrorAction.REPORT)
            .decode(ByteBuffer.wrap(out.toByteArray()))
            .toString()
    } catch (_: CharacterCodingException) {
        null
    }
}

private fun parseStrictHttpsUri(rawUrl: String?): URI? {
    if (rawUrl == null || rawUrl.isEmpty() || rawUrl.length > MAX_URL_LENGTH) return null
    if (rawUrl.any { it.isWhitespace() || it.code < 0x20 || it.code == 0x7F }) return null
    if ('\\' in rawUrl) return null
    val uri = try {
        URI(rawUrl)
    } catch (_: Exception) {
        return null
    }
    if (!uri.isAbsolute || uri.isOpaque) return null
    if (!"https".equals(uri.scheme, ignoreCase = true)) return null
    if (uri.userInfo != null || uri.rawUserInfo != null) return null
    if (uri.port != -1) return null
    val rawAuthority = uri.rawAuthority ?: return null
    if ('@' in rawAuthority || ':' in rawAuthority) return null
    val host = uri.host?.lowercase(Locale.ROOT) ?: return null
    if (host.isEmpty()) return null

    val rawPath = uri.rawPath.orEmpty()
    if (MALFORMED_PERCENT_ESCAPE_REGEX.containsMatchIn(rawPath)) return null
    if (FORBIDDEN_PERCENT_ESCAPE_REGEX.containsMatchIn(rawPath)) return null
    val decodedPath = decodeStrictPercentUtf8(rawPath) ?: return null
    if ('\\' in decodedPath || decodedPath.any { it.code < 0x20 || it.code == 0x7F }) return null
    if (rawPath.split('/').any { it == ".." }) return null
    if (decodedPath.split('/').any { it == ".." }) return null
    return uri
}

internal fun isAllowedBellbirdWebUrl(rawUrl: String?): Boolean {
    val uri = parseStrictHttpsUri(rawUrl) ?: return false
    val host = uri.host.lowercase(Locale.ROOT)
    val path = uri.rawPath.orEmpty()
    return when (host) {
        "keanji-x.github.io" -> path == "/bellbird" || path.startsWith("/bellbird/")
        "github.com" -> path == "/keanji-x/bellbird" || path.startsWith("/keanji-x/bellbird/")
        "modelscope.cn", "www.modelscope.cn",
        "modelscope.ai", "www.modelscope.ai",
        -> path == "/models/KeanjiX/bellbird" || path.startsWith("/models/KeanjiX/bellbird/")
        else -> false
    }
}

internal fun isAllowedDownloadRedirectUrl(rawUrl: String?): Boolean {
    if (isAllowedBellbirdWebUrl(rawUrl)) return true
    val uri = parseStrictHttpsUri(rawUrl) ?: return false
    val host = uri.host.lowercase(Locale.ROOT)
    val path = uri.rawPath.orEmpty()
    return host in GITHUB_DOWNLOAD_REDIRECT_HOSTS && path.startsWith("/") && path.length > 1
}

internal fun isValidSha256Hex(value: String?): Boolean {
    if (value == null) return false
    return SHA256_HEX_REGEX.matches(value)
}

internal fun isSafeModelFilename(name: String?): Boolean {
    if (name == null || name.isEmpty()) return false
    if (".." in name) return false
    return SAFE_FILENAME_REGEX.matches(name)
}

internal fun isSafeRelativeRepoPath(path: String?): Boolean {
    if (path == null || path.isEmpty() || path.length > MAX_RELATIVE_PATH_LENGTH) return false
    if (path.startsWith("/") || path.endsWith("/")) return false
    if ('\\' in path || '%' in path) return false
    return path.split('/').all { isSafeModelFilename(it) }
}

internal fun resolveModelScopeCnUrl(cnPath: String?): String? {
    if (!isSafeRelativeRepoPath(cnPath)) return null
    return "$MODELSCOPE_CN_RESOLVE_BASE$cnPath"
}
