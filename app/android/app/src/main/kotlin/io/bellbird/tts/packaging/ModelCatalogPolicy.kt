package io.bellbird.tts.packaging

import io.bellbird.tts.engine.StrictJsonParser
import java.io.ByteArrayOutputStream
import java.net.URI
import java.nio.ByteBuffer
import java.nio.charset.CharacterCodingException
import java.nio.charset.CodingErrorAction
import java.nio.charset.StandardCharsets
import java.util.Locale

const val MODELSCOPE_CN_MANIFEST_URL =
    "https://modelscope.cn/models/KeanjiX/bellbird/resolve/master/models.json"
const val HUGGINGFACE_MANIFEST_URL =
    "https://huggingface.co/xiejiann/bellbird/resolve/main/models.json"
const val GITHUB_PAGES_MANIFEST_URL =
    "https://keanji-x.github.io/bellbird/models.json"

private const val MODELSCOPE_CN_RESOLVE_BASE =
    "https://modelscope.cn/models/KeanjiX/bellbird/resolve/master/"
private const val MAX_URL_LENGTH = 1024
private const val MAX_REDIRECT_URL_LENGTH = 4096
private const val MAX_RELATIVE_PATH_LENGTH = 512

private val SHA256_HEX_REGEX = Regex("^[0-9a-f]{64}$")
private val SAFE_FILENAME_REGEX = Regex("^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
private val SAFE_CATALOG_ID_REGEX = Regex("^[a-z0-9][a-z0-9_-]{0,63}$")
private val FORBIDDEN_PERCENT_ESCAPE_REGEX = Regex("%(00|25|2e|2f|5c)", RegexOption.IGNORE_CASE)
private val MALFORMED_PERCENT_ESCAPE_REGEX = Regex("%(?![0-9A-Fa-f]{2})")
private const val MAX_CATALOG_JSON_BYTES = 262_144

private val DOWNLOAD_REDIRECT_HOSTS = setOf(
    "objects.githubusercontent.com",
    "release-assets.githubusercontent.com",
    "cas-bridge.xethub.hf.co",
    "cdn-lfs.hf.co",
    "cdn-lfs-us-1.hf.co",
    "cdn-lfs-eu-1.hf.co",
    "cdn-lfs.huggingface.co",
    "cdn-lfs.modelscope.cn",
)
// Regional Hugging Face Xet/LFS CDN hosts observed on live 302 redirects (e.g. `us.aws.cdn.hf.co`).
private val HF_REGIONAL_CDN_HOST_REGEX =
    Regex("^[a-z0-9](?:[a-z0-9-]{0,30}[a-z0-9])?\\.[a-z0-9](?:[a-z0-9-]{0,30}[a-z0-9])?\\.cdn\\.hf\\.co$")
// Regional ModelScope LFS CDN hosts observed on live CN 302 redirects (e.g. `cdn-lfs-cn-1.modelscope.cn`).
private val MS_REGIONAL_CDN_HOST_REGEX =
    Regex("^cdn-lfs-[a-z0-9]{1,16}(?:-[a-z0-9]{1,16}){0,2}\\.modelscope\\.cn$")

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

private fun parseStrictHttpsUri(rawUrl: String?, maxLength: Int = MAX_URL_LENGTH): URI? {
    if (rawUrl == null || rawUrl.isEmpty() || rawUrl.length > maxLength) return null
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
        "modelscope.cn", "www.modelscope.cn" ->
            path == "/models/KeanjiX/bellbird" || path.startsWith("/models/KeanjiX/bellbird/")
        "huggingface.co", "www.huggingface.co" ->
            path == "/xiejiann/bellbird" ||
                path.startsWith("/xiejiann/bellbird/") ||
                path.startsWith("/api/resolve-cache/models/xiejiann/bellbird/")
        else -> false
    }
}

internal fun isAllowedDownloadRedirectUrl(rawUrl: String?): Boolean {
    if (isAllowedBellbirdWebUrl(rawUrl)) return true
    val uri = parseStrictHttpsUri(rawUrl, maxLength = MAX_REDIRECT_URL_LENGTH) ?: return false
    val host = uri.host.lowercase(Locale.ROOT)
    val path = uri.rawPath.orEmpty()
    val allowedHost = host in DOWNLOAD_REDIRECT_HOSTS ||
        HF_REGIONAL_CDN_HOST_REGEX.matches(host) ||
        MS_REGIONAL_CDN_HOST_REGEX.matches(host)
    return allowedHost && path.startsWith("/") && path.length > 1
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

internal fun isBbpackFilename(name: String?): Boolean =
    name != null && isSafeModelFilename(name) && name.endsWith(".bbpack", ignoreCase = true)

internal fun isQttsFilename(name: String?): Boolean =
    name != null && isSafeModelFilename(name) && name.endsWith(".qtts", ignoreCase = true)

internal fun isDownloadableModelFilename(name: String?): Boolean =
    isQttsFilename(name) || isBbpackFilename(name)

internal data class ModelCatalogTargetPolicy(
    val version: String,
    val fileName: String,
    val sizeBytes: Long,
    val sha256: String,
    val cnPath: String,
    val intlUrl: String,
    val minAppVersionCode: Long = 0L,
)

internal data class ModelCatalogEntryPolicy(
    val id: String,
    val name: String,
    val sizeBytes: Long,
    val capabilities: List<String>,
    val status: String,
    val targets: Map<String, ModelCatalogTargetPolicy>,
)

internal data class ParsedModelCatalog(
    val schemaVersion: Int,
    val updatedAt: String,
    val models: List<ModelCatalogEntryPolicy>,
)

private fun parseNonNegativeLongStrict(value: Any?): Long? = when (value) {
    is Long -> value.takeIf { it >= 0L }
    is Int -> value.toLong().takeIf { it >= 0L }
    else -> null
}

/**
 * Strictly parses and validates a Bellbird `models.json` catalog payload (bounded to 256 KiB UTF-8).
 * Rejects duplicate keys, malformed JSON, trailing tokens, unsupported schema versions, invalid URLs,
 * unsafe filenames, and invalid `minAppVersionCode` values (must be a non-negative integer if present).
 */
internal fun parseModelCatalogJson(raw: String): ParsedModelCatalog? {
    if (raw.isEmpty() || raw.length > MAX_CATALOG_JSON_BYTES) return null
    if (raw.toByteArray(StandardCharsets.UTF_8).size > MAX_CATALOG_JSON_BYTES) return null
    val root = try {
        StrictJsonParser(raw).parseRootObject()
    } catch (_: Exception) {
        return null
    }
    if (root["schemaVersion"] != 1L) return null
    val updatedAt = root["updatedAt"] as? String ?: return null
    if (updatedAt.isEmpty()) return null
    val rawModels = root["models"] as? List<*> ?: return null
    if (rawModels.isEmpty()) return null

    val models = ArrayList<ModelCatalogEntryPolicy>(rawModels.size)
    for (rawModel in rawModels) {
        val m = rawModel as? Map<*, *> ?: return null
        val id = m["id"] as? String ?: return null
        if (!SAFE_CATALOG_ID_REGEX.matches(id)) return null
        val name = m["name"] as? String ?: return null
        if (name.trim().isEmpty()) return null
        val sizeBytes = parseNonNegativeLongStrict(m["sizeBytes"]) ?: return null
        val rawCaps = m["capabilities"] as? List<*> ?: return null
        val caps = ArrayList<String>(rawCaps.size)
        for (c in rawCaps) {
            val s = c as? String ?: return null
            if (s.isEmpty()) return null
            caps.add(s)
        }
        val status = m["status"] as? String ?: return null
        if (status != "available" && status != "coming_soon") return null
        val rawTargets = m["targets"] as? Map<*, *> ?: return null
        val targets = LinkedHashMap<String, ModelCatalogTargetPolicy>(rawTargets.size)
        for ((k, v) in rawTargets) {
            val key = k as? String ?: return null
            if (!SAFE_CATALOG_ID_REGEX.matches(key)) return null
            val t = v as? Map<*, *> ?: return null
            val version = t["version"] as? String ?: return null
            if (version.isEmpty()) return null
            val fileName = t["fileName"] as? String ?: return null
            if (!isDownloadableModelFilename(fileName)) return null
            val tSize = parseNonNegativeLongStrict(t["sizeBytes"]) ?: return null
            val sha256 = t["sha256"] as? String ?: return null
            val cnPath = t["cnPath"] as? String ?: return null
            if (cnPath.isNotEmpty() && !isSafeRelativeRepoPath(cnPath)) return null
            val intlUrl = t["intlUrl"] as? String ?: return null
            if (intlUrl.isNotEmpty() && !isAllowedBellbirdWebUrl(intlUrl)) return null
            val hasSource = cnPath.isNotEmpty() || intlUrl.isNotEmpty()
            if (hasSource) {
                if (!isValidSha256Hex(sha256)) return null
            } else if (sha256.isNotEmpty() && !isValidSha256Hex(sha256)) {
                return null
            }
            val minAppVersionCode = if (t.containsKey("minAppVersionCode")) {
                parseNonNegativeLongStrict(t["minAppVersionCode"]) ?: return null
            } else {
                0L
            }
            targets[key] = ModelCatalogTargetPolicy(
                version = version,
                fileName = fileName,
                sizeBytes = tSize,
                sha256 = sha256,
                cnPath = cnPath,
                intlUrl = intlUrl,
                minAppVersionCode = minAppVersionCode,
            )
        }
        models.add(
            ModelCatalogEntryPolicy(
                id = id,
                name = name,
                sizeBytes = sizeBytes,
                capabilities = caps,
                status = status,
                targets = targets,
            ),
        )
    }
    return ParsedModelCatalog(
        schemaVersion = 1,
        updatedAt = updatedAt,
        models = models,
    )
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
