package io.bellbird.tts.packaging

import io.bellbird.tts.engine.StrictJsonParser
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.IOException
import java.io.InputStream
import java.nio.ByteBuffer
import java.nio.charset.CodingErrorAction
import java.nio.file.AtomicMoveNotSupportedException
import java.nio.file.Files
import java.nio.file.StandardCopyOption
import java.security.MessageDigest

internal const val ACCEL_BUNDLE_MANIFEST_NAME = "accel_bundle_manifest.json"
internal const val MAX_BUNDLE_MANIFEST_BYTES = 64 * 1024
private val ALLOWED_GRAPH_VARIANTS = setOf("fp16_mixed", "int_only")
private val ALLOWED_REQUIRES_KEYS = setOf("fp16", "min_vtcm_mb")
private const val MAX_MIN_VTCM_MB = 64L
private const val CONTENT_STAMP_PREFIX = "content:"
private const val LEGACY_HTP_MANIFEST_NAME = ".htp_staged_manifest"
internal const val ACCEL_STAGED_MANIFEST_NAME = ".accel_staged_manifest"
internal const val ACCEL_BACKEND_MANIFEST_NAME = ".accel_backend_manifest"
private const val ACCEL_BACKEND_MANIFEST_QUARANTINE_NAME = ".accel_backend_manifest.quarantined"
private const val ACCEL_OWNED_GENS_NAME = ".accel_owned_gens"
private const val ACCEL_OWNED_GENS_QUARANTINE_NAME = ".accel_owned_gens.quarantined"
internal const val ACCEL_SUBDIR_NAME = "accel"
private const val STAGE_TMP_SUFFIX = ".accel_stage.tmp"
private const val INCOMPLETE_STAMP = "INCOMPLETE"
private const val CPU_FALLBACK_CACHE_DIR = "cpu_fallback"

private val BACKEND_ID_REGEX = Regex("^[a-z0-9_]{1,23}$")
private val SHA256_HEX_REGEX = Regex("^[0-9a-f]{64}$")
private val GEN_DIR_REGEX = Regex("^gen_[0-9a-f]{16}$")
private val stagingLock = Any()

internal fun generationDirName(stamp: String): String {
    val md = MessageDigest.getInstance("SHA-256")
    val hash = md.digest(stamp.toByteArray(Charsets.UTF_8)).joinToString("") { "%02x".format(it) }
    return "gen_${hash.take(16)}"
}

/**
 * Known Bellbird HTP graph filenames that earlier manifestless releases (e.g. `f2941be`) may have
 * staged directly into `cacheDir`. Used solely for safe legacy migration without claiming
 * ownership of unrelated `.onnx` files in `cacheDir`.
 */
private val LEGACY_MANAGED_HTP_GRAPHS: Set<String> = setOf(
    "voxcpm2.locdit.b1.onnx",
    "voxcpm2.locdit.b1.ctx.onnx",
    "voxcpm2.locdit.b4.onnx",
    "voxcpm2.locdit.b4.ctx.onnx",
    "voxcpm2.locenc.b1.onnx",
    "voxcpm2.locenc.b1.ctx.onnx",
    "voxcpm2.locenc.b4.onnx",
    "voxcpm2.locenc.b4.ctx.onnx",
    "voxcpm2.base_lm.p0.onnx",
    "voxcpm2.base_lm.p0.ctx.onnx",
    "voxcpm2.base_lm.p0.pf16.ctx.onnx",
    "voxcpm2.base_lm.p0.ctx_qnn.bin",
    "voxcpm2.base_lm.p1.onnx",
    "voxcpm2.base_lm.p1.ctx.onnx",
    "voxcpm2.base_lm.p1.pf16.ctx.onnx",
    "voxcpm2.base_lm.p1.ctx_qnn.bin",
    "voxcpm2.res_lm.onnx",
    "voxcpm2.res_lm.ctx.onnx",
    "voxcpm2.res_lm.pf16.ctx.onnx",
    "voxcpm2.res_lm.ctx_qnn.bin",
)

internal fun isValidBackendId(name: String): Boolean = BACKEND_ID_REGEX.matches(name)

internal fun isSafeManagedAssetName(name: String): Boolean {
    if (name.isBlank() ||
        name.length > 160 ||
        name.startsWith('.') ||
        name.contains('/') ||
        name.contains('\\') ||
        name.contains("..") ||
        name.contains('\n') ||
        name.contains('\r') ||
        name.contains('\t') ||
        name.contains('\u0000')
    ) {
        return false
    }
    return name.endsWith(".onnx", ignoreCase = true) ||
        name.endsWith(".onnx.data", ignoreCase = true) ||
        name.endsWith(".tflite", ignoreCase = true) ||
        name.endsWith(".bin", ignoreCase = true) ||
        name.endsWith(".json", ignoreCase = true)
}

internal fun isSymlink(file: File): Boolean =
    try {
        Files.isSymbolicLink(file.toPath())
    } catch (_: Exception) {
        true
    }

private fun deleteIfExists(file: File): Boolean = !file.exists() || file.delete()

private fun atomicReplace(src: File, dst: File): Boolean {
    if (isSymlink(src) || isSymlink(dst)) {
        return false
    }
    return try {
        Files.move(
            src.toPath(),
            dst.toPath(),
            StandardCopyOption.REPLACE_EXISTING,
            StandardCopyOption.ATOMIC_MOVE,
        )
        true
    } catch (_: AtomicMoveNotSupportedException) {
        false
    } catch (_: IOException) {
        false
    }
}

private fun sha256HexBytes(bytes: ByteArray): String {
    val md = MessageDigest.getInstance("SHA-256")
    return md.digest(bytes).joinToString("") { "%02x".format(it) }
}

internal fun readBoundedBytes(input: InputStream, maxBytes: Int): ByteArray? {
    if (maxBytes <= 0) return null
    val out = ByteArrayOutputStream(maxBytes.coerceAtMost(8 * 1024))
    val buf = ByteArray(8 * 1024)
    var total = 0
    while (true) {
        val n = input.read(buf)
        if (n <= 0) break
        total += n
        if (total > maxBytes) {
            return null
        }
        out.write(buf, 0, n)
    }
    return out.toByteArray()
}

private fun extractManifestFileDigests(
    filesMap: Map<*, *>,
    out: MutableMap<String, String>,
): Boolean {
    if (filesMap.isEmpty()) return false
    for ((k, v) in filesMap) {
        val name = k as? String ?: return false
        val sha = v as? String ?: return false
        if (!isSafeManagedAssetName(name) ||
            name == ACCEL_BUNDLE_MANIFEST_NAME ||
            !SHA256_HEX_REGEX.matches(sha)
        ) {
            return false
        }
        val prev = out[name]
        if (prev != null && prev != sha) {
            return false
        }
        out[name] = sha
    }
    return true
}

internal data class BundleCapabilityRequirements(
    val requiresFp16: Boolean = false,
    val minVtcmMb: Int = 0,
)

private data class ParsedBundleManifest(
    val digests: Map<String, String>,
    val requirements: BundleCapabilityRequirements,
)

internal fun checkDeviceCapabilityForBundle(
    nativeFp16: String,
    physicalVtcmMb: Int,
    reqs: BundleCapabilityRequirements,
): String? {
    if (reqs.requiresFp16) {
        when (nativeFp16.trim().lowercase()) {
            "supported" -> Unit
            "unsupported" -> return "FP16_UNSUPPORTED"
            else -> return "FP16_UNKNOWN"
        }
    }
    if (reqs.minVtcmMb > 0) {
        if (physicalVtcmMb == 0) return "VTCM_UNKNOWN"
        if (physicalVtcmMb < reqs.minVtcmMb) return "VTCM_INSUFFICIENT"
    }
    return null
}

private fun validateBundleRequirements(
    backend: String,
    root: Map<String, Any?>,
): BundleCapabilityRequirements? {
    var graphVariant: String? = null
    if (root.containsKey("graph_variant")) {
        val gv = root["graph_variant"] as? String ?: return null
        if (gv !in ALLOWED_GRAPH_VARIANTS) return null
        graphVariant = gv
    }

    var reqFp16: Boolean? = null
    var minVtcmMb = 0L
    if (root.containsKey("requires")) {
        val req = root["requires"] as? Map<*, *> ?: return null
        if (req.keys.any { it !is String || it !in ALLOWED_REQUIRES_KEYS }) return null
        if (req.containsKey("fp16")) {
            reqFp16 = req["fp16"] as? Boolean ?: return null
        }
        if (req.containsKey("min_vtcm_mb")) {
            val v = req["min_vtcm_mb"] as? Long ?: return null
            if (v !in 0L..MAX_MIN_VTCM_MB) return null
            minVtcmMb = v
        }
    }

    var coFp16: Boolean? = null
    var hasQnnCompileOpts = false
    if (root.containsKey("compile_options")) {
        val co = root["compile_options"] as? Map<*, *> ?: return null
        hasQnnCompileOpts = co.containsKey("htp_arch") || co.containsKey("fp16_precision")
        if (co.containsKey("fp16_precision")) {
            coFp16 = co["fp16_precision"] as? Boolean ?: return null
        }
    }

    val targetTag = root["target_tag"] as? String
    if (backend != "qnn") {
        if (minVtcmMb > 0L ||
            hasQnnCompileOpts ||
            graphVariant != null ||
            (targetTag != null && targetTag.startsWith("qnn:"))
        ) {
            return null
        }
    }

    if (graphVariant == "int_only" && reqFp16 == true) return null
    if (graphVariant == "fp16_mixed" && reqFp16 == false) return null
    if (coFp16 == false && (
            reqFp16 == true ||
                graphVariant == "fp16_mixed" ||
                (backend == "qnn" && reqFp16 != false && graphVariant != "int_only")
            )
    ) return null
    if (coFp16 == true && (reqFp16 == false || graphVariant == "int_only")) return null
    val requiresFp16 = when {
        reqFp16 != null -> reqFp16
        backend == "qnn" -> graphVariant != "int_only"
        else -> false
    }
    return BundleCapabilityRequirements(
        requiresFp16 = requiresFp16,
        minVtcmMb = minVtcmMb.toInt(),
    )
}

private fun parseBundleManifestRoot(backend: String, rawBytes: ByteArray): Map<String, Any?>? {
    if (rawBytes.isEmpty() || rawBytes.size > MAX_BUNDLE_MANIFEST_BYTES) return null
    val text = try {
        Charsets.UTF_8.newDecoder()
            .onMalformedInput(CodingErrorAction.REPORT)
            .onUnmappableCharacter(CodingErrorAction.REPORT)
            .decode(ByteBuffer.wrap(rawBytes))
            .toString()
    } catch (_: Exception) {
        return null
    }
    val root = try {
        StrictJsonParser(text, rejectNegativeZeroInt = true).parseRootObject()
    } catch (_: Exception) {
        return null
    }
    // Require exact integer `schema_version == 1` (rejects missing, `"1"`, `01`, `1.0`, `2`, etc.).
    if (root["schema_version"] != 1L) return null
    if (root.containsKey("backend_id") && root["backend_id"] != backend) return null
    return root
}

internal fun parseBundleCapabilityRequirements(
    backend: String,
    rawBytes: ByteArray,
): BundleCapabilityRequirements? =
    parseBundleManifestRoot(backend, rawBytes)?.let { validateBundleRequirements(backend, it) }

private fun parseAndValidateBundleManifestFiles(
    backend: String,
    rawBytes: ByteArray,
): ParsedBundleManifest? {
    val root = parseBundleManifestRoot(backend, rawBytes) ?: return null
    val reqs = validateBundleRequirements(backend, root) ?: return null
    val declared = linkedMapOf<String, String>()
    if (root.containsKey("subgraphs")) {
        val subgraphs = root["subgraphs"] as? Map<*, *> ?: return null
        if (subgraphs.isEmpty()) return null
        for ((_, sgVal) in subgraphs) {
            val sgObj = sgVal as? Map<*, *> ?: return null
            val filesMap = sgObj["files"] as? Map<*, *> ?: return null
            if (!extractManifestFileDigests(filesMap, declared)) {
                return null
            }
        }
    } else if (root.containsKey("files")) {
        val filesMap = root["files"] as? Map<*, *> ?: return null
        if (!extractManifestFileDigests(filesMap, declared)) {
            return null
        }
    } else {
        return null
    }
    return declared.takeIf { it.isNotEmpty() }?.let { ParsedBundleManifest(it, reqs) }
}

/**
 * Per-backend manifest classification distinguishing legacy manifest-free bundles from valid or
 * corrupted/incomplete manifests so an invalid manifest NEVER silently downgrades to unverified staging.
 */
internal enum class BackendManifestStatus {
    LEGACY_NO_MANIFEST,
    VALID_MANIFEST,
    INVALID_MANIFEST,
}

/**
 * Resolved staging plan pairing the deterministic [stamp] (`content:<sha256>`, `fallbackStamp`, or
 * `INCOMPLETE_STAMP` when any backend has an invalid manifest) with exact per-backend file SHA-256
 * expectations (`fileName -> sha256Hex`) and explicit [backendStatuses] / [invalidBackends].
 */
internal data class AccelStampPlan(
    val stamp: String,
    val expectedDigestsByBackend: Map<String, Map<String, String>>,
    val backendStatuses: Map<String, BackendManifestStatus> = emptyMap(),
    val invalidBackends: Set<String> = emptySet(),
    val requirementsByBackend: Map<String, BundleCapabilityRequirements> = emptyMap(),
) {
    val hasInvalidManifest: Boolean get() = invalidBackends.isNotEmpty()
}

private fun parseExactBundleManifest(
    backend: String,
    nonManifestFiles: Set<String>,
    rawBytes: ByteArray,
): ParsedBundleManifest? {
    if (nonManifestFiles.isEmpty()) return null
    val parsed = parseAndValidateBundleManifestFiles(backend, rawBytes) ?: return null
    if (parsed.digests.keys != nonManifestFiles) {
        return null
    }
    return parsed
}

private fun parseExactBundleManifestDigests(
    backend: String,
    nonManifestFiles: Set<String>,
    rawBytes: ByteArray,
): Map<String, String>? = parseExactBundleManifest(backend, nonManifestFiles, rawBytes)?.digests

/**
 * Compute a deterministic content-addressed staging stamp (`content:<sha256_hex>`) AND exact
 * per-file SHA-256 verification expectations from per-backend `accel_bundle_manifest.json` files.
 *
 * Strict 3-state per-backend policy:
 * 1. `LEGACY_NO_MANIFEST`: `accel_bundle_manifest.json` is absent from that backend's asset list.
 *    The overall stamp falls back to [fallbackStamp], while all other `VALID_MANIFEST` backends
 *    RETAIN their full per-file SHA-256 verification maps.
 * 2. `VALID_MANIFEST`: manifest is present, readable (`<= 64 KiB`), valid UTF-8/JSON, matches
 *    optional `backend_id`, and achieves exact two-way coverage (`declared.keys == nonManifestFiles`)
 *    with valid 64-char hex SHA-256 digests.
 * 3. `INVALID_MANIFEST`: manifest is present in that backend's asset list BUT unreadable, malformed,
 *    oversized, invalid hex, wrong `backend_id`, or fails exact two-way coverage (missing declaration
 *    or extra undeclared file). NEVER silently downgraded to unverified fallback: returns
 *    `stamp = INCOMPLETE_STAMP` with `invalidBackends` populated so `syncAccelAssets` fails closed!
 *
 * Empty [backendAssets] returns [fallbackStamp] with empty digests (preserving stale accel cleanup).
 */
internal fun resolveAccelContentStampAndDigests(
    backendAssets: Map<String, List<String>>,
    readManifestBytes: (backend: String) -> ByteArray?,
    fallbackStamp: String,
): AccelStampPlan {
    val nonEmptyBackends = backendAssets.filterValues { it.isNotEmpty() }
    if (nonEmptyBackends.isEmpty()) {
        return AccelStampPlan(fallbackStamp, emptyMap(), emptyMap(), emptySet())
    }
    val outer = MessageDigest.getInstance("SHA-256")
    outer.update("bellbird-accel-content-v1\u0000".toByteArray(Charsets.UTF_8))
    val expectedDigestsByBackend = linkedMapOf<String, Map<String, String>>()
    val requirementsByBackend = linkedMapOf<String, BundleCapabilityRequirements>()
    val backendStatuses = linkedMapOf<String, BackendManifestStatus>()
    val invalidBackends = linkedSetOf<String>()
    var allBackendsValidManifest = true

    for (backend in nonEmptyBackends.keys.sorted()) {
        val rawFiles = nonEmptyBackends.getValue(backend)
        val sortedFiles = rawFiles.distinct().sorted()
        if (!isValidBackendId(backend) || sortedFiles.any { !isSafeManagedAssetName(it) }) {
            backendStatuses[backend] = BackendManifestStatus.INVALID_MANIFEST
            invalidBackends.add(backend)
            allBackendsValidManifest = false
            continue
        }
        if (ACCEL_BUNDLE_MANIFEST_NAME !in sortedFiles) {
            if (backend == "litert") {
                backendStatuses[backend] = BackendManifestStatus.INVALID_MANIFEST
                invalidBackends.add(backend)
                allBackendsValidManifest = false
                continue
            }
            backendStatuses[backend] = BackendManifestStatus.LEGACY_NO_MANIFEST
            allBackendsValidManifest = false
            continue
        }
        val nonManifestSet = sortedFiles.filterTo(linkedSetOf()) { it != ACCEL_BUNDLE_MANIFEST_NAME }
        if (nonManifestSet.isEmpty()) {
            backendStatuses[backend] = BackendManifestStatus.INVALID_MANIFEST
            invalidBackends.add(backend)
            allBackendsValidManifest = false
            continue
        }

        val manifestBytes = try {
            readManifestBytes(backend)
        } catch (_: Exception) {
            null
        }
        val parsedManifest = if (manifestBytes != null) {
            parseExactBundleManifest(backend, nonManifestSet, manifestBytes)
        } else {
            null
        }
        if (manifestBytes == null || parsedManifest == null) {
            backendStatuses[backend] = BackendManifestStatus.INVALID_MANIFEST
            invalidBackends.add(backend)
            allBackendsValidManifest = false
            continue
        }

        val manifestSha = sha256HexBytes(manifestBytes)
        val fullDigests = LinkedHashMap<String, String>(parsedManifest.digests.size + 1).apply {
            putAll(parsedManifest.digests)
            put(ACCEL_BUNDLE_MANIFEST_NAME, manifestSha)
        }
        expectedDigestsByBackend[backend] = fullDigests
        requirementsByBackend[backend] = parsedManifest.requirements
        backendStatuses[backend] = BackendManifestStatus.VALID_MANIFEST

        if (allBackendsValidManifest) {
            outer.update("backend\u0000".toByteArray(Charsets.UTF_8))
            outer.update(backend.toByteArray(Charsets.UTF_8))
            outer.update(0)
            outer.update("manifest\u0000".toByteArray(Charsets.UTF_8))
            outer.update(manifestSha.toByteArray(Charsets.UTF_8))
            outer.update(0)
            for (fileName in sortedFiles) {
                outer.update("file\u0000".toByteArray(Charsets.UTF_8))
                outer.update(fileName.toByteArray(Charsets.UTF_8))
                outer.update(0)
            }
        }
    }

    if (invalidBackends.isNotEmpty()) {
        return AccelStampPlan(
            stamp = INCOMPLETE_STAMP,
            expectedDigestsByBackend = expectedDigestsByBackend,
            backendStatuses = backendStatuses,
            invalidBackends = invalidBackends,
        )
    }

    val stamp = if (allBackendsValidManifest) {
        val digestHex = outer.digest().joinToString("") { "%02x".format(it) }
        "$CONTENT_STAMP_PREFIX$digestHex"
    } else {
        fallbackStamp
    }
    return AccelStampPlan(
        stamp = stamp,
        expectedDigestsByBackend = expectedDigestsByBackend,
        backendStatuses = backendStatuses,
        invalidBackends = emptySet(),
        requirementsByBackend = requirementsByBackend,
    )
}

/**
 * Convenience wrapper returning only the deterministic content-addressed stamp (or [fallbackStamp]).
 */
internal fun computeAccelContentStamp(
    backendAssets: Map<String, List<String>>,
    readManifestBytes: (backend: String) -> ByteArray?,
    fallbackStamp: String,
): String = resolveAccelContentStampAndDigests(backendAssets, readManifestBytes, fallbackStamp).stamp

private fun sha256Hex(file: File): String? {
    if (!file.isFile || isSymlink(file)) return null
    return try {
        val md = MessageDigest.getInstance("SHA-256")
        val buf = ByteArray(64 * 1024)
        file.inputStream().use { input ->
            while (true) {
                val n = input.read(buf)
                if (n <= 0) break
                md.update(buf, 0, n)
            }
        }
        md.digest().joinToString("") { "%02x".format(it) }
    } catch (_: Exception) {
        null
    }
}

internal data class StagedEntry(
    val name: String,
    val bytes: Long,
    val sha256: String,
)

internal data class BackendManifest(
    val stamp: String,
    val genDir: String,
    val entries: Map<String, StagedEntry>,
    val corrupted: Boolean,
    val legacyFlat: Boolean = false,
)

internal fun readBackendManifest(manifestFile: File): BackendManifest {
    if (!manifestFile.exists()) {
        return BackendManifest("", "", emptyMap(), corrupted = false)
    }
    if (!manifestFile.isFile || isSymlink(manifestFile)) {
        return BackendManifest("", "", emptyMap(), corrupted = true)
    }
    val lines = try {
        manifestFile.readLines()
    } catch (_: IOException) {
        return BackendManifest("", "", emptyMap(), corrupted = true)
    }
    if (lines.isEmpty()) {
        return BackendManifest("", "", emptyMap(), corrupted = true)
    }
    val stamp = lines[0].trim()
    val hasGenLine = lines.size >= 2 && lines[1].trim().startsWith("gen=")
    val genDir = if (hasGenLine) lines[1].trim().removePrefix("gen=") else ""
    val legacyFlat = !hasGenLine
    val entryLines = if (hasGenLine) lines.drop(2) else lines.drop(1)
    val entries = linkedMapOf<String, StagedEntry>()
    var corrupted = stamp.isEmpty() || (hasGenLine && !GEN_DIR_REGEX.matches(genDir))
    for (raw in entryLines) {
        if (raw.isBlank()) continue
        val parts = raw.split('\t')
        if (parts.size != 3) {
            corrupted = true
            continue
        }
        val name = parts[0]
        val size = parts[1].toLongOrNull()
        val sha = parts[2]
        if (!isSafeManagedAssetName(name) || size == null || size <= 0L || !SHA256_HEX_REGEX.matches(sha)) {
            corrupted = true
            continue
        }
        if (entries.containsKey(name)) {
            corrupted = true
            continue
        }
        entries[name] = StagedEntry(name, size, sha)
    }
    if (corrupted) {
        // Never retain partial entries from a corrupted manifest for pruning or ownership.
        return BackendManifest(stamp, "", emptyMap(), corrupted = true)
    }
    return BackendManifest(stamp, genDir, entries, corrupted = false, legacyFlat = legacyFlat)
}

private data class OwnedGensRecord(
    val exists: Boolean,
    val gens: Map<String, String>, // genDirName -> stamp (verified genDirName == generationDirName(stamp))
    val legacySingleColGens: Set<String>, // previous single-column `gen_<16hex>` records pending manifest verification
    val corrupted: Boolean,
)

private fun readOwnedGens(backendDir: File): OwnedGensRecord {
    val ownerFile = File(backendDir, ACCEL_OWNED_GENS_NAME)
    if (!ownerFile.exists()) {
        return OwnedGensRecord(exists = false, gens = emptyMap(), legacySingleColGens = emptySet(), corrupted = false)
    }
    if (!ownerFile.isFile || isSymlink(ownerFile)) {
        return OwnedGensRecord(exists = true, gens = emptyMap(), legacySingleColGens = emptySet(), corrupted = true)
    }
    val lines = try {
        ownerFile.readLines()
    } catch (_: IOException) {
        return OwnedGensRecord(exists = true, gens = emptyMap(), legacySingleColGens = emptySet(), corrupted = true)
    }
    val out = linkedMapOf<String, String>()
    val legacySingle = linkedSetOf<String>()
    for (raw in lines) {
        if (raw.isBlank()) continue
        val parts = raw.split('\t')
        if (parts.size == 1) {
            val gen = parts[0].trim()
            if (!GEN_DIR_REGEX.matches(gen) || legacySingle.contains(gen) || out.isNotEmpty()) {
                return OwnedGensRecord(exists = true, gens = emptyMap(), legacySingleColGens = emptySet(), corrupted = true)
            }
            legacySingle.add(gen)
        } else if (parts.size == 2) {
            if (legacySingle.isNotEmpty()) {
                return OwnedGensRecord(exists = true, gens = emptyMap(), legacySingleColGens = emptySet(), corrupted = true)
            }
            val gen = parts[0].trim()
            val stamp = parts[1].trim()
            if (
                !GEN_DIR_REGEX.matches(gen) ||
                stamp.isEmpty() ||
                stamp == INCOMPLETE_STAMP ||
                gen != generationDirName(stamp) ||
                out.containsKey(gen)
            ) {
                return OwnedGensRecord(exists = true, gens = emptyMap(), legacySingleColGens = emptySet(), corrupted = true)
            }
            out[gen] = stamp
        } else {
            return OwnedGensRecord(exists = true, gens = emptyMap(), legacySingleColGens = emptySet(), corrupted = true)
        }
    }
    return OwnedGensRecord(
        exists = true,
        gens = out,
        legacySingleColGens = legacySingle,
        corrupted = false,
    )
}

private fun quarantineMetadataFile(backendDir: File, srcName: String, quarantineName: String) {
    val src = File(backendDir, srcName)
    if (!src.exists()) return
    if (isSymlink(src)) {
        src.delete()
        return
    }
    val quarantine = File(backendDir, quarantineName)
    if (quarantine.exists() && !isSymlink(quarantine)) {
        quarantine.delete()
    }
    if (!atomicReplace(src, quarantine)) {
        src.delete()
    }
}

/**
 * Quarantine corrupted or unverifiable ownership + backend manifest metadata WITHOUT deleting ANY
 * generation directory or user file on disk, so neither `failClosed` nor subsequent launches can
 * re-infer ownership of an unverified directory, while next launch recovers cleanly.
 */
private fun quarantineUntrustedBackendMetadata(backendDir: File) {
    quarantineMetadataFile(backendDir, ACCEL_OWNED_GENS_NAME, ACCEL_OWNED_GENS_QUARANTINE_NAME)
    quarantineMetadataFile(backendDir, ACCEL_BACKEND_MANIFEST_NAME, ACCEL_BACKEND_MANIFEST_QUARANTINE_NAME)
}

/**
 * Verify that `prev.genDir` is a closed, intact generation directory matching `prev.entries`
 * (exact filename set + per-file length and SHA-256) and derived from `prev.stamp`.
 */
private fun verifyIntactManifestGenDir(backendDir: File, prev: BackendManifest): Boolean {
    if (
        prev.corrupted ||
        prev.legacyFlat ||
        prev.stamp.isEmpty() ||
        prev.stamp == INCOMPLETE_STAMP ||
        prev.genDir != generationDirName(prev.stamp) ||
        prev.entries.isEmpty()
    ) {
        return false
    }
    val genDir = File(backendDir, prev.genDir)
    if (!genDir.isDirectory || isSymlink(genDir)) return false
    val actualNames = genDir.list()?.toSet() ?: return false
    if (actualNames != prev.entries.keys) return false
    return prev.entries.all { (name, entry) ->
        matchesVerifiedEntry(File(genDir, name), entry)
    }
}

/**
 * Safely migrate a previous-version single-column `.accel_owned_gens` (`gen_<16hex>`) ONLY if
 * an intact `.accel_backend_manifest` proves ownership via stamp derivation + closed directory
 * exact file-set + per-file length & SHA-256 verification.
 *
 * Returns migrated `Map<genDir, stamp>` on verified migration (leaving any other unverified
 * directories untouched), or `null` if verification fails.
 */
private fun tryMigrateLegacySingleColOwnedGens(
    backendDir: File,
    prev: BackendManifest,
    ownerRec: OwnedGensRecord,
): Map<String, String>? {
    if (ownerRec.corrupted || ownerRec.legacySingleColGens.isEmpty()) return null
    if (prev.genDir !in ownerRec.legacySingleColGens) return null
    if (!verifyIntactManifestGenDir(backendDir, prev)) return null
    val migrated = mapOf(prev.genDir to prev.stamp)
    return if (writeOwnedGensAtomic(backendDir, migrated)) migrated else null
}

/**
 * Choose a non-colliding managed generation directory `(genName, ownershipKey)` for `currentStamp`.
 * Uses `generationDirName(currentStamp)` when unused or already owned; if an unowned/orphan
 * directory occupies that name, preserves it untouched and selects the next deterministic slot
 * `generationDirName("$currentStamp#$attempt")` so recovery never wedges on CPU.
 */
private fun selectManagedGenDir(
    backendDir: File,
    currentStamp: String,
    priorOwnedGens: Map<String, String>,
): Pair<String, String>? {
    for (attempt in 0..64) {
        val key = if (attempt == 0) currentStamp else "$currentStamp#$attempt"
        val candidate = generationDirName(key)
        val dir = File(backendDir, candidate)
        if (!dir.exists() || priorOwnedGens.containsKey(candidate)) {
            return candidate to key
        }
    }
    return null
}

private fun writeOwnedGensAtomic(backendDir: File, gens: Map<String, String>): Boolean {
    val ownerFile = File(backendDir, ACCEL_OWNED_GENS_NAME)
    val valid = gens.entries
        .filter { (g, s) -> GEN_DIR_REGEX.matches(g) && s.isNotEmpty() && s != INCOMPLETE_STAMP && g == generationDirName(s) }
        .sortedBy { it.key }
    if (valid.isEmpty()) {
        return deleteIfExists(ownerFile)
    }
    return writeTextAtomic(
        backendDir,
        ownerFile,
        "$ACCEL_OWNED_GENS_NAME.tmp",
        valid.joinToString("\n") { (g, s) -> "$g\t$s" } + "\n",
    )
}

private fun matchesVerifiedEntry(file: File, entry: StagedEntry): Boolean {
    return file.isFile &&
        !isSymlink(file) &&
        file.length() == entry.bytes &&
        sha256Hex(file) == entry.sha256
}

private fun writeTextAtomic(dir: File, targetFile: File, tmpName: String, content: String): Boolean {
    if (!dir.isDirectory || isSymlink(dir)) return false
    val tmp = File(dir, tmpName)
    return try {
        if (isSymlink(tmp)) return false
        tmp.writeText(content)
        if (!atomicReplace(tmp, targetFile)) {
            tmp.delete()
            return false
        }
        true
    } catch (_: IOException) {
        tmp.delete()
        false
    }
}

private fun writeBackendManifestAtomic(
    backendDir: File,
    stamp: String,
    genDir: String,
    entries: Collection<StagedEntry>,
): Boolean {
    val lines = buildList {
        add(stamp)
        add("gen=$genDir")
        entries.sortedBy { it.name }.forEach { e ->
            add("${e.name}\t${e.bytes}\t${e.sha256}")
        }
    }
    return writeTextAtomic(
        backendDir,
        File(backendDir, ACCEL_BACKEND_MANIFEST_NAME),
        "$ACCEL_BACKEND_MANIFEST_NAME.tmp",
        lines.joinToString("\n") + "\n",
    )
}

private fun deleteManagedGenDir(genDir: File): Boolean {
    if (!genDir.exists()) return true
    if (isSymlink(genDir) || !genDir.isDirectory) return false
    var ok = true
    genDir.listFiles()?.forEach { child ->
        if (isSymlink(child) || !child.isFile) {
            ok = false
        } else if (!child.delete()) {
            ok = false
        }
    }
    if (ok && !genDir.delete()) ok = false
    return ok
}

private fun writeTopLevelManifestAtomic(
    cacheDir: File,
    stamp: String,
    activeBackends: List<String>,
): Boolean {
    val lines = listOf(stamp) + activeBackends.filter(::isValidBackendId).distinct().sorted()
    return writeTextAtomic(
        cacheDir,
        File(cacheDir, ACCEL_STAGED_MANIFEST_NAME),
        "$ACCEL_STAGED_MANIFEST_NAME.tmp",
        lines.joinToString("\n") + "\n",
    )
}

/**
 * Clean up legacy Bellbird-managed HTP graphs placed directly in `cacheDir` by pre-Stage-3 APKs
 * (`assets/htp/` or manifestless `f2941be`). Never deletes unrelated `.onnx`, `.repack`, `.c2wi8`,
 * or user files; if `.htp_staged_manifest` is corrupted, only prunes the explicit legacy whitelist.
 */
private fun pruneLegacyRootHtpFiles(
    cacheDir: File,
    logInfo: (String) -> Unit,
    logWarn: (String) -> Unit,
): Boolean {
    val legacyManifest = File(cacheDir, LEGACY_HTP_MANIFEST_NAME)
    if (legacyManifest.exists() && isSymlink(legacyManifest)) {
        logWarn("Refusing symlink legacy .htp_staged_manifest")
        return false
    }

    // Strict allowlist ONLY: never trust arbitrary filenames (e.g. user.onnx/user.json)
    // written inside an untrusted/corrupted `.htp_staged_manifest`.
    var allRemoved = true
    for (name in LEGACY_MANAGED_HTP_GRAPHS) {
        val tmp = File(cacheDir, "$name.htp_stage.tmp")
        if (tmp.exists() && !isSymlink(tmp)) {
            tmp.delete()
        }
        val f = File(cacheDir, name)
        if (f.exists() && !isSymlink(f)) {
            if (f.delete()) {
                logInfo("Pruned legacy root HTP graph: $name")
            } else {
                allRemoved = false
            }
        }
    }
    val legacyTmp = File(cacheDir, "$LEGACY_HTP_MANIFEST_NAME.tmp")
    if (legacyTmp.exists() && !isSymlink(legacyTmp)) {
        legacyTmp.delete()
    }
    if (allRemoved && legacyManifest.exists() && !isSymlink(legacyManifest)) {
        if (!legacyManifest.delete()) {
            allRemoved = false
        }
    }
    return allRemoved
}

private fun deleteBackendTreeManaged(backendDir: File): Boolean {
    if (!backendDir.exists()) return true
    if (isSymlink(backendDir) || !backendDir.isDirectory) return false
    var ok = true
    val manifestFile = File(backendDir, ACCEL_BACKEND_MANIFEST_NAME)
    val ownerFile = File(backendDir, ACCEL_OWNED_GENS_NAME)
    val prev = readBackendManifest(manifestFile)
    val ownerRec = readOwnedGens(backendDir)

    // Strict ownership separation:
    // 1. Only delete generation directories backed by an INTACT stamp-bound `.accel_owned_gens`
    //    entry or an INTACT stamp-verified `prev.genDir` (if `.accel_owned_gens` is corrupted,
    //    NEVER delete any directory from partial/corrupted lines!).
    // 2. Forbid `legacyFlat` downgrade whenever `.accel_owned_gens` exists; and even for genuine
    //    pre-generation `legacyFlat` cleanup, verify BOTH exact length AND SHA-256 before deleting!
    val migratedLegacyOwned: Map<String, String>? =
        if (!ownerRec.corrupted && ownerRec.legacySingleColGens.isNotEmpty()) {
            tryMigrateLegacySingleColOwnedGens(backendDir, prev, ownerRec)
        } else {
            null
        }
    // Strict ownership rule: NEVER re-infer ownership of an unverified `gen_*` directory!
    // Only trust intact `.accel_owned_gens` entries, verified legacy single-col migration, or
    // (when upgrading from pre-owner-file gen layout) a closed, SHA-256-intact `prev.genDir`.
    val ownedGens: Set<String> = if (ownerRec.corrupted) {
        emptySet()
    } else if (ownerRec.legacySingleColGens.isNotEmpty()) {
        migratedLegacyOwned?.keys.orEmpty()
    } else if (ownerRec.exists) {
        ownerRec.gens.keys
    } else if (verifyIntactManifestGenDir(backendDir, prev)) {
        setOf(prev.genDir)
    } else {
        emptySet()
    }
    val legacyFlatOwnedEntries: Map<String, StagedEntry> =
        if (!ownerRec.exists && !prev.corrupted && prev.legacyFlat) prev.entries else emptyMap()

    backendDir.listFiles()?.forEach { child ->
        if (
            child.name.endsWith(STAGE_TMP_SUFFIX) ||
            child.name == "$ACCEL_BACKEND_MANIFEST_NAME.tmp" ||
            child.name == "$ACCEL_OWNED_GENS_NAME.tmp"
        ) {
            if (!isSymlink(child)) child.delete()
        } else if (child.name in ownedGens && child.isDirectory && !isSymlink(child)) {
            if (!deleteManagedGenDir(child)) ok = false
        } else {
            val legacyEntry = legacyFlatOwnedEntries[child.name]
            if (legacyEntry != null && matchesVerifiedEntry(child, legacyEntry)) {
                if (!child.delete()) ok = false
            }
        }
    }
    if (ok) {
        if (ownerRec.corrupted || (ownerRec.legacySingleColGens.isNotEmpty() && migratedLegacyOwned == null)) {
            quarantineUntrustedBackendMetadata(backendDir)
        } else {
            if (!deleteIfExists(manifestFile)) ok = false
            if (!deleteIfExists(ownerFile)) ok = false
        }
        if (backendDir.list()?.isEmpty() == true) {
            backendDir.delete()
        }
    }
    return ok
}

/**
 * Multi-backend fail-closed asset synchronization for `assets/accel/<backend>/` (and legacy
 * `assets/htp/` mapped to `"qnn"`).
 *
 * Guarantees:
 * 1. Serialized via `stagingLock`; rejects symlinks, path separators, newlines, and invalid names.
 * 2. Each backend is isolated under `cacheDir/accel/<backend>/` with its own atomic SHA-256
 *    manifest (`.accel_backend_manifest`), preventing cross-backend filename collisions.
 * 3. Top-level `cacheDir/.accel_staged_manifest` is committed atomically ONLY after every active
 *    backend succeeds; Rust auto-discovery requires this manifest and executes zero `dlopen`/`probe`
 *    without it.
 * 4. Atomic replacement (`Files.move` with `REPLACE_EXISTING`) never pre-deletes old manifests.
 * 5. Legacy `cacheDir` root HTP graphs are pruned safely without touching `.repack`, `.c2wi8`,
 *    or unrelated user `.onnx` files.
 * 6. On ANY failure, invalidates `.accel_staged_manifest` and returns `false` so the caller hands
 *    native init an isolated `cpu_fallback/` directory.
 */
internal fun syncAccelAssets(
    cacheDir: File,
    currentStamp: String,
    backendAssets: Map<String, List<String>>?,
    expectedLength: (backend: String, name: String) -> Long,
    copyAsset: (backend: String, name: String, tmpFile: File) -> Unit,
    logInfo: (String) -> Unit = {},
    logWarn: (String) -> Unit = {},
    expectedDigests: Map<String, Map<String, String>> = emptyMap(),
    invalidManifestBackends: Set<String> = emptySet(),
): Boolean = synchronized(stagingLock) {
    if (!cacheDir.isDirectory || isSymlink(cacheDir)) {
        logWarn("Invalid or symlink cacheDir; failing closed to CPU")
        return@synchronized false
    }

    val topManifest = File(cacheDir, ACCEL_STAGED_MANIFEST_NAME)
    val accelRoot = File(cacheDir, ACCEL_SUBDIR_NAME)

    fun failClosed(reason: String, touchedBackends: Set<String>): Boolean {
        logWarn(reason)
        if (!isSymlink(topManifest)) {
            topManifest.delete()
        }
        val topTmp = File(cacheDir, "$ACCEL_STAGED_MANIFEST_NAME.tmp")
        if (topTmp.exists() && !isSymlink(topTmp)) {
            topTmp.delete()
        }
        for (b in touchedBackends) {
            if (isValidBackendId(b)) {
                val bDir = File(accelRoot, b)
                if (bDir.isDirectory && !isSymlink(bDir)) {
                    val prevBeforeClean = readBackendManifest(File(bDir, ACCEL_BACKEND_MANIFEST_NAME))
                    val knownManaged = buildSet {
                        addAll(LEGACY_MANAGED_HTP_GRAPHS)
                        if (!prevBeforeClean.corrupted) {
                            addAll(prevBeforeClean.entries.keys)
                        }
                        backendAssets?.get(b)?.filter(::isSafeManagedAssetName)?.let(::addAll)
                    }
                    bDir.listFiles()?.forEach { child ->
                        if (child.name.endsWith(STAGE_TMP_SUFFIX) && !isSymlink(child)) {
                            child.delete()
                        }
                    }
                    val okClean = deleteBackendTreeManaged(bDir)
                    if (!okClean) {
                        // Never take ownership of unrelated user files on cleanup failure.
                        val remaining = bDir.listFiles()
                            ?.filter { it.isFile && !isSymlink(it) && it.name in knownManaged }
                            ?.mapNotNull { f ->
                                sha256Hex(f)?.let { sha -> StagedEntry(f.name, f.length().coerceAtLeast(1L), sha) }
                            }
                            .orEmpty()
                        writeBackendManifestAtomic(bDir, INCOMPLETE_STAMP, generationDirName(INCOMPLETE_STAMP), remaining)
                    }
                }
            }
        }
        return false
    }

    if (!pruneLegacyRootHtpFiles(cacheDir, logInfo, logWarn)) {
        return@synchronized failClosed(
            "Failed to prune legacy root HTP files; failing closed to CPU",
            emptySet(),
        )
    }

    // Distinguish enumeration failure (`null`) from legitimate empty map (CPU-only APK).
    if (backendAssets == null) {
        val existingBackends = if (accelRoot.isDirectory && !isSymlink(accelRoot)) {
            accelRoot.list()?.filter(::isValidBackendId)?.toSet().orEmpty()
        } else {
            emptySet()
        }
        return@synchronized failClosed(
            "Accelerator asset enumeration failed; failing closed to CPU",
            existingBackends,
        )
    }

    if (isSymlink(accelRoot)) {
        return@synchronized failClosed(
            "Refusing symlink accel cache directory; failing closed to CPU",
            emptySet(),
        )
    }

    // Validate all requested backend IDs and asset names upfront.
    val normalized = linkedMapOf<String, List<String>>()
    for ((backend, rawFiles) in backendAssets) {
        if (!isValidBackendId(backend)) {
            return@synchronized failClosed(
                "Invalid accelerator backend ID '$backend'; failing closed to CPU",
                normalized.keys,
            )
        }
        val safeFiles = rawFiles.filter(::isSafeManagedAssetName).distinct().sorted()
        if (safeFiles.size != rawFiles.distinct().size) {
            return@synchronized failClosed(
                "Rejected unsafe asset filename(s) for backend '$backend'; failing closed to CPU",
                normalized.keys + backend,
            )
        }
        if (safeFiles.isNotEmpty()) {
            normalized[backend] = safeFiles
        }
    }

    // Prune any previously staged backend directories that are no longer bundled in this APK.
    val existingBackendDirs = if (accelRoot.isDirectory) {
        accelRoot.list()?.filter(::isValidBackendId)?.toSet().orEmpty()
    } else {
        emptySet()
    }
    for (staleBackend in existingBackendDirs - normalized.keys) {
        val staleDir = File(accelRoot, staleBackend)
        if (!deleteBackendTreeManaged(staleDir)) {
            return@synchronized failClosed(
                "Failed to prune obsolete backend directory '$staleBackend'; failing closed to CPU",
                existingBackendDirs,
            )
        }
        logInfo("Pruned obsolete accelerator backend dir: $staleBackend")
    }

    // Pure CPU APK (no active backend assets): revoke top-level manifest strictly (fail closed if
    // symlinked or undeletable!).
    if (normalized.isEmpty()) {
        if (isSymlink(topManifest)) {
            return@synchronized failClosed(
                "Refusing symlink top-level .accel_staged_manifest in CPU-only mode",
                emptySet(),
            )
        }
        if (topManifest.exists() && !topManifest.delete()) {
            return@synchronized failClosed(
                "Failed to revoke stale .accel_staged_manifest in CPU-only mode",
                emptySet(),
            )
        }
        if (accelRoot.isDirectory && !isSymlink(accelRoot) && accelRoot.list()?.isEmpty() == true) {
            accelRoot.delete()
        }
        return@synchronized true
    }

    if (invalidManifestBackends.isNotEmpty()) {
        return@synchronized failClosed(
            "Invalid or incomplete $ACCEL_BUNDLE_MANIFEST_NAME for backend(s) ${invalidManifestBackends.sorted().joinToString()}; failing closed to CPU",
            normalized.keys + invalidManifestBackends,
        )
    }

    if (currentStamp.isEmpty() || currentStamp == INCOMPLETE_STAMP) {
        return@synchronized failClosed(
            "Invalid APK install stamp '$currentStamp'; failing closed to CPU",
            normalized.keys,
        )
    }

    if (!accelRoot.exists() && !accelRoot.mkdirs()) {
        return@synchronized failClosed(
            "Failed to create accel cache root; failing closed to CPU",
            normalized.keys,
        )
    }

    val committedBackends = mutableListOf<String>()

    for ((backend, sortedAssets) in normalized) {
        val backendDir = File(accelRoot, backend)
        if (isSymlink(backendDir)) {
            return@synchronized failClosed(
                "Refusing symlink backend directory '$backend'; failing closed to CPU",
                normalized.keys,
            )
        }
        if (!backendDir.exists() && !backendDir.mkdirs()) {
            return@synchronized failClosed(
                "Failed to create backend directory '$backend'; failing closed to CPU",
                normalized.keys,
            )
        }

        val manifestFile = File(backendDir, ACCEL_BACKEND_MANIFEST_NAME)
        val prev = readBackendManifest(manifestFile)
        val ownerRec = readOwnedGens(backendDir)
        val verifiedLegacySingleCol: Map<String, String>? =
            if (!ownerRec.corrupted && ownerRec.legacySingleColGens.isNotEmpty()) {
                tryMigrateLegacySingleColOwnedGens(backendDir, prev, ownerRec)
            } else {
                null
            }
        if (ownerRec.corrupted || (ownerRec.legacySingleColGens.isNotEmpty() && verifiedLegacySingleCol == null)) {
            // Quarantine BOTH `.accel_owned_gens` AND `.accel_backend_manifest` without deleting
            // ANY directory on disk, and EXCLUDE this backend from `failClosed` tree cleanup so
            // ownership can NEVER be re-inferred from `prev.genDir`!
            quarantineUntrustedBackendMetadata(backendDir)
            return@synchronized failClosed(
                "Corrupted or unverifiable .accel_owned_gens for '$backend'; quarantined metadata, preserving user files and failing closed to CPU",
                normalized.keys - backend,
            )
        }
        val priorOwnedGens = linkedMapOf<String, String>().apply {
            if (verifiedLegacySingleCol != null) {
                putAll(verifiedLegacySingleCol)
            } else if (ownerRec.exists) {
                putAll(ownerRec.gens)
            } else if (verifyIntactManifestGenDir(backendDir, prev)) {
                put(prev.genDir, prev.stamp)
            }
        }
        val activeSet = sortedAssets.toSet()
        val nonManifestSet = sortedAssets.filterTo(linkedSetOf()) { it != ACCEL_BUNDLE_MANIFEST_NAME }
        val isContentStamped = currentStamp.startsWith(CONTENT_STAMP_PREFIX)
        val callerExpectedDigests = expectedDigests[backend]
        if (callerExpectedDigests != null && callerExpectedDigests.keys != activeSet) {
            return@synchronized failClosed(
                "Manifest digest map for '$backend' does not exactly cover active assets; failing closed to CPU",
                normalized.keys,
            )
        }

        // Fast-path cache hit: stamp matches, `prev.genDir` is an owned closed generation dir
        // containing ONLY `activeSet`, and every file's length AND SHA-256 match both the
        // `.accel_backend_manifest` record AND any declared `accel_bundle_manifest.json` digest!
        val stampMatches =
            !prev.corrupted &&
                !prev.legacyFlat &&
                prev.stamp == currentStamp &&
                GEN_DIR_REGEX.matches(prev.genDir) &&
                priorOwnedGens.containsKey(prev.genDir)
        if (stampMatches && prev.entries.keys == activeSet) {
            val existingGenDir = File(backendDir, prev.genDir)
            if (existingGenDir.isDirectory && !isSymlink(existingGenDir)) {
                val actualNames = existingGenDir.list()?.toSet()
                val cacheExpectedDigests: Map<String, String>? = when {
                    callerExpectedDigests != null -> callerExpectedDigests
                    isContentStamped -> {
                        val onDiskManifest = File(existingGenDir, ACCEL_BUNDLE_MANIFEST_NAME)
                        val rawBytes = if (onDiskManifest.isFile && !isSymlink(onDiskManifest)) {
                            try {
                                onDiskManifest.inputStream().use { readBoundedBytes(it, MAX_BUNDLE_MANIFEST_BYTES) }
                            } catch (_: IOException) {
                                null
                            }
                        } else {
                            null
                        }
                        if (rawBytes != null) {
                            parseExactBundleManifestDigests(backend, nonManifestSet, rawBytes)?.let { parsed ->
                                LinkedHashMap<String, String>(parsed.size + 1).apply {
                                    putAll(parsed)
                                    put(ACCEL_BUNDLE_MANIFEST_NAME, sha256HexBytes(rawBytes))
                                }
                            }
                        } else {
                            null
                        }
                    }
                    else -> null
                }
                val manifestConstraintOk = !isContentStamped || cacheExpectedDigests != null
                val allVerified = manifestConstraintOk && actualNames == activeSet && sortedAssets.all { name ->
                    val dst = File(existingGenDir, name)
                    val rec = prev.entries[name] ?: return@all false
                    val declaredSha = cacheExpectedDigests?.get(name)
                    if (declaredSha != null && rec.sha256 != declaredSha) {
                        return@all false
                    }
                    val expLen = expectedLength(backend, name)
                    val actualSha = if (
                        dst.isFile &&
                        !isSymlink(dst) &&
                        dst.length() == rec.bytes &&
                        (expLen <= 0L || dst.length() == expLen)
                    ) {
                        sha256Hex(dst)
                    } else {
                        null
                    }
                    actualSha != null &&
                        actualSha == rec.sha256 &&
                        (declaredSha == null || actualSha == declaredSha)
                }
                if (allVerified) {
                    committedBackends.add(backend)
                    continue
                }
            }
        }

        // Select a non-colliding managed generation directory; if an unowned/orphan directory
        // already occupies `generationDirName(currentStamp)`, preserve it untouched and allocate
        // the next deterministic slot (`currentStamp#1`, ...) so recovery never wedges on CPU!
        val selected = selectManagedGenDir(backendDir, currentStamp, priorOwnedGens)
            ?: return@synchronized failClosed(
                "Unable to allocate non-colliding generation directory for '$backend'; failing closed to CPU",
                normalized.keys - backend,
            )
        val (genName, genKey) = selected
        val genDir = File(backendDir, genName)

        // Record stamp-bound generation ownership + INCOMPLETE manifest BEFORE creating/mutating `genDir`.
        val updatedOwnedGens = LinkedHashMap(priorOwnedGens).apply { put(genName, genKey) }
        if (!writeOwnedGensAtomic(backendDir, updatedOwnedGens)) {
            return@synchronized failClosed(
                "Failed to record generation ownership for '$backend'; failing closed to CPU",
                normalized.keys,
            )
        }
        if (!writeBackendManifestAtomic(backendDir, INCOMPLETE_STAMP, genName, emptyList())) {
            return@synchronized failClosed(
                "Failed to write INCOMPLETE backend manifest for '$backend'; failing closed to CPU",
                normalized.keys,
            )
        }

        // Stage into a clean generation-isolated directory so revoked/stale files or unknown user
        // files outside `gen_<hash>` can NEVER shadow or leak into the active generation!
        if (genDir.exists() && !deleteManagedGenDir(genDir)) {
            return@synchronized failClosed(
                "Failed to reset generation directory $backend/$genName; failing closed to CPU",
                normalized.keys,
            )
        }
        try {
            Files.createDirectory(genDir.toPath())
        } catch (e: IOException) {
            return@synchronized failClosed(
                "Failed to create generation directory $backend/$genName (${e.message}); failing closed to CPU",
                normalized.keys,
            )
        }

        // Phase 1: Stage every asset into a temp file inside `genDir` + compute verified SHA-256.
        val staged = mutableListOf<Pair<StagedEntry, File>>()
        for (name in sortedAssets) {
            val tmp = File(genDir, "$name$STAGE_TMP_SUFFIX")
            try {
                if (isSymlink(tmp)) {
                    throw IOException("temp path is a symlink: ${tmp.name}")
                }
                if (!deleteIfExists(tmp)) {
                    throw IOException("cannot remove stale temp file ${tmp.name}")
                }
                copyAsset(backend, name, tmp)
                if (!tmp.isFile || isSymlink(tmp) || tmp.length() <= 0L) {
                    throw IOException("staged asset $backend/$name is empty or invalid")
                }
                val expLen = expectedLength(backend, name)
                if (expLen > 0L && tmp.length() != expLen) {
                    throw IOException("staged asset $backend/$name length ${tmp.length()} != expected $expLen")
                }
                val sha = sha256Hex(tmp)
                    ?: throw IOException("failed to compute SHA-256 for $backend/$name")
                val declaredSha = callerExpectedDigests?.get(name)
                if (declaredSha != null && sha != declaredSha) {
                    throw IOException(
                        "staged asset $backend/$name SHA-256 mismatch: actual=$sha expected=$declaredSha",
                    )
                }
                staged.add(StagedEntry(name, tmp.length(), sha) to tmp)
            } catch (e: Exception) {
                return@synchronized failClosed(
                    "Failed to stage $backend/$name (${e.message}); failing closed to CPU",
                    normalized.keys,
                )
            }
        }

        // Phase 1.5: When content-stamped without explicit callerExpectedDigests, parse the staged
        // `accel_bundle_manifest.json` temp file and verify every staged file's SHA-256 BEFORE publish.
        if (callerExpectedDigests == null && isContentStamped) {
            val manifestPair = staged.firstOrNull { it.first.name == ACCEL_BUNDLE_MANIFEST_NAME }
                ?: return@synchronized failClosed(
                    "Content-stamped backend '$backend' missing staged $ACCEL_BUNDLE_MANIFEST_NAME; failing closed to CPU",
                    normalized.keys,
                )
            val rawManifestBytes = try {
                manifestPair.second.inputStream().use { readBoundedBytes(it, MAX_BUNDLE_MANIFEST_BYTES) }
            } catch (_: IOException) {
                null
            }
            val parsedDigests = if (rawManifestBytes != null) {
                parseExactBundleManifestDigests(backend, nonManifestSet, rawManifestBytes)
            } else {
                null
            } ?: return@synchronized failClosed(
                "Staged $ACCEL_BUNDLE_MANIFEST_NAME for '$backend' failed exact two-way validation; failing closed to CPU",
                normalized.keys,
            )
            for ((entry, _) in staged) {
                if (entry.name == ACCEL_BUNDLE_MANIFEST_NAME) continue
                val expectedSha = parsedDigests[entry.name]
                if (expectedSha == null || entry.sha256 != expectedSha) {
                    return@synchronized failClosed(
                        "Staged asset $backend/${entry.name} SHA-256 ${entry.sha256} != manifest $expectedSha; failing closed to CPU",
                        normalized.keys,
                    )
                }
            }
        }

        // Phase 2: Atomically publish each destination file inside `genDir`.
        for ((entry, tmp) in staged) {
            val dst = File(genDir, entry.name)
            if (!atomicReplace(tmp, dst)) {
                tmp.delete()
                return@synchronized failClosed(
                    "Failed to publish staged asset $backend/$genName/${entry.name}; failing closed to CPU",
                    normalized.keys,
                )
            }
            logInfo("Staged accel asset: ${dst.absolutePath} (${entry.bytes} bytes)")
        }

        // Phase 3: Commit verified per-backend manifest pointing strictly to `genDir`.
        if (!writeBackendManifestAtomic(backendDir, currentStamp, genName, staged.map { it.first })) {
            return@synchronized failClosed(
                "Failed to commit backend manifest for '$backend'; failing closed to CPU",
                normalized.keys,
            )
        }

        // Phase 4: Prune ONLY previously Bellbird-owned obsolete `gen_*` dirs (and intact legacyFlat
        // root entries ONLY when no `.accel_owned_gens` existed AND exact length+SHA-256 match!),
        // strictly preserving user files and unowned dirs!
        for (oldGen in priorOwnedGens.keys - genName) {
            val oldDir = File(backendDir, oldGen)
            if (oldDir.isDirectory && !isSymlink(oldDir)) {
                deleteManagedGenDir(oldDir)
            }
        }
        writeOwnedGensAtomic(backendDir, mapOf(genName to genKey))
        if (!ownerRec.exists && !prev.corrupted && prev.legacyFlat) {
            for ((legacyName, legacyEntry) in prev.entries) {
                val legacyFile = File(backendDir, legacyName)
                if (matchesVerifiedEntry(legacyFile, legacyEntry)) {
                    legacyFile.delete()
                }
            }
        }
        committedBackends.add(backend)
    }

    // Commit top-level manifest atomically LAST so Rust sees an all-or-nothing consistent view.
    if (!writeTopLevelManifestAtomic(cacheDir, currentStamp, committedBackends)) {
        return@synchronized failClosed(
            "Failed to commit top-level .accel_staged_manifest; failing closed to CPU",
            normalized.keys,
        )
    }
    true
}

/**
 * Legacy single-backend QNN HTP synchronization wrapper delegating to [syncAccelAssets].
 */
internal fun syncHtpAssets(
    cacheDir: File,
    currentStamp: String,
    htpAssets: List<String>?,
    expectedLength: (String) -> Long,
    copyAsset: (String, File) -> Unit,
    logInfo: (String) -> Unit = {},
    logWarn: (String) -> Unit = {},
): Boolean {
    val map = htpAssets?.let { if (it.isEmpty()) emptyMap() else mapOf("qnn" to it) }
    return syncAccelAssets(
        cacheDir = cacheDir,
        currentStamp = currentStamp,
        backendAssets = map,
        expectedLength = { _, name -> expectedLength(name) },
        copyAsset = { _, name, tmp -> copyAsset(name, tmp) },
        logInfo = logInfo,
        logWarn = logWarn,
    )
}

/**
 * Resolve the cache directory to hand to native initialization after running fail-closed accel sync.
 * When staging or cleanup fails, returns a clean `cpu_fallback` subdirectory with ZERO
 * `.accel_staged_manifest` so native init executes zero `dlopen`/`probe`.
 */
internal fun resolveEffectiveCacheDir(baseCacheDir: File, syncOk: Boolean): File {
    if (!baseCacheDir.isDirectory || isSymlink(baseCacheDir)) {
        throw IOException("Refusing invalid or symlink base cache directory")
    }
    if (syncOk) return baseCacheDir
    val fallback = File(baseCacheDir, CPU_FALLBACK_CACHE_DIR)
    if (isSymlink(fallback)) {
        throw IOException("Refusing symlink cpu_fallback cache directory")
    }
    if (!fallback.exists()) {
        try {
            Files.createDirectory(fallback.toPath())
        } catch (e: IOException) {
            throw IOException("Failed to create safe cpu_fallback directory: ${e.message}", e)
        }
    }
    if (isSymlink(fallback) || !fallback.isDirectory) {
        throw IOException("cpu_fallback path is not a safe regular directory")
    }
    val fbManifest = File(fallback, ACCEL_STAGED_MANIFEST_NAME)
    if (isSymlink(fbManifest)) {
        throw IOException("Refusing symlink manifest inside cpu_fallback")
    }
    if (fbManifest.exists() && !fbManifest.delete()) {
        throw IOException("Failed to remove stale manifest inside cpu_fallback")
    }
    return fallback
}
