package io.bellbird.tts

import android.content.Context
import android.content.Intent
import android.content.pm.PackageInfo
import android.content.pm.PackageManager
import android.content.pm.ResolveInfo
import android.content.res.AssetManager
import android.os.Build
import android.util.Log
import java.security.MessageDigest

const val ACTION_MODEL_PACK = "io.bellbird.tts.action.MODEL_PACK"
const val MODEL_PACK_PACKAGE_PREFIX = "io.bellbird.pack."

private const val MAX_MODEL_PACK_PACKAGE_LENGTH = 128
private const val TAG_COMPANION_PACK = "BellbirdCompanionPack"
private val MODEL_PACK_SEGMENT_REGEX = Regex("^[a-z0-9_]+$")
private val PACK_SHA256_HEX_REGEX = Regex("^[0-9a-f]{64}$")

/**
 * Validates that [pkg] is a strictly well-formed Bellbird Companion Model Pack package name:
 * - Starts with [MODEL_PACK_PACKAGE_PREFIX] (`io.bellbird.pack.`) with a non-empty suffix.
 * - Length `<= 128` characters.
 * - Suffix consists solely of dot-separated ASCII lowercase/digits/underscore segments (no `..`,
 *   no empty segments, no uppercase, no path separators or whitespace).
 */
internal fun isValidModelPackPackageName(pkg: String): Boolean {
    if (pkg.length > MAX_MODEL_PACK_PACKAGE_LENGTH || !pkg.startsWith(MODEL_PACK_PACKAGE_PREFIX)) {
        return false
    }
    val suffix = pkg.removePrefix(MODEL_PACK_PACKAGE_PREFIX)
    if (suffix.isEmpty() || suffix.contains("..")) {
        return false
    }
    val segments = suffix.split('.')
    if (segments.isEmpty()) {
        return false
    }
    return segments.all { seg -> seg.isNotEmpty() && MODEL_PACK_SEGMENT_REGEX.matches(seg) }
}

internal data class SignatureDigestSet(
    val sha256Digests: Set<String>,
    val hasMultipleSigners: Boolean,
)

/**
 * Hard security invariant for Companion Model Pack trust:
 * - Both host and candidate MUST be single-signer APKs (`!hasMultipleSigners`, exact size 1).
 * - The single SHA-256 certificate digest MUST be a valid 64-char lowercase hex string and match
 *   identically between host and candidate.
 */
internal fun isTrustedSameSignature(
    host: SignatureDigestSet,
    candidate: SignatureDigestSet,
): Boolean {
    if (host.hasMultipleSigners || candidate.hasMultipleSigners) {
        return false
    }
    if (host.sha256Digests.size != 1 || candidate.sha256Digests.size != 1) {
        return false
    }
    val hostDigest = host.sha256Digests.first()
    val candidateDigest = candidate.sha256Digests.first()
    return PACK_SHA256_HEX_REGEX.matches(hostDigest) && hostDigest == candidateDigest
}

internal data class PackageIdentitySnapshot(
    val packageName: String,
    val versionCode: Long,
    val lastUpdateTime: Long,
    val uid: Int,
    val sourceDir: String,
    val signatures: SignatureDigestSet,
)

/**
 * Re-verification guard closing the TOCTOU window between pre-open `getPackageInfo` and
 * `createPackageContext(pkg, 0)`: signer digest, `sourceDir`, `uid`, `versionCode`, and
 * `lastUpdateTime` MUST all remain identical after opening the package context.
 */
internal fun matchesVerifiedPackageIdentity(
    hostSignatures: SignatureDigestSet,
    expected: PackageIdentitySnapshot,
    actual: PackageIdentitySnapshot,
    openedSourceDir: String? = actual.sourceDir,
    openedUid: Int? = actual.uid,
): Boolean {
    return expected.packageName == actual.packageName &&
        expected.versionCode == actual.versionCode &&
        expected.lastUpdateTime == actual.lastUpdateTime &&
        expected.uid >= 0 &&
        expected.uid == actual.uid &&
        expected.sourceDir.isNotEmpty() &&
        expected.sourceDir == actual.sourceDir &&
        (openedSourceDir == null || openedSourceDir == actual.sourceDir) &&
        (openedUid == null || openedUid == actual.uid) &&
        isTrustedSameSignature(hostSignatures, expected.signatures) &&
        isTrustedSameSignature(hostSignatures, actual.signatures)
}

internal data class CompanionPackCandidate(
    val packageName: String,
    val versionCode: Long,
    val lastUpdateTime: Long,
    val signatures: SignatureDigestSet,
    val identity: PackageIdentitySnapshot? = null,
)

/**
 * Filter candidate companion packs to valid `io.bellbird.pack.*` package names signed by the exact
 * same single signing certificate as the host, deduplicate by [CompanionPackCandidate.packageName],
 * and order deterministically by `versionCode DESC, lastUpdateTime DESC, packageName ASC`.
 */
internal fun selectOrderedTrustedPacks(
    hostSignatures: SignatureDigestSet,
    candidates: List<CompanionPackCandidate>,
): List<CompanionPackCandidate> {
    return candidates
        .asSequence()
        .filter { isValidModelPackPackageName(it.packageName) }
        .filter { isTrustedSameSignature(hostSignatures, it.signatures) }
        .sortedWith(
            compareByDescending<CompanionPackCandidate> { it.versionCode }
                .thenByDescending { it.lastUpdateTime }
                .thenBy { it.packageName },
        )
        .distinctBy { it.packageName }
        .toList()
}

internal enum class ModelSourceTier {
    LOCAL_APK,
    COMPANION_PACK,
    PRIVATE_FILES_DIR,
    EXTERNAL_FILES_DIR,
}

/**
 * Self-contained model source coupling a source's `.qtts` models strictly to THAT source's own
 * assets (`accel/`, `voices/`). Filesystem sources set [allowsSourceAccel] to `false` so they
 * ALWAYS stage an empty accelerator map (pruning stale caches and never inheriting companion graphs).
 */
internal data class ModelSourceBundle<P>(
    val tier: ModelSourceTier,
    val sourceLabel: String,
    val modelNames: List<String>,
    val allowsSourceAccel: Boolean,
    val payload: P,
    val sourceKey: String = "",
)

internal data class ModelInitOutcome<P>(
    val source: ModelSourceBundle<P>,
    val modelName: String,
)

/**
 * Production per-source builder establishing strict source order:
 * 1. Local APK (its own `.qtts` + its own `accel/` + `voices/`)
 * 2. Each trusted same-signature Companion Model Pack in deterministic order (each strictly paired
 *    with THAT pack's own `.qtts` + THAT pack's own `accel/` + `voices/`)
 * 3. App-private `filesDir/models` and `getExternalFilesDir("models")` (each paired strictly with
 *    EMPTY accelerator assets)
 */
internal fun <P> buildOrderedModelSources(
    localApk: ModelSourceBundle<P>?,
    trustedPacks: List<ModelSourceBundle<P>>,
    privateFilesDir: ModelSourceBundle<P>?,
    externalFilesDir: ModelSourceBundle<P>?,
    privateBbpacks: List<ModelSourceBundle<P>> = emptyList(),
): List<ModelSourceBundle<P>> = buildList {
    if (localApk != null && localApk.modelNames.isNotEmpty()) {
        add(localApk)
    }
    for (pack in trustedPacks) {
        if (pack.modelNames.isNotEmpty()) {
            add(pack)
        }
    }
    for (bbpack in privateBbpacks) {
        if (bbpack.modelNames.isNotEmpty()) {
            add(bbpack)
        }
    }
    if (privateFilesDir != null && privateFilesDir.modelNames.isNotEmpty()) {
        add(privateFilesDir)
    }
    if (externalFilesDir != null && externalFilesDir.modelNames.isNotEmpty()) {
        add(externalFilesDir)
    }
}

/**
 * Reorder [sources] so a previously successful source snapshot ([lastWinnerKey]) is tried first
 * within its [ModelSourceTier], preventing warm cache eviction and redundant staging churn when
 * an incompatible higher-version companion pack is installed alongside a working pack.
 *
 * Security & tier invariants:
 * - Never promotes a lower-priority tier (e.g. `COMPANION_PACK`) ahead of a higher-priority tier
 *   (e.g. `LOCAL_APK` when upgrading from Core to All-in-One).
 * - If the previously winning pack was uninstalled or updated (versionCode / lastUpdateTime changed),
 *   its [ModelSourceBundle.sourceKey] no longer matches and standard deterministic order applies.
 */
internal fun <P> prioritizeLastWinner(
    sources: List<ModelSourceBundle<P>>,
    lastWinnerKey: String?,
): List<ModelSourceBundle<P>> {
    if (lastWinnerKey.isNullOrBlank() || sources.size <= 1) return sources
    val winnerIdx = sources.indexOfFirst { it.sourceKey.isNotEmpty() && it.sourceKey == lastWinnerKey }
    if (winnerIdx < 0) return sources
    val winnerTier = sources[winnerIdx].tier
    val tierStart = sources.indexOfFirst { it.tier == winnerTier }
    if (tierStart < 0 || winnerIdx <= tierStart) return sources
    val reordered = ArrayList<ModelSourceBundle<P>>(sources.size)
    for (i in 0 until tierStart) {
        reordered.add(sources[i])
    }
    reordered.add(sources[winnerIdx])
    for (i in tierStart until sources.size) {
        if (i != winnerIdx) {
            reordered.add(sources[i])
        }
    }
    return reordered
}

/**
 * When the user explicitly selected an installed local `.qtts` model in app-private storage,
 * try that `PRIVATE_FILES_DIR` source first while keeping all remaining verified sources as
 * ordered fallbacks.
 */
internal fun <P> prioritizeExplicitLocalModel(
    sources: List<ModelSourceBundle<P>>,
    preferredLocalModel: String?,
): List<ModelSourceBundle<P>> {
    val wanted = preferredLocalModel?.trim().orEmpty()
    if (wanted.isEmpty() || sources.size <= 1) return sources
    val idx = when {
        '/' in wanted -> {
            val wantedPackId = wanted.substringBefore('/')
            val wantedModelFile = wanted.substringAfter('/')
            sources.indexOfFirst { source ->
                source.tier == ModelSourceTier.PRIVATE_FILES_DIR &&
                    source.sourceKey.startsWith("bbpack:$wantedPackId:") &&
                    source.modelNames.contains(wantedModelFile)
            }
        }
        isQttsFilename(wanted) -> {
            // Bare local `.qtts` preference MUST match only bare file sources, never a `.bbpack`
            // whose internal `modelFile` happens to share the same filename.
            sources.indexOfFirst { source ->
                source.tier == ModelSourceTier.PRIVATE_FILES_DIR &&
                    !source.sourceKey.startsWith("bbpack:") &&
                    source.modelNames.contains(wanted)
            }
        }
        else -> {
            sources.indexOfFirst { source ->
                source.tier == ModelSourceTier.PRIVATE_FILES_DIR &&
                    source.sourceKey.startsWith("bbpack:$wanted:")
            }
        }
    }
    if (idx <= 0) return sources
    val reordered = ArrayList<ModelSourceBundle<P>>(sources.size)
    reordered.add(sources[idx])
    for (i in sources.indices) {
        if (i != idx) reordered.add(sources[i])
    }
    return reordered
}

/**
 * Production per-source model initialization coordinator called directly by
 * `EngineBridge.ensureInitialized`.
 *
 * Guarantees strict model + accelerator coupling and deferred anchor seeding:
 * - Immediately before attempting any `.qtts` from a source, calls [prepareSource] to stage ONLY
 *   that source's own accelerator assets (or an empty map for filesystem sources).
 * - If every `.qtts` in a source fails to open/init (e.g., a higher-version v81 slim companion pack
 *   on a v79 device, or a broken pack A), advances cleanly to the next source and re-stages THAT
 *   next source's own accelerator assets before trying its `.qtts`.
 * - Calls [onModelOpened] ONLY after a candidate's [openModel] succeeds, so failed candidates NEVER
 *   seed built-in voice anchors or overwrite the last-winner hint.
 * - If [prepareSource] returns `null` (unsafe/symlink cacheDir), aborts fail-closed immediately.
 */
internal fun <P> tryInitializeOrderedModelSources(
    sources: List<ModelSourceBundle<P>>,
    prepareSource: (source: ModelSourceBundle<P>) -> String?,
    openModel: (source: ModelSourceBundle<P>, modelName: String, cacheDir: String) -> String?,
    onFirstError: (String) -> Unit = {},
    onModelOpened: (source: ModelSourceBundle<P>, modelName: String) -> Unit = { _, _ -> },
    wrapSource: (source: ModelSourceBundle<P>, block: () -> ModelInitOutcome<P>?) -> ModelInitOutcome<P>? = { _, block -> block() },
): ModelInitOutcome<P>? {
    var hasRecordedError = false
    fun recordError(err: String) {
        if (!hasRecordedError) {
            hasRecordedError = true
            onFirstError(err)
        }
    }

    for (source in sources) {
        if (source.modelNames.isEmpty()) continue
        var abortFailClosed = false
        val outcome = wrapSource(source) {
            val cacheDir = prepareSource(source)
            if (cacheDir == null) {
                recordError("加速插件缓存目录校验失败，已安全中止初始化，请清理应用缓存后重试")
                abortFailClosed = true
                return@wrapSource null
            }
            for (modelName in source.modelNames) {
                val err = openModel(source, modelName, cacheDir)
                if (err == null) {
                    onModelOpened(source, modelName)
                    return@wrapSource ModelInitOutcome(source, modelName)
                }
                recordError(err)
            }
            null
        }
        if (abortFailClosed) return null
        if (outcome != null) return outcome
    }
    return null
}

/**
 * Resolved trusted companion model pack whose read-only [assets] are backed by [packageContext]
 * (`createPackageContext(packageName, 0)` — zero code execution, zero staging copy).
 */
internal data class TrustedModelPack(
    val packageName: String,
    val versionCode: Long,
    val lastUpdateTime: Long,
    val packageContext: Context,
) {
    val assets: AssetManager get() = packageContext.assets
}

private fun sha256CertHex(certBytes: ByteArray): String {
    val md = MessageDigest.getInstance("SHA-256")
    return md.digest(certBytes).joinToString("") { "%02x".format(it) }
}

private fun extractSignatureDigestSet(pkgInfo: PackageInfo): SignatureDigestSet {
    val signingInfo = pkgInfo.signingInfo ?: return SignatureDigestSet(emptySet(), hasMultipleSigners = false)
    val hasMultiple = signingInfo.hasMultipleSigners()
    val signers = signingInfo.apkContentsSigners
    if (signers.isNullOrEmpty()) {
        return SignatureDigestSet(emptySet(), hasMultipleSigners = hasMultiple)
    }
    val digests = signers.map { sha256CertHex(it.toByteArray()) }.toSet()
    return SignatureDigestSet(sha256Digests = digests, hasMultipleSigners = hasMultiple)
}

private fun extractPackageIdentitySnapshot(pkgInfo: PackageInfo): PackageIdentitySnapshot {
    val appInfo = pkgInfo.applicationInfo
    return PackageIdentitySnapshot(
        packageName = pkgInfo.packageName,
        versionCode = pkgInfo.longVersionCode,
        lastUpdateTime = pkgInfo.lastUpdateTime,
        uid = appInfo?.uid ?: -1,
        sourceDir = appInfo?.sourceDir ?: "",
        signatures = extractSignatureDigestSet(pkgInfo),
    )
}

@Suppress("DEPRECATION")
private fun getPackageInfoWithSigningCerts(pm: PackageManager, pkg: String): PackageInfo? {
    return try {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            pm.getPackageInfo(
                pkg,
                PackageManager.PackageInfoFlags.of(PackageManager.GET_SIGNING_CERTIFICATES.toLong()),
            )
        } else {
            pm.getPackageInfo(pkg, PackageManager.GET_SIGNING_CERTIFICATES)
        }
    } catch (_: Exception) {
        null
    }
}

@Suppress("DEPRECATION")
private fun queryModelPackServices(pm: PackageManager): List<ResolveInfo>? {
    val intent = Intent(ACTION_MODEL_PACK)
    return try {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            pm.queryIntentServices(
                intent,
                PackageManager.ResolveInfoFlags.of(PackageManager.MATCH_DISABLED_COMPONENTS.toLong()),
            )
        } else {
            pm.queryIntentServices(intent, PackageManager.MATCH_DISABLED_COMPONENTS)
        }
    } catch (e: Exception) {
        Log.w(TAG_COMPANION_PACK, "Failed to query companion model packs: ${e.message}")
        null
    }
}

/**
 * Discover installed Companion Model Pack APKs (`io.bellbird.pack.*`) exposing the disabled marker
 * service [ACTION_MODEL_PACK], verify exact single-signer SHA-256 match against the host APK, open
 * read-only [AssetManager] handles via `createPackageContext(pkg, 0)`, and re-verify signer,
 * `sourceDir`, `uid`, `versionCode`, and `lastUpdateTime` immediately post-open.
 */
internal fun discoverTrustedModelPacks(
    context: Context,
    onDiscovery: (PackState, Boolean) -> Unit = { _, _ -> },
): List<TrustedModelPack> {
    val appCtx = context.applicationContext
    val pm = appCtx.packageManager
    val hostPkgInfo = getPackageInfoWithSigningCerts(pm, appCtx.packageName) ?: run {
        Log.w(TAG_COMPANION_PACK, "Unable to read host signing certificates; skipping companion pack discovery")
        return emptyList()
    }
    val hostSigs = extractSignatureDigestSet(hostPkgInfo)
    if (hostSigs.hasMultipleSigners || hostSigs.sha256Digests.size != 1) {
        Log.w(TAG_COMPANION_PACK, "Host APK does not have a single verified signer; skipping companion pack discovery")
        return emptyList()
    }

    val resolved = queryModelPackServices(pm) ?: return emptyList()
    var signatureRejected = false

    val candidatePkgs = resolved
        .mapNotNull { it.serviceInfo?.packageName }
        .distinct()
        .filter(::isValidModelPackPackageName)

    val candidates = mutableListOf<CompanionPackCandidate>()
    for (pkg in candidatePkgs) {
        val pkgInfo = getPackageInfoWithSigningCerts(pm, pkg) ?: continue
        val preSnapshot = extractPackageIdentitySnapshot(pkgInfo)
        val candidate = CompanionPackCandidate(
            packageName = pkg,
            versionCode = preSnapshot.versionCode,
            lastUpdateTime = preSnapshot.lastUpdateTime,
            signatures = preSnapshot.signatures,
            identity = preSnapshot,
        )
        if (!isTrustedSameSignature(hostSigs, preSnapshot.signatures)) {
            signatureRejected = true
            Log.w(TAG_COMPANION_PACK, "Rejected untrusted companion model pack (signature mismatch): $pkg")
            continue
        }
        candidates.add(candidate)
    }

    val ordered = selectOrderedTrustedPacks(hostSigs, candidates)
    val result = mutableListOf<TrustedModelPack>()
    for (cand in ordered) {
        val preSnapshot = cand.identity ?: continue
        try {
            val packCtx = appCtx.createPackageContext(cand.packageName, 0)
            // Post-open identity re-verification: confirm package did not swap/update between
            // pre-verification and `createPackageContext`.
            val postPkgInfo = getPackageInfoWithSigningCerts(pm, cand.packageName)
            if (postPkgInfo == null) {
                Log.w(TAG_COMPANION_PACK, "Discarding companion pack ${cand.packageName}: vanished post-open")
                continue
            }
            val postSnapshot = extractPackageIdentitySnapshot(postPkgInfo)
            val openedAppInfo = packCtx.applicationInfo
            if (!matchesVerifiedPackageIdentity(
                    hostSignatures = hostSigs,
                    expected = preSnapshot,
                    actual = postSnapshot,
                    openedSourceDir = openedAppInfo?.sourceDir ?: "",
                    openedUid = openedAppInfo?.uid ?: -1,
                )
            ) {
                Log.w(
                    TAG_COMPANION_PACK,
                    "Discarding companion pack ${cand.packageName}: post-open identity/signature mismatch",
                )
                continue
            }
            result.add(
                TrustedModelPack(
                    packageName = cand.packageName,
                    versionCode = postSnapshot.versionCode,
                    lastUpdateTime = postSnapshot.lastUpdateTime,
                    packageContext = packCtx,
                ),
            )
            Log.i(
                TAG_COMPANION_PACK,
                "Discovered trusted companion model pack: ${cand.packageName} (versionCode=${postSnapshot.versionCode})",
            )
        } catch (e: Exception) {
            Log.w(TAG_COMPANION_PACK, "Failed to open companion model pack ${cand.packageName}: ${e.message}")
        }
    }
    val state = when {
        result.isNotEmpty() -> PackState.VERIFIED
        candidatePkgs.isEmpty() -> PackState.NONE
        else -> PackState.UNVERIFIED
    }
    onDiscovery(state, signatureRejected)
    return result
}
