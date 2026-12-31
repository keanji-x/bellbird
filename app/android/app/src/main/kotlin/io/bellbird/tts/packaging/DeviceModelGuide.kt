package io.bellbird.tts.packaging

import android.content.Context
import android.os.Build
import io.bellbird.tts.BuildConfig
import io.bellbird.tts.EngineBridge
import java.io.File
import java.util.Locale

const val MODEL_GUIDE_BASE_URL = "https://keanji-x.github.io/bellbird/download.html"
const val MODEL_GUIDE_OTHER_URL = "$MODEL_GUIDE_BASE_URL?chip=other"
const val DETECT_APK_FILENAME = "Bellbird-Detect.apk"

const val CHIP_SUPPORT_SUPPORTED = "supported"
const val CHIP_SUPPORT_UNSUPPORTED = "unsupported"
const val CHIP_SUPPORT_NEEDS_ADAPTATION = "needs_adaptation"

const val UNSUPPORTED_REASON_V69_NO_W4A16 = "v69_no_w4a16"
const val UNSUPPORTED_REASON_MEDIATEK_NPU_CLOSED = "mediatek_npu_closed"
const val UNSUPPORTED_REASON_NON_QUALCOMM_NPU = "non_qualcomm_npu"

private val LEGACY_PRE_V73_QCOM_CODES = setOf("SM8350", "SM8250", "SM8150")

/**
 * Read-only hardware identity & model target info returned to Flutter. Pure resolution logic lives
 * in [resolveDeviceModelGuideInfo] for deterministic JVM unit testing.
 */
data class DeviceModelGuideInfo(
    val socModel: String,
    val hardware: String,
    val board: String,
    val displaySocCode: String,
    val chipNameZh: String,
    val chipNameEn: String,
    val vendor: String = "",
    val targetTag: String,
    val hexagonArch: String,
    val nativeFp16: String = "unknown",
    val physicalVtcmMb: Int = 0,
    val supportTier: String,
    val chipSupportState: String = CHIP_SUPPORT_NEEDS_ADAPTATION,
    val unsupportedReason: String = "",
    val recommendedPackFilename: String,
    val downloadUrl: String,
    val installedPackCount: Int = 0,
    val engineReady: Boolean = false,
    val appVersionCode: Long = 0L,
    val litertPluginBundled: Boolean = false,
    val canonicalSocCode: String = "",
) {
    fun toMap(): Map<String, Any> = mapOf(
        "socModel" to socModel,
        "hardware" to hardware,
        "board" to board,
        "displaySocCode" to displaySocCode,
        "chipNameZh" to chipNameZh,
        "chipNameEn" to chipNameEn,
        "vendor" to vendor,
        "targetTag" to targetTag,
        "hexagonArch" to hexagonArch,
        "nativeFp16" to nativeFp16,
        "physicalVtcmMb" to physicalVtcmMb,
        "supportTier" to supportTier,
        "chipSupportState" to chipSupportState,
        "unsupportedReason" to unsupportedReason,
        "recommendedPackFilename" to recommendedPackFilename,
        "downloadUrl" to downloadUrl,
        "installedPackCount" to installedPackCount,
        "engineReady" to engineReady,
        "appVersionCode" to appVersionCode,
        "litertPluginBundled" to litertPluginBundled,
    )
}

internal data class SocGuideSpec(
    val canonicalCode: String,
    val vendor: String,
    val modelPrefixes: List<String>,
    val socIds: Map<Int, String>,
    val chipNameZh: String,
    val chipNameEn: String,
    val targetTag: String,
    val hexagonArch: String,
    val nativeFp16: String,
    val physicalVtcmMb: Int,
    val supportTier: String,
    val recommendedPackFilename: String = "",
    val chipQueryParam: String = "other",
) {
    val downloadUrl: String
        get() = "$MODEL_GUIDE_BASE_URL?chip=$chipQueryParam"
}

/**
 * Local Chinese marketing-name overrides keyed by canonical SoC code.
 * Unlisted entries automatically fall back to [SocRegistrySeed.marketingName].
 */
private val SOC_CHIP_NAME_ZH_OVERRIDES: Map<String, String> = mapOf(
    "SM8975" to "骁龙 8 至尊版 Extreme Gen 6",
    "SM8950" to "骁龙 8 至尊版 Gen 6",
    "SM8850" to "骁龙 8 至尊版 Gen 5",
    "SM8750" to "骁龙 8 至尊版",
    "SM8650" to "骁龙 8 Gen 3",
    "SM8550" to "骁龙 8 Gen 2",
    "SM8475" to "骁龙 8+ Gen 1",
    "SM8450" to "骁龙 8 Gen 1",
    "SM8635" to "骁龙 8s Gen 3",
    "SM8735" to "骁龙 8s Gen 4",
    "SM7675" to "骁龙 7+ Gen 3",
    "SM7475" to "骁龙 7+ Gen 2",
    "SM7550" to "骁龙 7 Gen 3",
    "SM7635" to "骁龙 7s Gen 3",
    "SM7450" to "骁龙 7 Gen 1",
    "MT6991" to "天玑 9400+",
)

/**
 * Display labels for specific numeric `soc_id` variants whose marketing code differs
 * from [SocRegistrySeed.canonicalCode]. Unlisted IDs fall back to `canonicalCode`.
 */
private val SOC_VARIANT_ID_LABELS: Map<Int, String> = mapOf(
    639 to "SM8750P",
    696 to "SM8650Q",
    531 to "SM8475P",
)

/**
 * Derived from auto-generated [SOC_REGISTRY_SEEDS] (`crates/voice-hal/soc_registry.toml`)
 * so Core APK chip self-identification stays aligned with Rust HAL & Bellbird-Detect
 * without touching the frozen C-ABI contract.
 */
internal val SOC_GUIDE_SPECS: List<SocGuideSpec> = SOC_REGISTRY_SEEDS.map { seed ->
    SocGuideSpec(
        canonicalCode = seed.canonicalCode,
        vendor = seed.vendor,
        modelPrefixes = seed.modelPrefixes,
        socIds = seed.socIds.associateWith { sid -> SOC_VARIANT_ID_LABELS[sid] ?: seed.canonicalCode },
        chipNameZh = SOC_CHIP_NAME_ZH_OVERRIDES[seed.canonicalCode] ?: seed.marketingName,
        chipNameEn = seed.marketingName,
        targetTag = seed.targetTag,
        hexagonArch = seed.hexagonArch,
        nativeFp16 = seed.nativeFp16,
        physicalVtcmMb = seed.physicalVtcmMb,
        supportTier = seed.supportTier,
        recommendedPackFilename = "",
        chipQueryParam = seed.chipQueryParam,
    )
}

private data class NonQualcommVendorRule(
    val vendor: String,
    val unsupportedReason: String,
    // Strict authorization-grade evidence aligned 1:1 with Rust `soc_registry.rs:272-310`.
    // Only matches here may enable LiteRT `self_probe`.
    val matchesAuth: (String) -> Boolean,
    // Extended display-only aliases for unknown-chip `unsupported` labeling and conflict checks.
    // MUST NEVER enable LiteRT `self_probe`.
    val matchesDisplayAlias: (String) -> Boolean = { false },
)

private data class NonQualcommVendorMatch(
    val rule: NonQualcommVendorRule,
    val hasAuthEvidence: Boolean,
)

// Display & cross-vendor conflict hints only — MUST NOT authorize numeric sysfs `soc_id`.
// Positive authorization-grade Qualcomm vendor evidence is restricted strictly to
// QCOM / QTI / QUALCOMM / SNAPDRAGON (matching Rust `soc_registry.rs`).
private val QCOM_MODEL_HINT_REGEX = Regex(
    "(?<![A-Za-z0-9])(SM\\d{4}|QCS\\d{4}|QCM\\d{4}|SDM\\d{3}|APQ\\d{4}|MSM\\d{4})(?![A-Za-z0-9])",
    RegexOption.IGNORE_CASE,
)

private val MEDIATEK_ALIAS_REGEX = Regex(
    "(?<![A-Za-z0-9])(MT\\d{4}[A-Za-z]?|DIMENSITY[A-Za-z0-9_]*|HELIO[A-Za-z0-9_]*)(?![A-Za-z0-9])",
    RegexOption.IGNORE_CASE,
)
private val SAMSUNG_ALIAS_REGEX = Regex(
    "(?<![A-Za-z0-9])EXYNOS[A-Za-z0-9_]*(?![A-Za-z0-9])",
    RegexOption.IGNORE_CASE,
)
private val GOOGLE_ALIAS_REGEX = Regex(
    "(?<![A-Za-z0-9])(TENSOR[A-Za-z0-9_]*|GS\\d{3}|ZUMA[A-Za-z0-9_]*)(?![A-Za-z0-9])",
    RegexOption.IGNORE_CASE,
)
private val HISILICON_ALIAS_REGEX = Regex(
    "(?<![A-Za-z0-9])(KIRIN[A-Za-z0-9_]*|HI\\d{4}[A-Za-z]?|HI36A0)(?![A-Za-z0-9])",
    RegexOption.IGNORE_CASE,
)
private val XIAOMI_ALIAS_REGEX = Regex(
    "(?<![A-Za-z0-9])XRING[A-Za-z0-9_]*(?![A-Za-z0-9])",
    RegexOption.IGNORE_CASE,
)

private val LITERT_NPU_SELF_PROBE_VENDORS = setOf("mediatek", "google")

private val NON_QUALCOMM_VENDOR_RULES: List<NonQualcommVendorRule> = listOf(
    NonQualcommVendorRule(
        vendor = "mediatek",
        unsupportedReason = UNSUPPORTED_REASON_MEDIATEK_NPU_CLOSED,
        matchesAuth = { raw ->
            matchesModelToken(raw, "MEDIATEK") ||
                matchesModelToken(raw, "MTK") ||
                matchesModelToken(raw, "DIMENSITY") ||
                hasWordPrefixToken(raw, "MT6") ||
                hasWordPrefixToken(raw, "MT8")
        },
        matchesDisplayAlias = { raw -> MEDIATEK_ALIAS_REGEX.containsMatchIn(raw) },
    ),
    NonQualcommVendorRule(
        vendor = "hisilicon",
        unsupportedReason = UNSUPPORTED_REASON_NON_QUALCOMM_NPU,
        matchesAuth = { raw ->
            matchesModelToken(raw, "HISILICON") ||
                matchesModelToken(raw, "KIRIN")
        },
        matchesDisplayAlias = { raw -> HISILICON_ALIAS_REGEX.containsMatchIn(raw) },
    ),
    NonQualcommVendorRule(
        vendor = "samsung",
        unsupportedReason = UNSUPPORTED_REASON_NON_QUALCOMM_NPU,
        matchesAuth = { raw ->
            matchesModelToken(raw, "SAMSUNG") ||
                matchesModelToken(raw, "EXYNOS") ||
                hasWordPrefixToken(raw, "S5E")
        },
        matchesDisplayAlias = { raw -> SAMSUNG_ALIAS_REGEX.containsMatchIn(raw) },
    ),
    NonQualcommVendorRule(
        vendor = "google",
        unsupportedReason = UNSUPPORTED_REASON_NON_QUALCOMM_NPU,
        matchesAuth = { raw ->
            matchesModelToken(raw, "GOOGLE") ||
                matchesModelToken(raw, "TENSOR") ||
                matchesModelToken(raw, "GS101") ||
                matchesModelToken(raw, "GS201") ||
                matchesModelToken(raw, "ZUMA")
        },
        matchesDisplayAlias = { raw -> GOOGLE_ALIAS_REGEX.containsMatchIn(raw) },
    ),
    NonQualcommVendorRule(
        vendor = "unisoc",
        unsupportedReason = UNSUPPORTED_REASON_NON_QUALCOMM_NPU,
        matchesAuth = { raw ->
            matchesModelToken(raw, "UNISOC") ||
                matchesModelToken(raw, "SPREADTRUM") ||
                hasWordPrefixToken(raw, "UMS")
        },
    ),
    NonQualcommVendorRule(
        vendor = "rockchip",
        unsupportedReason = UNSUPPORTED_REASON_NON_QUALCOMM_NPU,
        matchesAuth = { raw ->
            matchesModelToken(raw, "ROCKCHIP") ||
                hasWordPrefixToken(raw, "RK35")
        },
    ),
    NonQualcommVendorRule(
        vendor = "xiaomi",
        unsupportedReason = UNSUPPORTED_REASON_NON_QUALCOMM_NPU,
        matchesAuth = { false },
        matchesDisplayAlias = { raw -> XIAOMI_ALIAS_REGEX.containsMatchIn(raw) },
    ),
)

private val GENERIC_HARDWARE_PLACEHOLDERS = setOf("", "unknown", "qcom", "default")

internal fun isAllowedExternalUrl(rawUrl: String?): Boolean = isAllowedBellbirdWebUrl(rawUrl)

private fun cleanDeviceProp(raw: String?): String {
    val trimmed = raw?.trim().orEmpty()
    return if (trimmed.equals("unknown", ignoreCase = true)) "" else trimmed
}

private fun isAsciiDigit(c: Char): Boolean = c in '0'..'9'

private fun isAsciiAlphanumeric(c: Char): Boolean =
    isAsciiDigit(c) || c in 'A'..'Z' || c in 'a'..'z'

private fun toAsciiLower(c: Char): Char =
    if (c in 'A'..'Z') (c.code + 32).toChar() else c

/**
 * Matches any ASCII-alphanumeric-delimited word that starts with [prefix] (case-insensitive)
 * followed immediately by an ASCII digit. Mirrors Rust HAL `has_word_prefix_token`.
 */
internal fun hasWordPrefixToken(raw: String, prefix: String): Boolean {
    if (raw.isEmpty() || prefix.isEmpty()) return false
    var i = 0
    val n = raw.length
    while (i < n) {
        while (i < n && !isAsciiAlphanumeric(raw[i])) i++
        val start = i
        while (i < n && isAsciiAlphanumeric(raw[i])) i++
        val wordLen = i - start
        if (wordLen > prefix.length && isAsciiDigit(raw[start + prefix.length])) {
            var eq = true
            for (j in prefix.indices) {
                if (toAsciiLower(raw[start + j]) != toAsciiLower(prefix[j])) {
                    eq = false
                    break
                }
            }
            if (eq) return true
        }
    }
    return false
}

/**
 * Case-insensitive ASCII token-boundary match aligned with Rust HAL `matches_model_token`.
 * Matches [token] inside [raw] only when neither adjacent character is ASCII alphanumeric.
 */
internal fun matchesModelToken(raw: String, token: String): Boolean {
    if (raw.isEmpty() || token.isEmpty() || token.length > raw.length) return false
    for (start in 0..(raw.length - token.length)) {
        var eq = true
        for (i in token.indices) {
            if (toAsciiLower(raw[start + i]) != toAsciiLower(token[i])) {
                eq = false
                break
            }
        }
        if (!eq) continue
        val leftOk = start == 0 || !isAsciiAlphanumeric(raw[start - 1])
        val end = start + token.length
        val rightOk = end == raw.length || !isAsciiAlphanumeric(raw[end])
        if (leftOk && rightOk) return true
    }
    return false
}

/**
 * Parse a trimmed ASCII positive integer `soc_id` (allowing at most one optional leading `'+'`),
 * aligned with Rust `u32::from_str` while rejecting full-width digits, `"++519"`, `"0"`, negatives,
 * and `Int` overflow.
 */
internal fun parseAsciiPositiveSocId(raw: String?): Int? {
    val trimmed = raw?.trim() ?: return null
    if (trimmed.isEmpty()) return null
    val digits = if (trimmed[0] == '+') trimmed.substring(1) else trimmed
    if (digits.isEmpty()) return null
    var value = 0
    for (ch in digits) {
        if (ch !in '0'..'9') return null
        val d = ch - '0'
        if (value > (Int.MAX_VALUE - d) / 10) return null
        value = value * 10 + d
    }
    return value.takeIf { it > 0 }
}

private sealed interface TokenMatchResult {
    data object None : TokenMatchResult
    data class One(val spec: SocGuideSpec, val displayCode: String) : TokenMatchResult
    data object Conflict : TokenMatchResult
}

private fun matchSocModelField(raw: String): TokenMatchResult {
    val trimmed = raw.trim()
    if (trimmed.isEmpty()) return TokenMatchResult.None
    var matchedSpec: SocGuideSpec? = null
    var matchedToken = ""
    for (spec in SOC_GUIDE_SPECS) {
        val hit = spec.modelPrefixes
            .filter { token -> matchesModelToken(trimmed, token) }
            .maxByOrNull { it.length }
            ?: continue
        if (matchedSpec != null && matchedSpec.canonicalCode != spec.canonicalCode) {
            return TokenMatchResult.Conflict
        }
        if (matchedSpec == null || hit.length > matchedToken.length) {
            matchedSpec = spec
            matchedToken = hit
        }
    }
    return if (matchedSpec != null) {
        TokenMatchResult.One(matchedSpec, matchedToken.uppercase(Locale.ROOT))
    } else {
        TokenMatchResult.None
    }
}

private fun matchSocModelFields(vararg sources: String): TokenMatchResult {
    var matched: TokenMatchResult.One? = null
    for (source in sources) {
        when (val result = matchSocModelField(source)) {
            TokenMatchResult.None -> Unit
            TokenMatchResult.Conflict -> return TokenMatchResult.Conflict
            is TokenMatchResult.One -> {
                if (matched != null && matched.spec.canonicalCode != result.spec.canonicalCode) {
                    return TokenMatchResult.Conflict
                }
                if (matched == null) {
                    matched = result
                }
            }
        }
    }
    return matched ?: TokenMatchResult.None
}

private fun matchLegacyPreV73QcomToken(vararg sources: String): String? {
    for (source in sources) {
        if (source.isBlank()) continue
        for (base in LEGACY_PRE_V73_QCOM_CODES) {
            if (matchesModelToken(source, base)) {
                return base
            }
        }
    }
    return null
}

private fun hasQualcommModelHint(vararg sources: String): Boolean {
    for (source in sources) {
        if (source.isBlank()) continue
        if (QCOM_MODEL_HINT_REGEX.containsMatchIn(source)) {
            return true
        }
    }
    return false
}

private fun hasPositiveQualcommVendorEvidence(vararg sources: String): Boolean {
    for (source in sources) {
        if (source.isBlank()) continue
        if (matchesModelToken(source, "QCOM") ||
            matchesModelToken(source, "QTI") ||
            matchesModelToken(source, "QUALCOMM") ||
            matchesModelToken(source, "SNAPDRAGON")
        ) {
            return true
        }
    }
    return false
}

private fun collectNonQualcommVendorMatches(vararg sources: String): Map<String, NonQualcommVendorMatch> {
    val matched = linkedMapOf<String, NonQualcommVendorMatch>()
    for (source in sources) {
        if (source.isBlank()) continue
        for (rule in NON_QUALCOMM_VENDOR_RULES) {
            val authHit = rule.matchesAuth(source)
            val displayHit = !authHit && rule.matchesDisplayAlias(source)
            if (!authHit && !displayHit) continue
            val existing = matched[rule.vendor]
            if (existing == null) {
                matched[rule.vendor] = NonQualcommVendorMatch(rule, hasAuthEvidence = authHit)
            } else if (authHit && !existing.hasAuthEvidence) {
                matched[rule.vendor] = existing.copy(hasAuthEvidence = true)
            }
        }
    }
    return matched
}

private fun classifyRegisteredSpec(
    spec: SocGuideSpec,
    litertPluginBundled: Boolean = false,
): Pair<String, String> = when {
    spec.vendor == "qualcomm" &&
        spec.hexagonArch in W4A16_HEXAGON_ARCHES &&
        spec.supportTier in setOf("verified", "compat") ->
        CHIP_SUPPORT_SUPPORTED to ""
    spec.vendor == "qualcomm" && spec.hexagonArch == "v69" ->
        CHIP_SUPPORT_UNSUPPORTED to UNSUPPORTED_REASON_V69_NO_W4A16
    spec.vendor != "qualcomm" &&
        spec.targetTag == "litert:npu" &&
        spec.supportTier in setOf("verified", "compat") &&
        litertPluginBundled ->
        CHIP_SUPPORT_SUPPORTED to ""
    spec.vendor == "mediatek" ->
        CHIP_SUPPORT_UNSUPPORTED to UNSUPPORTED_REASON_MEDIATEK_NPU_CLOSED
    spec.vendor != "qualcomm" ->
        CHIP_SUPPORT_UNSUPPORTED to UNSUPPORTED_REASON_NON_QUALCOMM_NPU
    else ->
        CHIP_SUPPORT_NEEDS_ADAPTATION to ""
}

private fun matchSocBySysfsId(socId: Int?): Pair<SocGuideSpec, String>? {
    if (socId == null || socId <= 0) return null
    val spec = SOC_GUIDE_SPECS.firstOrNull { it.socIds.containsKey(socId) } ?: return null
    val displayCode = spec.socIds[socId] ?: spec.canonicalCode
    return spec to displayCode
}

private fun fallbackDisplaySocCode(
    socModel: String,
    hardware: String,
    board: String,
    socMachine: String = "",
): String {
    for (candidate in listOf(socModel, socMachine, hardware, board)) {
        val trimmed = candidate.trim()
        if (trimmed.lowercase(Locale.ROOT) !in GENERIC_HARDWARE_PLACEHOLDERS) {
            return trimmed
        }
    }
    return listOf(socModel, socMachine, hardware, board).firstOrNull { it.isNotBlank() }.orEmpty()
}

internal fun resolveDeviceModelGuideInfo(
    socModel: String?,
    hardware: String?,
    board: String?,
    sysfsSocId: Int? = null,
    installedPackCount: Int = 0,
    engineReady: Boolean = false,
    litertPluginBundled: Boolean = false,
    socManufacturer: String? = null,
    socMachine: String? = null,
    socFamily: String? = null,
    boardPlatform: String? = null,
): DeviceModelGuideInfo {
    val cleanSocModel = cleanDeviceProp(socModel)
    val cleanHardware = cleanDeviceProp(hardware)
    val cleanBoard = cleanDeviceProp(board)
    val cleanSocManufacturer = cleanDeviceProp(socManufacturer)
    val cleanSocMachine = cleanDeviceProp(socMachine)
    val cleanSocFamily = cleanDeviceProp(socFamily)
    val cleanBoardPlatform = cleanDeviceProp(boardPlatform)

    val primarySignals = arrayOf(
        cleanSocManufacturer,
        cleanSocFamily,
        cleanHardware,
        cleanBoardPlatform,
        cleanSocModel,
        cleanSocMachine,
    )

    fun failClosedConflict(): DeviceModelGuideInfo = DeviceModelGuideInfo(
        socModel = cleanSocModel,
        hardware = cleanHardware,
        board = cleanBoard,
        displaySocCode = fallbackDisplaySocCode(
            cleanSocModel,
            cleanHardware,
            cleanBoard,
            cleanSocMachine,
        ),
        chipNameZh = "",
        chipNameEn = "",
        vendor = "",
        targetTag = "unknown",
        hexagonArch = "",
        supportTier = "unknown",
        chipSupportState = CHIP_SUPPORT_NEEDS_ADAPTATION,
        unsupportedReason = "",
        recommendedPackFilename = "",
        downloadUrl = MODEL_GUIDE_OTHER_URL,
        installedPackCount = installedPackCount,
        engineReady = engineReady,
        litertPluginBundled = litertPluginBundled,
    )

    // Registered model token scanning ONLY inspects socModel and socMachine (never hardware/board).
    val tokenResult = matchSocModelFields(cleanSocModel, cleanSocMachine)
    if (tokenResult is TokenMatchResult.Conflict) {
        return failClosedConflict()
    }
    val tokenMatch = (tokenResult as? TokenMatchResult.One)?.let { it.spec to it.displayCode }

    // Positive authorization-grade Qualcomm vendor evidence is strictly limited to
    // QCOM / QTI / QUALCOMM / SNAPDRAGON or a registered Qualcomm token match in primarySignals
    // (Build.BOARD is completely excluded from vendor identification, conflicts, and self_probe).
    val hasQcomVendor = (tokenMatch != null && tokenMatch.first.vendor == "qualcomm") ||
        hasPositiveQualcommVendorEvidence(*primarySignals)
    val hasQcomModelHint = hasQualcommModelHint(*primarySignals)
    val hasAnyQcomSignal = hasQcomVendor || hasQcomModelHint
    val nonQcomMatchesFromPrimary = collectNonQualcommVendorMatches(*primarySignals)
    val hasMultiNonQcomConflict = nonQcomMatchesFromPrimary.size >= 2
    val nonQcomVendorMismatchWithToken =
        tokenMatch != null && nonQcomMatchesFromPrimary.keys.any { it != tokenMatch.first.vendor }
    val isKnownNonQcom = (tokenMatch != null && tokenMatch.first.vendor != "qualcomm") ||
        nonQcomMatchesFromPrimary.isNotEmpty()

    // Bidirectional cross-field vendor conflict or multi-non-Qualcomm vendor conflict:
    // fail-closed to needs_adaptation and never authorize QNN or LiteRT download.
    if (hasMultiNonQcomConflict ||
        nonQcomVendorMismatchWithToken ||
        (hasAnyQcomSignal && isKnownNonQcom)
    ) {
        return failClosedConflict()
    }

    val nonQcomMatch = nonQcomMatchesFromPrimary.values.firstOrNull()

    // Mirror Rust HAL (`crates/voice-hal/src/device/soc_registry.rs`): only consult Qualcomm sysfs
    // `soc_id` when not contradicted by a known non-Qualcomm token or primary vendor signal.
    val sysfsMatch = if (!isKnownNonQcom) matchSocBySysfsId(sysfsSocId) else null

    // Fail-closed cross-signal safety (parity with Rust HAL `SocIdentityResolution::Conflict`):
    // - If a registered Qualcomm token and Qualcomm sysfs soc_id DISAGREE, NEVER promote to
    //   `supported`. Keep a stricter `detect_only` / non-supported downgrade if sysfs reports one
    //   (e.g. spoofed SM8750 vs SM7635), otherwise fail-closed to `needs_adaptation`.
    // - If only numeric sysfs soc_id matches without positive Qualcomm vendor evidence, do NOT
    //   authorize as `supported`; fail-closed to `needs_adaptation`.
    if (tokenMatch != null && sysfsMatch != null &&
        tokenMatch.first.canonicalCode != sysfsMatch.first.canonicalCode
    ) {
        val (sysSpec, sysDisplayCode) = sysfsMatch
        val (sysState, sysReason) = classifyRegisteredSpec(sysSpec, litertPluginBundled = false)
        if (sysSpec.supportTier == "detect_only" || sysState != CHIP_SUPPORT_SUPPORTED) {
            return DeviceModelGuideInfo(
                socModel = cleanSocModel,
                hardware = cleanHardware,
                board = cleanBoard,
                displaySocCode = sysDisplayCode,
                chipNameZh = sysSpec.chipNameZh,
                chipNameEn = sysSpec.chipNameEn,
                vendor = sysSpec.vendor,
                targetTag = sysSpec.targetTag,
                hexagonArch = sysSpec.hexagonArch,
                nativeFp16 = sysSpec.nativeFp16,
                physicalVtcmMb = sysSpec.physicalVtcmMb,
                supportTier = sysSpec.supportTier,
                chipSupportState = if (sysState == CHIP_SUPPORT_UNSUPPORTED) {
                    CHIP_SUPPORT_UNSUPPORTED
                } else {
                    CHIP_SUPPORT_NEEDS_ADAPTATION
                },
                unsupportedReason = if (sysState == CHIP_SUPPORT_UNSUPPORTED) sysReason else "",
                recommendedPackFilename = "",
                downloadUrl = MODEL_GUIDE_OTHER_URL,
                installedPackCount = installedPackCount,
                engineReady = engineReady,
                litertPluginBundled = litertPluginBundled,
                canonicalSocCode = sysSpec.canonicalCode,
            )
        }
        return DeviceModelGuideInfo(
            socModel = cleanSocModel,
            hardware = cleanHardware,
            board = cleanBoard,
            displaySocCode = fallbackDisplaySocCode(cleanSocModel, cleanHardware, cleanBoard),
            chipNameZh = "",
            chipNameEn = "",
            vendor = "qualcomm",
            targetTag = "unknown",
            hexagonArch = "",
            supportTier = "unknown",
            chipSupportState = CHIP_SUPPORT_NEEDS_ADAPTATION,
            unsupportedReason = "",
            recommendedPackFilename = "",
            downloadUrl = MODEL_GUIDE_OTHER_URL,
            installedPackCount = installedPackCount,
            engineReady = engineReady,
            litertPluginBundled = litertPluginBundled,
        )
    }

    val resolved = when {
        tokenMatch != null -> tokenMatch
        sysfsMatch != null && hasQcomVendor -> sysfsMatch
        else -> null
    }

    if (resolved != null) {
        val (spec, displayCode) = resolved
        val (supportState, unsupportedReason) = classifyRegisteredSpec(
            spec,
            litertPluginBundled = litertPluginBundled,
        )
        return DeviceModelGuideInfo(
            socModel = cleanSocModel,
            hardware = cleanHardware,
            board = cleanBoard,
            displaySocCode = displayCode,
            chipNameZh = spec.chipNameZh,
            chipNameEn = spec.chipNameEn,
            vendor = spec.vendor,
            targetTag = spec.targetTag,
            hexagonArch = spec.hexagonArch,
            nativeFp16 = spec.nativeFp16,
            physicalVtcmMb = spec.physicalVtcmMb,
            supportTier = spec.supportTier,
            chipSupportState = supportState,
            unsupportedReason = unsupportedReason,
            recommendedPackFilename = spec.recommendedPackFilename,
            downloadUrl = spec.downloadUrl,
            installedPackCount = installedPackCount,
            engineReady = engineReady,
            litertPluginBundled = litertPluginBundled,
            canonicalSocCode = spec.canonicalCode,
        )
    }

    val legacyQcomToken = matchLegacyPreV73QcomToken(cleanSocModel, cleanSocMachine)
    if (legacyQcomToken != null) {
        return DeviceModelGuideInfo(
            socModel = cleanSocModel,
            hardware = cleanHardware,
            board = cleanBoard,
            displaySocCode = legacyQcomToken,
            chipNameZh = "",
            chipNameEn = "",
            vendor = "qualcomm",
            targetTag = "unknown",
            hexagonArch = "",
            supportTier = "unsupported",
            chipSupportState = CHIP_SUPPORT_UNSUPPORTED,
            unsupportedReason = UNSUPPORTED_REASON_V69_NO_W4A16,
            recommendedPackFilename = "",
            downloadUrl = "$MODEL_GUIDE_BASE_URL?chip=v69",
            installedPackCount = installedPackCount,
            engineReady = engineReady,
            litertPluginBundled = litertPluginBundled,
        )
    }

    if (nonQcomMatch != null) {
        val nonQcomRule = nonQcomMatch.rule
        val chipParam = if (nonQcomRule.vendor == "mediatek") "mt6991" else "other"
        val allowLiteRtSelfProbe =
            litertPluginBundled &&
                nonQcomMatch.hasAuthEvidence &&
                nonQcomRule.vendor in LITERT_NPU_SELF_PROBE_VENDORS
        return DeviceModelGuideInfo(
            socModel = cleanSocModel,
            hardware = cleanHardware,
            board = cleanBoard,
            displaySocCode = fallbackDisplaySocCode(cleanSocModel, cleanHardware, cleanBoard),
            chipNameZh = "",
            chipNameEn = "",
            vendor = nonQcomRule.vendor,
            targetTag = "unknown",
            hexagonArch = "",
            supportTier = if (allowLiteRtSelfProbe) "self_probe" else "unsupported",
            chipSupportState = if (allowLiteRtSelfProbe) {
                CHIP_SUPPORT_SUPPORTED
            } else {
                CHIP_SUPPORT_UNSUPPORTED
            },
            unsupportedReason = if (allowLiteRtSelfProbe) "" else nonQcomRule.unsupportedReason,
            recommendedPackFilename = "",
            downloadUrl = "$MODEL_GUIDE_BASE_URL?chip=$chipParam",
            installedPackCount = installedPackCount,
            engineReady = engineReady,
            litertPluginBundled = litertPluginBundled,
        )
    }

    return DeviceModelGuideInfo(
        socModel = cleanSocModel,
        hardware = cleanHardware,
        board = cleanBoard,
        displaySocCode = fallbackDisplaySocCode(cleanSocModel, cleanHardware, cleanBoard, cleanSocMachine),
        chipNameZh = "",
        chipNameEn = "",
        vendor = if (hasQcomVendor || hasQcomModelHint) "qualcomm" else "",
        targetTag = "unknown",
        hexagonArch = "",
        supportTier = "unknown",
        chipSupportState = CHIP_SUPPORT_NEEDS_ADAPTATION,
        unsupportedReason = "",
        recommendedPackFilename = "",
        downloadUrl = MODEL_GUIDE_OTHER_URL,
        installedPackCount = installedPackCount,
        engineReady = engineReady,
        litertPluginBundled = litertPluginBundled,
    )
}

object DeviceModelGuide {
    private fun readSysfsText(path: String): String? = try {
        val file = File(path)
        if (file.isFile && file.canRead()) {
            file.readText().trim().ifEmpty { null }
        } else {
            null
        }
    } catch (_: Exception) {
        null
    }

    private fun readSysfsSocId(): Int? =
        parseAsciiPositiveSocId(readSysfsText("/sys/devices/soc0/soc_id"))

    internal fun hardware(litertPluginBundled: Boolean = false): DeviceModelGuideInfo {
        val socManufacturer = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            Build.SOC_MANUFACTURER
        } else {
            ""
        }
        val socModel = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            Build.SOC_MODEL
        } else {
            ""
        }
        return resolveDeviceModelGuideInfo(
            socModel = socModel,
            hardware = Build.HARDWARE,
            board = Build.BOARD,
            sysfsSocId = readSysfsSocId(),
            litertPluginBundled = litertPluginBundled,
            socManufacturer = socManufacturer,
            socMachine = readSysfsText("/sys/devices/soc0/machine"),
            socFamily = readSysfsText("/sys/devices/soc0/family"),
            // Android SDK exposes no public API for `ro.board.platform`; do not reflect hidden
            // SystemProperties, and fail closed conservatively when absent.
            boardPlatform = null,
        )
    }

    @Suppress("DEPRECATION")
    internal fun appVersionCode(context: Context): Long = try {
        val appCtx = context.applicationContext
        val pm = appCtx.packageManager
        val pkg = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            pm.getPackageInfo(
                appCtx.packageName,
                android.content.pm.PackageManager.PackageInfoFlags.of(0L),
            )
        } else {
            pm.getPackageInfo(appCtx.packageName, 0)
        }
        pkg.longVersionCode.takeIf { it > 0L } ?: BuildConfig.VERSION_CODE.toLong()
    } catch (_: Exception) {
        BuildConfig.VERSION_CODE.toLong().coerceAtLeast(0L)
    }

    fun collect(context: Context): DeviceModelGuideInfo {
        val appCtx = context.applicationContext
        val litertBundled = try {
            "litert" in EngineBridge.resolveBundledAccelBackends(appCtx)
        } catch (_: Exception) {
            false
        }
        val hw = hardware(litertPluginBundled = litertBundled)
        val verCode = appVersionCode(appCtx)
        // Never block recovery UI on full multi-GB SHA-256 pack verification during crash-loop deferral.
        val installedPacks = if (EngineBridge.isCrashLoopDeferred()) {
            0
        } else {
            try {
                BbpackInstaller.listInstalledPacks(
                    modelsDir = File(appCtx.filesDir, "models"),
                    boundaryDir = appCtx.filesDir,
                    trustedPublicKeys = BbpackInstaller.defaultTrustedPublicKeys(),
                    currentAppVersionCode = verCode,
                    deviceHexagonArch = hw.hexagonArch,
                    deviceNativeFp16 = hw.nativeFp16,
                    devicePhysicalVtcmMb = hw.physicalVtcmMb,
                ).size
            } catch (_: Exception) {
                0
            }
        }
        return hw.copy(
            installedPackCount = installedPacks,
            engineReady = EngineBridge.isInitialized(),
            appVersionCode = verCode,
        )
    }
}
