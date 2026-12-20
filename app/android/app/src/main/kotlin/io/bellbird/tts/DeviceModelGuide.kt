package io.bellbird.tts

import android.content.Context
import android.os.Build
import java.io.File
import java.util.Locale

const val MODEL_GUIDE_BASE_URL = "https://keanji-x.github.io/bellbird/download.html"
const val MODEL_GUIDE_OTHER_URL = "$MODEL_GUIDE_BASE_URL?chip=other"
const val DETECT_APK_FILENAME = "Bellbird-Detect.apk"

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
    val targetTag: String,
    val hexagonArch: String,
    val supportTier: String,
    val recommendedPackFilename: String,
    val downloadUrl: String,
    val installedPackCount: Int = 0,
    val engineReady: Boolean = false,
    val appVersionCode: Long = 0L,
) {
    fun toMap(): Map<String, Any> = mapOf(
        "socModel" to socModel,
        "hardware" to hardware,
        "board" to board,
        "displaySocCode" to displaySocCode,
        "chipNameZh" to chipNameZh,
        "chipNameEn" to chipNameEn,
        "targetTag" to targetTag,
        "hexagonArch" to hexagonArch,
        "supportTier" to supportTier,
        "recommendedPackFilename" to recommendedPackFilename,
        "downloadUrl" to downloadUrl,
        "installedPackCount" to installedPackCount,
        "engineReady" to engineReady,
        "appVersionCode" to appVersionCode,
    )
}

private data class SocGuideSpec(
    val canonicalCode: String,
    val modelPrefixes: List<String>,
    val socIds: Map<Int, String>,
    val chipNameZh: String,
    val chipNameEn: String,
    val targetTag: String,
    val hexagonArch: String,
    val supportTier: String,
    val recommendedPackFilename: String = "",
    val chipQueryParam: String = "other",
) {
    val downloadUrl: String
        get() = "$MODEL_GUIDE_BASE_URL?chip=$chipQueryParam"
}

/**
 * Mirrors `crates/voice-hal/soc_registry.toml` so Core APK chip self-identification stays aligned
 * with the Rust HAL & Bellbird-Detect without touching the frozen C-ABI contract.
 */
private val SOC_GUIDE_SPECS: List<SocGuideSpec> = listOf(
    SocGuideSpec(
        canonicalCode = "SM8850",
        modelPrefixes = listOf("SM8850"),
        socIds = mapOf(660 to "SM8850"),
        chipNameZh = "骁龙 8 至尊版 Gen 5",
        chipNameEn = "Snapdragon 8 Elite Gen 5",
        targetTag = "qnn:v81",
        hexagonArch = "v81",
        supportTier = "detect_only",
        recommendedPackFilename = "",
        chipQueryParam = "other",
    ),
    SocGuideSpec(
        canonicalCode = "SM8750",
        modelPrefixes = listOf("SM8750"),
        socIds = mapOf(618 to "SM8750", 639 to "SM8750P"),
        chipNameZh = "骁龙 8 至尊版",
        chipNameEn = "Snapdragon 8 Elite",
        targetTag = "qnn:v79",
        hexagonArch = "v79",
        supportTier = "verified",
        recommendedPackFilename = "",
        chipQueryParam = "v79",
    ),
    SocGuideSpec(
        canonicalCode = "SM8650",
        modelPrefixes = listOf("SM8650Q", "SM8650"),
        socIds = mapOf(557 to "SM8650", 696 to "SM8650Q"),
        chipNameZh = "骁龙 8 Gen 3",
        chipNameEn = "Snapdragon 8 Gen 3",
        targetTag = "qnn:v75",
        hexagonArch = "v75",
        supportTier = "compat",
        recommendedPackFilename = "",
        chipQueryParam = "v75",
    ),
    SocGuideSpec(
        canonicalCode = "SM8550",
        modelPrefixes = listOf("SM8550"),
        socIds = mapOf(519 to "SM8550"),
        chipNameZh = "骁龙 8 Gen 2",
        chipNameEn = "Snapdragon 8 Gen 2",
        targetTag = "qnn:v73",
        hexagonArch = "v73",
        supportTier = "compat",
        recommendedPackFilename = "",
        chipQueryParam = "v73",
    ),
    SocGuideSpec(
        canonicalCode = "SM8475",
        modelPrefixes = listOf("SM8475"),
        socIds = mapOf(530 to "SM8475", 531 to "SM8475P"),
        chipNameZh = "骁龙 8+ Gen 1",
        chipNameEn = "Snapdragon 8+ Gen 1",
        targetTag = "qnn:v69",
        hexagonArch = "v69",
        supportTier = "verified",
        recommendedPackFilename = "",
        chipQueryParam = "v69",
    ),
    SocGuideSpec(
        canonicalCode = "SM8450",
        modelPrefixes = listOf("SM8450"),
        socIds = mapOf(457 to "SM8450", 482 to "SM8450"),
        chipNameZh = "骁龙 8 Gen 1",
        chipNameEn = "Snapdragon 8 Gen 1",
        targetTag = "qnn:v69",
        hexagonArch = "v69",
        supportTier = "compat",
        recommendedPackFilename = "",
        chipQueryParam = "v69",
    ),
    SocGuideSpec(
        canonicalCode = "SM8635",
        modelPrefixes = listOf("SM8635"),
        socIds = emptyMap(),
        chipNameZh = "骁龙 8s Gen 3",
        chipNameEn = "Snapdragon 8s Gen 3",
        targetTag = "qnn:v73",
        hexagonArch = "v73",
        supportTier = "detect_only",
    ),
    SocGuideSpec(
        canonicalCode = "SM8735",
        modelPrefixes = listOf("SM8735"),
        socIds = emptyMap(),
        chipNameZh = "骁龙 8s Gen 4",
        chipNameEn = "Snapdragon 8s Gen 4",
        targetTag = "qnn:v73",
        hexagonArch = "v73",
        supportTier = "detect_only",
    ),
    SocGuideSpec(
        canonicalCode = "SM7675",
        modelPrefixes = listOf("SM7675"),
        socIds = emptyMap(),
        chipNameZh = "骁龙 7+ Gen 3",
        chipNameEn = "Snapdragon 7+ Gen 3",
        targetTag = "qnn:v73",
        hexagonArch = "v73",
        supportTier = "detect_only",
    ),
    SocGuideSpec(
        canonicalCode = "SM7475",
        modelPrefixes = listOf("SM7475"),
        socIds = emptyMap(),
        chipNameZh = "骁龙 7+ Gen 2",
        chipNameEn = "Snapdragon 7+ Gen 2",
        targetTag = "qnn:v69",
        hexagonArch = "v69",
        supportTier = "detect_only",
    ),
    SocGuideSpec(
        canonicalCode = "SM7550",
        modelPrefixes = listOf("SM7550"),
        socIds = emptyMap(),
        chipNameZh = "骁龙 7 Gen 3",
        chipNameEn = "Snapdragon 7 Gen 3",
        targetTag = "qnn:v69",
        hexagonArch = "v69",
        supportTier = "detect_only",
    ),
    SocGuideSpec(
        canonicalCode = "SM7635",
        modelPrefixes = listOf("SM7635"),
        socIds = mapOf(636 to "SM7635"),
        chipNameZh = "骁龙 7s Gen 3",
        chipNameEn = "Snapdragon 7s Gen 3",
        targetTag = "qnn:v69",
        hexagonArch = "v69",
        supportTier = "detect_only",
    ),
    SocGuideSpec(
        canonicalCode = "SM7450",
        modelPrefixes = listOf("SM7450"),
        socIds = emptyMap(),
        chipNameZh = "骁龙 7 Gen 1",
        chipNameEn = "Snapdragon 7 Gen 1",
        targetTag = "qnn:v69",
        hexagonArch = "v69",
        supportTier = "detect_only",
    ),
)

private val QCOM_SM_TOKEN_REGEX = Regex("\\b(SM\\d{4}[A-Z]?)\\b")
private val GENERIC_HARDWARE_PLACEHOLDERS = setOf("", "unknown", "qcom", "default")

internal fun isAllowedExternalUrl(rawUrl: String?): Boolean = isAllowedBellbirdWebUrl(rawUrl)

private fun cleanDeviceProp(raw: String?): String {
    val trimmed = raw?.trim().orEmpty()
    return if (trimmed.equals("unknown", ignoreCase = true)) "" else trimmed
}

private fun matchSocByTokens(vararg sources: String): Pair<SocGuideSpec, String>? {
    for (source in sources) {
        if (source.isBlank()) continue
        val upper = source.uppercase(Locale.ROOT)
        for (match in QCOM_SM_TOKEN_REGEX.findAll(upper)) {
            val token = match.groupValues[1]
            val spec = SOC_GUIDE_SPECS.firstOrNull { candidate ->
                candidate.modelPrefixes.any { prefix ->
                    token == prefix ||
                        (token.startsWith(prefix) && token.length == prefix.length + 1 && token.last().isLetter())
                }
            }
            if (spec != null) {
                return spec to token
            }
        }
    }
    return null
}

private fun matchSocBySysfsId(socId: Int?): Pair<SocGuideSpec, String>? {
    if (socId == null || socId <= 0) return null
    val spec = SOC_GUIDE_SPECS.firstOrNull { it.socIds.containsKey(socId) } ?: return null
    val displayCode = spec.socIds[socId] ?: spec.canonicalCode
    return spec to displayCode
}

private fun fallbackDisplaySocCode(socModel: String, hardware: String, board: String): String {
    for (candidate in listOf(socModel, hardware, board)) {
        val trimmed = candidate.trim()
        if (trimmed.lowercase(Locale.ROOT) !in GENERIC_HARDWARE_PLACEHOLDERS) {
            return trimmed
        }
    }
    return listOf(socModel, hardware, board).firstOrNull { it.isNotBlank() }.orEmpty()
}

internal fun resolveDeviceModelGuideInfo(
    socModel: String?,
    hardware: String?,
    board: String?,
    sysfsSocId: Int? = null,
    installedPackCount: Int = 0,
    engineReady: Boolean = false,
): DeviceModelGuideInfo {
    val cleanSocModel = cleanDeviceProp(socModel)
    val cleanHardware = cleanDeviceProp(hardware)
    val cleanBoard = cleanDeviceProp(board)

    val tokenMatch = matchSocByTokens(cleanSocModel, cleanHardware, cleanBoard)
    val sysfsMatch = matchSocBySysfsId(sysfsSocId)

    // Cross-signal safety: if sysfs soc_id identifies a different chip than Build.SOC_MODEL,
    // prefer the kernel-reported soc_id (preventing spoofed/misreported strings from recommending
    // an incompatible 1.5 GB flagship pack).
    val resolved = when {
        tokenMatch != null && sysfsMatch != null &&
            tokenMatch.first.canonicalCode != sysfsMatch.first.canonicalCode -> sysfsMatch
        tokenMatch != null -> tokenMatch
        sysfsMatch != null -> sysfsMatch
        else -> null
    }

    if (resolved != null) {
        val (spec, displayCode) = resolved
        return DeviceModelGuideInfo(
            socModel = cleanSocModel,
            hardware = cleanHardware,
            board = cleanBoard,
            displaySocCode = displayCode,
            chipNameZh = spec.chipNameZh,
            chipNameEn = spec.chipNameEn,
            targetTag = spec.targetTag,
            hexagonArch = spec.hexagonArch,
            supportTier = spec.supportTier,
            recommendedPackFilename = spec.recommendedPackFilename,
            downloadUrl = spec.downloadUrl,
            installedPackCount = installedPackCount,
            engineReady = engineReady,
        )
    }

    return DeviceModelGuideInfo(
        socModel = cleanSocModel,
        hardware = cleanHardware,
        board = cleanBoard,
        displaySocCode = fallbackDisplaySocCode(cleanSocModel, cleanHardware, cleanBoard),
        chipNameZh = "",
        chipNameEn = "",
        targetTag = "unknown",
        hexagonArch = "",
        supportTier = "unknown",
        recommendedPackFilename = "",
        downloadUrl = MODEL_GUIDE_OTHER_URL,
        installedPackCount = installedPackCount,
        engineReady = engineReady,
    )
}

object DeviceModelGuide {
    private fun readSysfsSocId(): Int? = try {
        val file = File("/sys/devices/soc0/soc_id")
        if (file.isFile && file.canRead()) {
            file.readText().trim().toIntOrNull()
        } else {
            null
        }
    } catch (_: Exception) {
        null
    }

    internal fun hardware(): DeviceModelGuideInfo {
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
        val hw = hardware()
        val verCode = appVersionCode(appCtx)
        val installedPacks = try {
            BbpackInstaller.listInstalledPacks(
                modelsDir = File(appCtx.filesDir, "models"),
                boundaryDir = appCtx.filesDir,
                trustedPublicKeys = BbpackInstaller.defaultTrustedPublicKeys(),
                currentAppVersionCode = verCode,
                deviceHexagonArch = hw.hexagonArch,
            ).size
        } catch (_: Exception) {
            0
        }
        return hw.copy(
            installedPackCount = installedPacks,
            engineReady = EngineBridge.isInitialized(),
            appVersionCode = verCode,
        )
    }
}
