package io.bellbird.tts

import io.bellbird.tts.packaging.CHIP_SUPPORT_NEEDS_ADAPTATION
import io.bellbird.tts.packaging.CHIP_SUPPORT_SUPPORTED
import io.bellbird.tts.packaging.CHIP_SUPPORT_UNSUPPORTED
import io.bellbird.tts.packaging.MODEL_GUIDE_BASE_URL
import io.bellbird.tts.packaging.MODEL_GUIDE_OTHER_URL
import io.bellbird.tts.packaging.SOC_GUIDE_SPECS
import io.bellbird.tts.packaging.UNSUPPORTED_REASON_MEDIATEK_NPU_CLOSED
import io.bellbird.tts.packaging.UNSUPPORTED_REASON_NON_QUALCOMM_NPU
import io.bellbird.tts.packaging.UNSUPPORTED_REASON_V69_NO_W4A16
import io.bellbird.tts.packaging.hasWordPrefixToken
import io.bellbird.tts.packaging.isAllowedExternalUrl
import io.bellbird.tts.packaging.matchesModelToken
import io.bellbird.tts.packaging.parseAsciiPositiveSocId
import io.bellbird.tts.packaging.resolveDeviceModelGuideInfo
import java.io.File
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

private data class RegistryHexagonArch(
    val arch: Int,
    val targetTag: String,
    val nativeW4a16: Boolean,
)

private data class RegistrySocEntry(
    val id: String,
    val vendor: String,
    val modelTokens: List<String>,
    val socIds: List<Int>,
    val targetTag: String,
    val hexagonArch: Int,
    val status: String,
)

private fun findSocRegistryToml(): File {
    var dir: File? = File(".").canonicalFile
    repeat(6) {
        val candidate = File(dir, "crates/voice-hal/soc_registry.toml")
        if (candidate.isFile) return candidate
        dir = dir?.parentFile
    }
    error("Could not locate crates/voice-hal/soc_registry.toml from project root")
}

private fun parseQuotedString(raw: String): String =
    raw.trim().removeSurrounding("\"")

private fun parseStringList(raw: String): List<String> {
    val inner = raw.trim().removePrefix("[").removeSuffix("]").trim()
    if (inner.isEmpty()) return emptyList()
    return inner.split(",").map { parseQuotedString(it) }
}

private fun parseIntList(raw: String): List<Int> {
    val inner = raw.trim().removePrefix("[").removeSuffix("]").trim()
    if (inner.isEmpty()) return emptyList()
    return inner.split(",").map { it.trim().toInt() }
}

private fun parseSocRegistry(file: File): Pair<Map<Int, RegistryHexagonArch>, List<RegistrySocEntry>> {
    val arches = mutableMapOf<Int, RegistryHexagonArch>()
    val socs = mutableListOf<RegistrySocEntry>()
    var section = ""
    val fields = mutableMapOf<String, String>()

    fun flush() {
        when (section) {
            "hexagon_arch" -> {
                val arch = fields.getValue("arch").toInt()
                arches[arch] = RegistryHexagonArch(
                    arch = arch,
                    targetTag = parseQuotedString(fields.getValue("target_tag")),
                    nativeW4a16 = fields.getValue("native_w4a16").trim().toBooleanStrict(),
                )
            }
            "soc" -> {
                socs.add(
                    RegistrySocEntry(
                        id = parseQuotedString(fields.getValue("id")),
                        vendor = parseQuotedString(fields.getValue("vendor")),
                        modelTokens = parseStringList(fields.getValue("model_tokens")),
                        socIds = parseIntList(fields.getValue("soc_ids")),
                        targetTag = parseQuotedString(fields.getValue("target_tag")),
                        hexagonArch = fields.getValue("hexagon_arch").trim().toInt(),
                        status = parseQuotedString(fields.getValue("status")),
                    ),
                )
            }
        }
        fields.clear()
    }

    for (rawLine in file.readLines()) {
        val line = rawLine.substringBefore('#').trim()
        if (line.isEmpty()) continue
        if (line.startsWith("[[") && line.endsWith("]]")) {
            flush()
            section = line.removePrefix("[[").removeSuffix("]]").trim()
            continue
        }
        val eq = line.indexOf('=')
        if (eq > 0 && section.isNotEmpty()) {
            val key = line.substring(0, eq).trim()
            val value = line.substring(eq + 1).trim()
            fields[key] = value
        }
    }
    flush()
    return arches to socs
}

class DeviceModelGuideTest {

    @Test
    fun socGuideSpecsMatchSocRegistryTomlStrictly() {
        val (arches, registrySocs) = parseSocRegistry(findSocRegistryToml())
        assertTrue("Expected hexagon_arch entries in soc_registry.toml", arches.isNotEmpty())
        assertTrue("Expected soc entries in soc_registry.toml", registrySocs.isNotEmpty())

        val specById = SOC_GUIDE_SPECS.associateBy { it.canonicalCode.lowercase() }
        val registryById = registrySocs.associateBy { it.id.lowercase() }

        assertEquals(
            "SOC_GUIDE_SPECS must contain the exact same [[soc]] ids as soc_registry.toml",
            registryById.keys,
            specById.keys,
        )
        assertEquals("SOC_GUIDE_SPECS must not contain duplicate canonicalCode entries", SOC_GUIDE_SPECS.size, specById.size)

        val seenSocIds = mutableSetOf<Int>()
        for (entry in registrySocs) {
            val spec = specById.getValue(entry.id.lowercase())
            assertEquals("vendor mismatch for ${entry.id}", entry.vendor, spec.vendor)
            assertEquals(
                "model_tokens mismatch for ${entry.id}",
                entry.modelTokens.toSet(),
                spec.modelPrefixes.toSet(),
            )
            assertEquals(
                "soc_ids mismatch for ${entry.id}",
                entry.socIds.toSet(),
                spec.socIds.keys,
            )
            for (sid in spec.socIds.keys) {
                assertTrue("Duplicate numeric soc_id $sid in SOC_GUIDE_SPECS", seenSocIds.add(sid))
            }
            assertEquals("target_tag mismatch for ${entry.id}", entry.targetTag, spec.targetTag)
            val expectedHexArch = if (entry.hexagonArch > 0) "v${entry.hexagonArch}" else ""
            assertEquals("hexagon_arch mismatch for ${entry.id}", expectedHexArch, spec.hexagonArch)
            assertEquals("status/supportTier mismatch for ${entry.id}", entry.status, spec.supportTier)

            // Verify support classification and deep-link URL for EVERY token and EVERY soc_id independently.
            val archSpec = if (entry.hexagonArch > 0) arches.getValue(entry.hexagonArch) else null
            val expectedState = when {
                entry.vendor == "qualcomm" &&
                    archSpec?.nativeW4a16 == true &&
                    entry.status in setOf("verified", "compat") -> CHIP_SUPPORT_SUPPORTED
                entry.vendor == "qualcomm" && archSpec?.nativeW4a16 == false ->
                    CHIP_SUPPORT_UNSUPPORTED
                entry.vendor != "qualcomm" -> CHIP_SUPPORT_UNSUPPORTED
                else -> CHIP_SUPPORT_NEEDS_ADAPTATION
            }
            val expectedChipParam = when {
                entry.vendor == "mediatek" -> entry.id.lowercase()
                entry.vendor == "qualcomm" &&
                    (entry.status in setOf("verified", "compat") || expectedHexArch == "v69") -> expectedHexArch
                else -> "other"
            }
            val expectedUrl = "$MODEL_GUIDE_BASE_URL?chip=$expectedChipParam"
            assertEquals("downloadUrl mismatch for ${entry.id}", expectedUrl, spec.downloadUrl)

            for (token in entry.modelTokens) {
                val info = resolveDeviceModelGuideInfo(
                    socModel = token,
                    hardware = if (entry.vendor == "qualcomm") "qcom" else "",
                    board = "",
                    sysfsSocId = null,
                )
                assertEquals("chipSupportState mismatch for ${entry.id} ($token)", expectedState, info.chipSupportState)
                assertEquals("targetTag mismatch for ${entry.id} ($token)", entry.targetTag, info.targetTag)
                assertEquals("downloadUrl mismatch for ${entry.id} ($token)", expectedUrl, info.downloadUrl)
            }
            for (sid in entry.socIds) {
                val info = resolveDeviceModelGuideInfo(
                    socModel = "",
                    hardware = "qcom",
                    board = "",
                    sysfsSocId = sid,
                )
                assertEquals("chipSupportState mismatch for ${entry.id} (soc_id=$sid)", expectedState, info.chipSupportState)
                assertEquals("targetTag mismatch for ${entry.id} (soc_id=$sid)", entry.targetTag, info.targetTag)
            }
        }
    }

    @Test
    fun crossSignalConflictAndNumericOnlyFailClosed() {
        // Non-Qualcomm token + stray Qualcomm soc_id MUST NOT promote to supported SM8750.
        val mtkConflict = resolveDeviceModelGuideInfo(
            socModel = "MT6991",
            hardware = "mt6991",
            board = "mt6991",
            sysfsSocId = 618,
        )
        assertEquals("mediatek", mtkConflict.vendor)
        assertEquals(CHIP_SUPPORT_UNSUPPORTED, mtkConflict.chipSupportState)
        assertEquals(UNSUPPORTED_REASON_MEDIATEK_NPU_CLOSED, mtkConflict.unsupportedReason)

        // Qualcomm detect_only token + different Qualcomm soc_id MUST NOT promote to supported SM8550.
        val qcomConflict = resolveDeviceModelGuideInfo(
            socModel = "SM8635",
            hardware = "qcom",
            board = "pineapple",
            sysfsSocId = 519,
        )
        assertEquals(CHIP_SUPPORT_NEEDS_ADAPTATION, qcomConflict.chipSupportState)

        // SM7675 (detect_only, soc_id=632) vs SM8550 (compat, soc_id=519) MUST fail-closed both ways.
        val sm7675Vs519 = resolveDeviceModelGuideInfo(
            socModel = "SM7675",
            hardware = "qcom",
            board = "pineapple",
            sysfsSocId = 519,
        )
        assertEquals(CHIP_SUPPORT_NEEDS_ADAPTATION, sm7675Vs519.chipSupportState)
        assertEquals("unknown", sm7675Vs519.targetTag)
        val sm8550Vs632 = resolveDeviceModelGuideInfo(
            socModel = "SM8550",
            hardware = "qcom",
            board = "kalama",
            sysfsSocId = 632,
        )
        assertEquals("SM7675", sm8550Vs632.displaySocCode)
        assertEquals("detect_only", sm8550Vs632.supportTier)
        assertEquals(CHIP_SUPPORT_NEEDS_ADAPTATION, sm8550Vs632.chipSupportState)

        // Numeric soc_id alone with NO Qualcomm vendor evidence MUST NOT promote to supported.
        val numericOnly = resolveDeviceModelGuideInfo(
            socModel = "",
            hardware = "",
            board = "",
            sysfsSocId = 618,
        )
        assertEquals(CHIP_SUPPORT_NEEDS_ADAPTATION, numericOnly.chipSupportState)
        val numericOnly632 = resolveDeviceModelGuideInfo(
            socModel = "",
            hardware = "",
            board = "",
            sysfsSocId = 632,
        )
        assertEquals(CHIP_SUPPORT_NEEDS_ADAPTATION, numericOnly632.chipSupportState)

        // Unknown Qualcomm SM9999 on a board containing gs101_dev MUST stay Qualcomm needs_adaptation, not Google.
        val qcomBoardNotGoogle = resolveDeviceModelGuideInfo(
            socModel = "SM9999",
            hardware = "qcom",
            board = "gs101_dev",
        )
        assertEquals("qualcomm", qcomBoardNotGoogle.vendor)
        assertEquals(CHIP_SUPPORT_NEEDS_ADAPTATION, qcomBoardNotGoogle.chipSupportState)

        // Contiguous Kirin / Exynos model strings MUST classify as unsupported non-Qualcomm.
        val kirin = resolveDeviceModelGuideInfo(socModel = "kirin9010", hardware = "", board = "")
        assertEquals("hisilicon", kirin.vendor)
        assertEquals(CHIP_SUPPORT_UNSUPPORTED, kirin.chipSupportState)
        val exynos = resolveDeviceModelGuideInfo(socModel = "Exynos2400", hardware = "", board = "")
        assertEquals("samsung", exynos.vendor)
        assertEquals(CHIP_SUPPORT_UNSUPPORTED, exynos.chipSupportState)

        // Reverse cross-vendor conflict (MT6991 + Qualcomm SM7635 or hardware=qcom) MUST fail-closed
        // to needs_adaptation even when litertPluginBundled=true (never authorize LiteRT download!).
        val reverseConflict = resolveDeviceModelGuideInfo(
            socModel = "MT6991",
            hardware = "SM7635",
            board = "",
            litertPluginBundled = true,
        )
        assertEquals(CHIP_SUPPORT_NEEDS_ADAPTATION, reverseConflict.chipSupportState)
        assertEquals("unknown", reverseConflict.targetTag)
        val reverseQcomHw = resolveDeviceModelGuideInfo(
            socModel = "MT6991",
            hardware = "qcom",
            board = "",
            litertPluginBundled = true,
        )
        assertEquals(CHIP_SUPPORT_NEEDS_ADAPTATION, reverseQcomHw.chipSupportState)
        assertEquals("unknown", reverseQcomHw.targetTag)
    }

    @Test
    fun resolvesSnapdragon8EliteVariantsToV79() {
        val exact = resolveDeviceModelGuideInfo(
            socModel = "SM8750",
            hardware = "qcom",
            board = "sun",
            sysfsSocId = 618,
        )
        assertEquals("骁龙 8 至尊版", exact.chipNameZh)
        assertEquals("Snapdragon 8 Elite", exact.chipNameEn)
        assertEquals("qualcomm", exact.vendor)
        assertEquals("SM8750", exact.displaySocCode)
        assertEquals("qnn:v79", exact.targetTag)
        assertEquals("v79", exact.hexagonArch)
        assertEquals("verified", exact.supportTier)
        assertEquals(CHIP_SUPPORT_SUPPORTED, exact.chipSupportState)
        assertEquals("", exact.unsupportedReason)
        assertEquals("", exact.recommendedPackFilename)
        assertEquals("https://keanji-x.github.io/bellbird/download.html?chip=v79", exact.downloadUrl)

        val suffixed = resolveDeviceModelGuideInfo(
            socModel = "SM8750-AB",
            hardware = "qcom",
            board = "sun",
        )
        assertEquals("SM8750", suffixed.displaySocCode)
        assertEquals("qnn:v79", suffixed.targetTag)
        assertEquals(CHIP_SUPPORT_SUPPORTED, suffixed.chipSupportState)

        val pVariant = resolveDeviceModelGuideInfo(
            socModel = "",
            hardware = "qcom",
            board = "sun",
            sysfsSocId = 639,
        )
        assertEquals("SM8750P", pVariant.displaySocCode)
        assertEquals("qnn:v79", pVariant.targetTag)
        assertEquals(CHIP_SUPPORT_SUPPORTED, pVariant.chipSupportState)
    }

    @Test
    fun resolvesSm8650QTabletVariantToV75() {
        val tablet = resolveDeviceModelGuideInfo(
            socModel = "SM8650Q",
            hardware = "qcom",
            board = "pineapple",
            sysfsSocId = 696,
        )
        assertEquals("骁龙 8 Gen 3", tablet.chipNameZh)
        assertEquals("Snapdragon 8 Gen 3", tablet.chipNameEn)
        assertEquals("qualcomm", tablet.vendor)
        assertEquals("SM8650Q", tablet.displaySocCode)
        assertEquals("qnn:v75", tablet.targetTag)
        assertEquals("v75", tablet.hexagonArch)
        assertEquals("verified", tablet.supportTier)
        assertEquals(CHIP_SUPPORT_SUPPORTED, tablet.chipSupportState)
        assertEquals("", tablet.unsupportedReason)
        assertEquals("", tablet.recommendedPackFilename)
        assertEquals("https://keanji-x.github.io/bellbird/download.html?chip=v75", tablet.downloadUrl)

        val base = resolveDeviceModelGuideInfo(
            socModel = "SM8650",
            hardware = "qcom",
            board = "pineapple",
            sysfsSocId = 557,
        )
        assertEquals("SM8650", base.displaySocCode)
        assertEquals("qnn:v75", base.targetTag)
        assertEquals("v75", base.hexagonArch)
        assertEquals("verified", base.supportTier)
        assertEquals(CHIP_SUPPORT_SUPPORTED, base.chipSupportState)
        assertEquals("https://keanji-x.github.io/bellbird/download.html?chip=v75", base.downloadUrl)
    }

    @Test
    fun resolvesOtherSupportedFlagshipSocs() {
        val sm8950 = resolveDeviceModelGuideInfo(socModel = "SM8950", hardware = "qcom", board = "", sysfsSocId = 735)
        assertEquals("qualcomm", sm8950.vendor)
        assertEquals("qnn:v85", sm8950.targetTag)
        assertEquals("v85", sm8950.hexagonArch)
        assertEquals("compat", sm8950.supportTier)
        assertEquals(CHIP_SUPPORT_SUPPORTED, sm8950.chipSupportState)
        assertEquals("", sm8950.unsupportedReason)
        assertEquals("", sm8950.recommendedPackFilename)
        assertEquals("https://keanji-x.github.io/bellbird/download.html?chip=v85", sm8950.downloadUrl)

        val sm8975 = resolveDeviceModelGuideInfo(socModel = "SM8975", hardware = "qcom", board = "", sysfsSocId = 707)
        assertEquals("qualcomm", sm8975.vendor)
        assertEquals("qnn:v85", sm8975.targetTag)
        assertEquals("v85", sm8975.hexagonArch)
        assertEquals("compat", sm8975.supportTier)
        assertEquals(CHIP_SUPPORT_SUPPORTED, sm8975.chipSupportState)
        assertEquals("", sm8975.unsupportedReason)
        assertEquals("", sm8975.recommendedPackFilename)
        assertEquals("https://keanji-x.github.io/bellbird/download.html?chip=v85", sm8975.downloadUrl)

        val v81 = resolveDeviceModelGuideInfo(socModel = "SM8850", hardware = "qcom", board = "")
        assertEquals("qualcomm", v81.vendor)
        assertEquals("qnn:v81", v81.targetTag)
        assertEquals("v81", v81.hexagonArch)
        assertEquals("compat", v81.supportTier)
        assertEquals(CHIP_SUPPORT_SUPPORTED, v81.chipSupportState)
        assertEquals("", v81.unsupportedReason)
        assertEquals("", v81.recommendedPackFilename)
        assertEquals("https://keanji-x.github.io/bellbird/download.html?chip=v81", v81.downloadUrl)

        val v73 = resolveDeviceModelGuideInfo(socModel = "SM8550", hardware = "qcom", board = "")
        assertEquals("qualcomm", v73.vendor)
        assertEquals("qnn:v73", v73.targetTag)
        assertEquals("compat", v73.supportTier)
        assertEquals(CHIP_SUPPORT_SUPPORTED, v73.chipSupportState)
        assertEquals("", v73.unsupportedReason)
        assertEquals("", v73.recommendedPackFilename)
        assertEquals("https://keanji-x.github.io/bellbird/download.html?chip=v73", v73.downloadUrl)
    }

    @Test
    fun classifiesV69AndLegacyQualcommAsUnsupportedNoW4a16() {
        for (code in listOf("SM8475", "SM8450", "SM7475", "SM7550", "SM7635", "SM7450")) {
            val info = resolveDeviceModelGuideInfo(socModel = code, hardware = "qcom", board = "")
            assertEquals("vendor for $code", "qualcomm", info.vendor)
            assertEquals("targetTag for $code", "qnn:v69", info.targetTag)
            assertEquals("state for $code", CHIP_SUPPORT_UNSUPPORTED, info.chipSupportState)
            assertEquals("reason for $code", UNSUPPORTED_REASON_V69_NO_W4A16, info.unsupportedReason)
            assertEquals("https://keanji-x.github.io/bellbird/download.html?chip=v69", info.downloadUrl)
        }

        for (legacy in listOf("SM8350", "SM8250", "SM8150")) {
            val info = resolveDeviceModelGuideInfo(socModel = legacy, hardware = "qcom", board = "lahaina")
            assertEquals("vendor for $legacy", "qualcomm", info.vendor)
            assertEquals("display for $legacy", legacy, info.displaySocCode)
            assertEquals("state for $legacy", CHIP_SUPPORT_UNSUPPORTED, info.chipSupportState)
            assertEquals("reason for $legacy", UNSUPPORTED_REASON_V69_NO_W4A16, info.unsupportedReason)
            assertEquals("https://keanji-x.github.io/bellbird/download.html?chip=v69", info.downloadUrl)
        }
    }

    @Test
    fun classifiesMediaTekAndNonQualcommChipsAsUnsupported() {
        val mt6991 = resolveDeviceModelGuideInfo(
            socModel = "MT6991",
            hardware = "mt6991",
            board = "mt6991",
        )
        assertEquals("mediatek", mt6991.vendor)
        assertEquals("litert:npu", mt6991.targetTag)
        assertEquals("", mt6991.hexagonArch)
        assertEquals("compat", mt6991.supportTier)
        assertEquals(CHIP_SUPPORT_UNSUPPORTED, mt6991.chipSupportState)
        assertEquals(UNSUPPORTED_REASON_MEDIATEK_NPU_CLOSED, mt6991.unsupportedReason)
        assertEquals("MT6991", mt6991.displaySocCode)
        assertEquals("天玑 9400+", mt6991.chipNameZh)
        assertEquals("Dimensity 9400+", mt6991.chipNameEn)
        assertEquals("https://keanji-x.github.io/bellbird/download.html?chip=mt6991", mt6991.downloadUrl)

        val mt6989 = resolveDeviceModelGuideInfo(
            socModel = "MT6989",
            hardware = "mt6989_evb",
            board = "mt6989",
        )
        assertEquals("mediatek", mt6989.vendor)
        assertEquals(CHIP_SUPPORT_UNSUPPORTED, mt6989.chipSupportState)
        assertEquals(UNSUPPORTED_REASON_MEDIATEK_NPU_CLOSED, mt6989.unsupportedReason)
        assertEquals("https://keanji-x.github.io/bellbird/download.html?chip=mt6991", mt6989.downloadUrl)

        val vendorCases = listOf(
            Triple("Kirin 9010", "kirin9010", "hisilicon"),
            Triple("HI6250", "hi6250", "hisilicon"),
            Triple("HI36A0", "hi36a0", "hisilicon"),
            Triple("Exynos 2400", "s5e9945", "samsung"),
            Triple("S5E9945", "exynos", "samsung"),
            Triple("Google Tensor G4", "tensor", "google"),
            Triple("GS401", "zumapro", "google"),
            Triple("UMS9620", "unisoc", "unisoc"),
            Triple("Xring O1", "xring", "xiaomi"),
        )
        for ((socModel, hw, expectedVendor) in vendorCases) {
            val info = resolveDeviceModelGuideInfo(socModel = socModel, hardware = hw, board = "")
            assertEquals("vendor for $socModel", expectedVendor, info.vendor)
            assertEquals("state for $socModel", CHIP_SUPPORT_UNSUPPORTED, info.chipSupportState)
            assertEquals("reason for $socModel", UNSUPPORTED_REASON_NON_QUALCOMM_NPU, info.unsupportedReason)
        }
    }

    @Test
    fun detectOnlyAndUnknownChipsRequireAdaptationAndNeverFalsePositiveVendor() {
        for (code in listOf("SM8635", "SM8735", "SM7675")) {
            val info = resolveDeviceModelGuideInfo(
                socModel = code,
                hardware = "qcom",
                board = "",
            )
            assertEquals("qualcomm", info.vendor)
            assertEquals("qnn:v73", info.targetTag)
            assertEquals("detect_only", info.supportTier)
            assertEquals(CHIP_SUPPORT_NEEDS_ADAPTATION, info.chipSupportState)
            assertEquals("", info.unsupportedReason)
            assertEquals(MODEL_GUIDE_OTHER_URL, info.downloadUrl)
        }

        val sm7675Real = resolveDeviceModelGuideInfo(
            socModel = "SM7675",
            hardware = "qcom",
            board = "pineapple",
            sysfsSocId = 632,
        )
        assertEquals("SM7675", sm7675Real.displaySocCode)
        assertEquals("qualcomm", sm7675Real.vendor)
        assertEquals("qnn:v73", sm7675Real.targetTag)
        assertEquals("detect_only", sm7675Real.supportTier)
        assertEquals(CHIP_SUPPORT_NEEDS_ADAPTATION, sm7675Real.chipSupportState)
        assertEquals(MODEL_GUIDE_OTHER_URL, sm7675Real.downloadUrl)

        val unknownSm = resolveDeviceModelGuideInfo(
            socModel = "SM9999",
            hardware = "qcom",
            board = "pineapple_next",
        )
        assertEquals("qualcomm", unknownSm.vendor)
        assertEquals("unknown", unknownSm.targetTag)
        assertEquals("unknown", unknownSm.supportTier)
        assertEquals(CHIP_SUPPORT_NEEDS_ADAPTATION, unknownSm.chipSupportState)
        assertEquals("", unknownSm.unsupportedReason)
        assertEquals("SM9999", unknownSm.displaySocCode)
        assertEquals(MODEL_GUIDE_OTHER_URL, unknownSm.downloadUrl)

        val emptyProps = resolveDeviceModelGuideInfo(
            socModel = "",
            hardware = "qcom",
            board = "unknown",
        )
        assertEquals("qualcomm", emptyProps.vendor)
        assertEquals(CHIP_SUPPORT_NEEDS_ADAPTATION, emptyProps.chipSupportState)
        assertEquals("", emptyProps.unsupportedReason)
        assertEquals(MODEL_GUIDE_OTHER_URL, emptyProps.downloadUrl)

        // Ensure strict word boundaries don't false-positive Qualcomm-like or arbitrary strings.
        val nonVendorWord = resolveDeviceModelGuideInfo(
            socModel = "SM9000",
            hardware = "tension_board",
            board = "shing_dev",
        )
        assertEquals("qualcomm", nonVendorWord.vendor)
        assertEquals(CHIP_SUPPORT_NEEDS_ADAPTATION, nonVendorWord.chipSupportState)

        // Cross-field vendor conflict (SM8750 + hardware=mt6991) MUST fail-closed.
        val crossVendorConflict = resolveDeviceModelGuideInfo(
            socModel = "SM8750",
            hardware = "mt6991",
            board = "sun",
        )
        assertEquals(CHIP_SUPPORT_NEEDS_ADAPTATION, crossVendorConflict.chipSupportState)
    }

    @Test
    fun toMapExposesNewReadOnlyChipClassificationFields() {
        val map = resolveDeviceModelGuideInfo(
            socModel = "MT6991",
            hardware = "mt6991",
            board = "mt6991",
        ).toMap()
        assertEquals("mediatek", map["vendor"])
        assertEquals(CHIP_SUPPORT_UNSUPPORTED, map["chipSupportState"])
        assertEquals(UNSUPPORTED_REASON_MEDIATEK_NPU_CLOSED, map["unsupportedReason"])
        assertEquals(false, map["litertPluginBundled"])
    }

    @Test
    fun litertPluginBundledEnablesMt6991AndNonQualcommSelfProbeWithoutAffectingQualcomm() {
        // Registered MT6991 with LiteRT plugin bundled -> supported (litert:npu).
        val mt6991WithLitert = resolveDeviceModelGuideInfo(
            socModel = "MT6991",
            hardware = "mt6991",
            board = "mt6991",
            litertPluginBundled = true,
        )
        assertEquals("mediatek", mt6991WithLitert.vendor)
        assertEquals("litert:npu", mt6991WithLitert.targetTag)
        assertEquals("", mt6991WithLitert.hexagonArch)
        assertEquals("compat", mt6991WithLitert.supportTier)
        assertEquals(CHIP_SUPPORT_SUPPORTED, mt6991WithLitert.chipSupportState)
        assertEquals("", mt6991WithLitert.unsupportedReason)
        assertEquals(true, mt6991WithLitert.toMap()["litertPluginBundled"])

        // Registered MT8799 alias (REDMI K Pad, board.platform=mt6991) resolves to mt6991 (litert:npu).
        val mt8799WithLitert = resolveDeviceModelGuideInfo(
            socModel = "MT8799",
            hardware = "mt8799",
            board = "mt6991",
            boardPlatform = "mt6991",
            litertPluginBundled = true,
        )
        assertEquals("mediatek", mt8799WithLitert.vendor)
        assertEquals("litert:npu", mt8799WithLitert.targetTag)
        assertEquals("", mt8799WithLitert.hexagonArch)
        assertEquals("compat", mt8799WithLitert.supportTier)
        assertEquals(CHIP_SUPPORT_SUPPORTED, mt8799WithLitert.chipSupportState)
        assertEquals("", mt8799WithLitert.unsupportedReason)
        assertEquals("MT8799", mt8799WithLitert.displaySocCode)
        assertEquals("https://keanji-x.github.io/bellbird/download.html?chip=mt6991", mt8799WithLitert.downloadUrl)

        // Unregistered MediaTek & Google Tensor (AllowSelfProbe) with LiteRT plugin bundled -> supported.
        val mt6989 = resolveDeviceModelGuideInfo(
            socModel = "MT6989",
            hardware = "mt6989_evb",
            board = "mt6989",
            litertPluginBundled = true,
        )
        assertEquals("mediatek", mt6989.vendor)
        assertEquals("", mt6989.hexagonArch)
        assertEquals("self_probe", mt6989.supportTier)
        assertEquals(CHIP_SUPPORT_SUPPORTED, mt6989.chipSupportState)
        assertEquals("", mt6989.unsupportedReason)
        assertTrue(mt6989.litertPluginBundled)

        val tensor = resolveDeviceModelGuideInfo(
            socModel = "Google Tensor G4",
            hardware = "tensor",
            board = "zumapro",
            litertPluginBundled = true,
        )
        assertEquals("google", tensor.vendor)
        assertEquals("", tensor.hexagonArch)
        assertEquals("self_probe", tensor.supportTier)
        assertEquals(CHIP_SUPPORT_SUPPORTED, tensor.chipSupportState)
        assertTrue(tensor.litertPluginBundled)

        // Non-Qualcomm vendors without a LiteRT NPU runtime (Kirin / Exynos / UNISOC)
        // MUST stay unsupported even when litertPluginBundled=true so users never
        // download a 1.93 GiB litert_npu bbpack that fails closed at runtime.
        val kirin = resolveDeviceModelGuideInfo(
            socModel = "kirin9010",
            hardware = "",
            board = "",
            litertPluginBundled = true,
        )
        assertEquals("hisilicon", kirin.vendor)
        assertEquals("unsupported", kirin.supportTier)
        assertEquals(CHIP_SUPPORT_UNSUPPORTED, kirin.chipSupportState)
        assertEquals(UNSUPPORTED_REASON_NON_QUALCOMM_NPU, kirin.unsupportedReason)

        val exynos = resolveDeviceModelGuideInfo(
            socModel = "Exynos2400",
            hardware = "",
            board = "",
            litertPluginBundled = true,
        )
        assertEquals("samsung", exynos.vendor)
        assertEquals("unsupported", exynos.supportTier)
        assertEquals(CHIP_SUPPORT_UNSUPPORTED, exynos.chipSupportState)

        val unisoc = resolveDeviceModelGuideInfo(
            socModel = "UMS9620",
            hardware = "unisoc",
            board = "",
            litertPluginBundled = true,
        )
        assertEquals("unisoc", unisoc.vendor)
        assertEquals("unsupported", unisoc.supportTier)
        assertEquals(CHIP_SUPPORT_UNSUPPORTED, unisoc.chipSupportState)

        // Qualcomm v69 / legacy / detect_only / unknown / conflict MUST stay fail-closed.
        val v69 = resolveDeviceModelGuideInfo(
            socModel = "SM8475",
            hardware = "qcom",
            board = "taro",
            litertPluginBundled = true,
        )
        assertEquals(CHIP_SUPPORT_UNSUPPORTED, v69.chipSupportState)
        assertEquals(UNSUPPORTED_REASON_V69_NO_W4A16, v69.unsupportedReason)

        val legacyQcom = resolveDeviceModelGuideInfo(
            socModel = "SM8350",
            hardware = "qcom",
            board = "lahaina",
            litertPluginBundled = true,
        )
        assertEquals(CHIP_SUPPORT_UNSUPPORTED, legacyQcom.chipSupportState)

        val detectOnly = resolveDeviceModelGuideInfo(
            socModel = "SM8635",
            hardware = "qcom",
            board = "",
            litertPluginBundled = true,
        )
        assertEquals(CHIP_SUPPORT_NEEDS_ADAPTATION, detectOnly.chipSupportState)

        val unknownQcom = resolveDeviceModelGuideInfo(
            socModel = "SM9999",
            hardware = "qcom",
            board = "pineapple_next",
            litertPluginBundled = true,
        )
        assertEquals(CHIP_SUPPORT_NEEDS_ADAPTATION, unknownQcom.chipSupportState)

        val conflict = resolveDeviceModelGuideInfo(
            socModel = "SM8750",
            hardware = "mt6991",
            board = "sun",
            litertPluginBundled = true,
        )
        assertEquals("", conflict.vendor)
        assertEquals(CHIP_SUPPORT_NEEDS_ADAPTATION, conflict.chipSupportState)

        val empty = resolveDeviceModelGuideInfo(
            socModel = "",
            hardware = "",
            board = "",
            litertPluginBundled = true,
        )
        assertEquals("", empty.vendor)
        assertEquals(CHIP_SUPPORT_NEEDS_ADAPTATION, empty.chipSupportState)
    }

    @Test
    fun sysfsConflictOverridesSpoofedFlagshipToken() {
        val conflicted = resolveDeviceModelGuideInfo(
            socModel = "SM8750",
            hardware = "qcom",
            board = "",
            sysfsSocId = 636, // SM7635 (detect_only, v69 -> unsupported)
        )
        assertEquals("SM7635", conflicted.displaySocCode)
        assertEquals("detect_only", conflicted.supportTier)
        assertEquals(CHIP_SUPPORT_UNSUPPORTED, conflicted.chipSupportState)
        assertEquals(UNSUPPORTED_REASON_V69_NO_W4A16, conflicted.unsupportedReason)
        assertEquals("", conflicted.recommendedPackFilename)
    }

    @Test
    fun externalUrlAllowlistPermitsOnlyBellbirdHttpsUrls() {
        assertTrue(isAllowedExternalUrl("https://keanji-x.github.io/bellbird/download.html"))
        assertTrue(isAllowedExternalUrl("https://keanji-x.github.io/bellbird/download.html?chip=v85"))
        assertTrue(isAllowedExternalUrl("https://keanji-x.github.io/bellbird/download.html?chip=v81"))
        assertTrue(isAllowedExternalUrl("https://keanji-x.github.io/bellbird/download.html?chip=v79"))
        assertTrue(isAllowedExternalUrl("https://keanji-x.github.io/bellbird/download.html?chip=v75"))
        assertTrue(isAllowedExternalUrl("https://keanji-x.github.io/bellbird/download.html?chip=v73"))
        assertTrue(isAllowedExternalUrl("https://keanji-x.github.io/bellbird/download.html?chip=v69"))
        assertTrue(isAllowedExternalUrl("https://keanji-x.github.io/bellbird/download.html?chip=mt6991"))
        assertTrue(isAllowedExternalUrl("https://keanji-x.github.io/bellbird/download.html?chip=other"))
        assertTrue(isAllowedExternalUrl("https://keanji-x.github.io/bellbird/"))
        assertTrue(isAllowedExternalUrl("https://github.com/keanji-x/bellbird/releases"))
        assertTrue(isAllowedExternalUrl("HTTPS://KEANJI-X.GITHUB.IO/bellbird/download.html"))

        // Reject insecure schemes, non-allowlisted hosts, userinfo, traversal, whitespace.
        assertFalse(isAllowedExternalUrl(null))
        assertFalse(isAllowedExternalUrl(""))
        assertFalse(isAllowedExternalUrl("http://keanji-x.github.io/bellbird/download.html"))
        assertFalse(isAllowedExternalUrl("file:///etc/passwd"))
        assertFalse(isAllowedExternalUrl("javascript:alert(1)"))
        assertFalse(isAllowedExternalUrl("intent://keanji-x.github.io/bellbird"))
        assertFalse(isAllowedExternalUrl("https://evil.example.com/bellbird/download.html"))
        assertFalse(isAllowedExternalUrl("https://keanji-x.github.io.evil.com/bellbird/download.html"))
        assertFalse(isAllowedExternalUrl("https://keanji-x.github.io/other-repo/index.html"))
        assertFalse(isAllowedExternalUrl("https://github.com/other/bellbird/releases"))
        assertFalse(isAllowedExternalUrl("https://user@keanji-x.github.io/bellbird/download.html"))
        assertFalse(isAllowedExternalUrl("https://keanji-x.github.io/bellbird/../other"))
        assertFalse(isAllowedExternalUrl("https://keanji-x.github.io/bellbird/download.html extra"))
    }

    @Test
    fun strictTokenBoundaryRejectsLooseSuffixAndHardwareBoardModelScanning() {
        assertTrue(matchesModelToken("SM8750", "SM8750"))
        assertTrue(matchesModelToken("sm8750-ab", "SM8750"))
        assertTrue(matchesModelToken("Qualcomm SM8650Q", "SM8650Q"))
        assertFalse(matchesModelToken("SM8750X", "SM8750"))
        assertFalse(matchesModelToken("SM8650QQ", "SM8650Q"))
        assertFalse(matchesModelToken("XSM8750", "SM8750"))
        assertFalse(matchesModelToken("SM87500", "SM8750"))

        // Unregistered single-letter suffix (SM8750X) must NOT be guessed as SM8750.
        val unknownSuffix = resolveDeviceModelGuideInfo(
            socModel = "SM8750X",
            hardware = "qcom",
            board = "",
        )
        assertEquals("qualcomm", unknownSuffix.vendor)
        assertEquals("unknown", unknownSuffix.targetTag)
        assertEquals("unknown", unknownSuffix.supportTier)
        assertEquals(CHIP_SUPPORT_NEEDS_ADAPTATION, unknownSuffix.chipSupportState)

        // Unregistered suffix alone with numeric soc_id must NOT authorize SM8750.
        val unknownSuffixWithSysfs = resolveDeviceModelGuideInfo(
            socModel = "SM8750X",
            hardware = "",
            board = "",
            sysfsSocId = 618,
        )
        assertEquals("", unknownSuffixWithSysfs.vendor)
        assertEquals("unknown", unknownSuffixWithSysfs.targetTag)
        assertEquals(CHIP_SUPPORT_NEEDS_ADAPTATION, unknownSuffixWithSysfs.chipSupportState)

        // hardware/board carrying SM8750 must NOT match registered model token or authorize soc_id.
        val hwOnly = resolveDeviceModelGuideInfo(
            socModel = "",
            hardware = "SM8750",
            board = "",
        )
        assertEquals("qualcomm", hwOnly.vendor)
        assertEquals("unknown", hwOnly.targetTag)
        assertEquals(CHIP_SUPPORT_NEEDS_ADAPTATION, hwOnly.chipSupportState)

        val boardOnly = resolveDeviceModelGuideInfo(
            socModel = "",
            hardware = "",
            board = "SM8750",
            sysfsSocId = 618,
        )
        assertEquals("", boardOnly.vendor)
        assertEquals("unknown", boardOnly.targetTag)
        assertEquals(CHIP_SUPPORT_NEEDS_ADAPTATION, boardOnly.chipSupportState)

        // socMachine IS scanned as a model field.
        val machineMatch = resolveDeviceModelGuideInfo(
            socModel = "",
            hardware = "qcom",
            board = "",
            socMachine = "SM8750-AB",
        )
        assertEquals("qualcomm", machineMatch.vendor)
        assertEquals("SM8750", machineMatch.displaySocCode)
        assertEquals("qnn:v79", machineMatch.targetTag)
        assertEquals(CHIP_SUPPORT_SUPPORTED, machineMatch.chipSupportState)
    }

    @Test
    fun multipleDistinctModelsInSingleFieldOrAcrossModelAndMachineConflict() {
        val multiInModel = resolveDeviceModelGuideInfo(
            socModel = "SM8650 / SM8750",
            hardware = "qcom",
            board = "",
            litertPluginBundled = true,
        )
        assertEquals("", multiInModel.vendor)
        assertEquals("unknown", multiInModel.targetTag)
        assertEquals("", multiInModel.hexagonArch)
        assertEquals("unknown", multiInModel.supportTier)
        assertEquals(CHIP_SUPPORT_NEEDS_ADAPTATION, multiInModel.chipSupportState)
        assertEquals("", multiInModel.unsupportedReason)
        assertEquals(MODEL_GUIDE_OTHER_URL, multiInModel.downloadUrl)

        val multiInMachine = resolveDeviceModelGuideInfo(
            socModel = "",
            hardware = "qcom",
            board = "",
            socMachine = "SM8650 SM8750",
        )
        assertEquals("", multiInMachine.vendor)
        assertEquals("unknown", multiInMachine.targetTag)
        assertEquals(CHIP_SUPPORT_NEEDS_ADAPTATION, multiInMachine.chipSupportState)

        val modelVsMachine = resolveDeviceModelGuideInfo(
            socModel = "SM8650",
            hardware = "qcom",
            board = "",
            socMachine = "SM8750",
            sysfsSocId = 557,
        )
        assertEquals("", modelVsMachine.vendor)
        assertEquals("unknown", modelVsMachine.targetTag)
        assertEquals("", modelVsMachine.hexagonArch)
        assertEquals("unknown", modelVsMachine.supportTier)
        assertEquals(CHIP_SUPPORT_NEEDS_ADAPTATION, modelVsMachine.chipSupportState)
        assertEquals(MODEL_GUIDE_OTHER_URL, modelVsMachine.downloadUrl)
    }

    @Test
    fun boardIsolationAndExtendedVendorSignalsAndAsciiSocIdParser() {
        // ro.product.board=qcom must NOT count as positive Qualcomm vendor evidence.
        val boardQcomOnly = resolveDeviceModelGuideInfo(
            socModel = "",
            hardware = "",
            board = "qcom",
            sysfsSocId = 618,
        )
        assertEquals("", boardQcomOnly.vendor)
        assertEquals("unknown", boardQcomOnly.targetTag)
        assertEquals(CHIP_SUPPORT_NEEDS_ADAPTATION, boardQcomOnly.chipSupportState)

        // Arbitrary SM8750 in hardware MUST NOT authorize numeric sysfs soc_id=618.
        val hwSm8750WithSysfs = resolveDeviceModelGuideInfo(
            socModel = "",
            hardware = "SM8750",
            board = "",
            sysfsSocId = 618,
        )
        assertEquals("unknown", hwSm8750WithSysfs.targetTag)
        assertEquals(CHIP_SUPPORT_NEEDS_ADAPTATION, hwSm8750WithSysfs.chipSupportState)

        // New optional socManufacturer / socFamily / boardPlatform signals authorize numeric soc_id.
        val fromManufacturer = resolveDeviceModelGuideInfo(
            socModel = "",
            hardware = "",
            board = "",
            sysfsSocId = 618,
            socManufacturer = "QTI",
        )
        assertEquals("qualcomm", fromManufacturer.vendor)
        assertEquals("qnn:v79", fromManufacturer.targetTag)
        assertEquals(CHIP_SUPPORT_SUPPORTED, fromManufacturer.chipSupportState)

        val fromFamily = resolveDeviceModelGuideInfo(
            socModel = "",
            hardware = "",
            board = "",
            sysfsSocId = 696,
            socFamily = "Snapdragon",
        )
        assertEquals("SM8650Q", fromFamily.displaySocCode)
        assertEquals("qnn:v75", fromFamily.targetTag)
        assertEquals(CHIP_SUPPORT_SUPPORTED, fromFamily.chipSupportState)

        // Contrasted with board="qcom" above, explicit boardPlatform="qcom" authorizes numeric soc_id.
        val fromBoardPlatform = resolveDeviceModelGuideInfo(
            socModel = "",
            hardware = "",
            board = "",
            sysfsSocId = 618,
            boardPlatform = "qcom",
        )
        assertEquals("qualcomm", fromBoardPlatform.vendor)
        assertEquals("qnn:v79", fromBoardPlatform.targetTag)
        assertEquals(CHIP_SUPPORT_SUPPORTED, fromBoardPlatform.chipSupportState)

        // Strict ASCII positive integer soc_id parser.
        assertEquals(618, parseAsciiPositiveSocId("618"))
        assertEquals(519, parseAsciiPositiveSocId("  +519\n"))
        assertEquals(519, parseAsciiPositiveSocId("00519"))
        assertEquals(Int.MAX_VALUE, parseAsciiPositiveSocId(Int.MAX_VALUE.toString()))
        assertEquals(null, parseAsciiPositiveSocId(null))
        assertEquals(null, parseAsciiPositiveSocId(""))
        assertEquals(null, parseAsciiPositiveSocId("+"))
        assertEquals(null, parseAsciiPositiveSocId("0"))
        assertEquals(null, parseAsciiPositiveSocId("+0"))
        assertEquals(null, parseAsciiPositiveSocId("-519"))
        assertEquals(null, parseAsciiPositiveSocId("++519"))
        assertEquals(null, parseAsciiPositiveSocId("６１８"))
        assertEquals(null, parseAsciiPositiveSocId("519a"))
        assertEquals(null, parseAsciiPositiveSocId("2147483648"))
        assertEquals(null, parseAsciiPositiveSocId("999999999999999"))
    }

    @Test
    fun multiNonQualcommVendorConflictAndRockchipClassification() {
        // Multi-non-Qualcomm vendors in one field must fail-closed even with litertPluginBundled=true.
        val multiOneField = resolveDeviceModelGuideInfo(
            socModel = "",
            hardware = "",
            board = "",
            litertPluginBundled = true,
            socManufacturer = "MediaTek Samsung",
        )
        assertEquals("", multiOneField.vendor)
        assertEquals("unknown", multiOneField.targetTag)
        assertEquals("unknown", multiOneField.supportTier)
        assertEquals(CHIP_SUPPORT_NEEDS_ADAPTATION, multiOneField.chipSupportState)
        assertEquals("", multiOneField.unsupportedReason)
        assertEquals(MODEL_GUIDE_OTHER_URL, multiOneField.downloadUrl)

        // Registered non-Qualcomm token vs different non-Qualcomm vendor in hardware must conflict.
        val mt6991VsExynos = resolveDeviceModelGuideInfo(
            socModel = "MT6991",
            hardware = "exynos",
            board = "",
            litertPluginBundled = true,
        )
        assertEquals("", mt6991VsExynos.vendor)
        assertEquals("unknown", mt6991VsExynos.targetTag)
        assertEquals("unknown", mt6991VsExynos.supportTier)
        assertEquals(CHIP_SUPPORT_NEEDS_ADAPTATION, mt6991VsExynos.chipSupportState)
        assertEquals("", mt6991VsExynos.unsupportedReason)

        // Build.BOARD (ro.product.board) must be completely isolated from vendor identification,
        // conflict detection, and LiteRT self_probe authorization.
        val boardMtkOnly = resolveDeviceModelGuideInfo(
            socModel = "",
            hardware = "",
            board = "mt6991",
            litertPluginBundled = true,
        )
        assertEquals("", boardMtkOnly.vendor)
        assertEquals("unknown", boardMtkOnly.targetTag)
        assertEquals("unknown", boardMtkOnly.supportTier)
        assertEquals(CHIP_SUPPORT_NEEDS_ADAPTATION, boardMtkOnly.chipSupportState)

        // Word-prefix alignment with Rust HAL (e.g. ums512 matches UMS<digit>).
        assertTrue(hasWordPrefixToken("ums512", "UMS"))
        assertTrue(hasWordPrefixToken("mt6991_evb", "MT6"))
        assertTrue(hasWordPrefixToken("rk3588s", "RK35"))
        assertFalse(hasWordPrefixToken("s5ex", "S5E"))
        assertFalse(hasWordPrefixToken("myrk3588", "RK35"))

        val mt6991VsUms512 = resolveDeviceModelGuideInfo(
            socModel = "MT6991",
            hardware = "ums512",
            board = "",
            litertPluginBundled = true,
        )
        assertEquals("", mt6991VsUms512.vendor)
        assertEquals("unknown", mt6991VsUms512.targetTag)
        assertEquals(CHIP_SUPPORT_NEEDS_ADAPTATION, mt6991VsUms512.chipSupportState)

        val sm8750VsUms512 = resolveDeviceModelGuideInfo(
            socModel = "SM8750",
            hardware = "ums512",
            board = "",
        )
        assertEquals("", sm8750VsUms512.vendor)
        assertEquals("unknown", sm8750VsUms512.targetTag)
        assertEquals(CHIP_SUPPORT_NEEDS_ADAPTATION, sm8750VsUms512.chipSupportState)

        // Rockchip must classify as unsupported non_qualcomm_npu even with litertPluginBundled=true.
        val rk3588 = resolveDeviceModelGuideInfo(
            socModel = "RK3588S",
            hardware = "rockchip",
            board = "",
            litertPluginBundled = true,
        )
        assertEquals("rockchip", rk3588.vendor)
        assertEquals("unsupported", rk3588.supportTier)
        assertEquals(CHIP_SUPPORT_UNSUPPORTED, rk3588.chipSupportState)
        assertEquals(UNSUPPORTED_REASON_NON_QUALCOMM_NPU, rk3588.unsupportedReason)
    }

    @Test
    fun displayOnlyNonQualcommAliasesNeverEnableLitertSelfProbe() {
        val aliasOnlyCases = listOf(
            Triple("GS401", "google", UNSUPPORTED_REASON_NON_QUALCOMM_NPU),
            Triple("MT1234", "mediatek", UNSUPPORTED_REASON_MEDIATEK_NPU_CLOSED),
            Triple("HELIO", "mediatek", UNSUPPORTED_REASON_MEDIATEK_NPU_CLOSED),
            Triple("TENSORBOARD", "google", UNSUPPORTED_REASON_NON_QUALCOMM_NPU),
        )
        for ((token, expectedVendor, expectedReason) in aliasOnlyCases) {
            val info = resolveDeviceModelGuideInfo(
                socModel = token,
                hardware = "",
                board = "",
                litertPluginBundled = true,
            )
            assertEquals("vendor for $token", expectedVendor, info.vendor)
            assertEquals("supportTier for $token", "unsupported", info.supportTier)
            assertEquals("state for $token", CHIP_SUPPORT_UNSUPPORTED, info.chipSupportState)
            assertEquals("reason for $token", expectedReason, info.unsupportedReason)
        }

        // Upgrading display-only alias when another primary field carries HAL auth evidence.
        val gs401WithGoogle = resolveDeviceModelGuideInfo(
            socModel = "GS401",
            hardware = "Google",
            board = "",
            litertPluginBundled = true,
        )
        assertEquals("google", gs401WithGoogle.vendor)
        assertEquals("self_probe", gs401WithGoogle.supportTier)
        assertEquals(CHIP_SUPPORT_SUPPORTED, gs401WithGoogle.chipSupportState)
    }

    @Test
    fun canonicalSocCodeTracksRegisteredResolutionAndFailsClosed() {
        val mt8799 = resolveDeviceModelGuideInfo(
            socModel = "MT8799",
            hardware = "mt8799",
            board = "mt6991",
            litertPluginBundled = true,
        )
        assertEquals("MT8799", mt8799.displaySocCode)
        assertEquals("MT6991", mt8799.canonicalSocCode)
        assertFalse(mt8799.toMap().containsKey("canonicalSocCode"))

        val sm8750 = resolveDeviceModelGuideInfo(
            socModel = "SM8750-AB",
            hardware = "qcom",
            board = "sun",
        )
        assertEquals("SM8750", sm8750.canonicalSocCode)

        val sysfsDowngrade = resolveDeviceModelGuideInfo(
            socModel = "SM8750",
            hardware = "qcom",
            board = "",
            sysfsSocId = 636, // SM7635 (detect_only, v69 -> unsupported)
        )
        assertEquals("SM7635", sysfsDowngrade.displaySocCode)
        assertEquals("SM7635", sysfsDowngrade.canonicalSocCode)

        val conflict = resolveDeviceModelGuideInfo(
            socModel = "MT8799",
            hardware = "ums512",
            board = "mt6991",
            litertPluginBundled = true,
        )
        assertEquals(CHIP_SUPPORT_NEEDS_ADAPTATION, conflict.chipSupportState)
        assertEquals("", conflict.canonicalSocCode)

        val unregisteredMtk = resolveDeviceModelGuideInfo(
            socModel = "MT6897",
            hardware = "mt6897",
            board = "mt6897",
            litertPluginBundled = true,
        )
        assertEquals("mediatek", unregisteredMtk.vendor)
        assertEquals("", unregisteredMtk.canonicalSocCode)
    }
}
