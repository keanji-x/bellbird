package io.bellbird.tts

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class DeviceModelGuideTest {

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
        assertEquals("SM8750", exact.displaySocCode)
        assertEquals("qnn:v79", exact.targetTag)
        assertEquals("v79", exact.hexagonArch)
        assertEquals("verified", exact.supportTier)
        assertEquals("", exact.recommendedPackFilename)
        assertEquals("https://keanji-x.github.io/bellbird/download.html?chip=v79", exact.downloadUrl)

        val suffixed = resolveDeviceModelGuideInfo(
            socModel = "SM8750-AB",
            hardware = "qcom",
            board = "sun",
        )
        assertEquals("SM8750", suffixed.displaySocCode)
        assertEquals("qnn:v79", suffixed.targetTag)

        val pVariant = resolveDeviceModelGuideInfo(
            socModel = "",
            hardware = "qcom",
            board = "sun",
            sysfsSocId = 639,
        )
        assertEquals("SM8750P", pVariant.displaySocCode)
        assertEquals("qnn:v79", pVariant.targetTag)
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
        assertEquals("SM8650Q", tablet.displaySocCode)
        assertEquals("qnn:v75", tablet.targetTag)
        assertEquals("v75", tablet.hexagonArch)
        assertEquals("compat", tablet.supportTier)
        assertEquals("", tablet.recommendedPackFilename)
        assertEquals("https://keanji-x.github.io/bellbird/download.html?chip=v75", tablet.downloadUrl)
    }

    @Test
    fun resolvesOtherSupportedFlagshipSocs() {
        val v81 = resolveDeviceModelGuideInfo(socModel = "SM8850", hardware = "qcom", board = "")
        assertEquals("qnn:v81", v81.targetTag)
        assertEquals("", v81.recommendedPackFilename)
        assertEquals(MODEL_GUIDE_OTHER_URL, v81.downloadUrl)

        val v73 = resolveDeviceModelGuideInfo(socModel = "SM8550", hardware = "qcom", board = "")
        assertEquals("qnn:v73", v73.targetTag)
        assertEquals("", v73.recommendedPackFilename)
        assertEquals("https://keanji-x.github.io/bellbird/download.html?chip=v73", v73.downloadUrl)

        val v69Plus = resolveDeviceModelGuideInfo(socModel = "SM8475", hardware = "qcom", board = "")
        assertEquals("qnn:v69", v69Plus.targetTag)
        assertEquals("verified", v69Plus.supportTier)
        assertEquals("", v69Plus.recommendedPackFilename)
        assertEquals("https://keanji-x.github.io/bellbird/download.html?chip=v69", v69Plus.downloadUrl)

        val v69 = resolveDeviceModelGuideInfo(socModel = "SM8450", hardware = "qcom", board = "")
        assertEquals("qnn:v69", v69.targetTag)
        assertEquals("", v69.recommendedPackFilename)
        assertEquals("https://keanji-x.github.io/bellbird/download.html?chip=v69", v69.downloadUrl)
    }

    @Test
    fun detectOnlyAndUnknownChipsRecommendBellbirdDetectApk() {
        val detectOnly = resolveDeviceModelGuideInfo(
            socModel = "SM8635",
            hardware = "qcom",
            board = "",
        )
        assertEquals("骁龙 8s Gen 3", detectOnly.chipNameZh)
        assertEquals("Snapdragon 8s Gen 3", detectOnly.chipNameEn)
        assertEquals("qnn:v73", detectOnly.targetTag)
        assertEquals("detect_only", detectOnly.supportTier)
        assertEquals("", detectOnly.recommendedPackFilename)
        assertEquals(MODEL_GUIDE_OTHER_URL, detectOnly.downloadUrl)

        val mediatek = resolveDeviceModelGuideInfo(
            socModel = "MT6991",
            hardware = "mt6991",
            board = "mt6991",
        )
        assertEquals("unknown", mediatek.targetTag)
        assertEquals("unknown", mediatek.supportTier)
        assertEquals("MT6991", mediatek.displaySocCode)
        assertEquals("", mediatek.chipNameZh)
        assertEquals("", mediatek.chipNameEn)
        assertEquals("", mediatek.recommendedPackFilename)
        assertEquals(MODEL_GUIDE_OTHER_URL, mediatek.downloadUrl)
    }

    @Test
    fun sysfsConflictOverridesSpoofedFlagshipToken() {
        val conflicted = resolveDeviceModelGuideInfo(
            socModel = "SM8750",
            hardware = "qcom",
            board = "",
            sysfsSocId = 636, // SM7635 (detect_only)
        )
        assertEquals("SM7635", conflicted.displaySocCode)
        assertEquals("detect_only", conflicted.supportTier)
        assertEquals("", conflicted.recommendedPackFilename)
    }

    @Test
    fun externalUrlAllowlistPermitsOnlyBellbirdHttpsUrls() {
        assertTrue(isAllowedExternalUrl("https://keanji-x.github.io/bellbird/download.html"))
        assertTrue(isAllowedExternalUrl("https://keanji-x.github.io/bellbird/download.html?chip=v79"))
        assertTrue(isAllowedExternalUrl("https://keanji-x.github.io/bellbird/download.html?chip=v75"))
        assertTrue(isAllowedExternalUrl("https://keanji-x.github.io/bellbird/download.html?chip=v73"))
        assertTrue(isAllowedExternalUrl("https://keanji-x.github.io/bellbird/download.html?chip=v69"))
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
}
