package io.bellbird.tts

import io.bellbird.tts.packaging.GITHUB_PAGES_MANIFEST_URL
import io.bellbird.tts.packaging.HUGGINGFACE_MANIFEST_URL
import io.bellbird.tts.packaging.MODELSCOPE_CN_MANIFEST_URL
import io.bellbird.tts.packaging.isAllowedBellbirdWebUrl
import io.bellbird.tts.packaging.isAllowedDownloadRedirectUrl
import io.bellbird.tts.packaging.isDownloadableModelFilename
import io.bellbird.tts.packaging.isSafeModelFilename
import io.bellbird.tts.packaging.isSafeRelativeRepoPath
import io.bellbird.tts.packaging.isValidSha256Hex
import io.bellbird.tts.packaging.parseModelCatalogJson
import io.bellbird.tts.packaging.resolveModelScopeCnUrl
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class ModelCatalogPolicyTest {

    @Test
    fun manifestConstantsAreAllowlisted() {
        assertTrue(isAllowedBellbirdWebUrl(MODELSCOPE_CN_MANIFEST_URL))
        assertTrue(isAllowedBellbirdWebUrl(HUGGINGFACE_MANIFEST_URL))
        assertTrue(isAllowedBellbirdWebUrl(GITHUB_PAGES_MANIFEST_URL))
        assertTrue(isAllowedDownloadRedirectUrl(MODELSCOPE_CN_MANIFEST_URL))
        assertTrue(isAllowedDownloadRedirectUrl(HUGGINGFACE_MANIFEST_URL))
        assertTrue(isAllowedDownloadRedirectUrl(GITHUB_PAGES_MANIFEST_URL))
    }

    @Test
    fun webAllowlistAcceptsCanonicalBellbirdHosts() {
        assertTrue(isAllowedBellbirdWebUrl("https://keanji-x.github.io/bellbird"))
        assertTrue(isAllowedBellbirdWebUrl("https://keanji-x.github.io/bellbird/models.json"))
        assertTrue(isAllowedBellbirdWebUrl("https://github.com/keanji-x/bellbird"))
        assertTrue(isAllowedBellbirdWebUrl("https://github.com/keanji-x/bellbird/releases/download/model-v4/bellbird-voxcpm2-v79.bbpack"))
        assertTrue(isAllowedBellbirdWebUrl("https://modelscope.cn/models/KeanjiX/bellbird"))
        assertTrue(isAllowedBellbirdWebUrl("https://www.modelscope.cn/models/KeanjiX/bellbird/resolve/master/models.json"))
        assertTrue(isAllowedBellbirdWebUrl("https://huggingface.co/xiejiann/bellbird"))
        assertTrue(isAllowedBellbirdWebUrl("https://www.huggingface.co/xiejiann/bellbird/resolve/main/models.json"))
        assertTrue(
            isAllowedBellbirdWebUrl(
                "https://huggingface.co/api/resolve-cache/models/xiejiann/bellbird/fe12e3b8c7e5ac547cc740b0414c67c34f71e40a/models.json?%2Fxiejiann%2Fbellbird%2Fresolve%2Fmain%2Fmodels.json=",
            ),
        )
        assertTrue(isAllowedBellbirdWebUrl("HTTPS://MODELSCOPE.CN/models/KeanjiX/bellbird/resolve/master/models.json"))
        assertTrue(isAllowedBellbirdWebUrl("HTTPS://HUGGINGFACE.CO/xiejiann/bellbird/resolve/main/models.json"))
        // Unused modelscope.ai and unrelated Hugging Face repos must be rejected.
        assertFalse(isAllowedBellbirdWebUrl("https://modelscope.ai/models/KeanjiX/bellbird/resolve/master/models.json"))
        assertFalse(isAllowedBellbirdWebUrl("https://huggingface.co/other-user/bellbird/resolve/main/models.json"))
        assertFalse(isAllowedBellbirdWebUrl("https://huggingface.co/api/resolve-cache/models/other-user/bellbird/abc/models.json"))
    }

    @Test
    fun webAllowlistRejectsBypassesAndWrongPaths() {
        assertFalse(isAllowedBellbirdWebUrl(null))
        assertFalse(isAllowedBellbirdWebUrl(""))
        assertFalse(isAllowedBellbirdWebUrl("   "))
        assertFalse(isAllowedBellbirdWebUrl("http://modelscope.cn/models/KeanjiX/bellbird/resolve/master/models.json"))
        assertFalse(isAllowedBellbirdWebUrl("http://keanji-x.github.io/bellbird/models.json"))
        assertFalse(isAllowedBellbirdWebUrl("https://modelscope.cn:443/models/KeanjiX/bellbird/resolve/master/models.json"))
        assertFalse(isAllowedBellbirdWebUrl("https://modelscope.cn:8443/models/KeanjiX/bellbird/resolve/master/models.json"))
        assertFalse(isAllowedBellbirdWebUrl("https://modelscope.cn:/models/KeanjiX/bellbird/resolve/master/models.json"))
        assertFalse(isAllowedBellbirdWebUrl("https://user:pass@modelscope.cn/models/KeanjiX/bellbird/resolve/master/models.json"))
        assertFalse(isAllowedBellbirdWebUrl("https://@modelscope.cn/models/KeanjiX/bellbird/resolve/master/models.json"))
        assertFalse(isAllowedBellbirdWebUrl("https://modelscope.cn/models/Other/bellbird/resolve/master/models.json"))
        assertFalse(isAllowedBellbirdWebUrl("https://modelscope.cn/models/KeanjiX/other"))
        assertFalse(isAllowedBellbirdWebUrl("https://modelscope.cn.evil.com/models/KeanjiX/bellbird/models.json"))
        assertFalse(isAllowedBellbirdWebUrl("https://modelscope.cn/models/KeanjiX/bellbird/../other"))
        assertFalse(isAllowedBellbirdWebUrl("https://modelscope.cn/models/KeanjiX/bellbird/%2e%2e/other"))
        assertFalse(isAllowedBellbirdWebUrl("https://modelscope.cn/models/KeanjiX/bellbird/%2E%2E/other"))
        assertFalse(isAllowedBellbirdWebUrl("https://modelscope.cn/models/KeanjiX/bellbird/a%2fb"))
        assertFalse(isAllowedBellbirdWebUrl("https://modelscope.cn/models/KeanjiX/bellbird/a%5cb"))
        assertFalse(isAllowedBellbirdWebUrl("https://modelscope.cn/models/KeanjiX/bellbird/a%00b"))
        assertFalse(isAllowedBellbirdWebUrl("https://modelscope.cn/models/KeanjiX/bellbird/a%0Ab"))
        assertFalse(isAllowedBellbirdWebUrl("https://modelscope.cn/models/KeanjiX/bellbird/a%7Fb"))
        assertFalse(isAllowedBellbirdWebUrl("https://modelscope.cn/models/KeanjiX/bellbird/%252e%252e/other"))
        assertFalse(isAllowedBellbirdWebUrl("https://modelscope.cn/models/KeanjiX/bellbird/foo%FF.apk"))
        assertFalse(isAllowedBellbirdWebUrl("https://modelscope.cn/models/KeanjiX/bellbird/foo%ZZ.apk"))
        assertFalse(isAllowedBellbirdWebUrl("https://modelscope.cn/models/KeanjiX/bellbird/foo%2"))
        assertFalse(isAllowedBellbirdWebUrl("https://modelscope.cn/models/KeanjiX/bellbird\\evil"))
        assertFalse(isAllowedBellbirdWebUrl("https://modelscope.cn/models/KeanjiX/bellbird/models.json\n"))
        assertFalse(isAllowedBellbirdWebUrl("https://modelscope.cn/models/KeanjiX/bellbird/models.json\t"))
        assertFalse(isAllowedBellbirdWebUrl("https://modelscope.cn/models/KeanjiX/bellbird/models.json extra"))
        assertFalse(isAllowedBellbirdWebUrl("https://modelscope.cn/models/KeanjiX/bellbird/" + "a".repeat(1024)))
    }

    @Test
    fun downloadRedirectAllowlistKeepsCdnHostsSeparateFromExternalWeb() {
        val objectsUrl = "https://objects.githubusercontent.com/github-production-release-asset-2e65be/123/asset.bbpack"
        val releaseAssetsUrl = "https://release-assets.githubusercontent.com/github-production-release-asset-2e65be/123/asset.bbpack"
        val hfXetCdnUrl = "https://us.aws.cdn.hf.co/xet-bridge-us/621ffdc0/asset.bbpack"
        val hfCasBridgeUrl = "https://cas-bridge.xethub.hf.co/xet-bridge-us/621ffdc0/asset.bbpack"
        val hfLfsUrl = "https://cdn-lfs-us-1.hf.co/repos/abc/asset.bbpack"
        val msLfsCnUrl = "https://cdn-lfs-cn-1.modelscope.cn/prod/lfs-objects/16/2e/a3b2?filename=bellbird-voxcpm2-v79.bbpack"
        val msLfsUrl = "https://cdn-lfs.modelscope.cn/prod/lfs-objects/16/2e/a3b2"

        assertTrue(isAllowedDownloadRedirectUrl(objectsUrl))
        assertTrue(isAllowedDownloadRedirectUrl(releaseAssetsUrl))
        assertTrue(isAllowedDownloadRedirectUrl(hfXetCdnUrl))
        assertTrue(isAllowedDownloadRedirectUrl(hfCasBridgeUrl))
        assertTrue(isAllowedDownloadRedirectUrl(hfLfsUrl))
        assertTrue(isAllowedDownloadRedirectUrl(msLfsCnUrl))
        assertTrue(isAllowedDownloadRedirectUrl(msLfsUrl))
        assertFalse(isAllowedBellbirdWebUrl(objectsUrl))
        assertFalse(isAllowedBellbirdWebUrl(releaseAssetsUrl))
        assertFalse(isAllowedBellbirdWebUrl(hfXetCdnUrl))
        assertFalse(isAllowedBellbirdWebUrl(hfCasBridgeUrl))
        assertFalse(isAllowedBellbirdWebUrl(hfLfsUrl))
        assertFalse(isAllowedBellbirdWebUrl(msLfsCnUrl))
        assertFalse(isAllowedBellbirdWebUrl(msLfsUrl))
        assertFalse(isAllowedDownloadRedirectUrl("https://evil.hf.co/a/b"))
        assertFalse(isAllowedDownloadRedirectUrl("https://a.b.c.cdn.hf.co/a/b"))
        assertFalse(isAllowedDownloadRedirectUrl("https://us.aws.cdn.hf.co.evil.com/a/b"))
        assertFalse(isAllowedDownloadRedirectUrl("https://evil.modelscope.cn/a/b"))
        assertFalse(isAllowedDownloadRedirectUrl("https://cdn-lfs-.modelscope.cn/a/b"))
        assertFalse(isAllowedDownloadRedirectUrl("https://cdn-lfs-cn-1.modelscope.cn.evil.com/a/b"))
        assertFalse(isAllowedDownloadRedirectUrl("https://cdn-lfs-a-b-c-d.modelscope.cn/a/b"))
        assertFalse(isAllowedDownloadRedirectUrl("http://cdn-lfs-cn-1.modelscope.cn/a/b"))
        assertTrue(isAllowedDownloadRedirectUrl("https://cdn-lfs-cn-east-1.modelscope.cn/prod/lfs-objects/ab/cd"))
        assertTrue(isAllowedDownloadRedirectUrl("HTTPS://CDN-LFS-CN-1.MODELSCOPE.CN/prod/lfs-objects/ab/cd"))
        // Realistic pre-signed HF Xet CDN redirect URLs exceed 1024 bytes (~1018-1400 bytes).
        val longSignedHfUrl = "https://us.aws.cdn.hf.co/xet-bridge-us/repo/file.bbpack?X-Amz-Signature=" + "a".repeat(1200)
        assertTrue(isAllowedDownloadRedirectUrl(longSignedHfUrl))
        assertFalse(isAllowedBellbirdWebUrl(longSignedHfUrl))
        val oversizedHfUrl = "https://us.aws.cdn.hf.co/xet-bridge-us/repo/file.bbpack?sig=" + "a".repeat(4100)
        assertFalse(isAllowedDownloadRedirectUrl(oversizedHfUrl))

        assertFalse(isAllowedDownloadRedirectUrl("http://objects.githubusercontent.com/a/b"))
        assertFalse(isAllowedDownloadRedirectUrl("https://objects.githubusercontent.com/"))
        assertFalse(isAllowedDownloadRedirectUrl("https://objects.githubusercontent.com/a/../b"))
        assertFalse(isAllowedDownloadRedirectUrl("https://objects.githubusercontent.com/a/%2e%2e/b"))
        assertFalse(isAllowedDownloadRedirectUrl("https://objects.githubusercontent.com:443/a/b"))
        assertFalse(isAllowedDownloadRedirectUrl("https://user@objects.githubusercontent.com/a/b"))
        assertFalse(isAllowedDownloadRedirectUrl("https://evil.githubusercontent.com/a/b"))
    }

    @Test
    fun sha256ValidationAcceptsStrictLowercaseHexOnly() {
        val valid = "cba17ceac5c3a0e6d9d0f3f90f18df2f1917576ae0933adf88df1e002340bba3"
        assertTrue(isValidSha256Hex(valid))
        assertFalse(isValidSha256Hex(null))
        assertFalse(isValidSha256Hex(""))
        assertFalse(isValidSha256Hex(valid.uppercase()))
        assertFalse(isValidSha256Hex(valid.dropLast(1)))
        assertFalse(isValidSha256Hex(valid + "0"))
        assertFalse(isValidSha256Hex("g".repeat(64)))
    }

    @Test
    fun filenameAndRelativeRepoPathValidation() {
        assertTrue(isSafeModelFilename("bellbird-voxcpm2-v79.bbpack"))
        assertTrue(isSafeModelFilename("voxcpm2.qtts"))
        assertFalse(isSafeModelFilename(null))
        assertFalse(isSafeModelFilename(""))
        assertFalse(isSafeModelFilename(".hidden"))
        assertFalse(isSafeModelFilename(".."))
        assertFalse(isSafeModelFilename("foo..bar.bbpack"))
        assertFalse(isSafeModelFilename("dir/file.bbpack"))
        assertFalse(isSafeModelFilename("dir\\file.bbpack"))
        assertFalse(isSafeModelFilename("a".repeat(129)))

        assertTrue(isSafeRelativeRepoPath("bellbird-voxcpm2-v79.bbpack"))
        assertTrue(isSafeRelativeRepoPath("releases/model-v4/bellbird-voxcpm2-v79.bbpack"))
        assertFalse(isSafeRelativeRepoPath(null))
        assertFalse(isSafeRelativeRepoPath(""))
        assertFalse(isSafeRelativeRepoPath("/leading/slash.bbpack"))
        assertFalse(isSafeRelativeRepoPath("trailing/slash/"))
        assertFalse(isSafeRelativeRepoPath("double//slash.bbpack"))
        assertFalse(isSafeRelativeRepoPath("a/../b.bbpack"))
        assertFalse(isSafeRelativeRepoPath("a/./b.bbpack"))
        assertFalse(isSafeRelativeRepoPath("a\\b.bbpack"))
        assertFalse(isSafeRelativeRepoPath("a/%2e%2e/b.bbpack"))
        assertFalse(isSafeRelativeRepoPath("a/foo..bar.bbpack"))
    }

    @Test
    fun resolveModelScopeCnUrlBuildsCanonicalUrlOrNull() {
        assertEquals(
            "https://modelscope.cn/models/KeanjiX/bellbird/resolve/master/releases/model-v4/bellbird-voxcpm2-v79.bbpack",
            resolveModelScopeCnUrl("releases/model-v4/bellbird-voxcpm2-v79.bbpack"),
        )
        assertNull(resolveModelScopeCnUrl(null))
        assertNull(resolveModelScopeCnUrl(""))
        assertNull(resolveModelScopeCnUrl("/abs/path.apk"))
        assertNull(resolveModelScopeCnUrl("../escape.apk"))
        assertNull(resolveModelScopeCnUrl("releases/%2e%2e/escape.apk"))
    }

    @Test
    fun downloadableModelFilenameAcceptsQttsAndBbpackOnly() {
        assertTrue(isDownloadableModelFilename("voxcpm2.qtts"))
        assertTrue(isDownloadableModelFilename("voxcpm2-v4-v79.bbpack"))
        assertFalse(isDownloadableModelFilename("bellbird-model-v1-sd8elite-v79.apk"))
        assertFalse(isDownloadableModelFilename("../evil.bbpack"))
        assertFalse(isDownloadableModelFilename(null))
    }

    @Test
    fun parseModelCatalogJsonValidatesMinAppVersionCodeStrictly() {
        val baseJson = """
            {
              "schemaVersion": 1,
              "updatedAt": "2026-12-20",
              "models": [
                {
                  "id": "voxcpm2",
                  "name": "VoxCPM2 2.0B",
                  "sizeBytes": 1000,
                  "capabilities": ["tts"],
                  "status": "available",
                  "targets": {
                    "v79": {
                      "version": "model-v4",
                      "fileName": "voxcpm2-v4-v79.bbpack",
                      "sizeBytes": 1000,
                      "sha256": "cba17ceac5c3a0e6d9d0f3f90f18df2f1917576ae0933adf88df1e002340bba3",
                      "minAppVersionCode": __MIN_CODE__,
                      "cnPath": "voxcpm2-v4-v79.bbpack",
                      "intlUrl": ""
                    }
                  }
                }
              ]
            }
        """.trimIndent()

        val valid = parseModelCatalogJson(baseJson.replace("__MIN_CODE__", "400"))
        assertEquals(400L, valid?.models?.first()?.targets?.get("v79")?.minAppVersionCode)

        val omitted = parseModelCatalogJson(baseJson.replace("\"minAppVersionCode\": __MIN_CODE__,", ""))
        assertEquals(0L, omitted?.models?.first()?.targets?.get("v79")?.minAppVersionCode)

        assertNull(parseModelCatalogJson(baseJson.replace("\"minAppVersionCode\": __MIN_CODE__", "\"minAppVersionCode\": 0").replace("voxcpm2-v4-v79.bbpack", "legacy-pack.apk")))
        assertNull(parseModelCatalogJson(baseJson.replace("__MIN_CODE__", "-1")))
        assertNull(parseModelCatalogJson(baseJson.replace("__MIN_CODE__", "1.0")))
        assertNull(parseModelCatalogJson(baseJson.replace("__MIN_CODE__", "1.5")))
        assertNull(parseModelCatalogJson(baseJson.replace("__MIN_CODE__", "\"10\"")))
        assertNull(parseModelCatalogJson(baseJson.replace("__MIN_CODE__", "true")))
        assertNull(parseModelCatalogJson(baseJson.replace("__MIN_CODE__", "null")))
        assertNull(parseModelCatalogJson(baseJson.replace("__MIN_CODE__", "99999999999999999999999999")))
    }
}
