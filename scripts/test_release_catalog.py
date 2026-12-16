import json

import pytest

from release_catalog import GUIDE, MANIFEST, catalog, refresh, render_notes, table


@pytest.fixture
def manifest():
    return json.loads(MANIFEST.read_text())


def test_routes(manifest):
    public, preview = catalog(manifest)
    for lang in ("zh", "en"):
        text = table(public, lang)
        assert text.count(GUIDE) == 1
        assert text.count(public["assets"]["core_qcom"]["downloadUrl"]) == 1
        for chip in public["chips"].values():
            row, = [line for line in text.splitlines() if line.startswith("| " + chip["name"] + " (")]
            if chip["model"]:
                assert public["assets"][chip["model"]]["downloadUrl"] in row
            elif chip["previewUrl"]:
                assert chip["previewUrl"] in row
            else:
                assert "/download/" not in row
        assert all(asset["downloadUrl"] not in text for asset in preview.values())


def test_duplicate_route(manifest):
    manifest["devices"].append(manifest["devices"][0])
    with pytest.raises(ValueError, match="Duplicate"):
        catalog(manifest)


@pytest.mark.parametrize("field,value", [
    ("tag", "model-v4-rc1"), ("bytes", True), ("sha256", "bad"),
    ("file", "bellbird-model-v1-sd8gen3-v75.apk"),
])
def test_bad_asset(manifest, field, value):
    manifest["stable"]["model_v79"][field] = value
    with pytest.raises(ValueError):
        catalog(manifest)


def test_cross_target(manifest):
    manifest["stable"]["model_v79"] = manifest["stable"]["model_v75"]
    with pytest.raises(ValueError, match="Mismatched"):
        catalog(manifest)


def test_shared_route(manifest):
    chips = catalog(manifest)[0]["chips"]
    assert {"SM8450", "SM8475"} <= set(chips["v69"]["models"])
    manifest["devices"][0]["also"] = ["sm8450"]
    with pytest.raises(ValueError, match="different targets"):
        catalog(manifest)


def test_channel_isolation(manifest):
    public, preview = catalog(manifest)
    docs = render_notes(manifest, public, preview)
    chip = public["chips"]["v81"]
    assert not chip["core"] and not chip["model"]
    assert chip["previewUrl"] == preview["model_v81"]["releaseUrl"]
    assert len(docs) == 5
    for tag, doc in docs.items():
        text = doc["body"]
        if tag.startswith("detect-"):
            assert "qcom-arm64.apk" not in text
            continue
        testing = "-rc." in tag
        matching, other = (preview, public["assets"]) if testing else (public["assets"], preview)
        assert matching["core_qcom"]["downloadUrl"] in text
        assert all(a["downloadUrl"] not in text for a in other.values())
        assert ("待真机验证" in text) == testing
        assert ("TB710FU" in text) != testing


def test_bad_channel(manifest):
    manifest["stable"]["core_qcom"] = manifest["preview"]["core_qcom"]
    with pytest.raises(ValueError):
        catalog(manifest)


def test_no_preview(manifest):
    manifest.pop("preview")
    manifest["notes"] = {k: v for k, v in manifest["notes"].items() if "-rc." not in k}
    public, preview = catalog(manifest)
    assert not public["chips"]["v81"]["previewUrl"]
    assert len(render_notes(manifest, public, preview)) == 3


def test_refresh_rejects_wrong_channel(manifest):
    tag = manifest["preview"]["core_qcom"]["tag"]
    release = {"tag_name": tag, "draft": False, "prerelease": False}
    with pytest.raises(ValueError, match="Wrong release channel"):
        refresh(manifest["preview"], True, {tag: release})


def test_active_channel_does_not_rewrite_partial_history(manifest):
    asset = manifest["stable"]["model_v75"]
    release = dict(tag_name=asset["tag"], draft=False, prerelease=False,
                   assets=[dict(name=a["file"], state="uploaded")
                           for k, a in manifest["stable"].items() if k.startswith("model_")])
    with pytest.raises(ValueError, match="Partial release"):
        refresh({"model_v75": asset}, False, {asset["tag"]: release})


def test_upgrade_links_are_versioned(manifest):
    public, preview = catalog(manifest)
    for lang in ("zh", "en"):
        text = table(public, lang)
        assert "/latest" not in text
        assert public["assets"]["core_qcom"]["releaseUrl"] in text
        assert preview["model_v81"]["releaseUrl"] in text


def test_frozen_history_keeps_download_without_regenerating_notes(manifest):
    manifest["frozen"] = ["model-v1"]
    del manifest["notes"]["model-v1"]
    public, preview = catalog(manifest)
    docs = render_notes(manifest, public, preview)
    assert "model-v1" not in docs
    assert public["assets"]["model_v79"]["downloadUrl"] in docs["v0.2.2"]["body"]
