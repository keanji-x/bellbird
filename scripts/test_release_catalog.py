import json

import pytest

from release_catalog import GUIDE, MANIFEST, catalog, refresh, render_notes, table


@pytest.fixture
def manifest():
    # Exercise future stable releases independently of the live preview-only setup.
    data = json.loads(MANIFEST.read_text())
    if "archive" in data:
        data["stable"] = data.pop("archive")
    return data


def test_preview_only(manifest):
    manifest["archive"] = manifest.pop("stable")
    public, channels = catalog(manifest)
    assert "stable" not in channels
    assert public["assets"]["core_qcom"]["version"] == manifest["preview"]["core_qcom"]["tag"]
    docs = render_notes(manifest, public, channels)
    assert "v0.2.2" not in docs and "model-v1" not in docs
    assert "Archived" not in docs["detect-v0.2.0"]["name"]
    assert "稳定版" not in docs[manifest["preview"]["core_qcom"]["tag"]]["body"]
    for choice in ("archive", "stable"):
        manifest["downloads"] = choice
        with pytest.raises(ValueError, match="Archived"):
            catalog(manifest)


@pytest.mark.parametrize("choice", ["stable", "preview"])
def test_routes(manifest, choice):
    manifest["downloads"] = choice
    public, channels = catalog(manifest)
    selected = channels[choice]
    for lang in ("zh", "en"):
        text = table(public, lang)
        assert text.count(GUIDE) == 1
        assert text.count(selected["core_qcom"]["downloadUrl"]) == 1
        for key, chip in public["chips"].items():
            label = chip["nameZh" if lang == "zh" else "name"]
            rows = [line for line in text.splitlines() if line.startswith(f"| {label} |")]
            model = selected.get("model_" + key)
            if not model:
                assert not chip["model"] and not rows
                continue
            row, = rows
            assert model["downloadUrl"] in row
            assert f"{model['bytes'] / 1e9:.2f} GB" in row
        assert ("rc.1" in text) == (choice == "preview")
        assert "issues/17" not in text
        assert text.count(".apk)") == len(selected) - int("detect" in selected)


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
    public, channels = catalog(manifest)
    docs = render_notes(manifest, public, channels)
    chip = public["chips"]["v81"]
    assert chip["core"] == "core_qcom" and chip["model"] == "model_v81"
    assert len(docs) == 5
    for tag, doc in docs.items():
        text = doc["body"]
        if tag.startswith("detect-"):
            assert "qcom-arm64.apk" not in text
            continue
        testing = "-rc." in tag
        matching, other = (channels["preview"], channels["stable"]) if testing else (channels["stable"], channels["preview"])
        assert matching["core_qcom"]["downloadUrl"] in text
        assert all(a["downloadUrl"] not in text for a in other.values())
        assert ("待真机验证" in text) == testing
        assert ("TB710FU" in text) != testing
        assert "issues/17" not in text


def test_bad_channel(manifest):
    manifest["stable"]["core_qcom"] = manifest["preview"]["core_qcom"]
    with pytest.raises(ValueError):
        catalog(manifest)


def test_no_preview(manifest):
    manifest.pop("preview")
    with pytest.raises(ValueError, match="Missing download set"):
        catalog(manifest)
    manifest["downloads"] = "stable"
    manifest["notes"] = {k: v for k, v in manifest["notes"].items() if "-rc." not in k}
    public, channels = catalog(manifest)
    assert not public["chips"]["v81"]["model"]
    assert len(render_notes(manifest, public, channels)) == 3
    assert "rc.1" not in table(public, "en")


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


def test_phone_mapping(manifest):
    public, _ = catalog(manifest)
    assert public["phones"]["小米"]["devices"][1]["arch"] == "v79"
    assert [d["arch"] for d in public["phones"]["REDMI"]["devices"]] == ["v75", "v79"]
    assert "previewUrl" not in public["chips"]["v79"]
    manifest["devices"] = [r for r in manifest["devices"] if r["soc"] != "sm8850"]
    with pytest.raises(ValueError):
        catalog(manifest)


def test_frozen_history_keeps_download_without_regenerating_notes(manifest):
    manifest["frozen"] = ["model-v1"]
    del manifest["notes"]["model-v1"]
    public, channels = catalog(manifest)
    docs = render_notes(manifest, public, channels)
    assert "model-v1" not in docs
    assert channels["stable"]["model_v79"]["downloadUrl"] in docs["v0.2.2"]["body"]


def test_verified_device_is_explicit(manifest):
    public, channels = catalog(manifest)
    for lang, phone in [("en", "Xiaomi 15"), ("zh", "小米 15")]:
        rows = [line for line in table(public, lang).splitlines() if line.startswith("|")]
        assert [r.split("|")[2].strip() for r in rows if "🟢" in r] == ["🟢 " + phone]
        device = next(r for r in rows if "Gen 3" in r).split("|")[2].strip()
        assert device == ("🟡 Lenovo TB710FU" if lang == "en" else "🟡 联想 TB710FU")
        assert not next(r for r in rows if "Gen 5" in r).split("|")[2].strip()
    del manifest["devices"][0]["device"]
    assert not catalog(manifest)[0]["chips"]["v79"]["verifiedDevice"]


def test_unsupported_is_not_downloadable(manifest):
    public, _ = catalog(manifest)
    for key in ("v69", "v73", "mt6991"):
        chip = public["chips"][key]
        assert chip["unsupported"] and not any(chip[k] for k in ("core", "model"))
    manifest["devices"][0]["unsupported"] = True
    with pytest.raises(ValueError, match="Unsupported"):
        catalog(manifest)


@pytest.mark.parametrize("value", [True, 1, "true"])
def test_community_report_cannot_promote_chip(manifest, value):
    manifest["devices"][1]["device"]["verified"] = value
    with pytest.raises(ValueError, match="verification"):
        catalog(manifest)
