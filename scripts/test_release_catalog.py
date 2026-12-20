import json

import pytest

from release_catalog import (
    GUIDE,
    MANIFEST,
    catalog,
    derive_version_code_from_tag,
    max_published_core_version_code,
    refresh,
    render_notes,
    table,
    validate_models_catalog,
)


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


def test_derive_version_code_from_tag_monotonic_and_bounded():
    assert derive_version_code_from_tag("v0.2.2") == 20299
    assert derive_version_code_from_tag("v0.3.0-rc.2") == 30002
    assert derive_version_code_from_tag("v0.3.0") == 30099
    assert derive_version_code_from_tag("v0.4.0-rc.1") == 40001
    assert derive_version_code_from_tag("v0.4.0-rc.98") == 40098
    assert derive_version_code_from_tag("v0.4.0") == 40099
    assert derive_version_code_from_tag("v1.0.0") == 1_000_099
    assert derive_version_code_from_tag("v1.0.0-beta.7") is None
    assert derive_version_code_from_tag("model-v1") is None
    assert derive_version_code_from_tag("detect-v0.2.0") is None
    assert derive_version_code_from_tag("v0.04.0") is None

    ordered = [
        derive_version_code_from_tag("v0.3.0-rc.1"),
        derive_version_code_from_tag("v0.3.0-rc.2"),
        derive_version_code_from_tag("v0.3.0"),
        derive_version_code_from_tag("v0.3.1-rc.1"),
        derive_version_code_from_tag("v0.4.0-rc.1"),
        derive_version_code_from_tag("v0.4.0"),
        derive_version_code_from_tag("v1.0.0-rc.1"),
        derive_version_code_from_tag("v1.0.0"),
    ]
    assert ordered == sorted(ordered) and len(set(ordered)) == len(ordered)

    with pytest.raises(ValueError, match="1..98"):
        derive_version_code_from_tag("v0.4.0-rc.99")
    with pytest.raises(ValueError, match="slot bounds"):
        derive_version_code_from_tag("v0.100.0")


def test_core_version_code_enforced_from_v0_4_0_and_monotonic(manifest):
    # v0.4.0+ core_qcom MUST include matching version_code.
    manifest["preview"]["core_qcom"]["tag"] = "v0.4.0-rc.1"
    manifest["preview"]["core_qcom"]["file"] = "bellbird-v0.4.0-rc.1-qcom-arm64.apk"
    with pytest.raises(ValueError, match="Missing required version_code=40001"):
        catalog(manifest)

    manifest["preview"]["core_qcom"]["version_code"] = 1
    with pytest.raises(ValueError, match="Mismatched version_code"):
        catalog(manifest)

    manifest["preview"]["core_qcom"]["version_code"] = 40001
    catalog(manifest)
    assert max_published_core_version_code(manifest) == 40001

    # Preview core tag cannot be lower than stable core tag.
    manifest["stable"]["core_qcom"]["tag"] = "v0.4.0"
    manifest["stable"]["core_qcom"]["file"] = "bellbird-v0.4.0-qcom-arm64.apk"
    manifest["stable"]["core_qcom"]["version_code"] = 40099
    with pytest.raises(ValueError, match="must exceed"):
        catalog(manifest)


def test_validate_models_catalog_enforces_sync_and_min_app_version_code(manifest, tmp_path):
    site_models = tmp_path / "site_models.json"
    asset_models = tmp_path / "asset_models.json"
    doc = {
        "schemaVersion": 1,
        "updatedAt": "2026-12-20",
        "models": [
            {
                "id": "voxcpm2",
                "name": "VoxCPM2 2.0B",
                "sizeBytes": 1681376732,
                "capabilities": ["tts"],
                "status": "available",
                "targets": {
                    "v79": {
                        "version": "model-v4",
                        "fileName": "bellbird-voxcpm2-v79.bbpack",
                        "sizeBytes": 1681376732,
                        "sha256": "a" * 64,
                        "minAppVersionCode": 40099,
                        "cnPath": "releases/model-v4/bellbird-voxcpm2-v79.bbpack",
                        "intlUrl": "",
                    }
                },
            }
        ],
    }
    raw = json.dumps(doc, indent=2) + "\n"
    site_models.write_text(raw, encoding="utf-8")
    asset_models.write_text(raw, encoding="utf-8")

    # Fails when downloadable target requires versionCode 40099 > published max (1).
    with pytest.raises(ValueError, match="exceeding highest published Core APK version_code"):
        validate_models_catalog(manifest, site_models, asset_models)

    # Passes once Core APK v0.4.0 (version_code=40099) is recorded in release-manifest.
    manifest["stable"]["core_qcom"]["tag"] = "v0.4.0"
    manifest["stable"]["core_qcom"]["file"] = "bellbird-v0.4.0-qcom-arm64.apk"
    manifest["stable"]["core_qcom"]["version_code"] = 40099
    validate_models_catalog(manifest, site_models, asset_models)

    # Drift between site/models.json and app/assets/models.json MUST fail.
    asset_models.write_text(raw + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="drifted"):
        validate_models_catalog(manifest, site_models, asset_models)


@pytest.mark.parametrize("bad_tag", ["v0.4.0-rc.01", "v0.4.0-rc.0", "v0.04.0-rc.1", "v0.4.0-rc.99"])
def test_core_tag_rejects_leading_zeros_and_zero_rc_bypass(manifest, bad_tag):
    manifest["preview"]["core_qcom"]["tag"] = bad_tag
    manifest["preview"]["core_qcom"]["file"] = f"bellbird-{bad_tag}-qcom-arm64.apk"
    manifest["preview"]["core_qcom"].pop("version_code", None)
    with pytest.raises(ValueError):
        catalog(manifest)


def test_core_stable_tag_rejects_leading_zero_bypass(manifest):
    manifest["stable"]["core_qcom"]["tag"] = "v0.04.0"
    manifest["stable"]["core_qcom"]["file"] = "bellbird-v0.04.0-qcom-arm64.apk"
    manifest["stable"]["core_qcom"].pop("version_code", None)
    with pytest.raises(ValueError, match="Invalid release"):
        catalog(manifest)


def test_max_published_core_version_code_rejects_missing_null_or_mismatched(manifest):
    # v0.5.0-rc.1 with null version_code MUST fail (cannot fall back to 1).
    bad_null = json.loads(json.dumps(manifest))
    bad_null["preview"]["core_qcom"]["tag"] = "v0.5.0-rc.1"
    bad_null["preview"]["core_qcom"]["version_code"] = None
    with pytest.raises(ValueError, match="Invalid version_code"):
        max_published_core_version_code(bad_null)

    # v0.5.0-rc.1 with missing version_code MUST fail.
    bad_missing = json.loads(json.dumps(manifest))
    bad_missing["preview"]["core_qcom"]["tag"] = "v0.5.0-rc.1"
    bad_missing["preview"]["core_qcom"].pop("version_code", None)
    with pytest.raises(ValueError, match="Missing required version_code=50001"):
        max_published_core_version_code(bad_missing)

    # v0.5.0-rc.1 with mismatched version_code MUST fail.
    bad_mismatch = json.loads(json.dumps(manifest))
    bad_mismatch["preview"]["core_qcom"]["tag"] = "v0.5.0-rc.1"
    bad_mismatch["preview"]["core_qcom"]["version_code"] = 40001
    with pytest.raises(ValueError, match="Mismatched version_code"):
        max_published_core_version_code(bad_mismatch)

    # Even legacy v0.2.2 cannot set explicit JSON null for version_code.
    legacy_null = json.loads(json.dumps(manifest))
    legacy_null["stable"]["core_qcom"]["version_code"] = None
    with pytest.raises(ValueError, match="Invalid version_code"):
        max_published_core_version_code(legacy_null)


def test_validate_models_catalog_enforces_client_parser_parity(manifest, tmp_path):
    manifest["stable"]["core_qcom"]["tag"] = "v0.4.0"
    manifest["stable"]["core_qcom"]["file"] = "bellbird-v0.4.0-qcom-arm64.apk"
    manifest["stable"]["core_qcom"]["version_code"] = 40099
    site_models = tmp_path / "site_models.json"
    asset_models = tmp_path / "asset_models.json"

    def write_pair(raw: str) -> None:
        site_models.write_text(raw, encoding="utf-8")
        asset_models.write_text(raw, encoding="utf-8")

    def base_doc() -> dict:
        return {
            "schemaVersion": 1,
            "updatedAt": "2026-12-20",
            "models": [
                {
                    "id": "voxcpm2",
                    "name": "VoxCPM2 2.0B",
                    "sizeBytes": 1681376732,
                    "capabilities": ["tts", "voice_clone"],
                    "status": "available",
                    "targets": {
                        "v79": {
                            "version": "model-v4",
                            "fileName": "bellbird-voxcpm2-v79.bbpack",
                            "sizeBytes": 1681376732,
                            "sha256": "a" * 64,
                            "minAppVersionCode": 40099,
                            "cnPath": "releases/model-v4/bellbird-voxcpm2-v79.bbpack",
                            "intlUrl": "https://huggingface.co/xiejiann/bellbird/resolve/main/releases/model-v4/bellbird-voxcpm2-v79.bbpack",
                        }
                    },
                }
            ],
        }

    # Valid baseline passes cleanly.
    write_pair(json.dumps(base_doc(), indent=2) + "\n")
    validate_models_catalog(manifest, site_models, asset_models)

    # Every mutation below is rejected by Flutter/Kotlin clients and MUST fail CI too.
    mutations = [
        ("missing target version", lambda d: d["models"][0]["targets"]["v79"].pop("version")),
        ("empty target version", lambda d: d["models"][0]["targets"]["v79"].__setitem__("version", "")),
        ("missing updatedAt", lambda d: d.pop("updatedAt")),
        ("empty updatedAt", lambda d: d.__setitem__("updatedAt", "")),
        ("blank model name", lambda d: d["models"][0].__setitem__("name", "   ")),
        ("invalid model id", lambda d: d["models"][0].__setitem__("id", "Bad ID!")),
        ("missing model sizeBytes", lambda d: d["models"][0].pop("sizeBytes")),
        ("bool model sizeBytes", lambda d: d["models"][0].__setitem__("sizeBytes", True)),
        ("empty capability string", lambda d: d["models"][0].__setitem__("capabilities", [""])),
        ("missing target sizeBytes", lambda d: d["models"][0]["targets"]["v79"].pop("sizeBytes")),
        ("missing target cnPath", lambda d: d["models"][0]["targets"]["v79"].pop("cnPath")),
        ("missing target intlUrl", lambda d: d["models"][0]["targets"]["v79"].pop("intlUrl")),
        ("missing target sha256", lambda d: d["models"][0]["targets"]["v79"].pop("sha256")),
        ("traversal cnPath", lambda d: d["models"][0]["targets"]["v79"].__setitem__("cnPath", "../evil.bbpack")),
        ("leading slash cnPath", lambda d: d["models"][0]["targets"]["v79"].__setitem__("cnPath", "/releases/a.bbpack")),
        ("disallowed intlUrl host", lambda d: d["models"][0]["targets"]["v79"].__setitem__("intlUrl", "https://evil.example/bellbird/a.bbpack")),
        ("http intlUrl", lambda d: d["models"][0]["targets"]["v79"].__setitem__("intlUrl", "http://huggingface.co/xiejiann/bellbird/resolve/main/a.bbpack")),
        ("port intlUrl", lambda d: d["models"][0]["targets"]["v79"].__setitem__("intlUrl", "https://huggingface.co:443/xiejiann/bellbird/resolve/main/a.bbpack")),
        ("percent traversal intlUrl", lambda d: d["models"][0]["targets"]["v79"].__setitem__("intlUrl", "https://huggingface.co/xiejiann/bellbird/%2e%2e/a.bbpack")),
        ("malformed query percent escape intlUrl", lambda d: d["models"][0]["targets"]["v79"].__setitem__("intlUrl", "https://huggingface.co/xiejiann/bellbird/resolve/main/a.bbpack?x=%zz")),
        ("malformed fragment percent escape intlUrl", lambda d: d["models"][0]["targets"]["v79"].__setitem__("intlUrl", "https://huggingface.co/xiejiann/bellbird/resolve/main/a.bbpack#%2")),
        ("invalid sha256 when empty sources", lambda d: d["models"][0]["targets"]["v79"].update(cnPath="", intlUrl="", sha256="not-hex")),
    ]
    for label, mutate in mutations:
        doc = base_doc()
        mutate(doc)
        write_pair(json.dumps(doc))
        with pytest.raises(ValueError, match=r".+"):
            validate_models_catalog(manifest, site_models, asset_models)

    # Duplicate JSON keys (rejected by Kotlin StrictManifestJsonParser) MUST fail.
    write_pair('{"schemaVersion":1,"schemaVersion":1,"updatedAt":"2026-12-20","models":[]}')
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        validate_models_catalog(manifest, site_models, asset_models)

    # Oversized JSON (> 256 KiB) MUST fail.
    big_doc = base_doc()
    big_doc["models"][0]["name"] = "A" * 270_000
    write_pair(json.dumps(big_doc))
    with pytest.raises(ValueError, match="out of allowed range"):
        validate_models_catalog(manifest, site_models, asset_models)



@pytest.mark.parametrize("value", [True, 1, "true"])
def test_community_report_cannot_promote_chip(manifest, value):
    manifest["devices"][1]["device"]["verified"] = value
    with pytest.raises(ValueError, match="verification"):
        catalog(manifest)
