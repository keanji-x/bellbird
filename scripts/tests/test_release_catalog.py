import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from release_catalog import (  # noqa: E402
    BASE,
    GUIDE,
    MANIFEST,
    MIRRORS,
    catalog,
    derive_version_code_from_tag,
    max_published_core_version_code,
    refresh,
    render_notes,
    sync_release,
    table,
    validate_models_catalog,
)


@pytest.fixture
def manifest():
    # Self-contained fixture independent of live release-manifest channel layout.
    return {
        "downloads": "preview",
        "stable": {
            "core_qcom": {
                "tag": "v0.2.2",
                "file": "bellbird-v0.2.2-qcom-arm64.apk",
                "bytes": 44436632,
                "sha256": "a" * 64,
            },
            "detect": {
                "tag": "detect-v0.2.0",
                "file": "Bellbird-Detect.apk",
                "bytes": 2681611,
                "sha256": "b" * 64,
            },
        },
        "preview": {
            "core_qcom": {
                "tag": "v0.3.0-rc.2",
                "file": "bellbird-v0.3.0-rc.2-qcom-arm64.apk",
                "bytes": 44535660,
                "sha256": "c" * 64,
            },
        },
        "devices": [
            {"soc": "sm8750", "device": {"zh": "小米 15", "en": "Xiaomi 15", "verified": True}},
            {"soc": "sm8650", "device": {"zh": "联想 TB710FU", "en": "Lenovo TB710FU", "issue": 17}},
            {"soc": "sm8950", "also": ["sm8975"]},
            {"soc": "sm8850"},
            {"soc": "sm8550"},
            {"soc": "mt6991", "unsupported": True},
            {"soc": "sm8475", "also": ["sm8450"], "unsupported": True},
        ],
        "notes": {
            "v0.2.2": "Stable core summary.",
            "detect-v0.2.0": "Detect summary.",
            "v0.3.0-rc.2": "Preview core summary.",
        },
        "preview_warning": "Preview warning.",
        "scope": {
            "zh": "支持高通骁龙原生 W4A16 芯片。",
            "en": "Supports Qualcomm Snapdragon chips with native W4A16.",
        },
    }


def test_preview_only(manifest):
    manifest["archive"] = manifest.pop("stable")
    public, channels = catalog(manifest)
    assert "stable" not in channels
    assert public["assets"]["core_qcom"]["version"] == manifest["preview"]["core_qcom"]["tag"]
    assert public["mirrors"] == MIRRORS
    docs = render_notes(manifest, public, channels)
    assert "v0.2.2" not in docs and "model-v1" not in docs and "model-v4-rc.1" not in docs
    assert "Archived" not in docs["detect-v0.2.0"]["name"]
    assert "稳定版" not in docs[manifest["preview"]["core_qcom"]["tag"]]["body"]
    for choice in ("archive", "stable"):
        manifest["downloads"] = choice
        with pytest.raises(ValueError, match="Archived"):
            catalog(manifest)


@pytest.mark.parametrize("choice", ["stable", "preview"])
def test_routes(manifest, choice):
    manifest["downloads"] = choice
    manifest["stable"]["core_qcom"].update(
        tag="v0.4.0", file="bellbird-v0.4.0-qcom-arm64.apk", version_code=40099
    )
    manifest["preview"]["core_qcom"].update(
        tag="v0.4.1-rc.1", file="bellbird-v0.4.1-rc.1-qcom-arm64.apk", version_code=40101
    )
    models_doc = {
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
    public, channels = catalog(manifest, models_doc=models_doc)
    selected = channels[choice]
    assert public["coreReady"] is True
    assert public["chips"]["v79"]["modelPublished"] is True
    assert public["chips"]["v73"]["modelPublished"] is False
    for lang in ("zh", "en"):
        text = table(public, lang)
        assert text.count(GUIDE) == 1
        assert text.count(f"{BASE}/latest") == 1
        assert selected["core_qcom"]["downloadUrl"] not in text
        assert MIRRORS["cn"] in text and MIRRORS["intl"] in text
        for key, chip in public["chips"].items():
            label = chip["nameZh" if lang == "zh" else "name"]
            rows = [line for line in text.splitlines() if line.startswith(f"| {label} |")]
            if not chip["core"]:
                assert chip["unsupported"] and not rows
                continue
            row, = rows
            assert f"`{key}`" in row
            assert ".bbpack" in row
        assert "ModelPack" not in text
        assert "issues/17" not in text
        assert ".apk)" not in text


def test_pre_v0_4_0_core_is_not_marked_bbpack_ready(manifest):
    public, _ = catalog(manifest)
    assert public["coreReady"] is False
    assert all(not chip["modelPublished"] for chip in public["chips"].values())
    for lang in ("zh", "en"):
        text = table(public, lang)
        assert "v0.3.0-rc.2" not in text
        assert "v0.4.0" in text


def test_non_w4a16_v69_cannot_be_marked_supported(manifest):
    v69_row = next(r for r in manifest["devices"] if r["soc"] == "sm8475")
    v69_row["unsupported"] = False
    with pytest.raises(ValueError, match="Non-W4A16"):
        catalog(manifest)


def test_duplicate_route(manifest):
    manifest["devices"].append(manifest["devices"][0])
    with pytest.raises(ValueError, match="Duplicate"):
        catalog(manifest)


@pytest.mark.parametrize("field,value", [
    ("tag", "v0.2.2-rc.1"),
    ("tag", "model-v4-rc.1"),
    ("bytes", True),
    ("sha256", "bad"),
    ("file", "bellbird-v0.2.2-other.apk"),
])
def test_bad_asset(manifest, field, value):
    manifest["stable"]["core_qcom"][field] = value
    with pytest.raises(ValueError):
        catalog(manifest)


@pytest.mark.parametrize("channel_name,preview", [("stable", False), ("preview", True)])
def test_legacy_model_pack_assets_rejected(manifest, channel_name, preview):
    manifest[channel_name]["model_v79"] = {
        "tag": "model-v4-rc.1" if preview else "model-v1",
        "file": (
            "bellbird-model-v4-rc.1-sd8elite-v79.apk"
            if preview
            else "bellbird-model-v1-sd8elite-v79.apk"
        ),
        "bytes": 1621551193,
        "sha256": "a" * 64,
    }
    with pytest.raises(ValueError, match="Legacy|unexpected"):
        catalog(manifest)


def test_shared_route(manifest):
    chips = catalog(manifest)[0]["chips"]
    assert {"SM8450", "SM8475"} <= set(chips["v69"]["models"])
    manifest["devices"][0]["also"] = ["sm8450"]
    with pytest.raises(ValueError, match="different targets"):
        catalog(manifest)


def test_channel_isolation(manifest):
    manifest["stable"]["core_qcom"].update(
        tag="v0.4.0", file="bellbird-v0.4.0-qcom-arm64.apk", version_code=40099
    )
    manifest["preview"]["core_qcom"].update(
        tag="v0.4.1-rc.1", file="bellbird-v0.4.1-rc.1-qcom-arm64.apk", version_code=40101
    )
    manifest["notes"] = {
        "v0.4.0": "Stable v0.4.0 summary.",
        "detect-v0.2.0": "Detect summary.",
        "v0.4.1-rc.1": "Preview v0.4.1-rc.1 summary.",
    }
    public, channels = catalog(manifest)
    docs = render_notes(manifest, public, channels)
    chip = public["chips"]["v81"]
    assert chip["core"] == "core_qcom" and chip["supported"] and not chip["unsupported"]
    assert len(docs) == 3  # v0.4.0, detect-v0.2.0, v0.4.1-rc.1
    for tag, doc in docs.items():
        text = doc["body"]
        if tag.startswith("detect-"):
            assert "qcom-arm64.apk" not in text
            continue
        testing = "-rc." in tag
        matching, other = (
            (channels["preview"], channels["stable"])
            if testing
            else (channels["stable"], channels["preview"])
        )
        assert matching["core_qcom"]["downloadUrl"] in text
        assert all(a["downloadUrl"] not in text for a in other.values())
        assert MIRRORS["cn"] in text and MIRRORS["intl"] in text
        assert "ModelPack" not in text
        assert ("待真机验证" in text) == testing
        assert ("TB710FU" in text) != testing
        assert "issues/17" not in text


def test_pre_v0_4_0_notes_do_not_recommend_bbpack_and_qtts_not_counted_as_bbpack(manifest):
    public, channels = catalog(manifest)
    docs = render_notes(manifest, public, channels)
    for tag in ("v0.2.2", "v0.3.0-rc.2"):
        body = docs[tag]["body"]
        assert "Retired pre-v0.4.0" in docs[tag]["name"]
        assert "Download Core" not in body
        assert MIRRORS["cn"] not in body

    # .qtts-only target MUST NOT mark modelPublished=True for .bbpack advertising.
    manifest["stable"]["core_qcom"].update(
        tag="v0.4.0", file="bellbird-v0.4.0-qcom-arm64.apk", version_code=40099
    )
    manifest["preview"]["core_qcom"].update(
        tag="v0.4.1-rc.1", file="bellbird-v0.4.1-rc.1-qcom-arm64.apk", version_code=40101
    )
    qtts_only = {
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
                        "fileName": "bellbird-voxcpm2-v79.qtts",
                        "sizeBytes": 1681376732,
                        "sha256": "a" * 64,
                        "minAppVersionCode": 40099,
                        "cnPath": "releases/model-v4/bellbird-voxcpm2-v79.qtts",
                        "intlUrl": "",
                    }
                },
            }
        ],
    }
    public_qtts, _ = catalog(manifest, models_doc=qtts_only)
    assert public_qtts["coreReady"] is True
    assert public_qtts["chips"]["v79"]["modelPublished"] is False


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
    assert public["chips"]["v73"]["core"] == "core_qcom"
    assert len(render_notes(manifest, public, channels)) == 2
    assert "rc.2" not in table(public, "en")


def test_refresh_rejects_wrong_channel(manifest):
    tag = manifest["preview"]["core_qcom"]["tag"]
    release = {"tag_name": tag, "draft": False, "prerelease": False}
    with pytest.raises(ValueError, match="Wrong release channel"):
        refresh(manifest["preview"], True, {tag: release})


def test_active_channel_does_not_rewrite_partial_history(manifest):
    asset = manifest["stable"]["core_qcom"]
    release = dict(
        tag_name=asset["tag"],
        draft=False,
        prerelease=False,
        assets=[
            dict(name=asset["file"], state="uploaded"),
            dict(name="bellbird-extra.apk", state="uploaded"),
        ],
    )
    with pytest.raises(ValueError, match="Partial release"):
        refresh({"core_qcom": asset}, False, {asset["tag"]: release})


def test_chip_table_without_phones(manifest):
    public, _ = catalog(manifest)
    assert "phones" not in public
    assert set(public["chips"]) == {"v85", "v81", "v79", "v75", "v73", "v69", "mt6991"}
    assert "previewUrl" not in public["chips"]["v79"]
    for lang in ("zh", "en"):
        text = table(public, lang)
        assert "| `v85` |" in text
        assert "| `v81` |" in text
        assert "| `v79` |" in text
        assert "| `v75` |" in text
        assert "| `v73` |" in text
        assert "`v69`" not in text.split("\n\n", 1)[1]
        assert "`mt6991`" not in text.split("\n\n", 1)[1]


def test_frozen_history_is_rejected(manifest):
    manifest["frozen"] = ["model-v1"]
    public, channels = catalog(manifest)
    with pytest.raises(ValueError, match="no longer supported"):
        render_notes(manifest, public, channels)


def test_verified_device_is_explicit(manifest):
    public, _ = catalog(manifest)
    for lang, phone in [("en", "Xiaomi 15"), ("zh", "小米 15")]:
        rows = [line for line in table(public, lang).splitlines() if line.startswith("|")]
        assert [r.split("|")[3].strip() for r in rows if "🟢" in r] == ["🟢 " + phone]
        device = next(r for r in rows if "Gen 3" in r).split("|")[3].strip()
        assert device == ("🟡 Lenovo TB710FU" if lang == "en" else "🟡 联想 TB710FU")
        assert not next(r for r in rows if "Gen 5" in r).split("|")[3].strip()
        assert not next(r for r in rows if "Gen 2" in r).split("|")[3].strip()
    del manifest["devices"][0]["device"]
    assert not catalog(manifest)[0]["chips"]["v79"]["verifiedDevice"]


def test_supported_and_unsupported_reasons(manifest):
    public, _ = catalog(manifest)
    for key in ("v85", "v81", "v79", "v75", "v73"):
        chip = public["chips"][key]
        assert chip["supported"] and not chip["unsupported"]
        assert chip["core"] == "core_qcom"
        assert chip["unsupportedReason"] == ""
    assert public["chips"]["v69"]["unsupported"]
    assert public["chips"]["v69"]["core"] is None
    assert public["chips"]["v69"]["unsupportedReason"] == "v69_no_w4a16"
    assert public["chips"]["mt6991"]["unsupported"]
    assert public["chips"]["mt6991"]["core"] is None
    assert public["chips"]["mt6991"]["unsupportedReason"] == "mediatek_npu_closed"

    # Marking a verified device entry unsupported fails device record validation.
    manifest["devices"][0]["unsupported"] = True
    with pytest.raises(ValueError, match="Invalid device record"):
        catalog(manifest)
    manifest["devices"][0]["unsupported"] = False

    # Marking a flagship without a device record unsupported omits it from Core-supported chips.
    sm8850 = next(row for row in manifest["devices"] if row["soc"] == "sm8850")
    sm8850["unsupported"] = True
    updated_public, _ = catalog(manifest)
    assert updated_public["chips"]["v81"]["unsupported"]
    assert updated_public["chips"]["v81"]["core"] is None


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

    # Excessively nested JSON (> 32 levels, matching Kotlin StrictManifestJsonParser) MUST fail.
    nested = "[" * 33 + "]" * 33
    write_pair(nested)
    with pytest.raises(ValueError, match="nesting depth"):
        validate_models_catalog(manifest, site_models, asset_models)

    # Oversized JSON (> 256 KiB) MUST fail.
    big_doc = base_doc()
    big_doc["models"][0]["name"] = "A" * 270_000
    write_pair(json.dumps(big_doc))
    with pytest.raises(ValueError, match="out of allowed range"):
        validate_models_catalog(manifest, site_models, asset_models)


@pytest.mark.parametrize("value", [True, 1, "true"])
def test_community_report_cannot_promote_chip(manifest, value):
    # sm8550 remains `compat` in soc_registry.toml; a community report must not promote it.
    manifest["devices"][4]["device"] = {
        "zh": "测试机型",
        "en": "Test Device",
        "issue": 99,
        "verified": value,
    }
    with pytest.raises(ValueError, match="verification"):
        catalog(manifest)


def _fake_github_release(
    tag: str,
    apk_name: str,
    *,
    prerelease: bool,
    draft: bool = False,
    sha: str = "e" * 64,
    size: int = 51_234_567,
    extra_assets: list[dict] | None = None,
) -> dict:
    checksum_name = f"{apk_name}.sha256" if tag.startswith("detect-") else "SHA256SUMS.txt"
    assets = [
        {"name": apk_name, "state": "uploaded", "size": size, "digest": f"sha256:{sha}"},
        {"name": checksum_name, "state": "uploaded", "size": 128, "digest": f"sha256:{'1' * 64}"},
    ]
    if extra_assets:
        assets.extend(extra_assets)
    return {
        "tag_name": tag,
        "draft": draft,
        "prerelease": prerelease,
        "assets": assets,
    }


@pytest.fixture
def archive_manifest():
    """Self-contained pre-v0.4.0 archive fixture independent of live build/release-manifest.json."""
    return {
        "downloads": "preview",
        "archive": {
            "core_qcom": {
                "tag": "v0.2.2",
                "file": "bellbird-v0.2.2-qcom-arm64.apk",
                "bytes": 44436632,
                "sha256": "a" * 64,
            },
            "detect": {
                "tag": "detect-v0.2.0",
                "file": "Bellbird-Detect.apk",
                "bytes": 2681611,
                "sha256": "b" * 64,
            },
        },
        "preview": {
            "core_qcom": {
                "tag": "v0.3.0-rc.2",
                "file": "bellbird-v0.3.0-rc.2-qcom-arm64.apk",
                "bytes": 44535660,
                "sha256": "c" * 64,
            },
        },
        "devices": [
            {"soc": "sm8750", "device": {"zh": "小米 15", "en": "Xiaomi 15", "verified": True}},
            {"soc": "sm8650", "device": {"zh": "联想 TB710FU", "en": "Lenovo TB710FU", "issue": 17}},
            {"soc": "sm8950", "also": ["sm8975"]},
            {"soc": "sm8850"},
            {"soc": "sm8550"},
            {"soc": "mt6991", "unsupported": True},
            {"soc": "sm8475", "also": ["sm8450"], "unsupported": True},
        ],
        "notes": {
            "v0.2.2": "Historical v0.2.2",
            "detect-v0.2.0": "Detect v0.2.0",
            "v0.3.0-rc.2": "Historical v0.3.0-rc.2",
        },
        "preview_warning": "Preview warning.",
        "scope": {"zh": "高通范围", "en": "Qualcomm scope"},
    }


def test_sync_release_preview_v040_rc1_activates_core_ready(archive_manifest):
    data = archive_manifest
    rel = _fake_github_release("v0.4.0-rc.1", "bellbird-v0.4.0-rc.1-qcom-arm64.apk", prerelease=True)
    updated, msg = sync_release(data, "v0.4.0-rc.1", release=rel)
    assert updated is True
    assert "preview" in msg
    assert data["downloads"] == "preview"
    assert data["preview"]["core_qcom"]["version_code"] == 40001
    public, channels = catalog(data)
    assert public["coreReady"] is True
    assert public["minCoreVersion"] == "v0.4.0"
    assert public["assets"]["core_qcom"]["version"] == "v0.4.0-rc.1"
    notes = render_notes(data, public, channels)
    assert "v0.4.0-rc.1" in notes
    assert "v0.3.0-rc.2" not in data["notes"]
    # Re-syncing the exact same release is idempotent.
    updated_again, _ = sync_release(data, "v0.4.0-rc.1", release=rel)
    assert updated_again is False


def test_sync_release_stable_v040_migrates_archive_and_clears_older_preview(archive_manifest):
    data = archive_manifest
    rel = _fake_github_release("v0.4.0", "bellbird-v0.4.0-qcom-arm64.apk", prerelease=False)
    updated, _ = sync_release(data, "v0.4.0", release=rel)
    assert updated is True
    assert "archive" not in data
    assert data["downloads"] == "stable"
    assert data["stable"]["core_qcom"]["version_code"] == 40099
    assert data["stable"]["detect"]["tag"] == "detect-v0.2.0"
    assert data["preview"] == {}
    public, channels = catalog(data)
    assert public["coreReady"] is True
    assert public["unverified"] is False
    notes = render_notes(data, public, channels)
    assert set(notes) == {"v0.4.0", "detect-v0.2.0"}
    assert set(data["notes"]) == {"v0.4.0", "detect-v0.2.0"}

    # Refreshing stable channel succeeds even when Detect release is marked prerelease=True on GitHub.
    detect_pre = _fake_github_release("detect-v0.2.0", "Bellbird-Detect.apk", prerelease=True, size=2_681_611)
    refresh(data["stable"], False, {"v0.4.0": rel, "detect-v0.2.0": detect_pre})

    # Cutting a newer preview RC after stable keeps downloads on stable.
    rc_rel = _fake_github_release("v0.4.1-rc.1", "bellbird-v0.4.1-rc.1-qcom-arm64.apk", prerelease=True)
    updated_rc, _ = sync_release(data, "v0.4.1-rc.1", release=rc_rel)
    assert updated_rc is True
    assert data["downloads"] == "stable"
    assert data["preview"]["core_qcom"]["version_code"] == 40101
    public2, channels2 = catalog(data)
    assert set(render_notes(data, public2, channels2)) == {"v0.4.0", "v0.4.1-rc.1", "detect-v0.2.0"}


def test_sync_release_detect_and_guardrails(archive_manifest):
    data = archive_manifest
    detect_rel = _fake_github_release("detect-v0.3.0", "Bellbird-Detect.apk", prerelease=False, size=2_800_000)
    updated, _ = sync_release(data, "detect-v0.3.0", release=detect_rel)
    assert updated is True
    assert data["archive"]["detect"]["tag"] == "detect-v0.3.0"
    public, channels = catalog(data)
    assert "detect-v0.3.0" in render_notes(data, public, channels)
    assert "detect-v0.2.0" not in data["notes"]

    # Refreshing archive Detect with prerelease=False matches sync_release channel policy.
    refresh({"detect": data["archive"]["detect"]}, True, {"detect-v0.3.0": detect_rel})

    # Downgrading detect is ignored with ignore_unmanaged and rejected without it.
    older_detect = _fake_github_release("detect-v0.2.0", "Bellbird-Detect.apk", prerelease=True)
    assert sync_release(data, "detect-v0.2.0", release=older_detect, ignore_unmanaged=True)[0] is False
    with pytest.raises(ValueError, match="older detect"):
        sync_release(data, "detect-v0.2.0", release=older_detect)

    # Legacy pre-v0.4.0, unmanaged model tags, and drafts are ignored cleanly with ignore_unmanaged.
    assert sync_release(data, "v0.3.0", ignore_unmanaged=True)[0] is False
    assert sync_release(data, "model-v4-rc.1", ignore_unmanaged=True)[0] is False
    draft_rel = _fake_github_release("v0.4.0", "bellbird-v0.4.0-qcom-arm64.apk", prerelease=False, draft=True)
    assert sync_release(data, "v0.4.0", release=draft_rel, ignore_unmanaged=True)[0] is False

    # Wrong channel flag, extra APK, or missing digest fail loudly even with ignore_unmanaged.
    bad_chan = _fake_github_release("v0.4.0", "bellbird-v0.4.0-qcom-arm64.apk", prerelease=True)
    with pytest.raises(ValueError, match="Wrong release channel"):
        sync_release(data, "v0.4.0", release=bad_chan, ignore_unmanaged=True)

    extra_apk = _fake_github_release(
        "v0.4.0",
        "bellbird-v0.4.0-qcom-arm64.apk",
        prerelease=False,
        extra_assets=[{"name": "bellbird-extra.apk", "state": "uploaded", "size": 100, "digest": f"sha256:{'2' * 64}"}],
    )
    with pytest.raises(ValueError, match="Unexpected APK asset set"):
        sync_release(data, "v0.4.0", release=extra_apk, ignore_unmanaged=True)

    missing_digest = _fake_github_release("v0.4.0", "bellbird-v0.4.0-qcom-arm64.apk", prerelease=False)
    missing_digest["assets"][0]["digest"] = None
    with pytest.raises(ValueError, match="Missing sha256 digest"):
        sync_release(data, "v0.4.0", release=missing_digest, ignore_unmanaged=True)


def test_validate_models_catalog_optional_languages(manifest, tmp_path):
    manifest["stable"]["core_qcom"].update(
        tag="v0.4.0", file="bellbird-v0.4.0-qcom-arm64.apk", version_code=40099
    )
    site_models = tmp_path / "site_models.json"
    asset_models = tmp_path / "asset_models.json"

    def write_pair(doc: dict) -> None:
        raw = json.dumps(doc, indent=2) + "\n"
        site_models.write_text(raw, encoding="utf-8")
        asset_models.write_text(raw, encoding="utf-8")

    def base_doc(languages=None) -> dict:
        entry = {
            "id": "voxcpm2",
            "name": "VoxCPM2 2.0B",
            "sizeBytes": 1681376732,
            "capabilities": ["tts"],
            "status": "available",
            "targets": {},
        }
        if languages is not None:
            entry["languages"] = languages
        return {"schemaVersion": 1, "updatedAt": "2026-12-25", "models": [entry]}

    # Omitted is allowed (e.g., music_gen compatibility).
    write_pair(base_doc(None))
    validate_models_catalog(manifest, site_models, asset_models)

    # Valid unique 2-3 letter lowercase codes pass.
    write_pair(base_doc(["zh", "en", "fil"]))
    validate_models_catalog(manifest, site_models, asset_models)

    for bad in ([], ["zh", "zh"], ["EN"], ["zh-CN"], ["a"], ["abcd"], [123], "zh"):
        write_pair(base_doc(bad))
        with pytest.raises(ValueError, match="language"):
            validate_models_catalog(manifest, site_models, asset_models)
