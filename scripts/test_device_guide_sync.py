"""CI anti-drift check ensuring generated C/Kotlin/Dart SoC tables mirror soc_registry.toml 1:1."""

from __future__ import annotations

import importlib.util
import re
import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SOC_REGISTRY_PATH = REPO_ROOT / "crates" / "voice-hal" / "soc_registry.toml"
GEN_SCRIPT_PATH = REPO_ROOT / "scripts" / "gen_soc_arches_header.py"
DEVICE_GUIDE_KT_PATH = (
    REPO_ROOT
    / "app"
    / "android"
    / "app"
    / "src"
    / "main"
    / "kotlin"
    / "io"
    / "bellbird"
    / "tts"
    / "DeviceModelGuide.kt"
)
MODEL_GUIDE_DART_PATH = REPO_ROOT / "app" / "lib" / "models" / "model_guide_info.dart"


def _load_codegen_module():
    spec = importlib.util.spec_from_file_location("gen_soc_arches_header", GEN_SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_generated_soc_artifacts_match_soc_registry_strictly() -> None:
    codegen = _load_codegen_module()
    outputs = codegen.rendered_outputs(SOC_REGISTRY_PATH)

    expected_targets = {
        codegen.HEADER_PATH,
        codegen.KOTLIN_GEN_PATH,
        codegen.DART_GEN_PATH,
    }
    assert set(outputs.keys()) == expected_targets

    for path, rendered in outputs.items():
        rel = path.relative_to(REPO_ROOT)
        assert path.is_file(), f"Missing generated file: {rel}"
        actual = path.read_text(encoding="utf-8")
        assert actual == rendered, (
            f"{rel} is out of sync with soc_registry.toml; "
            "run: python3 scripts/gen_soc_arches_header.py --write"
        )


def test_soc_registry_core_invariants() -> None:
    registry = tomllib.loads(SOC_REGISTRY_PATH.read_text(encoding="utf-8"))
    arches = {entry["arch"]: entry for entry in registry["hexagon_arch"]}
    seen_ids: set[str] = set()
    seen_soc_ids: set[int] = set()

    for reg in registry["soc"]:
        soc_id = reg["id"].lower()
        assert soc_id not in seen_ids, f"Duplicate soc id: {soc_id}"
        seen_ids.add(soc_id)

        soc_ids = reg["soc_ids"]
        assert len(soc_ids) == len(set(soc_ids)), f"{soc_id}: duplicate soc_ids within entry"
        overlap = seen_soc_ids & set(soc_ids)
        assert not overlap, f"{soc_id}: duplicate numeric soc_ids across entries: {sorted(overlap)}"
        seen_soc_ids.update(soc_ids)

        if reg["vendor"] != "qualcomm":
            assert soc_ids == [], f"{soc_id}: non-Qualcomm entry must have empty soc_ids"
            assert reg["qnn_soc_model"] == 0, f"{soc_id}: non-Qualcomm entry must set qnn_soc_model = 0"
            assert reg["hexagon_arch"] == 0, f"{soc_id}: non-Qualcomm entry must set hexagon_arch = 0"
        else:
            hex_arch = reg["hexagon_arch"]
            assert hex_arch in arches, f"{soc_id}: unknown hexagon_arch {hex_arch}"
            assert reg["target_tag"] == f"qnn:v{hex_arch}", f"{soc_id}: target_tag mismatch"


def test_consumers_use_generated_soc_constants_without_handcoded_lists() -> None:
    kt_text = DEVICE_GUIDE_KT_PATH.read_text(encoding="utf-8")
    assert "W4A16_HEXAGON_ARCHES =" not in kt_text, (
        "DeviceModelGuide.kt must use generated W4A16_HEXAGON_ARCHES from SocGuideSpecsGen.kt"
    )
    assert "SOC_REGISTRY_SEEDS.map" in kt_text, (
        "DeviceModelGuide.kt must derive SOC_GUIDE_SPECS from generated SOC_REGISTRY_SEEDS"
    )
    assert not re.search(r"SOC_GUIDE_SPECS\s*:\s*List<SocGuideSpec>\s*=\s*listOf\(", kt_text), (
        "DeviceModelGuide.kt must not contain a hand-written SOC_GUIDE_SPECS list"
    )

    dart_text = MODEL_GUIDE_DART_PATH.read_text(encoding="utf-8")
    assert "import 'soc_arches_gen.dart';" in dart_text, (
        "model_guide_info.dart must import soc_arches_gen.dart"
    )
    assert "kW4a16HexagonArches" in dart_text, (
        "model_guide_info.dart must reference generated kW4a16HexagonArches"
    )
    assert "kW4a16TargetTags" in dart_text, (
        "model_guide_info.dart must reference generated kW4a16TargetTags"
    )
    assert not re.search(r"\{\s*'v73'\s*,\s*'v75'", dart_text), (
        "model_guide_info.dart must not hardcode W4A16 arch set"
    )
    assert "cleanTag == 'qnn:v73'" not in dart_text, (
        "model_guide_info.dart must not hardcode QNN target tag comparisons"
    )


def test_codegen_string_literal_escaping() -> None:
    codegen = _load_codegen_module()
    assert codegen._kt_string('A"B\\C$D\n\t') == '"A\\"B\\\\C\\$D\\n\\t"'
    assert codegen._dart_string("A'B\\C$D\n\t") == "'A\\'B\\\\C\\$D\\n\\t'"
