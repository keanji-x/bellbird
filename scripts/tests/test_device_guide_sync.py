"""CI anti-drift check ensuring generated C/Kotlin/Dart SoC tables mirror soc_registry.toml 1:1."""

from __future__ import annotations

import importlib.util
import re
import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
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
    / "packaging"
    / "DeviceModelGuide.kt"
)
MODEL_GUIDE_DART_PATH = (
    REPO_ROOT / "app" / "lib" / "core" / "platform" / "models" / "model_guide_info.dart"
)


def _load_codegen_module():
    spec = importlib.util.spec_from_file_location("gen_soc_arches_header", GEN_SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _unescape_quoted_literal(raw: str, quote: str) -> str:
    out: list[str] = []
    i = 0
    n = len(raw)
    while i < n:
        ch = raw[i]
        if ch != "\\":
            out.append(ch)
            i += 1
            continue
        assert i + 1 < n, f"Trailing backslash in literal: {raw!r}"
        nxt = raw[i + 1]
        if nxt == "\\":
            out.append("\\")
            i += 2
        elif nxt == quote:
            out.append(quote)
            i += 2
        elif nxt == "$":
            out.append("$")
            i += 2
        elif nxt == "n":
            out.append("\n")
            i += 2
        elif nxt == "r":
            out.append("\r")
            i += 2
        elif nxt == "t":
            out.append("\t")
            i += 2
        elif nxt == "u":
            hex_part = raw[i + 2 : i + 6]
            assert len(hex_part) == 4, f"Invalid \\u escape in literal: {raw!r}"
            out.append(chr(int(hex_part, 16)))
            i += 6
        else:
            raise AssertionError(f"Unsupported escape \\{nxt} in literal: {raw!r}")
    return "".join(out)


def _extract_quoted_literals(expr: str, quote: str) -> list[str]:
    pattern = re.compile(rf'{re.escape(quote)}((?:\\.|[^{re.escape(quote)}\\])*){re.escape(quote)}')
    return [_unescape_quoted_literal(m.group(1), quote) for m in pattern.finditer(expr)]


def _parse_generated_kotlin_seeds(kt_text: str) -> tuple[list[str], list[dict[str, object]]]:
    w4_match = re.search(
        r"internal val W4A16_HEXAGON_ARCHES:\s*Set<String>\s*=\s*setOf\(([^)]*)\)",
        kt_text,
    )
    assert w4_match, "Missing W4A16_HEXAGON_ARCHES in SocGuideSpecsGen.kt"
    w4_arches = _extract_quoted_literals(w4_match.group(1), '"')

    list_marker = "internal val SOC_REGISTRY_SEEDS: List<SocRegistrySeed> = listOf("
    start = kt_text.index(list_marker) + len(list_marker)
    depth = 1
    i = start
    while i < len(kt_text) and depth > 0:
        if kt_text[i] == "(":
            depth += 1
        elif kt_text[i] == ")":
            depth -= 1
        i += 1
    assert depth == 0, "Unbalanced parentheses in SOC_REGISTRY_SEEDS"
    block = kt_text[start : i - 1]

    seeds: list[dict[str, object]] = []
    cursor = 0
    while True:
        idx = block.find("SocRegistrySeed(", cursor)
        if idx < 0:
            break
        body_start = idx + len("SocRegistrySeed(")
        depth = 1
        j = body_start
        while j < len(block) and depth > 0:
            if block[j] == "(":
                depth += 1
            elif block[j] == ")":
                depth -= 1
            j += 1
        assert depth == 0, "Unbalanced parentheses in SocRegistrySeed"
        body = block[body_start : j - 1]
        cursor = j

        def str_field(name: str) -> str:
            m = re.search(rf'\b{name}\s*=\s*"((?:\\.|[^"\\])*)"', body)
            assert m, f"Missing string field '{name}' in SocRegistrySeed:\n{body}"
            return _unescape_quoted_literal(m.group(1), '"')

        def int_field(name: str) -> int:
            m = re.search(rf"\b{name}\s*=\s*(\d+)\b", body)
            assert m, f"Missing int field '{name}' in SocRegistrySeed:\n{body}"
            return int(m.group(1))

        if re.search(r"\bmodelPrefixes\s*=\s*emptyList\(\)", body):
            model_prefixes: list[str] = []
        else:
            pm = re.search(r"\bmodelPrefixes\s*=\s*listOf\(([^)]*)\)", body)
            assert pm, f"Missing modelPrefixes in SocRegistrySeed:\n{body}"
            model_prefixes = _extract_quoted_literals(pm.group(1), '"')

        if re.search(r"\bsocIds\s*=\s*emptyList\(\)", body):
            soc_ids: list[int] = []
        else:
            sm = re.search(r"\bsocIds\s*=\s*listOf\(([^)]*)\)", body)
            assert sm, f"Missing socIds in SocRegistrySeed:\n{body}"
            soc_ids = [int(tok.strip()) for tok in sm.group(1).split(",") if tok.strip()]

        seeds.append(
            {
                "canonicalCode": str_field("canonicalCode"),
                "vendor": str_field("vendor"),
                "modelPrefixes": model_prefixes,
                "socIds": soc_ids,
                "marketingName": str_field("marketingName"),
                "targetTag": str_field("targetTag"),
                "hexagonArch": str_field("hexagonArch"),
                "nativeFp16": str_field("nativeFp16"),
                "physicalVtcmMb": int_field("physicalVtcmMb"),
                "supportTier": str_field("supportTier"),
                "chipQueryParam": str_field("chipQueryParam"),
            }
        )
    return w4_arches, seeds


def _parse_generated_dart_sets(dart_text: str) -> tuple[list[str], list[str]]:
    arch_match = re.search(
        r"const Set<String> kW4a16HexagonArches\s*=\s*\{([^}]*)\};",
        dart_text,
    )
    assert arch_match, "Missing kW4a16HexagonArches in soc_arches_gen.dart"
    tag_match = re.search(
        r"const Set<String> kW4a16TargetTags\s*=\s*\{([^}]*)\};",
        dart_text,
    )
    assert tag_match, "Missing kW4a16TargetTags in soc_arches_gen.dart"
    return (
        _extract_quoted_literals(arch_match.group(1), "'"),
        _extract_quoted_literals(tag_match.group(1), "'"),
    )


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
        actual_bytes = path.read_bytes()
        expected_bytes = rendered.encode("utf-8")
        assert actual_bytes == expected_bytes, (
            f"{rel} is out of sync (byte mismatch) with soc_registry.toml; "
            "run: python3 scripts/gen_soc_arches_header.py --write"
        )


def test_generated_kotlin_and_dart_semantics_independently_match_toml() -> None:
    codegen = _load_codegen_module()
    registry = tomllib.loads(SOC_REGISTRY_PATH.read_text(encoding="utf-8"))

    sorted_w4 = sorted(
        (entry for entry in registry["hexagon_arch"] if entry["native_w4a16"]),
        key=lambda e: e["arch"],
    )
    expected_w4_arches = [f"v{entry['arch']}" for entry in sorted_w4]
    expected_w4_tags = [entry["target_tag"] for entry in sorted_w4]

    kt_text = codegen.KOTLIN_GEN_PATH.read_bytes().decode("utf-8")
    kt_w4_arches, kt_seeds = _parse_generated_kotlin_seeds(kt_text)
    assert kt_w4_arches == expected_w4_arches, (
        f"SocGuideSpecsGen.kt W4A16_HEXAGON_ARCHES drift: {kt_w4_arches} != {expected_w4_arches}"
    )

    expected_seeds: list[dict[str, object]] = []
    for reg in registry["soc"]:
        soc_id = reg["id"].lower()
        vendor = reg["vendor"]
        hex_arch = reg["hexagon_arch"]
        arch_str = f"v{hex_arch}" if hex_arch > 0 else ""
        status = reg["status"]
        if vendor == "mediatek":
            chip_query_param = soc_id
        elif vendor == "qualcomm" and (status in {"verified", "compat"} or hex_arch == 69):
            chip_query_param = arch_str
        else:
            chip_query_param = "other"
        expected_seeds.append(
            {
                "canonicalCode": soc_id.upper(),
                "vendor": vendor,
                "modelPrefixes": list(reg["model_tokens"]),
                "socIds": list(reg["soc_ids"]),
                "marketingName": reg["marketing_name"],
                "targetTag": reg["target_tag"],
                "hexagonArch": arch_str,
                "nativeFp16": reg.get("native_fp16", "unknown"),
                "physicalVtcmMb": reg.get("physical_vtcm_mb", 0),
                "supportTier": status,
                "chipQueryParam": chip_query_param,
            }
        )

    assert len(kt_seeds) == len(expected_seeds), "SocRegistrySeed count mismatch"
    assert kt_seeds == expected_seeds, "SocGuideSpecsGen.kt entries drift from soc_registry.toml"

    dart_text = codegen.DART_GEN_PATH.read_bytes().decode("utf-8")
    dart_w4_arches, dart_w4_tags = _parse_generated_dart_sets(dart_text)
    assert dart_w4_arches == expected_w4_arches, (
        f"soc_arches_gen.dart kW4a16HexagonArches drift: {dart_w4_arches} != {expected_w4_arches}"
    )
    assert dart_w4_tags == expected_w4_tags, (
        f"soc_arches_gen.dart kW4a16TargetTags drift: {dart_w4_tags} != {expected_w4_tags}"
    )


def test_codegen_check_rejects_crlf_byte_drift(monkeypatch, tmp_path: Path) -> None:
    codegen = _load_codegen_module()
    outputs = codegen.rendered_outputs(SOC_REGISTRY_PATH)
    target = tmp_path / "soc_arches_gen.dart"
    expected_text = outputs[codegen.DART_GEN_PATH]
    target.write_bytes(expected_text.replace("\n", "\r\n").encode("utf-8"))

    monkeypatch.setattr(codegen, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(codegen, "REGISTRY_PATH", tmp_path / "soc_registry.toml")
    monkeypatch.setattr(codegen, "rendered_outputs", lambda _path: {target: expected_text})
    assert codegen.main(["--check"]) == 1

    target.write_bytes(expected_text.encode("utf-8"))
    assert codegen.main(["--check"]) == 0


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


def test_sm8650_verified_and_v73_no_fp16_detect_only_invariants() -> None:
    registry = tomllib.loads(SOC_REGISTRY_PATH.read_text(encoding="utf-8"))
    arches = {entry["arch"]: entry for entry in registry["hexagon_arch"]}
    socs = {entry["id"]: entry for entry in registry["soc"]}

    assert arches[73]["default_qnn_soc_model"] == 43
    assert socs["sm8650"]["status"] == "verified"
    assert socs["sm8650"]["soc_ids"] == [557, 696]
    assert socs["sm7675"]["soc_ids"] == [632]
    assert socs["sm7675"]["qnn_soc_model"] == 0
    assert socs["sm7675"]["status"] == "detect_only"
    assert socs["sm8550"]["native_fp16"] == "supported"
    assert socs["sm8550"]["physical_vtcm_mb"] == 0
    assert socs["sm7675"]["native_fp16"] == "unsupported"
    assert socs["sm7675"]["physical_vtcm_mb"] == 4
    assert socs["sm8950"]["physical_vtcm_mb"] == 8
    assert socs["sm8975"]["physical_vtcm_mb"] == 12
    assert arches[85]["vtcm_mb"] == 8
    assert socs["mt6991"]["native_fp16"] == "unknown"
    assert socs["mt6991"]["physical_vtcm_mb"] == 0
    for soc_id in ("sm8635", "sm8735"):
        assert socs[soc_id]["soc_ids"] == []
        assert socs[soc_id]["qnn_soc_model"] == 0
        assert socs[soc_id]["native_fp16"] == "unsupported"
        assert socs[soc_id]["physical_vtcm_mb"] == 0
        assert socs[soc_id]["status"] == "detect_only"


def test_load_soc_registry_rejects_invalid_fp16_and_non_qcom_vtcm(tmp_path: Path) -> None:
    import sys

    import pytest

    tools_dir = str(REPO_ROOT / "tools")
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    from bellbird_tools.soc_registry import load_soc_registry

    base = SOC_REGISTRY_PATH.read_text(encoding="utf-8")
    bad_fp16 = tmp_path / "bad_fp16.toml"
    bad_fp16.write_text(
        base.replace('native_fp16 = "supported"', 'native_fp16 = "maybe"', 1),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="native_fp16"):
        load_soc_registry(bad_fp16)

    bad_vtcm = tmp_path / "bad_vtcm.toml"
    bad_vtcm.write_text(
        base.replace(
            'native_fp16 = "unknown"\nphysical_vtcm_mb = 0\nstatus = "compat"',
            'native_fp16 = "unknown"\nphysical_vtcm_mb = 8\nstatus = "compat"',
            1,
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="physical_vtcm_mb"):
        load_soc_registry(bad_vtcm)

    # Non-Qualcomm entries must keep native_fp16 = "unknown" (reject supported & unsupported).
    codegen = _load_codegen_module()
    for bad_val in ("supported", "unsupported"):
        bad_non_qcom_toml = tmp_path / f"bad_non_qcom_{bad_val}.toml"
        bad_non_qcom_toml.write_text(
            base.replace(
                'id = "mt6991"\nvendor = "mediatek"',
                'id = "mt9999"\nvendor = "mediatek"',
                1,
            ).replace(
                'native_fp16 = "unknown"\nphysical_vtcm_mb = 0\nstatus = "compat"',
                f'native_fp16 = "{bad_val}"\nphysical_vtcm_mb = 0\nstatus = "compat"',
                1,
            ),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="native_fp16"):
            load_soc_registry(bad_non_qcom_toml)

        parsed = tomllib.loads(bad_non_qcom_toml.read_text(encoding="utf-8"))
        with pytest.raises(ValueError, match="native_fp16"):
            codegen._render_kotlin_from_data(parsed)

    # Direct _render_kotlin_from_data check for non-Qualcomm non-zero physical_vtcm_mb.
    parsed_vtcm = tomllib.loads(bad_vtcm.read_text(encoding="utf-8"))
    with pytest.raises(ValueError, match="physical_vtcm_mb"):
        codegen._render_kotlin_from_data(parsed_vtcm)

    # Omitted native_fp16 / physical_vtcm_mb must normalize to "unknown" / 0 in returned dicts.
    omitted_toml = tmp_path / "omitted_caps.toml"
    omitted_toml.write_text(
        base.replace(
            'native_fp16 = "unknown"\nphysical_vtcm_mb = 0\nstatus = "compat"',
            'status = "compat"',
            1,
        ),
        encoding="utf-8",
    )
    normalized = load_soc_registry(omitted_toml)
    mt_entry = next(e for e in normalized["soc"] if e["id"] == "mt6991")
    assert mt_entry["native_fp16"] == "unknown"
    assert mt_entry["physical_vtcm_mb"] == 0
