"""CI anti-drift check ensuring DeviceModelGuide.kt mirrors soc_registry.toml 1:1."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SOC_REGISTRY_PATH = REPO_ROOT / "crates" / "voice-hal" / "soc_registry.toml"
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


def _extract_specs_block(kt_text: str) -> str:
    marker = "internal val SOC_GUIDE_SPECS: List<SocGuideSpec> = listOf("
    start = kt_text.index(marker) + len(marker)
    depth = 1
    i = start
    while i < len(kt_text) and depth > 0:
        ch = kt_text[i]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        i += 1
    assert depth == 0, "Unbalanced parentheses in SOC_GUIDE_SPECS"
    return kt_text[start : i - 1]


def _parse_kt_soc_specs(kt_text: str) -> dict[str, dict[str, object]]:
    block = _extract_specs_block(kt_text)
    specs: dict[str, dict[str, object]] = {}
    cursor = 0
    while True:
        idx = block.find("SocGuideSpec(", cursor)
        if idx < 0:
            break
        start = idx + len("SocGuideSpec(")
        depth = 1
        i = start
        while i < len(block) and depth > 0:
            if block[i] == "(":
                depth += 1
            elif block[i] == ")":
                depth -= 1
            i += 1
        body = block[start : i - 1]
        cursor = i

        def str_field(name: str) -> str:
            m = re.search(rf'\b{name}\s*=\s*"([^"]*)"', body)
            assert m, f"Missing string field '{name}' in SocGuideSpec:\n{body}"
            return m.group(1)

        canonical = str_field("canonicalCode")
        vendor = str_field("vendor")
        target_tag = str_field("targetTag")
        hexagon_arch = str_field("hexagonArch")
        support_tier = str_field("supportTier")

        prefixes_match = re.search(r"modelPrefixes\s*=\s*listOf\(([^)]*)\)", body)
        assert prefixes_match, f"Missing modelPrefixes for {canonical}"
        model_tokens = set(re.findall(r'"([^"]+)"', prefixes_match.group(1)))

        if "socIds = emptyMap()" in body:
            soc_ids: set[int] = set()
        else:
            soc_ids_match = re.search(r"socIds\s*=\s*mapOf\(([^)]*)\)", body)
            assert soc_ids_match, f"Missing socIds for {canonical}"
            soc_ids = {int(n) for n in re.findall(r"\b(\d+)\s+to\b", soc_ids_match.group(1))}

        chip_param_match = re.search(r'\bchipQueryParam\s*=\s*"([^"]*)"', body)
        chip_query_param = chip_param_match.group(1) if chip_param_match else "other"

        key = canonical.lower()
        assert key not in specs, f"Duplicate canonicalCode '{canonical}' in SOC_GUIDE_SPECS"
        specs[key] = {
            "canonical_code": canonical,
            "vendor": vendor,
            "model_tokens": model_tokens,
            "soc_ids": soc_ids,
            "target_tag": target_tag,
            "hexagon_arch": hexagon_arch,
            "support_tier": support_tier,
            "chip_query_param": chip_query_param,
        }
    return specs


def test_device_model_guide_matches_soc_registry_strictly() -> None:
    registry = tomllib.loads(SOC_REGISTRY_PATH.read_text(encoding="utf-8"))
    reg_socs = {entry["id"].lower(): entry for entry in registry["soc"]}
    kt_specs = _parse_kt_soc_specs(DEVICE_GUIDE_KT_PATH.read_text(encoding="utf-8"))

    assert set(kt_specs.keys()) == set(reg_socs.keys()), (
        f"SoC set drift between soc_registry.toml and DeviceModelGuide.kt: "
        f"missing_in_kt={sorted(set(reg_socs) - set(kt_specs))}, "
        f"extra_in_kt={sorted(set(kt_specs) - set(reg_socs))}"
    )

    seen_soc_ids: set[int] = set()
    for soc_id, reg in reg_socs.items():
        kt = kt_specs[soc_id]
        assert kt["vendor"] == reg["vendor"], f"{soc_id}: vendor drift"
        assert kt["model_tokens"] == set(reg["model_tokens"]), f"{soc_id}: model_tokens drift"
        assert kt["soc_ids"] == set(reg["soc_ids"]), f"{soc_id}: soc_ids drift"
        overlap = seen_soc_ids & kt["soc_ids"]
        assert not overlap, f"{soc_id}: duplicate numeric soc_ids across specs: {sorted(overlap)}"
        seen_soc_ids.update(kt["soc_ids"])
        assert kt["target_tag"] == reg["target_tag"], f"{soc_id}: target_tag drift"
        expected_arch = f"v{reg['hexagon_arch']}" if reg["hexagon_arch"] > 0 else ""
        assert kt["hexagon_arch"] == expected_arch, f"{soc_id}: hexagon_arch drift"
        assert kt["support_tier"] == reg["status"], f"{soc_id}: status/supportTier drift"
        if reg["vendor"] == "mediatek":
            expected_query = soc_id
        elif reg["vendor"] == "qualcomm" and (
            reg["status"] in {"verified", "compat"} or expected_arch == "v69"
        ):
            expected_query = expected_arch
        else:
            expected_query = "other"
        assert kt["chip_query_param"] == expected_query, (
            f"{soc_id}: chipQueryParam drift (got {kt['chip_query_param']!r}, expected {expected_query!r})"
        )
