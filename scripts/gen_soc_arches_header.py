#!/usr/bin/env python3
"""Generate or verify SoC registry outputs from `crates/voice-hal/soc_registry.toml`.

Outputs:
    - `crates/voice-hal/include/voice_soc_arches.h`
    - `app/android/app/src/main/kotlin/io/bellbird/tts/packaging/SocGuideSpecsGen.kt`
    - `app/lib/core/platform/models/soc_arches_gen.dart`

Usage:
    python3 scripts/gen_soc_arches_header.py --write
    python3 scripts/gen_soc_arches_header.py --check
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
_TOOLS_DIR = str(REPO_ROOT / "tools")
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)
from bellbird_tools.soc_registry import SOC_REGISTRY_PATH as REGISTRY_PATH, load_soc_registry  # noqa: E402

HEADER_PATH = REPO_ROOT / "crates" / "voice-hal" / "include" / "voice_soc_arches.h"
KOTLIN_GEN_PATH = (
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
    / "SocGuideSpecsGen.kt"
)
DART_GEN_PATH = REPO_ROOT / "app" / "lib" / "core" / "platform" / "models" / "soc_arches_gen.dart"


def _kt_string(value: str) -> str:
    """Return a safely escaped Kotlin double-quoted string literal."""
    if not isinstance(value, str):
        raise ValueError(f"Expected string for Kotlin literal, got {type(value).__name__}")
    out: list[str] = ['"']
    for ch in value:
        code = ord(ch)
        if ch == "\\":
            out.append("\\\\")
        elif ch == '"':
            out.append('\\"')
        elif ch == "$":
            out.append("\\$")
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\r":
            out.append("\\r")
        elif ch == "\t":
            out.append("\\t")
        elif code < 0x20 or code == 0x7F:
            out.append(f"\\u{code:04x}")
        else:
            out.append(ch)
    out.append('"')
    return "".join(out)


def _dart_string(value: str) -> str:
    """Return a safely escaped Dart single-quoted string literal."""
    if not isinstance(value, str):
        raise ValueError(f"Expected string for Dart literal, got {type(value).__name__}")
    out: list[str] = ["'"]
    for ch in value:
        code = ord(ch)
        if ch == "\\":
            out.append("\\\\")
        elif ch == "'":
            out.append("\\'")
        elif ch == "$":
            out.append("\\$")
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\r":
            out.append("\\r")
        elif ch == "\t":
            out.append("\\t")
        elif code < 0x20 or code == 0x7F:
            out.append(f"\\u{code:04x}")
        else:
            out.append(ch)
    out.append("'")
    return "".join(out)


def _chip_query_param(entry: dict[str, Any]) -> str:
    vendor = entry["vendor"]
    status = entry["status"]
    hex_arch = entry["hexagon_arch"]
    arch_str = f"v{hex_arch}" if hex_arch > 0 else ""
    if vendor == "mediatek":
        return entry["id"].lower()
    if vendor == "qualcomm" and (status in {"verified", "compat"} or hex_arch == 69):
        return arch_str
    return "other"


def _sorted_w4a16_arches(data: dict[str, Any]) -> list[tuple[int, str]]:
    return sorted(
        (
            (item["arch"], item["target_tag"])
            for item in data["hexagon_arch"]
            if item["native_w4a16"]
        ),
        key=lambda e: e[0],
    )


def render_header(registry_path: Path) -> str:
    data = load_soc_registry(registry_path)
    entries = sorted(
        (
            (item["arch"], item["target_tag"], 1 if item["native_w4a16"] else 0, item["preferred_weight_bits"])
            for item in data["hexagon_arch"]
        ),
        key=lambda e: e[0],
    )
    cases = "\n".join(f"        case {arch}u:" for arch, _, _, _ in entries)
    w4_cases = "\n".join(
        f"        case {arch}u:" for arch, _, native_w4a16, _ in entries if native_w4a16
    )

    return f"""/* AUTO-GENERATED from crates/voice-hal/soc_registry.toml. DO NOT EDIT BY HAND.
 * Regenerate with: python3 scripts/gen_soc_arches_header.py --write
 * Verify sync with: python3 scripts/gen_soc_arches_header.py --check
 */
#ifndef VOICE_SOC_ARCHES_H
#define VOICE_SOC_ARCHES_H

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {{
#endif

#define VOICE_SOC_REGISTRY_SCHEMA_VERSION 1u
#define VOICE_QNN_KNOWN_ARCH_COUNT {len(entries)}u

static inline bool voice_qnn_is_known_hexagon_arch(uint16_t arch) {{
    switch (arch) {{
{cases}
            return true;
        default:
            return false;
    }}
}}

static inline bool voice_qnn_arch_supports_native_w4a16(uint16_t arch) {{
    switch (arch) {{
{w4_cases}
            return true;
        default:
            return false;
    }}
}}

#ifdef __cplusplus
}}
#endif

#endif /* VOICE_SOC_ARCHES_H */
"""


def _render_kotlin_from_data(data: dict[str, Any]) -> str:
    w4_arches = _sorted_w4a16_arches(data)
    w4_set_items = ", ".join(_kt_string(f"v{arch}") for arch, _ in w4_arches)

    seed_blocks: list[str] = []
    for entry in data["soc"]:
        soc_id = entry.get("id")
        vendor = entry.get("vendor")
        marketing_name = entry.get("marketing_name")
        model_tokens = entry.get("model_tokens")
        soc_ids = entry.get("soc_ids")
        target_tag = entry.get("target_tag")
        hexagon_arch = entry.get("hexagon_arch")
        native_fp16 = entry.get("native_fp16", "unknown")
        physical_vtcm_mb = entry.get("physical_vtcm_mb", 0)
        status = entry.get("status")

        if not isinstance(soc_id, str) or not soc_id:
            raise ValueError(f"Invalid soc.id: {soc_id!r}")
        if not isinstance(vendor, str) or not vendor:
            raise ValueError(f"Invalid soc.vendor for {soc_id}: {vendor!r}")
        if not isinstance(marketing_name, str) or not marketing_name:
            raise ValueError(f"Invalid soc.marketing_name for {soc_id}: {marketing_name!r}")
        if not isinstance(model_tokens, list) or not all(isinstance(t, str) and t for t in model_tokens):
            raise ValueError(f"Invalid soc.model_tokens for {soc_id}: {model_tokens!r}")
        if not isinstance(soc_ids, list) or not all(type(n) is int and n > 0 for n in soc_ids):
            raise ValueError(f"Invalid soc.soc_ids for {soc_id}: {soc_ids!r}")
        if not isinstance(target_tag, str) or not target_tag:
            raise ValueError(f"Invalid soc.target_tag for {soc_id}: {target_tag!r}")
        if type(hexagon_arch) is not int or hexagon_arch < 0:
            raise ValueError(f"Invalid soc.hexagon_arch for {soc_id}: {hexagon_arch!r}")
        if type(native_fp16) is not str or native_fp16 not in {"supported", "unsupported", "unknown"}:
            raise ValueError(f"Invalid soc.native_fp16 for {soc_id}: {native_fp16!r}")
        if type(physical_vtcm_mb) is not int or not (0 <= physical_vtcm_mb <= 64):
            raise ValueError(f"Invalid soc.physical_vtcm_mb for {soc_id}: {physical_vtcm_mb!r}")
        if vendor != "qualcomm":
            if native_fp16 != "unknown":
                raise ValueError(
                    f"Non-Qualcomm soc {soc_id} must set native_fp16='unknown', got {native_fp16!r}"
                )
            if physical_vtcm_mb != 0:
                raise ValueError(
                    f"Non-Qualcomm soc {soc_id} must set physical_vtcm_mb=0, got {physical_vtcm_mb}"
                )
        if not isinstance(status, str) or not status:
            raise ValueError(f"Invalid soc.status for {soc_id}: {status!r}")

        prefixes_expr = (
            "listOf(" + ", ".join(_kt_string(tok) for tok in model_tokens) + ")"
            if model_tokens
            else "emptyList()"
        )
        soc_ids_expr = (
            "listOf(" + ", ".join(str(n) for n in soc_ids) + ")"
            if soc_ids
            else "emptyList()"
        )
        arch_str = f"v{hexagon_arch}" if hexagon_arch > 0 else ""
        chip_query_param = _chip_query_param(entry)

        seed_blocks.append(
            "\n".join(
                [
                    "    SocRegistrySeed(",
                    f"        canonicalCode = {_kt_string(soc_id.upper())},",
                    f"        vendor = {_kt_string(vendor)},",
                    f"        modelPrefixes = {prefixes_expr},",
                    f"        socIds = {soc_ids_expr},",
                    f"        marketingName = {_kt_string(marketing_name)},",
                    f"        targetTag = {_kt_string(target_tag)},",
                    f"        hexagonArch = {_kt_string(arch_str)},",
                    f"        nativeFp16 = {_kt_string(native_fp16)},",
                    f"        physicalVtcmMb = {physical_vtcm_mb},",
                    f"        supportTier = {_kt_string(status)},",
                    f"        chipQueryParam = {_kt_string(chip_query_param)},",
                    "    ),",
                ]
            )
        )

    seeds_body = "\n".join(seed_blocks)
    return "\n".join(
        [
            "// AUTO-GENERATED from crates/voice-hal/soc_registry.toml. DO NOT EDIT BY HAND.",
            "// Regenerate with: python3 scripts/gen_soc_arches_header.py --write",
            "// Verify sync with: python3 scripts/gen_soc_arches_header.py --check",
            "package io.bellbird.tts.packaging",
            "",
            f"internal val W4A16_HEXAGON_ARCHES: Set<String> = setOf({w4_set_items})",
            "",
            "internal data class SocRegistrySeed(",
            "    val canonicalCode: String,",
            "    val vendor: String,",
            "    val modelPrefixes: List<String>,",
            "    val socIds: List<Int>,",
            "    val marketingName: String,",
            "    val targetTag: String,",
            "    val hexagonArch: String,",
            "    val nativeFp16: String,",
            "    val physicalVtcmMb: Int,",
            "    val supportTier: String,",
            "    val chipQueryParam: String,",
            ")",
            "",
            "internal val SOC_REGISTRY_SEEDS: List<SocRegistrySeed> = listOf(",
            seeds_body,
            ")",
            "",
        ]
    )


def render_kotlin(registry_path: Path = REGISTRY_PATH) -> str:
    return _render_kotlin_from_data(load_soc_registry(registry_path))


def _render_dart_from_data(data: dict[str, Any]) -> str:
    w4_arches = _sorted_w4a16_arches(data)
    arch_items = ", ".join(_dart_string(f"v{arch}") for arch, _ in w4_arches)
    tag_lines = "\n".join(f"  {_dart_string(tag)}," for _, tag in w4_arches)

    return "\n".join(
        [
            "// AUTO-GENERATED from crates/voice-hal/soc_registry.toml. DO NOT EDIT BY HAND.",
            "// Regenerate with: python3 scripts/gen_soc_arches_header.py --write",
            "// Verify sync with: python3 scripts/gen_soc_arches_header.py --check",
            "",
            f"const Set<String> kW4a16HexagonArches = {{{arch_items}}};",
            "",
            "const Set<String> kW4a16TargetTags = {",
            tag_lines,
            "};",
            "",
        ]
    )


def render_dart(registry_path: Path = REGISTRY_PATH) -> str:
    return _render_dart_from_data(load_soc_registry(registry_path))


def rendered_outputs(registry_path: Path = REGISTRY_PATH) -> dict[Path, str]:
    data = load_soc_registry(registry_path)
    return {
        HEADER_PATH: render_header(registry_path),
        KOTLIN_GEN_PATH: _render_kotlin_from_data(data),
        DART_GEN_PATH: _render_dart_from_data(data),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate/check C, Kotlin, and Dart SoC registry files from soc_registry.toml"
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--write", action="store_true", help="Write generated files to disk")
    group.add_argument("--check", action="store_true", help="Verify generated files match soc_registry.toml")
    args = parser.parse_args(argv)

    outputs = rendered_outputs(REGISTRY_PATH)
    if args.write:
        for path, rendered in outputs.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(rendered.encode("utf-8"))
            print(f"[ok] wrote {path.relative_to(REPO_ROOT)}")
        return 0

    stale = False
    for path, rendered in outputs.items():
        rel = path.relative_to(REPO_ROOT)
        if not path.is_file():
            print(f"[fail] missing {rel}; run --write", file=sys.stderr)
            stale = True
            continue
        actual_bytes = path.read_bytes()
        expected_bytes = rendered.encode("utf-8")
        if actual_bytes != expected_bytes:
            print(
                f"[fail] {rel} is out of sync with {REGISTRY_PATH.relative_to(REPO_ROOT)}; "
                "run: python3 scripts/gen_soc_arches_header.py --write",
                file=sys.stderr,
            )
            stale = True
            continue
        print(f"[ok] {rel} is in sync with soc_registry.toml")

    return 1 if stale else 0


if __name__ == "__main__":
    raise SystemExit(main())
