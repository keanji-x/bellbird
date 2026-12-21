#!/usr/bin/env python3
"""Generate or verify `crates/voice-hal/include/voice_soc_arches.h` from `soc_registry.toml`.

Usage:
    python3 scripts/gen_soc_arches_header.py --write
    python3 scripts/gen_soc_arches_header.py --check
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
_TOOLS_DIR = str(REPO_ROOT / "tools")
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)
from bellbird_tools.soc_registry import SOC_REGISTRY_PATH as REGISTRY_PATH, load_soc_registry  # noqa: E402

HEADER_PATH = REPO_ROOT / "crates" / "voice-hal" / "include" / "voice_soc_arches.h"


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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate/check voice_soc_arches.h from soc_registry.toml")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--write", action="store_true", help="Write generated header to disk")
    group.add_argument("--check", action="store_true", help="Verify header matches soc_registry.toml")
    args = parser.parse_args(argv)

    rendered = render_header(REGISTRY_PATH)
    if args.write:
        HEADER_PATH.parent.mkdir(parents=True, exist_ok=True)
        HEADER_PATH.write_text(rendered, encoding="utf-8")
        print(f"[ok] wrote {HEADER_PATH.relative_to(REPO_ROOT)}")
        return 0

    if not HEADER_PATH.is_file():
        print(f"[fail] missing {HEADER_PATH.relative_to(REPO_ROOT)}; run --write", file=sys.stderr)
        return 1

    actual = HEADER_PATH.read_text(encoding="utf-8")
    if actual != rendered:
        print(
            f"[fail] {HEADER_PATH.relative_to(REPO_ROOT)} is out of sync with "
            f"{REGISTRY_PATH.relative_to(REPO_ROOT)}; run: python3 scripts/gen_soc_arches_header.py --write",
            file=sys.stderr,
        )
        return 1

    print(f"[ok] {HEADER_PATH.relative_to(REPO_ROOT)} is in sync with soc_registry.toml")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
