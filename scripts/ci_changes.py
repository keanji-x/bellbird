#!/usr/bin/env python3
"""Classify changed repository paths into Bellbird CI lanes (fail-closed)."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

LANES = ("full", "rust_cpp", "python_heavy", "flutter", "android")

_FULL_EXACT = {
    ".github/workflows/ci.yml",
    "scripts/ci_changes.py",
    "scripts/verify-all.sh",
}

_DOC_META_EXACT = {
    ".gitignore",
    ".gitattributes",
    ".github/CODEOWNERS",
    ".github/dependabot.yml",
    ".github/pull_request_template.md",
    "LICENSE",
}

_DOC_META_PREFIXES = (
    "docs/",
    "design/",
    ".github/ISSUE_TEMPLATE/",
)

_OTHER_WORKFLOW_PREFIX = ".github/workflows/"

_SSOT_ALL_LANES = {
    "crates/voice-hal/soc_registry.toml",
    "crates/voice-models/language_registry.toml",
    "scripts/gen_soc_arches_header.py",
    "scripts/gen_language_registry.py",
}


def _all_true() -> dict[str, bool]:
    return {k: True for k in LANES}


def classify_paths(paths: list[str]) -> dict[str, bool]:
    """Return CI lane flags for a list of repo-relative POSIX paths."""
    result = {k: False for k in LANES}
    for raw in paths:
        p = raw.strip().replace("\\", "/")
        if not p:
            continue
        if p in _FULL_EXACT:
            return _all_true()
        if p.endswith(".md") or p in _DOC_META_EXACT or p.startswith(_DOC_META_PREFIXES):
            continue
        if p.startswith(_OTHER_WORKFLOW_PREFIX):
            continue

        matched = False
        if p in _SSOT_ALL_LANES:
            for lane in ("rust_cpp", "python_heavy", "flutter", "android"):
                result[lane] = True
            matched = True

        if p in ("site/models.json", "app/assets/models.json"):
            result["flutter"] = True
            result["python_heavy"] = True
            matched = True
        elif p.startswith("site/"):
            matched = True

        if p in ("Cargo.toml", "Cargo.lock") or p.startswith(
            (
                "crates/",
                "plugins/",
                "third_party/",
                ".cargo/",
                "rust-toolchain",
                "tools/ace-flash/npu/vk_decoder/",
                "tools/detect-app/native/",
            )
        ):
            result["rust_cpp"] = True
            matched = True

        if p.startswith(("crates/voice-service/include/", "crates/voice-contract/")):
            result["android"] = True
            matched = True

        if p.startswith(("tools/", "scripts/", "build/")):
            result["python_heavy"] = True
            matched = True

        if p.startswith("app/scripts/"):
            result["rust_cpp"] = True
            result["android"] = True
            matched = True
        elif p in ("app/pubspec.yaml", "app/pubspec.lock") or p.startswith("app/test_contracts/"):
            result["flutter"] = True
            result["android"] = True
            matched = True
        elif p.startswith("app/android/"):
            result["android"] = True
            matched = True
        elif p.startswith(
            (
                "app/lib/",
                "app/test/",
                "app/integration_test/",
                "app/assets/",
                "app/analysis_options.yaml",
                "app/l10n.yaml",
            )
        ):
            result["flutter"] = True
            matched = True

        if not matched:
            return _all_true()

    return result


def git_changed_paths(base: str, head: str) -> list[str]:
    out = subprocess.check_output(
        ["git", "diff", "--name-only", f"{base}...{head}"],
        text=True,
    )
    return [line.strip() for line in out.splitlines() if line.strip()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compute CI lane flags from git diff.")
    parser.add_argument("--all", action="store_true", help="Enable all CI lanes unconditionally.")
    parser.add_argument("--base", help="Base commit SHA or ref for PR diff.")
    parser.add_argument("--head", default="HEAD", help="Head commit SHA or ref (default: HEAD).")
    args = parser.parse_args(argv)

    if args.all or not args.base:
        lanes = _all_true()
        changed: list[str] = []
    else:
        try:
            changed = git_changed_paths(args.base, args.head)
            lanes = classify_paths(changed)
        except subprocess.CalledProcessError as exc:
            print(f"git diff failed ({exc}); failing closed to full CI", file=sys.stderr)
            changed = []
            lanes = _all_true()

    print(f"Changed files ({len(changed)}):")
    for p in changed[:40]:
        print(f"  - {p}")
    if len(changed) > 40:
        print(f"  ... and {len(changed) - 40} more")
    print("CI lanes:", " ".join(f"{k}={str(lanes[k]).lower()}" for k in LANES))

    gh_out = os.environ.get("GITHUB_OUTPUT")
    if gh_out:
        with Path(gh_out).open("a", encoding="utf-8") as fh:
            for k in LANES:
                fh.write(f"{k}={str(lanes[k]).lower()}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
