"""CLI argument parser and entrypoint for `scripts/build-apk.py`."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Optional, Sequence

from . import BUILD_MODES, DEFAULT_PROFILE_ID
from .builders import execute_build
from .doctor import run_doctor
from .profiles import list_profiles, plan_to_dict, resolve_plan

def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Config-driven Bellbird Android APK builder (Human-friendly & AI-friendly)."
    )
    p.add_argument("--list-profiles", action="store_true", help="List available build profiles and exit.")
    p.add_argument(
        "--profile",
        "-p",
        default=None,
        help=f"Profile ID under build/profiles/ (default: {DEFAULT_PROFILE_ID}; e.g. voxcpm2-npu-v79, shell).",
    )
    p.add_argument(
        "--mode",
        choices=list(BUILD_MODES),
        default=None,
        help="Packaging mode: all-in-one (default for chip profiles), core (default for voxcpm2-core-qcom), or bbpack (signed .bbpack model archive).",
    )
    p.add_argument(
        "--release-naming",
        dest="release_naming",
        action="store_true",
        default=None,
        help="Use standardized lowercase hyphenated release artifact naming (bellbird-<ver>-qcom-arm64.apk / bellbird-model-<ver>-<chip>-<arch>.bbpack).",
    )
    p.add_argument(
        "--no-release-naming",
        dest="release_naming",
        action="store_false",
        help="Use legacy PascalCase artifact naming even if the profile enables release_naming=true.",
    )
    p.add_argument(
        "--release-slug",
        default=None,
        help="Override lowercase hyphenated vendor/chip slug used with --release-naming (e.g. qcom, cpu, mtk, sd8elite-v79, sd8gen2-v73).",
    )
    p.add_argument("--config", "-c", default=None, help="Explicit path to a profile TOML file.")
    p.add_argument("--local-config", default=None, help="Override path to local TOML (default: build/local.toml).")
    p.add_argument("--no-local-config", action="store_true", help="Ignore build/local.toml overrides.")
    p.add_argument("--version", default=None, help="Release version tag (e.g. v1.0.0-beta.7).")
    p.add_argument("--build-number", type=int, default=None, help="Android versionCode (must exceed installed versionCode to upgrade).")
    p.add_argument("--out-dir", default=None, help="Output directory for signed APK, SHA256SUMS.txt, and build-receipt.json.")
    # Path overrides
    p.add_argument("--model", default=None, help="Override path to packed .qtts model.")
    p.add_argument("--voices-dir", default=None, help="Optional directory containing built-in *.wav voice anchors to bundle.")
    p.add_argument("--rebuild-recipe", action="store_true", help="Require fresh compiler evidence even for an archived target")
    p.add_argument("--recipe", help="Use reviewed bbpack recipe in build/recipes (implies B4)")
    p.add_argument("--bbpack-signing-key", default=None, help="Path to Ed25519 PKCS8 PEM private key for signing .bbpack archives (or BELLBIRD_BBPACK_SIGNING_KEY / [signing].bbpack_signing_key).")
    p.add_argument("--min-app-version-code", type=int, default=None, help="Minimum Android versionCode recorded in .bbpack pack_manifest.json (defaults to --build-number).")
    p.add_argument("--full-npu-b4", action="store_true", help="Include shared v79 B4 decode and acoustic graphs")
    p.add_argument("--graph-dir", action="append", default=None, help="Override HTP graph directory (repeatable).")
    p.add_argument("--runtime-libs-dir", default=None, help="Override directory containing QNN/ORT arm64-v8a .so files.")
    p.add_argument("--plugin-so", default=None, help="Path to prebuilt ABI v3 plugin .so (with plugin_mode=prebuilt).")
    p.add_argument("--ort-headers-dir", default=None, help="Directory containing onnxruntime_cxx_api.h.")
    p.add_argument("--litert-headers-dir", default=None, help="Directory containing litert/c/litert_compiled_model.h.")
    p.add_argument("--with-litert-sdk", default=None, help="Optional LiteRT SDK root (include/ + lib/arm64-v8a/) to co-bundle libvoice_plugin_litert.so inside a QNN Core APK.")
    p.add_argument("--python-onnx", default=None, help="Python executable with `onnx` installed (for --auto-cap-ir).")
    p.add_argument("--prosody-model", default=None, help="Path to companion prosody .qtts model (for --with-prosody).")
    # Toolchain overrides
    p.add_argument("--android-sdk", default=None, help="Override Android SDK root.")
    p.add_argument("--android-ndk", default=None, help="Override Android NDK root.")
    # Modes & flags
    p.add_argument("--doctor", action="store_true", help="Run zero-side-effect preflight checks and exit.")
    p.add_argument("--plan", action="store_true", help="Print resolved build plan without executing.")
    p.add_argument("--json", action="store_true", help="Emit machine-readable JSON output (ideal for AI agents).")
    p.add_argument("--auto-cap-ir", action="store_true", help="Cap staged .ctx.onnx copies with ir_version > max_ir_version to max_ir_version.")
    p.add_argument("--fetch-ort-headers", action="store_true", help="Download ORT Android AAR headers from Maven Central if not locally cached.")
    p.add_argument("--allow-debug-sign", action="store_true", help="Allow debug signing if key.properties is absent (local tests only).")
    p.add_argument("--skip-native", action="store_true", help="Reuse existing jniLibs/arm64-v8a/libvoice_engine.so + libvoice_jni.so.")
    p.add_argument("--push", action="store_true", help="Push built APK to /sdcard/Download/ on target ADB phone.")
    p.add_argument("--device", default=None, help="Explicit ADB device serial for --push.")
    p.add_argument(
        "--slim-npu",
        dest="slim_npu",
        action="store_true",
        default=None,
        help="Strip Full-NPU-duplicated CPU weights (~1.41 GiB) from bundled .qtts before staging.",
    )
    p.add_argument(
        "--no-slim-npu",
        dest="slim_npu",
        action="store_false",
        help="Keep full CPU fallback weights inside bundled .qtts even on Full-NPU profiles.",
    )
    p.add_argument(
        "--quantize-embed-q8",
        dest="quantize_embed_q8",
        action="store_true",
        default=None,
        help="Quantize base_lm.embed_tokens F16 -> Q8_0_G32 (~134 MiB savings) when --slim-npu is enabled.",
    )
    p.add_argument(
        "--no-quantize-embed-q8",
        dest="quantize_embed_q8",
        action="store_false",
        help="Keep base_lm.embed_tokens in F16 when --slim-npu is enabled.",
    )
    p.add_argument(
        "--bundle-prosody",
        dest="bundle_prosody",
        action="store_true",
        default=None,
        help="Bundle compressed System 1 prosody director (.qtts.bin) directly inside the APK for out-of-the-box auto-seeding.",
    )
    p.add_argument(
        "--no-bundle-prosody",
        dest="bundle_prosody",
        action="store_false",
        help="Do not bundle prosody director inside the APK.",
    )
    p.add_argument("--with-prosody", action="store_true", help="Also push companion prosody .qtts to /sdcard/Download/ when --push is set.")
    p.add_argument("--allow-downgrade", action="store_true", help="Allow --build-number lower than currently installed versionCode.")
    p.add_argument("--keep-gradle-apk", action="store_true", help="Keep duplicate app/build/.../app-release.apk after copying to out-dir.")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)

    if args.list_profiles:
        profs = list_profiles()
        if args.json:
            print(json.dumps({"profiles": profs}, indent=2, ensure_ascii=False))
        else:
            print("Available Bellbird APK build profiles:")
            for item in profs:
                tag = f" [{item.get('target_tag') or item.get('backend')}]"
                print(f"  - {item['id']:24s}{tag:16s}  {item['name']}")
                if item.get("description"):
                    print(f"    {item['description']}")
        return 0

    if not args.profile and not args.config:
        print("ERROR: Specify --profile <id>, --config <file.toml>, or --list-profiles.", file=sys.stderr)
        return 2

    plan = resolve_plan(args)

    if args.plan and not args.doctor:
        payload = plan_to_dict(plan)
        if args.json:
            print(json.dumps(payload, indent=2, ensure_ascii=False))
        else:
            print(f"Bellbird APK Plan: {plan.profile_name} ({plan.profile_id})")
            for k, v in payload.items():
                print(f"  {k:26s}: {v}")
        return 0

    ok, checks, qtts_info = run_doctor(plan)
    if args.doctor:
        if args.json:
            print(
                json.dumps(
                    {
                        "ready": ok,
                        "plan": plan_to_dict(plan),
                        "checks": [c.to_dict() for c in checks],
                    },
                    indent=2,
                    ensure_ascii=False,
                )
            )
        else:
            print(f"Bellbird APK Doctor: {plan.profile_name} ({plan.profile_id})")
            for c in checks:
                icon = {"ok": "PASS", "warn": "WARN", "fail": "FAIL"}[c.status]
                print(f"  [{icon}] {c.id:20s}: {c.summary}")
                if c.fix:
                    print(f"         fix: {c.fix}")
            print(f"\nOverall: {'READY' if ok else 'BLOCKED'}")
        return 0 if ok else 1

    if not ok:
        if args.json:
            print(
                json.dumps(
                    {"ok": False, "error": "preflight_failed", "checks": [c.to_dict() for c in checks]},
                    indent=2,
                    ensure_ascii=False,
                )
            )
        else:
            print("ERROR: Preflight checks failed. Fix these issues first:\n", file=sys.stderr)
            for c in checks:
                if c.status == "fail":
                    print(f"  [FAIL] {c.id}: {c.summary}", file=sys.stderr)
                    if c.fix:
                        print(f"         fix: {c.fix}", file=sys.stderr)
        return 1

    receipt = execute_build(plan, qtts_info)
    if args.json:
        print(json.dumps({"ok": True, "receipt": receipt}, indent=2, ensure_ascii=False))
    else:
        print("\n==> Bellbird APK Ready!")
        print(f"    APK       : {receipt['apk_path']} ({receipt['apk_size_bytes'] / (1024**2):.1f} MiB)")
        print(f"    Version   : {receipt['version_name']} (versionCode={receipt['version_code']})")
        print(f"    SHA-256   : {receipt['apk_sha256']}")
        print(f"    Receipt   : {plan.out_dir / 'build-receipt.json'}")
        for p_dst in receipt["pushed"]:
            print(f"    Pushed    : {p_dst}")
    return 0
