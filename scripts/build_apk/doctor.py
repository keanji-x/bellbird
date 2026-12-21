"""Preflight `--doctor` readiness checks and graph artifact discovery."""

from __future__ import annotations

import json
import os
import re
import shutil
import stat
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import (
    CheckItem,
    LITERT_DUAL_ACCELERATOR_LIBS,
    LITERT_DUAL_OPTIONAL_LIBS,
    LITERT_DUAL_REQUIRED_LIBS,
    QNN_ARCH_LIB_REGEX,
    QttsInfo,
    ResolvedPlan,
    _assert_direct_regular_file,
    _assert_no_symlink_in_path,
    _assert_non_symlink_dir,
    _collect_builtin_voice_anchors,
    _iter_direct_regular_files,
    _repo_root,
    _sha256_file,
    inspect_qtts_header,
    model_recipe,
    release_catalog,
    validate_accel_backend_id,
    validate_safe_basename,
)
from .profiles import _load_soc_registry_hexagon_arches
from .toolchains import (
    _expected_keystore_sha256,
    _find_android_jar,
    _find_build_tools,
    _resolve_flutter_cmd,
    _resolve_java_home,
    discover_runtime_libs,
    list_online_adb_devices,
    query_installed_version_code,
    resolve_adb_serial,
)

def find_subgraph_artifacts(
    graph_dirs: Sequence[Path], subgraphs: Sequence[str]
) -> Tuple[Dict[str, List[Path]], List[str]]:
    """Locate `.ctx.onnx`, optional `.pf16.ctx.onnx`, and `.ctx_*.bin` for every subgraph.

    Enforces no-follow symlink checks on every graph directory and matched artifact entry, plus
    strict safe basename validation before inspection or staging.
    """
    valid_dirs: List[Path] = []
    for d in graph_dirs:
        try:
            st = os.lstat(d)
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(st.st_mode):
            raise ValueError(f"Refusing symlink graph directory: {d}")
        if not stat.S_ISDIR(st.st_mode):
            continue
        valid_dirs.append(d)

    found: Dict[str, List[Path]] = {}
    missing: List[str] = []
    for sg in subgraphs:
        validate_safe_basename(sg, label="subgraph id")
        matched_dir: Optional[Path] = None
        for d in valid_dirs:
            ctx_path = d / f"{sg}.ctx.onnx"
            try:
                st = os.lstat(ctx_path)
            except FileNotFoundError:
                continue
            if stat.S_ISLNK(st.st_mode):
                raise ValueError(f"Refusing symlink graph artifact: {ctx_path}")
            if stat.S_ISREG(st.st_mode):
                matched_dir = d
                break
        if matched_dir is None:
            missing.append(sg)
            continue

        ctx_file = matched_dir / f"{sg}.ctx.onnx"
        validate_safe_basename(ctx_file.name, label="graph artifact")
        _assert_direct_regular_file(ctx_file)
        files: List[Path] = [ctx_file]

        pf16 = matched_dir / f"{sg}.pf16.ctx.onnx"
        try:
            pf16_st = os.lstat(pf16)
        except FileNotFoundError:
            pf16_st = None
        if pf16_st is not None:
            if stat.S_ISLNK(pf16_st.st_mode):
                raise ValueError(f"Refusing symlink graph artifact: {pf16}")
            if stat.S_ISREG(pf16_st.st_mode):
                validate_safe_basename(pf16.name, label="graph artifact")
                files.append(pf16)

        bin_prefix = f"{sg}.ctx_"
        for cand in sorted(matched_dir.iterdir()):
            if not (cand.name.startswith(bin_prefix) and cand.name.endswith(".bin")):
                continue
            st = os.lstat(cand)
            if stat.S_ISLNK(st.st_mode):
                raise ValueError(f"Refusing symlink graph weight blob: {cand}")
            if stat.S_ISREG(st.st_mode):
                validate_safe_basename(cand.name, label="graph weight blob")
                files.append(cand)
        found[sg] = files
    return found, missing


def find_litert_subgraph_artifacts(
    graph_dirs: Sequence[Path], subgraphs: Sequence[str]
) -> Tuple[Dict[str, List[Path]], List[str]]:
    """Locate `<subgraph>.tflite` for every LiteRT subgraph with strict no-symlink checks."""
    valid_dirs: List[Path] = []
    for d in graph_dirs:
        try:
            st = os.lstat(d)
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(st.st_mode):
            raise ValueError(f"Refusing symlink graph directory: {d}")
        if not stat.S_ISDIR(st.st_mode):
            continue
        valid_dirs.append(d)

    found: Dict[str, List[Path]] = {}
    missing: List[str] = []
    for sg in subgraphs:
        validate_safe_basename(sg, label="subgraph id")
        matched: Optional[Path] = None
        for d in valid_dirs:
            cand = d / f"{sg}.tflite"
            try:
                st = os.lstat(cand)
            except FileNotFoundError:
                continue
            if stat.S_ISLNK(st.st_mode):
                raise ValueError(f"Refusing symlink graph artifact: {cand}")
            if stat.S_ISREG(st.st_mode):
                matched = cand
                break
        if matched is None:
            missing.append(sg)
            continue
        validate_safe_basename(matched.name, label="graph artifact")
        _assert_direct_regular_file(matched)
        found[sg] = [matched]
    return found, missing


def emit_litert_bundle_manifest(
    bundle_dir: Path,
    *,
    target_tag: str,
    model_fp: str,
    subgraphs: Sequence[str],
    litert_version: str = "2.5.0",
) -> Path:
    """Emit `accel_bundle_manifest.json` for a staged LiteRT `.tflite` subgraph bundle."""
    if not re.fullmatch(r"[0-9a-f]{32}", model_fp):
        raise ValueError(f"Invalid model_fp (expected 32 lowercase hex chars): {model_fp!r}")
    if not target_tag or not target_tag.startswith("litert:"):
        raise ValueError(f"Invalid LiteRT target_tag: {target_tag!r}")
    sg_map: Dict[str, Any] = {}
    for sg in subgraphs:
        validate_safe_basename(sg, label="subgraph id")
        fpath = bundle_dir / f"{sg}.tflite"
        _assert_direct_regular_file(fpath)
        sg_map[sg] = {
            "files": {
                fpath.name: _sha256_file(fpath),
            }
        }
    manifest = {
        "schema_version": 1,
        "runtime_abi": 3,
        "backend_id": "litert",
        "target_tag": target_tag,
        "model_fp": model_fp,
        "runtime_compat": {
            "litert_version": litert_version,
        },
        "subgraphs": sg_map,
    }
    out_path = bundle_dir / "accel_bundle_manifest.json"
    out_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return out_path


def _verify_recipe_inputs(plan: Dict[str, Any], qtts: Optional[Path], graphs: Dict[str, List[Path]]) -> None:
    paths = [p for group in graphs.values() for p in group]
    roots = {p.parent for p in paths}
    if len(roots) != 1:
        raise ValueError("Expected one recipe artifact directory")
    lock = model_recipe.pack_metadata(plan["id"], roots.pop(), plan)["lock"]
    model_recipe.verify_files(lock["files"], {p.name: p for p in paths})
    if not qtts or model_recipe.digest(qtts) not in (lock["source_qtts_sha256"], lock["slim_sha256"]):
        raise ValueError("Recipe source .qtts mismatch")


def _import_compile_htp_offline():
    import compile_htp_offline  # type: ignore

    return compile_htp_offline


def run_doctor(plan: ResolvedPlan) -> Tuple[bool, List[CheckItem], Optional[QttsInfo]]:
    checks: List[CheckItem] = []
    qtts_info: Optional[QttsInfo] = None
    is_core = plan.mode == "core"
    is_bbpack = plan.mode == "bbpack"

    # 1. Android SDK & build-tools
    if is_bbpack:
        checks.append(CheckItem("android_sdk", "ok", "bbpack mode (Android SDK not required)"))
    else:
        bt = _find_build_tools(plan.android_sdk)
        sdk_tools_ok = bool(
            bt and (bt / "zipalign").is_file() and (bt / "apksigner").is_file() and (bt / "aapt2").is_file()
        )
        if sdk_tools_ok:
            checks.append(
                CheckItem(
                    "android_sdk",
                    "ok",
                    f"Android SDK ready ({bt.name})",
                    {"sdk": str(plan.android_sdk), "build_tools": str(bt)},
                )
            )
        else:
            checks.append(
                CheckItem(
                    "android_sdk",
                    "fail",
                    "Android SDK build-tools (zipalign/apksigner/aapt2) not found",
                    {"sdk": str(plan.android_sdk) if plan.android_sdk else None},
                    fix="Set ANDROID_HOME / ANDROID_SDK_ROOT or `[toolchains].android_sdk` in `build/local.toml`.",
                )
            )

    # 2. Android NDK
    if is_bbpack:
        checks.append(CheckItem("android_ndk", "ok", "bbpack mode (NDK not required)"))
    else:
        clang = (
            plan.android_ndk
            / "toolchains"
            / "llvm"
            / "prebuilt"
            / "linux-x86_64"
            / "bin"
            / f"aarch64-linux-android{plan.android_api}-clang"
            if plan.android_ndk
            else None
        )
        if clang and clang.is_file():
            checks.append(
                CheckItem("android_ndk", "ok", f"Android NDK ready (API {plan.android_api})", {"ndk": str(plan.android_ndk)})
            )
        else:
            checks.append(
                CheckItem(
                    "android_ndk",
                    "fail",
                    f"Android NDK clang not found for API {plan.android_api}",
                    {"ndk": str(plan.android_ndk) if plan.android_ndk else None},
                    fix="Install Android NDK r29+ and set ANDROID_NDK_HOME or `[toolchains].android_ndk` in `build/local.toml`.",
                )
            )

    # 3. Flutter & JDK
    if is_bbpack:
        checks.append(CheckItem("flutter", "ok", "bbpack mode (Flutter not required)"))
        checks.append(CheckItem("jdk", "ok", "bbpack mode (JDK not required)"))
    else:
        if plan.flutter_cmd and plan.flutter_cmd.is_file():
            checks.append(CheckItem("flutter", "ok", f"Flutter found ({plan.flutter_cmd})"))
        else:
            checks.append(
                CheckItem(
                    "flutter",
                    "fail",
                    "Flutter executable not found",
                    fix="Add flutter to PATH or set `[toolchains].flutter_bin` in `build/local.toml`.",
                )
            )

        if plan.java_home and (plan.java_home / "bin" / "java").is_file():
            checks.append(CheckItem("jdk", "ok", f"JDK found ({plan.java_home})"))
        else:
            checks.append(
                CheckItem(
                    "jdk",
                    "fail",
                    "JDK 17 not found",
                    fix="Set JAVA_HOME or `[toolchains].java_home` in `build/local.toml`.",
                )
            )

    # 4. Signing (Ed25519 key for bbpack, Android release keystore for APK)
    key_props = _repo_root() / "app" / "android" / "key.properties"
    if is_bbpack:
        if plan.bbpack_signing_key and plan.bbpack_signing_key.is_file():
            checks.append(
                CheckItem(
                    "signing",
                    "ok",
                    "Ed25519 bbpack signing key configured",
                    {"bbpack_signing_key_configured": True},
                )
            )
        elif plan.accel_backend != "none":
            checks.append(
                CheckItem(
                    "signing",
                    "fail",
                    "Ed25519 signing key required for .bbpack with accelerator artifacts",
                    {"bbpack_signing_key_configured": False},
                    fix="Pass `--bbpack-signing-key <key.pem>`, set `BELLBIRD_BBPACK_SIGNING_KEY`, or configure `[signing].bbpack_signing_key` in `build/local.toml`.",
                )
            )
        else:
            checks.append(
                CheckItem(
                    "signing",
                    "ok",
                    "bbpack CPU-only mode (Ed25519 signing key optional)",
                    {"bbpack_signing_key_configured": False},
                )
            )
    elif key_props.is_file():
        cert_sha = _expected_keystore_sha256(key_props, plan.java_home)
        if cert_sha:
            checks.append(
                CheckItem(
                    "signing",
                    "ok",
                    f"Release keystore verified ({cert_sha[:12]}...)",
                    {"key_properties": str(key_props), "cert_sha256": cert_sha},
                )
            )
        else:
            checks.append(
                CheckItem(
                    "signing",
                    "fail",
                    "key.properties exists but keystore/alias/keytool verification failed",
                    {"key_properties": str(key_props)},
                    fix="Verify storeFile/storePassword/keyAlias in `app/android/key.properties`.",
                )
            )
    elif plan.require_release_keystore and not plan.allow_debug_sign:
        checks.append(
            CheckItem(
                "signing",
                "fail",
                "Release signing config missing (app/android/key.properties)",
                fix="Run `./scripts/gen-release-keystore.sh` (or pass `--allow-debug-sign` for local test builds).",
            )
        )
    else:
        checks.append(
            CheckItem("signing", "warn", "No release keystore; debug signing allowed by flag")
        )

    # 5. Clean staging slots in app/android/app/src/main/assets
    if is_bbpack:
        checks.append(CheckItem("staging_clean", "ok", "bbpack mode (isolated temp staging; app/ untouched)"))
    else:
        assets_dir = _repo_root() / "app" / "android" / "app" / "src" / "main" / "assets"
        dirty_assets: List[str] = []
        if assets_dir.is_dir():
            for p in sorted(assets_dir.iterdir()):
                if p.name.endswith(".qtts") or p.name in ("accel", "htp"):
                    dirty_assets.append(p.name)
        if dirty_assets:
            checks.append(
                CheckItem(
                    "staging_clean",
                    "fail",
                    f"Pre-existing staged assets in app assets/: {dirty_assets}",
                    {"dirty_assets": dirty_assets},
                    fix=f"Move or delete {dirty_assets} inside `{assets_dir}` before running build-apk.py.",
                )
            )
        else:
            checks.append(CheckItem("staging_clean", "ok", "App assets/ staging directory is clean"))

    # 6. Model .qtts
    if is_core:
        checks.append(
            CheckItem(
                "model_qtts",
                "ok",
                "Core APK mode (no bundled .qtts; uses .bbpack or local storage)",
            )
        )
    elif plan.model_qtts:
        if plan.model_qtts.is_file():
            try:
                qtts_info = inspect_qtts_header(plan.model_qtts)
                if plan.require_voice_cloning and not qtts_info.has_encoder:
                    checks.append(
                        CheckItem(
                            "model_qtts",
                            "fail",
                            f"Model {plan.model_qtts.name} has encoder stripped, but profile requires voice cloning",
                            {
                                "path": str(plan.model_qtts),
                                "model_fp": qtts_info.model_fp,
                                "has_encoder": False,
                            },
                            fix="Repack with `qtts_packer.cli pack --keep-encoder` or pass `--model /path/to/voxcpm2_with_enc.qtts`.",
                        )
                    )
                else:
                    checks.append(
                        CheckItem(
                            "model_qtts",
                            "ok",
                            f"{plan.model_qtts.name} ({qtts_info.size_bytes / (1024**3):.2f} GiB, fp={qtts_info.model_fp[:12]}..., cloning={'yes' if qtts_info.has_encoder else 'no'})",
                            {
                                "path": str(plan.model_qtts),
                                "size_bytes": qtts_info.size_bytes,
                                "model_fp": qtts_info.model_fp,
                                "model_arch": qtts_info.model_arch,
                                "has_encoder": qtts_info.has_encoder,
                            },
                        )
                    )
            except Exception as exc:
                checks.append(
                    CheckItem(
                        "model_qtts",
                        "fail",
                        f"Invalid .qtts file {plan.model_qtts}: {exc}",
                        fix="Verify the .qtts file was packed with `tools/qtts-packer`.",
                    )
                )
        else:
            checks.append(
                CheckItem(
                    "model_qtts",
                    "fail",
                    f"Model .qtts not found: {plan.model_qtts}",
                    fix="Pass `--model /path/to/voxcpm2_with_enc.qtts` or set `[paths.by_profile.<id>].qtts` in `build/local.toml`.",
                )
            )
    elif is_bbpack:
        checks.append(
            CheckItem(
                "model_qtts",
                "fail",
                f"bbpack mode requires a .qtts model, but profile '{plan.profile_id}' has none configured",
                fix="Pass `--model /path/to/model.qtts` or choose a model profile (e.g. `voxcpm2-npu-v79`).",
            )
        )
    else:
        checks.append(CheckItem("model_qtts", "ok", "Shell profile (no bundled .qtts)"))

    # 7. Accelerator plugin, runtime libs, and HTP graphs
    if plan.accel_backend != "none":
        # 7a. Runtime libs (Core + All-in-One only; bbpack is pure data)
        if is_bbpack:
            checks.append(
                CheckItem(
                    "accel_runtime_libs",
                    "ok",
                    "bbpack mode (runtime .so bundled in Core APK)",
                )
            )
        elif plan.runtime_libs_dir and (plan.runtime_libs_dir.exists() or plan.runtime_libs_dir.is_symlink()):
            try:
                disc = discover_runtime_libs(
                    plan.runtime_libs_dir,
                    plan.required_runtime_libs,
                    plan.optional_arch_runtime_libs,
                    stop_at=_repo_root(),
                )
            except Exception as exc:
                checks.append(
                    CheckItem(
                        "accel_runtime_libs",
                        "fail",
                        f"Unsafe runtime libs directory {plan.runtime_libs_dir}: {exc}",
                        {"dir": str(plan.runtime_libs_dir)},
                        fix="Ensure runtime_libs_dir and all .so files are direct regular files (no symlinks).",
                    )
                )
            else:
                if disc.required_missing:
                    checks.append(
                        CheckItem(
                            "accel_runtime_libs",
                            "fail",
                            f"Missing runtime libs in {plan.runtime_libs_dir}: {disc.required_missing}",
                            {"dir": str(plan.runtime_libs_dir), "missing": disc.required_missing},
                            fix=f"Place {disc.required_missing} into `{plan.runtime_libs_dir}` or pass `--runtime-libs-dir`.",
                        )
                    )
                elif disc.incomplete_arch_pairs:
                    checks.append(
                        CheckItem(
                            "accel_runtime_libs",
                            "fail",
                            f"Incomplete Hexagon Stub/Skel pair(s) in {plan.runtime_libs_dir}: {disc.incomplete_arch_pairs}",
                            {
                                "dir": str(plan.runtime_libs_dir),
                                "incomplete_arch_pairs": disc.incomplete_arch_pairs,
                            },
                            fix="Provide both libQnnHtpV<N>Stub.so and libQnnHtpV<N>Skel.so for every bundled Hexagon arch.",
                        )
                    )
                elif plan.accel_backend == "qnn" and plan.optional_arch_runtime_libs and not disc.detected_hexagon_arches:
                    checks.append(
                        CheckItem(
                            "accel_runtime_libs",
                            "fail",
                            f"No Hexagon Stub/Skel arch pair found in {plan.runtime_libs_dir}",
                            {
                                "dir": str(plan.runtime_libs_dir),
                                "required_libs": disc.required_present,
                                "optional_libs_absent": disc.optional_missing,
                            },
                            fix=(
                                f"Place at least one Hexagon Stub+Skel pair (e.g. libQnnHtpV79Stub.so + "
                                f"libQnnHtpV79Skel.so) into `{plan.runtime_libs_dir}` or pass `--runtime-libs-dir`."
                            ),
                        )
                    )
                elif plan.accel_backend == "litert":
                    checks.append(
                        CheckItem(
                            "accel_runtime_libs",
                            "ok",
                            (
                                f"LiteRT runtime ready: {len(disc.required_present)} required + "
                                f"{len(disc.optional_present)} optional libs"
                            ),
                            {
                                "dir": str(plan.runtime_libs_dir),
                                "required_libs": disc.required_present,
                                "optional_libs_present": disc.optional_present,
                                "optional_libs_absent": disc.optional_missing,
                                "libs": disc.staged_libs,
                            },
                        )
                    )
                elif plan.optional_arch_runtime_libs:
                    checks.append(
                        CheckItem(
                            "accel_runtime_libs",
                            "ok",
                            (
                                f"Universal QNN runtime ready: {len(disc.required_present)} common + "
                                f"{len(disc.optional_present)} arch libs ({', '.join(disc.detected_hexagon_arches)})"
                            ),
                            {
                                "dir": str(plan.runtime_libs_dir),
                                "required_libs": disc.required_present,
                                "optional_libs_present": disc.optional_present,
                                "optional_libs_absent": disc.optional_missing,
                                "detected_hexagon_arches": disc.detected_hexagon_arches,
                                "libs": disc.staged_libs,
                            },
                        )
                    )
                else:
                    checks.append(
                        CheckItem(
                            "accel_runtime_libs",
                            "ok",
                            f"All {len(disc.required_present)} QNN/ORT runtime libs present",
                            {"dir": str(plan.runtime_libs_dir), "libs": disc.staged_libs},
                        )
                    )
        else:
            checks.append(
                CheckItem(
                    "accel_runtime_libs",
                    "fail",
                    f"Runtime libs dir not found: {plan.runtime_libs_dir}",
                    fix="Pass `--runtime-libs-dir /path/to/qnn-libs` or configure `build/local.toml`.",
                )
            )

        # 7b. Plugin build capability / prebuilt (Core + All-in-One only)
        if is_bbpack:
            checks.append(
                CheckItem(
                    "accel_plugin",
                    "ok",
                    "bbpack mode (plugin .so bundled in Core APK)",
                )
            )
        elif plan.plugin_mode == "prebuilt":
            if plan.prebuilt_plugin_so and plan.prebuilt_plugin_so.is_file():
                checks.append(
                    CheckItem("accel_plugin", "ok", f"Prebuilt plugin: {plan.prebuilt_plugin_so}")
                )
            else:
                checks.append(
                    CheckItem(
                        "accel_plugin",
                        "fail",
                        "plugin_mode=prebuilt but plugin .so not found",
                        fix="Pass `--plugin-so /path/to/libvoice_plugin_qnn.so` or use `plugin_mode = \"auto\"`.",
                    )
                )
        elif plan.accel_backend == "litert":
            litert_hdr = (
                plan.litert_headers_dir / "litert" / "c" / "litert_compiled_model.h"
                if plan.litert_headers_dir
                else None
            )
            if litert_hdr and litert_hdr.is_file():
                checks.append(
                    CheckItem(
                        "accel_plugin",
                        "ok",
                        f"Will compile ABI v3 libvoice_plugin_litert.so using headers at {plan.litert_headers_dir}",
                        {"litert_headers_dir": str(plan.litert_headers_dir)},
                    )
                )
            else:
                checks.append(
                    CheckItem(
                        "accel_plugin",
                        "fail",
                        "LiteRT C headers (litert/c/litert_compiled_model.h) not configured",
                        fix="Run `scripts/fetch-litert-sdk.sh --out-dir <dir>` and pass `--litert-headers-dir <dir>/include`.",
                    )
                )
        else:
            ort_hdr = plan.ort_headers_dir / "onnxruntime_cxx_api.h" if plan.ort_headers_dir else None
            if ort_hdr and ort_hdr.is_file():
                checks.append(
                    CheckItem(
                        "accel_plugin",
                        "ok",
                        f"Will compile ABI v3 libvoice_plugin_qnn.so using headers at {plan.ort_headers_dir}",
                        {"ort_headers_dir": str(plan.ort_headers_dir)},
                    )
                )
            elif plan.fetch_ort_headers:
                checks.append(
                    CheckItem(
                        "accel_plugin",
                        "ok",
                        f"Will fetch ORT {plan.ort_aar_version} headers from Maven Central and compile ABI v3 plugin",
                    )
                )
            else:
                checks.append(
                    CheckItem(
                        "accel_plugin",
                        "fail",
                        "ONNX Runtime C/C++ headers (onnxruntime_cxx_api.h) not configured",
                        fix="Pass `--ort-headers-dir <dir>`, set `[toolchains].ort_headers_dir` in `build/local.toml`, or pass `--fetch-ort-headers`.",
                    )
                )

        # 7d. Optional dual-plugin LiteRT SDK co-packaging (QNN Core APK only)
        if plan.with_litert_sdk is not None:
            sdk_hdr = plan.with_litert_sdk / "include" / "litert" / "c" / "litert_compiled_model.h"
            sdk_libs = plan.with_litert_sdk / "lib" / "arm64-v8a"
            if not sdk_hdr.is_file():
                checks.append(
                    CheckItem(
                        "dual_litert_sdk",
                        "fail",
                        f"Missing LiteRT header in --with-litert-sdk: {sdk_hdr}",
                        fix="Run `scripts/fetch-litert-sdk.sh --out-dir <dir>` and pass `--with-litert-sdk <dir>`.",
                    )
                )
            elif not (sdk_libs.exists() or sdk_libs.is_symlink()):
                checks.append(
                    CheckItem(
                        "dual_litert_sdk",
                        "fail",
                        f"Missing arm64-v8a LiteRT libs dir in --with-litert-sdk: {sdk_libs}",
                        fix="Run `scripts/fetch-litert-sdk.sh --out-dir <dir>` and pass `--with-litert-sdk <dir>`.",
                    )
                )
            else:
                try:
                    litert_disc = discover_runtime_libs(
                        sdk_libs,
                        LITERT_DUAL_REQUIRED_LIBS,
                        LITERT_DUAL_OPTIONAL_LIBS,
                        stop_at=_repo_root(),
                    )
                except Exception as exc:
                    checks.append(
                        CheckItem(
                            "dual_litert_sdk",
                            "fail",
                            f"Unsafe LiteRT SDK libs dir {sdk_libs}: {exc}",
                        )
                    )
                else:
                    has_accel_lib = any(
                        lib in LITERT_DUAL_ACCELERATOR_LIBS for lib in litert_disc.optional_present
                    )
                    if litert_disc.required_missing:
                        checks.append(
                            CheckItem(
                                "dual_litert_sdk",
                                "fail",
                                f"Missing required LiteRT runtime library(s): {litert_disc.required_missing}",
                                {"dir": str(sdk_libs), "missing": litert_disc.required_missing},
                            )
                        )
                    elif not has_accel_lib:
                        checks.append(
                            CheckItem(
                                "dual_litert_sdk",
                                "fail",
                                (
                                    "Dual-plugin LiteRT SDK has libLiteRt.so but no NPU/GPU accelerator "
                                    f"runtime (expected at least one of {list(LITERT_DUAL_ACCELERATOR_LIBS)})"
                                ),
                                {"dir": str(sdk_libs), "optional_present": litert_disc.optional_present},
                            )
                        )
                    else:
                        checks.append(
                            CheckItem(
                                "dual_litert_sdk",
                                "ok",
                                (
                                    f"Dual-plugin LiteRT SDK ready: {len(litert_disc.required_present)} required + "
                                    f"{len(litert_disc.optional_present)} optional libs"
                                ),
                                {
                                    "sdk_dir": str(plan.with_litert_sdk),
                                    "libs": litert_disc.staged_libs,
                                },
                            )
                        )

        # 7c. HTP graphs + IR version inspection (bbpack + All-in-One only; Core skips graphs)
        if is_core:
            checks.append(
                CheckItem(
                    "accel_graphs",
                    "ok",
                    "Core APK mode (NPU graphs provided by .bbpack archive)",
                )
            )
        elif plan.accel_backend == "litert":
            found_litert, missing_litert = find_litert_subgraph_artifacts(plan.graph_dirs, plan.subgraphs)
            if missing_litert:
                checks.append(
                    CheckItem(
                        "accel_graphs",
                        "fail",
                        f"Missing LiteRT .tflite subgraphs: {missing_litert}",
                        {"searched_dirs": [str(d) for d in plan.graph_dirs], "missing": missing_litert},
                        fix="Provide `<subgraph>.tflite` files or pass `--graph-dir <dir>` (repeatable).",
                    )
                )
            else:
                total_graph_bytes = sum(
                    p.stat().st_size for paths in found_litert.values() for p in paths
                )
                checks.append(
                    CheckItem(
                        "accel_graphs",
                        "ok",
                        f"All {len(found_litert)} LiteRT .tflite subgraphs present ({total_graph_bytes / (1024**2):.1f} MiB)",
                        {"subgraphs": {sg: [p.name for p in ps] for sg, ps in found_litert.items()}},
                    )
                )
        else:
            found_graphs, missing_sgs = find_subgraph_artifacts(plan.graph_dirs, plan.subgraphs)
            if plan.quantization_plan and not missing_sgs:
                try:
                    _verify_recipe_inputs(plan.quantization_plan, plan.model_qtts, found_graphs)
                    checks.append(CheckItem("recipe", "ok", f"Verified locked inputs for {plan.recipe}"))
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    checks.append(CheckItem("recipe", "fail", str(exc)))
            if missing_sgs:
                checks.append(
                    CheckItem(
                        "accel_graphs",
                        "fail",
                        f"Missing compiled HTP subgraphs: {missing_sgs}",
                        {"searched_dirs": [str(d) for d in plan.graph_dirs], "missing": missing_sgs},
                        fix="Compile via `tools/qnn-locdit-export/compile_htp_offline.py` or pass `--graph-dir <dir>` (repeatable).",
                    )
                )
            else:
                compiler = _import_compile_htp_offline()
                ir_over: List[str] = []
                sg_summary: Dict[str, Any] = {}
                total_graph_bytes = 0
                for sg, paths in found_graphs.items():
                    sg_meta = []
                    for p in paths:
                        total_graph_bytes += p.stat().st_size
                        if p.name.endswith(".ctx.onnx"):
                            meta = compiler.inspect_onnx_ctx_file(p)
                            sg_meta.append({"file": p.name, "ir": meta.ir_version, "ep_sdk": list(meta.ep_sdk_versions)})
                            if meta.ir_version > plan.max_ir_version:
                                ir_over.append(f"{p.name}(ir={meta.ir_version})")
                    sg_summary[sg] = sg_meta
                if ir_over and not plan.auto_cap_ir:
                    checks.append(
                        CheckItem(
                            "accel_graphs",
                            "fail",
                            f"Compiled graph(s) exceed ABI v3 max_ir_version={plan.max_ir_version}: {ir_over}",
                            {"subgraphs": sg_summary},
                            fix="Pass `--auto-cap-ir` (caps staged copies without modifying originals) or re-export with `--ir-version 10`.",
                        )
                    )
                elif ir_over and plan.auto_cap_ir:
                    checks.append(
                        CheckItem(
                            "accel_graphs",
                            "warn",
                            f"All {len(found_graphs)} subgraphs found ({total_graph_bytes / (1024**3):.2f} GiB); will cap IR<=10 on staged copies for {ir_over}",
                            {"subgraphs": sg_summary},
                        )
                    )
                else:
                    checks.append(
                        CheckItem(
                            "accel_graphs",
                            "ok",
                            f"All {len(found_graphs)} subgraphs verified IR<={plan.max_ir_version} ({total_graph_bytes / (1024**3):.2f} GiB)",
                            {"subgraphs": sg_summary},
                        )
                    )

    # 8. Optional companion or bundled prosody director model
    if plan.with_prosody or plan.bundle_prosody:
        mode_lbl = "Bundled" if plan.bundle_prosody else "Companion"
        if plan.prosody_qtts and plan.prosody_qtts.is_file():
            pinfo = inspect_qtts_header(plan.prosody_qtts)
            checks.append(
                CheckItem(
                    "prosody_model",
                    "ok",
                    f"{mode_lbl} prosody ready: {plan.prosody_qtts.name} ({pinfo.size_bytes / (1024**2):.1f} MiB, fp={pinfo.model_fp[:12]}...)",
                    {"path": str(plan.prosody_qtts), "model_fp": pinfo.model_fp, "bundled": plan.bundle_prosody},
                )
            )
        else:
            flag_lbl = "--bundle-prosody" if plan.bundle_prosody else "--with-prosody"
            checks.append(
                CheckItem(
                    "prosody_model",
                    "fail",
                    f"{flag_lbl} requested but file not found: {plan.prosody_qtts}",
                    fix="Pass `--prosody-model /path/to/qwen3_0.6b_prosody_q8_prod.qtts` or set `[paths].prosody_qtts` in `build/local.toml`.",
                )
            )

    # 9. Optional ADB device check
    if plan.push:
        online = list_online_adb_devices()
        serial, err = resolve_adb_serial(plan.adb_serial, online)
        if err or not serial:
            checks.append(
                CheckItem(
                    "adb_device",
                    "fail",
                    err or "ADB device unavailable",
                    {"online_devices": online},
                    fix="Pass `--device <serial>` or set `[device].adb_serial` in `build/local.toml`.",
                )
            )
        else:
            installed_vc = query_installed_version_code(serial, plan.package_name)
            if installed_vc is not None and plan.build_number < installed_vc and not plan.allow_downgrade:
                checks.append(
                    CheckItem(
                        "adb_device",
                        "fail",
                        f"Target {serial} has {plan.package_name} versionCode={installed_vc}, but build_number={plan.build_number} would downgrade",
                        {"serial": serial, "installed_version_code": installed_vc},
                        fix=f"Pass `--build-number {installed_vc + 1}` (or `--allow-downgrade` if you intend to uninstall first).",
                    )
                )
            else:
                checks.append(
                    CheckItem(
                        "adb_device",
                        "ok",
                        f"ADB target ready: {serial}" + (f" (installed {plan.package_name} versionCode={installed_vc} -> {plan.build_number})" if installed_vc else ""),
                        {"serial": serial, "installed_version_code": installed_vc},
                    )
                )

    # 6b. Release versionCode canonical & monotonicity check against build/release-manifest.json
    if not is_bbpack:
        derived_vc = release_catalog.derive_version_code_from_tag(plan.version_tag)
        if derived_vc is not None:
            manifest_err: Optional[str] = None
            max_published_vc: Optional[int] = None
            if not release_catalog.MANIFEST.is_file():
                manifest_err = f"Release manifest not found: {release_catalog.MANIFEST}"
            else:
                try:
                    manifest_data = release_catalog._loads_strict_json(
                        release_catalog.MANIFEST.read_text(encoding="utf-8")
                    )
                    max_published_vc = release_catalog.max_published_core_version_code(manifest_data)
                except Exception as exc:
                    manifest_err = f"Failed to parse release manifest {release_catalog.MANIFEST}: {exc}"

            if manifest_err is not None or max_published_vc is None:
                checks.append(
                    CheckItem(
                        "release_version_code",
                        "fail",
                        manifest_err or f"Unable to determine published Core versionCode from {release_catalog.MANIFEST}",
                        {
                            "version_code": plan.build_number,
                            "canonical_version_code": derived_vc,
                            "manifest_path": str(release_catalog.MANIFEST),
                        },
                        fix="Restore a valid `build/release-manifest.json` and run `python3 scripts/release_catalog.py --check`.",
                    )
                )
            else:
                min_required_vc = max(derived_vc, max_published_vc)
                if plan.build_number < min_required_vc and not plan.allow_downgrade:
                    checks.append(
                        CheckItem(
                            "release_version_code",
                            "fail",
                            f"versionCode={plan.build_number} for {plan.version_tag} is lower than required {min_required_vc} "
                            f"(canonical={derived_vc}, published max={max_published_vc})",
                            {
                                "version_code": plan.build_number,
                                "canonical_version_code": derived_vc,
                                "max_published_version_code": max_published_vc,
                            },
                            fix=f"Omit --build-number to auto-derive {derived_vc} (or pass --build-number >= {min_required_vc} / --allow-downgrade).",
                        )
                    )
                else:
                    checks.append(
                        CheckItem(
                            "release_version_code",
                            "ok",
                            f"Release versionCode={plan.build_number} for {plan.version_tag} (canonical={derived_vc}, published max={max_published_vc})",
                            {
                                "version_code": plan.build_number,
                                "canonical_version_code": derived_vc,
                                "max_published_version_code": max_published_vc,
                            },
                        )
                    )

    ok = all(c.status != "fail" for c in checks)
    return ok, checks, qtts_info

