"""Preflight `--doctor` readiness checks and graph artifact discovery."""

from __future__ import annotations

import json
import os
import re
import stat
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import (
    CheckItem,
    LITERT_DUAL_ACCELERATOR_LIBS,
    LITERT_DUAL_OPTIONAL_LIBS,
    LITERT_DUAL_REQUIRED_LIBS,
    QttsInfo,
    ResolvedPlan,
    _assert_direct_regular_file,
    _assert_non_symlink_dir,
    _read_qtts_header,
    _repo_root,
    _sha256_file,
    inspect_qtts_header,
    model_recipe,
    release_catalog,
    validate_safe_basename,
)
from .toolchains import (
    _expected_keystore_sha256,
    _find_build_tools,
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


ACE_MODEL_ID = "ace_music_flash"
_ACE_MODEL_FP_RE = re.compile(r"^[0-9a-f]{32}$")
_ACE_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_ACE_MANIFEST_NAME = "accel_bundle_manifest.json"
_MAX_ACE_AUDIT_BYTES = 256 * 1024
_ACE_BUILD_FIX_HINT = (
    "Build a flat ACE bundle with "
    "`python3 tools/ace-flash/npu/build_fast_bundle.py <ace.gguf> <unused_ref_dir> <calib.json> <out_root> "
    "--target v79 --varlen --flat --qtts <ace_flash.qtts>` "
    "and pass `--graph-dir <out_root>/accel_qnn`."
)


def _require_pos_int(obj: Dict[str, Any], key: str, label: str) -> int:
    val = obj.get(key)
    if type(val) is not int or val <= 0:
        raise ValueError(f"{label}.{key} must be a positive integer, got {val!r}")
    return val


def _validate_ace_tensor_shape_map(obj: Any, label: str) -> None:
    if not isinstance(obj, dict) or not obj:
        raise ValueError(f"{label} must be a non-empty object mapping tensor name -> shape")
    for name, dims in obj.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"{label} contains empty/invalid tensor name: {name!r}")
        if not isinstance(dims, list) or not (1 <= len(dims) <= 4):
            raise ValueError(f"{label}[{name!r}] must be a 1D-4D shape list, got {dims!r}")
        if any(type(d) is not int or d <= 0 for d in dims):
            raise ValueError(f"{label}[{name!r}] dims must be positive integers, got {dims!r}")


def _validate_ace_audit_json(audit_path: Path, sg_id: str, bbpack_mod: Any) -> None:
    st = os.lstat(audit_path)
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        raise ValueError(f"ACE audit file must be a regular non-symlink file: {audit_path}")
    if st.st_size <= 0 or st.st_size > _MAX_ACE_AUDIT_BYTES:
        raise ValueError(
            f"{audit_path.name} empty or exceeds {_MAX_ACE_AUDIT_BYTES} bytes ({st.st_size})"
        )
    try:
        raw = audit_path.read_bytes().decode("utf-8", errors="strict")
        audit = json.loads(raw, object_pairs_hook=bbpack_mod._no_dup_bundle_manifest_pairs_hook)
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise ValueError(f"Malformed ACE audit JSON {audit_path.name}: {exc}") from exc
    if not isinstance(audit, dict):
        raise ValueError(f"ACE audit JSON {audit_path.name} root must be an object")
    src_sha = audit.get("source_sha256")
    if not isinstance(src_sha, str) or not _ACE_SHA256_RE.fullmatch(src_sha):
        raise ValueError(
            f"{audit_path.name} (subgraph {sg_id!r}) missing valid 64-hex 'source_sha256'"
        )
    _require_pos_int(audit, "bytes", audit_path.name)
    _validate_ace_tensor_shape_map(audit.get("inputs"), f"{audit_path.name}.inputs")
    _validate_ace_tensor_shape_map(audit.get("outputs"), f"{audit_path.name}.outputs")


def validate_ace_bundle_dir(
    *,
    found_graphs: Dict[str, List[Path]],
    expected_subgraphs: Sequence[str],
    expected_target_tag: str,
    expected_htp_arch: str,
    max_ir_version: int,
    expected_opt_mode: Optional[str] = None,
    qtts_info: Optional[QttsInfo] = None,
    verify_hashes: bool = False,
) -> Dict[str, Any]:
    """Validate a flat ACE Music Flash `accel_qnn/` bundle and its `accel_bundle_manifest.json`."""
    roots = {p.parent for paths in found_graphs.values() for p in paths}
    if len(roots) != 1:
        raise ValueError(
            "ACE flat bundle requires all subgraphs in a single directory containing "
            f"{_ACE_MANIFEST_NAME} (found {len(roots)} directories)"
        )
    bundle_dir = roots.pop()
    _assert_non_symlink_dir(bundle_dir)
    manifest_path = bundle_dir / _ACE_MANIFEST_NAME
    _assert_direct_regular_file(manifest_path)

    scripts_dir = str(_repo_root() / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import bbpack as bbpack_mod  # type: ignore

    manifest_st = os.lstat(manifest_path)
    if manifest_st.st_size <= 0 or manifest_st.st_size > bbpack_mod.MAX_ACCEL_BUNDLE_MANIFEST_BYTES:
        raise ValueError(
            f"{_ACE_MANIFEST_NAME} empty or exceeds {bbpack_mod.MAX_ACCEL_BUNDLE_MANIFEST_BYTES} bytes "
            f"({manifest_st.st_size})"
        )
    raw_bytes = manifest_path.read_bytes()
    if len(raw_bytes) > bbpack_mod.MAX_ACCEL_BUNDLE_MANIFEST_BYTES:
        raise ValueError(
            f"{_ACE_MANIFEST_NAME} exceeds {bbpack_mod.MAX_ACCEL_BUNDLE_MANIFEST_BYTES} bytes"
        )
    try:
        text = raw_bytes.decode("utf-8", errors="strict")
        root = json.loads(
            text,
            object_pairs_hook=bbpack_mod._no_dup_bundle_manifest_pairs_hook,
            parse_int=bbpack_mod._parse_bundle_int,
            parse_float=bbpack_mod._parse_bundle_float,
            parse_constant=lambda c: (_ for _ in ()).throw(
                ValueError(f"Invalid JSON constant in {_ACE_MANIFEST_NAME}: {c}")
            ),
        )
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
        raise ValueError(f"Malformed {_ACE_MANIFEST_NAME}: {exc}") from exc
    if not isinstance(root, dict):
        raise ValueError(f"{_ACE_MANIFEST_NAME} root must be a JSON object")
    bbpack_mod._check_bundle_json_depth(root)

    if type(root.get("schema_version")) is not int or root["schema_version"] != 1:
        raise ValueError(f"{_ACE_MANIFEST_NAME} requires schema_version == 1")
    if type(root.get("runtime_abi")) is not int or root["runtime_abi"] != 3:
        raise ValueError(f"{_ACE_MANIFEST_NAME} requires runtime_abi == 3")
    if root.get("backend_id") != "qnn":
        raise ValueError(f"{_ACE_MANIFEST_NAME} backend_id must be 'qnn', got {root.get('backend_id')!r}")
    if root.get("target_tag") != expected_target_tag:
        raise ValueError(
            f"{_ACE_MANIFEST_NAME} target_tag={root.get('target_tag')!r} != expected {expected_target_tag!r}"
        )

    model_fp = root.get("model_fp")
    if not isinstance(model_fp, str) or not _ACE_MODEL_FP_RE.fullmatch(model_fp):
        raise ValueError(f"{_ACE_MANIFEST_NAME} model_fp must be 32 lowercase hex chars, got {model_fp!r}")
    if qtts_info is not None and model_fp != qtts_info.model_fp:
        raise ValueError(
            f"{_ACE_MANIFEST_NAME} model_fp ({model_fp}) != .qtts fingerprint ({qtts_info.model_fp})"
        )

    compile_opts = root.get("compile_options")
    if not isinstance(compile_opts, dict):
        raise ValueError(f"{_ACE_MANIFEST_NAME} missing object 'compile_options'")
    if compile_opts.get("htp_arch") != expected_htp_arch:
        raise ValueError(
            f"{_ACE_MANIFEST_NAME} compile_options.htp_arch={compile_opts.get('htp_arch')!r} "
            f"!= expected {expected_htp_arch!r}"
        )
    opt_fp16 = compile_opts.get("fp16_precision")
    if type(opt_fp16) is not bool or opt_fp16 is not True:
        raise ValueError(
            f"{_ACE_MANIFEST_NAME} compile_options.fp16_precision must be boolean true, got {opt_fp16!r}"
        )
    opt_mode_val = compile_opts.get("opt_mode")
    if not isinstance(opt_mode_val, str) or opt_mode_val not in ("1", "2", "3"):
        raise ValueError(
            f"{_ACE_MANIFEST_NAME} compile_options.opt_mode must be one of ('1', '2', '3'), "
            f"got {opt_mode_val!r}"
        )
    if expected_opt_mode is not None and opt_mode_val != str(expected_opt_mode):
        raise ValueError(
            f"{_ACE_MANIFEST_NAME} compile_options.opt_mode={opt_mode_val!r} "
            f"!= expected profile opt_mode={str(expected_opt_mode)!r}"
        )
    top_ir = compile_opts.get("onnx_ir_version")
    if type(top_ir) is not int or not (1 <= top_ir <= max_ir_version):
        raise ValueError(
            f"{_ACE_MANIFEST_NAME} compile_options.onnx_ir_version must be integer in "
            f"1..{max_ir_version}, got {top_ir!r}"
        )

    runtime_compat = root.get("runtime_compat")
    if not isinstance(runtime_compat, dict):
        raise ValueError(f"{_ACE_MANIFEST_NAME} missing object 'runtime_compat'")
    qnn_sdk_version = runtime_compat.get("qnn_sdk_version")
    if not isinstance(qnn_sdk_version, str) or not qnn_sdk_version.strip():
        raise ValueError(f"{_ACE_MANIFEST_NAME} missing runtime_compat.qnn_sdk_version")

    ace_meta = root.get("ace_bundle")
    if not isinstance(ace_meta, dict):
        raise ValueError(
            f"{_ACE_MANIFEST_NAME} missing 'ace_bundle' metadata required by voice-ace"
        )
    if type(ace_meta.get("varlen")) is not bool or ace_meta.get("varlen") is not True:
        raise ValueError(
            f"ace_bundle.varlen must be true for flat ACE profile bundles, got {ace_meta.get('varlen')!r}"
        )
    capacity = _require_pos_int(ace_meta, "capacity", "ace_bundle")
    frames = _require_pos_int(ace_meta, "frames", "ace_bundle")
    prefill = _require_pos_int(ace_meta, "prefill", "ace_bundle")
    dit_seq = _require_pos_int(ace_meta, "dit_seq", "ace_bundle")
    if prefill not in (8, 16) or prefill > capacity:
        raise ValueError(f"Invalid ace_bundle.prefill={prefill} for capacity={capacity}")
    if "lm_max_seq" in compile_opts and compile_opts["lm_max_seq"] != capacity:
        raise ValueError(
            f"compile_options.lm_max_seq ({compile_opts['lm_max_seq']!r}) != ace_bundle.capacity ({capacity})"
        )
    decoder_backend = ace_meta.get("decoder_backend")
    if decoder_backend not in ("vulkan", "qnn"):
        raise ValueError(
            f"Unsupported ace_bundle.decoder_backend={decoder_backend!r} (expected 'vulkan' or 'qnn')"
        )
    prompt_max = _require_pos_int(ace_meta, "prompt_max", "ace_bundle")
    lyrics_max = _require_pos_int(ace_meta, "lyrics_max", "ace_bundle")
    text_budget = _require_pos_int(ace_meta, "text_budget", "ace_bundle")
    if capacity <= frames:
        raise ValueError(f"ace_bundle.capacity ({capacity}) must be > frames ({frames})")
    expected_dit_seq = text_budget + 2 + frames
    if dit_seq != expected_dit_seq:
        raise ValueError(
            f"ace_bundle.dit_seq ({dit_seq}) != expected text_budget+2+frames ({expected_dit_seq})"
        )

    if qtts_info is not None:
        qtts_meta = _read_qtts_header(qtts_info.path, verify_crc=True, error_cls=ValueError)["metadata"]
        if qtts_meta.get("model_arch") != "ace_music":
            raise ValueError(
                f".qtts model_arch must be 'ace_music', got {qtts_meta.get('model_arch')!r}"
            )
        qtts_cfg = qtts_meta.get("model_config")
        if not isinstance(qtts_cfg, dict):
            raise ValueError(".qtts metadata missing object 'model_config'")
        dim_checks: Dict[str, int] = {
            "capacity": capacity,
            "frames": frames,
            "prompt_max": prompt_max,
            "lyrics_max": lyrics_max,
            "text_budget": text_budget,
        }
        for key, expected in dim_checks.items():
            actual = qtts_cfg.get(key)
            if type(actual) is not int or actual != expected:
                raise ValueError(
                    f".qtts model_config[{key!r}]={actual!r} disagrees with ace_bundle.{key}={expected!r}"
                )

    subgraphs_obj = root.get("subgraphs")
    if not isinstance(subgraphs_obj, dict) or not subgraphs_obj:
        raise ValueError(f"{_ACE_MANIFEST_NAME} 'subgraphs' must be a non-empty object")
    missing_manifest_sgs = [sg for sg in expected_subgraphs if sg not in subgraphs_obj]
    if missing_manifest_sgs:
        raise ValueError(
            f"{_ACE_MANIFEST_NAME} missing required subgraph(s): {missing_manifest_sgs}"
        )

    declared: Dict[str, str] = {}
    for sg_id, sg_entry in subgraphs_obj.items():
        validate_safe_basename(str(sg_id), label="subgraph id")
        if not isinstance(sg_entry, dict) or not isinstance(sg_entry.get("files"), dict) or not sg_entry["files"]:
            raise ValueError(f"Invalid subgraph entry for {sg_id!r} in {_ACE_MANIFEST_NAME}")
        sg_files = sg_entry["files"]
        for fname, sha in sg_files.items():
            if (
                not isinstance(fname, str)
                or not isinstance(sha, str)
                or fname == _ACE_MANIFEST_NAME
                or not bbpack_mod._is_safe_accel_asset_name(fname)
                or not _ACE_SHA256_RE.fullmatch(sha)
            ):
                raise ValueError(f"Invalid file entry {fname!r} in {_ACE_MANIFEST_NAME} subgraph {sg_id!r}")
            prev = declared.get(fname)
            if prev is not None and prev != sha:
                raise ValueError(f"Conflicting SHA-256 for {fname!r} in {_ACE_MANIFEST_NAME}")
            declared[fname] = sha
        for req_name in (f"{sg_id}.ctx.onnx", f"{sg_id}.audit.json"):
            if req_name not in sg_files:
                raise ValueError(
                    f"{_ACE_MANIFEST_NAME} subgraph {sg_id!r} missing required entry {req_name!r}"
                )

    disk_files: Dict[str, Path] = {}
    for entry in sorted(bundle_dir.iterdir()):
        st = os.lstat(entry)
        if stat.S_ISLNK(st.st_mode):
            raise ValueError(f"Refusing symlink inside ACE bundle dir: {entry}")
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"Unexpected non-regular entry inside ACE bundle dir: {entry}")
        if entry.name == _ACE_MANIFEST_NAME:
            continue
        disk_files[entry.name] = entry

    if set(disk_files.keys()) != set(declared.keys()):
        extra = sorted(set(disk_files.keys()) - set(declared.keys()))
        missing = sorted(set(declared.keys()) - set(disk_files.keys()))
        raise ValueError(
            f"{_ACE_MANIFEST_NAME} two-way file mismatch (undeclared_extra={extra}, missing={missing})"
        )

    compiler = _import_compile_htp_offline()
    ir_over: List[str] = []
    sg_summary: Dict[str, Any] = {}
    actual_irs: set[int] = set()
    for sg_id, sg_entry in subgraphs_obj.items():
        sg_files = sg_entry["files"]
        declared_ir = sg_entry.get("onnx_ir_version")
        if type(declared_ir) is not int or declared_ir <= 0:
            raise ValueError(
                f"{_ACE_MANIFEST_NAME} subgraph {sg_id!r} missing valid integer 'onnx_ir_version'"
            )
        declared_sdk = sg_entry.get("qnn_sdk_version")
        if not isinstance(declared_sdk, str) or not declared_sdk.strip():
            raise ValueError(
                f"{_ACE_MANIFEST_NAME} subgraph {sg_id!r} missing valid 'qnn_sdk_version'"
            )
        declared_sdk = declared_sdk.strip()

        _validate_ace_audit_json(disk_files[f"{sg_id}.audit.json"], str(sg_id), bbpack_mod)

        for fname in sorted(sg_files):
            if not fname.endswith(".ctx.onnx"):
                continue
            fpath = disk_files[fname]
            meta = compiler.inspect_onnx_ctx_file(fpath)
            if meta.ep_context_count <= 0:
                raise ValueError(
                    f"ACE graph {fname} contains zero EPContext nodes; refusing non-compiled ONNX"
                )
            if meta.ir_version > max_ir_version:
                ir_over.append(f"{fname}(ir={meta.ir_version})")
            if meta.ir_version != declared_ir:
                raise ValueError(
                    f"ACE graph {fname} actual ir_version={meta.ir_version} != manifest "
                    f"subgraphs[{sg_id!r}].onnx_ir_version={declared_ir}"
                )
            if len(meta.ep_sdk_versions) != 1:
                raise ValueError(
                    f"ACE graph {fname} missing or mixes EPContext SDK versions: {meta.ep_sdk_versions}"
                )
            actual_sdk = meta.ep_sdk_versions[0]
            if actual_sdk != declared_sdk:
                raise ValueError(
                    f"ACE graph {fname} actual ep_sdk_version={actual_sdk!r} != manifest "
                    f"subgraphs[{sg_id!r}].qnn_sdk_version={declared_sdk!r}"
                )
            for ext_ref in meta.external_refs:
                if not bbpack_mod._is_safe_accel_asset_name(ext_ref):
                    raise ValueError(
                        f"Unsafe external weight reference {ext_ref!r} in ACE graph {fname}"
                    )
                if ext_ref not in sg_files:
                    raise ValueError(
                        f"External weight {ext_ref!r} referenced by {fname} is not declared in "
                        f"manifest subgraphs[{sg_id!r}].files"
                    )
                if ext_ref not in disk_files:
                    raise ValueError(
                        f"External weight {ext_ref!r} referenced by {fname} is missing on disk"
                    )
            actual_irs.add(meta.ir_version)
            sg_summary[fname] = {
                "ir": meta.ir_version,
                "ep_sdk": list(meta.ep_sdk_versions),
                "external_refs": list(meta.external_refs),
            }

    if ir_over:
        raise ValueError(
            f"Compiled ACE graph(s) exceed max_ir_version={max_ir_version}: {ir_over} "
            "(recompile with ir_version=10; auto-capping would invalidate manifest SHA-256 digests)"
        )
    if top_ir != max(actual_irs):
        raise ValueError(
            f"compile_options.onnx_ir_version ({top_ir}) != actual max graph ir_version ({max(actual_irs)})"
        )

    if verify_hashes:
        for fname, exp_sha in sorted(declared.items()):
            actual_sha = _sha256_file(disk_files[fname])
            if actual_sha != exp_sha:
                raise ValueError(
                    f"SHA-256 mismatch for ACE bundle file {fname!r}: expected={exp_sha}, actual={actual_sha}"
                )

    total_bytes = sum(fpath.stat().st_size for fpath in disk_files.values())

    return {
        "bundle_dir": bundle_dir,
        "declared_files": declared,
        "qnn_sdk_version": qnn_sdk_version.strip(),
        "total_bytes": total_bytes,
        "hashes_verified": verify_hashes,
        "details": {
            "bundle_dir": str(bundle_dir),
            "model_fp": model_fp,
            "qnn_sdk_version": qnn_sdk_version.strip(),
            "file_count": len(declared),
            "hashes_verified": verify_hashes,
            "ace_bundle": ace_meta,
            "graphs": sg_summary,
        },
    }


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

    if not is_bbpack and plan.android_ndk is not None and plan.skip_native:
        core_sym_dir = (
            _repo_root() / "app" / "android" / "app" / "src" / "main" / "symbols" / "arm64-v8a"
        )
        missing_core_debug = [
            f"{lib}.debug"
            for lib in ("libvoice_engine.so", "libvoice_jni.so")
            if not (core_sym_dir / f"{lib}.debug").is_file()
        ]
        if missing_core_debug:
            checks.append(
                CheckItem(
                    "native_symbols",
                    "fail",
                    f"--skip-native requested but companion debug symbol(s) missing in {core_sym_dir}: {missing_core_debug}",
                    {"symbols_dir": str(core_sym_dir), "missing": missing_core_debug},
                    fix=(
                        "Remove `--skip-native` (or rebuild native libraries via "
                        "`app/scripts/build_native.sh`) to generate matching `.debug` files."
                    ),
                )
            )
        else:
            checks.append(
                CheckItem(
                    "native_symbols",
                    "ok",
                    f"Companion core debug symbols present in {core_sym_dir}",
                    {"symbols_dir": str(core_sym_dir)},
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
                elif plan.model_id == ACE_MODEL_ID and qtts_info.model_arch != "ace_music":
                    checks.append(
                        CheckItem(
                            "model_qtts",
                            "fail",
                            f"Model {plan.model_qtts.name} has model_arch={qtts_info.model_arch!r}, expected 'ace_music' for profile '{plan.profile_id}'",
                            {
                                "path": str(plan.model_qtts),
                                "model_fp": qtts_info.model_fp,
                                "model_arch": qtts_info.model_arch,
                            },
                            fix="Pack an ACE Music Flash container with `tools/ace-flash/npu/pack_ace_qtts.py` or pass `--model /path/to/ace_flash.qtts`.",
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
                plugin_debug_so = (
                    plan.prebuilt_plugin_so.parent
                    / "symbols"
                    / f"{plan.prebuilt_plugin_so.name}.debug"
                )
                if plan.android_ndk is not None and not plugin_debug_so.is_file():
                    checks.append(
                        CheckItem(
                            "accel_plugin",
                            "fail",
                            f"Prebuilt plugin {plan.prebuilt_plugin_so} is missing companion debug symbols: {plugin_debug_so}",
                            {
                                "plugin_so": str(plan.prebuilt_plugin_so),
                                "expected_debug_so": str(plugin_debug_so),
                            },
                            fix=(
                                f"Place matching unstripped symbols at `{plugin_debug_so}`, "
                                "or rebuild the plugin via `plugin_mode = \"auto\"`."
                            ),
                        )
                    )
                else:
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
                graph_fix = (
                    _ACE_BUILD_FIX_HINT
                    if plan.model_id == ACE_MODEL_ID
                    else "Compile via `tools/qnn-locdit-export/compile_htp_offline.py` or pass `--graph-dir <dir>` (repeatable)."
                )
                checks.append(
                    CheckItem(
                        "accel_graphs",
                        "fail",
                        f"Missing compiled HTP subgraphs: {missing_sgs}",
                        {"searched_dirs": [str(d) for d in plan.graph_dirs], "missing": missing_sgs},
                        fix=graph_fix,
                    )
                )
            elif plan.model_id == ACE_MODEL_ID:
                try:
                    ace_info = validate_ace_bundle_dir(
                        found_graphs=found_graphs,
                        expected_subgraphs=plan.subgraphs,
                        expected_target_tag=plan.target_tag,
                        expected_htp_arch=plan.hexagon_arch,
                        max_ir_version=plan.max_ir_version,
                        expected_opt_mode=plan.opt_mode,
                        qtts_info=qtts_info,
                        verify_hashes=False,
                    )
                    checks.append(
                        CheckItem(
                            "accel_graphs",
                            "ok",
                            (
                                f"All {len(found_graphs)} ACE subgraphs + accel_bundle_manifest.json structure "
                                f"verified IR<={plan.max_ir_version} ({ace_info['total_bytes'] / (1024**3):.2f} GiB; "
                                "SHA-256 verified on pack)"
                            ),
                            ace_info["details"],
                        )
                    )
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    checks.append(
                        CheckItem(
                            "accel_graphs",
                            "fail",
                            f"Invalid ACE bundle: {exc}",
                            {"searched_dirs": [str(d) for d in plan.graph_dirs]},
                            fix=_ACE_BUILD_FIX_HINT,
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

