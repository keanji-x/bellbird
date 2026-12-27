#!/usr/bin/env python3
"""Cross-generation compatibility gate for Apple Silicon CoreML Ming 3.0 TTS bundles.

Performs:
  1. Static bundle validation (pure Python, Linux & macOS) aligned 1:1 with
     `crates/voice-apple-coreml/src/ming/bundle.rs` and `crates/voice-apple-coreml/src/common.rs`:
     - Validates `accel_bundle_manifest.json` (regular non-symlink, 1..=64 KiB, no duplicate keys,
       `schema_version == 1`, `backend_id == "coreml"`, `target_tag == "coreml:ane"`,
       valid 32-char lowercase hex `model_fp`, optional `--qtts` fingerprint match,
       `requires.min_vtcm_mb == 0`, no `compile_options.htp_arch`, all 20 canonical subgraphs)
     - Resolves either MultiFunction 14-dir (`ming.lm{i}.mlmodelc` with `decode` / `prefill`)
       or standalone 20-dir (`ming.dec{i}.mlmodelc` + `ming.prefill{i}.mlmodelc`) layouts
     - Verifies every unique `.mlmodelc` directory tree (no symlinks, no special files,
       no empty dirs, no zero-byte files, depth <= 8, entries <= 2048)
     - Verifies steady-state function budget: 20 functions = 40 E5RT bundles <= 44
  2. Optional runtime CoreML audit (macOS with `--audit-bin <coreml_audit>`):
     - Audits all 20 logical functions (passing `--fn decode` / `--fn prefill` for MultiFn)
     - Enforces `ANE >= 95%`, `GPU == 0%`, warm load `< 500 ms`
     - Tracks two-round `com.apple.e5rt.e5bundlecache` `.bundle` name sets (explicit `--cache-dir`
       or existing macOS default cache dir) to assert zero LRU eviction and delta <= 40
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import stat
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
_PACKER_DIR = str(REPO_ROOT / "tools" / "qtts-packer")
if _PACKER_DIR not in sys.path:
    sys.path.insert(0, _PACKER_DIR)

if __package__ in (None, ""):
    import importlib.util

    _PKG_NAME = "bellbird_ming_coreml"
    if _PKG_NAME not in sys.modules:
        _spec = importlib.util.spec_from_file_location(
            _PKG_NAME,
            HERE / "__init__.py",
            submodule_search_locations=[str(HERE)],
        )
        assert _spec is not None and _spec.loader is not None
        _pkg = importlib.util.module_from_spec(_spec)
        sys.modules[_PKG_NAME] = _pkg
        _spec.loader.exec_module(_pkg)
    from bellbird_ming_coreml.ane_layers import (  # type: ignore[no-redef]
        MING_LM_SHARDS,
        MING_REQUIRED_SUBGRAPHS,
        MING_WAVE_SHARDS,
    )
else:
    from .ane_layers import MING_LM_SHARDS, MING_REQUIRED_SUBGRAPHS, MING_WAVE_SHARDS

from qtts_packer.header import read_qtts_header  # noqa: E402

MANIFEST_FILENAME = "accel_bundle_manifest.json"
MODEL_FP_RE = re.compile(r"\A[0-9a-f]{32}\Z")
SAFE_ID_RE = re.compile(r"\A[A-Za-z0-9._-]+\Z")

# Bounds matching `crates/voice-apple-coreml/src/common.rs` and `voice-runtime/src/accel/manifest.rs`.
MAX_MANIFEST_BYTES = 64 * 1024
MAX_MLMODELC_DEPTH = 8
MAX_MLMODELC_ENTRIES = 2048

STEADY_FUNCTION_COUNT = 20
MAX_E5RT_BUNDLES_STEADY = STEADY_FUNCTION_COUNT * 2  # 40
MAX_E5RT_BUNDLES_CEILING = 44

MIN_ANE_COVERAGE_PCT = 95.0
MAX_WARM_LOAD_MS = 500.0
MAX_WARM_MEM_DELTA_MIB = 120.0
DEFAULT_BENCH_ITERS = 2

# Real macOS `coreml_audit` stdout line formats (verified on M3 Pro):
#   PLAN[ming.lm0.mlmodelc fn=decode] ops=648 | ANE=100.0% (261) | GPU=0.0% (0) | CPU=0.0% (0)
#   BENCH[ming.lm0.mlmodelc fn=decode stateful=0] load=672.3ms | med=1.46ms p95=1.46ms | mem=2.0->18.0->19.0 MiB (delta=+17.0 MiB)
PLAN_LINE_RE = re.compile(
    r"^PLAN\[(?P<model>[^\s\]]+)\s+fn=(?P<fn>[^\s\]]+)\]\s+"
    r"ops=(?P<ops>\d+)\s*\|\s*"
    r"ANE=(?P<ane>[^\s%]+)%\s*\((?P<ane_ops>\d+)\)\s*\|\s*"
    r"GPU=(?P<gpu>[^\s%]+)%\s*\((?P<gpu_ops>\d+)\)\s*\|\s*"
    r"CPU=(?P<cpu>[^\s%]+)%\s*\((?P<cpu_ops>\d+)\)$"
)
BENCH_LINE_RE = re.compile(
    r"^BENCH\[(?P<model>[^\s\]]+)\s+fn=(?P<fn>[^\s\]]+)\s+stateful=(?P<stateful>\d+)\]\s+"
    r"load=(?P<load>[^\s]+)ms\s*\|\s*"
    r"med=(?P<med>[^\s]+)ms\s+p95=(?P<p95>[^\s]+)ms\s*\|\s*"
    r"mem=(?P<mem_before>[^\s]+)->(?P<mem_loaded>[^\s]+)->(?P<mem_after>[^\s]+)\s+MiB\s+"
    r"\(delta=(?P<delta>[+-]?[^\s]+)\s+MiB\)$"
)


def validate_model_fp_hex(model_fp: str) -> str:
    """Validate that `model_fp` is a 32-char lowercase hex string."""
    if not isinstance(model_fp, str) or not MODEL_FP_RE.match(model_fp):
        raise ValueError(f"model_fp must be 32 lowercase hex chars, got {model_fp!r}")
    return model_fp


def read_qtts_model_fp(qtts_path: Path) -> str:
    """Read and validate the 32-char lowercase hex `model_fp` from a `.qtts` header."""
    if qtts_path.is_symlink() or not qtts_path.is_file():
        raise ValueError(f"qtts file must be a regular non-symlink file: {qtts_path}")
    hdr = read_qtts_header(qtts_path, verify_crc=True)
    return validate_model_fp_hex(hdr["model_fp_hex"])


def _is_finite_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _loads_no_duplicate_keys(text: str) -> Any:
    def _check_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f"duplicate JSON key {k!r}")
            out[k] = v
        return out

    return json.loads(text, object_pairs_hook=_check_pairs)


def validate_mlmodelc_tree(path: Path) -> list[str]:
    """Validate a compiled `.mlmodelc` directory tree strictly matching Rust `common.rs`."""
    if path.is_symlink() or not path.is_dir():
        return [f"CoreML model must be a real non-symlink directory: {path.name}"]

    errors: list[str] = []
    entries = 0
    files = 0
    total_bytes = 0
    stack: list[tuple[Path, int]] = [(path, 0)]
    while stack:
        cur, depth = stack.pop()
        if depth > MAX_MLMODELC_DEPTH:
            return [f"{path.name}: exceeds max depth {MAX_MLMODELC_DEPTH}"]
        try:
            children = list(cur.iterdir())
        except OSError as exc:
            return [f"{path.name}: cannot list {cur.name}: {exc}"]
        for child in children:
            entries += 1
            if entries > MAX_MLMODELC_ENTRIES:
                return [f"{path.name}: exceeds max entry count {MAX_MLMODELC_ENTRIES}"]
            try:
                st = child.lstat()
            except OSError as exc:
                errors.append(f"{path.name}: cannot stat {child.name}: {exc}")
                continue
            mode = st.st_mode
            if stat.S_ISLNK(mode):
                errors.append(
                    f"{path.name}: symlink rejected inside .mlmodelc: {child.relative_to(path)}"
                )
            elif stat.S_ISDIR(mode):
                if depth + 1 > MAX_MLMODELC_DEPTH:
                    return [f"{path.name}: exceeds max depth {MAX_MLMODELC_DEPTH}"]
                stack.append((child, depth + 1))
            elif stat.S_ISREG(mode):
                if st.st_size == 0:
                    errors.append(
                        f"{path.name}: zero-byte file rejected: {child.relative_to(path)}"
                    )
                files += 1
                total_bytes += st.st_size
            else:
                errors.append(
                    f"{path.name}: unsupported special file rejected: {child.relative_to(path)}"
                )

    if files == 0 or total_bytes == 0:
        errors.append(f"{path.name}: empty CoreML model directory")
    return errors


def resolve_ming_subgraphs(bundle_dir: Path) -> tuple[dict[str, tuple[Path, str | None]], list[str]]:
    """Resolve all 20 canonical Ming logical subgraphs to `(mlmodelc_path, fn_name)`."""
    resolved: dict[str, tuple[Path, str | None]] = {}
    errors: list[str] = []

    def _require_real_dir(path: Path, label: str) -> bool:
        if path.is_symlink():
            errors.append(f"symlink rejected for {label}: {path.name}")
            return False
        if not path.is_dir():
            errors.append(f"missing CoreML {label} directory: {path.name}")
            return False
        return True

    for sg_id in ("ming.dit", "ming.feedback"):
        p = bundle_dir / f"{sg_id}.mlmodelc"
        if _require_real_dir(p, sg_id):
            resolved[sg_id] = (p, None)

    for i in range(MING_WAVE_SHARDS):
        wave_id = f"ming.wave{i}"
        wave_path = bundle_dir / f"{wave_id}.mlmodelc"
        if _require_real_dir(wave_path, wave_id):
            resolved[wave_id] = (wave_path, None)

    for i in range(MING_LM_SHARDS):
        dec_id = f"ming.dec{i}"
        pf_id = f"ming.prefill{i}"
        lm_path = bundle_dir / f"ming.lm{i}.mlmodelc"
        if lm_path.is_symlink():
            errors.append(f"symlink rejected for {lm_path.name}")
            continue
        if lm_path.exists():
            if not lm_path.is_dir():
                errors.append(f"CoreML model path must be a real directory: {lm_path.name}")
                continue
            resolved[dec_id] = (lm_path, "decode")
            resolved[pf_id] = (lm_path, "prefill")
        else:
            dec_path = bundle_dir / f"{dec_id}.mlmodelc"
            pf_path = bundle_dir / f"{pf_id}.mlmodelc"
            if _require_real_dir(dec_path, dec_id):
                resolved[dec_id] = (dec_path, None)
            if _require_real_dir(pf_path, pf_id):
                resolved[pf_id] = (pf_path, None)

    return resolved, errors


def _validate_manifest_subgraph_metadata(
    declared: dict[str, Any],
    resolved: dict[str, tuple[Path, str | None]],
) -> list[str]:
    errors: list[str] = []
    for sg_id, (mlc_path, fn_name) in sorted(resolved.items()):
        meta = declared.get(sg_id)
        if not isinstance(meta, dict):
            continue
        decl_mlc = meta.get("mlmodelc")
        if decl_mlc is not None and decl_mlc != mlc_path.name:
            errors.append(
                f"manifest subgraphs[{sg_id!r}].mlmodelc={decl_mlc!r} != resolved {mlc_path.name!r}"
            )
        if "function" in meta and meta["function"] != fn_name:
            errors.append(
                f"manifest subgraphs[{sg_id!r}].function={meta['function']!r} != resolved {fn_name!r}"
            )
    return errors


def validate_ming_bundle_static(
    bundle_dir: Path,
    *,
    expected_fp: str | None = None,
) -> list[str]:
    """Validate a Ming CoreML ANE bundle directory strictly read-only.

    Returns a list of error strings (empty list means PASS).
    """
    if bundle_dir.is_symlink() or not bundle_dir.is_dir():
        return [f"bundle_dir must be a real non-symlink directory: {bundle_dir}"]

    manifest_path = bundle_dir / MANIFEST_FILENAME
    if manifest_path.is_symlink() or not manifest_path.is_file():
        return [f"missing or symlinked {MANIFEST_FILENAME} in {bundle_dir}"]

    man_size = manifest_path.stat().st_size
    if man_size == 0 or man_size > MAX_MANIFEST_BYTES:
        return [f"{MANIFEST_FILENAME} size {man_size} out of bounds (1..={MAX_MANIFEST_BYTES})"]

    try:
        manifest = _loads_no_duplicate_keys(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        return [f"malformed {MANIFEST_FILENAME}: {exc}"]

    if not isinstance(manifest, dict):
        return [f"{MANIFEST_FILENAME} root must be a JSON object"]

    errors: list[str] = []
    schema_ver = manifest.get("schema_version")
    if not _is_strict_int(schema_ver) or schema_ver != 1:
        errors.append(f"expected schema_version=1, got {schema_ver!r}")
    runtime_abi = manifest.get("runtime_abi")
    if not _is_strict_int(runtime_abi) or runtime_abi != 3:
        errors.append(f"expected runtime_abi=3, got {runtime_abi!r}")
    if manifest.get("backend_id") != "coreml":
        errors.append(f"expected backend_id='coreml', got {manifest.get('backend_id')!r}")
    if manifest.get("target_tag") != "coreml:ane":
        errors.append(f"expected target_tag='coreml:ane', got {manifest.get('target_tag')!r}")

    if isinstance(manifest.get("compile_options"), dict) and "htp_arch" in manifest["compile_options"]:
        errors.append("coreml bundle must not specify compile_options.htp_arch")

    model_fp = manifest.get("model_fp")
    try:
        if not isinstance(model_fp, str):
            raise ValueError("missing string model_fp")
        validate_model_fp_hex(model_fp)
    except ValueError as exc:
        errors.append(str(exc))
        model_fp = None

    if model_fp is not None and expected_fp is not None:
        try:
            exp_clean = validate_model_fp_hex(expected_fp)
        except ValueError as exc:
            errors.append(f"invalid expected_fp: {exc}")
        else:
            if model_fp != exp_clean:
                errors.append(f"model_fp mismatch: manifest={model_fp} != expected={exp_clean}")

    if "requires" in manifest:
        req = manifest["requires"]
        if not isinstance(req, dict):
            errors.append("manifest `requires` must be a JSON object")
        else:
            unknown = sorted(set(req.keys()) - {"fp16", "min_vtcm_mb"})
            if unknown:
                errors.append(f"manifest `requires` contains unsupported key(s): {unknown}")
            if "fp16" in req and req.get("fp16") is not True:
                errors.append(f"CoreML bundle requires.fp16 must be True, got {req['fp16']!r}")
            if "min_vtcm_mb" in req:
                vtcm = req["min_vtcm_mb"]
                if not _is_strict_int(vtcm) or vtcm != 0:
                    errors.append(f"CoreML bundle requires.min_vtcm_mb must be 0, got {vtcm!r}")

    declared = manifest.get("subgraphs")
    if isinstance(declared, list):
        if not declared or any(not isinstance(s, str) for s in declared):
            errors.append("manifest `subgraphs` list must contain non-empty strings")
            declared_set: set[str] = set()
        else:
            bad_ids = [s for s in declared if not SAFE_ID_RE.match(s) or s.startswith(".") or ".." in s]
            if bad_ids:
                errors.append(f"manifest `subgraphs` contains unsafe id(s): {bad_ids}")
            declared_set = set(declared)
    elif isinstance(declared, dict):
        if not declared:
            errors.append("manifest `subgraphs` object must be non-empty")
        bad_ids = [k for k in declared if not isinstance(k, str) or not SAFE_ID_RE.match(k) or k.startswith(".") or ".." in k]
        if bad_ids:
            errors.append(f"manifest `subgraphs` contains unsafe key(s): {bad_ids}")
        declared_set = set(declared.keys())
    else:
        errors.append("manifest `subgraphs` must be a list or object")
        declared_set = set()

    missing_declared = sorted(set(MING_REQUIRED_SUBGRAPHS) - declared_set)
    if missing_declared:
        errors.append(f"manifest missing required logical subgraphs: {missing_declared}")

    resolved, resolve_errors = resolve_ming_subgraphs(bundle_dir)
    errors.extend(resolve_errors)

    if isinstance(declared, dict):
        errors.extend(_validate_manifest_subgraph_metadata(declared, resolved))

    unique_dirs = sorted({path for path, _ in resolved.values()})
    for mlc_dir in unique_dirs:
        errors.extend(validate_mlmodelc_tree(mlc_dir))

    # Enforce steady-state E5RT bundle budget: 20 functions * 2 = 40 <= 44.
    fn_count = len(resolved)
    est_bundles = fn_count * 2
    if fn_count != STEADY_FUNCTION_COUNT:
        errors.append(
            f"resolved steady function count {fn_count} != required {STEADY_FUNCTION_COUNT}"
        )
    if est_bundles > MAX_E5RT_BUNDLES_CEILING:
        errors.append(
            f"estimated E5RT bundle count {est_bundles} exceeds ceiling {MAX_E5RT_BUNDLES_CEILING}"
        )

    return errors


def _list_e5rt_bundles(cache_dir: Path | None) -> set[str] | None:
    if cache_dir is None:
        return None
    if not cache_dir.is_dir():
        return set()
    return {
        str(p.relative_to(cache_dir))
        for p in cache_dir.rglob("*.bundle")
        if p.is_dir() or p.is_file()
    }


def _default_macos_e5rt_cache_dir() -> Path | None:
    if sys.platform != "darwin":
        return None
    candidate = Path.home() / "Library" / "Caches" / "com.apple.e5rt.e5bundlecache"
    return candidate if candidate.is_dir() and not candidate.is_symlink() else None


def _build_plan_cmd(audit_bin: Path, mlc_path: Path, fn_name: str | None) -> list[str]:
    cmd = [str(audit_bin), "plan", str(mlc_path), "cpu_and_ne"]
    if fn_name is not None:
        cmd.append(fn_name)
    return cmd


def _build_bench_cmd(
    audit_bin: Path,
    mlc_path: Path,
    fn_name: str | None,
    *,
    iters: int = DEFAULT_BENCH_ITERS,
) -> list[str]:
    cmd = [str(audit_bin), "bench", str(mlc_path), "cpu_and_ne", str(iters)]
    if fn_name is not None:
        cmd.append(fn_name)
    return cmd


def _parse_finite_float(raw: str, label: str) -> float:
    val = float(raw)
    if not math.isfinite(val):
        raise ValueError(f"non-finite {label}: {raw!r}")
    return val


def _parse_plan_output(stdout: str) -> dict[str, Any]:
    matches = [m for line in stdout.splitlines() if (m := PLAN_LINE_RE.match(line.strip()))]
    if len(matches) != 1:
        raise ValueError(
            f"expected exactly 1 PLAN[...] line, got {len(matches)}: {stdout.strip()!r}"
        )
    m = matches[0]
    return {
        "model": m.group("model"),
        "function": m.group("fn"),
        "ops": int(m.group("ops")),
        "ane_pct": _parse_finite_float(m.group("ane"), "ane_pct"),
        "ane_ops": int(m.group("ane_ops")),
        "gpu_pct": _parse_finite_float(m.group("gpu"), "gpu_pct"),
        "gpu_ops": int(m.group("gpu_ops")),
        "cpu_pct": _parse_finite_float(m.group("cpu"), "cpu_pct"),
        "cpu_ops": int(m.group("cpu_ops")),
    }


def _parse_bench_output(stdout: str) -> dict[str, Any]:
    matches = [m for line in stdout.splitlines() if (m := BENCH_LINE_RE.match(line.strip()))]
    if len(matches) != 1:
        raise ValueError(
            f"expected exactly 1 BENCH[...] line, got {len(matches)}: {stdout.strip()!r}"
        )
    m = matches[0]
    return {
        "model": m.group("model"),
        "function": m.group("fn"),
        "stateful": int(m.group("stateful")),
        "load_ms": _parse_finite_float(m.group("load"), "load_ms"),
        "med_ms": _parse_finite_float(m.group("med"), "med_ms"),
        "p95_ms": _parse_finite_float(m.group("p95"), "p95_ms"),
        "mem_before_mib": _parse_finite_float(m.group("mem_before"), "mem_before_mib"),
        "mem_loaded_mib": _parse_finite_float(m.group("mem_loaded"), "mem_loaded_mib"),
        "mem_after_mib": _parse_finite_float(m.group("mem_after"), "mem_after_mib"),
        "delta_mib": _parse_finite_float(m.group("delta"), "delta_mib"),
    }


def _validate_plan_row(
    sg_id: str,
    row: dict[str, Any],
    *,
    expected_model: str,
    expected_fn: str | None,
    min_ane_pct: float,
) -> list[str]:
    errs: list[str] = []
    want_fn = expected_fn if expected_fn is not None else "main"
    if row["model"] != expected_model:
        errs.append(f"{sg_id} (plan): model={row['model']!r} != expected {expected_model!r}")
    if row["function"] != want_fn:
        errs.append(f"{sg_id} (plan): function={row['function']!r} != expected {want_fn!r}")
    if row["ane_pct"] < min_ane_pct:
        errs.append(f"{sg_id}: ane_pct={row['ane_pct']:.1f}% < {min_ane_pct:.1f}%")
    if row["gpu_pct"] != 0.0:
        errs.append(f"{sg_id}: gpu_pct={row['gpu_pct']:.1f}% != 0.0%")
    return errs


def _validate_bench_row(
    sg_id: str,
    row: dict[str, Any],
    *,
    phase: str,
    expected_model: str,
    expected_fn: str | None,
    max_warm_ms: float | None,
    max_delta_mib: float | None,
) -> list[str]:
    errs: list[str] = []
    want_fn = expected_fn if expected_fn is not None else "main"
    if row["model"] != expected_model:
        errs.append(f"{sg_id} ({phase}): model={row['model']!r} != expected {expected_model!r}")
    if row["function"] != want_fn:
        errs.append(f"{sg_id} ({phase}): function={row['function']!r} != expected {want_fn!r}")
    if max_warm_ms is not None and row["load_ms"] >= max_warm_ms:
        errs.append(f"{sg_id}: warm_load_ms={row['load_ms']:.1f} >= {max_warm_ms:.1f}")
    if max_delta_mib is not None and row["delta_mib"] > max_delta_mib:
        errs.append(f"{sg_id}: delta_mib={row['delta_mib']:.1f} > {max_delta_mib:.1f}")
    return errs


def run_runtime_audit(
    bundle_dir: Path,
    audit_bin: Path,
    *,
    e5rt_cache_dir: Path | None = None,
    min_ane_pct: float = MIN_ANE_COVERAGE_PCT,
    max_warm_ms: float = MAX_WARM_LOAD_MS,
    max_warm_mem_mib: float = MAX_WARM_MEM_DELTA_MIB,
    max_e5rt_delta: int = MAX_E5RT_BUNDLES_STEADY,
    bench_iters: int = DEFAULT_BENCH_ITERS,
) -> dict[str, Any]:
    """Run two-round macOS `coreml_audit` (`plan` + `bench`) across all 20 Ming functions."""
    resolved, resolve_errs = resolve_ming_subgraphs(bundle_dir)
    if resolve_errs:
        return {
            "models": {},
            "e5rt_bundle_delta": None,
            "e5rt_evicted": [],
            "failures": resolve_errs,
        }

    effective_cache = e5rt_cache_dir if e5rt_cache_dir is not None else _default_macos_e5rt_cache_dir()
    before_set: set[str] | None = None
    if effective_cache is not None:
        if effective_cache.is_symlink() or not effective_cache.is_dir():
            return {
                "models": {},
                "e5rt_bundle_delta": None,
                "e5rt_evicted": [],
                "failures": [
                    f"e5rt cache dir does not exist or is not a real directory: {effective_cache}"
                ],
            }
        before_set = _list_e5rt_bundles(effective_cache)

    failures: list[str] = []
    models: dict[str, dict[str, Any]] = {sg_id: {} for sg_id in MING_REQUIRED_SUBGRAPHS}

    # Round 1: `plan` + cold `bench` (cold compile load may exceed 500 ms; do not gate load here).
    for sg_id in MING_REQUIRED_SUBGRAPHS:
        mlc_path, fn_name = resolved[sg_id]
        plan_cmd = _build_plan_cmd(audit_bin, mlc_path, fn_name)
        plan_proc = subprocess.run(plan_cmd, capture_output=True, text=True, check=False)
        if plan_proc.returncode != 0:
            failures.append(
                f"{sg_id} (plan): audit_bin exited {plan_proc.returncode}: {plan_proc.stderr.strip()}"
            )
        else:
            try:
                plan_row = _parse_plan_output(plan_proc.stdout)
            except ValueError as exc:
                failures.append(f"{sg_id} (plan): unparseable output: {exc}")
            else:
                models[sg_id]["plan"] = plan_row
                failures.extend(
                    _validate_plan_row(
                        sg_id,
                        plan_row,
                        expected_model=mlc_path.name,
                        expected_fn=fn_name,
                        min_ane_pct=min_ane_pct,
                    )
                )

        cold_cmd = _build_bench_cmd(audit_bin, mlc_path, fn_name, iters=bench_iters)
        cold_proc = subprocess.run(cold_cmd, capture_output=True, text=True, check=False)
        if cold_proc.returncode != 0:
            failures.append(
                f"{sg_id} (round1): audit_bin exited {cold_proc.returncode}: {cold_proc.stderr.strip()}"
            )
        else:
            try:
                cold_row = _parse_bench_output(cold_proc.stdout)
            except ValueError as exc:
                failures.append(f"{sg_id} (round1): unparseable output: {exc}")
            else:
                models[sg_id]["cold_bench"] = cold_row
                failures.extend(
                    _validate_bench_row(
                        sg_id,
                        cold_row,
                        phase="round1",
                        expected_model=mlc_path.name,
                        expected_fn=fn_name,
                        max_warm_ms=None,
                        max_delta_mib=None,
                    )
                )

    after_r1 = _list_e5rt_bundles(effective_cache)

    # Round 2: warm `bench` (enforces warm_load_ms < 500 ms and reasonable delta_mib).
    for sg_id in MING_REQUIRED_SUBGRAPHS:
        mlc_path, fn_name = resolved[sg_id]
        warm_cmd = _build_bench_cmd(audit_bin, mlc_path, fn_name, iters=bench_iters)
        warm_proc = subprocess.run(warm_cmd, capture_output=True, text=True, check=False)
        if warm_proc.returncode != 0:
            failures.append(
                f"{sg_id} (round2): audit_bin exited {warm_proc.returncode}: {warm_proc.stderr.strip()}"
            )
            continue
        try:
            warm_row = _parse_bench_output(warm_proc.stdout)
        except ValueError as exc:
            failures.append(f"{sg_id} (round2): unparseable output: {exc}")
            continue
        models[sg_id]["warm_bench"] = warm_row
        failures.extend(
            _validate_bench_row(
                sg_id,
                warm_row,
                phase="round2",
                expected_model=mlc_path.name,
                expected_fn=fn_name,
                max_warm_ms=max_warm_ms,
                max_delta_mib=max_warm_mem_mib,
            )
        )

    after_r2 = _list_e5rt_bundles(effective_cache)

    e5rt_delta: int | None = None
    e5rt_evicted: list[str] = []
    if before_set is not None and after_r1 is not None and after_r2 is not None:
        observed = after_r1 | after_r2
        evicted = after_r1 - after_r2
        e5rt_evicted = sorted(evicted)
        if evicted:
            failures.append(
                f"e5bundlecache LRU eviction detected between round1 and round2: "
                f"{len(evicted)} evicted ({e5rt_evicted[:5]})"
            )
        e5rt_delta = len(observed - before_set)
        if e5rt_delta > max_e5rt_delta:
            failures.append(
                f"e5bundlecache new bundle count={e5rt_delta} > ceiling {max_e5rt_delta}"
            )

    return {
        "models": models,
        "e5rt_bundle_delta": e5rt_delta,
        "e5rt_evicted": e5rt_evicted,
        "failures": failures,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bundle_dir", type=Path, help="Ming CoreML ANE bundle directory")
    p.add_argument("--qtts", type=Path, default=None, help="Parent ming.qtts to verify model_fp")
    p.add_argument("--expected-fp", default=None, help="Expected 32-char lowercase hex model_fp")
    p.add_argument("--audit-bin", type=Path, default=None, help="Optional macOS coreml_audit binary")
    p.add_argument(
        "--cache-dir",
        "--e5rt-cache-dir",
        dest="cache_dir",
        type=Path,
        default=None,
        help="Optional com.apple.e5rt.e5bundlecache directory for two-round eviction/delta check",
    )
    p.add_argument(
        "--report",
        "--report-out",
        dest="report",
        type=Path,
        default=None,
        help="Optional JSON report output path",
    )
    return p


def _validate_report_path(report_path: Path, bundle_dir: Path, qtts_path: Path | None) -> str | None:
    """Return an error message if `report_path` overlaps inputs or targets a symlink/hardlink."""
    try:
        st = os.lstat(report_path)
    except FileNotFoundError:
        st = None
    if st is not None:
        if stat.S_ISLNK(st.st_mode):
            return f"--report ({report_path}) must not be a symlink"
        if not stat.S_ISREG(st.st_mode):
            return f"--report ({report_path}) must be a regular file"
        if st.st_nlink > 1:
            return f"--report ({report_path}) must not be a multi-hardlink file (st_nlink={st.st_nlink})"
        if qtts_path is not None and qtts_path.exists() and os.path.samefile(report_path, qtts_path):
            return f"--report ({report_path}) must not reference --qtts ({qtts_path})"

    report_res = report_path.resolve()
    bundle_res = bundle_dir.resolve()
    if report_res == bundle_res or bundle_res in report_res.parents:
        return f"--report ({report_res}) must not overlap --bundle-dir ({bundle_res})"
    if qtts_path is not None and report_res == qtts_path.resolve():
        return f"--report ({report_res}) must not overwrite --qtts ({qtts_path.resolve()})"
    return None


def _atomic_write_text(path: Path, text: str) -> None:
    """Atomically write UTF-8 text via a same-directory temp file + `os.replace`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.cache_dir is not None and args.audit_bin is None:
        parser.error("--cache-dir requires --audit-bin")

    if args.report is not None:
        rep_err = _validate_report_path(args.report, args.bundle_dir, args.qtts)
        if rep_err is not None:
            parser.error(rep_err)

    expected_fp: str | None = args.expected_fp
    if args.qtts is not None:
        try:
            qtts_fp = read_qtts_model_fp(args.qtts)
        except ValueError as exc:
            parser.error(str(exc))
        if expected_fp is not None and expected_fp != qtts_fp:
            parser.error(f"--expected-fp ({expected_fp}) disagrees with --qtts ({qtts_fp})")
        expected_fp = qtts_fp

    static_errors = validate_ming_bundle_static(args.bundle_dir, expected_fp=expected_fp)
    report: dict[str, Any] = {
        "bundle_dir": str(args.bundle_dir),
        "static_ok": len(static_errors) == 0,
        "static_errors": static_errors,
        "steady_function_count": STEADY_FUNCTION_COUNT,
        "max_e5rt_bundles_steady": MAX_E5RT_BUNDLES_STEADY,
        "max_e5rt_bundles_ceiling": MAX_E5RT_BUNDLES_CEILING,
    }

    runtime_ok = True
    if not static_errors and args.audit_bin is not None:
        rt = run_runtime_audit(
            args.bundle_dir,
            args.audit_bin,
            e5rt_cache_dir=args.cache_dir,
        )
        report["runtime"] = rt
        runtime_ok = len(rt["failures"]) == 0

    report["ok"] = report["static_ok"] and runtime_ok
    text = json.dumps(report, indent=2) + "\n"
    if args.report is not None:
        rep_err = _validate_report_path(args.report, args.bundle_dir, args.qtts)
        if rep_err is not None:
            parser.error(rep_err)
        _atomic_write_text(args.report, text)
    print(text, end="")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
