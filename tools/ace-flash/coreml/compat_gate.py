#!/usr/bin/env python3
"""Cross-generation compatibility gate for 16-slot Apple Silicon CoreML bundles.

Performs:
  1. Static 16-slot bundle verification (Linux & macOS), matching `bundle.rs`:
     - Validates `accel_bundle_manifest.json` (`coreml:ane`, `varlen=true`, `dspark`, no `htp_arch`)
     - Requires `cpu_stages.qtts` (non-empty regular non-symlink file, matching `model_fp`)
     - Requires all 20 `<id>.audit.json` files (non-symlink, 1..=64 KiB JSON object)
     - Requires all 16 core ANE `.mlmodelc` dirs + `head.mlmodelc` (17 `.mlmodelc` dirs total)
     - Full `.mlmodelc` tree check matching `bundle.rs`: no symlinks, no special files,
       no empty dirs, no zero-byte files, depth <= 8, entries <= 2048
     - Forbids `vocoder_128.mlmodelc`, single-shard `dit{0,1,2}.mlmodelc`, illegal `_c`..`_z`
       or disallowed sub-shards, and all 8 CPU-hosted `.mlmodelc` dirs
     - Requires non-empty regular `dspark_markov.bin`
  2. Optional runtime CoreML audit (macOS with `--audit-bin <coreml_audit>`):
     - Explicitly passes steady-state `--function` and `--compute-units cpu_and_ne`
     - Validates returned `function`, `compute_units`, and finite metrics (rejects `NaN`/`Inf`)
     - Asserts `ANE >= 95%`, warm load `< 500 ms`, warm memory `< 120 MiB`, and `cos >= 0.995`
       (when `cos` is reported or supplied via `--parity-json`)
     - Tracks exact `com.apple.e5rt.e5bundlecache` `.bundle` name sets across two rounds to
       detect LRU eviction/replacement (`round1 <= round2`) and enforce delta `<= 32` bundles
"""

from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
for _p in (str(REPO_ROOT / "tools" / "ace-flash"), str(REPO_ROOT / "tools" / "qtts-packer")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from coreml.manifest_gen import (  # noqa: E402
    BASE_LOGICAL_SUBGRAPHS,
    DEFAULT_VOCODER_STRIP_HALO,
    DSPARK_LOGICAL_SUBGRAPHS,
    MAX_BUNDLE_MANIFEST_BYTES,
    MIN_VOCODER_STRIP_HALO,
    VOCODER_256_FRONT_DIR,
    VOCODER_256_MONO_DIR,
    VOCODER_256_TAIL_DIR,
    VOCODER_TOTAL_STEPS_256,
    build_vocoder_strip_plan,
    validate_bundle_dims,
)
from coreml.pack_cpu_stages import CPU_STAGES_FILENAME, validate_model_fp_hex  # noqa: E402
from coreml.quant_rules import (  # noqa: E402
    MAX_E5RT_BUNDLES_STEADY,
    MAX_E5RT_BUNDLES_STEADY_TWO_SHARD_VOCODER,
    SLOT16_CHAINED_DIT_SUBGRAPHS,
    SLOT16_CORE_ANE_SUBGRAPHS,
    SLOT16_FORBIDDEN_SUBGRAPHS,
    SLOT16_LAZY_FALLBACK_SUBGRAPHS,
    SLOT16_VOCODER_TWO_SHARD,
    is_bug10_equal_dim_3d_transpose,
)
from qtts_packer.header import read_qtts_header  # noqa: E402

# Bounds matching `crates/voice-apple-coreml/src/bundle.rs`.
MAX_MLMODELC_DEPTH = 8
MAX_MLMODELC_ENTRIES = 2048
MAX_AUDIT_JSON_BYTES = 64 * 1024
MAX_VOCODER_TAIL_MIL_BYTES = 1024 * 1024
MAX_VOCODER_MIL_LINT_BYTES = 64 * 1024 * 1024
MAX_WARMUP_MODELS = 32

MIN_ANE_COVERAGE_PCT = 95.0
MAX_WARM_LOAD_MS = 500.0
MAX_WARM_MEM_MIB = 120.0
MIN_COS_SIMILARITY = 0.995

REQUIRED_MLMODELC_SUBGRAPHS: tuple[str, ...] = (
    *SLOT16_CORE_ANE_SUBGRAPHS,
    *SLOT16_LAZY_FALLBACK_SUBGRAPHS,
)

CORE_NON_VOCODER_SUBGRAPHS: tuple[str, ...] = tuple(
    name for name in SLOT16_CORE_ANE_SUBGRAPHS if name != "vocoder_256"
)

# Steady-state CoreML function routing matching `crates/voice-apple-coreml/src/backend.rs`.
STEADY_AUDIT_FUNCTIONS: dict[str, str | None] = {
    **{f"music{i}": "verify_8" for i in range(6)},
    "head_raw": "n8",
    "dspark_append": "n4",
    "dspark_draft": None,
    "dit0_a": None,
    "dit0_b": None,
    "dit1_a": None,
    "dit1_b": None,
    "dit2_a": None,
    "dit2_b": None,
    "vocoder_256": None,
    "vocoder_256_a": None,
    "vocoder_256_b": None,
}

_CHAINABLE_LOGICAL_IDS = frozenset(
    {"prompt0", "prompt1", "lyrics0", "lyrics1", "dit0", "dit1", "dit2", "tail", "vocoder_256"}
)
_SAFE_MODEL_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+\.mlmodelc$")
_SAFE_FN_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_MIL_FUNC_MAIN_RE = re.compile(r"^[ \t]*func[ \t]+main(?=[ \t<(])(?:[ \t]*<[^>\n]*>)?[ \t]*\(", re.MULTILINE)
_MIL_FUNC_HEADER_RE = re.compile(r"\bfunc\s+(\w+)(?:\s*<[^>\n]*>)?\s*\(")
_MIL_PERM_CONST_RE = re.compile(
    r"tensor<\s*int32\s*,\s*\[\s*3\s*\]\s*>\s+([A-Za-z0-9_.$]+)\s*=\s*const\s*\([^)]*\)\s*\[[^;]*?\bval\s*=\s*tensor<\s*int32\s*,\s*\[\s*3\s*\]\s*>\s*\(\s*\[\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*\]\s*\)",
    re.DOTALL,
)
_MIL_TRANSPOSE_3D_RE = re.compile(
    r"tensor<\s*[A-Za-z0-9_]+\s*,\s*\[\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\]\s*>\s+([A-Za-z0-9_.$]+)\s*=\s*transpose\s*\(",
    re.DOTALL,
)
_MIL_PERM_ARG_RE = re.compile(r"\bperm\s*=\s*([A-Za-z0-9_.$]+)")
_MIL_PERM_INLINE_RE = re.compile(
    r"\bperm\s*=\s*tensor<\s*int32\s*,\s*\[\s*3\s*\]\s*>\s*\(\s*\[\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*\]\s*\)"
)
_MIL_TENSOR_SHAPE_RE = re.compile(r"tensor<\s*(?:fp16|fp32|int8|uint8|int32|bool)\s*,\s*\[([^\]]*)\]\s*>")


def _is_finite_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def validate_mlmodelc_tree(path: Path) -> list[str]:
    """Validate a compiled `.mlmodelc` directory tree strictly matching Rust `bundle.rs`."""
    errors: list[str] = []
    if path.is_symlink() or not path.is_dir():
        return [f"CoreML model must be a real non-symlink directory: {path.name}"]

    entries = 0
    files = 0
    total_bytes = 0
    stack: list[tuple[Path, int]] = [(path, 0)]
    while stack:
        cur, depth = stack.pop()
        if depth > MAX_MLMODELC_DEPTH:
            errors.append(f"{path.name}: exceeds max depth {MAX_MLMODELC_DEPTH}")
            return errors
        try:
            children = list(cur.iterdir())
        except OSError as exc:
            errors.append(f"{path.name}: cannot list {cur.name}: {exc}")
            return errors
        for child in children:
            entries += 1
            if entries > MAX_MLMODELC_ENTRIES:
                errors.append(f"{path.name}: exceeds max entry count {MAX_MLMODELC_ENTRIES}")
                return errors
            try:
                st = child.lstat()
            except OSError as exc:
                errors.append(f"{path.name}: cannot stat {child.name}: {exc}")
                continue
            mode = st.st_mode
            import stat

            if stat.S_ISLNK(mode):
                errors.append(f"{path.name}: symlink rejected inside .mlmodelc: {child.relative_to(path)}")
            elif stat.S_ISDIR(mode):
                if depth + 1 > MAX_MLMODELC_DEPTH:
                    errors.append(f"{path.name}: exceeds max depth {MAX_MLMODELC_DEPTH}")
                    return errors
                stack.append((child, depth + 1))
            elif stat.S_ISREG(mode):
                if st.st_size == 0:
                    errors.append(f"{path.name}: zero-byte file rejected: {child.relative_to(path)}")
                files += 1
                total_bytes += st.st_size
            else:
                errors.append(f"{path.name}: unsupported special file rejected: {child.relative_to(path)}")

    if files == 0 or total_bytes == 0:
        errors.append(f"{path.name}: empty CoreML model directory")
    return errors


def _check_illegal_subshards(bundle_dir: Path) -> list[str]:
    errors: list[str] = []
    for entry in sorted(bundle_dir.iterdir()):
        if not entry.name.endswith(".mlmodelc"):
            continue
        stem = entry.name[: -len(".mlmodelc")]
        if "_" not in stem:
            continue
        prefix, suffix = stem.rsplit("_", 1)
        if len(suffix) != 1 or not ("a" <= suffix <= "z"):
            continue
        if prefix not in _CHAINABLE_LOGICAL_IDS:
            errors.append(f"disallowed physical sub-shard for `{prefix}`: {entry.name}")
        elif suffix not in ("a", "b"):
            errors.append(f"illegal sub-shard suffix `_{suffix}` for `{prefix}` (only _a/_b allowed): {entry.name}")
    return errors


def _check_reserved_vocoder_dir(path: Path) -> tuple[bool, str | None]:
    if path.is_symlink():
        return False, f"reserved CoreML vocoder path must not be a symlink: {path.name}"
    if path.exists():
        if not path.is_dir():
            return False, f"reserved CoreML vocoder path must be a directory: {path.name}"
        return True, None
    return False, None


def detect_vocoder_256_layout(bundle_dir: Path) -> tuple[str | None, list[str]]:
    """Detect active `vocoder_256` layout (`two_shard` or `monolithic`), rejecting ambiguity/symlinks/files."""
    errors: list[str] = []
    p_mono = bundle_dir / VOCODER_256_MONO_DIR
    p_front = bundle_dir / VOCODER_256_FRONT_DIR
    p_tail = bundle_dir / VOCODER_256_TAIL_DIR
    p_128 = bundle_dir / "vocoder_128.mlmodelc"

    has_mono, err_mono = _check_reserved_vocoder_dir(p_mono)
    has_front, err_front = _check_reserved_vocoder_dir(p_front)
    has_tail, err_tail = _check_reserved_vocoder_dir(p_tail)
    _has_128, err_128 = _check_reserved_vocoder_dir(p_128)
    for err in (err_mono, err_front, err_tail, err_128):
        if err is not None:
            errors.append(err)
    if errors:
        return None, errors

    if has_mono and (has_front or has_tail):
        return None, [
            f"ambiguous vocoder_256 layout: both {VOCODER_256_MONO_DIR} and two-shard _a/_b exist"
        ]
    if has_front != has_tail:
        present = VOCODER_256_FRONT_DIR if has_front else VOCODER_256_TAIL_DIR
        return None, [
            f"incomplete two-shard vocoder_256: found only {present} (need both {VOCODER_256_FRONT_DIR} and {VOCODER_256_TAIL_DIR})"
        ]
    if has_front and has_tail:
        return "two_shard", []
    if has_mono:
        return "monolithic", []
    return None, [
        f"missing CoreML vocoder ({VOCODER_256_FRONT_DIR}+{VOCODER_256_TAIL_DIR} or {VOCODER_256_MONO_DIR})"
    ]


def active_core_ane_subgraphs(bundle_dir: Path) -> tuple[tuple[str, ...], int]:
    """Return `(active_model_names, max_e5rt_bundles)` for the bundle layout on disk."""
    layout, _ = detect_vocoder_256_layout(bundle_dir)
    if layout == "two_shard":
        return (*CORE_NON_VOCODER_SUBGRAPHS, *SLOT16_VOCODER_TWO_SHARD), MAX_E5RT_BUNDLES_STEADY_TWO_SHARD_VOCODER
    return SLOT16_CORE_ANE_SUBGRAPHS, MAX_E5RT_BUNDLES_STEADY


def parse_vocoder_tail_strip_steps_from_mil(tail_mlc: Path) -> int | None:
    """Parse `T` strictly from `func main<...>(tensor<fp16, [1, 512, T, 32]> <name>)` in `model.mil`."""
    mil_path = tail_mlc / "model.mil"
    if not mil_path.exists() and not mil_path.is_symlink():
        return None
    if mil_path.is_symlink() or not mil_path.is_file():
        raise ValueError(f"vocoder_256_b model.mil must be a regular non-symlink file: {mil_path}")
    size = mil_path.stat().st_size
    if size == 0 or size > MAX_VOCODER_TAIL_MIL_BYTES:
        raise ValueError(f"vocoder_256_b model.mil size {size} out of bounds (1..={MAX_VOCODER_TAIL_MIL_BYTES})")
    text = mil_path.read_text(encoding="utf-8")
    matches = list(_MIL_FUNC_MAIN_RE.finditer(text))
    if not matches:
        raise ValueError("vocoder_256_b model.mil missing `func main`")
    if len(matches) > 1:
        raise ValueError("vocoder_256_b model.mil contains multiple `func main` declarations")
    lp_end = matches[0].end()
    body_idx = text.find("{", lp_end)
    if body_idx < 0:
        raise ValueError("vocoder_256_b model.mil `func main` missing `{`")
    depth = 1
    rp = -1
    for i in range(lp_end, body_idx):
        ch = text[i]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                rp = i
                break
    if rp < 0:
        raise ValueError("vocoder_256_b model.mil `func main` missing matching `)`")
    compact = "".join(text[lp_end:rp].split())
    if not compact.startswith("tensor<"):
        raise ValueError("vocoder_256_b model.mil `func main` must start with `tensor<fp16, [1, 512, T, 32]>`")
    end_idx = compact.find(">")
    if end_idx < 0:
        raise ValueError("vocoder_256_b model.mil unclosed `tensor<`")
    spec = compact[len("tensor<") : end_idx]
    param_name = compact[end_idx + 1 :]
    if param_name != "feat":
        raise ValueError(
            f"vocoder_256_b model.mil `func main` input parameter must be named `feat`, found `{param_name}`"
        )
    if "," not in spec:
        raise ValueError(f"vocoder_256_b model.mil malformed tensor spec `{spec}`")
    dtype_s, shape_s = spec.split(",", 1)
    if dtype_s != "fp16":
        raise ValueError(f"vocoder_256_b model.mil input dtype must be fp16, got `{dtype_s}`")
    if not (shape_s.startswith("[") and shape_s.endswith("]")):
        raise ValueError(f"vocoder_256_b model.mil malformed input shape `{shape_s}`")
    dims = [int(tok) for tok in shape_s[1:-1].split(",")]
    if len(dims) != 4 or dims[0] != 1 or dims[1] != 512 or dims[3] != 32 or dims[2] <= 0:
        raise ValueError(f"vocoder_256_b model.mil input shape must be [1, 512, T, 32], got {dims}")
    return dims[2]


def _find_matching_delim(text: str, open_idx: int, open_ch: str, close_ch: str) -> int:
    depth = 0
    in_str = False
    escape = False
    for i in range(open_idx, len(text)):
        ch = text[i]
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return i
    return -1


def _extract_balanced_parens(text: str, open_idx: int) -> tuple[str, int] | None:
    if open_idx < 0 or open_idx >= len(text) or text[open_idx] != "(":
        return None
    close_idx = _find_matching_delim(text, open_idx, "(", ")")
    if close_idx < 0:
        return None
    return text[open_idx + 1 : close_idx], close_idx


def _mask_mil_string_literals(text: str) -> str:
    """Replace contents of double-quoted MIL string literals with spaces, preserving quotes & newlines."""
    if '"' not in text:
        return text
    n = len(text)
    out: list[str] = []
    pos = 0
    while pos < n:
        q_start = text.find('"', pos)
        if q_start < 0:
            out.append(text[pos:])
            break
        out.append(text[pos : q_start + 1])
        i = q_start + 1
        while i < n:
            ch = text[i]
            if ch == "\\":
                if i + 1 < n:
                    out.append(" ")
                    out.append("\n" if text[i + 1] == "\n" else " ")
                    i += 2
                else:
                    out.append(" ")
                    i += 1
            elif ch == '"':
                out.append('"')
                i += 1
                break
            elif ch == "\n":
                out.append("\n")
                i += 1
            else:
                next_q = text.find('"', i)
                next_b = text.find("\\", i)
                next_nl = text.find("\n", i)
                candidates = [p for p in (next_q, next_b, next_nl) if p >= 0]
                end = min(candidates) if candidates else n
                out.append(" " * (end - i))
                i = end
        pos = i
    return "".join(out)


def _iter_mil_functions(masked_text: str) -> list[tuple[str, str]]:
    funcs: list[tuple[str, str]] = []
    pos = 0
    while True:
        match = _MIL_FUNC_HEADER_RE.search(masked_text, pos)
        if match is None:
            break
        fn_name = match.group(1)
        extracted_params = _extract_balanced_parens(masked_text, match.end() - 1)
        if extracted_params is None:
            break
        _, rp_idx = extracted_params
        brace_idx = masked_text.find("{", rp_idx + 1)
        if brace_idx < 0:
            break
        end_idx = _find_matching_delim(masked_text, brace_idx, "{", "}")
        if end_idx < 0:
            break
        funcs.append((fn_name, masked_text[brace_idx + 1 : end_idx]))
        pos = end_idx + 1
    return funcs


def _lint_bug10_transposes(model_name: str, masked_text: str) -> list[str]:
    errs: list[str] = []
    for fn_name, fn_body in _iter_mil_functions(masked_text):
        perm_consts: dict[str, tuple[int, int, int]] = {}
        for cm in _MIL_PERM_CONST_RE.finditer(fn_body):
            perm_consts[cm.group(1)] = (int(cm.group(2)), int(cm.group(3)), int(cm.group(4)))
        for tm in _MIL_TRANSPOSE_3D_RE.finditer(fn_body):
            shape = (int(tm.group(1)), int(tm.group(2)), int(tm.group(3)))
            out_name = tm.group(4)
            extracted_args = _extract_balanced_parens(fn_body, tm.end() - 1)
            if extracted_args is None:
                continue
            args_s, _ = extracted_args
            raw_perm: tuple[int, int, int] | None = None
            im = _MIL_PERM_INLINE_RE.search(args_s)
            if im is not None:
                raw_perm = (int(im.group(1)), int(im.group(2)), int(im.group(3)))
            else:
                am = _MIL_PERM_ARG_RE.search(args_s)
                if am is not None:
                    raw_perm = perm_consts.get(am.group(1))
            if is_bug10_equal_dim_3d_transpose(shape, raw_perm):
                errs.append(
                    f"{model_name}: function `{fn_name}` model.mil contains banned Bug #10 rank-3 equal-dim "
                    f"`transpose` `{out_name}` (shape={list(shape)}, perm={list(raw_perm or ())})"
                )
    return errs


def _lint_mlmodelc_mil(mlc_path: Path, *, check_rank5: bool = True) -> list[str]:
    mil_path = mlc_path / "model.mil"
    if not mil_path.exists() and not mil_path.is_symlink():
        return []
    if mil_path.is_symlink() or not mil_path.is_file():
        return [f"{mlc_path.name}: model.mil must be a regular non-symlink file"]
    size = mil_path.stat().st_size
    if size == 0 or size > MAX_VOCODER_MIL_LINT_BYTES:
        return [f"{mlc_path.name}: model.mil size {size} out of bounds"]
    masked = _mask_mil_string_literals(mil_path.read_text(encoding="utf-8"))
    errs: list[str] = []
    if "depth_to_space(" in masked:
        errs.append(f"{mlc_path.name}: model.mil contains banned `depth_to_space` op (Apple ANE Bug #9)")
    if check_rank5:
        for match in _MIL_TENSOR_SHAPE_RE.finditer(masked):
            shape_s = match.group(1).strip()
            if not shape_s:
                continue
            dims = [d.strip() for d in shape_s.split(",") if d.strip()]
            if len(dims) >= 5:
                errs.append(
                    f"{mlc_path.name}: model.mil contains banned rank-{len(dims)} tensor [{shape_s}] (must be pure 4D)"
                )
                break
    errs.extend(_lint_bug10_transposes(mlc_path.name, masked))
    return errs


def _allowed_warmup_functions(model_name: str) -> frozenset[str] | None:
    """Return allowed non-null function names for a multi-fn model, or `None` for single-fn models."""
    if model_name in {f"music{i}.mlmodelc" for i in range(6)}:
        return frozenset({"verify_8", "decode_1", "prefill_16"})
    if model_name == "head_raw.mlmodelc":
        return frozenset({"n1", "n8"})
    if model_name == "dspark_append.mlmodelc":
        return frozenset({"n1", "n4", "n16"})
    return None


def _validate_manifest_vocoder_and_warmup(
    manifest: dict[str, Any],
    bundle_dir: Path,
    disk_layout: str | None,
) -> list[str]:
    errors: list[str] = []
    man_steps: int | None = None
    man_halo: int | None = None
    if "coreml_vocoder_256" in manifest:
        voc_meta = manifest["coreml_vocoder_256"]
        if not isinstance(voc_meta, dict):
            errors.append("manifest coreml_vocoder_256 must be an object")
        else:
            mode = voc_meta.get("mode")
            if mode == "two_shard":
                if voc_meta.get("front") != VOCODER_256_FRONT_DIR:
                    errors.append(
                        f"manifest coreml_vocoder_256.front must be {VOCODER_256_FRONT_DIR!r}"
                    )
                if voc_meta.get("tail") != VOCODER_256_TAIL_DIR:
                    errors.append(
                        f"manifest coreml_vocoder_256.tail must be {VOCODER_256_TAIL_DIR!r}"
                    )
                steps = voc_meta.get("strip_steps")
                halo = voc_meta.get("strip_halo")
                if type(steps) is not int or steps <= 0 or steps > VOCODER_TOTAL_STEPS_256:
                    errors.append(
                        f"manifest coreml_vocoder_256.strip_steps invalid: {steps!r}"
                    )
                else:
                    man_steps = steps
                if type(halo) is not int or halo < MIN_VOCODER_STRIP_HALO:
                    errors.append(
                        f"manifest coreml_vocoder_256.strip_halo must be int >= {MIN_VOCODER_STRIP_HALO}, got {halo!r}"
                    )
                else:
                    man_halo = halo
                    if man_steps is not None and man_steps <= 2 * halo:
                        errors.append(
                            f"manifest coreml_vocoder_256.strip_steps={man_steps} must be > 2 * strip_halo ({2 * halo})"
                        )
                if disk_layout != "two_shard":
                    errors.append(
                        f"manifest coreml_vocoder_256.mode='two_shard' disagrees with disk layout {disk_layout!r}"
                    )
            elif mode == "monolithic":
                model = voc_meta.get("model")
                if model is not None and model != VOCODER_256_MONO_DIR:
                    errors.append(
                        f"manifest coreml_vocoder_256.model must be {VOCODER_256_MONO_DIR!r}"
                    )
                if disk_layout != "monolithic":
                    errors.append(
                        f"manifest coreml_vocoder_256.mode='monolithic' disagrees with disk layout {disk_layout!r}"
                    )
            else:
                errors.append(f"manifest coreml_vocoder_256.mode invalid: {mode!r}")

    if disk_layout == "two_shard":
        p_front = bundle_dir / VOCODER_256_FRONT_DIR
        p_tail = bundle_dir / VOCODER_256_TAIL_DIR
        errors.extend(_lint_mlmodelc_mil(p_front))
        errors.extend(_lint_mlmodelc_mil(p_tail))
        mil_steps: int | None = None
        mil_ok = True
        try:
            mil_steps = parse_vocoder_tail_strip_steps_from_mil(p_tail)
        except ValueError as exc:
            mil_ok = False
            errors.append(str(exc))
        if mil_ok:
            if man_steps is not None and mil_steps is not None and man_steps != mil_steps:
                errors.append(
                    f"vocoder_256_b strip_steps mismatch: manifest={man_steps} vs model.mil={mil_steps}"
                )
            eff_steps = man_steps if man_steps is not None else mil_steps
            eff_halo = man_halo if man_halo is not None else DEFAULT_VOCODER_STRIP_HALO
            if eff_steps is None:
                errors.append(
                    "two-shard vocoder_256 requires strip_steps from accel_bundle_manifest.json (`coreml_vocoder_256`) or vocoder_256_b.mlmodelc/model.mil"
                )
            else:
                try:
                    build_vocoder_strip_plan(
                        strip_steps=eff_steps,
                        strip_halo=eff_halo,
                        total_steps=VOCODER_TOTAL_STEPS_256,
                    )
                except ValueError as exc:
                    errors.append(f"invalid two-shard vocoder strip geometry: {exc}")

    if "coreml_warmup_models" in manifest:
        warmup = manifest["coreml_warmup_models"]
        if not isinstance(warmup, list) or not warmup or len(warmup) > MAX_WARMUP_MODELS:
            errors.append(
                f"manifest coreml_warmup_models must be a list with 1..={MAX_WARMUP_MODELS} entries"
            )
        else:
            active_set = {f"{name}.mlmodelc" for name in CORE_NON_VOCODER_SUBGRAPHS}
            if disk_layout == "two_shard":
                active_set.update({VOCODER_256_FRONT_DIR, VOCODER_256_TAIL_DIR})
            elif disk_layout == "monolithic":
                active_set.add(VOCODER_256_MONO_DIR)
            seen: set[tuple[str, str | None]] = set()
            for idx, entry in enumerate(warmup):
                if not isinstance(entry, dict):
                    errors.append(f"manifest coreml_warmup_models[{idx}] must be an object")
                    continue
                model = entry.get("model")
                if (
                    not isinstance(model, str)
                    or model.startswith(".")
                    or ".." in model
                    or not _SAFE_MODEL_NAME_RE.match(model)
                ):
                    errors.append(
                        f"manifest coreml_warmup_models[{idx}].model invalid: {model!r}"
                    )
                    continue
                fn = entry.get("function")
                if fn is not None and (
                    not isinstance(fn, str)
                    or len(fn) > 64
                    or fn.startswith(".")
                    or ".." in fn
                    or not _SAFE_FN_ID_RE.match(fn)
                ):
                    errors.append(
                        f"manifest coreml_warmup_models[{idx}].function invalid: {fn!r}"
                    )
                    continue
                key = (model, fn)
                if key in seen:
                    errors.append(
                        f"manifest coreml_warmup_models[{idx}] duplicates model={model!r} function={fn!r}"
                    )
                else:
                    seen.add(key)
                if model not in active_set:
                    errors.append(
                        f"manifest coreml_warmup_models[{idx}].model {model!r} is not an active .mlmodelc in this bundle"
                    )
                    continue
                allowed_fns = _allowed_warmup_functions(model)
                if allowed_fns is None:
                    if fn not in (None, "main"):
                        errors.append(
                            f"manifest coreml_warmup_models[{idx}].function {fn!r} invalid for single-function model {model!r}"
                        )
                elif fn is not None and fn not in allowed_fns:
                    errors.append(
                        f"manifest coreml_warmup_models[{idx}].function {fn!r} not in allowed set {sorted(allowed_fns)} for {model!r}"
                    )

    return errors


def validate_16slot_bundle_static(bundle_dir: Path) -> list[str]:
    """Validate a 16-slot CoreML bundle directory strictly read-only.

    Returns a list of error strings (empty list means PASS).
    """
    errors: list[str] = []
    if bundle_dir.is_symlink() or not bundle_dir.is_dir():
        return [f"bundle_dir must be a real non-symlink directory: {bundle_dir}"]

    manifest_path = bundle_dir / "accel_bundle_manifest.json"
    if manifest_path.is_symlink() or not manifest_path.is_file():
        return [f"missing or symlinked accel_bundle_manifest.json in {bundle_dir}"]
    man_size = manifest_path.stat().st_size
    if man_size == 0 or man_size > MAX_BUNDLE_MANIFEST_BYTES:
        return [f"accel_bundle_manifest.json size {man_size} out of bounds (1..={MAX_BUNDLE_MANIFEST_BYTES})"]

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        return [f"malformed accel_bundle_manifest.json: {exc}"]

    if not isinstance(manifest, dict):
        return ["accel_bundle_manifest.json root must be an object"]
    if manifest.get("backend_id") != "coreml" or manifest.get("target_tag") != "coreml:ane":
        errors.append(
            f"expected backend_id='coreml' and target_tag='coreml:ane', got "
            f"backend_id={manifest.get('backend_id')!r}, target_tag={manifest.get('target_tag')!r}"
        )
    if isinstance(manifest.get("compile_options"), dict) and "htp_arch" in manifest["compile_options"]:
        errors.append("coreml bundle must not specify compile_options.htp_arch")

    model_fp = manifest.get("model_fp")
    try:
        if not isinstance(model_fp, str):
            raise ValueError("missing model_fp")
        validate_model_fp_hex(model_fp)
    except ValueError as exc:
        errors.append(str(exc))
        model_fp = None

    ace = manifest.get("ace_bundle")
    if not isinstance(ace, dict):
        errors.append("missing ace_bundle object in manifest")
    else:
        if ace.get("varlen") is not True:
            errors.append("ace_bundle.varlen must be true")
        if not isinstance(ace.get("dspark"), dict):
            errors.append("16-slot bundle requires ace_bundle.dspark metadata")
        else:
            required_int_fields = (
                "capacity",
                "frames",
                "prefill",
                "prompt_max",
                "lyrics_max",
                "text_budget",
                "dit_seq",
            )
            missing_or_bad = [
                k
                for k in required_int_fields
                if k not in ace or not isinstance(ace[k], int) or isinstance(ace[k], bool)
            ]
            if missing_or_bad:
                errors.append(
                    f"ace_bundle missing or non-integer required field(s): {missing_or_bad}"
                )
            else:
                dspark = ace["dspark"]
                append_seqs = dspark.get("append_seqs", [dspark.get("append_seq", 1)])
                try:
                    validate_bundle_dims(
                        capacity=ace["capacity"],
                        frames=ace["frames"],
                        prefill=ace["prefill"],
                        prompt_max=ace["prompt_max"],
                        lyrics_max=ace["lyrics_max"],
                        text_budget=ace["text_budget"],
                        dit_seq=ace["dit_seq"],
                        append_seqs=append_seqs,
                    )
                except ValueError as exc:
                    errors.append(f"invalid ace_bundle dims: {exc}")

    # Verify cpu_stages.qtts presence, non-symlink regular file, and header fingerprint binding.
    cpu_qtts = bundle_dir / CPU_STAGES_FILENAME
    if cpu_qtts.is_symlink() or not cpu_qtts.is_file():
        errors.append(f"missing or symlinked {CPU_STAGES_FILENAME}")
    elif cpu_qtts.stat().st_size == 0:
        errors.append(f"{CPU_STAGES_FILENAME} is empty")
    elif model_fp is not None:
        try:
            hdr = read_qtts_header(cpu_qtts, verify_crc=True)
            if hdr["model_fp_hex"].lower() != model_fp:
                errors.append(
                    f"{CPU_STAGES_FILENAME} header fingerprint {hdr['model_fp_hex']} != manifest {model_fp}"
                )
            meta_fp = (hdr["metadata"].get("model_config") or {}).get("model_fp")
            if meta_fp is not None and meta_fp != model_fp:
                errors.append(
                    f"{CPU_STAGES_FILENAME} metadata model_fp {meta_fp!r} != manifest {model_fp}"
                )
        except Exception as exc:  # noqa: BLE001
            errors.append(f"invalid {CPU_STAGES_FILENAME}: {exc}")

    # Verify logical subgraph audits exist, are bounded <= 64 KiB, and parse as JSON objects.
    # Slim 16-slot hybrid DSpark bundles may omit duplicate `head` and rely on `head_raw`.
    expected_logical = (set(BASE_LOGICAL_SUBGRAPHS) | set(DSPARK_LOGICAL_SUBGRAPHS)) - {"head"}
    declared = manifest.get("subgraphs")
    if isinstance(declared, list):
        declared_set = set(declared)
    elif isinstance(declared, dict):
        declared_set = set(declared.keys())
    else:
        declared_set = set()
        errors.append("manifest subgraphs must be a list or object")

    missing_declared = sorted(expected_logical - declared_set)
    if missing_declared:
        errors.append(f"manifest missing required logical subgraphs: {missing_declared}")

    has_head = "head" in declared_set
    required_audits = set(expected_logical) | ({"head"} if has_head else set())
    for sg_id in sorted(required_audits):
        audit_path = bundle_dir / f"{sg_id}.audit.json"
        if audit_path.is_symlink() or not audit_path.is_file():
            errors.append(f"missing or symlinked audit JSON: {audit_path.name}")
            continue
        size = audit_path.stat().st_size
        if size == 0 or size > MAX_AUDIT_JSON_BYTES:
            errors.append(f"audit JSON size {size} out of bounds (1..={MAX_AUDIT_JSON_BYTES}): {audit_path.name}")
            continue
        try:
            doc = json.loads(audit_path.read_text(encoding="utf-8"))
            if not isinstance(doc, dict):
                errors.append(f"audit JSON must be an object: {audit_path.name}")
        except Exception as exc:  # noqa: BLE001
            errors.append(f"malformed audit JSON {audit_path.name}: {exc}")

    # Validate all non-vocoder core ANE .mlmodelc dirs + optional head.mlmodelc + active vocoder_256 layout.
    voc_layout, voc_errs = detect_vocoder_256_layout(bundle_dir)
    errors.extend(voc_errs)
    required_core = tuple(CORE_NON_VOCODER_SUBGRAPHS) + (tuple(SLOT16_LAZY_FALLBACK_SUBGRAPHS) if has_head else ())
    for name in required_core:
        mlc = bundle_dir / f"{name}.mlmodelc"
        errors.extend(validate_mlmodelc_tree(mlc))
        errors.extend(_lint_mlmodelc_mil(mlc, check_rank5=False))
    if not has_head:
        for entry in sorted(bundle_dir.iterdir(), key=lambda p: p.name):
            low = entry.name.lower()
            if (
                low in ("head.mlmodelc", "head.audit.json")
                or (
                    low.startswith("head_")
                    and low != "head_raw.mlmodelc"
                    and low.endswith(".mlmodelc")
                )
            ):
                errors.append(f"undeclared stray artifact when `head` is omitted: {entry.name}")
    if voc_layout == "two_shard":
        for name in SLOT16_VOCODER_TWO_SHARD:
            errors.extend(validate_mlmodelc_tree(bundle_dir / f"{name}.mlmodelc"))
    elif voc_layout == "monolithic":
        mono_mlc = bundle_dir / VOCODER_256_MONO_DIR
        errors.extend(validate_mlmodelc_tree(mono_mlc))
        errors.extend(_lint_mlmodelc_mil(mono_mlc, check_rank5=False))
    errors.extend(_validate_manifest_vocoder_and_warmup(manifest, bundle_dir, voc_layout))

    # Check illegal/unexpected physical sub-shards.
    errors.extend(_check_illegal_subshards(bundle_dir))

    # Forbid single-shard dit{0,1,2}.mlmodelc in 16-slot safe-envelope mode.
    for dit_id in SLOT16_CHAINED_DIT_SUBGRAPHS:
        single = bundle_dir / f"{dit_id}.mlmodelc"
        if single.exists() or single.is_symlink():
            errors.append(f"forbidden single-shard DiT model (must use _a/_b): {single.name}")

    # Forbid vocoder_128 and all 8 CPU-hosted .mlmodelc models.
    for bad in SLOT16_FORBIDDEN_SUBGRAPHS:
        p = bundle_dir / f"{bad}.mlmodelc"
        if p.exists() or p.is_symlink():
            errors.append(f"forbidden .mlmodelc in 16-slot bundle: {p.name}")

    # Validate dspark_markov.bin when declared (optional in slim v2 bundles when embedded in .qtts).
    dspark_cfg = ace.get("dspark") if isinstance(ace, dict) else None
    markov_asset = dspark_cfg.get("markov_asset") if isinstance(dspark_cfg, dict) else None
    allowed_bins: set[str] = set()
    if markov_asset is not None:
        if (
            not isinstance(markov_asset, str)
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", markov_asset)
            or ".." in markov_asset
            or not markov_asset.lower().endswith(".bin")
        ):
            errors.append(f"invalid dspark.markov_asset filename: {markov_asset!r}")
        else:
            allowed_bins.add(markov_asset)
            mk = bundle_dir / markov_asset
            if mk.is_symlink() or not mk.is_file() or mk.stat().st_size == 0:
                errors.append(f"missing, symlinked, or empty {mk.name}")
    else:
        allowed_bins.add("dspark_markov.bin")
        mk = bundle_dir / "dspark_markov.bin"
        if mk.exists() or mk.is_symlink():
            if mk.is_symlink() or not mk.is_file() or mk.stat().st_size == 0:
                errors.append(f"symlinked or empty {mk.name}")
    for entry in sorted(bundle_dir.iterdir(), key=lambda p: p.name):
        if entry.name.lower().endswith(".bin") and entry.name not in allowed_bins:
            errors.append(f"undeclared stray .bin artifact in 16-slot bundle: {entry.name}")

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


def _build_audit_cmd(audit_bin: Path, mlc: Path, function_name: str | None) -> list[str]:
    cmd = [str(audit_bin), "bench-json", str(mlc), "--compute-units", "cpu_and_ne"]
    if function_name is not None:
        cmd.extend(["--function", function_name])
    return cmd


def _validate_audit_row(
    name: str,
    row: Any,
    *,
    expected_fn: str | None,
    min_ane_pct: float,
    max_warm_ms: float,
    max_warm_mem_mib: float,
    min_cos: float,
) -> list[str]:
    errs: list[str] = []
    if not isinstance(row, dict):
        return [f"{name}: audit JSON must be an object"]

    got_cu = row.get("compute_units")
    if got_cu != "cpu_and_ne":
        errs.append(f"{name}: compute_units={got_cu!r} != 'cpu_and_ne'")

    got_fn = row.get("function")
    if expected_fn is not None:
        if got_fn != expected_fn:
            errs.append(f"{name}: function={got_fn!r} != expected {expected_fn!r}")
    elif got_fn not in (None, "main"):
        errs.append(f"{name}: unexpected function={got_fn!r} for single-function model")

    for metric in ("ane_pct", "warm_load_ms", "warm_mem_mib"):
        val = row.get(metric)
        if not _is_finite_number(val):
            errs.append(f"{name}: metric `{metric}` missing or non-finite ({val!r})")

    if _is_finite_number(row.get("ane_pct")) and float(row["ane_pct"]) < min_ane_pct:
        errs.append(f"{name}: ane_pct={float(row['ane_pct']):.1f}% < {min_ane_pct:.1f}%")
    if _is_finite_number(row.get("warm_load_ms")) and float(row["warm_load_ms"]) > max_warm_ms:
        errs.append(f"{name}: warm_load_ms={float(row['warm_load_ms']):.1f} > {max_warm_ms:.1f}")
    if _is_finite_number(row.get("warm_mem_mib")) and float(row["warm_mem_mib"]) > max_warm_mem_mib:
        errs.append(f"{name}: warm_mem_mib={float(row['warm_mem_mib']):.1f} > {max_warm_mem_mib:.1f}")

    if "cos" in row:
        cos_val = row.get("cos")
        if not _is_finite_number(cos_val):
            errs.append(f"{name}: metric `cos` non-finite ({cos_val!r})")
        elif float(cos_val) < min_cos:
            errs.append(f"{name}: cos={float(cos_val):.6f} < {min_cos:.6f}")

    return errs


def _validate_parity_json(
    parity_path: Path,
    min_cos: float,
    required_targets: tuple[str, ...] = SLOT16_CORE_ANE_SUBGRAPHS,
) -> tuple[dict[str, float], list[str]]:
    errs: list[str] = []
    values: dict[str, float] = {}
    if parity_path.is_symlink() or not parity_path.is_file():
        return values, [f"missing or symlinked parity JSON: {parity_path}"]
    try:
        doc = json.loads(parity_path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        return values, [f"malformed parity JSON {parity_path}: {exc}"]
    if not isinstance(doc, dict) or not doc:
        return values, ["parity JSON must be a non-empty object mapping name -> {cos} or float"]
    for name, entry in doc.items():
        cos_val = entry.get("cos") if isinstance(entry, dict) else entry
        if not _is_finite_number(cos_val):
            errs.append(f"parity[{name}]: non-finite cos ({cos_val!r})")
            continue
        fval = float(cos_val)
        values[name] = fval
        if fval < min_cos:
            errs.append(f"parity[{name}]: cos={fval:.6f} < {min_cos:.6f}")

    missing_targets = sorted(set(required_targets) - set(doc.keys()))
    if missing_targets:
        errs.append(f"parity JSON missing required core ANE target(s): {missing_targets}")
    return values, errs


def run_runtime_audit(
    bundle_dir: Path,
    audit_bin: Path,
    *,
    e5rt_cache_dir: Path | None = None,
    parity_json: Path | None = None,
    require_parity: bool = False,
    min_ane_pct: float = MIN_ANE_COVERAGE_PCT,
    max_warm_ms: float = MAX_WARM_LOAD_MS,
    max_warm_mem_mib: float = MAX_WARM_MEM_MIB,
    min_cos: float = MIN_COS_SIMILARITY,
    max_e5rt_delta: int | None = None,
) -> dict[str, Any]:
    """Run two-round macOS `coreml_audit` per core ANE model with strict eviction & parity gates."""
    active_models, default_max_delta = active_core_ane_subgraphs(bundle_dir)
    if max_e5rt_delta is None:
        max_e5rt_delta = default_max_delta
    failures: list[str] = []
    before_set: set[str] | None = None
    if e5rt_cache_dir is not None:
        if e5rt_cache_dir.is_symlink() or not e5rt_cache_dir.is_dir():
            return {
                "models": {},
                "e5rt_bundle_delta": None,
                "e5rt_evicted": [],
                "parity": {},
                "parity_verified": False,
                "failures": [f"e5rt cache dir does not exist or is not a real directory: {e5rt_cache_dir}"],
            }
        before_set = _list_e5rt_bundles(e5rt_cache_dir)

    round1_results: dict[str, Any] = {}
    round2_results: dict[str, Any] = {}

    def _run_round(target: dict[str, Any], label: str, *, enforce_metrics: bool) -> None:
        for name in active_models:
            mlc = bundle_dir / f"{name}.mlmodelc"
            expected_fn = STEADY_AUDIT_FUNCTIONS[name]
            cmd = _build_audit_cmd(audit_bin, mlc, expected_fn)
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                failures.append(f"{name} ({label}): audit_bin exited {proc.returncode}: {proc.stderr.strip()}")
                continue
            try:
                row = json.loads(proc.stdout)
            except json.JSONDecodeError as exc:
                failures.append(f"{name} ({label}): invalid audit JSON output: {exc}")
                continue
            target[name] = row
            if enforce_metrics:
                failures.extend(
                    _validate_audit_row(
                        name,
                        row,
                        expected_fn=expected_fn,
                        min_ane_pct=min_ane_pct,
                        max_warm_ms=max_warm_ms,
                        max_warm_mem_mib=max_warm_mem_mib,
                        min_cos=min_cos,
                    )
                )

    _run_round(round1_results, "round1", enforce_metrics=False)
    after_round1_set = _list_e5rt_bundles(e5rt_cache_dir)
    _run_round(round2_results, "round2", enforce_metrics=True)
    after_round2_set = _list_e5rt_bundles(e5rt_cache_dir)

    e5rt_delta: int | None = None
    e5rt_evicted: list[str] = []
    if before_set is not None and after_round1_set is not None and after_round2_set is not None:
        observed = after_round1_set | after_round2_set
        if not observed:
            failures.append(
                f"e5bundlecache snapshot observed zero .bundle entries in {e5rt_cache_dir}; cannot verify zero eviction"
            )
        evicted = after_round1_set - after_round2_set
        e5rt_evicted = sorted(evicted)
        if evicted:
            failures.append(
                f"e5bundlecache LRU eviction detected between round1 and round2: {len(evicted)} evicted ({e5rt_evicted[:5]})"
            )
        new_bundles = observed - before_set
        e5rt_delta = len(new_bundles)
        if e5rt_delta > max_e5rt_delta:
            failures.append(f"e5bundlecache new bundle count={e5rt_delta} > ceiling {max_e5rt_delta}")

    parity_values: dict[str, float] = {}
    if parity_json is not None:
        parity_values, p_errs = _validate_parity_json(parity_json, min_cos, active_models)
        failures.extend(p_errs)

    missing_inline_cos = [
        name
        for name in active_models
        if not (
            name in round2_results
            and isinstance(round2_results[name], dict)
            and _is_finite_number(round2_results[name].get("cos"))
            and float(round2_results[name]["cos"]) >= min_cos
        )
    ]
    missing_file_cos = [
        name
        for name in active_models
        if not (name in parity_values and parity_values[name] >= min_cos)
    ]
    parity_verified = (len(missing_inline_cos) == 0) or (len(missing_file_cos) == 0)
    if require_parity and not parity_verified:
        failures.append(
            f"parity verification required but missing finite cos >= {min_cos} for: "
            f"{sorted(set(missing_inline_cos) & set(missing_file_cos))}"
        )

    return {
        "models": round2_results,
        "e5rt_bundle_delta": e5rt_delta,
        "e5rt_evicted": e5rt_evicted,
        "parity": parity_values,
        "parity_verified": parity_verified,
        "failures": failures,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle_dir", type=Path, help="16-slot CoreML bundle directory")
    parser.add_argument("--audit-bin", type=Path, default=None, help="Optional macOS coreml_audit binary")
    parser.add_argument(
        "--e5rt-cache-dir",
        "--cache-dir",
        dest="e5rt_cache_dir",
        type=Path,
        default=None,
        help="Optional app com.apple.e5rt.e5bundlecache directory to measure bundle delta & evictions",
    )
    parser.add_argument(
        "--parity-json",
        type=Path,
        default=None,
        help="Optional JSON mapping all 16 core ANE model names to FP32 cosine similarities (asserts cos >= 0.995)",
    )
    parser.add_argument(
        "--require-parity",
        action="store_true",
        help="Fail if any of the 16 core ANE models lacks verified finite cos >= 0.995",
    )
    parser.add_argument("--report-out", type=Path, default=None, help="Optional JSON report output path")
    args = parser.parse_args(argv)
    if args.e5rt_cache_dir is not None and args.audit_bin is None:
        parser.error("--cache-dir / --e5rt-cache-dir requires --audit-bin (cannot verify cache eviction without two-round audit)")

    static_errors = validate_16slot_bundle_static(args.bundle_dir)
    report: dict[str, Any] = {
        "bundle_dir": str(args.bundle_dir),
        "static_ok": len(static_errors) == 0,
        "static_errors": static_errors,
    }

    runtime_ok = True
    parity_ok = True
    if not static_errors and args.audit_bin is not None:
        rt = run_runtime_audit(
            args.bundle_dir,
            args.audit_bin,
            e5rt_cache_dir=args.e5rt_cache_dir,
            parity_json=args.parity_json,
            require_parity=args.require_parity,
        )
        report["runtime"] = rt
        report["parity_verified"] = rt["parity_verified"]
        runtime_ok = len(rt["failures"]) == 0
    elif args.parity_json is not None:
        # Standalone --parity-json verification even when --audit-bin is not provided.
        active_models, _ = active_core_ane_subgraphs(args.bundle_dir)
        parity_values, p_errs = _validate_parity_json(
            args.parity_json, MIN_COS_SIMILARITY, active_models
        )
        report["parity"] = parity_values
        report["parity_errors"] = p_errs
        report["parity_verified"] = len(p_errs) == 0
        parity_ok = len(p_errs) == 0
    else:
        report["parity_verified"] = False
        if args.require_parity:
            report["parity_errors"] = ["--require-parity requires --parity-json or --audit-bin reporting cos"]
            parity_ok = False

    report["ok"] = report["static_ok"] and runtime_ok and parity_ok
    text = json.dumps(report, indent=2) + "\n"
    if args.report_out is not None:
        args.report_out.parent.mkdir(parents=True, exist_ok=True)
        args.report_out.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
