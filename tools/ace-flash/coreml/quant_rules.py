"""Apple Silicon ANE 8 iron rules, safe-envelope validator, MIL linter, and 16-slot recipes.

Pure Python + numpy (zero `coremltools` or `torch` dependency) so all rules and
static checks run directly in Linux CI.

Empirical rules verified on Apple M3 Pro (`h15g`) and M4 Pro (`h16s`):
  1. 4D `[1, C, 1, N]` + `1x1 Conv2d` for all linear projections (2D `nn.Linear` falls back to CPU).
  2. Uniform FP16 I/O on every ANE subgraph (mixed FP32/FP16 I/O triggers 0% ANE fallback).
  3. ANE-safe ops: static `index_select` (no 4D `reverse`/`flip`), `maximum(x, -x)` (no `abs()`),
     finite `clamp` bounds (no unbounded `clip`), explicit `valid_mask` on GDN `q`/`k`.
  4. Per-channel/LUT quantization + dead-zero-row epsilon `1e-4` (avoids FP16 `0/0` underflow).
  5. Explicit `ComputeUnits`: `.cpuAndNeuralEngine` (never `.all`, which blows up memory/SNR).
  6. Direct `.permute(0, 2, 1).reshape(1, C, 1, N)` into `o_proj` (avoids `n == head_dim` scramble).
  7. 4-op exp-based `silu_fast` / `sigmoid_fast` (avoids ANE `0.015` LUT error floor).
  8. Per-app E5RT cache budget (`<= 32` bundles / 16 steady-state ANE functions; <= 6L, <= 4L w/ cross-attn).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

# ---------------------------------------------------------------------------
# Safe-envelope & E5RT cache constants (Iron Rule #8)
# ---------------------------------------------------------------------------
MAX_LAYERS_PER_SHARD = 6
MAX_LAYERS_WITH_CROSS_ATTN = 4
MAX_MIL_OPS_PER_SHARD = 5500
MAX_WEIGHT_BYTES_PER_SHARD = 250 * 1024 * 1024  # 250 MiB
# Pure FP16 `vocoder_256_a` (bn + blocks_0..2) weighs 329.4 MiB and was verified at
# 599-849 MiB cold compile peak on an 8 GB M1 iPad Pro.
VOCODER_FRONT_MAX_WEIGHT_BYTES = 350 * 1024 * 1024  # 350 MiB
DEAD_ZERO_ROW_EPS = 1e-4
MAX_CLIP_BOUND = 1e6

# Two-shard pure-FP16 vocoder_256 defaults (exact receptive field of blocks_3..7 + out_conv = 5*2+3 = 13).
DEFAULT_VOCODER_STRIP_STEPS = 160
DEFAULT_VOCODER_STRIP_HALO = 16
MIN_VOCODER_STRIP_HALO = 13
SLOT16_VOCODER_TWO_SHARD: tuple[str, ...] = ("vocoder_256_a", "vocoder_256_b")

# Apple E5RT per-app LRU bundle ceiling (2 bundles per compiled function).
STEADY_ANE_FUNCTION_COUNT = 16
MAX_E5RT_BUNDLES_STEADY = STEADY_ANE_FUNCTION_COUNT * 2  # 32 bundles
PEAK_ANE_FUNCTION_COUNT = 22  # if tail pos+8 > cap lazily opens music0..5 decode_1
MAX_E5RT_BUNDLES_PEAK = PEAK_ANE_FUNCTION_COUNT * 2  # 44 bundles

STEADY_ANE_FUNCTION_COUNT_TWO_SHARD_VOCODER = 17
MAX_E5RT_BUNDLES_STEADY_TWO_SHARD_VOCODER = STEADY_ANE_FUNCTION_COUNT_TWO_SHARD_VOCODER * 2  # 34 bundles
PEAK_ANE_FUNCTION_COUNT_TWO_SHARD_VOCODER = 23
MAX_E5RT_BUNDLES_PEAK_TWO_SHARD_VOCODER = PEAK_ANE_FUNCTION_COUNT_TWO_SHARD_VOCODER * 2  # 46 bundles

# ---------------------------------------------------------------------------
# 16-slot hybrid architecture subgraph inventory
# ---------------------------------------------------------------------------
SLOT16_CPU_HOSTED_SUBGRAPHS: tuple[str, ...] = (
    "write",
    "front_cond",
    "front_step",
    "tail",
    "prompt0",
    "prompt1",
    "lyrics0",
    "lyrics1",
)

# Physical `.mlmodelc` artifacts for the 16 steady-state core ANE functions:
# music0..5 (6) + dspark_draft (1) + dspark_append (1) + head_raw (1) + dit0..2_a/b (6) + vocoder_256 (1) = 16.
SLOT16_CORE_ANE_SUBGRAPHS: tuple[str, ...] = (
    "music0",
    "music1",
    "music2",
    "music3",
    "music4",
    "music5",
    "dspark_draft",
    "dspark_append",
    "head_raw",
    "dit0_a",
    "dit0_b",
    "dit1_a",
    "dit1_b",
    "dit2_a",
    "dit2_b",
    "vocoder_256",
)

SLOT16_CHAINED_DIT_SUBGRAPHS: tuple[str, ...] = ("dit0", "dit1", "dit2")
SLOT16_LAZY_FALLBACK_SUBGRAPHS: tuple[str, ...] = ("head",)
SLOT16_FORBIDDEN_SUBGRAPHS: tuple[str, ...] = (
    "vocoder_128",
    *SLOT16_CPU_HOSTED_SUBGRAPHS,
)

# ---------------------------------------------------------------------------
# Default 16-slot quantization recipe (empirically locked on M3 Pro & M4 Pro)
# ---------------------------------------------------------------------------
SLOT16_QUANT_RECIPE: dict[str, str] = {
    "music0": "LUT6_g32",
    "music1": "LUT6_g32",
    "music2": "LUT6_g32",
    "music3": "LUT6_g32",
    "music4": "LUT6_g32",
    "music5": "LUT6_g32",
    "dspark_draft": "LUT6_g32",
    "dspark_append": "FP16",
    "head_raw": "W8",
    "head": "W8",
    "dit0_a": "INT8_ch",
    "dit0_b": "INT8_ch",
    "dit1_a": "INT8_ch",
    "dit1_b": "INT8_ch",
    "dit2_a": "INT8_ch",
    "dit2_b": "INT8_ch",
    "vocoder_256": "FP16",
    "vocoder_256_a": "FP16",
    "vocoder_256_b": "FP16",
}


SLOT16_DIT_QUANT_CHOICES: tuple[str, ...] = ("INT8_ch", "LUT6_g32")


def quant_recipe_for(model_name: str, *, dit_quant: str = "INT8_ch") -> str:
    """Return the locked quantization recipe string for a 16-slot CoreML artifact name."""
    if model_name not in SLOT16_QUANT_RECIPE:
        raise KeyError(f"Unknown 16-slot CoreML artifact {model_name!r}")
    if model_name.startswith("dit"):
        if dit_quant not in SLOT16_DIT_QUANT_CHOICES:
            raise ValueError(
                f"Unsupported dit_quant {dit_quant!r}; expected one of {SLOT16_DIT_QUANT_CHOICES}"
            )
        return dit_quant
    return SLOT16_QUANT_RECIPE[model_name]


# IEEE-754 FP16 per-channel symmetric INT8 scale (`max(|row|) / 127`) rounds to exact 0.0
# below `127 * 2^-25 ≈ 3.785e-6`. Detecting strictly below `4e-6` catches exact zero rows and
# BF16 subnormal rows (~1e-38) without mutating small, valid FP16-representable rows (e.g. -9e-5).
FP16_INT8_SCALE_UNDERFLOW_THRESHOLD: float = 4e-6


def fix_dead_zero_rows(w: Any, eps: float = DEAD_ZERO_ROW_EPS) -> Any:
    """Guard zero or FP16-scale-underflowing output rows to prevent `0/0` NaN quantization scales.

    BF16 checkpoints (e.g. `ACE-Music-V1-Flash`) contain subnormal rows (~1e-38) that are
    non-zero in BF16/FP32 but flush to exact 0.0 in FP16 during CoreML weight quantization.
    Detection uses `min(eps, FP16_INT8_SCALE_UNDERFLOW_THRESHOLD)` so valid FP16-representable
    small weights are never mutated or sign-flipped, while dead rows are bumped to `eps`.
    Works on both `numpy.ndarray` and `torch.Tensor` without importing `torch`.
    """
    if eps <= 0.0 or not math.isfinite(eps):
        raise ValueError(f"eps must be positive and finite, got {eps!r}")
    detect_thresh = min(eps, FP16_INT8_SCALE_UNDERFLOW_THRESHOLD)
    if isinstance(w, np.ndarray):
        out = w.copy()
        if out.ndim == 2:
            dead_rows = np.max(np.abs(out), axis=1) < detect_thresh
            if np.any(dead_rows):
                out[dead_rows, 0] = np.asarray(eps, dtype=out.dtype)
        return out
    # Duck-typed torch.Tensor support without eager torch import.
    if hasattr(w, "clone") and hasattr(w, "amax"):
        out = w.clone()
        if out.ndim == 2:
            dead_rows = out.abs().amax(dim=1) < detect_thresh
            if bool(dead_rows.any()):
                out[dead_rows, 0] = eps
        return out
    arr = np.asarray(w, dtype=np.float32).copy()
    if arr.ndim == 2:
        dead_rows = np.max(np.abs(arr), axis=1) < detect_thresh
        if np.any(dead_rows):
            arr[dead_rows, 0] = np.float32(eps)
    return arr


@dataclass(frozen=True)
class EnvelopeViolation:
    subgraph_id: str
    reason: str


def validate_safe_envelope(
    subgraph_id: str,
    num_layers: int,
    op_count: int,
    weight_bytes: int,
    *,
    has_cross_attn: bool = False,
    max_weight_bytes: int = MAX_WEIGHT_BYTES_PER_SHARD,
) -> list[str]:
    """Validate a single `.mlmodelc` shard against the cross-generation ANE safe envelope.

    Returns a list of human-readable violation strings (empty means compliant).
    """
    violations: list[str] = []
    if num_layers < 0 or op_count < 0 or weight_bytes < 0 or max_weight_bytes <= 0:
        violations.append(f"{subgraph_id}: negative envelope metric or invalid max_weight_bytes")
        return violations
    max_layers = MAX_LAYERS_WITH_CROSS_ATTN if has_cross_attn else MAX_LAYERS_PER_SHARD
    if num_layers > max_layers:
        kind = "cross-attn " if has_cross_attn else ""
        violations.append(
            f"{subgraph_id}: {kind}num_layers={num_layers} exceeds safe ceiling {max_layers}"
        )
    if op_count > MAX_MIL_OPS_PER_SHARD:
        violations.append(
            f"{subgraph_id}: op_count={op_count} exceeds safe ceiling {MAX_MIL_OPS_PER_SHARD}"
        )
    if weight_bytes > max_weight_bytes:
        mb = weight_bytes / (1024 * 1024)
        cap_mb = max_weight_bytes / (1024 * 1024)
        violations.append(
            f"{subgraph_id}: weight_bytes={mb:.1f} MiB exceeds safe ceiling {cap_mb:.1f} MiB"
        )
    return violations


def _op_type(op: str | Mapping[str, Any]) -> str:
    if isinstance(op, str):
        return op.strip().lower()
    raw = op.get("op_type") or op.get("op") or op.get("type") or ""
    return str(raw).strip().lower()


def _is_unbounded_bound(val: Any) -> bool:
    if val is None:
        return True
    try:
        f = float(val)
    except (TypeError, ValueError):
        return True
    return not math.isfinite(f) or abs(f) > MAX_CLIP_BOUND


def lint_mil_ops(ops: Sequence[str | Mapping[str, Any]]) -> list[str]:
    """Static linter detecting known cross-generation Apple ANE bug patterns in MIL op lists.

    Each element may be either an op-name string (e.g. `"conv"`, `"add"`, `"abs"`, `"reverse"`)
    or a dict with keys `op_type` (or `op`/`type`), optional `rank`, `alpha`/`beta` (for `clip`),
    and optional `name`.
    """
    issues: list[str] = []
    op_types: list[str] = []
    for idx, entry in enumerate(ops):
        kind = _op_type(entry)
        op_types.append(kind)
        meta: Mapping[str, Any] = entry if isinstance(entry, Mapping) else {}
        label = f"op[{idx}] ({meta.get('name', kind)})"

        # Iron Rule #3a: 4D reverse / torch.flip silently scrambles odd GDN layers on M3 Pro ANE.
        if kind in ("reverse", "flip", "torch.flip"):
            rank = meta.get("rank")
            if rank is None or int(rank) == 4:
                issues.append(f"{label}: banned ANE op `{kind}` (use static index_select instead)")

        # Apple ANE Bug #9: depth_to_space (F.pixel_shuffle) silently falls back to 0% ANE CPU in
        # FP16 and scrambles channels in INT8 at C=4096. Use pure-4D two-step reshape + permute.
        if kind == "depth_to_space":
            issues.append(
                f"{label}: banned ANE op `depth_to_space` (Bug #9: 0% ANE in FP16 / C=4096 scramble in INT8; use pure-4D reshape + permute)"
            )

        # 5D tile / repeat_interleave blew up monolithic vocoder_256 to 6.6 GiB on 8 GB M1 iPad Pro.
        if kind in ("tile", "repeat_interleave"):
            rank = meta.get("rank")
            if rank is not None and int(rank) >= 5:
                issues.append(
                    f"{label}: banned rank-{int(rank)} `{kind}` (causes ANE/E5RT memory blowup; rewrite in pure 4D)"
                )

        # Apple ANE Bug #10: M1 (H13G) mis-fuses rank-3 equal-dim transpose(0, 1)
        # (e.g. [8, 8, 256] or [16, 16, 128]) with downstream ops (-11.68 dB in LM Layer 3).
        if kind == "transpose" and isinstance(entry, Mapping):
            shape = entry.get("shape")
            perm = entry.get("perm")
            if is_bug10_equal_dim_3d_transpose(shape, perm):
                issues.append(
                    f"{label}: banned Bug #10 rank-3 equal-dim `transpose` "
                    f"(shape={list(_normalize_int_tuple(shape) or ())}, perm={list(_normalize_int_tuple(perm) or ())}); "
                    f"rewrite with pure-4D slice + distinct-dim transpose(1, 2)"
                )

        # Iron Rule #3c: unbounded clip overflows FLT_MAX to +Inf in FP16 MIL lowering.
        if kind in ("clip", "clamp"):
            if isinstance(entry, Mapping):
                lo = entry.get("alpha", entry.get("min"))
                hi = entry.get("beta", entry.get("max"))
                if _is_unbounded_bound(lo) or _is_unbounded_bound(hi):
                    issues.append(
                        f"{label}: unbounded `{kind}` (alpha/min={lo!r}, beta/max={hi!r}); require finite bounds <= {MAX_CLIP_BOUND:g}"
                    )

        # Iron Rule #7: flag builtin silu/sigmoid when callers opt into strict audit via dict metadata.
        if kind in ("silu", "sigmoid") and meta.get("strict_activation", False):
            issues.append(
                f"{label}: builtin `{kind}` has ~0.015 ANE LUT error floor; use 4-op silu_fast/sigmoid_fast"
            )

    # Iron Rule #3b: conv -> add -> abs triggers ANE fusion bug (+ln(2) softplus bias).
    for idx in range(len(op_types) - 2):
        if (
            op_types[idx] in ("conv", "conv2d", "conv1d")
            and op_types[idx + 1] == "add"
            and op_types[idx + 2] == "abs"
        ):
            issues.append(
                f"ops[{idx}..{idx + 2}]: banned `conv+add+abs` ANE fusion pattern (use maximum(x, -x))"
            )

    return issues


def _normalize_int_tuple(raw: Any) -> tuple[int, ...] | None:
    if raw is None or isinstance(raw, (str, bytes, bool)):
        return None
    if isinstance(raw, np.ndarray):
        if raw.ndim != 1:
            return None
        raw = raw.tolist()
    elif hasattr(raw, "tolist") and not isinstance(raw, (list, tuple)):
        try:
            raw = raw.tolist()
        except Exception:
            return None
        if not isinstance(raw, (list, tuple)):
            return None
    if not isinstance(raw, (list, tuple)):
        return None
    out: list[int] = []
    for item in raw:
        if isinstance(item, bool):
            return None
        if isinstance(item, (int, np.integer)):
            out.append(int(item))
        else:
            return None
    return tuple(out)


def normalize_3d_perm(perm: Any) -> tuple[int, int, int] | None:
    """Normalize a rank-3 permutation tuple (handling negative axes `-3..=2`).

    Returns `None` if `perm` is not a 3-element integer sequence or has
    out-of-range or duplicate axes.
    """
    raw = _normalize_int_tuple(perm)
    if raw is None or len(raw) != 3:
        return None
    if not all(-3 <= p < 3 for p in raw):
        return None
    norm = (raw[0] % 3, raw[1] % 3, raw[2] % 3)
    if len(set(norm)) != 3:
        return None
    return norm


def is_bug10_equal_dim_3d_transpose(
    shape: Sequence[Any] | None,
    perm: Sequence[Any] | None,
) -> bool:
    """Return True if `(shape, perm)` triggers Apple ANE Bug #10 (M1 H13G equal-dim 3D transpose(0, 1))."""
    norm_shape = _normalize_int_tuple(shape)
    norm_perm = normalize_3d_perm(perm)
    if norm_shape is None or len(norm_shape) != 3 or norm_perm is None:
        return False
    return norm_perm == (1, 0, 2) and norm_shape[0] == norm_shape[1] > 1


def _extract_var_val(var: Any) -> Any:
    if var is None:
        return None
    if isinstance(var, Mapping):
        return var.get("val")
    return getattr(var, "val", None)


def _extract_perm(raw: Any) -> tuple[int, ...] | None:
    val = _extract_var_val(raw)
    return _normalize_int_tuple(val if val is not None else raw)


def _extract_var_shape(var: Any) -> tuple[int, ...] | None:
    if var is None:
        return None
    shape = var.get("shape") if isinstance(var, Mapping) else getattr(var, "shape", None)
    return _normalize_int_tuple(shape)


def _extract_first_output_shape(outputs: Any) -> tuple[int, ...] | None:
    if isinstance(outputs, (list, tuple)):
        for out_var in outputs:
            s = _extract_var_shape(out_var)
            if s is not None:
                return s
        return None
    return _extract_var_shape(outputs)


def _extract_var_rank(var: Any) -> int | None:
    if var is None:
        return None
    shape = var.get("shape") if isinstance(var, Mapping) else getattr(var, "shape", None)
    if shape is None:
        return None
    try:
        return len(shape)
    except TypeError:
        return None


def _extract_max_rank_from_values(outputs: Any, inputs: Any) -> int | None:
    ranks: list[int] = []
    if isinstance(outputs, (list, tuple)):
        for out_var in outputs:
            r = _extract_var_rank(out_var)
            if r is not None:
                ranks.append(r)
    elif outputs is not None:
        r = _extract_var_rank(outputs)
        if r is not None:
            ranks.append(r)
    if isinstance(inputs, Mapping):
        for val in inputs.values():
            if isinstance(val, (list, tuple)):
                for item in val:
                    r = _extract_var_rank(item)
                    if r is not None:
                        ranks.append(r)
            else:
                r = _extract_var_rank(val)
                if r is not None:
                    ranks.append(r)
    elif isinstance(inputs, (list, tuple)):
        for item in inputs:
            r = _extract_var_rank(item)
            if r is not None:
                ranks.append(r)
    return max(ranks) if ranks else None


def _extract_max_rank_from_op(op: Any) -> int | None:
    return _extract_max_rank_from_values(
        getattr(op, "outputs", None) or (),
        getattr(op, "inputs", None) or {},
    )


def extract_mil_ops(
    mil_program: Any,
    *,
    strict_activation: bool = False,
) -> list[dict[str, Any]]:
    """Extract normalized op descriptors across all functions in a CoreML MIL program.

    Works on real `coremltools.converters.mil.Program` instances as well as
    lightweight duck-typed mocks in unit tests. When `strict_activation=True`,
    built-in `silu`/`sigmoid` ops on both dict and non-dict MIL `Operation` objects
    are marked for rejection by `lint_mil_ops`.
    """
    if mil_program is None:
        raise ValueError("mil_program must not be None")
    functions = (
        mil_program.get("functions")
        if isinstance(mil_program, Mapping)
        else getattr(mil_program, "functions", None)
    )
    if not isinstance(functions, Mapping) or not functions:
        raise ValueError("mil_program must expose a non-empty `functions` mapping")

    extracted: list[dict[str, Any]] = []

    def _walk_ops(ops_iter: Any, prefix: str) -> None:
        for op in ops_iter:
            if isinstance(op, Mapping):
                op_type = str(op.get("op_type") or op.get("op") or op.get("type") or "").strip().lower()
                name = str(op.get("name", op_type))
                full_name = f"{prefix}.{name}"
                entry: dict[str, Any] = {
                    "op_type": op_type,
                    "name": full_name,
                }
                if "rank" in op:
                    entry["rank"] = op["rank"]
                else:
                    inferred = _extract_max_rank_from_values(op.get("outputs"), op.get("inputs"))
                    if inferred is None:
                        inferred = _extract_var_rank(op)
                    if inferred is not None:
                        entry["rank"] = inferred
                if op_type == "transpose":
                    shape = (
                        _normalize_int_tuple(op["shape"])
                        if "shape" in op
                        else _extract_first_output_shape(op.get("outputs"))
                    )
                    if shape is not None:
                        entry["shape"] = shape
                    raw_perm = op.get("perm")
                    if raw_perm is None and isinstance(op.get("inputs"), Mapping):
                        raw_perm = op["inputs"].get("perm")
                    perm = _extract_perm(raw_perm)
                    if perm is not None:
                        entry["perm"] = perm
                if "alpha" in op or "min" in op:
                    entry["alpha"] = op.get("alpha", op.get("min"))
                if "beta" in op or "max" in op:
                    entry["beta"] = op.get("beta", op.get("max"))
                if op.get("strict_activation", strict_activation):
                    entry["strict_activation"] = True
                extracted.append(entry)
                blocks = op.get("blocks") or ()
                for b_idx, blk in enumerate(blocks):
                    sub_ops = blk.get("operations") if isinstance(blk, Mapping) else getattr(blk, "operations", None)
                    if sub_ops is not None:
                        _walk_ops(sub_ops, f"{full_name}.b{b_idx}")
            else:
                op_type = str(getattr(op, "op_type", "")).strip().lower()
                name = str(getattr(op, "name", op_type))
                full_name = f"{prefix}.{name}"
                entry = {"op_type": op_type, "name": full_name}
                inputs = getattr(op, "inputs", None) or {}
                rank = _extract_max_rank_from_op(op)
                if rank is not None:
                    entry["rank"] = rank
                if op_type == "transpose":
                    shape = _extract_first_output_shape(getattr(op, "outputs", None))
                    if shape is not None:
                        entry["shape"] = shape
                    if isinstance(inputs, Mapping):
                        perm = _extract_perm(inputs.get("perm"))
                        if perm is not None:
                            entry["perm"] = perm
                if op_type in ("clip", "clamp") and isinstance(inputs, Mapping):
                    entry["alpha"] = _extract_var_val(inputs.get("alpha", inputs.get("min")))
                    entry["beta"] = _extract_var_val(inputs.get("beta", inputs.get("max")))
                if strict_activation and op_type in ("silu", "sigmoid"):
                    entry["strict_activation"] = True
                extracted.append(entry)
                blocks = getattr(op, "blocks", None) or ()
                for b_idx, blk in enumerate(blocks):
                    sub_ops = blk.get("operations") if isinstance(blk, Mapping) else getattr(blk, "operations", None)
                    if sub_ops is not None:
                        _walk_ops(sub_ops, f"{full_name}.b{b_idx}")

    for fn_name, fn in functions.items():
        if isinstance(fn, Mapping):
            ops_iter = fn.get("operations")
        else:
            ops_iter = getattr(fn, "operations", None)
        if ops_iter is None:
            raise ValueError(f"MIL function {fn_name!r} missing `operations`")
        _walk_ops(ops_iter, fn_name)
    return extracted


def validate_mil_program(
    subgraph_id: str,
    mil_program: Any,
    *,
    num_layers: int,
    weight_bytes: int = 0,
    has_cross_attn: bool = False,
    strict_activation: bool = False,
    max_weight_bytes: int = MAX_WEIGHT_BYTES_PER_SHARD,
) -> tuple[int, list[str]]:
    """Run `lint_mil_ops` + `validate_safe_envelope` against real extracted MIL ops.

    Returns `(op_count, violations)` where empty `violations` means compliant.
    """
    ops = extract_mil_ops(mil_program, strict_activation=strict_activation)
    op_count = len(ops)
    violations = lint_mil_ops(ops)
    violations.extend(
        validate_safe_envelope(
            subgraph_id,
            num_layers=num_layers,
            op_count=op_count,
            weight_bytes=weight_bytes,
            has_cross_attn=has_cross_attn,
            max_weight_bytes=max_weight_bytes,
        )
    )
    return op_count, violations
