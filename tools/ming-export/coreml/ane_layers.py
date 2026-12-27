"""Apple Silicon ANE 4D CoreML layer builders & MIL gate for Ming 3.0 TTS 0.5B.

Strictly defers `torch` and `coremltools` imports until runtime so this module imports
cleanly in pure-Linux CI environments without heavy ML dependencies.

All layers enforce the 8 empirically verified Apple M3 Pro (`h15g`) / M4 Pro (`h16s`) rules
and match `crates/voice-apple-coreml/src/ming/backend.rs` tensor names & 4D shapes 1:1:
  - `MingDecodeShard4D`:  x:[1,896,1,1], past:[1,16,383,64], cos:[1,1,1,64],
                          sin:[1,1,1,64], mask:[1,1,1,384] -> hidden:[1,896,1,1], kv:[1,16,1,64]
  - `MingPrefillShard4D`: input:[1,896,1,128], past:[1,16,40,64] ->
                          hidden:[1,896,1,128], kv:[1,16,128,64]
  - `MingDit4D`:          latent:[1,64,1,1], time:[1,1,1,1], condition:[1,896,1,1],
                          previous:[1,64,1,1], guidance:[1,1,1,1] -> velocity:[1,64,1,1]
  - `MingFeedback4D`:     latent:[1,64,1,1] -> embedding:[1,896,1,1]
  - `MingWaveShard4D`:    input:[1,896,1,160] -> output:[1,896,1,160] (wave0..4)
                          or output:[1,3530,1,160] (wave5)
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

# ---------------------------------------------------------------------------
# Canonical Ming 3.0 TTS 0.5B CoreML constants (1:1 with voice-apple-coreml)
# ---------------------------------------------------------------------------
MAX_MIL_OPS_PER_SHARD = 5500
DEAD_ZERO_ROW_EPS = 1e-4
MAX_CLIP_BOUND = 1e6

MING_LM_SHARDS = 6
MING_WAVE_SHARDS = 6
MING_DEC_CAPACITY = 383
MING_PREFILL_PREFIX = 40
MING_PREFILL_WINDOW = 128
MING_WAVE_HOPS = 160
MING_WAVE_BINS = 3530

MING_REQUIRED_SUBGRAPHS: tuple[str, ...] = (
    "ming.dit",
    "ming.feedback",
    "ming.dec0",
    "ming.dec1",
    "ming.dec2",
    "ming.dec3",
    "ming.dec4",
    "ming.dec5",
    "ming.prefill0",
    "ming.prefill1",
    "ming.prefill2",
    "ming.prefill3",
    "ming.prefill4",
    "ming.prefill5",
    "ming.wave0",
    "ming.wave1",
    "ming.wave2",
    "ming.wave3",
    "ming.wave4",
    "ming.wave5",
)

# Pure-Python 4D ANE I/O contract table aligned 1:1 with
# `crates/voice-apple-coreml/src/ming/backend.rs`.
MING_SUBGRAPH_IO_SPECS: dict[str, dict[str, tuple[tuple[str, tuple[int, int, int, int]], ...]]] = {
    "decode": {
        "inputs": (
            ("x", (1, 896, 1, 1)),
            ("past", (1, 16, MING_DEC_CAPACITY, 64)),
            ("cos", (1, 1, 1, 64)),
            ("sin", (1, 1, 1, 64)),
            ("mask", (1, 1, 1, MING_DEC_CAPACITY + 1)),
        ),
        "outputs": (
            ("hidden", (1, 896, 1, 1)),
            ("kv", (1, 16, 1, 64)),
        ),
    },
    "prefill": {
        "inputs": (
            ("input", (1, 896, 1, MING_PREFILL_WINDOW)),
            ("past", (1, 16, MING_PREFILL_PREFIX, 64)),
        ),
        "outputs": (
            ("hidden", (1, 896, 1, MING_PREFILL_WINDOW)),
            ("kv", (1, 16, MING_PREFILL_WINDOW, 64)),
        ),
    },
    "dit": {
        "inputs": (
            ("latent", (1, 64, 1, 1)),
            ("time", (1, 1, 1, 1)),
            ("condition", (1, 896, 1, 1)),
            ("previous", (1, 64, 1, 1)),
            ("guidance", (1, 1, 1, 1)),
        ),
        "outputs": (
            ("velocity", (1, 64, 1, 1)),
        ),
    },
    "feedback": {
        "inputs": (
            ("latent", (1, 64, 1, 1)),
        ),
        "outputs": (
            ("embedding", (1, 896, 1, 1)),
        ),
    },
    "wave_mid": {
        "inputs": (
            ("input", (1, 896, 1, MING_WAVE_HOPS)),
        ),
        "outputs": (
            ("output", (1, 896, 1, MING_WAVE_HOPS)),
        ),
    },
    "wave_last": {
        "inputs": (
            ("input", (1, 896, 1, MING_WAVE_HOPS)),
        ),
        "outputs": (
            ("output", (1, MING_WAVE_BINS, 1, MING_WAVE_HOPS)),
        ),
    },
}

BANNED_ANE_OPS = frozenset({"dynamic_slice", "scatter", "non_zero"})


def _require_torch():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    return torch, nn, F


def fix_dead_zero_rows(weight: np.ndarray, eps: float = DEAD_ZERO_ROW_EPS) -> np.ndarray:
    """Guard all-zero output rows in a 2D weight matrix to prevent INT8/FP16 `0/0` NaN scales.

    Pure numpy, non-mutating: returns a copy with `row[0] = eps` for any all-zero row.
    """
    if eps <= 0.0 or not math.isfinite(eps):
        raise ValueError(f"eps must be positive and finite, got {eps!r}")
    arr = np.array(weight, copy=True)
    if arr.ndim == 2:
        zero_rows = np.max(np.abs(arr), axis=1) == 0
        if np.any(zero_rows):
            arr[zero_rows, 0] = np.asarray(eps, dtype=arr.dtype)
    return arr


def _extract_var_val(var: Any) -> Any:
    if var is None:
        return None
    if isinstance(var, Mapping):
        return var.get("val")
    return getattr(var, "val", None)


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


def _is_unbounded_bound(val: Any) -> bool:
    if val is None:
        return True
    try:
        f = float(val)
    except (TypeError, ValueError):
        return True
    return not math.isfinite(f) or abs(f) > MAX_CLIP_BOUND


def _extract_mil_ops(
    mlmodel_or_prog: Any,
    *,
    strict_activation: bool = True,
) -> list[dict[str, Any]]:
    if mlmodel_or_prog is None:
        raise ValueError("mlmodel_or_prog must not be None")
    mil_prog = getattr(mlmodel_or_prog, "_mil_program", None)
    if mil_prog is None:
        mil_prog = mlmodel_or_prog

    functions = (
        mil_prog.get("functions")
        if isinstance(mil_prog, Mapping)
        else getattr(mil_prog, "functions", None)
    )
    if isinstance(functions, Mapping) and functions:
        fn_items = list(functions.items())
    else:
        ops_direct = (
            mil_prog.get("operations")
            if isinstance(mil_prog, Mapping)
            else getattr(mil_prog, "operations", None)
        )
        if ops_direct is None:
            raise ValueError(
                "Expected a CoreML model with `_mil_program`, a MIL program with `functions`, "
                "or a mock MIL object with `operations`"
            )
        fn_items = [("main", mil_prog)]

    extracted: list[dict[str, Any]] = []

    def _visit_ops(ops_iter: Any, scope: str) -> None:
        for op in ops_iter:
            if isinstance(op, Mapping):
                op_type = str(op.get("op_type") or op.get("op") or op.get("type") or "").strip().lower()
                name = str(op.get("name", op_type))
                entry: dict[str, Any] = {
                    "op_type": op_type,
                    "name": f"{scope}.{name}",
                    "scope": scope,
                }
                if "rank" in op:
                    entry["rank"] = op["rank"]
                if "alpha" in op or "min" in op:
                    entry["alpha"] = op.get("alpha", op.get("min"))
                if "beta" in op or "max" in op:
                    entry["beta"] = op.get("beta", op.get("max"))
                if op.get("strict_activation", strict_activation):
                    entry["strict_activation"] = True
                blocks = op.get("blocks") or ()
            elif isinstance(op, str):
                kind = op.strip().lower()
                entry = {"op_type": kind, "name": f"{scope}.{kind}", "scope": scope}
                if strict_activation and kind in ("silu", "sigmoid"):
                    entry["strict_activation"] = True
                blocks = ()
            else:
                op_type = str(getattr(op, "op_type", "")).strip().lower()
                name = str(getattr(op, "name", op_type))
                entry = {"op_type": op_type, "name": f"{scope}.{name}", "scope": scope}
                inputs = getattr(op, "inputs", None) or {}
                outputs = getattr(op, "outputs", None) or ()
                if outputs:
                    rank = _extract_var_rank(outputs[0])
                    if rank is not None:
                        entry["rank"] = rank
                if op_type in ("clip", "clamp") and isinstance(inputs, Mapping):
                    entry["alpha"] = _extract_var_val(inputs.get("alpha", inputs.get("min")))
                    entry["beta"] = _extract_var_val(inputs.get("beta", inputs.get("max")))
                if strict_activation and op_type in ("silu", "sigmoid"):
                    entry["strict_activation"] = True
                blocks = getattr(op, "blocks", ()) or ()
            extracted.append(entry)
            for blk_idx, blk in enumerate(blocks):
                blk_ops = blk.get("operations") if isinstance(blk, Mapping) else getattr(blk, "operations", None)
                if blk_ops is None:
                    raise ValueError(f"MIL nested block {scope}.{name}.block[{blk_idx}] missing `operations`")
                _visit_ops(blk_ops, f"{scope}.{name}.block[{blk_idx}]")

    for fn_name, fn in fn_items:
        ops_iter = fn.get("operations") if isinstance(fn, Mapping) else getattr(fn, "operations", None)
        if ops_iter is None:
            raise ValueError(f"MIL function {fn_name!r} missing `operations`")
        _visit_ops(ops_iter, fn_name)
    return extracted


def validate_mil_program(
    mlmodel_or_prog: Any,
    max_ops: int = MAX_MIL_OPS_PER_SHARD,
    *,
    strict_activation: bool = True,
) -> tuple[int, list[str]]:
    """Validate a CoreML model or MIL program against ANE banned ops and op-count limits.

    Checks:
      - Forbidden dynamic ops: `dynamic_slice`, `scatter`, `non_zero`
      - 4D `reverse` / `flip` / `torch.flip` (Iron Rule #3a)
      - `conv + add + abs` fusion bug pattern (Iron Rule #3b)
      - Unbounded `clip` / `clamp` (Iron Rule #3c)
      - Built-in `silu` / `sigmoid` when `strict_activation=True` (Iron Rule #7)
      - Total op count `<= max_ops`

    Returns `(op_count, violations)` where an empty `violations` list means PASS.
    """
    if max_ops < 0:
        raise ValueError(f"max_ops must be non-negative, got {max_ops!r}")
    ops = _extract_mil_ops(mlmodel_or_prog, strict_activation=strict_activation)
    op_count = len(ops)
    violations: list[str] = []
    scope_ops: dict[str, list[str]] = {}
    for idx, entry in enumerate(ops):
        kind = entry["op_type"]
        scope_ops.setdefault(entry.get("scope", "main"), []).append(kind)
        label = f"op[{idx}] ({entry['name']})"

        if kind in BANNED_ANE_OPS:
            violations.append(f"{label}: banned ANE dynamic op `{kind}`")
        if kind in ("reverse", "flip", "torch.flip"):
            rank = entry.get("rank")
            if rank is None or int(rank) == 4:
                violations.append(f"{label}: banned ANE op `{kind}` (use static index_select)")
        if kind in ("clip", "clamp") and ("alpha" in entry or "beta" in entry):
            lo = entry.get("alpha")
            hi = entry.get("beta")
            if _is_unbounded_bound(lo) or _is_unbounded_bound(hi):
                violations.append(
                    f"{label}: unbounded `{kind}` (alpha={lo!r}, beta={hi!r}); require finite bounds <= {MAX_CLIP_BOUND:g}"
                )
        if kind in ("silu", "sigmoid") and entry.get("strict_activation", False):
            violations.append(
                f"{label}: builtin `{kind}` triggers ANE LUT error floor; use sigmoid_fast/silu_fast"
            )

    for scope, op_types in scope_ops.items():
        for idx in range(len(op_types) - 2):
            if (
                op_types[idx] in ("conv", "conv2d", "conv1d")
                and op_types[idx + 1] == "add"
                and op_types[idx + 2] == "abs"
            ):
                violations.append(
                    f"{scope}[{idx}..{idx + 2}]: banned `conv+add+abs` ANE fusion pattern (use maximum(x, -x))"
                )

    if op_count > max_ops:
        violations.append(f"op_count={op_count} exceeds safe ceiling {max_ops}")

    return op_count, violations


# ---------------------------------------------------------------------------
# Deferred-torch 4D ANE primitives & Ming module builders (Iron Rules #1-#8)
# ---------------------------------------------------------------------------
def sigmoid_fast(x):
    """ANE-safe negative-exponent sigmoid eliminating FP16 overflow & LUT error floor (Iron Rule #7)."""
    torch, _, _ = _require_torch()
    ax = torch.maximum(x, -x)
    num = torch.exp(torch.clamp(x, min=-14.0, max=0.0))
    den = 1.0 + torch.exp(torch.clamp(-ax, min=-14.0, max=0.0))
    return num / den


def silu_fast(x):
    """ANE-safe negative-exponent SiLU matching `sigmoid_fast` precision."""
    return x * sigmoid_fast(x)


def gelu_tanh_op(x):
    """Exact TFLite GELU-tanh used by Ming DiT and Feedback Transformer."""
    torch, _, _ = _require_torch()
    c = 0.7978845834732056
    return 0.5 * x * (1.0 + torch.tanh(c * (x + 0.044714998453855515 * x * x * x)))


def rmsnorm_4d(x, w, eps: float = 1e-6):
    """FP16-safe 4D `[1, C, 1, N]` RMSNorm scaling down before squaring."""
    torch, _, _ = _require_torch()
    small = x * 0.0625
    mean_sq = (small * small).mean(dim=1, keepdim=True)
    rms = torch.sqrt(mean_sq * 256.0 + eps)
    return (x / rms) * w


def layernorm_4d(x, w, b=None, eps: float = 1e-5):
    """FP16-safe 4D `[1, C, 1, N]` LayerNorm over channel dim=1."""
    torch, _, _ = _require_torch()
    mean = x.mean(dim=1, keepdim=True)
    centered = x - mean
    small = centered * 0.0625
    var = (small * small).mean(dim=1, keepdim=True)
    denom = torch.sqrt(var * 256.0 + eps)
    y = (centered / denom) * w
    return y + b if b is not None else y


def make_conv1x1(w: np.ndarray, b: np.ndarray | None = None, eps: float = DEAD_ZERO_ROW_EPS):
    """Build a 4D `1x1 Conv2d` replacing 2D `nn.Linear` with dead-zero-row guard (Iron Rules #1, #4)."""
    torch, nn, _ = _require_torch()
    w_fixed = fix_dead_zero_rows(np.asarray(w, dtype=np.float32), eps=eps)
    out_c, in_c = w_fixed.shape
    conv = nn.Conv2d(in_c, out_c, kernel_size=1, bias=(b is not None))
    with torch.no_grad():
        conv.weight.copy_(torch.from_numpy(w_fixed).view(out_c, in_c, 1, 1))
        if b is not None:
            conv.bias.copy_(torch.from_numpy(np.asarray(b, dtype=np.float32)))
    return conv


def _build_qwen_layer_class():
    torch, nn, F = _require_torch()

    class _QwenLayer4D(nn.Module):
        def __init__(self, wdict: Mapping[str, np.ndarray], idx: int, use_fast_sig: bool = True):
            super().__init__()
            self.use_fast_sig = use_fast_sig
            p = f"l{idx}"
            self.register_buffer("norm_in", torch.from_numpy(np.asarray(wdict[f"{p}.norm_in"], dtype=np.float32)).view(1, 896, 1, 1))
            self.register_buffer("norm_post", torch.from_numpy(np.asarray(wdict[f"{p}.norm_post"], dtype=np.float32)).view(1, 896, 1, 1))
            self.q = make_conv1x1(wdict[f"{p}.q.w"], wdict.get(f"{p}.q.b"))
            self.k = make_conv1x1(wdict[f"{p}.k.w"], wdict.get(f"{p}.k.b"))
            self.v = make_conv1x1(wdict[f"{p}.v.w"], wdict.get(f"{p}.v.b"))
            self.o = make_conv1x1(wdict[f"{p}.o.w"], wdict.get(f"{p}.o.b"))
            self.gate = make_conv1x1(wdict[f"{p}.gate.w"], wdict.get(f"{p}.gate.b"))
            self.up = make_conv1x1(wdict[f"{p}.up.w"], wdict.get(f"{p}.up.b"))
            self.down = make_conv1x1(wdict[f"{p}.down.w"], wdict.get(f"{p}.down.b"))
            self.register_buffer("rot_t", torch.from_numpy(np.asarray(wdict["rot_mat"], dtype=np.float32).T.copy()))

        def _silu(self, x):
            return silu_fast(x) if self.use_fast_sig else x * torch.sigmoid(x)

        def _apply_rope(self, t, cos, sin):
            return t * cos + torch.matmul(t, self.rot_t) * sin

        def forward_decode(self, x, past_k, past_v, cos, sin, mask):
            h = rmsnorm_4d(x, self.norm_in)
            q = self.q(h).view(1, 14, 64, 1).permute(0, 1, 3, 2)
            k = self.k(h).view(1, 2, 64, 1).permute(0, 1, 3, 2)
            v = self.v(h).view(1, 2, 64, 1).permute(0, 1, 3, 2)
            q = self._apply_rope(q, cos, sin)
            k = self._apply_rope(k, cos, sin)
            k_full = torch.cat([past_k, k], dim=2)
            v_full = torch.cat([past_v, v], dim=2)
            q_g = q.reshape(1, 2, 7, 64)
            scores = torch.matmul(q_g, k_full.transpose(-1, -2)).reshape(1, 14, 1, MING_DEC_CAPACITY + 1) * 0.125 + mask
            probs = F.softmax(scores, dim=-1).reshape(1, 2, 7, MING_DEC_CAPACITY + 1)
            attn = torch.matmul(probs, v_full).reshape(1, 14, 1, 64)
            # Iron Rule #6: direct permute into 4D [1, 896, 1, 1] for o_proj.
            attn_4d = attn.permute(0, 1, 3, 2).reshape(1, 896, 1, 1)
            x = x + self.o(attn_4d)
            h = rmsnorm_4d(x, self.norm_post)
            x = x + self.down(self._silu(self.gate(h)) * self.up(h))
            return x, k, v

        def forward_prefill(self, x, past_k, past_v, cos, sin, mask):
            h = rmsnorm_4d(x, self.norm_in)
            q = self.q(h).view(1, 14, 64, MING_PREFILL_WINDOW).permute(0, 1, 3, 2)
            k = self.k(h).view(1, 2, 64, MING_PREFILL_WINDOW).permute(0, 1, 3, 2)
            v = self.v(h).view(1, 2, 64, MING_PREFILL_WINDOW).permute(0, 1, 3, 2)
            q = self._apply_rope(q, cos, sin)
            k = self._apply_rope(k, cos, sin)
            k_full = torch.cat([past_k, k], dim=2)
            v_full = torch.cat([past_v, v], dim=2)
            total_len = MING_PREFILL_PREFIX + MING_PREFILL_WINDOW
            q_g = q.reshape(1, 2, 7 * MING_PREFILL_WINDOW, 64)
            scores = torch.matmul(q_g, k_full.transpose(-1, -2)).reshape(1, 14, MING_PREFILL_WINDOW, total_len) * 0.125 + mask
            probs = F.softmax(scores, dim=-1).reshape(1, 2, 7 * MING_PREFILL_WINDOW, total_len)
            attn = torch.matmul(probs, v_full).reshape(1, 14, MING_PREFILL_WINDOW, 64)
            attn_4d = attn.permute(0, 1, 3, 2).reshape(1, 896, 1, MING_PREFILL_WINDOW)
            x = x + self.o(attn_4d)
            h = rmsnorm_4d(x, self.norm_post)
            x = x + self.down(self._silu(self.gate(h)) * self.up(h))
            return x, k, v

        def forward_wave(self, x, cos, sin, mask):
            h = rmsnorm_4d(x, self.norm_in)
            q = self.q(h).view(1, 14, 64, MING_WAVE_HOPS).permute(0, 1, 3, 2)
            k = self.k(h).view(1, 2, 64, MING_WAVE_HOPS).permute(0, 1, 3, 2)
            v = self.v(h).view(1, 2, 64, MING_WAVE_HOPS).permute(0, 1, 3, 2)
            q = self._apply_rope(q, cos, sin)
            k = self._apply_rope(k, cos, sin)
            q_g = q.reshape(1, 2, 7 * MING_WAVE_HOPS, 64)
            scores = torch.matmul(q_g, k.transpose(-1, -2)).reshape(1, 14, MING_WAVE_HOPS, MING_WAVE_HOPS) * 0.125 + mask
            probs = F.softmax(scores, dim=-1).reshape(1, 2, 7 * MING_WAVE_HOPS, MING_WAVE_HOPS)
            attn = torch.matmul(probs, v).reshape(1, 14, MING_WAVE_HOPS, 64)
            attn_4d = attn.permute(0, 1, 3, 2).reshape(1, 896, 1, MING_WAVE_HOPS)
            x = x + self.o(attn_4d)
            h = rmsnorm_4d(x, self.norm_post)
            x = x + self.down(self._silu(self.gate(h)) * self.up(h))
            return x

    return _QwenLayer4D


def _build_dit_block_class():
    torch, nn, F = _require_torch()

    class _DitBlock4D(nn.Module):
        def __init__(self, wdict: Mapping[str, np.ndarray], idx: int, seq_len: int, batch_b: int):
            super().__init__()
            self.seq_len = seq_len
            self.batch_b = batch_b
            p = f"l{idx}"
            self.register_buffer("norm1", torch.from_numpy(np.asarray(wdict[f"{p}.norm1"], dtype=np.float32)).view(1, 1024, 1, 1))
            self.register_buffer("norm2", torch.from_numpy(np.asarray(wdict[f"{p}.norm2"], dtype=np.float32)).view(1, 1024, 1, 1))
            self.q = make_conv1x1(wdict[f"{p}.q.w"], wdict.get(f"{p}.q.b"))
            self.k = make_conv1x1(wdict[f"{p}.k.w"], wdict.get(f"{p}.k.b"))
            self.v = make_conv1x1(wdict[f"{p}.v.w"], wdict.get(f"{p}.v.b"))
            self.o = make_conv1x1(wdict[f"{p}.o.w"], wdict.get(f"{p}.o.b"))
            self.fc1 = make_conv1x1(wdict[f"{p}.fc1.w"], wdict.get(f"{p}.fc1.b"))
            self.fc2 = make_conv1x1(wdict[f"{p}.fc2.w"], wdict.get(f"{p}.fc2.b"))
            self.register_buffer("rot_t", torch.from_numpy(np.asarray(wdict["rot_mat"], dtype=np.float32).T.copy()))
            self.register_buffer("cos", torch.from_numpy(np.asarray(wdict["rope_cos"], dtype=np.float32)).view(1, 1, seq_len, 64))
            self.register_buffer("sin", torch.from_numpy(np.asarray(wdict["rope_sin"], dtype=np.float32)).view(1, 1, seq_len, 64))

        def forward(self, x):
            bsz, seq = self.batch_b, self.seq_len
            h = rmsnorm_4d(x, self.norm1)
            q = self.q(h).view(1, 16, 64, bsz, seq).permute(3, 1, 4, 2, 0).squeeze(-1)
            k = self.k(h).view(1, 16, 64, bsz, seq).permute(3, 1, 4, 2, 0).squeeze(-1)
            v = self.v(h).view(1, 16, 64, bsz, seq).permute(3, 1, 4, 2, 0).squeeze(-1)
            q = q * self.cos + torch.matmul(q, self.rot_t) * self.sin
            k = k * self.cos + torch.matmul(k, self.rot_t) * self.sin
            scores = torch.matmul(q * 0.3535533845424652, (k * 0.3535533845424652).transpose(-1, -2))
            probs = F.softmax(scores, dim=-1)
            attn = torch.matmul(probs, v)
            attn_4d = attn.permute(1, 3, 0, 2).reshape(1, 1024, 1, bsz * seq)
            x = x + self.o(attn_4d)
            h = rmsnorm_4d(x, self.norm2)
            return x + self.fc2(gelu_tanh_op(self.fc1(h)))

    return _DitBlock4D


def MingDecodeShard4D(
    wdict_or_list: Mapping[str, np.ndarray] | Sequence[Mapping[str, np.ndarray]],
    use_fast_sig: bool = True,
):
    """Build 4D ANE Ming LM decode shard (`x:[1,896,1,1]`, `past:[1,16,383,64]` -> `hidden`, `kv`)."""
    torch, nn, _ = _require_torch()
    layer_cls = _build_qwen_layer_class()
    wdicts = [wdict_or_list] if isinstance(wdict_or_list, Mapping) else list(wdict_or_list)

    class _MingDecodeShard4D(nn.Module):
        def __init__(self):
            super().__init__()
            layers = []
            for wd in wdicts:
                for i in range(4):
                    layers.append(layer_cls(wd, i, use_fast_sig=use_fast_sig))
            self.layers = nn.ModuleList(layers)

        def forward(self, x, past, cos, sin, mask):
            kvs = []
            for idx, layer in enumerate(self.layers):
                pk = past[:, 4 * idx : 4 * idx + 2, :, :]
                pv = past[:, 4 * idx + 2 : 4 * idx + 4, :, :]
                x, k, v = layer.forward_decode(x, pk, pv, cos, sin, mask)
                kvs.append(k)
                kvs.append(v)
            return x, torch.cat(kvs, dim=1)

    return _MingDecodeShard4D().eval()


def MingPrefillShard4D(
    wdict: Mapping[str, np.ndarray],
    use_fast_sig: bool = True,
):
    """Build 4D ANE Ming LM prefill shard (`input:[1,896,1,128]`, `past:[1,16,40,64]` -> `hidden`, `kv`)."""
    torch, nn, _ = _require_torch()
    layer_cls = _build_qwen_layer_class()

    class _MingPrefillShard4D(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([layer_cls(wdict, i, use_fast_sig=use_fast_sig) for i in range(4)])
            self.register_buffer("cos", torch.from_numpy(np.asarray(wdict["rope_cos"], dtype=np.float32)).view(1, 1, MING_PREFILL_WINDOW, 64))
            self.register_buffer("sin", torch.from_numpy(np.asarray(wdict["rope_sin"], dtype=np.float32)).view(1, 1, MING_PREFILL_WINDOW, 64))
            self.register_buffer(
                "mask",
                torch.from_numpy(np.asarray(wdict["causal_mask"], dtype=np.float32)).view(
                    1, 1, MING_PREFILL_WINDOW, MING_PREFILL_PREFIX + MING_PREFILL_WINDOW
                ),
            )

        def forward(self, input_x, past):
            kvs = []
            x = input_x
            for idx, layer in enumerate(self.layers):
                pk = past[:, 4 * idx : 4 * idx + 2, :, :]
                pv = past[:, 4 * idx + 2 : 4 * idx + 4, :, :]
                x, k, v = layer.forward_prefill(x, pk, pv, self.cos, self.sin, self.mask)
                kvs.append(k)
                kvs.append(v)
            return x, torch.cat(kvs, dim=1)

    return _MingPrefillShard4D().eval()


def MingDit4D(
    wdict: Mapping[str, np.ndarray],
    use_fast_sig: bool = True,
):
    """Build 4D ANE Ming Flow DiT keeping CFG `batch=2` and `cond + guidance * (cond - uncond)`."""
    torch, nn, _ = _require_torch()
    blk_cls = _build_dit_block_class()

    class _MingDit4D(nn.Module):
        def __init__(self):
            super().__init__()
            self.use_fast_sig = use_fast_sig
            self.register_buffer("uncond_c", torch.from_numpy(np.asarray(wdict["uncond_c"], dtype=np.float32)).view(1, 896, 1, 1))
            self.register_buffer("time_freqs", torch.from_numpy(np.asarray(wdict["time_freqs"], dtype=np.float32)).view(1, 128, 1, 1))
            self.time0 = make_conv1x1(wdict["time0.w"], wdict["time0.b"])
            self.time2 = make_conv1x1(wdict["time2.w"], wdict["time2.b"])
            self.x_emb = make_conv1x1(wdict["x_emb.w"], wdict["x_emb.b"])
            self.prev_emb = make_conv1x1(wdict["prev_emb.w"], wdict["prev_emb.b"])
            self.c_emb = make_conv1x1(wdict["c_emb.w"], wdict["c_emb.b"])
            self.blocks = nn.ModuleList([blk_cls(wdict, i, seq_len=3, batch_b=2) for i in range(8)])
            self.register_buffer("final_norm", torch.from_numpy(np.asarray(wdict["final.norm"], dtype=np.float32)).view(1, 1024, 1, 1))
            self.final_lin = make_conv1x1(wdict["final.w"], wdict["final.b"])

        def forward(self, latent, time_in, condition, previous, guidance):
            t_scaled = time_in * 1000.0 * self.time_freqs
            t_feat = torch.cat([torch.sin(t_scaled), torch.cos(t_scaled)], dim=1)
            t0 = self.time0(t_feat)
            t_act = silu_fast(t0) if self.use_fast_sig else t0 * torch.sigmoid(t0)
            t_emb = self.time2(t_act)

            x_b = torch.cat([latent, latent], dim=3)
            p_b = torch.cat([previous, previous], dim=3)
            c_b = torch.cat([condition, self.uncond_c], dim=3)

            xe = self.x_emb(x_b)
            pe = self.prev_emb(p_b)
            ce = self.c_emb(c_b) + torch.cat([t_emb, t_emb], dim=3)

            b0 = torch.cat([ce[:, :, :, 0:1], pe[:, :, :, 0:1], xe[:, :, :, 0:1]], dim=3)
            b1 = torch.cat([ce[:, :, :, 1:2], pe[:, :, :, 1:2], xe[:, :, :, 1:2]], dim=3)
            x = torch.cat([b0, b1], dim=3)

            for blk in self.blocks:
                x = blk(x)
            out = self.final_lin(rmsnorm_4d(x, self.final_norm))
            cond_v = out[:, :, :, 2:3]
            uncond_v = out[:, :, :, 5:6]
            return cond_v + guidance * (cond_v - uncond_v)

    return _MingDit4D().eval()


def MingFeedback4D(
    wdict: Mapping[str, np.ndarray],
    cls_first: bool = True,
):
    """Build 4D ANE Ming Feedback Transformer (`latent:[1,64,1,1]` -> `embedding:[1,896,1,1]`)."""
    torch, nn, _ = _require_torch()
    blk_cls = _build_dit_block_class()

    class _MingFeedback4D(nn.Module):
        def __init__(self):
            super().__init__()
            self.cls_first = cls_first
            self.register_buffer("cls_tok", torch.from_numpy(np.asarray(wdict["cls_tok"], dtype=np.float32)).view(1, 1024, 1, 1))
            self.x_emb = make_conv1x1(wdict["x_emb.w"], wdict["x_emb.b"])
            self.blocks = nn.ModuleList([blk_cls(wdict, i, seq_len=2, batch_b=1) for i in range(8)])
            self.register_buffer("final_norm", torch.from_numpy(np.asarray(wdict["final.norm"], dtype=np.float32)).view(1, 1024, 1, 1))
            self.final_lin = make_conv1x1(wdict["final.w"], wdict["final.b"])

        def forward(self, latent):
            xe = self.x_emb(latent)
            x = torch.cat([self.cls_tok, xe], dim=3) if self.cls_first else torch.cat([xe, self.cls_tok], dim=3)
            for blk in self.blocks:
                x = blk(x)
            out = self.final_lin(rmsnorm_4d(x, self.final_norm))
            return out[:, :, :, 0:1]

    return _MingFeedback4D().eval()


def MingWaveShard4D(
    wdict_or_list: Mapping[str, np.ndarray] | Sequence[Mapping[str, np.ndarray]],
    *,
    has_final_head: bool = False,
    use_fast_sig: bool = True,
):
    """Build 4D ANE Ming AudioVAE shard (`input:[1,896,1,160]` -> `output:[1,896|3530,1,160]`)."""
    torch, nn, _ = _require_torch()
    layer_cls = _build_qwen_layer_class()
    wdicts = [wdict_or_list] if isinstance(wdict_or_list, Mapping) else list(wdict_or_list)

    class _MingWaveShard4D(nn.Module):
        def __init__(self):
            super().__init__()
            layers = []
            for wd in wdicts:
                for i in range(4):
                    layers.append(layer_cls(wd, i, use_fast_sig=use_fast_sig))
            self.layers = nn.ModuleList(layers)
            self.register_buffer("cos", torch.from_numpy(np.asarray(wdicts[0]["rope_cos"], dtype=np.float32)).view(1, 1, MING_WAVE_HOPS, 64))
            self.register_buffer("sin", torch.from_numpy(np.asarray(wdicts[0]["rope_sin"], dtype=np.float32)).view(1, 1, MING_WAVE_HOPS, 64))
            self.register_buffer("mask", torch.from_numpy(np.asarray(wdicts[0]["causal_mask"], dtype=np.float32)).view(1, 1, MING_WAVE_HOPS, MING_WAVE_HOPS))
            self.has_final_head = has_final_head
            if has_final_head:
                self.register_buffer("final_norm", torch.from_numpy(np.asarray(wdicts[-1]["final.norm"], dtype=np.float32)).view(1, 896, 1, 1))
                self.final_head = make_conv1x1(wdicts[-1]["final.w"], wdicts[-1]["final.b"])

        def forward(self, input_x):
            x = input_x
            for layer in self.layers:
                x = layer.forward_wave(x, self.cos, self.sin, self.mask)
            if self.has_final_head:
                x = self.final_head(rmsnorm_4d(x, self.final_norm))
            return x

    return _MingWaveShard4D().eval()
