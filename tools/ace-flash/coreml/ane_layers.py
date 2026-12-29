"""Clean Apple Silicon ANE CoreML layer builders (8 iron rules enforced).

Defers all `torch`, `coremltools`, `gguf`, and `safetensors` imports until runtime
so the module imports cleanly in Linux CI environments without CoreML dependencies.

All layers implement the 8 empirically verified M3 Pro (`h15g`) / M4 Pro (`h16s`) rules:
  1. 4D `[1, C, 1, N]` + `1x1 Conv2d` for all linear projections
  2. Uniform FP16 I/O across every ANE subgraph boundary
  3. Static `index_select` (no 4D `reverse`/`flip`), `maximum(x, -x)` (no `abs()`),
     finite `clamp` bounds (no unbounded `clip`), explicit `valid_mask` on GDN `q`/`k`
  4. `fix_dead_zero_rows(..., eps=1e-4)` before quantization (no FP16 `0/0` NaN)
  5. Strict `.cpuAndNeuralEngine` compute units (never `.all`)
  6. Direct `.permute(0, 2, 1).reshape(1, C, 1, n)` into `o_proj`
  7. 4-op exp-based `silu_fast` / `sigmoid_fast` (eliminates ANE `0.015` LUT error floor)
  8. Safe-envelope shard sizes: LM `6x4L` (`LUT6_g32`), DiT `6x4L` (`INT8_ch`),
     DSpark `5L` (`LUT6_g32`), DSpark append (`FP16`), `head_raw`/`head` (`W8` / `INT8_ch`)
"""

from __future__ import annotations

import math
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .quant_rules import DEAD_ZERO_ROW_EPS, fix_dead_zero_rows, validate_mil_program, validate_safe_envelope

LM_MUSIC_FIRST = 248077
LM_VOCAB = 32768
DSPARK_SHARD_TAP_LAYER: dict[int, int | None] = {0: 1, 1: 6, 2: None, 3: None, 4: 18, 5: 21}
DEFAULT_ALIGN_ATTN_SHARD = 4
DEFAULT_ALIGN_ATTN_HEAD = 4
DEFAULT_ALIGN_PREFIX_CAP = 512


def _require_torch():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    return torch, nn, F


def _require_coremltools():
    import coremltools as ct
    import coremltools.optimize.coreml as cto
    from coremltools.models.utils import MultiFunctionDescriptor, save_multifunction

    return ct, cto, MultiFunctionDescriptor, save_multifunction


def _get_w_tensor(weights: Mapping[str, Any], key: str):
    import gguf

    torch, _, _ = _require_torch()
    t = weights[key]
    if hasattr(t, "tensor_type"):
        arr = gguf.dequantize(t.data, t.tensor_type).astype(np.float32, copy=True)
    else:
        arr = np.array(t, dtype=np.float32, copy=True)
    return torch.from_numpy(arr)


def sigmoid_fast(x):
    """ANE-safe exp-based sigmoid avoiding the built-in `0.015` LUT error floor (Iron Rule #7)."""
    torch, _, _ = _require_torch()
    ax = torch.maximum(x, -x)
    e_neg = torch.exp(torch.clamp(-ax, min=-14.0, max=0.0))
    num = torch.exp(torch.clamp(x, min=-14.0, max=0.0))
    return num / (1.0 + e_neg)


def silu_fast(x):
    """ANE-safe exp-based SiLU matching `sigmoid_fast` precision (~66 dB)."""
    return x * sigmoid_fast(x)


def softplus_ane(a):
    """ANE-safe softplus avoiding MIL `conv+add+abs` fusion bug (Iron Rule #3b)."""
    torch, _, _ = _require_torch()
    abs_a = torch.maximum(a, -a)
    neg_clamped = torch.maximum(-abs_a, torch.full_like(a, -14.0))
    return torch.maximum(a, torch.zeros_like(a)) + torch.log(1.0 + torch.exp(neg_clamped))


def rms_norm_ane(x, weight, eps: float = 1e-6, dim: int = 1, gain: float = 1.0):
    """ANE-safe FP16 RMSNorm using `maximum(x, -x)` and finite `clamp` bounds."""
    torch, _, _ = _require_torch()
    rmax = torch.maximum(x, -x).amax(dim=dim, keepdim=True)
    scale = torch.clamp(rmax * 0.25, min=1.0 / 64.0, max=16384.0)
    u = x / scale
    power = (u * u).mean(dim=dim, keepdim=True)
    eps_s = (math.sqrt(eps) * gain) / scale
    y = u / torch.sqrt(power + eps_s * eps_s)
    return y * weight if weight is not None else y


def make_conv1x1(w_nk, bias=None, eps: float = DEAD_ZERO_ROW_EPS):
    """Build a 4D `1x1 Conv2d` replacing 2D `nn.Linear` with dead-zero-row guard (Iron Rules #1, #4)."""
    torch, nn, _ = _require_torch()
    w_clean = fix_dead_zero_rows(w_nk, eps=eps)
    conv = nn.Conv2d(w_clean.shape[1], w_clean.shape[0], 1, bias=(bias is not None))
    with torch.no_grad():
        conv.weight.copy_(w_clean.unsqueeze(-1).unsqueeze(-1))
        if bias is not None:
            conv.bias.copy_(bias)
    return conv


def _build_wy_buffers(mod, m: int, prefix: str = "wy") -> None:
    torch, _, _ = _require_torch()
    lower = np.tril(np.ones((m, m), dtype=np.float32))
    mod.register_buffer(f"{prefix}_lower", torch.from_numpy(lower))
    mod.register_buffer(f"{prefix}_strict_lower", torch.from_numpy(-np.tril(lower, -1)))
    rows, cols = np.indices((m, m))
    mod.register_buffer(f"{prefix}_eye", torch.from_numpy(np.eye(m, dtype=np.float32)))
    mod.register_buffer(
        f"{prefix}_lvl0",
        torch.from_numpy((np.tril(lower, -1) * (rows // 2 == cols // 2)).astype(np.float32)),
    )
    levels = (m - 1).bit_length()
    for lv in range(1, levels):
        half = 2**lv
        cross = ((rows // (2 * half) == cols // (2 * half)) & (rows // half > cols // half)).astype(
            np.float32
        )
        mod.register_buffer(f"{prefix}_cross_{lv}", torch.from_numpy(cross))
    setattr(mod, f"{prefix}_levels", levels)


def _run_wy_chunk(mod, q, k, v, b, rate, state, m: int, prefix: str = "wy"):
    torch, _, _ = _require_torch()
    if m == 1:
        decay = torch.exp(torch.clamp(rate, min=-14.0, max=0.0)).reshape(16, 1, 1)
        if state is None:
            new_st = torch.matmul(k.transpose(1, 2), b * v)
        else:
            old = state * decay
            new_st = old + torch.matmul(k.transpose(1, 2), b * (v - torch.matmul(k, old)))
        return torch.matmul(q, new_st) * (128.0**-0.5), new_st, None

    wy_lower = getattr(mod, f"{prefix}_lower")
    wy_strict_lower = getattr(mod, f"{prefix}_strict_lower")
    wy_eye = getattr(mod, f"{prefix}_eye")
    wy_lvl0 = getattr(mod, f"{prefix}_lvl0")
    wy_levels = getattr(mod, f"{prefix}_levels")

    wy_prefix = torch.matmul(wy_lower, rate).transpose(0, 1).unsqueeze(-1)
    damping = torch.exp(torch.clamp(wy_prefix, min=-14.0, max=0.0))
    gaps = torch.exp(torch.clamp(wy_prefix - wy_prefix.transpose(1, 2), min=-14.0, max=0.0))
    wm = gaps * wy_lower
    kt = k.transpose(1, 2)
    rhs = b * v if state is None else b * (v - damping * torch.matmul(k, state))
    coeff = torch.matmul(k, kt) * gaps * wy_strict_lower * b
    inv = coeff * wy_lvl0 + wy_eye
    for lv in range(1, wy_levels):
        inv = inv + torch.matmul(torch.matmul(inv, coeff * getattr(mod, f"{prefix}_cross_{lv}")), inv)
    updates = torch.matmul(inv, rhs)
    att = torch.matmul(q, kt) * wm
    if state is None:
        out = torch.matmul(att, updates)
        final = torch.matmul(kt * wm[:, m - 1 : m, :], updates)
    else:
        out = damping * torch.matmul(q, state) + torch.matmul(att, updates)
        final = state * damping[:, m - 1 : m, :] + torch.matmul(kt * wm[:, m - 1 : m, :], updates)
    return out * (128.0**-0.5), final, (k, updates, damping, wm)


def build_dit_shard_module(weights: Mapping[str, Any], start: int, end: int, *, dit_seq: int, frames: int):
    """Build a clean 4L DiT shard (`dit{0,1,2}_{a,b}`) enforcing all 8 ANE iron rules."""
    torch, nn, F = _require_torch()

    class _DitLayer(nn.Module):
        def __init__(self, idx: int, n: int, fr: int, chunk_size: int = 64):
            super().__init__()
            # Use chunk_size=128 when divisible (e.g. dit_seq=768 -> 6 WY chunks instead of 12),
            # keeping 4L Refiner shards (dit2_a/b) comfortably below the 5500 MIL-op safe ceiling
            # while matching chunk_size=64 at >104 dB FP32 / >41 dB FP16.
            if n >= 128 and n % 128 == 0:
                chunk_size = 128
            self.idx, self.n, self.frames, self.chunk_size = idx, n, fr, chunk_size
            self.is_attn = idx % 4 == 3
            self.reverse = (not self.is_attn) and (idx % 2 == 1)
            self.has_refine = idx >= 18
            p = f"dit/model.transformer.layers.{idx}."
            w = lambda k: _get_w_tensor(weights, p + k)
            wb = lambda k: _get_w_tensor(weights, p + k) if (p + k) in weights else None
            self.register_buffer("in_norm", (w("input_layernorm.weight") + 1.0).view(1, 2048, 1, 1))
            self.register_buffer("post_norm", (w("post_attention_layernorm.weight") + 1.0).view(1, 2048, 1, 1))
            if self.is_attn:
                self.q_proj = make_conv1x1(w("self_attn.q_proj.weight"), wb("self_attn.q_proj.bias"))
                self.k_proj = make_conv1x1(w("self_attn.k_proj.weight"), wb("self_attn.k_proj.bias"))
                self.v_proj = make_conv1x1(w("self_attn.v_proj.weight"), wb("self_attn.v_proj.bias"))
                self.o_proj = make_conv1x1(w("self_attn.o_proj.weight"), wb("self_attn.o_proj.bias"))
                self.register_buffer("q_norm", w("self_attn.q_norm.weight") + 1.0)
                self.register_buffer("k_norm", w("self_attn.k_norm.weight") + 1.0)
                angles = np.outer(np.arange(n, dtype=np.float32), 1e7 ** (-np.arange(32, dtype=np.float32) / 32.0))
                self.register_buffer("rope_cos", torch.from_numpy(np.cos(angles).astype(np.float32)).unsqueeze(0))
                self.register_buffer("rope_sin", torch.from_numpy(np.sin(angles).astype(np.float32)).unsqueeze(0))
            else:
                self.in_proj_qkv = make_conv1x1(w("linear_attn.in_proj_qkv.weight"))
                self.in_proj_b = make_conv1x1(w("linear_attn.in_proj_b.weight"))
                self.in_proj_a = make_conv1x1(w("linear_attn.in_proj_a.weight"))
                self.in_proj_z = make_conv1x1(w("linear_attn.in_proj_z.weight"))
                self.out_proj = make_conv1x1(w("linear_attn.out_proj.weight"))
                self.conv = nn.Conv2d(6144, 6144, (1, 4), groups=6144, bias=False)
                with torch.no_grad():
                    self.conv.weight.copy_(w("linear_attn.conv1d.weight").reshape(6144, 1, 1, 4))
                self.register_buffer("dt_bias", w("linear_attn.dt_bias").view(1, 16, 1, 1))
                self.register_buffer("neg_exp_A", (-torch.exp(w("linear_attn.A_log"))).view(1, 16, 1, 1))
                self.register_buffer("gdn_norm", w("linear_attn.norm.weight"))
                _build_wy_buffers(self, chunk_size)
                tail_m = n % chunk_size
                if tail_m > 1:
                    _build_wy_buffers(self, tail_m, prefix="wy_tail")
                # Iron Rule #3a: static reverse index instead of 4D torch.flip / MIL reverse.
                self.register_buffer("rev_idx", torch.arange(n - 1, -1, -1, dtype=torch.long))
            if self.has_refine:
                heads = 8 if self.is_attn else 16
                d = 2048 // heads
                self.register_buffer("ref_k", w("refiner_key").reshape(16, heads, d).permute(1, 0, 2).contiguous())
                self.register_buffer("ref_v", w("refiner_value").reshape(16, heads, d).permute(1, 0, 2).contiguous())
                self.register_buffer("ref_scale", w("refiner_scale"))
                rmask = torch.zeros(1, 1, 1, n, dtype=torch.float32)
                rmask[0, 0, 0, n - fr :] = 1.0
                self.register_buffer("ref_mask", rmask)
                if self.is_attn:
                    offset = n - fr
                    neg_ang = np.outer(
                        -np.arange(offset, dtype=np.float32), 1e7 ** (-np.arange(32, dtype=np.float32) / 32.0)
                    )
                    self.register_buffer("ref_c_neg", torch.from_numpy(np.cos(neg_ang).astype(np.float32)))
                    self.register_buffer("ref_s_neg", torch.from_numpy(np.sin(neg_ang).astype(np.float32)))
            self.gate_proj = make_conv1x1(w("mlp.gate_proj.weight"))
            self.up_proj = make_conv1x1(w("mlp.up_proj.weight"))
            self.down_proj = make_conv1x1(w("mlp.down_proj.weight"))

        def forward(self, x, valid_mask):
            n = self.n
            y = rms_norm_ane(x, self.in_norm, dim=1)
            if self.is_attn:
                qg = self.q_proj(y).squeeze(0).squeeze(1).transpose(0, 1).reshape(n, 8, 512)
                q = rms_norm_ane(qg[:, :, :256].transpose(0, 1), self.q_norm, dim=-1)
                gate = qg[:, :, 256:].transpose(0, 1)
                q = torch.cat(
                    [
                        q[:, :, :32] * self.rope_cos - q[:, :, 32:64] * self.rope_sin,
                        q[:, :, 32:64] * self.rope_cos + q[:, :, :32] * self.rope_sin,
                        q[:, :, 64:],
                    ],
                    dim=2,
                )
                k = rms_norm_ane(
                    self.k_proj(y).squeeze(0).squeeze(1).transpose(0, 1).reshape(n, 2, 256).transpose(0, 1),
                    self.k_norm,
                    dim=-1,
                )
                k = torch.cat(
                    [
                        k[:, :, :32] * self.rope_cos - k[:, :, 32:64] * self.rope_sin,
                        k[:, :, 32:64] * self.rope_cos + k[:, :, :32] * self.rope_sin,
                        k[:, :, 64:],
                    ],
                    dim=2,
                )
                v = self.v_proj(y).squeeze(0).squeeze(1).transpose(0, 1).reshape(n, 2, 256).transpose(0, 1)
                k = k.repeat_interleave(4, dim=0)
                v = v.repeat_interleave(4, dim=0)
                vm_1d = valid_mask.reshape(1, 1, n)
                logits = torch.matmul(q, k.transpose(1, 2)) * (256.0**-0.5) + (vm_1d - 1.0) * 10000.0
                gated = torch.matmul(torch.softmax(logits, dim=-1), v) * sigmoid_fast(gate)
                # Iron Rule #6: direct permute->reshape avoids ANE n==head_dim scramble.
                out = self.o_proj(gated.permute(0, 2, 1).reshape(1, 2048, 1, n)) * valid_mask
                q_ref = q
            else:
                vm = valid_mask
                if self.reverse:
                    y = torch.index_select(y, 3, self.rev_idx)
                    vm = torch.index_select(vm, 3, self.rev_idx)
                mixed = silu_fast(self.conv(F.pad(self.in_proj_qkv(y) * vm, (3, 0, 0, 0)))) * vm
                m_seq = mixed.squeeze(0).squeeze(1).transpose(0, 1)
                q0 = m_seq[:, 0:2048].reshape(n, 16, 128).transpose(0, 1)
                k0 = m_seq[:, 2048:4096].reshape(n, 16, 128).transpose(0, 1)
                v = m_seq[:, 4096:6144].reshape(n, 16, 128).transpose(0, 1)
                vm_h = vm.reshape(1, n, 1)
                q = (q0 / torch.sqrt(torch.clamp((q0 * q0).sum(-1, keepdim=True), min=1e-4, max=65000.0))) * vm_h
                k = (k0 / torch.sqrt(torch.clamp((k0 * k0).sum(-1, keepdim=True), min=1e-4, max=65000.0))) * vm_h
                b_seq = (sigmoid_fast(self.in_proj_b(y)) * vm).squeeze(0).squeeze(1).unsqueeze(-1)
                rate_seq = (
                    (softplus_ane(self.in_proj_a(y) + self.dt_bias) * self.neg_exp_A * vm)
                    .squeeze(0)
                    .squeeze(1)
                    .transpose(0, 1)
                )
                chunks, st = [], None
                for s in range(0, n, self.chunk_size):
                    cur_m = min(self.chunk_size, n - s)
                    wy_prefix = "wy" if cur_m == self.chunk_size else "wy_tail"
                    oc, st, _ = _run_wy_chunk(
                        self,
                        q[:, s : s + cur_m],
                        k[:, s : s + cur_m],
                        v[:, s : s + cur_m],
                        b_seq[:, s : s + cur_m],
                        rate_seq[s : s + cur_m],
                        st,
                        cur_m,
                        prefix=wy_prefix,
                    )
                    chunks.append(oc)
                out_g = (
                    rms_norm_ane(torch.cat(chunks, dim=1), self.gdn_norm, dim=-1)
                    .permute(0, 2, 1)
                    .reshape(1, 2048, 1, n)
                )
                z = silu_fast(self.in_proj_z(y))
                out = self.out_proj(out_g * z)
                if self.reverse:
                    out = torch.index_select(out, 3, self.rev_idx)
                    q0 = torch.index_select(q0, 1, self.rev_idx)
                out = out * valid_mask
                q_ref = q0

            if self.has_refine:
                d = 256 if self.is_attn else 128
                if self.is_attn:
                    offset = n - self.frames
                    m_pre = valid_mask[0, 0, 0, :offset]
                    m_prev = F.pad(m_pre[:-1], (1, 0))
                    is_first = (m_pre * (1.0 - m_prev)).unsqueeze(0)
                    c_neg = torch.matmul(is_first, self.ref_c_neg).unsqueeze(0)
                    s_neg = torch.matmul(is_first, self.ref_s_neg).unsqueeze(0)
                    q_ref = torch.cat(
                        [
                            q_ref[:, :, :32] * c_neg - q_ref[:, :, 32:64] * s_neg,
                            q_ref[:, :, 32:64] * c_neg + q_ref[:, :, :32] * s_neg,
                            q_ref[:, :, 64:],
                        ],
                        dim=2,
                    )
                logits = torch.matmul(q_ref, self.ref_k.transpose(1, 2)) * (d**-0.5)
                upd = torch.matmul(torch.softmax(logits, dim=-1), self.ref_v).permute(0, 2, 1).reshape(1, 2048, 1, n)
                out = out + upd * self.ref_scale * self.ref_mask

            x = x + out
            y2 = rms_norm_ane(x, self.post_norm, dim=1)
            h = silu_fast(self.gate_proj(y2)) * self.up_proj(y2)
            return (x + self.down_proj(h)) * valid_mask

    class _DitShard(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([_DitLayer(i, dit_seq, frames) for i in range(start, end)])

        def forward(self, x, valid_mask):
            for layer in self.layers:
                x = layer(x, valid_mask)
            return x

    return _DitShard().eval()


def build_lm_shard_module(
    weights: Mapping[str, Any],
    shard_idx: int,
    n: int,
    *,
    capacity: int,
    emit_verify: bool,
    emit_align_attn_head: int | None = None,
    align_prefix_cap: int | None = None,
):
    """Build a clean 4L Music LM shard (`music0..5`) with uniform FP16 4D I/O."""
    if (emit_align_attn_head is None) != (align_prefix_cap is None):
        raise ValueError("emit_align_attn_head and align_prefix_cap must both be set or both be None")
    if emit_align_attn_head is not None:
        if not (0 <= emit_align_attn_head < 8):
            raise ValueError(f"emit_align_attn_head={emit_align_attn_head} out of range 0..8")
        assert align_prefix_cap is not None
        if not (0 < align_prefix_cap <= capacity):
            raise ValueError(f"align_prefix_cap={align_prefix_cap} out of range 1..={capacity}")
    torch, nn, _ = _require_torch()

    class _LmShard4(nn.Module):
        def __init__(self):
            super().__init__()
            self.shard_idx, self.n, self.cap, self.emit_verify = shard_idx, n, capacity, emit_verify
            self.emit_align_attn_head = emit_align_attn_head
            self.align_prefix_cap = align_prefix_cap
            self.tap_global_layer = DSPARK_SHARD_TAP_LAYER[shard_idx] if emit_verify else None
            self.start = shard_idx * 4
            if n > 1:
                _build_wy_buffers(self, n)
            self.blocks = nn.ModuleList()
            for i in range(self.start, self.start + 4):
                p = f"lm/model.language_model.layers.{i}."
                w = lambda k: _get_w_tensor(weights, p + k)
                blk = nn.Module()
                blk.global_idx = i
                blk.is_attn = i % 4 == 3
                blk.register_buffer("in_norm", (w("input_layernorm.weight") + 1.0).view(1, 2048, 1, 1))
                blk.register_buffer("post_norm", (w("post_attention_layernorm.weight") + 1.0).view(1, 2048, 1, 1))
                if blk.is_attn:
                    blk.q_proj = make_conv1x1(w("self_attn.q_proj.weight"))
                    blk.k_proj = make_conv1x1(w("self_attn.k_proj.weight"))
                    blk.v_proj = make_conv1x1(w("self_attn.v_proj.weight"))
                    blk.o_proj = make_conv1x1(w("self_attn.o_proj.weight"))
                    blk.register_buffer("q_norm", w("self_attn.q_norm.weight") + 1.0)
                    blk.register_buffer("k_norm", w("self_attn.k_norm.weight") + 1.0)
                else:
                    blk.in_proj_qkv = make_conv1x1(w("linear_attn.in_proj_qkv.weight"))
                    blk.in_proj_b = make_conv1x1(w("linear_attn.in_proj_b.weight"))
                    blk.in_proj_a = make_conv1x1(w("linear_attn.in_proj_a.weight"))
                    blk.in_proj_z = make_conv1x1(w("linear_attn.in_proj_z.weight"))
                    blk.out_proj = make_conv1x1(w("linear_attn.out_proj.weight"))
                    blk.conv = nn.Conv2d(6144, 6144, (1, 4), groups=6144, bias=False)
                    with torch.no_grad():
                        blk.conv.weight.copy_(w("linear_attn.conv1d.weight").reshape(6144, 1, 1, 4))
                    blk.register_buffer("dt_bias", w("linear_attn.dt_bias").view(1, 16, 1, 1))
                    blk.register_buffer("neg_exp_A", (-torch.exp(w("linear_attn.A_log"))).view(1, 16, 1, 1))
                    blk.register_buffer("gdn_norm", w("linear_attn.norm.weight"))
                blk.gate_proj = make_conv1x1(w("mlp.gate_proj.weight"))
                blk.up_proj = make_conv1x1(w("mlp.up_proj.weight"))
                blk.down_proj = make_conv1x1(w("mlp.down_proj.weight"))
                self.blocks.append(blk)

        def forward(self, hidden_in, rope_cos, rope_sin, attn_mask, c0, c1, c2, g0, g1, g2, k_in, v_in):
            x, seq_n = hidden_in, self.n
            cs, gs = [c0, c1, c2], [g0, g1, g2]
            nc, ng, trs = [], [], []
            gi = 0
            k_new = v_new = None
            align_out = None
            tap_out = x
            for blk in self.blocks:
                y = rms_norm_ane(x, blk.in_norm, dim=1)
                if not blk.is_attn:
                    m_4d = blk.in_proj_qkv(y)
                    win = torch.cat([cs[gi], m_4d], dim=3)
                    nc.append(win[:, :, :, -3:])
                    mixed = silu_fast(blk.conv(win))
                    # Pure-4D slice + distinct-dim transpose(1, 2) avoids Bug #10 equal-dim
                    # 3D [16, 16, 128] transpose(0, 1) on prefill_16 (M1 H13G).
                    q0 = mixed[:, 0:2048, 0, :].reshape(16, 128, seq_n).transpose(1, 2)
                    k0 = mixed[:, 2048:4096, 0, :].reshape(16, 128, seq_n).transpose(1, 2)
                    v = mixed[:, 4096:6144, 0, :].reshape(16, 128, seq_n).transpose(1, 2)
                    q = q0 / torch.sqrt(torch.clamp((q0 * q0).sum(-1, keepdim=True), min=1e-4, max=65000.0))
                    k = k0 / torch.sqrt(torch.clamp((k0 * k0).sum(-1, keepdim=True), min=1e-4, max=65000.0))
                    b_seq = sigmoid_fast(blk.in_proj_b(y)).squeeze(0).squeeze(1).unsqueeze(-1)
                    rate_seq = (
                        (softplus_ane(blk.in_proj_a(y) + blk.dt_bias) * blk.neg_exp_A)
                        .squeeze(0)
                        .squeeze(1)
                        .transpose(0, 1)
                    )
                    out_g, new_st, wy_tr = _run_wy_chunk(self, q, k, v, b_seq, rate_seq, gs[gi], seq_n)
                    ng.append(new_st)
                    if self.emit_verify:
                        k_t, u_t, d_t, w_t = wy_tr
                        trs.append(
                            torch.cat(
                                [
                                    m_4d.squeeze(0).squeeze(1).transpose(0, 1).reshape(384, 128),
                                    k_t.reshape(128, 128),
                                    u_t.reshape(128, 128),
                                    d_t.reshape(1, 128),
                                    w_t.reshape(8, 128),
                                ],
                                dim=0,
                            )
                        )
                    out_g = rms_norm_ane(out_g, blk.gdn_norm, dim=-1).permute(0, 2, 1).reshape(1, 2048, 1, seq_n)
                    z = silu_fast(blk.in_proj_z(y))
                    x = x + blk.out_proj(out_g * z)
                    gi += 1
                else:
                    # Pure-4D Fix 1 (Bug #10): avoid equal-dim 3D [8, 8, 256] transpose(0, 1)
                    # and 3D att * sigmoid_fast(gate) mis-fusion on M1 H13G (15.21 -> 26.89 dB).
                    qg_split = blk.q_proj(y).reshape(1, 8, 512, seq_n)
                    q = rms_norm_ane(qg_split[:, :, :256, :].squeeze(0).transpose(1, 2), blk.q_norm, dim=-1)
                    gate_4d = qg_split[:, :, 256:, :].reshape(1, 2048, 1, seq_n)
                    q = torch.cat(
                        [
                            q[:, :, :32] * rope_cos - q[:, :, 32:64] * rope_sin,
                            q[:, :, 32:64] * rope_cos + q[:, :, :32] * rope_sin,
                            q[:, :, 64:],
                        ],
                        dim=2,
                    )
                    k = rms_norm_ane(
                        blk.k_proj(y).squeeze(0).squeeze(1).transpose(0, 1).reshape(seq_n, 2, 256).transpose(0, 1),
                        blk.k_norm,
                        dim=-1,
                    )
                    k = torch.cat(
                        [
                            k[:, :, :32] * rope_cos - k[:, :, 32:64] * rope_sin,
                            k[:, :, 32:64] * rope_cos + k[:, :, :32] * rope_sin,
                            k[:, :, 64:],
                        ],
                        dim=2,
                    )
                    v = blk.v_proj(y).squeeze(0).squeeze(1).transpose(0, 1).reshape(seq_n, 2, 256).transpose(0, 1)
                    # Split-GQA: reshape small Q [8, seq_n, 256] -> [2, 4*seq_n, 256] instead of
                    # cat+repeat_interleave(4) on full KV cache (avoids 4x ANE KV traffic/spill).
                    q_gqa = q.reshape(2, 4 * seq_n, 256)
                    logits_past = torch.matmul(q_gqa, k_in.transpose(1, 2))
                    logits_cur = torch.matmul(q_gqa, k.transpose(1, 2))
                    logits = (
                        torch.cat([logits_past, logits_cur], dim=-1) * (256.0**-0.5)
                    ).reshape(2, 4, seq_n, -1) + attn_mask.unsqueeze(0)
                    probs_4d = torch.softmax(logits, dim=-1)
                    if self.emit_align_attn_head is not None:
                        h = self.emit_align_attn_head
                        align_out = probs_4d[h // 4 : h // 4 + 1, h % 4 : h % 4 + 1, :, : self.align_prefix_cap]
                    probs = probs_4d.reshape(2, 4 * seq_n, -1)
                    att_4d = (
                        (torch.matmul(probs[:, :, : self.cap], v_in) + torch.matmul(probs[:, :, self.cap :], v))
                        .reshape(1, 8, seq_n, 256)
                        .permute(0, 1, 3, 2)
                        .reshape(1, 2048, 1, seq_n)
                    )
                    x = x + blk.o_proj(att_4d * sigmoid_fast(gate_4d))
                    k_new, v_new = k, v
                y2 = rms_norm_ane(x, blk.post_norm, dim=1)
                x = x + blk.down_proj(silu_fast(blk.gate_proj(y2)) * blk.up_proj(y2))
                if self.tap_global_layer is not None and blk.global_idx == self.tap_global_layer:
                    tap_out = x
            outs = [x, nc[0], nc[1], nc[2], ng[0], ng[1], ng[2], k_new, v_new]
            if self.emit_verify:
                outs.append(torch.cat(trs, dim=0))
                if self.tap_global_layer is not None:
                    outs.append(tap_out)
            if self.emit_align_attn_head is not None:
                outs.append(align_out)
            return tuple(outs)

    return _LmShard4().eval()


def build_head_module(weights: Mapping[str, Any], *, with_norm: bool):
    """Build `head` (with final RMSNorm) or `head_raw` (unnormalized music-vocab projection)."""
    torch, nn, _ = _require_torch()
    p = "lm/model.language_model."
    emb = weights[p + "embed_tokens.weight"]
    if hasattr(emb, "tensor_type"):
        rows_np = emb.data[LM_MUSIC_FIRST : LM_MUSIC_FIRST + LM_VOCAB].astype(np.float32, copy=True)
    else:
        rows_np = np.array(emb[LM_MUSIC_FIRST : LM_MUSIC_FIRST + LM_VOCAB], dtype=np.float32, copy=True)

    class _Head(nn.Module):
        def __init__(self):
            super().__init__()
            self.with_norm = with_norm
            if with_norm:
                self.register_buffer("norm_w", (_get_w_tensor(weights, p + "norm.weight") + 1.0).view(1, 2048, 1, 1))
            self.proj = make_conv1x1(torch.from_numpy(rows_np))

        def forward(self, x):
            if self.with_norm:
                x = rms_norm_ane(x, self.norm_w, dim=1)
            return self.proj(x)

    return _Head().eval()


def build_dspark_draft_module(npz: Mapping[str, np.ndarray]):
    """Build the 5-layer bidirectional DSpark drafter (`n=8`)."""
    torch, nn, _ = _require_torch()

    class _DSparkDraft(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("final_norm", torch.from_numpy(npz["norm.weight"]).view(1, 2048, 1, 1))
            self.layers = nn.ModuleList()
            for i in range(5):
                p = f"layers.{i}."
                layer = nn.Module()
                layer.register_buffer("in_norm", torch.from_numpy(npz[p + "input_layernorm.weight"]).view(1, 2048, 1, 1))
                layer.register_buffer(
                    "post_norm", torch.from_numpy(npz[p + "post_attention_layernorm.weight"]).view(1, 2048, 1, 1)
                )
                layer.register_buffer("q_norm", torch.from_numpy(npz[p + "self_attn.q_norm.weight"]))
                layer.register_buffer("k_norm", torch.from_numpy(npz[p + "self_attn.k_norm.weight"]))
                for s, path in (
                    ("q", "self_attn.q_proj"),
                    ("k", "self_attn.k_proj"),
                    ("v", "self_attn.v_proj"),
                    ("o", "self_attn.o_proj"),
                    ("gate", "mlp.gate_proj"),
                    ("up", "mlp.up_proj"),
                    ("down", "mlp.down_proj"),
                ):
                    setattr(layer, s, make_conv1x1(torch.from_numpy(npz[p + path + ".weight"])))
                self.layers.append(layer)

        def forward(self, hidden_in, rope_cos, rope_sin, attn_mask, k_in, v_in):
            x, n = hidden_in, 8
            for i, layer in enumerate(self.layers):
                xn = rms_norm_ane(x, layer.in_norm, dim=1)
                # Pure-4D slice + distinct-dim transpose(1, 2) avoids Bug #10 equal-dim
                # 3D [8, 8, 256] transpose(0, 1) on M1 H13G.
                q = rms_norm_ane(
                    layer.q(xn).reshape(1, 8, 256, n).squeeze(0).transpose(1, 2),
                    layer.q_norm,
                    dim=-1,
                )
                k = rms_norm_ane(
                    layer.k(xn).squeeze(0).squeeze(1).transpose(0, 1).reshape(n, 2, 256).transpose(0, 1),
                    layer.k_norm,
                    dim=-1,
                )
                v = layer.v(xn).squeeze(0).squeeze(1).transpose(0, 1).reshape(n, 2, 256).transpose(0, 1)
                q = torch.cat(
                    [
                        q[:, :, :128] * rope_cos - q[:, :, 128:] * rope_sin,
                        q[:, :, 128:] * rope_cos + q[:, :, :128] * rope_sin,
                    ],
                    dim=2,
                )
                k = torch.cat(
                    [
                        k[:, :, :128] * rope_cos - k[:, :, 128:] * rope_sin,
                        k[:, :, 128:] * rope_cos + k[:, :, :128] * rope_sin,
                    ],
                    dim=2,
                )
                # Split-GQA: zero cat/repeat_interleave(4) on 5-layer KV cache (3.5x faster at cap=3072).
                q_gqa = q.reshape(2, 4 * n, 256)
                logits_past = torch.matmul(q_gqa, k_in[i].transpose(1, 2))
                logits_cur = torch.matmul(q_gqa, k.transpose(1, 2))
                logits = (
                    torch.cat([logits_past, logits_cur], dim=-1) * (256.0**-0.5)
                ).reshape(2, 4, n, -1) + attn_mask.unsqueeze(0)
                probs = torch.softmax(logits, dim=-1).reshape(2, 4 * n, -1)
                att = (
                    (torch.matmul(probs[:, :, :-n], v_in[i]) + torch.matmul(probs[:, :, -n:], v))
                    .reshape(8, n, 256)
                    .permute(0, 2, 1)
                    .reshape(1, 2048, 1, n)
                )
                x = x + layer.o(att)
                xn2 = rms_norm_ane(x, layer.post_norm, dim=1)
                x = x + layer.down(silu_fast(layer.gate(xn2)) * layer.up(xn2))
            return rms_norm_ane(x, self.final_norm, dim=1)

    return _DSparkDraft().eval()


def build_dspark_append_module(npz: Mapping[str, np.ndarray], n: int):
    """Build lossless FP16 DSpark tap projection + 5-layer KV producer for sequence length `n`."""
    torch, nn, _ = _require_torch()

    class _DSparkAppend(nn.Module):
        def __init__(self):
            super().__init__()
            self.n = n
            self.fc = make_conv1x1(torch.from_numpy(npz["fc.weight"]))
            self.register_buffer("hidden_norm", torch.from_numpy(npz["hidden_norm.weight"]).view(1, 2048, 1, 1))
            self.layers = nn.ModuleList()
            for i in range(5):
                p = f"layers.{i}."
                layer = nn.Module()
                layer.k = make_conv1x1(torch.from_numpy(npz[p + "self_attn.k_proj.weight"]))
                layer.v = make_conv1x1(torch.from_numpy(npz[p + "self_attn.v_proj.weight"]))
                layer.register_buffer("k_norm", torch.from_numpy(npz[p + "self_attn.k_norm.weight"]))
                self.layers.append(layer)

        def forward(self, taps_in, rope_cos, rope_sin):
            h = rms_norm_ane(self.fc(taps_in), self.hidden_norm, dim=1)
            ks, vs = [], []
            for layer in self.layers:
                k = rms_norm_ane(
                    layer.k(h).squeeze(0).squeeze(1).transpose(0, 1).reshape(self.n, 2, 256).transpose(0, 1),
                    layer.k_norm,
                    dim=-1,
                )
                k = torch.cat(
                    [
                        k[:, :, :128] * rope_cos - k[:, :, 128:] * rope_sin,
                        k[:, :, 128:] * rope_cos + k[:, :, :128] * rope_sin,
                    ],
                    dim=2,
                )
                v = layer.v(h).squeeze(0).squeeze(1).transpose(0, 1).reshape(self.n, 2, 256).transpose(0, 1)
                ks.append(k.unsqueeze(0))
                vs.append(v.unsqueeze(0))
            return torch.cat(ks, dim=0), torch.cat(vs, dim=0)

    return _DSparkAppend().eval()


def apply_quant_recipe(mlmodel, recipe: str):
    """Apply the locked CoreML weight optimization recipe (`FP16`, `INT8_ch`, `W8`, `LUT6_g32`)."""
    _, cto, _, _ = _require_coremltools()
    if recipe == "FP16":
        return mlmodel
    if recipe in ("INT8_ch", "W8"):
        cfg = cto.OpLinearQuantizerConfig(
            mode="linear_symmetric",
            dtype="int8",
            granularity="per_channel",
            weight_threshold=65536,
        )
        return cto.linear_quantize_weights(mlmodel, cto.OptimizationConfig(global_config=cfg))
    if recipe == "LUT6_g32":
        np.random.seed(0)
        cfg = cto.OpPalettizerConfig(
            mode="kmeans",
            nbits=6,
            granularity="per_grouped_channel",
            group_size=32,
            weight_threshold=65536,
        )
        return cto.palettize_weights(mlmodel, cto.OptimizationConfig(global_config=cfg))
    raise ValueError(f"Unsupported CoreML quantization recipe: {recipe!r}")


def compile_mlpackage(pkg_path: Path, mlc_path: Path, *, compile_bin: Path | None = None) -> None:
    """Compile a `.mlpackage` into `.mlmodelc` using `xcrun coremlcompiler` (or custom compiler binary)."""
    if mlc_path.exists():
        shutil.rmtree(mlc_path)
    mlc_path.parent.mkdir(parents=True, exist_ok=True)
    if compile_bin is not None:
        subprocess.run([str(compile_bin), str(pkg_path), str(mlc_path)], check=True)
        return
    # `xcrun coremlcompiler compile <pkg> <parent_dir>` writes `<parent_dir>/<stem>.mlmodelc`.
    subprocess.run(
        ["xcrun", "coremlcompiler", "compile", str(pkg_path), str(mlc_path.parent)],
        check=True,
    )
    produced = mlc_path.parent / f"{pkg_path.stem}.mlmodelc"
    if produced != mlc_path:
        if mlc_path.exists():
            shutil.rmtree(mlc_path)
        produced.rename(mlc_path)


def dir_size_bytes(path: Path) -> int:
    rp = path.resolve()
    if rp.is_file():
        return rp.stat().st_size
    return sum(f.stat().st_size for f in rp.rglob("*") if f.is_file())


def _check_mil_before_compile(
    name: str,
    mlmodel: Any,
    *,
    num_layers: int,
    has_cross_attn: bool = False,
    strict_activation: bool = True,
) -> int:
    """Lint and safe-envelope check the real quantized MIL program before compiling."""
    mil_prog = getattr(mlmodel, "_mil_program", None)
    if mil_prog is None:
        raise ValueError(f"{name}: missing _mil_program on converted CoreML model; cannot run MIL lint/op_count gate")
    op_count, violations = validate_mil_program(
        name,
        mil_prog,
        num_layers=num_layers,
        weight_bytes=0,
        has_cross_attn=has_cross_attn,
        strict_activation=strict_activation,
    )
    if violations:
        raise ValueError(f"MIL gate failed for {name} (ops={op_count}): {violations}")
    return op_count


def save_single_mlc(
    mod,
    ex_inputs: tuple,
    in_specs: list,
    out_specs: list,
    *,
    name: str,
    out_dir: Path,
    work_dir: Path,
    recipe: str,
    num_layers: int,
    has_cross_attn: bool = False,
    strict_activation: bool = True,
    compile_bin: Path | None = None,
) -> Path:
    """Trace, convert to FP16 MIL, quantize, MIL-lint + safe-envelope check, and compile one `.mlmodelc`."""
    torch, _, _ = _require_torch()
    ct, _, _, _ = _require_coremltools()
    t0 = time.time()
    with torch.no_grad():
        tr = torch.jit.trace(mod.eval(), ex_inputs, check_trace=False)
    ml = ct.convert(
        tr,
        inputs=in_specs,
        outputs=out_specs,
        minimum_deployment_target=ct.target.iOS18,
        compute_precision=ct.precision.FLOAT16,
    )
    ml = apply_quant_recipe(ml, recipe)
    op_count = _check_mil_before_compile(
        name,
        ml,
        num_layers=num_layers,
        has_cross_attn=has_cross_attn,
        strict_activation=strict_activation,
    )
    pkg = work_dir / f"{name}.mlpackage"
    mlc = out_dir / f"{name}.mlmodelc"
    if pkg.exists():
        shutil.rmtree(pkg)
    ml.save(str(pkg))
    compile_mlpackage(pkg, mlc, compile_bin=compile_bin)
    shutil.rmtree(pkg)
    nbytes = dir_size_bytes(mlc)
    violations = validate_safe_envelope(
        name, num_layers=num_layers, op_count=op_count, weight_bytes=nbytes, has_cross_attn=has_cross_attn
    )
    if violations:
        raise ValueError(f"Safe-envelope violation for {name}: {violations}")
    print(f"  [OK] {name}.mlmodelc ({recipe}, {op_count} ops): {nbytes / (1024 * 1024):.1f} MiB ({time.time() - t0:.1f}s)", flush=True)
    return mlc


def save_multifn_mlc(
    fn_entries: Sequence[tuple[str, Any, tuple, list, list]],
    *,
    name: str,
    out_dir: Path,
    work_dir: Path,
    recipe: str,
    num_layers: int,
    strict_activation: bool = True,
    compile_bin: Path | None = None,
) -> Path:
    """Export multiple functions sharing deduplicated weights into one `.mlmodelc`."""
    torch, _, _ = _require_torch()
    ct, _, MultiFunctionDescriptor, save_multifunction = _require_coremltools()
    t0 = time.time()
    sub_pkgs: list[tuple[str, Path]] = []
    max_op_count = 0
    for fn_name, mod, ex_inputs, in_specs, out_specs in fn_entries:
        with torch.no_grad():
            tr = torch.jit.trace(mod.eval(), ex_inputs, check_trace=False)
        ml = ct.convert(
            tr,
            inputs=in_specs,
            outputs=out_specs,
            minimum_deployment_target=ct.target.iOS18,
            compute_precision=ct.precision.FLOAT16,
        )
        ml = apply_quant_recipe(ml, recipe)
        fn_ops = _check_mil_before_compile(
            f"{name}.{fn_name}",
            ml,
            num_layers=num_layers,
            strict_activation=strict_activation,
        )
        max_op_count = max(max_op_count, fn_ops)
        sp = work_dir / f"{name}_{fn_name}.mlpackage"
        if sp.exists():
            shutil.rmtree(sp)
        ml.save(str(sp))
        sub_pkgs.append((fn_name, sp))

    mf_pkg = work_dir / f"{name}.mlpackage"
    mlc = out_dir / f"{name}.mlmodelc"
    if mf_pkg.exists():
        shutil.rmtree(mf_pkg)
    desc = MultiFunctionDescriptor()
    for fn_name, sp in sub_pkgs:
        desc.add_function(str(sp), src_function_name="main", target_function_name=fn_name)
    desc.default_function_name = fn_entries[0][0]
    save_multifunction(desc, str(mf_pkg))
    compile_mlpackage(mf_pkg, mlc, compile_bin=compile_bin)
    shutil.rmtree(mf_pkg)
    for _, sp in sub_pkgs:
        shutil.rmtree(sp)
    nbytes = dir_size_bytes(mlc)
    violations = validate_safe_envelope(name, num_layers=num_layers, op_count=max_op_count, weight_bytes=nbytes)
    if violations:
        raise ValueError(f"Safe-envelope violation for {name}: {violations}")
    fns = [e[0] for e in fn_entries]
    print(f"  [OK] {name}.mlmodelc (multi-fn {fns}, {recipe}, max {max_op_count} ops): {nbytes / (1024 * 1024):.1f} MiB ({time.time() - t0:.1f}s)", flush=True)
    return mlc
