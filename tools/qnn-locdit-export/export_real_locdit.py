#!/usr/bin/env python3
"""Real-Weight VoxCPM2 LocDiT V2 QDQ ONNX Exporter & Host Numerical Verifier.

Loads exact pretrained weights from `--hf-dir` (`model.safetensors` & `config.json`),
collects real activation statistics by running authentic VoxCPM2 autoregressive trajectories
(base_lm + FSQ + residual_lm + feat_encoder + real LocDiT V2 Sway Euler CFG-Zero* steps),
exports calibrated HTP-v69-compatible opset-17 QDQ ONNX graphs (W8A16 & W8A8),
and verifies single-step AND full 6-step Euler CFG-Zero* accuracy against exact PyTorch FP32.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort
from safetensors import safe_open
import torch
import torch.nn as nn
import torch.nn.functional as F

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from export_common import (
    build_longrope_tables,
    default_voxcpm2_hf_dir,
    make_int4_initializer,
)


# ============================================================================
# 1. Exact PyTorch Reference Matching Official VoxCPM2 & Rust voxcpm15.rs
# ============================================================================


def sinusoidal_pos_emb_np(t: float, dim: int = 1024, scale: float = 1000.0) -> np.ndarray:
    """Matches local_dit_v2.py SinusoidalPosEmb & Rust sinusoidal_pos_emb to 1e-7."""
    half = dim // 2
    step = math.log(10000.0) / float(half - 1)
    idx = np.arange(half, dtype=np.float64)
    arg = (float(scale) * float(t)) * np.exp(-idx * step)
    out = np.concatenate([np.sin(arg), np.cos(arg)], axis=0).astype(np.float32)
    return out.reshape(1, dim)


def cfm_sway_t_span(n_timesteps: int, sway_coef: float = 1.0) -> np.ndarray:
    """Matches unified_cfm.py & Rust cfm_sway_t_span."""
    n = max(1, int(n_timesteps))
    k = np.arange(n + 1, dtype=np.float64)
    u = 1.0 - k / float(n)
    t = u + sway_coef * (np.cos(math.pi * 0.5 * u) - 1.0 + u)
    return t.astype(np.float32)


def cfg_zero_star_scale_np(pos: np.ndarray, neg: np.ndarray) -> float:
    p = pos.astype(np.float64).ravel()
    n = neg.astype(np.float64).ravel()
    return float(np.dot(p, n) / (np.dot(n, n) + 1e-8))


def rms_norm_pt(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    var = x.float().pow(2).mean(dim=-1, keepdim=True)
    return (x.float() * torch.rsqrt(var + eps)).to(x.dtype) * weight


def rotate_half_pt(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_rope_pt(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    dtype = q.dtype
    qf = q.float()
    kf = k.float()
    q_out = (qf * cos) + (rotate_half_pt(qf) * sin)
    k_out = (kf * cos) + (rotate_half_pt(kf) * sin)
    return q_out.to(dtype), k_out.to(dtype)


class MiniCpmBlockRef(nn.Module):
    def __init__(
        self,
        sd: Dict[str, torch.Tensor],
        prefix: str,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        rms_eps: float,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.rms_eps = rms_eps
        self.n_rep = num_heads // num_kv_heads

        self.in_norm = sd[f"{prefix}.input_layernorm.weight"]
        self.post_norm = sd[f"{prefix}.post_attention_layernorm.weight"]
        self.q_w = sd[f"{prefix}.self_attn.q_proj.weight"]
        self.k_w = sd[f"{prefix}.self_attn.k_proj.weight"]
        self.v_w = sd[f"{prefix}.self_attn.v_proj.weight"]
        self.o_w = sd[f"{prefix}.self_attn.o_proj.weight"]
        self.gate_w = sd[f"{prefix}.mlp.gate_proj.weight"]
        self.up_w = sd[f"{prefix}.mlp.up_proj.weight"]
        self.down_w = sd[f"{prefix}.mlp.down_proj.weight"]

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor | None,
        sin: torch.Tensor | None,
        is_causal: bool,
        kv_cache: List[torch.Tensor] | None = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        h = rms_norm_pt(x, self.in_norm, self.rms_eps)
        q = F.linear(h, self.q_w).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = F.linear(h, self.k_w).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = F.linear(h, self.v_w).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        if cos is not None and sin is not None:
            q, k = apply_rope_pt(q, k, cos, sin)

        if kv_cache is not None:
            if kv_cache[0] is None:
                kv_cache[0], kv_cache[1] = k, v
            else:
                kv_cache[0] = torch.cat([kv_cache[0], k], dim=2)
                kv_cache[1] = torch.cat([kv_cache[1], v], dim=2)
            k_full, v_full = kv_cache[0], kv_cache[1]
            causal_flag = is_causal and seq_len > 1
        else:
            k_full, v_full = k, v
            causal_flag = is_causal

        if self.n_rep > 1:
            k_exp = k_full.unsqueeze(2).expand(-1, -1, self.n_rep, -1, -1).reshape(
                bsz, self.num_heads, k_full.shape[2], self.head_dim
            )
            v_exp = v_full.unsqueeze(2).expand(-1, -1, self.n_rep, -1, -1).reshape(
                bsz, self.num_heads, v_full.shape[2], self.head_dim
            )
        else:
            k_exp, v_exp = k_full, v_full

        attn = F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=causal_flag)
        attn = attn.transpose(1, 2).contiguous().view(bsz, seq_len, self.num_heads * self.head_dim)
        x = x + F.linear(attn, self.o_w)

        h2 = rms_norm_pt(x, self.post_norm, self.rms_eps)
        ff = F.linear(F.silu(F.linear(h2, self.gate_w)) * F.linear(h2, self.up_w), self.down_w)
        x = x + ff
        return x


class RealLocDiTV2Ref(nn.Module):
    """Exact FP32 PyTorch reference of VoxCPM2 LocDiT V2 matching our ONNX I/O signature."""

    def __init__(self, weights: Dict[str, torch.Tensor], cfg: dict):
        super().__init__()
        self.cfg = cfg
        lm = cfg["lm_config"]
        dit = cfg["dit_config"]
        self.H = dit["hidden_dim"]           # 1024
        self.I = dit["ffn_dim"]              # 4096
        self.HEADS = dit["num_heads"]        # 16
        self.KV_HEADS = lm["num_key_value_heads"]  # 2
        self.HD = dit["kv_channels"]         # 128
        self.LAYERS = dit["num_layers"]      # 12
        self.PATCH = cfg["patch_size"]       # 4
        self.FEAT_DIM = cfg["feat_dim"]      # 64
        self.SEQ = 2 + 1 + self.PATCH + self.PATCH  # 11
        self.EPS = float(lm["rms_norm_eps"]) # 1e-5

        self.w = {k: v.float() for k, v in weights.items()}
        cos_np, sin_np = build_longrope_tables(
            head_dim=self.HD,
            seq_len=self.SEQ,
            rope_theta=float(lm["rope_theta"]),
            max_pos=int(lm["max_position_embeddings"]),
            orig_max_pos=int(lm["rope_scaling"]["original_max_position_embeddings"]),
            short_factor=lm["rope_scaling"]["short_factor"],
        )
        self.cos_np = cos_np
        self.sin_np = sin_np
        self.cos_pt = torch.from_numpy(cos_np)
        self.sin_pt = torch.from_numpy(sin_np)

    def _lin(self, x: torch.Tensor, name: str, has_bias: bool = True) -> torch.Tensor:
        w = self.w[f"feat_decoder.estimator.{name}.weight"]
        b = self.w[f"feat_decoder.estimator.{name}.bias"] if has_bias else None
        return F.linear(x, w, b)

    @torch.inference_mode()
    def forward_with_trace(
        self,
        x_in: torch.Tensor,     # [4, 64]
        mu_in: torch.Tensor,    # [2, 1024]
        cond_in: torch.Tensor,  # [4, 64]
        sin_t: torch.Tensor,    # [1, 1024]
        sin_dt: torch.Tensor,   # [1, 1024]
        trace: Dict[str, List[np.ndarray]] | None = None,
    ) -> torch.Tensor:
        def rec(name: str, t: torch.Tensor):
            if trace is not None:
                arr = t.detach().cpu().numpy()
                if name not in trace:
                    trace[name] = []
                trace[name].append(arr)

        rec("x_in", x_in)
        rec("mu_in", mu_in)
        rec("cond_in", cond_in)
        rec("sin_t", sin_t)
        rec("sin_dt", sin_dt)

        # Input projections
        x_emb = self._lin(x_in, "in_proj", True)
        rec("x_emb", x_emb)
        cond_emb = self._lin(cond_in, "cond_proj", True)
        rec("cond_emb", cond_emb)

        # Time MLPs
        t1 = self._lin(sin_t, "time_mlp.linear_1", True)
        rec("time_l1", t1)
        t1_sig = torch.sigmoid(t1)
        rec("time_sig", t1_sig)
        t1_silu = t1 * t1_sig
        rec("time_silu", t1_silu)
        t2 = self._lin(t1_silu, "time_mlp.linear_2", True)
        rec("time_l2", t2)

        dt1 = self._lin(sin_dt, "delta_time_mlp.linear_1", True)
        rec("dtime_l1", dt1)
        dt1_sig = torch.sigmoid(dt1)
        rec("dtime_sig", dt1_sig)
        dt1_silu = dt1 * dt1_sig
        rec("dtime_silu", dt1_silu)
        dt2 = self._lin(dt1_silu, "delta_time_mlp.linear_2", True)
        rec("dtime_l2", dt2)

        t_emb = t2 + dt2
        rec("t_emb", t_emb)

        zeros_mu = torch.zeros_like(mu_in)
        b0 = torch.cat([mu_in, t_emb, cond_emb, x_emb], dim=0)      # [11, 1024]
        b1 = torch.cat([zeros_mu, t_emb, cond_emb, x_emb], dim=0)   # [11, 1024]
        cur = torch.cat([b0, b1], dim=0)                             # [22, 1024]
        rec("seq_in", cur)

        B = 2
        S = self.SEQ
        H = self.H
        HEADS = self.HEADS
        KV = self.KV_HEADS
        HD = self.HD
        inv_sqrt_hd = 1.0 / math.sqrt(float(HD))

        for l in range(self.LAYERS):
            lp = f"decoder.layers.{l}"
            p = f"L{l}"

            # Input RMSNorm
            h_in = rms_norm_pt(cur, self.w[f"feat_decoder.estimator.{lp}.input_layernorm.weight"], self.EPS)
            rec(f"{p}_n1", h_in)

            # Q, K, V
            q = self._lin(h_in, f"{lp}.self_attn.q_proj", False)
            rec(f"{p}_q", q)
            k = self._lin(h_in, f"{lp}.self_attn.k_proj", False)
            rec(f"{p}_k", k)
            v = self._lin(h_in, f"{lp}.self_attn.v_proj", False)
            rec(f"{p}_v", v)

            qt = q.view(B, S, HEADS, HD).transpose(1, 2)
            kt = k.view(B, S, KV, 1, HD).expand(B, S, KV, HEADS // KV, HD).reshape(B, S, HEADS, HD).transpose(1, 2)
            vt = v.view(B, S, KV, 1, HD).expand(B, S, KV, HEADS // KV, HD).reshape(B, S, HEADS, HD).transpose(1, 2)

            qt_r, kt_r = apply_rope_pt(qt, kt, self.cos_pt, self.sin_pt)
            rec(f"{p}_qr", qt_r)
            rec(f"{p}_kr", kt_r)

            scores = torch.matmul(qt_r, kt_r.transpose(-2, -1)) * inv_sqrt_hd
            probs = torch.softmax(scores, dim=-1)
            rec(f"{p}_pr", probs)

            ctx = torch.matmul(probs, vt)
            ctx_2d = ctx.transpose(1, 2).contiguous().view(B * S, HEADS * HD)
            rec(f"{p}_ctx", ctx_2d)

            o = self._lin(ctx_2d, f"{lp}.self_attn.o_proj", False)
            rec(f"{p}_o", o)
            res1 = cur + o
            rec(f"{p}_r1", res1)

            # SwiGLU FFN
            h_ff = rms_norm_pt(res1, self.w[f"feat_decoder.estimator.{lp}.post_attention_layernorm.weight"], self.EPS)
            rec(f"{p}_n2", h_ff)

            gate = self._lin(h_ff, f"{lp}.mlp.gate_proj", False)
            rec(f"{p}_gate", gate)
            up = self._lin(h_ff, f"{lp}.mlp.up_proj", False)
            rec(f"{p}_up", up)
            sig = torch.sigmoid(gate)
            rec(f"{p}_sig", sig)
            silu = gate * sig
            rec(f"{p}_silu", silu)
            ffm = silu * up
            rec(f"{p}_ffm", ffm)
            down = self._lin(ffm, f"{lp}.mlp.down_proj", False)
            rec(f"{p}_down", down)

            cur = res1 + down
            rec(f"{p}_r2", cur)

        final_n = rms_norm_pt(cur, self.w["feat_decoder.estimator.decoder.norm.weight"], self.EPS)
        rec("final_n", final_n)

        # Slice last 4 tokens of each branch: [22, 1024] -> [2, 11, 1024] -> [:, 7:11, :] -> [8, 1024]
        tail = final_n.view(B, S, H)[:, 7:11, :].contiguous().view(8, H)
        rec("tail", tail)

        vel_out = self._lin(tail, "out_proj", True)
        rec("vel_out", vel_out)
        return vel_out


# ============================================================================
# 2. Real VoxCPM2 Trajectory Collector (Authentic mu_in / cond_in / x_in)
# ============================================================================


def tokenize_chinese_simple(text: str, vocab: Dict[str, int]) -> List[int]:
    """Matches mask_multichar_chinese_tokens: single CJK chars + audio_start=101."""
    ids = []
    for ch in text:
        if ch in vocab:
            ids.append(vocab[ch])
        else:
            # Fallback to space/punctuation or raw UTF-8 byte tokens if present
            b = ch.encode("utf-8")
            for byte in b:
                tok = f"<0x{byte:02X}>"
                if tok in vocab:
                    ids.append(vocab[tok])
    ids.append(101)  # audio_start_token
    return ids


@torch.inference_mode()
def collect_real_calibration_trajectories(
    safetensors_path: str,
    config_path: str,
    tokenizer_path: str,
    dit_ref: RealLocDiTV2Ref,
    prompts: List[str],
    patches_per_prompt: int = 6,
    n_timesteps: int = 6,
    cfg_value: float = 2.0,
) -> List[Dict[str, np.ndarray]]:
    """Run real VoxCPM2 base_lm + FSQ + residual_lm + feat_encoder to collect real (mu, cond, x, t) samples."""
    torch.set_num_threads(8)
    print(f"[calib] Loading VoxCPM2 backbone (BF16, 8 threads) for real trajectory collection...", flush=True)
    t0 = time.time()
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    with open(tokenizer_path, "r", encoding="utf-8") as f:
        vocab = json.load(f)["model"]["vocab"]

    lm_cfg = cfg["lm_config"]
    enc_cfg = cfg["encoder_config"]
    dtype = torch.bfloat16

    sd: Dict[str, torch.Tensor] = {}
    with safe_open(safetensors_path, framework="pt", device="cpu") as f:
        for k in f.keys():
            if not k.startswith("feat_decoder."):
                sd[k] = f.get_tensor(k).to(dtype)

    # Build lightweight backbone modules
    lm_heads = lm_cfg["num_attention_heads"]
    lm_kv = lm_cfg["num_key_value_heads"]
    lm_hd = lm_cfg["kv_channels"]
    lm_eps = float(lm_cfg["rms_norm_eps"])

    base_layers = [
        MiniCpmBlockRef(sd, f"base_lm.layers.{i}", lm_heads, lm_kv, lm_hd, lm_eps)
        for i in range(lm_cfg["num_hidden_layers"])
    ]
    res_layers = [
        MiniCpmBlockRef(sd, f"residual_lm.layers.{i}", lm_heads, lm_kv, lm_hd, lm_eps)
        for i in range(cfg["residual_lm_num_layers"])
    ]
    enc_layers = [
        MiniCpmBlockRef(sd, f"feat_encoder.encoder.layers.{i}", enc_cfg["num_heads"], lm_kv, enc_cfg["kv_channels"], lm_eps)
        for i in range(enc_cfg["num_layers"])
    ]

    cos_lm_np, sin_lm_np = build_longrope_tables(
        head_dim=lm_hd,
        seq_len=256,
        rope_theta=float(lm_cfg["rope_theta"]),
        max_pos=int(lm_cfg["max_position_embeddings"]),
        orig_max_pos=int(lm_cfg["rope_scaling"]["original_max_position_embeddings"]),
        short_factor=lm_cfg["rope_scaling"]["short_factor"],
    )
    cos_lm = torch.from_numpy(cos_lm_np)
    sin_lm = torch.from_numpy(sin_lm_np)

    cos_enc = cos_lm[:, :, :5, :]
    sin_enc = sin_lm[:, :, :5, :]

    def fsq_forward(h: torch.Tensor) -> torch.Tensor:
        z = F.linear(h, sd["fsq_layer.in_proj.weight"], sd["fsq_layer.in_proj.bias"])
        z = torch.tanh(z)
        scale = float(cfg["scalar_quantization_scale"])
        z = torch.round(z * scale) / scale
        return F.linear(z, sd["fsq_layer.out_proj.weight"], sd["fsq_layer.out_proj.bias"])

    def encode_patch(patch_pd: torch.Tensor) -> torch.Tensor:
        # patch_pd: [1, 4, 64] -> [1, 2048]
        x = F.linear(patch_pd.to(dtype), sd["feat_encoder.in_proj.weight"], sd["feat_encoder.in_proj.bias"])
        sp = sd["feat_encoder.special_token"].view(1, 1, enc_cfg["hidden_dim"])
        x = torch.cat([sp, x], dim=1)  # [1, 5, 1024]
        for layer in enc_layers:
            x = layer(x, cos_enc, sin_enc, is_causal=False)
        x = rms_norm_pt(x, sd["feat_encoder.encoder.norm.weight"], lm_eps)
        cls = x[:, 0, :]  # [1, 1024]
        return F.linear(cls, sd["enc_to_lm_proj.weight"], sd["enc_to_lm_proj.bias"])

    print(f"[calib] Backbone loaded in {time.time() - t0:.2f}s. Running {len(prompts)} real prompts...")

    sin_dt_np = sinusoidal_pos_emb_np(0.0, 1024, 1000.0)
    sin_dt_pt = torch.from_numpy(sin_dt_np)
    t_span = cfm_sway_t_span(n_timesteps, 1.0)
    zero_init_steps = max(1, int(len(t_span) * 0.04))

    rng = np.random.default_rng(2026)
    samples: List[Dict[str, np.ndarray]] = []

    for pi, prompt in enumerate(prompts):
        tok_ids = tokenize_chinese_simple(prompt, vocab)
        T = len(tok_ids)
        tok_t = torch.tensor(tok_ids, dtype=torch.long)
        x = F.embedding(tok_t, sd["base_lm.embed_tokens.weight"]).unsqueeze(0)  # [1, T, 2048]

        base_kv = [[None, None] for _ in range(len(base_layers))]
        res_kv = [[None, None] for _ in range(len(res_layers))]

        # Prefill base_lm
        c_p = cos_lm[:, :, :T, :]
        s_p = sin_lm[:, :, :T, :]
        h = x
        for li, layer in enumerate(base_layers):
            h = layer(h, c_p, s_p, is_causal=True, kv_cache=base_kv[li])
        h = rms_norm_pt(h, sd["base_lm.norm.weight"], lm_eps)
        lm_hidden = h[:, -1, :]  # [1, 2048]

        # Prefill residual_lm (no rope)
        zeros_feat = torch.zeros_like(h)
        res_in = F.linear(
            torch.cat([h, zeros_feat], dim=-1),
            sd["fusion_concat_proj.weight"],
            sd["fusion_concat_proj.bias"],
        )
        rh = res_in
        for li, layer in enumerate(res_layers):
            rh = layer(rh, None, None, is_causal=True, kv_cache=res_kv[li])
        rh = rms_norm_pt(rh, sd["residual_lm.norm.weight"], lm_eps)
        res_hidden = rh[:, -1, :]

        prefix_cond = np.zeros((4, 64), dtype=np.float32)
        pos = T

        for patch_idx in range(patches_per_prompt):
            mu_lm = F.linear(lm_hidden, sd["lm_to_dit_proj.weight"], sd["lm_to_dit_proj.bias"]).float().squeeze(0)
            mu_res = F.linear(res_hidden, sd["res_to_dit_proj.weight"], sd["res_to_dit_proj.bias"]).float().squeeze(0)
            mu_in = torch.stack([mu_lm, mu_res], dim=0)  # [2, 1024]
            cond_pt = torch.from_numpy(prefix_cond.copy())

            # Full Euler CFG-Zero* solve in FP32 to record real x_in across all active timesteps
            x_cur = rng.standard_normal((4, 64)).astype(np.float32)
            t_val = float(t_span[0])
            dt_val = float(t_span[0] - t_span[1])

            for step in range(1, len(t_span)):
                if not (step <= zero_init_steps):
                    sin_t_np = sinusoidal_pos_emb_np(t_val, 1024, 1000.0)
                    samples.append({
                        "prompt_idx": pi,
                        "patch_idx": patch_idx,
                        "step": step,
                        "t": t_val,
                        "x_in": x_cur.copy(),
                        "mu_in": mu_in.numpy().copy(),
                        "cond_in": prefix_cond.copy(),
                        "sin_t": sin_t_np.copy(),
                        "sin_dt": sin_dt_np.copy(),
                    })
                    vel = dit_ref.forward_with_trace(
                        torch.from_numpy(x_cur),
                        mu_in,
                        cond_pt,
                        torch.from_numpy(sin_t_np),
                        sin_dt_pt,
                        trace=None,
                    ).numpy()
                    pos_v = vel[:4]
                    neg_v = vel[4:]
                    st_star = cfg_zero_star_scale_np(pos_v, neg_v)
                    neg_s = neg_v * st_star
                    dphi = neg_s + cfg_value * (pos_v - neg_s)
                    x_cur = x_cur - dt_val * dphi

                t_val -= dt_val
                if step < len(t_span) - 1:
                    dt_val = t_val - float(t_span[step + 1])

            # Advance autoregressive state using real solved patch
            solved_patch = x_cur.copy()
            prefix_cond = solved_patch.copy()
            curr_embed = encode_patch(torch.from_numpy(solved_patch).unsqueeze(0))  # [1, 2048]
            # Attach solved_patch to the last sample of this patch so LocEnc can reuse authentic patches
            if samples:
                samples[-1]["solved_patch"] = solved_patch

            # Step base_lm
            h_step = curr_embed.unsqueeze(1)
            c_s = cos_lm[:, :, pos : pos + 1, :]
            s_s = sin_lm[:, :, pos : pos + 1, :]
            for li, layer in enumerate(base_layers):
                h_step = layer(h_step, c_s, s_s, is_causal=True, kv_cache=base_kv[li])
            h_step = rms_norm_pt(h_step, sd["base_lm.norm.weight"], lm_eps)[:, 0, :]
            lm_hidden = fsq_forward(h_step)

            # Step residual_lm
            r_in = F.linear(
                torch.cat([lm_hidden, curr_embed], dim=-1),
                sd["fusion_concat_proj.weight"],
                sd["fusion_concat_proj.bias"],
            ).unsqueeze(1)
            for li, layer in enumerate(res_layers):
                r_in = layer(r_in, None, None, is_causal=True, kv_cache=res_kv[li])
            res_hidden = rms_norm_pt(r_in, sd["residual_lm.norm.weight"], lm_eps)[:, 0, :]
            pos += 1
        print(f"[calib] Prompt {pi + 1}/{len(prompts)} done ({len(samples)} steps total, {time.time() - t0:.1f}s)", flush=True)

    # Print summary statistics of real collected inputs
    mus = np.stack([s["mu_in"] for s in samples])
    conds = np.stack([s["cond_in"] for s in samples])
    xs = np.stack([s["x_in"] for s in samples])
    print(
        f"[calib] Collected {len(samples)} real trajectory steps in {time.time() - t0:.2f}s:\n"
        f"        mu_in  : mean={mus.mean():.4f} std={mus.std():.4f} min={mus.min():.3f} max={mus.max():.3f}\n"
        f"        cond_in: mean={conds.mean():.4f} std={conds.std():.4f} min={conds.min():.3f} max={conds.max():.3f}\n"
        f"        x_in   : mean={xs.mean():.4f} std={xs.std():.4f} min={xs.min():.3f} max={xs.max():.3f}"
    )
    return samples


# ============================================================================
# 3. Calibrated QDQ ONNX Graph Builder (HTP v69 Strict Opset 17 / IR 9)
# ============================================================================


def compute_act_qparams(
    arrays: List[np.ndarray],
    dtype_act: str,
    percentile: float | None = None,
    headroom: float = 1.02,
    fixed_range: Tuple[float, float] | None = None,
) -> Tuple[np.float32, np.uint8 | np.uint16]:
    if dtype_act == "uint16":
        qmax = 65535
        zp_dtype = np.uint16
    elif dtype_act == "uint8":
        qmax = 255
        zp_dtype = np.uint8
    else:
        raise ValueError(f"Unsupported dtype_act: {dtype_act}")

    if fixed_range is not None:
        rmin, rmax = fixed_range
    else:
        flat = np.concatenate([a.ravel() for a in arrays]).astype(np.float32)
        if percentile is not None and percentile < 100.0:
            lo = (100.0 - percentile) * 0.5
            hi = 100.0 - lo
            rmin = float(np.percentile(flat, lo))
            rmax = float(np.percentile(flat, hi))
        else:
            rmin = float(flat.min())
            rmax = float(flat.max())
        rmin = min(rmin, 0.0) * headroom
        rmax = max(rmax, 0.0) * headroom

    span = max(rmax - rmin, 1e-6)
    scale = np.float32(span / float(qmax))
    zp_int = int(round(-rmin / float(scale)))
    zp_int = max(0, min(qmax, zp_int))
    return scale, zp_dtype(zp_int)


def quantize_weight_per_channel(w_nk: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-channel symmetric INT8 quantization for MatMul [M, K] x [K, N] (axis=1).

    w_nk: PyTorch Linear weight [N, K] -> transposed to [K, N].
    """
    w_kn = w_nk.T.astype(np.float32, copy=True)  # [K, N]
    max_abs = np.max(np.abs(w_kn), axis=0)        # [N]
    scales = np.maximum(max_abs / 127.0, 1e-7).astype(np.float32)
    w_q = np.clip(np.rint(w_kn / scales[None, :]), -127, 127).astype(np.int8)
    w_zp = np.zeros((w_kn.shape[1],), dtype=np.int8)
    return w_q, scales, w_zp


def quantize_weight_int4_block32(w_nk: np.ndarray, block_size: int = 32) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Symmetric blockwise INT4 (group=32 along K, axis=0) for Hexagon v73+/v79 native W4A16.

    w_nk: PyTorch Linear weight [N, K] -> transposed to [K, N].
    Returns (w_q_i8 [K, N], scales [K // block_size, N], zp_i8 [K // block_size, N]).
    """
    w_kn = w_nk.T.astype(np.float32, copy=True)  # [K, N]
    K, N = w_kn.shape
    assert K % block_size == 0, f"K={K} must be divisible by block_size={block_size}"
    nb = K // block_size
    blocks = w_kn.reshape(nb, block_size, N)
    max_abs = np.max(np.abs(blocks), axis=1)  # [nb, N]
    scales = np.maximum(max_abs / 7.0, 1e-7).astype(np.float32)
    w_q = np.clip(np.rint(blocks / scales[:, None, :]), -7, 7).astype(np.int8).reshape(K, N)
    w_zp = np.zeros((nb, N), dtype=np.int8)
    return w_q, scales, w_zp


def save_calib_cache(path: str, samples: List[Dict[str, np.ndarray]]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    solved_patches = [s["solved_patch"] for s in samples if "solved_patch" in s]
    solved_pidx = [s["prompt_idx"] for s in samples if "solved_patch" in s]
    np.savez(
        path,
        prompt_idx=np.array([s["prompt_idx"] for s in samples], dtype=np.int32),
        patch_idx=np.array([s["patch_idx"] for s in samples], dtype=np.int32),
        step=np.array([s["step"] for s in samples], dtype=np.int32),
        t=np.array([s["t"] for s in samples], dtype=np.float32),
        x_in=np.stack([s["x_in"] for s in samples], axis=0),
        mu_in=np.stack([s["mu_in"] for s in samples], axis=0),
        cond_in=np.stack([s["cond_in"] for s in samples], axis=0),
        sin_t=np.stack([s["sin_t"] for s in samples], axis=0),
        sin_dt=np.stack([s["sin_dt"] for s in samples], axis=0),
        solved_patches=np.stack(solved_patches, axis=0) if solved_patches else np.zeros((0, 4, 64), dtype=np.float32),
        solved_prompt_idx=np.array(solved_pidx, dtype=np.int32),
    )
    print(f"[calib] Saved trajectory cache ({len(samples)} steps, {len(solved_patches)} patches) -> {path}")


def load_calib_cache(path: str) -> List[Dict[str, np.ndarray]]:
    data = np.load(path)
    n = len(data["prompt_idx"])
    samples: List[Dict[str, np.ndarray]] = []
    for i in range(n):
        samples.append({
            "prompt_idx": int(data["prompt_idx"][i]),
            "patch_idx": int(data["patch_idx"][i]),
            "step": int(data["step"][i]),
            "t": float(data["t"][i]),
            "x_in": data["x_in"][i].astype(np.float32),
            "mu_in": data["mu_in"][i].astype(np.float32),
            "cond_in": data["cond_in"][i].astype(np.float32),
            "sin_t": data["sin_t"][i].astype(np.float32),
            "sin_dt": data["sin_dt"][i].astype(np.float32),
        })
    print(f"[calib] Loaded trajectory cache ({n} steps) <- {path}")
    return samples


def export_calibrated_qdq_onnx(
    dit_ref: RealLocDiTV2Ref,
    trace: Dict[str, List[np.ndarray]],
    out_path: str,
    dtype_act: str = "uint16",
    batch_size: int = 1,
    layer_act_dtypes: List[str] | None = None,
    io_act_dtype: str | None = None,
    precision_tag: str | None = None,
    weight_bits: int = 8,
    float_down_layers: tuple[int, ...] = (0,),
) -> None:
    """Export HTP-v69-compatible opset-17 IR-9 QDQ ONNX graph for VoxCPM2 LocDiT V2.

    Supports:
      - batch_size == 1:
          x_in [4,64], mu_in [2,1024], cond_in [4,64], sin_t [1,1024], sin_dt [1,1024] -> vel_out [8,64]
          (B_cfg = 2, M = 22, vel_out = [pos(4,64); neg(4,64)])
      - batch_size > 1 (e.g. 4):
          x_in [B,4,64], mu_in [B,2,1024], cond_in [B,4,64], sin_t [1,1024], sin_dt [1,1024] -> vel_out [B,8,64]
          (B_cfg = 2*B, M = 22*B; sequence order is strictly [b0_cond, b0_uncond, b1_cond, b1_uncond, ...];
           vel_out[b, 0:4, :] = pos_b, vel_out[b, 4:8, :] = neg_b)
      - Mixed precision: per-layer activation dtype via `layer_act_dtypes` (list of 12 "uint16"|"uint8")
        and `io_act_dtype` ("uint16"|"uint8").
    """
    assert batch_size >= 1, f"batch_size must be >= 1, got {batch_size}"
    H = dit_ref.H            # 1024
    HEADS = dit_ref.HEADS    # 16
    KV = dit_ref.KV_HEADS    # 2
    HD = dit_ref.HD          # 128
    Q_DIM = HEADS * HD       # 2048
    SEQ = dit_ref.SEQ        # 11
    B_SENT = batch_size
    B_CFG = 2 * B_SENT       # 2 for B=1, 8 for B=4
    M = B_CFG * SEQ          # 22 for B=1, 88 for B=4

    if layer_act_dtypes is None:
        layer_act_dtypes = [dtype_act] * dit_ref.LAYERS
    assert len(layer_act_dtypes) == dit_ref.LAYERS
    if io_act_dtype is None:
        io_act_dtype = dtype_act

    uses_uint16 = (io_act_dtype == "uint16") or any(d == "uint16" for d in layer_act_dtypes)

    nodes: List[onnx.NodeProto] = []
    inits: List[onnx.TensorProto] = []
    used_names = set()
    idx = 0

    def add_const(name: str, arr: np.ndarray) -> str:
        assert name not in used_names, f"duplicate initializer {name}"
        used_names.add(name)
        inits.append(numpy_helper.from_array(arr, name=name))
        return name

    def qdq_act(
        x_name: str,
        trace_key: str,
        tag: str,
        act_dtype: str,
        fixed_range: Tuple[float, float] | None = None,
    ) -> Tuple[str, np.float32, np.uint8 | np.uint16]:
        nonlocal idx
        idx += 1
        pct = None if act_dtype == "uint16" else 99.98
        headroom = 1.05 if act_dtype == "uint16" else 1.02
        domain = "com.microsoft" if act_dtype == "uint16" else ""
        scale, zp = compute_act_qparams(
            trace[trace_key] if fixed_range is None else [],
            dtype_act=act_dtype,
            percentile=pct,
            headroom=headroom,
            fixed_range=fixed_range,
        )
        sn = add_const(f"{tag}_s_{idx}", np.array(scale, dtype=np.float32))
        zn = add_const(f"{tag}_z_{idx}", np.array(zp, dtype=zp.dtype))
        q = f"{tag}_q_{idx}"
        dq = f"{tag}_dq_{idx}"
        nodes.append(helper.make_node("QuantizeLinear", [x_name, sn, zn], [q], domain=domain))
        nodes.append(helper.make_node("DequantizeLinear", [q, sn, zn], [dq], domain=domain))
        return dq, scale, zp

    def float_linear(
        x_in: str,
        w_key: str,
        tag: str,
        bias_key: str | None = None,
    ) -> str:
        """Pure FP32/FP16 linear (no per-channel DQ) so QNN HTP runs it natively in FP16 with zero fallback."""
        nonlocal idx
        idx += 1
        w_np = dit_ref.w[f"feat_decoder.estimator.{w_key}"].numpy().astype(np.float32).T.copy()
        wn = add_const(f"{tag}_wf_{idx}", w_np)
        mm = f"{tag}_mmf_{idx}"
        nodes.append(helper.make_node("MatMul", [x_in, wn], [mm]))
        if bias_key is not None:
            b_np = dit_ref.w[f"feat_decoder.estimator.{bias_key}"].numpy().astype(np.float32)
            bn = add_const(f"{tag}_bf_{idx}", b_np)
            out_n = f"{tag}_addbf_{idx}"
            nodes.append(helper.make_node("Add", [mm, bn], [out_n]))
            return out_n
        return mm

    def qlinear(
        x_dq: str,
        w_key: str,
        trace_key: str,
        tag: str,
        act_dtype: str,
        bias_key: str | None = None,
        quantize_output: bool = True,
    ) -> str:
        nonlocal idx
        idx += 1
        w_np = dit_ref.w[f"feat_decoder.estimator.{w_key}"].numpy()
        # Use native group-32 INT4 for large backbone projections on v73+/v79; keep sensitive
        # v_proj / down_proj and tiny I/O MLPs in INT8 (matching our validated CPU Q4/Q8 recipe).
        is_sensitive = ("v_proj" in w_key) or ("down_proj" in w_key)
        use_w4 = (
            (weight_bits == 4)
            and (not is_sensitive)
            and (w_np.shape[1] % 32 == 0)
            and (w_np.size >= 262_144)
        )
        wdq = f"{tag}_wdq_{idx}"
        if use_w4:
            w_q, w_s, w_z = quantize_weight_int4_block32(w_np, block_size=32)
            wn = f"{tag}_w_{idx}"
            wz = f"{tag}_wz_{idx}"
            assert wn not in used_names and wz not in used_names
            used_names.add(wn)
            used_names.add(wz)
            inits.append(make_int4_initializer(wn, w_q))
            ws = add_const(f"{tag}_ws_{idx}", w_s)
            inits.append(make_int4_initializer(wz, w_z))
            nodes.append(helper.make_node("DequantizeLinear", [wn, ws, wz], [wdq], axis=0, block_size=32))
        else:
            w_q, w_s, w_z = quantize_weight_per_channel(w_np)
            wn = add_const(f"{tag}_w_{idx}", w_q)
            ws = add_const(f"{tag}_ws_{idx}", w_s)
            wz = add_const(f"{tag}_wz_{idx}", w_z)
            nodes.append(helper.make_node("DequantizeLinear", [wn, ws, wz], [wdq], axis=1))
        mm = f"{tag}_mm_{idx}"
        nodes.append(helper.make_node("MatMul", [x_dq, wdq], [mm]))
        cur_out = mm
        if bias_key is not None:
            b_np = dit_ref.w[f"feat_decoder.estimator.{bias_key}"].numpy().astype(np.float32)
            bn = add_const(f"{tag}_b_{idx}", b_np)
            add_out = f"{tag}_addb_{idx}"
            nodes.append(helper.make_node("Add", [mm, bn], [add_out]))
            cur_out = add_out
        if quantize_output:
            out_dq, _, _ = qdq_act(cur_out, trace_key, f"{tag}_out", act_dtype)
            return out_dq
        return cur_out

    eps_c = add_const("rms_eps", np.array(dit_ref.EPS, dtype=np.float32))
    axes_neg1 = add_const("axes_neg1", np.array([-1], dtype=np.int64)) if weight_bits == 4 else None
    inv_sqrt_hd = add_const("inv_sqrt_hd", np.array(1.0 / math.sqrt(float(HD)), dtype=np.float32))
    neg_one = add_const("neg_one", np.array(-1.0, dtype=np.float32))

    # Exact LongRoPE static [1, 1, 11, 128] cos/sin constants (broadcasts identically across B_CFG)
    rope_cos = add_const("rope_cos", dit_ref.cos_np)
    rope_sin = add_const("rope_sin", dit_ref.sin_np)

    # Static Slice constants for rotate_half (axis=3, 0..64 and 64..128)
    sl_0 = add_const("sl_0", np.array([0], dtype=np.int64))
    sl_64 = add_const("sl_64", np.array([HD // 2], dtype=np.int64))
    sl_128 = add_const("sl_128", np.array([HD], dtype=np.int64))
    sl_ax3 = add_const("sl_ax3", np.array([3], dtype=np.int64))

    # Static Slice constants for final tail tokens (axis=1, 7..11)
    sl_7 = add_const("sl_7", np.array([7], dtype=np.int64))
    sl_11 = add_const("sl_11", np.array([11], dtype=np.int64))
    sl_ax1 = add_const("sl_ax1", np.array([1], dtype=np.int64))

    # Static shape constants
    shape_q_4d = add_const("shape_q_4d", np.array([B_CFG, SEQ, HEADS, HD], dtype=np.int64))
    shape_kv_5d = add_const("shape_kv_5d", np.array([B_CFG, SEQ, KV, 1, HD], dtype=np.int64))
    shape_kv_exp = add_const("shape_kv_exp", np.array([B_CFG, SEQ, KV, HEADS // KV, HD], dtype=np.int64))
    shape_kv_4d = add_const("shape_kv_4d", np.array([B_CFG, SEQ, HEADS, HD], dtype=np.int64))
    shape_m_qdim = add_const("shape_m_qdim", np.array([M, Q_DIM], dtype=np.int64))
    shape_bsh = add_const("shape_bsh", np.array([B_CFG, SEQ, H], dtype=np.int64))
    shape_tail_2d = add_const("shape_tail_2d", np.array([B_CFG * 4, H], dtype=np.int64))

    def rmsnorm(
        x_in_name: str,
        weight_key: str,
        trace_key: str,
        tag: str,
        input_max: float,
        act_dtype: str,
    ) -> str:
        nonlocal idx
        idx += 1
        g_np = dit_ref.w[f"feat_decoder.estimator.{weight_key}"].numpy().astype(np.float32)
        g = add_const(f"{tag}_g_{idx}", g_np)

        if input_max > 128.0:
            scale_c = 1.0 / 64.0
            eps_val = max(dit_ref.EPS * (scale_c * scale_c), 2.4e-7)
        elif input_max > 16.0:
            scale_c = 1.0 / 4.0
            eps_val = max(dit_ref.EPS * (scale_c * scale_c), 6.25e-7)
        else:
            scale_c = 1.0
            eps_val = dit_ref.EPS

        if scale_c != 1.0:
            sc_c = add_const(f"{tag}_sc_{idx}", np.array(scale_c, dtype=np.float32))
            ep_c = add_const(f"{tag}_ep_{idx}", np.array(eps_val, dtype=np.float32))
            xs = f"{tag}_xs_{idx}"
            nodes.append(helper.make_node("Mul", [x_in_name, sc_c], [xs]))
        else:
            xs = x_in_name
            ep_c = eps_c

        sq = f"{tag}_sq_{idx}"
        mean = f"{tag}_mean_{idx}"
        add = f"{tag}_add_{idx}"
        rs = f"{tag}_sqrt_{idx}"
        norm = f"{tag}_norm_{idx}"
        out = f"{tag}_rn_{idx}"
        nodes.append(helper.make_node("Mul", [xs, xs], [sq]))
        if axes_neg1 is not None:
            nodes.append(helper.make_node("ReduceMean", [sq, axes_neg1], [mean], keepdims=1))
        else:
            nodes.append(helper.make_node("ReduceMean", [sq], [mean], axes=[-1], keepdims=1))
        nodes.append(helper.make_node("Add", [mean, ep_c], [add]))
        nodes.append(helper.make_node("Sqrt", [add], [rs]))
        nodes.append(helper.make_node("Div", [xs, rs], [norm]))
        nodes.append(helper.make_node("Mul", [norm, g], [out]))
        rn_dq, _, _ = qdq_act(out, trace_key, f"{tag}_rnq", act_dtype)
        return rn_dq

    def apply_rope(x_4d: str, trace_key: str, tag: str, act_dtype: str) -> str:
        nonlocal idx
        idx += 1
        x1 = f"{tag}_x1_{idx}"
        x2 = f"{tag}_x2_{idx}"
        nx2 = f"{tag}_nx2_{idx}"
        rot = f"{tag}_rot_{idx}"
        mc = f"{tag}_mc_{idx}"
        ms = f"{tag}_ms_{idx}"
        out = f"{tag}_out_{idx}"
        nodes.append(helper.make_node("Slice", [x_4d, sl_0, sl_64, sl_ax3], [x1]))
        nodes.append(helper.make_node("Slice", [x_4d, sl_64, sl_128, sl_ax3], [x2]))
        nodes.append(helper.make_node("Mul", [x2, neg_one], [nx2]))
        nodes.append(helper.make_node("Concat", [nx2, x1], [rot], axis=3))
        nodes.append(helper.make_node("Mul", [x_4d, rope_cos], [mc]))
        nodes.append(helper.make_node("Mul", [rot, rope_sin], [ms]))
        nodes.append(helper.make_node("Add", [mc, ms], [out]))
        out_dq, _, _ = qdq_act(out, trace_key, f"{tag}_q", act_dtype)
        return out_dq

    # Graph Inputs (all FP32, static shapes)
    if B_SENT == 1:
        inputs = [
            helper.make_tensor_value_info("x_in", TensorProto.FLOAT, [4, 64]),
            helper.make_tensor_value_info("mu_in", TensorProto.FLOAT, [2, 1024]),
            helper.make_tensor_value_info("cond_in", TensorProto.FLOAT, [4, 64]),
            helper.make_tensor_value_info("sin_t", TensorProto.FLOAT, [1, 1024]),
            helper.make_tensor_value_info("sin_dt", TensorProto.FLOAT, [1, 1024]),
        ]
        x_in_2d = "x_in"
        cond_in_2d = "cond_in"
    else:
        inputs = [
            helper.make_tensor_value_info("x_in", TensorProto.FLOAT, [B_SENT, 4, 64]),
            helper.make_tensor_value_info("mu_in", TensorProto.FLOAT, [B_SENT, 2, 1024]),
            helper.make_tensor_value_info("cond_in", TensorProto.FLOAT, [B_SENT, 4, 64]),
            helper.make_tensor_value_info("sin_t", TensorProto.FLOAT, [1, 1024]),
            helper.make_tensor_value_info("sin_dt", TensorProto.FLOAT, [1, 1024]),
        ]
        shape_in_2d = add_const("shape_in_2d", np.array([B_SENT * 4, 64], dtype=np.int64))
        nodes.append(helper.make_node("Reshape", ["x_in", shape_in_2d], ["x_in_2d"]))
        nodes.append(helper.make_node("Reshape", ["cond_in", shape_in_2d], ["cond_in_2d"]))
        x_in_2d = "x_in_2d"
        cond_in_2d = "cond_in_2d"

    x_in_dq, _, _ = qdq_act(x_in_2d, "x_in", "xin", io_act_dtype)
    cond_in_dq, _, _ = qdq_act(cond_in_2d, "cond_in", "condin", io_act_dtype)
    sin_t_dq, _, _ = qdq_act("sin_t", "sin_t", "sint", io_act_dtype, fixed_range=(-1.0, 1.0))
    sin_dt_dq, _, _ = qdq_act("sin_dt", "sin_dt", "sindt", io_act_dtype, fixed_range=(-1.0, 1.0))

    # Input projections
    x_emb = qlinear(x_in_dq, "in_proj.weight", "x_emb", "in_proj", io_act_dtype, "in_proj.bias")
    cond_emb = qlinear(cond_in_dq, "cond_proj.weight", "cond_emb", "cond_proj", io_act_dtype, "cond_proj.bias")

    # time_mlp: linear_1 -> SiLU -> linear_2
    t1 = qlinear(sin_t_dq, "time_mlp.linear_1.weight", "time_l1", "t_l1", io_act_dtype, "time_mlp.linear_1.bias")
    nodes.append(helper.make_node("Sigmoid", [t1], ["t_sig"]))
    t_sig_dq, _, _ = qdq_act("t_sig", "time_sig", "t_sig", io_act_dtype, fixed_range=(0.0, 1.0))
    nodes.append(helper.make_node("Mul", [t1, t_sig_dq], ["t_silu"]))
    t_silu_dq, _, _ = qdq_act("t_silu", "time_silu", "t_silu", io_act_dtype)
    t2 = qlinear(t_silu_dq, "time_mlp.linear_2.weight", "time_l2", "t_l2", io_act_dtype, "time_mlp.linear_2.bias")

    # delta_time_mlp: linear_1 -> SiLU -> linear_2
    dt1 = qlinear(sin_dt_dq, "delta_time_mlp.linear_1.weight", "dtime_l1", "dt_l1", io_act_dtype, "delta_time_mlp.linear_1.bias")
    nodes.append(helper.make_node("Sigmoid", [dt1], ["dt_sig"]))
    dt_sig_dq, _, _ = qdq_act("dt_sig", "dtime_sig", "dt_sig", io_act_dtype, fixed_range=(0.0, 1.0))
    nodes.append(helper.make_node("Mul", [dt1, dt_sig_dq], ["dt_silu"]))
    dt_silu_dq, _, _ = qdq_act("dt_silu", "dtime_silu", "dt_silu", io_act_dtype)
    dt2 = qlinear(dt_silu_dq, "delta_time_mlp.linear_2.weight", "dtime_l2", "dt_l2", io_act_dtype, "delta_time_mlp.linear_2.bias")

    nodes.append(helper.make_node("Add", [t2, dt2], ["t_emb_raw"]))

    if B_SENT == 1:
        zeros_mu_c = add_const("zeros_mu_f32", np.zeros((2, H), dtype=np.float32))
        nodes.append(helper.make_node("Concat", ["mu_in", "t_emb_raw", cond_emb, x_emb], ["b0_raw"], axis=0))
        nodes.append(helper.make_node("Concat", [zeros_mu_c, "t_emb_raw", cond_emb, x_emb], ["b1_raw"], axis=0))
        nodes.append(helper.make_node("Concat", ["b0_raw", "b1_raw"], ["seq_raw"], axis=0))
    else:
        # Exact per-sentence [b0_cond, b0_uncond, b1_cond, b1_uncond, ...] stacking -> [B_CFG * 11, 1024]
        shape_emb_3d = add_const("shape_emb_3d", np.array([B_SENT, 4, H], dtype=np.int64))
        shape_t_3d = add_const("shape_t_3d", np.array([1, 1, H], dtype=np.int64))
        shape_branch_4d = add_const("shape_branch_4d", np.array([B_SENT, 1, SEQ, H], dtype=np.int64))
        shape_seq_2d = add_const("shape_seq_2d", np.array([M, H], dtype=np.int64))
        zeros_mu_c = add_const("zeros_mu_f32", np.zeros((B_SENT, 2, H), dtype=np.float32))

        nodes.append(helper.make_node("Reshape", [x_emb, shape_emb_3d], ["x_emb_3d"]))
        nodes.append(helper.make_node("Reshape", [cond_emb, shape_emb_3d], ["cond_emb_3d"]))
        nodes.append(helper.make_node("Reshape", ["t_emb_raw", shape_t_3d], ["t_emb_11h"]))
        nodes.append(helper.make_node("Concat", ["t_emb_11h"] * B_SENT, ["t_emb_3d"], axis=0))

        nodes.append(helper.make_node("Concat", ["mu_in", "t_emb_3d", "cond_emb_3d", "x_emb_3d"], ["b_cond_3d"], axis=1))
        nodes.append(helper.make_node("Concat", [zeros_mu_c, "t_emb_3d", "cond_emb_3d", "x_emb_3d"], ["b_uncond_3d"], axis=1))
        nodes.append(helper.make_node("Reshape", ["b_cond_3d", shape_branch_4d], ["b_cond_4d"]))
        nodes.append(helper.make_node("Reshape", ["b_uncond_3d", shape_branch_4d], ["b_uncond_4d"]))
        nodes.append(helper.make_node("Concat", ["b_cond_4d", "b_uncond_4d"], ["seq_4d"], axis=1))
        nodes.append(helper.make_node("Reshape", ["seq_4d", shape_seq_2d], ["seq_raw"]))

    cur = "seq_raw"

    def trace_max_abs(key: str) -> float:
        return float(max(np.abs(a).max() for a in trace[key]))

    # 12 Bidirectional MiniCPM4 Layers with exact LongRoPE
    for l in range(dit_ref.LAYERS):
        lp = f"decoder.layers.{l}"
        p = f"L{l}"
        ldtype = layer_act_dtypes[l]

        in_max = trace_max_abs("seq_in" if l == 0 else f"L{l - 1}_r2")
        h_in = rmsnorm(cur, f"{lp}.input_layernorm.weight", f"{p}_n1", f"{p}_n1", in_max, ldtype)
        q = qlinear(h_in, f"{lp}.self_attn.q_proj.weight", f"{p}_q", f"{p}_q", ldtype)
        k = qlinear(h_in, f"{lp}.self_attn.k_proj.weight", f"{p}_k", f"{p}_k", ldtype)
        v = qlinear(h_in, f"{lp}.self_attn.v_proj.weight", f"{p}_v", f"{p}_v", ldtype)

        # Q: [M, 2048] -> [B_CFG, 11, 16, 128] -> [B_CFG, 16, 11, 128] -> LongRoPE
        nodes.append(helper.make_node("Reshape", [q, shape_q_4d], [f"{p}_q4"]))
        nodes.append(helper.make_node("Transpose", [f"{p}_q4"], [f"{p}_qt"], perm=[0, 2, 1, 3]))
        qt_rope = apply_rope(f"{p}_qt", f"{p}_qr", f"{p}_qrope", ldtype)

        def expand_kv(kv_name: str, kn: str) -> str:
            nodes.append(helper.make_node("Reshape", [kv_name, shape_kv_5d], [f"{p}_{kn}5"]))
            nodes.append(helper.make_node("Expand", [f"{p}_{kn}5", shape_kv_exp], [f"{p}_{kn}ex"]))
            nodes.append(helper.make_node("Reshape", [f"{p}_{kn}ex", shape_kv_4d], [f"{p}_{kn}4"]))
            nodes.append(helper.make_node("Transpose", [f"{p}_{kn}4"], [f"{p}_{kn}t"], perm=[0, 2, 1, 3]))
            return f"{p}_{kn}t"

        kt_base = expand_kv(k, "k")
        vt = expand_kv(v, "v")
        kt_rope = apply_rope(kt_base, f"{p}_kr", f"{p}_krope", ldtype)
        nodes.append(helper.make_node("Transpose", [kt_rope], [f"{p}_ktT"], perm=[0, 1, 3, 2]))

        nodes.append(helper.make_node("MatMul", [qt_rope, f"{p}_ktT"], [f"{p}_sc"]))
        nodes.append(helper.make_node("Mul", [f"{p}_sc", inv_sqrt_hd], [f"{p}_scs"]))
        nodes.append(helper.make_node("Softmax", [f"{p}_scs"], [f"{p}_pr"], axis=-1))
        probs_dq, _, _ = qdq_act(f"{p}_pr", f"{p}_pr", f"{p}_pr", ldtype, fixed_range=(0.0, 1.0))

        nodes.append(helper.make_node("MatMul", [probs_dq, vt], [f"{p}_ctx"]))
        nodes.append(helper.make_node("Transpose", [f"{p}_ctx"], [f"{p}_ctxt"], perm=[0, 2, 1, 3]))
        nodes.append(helper.make_node("Reshape", [f"{p}_ctxt", shape_m_qdim], [f"{p}_ctx2d"]))
        ctx_dq, _, _ = qdq_act(f"{p}_ctx2d", f"{p}_ctx", f"{p}_ctx", ldtype)

        o = qlinear(ctx_dq, f"{lp}.self_attn.o_proj.weight", f"{p}_o", f"{p}_o", ldtype)
        nodes.append(helper.make_node("Add", [cur, o], [f"{p}_res1"]))
        res1_out = f"{p}_res1"

        # SwiGLU FFN
        r1_max = trace_max_abs(f"{p}_r1")
        h_ff = rmsnorm(res1_out, f"{lp}.post_attention_layernorm.weight", f"{p}_n2", f"{p}_n2", r1_max, ldtype)
        gate = qlinear(h_ff, f"{lp}.mlp.gate_proj.weight", f"{p}_gate", f"{p}_gate", ldtype)
        up = qlinear(h_ff, f"{lp}.mlp.up_proj.weight", f"{p}_up", f"{p}_up", ldtype)
        nodes.append(helper.make_node("Sigmoid", [gate], [f"{p}_sig"]))
        sig_dq, _, _ = qdq_act(f"{p}_sig", f"{p}_sig", f"{p}_sig", ldtype, fixed_range=(0.0, 1.0))
        nodes.append(helper.make_node("Mul", [gate, sig_dq], [f"{p}_silu"]))
        silu_dq, _, _ = qdq_act(f"{p}_silu", f"{p}_silu", f"{p}_silu", ldtype)
        nodes.append(helper.make_node("Mul", [silu_dq, up], [f"{p}_ffm"]))

        # L0 FFN injects the ~11,210 massive activation on token 2 while x_emb is ~1-4 (1000x ratio).
        if l in float_down_layers:
            down = float_linear(f"{p}_ffm", f"{lp}.mlp.down_proj.weight", f"{p}_down")
        else:
            ffm_dq, _, _ = qdq_act(f"{p}_ffm", f"{p}_ffm", f"{p}_ffm", ldtype)
            down = qlinear(ffm_dq, f"{lp}.mlp.down_proj.weight", f"{p}_down", f"{p}_down", ldtype)

        nodes.append(helper.make_node("Add", [res1_out, down], [f"{p}_res2"]))
        cur = f"{p}_res2"

    # Final norm -> slice last 4 tokens of each branch -> [B_CFG*4, 1024] -> out_proj -> [B_CFG*4, 64]
    final_n = rmsnorm(cur, "decoder.norm.weight", "final_n", "final_n", trace_max_abs("L11_r2"), io_act_dtype)
    nodes.append(helper.make_node("Reshape", [final_n, shape_bsh], ["final_bsh"]))
    nodes.append(helper.make_node("Slice", ["final_bsh", sl_7, sl_11, sl_ax1], ["final_tail"]))
    nodes.append(helper.make_node("Reshape", ["final_tail", shape_tail_2d], ["final_tail_2d"]))

    vel_raw = float_linear("final_tail_2d", "out_proj.weight", "out_proj", "out_proj.bias")
    if B_SENT == 1:
        nodes.append(helper.make_node("Identity", [vel_raw], ["vel_out"]))
        out = helper.make_tensor_value_info("vel_out", TensorProto.FLOAT, [8, 64])
    else:
        shape_vel_3d = add_const("shape_vel_3d", np.array([B_SENT, 8, 64], dtype=np.int64))
        nodes.append(helper.make_node("Reshape", [vel_raw, shape_vel_3d], ["vel_out"]))
        out = helper.make_tensor_value_info("vel_out", TensorProto.FLOAT, [B_SENT, 8, 64])

    ptag = precision_tag or dtype_act
    graph = helper.make_graph(
        nodes,
        f"voxcpm2_locdit_v2_real_b{B_SENT}_{ptag}",
        inputs,
        [out],
        inits,
    )
    opset_imports = [helper.make_opsetid("", 21 if weight_bits == 4 else 17)]
    if uses_uint16:
        opset_imports.append(helper.make_opsetid("com.microsoft", 1))
    model = helper.make_model(graph, opset_imports=opset_imports)
    model.ir_version = 10 if weight_bits == 4 else 9

    onnx.checker.check_model(model)
    allowed_ops = {
        "QuantizeLinear", "DequantizeLinear", "MatMul", "Add", "Mul", "Div",
        "Sqrt", "ReduceMean", "Sigmoid", "Softmax", "Reshape", "Transpose",
        "Expand", "Slice", "Concat", "Identity",
    }
    used_ops = sorted({n.op_type for n in model.graph.node})
    disallowed = set(used_ops) - allowed_ops
    assert not disallowed, f"Disallowed ops for HTP v69: {disallowed}"

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    onnx.save(model, out_path)
    sz_mb = os.path.getsize(out_path) / (1024.0 * 1024.0)
    w16_layers = [l for l, d in enumerate(layer_act_dtypes) if d == "uint16"]
    print(
        f"[export] Saved {out_path} ({sz_mb:.2f} MB, B={B_SENT}, {len(nodes)} nodes, "
        f"io={io_act_dtype}, w8a16_layers={w16_layers}, ops={used_ops})"
    )


# ============================================================================
# 4. Host Numerical Verification Gate (Single-Step + Full 6-Step CFG-Zero*)
# ============================================================================


def calc_metrics(ref: np.ndarray, test: np.ndarray) -> Tuple[float, float, float, float]:
    r = ref.astype(np.float64).ravel()
    t = test.astype(np.float64).ravel()
    cos = float(np.dot(r, t) / (np.linalg.norm(r) * np.linalg.norm(t) + 1e-12))
    r_c = r - r.mean()
    t_c = t - t.mean()
    pearson = float(np.dot(r_c, t_c) / (np.linalg.norm(r_c) * np.linalg.norm(t_c) + 1e-12))
    sig_pow = float(np.mean(r * r))
    err_pow = float(np.mean((r - t) ** 2))
    snr_db = 10.0 * math.log10((sig_pow + 1e-12) / (err_pow + 1e-12))
    max_abs = float(np.max(np.abs(r - t)))
    return cos, pearson, snr_db, max_abs


def run_six_step_euler(
    step_fn,
    mu_in: np.ndarray,
    cond_in: np.ndarray,
    init_noise: np.ndarray,
    n_timesteps: int = 6,
    cfg_value: float = 2.0,
    use_cfg_zero_star: bool = True,
) -> np.ndarray:
    x = init_noise.copy().astype(np.float32)
    sin_dt = sinusoidal_pos_emb_np(0.0, 1024, 1000.0)
    t_span = cfm_sway_t_span(n_timesteps, 1.0)
    zero_init_steps = max(1, int(len(t_span) * 0.04))
    t_val = float(t_span[0])
    dt_val = float(t_span[0] - t_span[1])

    for step in range(1, len(t_span)):
        if not (use_cfg_zero_star and step <= zero_init_steps):
            sin_t = sinusoidal_pos_emb_np(t_val, 1024, 1000.0)
            vel = step_fn(x, mu_in, cond_in, sin_t, sin_dt)
            pos_v = vel[:4]
            neg_v = vel[4:]
            st_star = cfg_zero_star_scale_np(pos_v, neg_v) if use_cfg_zero_star else 1.0
            neg_s = neg_v * st_star
            dphi = neg_s + cfg_value * (pos_v - neg_s)
            x = x - dt_val * dphi
        t_val -= dt_val
        if step < len(t_span) - 1:
            dt_val = t_val - float(t_span[step + 1])
    return x


def verify_onnx_models(
    dit_ref: RealLocDiTV2Ref,
    eval_samples: List[Dict[str, np.ndarray]],
    onnx_paths: Dict[str, str],
) -> Dict[str, dict]:
    so = ort.SessionOptions()
    so.intra_op_num_threads = 8
    so.inter_op_num_threads = 1
    sessions = {
        label: ort.InferenceSession(path, sess_options=so, providers=["CPUExecutionProvider"])
        for label, path in onnx_paths.items()
    }

    def pt_step(x, mu, cond, sin_t, sin_dt):
        return dit_ref.forward_with_trace(
            torch.from_numpy(x),
            torch.from_numpy(mu),
            torch.from_numpy(cond),
            torch.from_numpy(sin_t),
            torch.from_numpy(sin_dt),
            trace=None,
        ).numpy()

    def make_ort_step(sess):
        def _fn(x, mu, cond, sin_t, sin_dt):
            return sess.run(
                ["vel_out"],
                {
                    "x_in": x.astype(np.float32),
                    "mu_in": mu.astype(np.float32),
                    "cond_in": cond.astype(np.float32),
                    "sin_t": sin_t.astype(np.float32),
                    "sin_dt": sin_dt.astype(np.float32),
                },
            )[0]
        return _fn

    # 1. Single-step verification on 8 points spanning t in [0.1, 0.9]
    t_grid = np.linspace(0.1, 0.9, 8, dtype=np.float32)
    sin_dt = sinusoidal_pos_emb_np(0.0, 1024, 1000.0)
    rng = np.random.default_rng(777)

    results: Dict[str, dict] = {}
    print("\n================ HOST NUMERICAL VERIFICATION GATE ================")
    for label, sess in sessions.items():
        ort_step = make_ort_step(sess)
        ref_list, out_list = [], []
        per_t_snrs = []
        for idx_t, tv in enumerate(t_grid):
            s = eval_samples[idx_t % len(eval_samples)]
            # Interpolate realistic noisy x_in at target t
            x_test = (1.0 - float(tv)) * s["cond_in"] + float(tv) * rng.standard_normal((4, 64)).astype(np.float32)
            sin_t = sinusoidal_pos_emb_np(float(tv), 1024, 1000.0)
            y_ref = pt_step(x_test, s["mu_in"], s["cond_in"], sin_t, sin_dt)
            y_ort = ort_step(x_test, s["mu_in"], s["cond_in"], sin_t, sin_dt)
            ref_list.append(y_ref)
            out_list.append(y_ort)
            _, _, snr_i, _ = calc_metrics(y_ref, y_ort)
            per_t_snrs.append(snr_i)

        cos1, r1, snr1, max1 = calc_metrics(np.stack(ref_list), np.stack(out_list))

        # 2. Full 6-step Euler CFG-Zero* verification across 4 distinct held-out patches
        ref_patches, ort_patches = [], []
        unique_patches = []
        seen = set()
        for s in eval_samples:
            key = (s["prompt_idx"], s["patch_idx"])
            if key not in seen:
                seen.add(key)
                unique_patches.append(s)
            if len(unique_patches) >= 4:
                break

        for pidx, s in enumerate(unique_patches):
            z0 = np.random.default_rng(1000 + pidx).standard_normal((4, 64)).astype(np.float32)
            p_ref = run_six_step_euler(pt_step, s["mu_in"], s["cond_in"], z0, n_timesteps=6, cfg_value=2.0)
            p_ort = run_six_step_euler(ort_step, s["mu_in"], s["cond_in"], z0, n_timesteps=6, cfg_value=2.0)
            ref_patches.append(p_ref)
            ort_patches.append(p_ort)

        cos6, r6, snr6, max6 = calc_metrics(np.stack(ref_patches), np.stack(ort_patches))
        results[label] = {
            "single_step": {"cos": cos1, "pearson": r1, "snr_db": snr1, "max_abs": max1, "min_t_snr_db": min(per_t_snrs)},
            "six_step": {"cos": cos6, "pearson": r6, "snr_db": snr6, "max_abs": max6},
        }
        print(
            f"[{label}]\n"
            f"  Single-step (8 pts t∈[0.1,0.9]): cosine={cos1:.6f}  pearson={r1:.6f}  SNR={snr1:.2f} dB (min={min(per_t_snrs):.2f} dB)  max_abs={max1:.5f}\n"
            f"  Full 6-step Euler CFG-Zero* (4 patches): cosine={cos6:.6f}  pearson={r6:.6f}  SNR={snr6:.2f} dB  max_abs={max6:.5f}"
        )
    print("==================================================================\n")
    return results


def verify_b4_lane_independence(
    b1_path: str,
    b4_path: str,
    all_samples: List[Dict[str, np.ndarray]],
    label: str = "W8A16",
) -> Tuple[float, float]:
    """Verify B=4 matches B=1 to <1e-4 per lane across 4 DIFFERENT real sentences (zero cross-lane leakage)."""
    so = ort.SessionOptions()
    so.intra_op_num_threads = 8
    so.inter_op_num_threads = 1
    s1 = ort.InferenceSession(b1_path, sess_options=so, providers=["CPUExecutionProvider"])
    s4 = ort.InferenceSession(b4_path, sess_options=so, providers=["CPUExecutionProvider"])

    # Pick 4 samples from 4 distinct prompts!
    distinct: List[Dict[str, np.ndarray]] = []
    seen_p = set()
    for s in all_samples:
        if s["prompt_idx"] not in seen_p and s["patch_idx"] >= 1:
            seen_p.add(s["prompt_idx"])
            distinct.append(s)
        if len(distinct) == 4:
            break
    if len(distinct) < 4:
        distinct = all_samples[:4]

    sin_t = sinusoidal_pos_emb_np(0.5, 1024, 1000.0)
    sin_dt = sinusoidal_pos_emb_np(0.0, 1024, 1000.0)

    x_b4 = np.stack([s["x_in"] for s in distinct], axis=0).astype(np.float32)       # [4, 4, 64]
    mu_b4 = np.stack([s["mu_in"] for s in distinct], axis=0).astype(np.float32)     # [4, 2, 1024]
    cond_b4 = np.stack([s["cond_in"] for s in distinct], axis=0).astype(np.float32) # [4, 4, 64]

    vel_b4 = s4.run(
        ["vel_out"],
        {"x_in": x_b4, "mu_in": mu_b4, "cond_in": cond_b4, "sin_t": sin_t, "sin_dt": sin_dt},
    )[0]
    assert vel_b4.shape == (4, 8, 64), f"Unexpected B=4 vel_out shape {vel_b4.shape}"

    lane_diffs = []
    for b in range(4):
        vel_b1 = s1.run(
            ["vel_out"],
            {
                "x_in": x_b4[b],
                "mu_in": mu_b4[b],
                "cond_in": cond_b4[b],
                "sin_t": sin_t,
                "sin_dt": sin_dt,
            },
        )[0]
        diff = float(np.max(np.abs(vel_b4[b] - vel_b1)))
        lane_diffs.append(diff)

    max_step_diff = max(lane_diffs)

    # Also verify full 6-step Euler CFG-Zero* B=4 vs B=1 per lane!
    rng = np.random.default_rng(4242)
    z0_b4 = rng.standard_normal((4, 4, 64)).astype(np.float32)
    x_cur = z0_b4.copy()
    t_span = cfm_sway_t_span(6, 1.0)
    zero_init_steps = max(1, int(len(t_span) * 0.04))
    t_val = float(t_span[0])
    dt_val = float(t_span[0] - t_span[1])
    for step in range(1, len(t_span)):
        if not (step <= zero_init_steps):
            st = sinusoidal_pos_emb_np(t_val, 1024, 1000.0)
            vel = s4.run(
                ["vel_out"],
                {"x_in": x_cur, "mu_in": mu_b4, "cond_in": cond_b4, "sin_t": st, "sin_dt": sin_dt},
            )[0]
            for b in range(4):
                pos_v = vel[b, :4]
                neg_v = vel[b, 4:]
                st_star = cfg_zero_star_scale_np(pos_v, neg_v)
                neg_s = neg_v * st_star
                dphi = neg_s + 2.0 * (pos_v - neg_s)
                x_cur[b] = x_cur[b] - dt_val * dphi
        t_val -= dt_val
        if step < len(t_span) - 1:
            dt_val = t_val - float(t_span[step + 1])

    def b1_step(x, mu, cond, st, sdt):
        return s1.run(
            ["vel_out"],
            {"x_in": x, "mu_in": mu, "cond_in": cond, "sin_t": st, "sin_dt": sdt},
        )[0]

    six_diffs = []
    for b in range(4):
        p_b1 = run_six_step_euler(b1_step, mu_b4[b], cond_b4[b], z0_b4[b], n_timesteps=6, cfg_value=2.0)
        six_diffs.append(float(np.max(np.abs(x_cur[b] - p_b1))))
    max_six_diff = max(six_diffs)

    print(
        f"[B=4 lane-isolation {label}] 4 distinct prompts (ids={[s['prompt_idx'] for s in distinct]}):\n"
        f"  single-step max_abs per lane = {[round(d, 7) for d in lane_diffs]} (max={max_step_diff:.2e})\n"
        f"  6-step Euler max_abs per lane = {[round(d, 7) for d in six_diffs]} (max={max_six_diff:.2e})"
    )
    assert max_step_diff < 1e-4, f"B=4 lane leakage detected! max_step_diff={max_step_diff}"
    assert max_six_diff < 1e-4, f"B=4 6-step lane leakage detected! max_six_diff={max_six_diff}"
    return max_step_diff, max_six_diff


def search_mixed_precision_config(
    dit_ref: RealLocDiTV2Ref,
    trace: Dict[str, List[np.ndarray]],
    eval_samples: List[Dict[str, np.ndarray]],
    tmp_dir: str,
) -> Tuple[List[int] | None, dict | None]:
    """Search minimal W8A16 layer set for `mixed` precision (target single-step SNR >= 22 dB, hard gate >= 20 dB)."""
    print("\n================ MIXED-PRECISION SENSITIVITY SEARCH ================")
    candidates = [
        ("L0_only", [0]),
        ("L0_L11", [0, 11]),
    ]
    best_layers: List[int] | None = None
    best_metrics: dict | None = None
    tmp_path = os.path.join(tmp_dir, "_tmp_mixed_probe.onnx")

    def eval_layer_set(name: str, w16_layers: List[int]) -> dict:
        ldtypes = ["uint16" if l in w16_layers else "uint8" for l in range(dit_ref.LAYERS)]
        export_calibrated_qdq_onnx(
            dit_ref,
            trace,
            tmp_path,
            dtype_act="uint8",
            batch_size=1,
            layer_act_dtypes=ldtypes,
            io_act_dtype="uint16",
            precision_tag=f"mixed_{name}",
        )
        m = verify_onnx_models(dit_ref, eval_samples, {f"MIXED({name})": tmp_path})[f"MIXED({name})"]
        return m

    for name, w16_layers in candidates:
        m = eval_layer_set(name, w16_layers)
        snr1 = m["single_step"]["snr_db"]
        if best_metrics is None or snr1 > best_metrics["single_step"]["snr_db"]:
            best_layers = list(w16_layers)
            best_metrics = m
        if snr1 >= 22.0:
            print(f"[mixed] Candidate {name} ({w16_layers}) achieved SNR={snr1:.2f} dB >= 22.0 dB!")
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            return w16_layers, m

    # If neither L0 nor L0+L11 reached 22 dB, measure individual layer sensitivity when promoted from W8A8 -> W8A16
    print("[mixed] Base candidates < 22 dB; measuring per-layer W8A8->W8A16 sensitivity (with L0 fixed W8A16)...")
    layer_scores: List[Tuple[float, int]] = []
    for cand_l in range(1, dit_ref.LAYERS):
        m = eval_layer_set(f"L0_L{cand_l}", [0, cand_l])
        layer_scores.append((m["single_step"]["snr_db"], cand_l))
    layer_scores.sort(reverse=True)
    print("[mixed] Ranked layers (SNR when paired with L0 in W8A16):", [(l, round(s, 2)) for s, l in layer_scores])

    # Try top-2 sensitive (L0 + top1 + top2 -> 3 W8A16 layers, 9 W8A8 layers) and top-3 (4 W8A16 layers, 8 W8A8)
    for k in (2, 3):
        w16_layers = sorted([0] + [l for _, l in layer_scores[:k]])
        m = eval_layer_set(f"top{k}", w16_layers)
        snr1 = m["single_step"]["snr_db"]
        if best_metrics is None or snr1 > best_metrics["single_step"]["snr_db"]:
            best_layers = list(w16_layers)
            best_metrics = m
        if snr1 >= 22.0:
            print(f"[mixed] Top-{k} sensitive {w16_layers} achieved SNR={snr1:.2f} dB >= 22.0 dB!")
            break

    if os.path.exists(tmp_path):
        os.remove(tmp_path)
    return best_layers, best_metrics


def main():
    torch.set_num_threads(8)
    parser = argparse.ArgumentParser(description="Export calibrated real-weight VoxCPM2 LocDiT V2 QDQ ONNX models.")
    parser.add_argument(
        "--hf-dir",
        default=default_voxcpm2_hf_dir(),
        help="Path to openbmb/VoxCPM2 HF weights (default: $VOXCPM2_HF_DIR or ./voxcpm2-hf)",
    )
    parser.add_argument("--out-dir", default="./out/htp-onnx", help="Output directory for ONNX artifacts")
    parser.add_argument("--patches-per-prompt", type=int, default=6)
    parser.add_argument("--batch-sizes", default="1,4", help="Comma-separated batch sizes, e.g. 1,4")
    parser.add_argument(
        "--precision",
        default="w8a16,mixed",
        help="Precision mode(s): w8a16, mixed, w8a8 (or comma-separated list)",
    )
    parser.add_argument(
        "--calib-cache",
        default="",
        help="Optional calibration trajectory cache (.npz); defaults to <out-dir>/_calib_v2_cache.npz",
    )
    parser.add_argument("--float-down", default="0", help="Floating down projections for W8A16 export")
    args = parser.parse_args()
    calib_cache = args.calib_cache or os.path.join(args.out_dir, "_calib_v2_cache.npz")

    batch_sizes = [int(x.strip()) for x in args.batch_sizes.split(",") if x.strip()]
    precisions = [x.strip().lower() for x in args.precision.split(",") if x.strip()]
    for p in precisions:
        if p not in ("w4a16", "w8a16", "mixed", "w8a8"):
            raise ValueError(f"Unsupported --precision '{p}' (expected w4a16|w8a16|mixed|w8a8)")

    safetensors_path = os.path.join(args.hf_dir, "model.safetensors")
    config_path = os.path.join(args.hf_dir, "config.json")
    tokenizer_path = os.path.join(args.hf_dir, "tokenizer.json")

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    dit_weights: Dict[str, torch.Tensor] = {}
    with safe_open(safetensors_path, framework="pt", device="cpu") as f:
        for k in f.keys():
            if k.startswith("feat_decoder.estimator."):
                dit_weights[k] = f.get_tensor(k)
    print(f"[load] Loaded {len(dit_weights)} real feat_decoder.estimator.* tensors from {safetensors_path}")

    dit_ref = RealLocDiTV2Ref(dit_weights, cfg)

    calib_prompts = [
        "窗外的秋风轻轻吹过，桌上摊开着一封泛黄的旧信。",
        "夜色沿着青石街缓缓铺开，雨滴落在屋檐上发出清脆的声响。",
        "在人工智能快速发展的时代，端侧语音合成正在变得越来越流畅自然。",
        "你好，欢迎收听今天的科技播客，我们来聊聊移动芯片的异构加速。",
    ]
    eval_prompts = [
        "清晨的阳光穿过树叶洒在湖面上，远处的山峦被薄雾轻轻笼罩。",
    ]

    if calib_cache and os.path.exists(calib_cache):
        all_samples = load_calib_cache(calib_cache)
    else:
        all_prompts = calib_prompts + eval_prompts
        all_samples = collect_real_calibration_trajectories(
            safetensors_path, config_path, tokenizer_path, dit_ref, all_prompts,
            patches_per_prompt=args.patches_per_prompt, n_timesteps=6, cfg_value=2.0,
        )
        if calib_cache:
            save_calib_cache(calib_cache, all_samples)

    calib_samples = [s for s in all_samples if s["prompt_idx"] < len(calib_prompts)]
    eval_samples = [s for s in all_samples if s["prompt_idx"] >= len(calib_prompts)]

    print(f"[trace] Tracing exact FP32 activations across {len(calib_samples)} real steps...")
    trace: Dict[str, List[np.ndarray]] = {}
    for s in calib_samples:
        dit_ref.forward_with_trace(
            torch.from_numpy(s["x_in"]),
            torch.from_numpy(s["mu_in"]),
            torch.from_numpy(s["cond_in"]),
            torch.from_numpy(s["sin_t"]),
            torch.from_numpy(s["sin_dt"]),
            trace=trace,
        )
    print(f"[trace] Recorded {len(trace)} distinct activation tensors.")

    b1_verify_paths: Dict[str, str] = {}

    if "w4a16" in precisions:
        for bs in batch_sizes:
            p_out = os.path.join(args.out_dir, f"locdit_v2_real_b{bs}_w4a16.onnx")
            export_calibrated_qdq_onnx(
                dit_ref,
                trace,
                p_out,
                dtype_act="uint16",
                batch_size=bs,
                precision_tag="w4a16",
                weight_bits=4,
            )
            if bs == 1:
                b1_verify_paths["W4A16"] = p_out

    if "w8a16" in precisions:
        for bs in batch_sizes:
            p_out = os.path.join(args.out_dir, f"locdit_v2_real_b{bs}_w8a16.onnx")
            export_calibrated_qdq_onnx(dit_ref, trace, p_out, dtype_act="uint16", batch_size=bs, precision_tag="w8a16",
                                       float_down_layers=tuple(int(i) for i in args.float_down.split(",") if i.strip()))
            if bs == 1:
                b1_verify_paths["W8A16"] = p_out

    if "w8a8" in precisions:
        for bs in batch_sizes:
            p_out = os.path.join(args.out_dir, f"locdit_v2_real_b{bs}_w8a8.onnx")
            export_calibrated_qdq_onnx(dit_ref, trace, p_out, dtype_act="uint8", batch_size=bs, precision_tag="w8a8")
            if bs == 1:
                b1_verify_paths["W8A8"] = p_out

    mixed_exported = False
    if "mixed" in precisions:
        best_layers, best_m = search_mixed_precision_config(dit_ref, trace, eval_samples, args.out_dir)
        if best_layers is not None and best_m is not None and best_m["single_step"]["snr_db"] >= 20.0:
            ldtypes = ["uint16" if l in best_layers else "uint8" for l in range(dit_ref.LAYERS)]
            print(
                f"[mixed] PASS >= 20 dB gate! Exporting mixed models with W8A16 layers={best_layers} "
                f"(single-step SNR={best_m['single_step']['snr_db']:.2f} dB, cos={best_m['single_step']['cos']:.6f}; "
                f"6-step SNR={best_m['six_step']['snr_db']:.2f} dB, cos={best_m['six_step']['cos']:.6f})"
            )
            for bs in batch_sizes:
                p_out = os.path.join(args.out_dir, f"locdit_v2_real_b{bs}_mixed.onnx")
                export_calibrated_qdq_onnx(
                    dit_ref,
                    trace,
                    p_out,
                    dtype_act="uint8",
                    batch_size=bs,
                    layer_act_dtypes=ldtypes,
                    io_act_dtype="uint16",
                    precision_tag="mixed",
                )
                if bs == 1:
                    b1_verify_paths["MIXED"] = p_out
            mixed_exported = True
        else:
            best_snr = best_m["single_step"]["snr_db"] if best_m else float("nan")
            print(f"[mixed] SKIP exporting mixed models: best single-step SNR={best_snr:.2f} dB < 20.0 dB gate.")

    if b1_verify_paths:
        metrics = verify_onnx_models(dit_ref, eval_samples, b1_verify_paths)
        if "W8A16" in metrics:
            w8a16_1 = metrics["W8A16"]["single_step"]
            w8a16_6 = metrics["W8A16"]["six_step"]
            if w8a16_1["snr_db"] < 25.0 or w8a16_1["cos"] < 0.998:
                raise RuntimeError(
                    f"W8A16 single-step quality gate FAILED! single={w8a16_1}, six_step={w8a16_6}"
                )
            print(
                f"[PASS] W8A16 single-step gate PASSED (SNR={w8a16_1['snr_db']:.2f} dB, cos={w8a16_1['cos']:.6f}; "
                f"6-step SNR={w8a16_6['snr_db']:.2f} dB, cos={w8a16_6['cos']:.6f})!"
            )

    # Verify B=4 lane independence against B=1 for every exported precision that has both B=1 and B=4
    if 1 in batch_sizes and 4 in batch_sizes:
        if "w4a16" in precisions:
            verify_b4_lane_independence(
                os.path.join(args.out_dir, "locdit_v2_real_b1_w4a16.onnx"),
                os.path.join(args.out_dir, "locdit_v2_real_b4_w4a16.onnx"),
                all_samples,
                label="W4A16",
            )
        if "w8a16" in precisions:
            verify_b4_lane_independence(
                os.path.join(args.out_dir, "locdit_v2_real_b1_w8a16.onnx"),
                os.path.join(args.out_dir, "locdit_v2_real_b4_w8a16.onnx"),
                all_samples,
                label="W8A16",
            )
        if mixed_exported:
            verify_b4_lane_independence(
                os.path.join(args.out_dir, "locdit_v2_real_b1_mixed.onnx"),
                os.path.join(args.out_dir, "locdit_v2_real_b4_mixed.onnx"),
                all_samples,
                label="MIXED",
            )
        if "w8a8" in precisions:
            verify_b4_lane_independence(
                os.path.join(args.out_dir, "locdit_v2_real_b1_w8a8.onnx"),
                os.path.join(args.out_dir, "locdit_v2_real_b4_w8a8.onnx"),
                all_samples,
                label="W8A8",
            )


if __name__ == "__main__":
    main()
