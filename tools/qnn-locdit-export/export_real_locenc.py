#!/usr/bin/env python3
"""Real-Weight VoxCPM2 LocEnc (12L) + enc_to_lm_proj QDQ ONNX Exporter & Host Verifier.

Matches `voxcpm/modules/locenc/local_encoder.py` and
`crates/voice-models/src/voxcpm15/local_modules.rs` (`VoxCpmLocEnc`) bit-for-bit:
  - Input:  `patch_feat` [B, 4, 64] (FP32)
  - `in_proj`: [64 -> 1024] + bias
  - Prepend `feat_encoder.special_token` at position 0 -> [B, 5, 1024]
  - 12L bidirectional MiniCPM4 (`use_mup=false`, exact LongRoPE for seq_len=5,
    16 Q heads, 2 KV heads, head_dim=128, H=1024, I=4096, eps=1e-5)
  - Final `feat_encoder.encoder.norm.weight`
  - Slice CLS token at position 0 -> [B, 1024]
  - `enc_to_lm_proj`: [1024 -> 2048] + bias
  - Output: `lm_embed` [B, 2048] (FP32)

Exports HTP-v69-compatible opset-17 IR-9 QDQ ONNX graphs (`B=1` and `B=4`) using
HTP-native FP16 `float_linear` for any detected massive-activation outlier layer(s)
and for `enc_to_lm_proj`, so 100% of nodes pass `session.disable_cpu_ep_fallback=1`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from typing import Dict, List, Set, Tuple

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
from export_real_locdit import (
    RealLocDiTV2Ref,
    apply_rope_pt,
    calc_metrics,
    collect_real_calibration_trajectories,
    compute_act_qparams,
    quantize_weight_per_channel,
    rms_norm_pt,
    save_calib_cache,
)


class RealLocEncV2Ref(nn.Module):
    """Exact FP32 PyTorch reference of VoxCPM2 VoxCPMLocEnc + enc_to_lm_proj."""

    def __init__(self, weights: Dict[str, torch.Tensor], cfg: dict):
        super().__init__()
        self.cfg = cfg
        lm = cfg["lm_config"]
        enc = cfg["encoder_config"]
        self.H = enc["hidden_dim"]                  # 1024
        self.I = enc["ffn_dim"]                     # 4096
        self.HEADS = enc["num_heads"]               # 16
        self.KV_HEADS = lm["num_key_value_heads"]   # 2
        self.HD = enc["kv_channels"]                # 128
        self.LAYERS = enc["num_layers"]             # 12
        self.PATCH = cfg["patch_size"]              # 4
        self.FEAT_DIM = cfg["feat_dim"]             # 64
        self.LM_H = lm["hidden_size"]               # 2048
        self.SEQ = 1 + self.PATCH                   # 5
        self.EPS = float(lm["rms_norm_eps"])        # 1e-5
        assert not lm.get("use_mup", False), "Expected use_mup=false for VoxCPM2"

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

    def _lin(self, x: torch.Tensor, key_prefix: str, has_bias: bool = False) -> torch.Tensor:
        w = self.w[f"{key_prefix}.weight"]
        b = self.w[f"{key_prefix}.bias"] if has_bias else None
        return F.linear(x, w, b)

    @torch.inference_mode()
    def forward_with_trace(
        self,
        patch_feat: torch.Tensor,  # [B, 4, 64]
        trace: Dict[str, List[np.ndarray]] | None = None,
    ) -> torch.Tensor:
        def rec(name: str, t: torch.Tensor):
            if trace is not None:
                arr = t.detach().cpu().numpy()
                if name not in trace:
                    trace[name] = []
                trace[name].append(arr)

        B, P, D = patch_feat.shape
        assert P == self.PATCH and D == self.FEAT_DIM, f"Unexpected patch_feat shape {patch_feat.shape}"
        S = self.SEQ
        H = self.H
        HEADS = self.HEADS
        KV = self.KV_HEADS
        HD = self.HD
        inv_sqrt_hd = 1.0 / math.sqrt(float(HD))

        rec("patch_feat", patch_feat)
        x_flat = patch_feat.reshape(B * P, D)
        x_emb = self._lin(x_flat, "feat_encoder.in_proj", has_bias=True).view(B, P, H)
        rec("in_proj_out", x_emb)

        sp = self.w["feat_encoder.special_token"].view(1, 1, H).expand(B, 1, H)
        seq = torch.cat([sp, x_emb], dim=1)  # [B, 5, 1024]
        cur = seq.reshape(B * S, H)
        rec("seq_in", cur)

        for l in range(self.LAYERS):
            lp = f"feat_encoder.encoder.layers.{l}"
            p = f"L{l}"

            h_in = rms_norm_pt(cur, self.w[f"{lp}.input_layernorm.weight"], self.EPS)
            rec(f"{p}_n1", h_in)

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

            h_ff = rms_norm_pt(res1, self.w[f"{lp}.post_attention_layernorm.weight"], self.EPS)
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

        final_n = rms_norm_pt(cur, self.w["feat_encoder.encoder.norm.weight"], self.EPS)
        rec("final_n", final_n)

        cls = final_n.view(B, S, H)[:, 0, :].contiguous()  # [B, 1024]
        rec("cls", cls)

        lm_embed = self._lin(cls, "enc_to_lm_proj", has_bias=True)  # [B, 2048]
        rec("lm_embed", lm_embed)
        return lm_embed


def detect_outlier_down_layers(trace: Dict[str, List[np.ndarray]], num_layers: int) -> Set[int]:
    """Inspect per-layer LocEnc activation peaks to detect massive activation outliers."""
    outlier_layers: Set[int] = set()
    print("[locenc-audit] Per-layer activation peak inspection:")
    for l in range(num_layers):
        p = f"L{l}"
        ffm = np.concatenate([a.ravel() for a in trace[f"{p}_ffm"]])
        down = np.concatenate([a.ravel() for a in trace[f"{p}_down"]])
        r1 = np.concatenate([a.ravel() for a in trace[f"{p}_r1"]])
        r2 = np.concatenate([a.ravel() for a in trace[f"{p}_r2"]])
        ffm_max = float(np.max(np.abs(ffm)))
        down_max = float(np.max(np.abs(down)))
        down_p99 = float(np.percentile(np.abs(down), 99.0))
        r1_max = float(np.max(np.abs(r1)))
        r2_max = float(np.max(np.abs(r2)))
        ratio = down_max / max(down_p99, 1e-6)
        is_outlier = (down_max > 250.0) or (ffm_max > 250.0) or (down_max > 80.0 and ratio > 30.0)
        if is_outlier:
            outlier_layers.add(l)
        print(
            f"  L{l:02d}: r1_max={r1_max:8.2f}  ffm_max={ffm_max:8.2f}  "
            f"down_max={down_max:8.2f} (p99={down_p99:6.2f}, ratio={ratio:5.1f})  "
            f"r2_max={r2_max:8.2f}  {'<-- FP16 down_proj' if is_outlier else ''}"
        )
    return outlier_layers


def export_locenc_qdq_onnx(
    enc_ref: RealLocEncV2Ref,
    trace: Dict[str, List[np.ndarray]],
    out_path: str,
    batch_size: int = 1,
    dtype_act: str = "uint16",
    fp16_down_layers: Set[int] | None = None,
    weight_bits: int = 8,
    retain_sensitive_int8: bool = True,
) -> None:
    """Export HTP-v69-compatible opset-17 IR-9 QDQ ONNX graph for VoxCPM2 LocEnc + enc_to_lm_proj."""
    assert batch_size >= 1
    H = enc_ref.H            # 1024
    HEADS = enc_ref.HEADS    # 16
    KV = enc_ref.KV_HEADS    # 2
    HD = enc_ref.HD          # 128
    Q_DIM = HEADS * HD       # 2048
    SEQ = enc_ref.SEQ        # 5
    PATCH = enc_ref.PATCH    # 4
    FEAT_DIM = enc_ref.FEAT_DIM  # 64
    LM_H = enc_ref.LM_H      # 2048
    B = batch_size
    M = B * SEQ              # 5 for B=1, 20 for B=4

    if fp16_down_layers is None:
        fp16_down_layers = set()

    pct = None if dtype_act == "uint16" else 99.98
    headroom = 1.05 if dtype_act == "uint16" else 1.02
    act_qdq_domain = "com.microsoft" if dtype_act == "uint16" else ""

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
        fixed_range: Tuple[float, float] | None = None,
    ) -> Tuple[str, np.float32, np.uint8 | np.uint16]:
        nonlocal idx
        idx += 1
        scale, zp = compute_act_qparams(
            trace[trace_key] if fixed_range is None else [],
            dtype_act=dtype_act,
            percentile=pct,
            headroom=headroom,
            fixed_range=fixed_range,
        )
        sn = add_const(f"{tag}_s_{idx}", np.array(scale, dtype=np.float32))
        zn = add_const(f"{tag}_z_{idx}", np.array(zp, dtype=zp.dtype))
        q = f"{tag}_q_{idx}"
        dq = f"{tag}_dq_{idx}"
        nodes.append(helper.make_node("QuantizeLinear", [x_name, sn, zn], [q], domain=act_qdq_domain))
        nodes.append(helper.make_node("DequantizeLinear", [q, sn, zn], [dq], domain=act_qdq_domain))
        return dq, scale, zp

    def float_linear(
        x_in: str,
        w_key: str,
        tag: str,
        bias_key: str | None = None,
    ) -> str:
        """Pure FP32/FP16 linear (no standalone per-channel DQ) -> HTP native FP16, 100% QNN EP."""
        nonlocal idx
        idx += 1
        w_np = enc_ref.w[w_key].numpy().astype(np.float32).T.copy()
        wn = add_const(f"{tag}_wf_{idx}", w_np)
        mm = f"{tag}_mmf_{idx}"
        nodes.append(helper.make_node("MatMul", [x_in, wn], [mm]))
        if bias_key is not None:
            b_np = enc_ref.w[bias_key].numpy().astype(np.float32)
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
        bias_key: str | None = None,
        quantize_output: bool = True,
    ) -> str:
        nonlocal idx
        idx += 1
        w_np = enc_ref.w[w_key].numpy()
        # Mixed-precision safety guard under W4: keep attention output (`o_proj`),
        # FFN down-projection (`down_proj`), and LM bridge (`enc_to_lm_proj`) in INT8
        # to preserve autoregressive conditioning fidelity and voice-cloning timbre.
        is_sensitive_w8 = retain_sensitive_int8 and (
            "o_proj" in w_key
            or "down_proj" in w_key
            or "enc_to_lm_proj" in w_key
        )
        use_w4 = (weight_bits == 4) and (not is_sensitive_w8) and (w_np.size >= 262_144)
        wdq = f"{tag}_wdq_{idx}"
        if use_w4:
            # Per-channel symmetric INT4 (axis=1) avoids ORT QNN EP 1.29 block_size=32 miscompilation on v79.
            w_t = w_np.T.astype(np.float32)  # [K, N]
            max_abs = np.max(np.abs(w_t), axis=0)
            w_s = np.maximum(max_abs / 7.0, 1e-8).astype(np.float32)
            w_q = np.clip(np.round(w_t / w_s[None, :]), -8, 7).astype(np.int8)
            w_z = np.zeros(w_t.shape[1], dtype=np.int8)
            wn = f"{tag}_w_{idx}"
            wz = f"{tag}_wz_{idx}"
            assert wn not in used_names and wz not in used_names
            used_names.add(wn)
            used_names.add(wz)
            inits.append(make_int4_initializer(wn, w_q))
            ws = add_const(f"{tag}_ws_{idx}", w_s)
            inits.append(make_int4_initializer(wz, w_z))
            nodes.append(helper.make_node("DequantizeLinear", [wn, ws, wz], [wdq], axis=1))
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
            b_np = enc_ref.w[bias_key].numpy().astype(np.float32)
            bn = add_const(f"{tag}_b_{idx}", b_np)
            add_out = f"{tag}_addb_{idx}"
            nodes.append(helper.make_node("Add", [mm, bn], [add_out]))
            cur_out = add_out
        if quantize_output:
            out_dq, _, _ = qdq_act(cur_out, trace_key, f"{tag}_out")
            return out_dq
        return cur_out

    eps_c = add_const("rms_eps", np.array(enc_ref.EPS, dtype=np.float32))
    axes_neg1 = add_const("axes_neg1", np.array([-1], dtype=np.int64)) if weight_bits == 4 else None
    inv_sqrt_hd = add_const("inv_sqrt_hd", np.array(1.0 / math.sqrt(float(HD)), dtype=np.float32))
    neg_one = add_const("neg_one", np.array(-1.0, dtype=np.float32))

    rope_cos = add_const("rope_cos", enc_ref.cos_np)
    rope_sin = add_const("rope_sin", enc_ref.sin_np)

    sl_0 = add_const("sl_0", np.array([0], dtype=np.int64))
    sl_1 = add_const("sl_1", np.array([1], dtype=np.int64))
    sl_64 = add_const("sl_64", np.array([HD // 2], dtype=np.int64))
    sl_128 = add_const("sl_128", np.array([HD], dtype=np.int64))
    sl_ax1 = add_const("sl_ax1", np.array([1], dtype=np.int64))
    sl_ax3 = add_const("sl_ax3", np.array([3], dtype=np.int64))

    shape_in_2d = add_const("shape_in_2d", np.array([B * PATCH, FEAT_DIM], dtype=np.int64))
    shape_emb_3d = add_const("shape_emb_3d", np.array([B, PATCH, H], dtype=np.int64))
    shape_seq_2d = add_const("shape_seq_2d", np.array([M, H], dtype=np.int64))
    shape_q_4d = add_const("shape_q_4d", np.array([B, SEQ, HEADS, HD], dtype=np.int64))
    shape_kv_5d = add_const("shape_kv_5d", np.array([B, SEQ, KV, 1, HD], dtype=np.int64))
    shape_kv_exp = add_const("shape_kv_exp", np.array([B, SEQ, KV, HEADS // KV, HD], dtype=np.int64))
    shape_kv_4d = add_const("shape_kv_4d", np.array([B, SEQ, HEADS, HD], dtype=np.int64))
    shape_m_qdim = add_const("shape_m_qdim", np.array([M, Q_DIM], dtype=np.int64))
    shape_bsh = add_const("shape_bsh", np.array([B, SEQ, H], dtype=np.int64))
    shape_cls_2d = add_const("shape_cls_2d", np.array([B, H], dtype=np.int64))

    def rmsnorm(x_in_name: str, weight_key: str, trace_key: str, tag: str, input_max: float) -> str:
        nonlocal idx
        idx += 1
        g_np = enc_ref.w[weight_key].numpy().astype(np.float32)
        g = add_const(f"{tag}_g_{idx}", g_np)

        if input_max > 8192.0:
            scale_c = 1.0 / 256.0
            eps_val = max(enc_ref.EPS * (scale_c * scale_c), 2.4e-7)
        elif input_max > 128.0:
            scale_c = 1.0 / 64.0
            eps_val = max(enc_ref.EPS * (scale_c * scale_c), 2.4e-7)
        elif input_max > 16.0:
            scale_c = 1.0 / 4.0
            eps_val = max(enc_ref.EPS * (scale_c * scale_c), 6.25e-7)
        else:
            scale_c = 1.0
            eps_val = enc_ref.EPS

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
        rn_dq, _, _ = qdq_act(out, trace_key, f"{tag}_rnq")
        return rn_dq

    def apply_rope(x_4d: str, trace_key: str, tag: str) -> str:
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
        out_dq, _, _ = qdq_act(out, trace_key, f"{tag}_q")
        return out_dq

    def trace_max_abs(key: str) -> float:
        return float(max(np.abs(a).max() for a in trace[key]))

    # Graph Input: patch_feat [B, 4, 64]
    inp = helper.make_tensor_value_info("patch_feat", TensorProto.FLOAT, [B, PATCH, FEAT_DIM])
    nodes.append(helper.make_node("Reshape", ["patch_feat", shape_in_2d], ["pf_2d"]))

    # Tiny in_proj [64 -> 1024] (65K params): run natively in FP16 for zero input quantization loss
    in_emb_2d = float_linear("pf_2d", "feat_encoder.in_proj.weight", "in_proj", "feat_encoder.in_proj.bias")
    nodes.append(helper.make_node("Reshape", [in_emb_2d, shape_emb_3d], ["in_emb_3d"]))

    # Prepend special_token [B, 1, 1024] at position 0 -> [B, 5, 1024] -> [B*5, 1024]
    sp_np = np.broadcast_to(
        enc_ref.w["feat_encoder.special_token"].numpy().astype(np.float32).reshape(1, 1, H),
        (B, 1, H),
    ).copy()
    sp_c = add_const("special_token_b", sp_np)
    nodes.append(helper.make_node("Concat", [sp_c, "in_emb_3d"], ["seq_3d"], axis=1))
    nodes.append(helper.make_node("Reshape", ["seq_3d", shape_seq_2d], ["seq_raw"]))
    cur = "seq_raw"

    # 12 Bidirectional MiniCPM4 Layers with exact LongRoPE (seq_len = 5)
    for l in range(enc_ref.LAYERS):
        lp = f"feat_encoder.encoder.layers.{l}"
        p = f"L{l}"

        in_max = trace_max_abs("seq_in" if l == 0 else f"L{l - 1}_r2")
        h_in = rmsnorm(cur, f"{lp}.input_layernorm.weight", f"{p}_n1", f"{p}_n1", in_max)
        q = qlinear(h_in, f"{lp}.self_attn.q_proj.weight", f"{p}_q", f"{p}_q")
        k = qlinear(h_in, f"{lp}.self_attn.k_proj.weight", f"{p}_k", f"{p}_k")
        v = qlinear(h_in, f"{lp}.self_attn.v_proj.weight", f"{p}_v", f"{p}_v")

        nodes.append(helper.make_node("Reshape", [q, shape_q_4d], [f"{p}_q4"]))
        nodes.append(helper.make_node("Transpose", [f"{p}_q4"], [f"{p}_qt"], perm=[0, 2, 1, 3]))
        qt_rope = apply_rope(f"{p}_qt", f"{p}_qr", f"{p}_qrope")

        def expand_kv(kv_name: str, kn: str) -> str:
            nodes.append(helper.make_node("Reshape", [kv_name, shape_kv_5d], [f"{p}_{kn}5"]))
            nodes.append(helper.make_node("Expand", [f"{p}_{kn}5", shape_kv_exp], [f"{p}_{kn}ex"]))
            nodes.append(helper.make_node("Reshape", [f"{p}_{kn}ex", shape_kv_4d], [f"{p}_{kn}4"]))
            nodes.append(helper.make_node("Transpose", [f"{p}_{kn}4"], [f"{p}_{kn}t"], perm=[0, 2, 1, 3]))
            return f"{p}_{kn}t"

        kt_base = expand_kv(k, "k")
        vt = expand_kv(v, "v")
        kt_rope = apply_rope(kt_base, f"{p}_kr", f"{p}_krope")
        nodes.append(helper.make_node("Transpose", [kt_rope], [f"{p}_ktT"], perm=[0, 1, 3, 2]))

        nodes.append(helper.make_node("MatMul", [qt_rope, f"{p}_ktT"], [f"{p}_sc"]))
        nodes.append(helper.make_node("Mul", [f"{p}_sc", inv_sqrt_hd], [f"{p}_scs"]))
        nodes.append(helper.make_node("Softmax", [f"{p}_scs"], [f"{p}_pr"], axis=-1))
        probs_dq, _, _ = qdq_act(f"{p}_pr", f"{p}_pr", f"{p}_pr", fixed_range=(0.0, 1.0))

        nodes.append(helper.make_node("MatMul", [probs_dq, vt], [f"{p}_ctx"]))
        nodes.append(helper.make_node("Transpose", [f"{p}_ctx"], [f"{p}_ctxt"], perm=[0, 2, 1, 3]))
        nodes.append(helper.make_node("Reshape", [f"{p}_ctxt", shape_m_qdim], [f"{p}_ctx2d"]))
        ctx_dq, _, _ = qdq_act(f"{p}_ctx2d", f"{p}_ctx", f"{p}_ctx")

        o = qlinear(ctx_dq, f"{lp}.self_attn.o_proj.weight", f"{p}_o", f"{p}_o")
        nodes.append(helper.make_node("Add", [cur, o], [f"{p}_res1"]))
        res1_out = f"{p}_res1"

        # SwiGLU FFN
        r1_max = trace_max_abs(f"{p}_r1")
        h_ff = rmsnorm(res1_out, f"{lp}.post_attention_layernorm.weight", f"{p}_n2", f"{p}_n2", r1_max)
        gate = qlinear(h_ff, f"{lp}.mlp.gate_proj.weight", f"{p}_gate", f"{p}_gate")
        up = qlinear(h_ff, f"{lp}.mlp.up_proj.weight", f"{p}_up", f"{p}_up")
        nodes.append(helper.make_node("Sigmoid", [gate], [f"{p}_sig"]))
        sig_dq, _, _ = qdq_act(f"{p}_sig", f"{p}_sig", f"{p}_sig", fixed_range=(0.0, 1.0))
        nodes.append(helper.make_node("Mul", [gate, sig_dq], [f"{p}_silu"]))
        silu_dq, _, _ = qdq_act(f"{p}_silu", f"{p}_silu", f"{p}_silu")
        nodes.append(helper.make_node("Mul", [silu_dq, up], [f"{p}_ffm"]))

        if l in fp16_down_layers:
            down = float_linear(f"{p}_ffm", f"{lp}.mlp.down_proj.weight", f"{p}_down")
        else:
            ffm_dq, _, _ = qdq_act(f"{p}_ffm", f"{p}_ffm", f"{p}_ffm")
            down = qlinear(ffm_dq, f"{lp}.mlp.down_proj.weight", f"{p}_down", f"{p}_down")

        nodes.append(helper.make_node("Add", [res1_out, down], [f"{p}_res2"]))
        cur = f"{p}_res2"

    # Final norm -> slice CLS token at index 0 -> [B, 1024] -> enc_to_lm_proj (HTP native FP16) -> [B, 2048]
    final_n = rmsnorm(cur, "feat_encoder.encoder.norm.weight", "final_n", "final_n", trace_max_abs("L11_r2"))
    nodes.append(helper.make_node("Reshape", [final_n, shape_bsh], ["final_bsh"]))
    nodes.append(helper.make_node("Slice", ["final_bsh", sl_0, sl_1, sl_ax1], ["cls_3d"]))
    nodes.append(helper.make_node("Reshape", ["cls_3d", shape_cls_2d], ["cls_2d"]))

    lm_raw = float_linear("cls_2d", "enc_to_lm_proj.weight", "enc_to_lm_proj", "enc_to_lm_proj.bias")
    nodes.append(helper.make_node("Identity", [lm_raw], ["lm_embed"]))
    out = helper.make_tensor_value_info("lm_embed", TensorProto.FLOAT, [B, LM_H])

    graph = helper.make_graph(
        nodes,
        f"voxcpm2_locenc_v2_real_b{B}_{dtype_act}",
        [inp],
        [out],
        inits,
    )
    opset_imports = [helper.make_opsetid("", 21 if weight_bits == 4 else 17)]
    if act_qdq_domain:
        opset_imports.append(helper.make_opsetid(act_qdq_domain, 1))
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
    print(
        f"[export] Saved {out_path} ({sz_mb:.2f} MB, B={B}, {len(nodes)} nodes, "
        f"fp16_down_layers={sorted(fp16_down_layers)}, ops={used_ops})"
    )


def verify_locenc_models(
    enc_ref: RealLocEncV2Ref,
    eval_patches: np.ndarray,
    b1_path: str,
    b4_path: str,
    weight_bits: int = 8,
) -> dict:
    so = ort.SessionOptions()
    so.intra_op_num_threads = 8
    so.inter_op_num_threads = 1
    s1 = ort.InferenceSession(b1_path, sess_options=so, providers=["CPUExecutionProvider"])
    s4 = ort.InferenceSession(b4_path, sess_options=so, providers=["CPUExecutionProvider"])

    # 1. Verify B=1 across all held-out patches
    refs_b1, outs_b1 = [], []
    for i in range(len(eval_patches)):
        x = eval_patches[i : i + 1].astype(np.float32)  # [1, 4, 64]
        y_ref = enc_ref.forward_with_trace(torch.from_numpy(x), trace=None).numpy()
        y_ort = s1.run(["lm_embed"], {"patch_feat": x})[0]
        assert y_ort.shape == (1, enc_ref.LM_H)
        refs_b1.append(y_ref)
        outs_b1.append(y_ort)
    cos1, r1, snr1, max1 = calc_metrics(np.concatenate(refs_b1, axis=0), np.concatenate(outs_b1, axis=0))

    # 2. Verify B=4 against PyTorch FP32 AND exact lane isolation vs B=1
    assert len(eval_patches) >= 4
    x_b4 = eval_patches[:4].astype(np.float32)  # [4, 4, 64]
    y_ref_b4 = enc_ref.forward_with_trace(torch.from_numpy(x_b4), trace=None).numpy()
    y_ort_b4 = s4.run(["lm_embed"], {"patch_feat": x_b4})[0]
    assert y_ort_b4.shape == (4, enc_ref.LM_H)
    cos4, r4, snr4, max4 = calc_metrics(y_ref_b4, y_ort_b4)

    lane_diffs = [float(np.max(np.abs(y_ort_b4[b] - outs_b1[b][0]))) for b in range(4)]
    max_lane_diff = max(lane_diffs)

    # 3. Also test partial batch (zero-padded lanes 2..4) matches B=1 on lanes 0..2
    x_pad = np.zeros((4, 4, 64), dtype=np.float32)
    x_pad[:2] = eval_patches[:2]
    y_ort_pad = s4.run(["lm_embed"], {"patch_feat": x_pad})[0]
    pad_diffs = [float(np.max(np.abs(y_ort_pad[b] - outs_b1[b][0]))) for b in range(2)]
    max_pad_diff = max(pad_diffs)

    print("\n================ LOCENC HOST NUMERICAL VERIFICATION GATE ================")
    print(f"[LocEnc B=1 W{weight_bits}A16] ({len(eval_patches)} held-out patches): cosine={cos1:.6f}  pearson={r1:.6f}  SNR={snr1:.2f} dB  max_abs={max1:.5f}")
    print(f"[LocEnc B=4 W{weight_bits}A16] (4 held-out patches):           cosine={cos4:.6f}  pearson={r4:.6f}  SNR={snr4:.2f} dB  max_abs={max4:.5f}")
    print(f"[LocEnc B=4 lane isolation] per-lane max_abs vs B=1 = {[round(d, 7) for d in lane_diffs]} (max={max_lane_diff:.2e})")
    print(f"[LocEnc B=4 zero-pad B=2]   active-lane max_abs vs B=1 = {[round(d, 7) for d in pad_diffs]} (max={max_pad_diff:.2e})")
    print("=========================================================================\n")

    min_cos = 0.995 if weight_bits == 4 else 0.999
    min_snr = 18.0 if weight_bits == 4 else 28.0
    assert cos1 > min_cos and snr1 > min_snr, f"LocEnc B=1 gate FAILED: cos={cos1}, snr={snr1}"
    assert cos4 > min_cos and snr4 > min_snr, f"LocEnc B=4 gate FAILED: cos={cos4}, snr={snr4}"
    assert max_lane_diff < 1e-4, f"LocEnc B=4 lane leakage! max_lane_diff={max_lane_diff}"
    assert max_pad_diff < 1e-4, f"LocEnc B=4 zero-pad lane leakage! max_pad_diff={max_pad_diff}"
    print("[PASS] LocEnc B=1 & B=4 host gates and lane-isolation PASSED!")

    return {
        "b1": {"cos": cos1, "pearson": r1, "snr_db": snr1, "max_abs": max1},
        "b4": {"cos": cos4, "pearson": r4, "snr_db": snr4, "max_abs": max4},
        "lane_max_diff": max_lane_diff,
        "pad_max_diff": max_pad_diff,
    }


def main():
    torch.set_num_threads(8)
    parser = argparse.ArgumentParser(description="Export calibrated real-weight VoxCPM2 LocEnc (12L) + enc_to_lm_proj QDQ ONNX models.")
    parser.add_argument(
        "--hf-dir",
        default=default_voxcpm2_hf_dir(),
        help="Path to openbmb/VoxCPM2 HF weights (default: $VOXCPM2_HF_DIR or ./voxcpm2-hf)",
    )
    parser.add_argument("--out-dir", default="./out/htp-onnx")
    parser.add_argument(
        "--calib-cache",
        default="",
        help="Optional calibration trajectory cache (.npz); defaults to <out-dir>/_calib_v2_cache.npz",
    )
    parser.add_argument(
        "--weight-bits",
        type=int,
        choices=[4, 8],
        default=8,
        help="Weight quantization bit-width: 8 (W8A16 for v69+) or 4 (per-channel W4A16 for v73+/v79)",
    )
    parser.add_argument("--retain-sensitive-int8", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--expect-float-down", help="Fail if calibration selects different floating layers")
    args = parser.parse_args()
    calib_cache = args.calib_cache or os.path.join(args.out_dir, "_calib_v2_cache.npz")

    safetensors_path = os.path.join(args.hf_dir, "model.safetensors")
    config_path = os.path.join(args.hf_dir, "config.json")
    tokenizer_path = os.path.join(args.hf_dir, "tokenizer.json")

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    enc_weights: Dict[str, torch.Tensor] = {}
    with safe_open(safetensors_path, framework="pt", device="cpu") as f:
        for k in f.keys():
            if k.startswith("feat_encoder.") or k.startswith("enc_to_lm_proj."):
                enc_weights[k] = f.get_tensor(k)
    print(f"[load] Loaded {len(enc_weights)} real feat_encoder.* + enc_to_lm_proj.* tensors")

    enc_ref = RealLocEncV2Ref(enc_weights, cfg)

    # Load authentic solved patches from calibration trajectory cache (or collect fresh if missing)
    if calib_cache and os.path.exists(calib_cache):
        data = np.load(calib_cache)
        solved_patches = data["solved_patches"].astype(np.float32)
        solved_pidx = data["solved_prompt_idx"].astype(np.int32)
        print(f"[calib] Loaded {len(solved_patches)} authentic VoxCPM2 patches from {calib_cache}")
    else:
        dit_weights: Dict[str, torch.Tensor] = {}
        with safe_open(safetensors_path, framework="pt", device="cpu") as f:
            for k in f.keys():
                if k.startswith("feat_decoder.estimator."):
                    dit_weights[k] = f.get_tensor(k)
        dit_ref = RealLocDiTV2Ref(dit_weights, cfg)
        all_prompts = [
            "窗外的秋风轻轻吹过，桌上摊开着一封泛黄的旧信。",
            "夜色沿着青石街缓缓铺开，雨滴落在屋檐上发出清脆的声响。",
            "在人工智能快速发展的时代，端侧语音合成正在变得越来越流畅自然。",
            "你好，欢迎收听今天的科技播客，我们来聊聊移动芯片的异构加速。",
            "清晨的阳光穿过树叶洒在湖面上，远处的山峦被薄雾轻轻笼罩。",
        ]
        all_samples = collect_real_calibration_trajectories(
            safetensors_path, config_path, tokenizer_path, dit_ref, all_prompts,
            patches_per_prompt=6, n_timesteps=6, cfg_value=2.0,
        )
        if calib_cache:
            save_calib_cache(calib_cache, all_samples)
        solved_patches = np.stack([s["solved_patch"] for s in all_samples if "solved_patch" in s], axis=0)
        solved_pidx = np.array([s["prompt_idx"] for s in all_samples if "solved_patch" in s], dtype=np.int32)

    calib_patches = solved_patches[solved_pidx < 4]
    eval_patches = solved_patches[solved_pidx >= 4]
    # Include a zero patch in calibration so zero-padded lanes in B=4 never exceed calibrated range
    calib_with_zero = np.concatenate([calib_patches, np.zeros((1, 4, 64), dtype=np.float32)], axis=0)

    print(
        f"[calib] LocEnc calib={len(calib_patches)} real patches (+1 zero), eval={len(eval_patches)} held-out patches\n"
        f"        patch_feat: mean={calib_patches.mean():.4f} std={calib_patches.std():.4f} "
        f"min={calib_patches.min():.3f} max={calib_patches.max():.3f}"
    )

    trace: Dict[str, List[np.ndarray]] = {}
    for i in range(len(calib_with_zero)):
        enc_ref.forward_with_trace(torch.from_numpy(calib_with_zero[i : i + 1]), trace=trace)
    print(f"[trace] Recorded {len(trace)} distinct LocEnc activation tensors.")

    fp16_down_layers = detect_outlier_down_layers(trace, enc_ref.LAYERS)

    if args.expect_float_down is not None:
        expected = {int(i) for i in args.expect_float_down.split(",") if i.strip()}
        if set(fp16_down_layers) != expected:
            raise ValueError(f"LocEnc floating layer drift: {fp16_down_layers} vs {expected}")
    ptag = "w4a16" if args.weight_bits == 4 else "w8a16"
    b1_path = os.path.join(args.out_dir, f"locenc_v2_real_b1_{ptag}.onnx")
    b4_path = os.path.join(args.out_dir, f"locenc_v2_real_b4_{ptag}.onnx")
    export_locenc_qdq_onnx(enc_ref, trace, b1_path, batch_size=1, dtype_act="uint16", fp16_down_layers=fp16_down_layers, weight_bits=args.weight_bits,
                           retain_sensitive_int8=args.retain_sensitive_int8)
    export_locenc_qdq_onnx(enc_ref, trace, b4_path, batch_size=4, dtype_act="uint16", fp16_down_layers=fp16_down_layers, weight_bits=args.weight_bits,
                           retain_sensitive_int8=args.retain_sensitive_int8)

    verify_locenc_models(enc_ref, eval_patches, b1_path, b4_path, weight_bits=args.weight_bits)


if __name__ == "__main__":
    main()
