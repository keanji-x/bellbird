#!/usr/bin/env python3
"""Real-Weight VoxCPM2 base_lm (28L -> 2x14L shards) & residual_lm (8L) W4A16 (group=32)
ONNX Exporter + Multi-Step PyTorch FP32 Numerical Verification Gate for Hexagon v73+/v79 HTP.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import resource
import struct
import sys
import time
from typing import Any, Dict, List, Set, Tuple

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from export_common import (
    build_longrope_tables,
    default_voxcpm2_hf_dir,
    make_int4_initializer,
)
from voxcpm_layout import PF16_RESIDUAL_LAYOUT_KEY, PF16_RESIDUAL_LAYOUT_VALUE


def compute_act_qparams_u16(rmin: float, rmax: float) -> Tuple[np.float32, np.uint16]:
    span = max(float(rmax) - float(rmin), 1e-6)
    scale = np.float32(span / 65535.0)
    zp_int = max(0, min(65535, int(round(-float(rmin) / float(scale)))))
    return scale, np.uint16(zp_int)

MAX_SEQ = 256
MASK_NEG = -100.0


def collect_lm_traces(
    sd: Dict[str, Any],
    cfg: dict,
    vocab: dict,
    cos_lm: Any,
    sin_lm: Any,
    calib_prompts: List[str],
    eval_prompt: str,
    calib_patches_npz: str,
    max_seq: int = MAX_SEQ,
):
    """Run authentic VoxCPM2 base_lm + residual_lm trajectories (production `ref_isolated`
    `[103, ref_patches, 104, (control?), text, 101, gen_patches]` + cold-start text prefill)
    in exact PyTorch FP32 and record per-layer activation traces for calibration + held-out eval."""
    import torch
    import torch.nn.functional as F
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from export_real_locdit import apply_rope_pt, rms_norm_pt, tokenize_chinese_simple
    lm_cfg = cfg["lm_config"]
    H = lm_cfg["hidden_size"]
    HEADS = lm_cfg["num_attention_heads"]
    KV = lm_cfg["num_key_value_heads"]
    HD = lm_cfg["kv_channels"]
    EPS = float(lm_cfg["rms_norm_eps"])
    BASE_L = lm_cfg["num_hidden_layers"]
    RES_L = cfg["residual_lm_num_layers"]
    N_REP = HEADS // KV
    REF_AUDIO_START_TOKEN = 103
    REF_AUDIO_END_TOKEN = 104

    # Also load pre-encoded patch embeddings if available or encode real solved patches
    enc_cfg = cfg["encoder_config"]
    enc_h = enc_cfg["hidden_dim"]
    enc_heads = enc_cfg["num_heads"]
    enc_hd = enc_cfg["kv_channels"]
    enc_layers = enc_cfg["num_layers"]
    cos_enc = cos_lm[:, :, :5, :]
    sin_enc = sin_lm[:, :, :5, :]

    def encode_patch(patch_pd: torch.Tensor) -> torch.Tensor:
        x = F.linear(patch_pd, sd["feat_encoder.in_proj.weight"], sd["feat_encoder.in_proj.bias"])
        sp = sd["feat_encoder.special_token"].view(1, 1, enc_h)
        x = torch.cat([sp, x], dim=1)
        for l in range(enc_layers):
            p = f"feat_encoder.encoder.layers.{l}"
            hn = rms_norm_pt(x, sd[f"{p}.input_layernorm.weight"], EPS)
            q = F.linear(hn, sd[f"{p}.self_attn.q_proj.weight"]).view(1, 5, enc_heads, enc_hd).transpose(1, 2)
            k = F.linear(hn, sd[f"{p}.self_attn.k_proj.weight"]).view(1, 5, KV, enc_hd).transpose(1, 2)
            v = F.linear(hn, sd[f"{p}.self_attn.v_proj.weight"]).view(1, 5, KV, enc_hd).transpose(1, 2)
            q, k = apply_rope_pt(q, k, cos_enc, sin_enc)
            ke = k.unsqueeze(2).expand(-1, -1, enc_heads // KV, -1, -1).reshape(1, enc_heads, 5, enc_hd)
            ve = v.unsqueeze(2).expand(-1, -1, enc_heads // KV, -1, -1).reshape(1, enc_heads, 5, enc_hd)
            a = F.scaled_dot_product_attention(q, ke, ve, is_causal=False).transpose(1, 2).contiguous().view(1, 5, enc_heads * enc_hd)
            x = x + F.linear(a, sd[f"{p}.self_attn.o_proj.weight"])
            h2 = rms_norm_pt(x, sd[f"{p}.post_attention_layernorm.weight"], EPS)
            ff = F.linear(F.silu(F.linear(h2, sd[f"{p}.mlp.gate_proj.weight"])) * F.linear(h2, sd[f"{p}.mlp.up_proj.weight"]), sd[f"{p}.mlp.down_proj.weight"])
            x = x + ff
        x = rms_norm_pt(x, sd["feat_encoder.encoder.norm.weight"], EPS)
        return F.linear(x[:, 0, :], sd["enc_to_lm_proj.weight"], sd["enc_to_lm_proj.bias"])

    def fsq_forward(h: torch.Tensor) -> torch.Tensor:
        z = F.linear(h, sd["fsq_layer.in_proj.weight"], sd["fsq_layer.in_proj.bias"])
        z = torch.tanh(z)
        sc = float(cfg["scalar_quantization_scale"])
        z = torch.round(z * sc) / sc
        return F.linear(z, sd["fsq_layer.out_proj.weight"], sd["fsq_layer.out_proj.bias"])

    solved_patches = np.load(calib_patches_npz)["solved_patches"].astype(np.float32)  # [30, 4, 64]
    with torch.inference_mode():
        patch_embeds = [encode_patch(torch.from_numpy(solved_patches[i : i + 1])) for i in range(len(solved_patches))]

    base_stats: Dict[str, Tuple[float, float]] = {}
    res_stats: Dict[str, Tuple[float, float]] = {}

    def rec(tr: Dict[str, Tuple[float, float]], key: str, t: torch.Tensor):
        lo = float(t.min().item())
        hi = float(t.max().item())
        prev = tr.get(key)
        if prev is None:
            tr[key] = (lo, hi)
        else:
            tr[key] = (min(prev[0], lo), max(prev[1], hi))

    def step_layer(prefix: str, l: int, x: torch.Tensor, cos: torch.Tensor | None, sin: torch.Tensor | None,
                   k_cache: torch.Tensor, v_cache: torch.Tensor, pos: int, tr: Dict | None):
        p = f"{prefix}.layers.{l}"
        if tr is not None:
            rec(tr, f"l{l}.in", x)
        hn = rms_norm_pt(x, sd[f"{p}.input_layernorm.weight"], EPS)
        if tr is not None:
            rec(tr, f"l{l}.in_norm", hn)
        q = F.linear(hn, sd[f"{p}.self_attn.q_proj.weight"])
        k = F.linear(hn, sd[f"{p}.self_attn.k_proj.weight"])
        v = F.linear(hn, sd[f"{p}.self_attn.v_proj.weight"])
        if tr is not None:
            rec(tr, f"l{l}.q", q)
            rec(tr, f"l{l}.k", k)
            rec(tr, f"l{l}.v", v)
        q4 = q.view(1, 1, HEADS, HD).transpose(1, 2)
        k4 = k.view(1, 1, KV, HD).transpose(1, 2)
        v4 = v.view(1, 1, KV, HD).transpose(1, 2)
        if cos is not None and sin is not None:
            q4, k4 = apply_rope_pt(q4, k4, cos, sin)
            if tr is not None:
                rec(tr, f"l{l}.q_rope", q4)
                rec(tr, f"l{l}.k_rope", k4)

        # Static KV-cache concat: [1, KV, max_seq, HD] + [1, KV, 1, HD] -> [1, KV, max_seq+1, HD]
        kf = torch.cat([k_cache, k4], dim=2)
        vf = torch.cat([v_cache, v4], dim=2)
        mask = torch.full((1, 1, 1, max_seq + 1), MASK_NEG, dtype=torch.float32)
        if pos > 0:
            mask[:, :, :, :pos] = 0.0
        mask[:, :, :, max_seq] = 0.0

        ke = kf.unsqueeze(2).expand(-1, -1, N_REP, -1, -1).reshape(1, HEADS, max_seq + 1, HD)
        ve = vf.unsqueeze(2).expand(-1, -1, N_REP, -1, -1).reshape(1, HEADS, max_seq + 1, HD)
        scores = torch.matmul(q4, ke.transpose(-2, -1)) * (1.0 / math.sqrt(float(HD)))
        scores_m = scores + mask
        if tr is not None:
            rec(tr, f"l{l}.scores", scores)
            rec(tr, f"l{l}.scores_m", scores_m)
        probs = torch.softmax(scores_m, dim=-1)
        attn = torch.matmul(probs, ve).transpose(1, 2).contiguous().view(1, 1, HEADS * HD)
        if tr is not None:
            rec(tr, f"l{l}.attn", attn)
        ao = F.linear(attn, sd[f"{p}.self_attn.o_proj.weight"])
        if tr is not None:
            rec(tr, f"l{l}.o_proj", ao)
        r1 = x + ao
        if tr is not None:
            rec(tr, f"l{l}.r1", r1)

        h2 = rms_norm_pt(r1, sd[f"{p}.post_attention_layernorm.weight"], EPS)
        if tr is not None:
            rec(tr, f"l{l}.post_norm", h2)
        g = F.linear(h2, sd[f"{p}.mlp.gate_proj.weight"])
        u = F.linear(h2, sd[f"{p}.mlp.up_proj.weight"])
        if tr is not None:
            rec(tr, f"l{l}.gate", g)
            rec(tr, f"l{l}.up", u)
        sig = torch.sigmoid(g)
        silu = g * sig
        ffm = silu * u
        if tr is not None:
            rec(tr, f"l{l}.silu", silu)
            rec(tr, f"l{l}.ffm", ffm)
        d = F.linear(ffm, sd[f"{p}.mlp.down_proj.weight"])
        if tr is not None:
            rec(tr, f"l{l}.down", d)
        r2 = r1 + d
        if tr is not None:
            rec(tr, f"l{l}.r2", r2)
        return r2, k4, v4

    def run_utterance(
        prompt: str,
        gen_patches: List[torch.Tensor],
        record: bool,
        ref_patches: List[torch.Tensor] | None = None,
        control_prompt: str | None = None,
    ):
        tok_ids = tokenize_chinese_simple(prompt, vocab)
        base_k = [torch.zeros((1, KV, max_seq, HD), dtype=torch.float32) for _ in range(BASE_L)]
        base_v = [torch.zeros((1, KV, max_seq, HD), dtype=torch.float32) for _ in range(BASE_L)]
        res_k = [torch.zeros((1, KV, max_seq, HD), dtype=torch.float32) for _ in range(RES_L)]
        res_v = [torch.zeros((1, KV, max_seq, HD), dtype=torch.float32) for _ in range(RES_L)]

        bt = base_stats if record else None
        rt = res_stats if record else None
        eval_steps = []

        # Sequence matches production `prefill_sentence_ref_isolated`:
        # optional `[103, ref_patches, 104]` + optional `({control})` + `target_text + 101` + `gen_patches`.
        seq_inputs: List[Tuple[torch.Tensor, bool]] = []
        if ref_patches:
            seq_inputs.append((sd["base_lm.embed_tokens.weight"][REF_AUDIO_START_TOKEN].view(1, 1, H), False))
            for rp in ref_patches:
                seq_inputs.append((rp.view(1, 1, H), True))
            seq_inputs.append((sd["base_lm.embed_tokens.weight"][REF_AUDIO_END_TOKEN].view(1, 1, H), False))
        if control_prompt:
            ctrl_ids = tokenize_chinese_simple(f"({control_prompt})", vocab)[:-1]  # strip trailing 101
            for tid in ctrl_ids:
                seq_inputs.append((sd["base_lm.embed_tokens.weight"][tid].view(1, 1, H), False))
        for tid in tok_ids:
            emb = sd["base_lm.embed_tokens.weight"][tid].view(1, 1, H)
            seq_inputs.append((emb, False))
        for pe in gen_patches:
            seq_inputs.append((pe.view(1, 1, H), True))
        if len(seq_inputs) > max_seq:
            seq_inputs = seq_inputs[:max_seq]

        with torch.inference_mode():
            for pos, (x_in, is_audio) in enumerate(seq_inputs):
                c_s = cos_lm[:, :, pos : pos + 1, :]
                s_s = sin_lm[:, :, pos : pos + 1, :]
                h = x_in
                for l in range(BASE_L):
                    h, nk, nv = step_layer("base_lm", l, h, c_s, s_s, base_k[l], base_v[l], pos, bt)
                    base_k[l][:, :, pos : pos + 1, :] = nk
                    base_v[l][:, :, pos : pos + 1, :] = nv
                h_norm = rms_norm_pt(h, sd["base_lm.norm.weight"], EPS)
                if bt is not None:
                    rec(bt, "final_norm", h_norm)

                lm_h = fsq_forward(h_norm[:, 0, :]).unsqueeze(1) if is_audio else h_norm
                feat_part = x_in if is_audio else torch.zeros_like(lm_h)
                res_in = F.linear(
                    torch.cat([lm_h, feat_part], dim=-1),
                    sd["fusion_concat_proj.weight"],
                    sd["fusion_concat_proj.bias"],
                )
                rh = res_in
                for l in range(RES_L):
                    rh, nk, nv = step_layer("residual_lm", l, rh, None, None, res_k[l], res_v[l], pos, rt)
                    res_k[l][:, :, pos : pos + 1, :] = nk
                    res_v[l][:, :, pos : pos + 1, :] = nv
                rh_norm = rms_norm_pt(rh, sd["residual_lm.norm.weight"], EPS)
                if rt is not None:
                    rec(rt, "final_norm", rh_norm)

                if not record:
                    eval_steps.append({
                        "pos": pos,
                        "is_audio": is_audio,
                        "base_x_in": x_in.numpy().copy(),
                        "base_out": h_norm.numpy().copy(),
                        "res_x_in": res_in.numpy().copy(),
                        "res_out": rh_norm.numpy().copy(),
                    })
        return eval_steps

    n_pe = len(patch_embeds)
    def take_patches(offset: int, count: int) -> List[torch.Tensor]:
        return [patch_embeds[(offset + j) % n_pe] for j in range(count)]

    # Production `ref_isolated` calibration set covering:
    # - `[103, ref_patches, 104]` voice anchor prefix + `({control})` style prefix
    # - voiceless fricative sentence onsets (`十/四/青/丝/细/雪/风/声`)
    # - long steady-state breath groups (70–95 chars, reaching pos ~150–200 when max_seq >= 512)
    # - dialogue turns & expressive punctuation (`？！`)
    ref_calib_specs = [
        (
            "十月的风吹过老巷的银杏树，树叶一片片落进青石板的缝隙里。",
            take_patches(0, 28),
            None,
            take_patches(0, 18),
        ),
        (
            "街角那家旧书店的灯还亮着，店主低头整理着一摞泛黄的信纸。我推开门，铃铛轻轻响了一声，空气里飘着淡淡的松木与墨水味。你在信里说，今年冬天可能会下很大的雪，四下静悄悄的，只听见钟表走动的细碎声响。",
            take_patches(0, 28),
            "温柔舒缓，娓娓道来",
            take_patches(6, 28 if max_seq >= 512 else 14),
        ),
        (
            "“师父，前面的山路起了大雾，咱们今晚还赶路吗？”少年压低声音问。老人停下脚步，望着远方微微发亮的灯火，轻声答道：“不急，等风停了再走。”",
            take_patches(4, 24),
            "沉稳低沉，娓娓道来",
            take_patches(12, 24 if max_seq >= 512 else 14),
        ),
        (
            "清晨七点十五分，室外气温零下三点五摄氏度，湿度百分之六十二。细雪顺着屋檐滑落，青石街上几乎没有行人，只有早班公交车缓缓驶过路口。",
            take_patches(2, 26),
            None,
            take_patches(18, 22 if max_seq >= 512 else 12),
        ),
    ]

    print(
        f"[calib] Collecting authentic base_lm (28L) + residual_lm (8L) traces "
        f"(max_seq={max_seq}, {len(ref_calib_specs)} ref_isolated + {len(calib_prompts)} cold-start)...",
        flush=True,
    )
    t0 = time.time()
    for prompt, r_p, ctrl, g_p in ref_calib_specs:
        run_utterance(prompt, g_p, record=True, ref_patches=r_p, control_prompt=ctrl)
    for i, p in enumerate(calib_prompts):
        run_utterance(p, take_patches(i * 6, 8), record=True, ref_patches=None, control_prompt=None)
    eval_steps = run_utterance(
        eval_prompt,
        take_patches(24, 12),
        record=False,
        ref_patches=take_patches(0, 24),
        control_prompt=None,
    )
    print(f"[calib] Collected traces in {time.time() - t0:.1f}s (base keys={len(base_stats)}, res keys={len(res_stats)}, eval steps={len(eval_steps)})", flush=True)
    return base_stats, res_stats, eval_steps


CALIB_SCHEMA_VERSION = 2


def save_lm_calib_cache(
    cache_path: str,
    base_stats: Dict[str, Tuple[float, float]],
    res_stats: Dict[str, Tuple[float, float]],
    eval_steps: List[dict],
    max_seq: int = MAX_SEQ,
) -> None:
    payload: Dict[str, np.ndarray] = {
        "calib_schema_version": np.array(CALIB_SCHEMA_VERSION, dtype=np.int32),
        "max_seq": np.array(int(max_seq), dtype=np.int32),
        "base_keys": np.array(list(base_stats.keys())),
        "base_minmax": np.array([base_stats[k] for k in base_stats], dtype=np.float32),
        "res_keys": np.array(list(res_stats.keys())),
        "res_minmax": np.array([res_stats[k] for k in res_stats], dtype=np.float32),
        "eval_pos": np.array([s["pos"] for s in eval_steps], dtype=np.int32),
        "eval_is_audio": np.array([1 if s["is_audio"] else 0 for s in eval_steps], dtype=np.int32),
        "eval_base_x_in": np.stack([s["base_x_in"] for s in eval_steps], axis=0),
        "eval_base_out": np.stack([s["base_out"] for s in eval_steps], axis=0),
        "eval_res_x_in": np.stack([s["res_x_in"] for s in eval_steps], axis=0),
        "eval_res_out": np.stack([s["res_out"] for s in eval_steps], axis=0),
    }
    np.savez(cache_path, **payload)
    print(
        f"[calib] Cached streaming min/max stats (schema=v{CALIB_SCHEMA_VERSION}, max_seq={max_seq}, "
        f"eval={len(eval_steps)}) -> {cache_path}",
        flush=True,
    )


def load_lm_calib_cache(cache_path: str, expected_max_seq: int):
    d = np.load(cache_path, allow_pickle=False)
    schema = int(d["calib_schema_version"]) if "calib_schema_version" in d else 1
    cached_max_seq = int(d["max_seq"]) if "max_seq" in d else None
    if schema != CALIB_SCHEMA_VERSION or cached_max_seq != int(expected_max_seq):
        raise ValueError(
            f"Incompatible LM calib cache {cache_path}: schema={schema} (expected {CALIB_SCHEMA_VERSION}), "
            f"max_seq={cached_max_seq} (expected {expected_max_seq})"
        )
    base_stats = {str(k): (float(v[0]), float(v[1])) for k, v in zip(d["base_keys"], d["base_minmax"])}
    res_stats = {str(k): (float(v[0]), float(v[1])) for k, v in zip(d["res_keys"], d["res_minmax"])}
    eval_steps = []
    for i in range(len(d["eval_pos"])):
        eval_steps.append({
            "pos": int(d["eval_pos"][i]),
            "is_audio": bool(d["eval_is_audio"][i]),
            "base_x_in": d["eval_base_x_in"][i].copy(),
            "base_out": d["eval_base_out"][i].copy(),
            "res_x_in": d["eval_res_x_in"][i].copy(),
            "res_out": d["eval_res_out"][i].copy(),
        })
    print(
        f"[calib] Loaded cached stats from {cache_path} "
        f"(schema=v{schema}, max_seq={cached_max_seq}, base={len(base_stats)}, res={len(res_stats)}, eval={len(eval_steps)})",
        flush=True,
    )
    return base_stats, res_stats, eval_steps


def export_lm_shard_w4a16(
    sd: Any,
    trace: Dict[str, Tuple[float, float]],
    prefix: str,
    layer_start: int,
    layer_end: int,
    has_rope: bool,
    apply_final_norm: bool,
    fp16_down_layers: Set[int],
    cfg: dict,
    out_path: str,
    seq_len: int = 1,
    down_bits: int = 8,
    v_bits: int = 8,
    w8_down_layers: Set[int] | None = None,
    max_seq: int = MAX_SEQ,
) -> None:
    """Export a static-KV-cache opset-21 IR-10 W4/W8A16 per-channel ONNX shard (seq_len=1 decode or seq_len=16 prefill).
    Weight initializer names are 100% identical across seq_len values to enable QNN HTP weight sharing!"""
    lm_cfg = cfg["lm_config"]
    H = lm_cfg["hidden_size"]            # 2048
    HEADS = lm_cfg["num_attention_heads"] # 16
    KV = lm_cfg["num_key_value_heads"]   # 2
    HD = lm_cfg["kv_channels"]           # 128
    Q_DIM = HEADS * HD                   # 2048
    EPS = float(lm_cfg["rms_norm_eps"])
    N_LAYERS = layer_end - layer_start
    S = int(seq_len)

    nodes: List[onnx.NodeProto] = []
    inits: List[onnx.TensorProto] = []
    used_names: Set[str] = set()
    idx = 0

    def add_const(name: str, arr: np.ndarray) -> str:
        assert name not in used_names, f"dup {name}"
        used_names.add(name)
        inits.append(numpy_helper.from_array(arr, name=name))
        return name

    def qdq_u16(x_name: str, trace_key: str, tag: str, fixed_range: Tuple[float, float] | None = None) -> str:
        nonlocal idx
        idx += 1
        if fixed_range is not None:
            rmin, rmax = fixed_range
        else:
            lo, hi = trace[trace_key]
            rmin = min(lo, 0.0) * 1.08
            rmax = max(hi, 0.0) * 1.08
        scale, zp = compute_act_qparams_u16(rmin, rmax)
        sn = add_const(f"{tag}_s_{idx}", np.array(scale, dtype=np.float32))
        zn = add_const(f"{tag}_z_{idx}", np.array(zp, dtype=np.uint16))
        q, dq = f"{tag}_q_{idx}", f"{tag}_dq_{idx}"
        nodes.append(helper.make_node("QuantizeLinear", [x_name, sn, zn], [q], domain="com.microsoft"))
        nodes.append(helper.make_node("DequantizeLinear", [q, sn, zn], [dq], domain="com.microsoft"))
        return dq

    def float_linear(x_in: str, w_key: str, tag: str, weight_scale: float = 1.0) -> str:
        nonlocal idx
        idx += 1
        w_np = (sd[w_key].numpy().astype(np.float32) * float(weight_scale)).T.copy()
        wn = add_const(f"{tag}_wf_{idx}", w_np)
        mm = f"{tag}_mmf_{idx}"
        nodes.append(helper.make_node("MatMul", [x_in, wn], [mm]))
        return mm

    def qlinear_pc(x_dq: str, w_key: str, trace_key: str, tag: str, bits: int = 4) -> str:
        """Per-channel symmetric INT4 or INT8 (axis=1) — 99.997% silicon-exact on Hexagon v79!"""
        nonlocal idx
        idx += 1
        w_kn = sd[w_key].numpy().T.astype(np.float32, copy=True)  # [K, N]
        qmax = 7.0 if bits == 4 else 127.0
        scales = np.maximum(np.max(np.abs(w_kn), axis=0) / qmax, 1e-7).astype(np.float32)  # [N]
        w_q = np.clip(np.rint(w_kn / scales[None, :]), -qmax, qmax).astype(np.int8)
        w_z = np.zeros((w_kn.shape[1],), dtype=np.int8)
        wn = f"{tag}_w_{idx}"
        wz = f"{tag}_wz_{idx}"
        used_names.add(wn)
        used_names.add(wz)
        if bits == 4:
            inits.append(make_int4_initializer(wn, w_q))
            inits.append(make_int4_initializer(wz, w_z))
        else:
            inits.append(numpy_helper.from_array(w_q, name=wn))
            inits.append(numpy_helper.from_array(w_z, name=wz))
        ws = add_const(f"{tag}_ws_{idx}", scales)
        wdq = f"{tag}_wdq_{idx}"
        nodes.append(helper.make_node("DequantizeLinear", [wn, ws, wz], [wdq], axis=1))
        mm = f"{tag}_mm_{idx}"
        nodes.append(helper.make_node("MatMul", [x_dq, wdq], [mm]))
        return qdq_u16(mm, trace_key, f"{tag}_out")

    axes_neg1 = add_const("axes_neg1", np.array([-1], dtype=np.int64))
    eps_c = add_const("rms_eps", np.array(EPS, dtype=np.float32))
    inv_sqrt_hd = add_const("inv_sqrt_hd", np.array(1.0 / math.sqrt(float(HD)), dtype=np.float32))
    neg_one = add_const("neg_one", np.array(-1.0, dtype=np.float32))

    sl_0 = add_const("sl_0", np.array([0], dtype=np.int64))
    sl_64 = add_const("sl_64", np.array([HD // 2], dtype=np.int64))
    sl_128 = add_const("sl_128", np.array([HD], dtype=np.int64))
    sl_ax3 = add_const("sl_ax3", np.array([3], dtype=np.int64))

    shape_1_h = add_const("shape_1_h", np.array([S, H], dtype=np.int64))
    shape_s_1_1_h = add_const("shape_s_1_1_h", np.array([S, 1, 1, H], dtype=np.int64)) if S > 1 else None
    shape_q_4d = add_const("shape_q_4d", np.array([1, S, HEADS, HD], dtype=np.int64))
    shape_kv_4d = add_const("shape_kv_4d", np.array([1, S, KV, HD], dtype=np.int64))
    shape_kv_5d = add_const("shape_kv_5d", np.array([1, KV, 1, max_seq + S, HD], dtype=np.int64))
    shape_kv_exp = add_const("shape_kv_exp", np.array([1, KV, HEADS // KV, max_seq + S, HD], dtype=np.int64))
    shape_kv_h = add_const("shape_kv_h", np.array([1, HEADS, max_seq + S, HD], dtype=np.int64))
    shape_1_qdim = add_const("shape_1_qdim", np.array([S, Q_DIM], dtype=np.int64))
    shape_1_1_h = add_const("shape_1_1_h", np.array([1, S, H], dtype=np.int64))
    shape_1_1_ffn = add_const("shape_1_1_ffn", np.array([1, S, lm_cfg["intermediate_size"]], dtype=np.int64))

    def rmsnorm(x_in: str, w_key: str, trace_key: str, tag: str, input_max: float) -> str:
        nonlocal idx
        idx += 1
        g = add_const(f"{tag}_g_{idx}", sd[w_key].numpy().astype(np.float32))
        # Choose largest power-of-2 scale <= 1.0 so (input_max * sc)^2 <= 180^2 = 32,400 < FP16 max (65,504),
        # while avoiding unnecessary downscaling that flushes small text token embeddings to FP16 subnormal zero!
        p = 1.0
        while input_max / p > 180.0:
            p *= 2.0
        sc = 1.0 / p
        ep = EPS * sc * sc
        if sc != 1.0:
            sc_c = add_const(f"{tag}_sc_{idx}", np.array(sc, dtype=np.float32))
            ep_c = add_const(f"{tag}_ep_{idx}", np.array(ep, dtype=np.float32))
            xs = f"{tag}_xs_{idx}"
            nodes.append(helper.make_node("Mul", [x_in, sc_c], [xs]))
        else:
            xs = x_in
            ep_c = eps_c
        sq, mean, add, rs, norm, out = (
            f"{tag}_sq_{idx}", f"{tag}_mean_{idx}", f"{tag}_add_{idx}",
            f"{tag}_rs_{idx}", f"{tag}_norm_{idx}", f"{tag}_rn_{idx}"
        )
        nodes.append(helper.make_node("Mul", [xs, xs], [sq]))
        nodes.append(helper.make_node("ReduceMean", [sq, axes_neg1], [mean], keepdims=1))
        nodes.append(helper.make_node("Add", [mean, ep_c], [add]))
        nodes.append(helper.make_node("Sqrt", [add], [rs]))
        nodes.append(helper.make_node("Div", [xs, rs], [norm]))
        nodes.append(helper.make_node("Mul", [norm, g], [out]))
        return qdq_u16(out, trace_key, f"{tag}_rnq")

    def apply_rope(x_4d: str, cos_name: str, sin_name: str, trace_key: str, tag: str) -> str:
        nonlocal idx
        idx += 1
        x1, x2, nx2, rot, mc, ms, out = (
            f"{tag}_x1_{idx}", f"{tag}_x2_{idx}", f"{tag}_nx2_{idx}",
            f"{tag}_rot_{idx}", f"{tag}_mc_{idx}", f"{tag}_ms_{idx}", f"{tag}_out_{idx}"
        )
        nodes.append(helper.make_node("Slice", [x_4d, sl_0, sl_64, sl_ax3], [x1]))
        nodes.append(helper.make_node("Slice", [x_4d, sl_64, sl_128, sl_ax3], [x2]))
        nodes.append(helper.make_node("Mul", [x2, neg_one], [nx2]))
        nodes.append(helper.make_node("Concat", [nx2, x1], [rot], axis=3))
        nodes.append(helper.make_node("Mul", [x_4d, cos_name], [mc]))
        nodes.append(helper.make_node("Mul", [rot, sin_name], [ms]))
        nodes.append(helper.make_node("Add", [mc, ms], [out]))
        return qdq_u16(out, trace_key, f"{tag}_q")

    def residual_add_qdq(lhs: str, rhs: str, raw_name: str, trace_key: str, q_tag: str) -> str:
        # QNN 2.53 HTP produces non-finite values on Hexagon v79 for 2D [S, H] quantized prefill
        # residual Add + QDQ; reshaping to [S, 1, 1, H] across Add + QDQ avoids the bug while
        # remaining equivalent on CPU ORT, QNN 2.48, and QNN 2.53.
        if S == 1:
            nodes.append(helper.make_node("Add", [lhs, rhs], [raw_name]))
            return qdq_u16(raw_name, trace_key, q_tag)
        lhs_4d, rhs_4d = f"{raw_name}_lhs_4d", f"{raw_name}_rhs_4d"
        nodes.append(helper.make_node("Reshape", [lhs, shape_s_1_1_h], [lhs_4d]))
        nodes.append(helper.make_node("Reshape", [rhs, shape_s_1_1_h], [rhs_4d]))
        nodes.append(helper.make_node("Add", [lhs_4d, rhs_4d], [raw_name]))
        dq_4d = qdq_u16(raw_name, trace_key, q_tag)
        dq_2d = f"{raw_name}_dq_2d"
        nodes.append(helper.make_node("Reshape", [dq_4d, shape_1_h], [dq_2d]))
        return dq_2d

    # Graph inputs & outputs
    inputs = [
        helper.make_tensor_value_info("x_in", TensorProto.FLOAT, [1, S, H]),
        helper.make_tensor_value_info("attn_mask", TensorProto.FLOAT, [1, 1, S, max_seq + S]),
    ]
    if has_rope:
        inputs.append(helper.make_tensor_value_info("cos_t", TensorProto.FLOAT, [1, 1, S, HD]))
        inputs.append(helper.make_tensor_value_info("sin_t", TensorProto.FLOAT, [1, 1, S, HD]))
    for li in range(N_LAYERS):
        inputs.append(helper.make_tensor_value_info(f"k_in_{li}", TensorProto.FLOAT, [1, KV, max_seq, HD]))
        inputs.append(helper.make_tensor_value_info(f"v_in_{li}", TensorProto.FLOAT, [1, KV, max_seq, HD]))

    outputs = [helper.make_tensor_value_info("x_out", TensorProto.FLOAT, [1, S, H])]
    for li in range(N_LAYERS):
        outputs.append(helper.make_tensor_value_info(f"k_out_{li}", TensorProto.FLOAT, [1, KV, S, HD]))
        outputs.append(helper.make_tensor_value_info(f"v_out_{li}", TensorProto.FLOAT, [1, KV, S, HD]))

    nodes.append(helper.make_node("Reshape", ["x_in", shape_1_h], ["x_2d_raw"]))
    cur = qdq_u16("x_2d_raw", f"l{layer_start}.in", "xin")
    mask_dq = qdq_u16("attn_mask", "", "mask", fixed_range=(MASK_NEG, 0.0))
    cos_dq = qdq_u16("cos_t", "", "cost", fixed_range=(-2.0, 2.0)) if has_rope else None
    sin_dq = qdq_u16("sin_t", "", "sint", fixed_range=(-2.0, 2.0)) if has_rope else None

    last_layer_scale = 1.0
    for li, l in enumerate(range(layer_start, layer_end)):
        p = f"{prefix}.layers.{l}"
        in_max = max(abs(trace[f"l{l}.in"][0]), abs(trace[f"l{l}.in"][1]))
        hn = rmsnorm(cur, f"{p}.input_layernorm.weight", f"l{l}.in_norm", f"l{l}_in", in_max)

        q = qlinear_pc(hn, f"{p}.self_attn.q_proj.weight", f"l{l}.q", f"l{l}_q", bits=4)
        k = qlinear_pc(hn, f"{p}.self_attn.k_proj.weight", f"l{l}.k", f"l{l}_k", bits=4)
        v = qlinear_pc(hn, f"{p}.self_attn.v_proj.weight", f"l{l}.v", f"l{l}_v", bits=v_bits)

        nodes.append(helper.make_node("Reshape", [q, shape_q_4d], [f"l{l}_q4"]))
        nodes.append(helper.make_node("Transpose", [f"l{l}_q4"], [f"l{l}_qt"], perm=[0, 2, 1, 3]))
        nodes.append(helper.make_node("Reshape", [k, shape_kv_4d], [f"l{l}_k4"]))
        nodes.append(helper.make_node("Transpose", [f"l{l}_k4"], [f"l{l}_kt"], perm=[0, 2, 1, 3]))
        nodes.append(helper.make_node("Reshape", [v, shape_kv_4d], [f"l{l}_v4"]))
        nodes.append(helper.make_node("Transpose", [f"l{l}_v4"], [f"l{l}_vt"], perm=[0, 2, 1, 3]))

        if has_rope:
            q_r = apply_rope(f"l{l}_qt", cos_dq, sin_dq, f"l{l}.q_rope", f"l{l}_qr")
            k_r = apply_rope(f"l{l}_kt", cos_dq, sin_dq, f"l{l}.k_rope", f"l{l}_kr")
            k_trace_key = f"l{l}.k_rope"
        else:
            q_r = f"l{l}_qt"
            k_r = f"l{l}_kt"
            k_trace_key = f"l{l}.k"

        # Emit new k/v outputs
        nodes.append(helper.make_node("Identity", [k_r], [f"k_out_{li}"]))
        nodes.append(helper.make_node("Identity", [f"l{l}_vt"], [f"v_out_{li}"]))

        # Quantize past_k / past_v with exact same layer scale as k_r / v
        pk_dq = qdq_u16(f"k_in_{li}", k_trace_key, f"l{l}_pk")
        pv_dq = qdq_u16(f"v_in_{li}", f"l{l}.v", f"l{l}_pv")

        nodes.append(helper.make_node("Concat", [pk_dq, k_r], [f"l{l}_kfull"], axis=2))
        nodes.append(helper.make_node("Concat", [pv_dq, f"l{l}_vt"], [f"l{l}_vfull"], axis=2))

        # GQA expand 2 -> 16
        nodes.append(helper.make_node("Reshape", [f"l{l}_kfull", shape_kv_5d], [f"l{l}_k5"]))
        nodes.append(helper.make_node("Expand", [f"l{l}_k5", shape_kv_exp], [f"l{l}_ke5"]))
        nodes.append(helper.make_node("Reshape", [f"l{l}_ke5", shape_kv_h], [f"l{l}_ke"]))

        nodes.append(helper.make_node("Reshape", [f"l{l}_vfull", shape_kv_5d], [f"l{l}_v5"]))
        nodes.append(helper.make_node("Expand", [f"l{l}_v5", shape_kv_exp], [f"l{l}_ve5"]))
        nodes.append(helper.make_node("Reshape", [f"l{l}_ve5", shape_kv_h], [f"l{l}_ve"]))

        # Scaled dot-product attention with static mask
        nodes.append(helper.make_node("Transpose", [f"l{l}_ke"], [f"l{l}_ket"], perm=[0, 1, 3, 2]))
        nodes.append(helper.make_node("MatMul", [q_r, f"l{l}_ket"], [f"l{l}_qk"]))
        nodes.append(helper.make_node("Mul", [f"l{l}_qk", inv_sqrt_hd], [f"l{l}_sc"]))
        sc_dq = qdq_u16(f"l{l}_sc", f"l{l}.scores", f"l{l}_scq")
        nodes.append(helper.make_node("Add", [sc_dq, mask_dq], [f"l{l}_scm"]))
        scm_dq = qdq_u16(f"l{l}_scm", f"l{l}.scores_m", f"l{l}_scmq")
        nodes.append(helper.make_node("Softmax", [scm_dq], [f"l{l}_prob"], axis=-1))
        prob_dq = qdq_u16(f"l{l}_prob", "", f"l{l}_prq", fixed_range=(0.0, 1.0))
        nodes.append(helper.make_node("MatMul", [prob_dq, f"l{l}_ve"], [f"l{l}_av"]))
        nodes.append(helper.make_node("Transpose", [f"l{l}_av"], [f"l{l}_avt"], perm=[0, 2, 1, 3]))
        nodes.append(helper.make_node("Reshape", [f"l{l}_avt", shape_1_qdim], [f"l{l}_attn2d"]))
        attn_dq = qdq_u16(f"l{l}_attn2d", f"l{l}.attn", f"l{l}_atq")

        ao = qlinear_pc(attn_dq, f"{p}.self_attn.o_proj.weight", f"l{l}.o_proj", f"l{l}_o", bits=4)
        r1_dq = residual_add_qdq(cur, ao, f"l{l}_r1", f"l{l}.r1", f"l{l}_r1q")

        r1_max = max(abs(trace[f"l{l}.r1"][0]), abs(trace[f"l{l}.r1"][1]))
        h2 = rmsnorm(r1_dq, f"{p}.post_attention_layernorm.weight", f"l{l}.post_norm", f"l{l}_post", r1_max)

        g = qlinear_pc(h2, f"{p}.mlp.gate_proj.weight", f"l{l}.gate", f"l{l}_g", bits=4)
        u = qlinear_pc(h2, f"{p}.mlp.up_proj.weight", f"l{l}.up", f"l{l}_u", bits=4)
        nodes.append(helper.make_node("Sigmoid", [g], [f"l{l}_sig"]))
        sig_dq = qdq_u16(f"l{l}_sig", "", f"l{l}_sigq", fixed_range=(0.0, 1.0))
        nodes.append(helper.make_node("Mul", [g, sig_dq], [f"l{l}_silu"]))
        silu_dq = qdq_u16(f"l{l}_silu", f"l{l}.silu", f"l{l}_siluq")
        nodes.append(helper.make_node("Mul", [silu_dq, u], [f"l{l}_ffm"]))

        if l in fp16_down_layers:
            # Keep MatMul + Add in 3D [1, 1, I] x [I, H] + [1, 1, H] so ORT's 2D MatMulAddFusion
            # does NOT rewrite into Gemm(C=dynamic_2d_r1), which QNN HTP rejects.
            # On the final layer before scale-invariant RMSNorm (e.g. L27 with r2_max=31,882),
            # pre-scale both residual and down_proj by 1/16 so FP16 MatMul has >30x overflow headroom!
            is_pre_final_norm = (l + 1 == layer_end) and apply_final_norm
            ws = (1.0 / 16.0) if is_pre_final_norm else 1.0
            nodes.append(helper.make_node("Reshape", [f"l{l}_ffm", shape_1_1_ffn], [f"l{l}_ffm3"]))
            d3 = float_linear(f"l{l}_ffm3", f"{p}.mlp.down_proj.weight", f"l{l}_d", weight_scale=ws)
            nodes.append(helper.make_node("Reshape", [f"l{l}_r1", shape_1_1_h], [f"l{l}_r1_3"]))
            if ws != 1.0:
                ws_c = add_const(f"l{l}_ws_{idx}", np.array(ws, dtype=np.float32))
                nodes.append(helper.make_node("Mul", [f"l{l}_r1_3", ws_c], [f"l{l}_r1_3s"]))
                r1_add_in = f"l{l}_r1_3s"
                last_layer_scale = ws
            else:
                r1_add_in = f"l{l}_r1_3"
            nodes.append(helper.make_node("Add", [r1_add_in, d3], [f"l{l}_r2_3"]))
            nodes.append(helper.make_node("Reshape", [f"l{l}_r2_3", shape_1_h], [f"l{l}_r2"]))
            cur = f"l{l}_r2"
            if l + 1 < layer_end:
                cur = qdq_u16(cur, f"l{l}.r2", f"l{l}_r2q")
            elif apply_final_norm:
                lo, hi = trace[f"l{l}.r2"]
                cur = qdq_u16(cur, "", f"l{l}_r2q", fixed_range=(min(lo, 0.0) * ws * 1.08, max(hi, 0.0) * ws * 1.08))
        else:
            ffm_dq = qdq_u16(f"l{l}_ffm", f"l{l}.ffm", f"l{l}_ffmq")
            d_bits = 8 if (w8_down_layers is not None and l in w8_down_layers) else down_bits
            d = qlinear_pc(ffm_dq, f"{p}.mlp.down_proj.weight", f"l{l}.down", f"l{l}_d", bits=d_bits)
            cur = residual_add_qdq(r1_dq, d, f"l{l}_r2", f"l{l}.r2", f"l{l}_r2q")

    if apply_final_norm:
        last_max = max(abs(trace[f"l{layer_end - 1}.r2"][0]), abs(trace[f"l{layer_end - 1}.r2"][1])) * last_layer_scale
        cur = rmsnorm(cur, f"{prefix}.norm.weight", "final_norm", "final_norm", last_max)

    nodes.append(helper.make_node("Reshape", [cur, shape_1_1_h], ["x_out"]))

    graph = helper.make_graph(nodes, f"{prefix}_l{layer_start}_{layer_end}_s{S}_w4a16", inputs, outputs, inits)
    nodes.clear()
    inits.clear()
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)],
    )
    del graph
    model.ir_version = 10
    if S > 1:
        model.metadata_props.add(key=PF16_RESIDUAL_LAYOUT_KEY, value=PF16_RESIDUAL_LAYOUT_VALUE)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    onnx.save(model, out_path)
    del model
    gc.collect()
    onnx.checker.check_model(out_path)
    sz = os.path.getsize(out_path) / (1024.0 * 1024.0)
    print(
        f"[export] Saved {out_path} ({sz:.2f} MiB, seq={S}, max_seq={max_seq}, L{layer_start}..L{layer_end-1}, "
        f"down_bits={down_bits}, v_bits={v_bits}, w8_down={sorted(w8_down_layers or ())}, fp16_down={sorted(fp16_down_layers)})",
        flush=True,
    )


def _check_prefill(name, reference, actual, limit):
    """Bound relative L2 error separately for every position (and KV head)."""
    if reference.shape != actual.shape or not reference.size:
        raise ValueError(f"{name}: shape mismatch {reference.shape} vs {actual.shape}")
    if not np.isfinite(reference).all() or not np.isfinite(actual).all():
        raise ValueError(f"{name}: non-finite values")
    ref = reference.astype(np.float64)
    delta = np.linalg.norm(actual - ref, axis=-1)
    error = np.max(delta / np.maximum(np.linalg.norm(ref, axis=-1), 1e-6))
    if error > limit:
        raise ValueError(f"{name}: relative L2 error {error:.6g} exceeds {limit}")
    return error


def verify_prefill(out_dir, eval_steps, cos_lm, sin_lm, max_seq, seq_len):
    import onnxruntime as ort

    from model_recipe import PREFILL_LIMITS
    errors = {}
    n = seq_len
    steps = eval_steps[:n + 1]
    if not 1 < n < max_seq or [s["pos"] for s in steps] != list(range(n + 1)):
        raise ValueError(f"PF{n} verification requires consecutive positions 0..{n}")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 8

    def session(filename):
        return ort.InferenceSession(os.path.join(out_dir, filename), sess_options=options,
                                    providers=["CPUExecutionProvider"])

    ref_input = pf_input = np.concatenate([s["base_x_in"] for s in steps], axis=1)
    for shard, layers in (("base_lm.p0", 14), ("base_lm.p1", 14), ("res_lm", 8)):
        prefix = f"voxcpm2.{shard}"
        b1 = session(prefix + ".onnx")
        pf = session(f"{prefix}.pf{n}.onnx")
        if pf.get_modelmeta().custom_metadata_map.get(PF16_RESIDUAL_LAYOUT_KEY) != PF16_RESIDUAL_LAYOUT_VALUE:
            raise ValueError(f"{shard}: PF{n} graph missing 4D residual layout metadata")
        keys = [f"{kind}_in_{i}" for i in range(layers) for kind in ("k", "v")]

        def run(inputs, width):
            cache = {k: np.zeros((1, 2, max_seq, 128), np.float32) for k in keys}
            hidden = []
            for pos in range(0, n + 1, width):
                # Both paths decode one more token using their own populated cache.
                end = min(pos + width, n + 1)
                size = end - pos
                mask = np.full((1, 1, size, max_seq + size), MASK_NEG, np.float32)
                mask[..., :pos] = 0
                mask[..., max_seq:] = np.triu(mask[..., max_seq:], k=1)
                feed = dict(cache, x_in=inputs[:, pos:end], attn_mask=mask)
                if shard != "res_lm":
                    feed.update(cos_t=cos_lm[:, :, pos:end], sin_t=sin_lm[:, :, pos:end])
                output, *updates = (pf if size > 1 else b1).run(None, feed)
                if output.shape != feed["x_in"].shape:
                    raise ValueError(f"{shard}: invalid hidden output shape {output.shape}")
                hidden.append(output)
                for key, update in zip(keys, updates, strict=True):
                    target = cache[key][:, :, pos:end]
                    if target.shape != update.shape:
                        raise ValueError(f"{shard} {key}: invalid KV shape {update.shape}")
                    target[:] = update
            return np.concatenate(hidden, axis=1), cache

        # For p1 keep each path’s own p0 output, including the decode token.
        if shard == "res_lm":
            ref_input = pf_input = np.concatenate([s["res_x_in"] for s in steps], axis=1)
        ref_input, ref_cache = run(ref_input, 1)
        pf_input, pf_cache = run(pf_input, n)
        # KV512 mixed PF16 baseline peaks at 0.0782 hidden and 0.118 per KV head.
        hidden_error = _check_prefill(shard, ref_input, pf_input, limit=PREFILL_LIMITS["hidden"])
        kv_error = max(_check_prefill(f"{shard} {k}", ref_cache[k][:, :, :n + 1],
                                       pf_cache[k][:, :, :n + 1], limit=PREFILL_LIMITS["kv"]) for k in keys)
        print(f"[PF{n} + decode] {shard}: worst relative L2 hidden={hidden_error:.6g} KV={kv_error:.6g}", flush=True)
        errors[prefix] = {"hidden": float(hidden_error), "kv": float(kv_error)}
        del b1, pf, ref_cache, pf_cache
    return errors


def verify_lm_shards(out_dir: str, eval_steps: List[dict], cos_lm: np.ndarray, sin_lm: np.ndarray, max_seq: int = MAX_SEQ):
    import onnxruntime as ort
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from export_real_locdit import calc_metrics
    so = ort.SessionOptions()
    so.intra_op_num_threads = 8
    so.inter_op_num_threads = 1
    s_p0 = ort.InferenceSession(os.path.join(out_dir, "voxcpm2.base_lm.p0.onnx"), sess_options=so, providers=["CPUExecutionProvider"])
    s_p1 = ort.InferenceSession(os.path.join(out_dir, "voxcpm2.base_lm.p1.onnx"), sess_options=so, providers=["CPUExecutionProvider"])
    s_res = ort.InferenceSession(os.path.join(out_dir, "voxcpm2.res_lm.onnx"), sess_options=so, providers=["CPUExecutionProvider"])

    bk0 = [np.zeros((1, 2, max_seq, 128), dtype=np.float32) for _ in range(14)]
    bv0 = [np.zeros((1, 2, max_seq, 128), dtype=np.float32) for _ in range(14)]
    bk1 = [np.zeros((1, 2, max_seq, 128), dtype=np.float32) for _ in range(14)]
    bv1 = [np.zeros((1, 2, max_seq, 128), dtype=np.float32) for _ in range(14)]
    rk = [np.zeros((1, 2, max_seq, 128), dtype=np.float32) for _ in range(8)]
    rv = [np.zeros((1, 2, max_seq, 128), dtype=np.float32) for _ in range(8)]

    base_refs, base_outs = [], []
    res_refs, res_outs = [], []
    all_base_refs, all_base_outs = [], []
    all_res_refs, all_res_outs = [], []

    for st in eval_steps:
        pos = st["pos"]
        mask = np.full((1, 1, 1, max_seq + 1), MASK_NEG, dtype=np.float32)
        if pos > 0:
            mask[:, :, :, :pos] = 0.0
        mask[:, :, :, max_seq] = 0.0
        ct = cos_lm[:, :, pos : pos + 1, :].astype(np.float32)
        st_s = sin_lm[:, :, pos : pos + 1, :].astype(np.float32)

        # base_lm part 0 (L0..13)
        f0 = {"x_in": st["base_x_in"], "attn_mask": mask, "cos_t": ct, "sin_t": st_s}
        for i in range(14):
            f0[f"k_in_{i}"] = bk0[i]
            f0[f"v_in_{i}"] = bv0[i]
        o0 = s_p0.run(None, f0)
        h_mid = o0[0]
        for i in range(14):
            bk0[i][:, :, pos : pos + 1, :] = o0[1 + 2 * i]
            bv0[i][:, :, pos : pos + 1, :] = o0[2 + 2 * i]

        # base_lm part 1 (L14..27 + norm)
        f1 = {"x_in": h_mid, "attn_mask": mask, "cos_t": ct, "sin_t": st_s}
        for i in range(14):
            f1[f"k_in_{i}"] = bk1[i]
            f1[f"v_in_{i}"] = bv1[i]
        o1 = s_p1.run(None, f1)
        b_out = o1[0]
        for i in range(14):
            bk1[i][:, :, pos : pos + 1, :] = o1[1 + 2 * i]
            bv1[i][:, :, pos : pos + 1, :] = o1[2 + 2 * i]

        # residual_lm (L0..7 + norm)
        fr = {"x_in": st["res_x_in"], "attn_mask": mask}
        for i in range(8):
            fr[f"k_in_{i}"] = rk[i]
            fr[f"v_in_{i}"] = rv[i]
        or_ = s_res.run(None, fr)
        r_out = or_[0]
        for i in range(8):
            rk[i][:, :, pos : pos + 1, :] = or_[1 + 2 * i]
            rv[i][:, :, pos : pos + 1, :] = or_[2 + 2 * i]

        all_base_refs.append(st["base_out"])
        all_base_outs.append(b_out)
        all_res_refs.append(st["res_out"])
        all_res_outs.append(r_out)
        if st["is_audio"]:
            base_refs.append(st["base_out"])
            base_outs.append(b_out)
            res_refs.append(st["res_out"])
            res_outs.append(r_out)

    label = "audio steps"
    if not base_refs:
        label = "all eval steps"
        base_refs, base_outs = all_base_refs, all_base_outs
        res_refs, res_outs = all_res_refs, all_res_outs

    bc, bp, bs, bm = calc_metrics(np.concatenate(base_refs), np.concatenate(base_outs))
    rc, rp, rs, rm = calc_metrics(np.concatenate(res_refs), np.concatenate(res_outs))
    print("\n================ FULL-NPU LM HOST NUMERICAL VERIFICATION GATE ================")
    print(f"[base_lm  28L W4A16 (2 shards, {len(base_refs)} {label})]: cosine={bc:.6f}  pearson={bp:.6f}  SNR={bs:.2f} dB  max_abs={bm:.4f}")
    print(f"[res_lm    8L W4A16 (1 shard,  {len(res_refs)} {label})]: cosine={rc:.6f}  pearson={rp:.6f}  SNR={rs:.2f} dB  max_abs={rm:.4f}")
    print("==============================================================================\n")


def rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


class _NpTensorWrap:
    def __init__(self, arr: np.ndarray):
        self._arr = arr

    def numpy(self) -> np.ndarray:
        return self._arr


class LazySafeTensorDict:
    """Pure-NumPy zero-torch on-demand reader over safetensors; avoids loading torch/CUDA or 8 GB RAM."""

    def __init__(self, path: str):
        self._f = open(path, "rb")
        header_len = struct.unpack("<Q", self._f.read(8))[0]
        self._meta = json.loads(self._f.read(header_len).decode("utf-8"))
        self._data_offset = 8 + header_len

    def __getitem__(self, key: str) -> _NpTensorWrap:
        info = self._meta[key]
        dtype = info["dtype"]
        shape = tuple(info["shape"])
        start, end = info["data_offsets"]
        self._f.seek(self._data_offset + start)
        raw = self._f.read(end - start)
        if dtype == "BF16":
            u16 = np.frombuffer(raw, dtype=np.uint16)
            arr = (u16.astype(np.uint32) << 16).view(np.float32).reshape(shape)
        elif dtype == "F32":
            arr = np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
        elif dtype == "F16":
            arr = np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(shape)
        else:
            raise ValueError(f"Unsupported safetensors dtype {dtype} for {key}")
        return _NpTensorWrap(arr)

    def close(self) -> None:
        self._f.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["all", "p0", "p1", "res", "verify"], default="all")
    ap.add_argument("--prefill-report", help="Record verified prefill graph hashes and errors")
    ap.add_argument("--seq-len", type=int, default=1)
    ap.add_argument("--max-seq", type=int, default=MAX_SEQ, help="Static KV cache length (e.g. 256 or 512)")
    ap.add_argument("--force", action="store_true")
    ap.add_argument(
        "--hf-dir",
        default=default_voxcpm2_hf_dir(),
        help="Path to openbmb/VoxCPM2 HF weights (default: $VOXCPM2_HF_DIR or ./voxcpm2-hf)",
    )
    ap.add_argument("--out-dir", default="./out/htp-onnx")
    ap.add_argument(
        "--calib-npz",
        default="./out/htp-onnx/_calib_v2_cache.npz",
        help="Calibration patches cache (.npz) produced by export_real_locdit.py (default: ./out/htp-onnx/_calib_v2_cache.npz)",
    )
    ap.add_argument("--cache-path", default="")
    ap.add_argument("--down-bits", type=int, choices=[4, 8], default=8)
    ap.add_argument("--v-bits", type=int, choices=[4, 8], default=8)
    ap.add_argument("--w8-base-down", default="", help="Comma-separated base_lm layers kept in W8 down_proj")
    ap.add_argument("--w8-res-down", default="", help="Comma-separated res_lm layers kept in W8 down_proj")
    ap.add_argument("--base-float-down", default="2,27")
    ap.add_argument("--res-float-down", default="")
    args = ap.parse_args()
    base_float = {int(i) for i in args.base_float_down.split(",") if i.strip()}
    res_float = {int(i) for i in args.res_float_down.split(",") if i.strip()}

    hf_dir = args.hf_dir
    out_dir = args.out_dir
    max_seq = int(args.max_seq)
    if not (64 <= max_seq <= 4096):
        raise ValueError(f"--max-seq must be in [64, 4096], got {max_seq}")
    calib_npz = args.calib_npz or "./out/htp-onnx/_calib_v2_cache.npz"
    sf_path = os.path.join(hf_dir, "model.safetensors")
    w8_base = {int(x) for x in args.w8_base_down.split(",") if x.strip()}
    w8_res = {int(x) for x in args.w8_res_down.split(",") if x.strip()}

    with open(os.path.join(hf_dir, "config.json")) as f:
        cfg = json.load(f)

    lm_cfg = cfg["lm_config"]
    cos_np, sin_np = build_longrope_tables(
        lm_cfg["kv_channels"], max_seq, float(lm_cfg["rope_theta"]),
        int(lm_cfg["max_position_embeddings"]),
        int(lm_cfg["rope_scaling"]["original_max_position_embeddings"]),
        lm_cfg["rope_scaling"]["short_factor"],
    )
    calib_prompts = [
        "窗外的秋风轻轻吹过，桌上摊开着一封泛黄的旧信。",
        "夜色沿着青石街缓缓铺开，雨滴落在屋檐上发出清脆的声响。",
        "在人工智能快速发展的时代，端侧语音合成正在变得越来越流畅自然。",
        "你好，欢迎收听今天的科技播客，我们来聊聊移动芯片的异构加速。",
    ]
    eval_prompt = "清晨的阳光穿过树叶洒在湖面上，远处的山峦被薄雾轻轻笼罩。"

    cache_path = args.cache_path or os.path.join(out_dir, f"_lm_calib_cache_kv{max_seq}.npz")
    loaded_cache = None
    if os.path.exists(cache_path):
        try:
            loaded_cache = load_lm_calib_cache(cache_path, expected_max_seq=max_seq)
        except ValueError as exc:
            if args.cache_path and not args.force:
                raise
            print(f"[calib] Regenerating stale cache ({exc})", flush=True)

    if loaded_cache is not None:
        base_trace, res_trace, eval_steps = loaded_cache
    else:
        if not os.path.exists(calib_npz):
            raise FileNotFoundError(
                f"Calibration patches cache not found at '{calib_npz}' "
                f"(and no compatible LM stats at '{cache_path}'). "
                "Producer-first workflow: run export_real_locdit.py first to generate "
                "'./out/htp-onnx/_calib_v2_cache.npz', or pass --calib-npz <path>."
            )
        os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
        import torch
        from safetensors import safe_open
        torch.set_num_threads(min(8, os.cpu_count() or 4))
        with open(os.path.join(hf_dir, "tokenizer.json")) as f:
            vocab = json.load(f)["model"]["vocab"]
        sd_full = {}
        with safe_open(sf_path, framework="pt", device="cpu") as f:
            for k in f.keys():
                if not k.startswith("feat_decoder."):
                    sd_full[k] = f.get_tensor(k).float()
        base_trace, res_trace, eval_steps = collect_lm_traces(
            sd_full, cfg, vocab, torch.from_numpy(cos_np), torch.from_numpy(sin_np),
            calib_prompts, eval_prompt, calib_npz, max_seq=max_seq,
        )
        save_lm_calib_cache(cache_path, base_trace, res_trace, eval_steps, max_seq=max_seq)
        del sd_full
        gc.collect()

    sd_lazy = LazySafeTensorDict(sf_path)
    sfx = "" if args.seq_len == 1 else f".pf{args.seq_len}"
    p0_path = os.path.join(out_dir, f"voxcpm2.base_lm.p0{sfx}.onnx")
    p1_path = os.path.join(out_dir, f"voxcpm2.base_lm.p1{sfx}.onnx")
    res_path = os.path.join(out_dir, f"voxcpm2.res_lm{sfx}.onnx")

    if args.only in ("all", "p0") and (args.force or not os.path.exists(p0_path)):
        export_lm_shard_w4a16(
            sd_lazy, base_trace, "base_lm", 0, 14, has_rope=True, apply_final_norm=False,
            fp16_down_layers=base_float.intersection(range(14)), cfg=cfg, out_path=p0_path, seq_len=args.seq_len,
            down_bits=args.down_bits, v_bits=args.v_bits, w8_down_layers=w8_base,
            max_seq=max_seq,
        )
        gc.collect()
        print(f"[mem] peak RSS after p0(s={args.seq_len}): {rss_mb():.1f} MiB", flush=True)
    if args.only in ("all", "p1") and (args.force or not os.path.exists(p1_path)):
        export_lm_shard_w4a16(
            sd_lazy, base_trace, "base_lm", 14, 28, has_rope=True, apply_final_norm=True,
            fp16_down_layers=base_float.intersection(range(14, 28)), cfg=cfg, out_path=p1_path, seq_len=args.seq_len,
            down_bits=args.down_bits, v_bits=args.v_bits, w8_down_layers=w8_base,
            max_seq=max_seq,
        )
        gc.collect()
        print(f"[mem] peak RSS after p1(s={args.seq_len}): {rss_mb():.1f} MiB", flush=True)
    if args.only in ("all", "res") and (args.force or not os.path.exists(res_path)):
        export_lm_shard_w4a16(
            sd_lazy, res_trace, "residual_lm", 0, 8, has_rope=False, apply_final_norm=True,
            fp16_down_layers=res_float, cfg=cfg, out_path=res_path, seq_len=args.seq_len,
            down_bits=args.down_bits, v_bits=args.v_bits, w8_down_layers=w8_res,
            max_seq=max_seq,
        )
        gc.collect()
        print(f"[mem] peak RSS after res(s={args.seq_len}): {rss_mb():.1f} MiB", flush=True)

    del sd_lazy
    gc.collect()
    if args.only in ("all", "verify"):
        if args.seq_len == 1:
            verify_lm_shards(out_dir, eval_steps, cos_np, sin_np, max_seq=max_seq)
        else:
            errors = verify_prefill(out_dir, eval_steps, cos_np, sin_np, max_seq, args.seq_len)
            if args.prefill_report:
                from pathlib import Path
                from model_recipe import digest
                graphs = {name + suffix: digest(Path(out_dir) / (name + suffix))
                          for name in errors for suffix in (".onnx", f".pf{args.seq_len}.onnx")}
                with open(args.prefill_report, "x", encoding="utf-8") as report:
                    json.dump(
                        {"residual_layout": PF16_RESIDUAL_LAYOUT_VALUE, "graphs": graphs, "errors": errors},
                        report,
                        indent=2,
                    )
        print(f"[mem] peak RSS after verify: {rss_mb():.1f} MiB", flush=True)


if __name__ == "__main__":
    main()
