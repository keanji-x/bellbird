"""Export and calibrate ACE Music Flash DSpark 5-layer speculative drafter for QNN HTP V79.

Produces:
  - dspark_append.{pf16,v9}.onnx : W4A16 tap feature projection + 5-layer KV cache producer
  - dspark_draft.onnx            : W4A16 5-layer non-causal Qwen3 block drafter (n=8)
  - dspark_markov.bin            : Music-sliced FP16 Markov head (32768 x 256 x 2 = 33.6 MB)
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper as h, numpy_helper

_EXPORT_DIR = str(Path(__file__).resolve().parents[2] / "qnn-locdit-export")
if _EXPORT_DIR not in sys.path:
    sys.path.insert(0, _EXPORT_DIR)
from export_common import make_int4_initializer
from htp_ops import (
    compute_act_qparams_from_range,
    quantize_weight_int4_block32,
    quantize_weight_per_channel,
)

DSPARK_LAYERS = 5
DSPARK_WIDTH = 2048
DSPARK_Q_HEADS = 8
DSPARK_KV_HEADS = 2
DSPARK_HEAD_DIM = 256
DSPARK_ROPE_HALF = 128
DSPARK_BLOCK_SIZE = 8
DSPARK_MUSIC_OFFSET = 248077
DSPARK_LIMIT_OFFSET = 248044  # <|endoftext|> row where slim npz markov slice begins
DSPARK_MUSIC_VOCAB = 32768


def dspark_ctrl_width(capacity: int, n: int = DSPARK_BLOCK_SIZE) -> int:
    """Control row width for dspark_draft: [cos(128), sin(128), mask(cap+n)], 128-aligned."""
    return ((256 + capacity + n + 127) // 128) * 128


def dspark_rope_factors(start: int, n: int, theta: float = 1e7) -> tuple[np.ndarray, np.ndarray]:
    inv = 1.0 / (theta ** (np.arange(0, DSPARK_HEAD_DIM, 2, dtype=np.float64) / DSPARK_HEAD_DIM))
    ang = np.outer((start + np.arange(n)).astype(np.float64), inv)
    return np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)


def dspark_draft_ctrl(ctx: int, capacity: int, n: int = DSPARK_BLOCK_SIZE) -> np.ndarray:
    """Build [n, ctrl_w] FP32 control matrix for dspark_draft at context length ctx."""
    w = dspark_ctrl_width(capacity, n)
    out = np.zeros((n, w), dtype=np.float32)
    cos, sin = dspark_rope_factors(ctx, n)
    out[:, :128] = cos
    out[:, 128:256] = sin
    # Slots [0..ctx) and slots [capacity..capacity+n) (full bidirectional block!) are valid (0.0);
    # unused context slots [ctx..capacity) are masked to -10000.0.
    if ctx < capacity:
        out[:, 256 + ctx : 256 + capacity] = -10000.0
    return out


def dspark_append_rope(start: int, n: int) -> np.ndarray:
    cos, sin = dspark_rope_factors(start, n)
    return np.concatenate([cos, sin], axis=-1).astype(np.float32)


def _rms_np(x: np.ndarray, w: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * w


def _rope_np(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    c, s = cos[:, None, :], sin[:, None, :]
    return np.concatenate([x1 * c - x2 * s, x2 * c + x1 * s], axis=-1)


def calibrate_dspark(
    npz: dict[str, np.ndarray],
    taps_seq: np.ndarray,
    anchor_embs: np.ndarray,
    mask_emb: np.ndarray,
) -> dict[str, list[float]]:
    """Compute exact activation min/max calibration ranges for all DSpark linear layers."""
    ranges: dict[str, list[float]] = {}

    def rec(key: str, arr: np.ndarray) -> None:
        lo = float(np.min(arr))
        hi = float(np.max(arr))
        if key in ranges:
            ranges[key][0] = min(ranges[key][0], lo)
            ranges[key][1] = max(ranges[key][1], hi)
        else:
            ranges[key] = [lo, hi]

    fc_w = npz["fc.weight"].astype(np.float32)
    hn_w = npz["hidden_norm.weight"].astype(np.float32)
    fn_w = npz["norm.weight"].astype(np.float32)
    layers = []
    for i in range(DSPARK_LAYERS):
        p = f"layers.{i}."
        layers.append({
            "in_norm": npz[p + "input_layernorm.weight"].astype(np.float32),
            "post_norm": npz[p + "post_attention_layernorm.weight"].astype(np.float32),
            "q_norm": npz[p + "self_attn.q_norm.weight"].astype(np.float32),
            "k_norm": npz[p + "self_attn.k_norm.weight"].astype(np.float32),
            "q": npz[p + "self_attn.q_proj.weight"].astype(np.float32),
            "k": npz[p + "self_attn.k_proj.weight"].astype(np.float32),
            "v": npz[p + "self_attn.v_proj.weight"].astype(np.float32),
            "o": npz[p + "self_attn.o_proj.weight"].astype(np.float32),
            "gate": npz[p + "mlp.gate_proj.weight"].astype(np.float32),
            "up": npz[p + "mlp.up_proj.weight"].astype(np.float32),
            "down": npz[p + "mlp.down_proj.weight"].astype(np.float32),
        })

    # 1. Calibrate append over real prefix taps (update_ctx does NOT apply input_layernorm to fused_target!)
    n_ctx = taps_seq.shape[0]
    rec("fc.in", taps_seq)
    fc_out = taps_seq @ fc_w.T
    rec("fc.out", fc_out)
    h_ctx = _rms_np(fc_out, hn_w)
    cos_ctx, sin_ctx = dspark_rope_factors(0, n_ctx)
    cache = []
    for i, L in enumerate(layers):
        p = f"layers.{i}."
        rec(p + "self_attn.k_proj.in", h_ctx)
        k_raw = h_ctx @ L["k"].T
        rec(p + "self_attn.k_proj.out", k_raw)
        rec(p + "self_attn.v_proj.in", h_ctx)
        v_raw = h_ctx @ L["v"].T
        rec(p + "self_attn.v_proj.out", v_raw)
        k = _rope_np(_rms_np(k_raw.reshape(n_ctx, 2, 256), L["k_norm"]), cos_ctx, sin_ctx)
        v = v_raw.reshape(n_ctx, 2, 256)
        cache.append((k, v))

    # 2. Calibrate draft over multiple real anchor blocks:
    #    - backbone receives RAW embed(block) (NO hidden_norm!)
    #    - full bidirectional attention over [ctx, block(0..7)] (ALL 8 block keys/values!)
    for step, a_emb in enumerate(anchor_embs):
        h_cur = np.vstack([a_emb[None, :], np.repeat(mask_emb[None, :], DSPARK_BLOCK_SIZE - 1, axis=0)])
        cos_d, sin_d = dspark_rope_factors(n_ctx + step, DSPARK_BLOCK_SIZE)
        for i, (L, (ck, cv)) in enumerate(zip(layers, cache)):
            p = f"layers.{i}."
            xn = _rms_np(h_cur, L["in_norm"])
            rec(p + "self_attn.q_proj.in", xn)
            q_raw = xn @ L["q"].T
            rec(p + "self_attn.q_proj.out", q_raw)
            rec(p + "self_attn.k_proj.in", xn)
            k_raw = xn @ L["k"].T
            rec(p + "self_attn.k_proj.out", k_raw)
            rec(p + "self_attn.v_proj.in", xn)
            v_raw = xn @ L["v"].T
            rec(p + "self_attn.v_proj.out", v_raw)

            q = _rope_np(_rms_np(q_raw.reshape(8, 8, 256), L["q_norm"]), cos_d, sin_d)
            k = _rope_np(_rms_np(k_raw.reshape(8, 2, 256), L["k_norm"]), cos_d, sin_d)
            v = v_raw.reshape(8, 2, 256)
            ks = np.concatenate([ck, k], axis=0)
            vs = np.concatenate([cv, v], axis=0)
            out = np.zeros((8, 8, 256), dtype=np.float32)
            for qh in range(8):
                kvh = qh // 4
                sc = (q[:, qh, :] @ ks[:, kvh, :].T) * (256.0 ** -0.5)
                sc -= sc.max(axis=-1, keepdims=True)
                pr = np.exp(sc)
                pr /= pr.sum(axis=-1, keepdims=True)
                out[:, qh, :] = pr @ vs[:, kvh, :]
            flat = out.reshape(8, 2048)
            rec(p + "self_attn.o_proj.in", flat)
            o_out = flat @ L["o"].T
            rec(p + "self_attn.o_proj.out", o_out)
            h_cur = h_cur + o_out

            xn2 = _rms_np(h_cur, L["post_norm"])
            rec(p + "mlp.gate_proj.in", xn2)
            g_out = xn2 @ L["gate"].T
            rec(p + "mlp.gate_proj.out", g_out)
            rec(p + "mlp.up_proj.in", xn2)
            u_out = xn2 @ L["up"].T
            rec(p + "mlp.up_proj.out", u_out)
            act = (g_out / (1.0 + np.exp(-g_out))) * u_out
            rec(p + "mlp.down_proj.in", act)
            d_out = act @ L["down"].T
            rec(p + "mlp.down_proj.out", d_out)
            h_cur = h_cur + d_out
        _ = _rms_np(h_cur, fn_w)

    return ranges


class DSparkGraph:
    """Minimal ONNX builder for QNN HTP V79 W4A16 DSpark graphs."""

    def __init__(self, npz: dict[str, np.ndarray], quant: str | None = "w4a16", calib: dict | None = None):
        self.npz = npz
        self.quant = quant
        self.calib = calib or {}
        self.nodes: list[onnx.NodeProto] = []
        self.params: dict[str, onnx.TensorProto] = {}

    def const(self, value) -> str:
        arr = np.asarray(value)
        if arr.dtype == np.float64:
            arr = arr.astype(np.float32)
        name = f"c{len(self.params)}"
        self.params[name] = numpy_helper.from_array(arr, name)
        return name

    def op(self, kind: str, *inputs, **attrs) -> str:
        out = f"v{len(self.nodes)}"
        names = [x if isinstance(x, str) else self.const(x) for x in inputs]
        self.nodes.append(h.make_node(kind, names, [out], name=out, **attrs))
        return out

    def cut(self, x: str, axis: int, start: int, end: int) -> str:
        return self.op(
            "Slice",
            x,
            np.array([start], np.int64),
            np.array([end], np.int64),
            np.array([axis], np.int64),
        )

    def transpose(self, x: str, *perm: int) -> str:
        return self.op("Transpose", x, perm=list(perm))

    def qdq(self, x: str, lo: float, hi: float, tag: str) -> str:
        scale, zp = compute_act_qparams_from_range(lo, hi, dtype_act="uint16")
        s_name = f"{tag}_s"
        z_name = f"{tag}_z"
        self.params[s_name] = numpy_helper.from_array(np.array(scale, dtype=np.float32), s_name)
        self.params[z_name] = numpy_helper.from_array(np.array(zp, dtype=np.asarray(zp).dtype), z_name)
        q_out = f"{tag}_q"
        dq_out = f"{tag}_dq"
        self.nodes.append(
            h.make_node("QuantizeLinear", [x, s_name, z_name], [q_out], name=q_out, domain="com.microsoft")
        )
        self.nodes.append(
            h.make_node("DequantizeLinear", [q_out, s_name, z_name], [dq_out], name=dq_out, domain="com.microsoft")
        )
        return dq_out

    def linear(self, x: str, key: str) -> str:
        w_nk = self.npz[key + ".weight"].astype(np.float32)
        if self.quant is None:
            return self.op("MatMul", x, w_nk.T)
        in_lo, in_hi = self.calib.get(key + ".in", [-8.0, 8.0])
        out_lo, out_hi = self.calib.get(key + ".out", [-16.0, 16.0])
        x_dq = self.qdq(x, in_lo, in_hi, tag=f"qin_{len(self.nodes)}")

        wn, ws, wz = key + ".w_q", key + ".w_s", key + ".w_z"
        wdq = f"wdq_{len(self.nodes)}"
        if self.quant == "w4a16":
            if wn not in self.params:
                w_q, w_s, w_z = quantize_weight_int4_block32(w_nk, block_size=32)
                self.params[wn] = make_int4_initializer(wn, w_q)
                self.params[ws] = numpy_helper.from_array(w_s, ws)
                self.params[wz] = make_int4_initializer(wz, w_z)
            self.nodes.append(
                h.make_node("DequantizeLinear", [wn, ws, wz], [wdq], name=wdq, axis=0, block_size=32)
            )
        else:
            if wn not in self.params:
                w_q, w_s, w_z = quantize_weight_per_channel(w_nk, bits=8)
                self.params[wn] = numpy_helper.from_array(w_q, wn)
                self.params[ws] = numpy_helper.from_array(w_s, ws)
                self.params[wz] = numpy_helper.from_array(w_z, wz)
            self.nodes.append(
                h.make_node("DequantizeLinear", [wn, ws, wz], [wdq], name=wdq, axis=1)
            )
        y = self.op("MatMul", x_dq, wdq)
        return self.qdq(y, out_lo, out_hi, tag=f"qout_{len(self.nodes)}")

    def rms_norm(self, x: str, weight_key: str) -> str:
        """FP16-safe Qwen3 RMSNorm (no +1.0 offset; pre-scaled so ReduceMean sum <= 32768)."""
        op = self.op
        if self.quant is not None:
            # Opset 21 takes axes as an int64 input tensor for ReduceMax / ReduceMean.
            axes = np.array([-1], np.int64)
            rmax = op("ReduceMax", op("Abs", x), axes, keepdims=1)
        else:
            rmax = op("ReduceMax", op("Abs", x), axes=[-1], keepdims=1)
        scale = op("Max", op("Mul", rmax, 0.25), 1.0 / 64.0)
        u = op("Div", x, scale)
        if self.quant is not None:
            power = op("ReduceMean", op("Mul", u, u), np.array([-1], np.int64), keepdims=1)
        else:
            power = op("ReduceMean", op("Mul", u, u), axes=[-1], keepdims=1)
        eps_scaled = op("Div", 0.001, scale)
        y = op("Div", u, op("Sqrt", op("Add", power, op("Mul", eps_scaled, eps_scaled))))
        return op("Mul", y, self.npz[weight_key + ".weight"].astype(np.float32))

    def silu(self, x: str) -> str:
        return self.op("Mul", x, self.op("Sigmoid", x))

    def apply_rope(self, x: str, cos: str, sin: str) -> str:
        # x: [H, n, 256], cos/sin: [1, n, 128]
        x1 = self.cut(x, 2, 0, DSPARK_ROPE_HALF)
        x2 = self.cut(x, 2, DSPARK_ROPE_HALF, DSPARK_HEAD_DIM)
        y1 = self.op("Sub", self.op("Mul", x1, cos), self.op("Mul", x2, sin))
        y2 = self.op("Add", self.op("Mul", x2, cos), self.op("Mul", x1, sin))
        return self.op("Concat", y1, y2, axis=2)

    def build_append(self, n: int, path: Path) -> None:
        """Build dspark_append(n): taps_in[n,10240] FP16 + rope_in[n,256] FP32 -> k_new, v_new FP16."""
        taps_f32 = self.op("Cast", "taps_in", to=TensorProto.FLOAT)
        h_feat = self.rms_norm(self.linear(taps_f32, "fc"), "hidden_norm")
        cos = self.op("Reshape", self.cut("rope_in", 1, 0, DSPARK_ROPE_HALF), [1, n, DSPARK_ROPE_HALF])
        sin = self.op("Reshape", self.cut("rope_in", 1, DSPARK_ROPE_HALF, DSPARK_HEAD_DIM), [1, n, DSPARK_ROPE_HALF])

        ks, vs = [], []
        for i in range(DSPARK_LAYERS):
            p = f"layers.{i}."
            # DSpark update_ctx projects fused_target directly (NO input_layernorm!).
            k = self.op("Reshape", self.linear(h_feat, p + "self_attn.k_proj"), [n, DSPARK_KV_HEADS, DSPARK_HEAD_DIM])
            k = self.rms_norm(k, p + "self_attn.k_norm")
            k = self.apply_rope(self.transpose(k, 1, 0, 2), cos, sin)
            v = self.transpose(
                self.op("Reshape", self.linear(h_feat, p + "self_attn.v_proj"), [n, DSPARK_KV_HEADS, DSPARK_HEAD_DIM]),
                1, 0, 2,
            )
            ks.append(self.op("Reshape", k, [1, DSPARK_KV_HEADS, n, DSPARK_HEAD_DIM]))
            vs.append(self.op("Reshape", v, [1, DSPARK_KV_HEADS, n, DSPARK_HEAD_DIM]))

        k_all = self.op("Cast", self.op("Concat", *ks, axis=0), to=TensorProto.FLOAT16)
        v_all = self.op("Cast", self.op("Concat", *vs, axis=0), to=TensorProto.FLOAT16)
        self.op("Identity", k_all)
        self.nodes[-1].output[0] = "k_new"
        self.op("Identity", v_all)
        self.nodes[-1].output[0] = "v_new"

        inputs = [
            h.make_tensor_value_info("taps_in", TensorProto.FLOAT16, [n, 5 * DSPARK_WIDTH]),
            h.make_tensor_value_info("rope_in", TensorProto.FLOAT, [n, DSPARK_HEAD_DIM]),
        ]
        outputs = [
            h.make_tensor_value_info("k_new", TensorProto.FLOAT16, [DSPARK_LAYERS, DSPARK_KV_HEADS, n, DSPARK_HEAD_DIM]),
            h.make_tensor_value_info("v_new", TensorProto.FLOAT16, [DSPARK_LAYERS, DSPARK_KV_HEADS, n, DSPARK_HEAD_DIM]),
        ]
        self._save(f"dspark_append_n{n}", inputs, outputs, path)

    def build_draft(self, capacity: int, path: Path, n: int = DSPARK_BLOCK_SIZE) -> None:
        """Build dspark_draft(n=8): 5 Qwen3 layers with full bidirectional block attention over [ctx, block]."""
        ctrl_w = dspark_ctrl_width(capacity, n)
        cos = self.op("Reshape", self.cut("ctrl_in", 1, 0, DSPARK_ROPE_HALF), [1, n, DSPARK_ROPE_HALF])
        sin = self.op("Reshape", self.cut("ctrl_in", 1, DSPARK_ROPE_HALF, DSPARK_HEAD_DIM), [1, n, DSPARK_ROPE_HALF])
        mask = self.op("Reshape", self.cut("ctrl_in", 1, 256, 256 + capacity + n), [1, 1, n, capacity + n])

        k_hist_f32 = self.op("Cast", "k_in", to=TensorProto.FLOAT)
        v_hist_f32 = self.op("Cast", "v_in", to=TensorProto.FLOAT)
        # DSpark backbone feeds raw embed(block) directly into layers[0] (NO hidden_norm!).
        x = "hidden_in"

        for i in range(DSPARK_LAYERS):
            p = f"layers.{i}."
            xn = self.rms_norm(x, p + "input_layernorm")
            q = self.op("Reshape", self.linear(xn, p + "self_attn.q_proj"), [n, DSPARK_Q_HEADS, DSPARK_HEAD_DIM])
            q = self.rms_norm(q, p + "self_attn.q_norm")
            q = self.apply_rope(self.transpose(q, 1, 0, 2), cos, sin)

            k = self.op("Reshape", self.linear(xn, p + "self_attn.k_proj"), [n, DSPARK_KV_HEADS, DSPARK_HEAD_DIM])
            k = self.rms_norm(k, p + "self_attn.k_norm")
            k = self.apply_rope(self.transpose(k, 1, 0, 2), cos, sin)
            v = self.transpose(
                self.op("Reshape", self.linear(xn, p + "self_attn.v_proj"), [n, DSPARK_KV_HEADS, DSPARK_HEAD_DIM]),
                1, 0, 2,
            )

            k_hi = self.op("Reshape", self.cut(k_hist_f32, 0, i, i + 1), [DSPARK_KV_HEADS, capacity, DSPARK_HEAD_DIM])
            v_hi = self.op("Reshape", self.cut(v_hist_f32, 0, i, i + 1), [DSPARK_KV_HEADS, capacity, DSPARK_HEAD_DIM])
            k_all = self.op("Concat", k_hi, k, axis=1)  # [2, cap+n, 256]
            v_all = self.op("Concat", v_hi, v, axis=1)

            # GQA 8Q / 2KV = 4 queries per KV head
            q_g = self.op("Reshape", q, [DSPARK_KV_HEADS, 4 * n, DSPARK_HEAD_DIM])
            scores = self.op(
                "Mul",
                self.op("MatMul", q_g, self.transpose(k_all, 0, 2, 1)),
                float(DSPARK_HEAD_DIM**-0.5),
            )  # [2, 4*n, cap+n]
            scores_4d = self.op("Reshape", scores, [DSPARK_KV_HEADS, 4, n, capacity + n])
            probs_4d = self.op("Softmax", self.op("Add", scores_4d, mask), axis=-1)
            probs = self.op("Reshape", probs_4d, [DSPARK_KV_HEADS, 4 * n, capacity + n])
            ctx = self.op("MatMul", probs, v_all)  # [2, 4*n, 256]
            ctx = self.transpose(self.op("Reshape", ctx, [DSPARK_Q_HEADS, n, DSPARK_HEAD_DIM]), 1, 0, 2)
            ctx_flat = self.op("Reshape", ctx, [n, DSPARK_WIDTH])
            x = self.op("Add", x, self.linear(ctx_flat, p + "self_attn.o_proj"))

            xn2 = self.rms_norm(x, p + "post_attention_layernorm")
            mlp = self.op("Mul", self.silu(self.linear(xn2, p + "mlp.gate_proj")), self.linear(xn2, p + "mlp.up_proj"))
            x = self.op("Add", x, self.linear(mlp, p + "mlp.down_proj"))

        out = self.rms_norm(x, "norm")
        self.op("Identity", out)
        self.nodes[-1].output[0] = "hidden_out"

        inputs = [
            h.make_tensor_value_info("hidden_in", TensorProto.FLOAT, [n, DSPARK_WIDTH]),
            h.make_tensor_value_info("ctrl_in", TensorProto.FLOAT, [n, ctrl_w]),
            h.make_tensor_value_info("k_in", TensorProto.FLOAT16, [DSPARK_LAYERS, DSPARK_KV_HEADS, capacity, DSPARK_HEAD_DIM]),
            h.make_tensor_value_info("v_in", TensorProto.FLOAT16, [DSPARK_LAYERS, DSPARK_KV_HEADS, capacity, DSPARK_HEAD_DIM]),
        ]
        outputs = [
            h.make_tensor_value_info("hidden_out", TensorProto.FLOAT, [n, DSPARK_WIDTH]),
        ]
        self._save(f"dspark_draft_n{n}", inputs, outputs, path)

    def _save(self, name: str, inputs, outputs, path: Path) -> None:
        graph = h.make_graph(self.nodes, name, inputs, outputs, list(self.params.values()))
        opsets = (
            [h.make_opsetid("", 21), h.make_opsetid("com.microsoft", 1)]
            if self.quant is not None
            else [h.make_opsetid("", 17)]
        )
        model = h.make_model(graph, opset_imports=opsets, ir_version=10)
        path.parent.mkdir(parents=True, exist_ok=True)
        if self.quant is None:
            onnx.checker.check_model(model, full_check=True)
        onnx.save(model, path)


def pack_markov_bin(npz: dict[str, np.ndarray], out_path: Path) -> None:
    """Pack music-sliced FP16 markov_w1/markov_w2 [32768, 256] for ARM64 NEON CPU bias."""
    off = DSPARK_MUSIC_OFFSET - DSPARK_LIMIT_OFFSET
    w1 = npz["markov_head.markov_w1.weight"]
    w2 = npz["markov_head.markov_w2.weight"]
    if w1.shape[0] == 280845:
        w1 = w1[DSPARK_MUSIC_OFFSET : DSPARK_MUSIC_OFFSET + DSPARK_MUSIC_VOCAB]
        w2 = w2[DSPARK_MUSIC_OFFSET : DSPARK_MUSIC_OFFSET + DSPARK_MUSIC_VOCAB]
    else:
        w1 = w1[off : off + DSPARK_MUSIC_VOCAB]
        w2 = w2[off : off + DSPARK_MUSIC_VOCAB]
    assert w1.shape == (DSPARK_MUSIC_VOCAB, 256) and w2.shape == (DSPARK_MUSIC_VOCAB, 256)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(b"ACMK0001")
        f.write(struct.pack("<II", DSPARK_MUSIC_VOCAB, 256))
        f.write(np.ascontiguousarray(w1.astype(np.float16)).tobytes())
        f.write(np.ascontiguousarray(w2.astype(np.float16)).tobytes())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", type=Path, required=True, help="dspark_slim.npz")
    ap.add_argument("--ref-dir", type=Path, required=True, help="ref dir with lm.{2,7,24,27,30}")
    ap.add_argument("--music-emb", type=Path, required=True, help="FP32 music_emb [32768, 2048]")
    ap.add_argument("--music-ids", type=Path, required=True, help="real depth=2 music token ids")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--capacity", type=int, default=1104)
    ap.add_argument("--quant", default="w4a16", choices=["w4a16", "w8a16", "none"])
    args = ap.parse_args()

    npz = dict(np.load(args.weights))
    taps = np.concatenate(
        [np.fromfile(args.ref_dir / fn, "<f4").reshape(-1, DSPARK_WIDTH) for fn in ("lm.2", "lm.7", "lm.24", "lm.27", "lm.30")],
        axis=-1,
    )
    emb = np.memmap(args.music_emb, dtype=np.float32, mode="r", shape=(DSPARK_MUSIC_VOCAB, DSPARK_WIDTH))
    ids = [int(t) for t in args.music_ids.read_text().split() if t.strip()][:8]
    anchor_embs = np.array([emb[i] for i in ids], dtype=np.float32)
    mask_emb = np.array(emb[0], dtype=np.float32)

    calib = calibrate_dspark(npz, taps, anchor_embs, mask_emb)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "dspark_calib.json").write_text(json.dumps(calib, indent=2) + "\n")
    quant = None if args.quant == "none" else args.quant

    DSparkGraph(npz, quant=quant, calib=calib).build_append(16, args.out_dir / "dspark_append.pf16.onnx")
    DSparkGraph(npz, quant=quant, calib=calib).build_append(9, args.out_dir / "dspark_append.onnx")
    DSparkGraph(npz, quant=quant, calib=calib).build_draft(args.capacity, args.out_dir / "dspark_draft.onnx")
    pack_markov_bin(npz, args.out_dir / "dspark_markov.bin")
    print(f"Exported DSpark ({args.quant}, cap={args.capacity}) to {args.out_dir}")


if __name__ == "__main__":
    main()
