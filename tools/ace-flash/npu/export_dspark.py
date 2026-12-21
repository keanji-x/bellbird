"""Export and calibrate ACE Music Flash DSpark 5-layer speculative drafter for Hexagon HTP.

Produces:
  - dspark_append.pf{P}.onnx / .onnx : lossless FP16 tap projection + 5-layer KV producer
  - dspark_draft.onnx                : quantized/FP 5-layer full-bidirectional block drafter (n=8)
  - dspark_markov.bin                : music-sliced FP16 Markov head (32768 x 256 x 2 + header)
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, numpy_helper
from onnx import helper as h

from cache_graph import DEFAULT_CAPACITY, TRACE_VERIFY_SIZES, layout

_EXPORT_DIR = str(Path(__file__).resolve().parents[2] / "qnn-locdit-export")
if _EXPORT_DIR not in sys.path:
    sys.path.insert(0, _EXPORT_DIR)
from export_common import make_int4_initializer
from htp_ops import compute_act_qparams_from_range, quantize_weight_int4_block32, quantize_weight_per_channel

DSPARK_LAYERS, DSPARK_WIDTH = 5, 2048
DSPARK_Q_HEADS, DSPARK_KV_HEADS, DSPARK_HEAD_DIM, DSPARK_ROPE_HALF = 8, 2, 256, 128
DSPARK_BLOCK_SIZE = 8
DSPARK_MUSIC_OFFSET, DSPARK_LIMIT_OFFSET, DSPARK_MUSIC_VOCAB = 248077, 248044, 32768


def dspark_ctrl_width(capacity: int, n: int = DSPARK_BLOCK_SIZE) -> int:
    """Control row width for dspark_draft: [cos(128), sin(128), mask(cap+n)], 128-aligned."""
    if capacity < 1 or n < 1:
        raise ValueError(f"capacity ({capacity}) and n ({n}) must be >= 1")
    return ((256 + capacity + n + 127) // 128) * 128


def dspark_rope_factors(start: int, n: int, theta: float = 1e7) -> tuple[np.ndarray, np.ndarray]:
    inv = 1.0 / (theta ** (np.arange(0, DSPARK_HEAD_DIM, 2, dtype=np.float64) / DSPARK_HEAD_DIM))
    ang = np.outer((start + np.arange(n)).astype(np.float64), inv)
    return np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)


def dspark_draft_ctrl(ctx: int, capacity: int, n: int = DSPARK_BLOCK_SIZE) -> np.ndarray:
    """Build [n, ctrl_w] FP32 control matrix for dspark_draft at context length ctx."""
    if not (0 <= ctx <= capacity):
        raise ValueError(f"ctx ({ctx}) must satisfy 0 <= ctx <= capacity ({capacity})")
    out = np.zeros((n, dspark_ctrl_width(capacity, n)), dtype=np.float32)
    out[:, :128], out[:, 128:256] = dspark_rope_factors(ctx, n)
    # Slots [0..ctx) and [capacity..capacity+n) (full bidirectional block) are valid (0.0).
    if ctx < capacity:
        out[:, 256 + ctx : 256 + capacity] = -10000.0
    return out


def dspark_append_rope(start: int, n: int) -> np.ndarray:
    return np.concatenate(dspark_rope_factors(start, n), axis=-1).astype(np.float32)


def _rms_np(x: np.ndarray, w: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * w


def _rope_np(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    half = x.shape[-1] // 2
    x1, x2, c, s = x[..., :half], x[..., half:], cos[:, None, :], sin[:, None, :]
    return np.concatenate([x1 * c - x2 * s, x2 * c + x1 * s], axis=-1)


def calibrate_dspark(
    npz: dict[str, np.ndarray], taps_seq: np.ndarray, anchor_embs: np.ndarray, mask_emb: np.ndarray
) -> dict[str, list[float]]:
    """Compute activation min/max calibration ranges matching mlx-dspark==0.21.3 semantics."""
    ranges: dict[str, list[float]] = {}

    def rec(key: str, arr: np.ndarray) -> None:
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Non-finite DSpark calibration activation for {key}")
        lo, hi = float(np.min(arr)), float(np.max(arr))
        ranges[key] = [min(ranges[key][0], lo), max(ranges[key][1], hi)] if key in ranges else [lo, hi]

    def lin(key: str, x: np.ndarray, w: np.ndarray) -> np.ndarray:
        rec(key + ".in", x)
        y = x @ w.T
        rec(key + ".out", y)
        return y

    w_load = lambda k: npz[k].astype(np.float32)
    hn_w, fn_w = w_load("hidden_norm.weight"), w_load("norm.weight")
    layers = [
        {
            "in_norm": w_load(f"layers.{i}.input_layernorm.weight"),
            "post_norm": w_load(f"layers.{i}.post_attention_layernorm.weight"),
            "q_norm": w_load(f"layers.{i}.self_attn.q_norm.weight"),
            "k_norm": w_load(f"layers.{i}.self_attn.k_norm.weight"),
            **{s: w_load(f"layers.{i}.{path}.weight") for s, path in [
                ("q", "self_attn.q_proj"), ("k", "self_attn.k_proj"), ("v", "self_attn.v_proj"),
                ("o", "self_attn.o_proj"), ("gate", "mlp.gate_proj"), ("up", "mlp.up_proj"), ("down", "mlp.down_proj"),
            ]},
        }
        for i in range(DSPARK_LAYERS)
    ]

    # 1. Append over real prefix taps (update_ctx does NOT apply input_layernorm to fused_target).
    n_ctx = taps_seq.shape[0]
    h_ctx = _rms_np(lin("fc", taps_seq, w_load("fc.weight")), hn_w)
    cos_ctx, sin_ctx = dspark_rope_factors(0, n_ctx)
    cache = []
    for i, L in enumerate(layers):
        p = f"layers.{i}."
        k_raw = lin(p + "self_attn.k_proj", h_ctx, L["k"])
        v_raw = lin(p + "self_attn.v_proj", h_ctx, L["v"])
        k = _rope_np(_rms_np(k_raw.reshape(n_ctx, DSPARK_KV_HEADS, DSPARK_HEAD_DIM), L["k_norm"]), cos_ctx, sin_ctx)
        cache.append((k, v_raw.reshape(n_ctx, DSPARK_KV_HEADS, DSPARK_HEAD_DIM)))

    # 2. Draft: raw embed(block) (NO hidden_norm) + full bidirectional block attention over [ctx, block(0..7)].
    bs, gqa = DSPARK_BLOCK_SIZE, DSPARK_Q_HEADS // DSPARK_KV_HEADS
    for step, a_emb in enumerate(anchor_embs):
        h_cur = np.vstack([a_emb[None, :], np.repeat(mask_emb[None, :], bs - 1, axis=0)])
        cos_d, sin_d = dspark_rope_factors(n_ctx + step, bs)
        for i, (L, (ck, cv)) in enumerate(zip(layers, cache, strict=True)):
            p = f"layers.{i}."
            xn = _rms_np(h_cur, L["in_norm"])
            q_raw = lin(p + "self_attn.q_proj", xn, L["q"])
            k_raw = lin(p + "self_attn.k_proj", xn, L["k"])
            v_raw = lin(p + "self_attn.v_proj", xn, L["v"])
            q = _rope_np(_rms_np(q_raw.reshape(bs, DSPARK_Q_HEADS, DSPARK_HEAD_DIM), L["q_norm"]), cos_d, sin_d)
            k = _rope_np(_rms_np(k_raw.reshape(bs, DSPARK_KV_HEADS, DSPARK_HEAD_DIM), L["k_norm"]), cos_d, sin_d)
            ks = np.concatenate([ck, k], axis=0)
            vs = np.concatenate([cv, v_raw.reshape(bs, DSPARK_KV_HEADS, DSPARK_HEAD_DIM)], axis=0)
            out = np.zeros((bs, DSPARK_Q_HEADS, DSPARK_HEAD_DIM), dtype=np.float32)
            for qh in range(DSPARK_Q_HEADS):
                sc = (q[:, qh, :] @ ks[:, qh // gqa, :].T) * (DSPARK_HEAD_DIM**-0.5)
                pr = np.exp(sc - sc.max(axis=-1, keepdims=True))
                out[:, qh, :] = (pr / pr.sum(axis=-1, keepdims=True)) @ vs[:, qh // gqa, :]
            h_cur = h_cur + lin(p + "self_attn.o_proj", out.reshape(bs, DSPARK_WIDTH), L["o"])
            xn2 = _rms_np(h_cur, L["post_norm"])
            g_out, u_out = lin(p + "mlp.gate_proj", xn2, L["gate"]), lin(p + "mlp.up_proj", xn2, L["up"])
            h_cur = h_cur + lin(p + "mlp.down_proj", (g_out / (1.0 + np.exp(-g_out))) * u_out, L["down"])
        _ = _rms_np(h_cur, fn_w)
    return ranges


class DSparkGraph:
    """Minimal ONNX builder for Hexagon HTP quantized/FP DSpark drafter graphs."""

    def __init__(self, npz: dict[str, np.ndarray], quant: str | None = "w4a16", calib: dict | None = None):
        self.npz, self.quant, self.calib = npz, quant, calib or {}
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
        self.nodes.append(h.make_node(kind, [x if isinstance(x, str) else self.const(x) for x in inputs], [out], name=out, **attrs))
        return out

    def cut(self, x: str, axis: int, start: int, end: int) -> str:
        return self.op("Slice", x, np.array([start], np.int64), np.array([end], np.int64), np.array([axis], np.int64))

    def transpose(self, x: str, *perm: int) -> str:
        return self.op("Transpose", x, perm=list(perm))

    def qdq(self, x: str, lo: float, hi: float, tag: str) -> str:
        scale, zp = compute_act_qparams_from_range(lo, hi, dtype_act="uint16")
        s_name, z_name = f"{tag}_s", f"{tag}_z"
        self.params[s_name] = numpy_helper.from_array(np.array(scale, dtype=np.float32), s_name)
        self.params[z_name] = numpy_helper.from_array(np.array(zp, dtype=np.asarray(zp).dtype), z_name)
        q_out, dq_out = f"{tag}_q", f"{tag}_dq"
        self.nodes.append(h.make_node("QuantizeLinear", [x, s_name, z_name], [q_out], name=q_out, domain="com.microsoft"))
        self.nodes.append(h.make_node("DequantizeLinear", [q_out, s_name, z_name], [dq_out], name=dq_out, domain="com.microsoft"))
        return dq_out

    def linear(self, x: str, key: str) -> str:
        w_nk = self.npz[key + ".weight"].astype(np.float32)
        if self.quant is None:
            return self.op("MatMul", x, w_nk.T)
        in_lo, in_hi = self.calib.get(key + ".in", [-8.0, 8.0])
        out_lo, out_hi = self.calib.get(key + ".out", [-16.0, 16.0])
        x_dq = self.qdq(x, in_lo, in_hi, tag=f"qin_{len(self.nodes)}")
        wn, ws, wz, wdq = key + ".w_q", key + ".w_s", key + ".w_z", f"wdq_{len(self.nodes)}"
        if self.quant == "w4a16":
            if wn not in self.params:
                w_q, w_s, w_z = quantize_weight_int4_block32(w_nk, block_size=32)
                self.params[wn], self.params[ws], self.params[wz] = make_int4_initializer(wn, w_q), numpy_helper.from_array(w_s, ws), make_int4_initializer(wz, w_z)
            self.nodes.append(h.make_node("DequantizeLinear", [wn, ws, wz], [wdq], name=wdq, axis=0, block_size=32))
        else:
            if wn not in self.params:
                w_q, w_s, w_z = quantize_weight_per_channel(w_nk, bits=8)
                self.params[wn], self.params[ws], self.params[wz] = numpy_helper.from_array(w_q, wn), numpy_helper.from_array(w_s, ws), numpy_helper.from_array(w_z, wz)
            self.nodes.append(h.make_node("DequantizeLinear", [wn, ws, wz], [wdq], name=wdq, axis=1))
        return self.qdq(self.op("MatMul", x_dq, wdq), out_lo, out_hi, tag=f"qout_{len(self.nodes)}")

    def rms_norm(self, x: str, weight_key: str) -> str:
        """FP16-safe Qwen3 RMSNorm (no +1.0 offset; pre-scaled so ReduceMean sum <= 32768)."""
        op = self.op
        if self.quant is not None:
            axes = np.array([-1], np.int64)
            rmax = op("ReduceMax", op("Abs", x), axes, keepdims=1)
        else:
            rmax = op("ReduceMax", op("Abs", x), axes=[-1], keepdims=1)
        scale = op("Max", op("Mul", rmax, 0.25), 1.0 / 64.0)
        u = op("Div", x, scale)
        power = op("ReduceMean", op("Mul", u, u), np.array([-1], np.int64), keepdims=1) if self.quant is not None else op("ReduceMean", op("Mul", u, u), axes=[-1], keepdims=1)
        eps_s = op("Div", 0.001, scale)
        return op("Mul", op("Div", u, op("Sqrt", op("Add", power, op("Mul", eps_s, eps_s)))), self.npz[weight_key + ".weight"].astype(np.float32))

    def silu(self, x: str) -> str:
        return self.op("Mul", x, self.op("Sigmoid", x))

    def apply_rope(self, x: str, cos: str, sin: str) -> str:
        x1, x2 = self.cut(x, 2, 0, DSPARK_ROPE_HALF), self.cut(x, 2, DSPARK_ROPE_HALF, DSPARK_HEAD_DIM)
        return self.op("Concat", self.op("Sub", self.op("Mul", x1, cos), self.op("Mul", x2, sin)), self.op("Add", self.op("Mul", x2, cos), self.op("Mul", x1, sin)), axis=2)

    def build_append(self, n: int, path: Path) -> None:
        """Build dspark_append(n): taps_in[n,10240] FP16 + rope_in[n,256] FP32 -> k_new, v_new FP16."""
        h_feat = self.rms_norm(self.linear(self.op("Cast", "taps_in", to=TensorProto.FLOAT), "fc"), "hidden_norm")
        cos = self.op("Reshape", self.cut("rope_in", 1, 0, DSPARK_ROPE_HALF), [1, n, DSPARK_ROPE_HALF])
        sin = self.op("Reshape", self.cut("rope_in", 1, DSPARK_ROPE_HALF, DSPARK_HEAD_DIM), [1, n, DSPARK_ROPE_HALF])
        ks, vs = [], []
        for i in range(DSPARK_LAYERS):
            p = f"layers.{i}."
            # DSpark update_ctx projects fused_target directly (NO input_layernorm).
            k = self.rms_norm(self.op("Reshape", self.linear(h_feat, p + "self_attn.k_proj"), [n, DSPARK_KV_HEADS, DSPARK_HEAD_DIM]), p + "self_attn.k_norm")
            k = self.apply_rope(self.transpose(k, 1, 0, 2), cos, sin)
            v = self.transpose(self.op("Reshape", self.linear(h_feat, p + "self_attn.v_proj"), [n, DSPARK_KV_HEADS, DSPARK_HEAD_DIM]), 1, 0, 2)
            ks.append(self.op("Reshape", k, [1, DSPARK_KV_HEADS, n, DSPARK_HEAD_DIM]))
            vs.append(self.op("Reshape", v, [1, DSPARK_KV_HEADS, n, DSPARK_HEAD_DIM]))
        for name, parts in (("k_new", ks), ("v_new", vs)):
            self.op("Identity", self.op("Cast", self.op("Concat", *parts, axis=0), to=TensorProto.FLOAT16))
            self.nodes[-1].output[0] = name
        kv_shape = [DSPARK_LAYERS, DSPARK_KV_HEADS, n, DSPARK_HEAD_DIM]
        self._save(
            f"dspark_append_n{n}",
            [h.make_tensor_value_info("taps_in", TensorProto.FLOAT16, [n, DSPARK_LAYERS * DSPARK_WIDTH]), h.make_tensor_value_info("rope_in", TensorProto.FLOAT, [n, DSPARK_HEAD_DIM])],
            [h.make_tensor_value_info("k_new", TensorProto.FLOAT16, kv_shape), h.make_tensor_value_info("v_new", TensorProto.FLOAT16, kv_shape)],
            path,
        )

    def build_draft(self, capacity: int, path: Path, n: int = DSPARK_BLOCK_SIZE) -> None:
        """Build dspark_draft(n): 5 Qwen3 layers with full bidirectional block attention over [ctx, block]."""
        ctrl_w = dspark_ctrl_width(capacity, n)
        cos = self.op("Reshape", self.cut("ctrl_in", 1, 0, DSPARK_ROPE_HALF), [1, n, DSPARK_ROPE_HALF])
        sin = self.op("Reshape", self.cut("ctrl_in", 1, DSPARK_ROPE_HALF, DSPARK_HEAD_DIM), [1, n, DSPARK_ROPE_HALF])
        mask = self.op("Reshape", self.cut("ctrl_in", 1, 256, 256 + capacity + n), [1, 1, n, capacity + n])
        k_hist, v_hist = self.op("Cast", "k_in", to=TensorProto.FLOAT), self.op("Cast", "v_in", to=TensorProto.FLOAT)
        # DSpark backbone feeds raw embed(block) directly into layers[0] (NO hidden_norm).
        x, q_per_kv = "hidden_in", DSPARK_Q_HEADS // DSPARK_KV_HEADS
        for i in range(DSPARK_LAYERS):
            p = f"layers.{i}."
            xn = self.rms_norm(x, p + "input_layernorm")
            q = self.apply_rope(self.transpose(self.rms_norm(self.op("Reshape", self.linear(xn, p + "self_attn.q_proj"), [n, DSPARK_Q_HEADS, DSPARK_HEAD_DIM]), p + "self_attn.q_norm"), 1, 0, 2), cos, sin)
            k = self.apply_rope(self.transpose(self.rms_norm(self.op("Reshape", self.linear(xn, p + "self_attn.k_proj"), [n, DSPARK_KV_HEADS, DSPARK_HEAD_DIM]), p + "self_attn.k_norm"), 1, 0, 2), cos, sin)
            v = self.transpose(self.op("Reshape", self.linear(xn, p + "self_attn.v_proj"), [n, DSPARK_KV_HEADS, DSPARK_HEAD_DIM]), 1, 0, 2)
            k_all = self.op("Concat", self.op("Reshape", self.cut(k_hist, 0, i, i + 1), [DSPARK_KV_HEADS, capacity, DSPARK_HEAD_DIM]), k, axis=1)
            v_all = self.op("Concat", self.op("Reshape", self.cut(v_hist, 0, i, i + 1), [DSPARK_KV_HEADS, capacity, DSPARK_HEAD_DIM]), v, axis=1)
            scores = self.op("Mul", self.op("MatMul", self.op("Reshape", q, [DSPARK_KV_HEADS, q_per_kv * n, DSPARK_HEAD_DIM]), self.transpose(k_all, 0, 2, 1)), float(DSPARK_HEAD_DIM**-0.5))
            probs = self.op("Reshape", self.op("Softmax", self.op("Add", self.op("Reshape", scores, [DSPARK_KV_HEADS, q_per_kv, n, capacity + n]), mask), axis=-1), [DSPARK_KV_HEADS, q_per_kv * n, capacity + n])
            ctx = self.transpose(self.op("Reshape", self.op("MatMul", probs, v_all), [DSPARK_Q_HEADS, n, DSPARK_HEAD_DIM]), 1, 0, 2)
            x = self.op("Add", x, self.linear(self.op("Reshape", ctx, [n, DSPARK_WIDTH]), p + "self_attn.o_proj"))
            xn2 = self.rms_norm(x, p + "post_attention_layernorm")
            x = self.op("Add", x, self.linear(self.op("Mul", self.silu(self.linear(xn2, p + "mlp.gate_proj")), self.linear(xn2, p + "mlp.up_proj")), p + "mlp.down_proj"))
        self.op("Identity", self.rms_norm(x, "norm"))
        self.nodes[-1].output[0] = "hidden_out"
        kv_shape = [DSPARK_LAYERS, DSPARK_KV_HEADS, capacity, DSPARK_HEAD_DIM]
        self._save(
            f"dspark_draft_n{n}",
            [
                h.make_tensor_value_info("hidden_in", TensorProto.FLOAT, [n, DSPARK_WIDTH]),
                h.make_tensor_value_info("ctrl_in", TensorProto.FLOAT, [n, ctrl_w]),
                h.make_tensor_value_info("k_in", TensorProto.FLOAT16, kv_shape),
                h.make_tensor_value_info("v_in", TensorProto.FLOAT16, kv_shape),
            ],
            [h.make_tensor_value_info("hidden_out", TensorProto.FLOAT, [n, DSPARK_WIDTH])],
            path,
        )

    def _save(self, name: str, inputs, outputs, path: Path) -> None:
        graph = h.make_graph(self.nodes, name, inputs, outputs, list(self.params.values()))
        opsets = [h.make_opsetid("", 21), h.make_opsetid("com.microsoft", 1)] if self.quant is not None else [h.make_opsetid("", 17)]
        model = h.make_model(graph, opset_imports=opsets, ir_version=10)
        path.parent.mkdir(parents=True, exist_ok=True)
        if self.quant is None:
            onnx.checker.check_model(model, full_check=True)
        onnx.save(model, path)


def pack_markov_bin(npz: dict[str, np.ndarray], out_path: Path) -> None:
    """Pack music-sliced FP16 markov_w1/markov_w2 [32768, 256] for ARM64 NEON CPU bias."""
    w1, w2 = npz["markov_head.markov_w1.weight"], npz["markov_head.markov_w2.weight"]
    slim_rows = 280845 - DSPARK_LIMIT_OFFSET
    if w1.ndim != 2 or w2.ndim != 2 or w1.shape != w2.shape or w1.shape[1] != DSPARK_HEAD_DIM:
        raise ValueError(f"Incompatible Markov table shapes: {w1.shape} and {w2.shape}")
    if w1.shape[0] == 280845:
        start = DSPARK_MUSIC_OFFSET
    elif w1.shape[0] == slim_rows:
        start = DSPARK_MUSIC_OFFSET - DSPARK_LIMIT_OFFSET
    else:
        raise ValueError(f"Unsupported Markov row count {w1.shape[0]}; expected 280845 or {slim_rows}")
    w1, w2 = w1[start : start + DSPARK_MUSIC_VOCAB], w2[start : start + DSPARK_MUSIC_VOCAB]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(b"ACMK0001" + struct.pack("<II", DSPARK_MUSIC_VOCAB, DSPARK_HEAD_DIM))
        f.write(np.ascontiguousarray(w1.astype(np.float16)).tobytes())
        f.write(np.ascontiguousarray(w2.astype(np.float16)).tobytes())


def load_dspark_anchors(music_emb: Path, music_ids: Path, limit: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Load validated anchor embeddings and mask embedding from FP32 music_emb."""
    expected_bytes = DSPARK_MUSIC_VOCAB * DSPARK_WIDTH * 4
    actual = music_emb.stat().st_size if music_emb.is_file() else -1
    if actual != expected_bytes:
        raise ValueError(f"Unexpected music_emb size: got {actual}, expected {expected_bytes}")
    if not music_ids.is_file():
        raise FileNotFoundError(f"Music IDs file not found: {music_ids}")
    ids = np.array([int(t) for t in music_ids.read_text().split() if t.strip()][:limit], dtype=np.int64)
    if ids.size == 0:
        raise ValueError(f"Music IDs file is empty: {music_ids}")
    lo, hi = int(ids.min()), int(ids.max())
    if lo < 0 or hi >= DSPARK_MUSIC_VOCAB:
        raise ValueError(f"Music ID out of range [0, {DSPARK_MUSIC_VOCAB}): min={lo}, max={hi}")
    emb = np.memmap(music_emb, dtype=np.float32, mode="r", shape=(DSPARK_MUSIC_VOCAB, DSPARK_WIDTH))
    return np.array([emb[i] for i in ids], dtype=np.float32), np.array(emb[0], dtype=np.float32)


def _validate_dspark_dims(capacity: int, prefill: int, verify_n: int) -> None:
    layout(capacity)
    if prefill not in (8, 16) or prefill > capacity:
        raise ValueError(f"prefill ({prefill}) must be in (8, 16) and <= capacity ({capacity})")
    if verify_n not in TRACE_VERIFY_SIZES or verify_n > capacity:
        raise ValueError(f"verify_n ({verify_n}) must be in {TRACE_VERIFY_SIZES} and <= capacity ({capacity})")


def export_dspark_bundle(
    npz: dict[str, np.ndarray], out_dir: Path, *,
    capacity: int = DEFAULT_CAPACITY, prefill: int = 16, verify_n: int = DSPARK_BLOCK_SIZE,
    draft_quant: str | None = "w4a16", calib: dict | None = None,
) -> None:
    """Export lossless FP16 append graphs (never quantized), draft graph, and Markov bin."""
    _validate_dspark_dims(capacity, prefill, verify_n)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Lossless FP16 append avoids v_cache quantization noise; only draft uses draft_quant.
    DSparkGraph(npz, quant=None, calib=None).build_append(prefill, out_dir / f"dspark_append.pf{prefill}.onnx")
    DSparkGraph(npz, quant=None, calib=None).build_append(verify_n, out_dir / "dspark_append.onnx")
    DSparkGraph(npz, quant=draft_quant, calib=calib).build_draft(capacity, out_dir / "dspark_draft.onnx", n=DSPARK_BLOCK_SIZE)
    pack_markov_bin(npz, out_dir / "dspark_markov.bin")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", type=Path, required=True, help="dspark_slim.npz")
    ap.add_argument("--ref-dir", type=Path, required=True, help="ref dir with lm.{2,7,24,27,30}")
    ap.add_argument("--music-emb", type=Path, required=True, help="FP32 music_emb [32768, 2048]")
    ap.add_argument("--music-ids", type=Path, required=True, help="real depth=2 music token ids")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--capacity", type=int, default=DEFAULT_CAPACITY)
    ap.add_argument("--prefill", type=int, default=16, choices=[8, 16])
    ap.add_argument("--verify-n", type=int, default=DSPARK_BLOCK_SIZE)
    ap.add_argument("--quant", default="w4a16", choices=["w4a16", "w8a16", "none"])
    args = ap.parse_args()
    _validate_dspark_dims(args.capacity, args.prefill, args.verify_n)

    npz = dict(np.load(args.weights))
    taps = np.concatenate([np.fromfile(args.ref_dir / fn, "<f4").reshape(-1, DSPARK_WIDTH) for fn in ("lm.2", "lm.7", "lm.24", "lm.27", "lm.30")], axis=-1)
    anchor_embs, mask_emb = load_dspark_anchors(args.music_emb, args.music_ids)
    calib = calibrate_dspark(npz, taps, anchor_embs, mask_emb)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "dspark_calib.json").write_text(json.dumps(calib, indent=2) + "\n")
    export_dspark_bundle(
        npz, args.out_dir, capacity=args.capacity, prefill=args.prefill, verify_n=args.verify_n,
        draft_quant=None if args.quant == "none" else args.quant, calib=calib,
    )
    print(f"Exported DSpark (draft={args.quant}, append=fp16, cap={args.capacity}, pf={args.prefill}, v={args.verify_n}) to {args.out_dir}")


if __name__ == "__main__":
    main()
