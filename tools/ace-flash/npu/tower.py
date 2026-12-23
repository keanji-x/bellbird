"""Fixed-shape ACE Flash transformer export for Hexagon HTP."""

import argparse
import json
import sys
from pathlib import Path

import gguf
import numpy as np
import onnx
from extract import WeightsOnly
from onnx import TensorProto, numpy_helper
from onnx import helper as h

_EXPORT_DIR = str(Path(__file__).resolve().parents[2] / "qnn-locdit-export")
if _EXPORT_DIR not in sys.path:
    sys.path.insert(0, _EXPORT_DIR)
from export_common import make_int4_initializer
from htp_ops import (
    compute_act_qparams_from_range,
    quantize_weight_int4_block32,
    quantize_weight_per_channel,
)

PREFIX = {
    "dit": "dit/model.transformer",
    "lm": "lm/model.language_model",
    "lyrics": "dit/lyrics_encoder",
    "prompt": "dit/prompt_encoder",
}


def tensors(path):
    reader = WeightsOnly(path)
    return dict(
        zip(
            reader.fields["audiocpp.tensor_names"].contents(),
            reader.tensors,
            strict=True,
        )
    )


class Graph:
    def __init__(
        self,
        weights,
        tower,
        n,
        frames=128,
        quant=None,
        calib=None,
        record_io=False,
        chunk_size=64,
        masked=False,
        shift_conv: bool | None = None,
    ):
        if masked and tower != "dit":
            raise ValueError(f"masked=True is only valid for tower='dit', got tower={tower!r}")
        if shift_conv and tower != "dit":
            raise ValueError(f"shift_conv=True is only valid for tower='dit', got tower={tower!r}")
        self.weights = weights
        self.tower = tower
        self.width = 2048 if tower in ("dit", "lm") else 1024
        self.n, self.frames = n, frames
        self.quant = quant  # None | "w4a16" | "w8a16" | "w8a8"
        self.calib = calib or {}
        self.record_io = record_io
        self.recorded = {}  # key -> tensor_name
        self.chunk_size = chunk_size
        self.masked = bool(masked)
        # Default to 6x1024 2D causal shift on DiT (eliminates QNN HTP Conv(group=6144)
        # VTCM thrashing); keep original Conv on LM stateful shards.
        self.shift_conv = (tower == "dit") if shift_conv is None else bool(shift_conv)
        self.nodes = []
        self.params = {}
        self.prefix = ""

    def c(self, x, name=None):
        if isinstance(x, str):
            return x
        if name is None:
            name = "const_" + str(len(self.params))
        if name not in self.params:
            value = np.asarray(x)
            if value.dtype in (np.int8, np.uint8, np.uint16, np.int16):
                pass
            else:
                value = value.astype(
                    np.int64 if value.dtype.kind in "iu" else np.float32, copy=False
                )
            self.params[name] = numpy_helper.from_array(value, name)
        return name

    def op(self, kind, *args, **kw):
        out = f"{kind}_{len(self.nodes)}"
        if self.quant is not None and kind in ("ReduceMax", "ReduceMean", "ReduceSum") and "axes" in kw:
            axes = np.array(kw.pop("axes"), dtype=np.int64)
            args = (*args, axes)
        self.nodes.append(
            h.make_node(kind, [self.c(x) for x in args], [out], name=out, **kw)
        )
        return out

    def qdq(self, x, rmin, rmax, dtype_act="uint16", tag="q"):
        scale, zp = compute_act_qparams_from_range(rmin, rmax, dtype_act=dtype_act)
        idx = len(self.nodes)
        sn = self.c(np.array(scale, dtype=np.float32), f"{tag}_s_{idx}")
        zn = self.c(np.array(zp, dtype=np.asarray(zp).dtype), f"{tag}_z_{idx}")
        domain = "com.microsoft" if dtype_act == "uint16" else ""
        q = f"{tag}_q_{idx}"
        dq = f"{tag}_dq_{idx}"
        self.nodes.append(h.make_node("QuantizeLinear", [x, sn, zn], [q], name=q, domain=domain))
        self.nodes.append(h.make_node("DequantizeLinear", [q, sn, zn], [dq], name=dq, domain=domain))
        return dq

    def get(self, name):
        t = self.weights[self.prefix + name]
        return gguf.dequantize(t.data, t.tensor_type).astype(np.float32, copy=False)

    def _quant_linear(self, x, w_nk, key, bias=None):
        """Emit native Hexagon HTP W4A16 / W8A16 / W8A8 quantized MatMul."""
        # Keep tiny projections (e.g. GDN in_proj_a/b [16, 2048]) in FP16 for precision.
        n_out, k_in = w_nk.shape
        if self.quant is None or k_in < 128 or n_out < 128 or (self.quant == "w4a16" and k_in % 32 != 0):
            y = self.op("MatMul", x, self.c(w_nk.T, key + ".weight"))
            if bias is not None:
                y = self.op("Add", y, bias)
            return y

        dtype_act = "uint8" if self.quant == "w8a8" else "uint16"
        in_lo, in_hi = self.calib.get(key + ".in", (-16.0, 16.0))
        out_lo, out_hi = self.calib.get(key + ".out", (-32.0, 32.0))
        x_dq = self.qdq(x, in_lo, in_hi, dtype_act=dtype_act, tag=f"qin_{len(self.nodes)}")

        wn = key + ".w_q"
        ws = key + ".w_s"
        wz = key + ".w_z"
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
        if bias is not None:
            y = self.op("Add", y, bias)
        return self.qdq(y, out_lo, out_hi, dtype_act=dtype_act, tag=f"qout_{len(self.nodes)}")

    def project(self, x, name):
        key = self.prefix + name
        w = self.get(name + ".weight")
        bias = self.get(name + ".bias") if (key + ".bias") in self.weights else None
        if self.record_io:
            self.recorded[key + ".in"] = x
        y = self._quant_linear(x, w, key, bias=bias)
        if self.record_io:
            self.recorded[key + ".out"] = y
        return y

    def norm(self, x, weight=None, plus=True, gain=1.0):
        op = self.op
        # Pre-scale by max(|x|) / 4 so max((x/scale)^2) <= 16 and the internal
        # FP16 sum over D <= 2048 inside HTP ReduceMean is strictly <= 32768 < 65504.
        scale = op(
            "Max",
            op("Mul", op("ReduceMax", op("Abs", x), axes=[-1], keepdims=1), 1 / 4.0),
            1 / 64.0,
        )
        x = op("Div", x, scale)
        power = op("ReduceMean", op("Mul", x, x), axes=[-1], keepdims=1)
        y = op(
            "Div",
            x,
            op(
                "Sqrt",
                op(
                    "Add",
                    power,
                    op(
                        "Mul",
                        op("Div", 0.001 * gain, scale),
                        op("Div", 0.001 * gain, scale),
                    ),
                ),
            ),
        )
        if weight:
            y = op("Mul", y, self.get(weight + ".weight") + float(plus))
        return y

    def silu(self, x):
        return self.op("Mul", x, self.op("Sigmoid", x))

    def cut(self, x, axis, start, end):
        return self.op("Slice", x, [start], [end], [axis])

    def transpose(self, x, *axes):
        return self.op("Transpose", x, perm=axes)

    def conv_window(self, projected):
        return projected, [3, 0, 0, 0], self.n

    def gdn(self, x, reverse):
        # Closed finite expansion of the strictly lower-triangular delta update.
        op, n = self.op, self.n
        a = "linear_attn."
        heads, d = 16, 128
        m = "valid_mask" if self.masked else None
        if reverse:
            x = op("Gather", x, np.arange(n)[::-1], axis=0)
            if m is not None:
                m = op("Gather", m, np.arange(n)[::-1], axis=0)
        mixed = self.project(x, a + "in_proj_qkv")
        if m is not None:
            mixed = op("Mul", mixed, m)
        mixed, pads, length = self.conv_window(mixed)
        if self.shift_conv and pads == [3, 0, 0, 0] and length == n:
            # Exact causal depthwise conv1d(kernel=4) on [n, 6144] without Conv/Transpose.
            # Channel-tiling (6x1024) + Concat -> single SiLU bounds peak VTCM footprint.
            w_conv = self.get(a + "conv1d.weight").reshape(6144, 4).astype(np.float32)
            tile = 1024
            tiles = []
            for s in range(0, 6144, tile):
                xc = self.cut(mixed, 1, s, s + tile)
                xp = op("Pad", xc, np.array([3, 0, 0, 0], dtype=np.int64))
                acc = op(
                    "Mul",
                    self.cut(xp, 0, 0, n),
                    w_conv[s : s + tile, 0].reshape(1, tile),
                )
                for t in range(1, 4):
                    acc = op(
                        "Add",
                        acc,
                        op(
                            "Mul",
                            self.cut(xp, 0, t, t + n),
                            w_conv[s : s + tile, t].reshape(1, tile),
                        ),
                    )
                tiles.append(acc)
            mixed = self.silu(op("Concat", *tiles, axis=1))
        else:
            kernel = self.get(a + "conv1d.weight").reshape(6144, 1, 4, 1)
            mixed = self.transpose(op("Reshape", mixed, [1, length, 1, 6144]), 0, 3, 1, 2)
            mixed = op("Conv", mixed, kernel, pads=pads, group=6144)
            mixed = self.silu(op("Reshape", self.transpose(mixed, 0, 2, 3, 1), [n, 6144]))

        def split(i):
            part = self.cut(mixed, 1, i * 2048, (i + 1) * 2048)
            return self.transpose(op("Reshape", part, [n, heads, d]), 1, 0, 2)

        def unit(y):
            power = op("ReduceSum", op("Mul", y, y), [-1], keepdims=1)
            return op("Div", y, op("Sqrt", op("Max", power, 0.0001)))

        q0, k, v = [split(i) for i in range(3)]
        q, k = unit(q0), unit(k)
        b = op("Sigmoid", self.project(x, a + "in_proj_b"))
        b = op("Reshape", self.transpose(b, 1, 0), [heads, n, 1])
        rate = op("Add", self.project(x, a + "in_proj_a"), self.get(a + "dt_bias"))
        softplus = op(
            "Add",
            op("Relu", rate),
            op(
                "Log",
                op("Add", 1.0, op("Exp", op("Max", op("Neg", op("Abs", rate)), -14.0))),
            ),
        )
        rate = op("Mul", softplus, -np.exp(self.get(a + "A_log")))
        if m is not None:
            m_h = op("Reshape", m, [1, n, 1])
            b = op("Mul", b, m_h)
            rate = op("Mul", rate, m)
        out = self.recurrence(q, k, v, b, rate)
        out = self.norm(self.transpose(out, 1, 0, 2), a + "norm", plus=False)
        z = self.silu(self.project(x, a + "in_proj_z"))
        out = self.project(op("Mul", op("Reshape", out, [n, 2048]), z), a + "out_proj")
        if reverse:
            out = op("Gather", out, np.arange(n)[::-1], axis=0)
            q0 = op("Gather", q0, np.arange(n)[::-1], axis=1)
        if self.masked:
            out = op("Mul", out, "valid_mask")
        return out, q0

    def delta_block(self, q, k, v, b, rate, state, m, heads=16, trace_out=None):
        """Causal delta recurrence over a chunk of length m <= chunk_size.

        Rates are clamped via `exp(max(min(x, 0.0), -14.0))` for FP16 safety, which
        introduces ~1e-6 floor tolerance across WY chunk boundaries when cumulative
        decay drops below `exp(-14)` (not bit-identical across chunk splits).
        """
        op = self.op
        if m == 1:
            decay = op("Reshape", op("Exp", op("Max", op("Min", rate, 0.0), -14.0)), [heads, 1, 1])
            if state is None:
                diff = op("Mul", b, v)
                new = op("Mul", self.transpose(k, 0, 2, 1), diff)
            else:
                old = op("Mul", state, decay)
                diff = op("Mul", b, op("Sub", v, op("MatMul", k, old)))
                new = op("Add", old, op("Mul", self.transpose(k, 0, 2, 1), diff))
            return op("Mul", op("MatMul", q, new), float(128**-0.5)), new

        lower = np.tril(np.ones((m, m), dtype=np.float32))
        prefix = self.transpose(op("MatMul", lower, rate), 1, 0)
        prefix = op("Reshape", prefix, [heads, m, 1])

        def exp(x):
            return op("Exp", op("Max", op("Min", x, 0.0), -14.0))

        damping = exp(prefix)
        gaps = exp(op("Sub", prefix, self.transpose(prefix, 0, 2, 1)))
        weights = op("Mul", gaps, lower)
        kt = self.transpose(k, 0, 2, 1)
        if state is None:
            rhs = op("Mul", b, v)
        else:
            rhs = op("Mul", b, op("Sub", v, op("Mul", damping, op("MatMul", k, state))))

        coeff = op("Mul", op("Mul", op("MatMul", k, kt), gaps), -np.tril(lower, -1))
        coeff = op("Mul", coeff, b)
        rows, cols = np.indices((m, m))
        inverse = op(
            "Add",
            op("Mul", coeff, np.tril(lower, -1) * (rows // 2 == cols // 2)),
            np.eye(m, dtype=np.float32),
        )
        for level in range(1, (m - 1).bit_length()):
            half = 2**level
            cross = (rows // (2 * half) == cols // (2 * half)) & (
                rows // half > cols // half
            )
            cross_coeff = op("Mul", coeff, cross.astype(np.float32))
            inverse = op(
                "Add",
                inverse,
                op("MatMul", op("MatMul", inverse, cross_coeff), inverse),
            )
        updates = op("MatMul", inverse, rhs)
        if trace_out is not None:
            # Record exact WY rollback factors for prefix lengths 1..(m-1):
            #   S(p) = S(0) * damping[:, p-1] + (k[:, :p]^T * weights[:, p-1, :p]) @ updates[:, :p]
            trace_out.append((k, updates, damping, weights))
        att = op("Mul", op("MatMul", q, kt), weights)
        if state is None:
            out = op("MatMul", att, updates)
        else:
            out = op("Add", op("Mul", damping, op("MatMul", q, state)), op("MatMul", att, updates))
        last = self.cut(weights, 1, m - 1, m)
        if state is None:
            final = op("MatMul", op("Mul", kt, last), updates)
        else:
            final = op(
                "Add",
                op("Mul", state, self.cut(damping, 1, m - 1, m)),
                op("MatMul", op("Mul", kt, last), updates),
            )
        return op("Mul", out, float(128**-0.5)), final

    def recurrence(self, q, k, v, b, rate, heads=16):
        """Chunked WY Gated DeltaNet: O(N * C^2 + N * d^2) with VTCM-resident state."""
        n, cs = self.n, self.chunk_size
        if n <= cs:
            out, _ = self.delta_block(q, k, v, b, rate, None, n, heads=heads)
            return out
        chunks = []
        state = None
        for start in range(0, n, cs):
            end = min(start + cs, n)
            m = end - start
            out_c, state = self.delta_block(
                self.cut(q, 1, start, end),
                self.cut(k, 1, start, end),
                self.cut(v, 1, start, end),
                self.cut(b, 1, start, end),
                self.cut(rate, 0, start, end),
                state,
                m,
                heads=heads,
            )
            chunks.append(out_c)
        return self.op("Concat", *chunks, axis=1)

    def attend(self, q, k, v, d, causal=False, mask_keys=False):
        logits = self.op(
            "Mul", self.op("MatMul", q, self.transpose(k, 0, 2, 1)), d**-0.5
        )
        if mask_keys:
            key_mask = self.op(
                "Reshape",
                self.op("Mul", self.op("Sub", "valid_mask", 1.0), 10000.0),
                [1, 1, self.n],
            )
            logits = self.op("Add", logits, key_mask)
        if causal:
            logits = self.op(
                "Add",
                logits,
                np.triu(np.full((self.n, self.n), -10000.0, np.float32), 1),
            )
        return self.op("MatMul", self.op("Softmax", logits, axis=-1), v)

    def rotary_factors(self):
        angles = np.outer(np.arange(self.n), 1e7 ** (-np.arange(32) / 32.0))
        return np.cos(angles), np.sin(angles)

    def kv_window(self, k, v):
        return k, v

    def attention(self, x):
        op, n = self.op, self.n
        a = "self_attn."

        def split(y, heads, dim):
            return self.transpose(op("Reshape", y, [n, heads, dim]), 1, 0, 2)

        def rotary(y):
            c, s = self.rotary_factors()
            l, r = self.cut(y, 2, 0, 32), self.cut(y, 2, 32, 64)
            return op(
                "Concat",
                op("Sub", op("Mul", l, c), op("Mul", r, s)),
                op("Add", op("Mul", r, c), op("Mul", l, s)),
                self.cut(y, 2, 64, 256),
                axis=2,
            )

        # Slice q and gate before transposing [n, 8, 512] -> [8, n, 256] so QNN EP
        # never emits an unsupported 3D UINT16 Transpose+StridedSlice (error 3110).
        qg = op("Reshape", self.project(x, a + "q_proj"), [n, 8, 512])
        q_raw = self.transpose(self.cut(qg, 2, 0, 256), 1, 0, 2)
        gate = self.transpose(self.cut(qg, 2, 256, 512), 1, 0, 2)
        q = rotary(self.norm(q_raw, a + "q_norm"))
        k = rotary(
            self.norm(split(self.project(x, a + "k_proj"), 2, 256), a + "k_norm")
        )
        v = split(self.project(x, a + "v_proj"), 2, 256)
        k, v = self.kv_window(k, v)
        indices = np.repeat(np.arange(2), 4)
        k, v = [op("Gather", y, indices, axis=0) for y in (k, v)]
        if self.masked:
            y = self.attend(q, k, v, 256, False, mask_keys=True)
        else:
            y = self.attend(q, k, v, 256, self.tower != "dit")
        y = op("Mul", y, op("Sigmoid", gate))
        out = self.project(
            op("Reshape", self.transpose(y, 1, 0, 2), [n, 2048]), a + "o_proj"
        )
        if self.masked:
            out = op("Mul", out, "valid_mask")
        return out, q

    def refine(self, x, q, i):
        if not (0 < self.frames <= self.n):
            raise ValueError(f"frames must satisfy 0 < frames <= n (got frames={self.frames}, n={self.n})")
        op = self.op
        heads = 8 if i % 4 == 3 else 16
        d = 2048 // heads
        offset = self.n - self.frames
        k, v = [
            self.get("refiner_" + name).reshape(16, heads, d).transpose(1, 0, 2)
            for name in ("key", "value")
        ]
        # Apply refiner attention across all n rows and zero-mask the prefix [0..offset)
        # instead of Slice + Concat(axis=0), avoiding a QNN HTP silent row-permutation
        # bug on 2D axis-0 Concat at long sequences (e.g. [240, 2048] + [768, 2048]).
        if self.masked and i % 4 == 3 and offset > 0:
            # Remove the +pad_left RoPE shift before attending to unrotated refiner keys.
            m_pre = self.cut("valid_mask", 0, 0, offset)
            if offset > 1:
                m_prev = op("Pad", self.cut(m_pre, 0, 0, offset - 1), np.array([1, 0, 0, 0], dtype=np.int64))
                is_first = self.transpose(op("Mul", m_pre, op("Sub", 1.0, m_prev)), 1, 0)
            else:
                is_first = self.transpose(m_pre, 1, 0)
            neg_angles = np.outer(-np.arange(offset, dtype=np.float32), 1e7 ** (-np.arange(32) / 32.0))
            c_neg = op("MatMul", is_first, np.cos(neg_angles).astype(np.float32))
            s_neg = op("MatMul", is_first, np.sin(neg_angles).astype(np.float32))
            l, r = self.cut(q, 2, 0, 32), self.cut(q, 2, 32, 64)
            q = op(
                "Concat",
                op("Sub", op("Mul", l, c_neg), op("Mul", r, s_neg)),
                op("Add", op("Mul", r, c_neg), op("Mul", l, s_neg)),
                self.cut(q, 2, 64, 256),
                axis=2,
            )
        update = self.attend(q, k, v, d)
        update = op("Reshape", self.transpose(update, 1, 0, 2), [self.n, 2048])
        mask = np.zeros((self.n, 1), dtype=np.float32)
        mask[offset:, 0] = 1.0
        return op("Add", x, op("Mul", op("Mul", update, self.get("refiner_scale")), mask))

    def layer(self, x, i):
        self.prefix = PREFIX[self.tower] + f".layers.{i}."
        y = self.norm(x, "input_layernorm")
        if i % 4 == 3:
            out, query = self.attention(y)
        else:
            out, query = self.gdn(y, self.tower == "dit" and i % 2 == 1)
        if i >= 18 and self.tower == "dit":
            out = self.refine(out, query, i)
        x = self.op("Add", x, out)
        y = self.norm(x, "post_attention_layernorm")
        hidden = self.op(
            "Mul",
            self.silu(self.project(y, "mlp.gate_proj")),
            self.project(y, "mlp.up_proj"),
        )
        if self.tower == "lyrics" and i == 23:
            # The last lyrics residual reaches 1.9e5. Carry it scaled into
            # final RMSNorm so the FP16 projection never materializes that peak.
            w = self.get("mlp.down_proj.weight").T / 32
            return self.op(
                "Add", self.op("Mul", x, 1 / 32.0), self.op("MatMul", hidden, w)
            )
        out = self.op("Add", x, self.project(hidden, "mlp.down_proj"))
        if self.masked:
            out = self.op("Mul", out, "valid_mask")
        return out

    def append_dit_text_proj(self, x):
        """Apply final RMSNorm + DiT projection (`prompt_proj` or `lyric_proj`) -> `[n, 2048]`."""
        if self.tower not in ("prompt", "lyrics"):
            raise ValueError(
                f"append_dit_text_proj is only valid for 'prompt'/'lyrics', got {self.tower!r}"
            )
        self.prefix = PREFIX[self.tower] + "."
        x = self.norm(x, "norm", gain=1 / 32.0 if self.tower == "lyrics" else 1.0)
        self.prefix = "dit/model."
        proj_name = "prompt_proj" if self.tower == "prompt" else "lyric_proj"
        return self.project(x, proj_name)

    def save(self, src, dst, input_shape, output_shape, path):
        inputs = [h.make_tensor_value_info(src, TensorProto.FLOAT, input_shape)]
        if self.masked:
            inputs.append(
                h.make_tensor_value_info("valid_mask", TensorProto.FLOAT, [self.n, 1])
            )
        outputs = [h.make_tensor_value_info(dst, TensorProto.FLOAT, output_shape)]
        if self.record_io:
            for key, tname in self.recorded.items():
                outputs.append(h.make_tensor_value_info(tname, TensorProto.FLOAT, None))
        graph = h.make_graph(
            self.nodes,
            path.stem,
            inputs,
            outputs,
            list(self.params.values()),
        )
        if self.quant is not None:
            opsets = [h.make_opsetid("", 21), h.make_opsetid("com.microsoft", 1)]
        else:
            opsets = [h.make_opsetid("", 17)]
        model = h.make_model(graph, opset_imports=opsets, ir_version=10)
        if not self.record_io:
            onnx.checker.check_model(model, full_check=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        onnx.save(model, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("tower", choices=PREFIX)
    parser.add_argument("n", type=int)
    parser.add_argument("start", type=int)
    parser.add_argument("end", type=int)
    parser.add_argument("output", type=Path)
    parser.add_argument("--frames", type=int, default=128)
    parser.add_argument("--quant", choices=["w4a16", "w8a16", "w8a8"], default=None)
    parser.add_argument("--calib", type=Path, default=None)
    args = parser.parse_args()
    calib = json.loads(args.calib.read_text()) if args.calib else None
    g = Graph(tensors(args.weights), args.tower, args.n, args.frames, quant=args.quant, calib=calib)
    x = "x"
    for i in range(args.start, args.end):
        x = g.layer(x, i)
    if args.end == 24 and args.tower in ("lyrics", "prompt"):
        g.prefix = PREFIX[args.tower] + "."
        x = g.norm(x, "norm", gain=1 / 32.0 if args.tower == "lyrics" else 1.0)
    dims = [g.n, g.width]
    g.save("x", x, dims, dims, args.output)


if __name__ == "__main__":
    main()
