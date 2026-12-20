"""Fixed-shape ACE Flash transformer export for the SM8750 experiment."""

import argparse
from pathlib import Path

import gguf
import numpy as np
import onnx
from extract import WeightsOnly
from onnx import TensorProto, numpy_helper
from onnx import helper as h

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
    def __init__(self, weights, tower, n, frames=128):
        self.weights = weights
        self.tower = tower
        self.width = 2048 if tower in ("dit", "lm") else 1024
        self.n, self.frames = n, frames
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
            value = value.astype(
                np.int64 if value.dtype.kind in "iu" else np.float32, copy=False
            )
            self.params[name] = numpy_helper.from_array(value, name)
        return name

    def op(self, kind, *args, **kw):
        out = f"{kind}_{len(self.nodes)}"
        self.nodes.append(
            h.make_node(kind, [self.c(x) for x in args], [out], name=out, **kw)
        )
        return out

    def get(self, name):
        t = self.weights[self.prefix + name]
        return gguf.dequantize(t.data, t.tensor_type).astype(np.float32, copy=False)

    def project(self, x, name):
        w = self.get(name + ".weight")
        y = self.op("MatMul", x, self.c(w.T, self.prefix + name + ".weight"))
        if self.prefix + name + ".bias" in self.weights:
            y = self.op("Add", y, self.get(name + ".bias"))
        return y

    def norm(self, x, weight=None, plus=True, gain=1.0):
        op = self.op
        scale = op(
            "Max",
            op("Mul", op("ReduceMax", op("Abs", x), axes=[-1], keepdims=1), 1 / 32.0),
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
        if reverse:
            x = op("Gather", x, np.arange(n)[::-1], axis=0)
        mixed = self.project(x, a + "in_proj_qkv")
        kernel = self.get(a + "conv1d.weight").reshape(6144, 1, 4, 1)
        mixed, pads, length = self.conv_window(mixed)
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
        out = self.recurrence(q, k, v, b, rate)
        out = self.norm(self.transpose(out, 1, 0, 2), a + "norm", plus=False)
        z = self.silu(self.project(x, a + "in_proj_z"))
        out = self.project(op("Mul", op("Reshape", out, [n, 2048]), z), a + "out_proj")
        if reverse:
            out = op("Gather", out, np.arange(n)[::-1], axis=0)
            q0 = op("Gather", q0, np.arange(n)[::-1], axis=1)
        return out, q0

    def recurrence(self, q, k, v, b, rate, heads=16):
        """Return the normalized-query delta recurrence, with zero initial state."""
        op, n = self.op, self.n
        lower = np.tril(np.ones((n, n), dtype=np.float32))
        sums = self.transpose(op("MatMul", lower, rate), 1, 0)
        sums = op("Reshape", sums, [heads, n, 1])
        diff = op("Sub", sums, self.transpose(sums, 0, 2, 1))
        decay = op("Mul", op("Exp", op("Max", op("Min", diff, 0.0), -14.0)), lower)
        kt = self.transpose(k, 0, 2, 1)
        coeff = op("Mul", op("Mul", op("MatMul", k, kt), decay), -np.tril(lower, -1))
        coeff = op("Mul", coeff, b)
        # Solve the causal recurrence by joining adjacent solved intervals.
        # A single global Neumann series has huge intermediate powers for
        # nearly aligned keys. Off-diagonal block substitution avoids these.
        rows, cols = np.indices((n, n))
        inverse = op(
            "Add",
            op("Mul", coeff, np.tril(lower, -1) * (rows // 2 == cols // 2)),
            np.eye(n, dtype=np.float32),
        )
        for level in range(1, (n - 1).bit_length()):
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
        rhs = op("MatMul", inverse, op("Mul", b, v))
        out = op("MatMul", op("Mul", op("MatMul", q, kt), decay), rhs)
        out = op("Mul", out, float(128**-0.5))
        return out

    def attend(self, q, k, v, d, causal=False):
        logits = self.op(
            "Mul", self.op("MatMul", q, self.transpose(k, 0, 2, 1)), d**-0.5
        )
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

        qg = split(self.project(x, a + "q_proj"), 8, 512)
        q = rotary(self.norm(self.cut(qg, 2, 0, 256), a + "q_norm"))
        gate = self.cut(qg, 2, 256, 512)
        k = rotary(
            self.norm(split(self.project(x, a + "k_proj"), 2, 256), a + "k_norm")
        )
        v = split(self.project(x, a + "v_proj"), 2, 256)
        k, v = self.kv_window(k, v)
        indices = np.repeat(np.arange(2), 4)
        k, v = [op("Gather", y, indices, axis=0) for y in (k, v)]
        y = self.attend(q, k, v, 256, self.tower != "dit")
        y = op("Mul", y, op("Sigmoid", gate))
        return self.project(
            op("Reshape", self.transpose(y, 1, 0, 2), [n, 2048]), a + "o_proj"
        ), q

    def refine(self, x, q, i):
        op = self.op
        heads = 8 if i % 4 == 3 else 16
        d = 2048 // heads
        offset = self.n - self.frames
        k, v = [
            self.get("refiner_" + name).reshape(16, heads, d).transpose(1, 0, 2)
            for name in ("key", "value")
        ]
        update = self.attend(self.cut(q, 1, offset, self.n), k, v, d)
        update = op("Reshape", self.transpose(update, 1, 0, 2), [self.frames, 2048])
        tail = op(
            "Add",
            self.cut(x, 0, offset, self.n),
            op("Mul", update, self.get("refiner_scale")),
        )
        return op("Concat", self.cut(x, 0, 0, offset), tail, axis=0)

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
        return self.op("Add", x, self.project(hidden, "mlp.down_proj"))

    def save(self, src, dst, input_shape, output_shape, path):
        graph = h.make_graph(
            self.nodes,
            path.stem,
            [h.make_tensor_value_info(src, TensorProto.FLOAT, input_shape)],
            [h.make_tensor_value_info(dst, TensorProto.FLOAT, output_shape)],
            list(self.params.values()),
        )
        model = h.make_model(
            graph, opset_imports=[h.make_opsetid("", 17)], ir_version=10
        )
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
    args = parser.parse_args()
    g = Graph(tensors(args.weights), args.tower, args.n, args.frames)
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
