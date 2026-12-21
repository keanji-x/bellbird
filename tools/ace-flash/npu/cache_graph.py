"""Stateful HTP shards for eight-row prefill and single-token ACE Flash decoding."""

import argparse
import json
from pathlib import Path

import numpy as np
import onnx
from lm_graphs import export
from tower import Graph, tensors

CAPACITY = 328
# Row width 128. Three conv/GDN states followed by one grouped KV pair per 4 layers.
STATE_ROWS = 3 * (3 * 48 + 16 * 128) + 2 * CAPACITY * 4
WIDTH = 128


def layout(capacity, layers=4):
    if not 8 <= capacity <= 24576:
        raise ValueError("Unsupported LM capacity")
    if layers % 4 != 0 or layers <= 0:
        raise ValueError("layers must be a positive multiple of 4")
    groups = layers // 4
    return (capacity + 64 + 127) // 128 * 128, groups * (3 * (3 * 48 + 16 * 128) + 8 * capacity)


def controls(start, n, capacity=CAPACITY):
    """Rotary factors, then right-aligned causal bias for each incoming row."""
    if n not in (1, 8, 16) or start < 0 or start + n > capacity:
        raise ValueError("Invalid attention span")
    result = np.zeros((n, layout(capacity)[0]), np.float32)
    angles = np.outer(start + np.arange(n), 1e7 ** (-np.arange(32) / 32))
    result[:, :32], result[:, 32:64] = np.cos(angles), np.sin(angles)
    pos = np.arange(capacity)
    valid = (pos >= capacity - n - start) & (
        pos <= capacity - n + np.arange(n)[:, None]
    )
    result[:, 64 : 64 + capacity] = np.where(valid, 0.0, -10000.0)
    return result.reshape(-1, WIDTH)


class CachedGraph(Graph):
    def __init__(self, weights, n, capacity=CAPACITY, layers=4, quant=None, calib=None):
        super().__init__(weights, "lm", n, quant=quant, calib=calib)
        self.capacity = capacity
        self.shard_layers = layers
        control_width, self.state_rows = layout(capacity, layers=layers)
        self.header_rows = n * (16 + control_width // WIDTH)
        self.cursor = self.header_rows
        self.updates = []
        self.control = self.op(
            "Reshape", self.cut("x", 0, n * 16, self.header_rows), [n, control_width]
        )

    def read(self, *dims):
        rows, rem = divmod(int(np.prod(dims)), WIDTH)
        if rem:
            raise ValueError("Cache shape is not aligned")
        lo = self.cursor
        self.cursor += rows
        return self.op("Reshape", self.cut("x", 0, lo, self.cursor), list(dims))

    def write(self, value):
        self.updates.append(self.op("Reshape", value, [-1, WIDTH]))

    def conv_window(self, projected):
        window = self.op("Concat", self.read(3, 6144), projected, axis=0)
        self.write(self.cut(window, 0, self.n, self.n + 3))
        return window, [0, 0, 0, 0], self.n + 3

    def recurrence(self, q, k, v, b, rate, heads=16):
        state = self.read(heads, 128, 128)
        y, updated = self.delta(q, k, v, b, rate, state, heads)
        self.write(updated)
        return y

    def delta(self, q, k, v, b, rate, state, heads):
        return self.delta_block(q, k, v, b, rate, state, self.n, heads=heads)

    def rotary_factors(self):
        return self.cut(self.control, 1, 0, 32), self.cut(self.control, 1, 32, 64)

    def kv_window(self, k, v):
        def append(x):
            history = self.read(2, self.capacity, 256)
            y = self.op(
                "Concat", self.cut(history, 1, self.n, self.capacity), x, axis=1
            )
            self.write(y)
            return y

        return append(k), append(v)

    def attend(self, q, k, v, d, causal=False):
        if not causal:
            raise ValueError("Only causal attention is supported")
        logits = self.op(
            "Mul", self.op("MatMul", q, self.transpose(k, 0, 2, 1)), d**-0.5
        )
        biased = self.op(
            "Add", logits, self.cut(self.control, 1, 64, 64 + self.capacity)
        )
        return self.op("MatMul", self.op("Softmax", biased, axis=-1), v)

    def shard(self, index, path):
        n = self.n
        L = self.shard_layers
        x = self.op("Reshape", self.cut("x", 0, 0, n * 16), [n, 2048])
        for i in range(L * index, L * index + L):
            x = self.layer(x, i)
        expected_updates = 2 * L
        if self.cursor != self.state_rows + self.header_rows or len(self.updates) != expected_updates:
            raise ValueError("Invalid cache layout")
        y = self.op(
            "Concat", self.op("Reshape", x, [16 * n, WIDTH]), *self.updates, axis=0
        )
        self.save("x", y, [self.cursor, WIDTH], [16 * n + self.state_rows, WIDTH], path)


def controls_direct(start, n, capacity=CAPACITY):
    """Rotary factors, then direct-indexed causal bias for [k_hist(0..cap), k_new(0..n)]."""
    if n not in (1, 8, 9, 16) or start < 0 or start + n > capacity:
        raise ValueError("Invalid attention span")
    ctrl_w = layout(capacity)[0]
    if 64 + capacity + n > ctrl_w:
        ctrl_w = ((capacity + n + 64 + 127) // 128) * 128
    result = np.zeros((n, ctrl_w), np.float32)
    angles = np.outer(start + np.arange(n), 1e7 ** (-np.arange(32) / 32))
    result[:, :32], result[:, 32:64] = np.cos(angles), np.sin(angles)
    # Past KV slots [0..capacity): valid iff j < start
    if start < capacity:
        result[:, 64 + start : 64 + capacity] = -10000.0
    # Current chunk slots [capacity..capacity+n): valid iff j <= i
    for i in range(n):
        if i + 1 < n:
            result[i, 64 + capacity + i + 1 : 64 + capacity + n] = -10000.0
    return result


# Default DSpark tap layer (0-indexed physical layer) per 4-layer shard:
# depth=2 visits [1, 6, 23, 26, 29] and depth=1 visits [1, 6, 15, 18, 21] both map to:
#   music0 -> layer 1, music1 -> layer 6, music3 -> layer 15 (already hidden_out),
#   music4 -> layer 18, music5 -> layer 21.
DSPARK_SHARD_TAP_LAYER = {0: 1, 1: 6, 2: None, 3: None, 4: 18, 5: 21}


class StatefulCachedGraph(Graph):
    """Plugin-resident FP16 state + Delta-Only KV graph (2.3x less FastRPC traffic)."""

    def __init__(
        self,
        weights,
        n,
        capacity=CAPACITY,
        layers=4,
        quant=None,
        calib=None,
        tap_layer=None,
        emit_gdn_trace=False,
    ):
        super().__init__(weights, "lm", n, quant=quant, calib=calib)
        if layers != 4:
            raise ValueError("StatefulCachedGraph requires layers=4 (zero-spill V79 shard)")
        if emit_gdn_trace and n not in (8, 9):
            raise ValueError("emit_gdn_trace is defined for verify block n=8 or n=9")
        self.capacity = capacity
        # Always reserve room for max sibling chunk (16) so n=1, n=9, and n=16 share identical ctrl_width.
        self.ctrl_width = layout(capacity)[0]
        if 64 + capacity + max(n, 16) > self.ctrl_width:
            self.ctrl_width = ((capacity + max(n, 16) + 64 + 127) // 128) * 128
        self.gdn_rows = 3 * (3 * 48 + 16 * 128)  # 6576 rows x 128 = 841,728 fp16 (1.68 MB)
        self.gdn_f32 = self.op("Cast", "gdn_in", to=onnx.TensorProto.FLOAT)
        self.k_hist_f32 = self.op("Cast", "k_in", to=onnx.TensorProto.FLOAT)
        self.v_hist_f32 = self.op("Cast", "v_in", to=onnx.TensorProto.FLOAT)
        self.cursor = 0
        self.gdn_updates = []
        self.k_new_out = None
        self.v_new_out = None
        self.control = "ctrl_in"
        self.tap_layer = tap_layer
        self.emit_gdn_trace = emit_gdn_trace
        self.gdn_trace_parts = []

    def read_gdn(self, *dims):
        rows, rem = divmod(int(np.prod(dims)), WIDTH)
        if rem:
            raise ValueError("GDN state shape is not aligned")
        lo = self.cursor
        self.cursor += rows
        return self.op("Reshape", self.cut(self.gdn_f32, 0, lo, self.cursor), list(dims))

    def write_gdn(self, value):
        self.gdn_updates.append(self.op("Reshape", value, [-1, WIDTH]))

    def conv_window(self, projected):
        window = self.op("Concat", self.read_gdn(3, 6144), projected, axis=0)
        self.write_gdn(self.cut(window, 0, self.n, self.n + 3))
        if self.emit_gdn_trace:
            # First 8 projected rows (zero-slice when n==8!) allow exact conv_state rollback for m in 1..(n-1).
            p8 = projected if self.n == 8 else self.cut(projected, 0, 0, 8)
            self.gdn_trace_parts.append(self.op("Reshape", p8, [-1, WIDTH]))
        return window, [0, 0, 0, 0], self.n + 3

    def recurrence(self, q, k, v, b, rate, heads=16):
        state = self.read_gdn(heads, 128, 128)
        tr = [] if self.emit_gdn_trace else None
        y, updated = self.delta_block(q, k, v, b, rate, state, self.n, heads=heads, trace_out=tr)
        self.write_gdn(updated)
        if tr:
            k_t, u_t, d_t, w_t = tr[0]
            # Exact row counts (width=128): k=128, u=128, d=1, w=8 -> 265 rows (+ 384 conv = 649 rows/layer).
            # When n==8, all four tensors already have length 8 -> ZERO Slice nodes!
            if self.n == 8:
                self.gdn_trace_parts.append(self.op("Reshape", k_t, [-1, WIDTH]))
                self.gdn_trace_parts.append(self.op("Reshape", u_t, [-1, WIDTH]))
                self.gdn_trace_parts.append(self.op("Reshape", d_t, [-1, WIDTH]))
                self.gdn_trace_parts.append(self.op("Reshape", w_t, [-1, WIDTH]))
            else:
                self.gdn_trace_parts.append(self.op("Reshape", self.cut(k_t, 1, 0, 8), [-1, WIDTH]))
                self.gdn_trace_parts.append(self.op("Reshape", self.cut(u_t, 1, 0, 8), [-1, WIDTH]))
                self.gdn_trace_parts.append(self.op("Reshape", self.cut(d_t, 1, 0, 8), [-1, WIDTH]))
                w_sub = self.cut(self.cut(w_t, 1, 0, 8), 2, 0, 8)
                self.gdn_trace_parts.append(self.op("Reshape", w_sub, [-1, WIDTH]))
        return y

    def rotary_factors(self):
        return self.cut(self.control, 1, 0, 32), self.cut(self.control, 1, 32, 64)

    def kv_window(self, k, v):
        self.k_new_out = self.op("Cast", k, to=onnx.TensorProto.FLOAT16)
        self.v_new_out = self.op("Cast", v, to=onnx.TensorProto.FLOAT16)
        k_all = self.op("Concat", self.k_hist_f32, k, axis=1)
        v_all = self.op("Concat", self.v_hist_f32, v, axis=1)
        return k_all, v_all

    def attend(self, q, k, v, d, causal=False):
        if not causal:
            raise ValueError("Only causal attention is supported")
        logits = self.op(
            "Mul", self.op("MatMul", q, self.transpose(k, 0, 2, 1)), d**-0.5
        )
        biased = self.op(
            "Add", logits, self.cut(self.control, 1, 64, 64 + self.capacity + self.n)
        )
        return self.op("MatMul", self.op("Softmax", biased, axis=-1), v)

    def shard(self, index, path):
        n = self.n
        x = "hidden_in"
        tapped = None
        for i in range(4 * index, 4 * index + 4):
            x = self.layer(x, i)
            if self.tap_layer is not None and i == self.tap_layer:
                tapped = self.op("Cast", x, to=onnx.TensorProto.FLOAT16)
        if self.cursor != self.gdn_rows or len(self.gdn_updates) != 6 or self.k_new_out is None:
            raise ValueError("Invalid stateful cache layout")
        if self.tap_layer is not None and tapped is None:
            raise ValueError(f"tap_layer={self.tap_layer} not in shard {index}")
        gdn_out_f32 = self.op("Concat", *self.gdn_updates, axis=0)
        gdn_out = self.op("Cast", gdn_out_f32, to=onnx.TensorProto.FLOAT16)
        # Rename terminal outputs cleanly.
        hidden_out = self.op("Identity", x)
        self.nodes[-1].output[0] = "hidden_out"
        gdn_id = self.op("Identity", gdn_out)
        self.nodes[-1].output[0] = "gdn_out"
        k_id = self.op("Identity", self.k_new_out)
        self.nodes[-1].output[0] = "k_new"
        v_id = self.op("Identity", self.v_new_out)
        self.nodes[-1].output[0] = "v_new"
        _ = (hidden_out, gdn_id, k_id, v_id)

        TP = onnx.TensorProto
        inputs = [
            onnx.helper.make_tensor_value_info("hidden_in", TP.FLOAT, [n, 2048]),
            onnx.helper.make_tensor_value_info("ctrl_in", TP.FLOAT, [n, self.ctrl_width]),
            onnx.helper.make_tensor_value_info("gdn_in", TP.FLOAT16, [self.gdn_rows, WIDTH]),
            onnx.helper.make_tensor_value_info("k_in", TP.FLOAT16, [2, self.capacity, 256]),
            onnx.helper.make_tensor_value_info("v_in", TP.FLOAT16, [2, self.capacity, 256]),
        ]
        outputs = [
            onnx.helper.make_tensor_value_info("hidden_out", TP.FLOAT, [n, 2048]),
            onnx.helper.make_tensor_value_info("gdn_out", TP.FLOAT16, [self.gdn_rows, WIDTH]),
            onnx.helper.make_tensor_value_info("k_new", TP.FLOAT16, [2, n, 256]),
            onnx.helper.make_tensor_value_info("v_new", TP.FLOAT16, [2, n, 256]),
        ]
        if tapped is not None:
            tap_id = self.op("Identity", tapped)
            self.nodes[-1].output[0] = "tap_out"
            _ = tap_id
            outputs.append(onnx.helper.make_tensor_value_info("tap_out", TP.FLOAT16, [n, 2048]))
        if self.emit_gdn_trace:
            if len(self.gdn_trace_parts) != 15:
                raise ValueError(f"Expected 15 trace parts (3 GDN layers x 5), got {len(self.gdn_trace_parts)}")
            tr_cat = self.op("Concat", *self.gdn_trace_parts, axis=0)
            tr_fp16 = self.op("Cast", tr_cat, to=onnx.TensorProto.FLOAT16)
            tr_id = self.op("Identity", tr_fp16)
            self.nodes[-1].output[0] = "gdn_trace"
            _ = tr_id
            outputs.append(onnx.helper.make_tensor_value_info("gdn_trace", TP.FLOAT16, [3 * 649, WIDTH]))
        graph = onnx.helper.make_graph(
            self.nodes, f"ace_lm_stateful_{index}", inputs, outputs, list(self.params.values())
        )
        opsets = (
            [onnx.helper.make_opsetid("", 21), onnx.helper.make_opsetid("com.microsoft", 1)]
            if self.quant is not None
            else [onnx.helper.make_opsetid("", 17)]
        )
        model = onnx.helper.make_model(graph, opset_imports=opsets, ir_version=10)
        path.parent.mkdir(parents=True, exist_ok=True)
        if self.quant is None:
            onnx.checker.check_model(model, full_check=True)
        onnx.save(model, path)


def build(
    weights,
    name,
    path,
    n,
    capacity=CAPACITY,
    layers=4,
    quant=None,
    calib=None,
    stateful=False,
    tap_layer=None,
    emit_gdn_trace=False,
):
    if name in ("write", "inject"):
        export(weights, name, path, rows=n, quant=quant, calib=calib)
    else:
        index = int(name.removeprefix("music").removeprefix("lm"))
        if index not in range(24 // layers):
            raise ValueError("Invalid shard")
        if stateful:
            StatefulCachedGraph(
                weights,
                n,
                capacity,
                layers=layers,
                quant=quant,
                calib=calib,
                tap_layer=tap_layer,
                emit_gdn_trace=emit_gdn_trace,
            ).shard(index, path)
        else:
            CachedGraph(weights, n, capacity, layers=layers, quant=quant, calib=calib).shard(index, path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("name")
    parser.add_argument("output", type=Path)
    parser.add_argument("--capacity", type=int, default=CAPACITY)
    parser.add_argument("--layers", type=int, default=4, choices=[4, 8])
    parser.add_argument("--prefill", type=int, default=8, choices=[8, 16])
    parser.add_argument("--quant", choices=["w4a16", "w8a16", "w8a8"], default=None)
    parser.add_argument("--calib", type=Path, default=None)
    args = parser.parse_args()
    weights = tensors(args.model)
    calib = json.loads(args.calib.read_text()) if args.calib else None
    for n, suffix in [(1, ""), (args.prefill, f".pf{args.prefill}")]:
        build(
            weights,
            args.name,
            args.output / (args.name + suffix + ".onnx"),
            n,
            args.capacity,
            layers=args.layers,
            quant=args.quant,
            calib=calib,
        )
