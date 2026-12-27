"""Stateful HTP shards for chunked prefill and token decoding in ACE Flash."""

import argparse
import json
from pathlib import Path

import numpy as np
import onnx
from lm_graphs import export
from tower import Graph, tensors

DEFAULT_CAPACITY = 328
WIDTH = 128
# Three conv/GDN layers per 4-layer shard: 3 * (conv 3*48 + GDN 16*128) = 6576 rows x 128 FP16.
GDN_ROWS = 3 * (3 * 48 + 16 * 128)
TRACE_ROWS_PER_LAYER = 649  # 384 conv + 128 k + 128 u + 1 d + 8 w (width=128)

# Default DSpark tap layer (0-indexed physical layer) per 4-layer shard:
# depth=2 visits [1, 6, 23, 26, 29] and depth=1 visits [1, 6, 15, 18, 21] both map to:
#   music0 -> layer 1, music1 -> layer 6, music3 -> layer 15 (already hidden_out),
#   music4 -> layer 18, music5 -> layer 21.
DSPARK_SHARD_TAP_LAYER = {0: 1, 1: 6, 2: None, 3: None, 4: 18, 5: 21}


def layout(capacity, layers=4, min_chunk=16):
    """Return (ctrl_width, gdn_rows) aligned to 128-element rows."""
    if not 8 <= capacity <= 24576:
        raise ValueError("Unsupported LM capacity")
    if layers <= 0 or layers % 4 != 0:
        raise ValueError("layers must be a positive multiple of 4")
    if min_chunk < 1:
        raise ValueError("min_chunk must be >= 1")
    ctrl_width = ((capacity + min_chunk + 64 + 127) // 128) * 128
    groups = layers // 4
    return ctrl_width, groups * GDN_ROWS


def controls(start, n, capacity=DEFAULT_CAPACITY, min_chunk=16):
    """Rotary factors, then direct-indexed causal bias for [k_hist(0..cap), k_new(0..n)]."""
    if n < 1 or start < 0 or start + n > capacity:
        raise ValueError("Invalid attention span")
    ctrl_w = layout(capacity, min_chunk=max(n, min_chunk))[0]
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


class StatefulCachedGraph(Graph):
    """Plugin-resident FP16 recurrent state + delta-only KV graph."""

    def __init__(
        self,
        weights,
        n,
        capacity=DEFAULT_CAPACITY,
        layers=4,
        quant=None,
        calib=None,
        tap_layer=None,
        emit_gdn_trace=False,
        emit_align_attn_head=None,
        align_prefix_cap=None,
    ):
        super().__init__(weights, "lm", n, quant=quant, calib=calib)
        if n < 1:
            raise ValueError("n must be >= 1")
        if n > capacity:
            raise ValueError(f"n ({n}) must be <= capacity ({capacity})")
        if layers != 4:
            raise ValueError("StatefulCachedGraph requires layers=4")
        if emit_gdn_trace and n not in TRACE_VERIFY_SIZES:
            raise ValueError("emit_gdn_trace is defined for verify block n=8 or n=9")
        if (emit_align_attn_head is None) != (align_prefix_cap is None):
            raise ValueError("emit_align_attn_head and align_prefix_cap must both be set or both be None")
        if emit_align_attn_head is not None:
            if not (0 <= emit_align_attn_head < 8):
                raise ValueError(f"emit_align_attn_head={emit_align_attn_head} out of range 0..8")
            if not (0 < align_prefix_cap <= capacity):
                raise ValueError(f"align_prefix_cap={align_prefix_cap} out of range 1..={capacity}")
        self.capacity = capacity
        # Reserve room for chunk >= 16 so n=1, verify block, and prefill share identical ctrl_width.
        self.ctrl_width, self.gdn_rows = layout(capacity, layers=layers, min_chunk=max(n, 16))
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
        self.emit_align_attn_head = emit_align_attn_head
        self.align_prefix_cap = align_prefix_cap
        self.align_attn_out = None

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
            # First 8 projected rows (zero-slice when n==8) allow exact conv_state rollback.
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
            # Exact row counts (width=128): k=128, u=128, d=1, w=8 -> 265 rows (+ 384 conv = 649/layer).
            if self.n == 8:
                tensors_out = (k_t, u_t, d_t, w_t)
            else:
                tensors_out = (
                    self.cut(k_t, 1, 0, 8),
                    self.cut(u_t, 1, 0, 8),
                    self.cut(d_t, 1, 0, 8),
                    self.cut(self.cut(w_t, 1, 0, 8), 2, 0, 8),
                )
            for item in tensors_out:
                self.gdn_trace_parts.append(self.op("Reshape", item, [-1, WIDTH]))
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
        probs = self.op("Softmax", biased, axis=-1)
        if self.emit_align_attn_head is not None:
            head_slice = self.cut(probs, 0, self.emit_align_attn_head, self.emit_align_attn_head + 1)
            prefix_slice = self.cut(head_slice, 2, 0, self.align_prefix_cap)
            reshaped = self.op("Reshape", prefix_slice, [self.n, self.align_prefix_cap])
            self.align_attn_out = self.op("Cast", reshaped, to=onnx.TensorProto.FLOAT16)
        return self.op("MatMul", probs, v)

    def _named_output(self, tensor, name):
        self.op("Identity", tensor)
        self.nodes[-1].output[0] = name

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
        gdn_out = self.op("Cast", self.op("Concat", *self.gdn_updates, axis=0), to=onnx.TensorProto.FLOAT16)
        self._named_output(x, "hidden_out")
        self._named_output(gdn_out, "gdn_out")
        self._named_output(self.k_new_out, "k_new")
        self._named_output(self.v_new_out, "v_new")

        tp = onnx.TensorProto
        inputs = [
            onnx.helper.make_tensor_value_info("hidden_in", tp.FLOAT, [n, 2048]),
            onnx.helper.make_tensor_value_info("ctrl_in", tp.FLOAT, [n, self.ctrl_width]),
            onnx.helper.make_tensor_value_info("gdn_in", tp.FLOAT16, [self.gdn_rows, WIDTH]),
            onnx.helper.make_tensor_value_info("k_in", tp.FLOAT16, [2, self.capacity, 256]),
            onnx.helper.make_tensor_value_info("v_in", tp.FLOAT16, [2, self.capacity, 256]),
        ]
        outputs = [
            onnx.helper.make_tensor_value_info("hidden_out", tp.FLOAT, [n, 2048]),
            onnx.helper.make_tensor_value_info("gdn_out", tp.FLOAT16, [self.gdn_rows, WIDTH]),
            onnx.helper.make_tensor_value_info("k_new", tp.FLOAT16, [2, n, 256]),
            onnx.helper.make_tensor_value_info("v_new", tp.FLOAT16, [2, n, 256]),
        ]
        if tapped is not None:
            self._named_output(tapped, "tap_out")
            outputs.append(onnx.helper.make_tensor_value_info("tap_out", tp.FLOAT16, [n, 2048]))
        if self.emit_gdn_trace:
            if len(self.gdn_trace_parts) != 15:
                raise ValueError(
                    f"Expected 15 trace parts (3 GDN layers x 5), got {len(self.gdn_trace_parts)}"
                )
            tr_fp16 = self.op(
                "Cast",
                self.op("Concat", *self.gdn_trace_parts, axis=0),
                to=onnx.TensorProto.FLOAT16,
            )
            self._named_output(tr_fp16, "gdn_trace")
            outputs.append(
                onnx.helper.make_tensor_value_info("gdn_trace", tp.FLOAT16, [3 * TRACE_ROWS_PER_LAYER, WIDTH])
            )
        if self.emit_align_attn_head is not None:
            if self.align_attn_out is None:
                raise ValueError("align_attn_out was not captured during shard build")
            self._named_output(self.align_attn_out, "align_attn")
            outputs.append(
                onnx.helper.make_tensor_value_info("align_attn", tp.FLOAT16, [n, self.align_prefix_cap])
            )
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
    capacity=DEFAULT_CAPACITY,
    layers=4,
    quant=None,
    calib=None,
    tap_layer=None,
    emit_gdn_trace=False,
    emit_align_attn_head=None,
    align_prefix_cap=None,
):
    if name in ("write", "inject"):
        export(weights, name, path, rows=n, quant=quant, calib=calib)
        return
    index = int(name.removeprefix("music").removeprefix("lm"))
    if index not in range(24 // layers):
        raise ValueError("Invalid shard")
    StatefulCachedGraph(
        weights,
        n,
        capacity,
        layers=layers,
        quant=quant,
        calib=calib,
        tap_layer=tap_layer,
        emit_gdn_trace=emit_gdn_trace,
        emit_align_attn_head=emit_align_attn_head,
        align_prefix_cap=align_prefix_cap,
    ).shard(index, path)


TRACE_VERIFY_SIZES = (8, 9)


def _parse_shard_index(name, layers):
    raw = name.removeprefix("music") if name.startswith("music") else name.removeprefix("lm") if name.startswith("lm") else ""
    idx = int(raw) if raw.isdigit() else -1
    return idx if 0 <= idx < 24 // layers else None


def export_shard_set(
    weights, name, output, capacity=DEFAULT_CAPACITY, layers=4, prefill=16,
    quant=None, calib=None, verify_n=None, tap_layer=None, emit_gdn_trace=False,
):
    """Export standard 4-output decode + prefill graphs, plus optional DSpark verify graph."""
    layout(capacity, layers=layers)
    if not (1 <= prefill <= capacity) or (verify_n is not None and not (1 <= verify_n <= capacity)):
        raise ValueError(f"prefill/verify_n must satisfy 1 <= n <= capacity ({capacity})")
    if tap_layer is not None or emit_gdn_trace:
        shard_idx = _parse_shard_index(name, layers)
        if shard_idx is None:
            raise ValueError(f"tap_layer/emit_gdn_trace require a shard name, got {name!r}")
        if verify_n is None:
            raise ValueError("--tap-layer and --emit-gdn-trace require --verify-n")
        if emit_gdn_trace and verify_n not in TRACE_VERIFY_SIZES:
            raise ValueError(f"emit_gdn_trace requires verify_n in {TRACE_VERIFY_SIZES}, got {verify_n}")
        lo, hi = shard_idx * layers, (shard_idx + 1) * layers
        if tap_layer is not None and not (lo <= tap_layer < hi):
            raise ValueError(f"tap_layer={tap_layer} not in shard {shard_idx} ({lo}..{hi - 1})")
    # Standard plugin graphs MUST remain strictly 5-input / 4-output (infer_recurrent_spec).
    for n, suffix in ((1, ""), (prefill, f".pf{prefill}")):
        build(weights, name, output / f"{name}{suffix}.onnx", n, capacity, layers, quant, calib)
    if verify_n is not None:
        build(weights, name, output / f"{name}.v{verify_n}.onnx", verify_n, capacity, layers, quant, calib, tap_layer, emit_gdn_trace)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("name")
    p.add_argument("output", type=Path)
    p.add_argument("--capacity", type=int, default=DEFAULT_CAPACITY)
    p.add_argument("--layers", type=int, default=4, choices=[4])
    p.add_argument("--prefill", type=int, default=16, choices=[8, 16])
    p.add_argument("--quant", choices=["w4a16", "w8a16", "w8a8"], default=None)
    p.add_argument("--calib", type=Path, default=None)
    p.add_argument("--verify-n", type=int, default=None)
    p.add_argument("--tap-layer", type=int, default=None)
    p.add_argument("--emit-gdn-trace", action="store_true")
    args = p.parse_args(argv)
    if (args.tap_layer is not None or args.emit_gdn_trace) and args.verify_n is None:
        p.error("--tap-layer and --emit-gdn-trace require --verify-n")
    calib = json.loads(args.calib.read_text()) if args.calib else None
    export_shard_set(
        tensors(args.model), args.name, args.output, args.capacity, args.layers, args.prefill,
        args.quant, calib, args.verify_n, args.tap_layer, args.emit_gdn_trace,
    )


if __name__ == "__main__":
    main()
