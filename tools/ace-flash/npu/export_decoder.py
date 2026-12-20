"""Static ACE Music Flash decoder from the native GGUF weights, up to stereo spectra."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, numpy_helper
from onnx import helper as h

_EXPORT_DIR = str(Path(__file__).resolve().parents[2] / "qnn-locdit-export")
if _EXPORT_DIR not in sys.path:
    sys.path.insert(0, _EXPORT_DIR)
from htp_ops import compute_act_qparams_from_range, quantize_weight_per_channel

STRIDES = [(1, 1), (2, 2), (2, 2), (1, 2), (1, 2), (1, 4), (1, 2), (1, 2)]


class DecoderGraph:
    def __init__(self, weights, quant=None, calib=None, record_io=False):
        self.weights = weights
        self.quant = quant  # None | "w8a8" | "w8a16" | "mixed_w8"
        self.calib = calib or {}
        self.record_io = record_io
        self.recorded = {}
        self.nodes = []
        self.init = {}

    def constant(self, name, data):
        if name not in self.init:
            self.init[name] = numpy_helper.from_array(np.asarray(data), name)
        return name

    def weight(self, name, shape=None):
        if name not in self.init:
            w = self.weights[name].astype(np.float32)
            self.constant(name, w if shape is None else w.reshape(shape))
        return name

    def op(self, kind, *args, **attributes):
        name = f"{kind}_{len(self.nodes)}"
        self.nodes.append(
            h.make_node(kind, list(args), [name], name=name, **attributes)
        )
        return name

    def qdq(self, x, rmin, rmax, dtype_act="uint8", tag="q"):
        scale, zp = compute_act_qparams_from_range(rmin, rmax, dtype_act=dtype_act)
        idx = len(self.nodes)
        sn = self.constant(f"{tag}_s_{idx}", np.array(scale, dtype=np.float32))
        zn = self.constant(f"{tag}_z_{idx}", np.array(zp, dtype=np.asarray(zp).dtype))
        domain = "com.microsoft" if dtype_act == "uint16" else ""
        q = f"{tag}_q_{idx}"
        dq = f"{tag}_dq_{idx}"
        self.nodes.append(h.make_node("QuantizeLinear", [x, sn, zn], [q], name=q, domain=domain))
        self.nodes.append(h.make_node("DequantizeLinear", [q, sn, zn], [dq], name=dq, domain=domain))
        return dq

    def _conv_act_dtype(self, prefix):
        if self.quant is None:
            return None
        if self.quant == "w8a16":
            return "uint16"
        if self.quant == "w8a8":
            return "uint8"
        if self.quant == "mixed_b7u16":
            # Keep bottleneck, block.0..2, and block.7 at uint16 (+7.2 dB SNR vs mixed_w8!),
            # output FP16, and run heavy block.3..6 in native INT8 HMX.
            if prefix == "output":
                return None
            if prefix.startswith(("block.3.", "block.4.", "block.5.", "block.6.")):
                return "uint8"
            return "uint16"
        if self.quant == "mixed_w8":
            # Keep bottleneck, block.0..2, and output high-precision (uint16 / fp16),
            # run compute-heavy block.3..7 (87% of MACs!) in native W8A8 INT8 HMX!
            if prefix == "output":
                return None  # keep final 7x7 output conv FP16 (only 1% of MACs, high dynamic range)
            if prefix.startswith(("block.3.", "block.4.", "block.5.", "block.6.", "block.7.")):
                return "uint8"
            return "uint16"
        raise ValueError(f"Unsupported quant mode: {self.quant}")

    def reshape(self, x, *dims):
        return self.op(
            "Reshape",
            x,
            self.constant(f"dims_{len(self.nodes)}", np.array(dims, np.int64)),
        )

    def snake(self, x, prefix):
        wave = self.op("Sin", self.op("Mul", x, self.weight(prefix + ".alpha")))
        correction = self.op(
            "Mul", self.op("Mul", wave, wave), self.weight(prefix + ".inverse_beta")
        )
        return self.op("Add", x, correction)

    def linear(self, x, prefix):
        if self.record_io:
            self.recorded[prefix + ".in"] = x
        if self.quant is None:
            w = self.weight(prefix + ".weight")
            y = self.op("Gemm", x, w, self.weight(prefix + ".bias"), transB=1)
        else:
            dtype_act = "uint16" if self.quant in ("w8a16", "mixed_w8", "mixed_b7u16") else "uint8"
            in_lo, in_hi = self.calib.get(prefix + ".in", (-16.0, 16.0))
            out_lo, out_hi = self.calib.get(prefix + ".out", (-32.0, 32.0))
            x_dq = self.qdq(x, in_lo, in_hi, dtype_act=dtype_act, tag=f"lin_in_{len(self.nodes)}")
            w_nk = self.weights[prefix + ".weight"].astype(np.float32)
            w_q, w_s, w_z = quantize_weight_per_channel(w_nk, bits=8)
            wn = self.constant(prefix + ".wq", w_q)
            ws = self.constant(prefix + ".ws", w_s)
            wz = self.constant(prefix + ".wz", w_z)
            wdq = f"wdq_{len(self.nodes)}"
            self.nodes.append(h.make_node("DequantizeLinear", [wn, ws, wz], [wdq], name=wdq, axis=1))
            y = self.op("MatMul", x_dq, wdq)
            if prefix + ".bias" in self.weights:
                y = self.op("Add", y, self.weight(prefix + ".bias"))
            y = self.qdq(y, out_lo, out_hi, dtype_act=dtype_act, tag=f"lin_out_{len(self.nodes)}")
        if self.record_io:
            self.recorded[prefix + ".out"] = y
        return y

    def conv(self, x, prefix, pad):
        if self.record_io:
            self.recorded[prefix + ".in"] = x
        dtype_act = self._conv_act_dtype(prefix)
        if dtype_act is None:
            args = [x, self.weight(prefix + ".weight")]
            if prefix + ".bias" in self.weights:
                args.append(self.weight(prefix + ".bias"))
            y = self.op("Conv", *args, pads=[pad] * 4)
        else:
            in_lo, in_hi = self.calib.get(prefix + ".in", (-16.0, 16.0))
            out_lo, out_hi = self.calib.get(prefix + ".out", (-32.0, 32.0))
            x_dq = self.qdq(x, in_lo, in_hi, dtype_act=dtype_act, tag=f"cin_{len(self.nodes)}")
            w = self.weights[prefix + ".weight"].astype(np.float32)
            scales = np.maximum(np.max(np.abs(w), axis=(1, 2, 3)) / 127.0, 1e-7).astype(np.float32)
            w_q = np.clip(np.rint(w / scales[:, None, None, None]), -127, 127).astype(np.int8)
            w_z = np.zeros((w.shape[0],), dtype=np.int8)
            wn = self.constant(prefix + ".wq", w_q)
            ws = self.constant(prefix + ".ws", scales)
            wz = self.constant(prefix + ".wz", w_z)
            wdq = f"wdq_{len(self.nodes)}"
            self.nodes.append(h.make_node("DequantizeLinear", [wn, ws, wz], [wdq], name=wdq, axis=0))
            args = [x_dq, wdq]
            if prefix + ".bias" in self.weights:
                args.append(self.weight(prefix + ".bias"))
            y = self.op("Conv", *args, pads=[pad] * 4)
            y = self.qdq(y, out_lo, out_hi, dtype_act=dtype_act, tag=f"cout_{len(self.nodes)}")
        if self.record_io:
            self.recorded[prefix + ".out"] = y
        return y

    def block(self, x, i, time, freq, batch=None):
        prefix = f"block.{i}"
        st, sf = STRIDES[i]
        channels = self.weights[prefix + ".bias"].size
        if batch is None:
            batch = 1 if i == 0 else 2
        shortcut = self.conv(x, prefix + ".shortcut", 0)
        y = self.conv(self.snake(x, prefix), prefix + ".conv1", 1)
        y = self.conv(self.snake(y, prefix), prefix + ".upsample", 1)
        if sf > 1:
            scales = self.constant(f"scales{i}", np.array([1, 1, st, sf], np.float32))
            shortcut = self.op(
                "Resize",
                shortcut,
                "",
                scales,
                mode="nearest",
                coordinate_transformation_mode="asymmetric",
                nearest_mode="floor",
            )
            # Upsample weights pack frequency phase fastest, then time phase.
            # Reshape using only rank <= 4 so the HTP graph needs no 6D transpose.
            height, width = time + (st > 1), freq + 1
            y = self.reshape(y, batch * channels * st, sf, height, width)
            y = self.op("Transpose", y, perm=[0, 2, 3, 1])
            if st > 1:
                y = self.reshape(y, batch * channels, st, height, width * sf)
                y = self.op("Transpose", y, perm=[0, 2, 1, 3])
            y = self.reshape(y, batch, channels, height * st, width * sf)
            offsets = [st // 2, sf // 2]
            limits = [offsets[0] + time * st, offsets[1] + freq * sf]
            y = self.op(
                "Slice",
                y,
                self.constant(f"start{i}", offsets),
                self.constant(f"end{i}", limits),
                self.constant(f"axes{i}", [2, 3]),
            )
        bias = self.weight(prefix + ".bias", [1, channels, 1, 1])
        return self.op("Add", self.op("Add", y, shortcut), bias)

    def _make_model(self, name, inputs, out_name, out_shape):
        outputs = [h.make_tensor_value_info(out_name, TensorProto.FLOAT, out_shape)]
        if self.record_io:
            for k, tname in self.recorded.items():
                outputs.append(h.make_tensor_value_info(tname, TensorProto.FLOAT, None))
        graph = h.make_graph(self.nodes, name, inputs, outputs, list(self.init.values()))
        if self.quant is not None:
            opsets = [h.make_opsetid("", 21), h.make_opsetid("com.microsoft", 1)]
        else:
            opsets = [h.make_opsetid("", 17)]
        model = h.make_model(graph, opset_imports=opsets, ir_version=10)
        if not self.record_io:
            onnx.checker.check_model(model, full_check=True)
        return model

    def build_pre(self, frames):
        """Bottleneck + block.0 -> stereo split [2, 1024, frames, 8]."""
        x = "latent"
        y = self.linear(self.snake(x, "bottleneck.act"), "bottleneck.conv1")
        y = self.linear(self.snake(y, "bottleneck.act2"), "bottleneck.conv2")
        y = self.op("Add", y, self.linear(x, "bottleneck.shortcut"))
        y = self.op("Transpose", self.reshape(y, 1, frames, 1024, 8), perm=[0, 2, 1, 3])
        y = self.block(y, 0, frames, 8, batch=1)
        y = self.reshape(y, 2, 1024, frames, 8)
        return self._make_model(
            "ace_dec_pre",
            [h.make_tensor_value_info(x, TensorProto.FLOAT, [frames, 128])],
            y,
            [2, 1024, frames, 8],
        )

    def build_side(self, frames):
        """Single stereo side (B=1): block.1..7 + output -> [1, 2, 4*frames, 2048]."""
        x = "side_in"
        y = x
        time, freq = frames, 8
        for i, (st, sf) in enumerate(STRIDES[1:], 1):
            y = self.block(y, i, time, freq, batch=1)
            time, freq = time * st, freq * sf
        self.conv(y, "output", 3)
        self.nodes[-1].output[0] = "spectrum"
        if self.record_io and "output.out" in self.recorded:
            self.recorded["output.out"] = "spectrum"
        return self._make_model(
            "ace_dec_side",
            [h.make_tensor_value_info(x, TensorProto.FLOAT, [1, 1024, frames, 8])],
            "spectrum",
            [1, 2, time, freq],
        )

    def build(self, frames):
        x = "latent"
        y = self.linear(self.snake(x, "bottleneck.act"), "bottleneck.conv1")
        y = self.linear(self.snake(y, "bottleneck.act2"), "bottleneck.conv2")
        y = self.op("Add", y, self.linear(x, "bottleneck.shortcut"))
        y = self.op("Transpose", self.reshape(y, 1, frames, 1024, 8), perm=[0, 2, 1, 3])
        y = self.block(y, 0, frames, 8)
        # The two stereo sides share every subsequent weight.
        y = self.reshape(y, 2, 1024, frames, 8)
        time, freq = frames, 8
        for i, (st, sf) in enumerate(STRIDES[1:], 1):
            y = self.block(y, i, time, freq)
            time, freq = time * st, freq * sf
        self.conv(y, "output", 3)
        self.nodes[-1].output[0] = "spectrum"
        if self.record_io and "output.out" in self.recorded:
            self.recorded["output.out"] = "spectrum"
        return self._make_model(
            "ace_decoder",
            [h.make_tensor_value_info(x, TensorProto.FLOAT, [frames, 128])],
            "spectrum",
            [2, 2, time, freq],
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--frames", type=int, choices=[32, 64, 128], default=128)
    parser.add_argument("--part", choices=["full", "pre", "side"], default="full")
    parser.add_argument("--quant", choices=["w8a8", "w8a16", "mixed_w8", "mixed_b7u16"], default=None)
    parser.add_argument("--calib", type=Path, default=None)
    args = parser.parse_args()
    calib = json.loads(args.calib.read_text()) if args.calib else None
    with np.load(args.weights, allow_pickle=False) as weights:
        g = DecoderGraph(weights, quant=args.quant, calib=calib)
        if args.part == "pre":
            model = g.build_pre(args.frames)
        elif args.part == "side":
            model = g.build_side(args.frames)
        else:
            model = g.build(args.frames)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, args.output)
    print(args.output.name, len(model.graph.node), "nodes")


if __name__ == "__main__":
    main()
