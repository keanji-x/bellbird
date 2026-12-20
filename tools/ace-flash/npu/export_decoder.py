"""Static ACE Music Flash decoder from the native GGUF weights, up to stereo spectra."""

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, numpy_helper
from onnx import helper as h

STRIDES = [(1, 1), (2, 2), (2, 2), (1, 2), (1, 2), (1, 4), (1, 2), (1, 2)]


class DecoderGraph:
    def __init__(self, weights):
        self.weights = weights
        self.nodes = []
        self.init = {}

    def constant(self, name, data):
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
        w = self.weight(prefix + ".weight")
        return self.op("Gemm", x, w, self.weight(prefix + ".bias"), transB=1)

    def conv(self, x, prefix, pad):
        args = [x, self.weight(prefix + ".weight")]
        if prefix + ".bias" in self.weights:
            args.append(self.weight(prefix + ".bias"))
        return self.op("Conv", *args, pads=[pad] * 4)

    def block(self, x, i, time, freq):
        prefix = f"block.{i}"
        st, sf = STRIDES[i]
        channels = self.weights[prefix + ".bias"].size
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
        graph = h.make_graph(
            self.nodes,
            "ace_decoder",
            [h.make_tensor_value_info(x, TensorProto.FLOAT, [frames, 128])],
            [
                h.make_tensor_value_info(
                    "spectrum", TensorProto.FLOAT, [2, 2, time, freq]
                )
            ],
            list(self.init.values()),
        )
        model = h.make_model(
            graph, opset_imports=[h.make_opsetid("", 17)], ir_version=10
        )
        onnx.checker.check_model(model, full_check=True)
        return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--frames", type=int, choices=[64, 128], default=128)
    args = parser.parse_args()
    with np.load(args.weights, allow_pickle=False) as weights:
        model = DecoderGraph(weights).build(args.frames)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, args.output)
    print(args.output.name, len(model.graph.node), "nodes")


if __name__ == "__main__":
    main()
