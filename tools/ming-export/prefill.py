"""Export causal FP16 prompt graphs for dense Ming, without a baked-in prompt."""

import sys
from pathlib import Path

import numpy as np
import onnx
from htp_ops import HtpGraphBuilder
from onnx import helper as H
from qtts_packer.safetensors_io import iter_safetensors_file

S = 128
P = 40


def build(layers, dest):
    g = HtpGraphBuilder()

    def const(value):
        return g.add_const(f"c{g.next_id()}", np.asarray(value))

    def op(kind, *args, **kw):
        out = f"v{g.next_id()}"
        g.nodes.append(H.make_node(kind, list(args), [out], **kw))
        return out

    def reshape(x, *shape):
        return op("Reshape", x, const(np.array(shape, dtype=np.int64)))

    def scalar(x):
        return const(np.array([x], dtype=np.float32))

    def norm(x, weight):
        # Restore magnitude before adding epsilon so 1e-6/256 never rounds to zero in FP16.
        small = op("Mul", x, scalar(1 / 16))
        mean = op("ReduceMean", op("Mul", small, small), axes=[-1], keepdims=1)
        rms = op("Sqrt", op("Add", op("Mul", mean, scalar(256)), scalar(1e-6)))
        return op("Mul", op("Div", x, rms), const(weight))

    angles = np.tile(
        np.arange(P, P + S)[:, None] * (1e6 ** (-np.arange(32) / 32)), (1, 2)
    ).astype("f")
    cos, sin = const(np.cos(angles)), const(np.sin(angles))
    rot = np.zeros((64, 64), "f")
    rot[32:, :32] = -np.eye(32)
    rot[:32, 32:] = np.eye(32)
    rotation = const(rot)

    def rope(x):
        return op("Add", op("Mul", x, cos), op("Mul", op("MatMul", x, rotation), sin))

    mask = const(np.triu(np.full((S, P + S), -10000, "f"), P + 1))
    x = "input"
    cache = []
    for idx, layer in enumerate(layers):

        def linear(a, key, layer=layer):
            return g.float_linear(
                a, layer[key + ".weight"], key, bias=layer.get(key + ".bias")
            )

        h = norm(x, layer["input_layernorm.weight"])

        def heads(name, count, h=h, linear=linear):
            y = linear(h, "self_attn." + name + "_proj")
            return op("Transpose", reshape(y, 1, S, count, 64), perm=[0, 2, 1, 3])

        q, k, v = rope(heads("q", 14)), rope(heads("k", 2)), heads("v", 2)
        cache.extend([k, v])

        def append_prefix(values, offset):
            past = op("Slice", "past", const([offset]), const([offset + 2]), const([1]))
            return op("Concat", past, values, axis=2)

        k = append_prefix(k, 4 * idx)
        v = append_prefix(v, 4 * idx + 2)
        scores = op(
            "MatMul", reshape(q, 1, 2, 7 * S, 64), op("Transpose", k, perm=[0, 1, 3, 2])
        )
        scores = op(
            "Add", op("Mul", reshape(scores, 1, 14, S, P + S), scalar(0.125)), mask
        )
        probs = reshape(op("Softmax", scores, axis=-1), 1, 2, 7 * S, P + S)
        attended = reshape(op("MatMul", probs, v), 1, 14, S, 64)
        z = reshape(op("Transpose", attended, perm=[0, 2, 1, 3]), S, 896)
        x = op("Add", x, linear(z, "self_attn.o_proj"))
        h = norm(x, layer["post_attention_layernorm.weight"])
        gate = linear(h, "mlp.gate_proj")
        z = op("Mul", op("Mul", gate, op("Sigmoid", gate)), linear(h, "mlp.up_proj"))
        x = op("Add", x, linear(z, "mlp.down_proj"))
    g.nodes[-1].output[0] = "hidden"
    g.nodes.append(H.make_node("Concat", cache, ["kv"], axis=1))
    info = H.make_tensor_value_info
    graph = H.make_graph(
        g.nodes,
        "ming_prefill",
        [info("input", 1, [S, 896]), info("past", 1, [1, 16, P, 64])],
        [info("hidden", 1, [S, 896]), info("kv", 1, [1, 16, S, 64])],
        g.inits,
    )
    model = H.make_model(graph, opset_imports=[H.make_opsetid("", 17)], ir_version=9)
    onnx.checker.check_model(model)
    onnx.save(model, dest)


if __name__ == "__main__":
    root, out = map(Path, sys.argv[1:])
    out.mkdir(parents=True, exist_ok=True)
    layers = [{} for _ in range(24)]
    for name, tensor, _ in iter_safetensors_file(root / "model.safetensors"):
        if name.startswith("model.model.layers."):
            index, key = name.removeprefix("model.model.layers.").split(".", 1)
            layers[int(index)][key] = tensor
    for i in range(6):
        build(layers[4 * i : 4 * i + 4], out / f"ming.prefill{i}.onnx")
