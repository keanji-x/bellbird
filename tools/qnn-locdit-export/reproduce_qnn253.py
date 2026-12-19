"""Synthetic residual block. No Bellbird model files are needed."""

from pathlib import Path

import numpy as np
import onnx
from onnx import helper as h, numpy_helper as nh


def build(bits, reshape):
    rng = np.random.default_rng(123)
    init, nodes = [], []

    def add(name, value):
        init.append(nh.from_array(np.asarray(value), name))
        return name

    def op(kind, inputs, name, **attrs):
        nodes.append(h.make_node(kind, inputs, [name], **attrs))
        return name

    def qdq(name, step, zero):
        params = [add(name + "s", np.float32(step)), add(name + "z", np.uint16(zero))]
        q = op("QuantizeLinear", [name] + params, name + "q")
        return op("DequantizeLinear", [q] + params, name + "dq")

    x = qdq("x", 0.00108, 42345)
    a = qdq("a", 0.000008, 42029)
    w = rng.integers(-7, 8, (2048, 2048), dtype=np.int8)
    if bits == 4:
        import ml_dtypes

        w = w.astype(ml_dtypes.int4)
    scales = rng.uniform(0.01, 0.02, 2048).astype("f")
    weights = op(
        "DequantizeLinear",
        [add("w", w), add("ws", scales), add("wz", np.zeros(2048, dtype=w.dtype))],
        "wdq",
        axis=1,
    )
    b = qdq(op("MatMul", [a, weights], "b"), 0.0000575, 32975)
    if reshape:
        shape = add("shape", [16, 1, 1, 2048])
        x = op("Reshape", [x, shape], "xr")
        b = op("Reshape", [b, shape], "br")
    y = qdq(op("Add", [x, b], "sum"), 0.0010916, 42547)
    if reshape:
        y = op("Reshape", [y, add("flat", [16, 2048])], "out")

    def tensor(name):
        return h.make_tensor_value_info(name, 1, [16, 2048])

    graph = h.make_graph(
        nodes, "residual", [tensor("x"), tensor("a")], [tensor(y)], init
    )
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 21)], ir_version=10)
    onnx.checker.check_model(model)
    return model


if __name__ == "__main__":
    for bits in (4, 8):
        for reshape in (False, True):
            folder = Path(f"syn{bits}{int(reshape)}")
            folder.mkdir()
            onnx.save(build(bits, reshape), folder / "voxcpm2.base_lm.p0.pf16.onnx")
    rng = np.random.default_rng(123)
    np.vstack(
        [rng.normal(0, 0.05, (16, 2048)), rng.normal(0, 0.02, (16, 2048))]
    ).astype("f").tofile("synthetic.raw")
