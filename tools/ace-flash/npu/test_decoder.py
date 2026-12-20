"""Fast tests independent of the licensed weights or a connected device."""

import numpy as np
import onnx
import onnxruntime as ort
import pytest
from export_decoder import STRIDES, DecoderGraph
from onnx import TensorProto
from onnx import helper as h


@pytest.mark.parametrize("i", [1, 3, 5])
def test_phase_layout(i):
    # Deliberately distinct phase filters expose swapped axes or off-by-one crops.
    st, sf = STRIDES[i]
    t, f = 3, 4
    kt = 2 if st == 2 else 3
    prefix = f"block.{i}."
    rand = np.random.default_rng(42)
    kernels = rand.normal(size=(st * sf, 1, kt, 2)).astype("f")
    weights = {
        prefix + "alpha": np.zeros(f, "f"),
        prefix + "inverse_beta": np.ones(f, "f"),
        prefix + "bias": np.zeros(1, "f"),
        prefix + "conv1.weight": np.zeros((1, 1, 3, 3), "f"),
        prefix + "shortcut.weight": np.ones((1, 1, 1, 1), "f"),
        prefix + "upsample.weight": kernels,
    }
    weights[prefix + "conv1.weight"][:, :, 1, 1] = 1
    g = DecoderGraph(weights)
    output = g.block("input", i, t, f)
    x = rand.normal(size=(2, 1, t, f)).astype("f")
    graph = h.make_graph(
        g.nodes,
        "test",
        [h.make_tensor_value_info("input", TensorProto.FLOAT, list(x.shape))],
        [h.make_tensor_value_info(output, TensorProto.FLOAT, [2, 1, t * st, f * sf])],
        list(g.init.values()),
    )
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 17)], ir_version=10)
    onnx.checker.check_model(model, full_check=True)
    session = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    (actual,) = session.run(None, {"input": x})
    expected = x.repeat(st, 2).repeat(sf, 3)
    padded = np.pad(x[:, 0], ((0, 0), (1, 1), (1, 1)))
    for a, b in np.ndindex(t * st, f * sf):
        row, ph = divmod(a + st // 2, st)
        col, pw = divmod(b + sf // 2, sf)
        values = padded[:, row : row + kt, col : col + 2] * kernels[ph * sf + pw, 0]
        expected[:, 0, a, b] += values.sum((1, 2))
    np.testing.assert_allclose(actual, expected, atol=2e-6)
