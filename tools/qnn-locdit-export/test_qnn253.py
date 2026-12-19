"""CPU equivalence and input guards for the experimental v79 graph rewrite."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip("numpy")
onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import reproduce_qnn253
import reshape_prefill

h = onnx.helper


def run(model, inputs):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(
        model.SerializeToString(), options, providers=["CPUExecutionProvider"]
    )
    return session.run(None, inputs)[0]


@pytest.mark.parametrize("bits", [4, 8])
def test_synthetic_layout_equivalence(bits):
    rng = np.random.default_rng(123)
    inputs = {
        name: rng.normal(0, scale, (16, 2048)).astype("f")
        for name, scale in [("x", 0.05), ("a", 0.02)]
    }
    original, rewritten = [
        run(reproduce_qnn253.build(bits, change), inputs) for change in (False, True)
    ]
    assert np.isfinite(original).all()
    np.testing.assert_array_equal(original, rewritten)


def make_model():
    nodes = [
        h.make_node("Reshape", ["x_in", "flat"], ["x"]),
        h.make_node("Add", ["x", "x"], ["l0_r1"]),
        h.make_node("QuantizeLinear", ["l0_r1", "step", "zero"], ["quant"]),
        h.make_node("DequantizeLinear", ["quant", "step", "zero"], ["result"]),
    ]
    graph = h.make_graph(
        nodes,
        "test",
        [h.make_tensor_value_info("x_in", 1, [1, 16, 2048])],
        [h.make_tensor_value_info("result", 1, [16, 2048])],
        [
            onnx.numpy_helper.from_array(a, k)
            for k, a in dict(
                flat=np.array([16, 2048], dtype="int64"),
                step=np.array(0.001, dtype="f"),
                zero=np.array(32000, dtype="uint16"),
            ).items()
        ],
    )
    return h.make_model(graph, opset_imports=[h.make_opsetid("", 21)], ir_version=10)


def test_rewrite_preserves_output_and_rejects_second_pass():
    m = make_model()
    data = {"x_in": np.random.default_rng(42).normal(size=(1, 16, 2048)).astype("f")}
    before = run(m, data)
    assert reshape_prefill.reshape_residuals(m) == 1
    assert sum(n.op_type == "Reshape" for n in m.graph.node) == 4
    np.testing.assert_array_equal(before, run(m, data))
    with pytest.raises(ValueError):
        reshape_prefill.reshape_residuals(m)


def test_reject_decode_and_branched_residual():
    m = make_model()
    m.graph.input[0].type.tensor_type.shape.dim[1].dim_value = 1
    with pytest.raises(ValueError, match="PF16"):
        reshape_prefill.reshape_residuals(m)
    m = make_model()
    m.graph.node.append(h.make_node("Identity", ["l0_r1"], ["other"]))
    with pytest.raises(ValueError, match="exactly one"):
        reshape_prefill.reshape_residuals(m)


def test_preserve_fp16_down_projection_branch():
    m = make_model()
    m.graph.initializer.append(
        onnx.numpy_helper.from_array(
            np.array([1, 16, 2048], dtype="int64"), "shape_1_1_h"
        )
    )
    m.graph.node.append(h.make_node("Reshape", ["l0_r1", "shape_1_1_h"], ["l0_r1_3"]))
    m.graph.output.append(h.make_tensor_value_info("l0_r1_3", 1, [1, 16, 2048]))
    assert reshape_prefill.reshape_residuals(m) == 1
    data = np.ones((1, 16, 2048), dtype="f")
    result = ort.InferenceSession(
        m.SerializeToString(), providers=["CPUExecutionProvider"]
    ).run(["l0_r1_3"], {"x_in": data})[0]
    np.testing.assert_array_equal(result, 2 * data)
