"""Numerical regression tests for the static FP16-friendly lowering."""

import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest
from onnx import helper as h

NPU_DIR = Path(__file__).resolve().parents[1]
if str(NPU_DIR) not in sys.path:
    sys.path.insert(0, str(NPU_DIR))

from tower import Graph  # noqa: E402


@pytest.mark.parametrize("n", [1, 7, 27, 64, 65, 279, 328, 863])
def test_recurrence(n):
    heads, d = 2, 128
    random = np.random.default_rng(7)
    q, k, v = (random.normal(size=(heads, n, d)).astype("f") for _ in range(3))
    # Include a nearly rank-one run that defeated the naive power expansion.
    k[0] = k[0, 0]
    for x in (q, k):
        x /= np.linalg.norm(x, axis=-1, keepdims=True)
    beta = random.uniform(size=(heads, n, 1)).astype("f")
    beta[0] = 0.99
    rate = random.uniform(-2, 0, size=(n, heads)).astype("f")
    rate[:, 0] = -0.001
    g = Graph({}, "dit", n)
    names = ["q", "k", "v", "b", "rate"]
    inputs = dict(zip(names, (q, k, v, beta, rate)))
    output = g.recurrence(*names, heads=heads)
    graph = h.make_graph(
        g.nodes,
        "gdn",
        [h.make_tensor_value_info(k, 1, a.shape) for k, a in inputs.items()],
        [h.make_tensor_value_info(output, 1, q.shape)],
        list(g.params.values()),
    )
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 17)], ir_version=10)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(
        model.SerializeToString(), options, providers=["CPUExecutionProvider"]
    )
    (actual,) = session.run(None, inputs)
    state = np.zeros((heads, d, d))
    expected = np.empty_like(q)
    for i in range(n):
        state *= np.exp(rate[i, :, None, None])
        prev = np.einsum("hk,hkv->hv", k[:, i], state)
        update = (v[:, i] - prev) * beta[:, i]
        state += k[:, i, :, None] * update[:, None, :]
        expected[:, i] = np.einsum("hk,hkv->hv", q[:, i], state) / d**0.5
    np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=2e-4)


def test_norm_fp16_safe_sum():
    """Verify RMSNorm pre-scaling prevents FP16 ReduceMean sum overflow (>65504) on D=2048."""
    rng = np.random.default_rng(11)
    # Row 0: large outlier + dense channels (would sum to >100k with 1/32 scaling)
    # Row 1: uniform constant vector (worst-case sum = D * s^2)
    x = rng.normal(scale=120.0, size=(4, 2048)).astype(np.float32)
    x[0, 1201] = 4500.0
    x[1, :] = 300.0
    x[2, :] = 1e-4

    class _FakeTensor:
        def __init__(self, arr):
            self.data = arr
            self.tensor_type = 0  # GGMLQuantizationType.F32

    w = {"w.weight": _FakeTensor(rng.normal(scale=0.1, size=(2048,)).astype(np.float32))}
    g = Graph(w, "dit", 4)
    out = g.norm("x", "w")
    # Tap the Mul(x_scaled, x_scaled) feeding ReduceMean and verify its FP16 sum <= 32768 < 65504.
    rm_node = next(n for n in g.nodes if n.op_type == "ReduceMean")
    sq_name = rm_node.input[0]
    graph = h.make_graph(
        g.nodes,
        "norm_safe",
        [h.make_tensor_value_info("x", 1, [4, 2048])],
        [
            h.make_tensor_value_info(out, 1, [4, 2048]),
            h.make_tensor_value_info(sq_name, 1, [4, 2048]),
        ],
        list(g.params.values()),
    )
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 17)], ir_version=10)
    sess = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    actual, sq = sess.run(None, {"x": x})
    assert float(np.max(np.sum(sq, axis=-1))) <= 32768.5
    # Compare against exact FP64 RMSNorm
    xd = x.astype(np.float64)
    rms = np.sqrt(np.mean(xd * xd, axis=-1, keepdims=True) + 1e-6)
    expected = ((xd / rms) * (w["w.weight"].data.astype(np.float64) + 1.0)).astype(np.float32)
    np.testing.assert_allclose(actual, expected, atol=1e-4, rtol=1e-4)


def test_refine_zero_mask_no_concat():
    """Verify refine() avoids 2D axis-0 Concat (HTP row-permutation bug) and preserves prefix rows."""
    rng = np.random.default_rng(19)
    n, frames, offset = 40, 24, 16
    heads, d = 8, 256
    x = rng.normal(size=(n, 2048)).astype(np.float32)
    q = rng.normal(size=(heads, n, d)).astype(np.float32)

    class _FakeTensor:
        def __init__(self, arr):
            self.data = arr
            self.tensor_type = 0

    rk = rng.normal(size=(16, 2048)).astype(np.float32)
    rv = rng.normal(size=(16, 2048)).astype(np.float32)
    rs = rng.normal(scale=0.5, size=(2048,)).astype(np.float32)
    w = {
        "refiner_key": _FakeTensor(rk),
        "refiner_value": _FakeTensor(rv),
        "refiner_scale": _FakeTensor(rs),
    }
    g = Graph(w, "dit", n, frames=frames)
    out = g.refine("x", "q", 19)
    assert all(nd.op_type != "Concat" for nd in g.nodes)
    graph = h.make_graph(
        g.nodes,
        "refine_safe",
        [
            h.make_tensor_value_info("x", 1, [n, 2048]),
            h.make_tensor_value_info("q", 1, [heads, n, d]),
        ],
        [h.make_tensor_value_info(out, 1, [n, 2048])],
        list(g.params.values()),
    )
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 17)], ir_version=10)
    sess = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    (actual,) = sess.run(None, {"x": x, "q": q})
    # Prefix rows [0..offset) must be bit-identical to x!
    np.testing.assert_array_equal(actual[:offset], x[:offset])
    # Audio rows [offset..n) must match exact reference refiner attention
    k_ref = rk.reshape(16, heads, d).transpose(1, 0, 2)
    v_ref = rv.reshape(16, heads, d).transpose(1, 0, 2)
    logits = np.matmul(q[:, offset:, :], k_ref.transpose(0, 2, 1)) * (d**-0.5)
    probs = np.exp(logits - logits.max(axis=-1, keepdims=True))
    probs /= probs.sum(axis=-1, keepdims=True)
    upd = np.matmul(probs, v_ref).transpose(1, 0, 2).reshape(frames, 2048)
    expected_tail = x[offset:] + upd * rs[None, :]
    np.testing.assert_allclose(actual[offset:], expected_tail, atol=1e-5, rtol=1e-4)
    with pytest.raises(ValueError, match="frames"):
        Graph(w, "dit", 16, frames=24).refine("x", "q", 19)


def test_masked_and_text_proj_tower_guards():
    with pytest.raises(ValueError, match="masked=True"):
        Graph({}, "lm", 8, masked=True)
    with pytest.raises(ValueError, match="append_dit_text_proj"):
        Graph({}, "dit", 8).append_dit_text_proj("x")
