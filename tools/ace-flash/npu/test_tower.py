"""Numerical regression tests for the static FP16-friendly lowering."""

import numpy as np
import onnxruntime as ort
import pytest
from onnx import helper as h
from tower import Graph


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
