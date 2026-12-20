"""Fast incremental regression tests without licensed model weights."""

import numpy as np
import onnxruntime as ort
import pytest
from cache_graph import CAPACITY, STATE_ROWS, CachedGraph, controls
from onnx import helper as h


def delta_session(n):
    heads = 2
    g = CachedGraph({}, n)
    g.nodes.clear()
    g.params.clear()
    shape = (heads, n, 128)
    names = ["q", "k", "v", "beta", "rate", "state"]
    dims = [shape, shape, shape, (heads, n, 1), (n, heads), (heads, 128, 128)]
    out, last = g.delta(*names, heads)
    inputs = [
        h.make_tensor_value_info(k, 1, d) for k, d in zip(names, dims, strict=True)
    ]
    graph = h.make_graph(
        g.nodes,
        "test",
        inputs,
        [
            h.make_tensor_value_info(out, 1, shape),
            h.make_tensor_value_info(last, 1, dims[-1]),
        ],
        list(g.params.values()),
    )
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 17)], ir_version=10)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    return ort.InferenceSession(
        model.SerializeToString(), opts, providers=["CPUExecutionProvider"]
    )


def test_delta_transition():
    # Start nonzero, then switch shapes without resetting the state.
    rng = np.random.default_rng(829)
    state = rng.normal(size=(2, 128, 128)).astype("f")
    reference = state.astype(float)
    sessions = {n: delta_session(n) for n in (1, 8)}
    for n in (8, 8, 1, 1, 1):
        q, k, v = (rng.normal(size=(2, n, 128)).astype("f") for _ in range(3))
        for a in [q, k]:
            a /= np.linalg.norm(a, axis=2, keepdims=True)
        beta = rng.random((2, n, 1), dtype=np.float32)
        rate = -rng.random((n, 2), dtype=np.float32) * 0.5
        out, state = sessions[n].run(
            None, {"q": q, "k": k, "v": v, "beta": beta, "rate": rate, "state": state}
        )
        for i in range(n):
            reference *= np.exp(rate[i, :, None, None])
            estimate = np.einsum("hk,hkv->hv", k[:, i], reference)
            correction = beta[:, i] * (v[:, i] - estimate)
            reference += k[:, i, :, None] * correction[:, None, :]
            expected = np.einsum("hk,hkv->hv", q[:, i], reference) / np.sqrt(128.0)
            np.testing.assert_allclose(out[:, i], expected, atol=1e-5, rtol=1e-4)
        np.testing.assert_allclose(state, reference, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize(("start", "n"), [(0, 8), (192, 8), (200, 1), (327, 1)])
def test_control_mask(start, n):
    c = controls(start, n).reshape(n, 512)
    for i in range(n):
        assert np.count_nonzero(c[i, 64 : 64 + CAPACITY] == 0) == start + i + 1
        t = (start + i) * 1e7 ** (-np.arange(32) / 32)
        np.testing.assert_allclose(c[i, :32], np.cos(t), atol=1e-6)
        np.testing.assert_allclose(c[i, 32:64], np.sin(t), atol=1e-6)
        assert c[i, 64 + CAPACITY - n + i] == 0
        if i + 1 < n:
            assert c[i, 64 + CAPACITY - n + i + 1] < 0


def test_layout_and_bounds():
    assert STATE_ROWS == 9200
    for pos, n in [(321, 8), (328, 1), (-1, 8), (0, 2)]:
        with pytest.raises(ValueError):
            controls(pos, n)


@pytest.mark.parametrize(("start", "n"), [(688, 1), (684, 8), (5331, 1), (6136, 8)])
def test_long_context(start, n):
    from cache_graph import layout

    size = 6144
    width, state_rows = layout(size)
    assert width == 6272 and state_rows == 55728
    packed = controls(start, n, size).reshape(n, width)
    for row in range(n):
        mask = packed[row, 64 : 64 + size]
        assert (mask == 0).sum() == start + row + 1
        assert (mask[size - n + row + 1 :] == -10000).all()
        assert (mask[: size - n - start] == -10000).all()
    with pytest.raises(ValueError):
        controls(6144, 1, size)


@pytest.mark.parametrize(("start", "n"), [(0, 16), (16, 16), (200, 1), (327, 1)])
def test_controls_direct(start, n):
    from cache_graph import controls_direct

    c = controls_direct(start, n, CAPACITY)
    assert c.shape == (n, 512)
    for i in range(n):
        past = c[i, 64 : 64 + CAPACITY]
        cur = c[i, 64 + CAPACITY : 64 + CAPACITY + n]
        assert (past[:start] == 0).all()
        assert (past[start:] == -10000).all()
        assert (cur[: i + 1] == 0).all()
        assert (cur[i + 1 :] == -10000).all()
        t = (start + i) * 1e7 ** (-np.arange(32) / 32)
        np.testing.assert_allclose(c[i, :32], np.cos(t), atol=1e-6)
        np.testing.assert_allclose(c[i, 32:64], np.sin(t), atol=1e-6)
