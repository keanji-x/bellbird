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


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    denom = float(np.linalg.norm(af) * np.linalg.norm(bf))
    assert denom > 0.0
    return float(np.dot(af, bf) / denom)


def _fake_dit_layer_weights(layer_idx: int, seed: int, ffn_dim: int = 64, with_refine: bool = False):
    rng = np.random.default_rng(seed)

    class _FakeTensor:
        def __init__(self, arr):
            self.data = arr
            self.tensor_type = 0

    def mat(rows, cols, scale=0.05):
        return _FakeTensor(rng.normal(scale=scale, size=(rows, cols)).astype(np.float32))

    def vec(size, scale=0.1):
        return _FakeTensor(rng.normal(scale=scale, size=(size,)).astype(np.float32))

    p = f"dit/model.transformer.layers.{layer_idx}."
    w = {
        p + "input_layernorm.weight": vec(2048),
        p + "post_attention_layernorm.weight": vec(2048),
        p + "mlp.gate_proj.weight": mat(ffn_dim, 2048),
        p + "mlp.up_proj.weight": mat(ffn_dim, 2048),
        p + "mlp.down_proj.weight": mat(2048, ffn_dim),
    }
    if layer_idx % 4 == 3:
        a = p + "self_attn."
        w.update({
            a + "q_proj.weight": mat(4096, 2048),
            a + "q_norm.weight": vec(256),
            a + "k_proj.weight": mat(512, 2048),
            a + "k_norm.weight": vec(256),
            a + "v_proj.weight": mat(512, 2048),
            a + "o_proj.weight": mat(2048, 2048),
        })
    else:
        a = p + "linear_attn."
        w.update({
            a + "in_proj_qkv.weight": mat(6144, 2048),
            a + "conv1d.weight": _FakeTensor(
                rng.normal(scale=0.3, size=(6144, 1, 4, 1)).astype(np.float32)
            ),
            a + "in_proj_b.weight": mat(16, 2048),
            a + "in_proj_a.weight": mat(16, 2048),
            a + "dt_bias": vec(16),
            a + "A_log": vec(16),
            a + "norm.weight": vec(128),
            a + "in_proj_z.weight": mat(2048, 2048),
            a + "out_proj.weight": mat(2048, 2048),
        })
    if with_refine:
        w.update({
            p + "refiner_key": mat(16, 2048, scale=0.2),
            p + "refiner_value": mat(16, 2048, scale=0.2),
            p + "refiner_scale": vec(2048, scale=0.3),
        })
    return w


def _run_graph(g: Graph, out_name: str, inputs: dict[str, np.ndarray]) -> np.ndarray:
    model = h.make_model(
        h.make_graph(
            g.nodes,
            "test_shift",
            [h.make_tensor_value_info(k, 1, list(v.shape)) for k, v in inputs.items()],
            [h.make_tensor_value_info(out_name, 1, list(inputs["x"].shape))],
            list(g.params.values()),
        ),
        opset_imports=[h.make_opsetid("", 17)],
        ir_version=10,
    )
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    sess = ort.InferenceSession(model.SerializeToString(), opts, providers=["CPUExecutionProvider"])
    (out,) = sess.run(None, inputs)
    return out


def test_shift_conv_defaults_by_tower():
    assert Graph({}, "dit", 8).shift_conv is True
    assert Graph({}, "lm", 8).shift_conv is False
    assert Graph({}, "prompt", 8).shift_conv is False
    assert Graph({}, "lyrics", 8).shift_conv is False
    assert Graph({}, "dit", 8, shift_conv=False).shift_conv is False
    for bad_tower in ("lm", "prompt", "lyrics"):
        with pytest.raises(ValueError, match="shift_conv=True"):
            Graph({}, bad_tower, 8, shift_conv=True)


@pytest.mark.parametrize("layer_idx", [0, 1])
def test_shift_conv_gdn_equivalence(layer_idx: int):
    n = 32
    rng = np.random.default_rng(100 + layer_idx)
    x = rng.normal(scale=0.5, size=(n, 2048)).astype(np.float32)
    mask = np.zeros((n, 1), dtype=np.float32)
    mask[7:29, 0] = 1.0
    w = _fake_dit_layer_weights(layer_idx, seed=200 + layer_idx)
    inputs = {"x": x, "valid_mask": mask}

    g_ref = Graph(w, "dit", n, masked=True, shift_conv=False)
    out_ref = g_ref.layer("x", layer_idx)
    assert any(nd.op_type == "Conv" for nd in g_ref.nodes)

    g_shift = Graph(w, "dit", n, masked=True, shift_conv=True)
    out_shift = g_shift.layer("x", layer_idx)
    assert not any(nd.op_type == "Conv" for nd in g_shift.nodes)
    assert sum(1 for nd in g_shift.nodes if nd.op_type == "Pad") == 6
    # Shift block must emit zero Transpose ops between the Pad nodes and final Concat(axis=1).
    pad_indices = [i for i, nd in enumerate(g_shift.nodes) if nd.op_type == "Pad"]
    concat_idx = next(
        i
        for i, nd in enumerate(g_shift.nodes)
        if i > pad_indices[-1] and nd.op_type == "Concat"
    )
    assert all(nd.op_type != "Transpose" for nd in g_shift.nodes[pad_indices[0] : concat_idx + 1])

    y_ref = _run_graph(g_ref, out_ref, inputs)
    y_shift = _run_graph(g_shift, out_shift, inputs)
    max_abs = float(np.max(np.abs(y_shift - y_ref)))
    cos = _cosine(y_shift, y_ref)
    assert max_abs < 1e-5, f"layer {layer_idx}: max_abs={max_abs}"
    assert cos > 0.999999, f"layer {layer_idx}: cos={cos}"
    np.testing.assert_array_equal(y_shift[:7], 0.0)
    np.testing.assert_array_equal(y_shift[29:], 0.0)


def test_shift_conv_dit2_refine_equivalence():
    n, frames = 32, 16
    rng = np.random.default_rng(303)
    x = rng.normal(scale=0.5, size=(n, 2048)).astype(np.float32)
    mask = np.zeros((n, 1), dtype=np.float32)
    mask[4:, 0] = 1.0
    w = {}
    w.update(_fake_dit_layer_weights(18, seed=401, with_refine=True))
    w.update(_fake_dit_layer_weights(19, seed=402, with_refine=True))
    inputs = {"x": x, "valid_mask": mask}

    g_ref = Graph(w, "dit", n, frames=frames, masked=True, shift_conv=False)
    y_ref_name = g_ref.layer(g_ref.layer("x", 18), 19)

    g_shift = Graph(w, "dit", n, frames=frames, masked=True, shift_conv=True)
    y_shift_name = g_shift.layer(g_shift.layer("x", 18), 19)

    assert not any(nd.op_type == "Conv" for nd in g_shift.nodes)
    # Zero 2D Concat(axis=0) regression in refine() (or anywhere in dit2).
    for nd in g_shift.nodes:
        if nd.op_type == "Concat":
            axis_attr = next((a.i for a in nd.attribute if a.name == "axis"), None)
            assert axis_attr != 0, f"unexpected Concat(axis=0) node: {nd.name}"

    y_ref = _run_graph(g_ref, y_ref_name, inputs)
    y_shift = _run_graph(g_shift, y_shift_name, inputs)
    max_abs = float(np.max(np.abs(y_shift - y_ref)))
    cos = _cosine(y_shift, y_ref)
    assert max_abs < 1e-5, f"dit2 (18+19): max_abs={max_abs}"
    assert cos > 0.999999, f"dit2 (18+19): cos={cos}"


def test_shift_conv_respects_custom_conv_window():
    n = 16
    w = _fake_dit_layer_weights(0, seed=505)

    class _CustomWindowGraph(Graph):
        def conv_window(self, projected):
            return projected, [0, 0, 0, 0], n + 3

    g = _CustomWindowGraph(w, "dit", n, shift_conv=True)
    g.layer("x", 0)
    assert any(nd.op_type == "Conv" for nd in g.nodes)
