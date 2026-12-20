"""Unit tests for shared QNN exporter helpers in export_common.py."""
from __future__ import annotations

import math
import os
import sys

import numpy as np
import pytest

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from export_common import (
    build_longrope_tables,
    default_voxcpm2_hf_dir,
    make_int4_initializer,
    pack_int4_bytes,
)


def test_default_voxcpm2_hf_dir_respects_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VOXCPM2_HF_DIR", raising=False)
    assert default_voxcpm2_hf_dir() == "./voxcpm2-hf"
    monkeypatch.setenv("VOXCPM2_HF_DIR", "/custom/models/voxcpm2")
    assert default_voxcpm2_hf_dir() == "/custom/models/voxcpm2"


def test_build_longrope_tables_shape_and_identities() -> None:
    head_dim = 128
    seq_len = 16
    max_pos = 131072
    orig_max_pos = 32768
    short_factor = [1.0 + 0.05 * i for i in range(head_dim // 2)]

    cos, sin = build_longrope_tables(
        head_dim=head_dim,
        seq_len=seq_len,
        rope_theta=10000.0,
        max_pos=max_pos,
        orig_max_pos=orig_max_pos,
        short_factor=short_factor,
    )

    assert cos.shape == (1, 1, seq_len, head_dim)
    assert sin.shape == (1, 1, seq_len, head_dim)
    assert cos.dtype == np.float32
    assert sin.dtype == np.float32
    assert np.all(np.isfinite(cos))
    assert np.all(np.isfinite(sin))

    expected_scale = math.sqrt(1.0 + math.log(max_pos / orig_max_pos) / math.log(orig_max_pos))
    # Position 0 has angle 0 => cos = scaling_factor, sin = 0
    np.testing.assert_allclose(cos[0, 0, 0, :], expected_scale, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(sin[0, 0, 0, :], 0.0, atol=1e-7)

    # First and second halves repeat identical frequencies
    half = head_dim // 2
    np.testing.assert_array_equal(cos[..., :half], cos[..., half:])
    np.testing.assert_array_equal(sin[..., :half], sin[..., half:])

    # cos^2 + sin^2 == scaling_factor^2 everywhere
    np.testing.assert_allclose(cos**2 + sin**2, expected_scale**2, rtol=1e-5, atol=1e-5)


def test_pack_int4_bytes_even_and_odd() -> None:
    # Even count: [-8, 7, -1, 0] -> nibbles [0x8, 0x7, 0xF, 0x0] -> bytes [0x78, 0x0F]
    arr_even = np.array([[-8, 7], [-1, 0]], dtype=np.int8)
    assert pack_int4_bytes(arr_even) == bytes([0x78, 0x0F])

    # Odd count: [3, -2, 5] -> nibbles [0x3, 0xE, 0x5, 0x0] -> bytes [0xE3, 0x05]
    arr_odd = np.array([3, -2, 5], dtype=np.int8)
    assert pack_int4_bytes(arr_odd) == bytes([0xE3, 0x05])


def test_make_int4_initializer_tensor_proto() -> None:
    onnx = pytest.importorskip("onnx")

    arr = np.array([[-8, 7, -1], [0, 3, -2]], dtype=np.int8)
    proto = make_int4_initializer("w_q", arr)
    assert proto.name == "w_q"
    assert proto.data_type == onnx.TensorProto.INT4
    assert list(proto.dims) == [2, 3]
    assert proto.raw_data == bytes([0x78, 0x0F, 0xE3])

    odd_arr = np.array([5, -4, 7], dtype=np.int8)
    odd_proto = make_int4_initializer("w_odd", odd_arr)
    assert list(odd_proto.dims) == [3]
    assert odd_proto.raw_data == bytes([0xC5, 0x07])


def test_htp_ops_pure_quant_and_prescale_helpers() -> None:
    pytest.importorskip("onnx")
    import htp_ops

    scale_u16, zp_u16 = htp_ops.compute_act_qparams_from_range(-1.0, 1.0, "uint16")
    assert scale_u16.dtype == np.float32
    assert zp_u16.dtype == np.uint16
    assert np.isclose(scale_u16, 2.0 / 65535.0, rtol=1e-6)
    assert int(zp_u16) == 32768

    scale_u8, zp_u8 = htp_ops.compute_act_qparams_from_range(0.0, 255.0, "uint8")
    assert zp_u8.dtype == np.uint8
    assert np.isclose(scale_u8, 1.0, rtol=1e-6)
    assert int(zp_u8) == 0

    with pytest.raises(ValueError, match="dtype_act"):
        htp_ops.compute_act_qparams_from_range(0.0, 1.0, "int8")
    with pytest.raises(ValueError, match="dtype_act"):
        htp_ops.compute_act_qparams([], "int8", fixed_range=(-1.0, 1.0))

    arrs = [np.array([-2.0, 0.0, 3.0], dtype=np.float32)]
    s_auto, z_auto = htp_ops.compute_act_qparams(arrs, "uint16", headroom=1.1)
    s_ref, z_ref = htp_ops.compute_act_qparams_from_range(-2.2, 3.3, "uint16")
    assert s_auto == s_ref and z_auto == z_ref

    s_fix, z_fix = htp_ops.compute_act_qparams([], "uint8", fixed_range=(-1.0, 1.0))
    s_fix_ref, z_fix_ref = htp_ops.compute_act_qparams_from_range(-1.0, 1.0, "uint8")
    assert s_fix == s_fix_ref and z_fix == z_fix_ref

    rng = np.random.default_rng(7)
    w_nk = rng.normal(0.0, 0.5, (16, 64)).astype(np.float32)

    wq8, ws8, wz8 = htp_ops.quantize_weight_per_channel(w_nk, bits=8)
    assert wq8.shape == (64, 16) and wq8.dtype == np.int8
    assert ws8.shape == (16,) and ws8.dtype == np.float32
    assert wz8.shape == (16,) and np.all(wz8 == 0)
    assert np.all(np.abs(wq8) <= 127)

    wq4, ws4, wz4 = htp_ops.quantize_weight_per_channel(w_nk, bits=4)
    assert wq4.shape == (64, 16) and wq4.dtype == np.int8
    assert ws4.shape == (16,) and wz4.shape == (16,)
    assert np.all(np.abs(wq4) <= 7)

    with pytest.raises(ValueError, match="bits"):
        htp_ops.quantize_weight_per_channel(w_nk, bits=16)

    wb, sb, zb = htp_ops.quantize_weight_int4_block32(w_nk, block_size=32)
    assert wb.shape == (64, 16) and wb.dtype == np.int8
    assert sb.shape == (2, 16) and sb.dtype == np.float32
    assert zb.shape == (2, 16) and np.all(zb == 0)
    assert np.all(np.abs(wb) <= 7)

    with pytest.raises(ValueError, match="divisible"):
        htp_ops.quantize_weight_int4_block32(np.zeros((4, 30), dtype=np.float32), block_size=32)
    with pytest.raises(ValueError, match="block_size"):
        htp_ops.quantize_weight_int4_block32(np.zeros((4, 32), dtype=np.float32), block_size=16)

    # Golden hand-computed test: zero channel, near-zero 4e-8 channel (min_scale 1e-8 vs 1e-7), normal channel.
    w_golden = np.array([[0.0, 0.0], [4e-8, -2e-8], [0.7, -0.3]], dtype=np.float32)
    q_default, s_default, z_default = htp_ops.quantize_weight_per_channel(w_golden, bits=4)
    np.testing.assert_array_equal(q_default, np.array([[0, 0, 7], [0, 0, -3]], dtype=np.int8))
    np.testing.assert_allclose(s_default, np.array([1e-7, 1e-7, 0.1], dtype=np.float32), rtol=1e-6)
    np.testing.assert_array_equal(z_default, np.zeros((3,), dtype=np.int8))

    q_locenc, s_locenc, z_locenc = htp_ops.quantize_weight_per_channel(w_golden, bits=4, min_scale=1e-8)
    np.testing.assert_array_equal(q_locenc, np.array([[0, 4, 7], [0, -2, -3]], dtype=np.int8))
    np.testing.assert_allclose(s_locenc, np.array([1e-8, 1e-8, 0.1], dtype=np.float32), rtol=1e-6)
    np.testing.assert_array_equal(z_locenc, np.zeros((3,), dtype=np.int8))

    # Input validation guards across pure numerical helpers.
    for bad_lo, bad_hi in ((float("inf"), 1.0), (0.0, float("nan")), (2.0, 1.0)):
        with pytest.raises(ValueError, match="Invalid activation range"):
            htp_ops.compute_act_qparams_from_range(bad_lo, bad_hi, "uint16")
    for bad_arrs in ([], [np.array([], dtype=np.float32)], [np.array([0.0, float("nan")], dtype=np.float32)]):
        with pytest.raises(ValueError, match="Calibration arrays"):
            htp_ops.compute_act_qparams(bad_arrs, "uint16")
    for bad_w in (
        np.array([1.0, 2.0], dtype=np.float32),
        np.zeros((0, 32), dtype=np.float32),
        np.full((4, 32), float("nan"), dtype=np.float32),
    ):
        with pytest.raises(ValueError, match="w_nk"):
            htp_ops.quantize_weight_per_channel(bad_w, bits=8)
        with pytest.raises(ValueError, match="w_nk"):
            htp_ops.quantize_weight_int4_block32(bad_w, block_size=32)
    for bad_ms in (0.0, -1e-7, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="min_scale"):
            htp_ops.quantize_weight_per_channel(w_golden, bits=4, min_scale=bad_ms)
    for bad_in in (-1.0, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="input_max"):
            htp_ops.compute_fp16_rmsnorm_prescale(bad_in, 1e-6)
    with pytest.raises(ValueError, match="eps"):
        htp_ops.compute_fp16_rmsnorm_prescale(1.0, -1e-6)
    with pytest.raises(ValueError, match="max_safe"):
        htp_ops.compute_fp16_rmsnorm_prescale(1.0, 1e-6, max_safe=0.0)

    sc1, ep1 = htp_ops.compute_fp16_rmsnorm_prescale(100.0, 1e-6)
    assert sc1 == 1.0 and ep1 == 1e-6
    sc2, ep2 = htp_ops.compute_fp16_rmsnorm_prescale(500.0, 1e-6)
    assert sc2 == 0.25 and np.isclose(ep2, 1e-6 * 0.25 * 0.25)


def _run_builder_graph(
    builder: object,
    inputs: list,
    outputs: list,
    feed: dict[str, np.ndarray],
    *,
    opset: int = 21,
) -> list[np.ndarray]:
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")

    opsets = [onnx.helper.make_opsetid("", opset), onnx.helper.make_opsetid("com.microsoft", 1)]
    graph = onnx.helper.make_graph(builder.nodes, "test_htp_ops", inputs, outputs, builder.inits)
    model = onnx.helper.make_model(graph, opset_imports=opsets)
    model.ir_version = 10 if opset >= 21 else 9
    onnx.checker.check_model(model, full_check=True)
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    # Test the emitted ONNX operators verbatim (disable CPU EP QDQ fusion).
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    sess = ort.InferenceSession(model.SerializeToString(), sess_options=so, providers=["CPUExecutionProvider"])
    return sess.run(None, feed)


def test_htp_graph_builder_linear_ops() -> None:
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    import htp_ops

    h = onnx.helper
    rng = np.random.default_rng(123)
    x = rng.normal(0.0, 0.5, (4, 64)).astype(np.float32)
    w = rng.normal(0.0, 0.2, (16, 64)).astype(np.float32)
    bias = rng.normal(0.0, 0.1, (16,)).astype(np.float32)
    out_qp = htp_ops.compute_act_qparams_from_range(-4.0, 4.0, "uint16")

    b = htp_ops.HtpGraphBuilder()
    y_f = b.float_linear("x", w, "fl")
    y_fb = b.float_linear("x", w, "flb", bias=bias, weight_scale=0.5)
    y_q8 = b.qlinear("x", w, "q8", bits=8, bias=bias, out_qparams=out_qp)
    y_q4 = b.qlinear("x", w, "q4", bits=4, bias=bias, out_qparams=out_qp)
    y_q4b = b.qlinear("x", w, "q4b", bits=4, block_size=32, bias=bias, out_qparams=out_qp)

    with pytest.raises(ValueError, match="bits"):
        b.qlinear("x", w, "bad_bits", bits=3)
    with pytest.raises(ValueError, match="block_size"):
        b.qlinear("x", w, "bad_bs", bits=4, block_size=64)
    with pytest.raises(ValueError, match="only supported for bits=4"):
        b.qlinear("x", w, "bad_combo", bits=8, block_size=32)

    b_dup = htp_ops.HtpGraphBuilder()
    b_dup.add_const("dup", np.array([1.0], np.float32))
    with pytest.raises(ValueError, match="Duplicate"):
        b_dup.add_const("dup", np.array([2.0], np.float32))

    outs = _run_builder_graph(
        b,
        [h.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [4, 64])],
        [h.make_tensor_value_info(name, onnx.TensorProto.FLOAT, [4, 16]) for name in (y_f, y_fb, y_q8, y_q4, y_q4b)],
        {"x": x},
    )

    def sim_qdq(arr: np.ndarray, scale: np.float32, zp: np.uint16) -> np.ndarray:
        q = np.clip(np.rint(arr / np.float32(scale)) + float(zp), 0, 65535)
        return ((q - float(zp)) * np.float32(scale)).astype(np.float32)

    ref_f = x @ w.T
    ref_fb = x @ (w * 0.5).T + bias
    wq8, ws8, _ = htp_ops.quantize_weight_per_channel(w, bits=8)
    wq4, ws4, _ = htp_ops.quantize_weight_per_channel(w, bits=4)
    wb, sb, _ = htp_ops.quantize_weight_int4_block32(w, block_size=32)
    ref_q8 = sim_qdq(x @ (wq8.astype(np.float32) * ws8[None, :]) + bias, *out_qp)
    ref_q4 = sim_qdq(x @ (wq4.astype(np.float32) * ws4[None, :]) + bias, *out_qp)
    wb_dq = (wb.reshape(2, 32, 16).astype(np.float32) * sb[:, None, :]).reshape(64, 16)
    ref_q4b = sim_qdq(x @ wb_dq + bias, *out_qp)

    np.testing.assert_allclose(outs[0], ref_f, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(outs[1], ref_fb, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(outs[2], ref_q8, rtol=2e-4, atol=2e-4)
    np.testing.assert_allclose(outs[3], ref_q4, rtol=2e-4, atol=2e-4)
    np.testing.assert_allclose(outs[4], ref_q4b, rtol=2e-4, atol=2e-4)
    assert np.corrcoef(outs[3].ravel(), (ref_f + bias).ravel())[0, 1] > 0.99
    assert np.corrcoef(outs[4].ravel(), (ref_f + bias).ravel())[0, 1] > 0.99


@pytest.mark.parametrize("opset", [17, 21])
@pytest.mark.parametrize("use_prescale", [False, True])
def test_htp_graph_builder_rmsnorm(opset: int, use_prescale: bool) -> None:
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    import htp_ops

    h = onnx.helper
    rng = np.random.default_rng(99)
    scale = 500.0 if use_prescale else 1.0
    x = (rng.normal(0.0, 1.0, (4, 32)) * scale).astype(np.float32)
    g = rng.uniform(0.5, 1.5, (32,)).astype(np.float32)
    eps = 1e-5

    b = htp_ops.HtpGraphBuilder()
    eps_c = b.add_const("eps", np.array(eps, dtype=np.float32))
    axes_c = b.add_const("axes", np.array([-1], dtype=np.int64)) if opset >= 21 else None
    prescale = htp_ops.compute_fp16_rmsnorm_prescale(float(np.max(np.abs(x))), eps) if use_prescale else None
    y = b.rmsnorm("x", g, "rn", eps_const=eps_c, axes_const=axes_c, prescale=prescale)

    (out,) = _run_builder_graph(
        b,
        [h.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [4, 32])],
        [h.make_tensor_value_info(y, onnx.TensorProto.FLOAT, [4, 32])],
        {"x": x},
        opset=opset,
    )
    ref = x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * g
    np.testing.assert_allclose(out, ref, rtol=1e-5, atol=1e-5)


def test_htp_graph_builder_rope_and_residual_add_qdq() -> None:
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    import htp_ops

    h = onnx.helper
    rng = np.random.default_rng(321)
    seq, heads, hd, hidden = 16, 4, 8, 32
    x4 = rng.normal(0.0, 1.0, (1, heads, seq, hd)).astype(np.float32)
    ang = rng.uniform(-np.pi, np.pi, (1, 1, seq, hd)).astype(np.float32)
    cos_t, sin_t = np.cos(ang), np.sin(ang)

    b = htp_ops.HtpGraphBuilder()
    sl_0 = b.add_const("sl_0", np.array([0], dtype=np.int64))
    sl_half = b.add_const("sl_half", np.array([hd // 2], dtype=np.int64))
    sl_hd = b.add_const("sl_hd", np.array([hd], dtype=np.int64))
    sl_ax3 = b.add_const("sl_ax3", np.array([3], dtype=np.int64))
    neg_one = b.add_const("neg_one", np.array(-1.0, dtype=np.float32))
    y_rope = b.apply_rope(
        "x4", "cos_t", "sin_t", "rp",
        sl_0=sl_0, sl_half=sl_half, sl_hd=sl_hd, sl_ax3=sl_ax3, neg_one=neg_one,
    )
    (out_rope,) = _run_builder_graph(
        b,
        [
            h.make_tensor_value_info("x4", onnx.TensorProto.FLOAT, [1, heads, seq, hd]),
            h.make_tensor_value_info("cos_t", onnx.TensorProto.FLOAT, [1, 1, seq, hd]),
            h.make_tensor_value_info("sin_t", onnx.TensorProto.FLOAT, [1, 1, seq, hd]),
        ],
        [h.make_tensor_value_info(y_rope, onnx.TensorProto.FLOAT, [1, heads, seq, hd])],
        {"x4": x4, "cos_t": cos_t, "sin_t": sin_t},
    )
    rot = np.concatenate([-x4[..., hd // 2 :], x4[..., : hd // 2]], axis=3)
    ref_rope = x4 * cos_t + rot * sin_t
    np.testing.assert_allclose(out_rope, ref_rope, rtol=1e-6, atol=1e-6)

    lhs = rng.normal(0.0, 1.0, (seq, hidden)).astype(np.float32)
    rhs = rng.normal(0.0, 1.0, (seq, hidden)).astype(np.float32)
    qp = htp_ops.compute_act_qparams_from_range(-6.0, 6.0, "uint16")
    br = htp_ops.HtpGraphBuilder()
    s4 = br.add_const("shape_s_1_1_h", np.array([seq, 1, 1, hidden], dtype=np.int64))
    s2 = br.add_const("shape_1_h", np.array([seq, hidden], dtype=np.int64))
    y_2d = br.residual_add_qdq("lhs", "rhs", "r2d", "r2dq", out_qparams=qp)
    y_4d = br.residual_add_qdq("lhs", "rhs", "r4d", "r4dq", out_qparams=qp, shape_4d=s4, shape_2d=s2)
    with pytest.raises(ValueError, match="both be provided"):
        br.residual_add_qdq("lhs", "rhs", "bad1", "bad1q", out_qparams=qp, shape_4d=s4)
    with pytest.raises(ValueError, match="both be provided"):
        br.residual_add_qdq("lhs", "rhs", "bad2", "bad2q", out_qparams=qp, shape_2d=s2)

    out_2d, out_4d = _run_builder_graph(
        br,
        [
            h.make_tensor_value_info("lhs", onnx.TensorProto.FLOAT, [seq, hidden]),
            h.make_tensor_value_info("rhs", onnx.TensorProto.FLOAT, [seq, hidden]),
        ],
        [
            h.make_tensor_value_info(y_2d, onnx.TensorProto.FLOAT, [seq, hidden]),
            h.make_tensor_value_info(y_4d, onnx.TensorProto.FLOAT, [seq, hidden]),
        ],
        {"lhs": lhs, "rhs": rhs},
    )
    np.testing.assert_array_equal(out_2d, out_4d)
    by_out = {n.output[0]: n for n in br.nodes}
    assert list(by_out["r4d"].input) == ["r4d_lhs_4d", "r4d_rhs_4d"]
    assert by_out["r4d_dq_2d"].op_type == "Reshape"
