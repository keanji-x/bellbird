"""Fast unit tests for `tools/litert-export/export_ming_litert.py` (no external weights needed)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("onnx")
pytest.importorskip("flatbuffers")
pytest.importorskip("ai_edge_litert")

import onnx
from onnx import TensorProto, helper, numpy_helper

SCRIPT_PATH = Path(__file__).resolve().parent / "export_ming_litert.py"


def _load_exporter():
    spec = importlib.util.spec_from_file_location("export_ming_litert", SCRIPT_PATH)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


MOD = _load_exporter()


def _make_transformer_like_onnx() -> onnx.ModelProto:
    rng = np.random.default_rng(7)
    w = (rng.standard_normal((8, 16)) * 0.25).astype(np.float32)
    b = (rng.standard_normal((16,)) * 0.1).astype(np.float32)
    eps = np.array([1e-5], dtype=np.float32)
    two = np.array([2.0], dtype=np.float32)
    axes_m1 = np.array([-1], dtype=np.int64)
    scale_q = np.array(0.0001, dtype=np.float32)
    zp_q = np.array(32768, dtype=np.uint16)
    w_q = np.clip(np.round(w / 0.01), -127, 127).astype(np.int8)
    w_s = np.full((16,), 0.01, dtype=np.float32)
    w_z = np.zeros((16,), dtype=np.int8)

    nodes = [
        helper.make_node("QuantizeLinear", ["input", "scale_q", "zp_q"], ["x_q"]),
        helper.make_node("DequantizeLinear", ["x_q", "scale_q", "zp_q"], ["x_dq"]),
        helper.make_node("DequantizeLinear", ["w_q", "w_s", "w_z"], ["w_dq"], axis=1),
        helper.make_node("Pow", ["x_dq", "two"], ["x_sq"]),
        helper.make_node("ReduceMean", ["x_sq", "axes_m1"], ["x_mean"], keepdims=1),
        helper.make_node("Add", ["x_mean", "eps"], ["x_var"]),
        helper.make_node("Sqrt", ["x_var"], ["x_std"]),
        helper.make_node("Div", ["x_dq", "x_std"], ["x_norm"]),
        helper.make_node("MatMul", ["x_norm", "w_dq"], ["mm"]),
        helper.make_node("Add", ["mm", "b"], ["pre_act"]),
        helper.make_node("Sigmoid", ["pre_act"], ["sig"]),
        helper.make_node("Mul", ["pre_act", "sig"], ["silu"]),
        helper.make_node("Softmax", ["silu"], ["sm"], axis=-1),
        helper.make_node("Cast", ["sm"], ["output"], to=TensorProto.FLOAT),
    ]
    inits = [
        numpy_helper.from_array(w_q, "w_q"),
        numpy_helper.from_array(w_s, "w_s"),
        numpy_helper.from_array(w_z, "w_z"),
        numpy_helper.from_array(b, "b"),
        numpy_helper.from_array(eps, "eps"),
        numpy_helper.from_array(two, "two"),
        numpy_helper.from_array(axes_m1, "axes_m1"),
        numpy_helper.from_array(scale_q, "scale_q"),
        numpy_helper.from_array(zp_q, "zp_q"),
    ]
    graph = helper.make_graph(
        nodes,
        "mini_ming_wave",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [4, 8])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [4, 16])],
        inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)])
    model.ir_version = 10
    return model


@pytest.mark.parametrize("weight_dtype", ["fp32", "fp16", "int8"])
def test_convert_qdq_and_verify_builtin_only(tmp_path: Path, weight_dtype: str):
    onnx_model = _make_transformer_like_onnx()
    onnx_path = tmp_path / "mini.wave0.onnx"
    onnx.save(onnx_model, str(onnx_path))

    tfl_bytes, meta = MOD.convert_onnx_to_tflite(
        onnx_model,
        expected_inputs=("input",),
        expected_outputs=("output",),
        weight_dtype=weight_dtype,
    )
    assert tfl_bytes[4:8] == b"TFL3"
    assert meta["inputs"] == {"input": [4, 8]}
    assert meta["outputs"] == {"output": [4, 16]}
    assert "FULLY_CONNECTED" in meta["op_histogram"]

    tfl_path = tmp_path / "mini.wave0.tflite"
    tfl_path.write_bytes(tfl_bytes)

    audit = MOD.audit_tflite_builtin_only(tfl_path)
    assert audit["custom_ops"] == []
    assert audit["signature_inputs"] == ["input"]
    assert audit["signature_outputs"] == ["output"]

    # Check numerical parity against ONNX Runtime if installed.
    try:
        import onnxruntime  # noqa: F401
    except ImportError:
        return
    min_snr = 40.0 if weight_dtype in ("fp32", "fp16") else 25.0
    ver = MOD.verify_tflite_against_onnx(
        onnx_path, tfl_path, sg_name="mini.wave0", samples=2, min_snr_db=min_snr
    )
    assert ver["worst_snr_db"] >= min_snr


def _make_ming_time_onnx() -> onnx.ModelProto:
    node = helper.make_node
    constants = {
        "one": np.array([1], np.int64),
        "two": np.array([2], np.int64),
        "shape": np.array([1, 2, 256], np.int64),
        "scale": np.array([1000.0], np.float32),
        "freq": np.geomspace(1, 1e-4, 128, dtype=np.float32)[None, :],
    }
    nodes = [
        node("Squeeze", ["time"], ["scalar"]),
        node("Expand", ["scalar", "one"], ["step"]),
        node("Tile", ["step", "two"], ["pair"]),
        node("Unsqueeze", ["pair", "one"], ["column"]),
        node("Mul", ["column", "scale"], ["scaled"]),
        node("Mul", ["scaled", "freq"], ["phase"]),
        node("Sin", ["phase"], ["sin"]),
        node("Cos", ["phase"], ["cos"]),
        node("Concat", ["sin", "cos"], ["embedding"], axis=1),
        node("Reshape", ["embedding", "shape"], ["out"]),
    ]
    graph = helper.make_graph(
        nodes, "time_embedding",
        [helper.make_tensor_value_info("time", TensorProto.FLOAT, [1])],
        [helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 2, 256])],
        [numpy_helper.from_array(v, k) for k, v in constants.items()],
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)


def test_ming_dit_time_embedding_all_flow_steps():
    from ai_edge_litert.interpreter import Interpreter

    model = _make_ming_time_onnx()
    _, plain = MOD.convert_onnx_to_tflite(model)
    assert {"SIN", "COS"} <= plain["op_histogram"].keys()
    buf, meta = MOD.convert_onnx_to_tflite(model, ming_dit_time_lut=True)
    assert not {"SIN", "COS"}.intersection(meta["op_histogram"])
    assert meta["op_histogram"]["RESHAPE"] == 1  # Only the ordinary output reshape remains.
    interpreter = Interpreter(model_content=buf)
    interpreter.allocate_tensors()
    run = interpreter.get_signature_runner()
    freq = numpy_helper.to_array(model.graph.initializer[-1])
    lib = (SCRIPT_PATH.parents[2] / "crates/voice-ming/src/lib.rs").read_text(encoding="utf-8")
    assert f"pub const MAX_FLOW_STEPS: usize = {MOD._MAX_FLOW_STEPS};" in lib
    times = {j / n for n in range(1, MOD._MAX_FLOW_STEPS + 1) for j in range(n)}
    assert len(times) == 80
    for t in sorted(times):
        step = np.array([t], np.float32)
        phase = step * 1000 * freq
        row = np.concatenate([np.sin(phase), np.cos(phase)], axis=1)
        np.testing.assert_allclose(run(time=step)["out"], np.stack([row, row], axis=1), atol=1e-6)


def test_ming_dit_rejects_shared_time_branch():
    model = _make_ming_time_onnx()
    model.graph.node.append(helper.make_node("Add", ["out", "scalar"], ["shared"]))
    model.graph.output[0].name = "shared"
    with pytest.raises(ValueError, match="shared intermediate"):
        MOD.convert_onnx_to_tflite(model, ming_dit_time_lut=True)


def test_convert_rejects_mismatched_signature():
    onnx_model = _make_transformer_like_onnx()
    with pytest.raises(ValueError, match="Input mismatch"):
        MOD.convert_onnx_to_tflite(onnx_model, expected_inputs=("wrong",))
    with pytest.raises(ValueError, match="Output 'output' shape mismatch"):
        MOD.convert_onnx_to_tflite(
            onnx_model,
            expected_inputs=("input",),
            expected_outputs=("output",),
            expected_input_shapes={"input": (4, 8)},
            expected_output_shapes={"output": (4, 999)},
        )


def test_parity_metrics_rejects_nan_and_zero_samples(tmp_path: Path):
    ref_nan = np.array([1.0, np.nan], dtype=np.float32)
    got_ok = np.array([1.0, 2.0], dtype=np.float32)
    with pytest.raises(ValueError, match="ONNX reference"):
        MOD.compute_parity_metrics(ref_nan, got_ok)
    with pytest.raises(ValueError, match="TFLite inference"):
        MOD.compute_parity_metrics(got_ok, ref_nan)
    with pytest.raises(ValueError, match="samples must be >= 1"):
        MOD.verify_tflite_against_onnx(
            tmp_path / "a.onnx", tmp_path / "a.tflite", sg_name="ming.dit", samples=0
        )


def test_emit_bundle_manifest_writes_abi_v3_hashes(tmp_path: Path):
    f1 = tmp_path / "ming.dit.tflite"
    f1.write_bytes(b"TFL3_dummy")
    fp = "1a2af02c09f2b35b24005d87a872ce36"
    mpath = MOD.emit_bundle_manifest(
        tmp_path,
        target_tag="litert:npu",
        model_fp=fp,
        subgraphs=["ming.dit"],
        litert_version="2.5.0",
    )
    data = json.loads(mpath.read_text(encoding="utf-8"))
    assert data["schema_version"] == 1
    assert data["runtime_abi"] == 3
    assert data["backend_id"] == "litert"
    assert data["target_tag"] == "litert:npu"
    assert data["model_fp"] == fp
    assert data["runtime_compat"]["litert_version"] == "2.5.0"
    assert data["subgraphs"]["ming.dit"]["files"]["ming.dit.tflite"] == MOD.sha256_file(f1)


def test_normalize_slice_bounds_handles_negative_indices():
    begin, size = MOD._normalize_slice_bounds(
        [1, 16, 128, 64],
        np.array([0, -10]),
        np.array([128, -2]),
        np.array([2, -1]),
        np.array([1, 1]),
    )
    assert begin == [0, 0, 0, 54]
    assert size == [1, 16, 128, 8]


def test_canonical_20_subgraphs_decode_contract_and_source_resolution(tmp_path: Path):
    assert len(MOD.ALL_SUBGRAPHS) == 20
    assert MOD.ALL_SUBGRAPHS[0] == "ming.dit"
    assert MOD.ALL_SUBGRAPHS[-6:] == tuple(f"ming.dec{i}" for i in range(6))

    decode_rs = (
        Path(__file__).resolve().parents[2] / "crates" / "voice-ming" / "src" / "decode.rs"
    ).read_text(encoding="utf-8")
    assert "pub(super) const CAPACITY: usize = 383;" in decode_rs
    assert "const HEADS: usize = 16;" in decode_rs
    assert "const HEAD_DIM: usize = 64;" in decode_rs
    assert "const WIDTH: usize = 896;" in decode_rs

    for i in range(6):
        sg = f"ming.dec{i}"
        assert MOD.EXPECTED_SIGNATURES[sg] == (
            ("x", "past", "cos", "sin", "mask"),
            ("hidden", "kv"),
        )
        in_shapes, out_shapes = MOD.EXPECTED_SHAPES[sg]
        assert in_shapes == {
            "x": (1, 896),
            "past": (1, 16, 383, 64),
            "cos": (1, 64),
            "sin": (1, 64),
            "mask": (1, 1, 1, 384),
        }
        assert out_shapes == {"hidden": (1, 896), "kv": (1, 16, 1, 64)}

    core_dir = tmp_path / "core"
    dec_dir = tmp_path / "dec"
    core_dir.mkdir()
    dec_dir.mkdir()
    # Missing from both raises clearly.
    with pytest.raises(FileNotFoundError, match="ming.dec0.onnx"):
        MOD.resolve_onnx_source("ming.dec0", core_dir, None, None)
    # Fallback to core_src_dir when --decode-src-dir omitted.
    fallback = core_dir / "ming.dec0.onnx"
    fallback.write_bytes(b"core")
    assert MOD.resolve_onnx_source("ming.dec0", core_dir, None, None) == fallback
    # Explicit --decode-src-dir takes precedence over --core-src-dir.
    explicit = dec_dir / "ming.dec0.onnx"
    explicit.write_bytes(b"dec")
    assert MOD.resolve_onnx_source("ming.dec0", core_dir, None, dec_dir) == explicit
    # Missing inside explicit --decode-src-dir raises clearly instead of silently falling back.
    with pytest.raises(FileNotFoundError, match="ming.dec1.onnx"):
        MOD.resolve_onnx_source("ming.dec1", core_dir, None, dec_dir)

    # Causal mask matches decode.py: active slots 0.0, masked slots -10000.0, trailing current slot 0.0.
    mask0 = MOD._make_causal_mask((1, 1, 1, 384), 0)
    assert mask0.dtype == np.float32
    assert mask0.shape == (1, 1, 1, 384)
    assert np.all(mask0[..., :40] == 0.0)
    assert np.all(mask0[..., 40:383] == -10000.0)
    assert mask0[0, 0, 0, 383] == 0.0


def test_read_qtts_model_fp_validates_crc_and_version(tmp_path: Path):
    import struct
    import zlib

    fp = bytes.fromhex("1a2af02c09f2b35b24005d87a872ce36")
    meta = b'{"model_arch":"ming"}'
    hdr = bytearray(128)
    hdr[0:8] = b"QTTS0001"
    struct.pack_into("<II", hdr, 8, 1, 0)
    hdr[16:32] = fp
    struct.pack_into("<QQQQQQQQI", hdr, 32, 128, len(meta), 0, 0, 0, 0, 0, 0, 0)
    struct.pack_into("<I", hdr, 100, zlib.crc32(hdr[:100]) & 0xFFFFFFFF)

    good = tmp_path / "good.qtts"
    good.write_bytes(bytes(hdr) + meta)
    assert MOD.read_qtts_model_fp(good) == fp.hex()

    bad_crc_hdr = bytearray(hdr)
    bad_crc_hdr[100] ^= 0xFF
    bad_crc = tmp_path / "bad_crc.qtts"
    bad_crc.write_bytes(bytes(bad_crc_hdr) + meta)
    with pytest.raises(ValueError, match="CRC32"):
        MOD.read_qtts_model_fp(bad_crc)

    bad_ver_hdr = bytearray(hdr)
    struct.pack_into("<I", bad_ver_hdr, 8, 2)
    struct.pack_into("<I", bad_ver_hdr, 100, zlib.crc32(bad_ver_hdr[:100]) & 0xFFFFFFFF)
    bad_ver = tmp_path / "bad_ver.qtts"
    bad_ver.write_bytes(bytes(bad_ver_hdr) + meta)
    with pytest.raises(ValueError, match="Unsupported QTTS version"):
        MOD.read_qtts_model_fp(bad_ver)
