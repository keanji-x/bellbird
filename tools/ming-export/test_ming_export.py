"""Unit tests for self-contained Ming 0.5B export and packing helpers."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

EXPORT_DIR = Path(__file__).resolve().parent
PACKER_DIR = EXPORT_DIR.parent / "qtts-packer"
for p in (str(EXPORT_DIR), str(PACKER_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import pack as pack_mod  # noqa: E402


class _FakeTokenizer:
    def __init__(self, *, omit: str | None = None):
        self.specials = {
            "<|im_start|>": 151644,
            "<|im_end|>": 151645,
            "<|vision_start|>": 151652,
            "<|vision_pad|>": 151654,
            "<|vision_end|>": 151653,
            "<audio>": 151706,
        }
        if omit:
            self.specials.pop(omit, None)
        self.encoded_texts: list[str] = []

    def token_to_id(self, tok: str):
        return self.specials.get(tok)

    def encode(self, text: str, add_special_tokens: bool = False):
        assert add_special_tokens is False
        self.encoded_texts.append(text)
        # Stable byte-level token IDs well below special token range.
        return [b + 10 for b in text.encode("utf-8")]


def test_build_ip_prompt_and_multi_voice_config():
    tok = _FakeTokenizer()
    single = pack_mod.build_model_config(tok, pack_mod.DEFAULT_VOICES)
    assert set(single.keys()) == {"prefix", "suffix", "speaker_pad"}
    assert single["prefix"][single["speaker_pad"]] == 151654
    assert single["prefix"][0] == 151644
    assert single["suffix"][-2:] == [151645, 151706]
    # Verify assistant JSON payload contains the exact IP name.
    assistant_text = tok.encoded_texts[-1]
    assert assistant_text.startswith("assistant\n")
    payload = json.loads(assistant_text.removeprefix("assistant\n"))
    assert payload["audio_sequence"][0]["IP"] == "灵小柔"

    v1 = pack_mod.parse_voice_spec("lingxiaorou:灵小柔")
    v2 = pack_mod.parse_voice_spec("qingfeng:青风:青风主播")
    multi = pack_mod.build_model_config(_FakeTokenizer(), (v1, v2), seed=4242)
    assert multi["seed"] == 4242
    assert set(multi["prompts"].keys()) == {"lingxiaorou", "qingfeng"}
    assert multi["prompts"]["lingxiaorou"]["prefix"] == multi["prompts"]["qingfeng"]["prefix"]
    assert multi["prompts"]["lingxiaorou"]["suffix"] != multi["prompts"]["qingfeng"]["suffix"]

    with pytest.raises(ValueError, match="missing required special token"):
        pack_mod.build_ip_prompt(_FakeTokenizer(omit="<audio>"), "灵小柔")

    with pytest.raises(ValueError, match="duplicate voice_id"):
        pack_mod.build_model_config(_FakeTokenizer(), (v1, v1))

    with pytest.raises(ValueError, match="invalid --voice"):
        pack_mod.parse_voice_spec("bad_spec")

    # Seed bounds must match Rust u64 exactly.
    assert pack_mod.build_model_config(_FakeTokenizer(), (v1,), seed=0)["seed"] == 0
    assert (
        pack_mod.build_model_config(_FakeTokenizer(), (v1,), seed=(1 << 64) - 1)["seed"]
        == (1 << 64) - 1
    )
    for bad_seed in (-1, 1 << 64, True):
        with pytest.raises(ValueError, match="seed must fit in u64"):
            pack_mod.build_model_config(_FakeTokenizer(), (v1,), seed=bad_seed)


def test_frame_export_adds_rank1_time_squeeze(tmp_path: Path):
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper
    import frame as frame_mod

    latent = helper.make_tensor_value_info("z", TensorProto.FLOAT, [1, 1, 64])
    t = helper.make_tensor_value_info("t", TensorProto.FLOAT, [])
    cond = helper.make_tensor_value_info("c", TensorProto.FLOAT, [1, 1, 896])
    prev = helper.make_tensor_value_info("p", TensorProto.FLOAT, [1, 1, 64])
    guid = helper.make_tensor_value_info("g", TensorProto.FLOAT, [1])
    out = helper.make_tensor_value_info("v", TensorProto.FLOAT, [1, 1, 64])
    node = helper.make_node("Add", ["z", "t"], ["v"])
    graph = helper.make_graph([node], "toy_dit", [latent, t, cond, prev, guid], [out])
    src = tmp_path / "guided.fixed.onnx"
    dst = tmp_path / "ming.dit.onnx"
    onnx.save(
        helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9),
        src,
    )

    frame_mod.export(
        src,
        dst,
        ["latent", "time", "condition", "previous", "guidance"],
        ["velocity"],
        time_input=True,
    )
    loaded = onnx.load(dst)
    onnx.checker.check_model(loaded)
    assert [i.name for i in loaded.graph.input] == [
        "latent",
        "time",
        "condition",
        "previous",
        "guidance",
    ]
    assert [d.dim_value for d in loaded.graph.input[1].type.tensor_type.shape.dim] == [1]
    assert loaded.graph.node[0].op_type == "Squeeze"
    assert list(loaded.graph.node[0].input) == ["time"]
    assert list(loaded.graph.node[0].output) == ["scalar_time"]
    assert np.array_equal(loaded.graph.node[1].input, ["latent", "scalar_time"])


def test_decode_math_and_capacity_helpers():
    import decode as decode_mod

    assert decode_mod.DEFAULT_CAPACITY == 383
    assert len(decode_mod.EXPECTED_LAYER_OPS) == 61

    cos, sin = decode_mod.rope_cos_sin(154)
    assert cos.shape == (1, 64) and sin.shape == (1, 64)
    assert cos.dtype == np.float32 and sin.dtype == np.float32
    np.testing.assert_allclose(cos * cos + sin * sin, 1.0, atol=1e-6)
    np.testing.assert_array_equal(cos[0, :32], cos[0, 32:])
    np.testing.assert_array_equal(sin[0, :32], sin[0, 32:])

    mask = decode_mod.make_decode_mask(154, capacity=383)
    assert mask.shape == (1, 1, 1, 384)
    assert np.all(mask[0, 0, 0, :154] == 0.0)
    assert np.all(mask[0, 0, 0, 154:383] == -10000.0)
    assert mask[0, 0, 0, 383] == 0.0

    past = np.arange(1 * 16 * 255 * 64, dtype=np.float32).reshape(1, 16, 255, 64)
    padded = decode_mod.pad_past_kv(past, 383)
    assert padded.shape == (1, 16, 383, 64)
    np.testing.assert_array_equal(padded[:, :, :255, :], past)
    assert np.all(padded[:, :, 255:, :] == 0.0)

    with pytest.raises(ValueError, match="cannot shrink"):
        decode_mod.pad_past_kv(past, 128)
    with pytest.raises(ValueError, match="positive integer"):
        decode_mod.validate_capacity(0)
    with pytest.raises(ValueError, match="positive integer"):
        decode_mod.validate_capacity(True)
    with pytest.raises(ValueError, match="context limit"):
        decode_mod.validate_capacity(1025)
    with pytest.raises(ValueError, match="out of range"):
        decode_mod.make_decode_mask(383, capacity=383)


def test_w8a16_block_qdq_rewrite_and_decode_resize(tmp_path: Path):
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper, numpy_helper
    import decode as decode_mod
    import htp_ops

    # 1. Shared block-wise W8A16 QDQ rewrite preserves fp16_slots and splits INT8 vs UINT16.
    rng = np.random.default_rng(7)
    w_big = rng.standard_normal((128, 128)).astype(np.float32) * 0.1
    b_small = np.linspace(-0.2, 0.2, 128, dtype=np.float32)
    nodes = [
        helper.make_node("MatMul", ["x", "w_big"], ["n0"]),
        helper.make_node("Add", ["n0", "b_small"], ["n1"]),
        helper.make_node("Add", ["n1", "mask"], ["n2"]),  # slot 2 kept in FP16
        helper.make_node("Sigmoid", ["n2"], ["y"]),  # slot 3 unsigned fixed-unit
    ]
    graph = helper.make_graph(
        nodes,
        "mini_block",
        [
            helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 128]),
            helper.make_tensor_value_info("mask", TensorProto.FLOAT, [1, 128]),
        ],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 128])],
        [
            numpy_helper.from_array(w_big, "w_big"),
            numpy_helper.from_array(b_small, "b_small"),
        ],
    )
    import copy
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
    model_bad = copy.deepcopy(model)
    htp_ops.quantize_block_w8a16_qdq(
        model,
        block_op_count=4,
        core_node_count=4,
        input_peaks={"x": 2.0},
        node_peaks={"n0": 3.0, "n1": 3.5},
        fp16_slots=(2,),
        unsigned_slots=(3,),
        fixed_unit_slots=(3,),
    )
    onnx.checker.check_model(model)
    inits = {i.name: numpy_helper.to_array(i) for i in model.graph.initializer}
    assert inits["w_big_q"].dtype == np.int8 and inits["w_big_s"].shape == (128,)
    assert inits["b_small_q"].dtype == np.uint16
    assert inits["x_dq_z"] == np.uint16(32768)
    assert inits["y_z"] == np.uint16(0)
    assert "mask_dq_z" not in inits  # mask stays FP16
    assert any(o.domain == "com.microsoft" for o in model.opset_import)

    # Missing calibration peak fails closed.
    with pytest.raises(ValueError, match="missing activation calibration peak"):
        htp_ops.quantize_block_w8a16_qdq(
            model_bad,
            block_op_count=4,
            core_node_count=4,
            input_peaks={"x": 2.0},
            node_peaks={"n0": 3.0},
        )

    # 2. Build a real 4-layer decode shard at cap=255, resize to cap=383, and verify invariants.
    def _layer() -> dict[str, np.ndarray]:
        return {
            "input_layernorm.weight": np.ones(896, dtype=np.float32),
            "post_attention_layernorm.weight": np.ones(896, dtype=np.float32),
            "self_attn.q_proj.weight": np.zeros((896, 896), dtype=np.float32),
            "self_attn.q_proj.bias": np.zeros(896, dtype=np.float32),
            "self_attn.k_proj.weight": np.zeros((128, 896), dtype=np.float32),
            "self_attn.k_proj.bias": np.zeros(128, dtype=np.float32),
            "self_attn.v_proj.weight": np.zeros((128, 896), dtype=np.float32),
            "self_attn.v_proj.bias": np.zeros(128, dtype=np.float32),
            "self_attn.o_proj.weight": np.zeros((896, 896), dtype=np.float32),
            "mlp.gate_proj.weight": np.zeros((4864, 896), dtype=np.float32),
            "mlp.up_proj.weight": np.zeros((4864, 896), dtype=np.float32),
            "mlp.down_proj.weight": np.zeros((896, 4864), dtype=np.float32),
        }

    # Tiny check: verify shrink rejection & full resize using lightweight synthetic shard.
    src_255 = tmp_path / "dec0.255.onnx"
    dst_383 = tmp_path / "dec0.383.onnx"
    decode_mod.build_decode_shard([_layer() for _ in range(4)], src_255, capacity=255)
    decode_mod.resize_decode_capacity(src_255, dst_383, 383)
    resized = onnx.load(str(dst_383), load_external_data=False)
    past_inp = next(i for i in resized.graph.input if i.name == "past")
    mask_inp = next(i for i in resized.graph.input if i.name == "mask")
    assert [d.dim_value for d in past_inp.type.tensor_type.shape.dim] == [1, 16, 383, 64]
    assert [d.dim_value for d in mask_inp.type.tensor_type.shape.dim] == [1, 1, 1, 384]
    assert [o.name for o in resized.graph.output] == ["hidden", "kv"]
    with pytest.raises(ValueError, match="cannot shrink"):
        decode_mod.resize_decode_capacity(dst_383, tmp_path / "bad.onnx", 255)

