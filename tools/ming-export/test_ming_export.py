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
