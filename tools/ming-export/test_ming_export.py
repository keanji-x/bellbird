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


def test_build_basic_prompt_and_voice_manifest(tmp_path: Path):
    tok = _FakeTokenizer()
    emb_npy = tmp_path / "lingduoer.npy"
    emb_bin = tmp_path / "us_emma.f32"
    vec_cn = np.linspace(-0.5, 0.5, pack_mod.SPEAKER_EMBED_DIM, dtype=np.float32)
    vec_en = np.linspace(0.5, -0.5, pack_mod.SPEAKER_EMBED_DIM, dtype=np.float32)
    np.save(emb_npy, vec_cn)
    emb_bin.write_bytes(vec_en.astype("<f4").tobytes())

    np.testing.assert_allclose(pack_mod.load_speaker_embed(emb_npy), vec_cn)
    np.testing.assert_allclose(pack_mod.load_speaker_embed(emb_bin), vec_en)

    # Reject wrong dim, NaN, zero vector, and non-floating dtype.
    bad_dim = tmp_path / "bad_dim.npy"
    np.save(bad_dim, np.ones(128, dtype=np.float32))
    with pytest.raises(ValueError, match="shape"):
        pack_mod.load_speaker_embed(bad_dim)

    bad_nan = tmp_path / "bad_nan.npy"
    nan_vec = vec_cn.copy()
    nan_vec[7] = np.nan
    np.save(bad_nan, nan_vec)
    with pytest.raises(ValueError, match="non-finite"):
        pack_mod.load_speaker_embed(bad_nan)

    bad_zero = tmp_path / "bad_zero.f32"
    bad_zero.write_bytes(np.zeros(pack_mod.SPEAKER_EMBED_DIM, dtype="<f4").tobytes())
    with pytest.raises(ValueError, match="non-zero"):
        pack_mod.load_speaker_embed(bad_zero)

    bad_int = tmp_path / "bad_int.npy"
    np.save(bad_int, np.ones(pack_mod.SPEAKER_EMBED_DIM, dtype=np.int32))
    with pytest.raises(ValueError, match="floating dtype"):
        pack_mod.load_speaker_embed(bad_int)

    # Reject wrong raw byte size and unsupported file suffixes before reading.
    bad_raw_short = tmp_path / "short.bin"
    bad_raw_short.write_bytes(b"\x00" * 16)
    with pytest.raises(ValueError, match="must be 3584 bytes"):
        pack_mod.load_speaker_embed(bad_raw_short)

    bad_raw_long = tmp_path / "long.f32"
    bad_raw_long.write_bytes(b"\x00" * 4000)
    with pytest.raises(ValueError, match="must be 3584 bytes"):
        pack_mod.load_speaker_embed(bad_raw_long)

    bad_suffix = tmp_path / "embed.txt"
    bad_suffix.write_bytes(vec_cn.astype("<f4").tobytes())
    with pytest.raises(ValueError, match="unsupported speaker_embed suffix"):
        pack_mod.load_speaker_embed(bad_suffix)

    # Subnormal / tiny non-zero f32 must still be accepted (aligned with Rust != 0.0).
    tiny_vec = np.zeros(pack_mod.SPEAKER_EMBED_DIM, dtype="<f4")
    tiny_vec[0] = np.float32(1e-30)
    tiny_path = tmp_path / "tiny.bin"
    tiny_path.write_bytes(tiny_vec.tobytes())
    np.testing.assert_array_equal(pack_mod.load_speaker_embed(tiny_path), tiny_vec)

    # Fail-fast against OOD IP + BASIC combinations.
    with pytest.raises(ValueError, match="OOD"):
        pack_mod.VoiceSpec(
            voice_id="bad_mix",
            display_name="坏",
            ip_name="灵朵儿",
            speaker_embed=emb_npy,
        )
    with pytest.raises(ValueError, match="OOD"):
        pack_mod.VoiceSpec(
            voice_id="bad_ip_basic",
            display_name="坏",
            ip_name="灵朵儿",
            speed="中速",
        )

    manifest_path = tmp_path / "voices.json"
    manifest_path.write_text(
        json.dumps(
            {
                "seed": 777,
                "voices": [
                    {
                        "voice_id": "lingduoer",
                        "display_name": "灵朵儿",
                        "language_tag": "zh-CN",
                        "preview_text": "你好。",
                        "speaker_embed": "lingduoer.npy",
                    },
                    {
                        "voice_id": "us_emma",
                        "display_name": "Emma",
                        "language_tag": "en-US",
                        "preview_text": "Good evening.",
                        "speaker_embed": "us_emma.f32",
                        "speed": "中速",
                        "pitch": "中",
                        "volume": "中",
                    },
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    specs, manifest_seed = pack_mod.load_voice_manifest(manifest_path)
    assert manifest_seed == 777
    assert [s.voice_id for s in specs] == ["lingduoer", "us_emma"]
    assert specs[0].resolved_language() == "Chinese"
    assert specs[1].resolved_language() == "English"

    cfg = pack_mod.build_model_config(tok, specs, seed=manifest_seed)
    assert cfg["seed"] == 777
    assert cfg["prompts"]["lingduoer"]["speaker_embed"] == "voices.lingduoer.spk_embed"
    assert cfg["prompts"]["us_emma"]["speaker_embed"] == "voices.us_emma.spk_embed"
    assert cfg["prompts"]["lingduoer"]["prefix"] != cfg["prompts"]["us_emma"]["prefix"]

    # Verify assistant JSON sets IP=null and locks BASIC speed/pitch/volume.
    assistant_payloads = [
        json.loads(t.removeprefix("assistant\n"))
        for t in tok.encoded_texts
        if t.startswith("assistant\n")
    ]
    assert len(assistant_payloads) == 2
    for payload in assistant_payloads:
        item = payload["audio_sequence"][0]
        assert item["IP"] is None
        assert item["语速"] == "中速"
        assert item["基频"] == "中"
        assert item["音量"] == "中"

    # Unknown manifest keys fail closed.
    bad_manifest = tmp_path / "bad_voices.json"
    bad_manifest.write_text(json.dumps({"voices": [], "bogus": 1}), encoding="utf-8")
    with pytest.raises(ValueError, match="unknown top-level"):
        pack_mod.load_voice_manifest(bad_manifest)

    # Non-string preview_text / language_tag / null seed / duplicate JSON keys fail closed.
    for payload_str, err_match in [
        (
            json.dumps({"voices": [{"voice_id": "v1", "display_name": "V1", "preview_text": 123}]}),
            "preview_text must be a string",
        ),
        (
            json.dumps({"voices": [{"voice_id": "v1", "display_name": "V1", "language_tag": None}]}),
            "language_tag must be a string",
        ),
        (
            json.dumps({"seed": None, "voices": [{"voice_id": "v1", "display_name": "V1"}]}),
            "seed must fit in u64",
        ),
        (
            json.dumps({"seed": True, "voices": [{"voice_id": "v1", "display_name": "V1"}]}),
            "seed must fit in u64",
        ),
        (
            '{"voices": [{"voice_id": "v1", "display_name": "V1", "display_name": "V2"}]}',
            "Duplicate JSON key in voice manifest",
        ),
        (
            json.dumps({"voices": [{"voice_id": "v1", "display_name": "V1", "speaker_embed": None}]}),
            "speaker_embed must be a non-empty path string",
        ),
    ]:
        p = tmp_path / "bad_case.json"
        p.write_text(payload_str, encoding="utf-8")
        with pytest.raises(ValueError, match=err_match):
            pack_mod.load_voice_manifest(p)

    # Explicit build_model_config(..., language="English") remains honored for default VoiceSpec.
    tok_en = _FakeTokenizer()
    pack_mod.build_model_config(tok_en, (pack_mod.VoiceSpec("v_en", "EN", "EN"),), language="English")
    assert any("Target language: English." in t for t in tok_en.encoded_texts)


def test_build_tts_anchor_prompt_and_manifest_validation(tmp_path: Path):
    spk = tmp_path / "duoer_spk.npy"
    audio = tmp_path / "duoer_audio.npy"
    last = tmp_path / "duoer_last.npy"
    np.save(spk, np.linspace(-0.2, 0.2, pack_mod.SPEAKER_EMBED_DIM, dtype=np.float32))
    np.save(audio, np.linspace(-0.1, 0.1, 4 * pack_mod.SPEAKER_EMBED_DIM, dtype=np.float32).reshape(4, pack_mod.SPEAKER_EMBED_DIM))
    np.save(last, np.linspace(0.05, 0.5, pack_mod.LATENT_DIM, dtype=np.float32))

    loaded_audio = pack_mod.load_prompt_audio_embeds(audio)
    assert loaded_audio.shape == (4, pack_mod.SPEAKER_EMBED_DIM)
    assert loaded_audio.dtype == np.dtype("<f4")
    loaded_last = pack_mod.load_prompt_last_latent(last)
    assert loaded_last.shape == (pack_mod.LATENT_DIM,)

    # Reject bad prompt_audio_embeds shapes, frames > MAX, zero, NaN, bad suffix.
    for name, arr, err in [
        ("zero_rows.npy", np.zeros((0, pack_mod.SPEAKER_EMBED_DIM), dtype=np.float32), "shape"),
        ("too_many.npy", np.ones((pack_mod.MAX_PROMPT_AUDIO_FRAMES + 1, pack_mod.SPEAKER_EMBED_DIM), dtype=np.float32), "shape"),
        ("bad_dim.npy", np.ones((2, 128), dtype=np.float32), "shape"),
        ("all_zero.npy", np.zeros((2, pack_mod.SPEAKER_EMBED_DIM), dtype=np.float32), "non-zero"),
        ("has_nan.npy", np.full((2, pack_mod.SPEAKER_EMBED_DIM), np.nan, dtype=np.float32), "non-finite"),
        ("bad_int.npy", np.ones((2, pack_mod.SPEAKER_EMBED_DIM), dtype=np.int32), "float32 dtype"),
        ("bad_f16.npy", np.ones((2, pack_mod.SPEAKER_EMBED_DIM), dtype=np.float16), "float32 dtype"),
        ("bad_f64.npy", np.ones((2, pack_mod.SPEAKER_EMBED_DIM), dtype=np.float64), "float32 dtype"),
    ]:
        p = tmp_path / name
        np.save(p, arr)
        with pytest.raises(ValueError, match=err):
            pack_mod.load_prompt_audio_embeds(p)

    # Reject non-f32 dtypes (f16, f64, i32) on prompt_last_latent while keeping speaker_embed backward-compatible.
    for dt_name, dt in [("f16", np.float16), ("f64", np.float64), ("i32", np.int32)]:
        p = tmp_path / f"last_{dt_name}.npy"
        np.save(p, np.ones((pack_mod.LATENT_DIM,), dtype=dt))
        with pytest.raises(ValueError, match="float32 dtype"):
            pack_mod.load_prompt_last_latent(p)

    bad_suf = tmp_path / "audio.bin"
    bad_suf.write_bytes(b"\x01" * 16)
    with pytest.raises(ValueError, match="unsupported prompt_audio_embeds suffix"):
        pack_mod.load_prompt_audio_embeds(bad_suf)

    # Reject partial anchor fields or OOD mixing with ip_name / BASIC controls.
    with pytest.raises(ValueError, match="must all be set together"):
        pack_mod.VoiceSpec(
            voice_id="v",
            display_name="V",
            speaker_embed=spk,
            prompt_text="你好。",
            prompt_audio_embeds=audio,
        )
    with pytest.raises(ValueError, match="requires speaker_embed"):
        pack_mod.VoiceSpec(
            voice_id="v",
            display_name="V",
            prompt_text="你好。",
            prompt_audio_embeds=audio,
            prompt_last_latent=last,
        )
    with pytest.raises(ValueError, match="OOD"):
        pack_mod.VoiceSpec(
            voice_id="v",
            display_name="V",
            speaker_embed=spk,
            prompt_text="你好。",
            prompt_audio_embeds=audio,
            prompt_last_latent=last,
            speed="中速",
        )

    # Mixed manifest: IP + BASIC + TTS anchor.
    manifest = tmp_path / "mixed_v6.json"
    manifest.write_text(
        json.dumps(
            {
                "seed": 1234,
                "voices": [
                    {
                        "voice_id": "lingduoer",
                        "display_name": "灵朵儿",
                        "language_tag": "zh-CN",
                        "speaker_embed": "duoer_spk.npy",
                        "prompt_text": "午后的阳光洒在青石路上，微风轻轻拂过。",
                        "prompt_audio_embeds": "duoer_audio.npy",
                        "prompt_last_latent": "duoer_last.npy",
                    },
                    {
                        "voice_id": "lingkai",
                        "display_name": "灵楷",
                        "language_tag": "zh-CN",
                        "speaker_embed": "duoer_spk.npy",
                    },
                    {
                        "voice_id": "us_emma",
                        "display_name": "Emma",
                        "language_tag": "en-US",
                        "ip_name": "Emma",
                    },
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    specs, seed = pack_mod.load_voice_manifest(manifest)
    assert seed == 1234
    assert specs[0].is_tts_anchor
    assert not specs[1].is_tts_anchor
    assert not specs[2].is_tts_anchor

    tok = _FakeTokenizer()
    cfg = pack_mod.build_model_config(tok, specs, seed=seed)
    p_tts = cfg["prompts"]["lingduoer"]
    assert p_tts["speaker_embed"] == "voices.lingduoer.spk_embed"
    assert p_tts["prompt_audio_embeds"] == "voices.lingduoer.prompt_audio_embeds"
    assert p_tts["prompt_last_latent"] == "voices.lingduoer.prompt_last_latent"
    # TTS anchor suffix must match upstream prompt_contract: assistant\n directly followed by <audio> (no instruction <|im_end|>).
    assert p_tts["suffix"][-1] == 151706
    assert p_tts["suffix"][-2] != 151645
    assert "午后的阳光洒在青石路上，微风轻轻拂过。" in tok.encoded_texts

    # Explicit null anchor fields in JSON fail closed.
    for key in ("prompt_text", "prompt_audio_embeds", "prompt_last_latent"):
        bad_m = tmp_path / f"null_{key}.json"
        bad_m.write_text(
            json.dumps({"voices": [{"voice_id": "v1", "display_name": "V1", key: None}]}),
            encoding="utf-8",
        )
        with pytest.raises(ValueError):
            pack_mod.load_voice_manifest(bad_m)

    # load_prompt_last_latent rejects bad dim, zero, NaN, and wrong raw .f32 byte length.
    bad_last_dim = tmp_path / "bad_last_dim.npy"
    np.save(bad_last_dim, np.ones(32, dtype=np.float32))
    with pytest.raises(ValueError, match="shape"):
        pack_mod.load_prompt_last_latent(bad_last_dim)

    bad_last_zero = tmp_path / "bad_last_zero.f32"
    bad_last_zero.write_bytes(np.zeros(pack_mod.LATENT_DIM, dtype="<f4").tobytes())
    with pytest.raises(ValueError, match="non-zero"):
        pack_mod.load_prompt_last_latent(bad_last_zero)

    bad_last_nan = tmp_path / "bad_last_nan.npy"
    np.save(bad_last_nan, np.full(pack_mod.LATENT_DIM, np.nan, dtype=np.float32))
    with pytest.raises(ValueError, match="non-finite"):
        pack_mod.load_prompt_last_latent(bad_last_nan)

    bad_last_raw = tmp_path / "bad_last_raw.f32"
    bad_last_raw.write_bytes(b"\x01" * 16)
    with pytest.raises(ValueError, match="must be 256 bytes"):
        pack_mod.load_prompt_last_latent(bad_last_raw)

    # Prompt token budget check prevents packing an unloadable .qtts.
    pack_mod.validate_prompt_token_budget(
        "ok", {"prefix": [1] * 300, "suffix": [2] * 20}, audio_frames=63
    )
    with pytest.raises(ValueError, match="leaves no room for text tokens"):
        pack_mod.validate_prompt_token_budget(
            "too_long", {"prefix": [1] * 300, "suffix": [2] * 20}, audio_frames=64
        )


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


def test_decode_norm_weight_loading_and_validation(tmp_path: Path):
    import decode as decode_mod
    from qtts_packer.format import QuantDType, TensorBlob, TensorModule, write_qtts_container

    good = np.linspace(0.5, 1.5, decode_mod.WIDTH, dtype=np.float32)
    out = decode_mod._validate_norm_weight(good, "test")
    assert out.shape == (1, decode_mod.WIDTH)
    np.testing.assert_array_equal(out[0], good)

    with pytest.raises(ValueError, match="shape"):
        decode_mod._validate_norm_weight(np.ones(16, dtype=np.float32), "test")
    bad = good.copy()
    bad[10] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        decode_mod._validate_norm_weight(bad, "test")

    qtts_good = tmp_path / "good.qtts"
    write_qtts_container(
        qtts_good,
        {"model_arch": "ming_dense"},
        [
            TensorBlob(
                decode_mod.NORM_WEIGHT_KEY,
                TensorModule.TALKER,
                QuantDType.F32,
                0,
                (decode_mod.WIDTH,),
                good.astype("<f4").tobytes(),
            )
        ],
        None,
        [],
        0,
    )
    loaded = decode_mod.load_norm_weight_from_qtts(qtts_good)
    np.testing.assert_array_equal(loaded[0], good)

    qtts_missing = tmp_path / "missing.qtts"
    write_qtts_container(qtts_missing, {"model_arch": "ming_dense"}, [], None, [], 0)
    with pytest.raises(ValueError, match="missing"):
        decode_mod.load_norm_weight_from_qtts(qtts_missing)

    qtts_bad_shape = tmp_path / "bad_shape.qtts"
    write_qtts_container(
        qtts_bad_shape,
        {"model_arch": "ming_dense"},
        [
            TensorBlob(
                decode_mod.NORM_WEIGHT_KEY,
                TensorModule.TALKER,
                QuantDType.F32,
                0,
                (16,),
                np.ones(16, dtype="<f4").tobytes(),
            )
        ],
        None,
        [],
        0,
    )
    with pytest.raises(ValueError, match="shape"):
        decode_mod.load_norm_weight_from_qtts(qtts_bad_shape)


def test_decode_topology_calibration_and_compile_guards(tmp_path: Path):
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper
    import decode as decode_mod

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

    # 1. Topology guard rejects swapped K/V in trailing Concat and Slice->Concat wiring.
    raw_path = tmp_path / "dec0.raw.onnx"
    decode_mod.build_decode_shard([_layer() for _ in range(4)], raw_path, capacity=383)
    raw_model = onnx.load(str(raw_path), load_external_data=False)
    decode_mod._validate_decode_layout(raw_model, "good")

    import copy

    swapped_tail = copy.deepcopy(raw_model)
    tail = swapped_tail.graph.node[-1]
    tail.input[0], tail.input[1] = tail.input[1], tail.input[0]
    with pytest.raises(ValueError, match="trailing KV Concat"):
        decode_mod._validate_decode_layout(swapped_tail, "swapped_tail")

    swapped_slice = copy.deepcopy(raw_model)
    swapped_slice.graph.node[28].input[1], swapped_slice.graph.node[30].input[1] = (
        swapped_slice.graph.node[30].input[1],
        swapped_slice.graph.node[28].input[1],
    )
    with pytest.raises(ValueError, match="K Slice start"):
        decode_mod._validate_decode_layout(swapped_slice, "swapped_slice")

    # 2. Compile guard refuses stale/unquantized ONNX without --fixture-dir or --compile-existing-qdq.
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    for i in range(6):
        (src_dir / f"ming.dec{i}.onnx").symlink_to(raw_path)
    with pytest.raises(ValueError, match="--compile-existing-qdq"):
        decode_mod.main(
            [
                "--src-dec-dir",
                str(tmp_path),
                "--out-dir",
                str(src_dir),
                "--compile-arch",
                "v79",
                "--compile-out-dir",
                str(tmp_path / "out"),
                "--model-fp",
                "a" * 32,
            ]
        )
    # Even with --compile-existing-qdq, unquantized FP32 files are rejected immediately.
    with pytest.raises(ValueError, match="com.microsoft"):
        decode_mod.main(
            [
                "--out-dir",
                str(src_dir),
                "--compile-arch",
                "v79",
                "--compile-out-dir",
                str(tmp_path / "out"),
                "--model-fp",
                "a" * 32,
                "--compile-existing-qdq",
            ]
        )

    # 3. Single-EPContext verifier accepts single EPContext and rejects multi-partition graphs.
    bundle_dir = tmp_path / "bundle"
    bundle_dir.mkdir()
    for i in range(6):
        ep = helper.make_node("EPContext", ["x"], ["y"], domain="com.microsoft")
        g = helper.make_graph(
            [ep],
            "ep",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1])],
        )
        onnx.save(
            helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)], ir_version=9),
            str(bundle_dir / f"ming.dec{i}.ctx.onnx"),
        )
    decode_mod.verify_single_epcontext_bundle(bundle_dir)
    # Make shard 2 multi-partition.
    ep2 = [
        helper.make_node("EPContext", ["x"], ["t"], domain="com.microsoft"),
        helper.make_node("Identity", ["t"], ["y"]),
    ]
    g2 = helper.make_graph(
        ep2,
        "ep_multi",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1])],
    )
    onnx.save(
        helper.make_model(g2, opset_imports=[helper.make_opsetid("", 17)], ir_version=9),
        str(bundle_dir / "ming.dec2.ctx.onnx"),
    )
    with pytest.raises(RuntimeError, match="single EPContext"):
        decode_mod.verify_single_epcontext_bundle(bundle_dir)

    # 4. Non-finite calibration input fails fast.
    bad_feed = {
        "x": np.full((1, 896), np.nan, dtype=np.float32),
        "past": np.zeros((1, 16, 383, 64), dtype=np.float32),
        "cos": np.ones((1, 64), dtype=np.float32),
        "sin": np.zeros((1, 64), dtype=np.float32),
        "mask": np.zeros((1, 1, 1, 384), dtype=np.float32),
    }
    ort = pytest.importorskip("onnxruntime")
    with pytest.raises(ValueError, match="non-finite calibration input"):
        decode_mod.calibrate_and_quantize_shard(
            raw_path, tmp_path / "never.onnx", [bad_feed]
        )

    # 5. Valid quantized shard passes validate_w8a16_decode_shard and fails on wrong capacity.
    good_feed = {
        "x": np.zeros((1, 896), dtype=np.float32),
        "past": np.zeros((1, 16, 383, 64), dtype=np.float32),
        "cos": np.ones((1, 64), dtype=np.float32),
        "sin": np.zeros((1, 64), dtype=np.float32),
        "mask": np.zeros((1, 1, 1, 384), dtype=np.float32),
    }
    qdq_path = tmp_path / "ming.dec0.qdq.onnx"
    decode_mod.calibrate_and_quantize_shard(raw_path, qdq_path, [good_feed])
    decode_mod.validate_w8a16_decode_shard(qdq_path, capacity=383)
    with pytest.raises(ValueError, match="expected past shape"):
        decode_mod.validate_w8a16_decode_shard(qdq_path, capacity=255)

    # 6. Per-shard kv rel_L2 gate rejects excessive KV drift even if hidden matches.
    fix_dir = tmp_path / "fix"
    fix_dir.mkdir()
    np.zeros((1, 896), dtype=np.float32).tofile(fix_dir / "check.x")
    np.zeros((6, 1, 16, 255, 64), dtype=np.float32).tofile(fix_dir / "check.cache")
    kv_ref = np.ones((1, 16, 1, 64), dtype=np.float32)
    fp32_ref = {"pos": 154, "y": np.zeros((1, 896), dtype=np.float32), "kv": [kv_ref] * 6}

    class _FakeSession:
        def __init__(self, path, *_args, **_kwargs):
            self.idx = int(Path(path).stem.removeprefix("ming.dec"))

        def run(self, _outputs, _feed):
            bad_kv = kv_ref * (1.05 if self.idx == 2 else 1.0)
            return np.zeros((1, 896), dtype=np.float32), bad_kv

    orig_session = ort.InferenceSession
    try:
        ort.InferenceSession = _FakeSession
        with pytest.raises(RuntimeError, match="ming.dec2 failed kv rel_L2 gate"):
            decode_mod.verify_host_chained(
                [tmp_path / f"ming.dec{i}.onnx" for i in range(6)],
                fix_dir,
                fp32_ref,
                capacity=383,
                max_rel_l2=0.02,
                max_kv_rel_l2=0.03,
            )
    finally:
        ort.InferenceSession = orig_session
