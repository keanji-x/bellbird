"""Tests for varlen masked DiT, causal text projection, split audio front, flat manifest, and ACE `.qtts`/`.bbpack`."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pytest
from gguf import GGUFValueType, GGUFWriter
from onnx import TensorProto, helper as h

HERE = Path(__file__).resolve().parents[1]
REPO_ROOT = HERE.parents[2]
for _p in (str(HERE), str(REPO_ROOT / "scripts"), str(REPO_ROOT / "tools" / "qtts-packer")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import bbpack  # noqa: E402
import build_fast_bundle as bfb  # noqa: E402
import condition as cond  # noqa: E402
import pack_ace_qtts as paq  # noqa: E402
from qtts_packer.format import QuantDType, inspect_qtts_container  # noqa: E402
from qtts_packer.quant import quantize_q8_0_g32  # noqa: E402
from tower import PREFIX, Graph  # noqa: E402


class _FakeTensor:
    def __init__(self, arr: np.ndarray):
        self.data = np.asarray(arr, dtype=np.float32)
        self.tensor_type = 0  # GGMLQuantizationType.F32


def _add_gdn_layer(w: dict[str, _FakeTensor], prefix: str, rng: np.random.Generator) -> None:
    s = 0.04
    w[prefix + "input_layernorm.weight"] = _FakeTensor(rng.normal(scale=0.1, size=(2048,)))
    w[prefix + "post_attention_layernorm.weight"] = _FakeTensor(rng.normal(scale=0.1, size=(2048,)))
    w[prefix + "linear_attn.in_proj_qkv.weight"] = _FakeTensor(rng.normal(scale=s, size=(6144, 2048)))
    w[prefix + "linear_attn.in_proj_qkv.bias"] = _FakeTensor(rng.normal(scale=0.2, size=(6144,)))
    w[prefix + "linear_attn.conv1d.weight"] = _FakeTensor(rng.normal(scale=0.2, size=(6144, 4)))
    w[prefix + "linear_attn.in_proj_b.weight"] = _FakeTensor(rng.normal(scale=s, size=(16, 2048)))
    w[prefix + "linear_attn.in_proj_a.weight"] = _FakeTensor(rng.normal(scale=s, size=(16, 2048)))
    w[prefix + "linear_attn.dt_bias"] = _FakeTensor(rng.normal(scale=0.3, size=(16,)))
    w[prefix + "linear_attn.A_log"] = _FakeTensor(rng.uniform(-1.5, -0.2, size=(16,)))
    w[prefix + "linear_attn.norm.weight"] = _FakeTensor(rng.uniform(0.5, 1.5, size=(128,)))
    w[prefix + "linear_attn.in_proj_z.weight"] = _FakeTensor(rng.normal(scale=s, size=(2048, 2048)))
    w[prefix + "linear_attn.out_proj.weight"] = _FakeTensor(rng.normal(scale=s, size=(2048, 2048)))
    w[prefix + "linear_attn.out_proj.bias"] = _FakeTensor(rng.normal(scale=0.1, size=(2048,)))
    w[prefix + "mlp.gate_proj.weight"] = _FakeTensor(rng.normal(scale=s, size=(256, 2048)))
    w[prefix + "mlp.up_proj.weight"] = _FakeTensor(rng.normal(scale=s, size=(256, 2048)))
    w[prefix + "mlp.down_proj.weight"] = _FakeTensor(rng.normal(scale=s, size=(2048, 256)))


def _add_attn_layer(
    w: dict[str, _FakeTensor], prefix: str, width: int, rng: np.random.Generator, *, down_scale: float = 0.04
) -> None:
    s = 0.04
    w[prefix + "input_layernorm.weight"] = _FakeTensor(rng.normal(scale=0.1, size=(width,)))
    w[prefix + "post_attention_layernorm.weight"] = _FakeTensor(rng.normal(scale=0.1, size=(width,)))
    q_out = 8 * 512 if width == 2048 else 8 * 512
    w[prefix + "self_attn.q_proj.weight"] = _FakeTensor(rng.normal(scale=s, size=(q_out, width)))
    w[prefix + "self_attn.k_proj.weight"] = _FakeTensor(rng.normal(scale=s, size=(2 * 256, width)))
    w[prefix + "self_attn.v_proj.weight"] = _FakeTensor(rng.normal(scale=s, size=(2 * 256, width)))
    w[prefix + "self_attn.q_norm.weight"] = _FakeTensor(rng.normal(scale=0.1, size=(256,)))
    w[prefix + "self_attn.k_norm.weight"] = _FakeTensor(rng.normal(scale=0.1, size=(256,)))
    w[prefix + "self_attn.o_proj.weight"] = _FakeTensor(rng.normal(scale=s, size=(width, 2048)))
    w[prefix + "self_attn.o_proj.bias"] = _FakeTensor(rng.normal(scale=0.1, size=(width,)))
    w[prefix + "mlp.gate_proj.weight"] = _FakeTensor(rng.normal(scale=s, size=(256, width)))
    w[prefix + "mlp.up_proj.weight"] = _FakeTensor(rng.normal(scale=s, size=(256, width)))
    w[prefix + "mlp.down_proj.weight"] = _FakeTensor(rng.normal(scale=down_scale, size=(width, 256)))


def _run_model(path: Path, feeds: dict[str, np.ndarray]) -> np.ndarray:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    sess = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
    return sess.run(None, feeds)[0]


def test_masked_dit_cross_chunk_matches_unpadded_with_garbage_pads(tmp_path: Path):
    """4-layer (GDN fwd/rev/fwd + Attn) + Refiner(19) with chunk_size < dit_seq."""
    rng = np.random.default_rng(123)
    pad_left, real_text, real_frames, pad_right = 7, 10, 14, 9
    n_unpad = real_text + real_frames
    n_pad = pad_left + n_unpad + pad_right
    frames_pad = real_frames + pad_right
    layer_ids = (0, 1, 2, 3, 19)

    w: dict[str, _FakeTensor] = {}
    for i in layer_ids:
        p = f"{PREFIX['dit']}.layers.{i}."
        if i % 4 == 3:
            _add_attn_layer(w, p, 2048, rng)
        else:
            _add_gdn_layer(w, p, rng)
        if i >= 18:
            w[p + "refiner_key"] = _FakeTensor(rng.normal(scale=0.1, size=(16, 2048)))
            w[p + "refiner_value"] = _FakeTensor(rng.normal(scale=0.1, size=(16, 2048)))
            w[p + "refiner_scale"] = _FakeTensor(rng.normal(scale=0.2, size=(2048,)))

    x_real = rng.normal(scale=0.8, size=(n_unpad, 2048)).astype(np.float32)
    x_pad = rng.normal(scale=5.0, size=(n_pad, 2048)).astype(np.float32)  # non-zero garbage in both pads
    x_pad[pad_left : pad_left + n_unpad] = x_real
    mask = np.zeros((n_pad, 1), dtype=np.float32)
    mask[pad_left : pad_left + n_unpad, 0] = 1.0

    g_ref = Graph(w, "dit", n_unpad, frames=real_frames, chunk_size=12, masked=False)
    xr = "x"
    for i in layer_ids:
        xr = g_ref.layer(xr, i)
    ref_path = tmp_path / "dit_unpad.onnx"
    g_ref.save("x", xr, [n_unpad, 2048], [n_unpad, 2048], ref_path)

    g_m = Graph(w, "dit", n_pad, frames=frames_pad, chunk_size=12, masked=True)
    xm = "x"
    for i in layer_ids:
        xm = g_m.layer(xm, i)
    pad_path = tmp_path / "dit_masked.onnx"
    g_m.save("x", xm, [n_pad, 2048], [n_pad, 2048], pad_path)

    y_ref = _run_model(ref_path, {"x": x_real})
    y_pad = _run_model(pad_path, {"x": x_pad, "valid_mask": mask})
    np.testing.assert_allclose(y_pad[pad_left : pad_left + n_unpad], y_ref, atol=1e-4, rtol=1e-4)
    np.testing.assert_array_equal(y_pad[:pad_left], 0.0)
    np.testing.assert_array_equal(y_pad[pad_left + n_unpad :], 0.0)


@pytest.mark.parametrize("tower,proj_name", [("prompt", "prompt_proj"), ("lyrics", "lyric_proj")])
def test_causal_text_right_pad_with_fused_dit_proj(tmp_path: Path, tower: str, proj_name: str):
    """Causal right-padding preserves real prefix rows through fused text proj (incl. lyrics /32)."""
    rng = np.random.default_rng(77 if tower == "prompt" else 88)
    real_len, max_len = 9, 17
    w: dict[str, _FakeTensor] = {}
    layer_id = 23
    _add_attn_layer(w, f"{PREFIX[tower]}.layers.{layer_id}.", 1024, rng, down_scale=0.05)
    w[f"{PREFIX[tower]}.norm.weight"] = _FakeTensor(rng.normal(scale=0.1, size=(1024,)))
    w[f"dit/model.{proj_name}.weight"] = _FakeTensor(rng.normal(scale=0.05, size=(2048, 1024)))
    w[f"dit/model.{proj_name}.bias"] = _FakeTensor(rng.normal(scale=0.2, size=(2048,)))

    x_real = rng.normal(size=(real_len, 1024)).astype(np.float32)
    if tower == "lyrics":
        x_real *= 100.0
    x_pad = rng.normal(scale=50.0, size=(max_len, 1024)).astype(np.float32)
    x_pad[:real_len] = x_real

    g_ref = Graph(w, tower, real_len)
    yr = g_ref.append_dit_text_proj(g_ref.layer("x", layer_id))
    ref_path = tmp_path / f"{tower}_ref.onnx"
    g_ref.save("x", yr, [real_len, 1024], [real_len, 2048], ref_path)

    g_pad = Graph(w, tower, max_len)
    yp = g_pad.append_dit_text_proj(g_pad.layer("x", layer_id))
    pad_path = tmp_path / f"{tower}_pad.onnx"
    g_pad.save("x", yp, [max_len, 1024], [max_len, 2048], pad_path)

    out_ref = _run_model(ref_path, {"x": x_real})
    out_pad = _run_model(pad_path, {"x": x_pad})
    np.testing.assert_allclose(out_pad[:real_len], out_ref, atol=1e-5, rtol=1e-4)


def _make_mini_gguf(path: Path, names: list[str], offsets: list, payload: bytes) -> None:
    gw = GGUFWriter(path, "audiocpp")
    gw.add_array("audiocpp.embedded_files.names", names)
    gw.add_array("audiocpp.embedded_files.offsets", offsets)
    gw.add_key_value("audiocpp.embedded_files.data", list(payload), GGUFValueType.ARRAY, sub_type=GGUFValueType.UINT8)
    gw.write_header_to_file()
    gw.write_kv_data_to_file()
    gw.write_tensors_to_file()
    gw.close()


def test_masked_dit_default_chunk64_matches_unpadded(tmp_path: Path):
    """Verify masked DiT matches unpadded at default chunk_size=64 across chunk split (dit_seq=90)."""
    rng = np.random.default_rng(202)
    pad_left, real_text, real_frames, pad_right = 19, 18, 36, 17
    n_unpad = real_text + real_frames
    n_pad = pad_left + n_unpad + pad_right
    w: dict[str, _FakeTensor] = {}
    _add_gdn_layer(w, f"{PREFIX['dit']}.layers.0.", rng)
    x_real = rng.normal(scale=0.6, size=(n_unpad, 2048)).astype(np.float32)
    x_pad = rng.normal(scale=4.0, size=(n_pad, 2048)).astype(np.float32)
    x_pad[pad_left : pad_left + n_unpad] = x_real
    mask = np.zeros((n_pad, 1), dtype=np.float32)
    mask[pad_left : pad_left + n_unpad, 0] = 1.0

    g_ref = Graph(w, "dit", n_unpad, frames=real_frames, masked=False)
    ref_p = tmp_path / "c64_ref.onnx"
    g_ref.save("x", g_ref.layer("x", 0), [n_unpad, 2048], [n_unpad, 2048], ref_p)
    g_m = Graph(w, "dit", n_pad, frames=real_frames + pad_right, masked=True)
    pad_p = tmp_path / "c64_pad.onnx"
    g_m.save("x", g_m.layer("x", 0), [n_pad, 2048], [n_pad, 2048], pad_p)

    y_ref = _run_model(ref_p, {"x": x_real})
    y_pad = _run_model(pad_p, {"x": x_pad, "valid_mask": mask})
    np.testing.assert_allclose(y_pad[pad_left : pad_left + n_unpad], y_ref, atol=1e-4, rtol=1e-4)
    np.testing.assert_array_equal(y_pad[:pad_left], 0.0)
    np.testing.assert_array_equal(y_pad[pad_left + n_unpad :], 0.0)


def test_varlen_audio_front_matches_full_front_with_biases(tmp_path: Path):
    """front_cond + front_step + masked tail match references with non-zero projection/tail biases."""
    rng = np.random.default_rng(55)
    frames, dit_seq = 6, 18
    p = "dit/model."
    w = {
        p + "target_proj.weight": _FakeTensor(rng.normal(scale=0.05, size=(2048, 128))),
        p + "target_proj.bias": _FakeTensor(rng.normal(scale=0.5, size=(2048,))),
        p + "src_proj.weight": _FakeTensor(rng.normal(scale=0.05, size=(2048, 128))),
        p + "src_proj.bias": _FakeTensor(rng.normal(scale=0.3, size=(2048,))),
        p + "proj_in.weight": _FakeTensor(rng.normal(scale=0.02, size=(2048, 8192))),
        p + "proj_in.bias": _FakeTensor(rng.normal(scale=0.4, size=(2048,))),
        p + "embeddings.ace_music_token_proj.weight": _FakeTensor(rng.normal(scale=0.05, size=(2048, 512))),
        p + "embeddings.ace_music_token_proj.bias": _FakeTensor(rng.normal(scale=0.2, size=(2048,))),
        p + "t_embed.mlp.0.weight": _FakeTensor(rng.normal(scale=0.05, size=(2048, 256))),
        p + "t_embed.mlp.0.bias": _FakeTensor(rng.normal(scale=0.1, size=(2048,))),
        p + "t_embed.mlp.2.weight": _FakeTensor(rng.normal(scale=0.05, size=(2048, 2048))),
        p + "t_embed.mlp.2.bias": _FakeTensor(rng.normal(scale=0.1, size=(2048,))),
        p + "final_norm.weight": _FakeTensor(rng.normal(scale=0.1, size=(2048,))),
        p + "proj_out.weight": _FakeTensor(rng.normal(scale=0.03, size=(128, 2048))),
        p + "proj_out.bias": _FakeTensor(rng.normal(scale=0.4, size=(128,))),
        p + "flow_head.weight": _FakeTensor(rng.normal(scale=0.05, size=(128, 128))),
        p + "flow_head.bias": _FakeTensor(rng.normal(scale=0.3, size=(128,))),
    }
    cond.export_varlen_audio_front(w, tmp_path, frames=frames, dit_seq=dit_seq)
    with pytest.raises(ValueError, match="text_budget"):
        cond.export_varlen_audio_front(w, tmp_path, frames=16, dit_seq=18)

    x_lat = rng.normal(size=(frames, 128)).astype(np.float32)
    src = rng.normal(size=(frames, 128)).astype(np.float32)
    mask_emb = rng.normal(size=(frames, 2048)).astype(np.float32)
    time_emb = rng.normal(size=(frames, 2048)).astype(np.float32)
    music_emb = rng.normal(size=(frames, 512)).astype(np.float32)
    t_cs = rng.normal(size=(2, 128)).astype(np.float32)

    packed = np.concatenate(
        [src.reshape(-1, 128), mask_emb.reshape(-1, 128), time_emb.reshape(-1, 128), music_emb.reshape(-1, 128)],
        axis=0,
    ).astype(np.float32)
    assert packed.shape == (cond.varlen_front_cond_rows(frames), 128)

    base = _run_model(tmp_path / "front_cond.onnx", {"x": packed})
    step = _run_model(tmp_path / "front_step.onnx", {"x": np.concatenate([x_lat, t_cs], axis=0)})
    actual_audio = base + step[1:]

    # Exact numpy reference
    tx = x_lat @ w[p + "target_proj.weight"].data.T + w[p + "target_proj.bias"].data
    ts = src @ w[p + "src_proj.weight"].data.T + w[p + "src_proj.bias"].data
    cat = np.concatenate([tx, ts, mask_emb, time_emb], axis=1)
    ref_audio = (
        cat @ w[p + "proj_in.weight"].data.T + w[p + "proj_in.bias"].data
        + music_emb @ w[p + "embeddings.ace_music_token_proj.weight"].data.T
        + w[p + "embeddings.ace_music_token_proj.bias"].data
    )
    np.testing.assert_allclose(actual_audio, ref_audio, atol=1e-5, rtol=1e-4)

    t_hid = t_cs.reshape(1, 256) @ w[p + "t_embed.mlp.0.weight"].data.T + w[p + "t_embed.mlp.0.bias"].data
    t_hid = t_hid * (1.0 / (1.0 + np.exp(-t_hid)))
    ref_t = t_hid @ w[p + "t_embed.mlp.2.weight"].data.T + w[p + "t_embed.mlp.2.bias"].data
    np.testing.assert_allclose(step[:1], ref_t, atol=1e-5, rtol=1e-4)

    h_full = rng.normal(size=(dit_seq, 2048)).astype(np.float32)
    valid_frames = 4
    prefix = dit_seq - frames
    tail_mask = np.zeros((dit_seq, 1), dtype=np.float32)
    tail_mask[prefix : prefix + valid_frames, 0] = 1.0
    tail_out = _run_model(tmp_path / "tail.onnx", {"x": h_full, "valid_mask": tail_mask})
    assert tail_out.shape == (frames, 128)
    np.testing.assert_array_equal(tail_out[valid_frames:], 0.0)
    # Unpadded tail reference on real rows (must match within 1e-5 despite non-zero biases)
    unpad_dir = tmp_path / "tail_unpad"
    unpad_dir.mkdir()
    cond._save_tail(w, unpad_dir, valid_frames, prefix + valid_frames, masked=False)
    tail_ref = _run_model(unpad_dir / "tail.onnx", {"x": h_full[: prefix + valid_frames]})
    np.testing.assert_allclose(tail_out[:valid_frames], tail_ref, atol=1e-5, rtol=1e-4)


def _make_fake_ctx_onnx(path: Path, ext_bin_name: str, sdk_ver: str = "2.48.40") -> None:
    ext_bytes = b"QNN_BIN_PAYLOAD" * 8
    (path.parent / ext_bin_name).write_bytes(ext_bytes)
    t_init = onnx.TensorProto()
    t_init.name = "ext_w"
    t_init.data_type = TensorProto.UINT8
    t_init.dims.append(len(ext_bytes))
    entry = t_init.external_data.add()
    entry.key, entry.value = "location", ext_bin_name
    t_init.data_location = TensorProto.EXTERNAL
    node = h.make_node(
        "EPContext",
        inputs=["x"],
        outputs=["y"],
        name="ep_0",
        domain="com.microsoft",
        ep_cache_context=ext_bin_name,
        ep_sdk_version=sdk_ver,
        source="QNNExecutionProvider",
    )
    graph = h.make_graph(
        [node],
        path.stem,
        [h.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
        [h.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
        [t_init],
    )
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 17), h.make_opsetid("com.microsoft", 1)], ir_version=10)
    onnx.save(model, path)


def test_pack_ace_validation_guards(tmp_path: Path):
    """Reject bad tokenizer schemas/IDs/merges, non-monotone offsets, q4, and invalid varlen caps."""
    base_m = {"type": "BPE", "vocab": {"a": 0, "b": 1}, "merges": ["a b"]}
    good_tok = {"version": "1.0", "model": base_m}
    assert paq._validate_tokenizer_bytes(json.dumps({**good_tok, "model": {**base_m, "merges": [["a", "b"]]}}).encode()) == 2
    bad_toks = [
        {**good_tok, "model": {"type": "BPE", "vocab": {"a": 0, "b": 1}}},
        {**good_tok, "model": {**base_m, "merges": []}},
        {**good_tok, "model": {**base_m, "merges": [None]}},
        {**good_tok, "model": {**base_m, "merges": [["a", "b", "c"]]}},
        {**good_tok, "model": {**base_m, "merges": ["a  b"]}},
        {**good_tok, "model": {**base_m, "merges": ["a " + "x" * 257]}},
        {**good_tok, "model": {**base_m, "vocab": {"a": 0.5}}},
        {**good_tok, "model": {**base_m, "vocab": {"a": True}}},
        {**good_tok, "model": {**base_m, "vocab": {"a": -1}}},
        {**good_tok, "model": {**base_m, "vocab": {"a": 0, "b": 0}}},
        {**good_tok, "model": {**base_m, "vocab": {"a": paq.LM_MUSIC_FIRST}}},
        {**good_tok, "added_tokens": [{"id": 1, "content": "<dup>"}]},
        {**good_tok, "added_tokens": [{"id": 2, "content": ""}]},
    ]
    for bad in bad_toks:
        with pytest.raises(ValueError):
            paq._validate_tokenizer_bytes(json.dumps(bad).encode("utf-8"))
    bad_gguf = tmp_path / "bad_off.gguf"
    _make_mini_gguf(bad_gguf, ["dummy.txt", "dit/tokenizer/tokenizer.json"], [0, 10, 5], b"hello" + json.dumps(good_tok).encode())
    with pytest.raises(ValueError, match="monotone"):
        paq.extract_embedded_tokenizer(bad_gguf)
    with pytest.raises(ValueError, match="Unsupported embed_quant"):
        paq._quant_blob("x", np.zeros((2, 32), np.float32), paq.TensorModule.TEXT_EMBEDDING, "q2")
    q4_blob = paq._quant_blob("x", np.ones((2, 32), np.float32), paq.TensorModule.TEXT_EMBEDDING, "q4")
    assert q4_blob.dtype == QuantDType.Q4_0G32
    for bad_cap in (32, 8192, 512, 768):
        with pytest.raises(ValueError, match="capacity"):
            bfb.resolve_varlen_dims(frames=768, capacity=bad_cap, prefill=16, prompt_max=256, lyrics_max=384, text_budget=510)


def test_ace_qtts_and_flat_bbpack_round_trip(tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch):
    """Round-trip synthetic GGUF tokenizer extraction -> ACE `.qtts` -> flat accel manifest -> signed `.bbpack`."""
    tok_obj = {
        "version": "1.0",
        "added_tokens": [{"id": 8, "content": "<|endoftext|>", "special": True}],
        "model": {"type": "BPE", "vocab": {"a": 0, "b": 1}, "merges": ["a b"]},
    }
    tok_bytes = json.dumps(tok_obj).encode("utf-8")
    gguf_path = tmp_path / "mini.gguf"
    payload = b"hello" + tok_bytes
    _make_mini_gguf(gguf_path, ["dummy.txt", "dit/tokenizer/tokenizer.json"], [0, 5, len(payload)], payload)
    assert paq.extract_embedded_tokenizer(gguf_path) == tok_bytes

    rng = np.random.default_rng(7)
    qtts_path = tmp_path / "ace_flash.qtts"
    vk_blob = np.arange(256, dtype=np.uint8).tobytes()
    fp, size = paq.build_ace_qtts(
        qtts_path,
        prompt_emb=rng.normal(size=(4, 32)).astype(np.float32),
        lyrics_emb=rng.normal(size=(4, 32)).astype(np.float32),
        lm_text_emb=rng.normal(size=(4, 64)).astype(np.float32),
        lm_music_emb=rng.normal(size=(4, 64)).astype(np.float32),
        lm_norm_w=rng.normal(size=(64,)).astype(np.float32),
        loop_initial=rng.normal(size=(8, 64)).astype(np.float32),
        loop_decay=rng.normal(size=(64,)).astype(np.float32),
        dit_music_emb=rng.normal(size=(4, 16)).astype(np.float32),
        dit_mask_emb=rng.normal(size=(2, 64)).astype(np.float32),
        dit_time_emb=rng.normal(size=(4, 64)).astype(np.float32),
        dit_null_token=rng.normal(size=(64,)).astype(np.float32),
        dit_silence_latents=rng.normal(size=(4, 16)).astype(np.float32),
        vk_blob=vk_blob,
        tokenizer_bytes=tok_bytes,
        embed_quant="q8",
    )
    assert size == qtts_path.stat().st_size
    rb = inspect_qtts_container(qtts_path)
    assert rb.model_fingerprint == fp
    assert rb.metadata["model_arch"] == "ace_music"
    assert rb.metadata["sample_rate"] == 48000
    assert rb.metadata["model_config"]["capacity"] == cond.DEFAULT_VARLEN_CAPACITY
    assert rb.metadata["model_config"]["music_first"] == 248077
    assert rb.tensors["ace.prompt.embed_tokens"]["dtype"] == QuantDType.Q8_0G32
    assert rb.tensors["ace.decoder.vk_blob"]["dtype"] == QuantDType.F16
    assert rb.vocab_count == 9
    assert np.array_equal(rb.pruned_to_orig_ids, np.arange(9, dtype=np.uint32))

    # Upfront --flat without --qtts/--model-fp fails; --qtts binds FP and dims strictly.
    monkeypatch.setattr(sys, "argv", ["build_fast_bundle.py", str(tmp_path / "missing.gguf"), "unused", "unused", str(tmp_path / "out"), "--varlen", "--flat"])
    with pytest.raises(ValueError, match="model-fp"):
        bfb.main()
    assert bfb.bind_qtts_metadata(qtts_path, explicit_fp=None, capacity=2048, frames=768, prompt_max=256, lyrics_max=384, text_budget=510, varlen=True) == fp.hex()
    with pytest.raises(ValueError, match="disagrees"):
        bfb.bind_qtts_metadata(qtts_path, explicit_fp="0" * 32, capacity=2048, frames=768, prompt_max=256, lyrics_max=384, text_budget=510, varlen=True)
    with pytest.raises(ValueError, match="capacity"):
        bfb.bind_qtts_metadata(qtts_path, explicit_fp=None, capacity=1024, frames=768, prompt_max=256, lyrics_max=384, text_budget=510, varlen=True)

    # Build synthetic flat accel_qnn/ via stage_flat_bundle and verify exact two-way coverage + bbpack.
    p_max, l_max, tb, d_seq = bfb.resolve_varlen_dims(
        frames=cond.DEFAULT_VARLEN_FRAMES, capacity=cond.DEFAULT_VARLEN_CAPACITY, prefill=16,
        prompt_max=cond.DEFAULT_PROMPT_MAX, lyrics_max=cond.DEFAULT_LYRICS_MAX, text_budget=cond.DEFAULT_TEXT_BUDGET,
    )
    assert (p_max, l_max, tb, d_seq) == (256, 384, 510, 1280)
    jobs = bfb.plan_bundle_compile_jobs(tmp_path / "onnx", prefill=16, only=["dit0", "front_cond"], varlen=True)
    compiled_dir = tmp_path / "compiled"
    for j in jobs:
        d = compiled_dir / j.tag
        d.mkdir(parents=True)
        _make_fake_ctx_onnx(d / f"{j.tag}.ctx.onnx", f"{j.tag}.ctx_qnn.bin")
        (d / "audit.json").write_text(json.dumps({"bytes": 120}) + "\n")
    b_manifest = bfb.build_bundle_manifest(
        target="v79", capacity=cond.DEFAULT_VARLEN_CAPACITY, frames=768, prefill=16, prompt_len=p_max,
        lyrics_len=l_max, dit_seq=d_seq, lm_quant="w4a16", dit_quant="w4a16", opt_mode="3",
        verify_n=None, jobs=jobs, varlen=True, text_budget=tb, flat=True,
    )
    flat_dir = tmp_path / "accel_qnn"
    accel_manifest_path = bfb.stage_flat_bundle(
        compiled_dir, flat_dir, jobs, bundle_manifest=b_manifest,
        target="v79", opt_mode="3", capacity=cond.DEFAULT_VARLEN_CAPACITY, model_fp=fp.hex(),
    )
    assert (tmp_path / "bundle_manifest.json").is_file()
    assert not (flat_dir / "bundle_manifest.json").exists()
    accel_manifest = json.loads(accel_manifest_path.read_text())
    assert accel_manifest["model_fp"] == fp.hex()
    assert accel_manifest["compile_options"]["lm_max_seq"] == cond.DEFAULT_VARLEN_CAPACITY
    assert accel_manifest["ace_bundle"]["varlen"] is True
    assert accel_manifest["ace_bundle"]["dit_seq"] == 1280
    assert all(p.is_file() for p in flat_dir.iterdir())
    # Exact two-way file coverage matching HtpAssetStaging.kt & BbpackInstaller.kt.
    disk_files = {p.name for p in flat_dir.iterdir() if p.name != "accel_bundle_manifest.json"}
    declared_files = {fn for sg in accel_manifest["subgraphs"].values() for fn in sg["files"]}
    assert disk_files == declared_files
    assert {"dit0.audit.json", "front_cond.audit.json"} <= declared_files

    priv = tmp_path / "ace_key.pem"
    pub_out = tmp_path / "ace_key.pub"
    assert bbpack.main(["keygen", "--private-key", str(priv), "--public-key-out", str(pub_out)]) == 0
    capsys.readouterr()
    pub_hex = pub_out.read_text().strip()
    out_bbpack = tmp_path / "ace-v79.bbpack"
    assert bbpack.main([
        "pack", "--output", str(out_bbpack), "--pack-id", "ace-v79-test", "--model-id", "ace_music_flash",
        "--pack-version", "v1", "--target-arch", "v79", "--accel-backend", "qnn",
        "--qnn-sdk-version", "2.48.40", "--model", str(qtts_path), "--accel-dir", str(flat_dir),
        "--signing-key", str(priv),
    ]) == 0
    verified = bbpack.verify_bbpack(out_bbpack, public_key_hex=pub_hex, require_signature=True)
    assert verified["ok"] is True and verified["signatureVerified"] is True
    assert verified["modelFp"] == fp.hex()


def test_quantize_q8_0_g32_chunked_matches_full_and_rejects_bad():
    """Chunked Q8_0_G32 (non-divisible row_chunk and row_slice) is byte-identical and checks finiteness/shapes."""
    rng = np.random.default_rng(314)
    arr = rng.normal(scale=1.5, size=(13, 64)).astype(np.float32)
    arr[0, :32] = 0.0  # zero group edge case
    ref_full = quantize_q8_0_g32(arr, group_size=32)
    assert paq._quantize_q8_0_g32_chunked(arr, (13, 64), "full", row_chunk=5) == ref_full
    assert paq._quantize_q8_0_g32_chunked(_FakeTensor(arr), (13, 64), "fake", row_chunk=5) == ref_full

    ref_slice = quantize_q8_0_g32(arr[2:11], group_size=32)
    assert paq._quantize_q8_0_g32_chunked(arr, (13, 64), "slice", row_slice=(2, 11), row_chunk=5) == ref_slice
    assert paq._quantize_q8_0_g32_chunked(_FakeTensor(arr), (13, 64), "slice_t", row_slice=(2, 11), row_chunk=5) == ref_slice

    from qtts_packer.quant import quantize_q4_0_g32 as _q4_ref

    ref_q4_full = _q4_ref(arr, group_size=32)
    assert paq._quantize_q4_0_g32_chunked(arr, (13, 64), "q4_full", row_chunk=5) == ref_q4_full
    assert paq._quantize_q4_0_g32_chunked(_FakeTensor(arr), (13, 64), "q4_fake", row_chunk=5) == ref_q4_full
    ref_q4_slice = _q4_ref(arr[2:11], group_size=32)
    assert paq._quantize_q4_0_g32_chunked(arr, (13, 64), "q4_slice", row_slice=(2, 11), row_chunk=5) == ref_q4_slice
    assert paq._quantize_q4_0_g32_chunked(_FakeTensor(arr), (13, 64), "q4_slice_t", row_slice=(2, 11), row_chunk=5) == ref_q4_slice

    bad_arr = arr.copy()
    bad_arr[8, 17] = np.nan
    with pytest.raises(ValueError, match="Non-finite"):
        paq._quantize_q8_0_g32_chunked(bad_arr, (13, 64), "bad_nan", row_chunk=5)
    with pytest.raises(ValueError, match="expected shape"):
        paq._quantize_q8_0_g32_chunked(arr, (14, 64), "bad_shape", row_chunk=5)
    with pytest.raises(ValueError, match="K%32"):
        paq._quantize_q8_0_g32_chunked(arr[:, :60], (13, 60), "bad_k", row_chunk=5)
    with pytest.raises(ValueError, match="out of bounds"):
        paq._quantize_q8_0_g32_chunked(arr, (13, 64), "bad_slice", row_slice=(2, 14), row_chunk=5)

    # Unused tail rows (e.g. loop/initial_state[capacity:]) must still be checked in bounded chunks.
    tail_bad = np.zeros((13, 64), dtype=np.float32)
    tail_bad[11, 0] = np.nan
    paq._validate_finite_rows(tail_bad, 0, 5, "loop/initial_state", row_chunk=4)
    with pytest.raises(ValueError, match="Non-finite"):
        paq._validate_finite_rows(tail_bad, 5, 13, "loop/initial_state", row_chunk=4)


def test_pack_ace_gguf_rejects_nan_in_unused_loop_tail(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """pack_ace_gguf_to_qtts rejects a BF16 NaN in loop/initial_state at row >= capacity."""
    import gguf as gguf_mod

    cap = 2048
    loop_f32 = np.zeros((cap + 2, 2048), dtype=np.float32)
    loop_f32[cap, 0] = np.nan
    loop_bf16 = gguf_mod.quants.quantize(loop_f32, gguf_mod.GGMLQuantizationType.BF16)

    class _StubTensor:
        def __init__(self, data, ttype, shape):
            self.data, self.tensor_type, self.shape = data, ttype, shape

    t_map = {
        "dit/prompt_encoder.embed_tokens.weight": _StubTensor(np.zeros((1, 1), np.float32), gguf_mod.GGMLQuantizationType.F32, (1024, paq.TEXT_VOCAB_ROWS)),
        "dit/lyrics_encoder.embed_tokens.weight": _StubTensor(np.zeros((1, 1), np.float32), gguf_mod.GGMLQuantizationType.F32, (1024, paq.TEXT_VOCAB_ROWS)),
        "lm/model.language_model.embed_tokens.weight": _StubTensor(np.zeros((paq.LM_TOTAL_ROWS, 1), np.float32), gguf_mod.GGMLQuantizationType.F32, (2048, paq.LM_TOTAL_ROWS)),
        "lm/model.language_model.norm.weight": _StubTensor(np.zeros((2048,), np.float32), gguf_mod.GGMLQuantizationType.F32, (2048,)),
        "loop/initial_state": _StubTensor(loop_bf16, gguf_mod.GGMLQuantizationType.BF16, (2048, cap + 2)),
    }

    class _StubReader:
        def __init__(self, _path):
            self.fields = {"audiocpp.tensor_names": type("F", (), {"contents": lambda _s: list(t_map)})()}
            self.tensors = list(t_map.values())

    monkeypatch.setattr(paq, "extract_embedded_tokenizer", lambda _p: json.dumps({"model": {"type": "BPE", "vocab": {"a": 0}, "merges": ["a a"]}}).encode())
    monkeypatch.setattr(paq, "WeightsOnly", _StubReader)
    monkeypatch.setattr(paq, "_quantize_q8_0_g32_chunked", lambda *a, **k: b"")
    with pytest.raises(ValueError, match="Non-finite.*loop/initial_state"):
        paq.pack_ace_gguf_to_qtts(tmp_path / "unused.gguf", tmp_path / "out.qtts", capacity=cap)
