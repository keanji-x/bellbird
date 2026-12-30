"""Unit tests for optional ACMK0001 DSpark Markov blob packing in pack_ace_qtts.py."""

import json
import struct
import sys
import types
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
REPO_ROOT = HERE.parents[2]
for _p in (str(HERE), str(REPO_ROOT / "tools" / "qtts-packer")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _import_pack_ace_qtts():
    """Import pack_ace_qtts without leaking gguf/onnx stubs into the pytest session."""
    injected: list[str] = []
    try:
        if "gguf" not in sys.modules:
            try:
                import gguf  # noqa: F401
            except ModuleNotFoundError:
                g = types.ModuleType("gguf")
                g.GGUFReader = object
                g.GGUFValueType = types.SimpleNamespace(ARRAY=9, UINT8=0)
                sys.modules["gguf"] = g
                injected.append("gguf")
        if "onnx" not in sys.modules:
            try:
                import onnx  # noqa: F401
            except ModuleNotFoundError:
                o = types.ModuleType("onnx")
                o.TensorProto = object
                o.numpy_helper = types.ModuleType("onnx.numpy_helper")
                o.helper = types.ModuleType("onnx.helper")
                sys.modules["onnx"] = o
                injected.append("onnx")
        import pack_ace_qtts as mod  # noqa: E402
        return mod
    finally:
        for name in injected:
            sys.modules.pop(name, None)


paq = _import_pack_ace_qtts()
from qtts_packer.format import QuantDType, inspect_qtts_container  # noqa: E402
from qtts_packer.quant import dequantize_q4_0_g32, quantize_q4_0_g32, quantize_q8_0_g32  # noqa: E402


def _make_markov_blob(vocab: int, dim: int, val: float = 0.25) -> bytes:
    header = b"ACMK0001" + struct.pack("<II", vocab, dim)
    w = np.full((2, vocab, dim), val, dtype="<f2")
    return header + w.tobytes()


def _minimal_tok_bytes() -> bytes:
    return json.dumps({
        "version": "1.0",
        "model": {"type": "BPE", "vocab": {"a": 0, "b": 1}, "merges": ["a b"]},
    }).encode("utf-8")


def _build_minimal(
    tmp_path: Path, name: str, markov_blob: bytes | None, *, embed_quant: str = "q8"
) -> Path:
    out = tmp_path / name
    vk = b"ACEDEC01" + b"\x00" * (256 - 8)
    rng = np.random.default_rng(42)
    paq.build_ace_qtts(
        out,
        prompt_emb=rng.normal(scale=0.5, size=(2, 32)).astype(np.float32),
        lyrics_emb=rng.normal(scale=0.5, size=(2, 32)).astype(np.float32),
        lm_text_emb=rng.normal(scale=0.5, size=(2, 32)).astype(np.float32),
        lm_music_emb=np.zeros((2, 32), dtype=np.float32),
        lm_norm_w=np.zeros((32,), dtype=np.float32),
        loop_initial=np.zeros((64, 32), dtype=np.float32),
        loop_decay=np.ones((32,), dtype=np.float32),
        dit_music_emb=np.zeros((2, 16), dtype=np.float32),
        dit_mask_emb=np.zeros((2, 32), dtype=np.float32),
        dit_time_emb=np.zeros((4, 32), dtype=np.float32),
        dit_null_token=np.zeros((32,), dtype=np.float32),
        dit_silence_latents=np.zeros((4, 128), dtype=np.float32),
        vk_blob=vk,
        tokenizer_bytes=_minimal_tok_bytes(),
        dspark_markov_blob=markov_blob,
        embed_quant=embed_quant,
        capacity=64,
        frames=4,
        prompt_max=4,
        lyrics_max=4,
        text_budget=8,
    )
    return out


def test_validate_dspark_markov_blob_accepts_valid_and_rejects_malformed():
    good = _make_markov_blob(4, 3, 0.5)
    assert paq.validate_dspark_markov_blob(good) == (4, 3)

    bad_magic = b"BADMAGIC" + good[8:]
    zero_vocab = b"ACMK0001" + struct.pack("<II", 0, 3)
    zero_dim = b"ACMK0001" + struct.pack("<II", 4, 0)
    truncated = good[:-2]
    odd_len = good + b"\x00"
    nan_blob = bytearray(good)
    nan_blob[16:18] = struct.pack("<H", 0x7E00)  # FP16 NaN
    inf_blob = bytearray(good)
    inf_blob[16:18] = struct.pack("<H", 0x7C00)  # FP16 +Inf

    for case in (b"", bad_magic, zero_vocab, zero_dim, truncated, odd_len, bytes(nan_blob), bytes(inf_blob)):
        with pytest.raises(ValueError):
            paq.validate_dspark_markov_blob(case)


def test_build_ace_qtts_optional_dspark_markov_tensor(tmp_path: Path):
    qtts_v1 = _build_minimal(tmp_path, "v1.qtts", None)
    rb_v1 = inspect_qtts_container(qtts_v1)
    assert "ace.decoder.vk_blob" in rb_v1.tensors
    assert "ace.dspark.markov_blob" not in rb_v1.tensors

    markov = _make_markov_blob(2, 2, -0.5)
    qtts_v2 = _build_minimal(tmp_path, "v2.qtts", markov)
    rb_v2 = inspect_qtts_container(qtts_v2)
    assert "ace.dspark.markov_blob" in rb_v2.tensors
    entry = rb_v2.tensors["ace.dspark.markov_blob"]
    assert entry["dtype"] == QuantDType.F16
    assert entry["shape"] == (len(markov) // 2,)
    with qtts_v2.open("rb") as fp:
        fp.seek(entry["data_offset"])
        assert fp.read(entry["data_len"]) == markov

    with pytest.raises(ValueError):
        _build_minimal(tmp_path, "bad.qtts", markov[:-2])
    # Well-formed ACMK0001 blob whose vocab (4) mismatches lm_music_emb.shape[0] (2).
    with pytest.raises(ValueError, match="vocab"):
        _build_minimal(tmp_path, "bad_vocab.qtts", _make_markov_blob(4, 2, 0.25))


def test_build_ace_qtts_embed_quant_q4_and_q8_parity(tmp_path: Path):
    q8_path = _build_minimal(tmp_path, "embed_q8.qtts", None, embed_quant="q8")
    q4_path = _build_minimal(tmp_path, "embed_q4.qtts", None, embed_quant="q4")

    rb_q8 = inspect_qtts_container(q8_path)
    rb_q4 = inspect_qtts_container(q4_path)
    assert rb_q8.metadata["model_config"]["embed_quant"] == "q8"
    assert rb_q4.metadata["model_config"]["embed_quant"] == "q4"

    for name in ("ace.prompt.embed_tokens", "ace.lyrics.embed_tokens", "ace.lm.text_embed_tokens"):
        assert rb_q8.tensors[name]["dtype"] == QuantDType.Q8_0G32
        assert rb_q4.tensors[name]["dtype"] == QuantDType.Q4_0G32
        assert rb_q4.tensors[name]["data_len"] < rb_q8.tensors[name]["data_len"]
    # Music embeddings stay FP16 regardless of embed_quant.
    assert rb_q4.tensors["ace.lm.music_embed_tokens"]["dtype"] == QuantDType.F16

    with pytest.raises(ValueError, match="Unsupported embed_quant"):
        _build_minimal(tmp_path, "bad_quant.qtts", None, embed_quant="q2")


def test_quantize_q4_0_g32_chunked_matches_canonical_and_rejects_bad():
    rng = np.random.default_rng(123)
    arr = rng.normal(scale=1.2, size=(13, 64)).astype(np.float32)
    arr[0, :32] = 0.0  # zero-scale group edge case

    ref_full = quantize_q4_0_g32(arr, group_size=32)
    chunked_full = paq._quantize_q4_0_g32_chunked(arr, (13, 64), "full", row_chunk=5)
    assert chunked_full == ref_full
    deq = dequantize_q4_0_g32(chunked_full, 13, 64, group_size=32)
    assert np.allclose(deq[0, :32], 0.0)
    assert np.max(np.abs(deq - arr)) < 0.65

    ref_slice = quantize_q4_0_g32(arr[2:11], group_size=32)
    assert paq._quantize_q4_0_g32_chunked(arr, (13, 64), "slice", row_slice=(2, 11), row_chunk=4) == ref_slice
    assert paq._quantize_q8_0_g32_chunked(arr, (13, 64), "q8_full", row_chunk=5) == quantize_q8_0_g32(arr, group_size=32)

    bad = arr.copy()
    bad[9, 5] = np.nan
    with pytest.raises(ValueError, match="Non-finite"):
        paq._quantize_q4_0_g32_chunked(bad, (13, 64), "bad_nan", row_chunk=5)
    with pytest.raises(ValueError, match="expected shape"):
        paq._quantize_q4_0_g32_chunked(arr, (12, 64), "bad_shape", row_chunk=5)
    with pytest.raises(ValueError, match="K%32"):
        paq._quantize_q4_0_g32_chunked(arr[:, :60], (13, 60), "bad_k", row_chunk=5)
    with pytest.raises(ValueError, match="out of bounds"):
        paq._quantize_q4_0_g32_chunked(arr, (13, 64), "bad_slice", row_slice=(2, 14), row_chunk=5)

    # Mismatched decoded chunk shape (declared (2, 64) vs decoded (2, 32)) must fail closed.
    class _MismatchDecodedTensor:
        shape = (64, 2)  # GGUF reversed shape -> _tensor_shape returns (2, 64)
        tensor_type = 0
        data = np.zeros((2, 32), dtype=np.float32)

    orig_dequant = getattr(paq.gguf, "dequantize", None)
    paq.gguf.dequantize = lambda data, _tt: data
    try:
        for fn in (paq._quantize_q4_0_g32_chunked, paq._quantize_q8_0_g32_chunked):
            with pytest.raises(ValueError, match="decoded slice"):
                fn(_MismatchDecodedTensor(), (2, 64), "bad_decoded", row_chunk=2)
    finally:
        if orig_dequant is None:
            delattr(paq.gguf, "dequantize")
        else:
            paq.gguf.dequantize = orig_dequant


def test_pack_ace_gguf_to_qtts_dispatches_embed_quant_q4(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """pack_ace_gguf_to_qtts runs real chunked Q4 quantization and writes QuantDType.Q4_0G32."""
    monkeypatch.setattr(paq, "TEXT_VOCAB_ROWS", 4)
    monkeypatch.setattr(paq, "LM_MUSIC_FIRST", 4)
    monkeypatch.setattr(paq, "LM_MUSIC_COUNT", 2)
    monkeypatch.setattr(paq, "LM_TOTAL_ROWS", 6)

    rng = np.random.default_rng(77)
    prompt_w = rng.normal(scale=0.5, size=(4, 1024)).astype(np.float32)
    lyrics_w = rng.normal(scale=0.5, size=(4, 1024)).astype(np.float32)
    lm_w = rng.normal(scale=0.5, size=(6, 2048)).astype(np.float32)
    t_map = {
        "dit/prompt_encoder.embed_tokens.weight": prompt_w,
        "dit/lyrics_encoder.embed_tokens.weight": lyrics_w,
        "lm/model.language_model.embed_tokens.weight": lm_w,
        "lm/model.language_model.norm.weight": np.zeros((2048,), dtype=np.float32),
        "loop/initial_state": np.zeros((64, 2048), dtype=np.float32),
        "loop/decay": np.ones((2048,), dtype=np.float32),
        "dit/model.embeddings.ace_music_token_embed.weight": np.zeros((2, 512), dtype=np.float32),
        "dit/model.embeddings.mask_embed.weight": np.zeros((2, 2048), dtype=np.float32),
        "dit/model.embeddings.time_embed.weight": np.zeros((4096, 2048), dtype=np.float16),
        "dit/model.vocal_ref_encoder.null_token": np.zeros((2048,), dtype=np.float32),
        "dit/silence_latents": np.zeros((10000, 128), dtype=np.float32),
    }

    class _StubReader:
        def __init__(self, _path):
            self.fields = {"audiocpp.tensor_names": type("F", (), {"contents": lambda _s: list(t_map)})()}
            self.tensors = list(t_map.values())

    monkeypatch.setattr(paq, "extract_embedded_tokenizer", lambda _p: _minimal_tok_bytes())
    monkeypatch.setattr(paq, "WeightsOnly", _StubReader)

    out_path = tmp_path / "gguf_q4.qtts"
    paq.pack_ace_gguf_to_qtts(
        tmp_path / "unused.gguf",
        out_path,
        embed_quant="q4",
        capacity=64,
        frames=4,
        prompt_max=4,
        lyrics_max=4,
        text_budget=8,
        omit_vk_blob=True,
    )
    rb = inspect_qtts_container(out_path)
    assert rb.metadata["model_config"]["embed_quant"] == "q4"
    expected_payloads = {
        "ace.prompt.embed_tokens": quantize_q4_0_g32(prompt_w, group_size=32),
        "ace.lyrics.embed_tokens": quantize_q4_0_g32(lyrics_w, group_size=32),
        "ace.lm.text_embed_tokens": quantize_q4_0_g32(lm_w[:4], group_size=32),
    }
    with out_path.open("rb") as fp:
        for name, exp_bytes in expected_payloads.items():
            entry = rb.tensors[name]
            assert entry["dtype"] == QuantDType.Q4_0G32
            assert entry["data_len"] == len(exp_bytes)
            fp.seek(entry["data_offset"])
            assert fp.read(entry["data_len"]) == exp_bytes
    assert rb.tensors["ace.lm.music_embed_tokens"]["dtype"] == QuantDType.F16

    with pytest.raises(ValueError, match="Unsupported embed_quant"):
        paq.pack_ace_gguf_to_qtts(tmp_path / "unused.gguf", tmp_path / "bad.qtts", embed_quant="q2")
