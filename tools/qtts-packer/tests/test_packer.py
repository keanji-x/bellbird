"""Unit tests for `qtts-packer`: quantization, 45K vocab pruning, encoder stripping, and `.qtts` format."""

from __future__ import annotations

import mmap
from pathlib import Path

import numpy as np
import pytest

from qtts_packer.cli import _detect_arch, build_synthetic_qwen3_checkpoint
from qtts_packer.format import (
    QTTS_FLAG_ENCODER_STRIPPED,
    QTTS_FLAG_HAS_PREFIX_KV,
    QTTS_FLAG_VOCAB_PRUNED,
    QuantDType,
    TensorBlob,
    TensorModule,
    inspect_qtts_container,
    write_qtts_container,
)
from qtts_packer.packer import PackConfig, pack_qwen3_tts, select_quant_dtype
from qtts_packer.quant import (
    dequantize_q4_0_g32,
    dequantize_q8_0_g32,
    quantize_q4_0_g32,
    quantize_q8_0_g32,
)
from qtts_packer.voxcpm15 import VoxCpm15PackConfig, select_voxcpm15_quant_dtype


def test_q4_and_q8_canonical_quantization_roundtrip() -> None:
    rng = np.random.default_rng(123)
    w = rng.uniform(-0.8, 0.8, size=(32, 128)).astype(np.float32)

    q4_bytes = quantize_q4_0_g32(w, group_size=32)
    deq4 = dequantize_q4_0_g32(q4_bytes, 32, 128, group_size=32)
    assert np.max(np.abs(w - deq4)) < 0.12
    # Cosine similarity should remain very high
    cos4 = float(np.dot(w.ravel(), deq4.ravel()) / (np.linalg.norm(w) * np.linalg.norm(deq4)))
    assert cos4 > 0.99

    q8_bytes = quantize_q8_0_g32(w, group_size=32)
    deq8 = dequantize_q8_0_g32(q8_bytes, 32, 128, group_size=32)
    assert np.max(np.abs(w - deq8)) < 0.015


def test_pack_qwen3_tts_pruning_stripping_mixed_quant_and_prefix_kv(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "hf_ckpt"
    out_qtts = tmp_path / "qwen3_1.7b_fixture.qtts"
    build_synthetic_qwen3_checkpoint(ckpt_dir, vocab_size=1024, hidden=128)

    cfg = PackConfig(
        target_vocab_size=384,
        cp_quant="q4",
        high_precision_sensitive_talker=True,
        strip_speech_encoder=True,
        synthetic_prefix_kv=True,
        synthetic_prefix_layers=4,
        synthetic_prefix_len=8,
        synthetic_prefix_kv_heads=4,
        synthetic_prefix_head_dim=32,
    )
    report = pack_qwen3_tts(ckpt_dir, out_qtts, cfg)

    assert report.stripped_encoder_tensors == 2
    assert report.orig_vocab_size == 1024
    assert report.pruned_vocab_size == 384
    assert report.prefix_kv_voices == 4

    rb = inspect_qtts_container(out_qtts)
    assert rb.flags & QTTS_FLAG_ENCODER_STRIPPED
    assert rb.flags & QTTS_FLAG_VOCAB_PRUNED
    assert rb.flags & QTTS_FLAG_HAS_PREFIX_KV
    assert rb.vocab_count == 384
    assert rb.orig_vocab_size == 1024
    assert rb.pruned_to_orig_ids is not None
    # Verify all 4 special tokens (IDs 1020..1023) were preserved!
    kept_set = set(int(x) for x in rb.pruned_to_orig_ids.tolist())
    assert {1020, 1021, 1022, 1023}.issubset(kept_set)

    # Verify encoder tensors were completely stripped
    for name in rb.tensors:
        assert "speech_tokenizer.encoder" not in name
        assert "speaker_encoder" not in name

    # Verify mixed-precision layer-wise quantization policy
    assert rb.tensors["talker.model.text_embedding.weight"]["dtype"] == QuantDType.F16
    assert rb.tensors["talker.model.text_embedding.weight"]["shape"] == (384, 128)
    assert rb.tensors["talker.model.layers.0.input_layernorm.weight"]["dtype"] == QuantDType.F32
    assert rb.tensors["talker.model.layers.0.self_attn.q_proj.weight"]["dtype"] == QuantDType.Q4_0G32
    assert rb.tensors["talker.model.layers.0.self_attn.v_proj.weight"]["dtype"] == QuantDType.Q8_0G32
    assert rb.tensors["talker.model.layers.0.mlp.down_proj.weight"]["dtype"] == QuantDType.Q8_0G32
    assert rb.tensors["code_predictor.layers.0.self_attn.q_proj.weight"]["dtype"] == QuantDType.Q4_0G32
    assert rb.tensors["code_predictor.lm_heads.0.weight"]["dtype"] == QuantDType.Q8_0G32
    assert rb.tensors["speech_tokenizer.decoder.conv_in.weight"]["dtype"] == QuantDType.F16
    assert rb.tensors["speech_tokenizer.decoder.snake0.alpha"]["dtype"] == QuantDType.F32
    assert rb.tensors["speech_tokenizer.decoder.conv_in.weight"]["module"] == TensorModule.CODE2WAV

    # Verify pre-baked curated voice Prefix KV entries
    assert "zh_narrator_calm" in rb.prefix_kv
    assert rb.prefix_kv["zh_narrator_calm"]["prefix_len"] == 8
    assert rb.prefix_kv["zh_narrator_calm"]["kv_dtype"] == QuantDType.F16


def test_gpt2_byte_level_cjk_and_space_english_retained_during_pruning() -> None:
    import json
    from qtts_packer.vocab_prune import _GPT2_UNICODE_TO_BYTE, prune_vocabulary

    b2u = {v: k for k, v in _GPT2_UNICODE_TO_BYTE.items()}
    enc = lambda s: "".join(b2u[b] for b in s.encode("utf-8"))

    vocab: dict[str, int] = {b2u[b]: b for b in range(256)}
    # Add low-priority rare ASCII tokens and high-priority GPT-2-encoded CJK & space-English tokens
    for i in range(256, 360):
        vocab[f"rare_{i}"] = i
    vocab[enc("你好")] = 380
    vocab[enc("，")] = 381
    vocab[enc(" world")] = 382
    tok_data = {
        "version": "1.0",
        "added_tokens": [{"id": 390, "content": "<|im_start|>", "special": True}],
        "model": {"type": "BPE", "vocab": vocab},
    }
    pruned = prune_vocabulary(tok_data, orig_vocab_size=391, target_vocab_size=300)
    pruned_vocab = json.loads(pruned.pruned_tokenizer_json)["model"]["vocab"]
    assert enc("你好") in pruned_vocab
    assert enc("，") in pruned_vocab
    # Space-prefixed English token has higher orig_id than rare_256..295, check decoded ASCII priority works
    kept = set(int(x) for x in pruned.pruned_to_orig_ids.tolist())
    assert 380 in kept and 381 in kept and 390 in kept


def test_general_punctuation_curly_quotes_ellipsis_emdash_survive_pruning() -> None:
    import json
    from qtts_packer.vocab_prune import _GPT2_UNICODE_TO_BYTE, prune_vocabulary

    b2u = {v: k for k, v in _GPT2_UNICODE_TO_BYTE.items()}
    enc = lambda s: "".join(b2u[b] for b in s.encode("utf-8"))

    vocab: dict[str, int] = {b2u[b]: b for b in range(256)}
    # Fill lower IDs with ASCII tokens (priority 3) so only priority <= 2 tokens survive tight pruning.
    for i in range(256, 360):
        vocab[f"ascii_{i}"] = i
    punct_tokens = {
        "“": 370,
        "”": 371,
        "……": 372,
        "——": 373,
    }
    for tok, tid in punct_tokens.items():
        vocab[enc(tok)] = tid
    tok_data = {
        "version": "1.0",
        "added_tokens": [{"id": 380, "content": "<|im_start|>", "special": True}],
        "model": {"type": "BPE", "vocab": vocab},
    }
    pruned = prune_vocabulary(tok_data, orig_vocab_size=381, target_vocab_size=280)
    pruned_vocab = json.loads(pruned.pruned_tokenizer_json)["model"]["vocab"]
    kept = set(int(x) for x in pruned.pruned_to_orig_ids.tolist())
    for tok, tid in punct_tokens.items():
        assert enc(tok) in pruned_vocab, f"General punctuation token {tok!r} was pruned"
        assert tid in kept, f"Original token ID {tid} for {tok!r} missing from remap"
    assert 380 in kept


def test_voxcpm15_weight_norm_folding_matches_pytorch() -> None:
    import warnings
    import torch
    from torch import nn
    from torch.nn.utils import remove_weight_norm, weight_norm

    from qtts_packer.voxcpm15 import fold_audiovae_state_dict, fold_weight_norm

    torch.manual_seed(7)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        conv = weight_norm(nn.Conv1d(16, 32, kernel_size=7))
        dw_conv = weight_norm(nn.Conv1d(32, 32, kernel_size=7, groups=32))
        tconv = weight_norm(nn.ConvTranspose1d(32, 16, kernel_size=14, stride=7))

    raw_sd = {
        "encoder.block.0.weight_g": np.ones((16, 1, 1), dtype=np.float32),
        "encoder.block.0.weight_v": np.ones((16, 1, 7), dtype=np.float32),
        "decoder.model.0.weight_g": dw_conv.weight_g.detach().numpy(),
        "decoder.model.0.weight_v": dw_conv.weight_v.detach().numpy(),
        "decoder.model.0.bias": dw_conv.bias.detach().numpy(),
        "decoder.model.1.weight_g": conv.weight_g.detach().numpy(),
        "decoder.model.1.weight_v": conv.weight_v.detach().numpy(),
        "decoder.model.1.bias": conv.bias.detach().numpy(),
        "decoder.model.2.block.1.weight_g": tconv.weight_g.detach().numpy(),
        "decoder.model.2.block.1.weight_v": tconv.weight_v.detach().numpy(),
        "decoder.model.2.block.1.bias": tconv.bias.detach().numpy(),
        "decoder.model.2.block.0.alpha": np.ones((1, 32, 1), dtype=np.float32),
    }

    # Direct fold_weight_norm check against PyTorch remove_weight_norm
    folded_items, stripped_cnt, _ = fold_audiovae_state_dict(raw_sd, strip_encoder=True)
    assert stripped_cnt == 2
    folded_map = dict(folded_items)
    assert not any("encoder." in k for k in folded_map)
    assert not any(k.endswith(".weight_g") or k.endswith(".weight_v") for k in folded_map)

    with torch.no_grad():
        remove_weight_norm(dw_conv)
        remove_weight_norm(conv)
        remove_weight_norm(tconv)

    np.testing.assert_allclose(
        folded_map["audio_vae.decoder.model.0.weight"],
        dw_conv.weight.detach().numpy(),
        atol=1e-6,
        rtol=1e-6,
    )
    np.testing.assert_allclose(
        folded_map["audio_vae.decoder.model.1.weight"],
        conv.weight.detach().numpy(),
        atol=1e-6,
        rtol=1e-6,
    )
    np.testing.assert_allclose(
        folded_map["audio_vae.decoder.model.2.block.1.weight_taps"],
        tconv.weight.detach().numpy().transpose(2, 1, 0),
        atol=1e-6,
        rtol=1e-6,
    )

    # Also test direct helper on ConvTranspose1d shape [in_ch, out_ch, k]
    rng = np.random.default_rng(99)
    g = rng.uniform(0.5, 2.0, size=(24, 1, 1)).astype(np.float32)
    v = rng.normal(0.0, 0.3, size=(24, 12, 6)).astype(np.float32)
    w = fold_weight_norm(g, v)
    row_norms = np.linalg.norm(w.reshape(24, -1), axis=1)
    np.testing.assert_allclose(row_norms, g[:, 0, 0], atol=1e-5, rtol=1e-5)


def test_pack_voxcpm15_end_to_end(tmp_path: Path) -> None:
    import json
    import torch
    from torch import nn
    from torch.nn.utils import remove_weight_norm, weight_norm

    from qtts_packer.cli import main as cli_main
    from qtts_packer.safetensors_io import save_safetensors

    ckpt_dir = tmp_path / "voxcpm15_ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_qtts = tmp_path / "voxcpm15_fixture.qtts"

    rng = np.random.default_rng(2026)
    h = 64
    inter = 128
    kv_dim = 32
    feat_dim = 32
    vocab_size = 256

    tensors = {
        "base_lm.embed_tokens.weight": rng.normal(0, 0.1, (vocab_size, h)).astype(np.float32),
        "base_lm.norm.weight": np.ones(h, dtype=np.float32),
        "residual_lm.norm.weight": np.ones(h, dtype=np.float32),
        "feat_encoder.encoder.norm.weight": np.ones(h, dtype=np.float32),
        "feat_decoder.estimator.decoder.norm.weight": np.ones(h, dtype=np.float32),
        "feat_encoder.special_token": rng.normal(0, 0.05, (1, 1, 1, h)).astype(np.float32),
        "feat_encoder.in_proj.weight": rng.normal(0, 0.1, (h, feat_dim)).astype(np.float32),
        "feat_encoder.in_proj.bias": np.zeros(h, dtype=np.float32),
        "enc_to_lm_proj.weight": rng.normal(0, 0.1, (h, h)).astype(np.float32),
        "enc_to_lm_proj.bias": np.zeros(h, dtype=np.float32),
        "lm_to_dit_proj.weight": rng.normal(0, 0.1, (h, h)).astype(np.float32),
        "lm_to_dit_proj.bias": np.zeros(h, dtype=np.float32),
        "res_to_dit_proj.weight": rng.normal(0, 0.1, (h, h)).astype(np.float32),
        "res_to_dit_proj.bias": np.zeros(h, dtype=np.float32),
        "fsq_layer.in_proj.weight": rng.normal(0, 0.1, (32, h)).astype(np.float32),
        "fsq_layer.in_proj.bias": np.zeros(32, dtype=np.float32),
        "fsq_layer.out_proj.weight": rng.normal(0, 0.1, (h, 32)).astype(np.float32),
        "fsq_layer.out_proj.bias": np.zeros(h, dtype=np.float32),
        "stop_proj.weight": rng.normal(0, 0.1, (h, h)).astype(np.float32),
        "stop_proj.bias": np.zeros(h, dtype=np.float32),
        "stop_head.weight": rng.normal(0, 0.1, (2, h)).astype(np.float32),
        "feat_decoder.estimator.in_proj.weight": rng.normal(0, 0.1, (h, feat_dim)).astype(np.float32),
        "feat_decoder.estimator.in_proj.bias": np.zeros(h, dtype=np.float32),
        "feat_decoder.estimator.cond_proj.weight": rng.normal(0, 0.1, (h, feat_dim)).astype(np.float32),
        "feat_decoder.estimator.cond_proj.bias": np.zeros(h, dtype=np.float32),
        "feat_decoder.estimator.out_proj.weight": rng.normal(0, 0.1, (feat_dim, h)).astype(np.float32),
        "feat_decoder.estimator.out_proj.bias": np.zeros(feat_dim, dtype=np.float32),
        "feat_decoder.estimator.time_mlp.linear_1.weight": rng.normal(0, 0.1, (h, h)).astype(np.float32),
        "feat_decoder.estimator.time_mlp.linear_1.bias": np.zeros(h, dtype=np.float32),
        "feat_decoder.estimator.delta_time_mlp.linear_1.weight": rng.normal(0, 0.1, (h, h)).astype(np.float32),
        "feat_decoder.estimator.delta_time_mlp.linear_1.bias": np.zeros(h, dtype=np.float32),
    }
    for prefix in (
        "base_lm.layers.0",
        "residual_lm.layers.0",
        "feat_encoder.encoder.layers.0",
        "feat_decoder.estimator.decoder.layers.0",
    ):
        tensors[f"{prefix}.input_layernorm.weight"] = np.ones(h, dtype=np.float32)
        tensors[f"{prefix}.post_attention_layernorm.weight"] = np.ones(h, dtype=np.float32)
        tensors[f"{prefix}.self_attn.q_proj.weight"] = rng.normal(0, 0.1, (h, h)).astype(np.float32)
        tensors[f"{prefix}.self_attn.k_proj.weight"] = rng.normal(0, 0.1, (kv_dim, h)).astype(np.float32)
        tensors[f"{prefix}.self_attn.v_proj.weight"] = rng.normal(0, 0.1, (kv_dim, h)).astype(np.float32)
        tensors[f"{prefix}.self_attn.o_proj.weight"] = rng.normal(0, 0.1, (h, h)).astype(np.float32)
        tensors[f"{prefix}.mlp.gate_proj.weight"] = rng.normal(0, 0.1, (inter, h)).astype(np.float32)
        tensors[f"{prefix}.mlp.up_proj.weight"] = rng.normal(0, 0.1, (inter, h)).astype(np.float32)
        tensors[f"{prefix}.mlp.down_proj.weight"] = rng.normal(0, 0.1, (h, inter)).astype(np.float32)

    save_safetensors(ckpt_dir / "model.safetensors", tensors, bf16_keys=set(tensors.keys()))

    torch.manual_seed(11)
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        dec_conv = weight_norm(nn.Conv1d(feat_dim, h, kernel_size=1))
        dec_tconv = weight_norm(nn.ConvTranspose1d(h, 32, kernel_size=14, stride=7))
    vae_sd = {
        "encoder.block.0.weight_g": torch.ones(16, 1, 1),
        "encoder.block.0.weight_v": torch.randn(16, 1, 7),
        "encoder.block.0.bias": torch.zeros(16),
        "decoder.model.1.weight_g": dec_conv.weight_g.detach().clone(),
        "decoder.model.1.weight_v": dec_conv.weight_v.detach().clone(),
        "decoder.model.1.bias": dec_conv.bias.detach().clone(),
        "decoder.model.2.block.0.alpha": torch.ones(1, h, 1),
        "decoder.model.2.block.1.weight_g": dec_tconv.weight_g.detach().clone(),
        "decoder.model.2.block.1.weight_v": dec_tconv.weight_v.detach().clone(),
        "decoder.model.2.block.1.bias": dec_tconv.bias.detach().clone(),
    }
    torch.save({"metadata": {"kwargs": {"sample_rate": 44100}}, "state_dict": vae_sd}, ckpt_dir / "audiovae.pth")

    cfg_json = {
        "architecture": "voxcpm",
        "lm_config": {
            "hidden_size": h,
            "intermediate_size": inter,
            "num_attention_heads": 8,
            "num_hidden_layers": 1,
            "num_key_value_heads": 4,
            "vocab_size": vocab_size,
            "use_mup": False,
        },
        "patch_size": 4,
        "feat_dim": feat_dim,
        "residual_lm_num_layers": 1,
        "encoder_config": {"hidden_dim": h, "ffn_dim": inter, "num_heads": 8, "num_layers": 1},
        "dit_config": {"hidden_dim": h, "ffn_dim": inter, "num_heads": 8, "num_layers": 1},
        "audio_vae_config": {"decoder_rates": [7, 7, 6, 3, 2], "sample_rate": 44100},
    }
    (ckpt_dir / "config.json").write_text(json.dumps(cfg_json), encoding="utf-8")

    tok_json = {
        "version": "1.0",
        "added_tokens": [{"id": 1, "content": "<s>", "special": True}],
        "model": {"type": "BPE", "vocab": {"<unk>": 0, "<s>": 1, "你": 2, "好": 3}, "merges": []},
    }
    (ckpt_dir / "tokenizer.json").write_text(json.dumps(tok_json, ensure_ascii=False), encoding="utf-8")

    rc = cli_main(["pack", "--arch", "voxcpm15", "--input", str(ckpt_dir), "--output", str(out_qtts)])
    assert rc == 0

    rb = inspect_qtts_container(out_qtts)
    assert rb.metadata["model_arch"] == "voxcpm15"
    assert rb.metadata["sample_rate"] == 44100
    assert abs(rb.metadata["frame_rate_hz"] - 6.25) < 1e-5
    assert rb.metadata["model_config"]["architecture"] == "voxcpm"
    assert rb.flags & QTTS_FLAG_ENCODER_STRIPPED
    assert not (rb.flags & QTTS_FLAG_VOCAB_PRUNED)
    assert rb.vocab_count == vocab_size
    assert rb.orig_vocab_size == vocab_size

    # Encoder stripped, weight_norm folded
    assert not any("audio_vae.encoder." in name for name in rb.tensors)
    assert not any(name.endswith(".weight_g") or name.endswith(".weight_v") for name in rb.tensors)
    assert "audio_vae.decoder.model.1.weight" in rb.tensors
    assert "audio_vae.decoder.model.2.block.1.weight_taps" in rb.tensors

    # Verify mixed precision policy
    assert rb.tensors["base_lm.embed_tokens.weight"]["dtype"] == QuantDType.F16
    assert rb.tensors["base_lm.embed_tokens.weight"]["module"] == TensorModule.TEXT_EMBEDDING
    assert rb.tensors["base_lm.layers.0.self_attn.q_proj.weight"]["dtype"] == QuantDType.Q4_0G32
    assert rb.tensors["base_lm.layers.0.self_attn.v_proj.weight"]["dtype"] == QuantDType.Q8_0G32
    assert rb.tensors["base_lm.layers.0.mlp.down_proj.weight"]["dtype"] == QuantDType.Q8_0G32
    assert rb.tensors["residual_lm.layers.0.mlp.gate_proj.weight"]["dtype"] == QuantDType.Q4_0G32
    assert rb.tensors["feat_encoder.encoder.layers.0.self_attn.o_proj.weight"]["dtype"] == QuantDType.Q4_0G32
    assert rb.tensors["feat_decoder.estimator.decoder.layers.0.self_attn.v_proj.weight"]["dtype"] == QuantDType.Q8_0G32
    assert rb.tensors["fsq_layer.in_proj.weight"]["dtype"] == QuantDType.Q8_0G32
    assert rb.tensors["stop_head.weight"]["dtype"] == QuantDType.Q8_0G32
    assert rb.tensors["feat_encoder.special_token"]["dtype"] == QuantDType.F32
    assert rb.tensors["audio_vae.decoder.model.2.block.1.weight_taps"]["dtype"] == QuantDType.F16
    assert rb.tensors["audio_vae.decoder.model.2.block.1.weight_taps"]["module"] == TensorModule.CODE2WAV
    assert rb.tensors["audio_vae.decoder.model.2.block.0.alpha"]["dtype"] == QuantDType.F32
    assert rb.tensors["audio_vae.decoder.model.2.block.1.bias"]["dtype"] == QuantDType.F32

    # Verify folded & pre-transposed F16 weight_taps match PyTorch remove_weight_norm numerically
    with torch.no_grad():
        remove_weight_norm(dec_tconv)
    raw = out_qtts.read_bytes()
    tmeta = rb.tensors["audio_vae.decoder.model.2.block.1.weight_taps"]
    packed_f16 = np.frombuffer(
        raw[tmeta["data_offset"] : tmeta["data_offset"] + tmeta["data_len"]], dtype="<f2"
    ).reshape(tmeta["shape"]).astype(np.float32)
    np.testing.assert_allclose(
        packed_f16, dec_tconv.weight.detach().numpy().transpose(2, 1, 0), atol=2e-3, rtol=2e-3
    )


@pytest.mark.parametrize("dtype", [QuantDType.Q4_0G32, QuantDType.Q8_0G32])
def test_fingerprint_tracks_quantized_payload_with_identical_layout(tmp_path: Path, dtype: QuantDType) -> None:
    path = tmp_path / "weights.qtts"
    weights = np.ones((4, 32), dtype=np.float32)
    quantize = quantize_q4_0_g32 if dtype == QuantDType.Q4_0G32 else quantize_q8_0_g32

    def pack() -> bytes:
        blob = TensorBlob("projection", TensorModule.TALKER, dtype, 32, weights.shape, quantize(weights))
        return write_qtts_container(path, {}, [blob], None, [], 0)

    first = pack()
    assert pack() == first
    old = inspect_qtts_container(path)
    with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mapping:
        previous = mapping[:]
        weights[-1, -1] = -1.0  # Change only the last quant, preserving the scales.
        second = pack()
        assert mapping[:] == previous
    new = inspect_qtts_container(path)
    assert old.tensors == new.tensors
    assert old.model_fingerprint == first
    assert new.model_fingerprint == second
    assert first != second


def test_failed_replace_preserves_previous_container(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "weights.qtts"
    path.write_bytes(b"previous")

    def fail_replace(src, dst):
        assert Path(src).parent == tmp_path
        assert Path(dst) == path
        raise OSError("replace failed")

    monkeypatch.setattr("qtts_packer.format.os.replace", fail_replace)
    with pytest.raises(OSError, match="replace failed"):
        write_qtts_container(path, {}, [], None, [], 0)
    assert path.read_bytes() == b"previous"
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("shape", [(8, 33), (8, 0), (32,), (32, 32, 1)])
def test_reject_invalid_quantized_projection_shapes(shape: tuple[int, ...]) -> None:
    for name, module in (
        ("talker.model.layers.0.self_attn.q_proj.weight", TensorModule.TALKER),
        ("code_predictor.lm_heads.0.weight", TensorModule.CODE_PREDICTOR),
    ):
        with pytest.raises(ValueError, match="in_features divisible by 32"):
            select_quant_dtype(name, module, shape, PackConfig())
    for name in ("base_lm.layers.0.self_attn.q_proj.weight", "feat_encoder.in_proj.weight"):
        with pytest.raises(ValueError, match="in_features divisible by 32"):
            select_voxcpm15_quant_dtype(name, shape, VoxCpm15PackConfig())


def test_g32_group_size_and_float_exemptions() -> None:
    with pytest.raises(ValueError, match="group_size=32"):
        select_quant_dtype("talker.codec_head.weight", TensorModule.TALKER, (32, 64), PackConfig(group_size=64))
    with pytest.raises(ValueError, match="group_size=32"):
        select_voxcpm15_quant_dtype("stop_head.weight", (2, 64), VoxCpm15PackConfig(group_size=0))
    conv = select_quant_dtype("conv.weight", TensorModule.CODE2WAV, (8, 33, 3), PackConfig())
    embedding = select_voxcpm15_quant_dtype(
        "base_lm.embed_tokens.weight", (8, 33), VoxCpm15PackConfig()
    )
    assert conv == embedding == (QuantDType.F16, 0)


def test_detect_arch_supports_voxcpm15_and_voxcpm2_and_rejects_unknown(tmp_path: Path) -> None:
    import json

    for idx, (ok_cfg, expected) in enumerate((
        ({"architecture": "voxcpm", "audio_vae_config": {"sample_rate": 44100}}, "voxcpm15"),
        ({"architecture": "voxcpm1.5", "audio_vae_config": {"sample_rate": 44100}}, "voxcpm15"),
        ({"architecture": "voxcpm15", "audio_vae_config": {"sample_rate": 44100}}, "voxcpm15"),
        ({"architecture": "voxcpm2", "audio_vae_config": {"out_sample_rate": 48000}}, "voxcpm2"),
        ({"model_type": "voxcpm2"}, "voxcpm2"),
        ({"architecture": "voxcpm", "audio_vae_config": {"out_sample_rate": 48000}}, "voxcpm2"),
    )):
        d = tmp_path / f"ok_{idx}"
        d.mkdir()
        (d / "config.json").write_text(json.dumps(ok_cfg), encoding="utf-8")
        assert _detect_arch(d) == expected
        assert _detect_arch(d, requested_arch=expected) == expected

    # Explicit --arch must never bypass unsupported versions or contradictory configs.
    for idx, (bad_cfg, req) in enumerate((
        ({"architecture": "voxcpm3"}, "auto"),
        ({"architecture": "voxcpm3"}, "voxcpm2"),
        ({"model_type": "voxcpm3"}, "voxcpm15"),
        ({"architecture": "voxcpm", "audio_vae_config": {"sample_rate": 16000}}, "auto"),
        ({"architecture": "voxcpm", "audio_vae_config": {"sample_rate": 16000}}, "voxcpm15"),
        ({"architecture": "voxcpm2", "audio_vae_config": {"out_sample_rate": 48000}}, "voxcpm15"),
        ({"architecture": "voxcpm15", "audio_vae_config": {"sample_rate": 44100}}, "voxcpm2"),
        ({"audio_vae_config": {"sample_rate": 44100}}, "voxcpm2"),
        ({"architecture": "voxcpm15", "model_type": "voxcpm3"}, "auto"),
        ({"architecture": "voxcpm15", "model_type": "voxcpm2"}, "auto"),
        ({"architecture": "voxcpm2"}, "qwen3_tts"),
    )):
        d = tmp_path / f"bad_{idx}"
        d.mkdir()
        (d / "config.json").write_text(json.dumps(bad_cfg), encoding="utf-8")
        # Even if audiovae.pth is present, unsupported config must fail instead of falling back.
        (d / "audiovae.pth").write_bytes(b"")
        with pytest.raises(ValueError, match="Unsupported|Conflicting"):
            _detect_arch(d, requested_arch=req)

    # End-to-end VoxCPM2 pack with model_type=voxcpm2 must record model_arch="voxcpm2" & 48000 Hz.
    from qtts_packer.cli import main as cli_main
    from qtts_packer.safetensors_io import save_safetensors

    v2_dir = tmp_path / "voxcpm2_ckpt"
    v2_dir.mkdir()
    rng = np.random.default_rng(7)
    (v2_dir / "config.json").write_text(
        json.dumps({
            "model_type": "voxcpm2",
            "patch_size": 4,
            "feat_dim": 64,
            "lm_config": {"num_hidden_layers": 1, "hidden_size": 64, "intermediate_size": 128, "num_attention_heads": 4, "num_key_value_heads": 2},
            "audio_vae_config": {"out_sample_rate": 48000, "decoder_rates": [8, 6, 5, 2, 2, 2]},
        }),
        encoding="utf-8",
    )
    (v2_dir / "tokenizer.json").write_text(
        json.dumps({"version": "1.0", "model": {"type": "BPE", "vocab": {f"t{i}": i for i in range(64)}}}),
        encoding="utf-8",
    )
    save_safetensors(
        v2_dir / "model.safetensors",
        {
            "base_lm.embed_tokens.weight": rng.normal(0, 0.1, (64, 64)).astype(np.float32),
            "base_lm.layers.0.self_attn.q_proj.weight": rng.normal(0, 0.1, (64, 64)).astype(np.float32),
            "fusion_concat_proj.weight": rng.normal(0, 0.1, (64, 128)).astype(np.float32),
        },
    )
    save_safetensors(
        v2_dir / "audiovae.safetensors",
        {
            "decoder.0.weight": rng.normal(0, 0.1, (32, 64, 7)).astype(np.float32),
        },
    )
    v2_out = tmp_path / "voxcpm2.qtts"
    assert cli_main(["pack", "--input", str(v2_dir), "--output", str(v2_out)]) == 0
    rb = inspect_qtts_container(v2_out)
    assert rb.metadata["model_arch"] == "voxcpm2"
    assert rb.metadata["sample_rate"] == 48000

    # Contradictory explicit --arch voxcpm15 against voxcpm2 checkpoint must fail.
    with pytest.raises(ValueError, match="Conflicting"):
        cli_main(["pack", "--arch", "voxcpm15", "--input", str(v2_dir), "--output", str(tmp_path / "fail.qtts")])

    # VoxCPM2 checkpoint missing required fusion_concat_proj.weight must be rejected.
    v2_missing = tmp_path / "voxcpm2_missing_fusion"
    v2_missing.mkdir()
    (v2_missing / "config.json").write_text((v2_dir / "config.json").read_text(encoding="utf-8"), encoding="utf-8")
    (v2_missing / "tokenizer.json").write_text((v2_dir / "tokenizer.json").read_text(encoding="utf-8"), encoding="utf-8")
    save_safetensors(
        v2_missing / "model.safetensors",
        {
            "base_lm.embed_tokens.weight": rng.normal(0, 0.1, (64, 64)).astype(np.float32),
            "base_lm.layers.0.self_attn.q_proj.weight": rng.normal(0, 0.1, (64, 64)).astype(np.float32),
        },
    )
    save_safetensors(
        v2_missing / "audiovae.safetensors",
        {"decoder.0.weight": rng.normal(0, 0.1, (32, 64, 7)).astype(np.float32)},
    )
    with pytest.raises(ValueError, match="fusion_concat_proj"):
        cli_main(["pack", "--input", str(v2_missing), "--output", str(tmp_path / "fail2.qtts")])

    qwen_dir = tmp_path / "qwen3"
    qwen_dir.mkdir()
    (qwen_dir / "config.json").write_text(json.dumps({"model_type": "qwen3_tts"}), encoding="utf-8")
    assert _detect_arch(qwen_dir) == "qwen3_tts"


def test_inspect_qtts_enforces_rust_section_caps(tmp_path: Path):
    import struct
    import zlib
    from qtts_packer.header import (
        MAX_META_BYTES,
        MAX_TENSOR_INDEX_BYTES,
        MAX_TENSORS,
        QTTS_MAGIC,
    )

    def _write_hdr(
        path: Path,
        meta_off: int,
        meta_len: int,
        tidx_off: int,
        tidx_len: int,
        tcount: int,
        *,
        total_size: int = 0,
    ) -> None:
        hdr = bytearray(128)
        hdr[0:8] = QTTS_MAGIC
        struct.pack_into("<II", hdr, 8, 1, 0)
        struct.pack_into(
            "<QQQQQQQQI",
            hdr,
            32,
            meta_off,
            meta_len,
            0,
            0,
            0,
            0,
            tidx_off,
            tidx_len,
            tcount,
        )
        struct.pack_into("<I", hdr, 100, zlib.crc32(hdr[:100]) & 0xFFFFFFFF)
        with path.open("wb") as f:
            f.write(hdr)
            f.write(b"{}")
            if total_size > 130:
                f.truncate(total_size)

    # 1. Empty metadata rejected (Rust package.rs requires meta_len > 0)
    p_empty = tmp_path / "empty_meta.qtts"
    _write_hdr(p_empty, 0, 0, 0, 0, 0)
    with pytest.raises(ValueError, match="metadata size"):
        inspect_qtts_container(p_empty)

    # 2. Metadata > 1 MiB rejected
    p_big_meta = tmp_path / "big_meta.qtts"
    _write_hdr(p_big_meta, 128, MAX_META_BYTES + 1, 0, 0, 0)
    with pytest.raises(ValueError, match="metadata size"):
        inspect_qtts_container(p_big_meta)

    # 3. Tensor index > 4 MiB rejected before allocating index buffer
    p_big_idx = tmp_path / "big_idx.qtts"
    _write_hdr(p_big_idx, 128, 2, 192, MAX_TENSOR_INDEX_BYTES + 1, 0)
    with pytest.raises(ValueError, match="tensor_index size"):
        inspect_qtts_container(p_big_idx)

    # 4. Excessive tensor_count vs index_size and MAX_TENSORS rejected
    p_bad_cnt = tmp_path / "bad_cnt.qtts"
    _write_hdr(p_bad_cnt, 128, 2, 192, 64, 2, total_size=512)
    with pytest.raises(ValueError, match="tensor_count"):
        inspect_qtts_container(p_bad_cnt)

    p_too_many = tmp_path / "too_many.qtts"
    _write_hdr(
        p_too_many,
        128,
        2,
        192,
        MAX_TENSOR_INDEX_BYTES,
        MAX_TENSORS + 1,
        total_size=192 + MAX_TENSOR_INDEX_BYTES,
    )
    with pytest.raises(ValueError, match="tensor_count"):
        inspect_qtts_container(p_too_many)

    # 5. Non-zero offset on empty optional section rejected
    p_nonzero_empty = tmp_path / "nonzero_empty.qtts"
    _write_hdr(p_nonzero_empty, 128, 2, 192, 0, 0)
    with pytest.raises(ValueError, match="Non-zero offset"):
        inspect_qtts_container(p_nonzero_empty)

    # 6. Unaligned non-empty section rejected (must be 64B aligned)
    p_unaligned = tmp_path / "unaligned.qtts"
    _write_hdr(p_unaligned, 128, 2, 190, 64, 0, total_size=512)
    with pytest.raises(ValueError, match="unaligned"):
        inspect_qtts_container(p_unaligned)

    # 7. Overlapping sections rejected (index starts before metadata ends)
    p_overlap = tmp_path / "overlap.qtts"
    _write_hdr(p_overlap, 128, 128, 192, 64, 0, total_size=512)
    with pytest.raises(ValueError, match="overlapping"):
        inspect_qtts_container(p_overlap)


def test_qtts_packer_format_imports_without_tools_dir():
    import subprocess
    import sys

    pkg_root = str(Path(__file__).resolve().parent.parent)
    code = (
        "import sys; "
        f"sys.path[:] = [{pkg_root!r}] + [p for p in sys.path if not p.endswith('/tools')]; "
        "import qtts_packer.format as fmt; "
        "assert 'bellbird_tools' not in sys.modules; "
        "assert hasattr(fmt, 'read_qtts_header')"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
