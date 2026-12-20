"""End-to-end offline packing pipeline for `Qwen3-TTS-12Hz-1.7B-CustomVoice` -> `.qtts`.

Responsibilities:
1. Strip Speech Encoder / Speaker Encoder / ECAPA-TDNN tensors (~350MB savings).
2. Prune `text_embedding` vocabulary (`151,936 -> 45,000` tokens) + emit remap table.
3. Apply mixed-precision layer-wise quantization in device-independent canonical format:
   - `TextEmbedding` -> `F16`
   - `Talker` 28L projections -> `Q4_0_G32` (optional `Q8_0_G32` for sensitive `v_proj`/`down_proj`)
   - `CodePredictor` 5L backbone -> `Q4_0_G32` (or `Q8_0_G32`), 15 `lm_head`s -> `Q8_0_G32`
   - `Code2Wav` (`speech_tokenizer.decoder.*`) -> `F16` weights, `F32` Snake `alpha` & norms
4. Bundle pre-baked curated voice Prefix KV caches aligned to 64 bytes.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .format import (
    QTTS_FLAG_ENCODER_STRIPPED,
    QTTS_FLAG_HAS_PREFIX_KV,
    QTTS_FLAG_VOCAB_PRUNED,
    PrefixKvBlob,
    QuantDType,
    TensorBlob,
    TensorModule,
    write_qtts_container,
)
from .quant import quantize_q4_0_g32, quantize_q8_0_g32
from .safetensors_io import iter_checkpoint_tensors, iter_safetensors_file
from .vocab_prune import (
    PrunedVocab,
    load_hf_tokenizer_data,
    prune_vocabulary,
    slice_text_embedding,
)

DEFAULT_VOICES: list[dict[str, str]] = [
    {
        "voice_id": "zh_narrator_calm",
        "display_name": "沉稳男旁白（悬疑 / 历史）",
        "language_tag": "zh-CN",
        "preview_text": "夜色如墨，风穿过青石长街，远处的灯笼在雨雾里轻轻摇晃。",
    },
    {
        "voice_id": "zh_story_warm",
        "display_name": "温润女播音（文学 / 都市）",
        "language_tag": "zh-CN",
        "preview_text": "那年秋天的风总是来得很轻，像一封迟迟没有寄出的旧信。",
    },
    {
        "voice_id": "zh_youth_clear",
        "display_name": "清朗青年音（玄幻 / 轻小说）",
        "language_tag": "zh-CN",
        "preview_text": "少年抬起头望向云海深处，剑鸣声在山谷间久久回荡。",
    },
    {
        "voice_id": "en_narrator_studio",
        "display_name": "Studio English Narrator",
        "language_tag": "en-US",
        "preview_text": "Across the quiet harbor, the first morning light touched the sails.",
    },
]

_ENCODER_STRIP_PREFIXES = (
    "speech_tokenizer.encoder.",
    "speaker_encoder.",
    "ecapa_tdnn.",
    "audio_encoder.",
    "speech_encoder.",
)

_TEXT_EMBED_PATTERNS = (
    "talker.model.text_embedding.weight",
    "talker.model.embed_tokens.weight",
    "text_embedding.weight",
)


@dataclass
class PackConfig:
    model_id: str = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
    preset: str = "qwen3-tts-12hz-1.7b"
    target_vocab_size: int = 45_000
    group_size: int = 32
    cp_quant: str = "q4"  # "q4" or "q8"
    high_precision_sensitive_talker: bool = True  # Keep Talker v_proj / down_proj in Q8_0_G32
    strip_speech_encoder: bool = True
    prefix_kv_dir: Path | None = None
    synthetic_prefix_kv: bool = False
    synthetic_prefix_layers: int = 28
    synthetic_prefix_len: int = 16
    synthetic_prefix_kv_heads: int = 8
    synthetic_prefix_head_dim: int = 128
    voices: list[dict[str, str]] = field(default_factory=lambda: list(DEFAULT_VOICES))


@dataclass
class PackReport:
    output_path: Path
    model_fingerprint_hex: str
    input_tensor_count: int
    packed_tensor_count: int
    stripped_encoder_tensors: int
    stripped_encoder_bytes: int
    orig_vocab_size: int
    pruned_vocab_size: int
    prefix_kv_voices: int
    input_fp16_equiv_bytes: int
    output_file_bytes: int
    module_bytes: dict[str, int]


def should_strip_tensor(name: str) -> bool:
    low = name.lower()
    return any(low.startswith(p) or f".{p}" in low for p in _ENCODER_STRIP_PREFIXES)


def is_text_embedding_tensor(name: str) -> bool:
    return any(name.endswith(pat) or name == pat for pat in _TEXT_EMBED_PATTERNS)


def classify_module(name: str) -> TensorModule:
    low = name.lower()
    if is_text_embedding_tensor(name):
        return TensorModule.TEXT_EMBEDDING
    if "code_predictor" in low or low.startswith("cp."):
        return TensorModule.CODE_PREDICTOR
    if "speech_tokenizer.decoder" in low or "code2wav" in low or "vocoder" in low:
        return TensorModule.CODE2WAV
    if "talker" in low:
        return TensorModule.TALKER
    return TensorModule.OTHER


def validate_g32_linear(name: str, shape: tuple[int, ...], group_size: int) -> None:
    """The runtime binds these weights as 2D Q4/Q8 matrices with 32-element groups."""
    if group_size != 32:
        raise ValueError(f"{name}: expected group_size=32, got {group_size}")
    if len(shape) != 2 or min(shape) <= 0 or shape[1] % 32:
        raise ValueError(
            f"{name}: expected positive [out_features, in_features] with "
            f"in_features divisible by 32, got shape {shape}"
        )


def select_quant_dtype(
    name: str,
    module: TensorModule,
    shape: tuple[int, ...],
    cfg: PackConfig,
) -> tuple[QuantDType, int]:
    """Mixed-precision layer-wise quantization policy aligned with `docs/QTTS_FORMAT.md`."""
    low = name.lower()
    # Keep 1D norms, biases, and Snake alpha parameters in FP32 for numerical stability
    if "norm" in low or "bias" in low or "snake" in low or "alpha" in low:
        return QuantDType.F32, 0
    quantized_module = module in (TensorModule.CODE_PREDICTOR, TensorModule.TALKER)
    if len(shape) == 1 and not (quantized_module and low.endswith(".weight")):
        return QuantDType.F32, 0

    if module == TensorModule.TEXT_EMBEDDING:
        return QuantDType.F16, 0

    if module == TensorModule.CODE2WAV:
        # Vocoder weights remain FP16 to preserve 24kHz high-frequency fidelity
        return QuantDType.F16, 0

    if not quantized_module:
        return QuantDType.F16, 0
    validate_g32_linear(name, shape, cfg.group_size)

    if module == TensorModule.CODE_PREDICTOR:
        if "lm_head" in low or "embed" in low or "codebook" in low or "small_to_mtp_projection" in low:
            return QuantDType.Q8_0G32, cfg.group_size
        if cfg.cp_quant == "q8":
            return QuantDType.Q8_0G32, cfg.group_size
        return QuantDType.Q4_0G32, cfg.group_size

    if "embed" in low or "codec_head" in low or "lm_head" in low:
        return QuantDType.Q8_0G32, cfg.group_size
    if cfg.high_precision_sensitive_talker and ("v_proj" in low or "down_proj" in low):
        return QuantDType.Q8_0G32, cfg.group_size
    return QuantDType.Q4_0G32, cfg.group_size


def encode_tensor_payload(arr_f32: np.ndarray, dtype: QuantDType, group_size: int) -> bytes:
    if dtype == QuantDType.BF16:
        from .quant import f32_to_bf16_u16

        return f32_to_bf16_u16(arr_f32).astype("<u2", copy=False).tobytes()
    if dtype == QuantDType.F32:
        return np.ascontiguousarray(arr_f32, dtype="<f4").tobytes()
    if dtype == QuantDType.F16:
        return np.ascontiguousarray(arr_f32, dtype="<f2").tobytes()
    if dtype == QuantDType.Q4_0G32:
        return quantize_q4_0_g32(arr_f32, group_size=group_size)
    if dtype == QuantDType.Q8_0G32:
        return quantize_q8_0_g32(arr_f32, group_size=group_size)
    if dtype == QuantDType.Q8_ROW:
        max_k = (2**31 - 1) // (128 * 128)
        if (
            group_size != 0
            or arr_f32.ndim != 2
            or not arr_f32.size
            or arr_f32.shape[1] > max_k
            or not np.isfinite(arr_f32).all()
        ):
            raise ValueError(f"Q8_ROW requires a finite 2D matrix with 1 <= K <= {max_k} and group_size=0")
        scales = np.maximum(np.abs(arr_f32).max(axis=1) / 127, 1e-9).astype("<f4")
        q = np.rint(arr_f32 / scales[:, None]).clip(-127, 127).astype("i1")
        return scales.tobytes() + q.tobytes()
    raise ValueError(f"Unsupported target QuantDType: {dtype}")


def _load_prefix_kvs(cfg: PackConfig) -> list[PrefixKvBlob]:
    blobs: list[PrefixKvBlob] = []
    if cfg.prefix_kv_dir is not None and cfg.prefix_kv_dir.exists():
        for voice in cfg.voices:
            vid = voice["voice_id"]
            st_path = cfg.prefix_kv_dir / f"{vid}.safetensors"
            if not st_path.exists():
                continue
            tensors = {k: v for k, v, _ in iter_safetensors_file(st_path)}
            k_arr = tensors["k_cache"]
            v_arr = tensors["v_cache"]
            n_layers, plen, n_kv, hdim = k_arr.shape
            blobs.append(
                PrefixKvBlob(
                    voice_id=vid,
                    num_layers=n_layers,
                    prefix_len=plen,
                    num_kv_heads=n_kv,
                    head_dim=hdim,
                    kv_dtype=QuantDType.F16,
                    k_bytes=np.ascontiguousarray(k_arr, dtype="<f2").tobytes(),
                    v_bytes=np.ascontiguousarray(v_arr, dtype="<f2").tobytes(),
                )
            )
    elif cfg.synthetic_prefix_kv:
        shape = (
            cfg.synthetic_prefix_layers,
            cfg.synthetic_prefix_len,
            cfg.synthetic_prefix_kv_heads,
            cfg.synthetic_prefix_head_dim,
        )
        rng = np.random.default_rng(2026)
        for voice in cfg.voices:
            k_arr = rng.normal(0.0, 0.05, size=shape).astype(np.float16)
            v_arr = rng.normal(0.0, 0.05, size=shape).astype(np.float16)
            blobs.append(
                PrefixKvBlob(
                    voice_id=voice["voice_id"],
                    num_layers=shape[0],
                    prefix_len=shape[1],
                    num_kv_heads=shape[2],
                    head_dim=shape[3],
                    kv_dtype=QuantDType.F16,
                    k_bytes=np.ascontiguousarray(k_arr, dtype="<f2").tobytes(),
                    v_bytes=np.ascontiguousarray(v_arr, dtype="<f2").tobytes(),
                )
            )
    return blobs


def pack_qwen3_tts(model_dir: Path, output_path: Path, cfg: PackConfig | None = None) -> PackReport:
    """Convert a HuggingFace `Qwen3-TTS-12Hz` Safetensors directory into canonical `.qtts`."""
    cfg = cfg or PackConfig()

    # Load model config.json if present for accurate metadata & control token preservation
    hf_config: dict[str, Any] = {}
    cfg_path = model_dir / "config.json"
    if cfg_path.exists():
        hf_config = json.loads(cfg_path.read_text(encoding="utf-8"))

    tokenizer_data = load_hf_tokenizer_data(model_dir, hf_config)

    pruned_vocab: PrunedVocab | None = None
    orig_vocab_size = 0
    pruned_vocab_size = 0

    input_count = 0
    stripped_count = 0
    stripped_bytes = 0
    input_fp16_equiv = 0
    packed_tensors: list[TensorBlob] = []
    module_bytes: dict[str, int] = {m.name: 0 for m in TensorModule}

    for name, arr_f32, _orig_dtype in iter_checkpoint_tensors(model_dir):
        input_count += 1
        elem_fp16_bytes = int(arr_f32.size) * 2
        input_fp16_equiv += elem_fp16_bytes

        if cfg.strip_speech_encoder and should_strip_tensor(name):
            stripped_count += 1
            stripped_bytes += elem_fp16_bytes
            continue

        module = classify_module(name)
        if module == TensorModule.TEXT_EMBEDDING and arr_f32.ndim == 2:
            orig_vocab_size = int(arr_f32.shape[0])
            if orig_vocab_size > cfg.target_vocab_size:
                pruned_vocab = prune_vocabulary(tokenizer_data, orig_vocab_size, cfg.target_vocab_size)
                arr_f32 = slice_text_embedding(arr_f32, pruned_vocab.pruned_to_orig_ids)
                pruned_vocab_size = int(arr_f32.shape[0])
            else:
                pruned_vocab = prune_vocabulary(tokenizer_data, orig_vocab_size, orig_vocab_size)
                pruned_vocab_size = orig_vocab_size

        dtype, group_size = select_quant_dtype(name, module, arr_f32.shape, cfg)
        payload = encode_tensor_payload(arr_f32, dtype, group_size)
        packed_tensors.append(
            TensorBlob(
                name=name,
                module=module,
                dtype=dtype,
                group_size=group_size,
                shape=tuple(int(d) for d in arr_f32.shape),
                payload=payload,
            )
        )
        module_bytes[module.name] += len(payload)

    prefix_kvs = _load_prefix_kvs(cfg)

    flags = 0
    if cfg.strip_speech_encoder:
        flags |= QTTS_FLAG_ENCODER_STRIPPED
    if pruned_vocab is not None and pruned_vocab_size < orig_vocab_size:
        flags |= QTTS_FLAG_VOCAB_PRUNED
    if prefix_kvs:
        flags |= QTTS_FLAG_HAS_PREFIX_KV

    metadata = {
        "model_arch": "qwen3_tts",
        "model_id": cfg.model_id,
        "preset": cfg.preset,
        "sample_rate": 24000,
        "frame_rate_hz": 12.5,
        "num_codebooks": 16,
        "architecture": hf_config.get(
            "architecture",
            {
                "talker_layers": 28,
                "talker_hidden": 2048,
                "talker_intermediate": 6144,
                "talker_heads": 16,
                "talker_kv_heads": 8,
                "cp_layers": 5,
                "cp_hidden": 1024,
                "cp_intermediate": 3072,
                "cp_steps_per_frame": 15,
            },
        ),
        "model_config": hf_config,
        "quant_recipe": {
            "text_embedding": "F16",
            "talker_backbone": "Q4_0_G32",
            "talker_sensitive": "Q8_0_G32" if cfg.high_precision_sensitive_talker else "Q4_0_G32",
            "code_predictor_backbone": "Q8_0_G32" if cfg.cp_quant == "q8" else "Q4_0_G32",
            "code_predictor_heads": "Q8_0_G32",
            "code2wav": "F16",
        },
        "voices": cfg.voices,
        "speaker_ids": hf_config.get("talker_config", {}).get("spk_id", {}),
        "language_ids": hf_config.get("talker_config", {}).get("codec_language_id", {}),
    }

    fingerprint = write_qtts_container(
        output_path=output_path,
        metadata=metadata,
        tensors=packed_tensors,
        vocab=pruned_vocab,
        prefix_kvs=prefix_kvs,
        flags=flags,
    )

    return PackReport(
        output_path=output_path,
        model_fingerprint_hex=fingerprint.hex(),
        input_tensor_count=input_count,
        packed_tensor_count=len(packed_tensors),
        stripped_encoder_tensors=stripped_count,
        stripped_encoder_bytes=stripped_bytes,
        orig_vocab_size=orig_vocab_size,
        pruned_vocab_size=pruned_vocab_size,
        prefix_kv_voices=len(prefix_kvs),
        input_fp16_equiv_bytes=input_fp16_equiv,
        output_file_bytes=output_path.stat().st_size,
        module_bytes=module_bytes,
    )
