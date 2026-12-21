#!/usr/bin/env python3
"""Pack ACE Music Flash CPU embeddings, metadata, tokenizer, and Vulkan decoder into `.qtts`."""

from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path
from typing import Any, Mapping

import gguf
import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
for _p in (str(HERE), str(REPO_ROOT / "tools" / "qtts-packer")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from extract import WeightsOnly  # noqa: E402
from pack_decoder_vk import pack_weights_dict  # noqa: E402
from qtts_packer.format import (  # noqa: E402
    QuantDType,
    TensorBlob,
    TensorModule,
    write_qtts_container,
)
from qtts_packer.quant import quantize_q4_0_g32, quantize_q8_0_g32  # noqa: E402
from qtts_packer.vocab_prune import PrunedVocab  # noqa: E402

TOKENIZER_ENTRY = "dit/tokenizer/tokenizer.json"
MAX_TOKENIZER_BYTES = 20 * 1024 * 1024
SPECIAL_TOKENS = {
    "eos": 248044,
    "im_start": 248045,
    "im_end": 248046,
    "think_start": 248068,
    "think_end": 248069,
    "music_first": 248077,
    "music_count": 32768,
}
TEXT_VOCAB_ROWS = 248320
LM_MUSIC_FIRST = SPECIAL_TOKENS["music_first"]
LM_MUSIC_COUNT = SPECIAL_TOKENS["music_count"]
LM_TOTAL_ROWS = LM_MUSIC_FIRST + LM_MUSIC_COUNT


def extract_embedded_tokenizer(gguf_path: Path, entry_name: str = TOKENIZER_ENTRY) -> bytes:
    """Safely extract and validate `dit/tokenizer/tokenizer.json` from GGUF embedded files."""
    reader = WeightsOnly(gguf_path)
    for key in (
        "audiocpp.embedded_files.names",
        "audiocpp.embedded_files.offsets",
        "audiocpp.embedded_files.data",
    ):
        if key not in reader.fields:
            raise ValueError(f"GGUF missing required metadata field {key!r}")
    names = list(reader.fields["audiocpp.embedded_files.names"].contents())
    offsets = [int(v) for v in reader.fields["audiocpp.embedded_files.offsets"].contents()]
    if not names or len(offsets) != len(names) + 1:
        raise ValueError(f"Invalid embedded_files table: {len(names)} names, {len(offsets)} offsets")
    if entry_name not in names:
        raise ValueError(f"Embedded file {entry_name!r} not found in GGUF")
    idx = names.index(entry_name)
    start, end = offsets[idx], offsets[idx + 1]
    if start < 0 or end <= start or (end - start) > MAX_TOKENIZER_BYTES:
        raise ValueError(f"Invalid embedded tokenizer bounds: start={start}, end={end}")

    file_size = gguf_path.stat().st_size
    data_field = reader.fields["audiocpp.embedded_files.data"]
    with gguf_path.open("rb") as fp:
        fp.seek(data_field.offset)
        raw_hdr = fp.read(8)
        if len(raw_hdr) != 8:
            raise ValueError("Truncated embedded_files.data key header")
        (key_len,) = struct.unpack("<Q", raw_hdr)
        key_bytes = fp.read(key_len)
        meta = fp.read(16)
        if len(key_bytes) != key_len or len(meta) != 16:
            raise ValueError("Truncated embedded_files.data array header")
        if key_bytes.decode("utf-8") != "audiocpp.embedded_files.data":
            raise ValueError("Unexpected embedded_files.data key mismatch")
        raw_type, elem_type, arr_len = struct.unpack("<IIQ", meta)
        if raw_type != 9 or elem_type != 0:
            raise ValueError(f"embedded_files.data must be UINT8 array, got type={raw_type}/{elem_type}")
        data_start = fp.tell()
        if end > arr_len or data_start + end > file_size:
            raise ValueError(f"Embedded tokenizer exceeds file/array bounds (end={end}, arr_len={arr_len})")
        fp.seek(data_start + start)
        tok_bytes = fp.read(end - start)
    if len(tok_bytes) != end - start:
        raise ValueError("Short read extracting embedded tokenizer.json")
    parsed = json.loads(tok_bytes.decode("utf-8", errors="strict"))
    if not isinstance(parsed, dict) or not isinstance(parsed.get("model", {}).get("vocab"), dict):
        raise ValueError("Extracted tokenizer.json is missing model.vocab object")
    return tok_bytes


def _tokenizer_vocab_count(tok_bytes: bytes) -> int:
    parsed = json.loads(tok_bytes.decode("utf-8", errors="strict"))
    vocab_map = parsed.get("model", {}).get("vocab", {})
    max_id = max((int(v) for v in vocab_map.values()), default=-1)
    for item in parsed.get("added_tokens", []):
        max_id = max(max_id, int(item["id"]))
    count = max(len(vocab_map), max_id + 1)
    if count <= 0:
        raise ValueError("Tokenizer vocabulary must be non-empty")
    return count


def _dequant_f32(weights: Mapping[str, Any], name: str) -> np.ndarray:
    if name not in weights:
        raise ValueError(f"Missing required ACE GGUF tensor: {name!r}")
    t = weights[name]
    if hasattr(t, "tensor_type"):
        arr = gguf.dequantize(t.data, t.tensor_type).astype(np.float32, copy=False)
    else:
        arr = np.asarray(t, dtype=np.float32)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Non-finite values in tensor {name!r}")
    return arr


def _assert_shape(arr: np.ndarray, expected: tuple[int, ...], name: str) -> np.ndarray:
    if arr.shape != expected:
        raise ValueError(f"{name}: expected shape {expected}, got {arr.shape}")
    return arr


def _quant_blob(
    name: str, arr: np.ndarray, module: TensorModule, embed_quant: str
) -> TensorBlob:
    if embed_quant == "q8":
        payload, dtype = quantize_q8_0_g32(arr, group_size=32), QuantDType.Q8_0G32
    elif embed_quant == "q4":
        payload, dtype = quantize_q4_0_g32(arr, group_size=32), QuantDType.Q4_0G32
    else:
        raise ValueError(f"Unsupported embed_quant {embed_quant!r}; expected 'q8' or 'q4'")
    return TensorBlob(name, module, dtype, 32, tuple(arr.shape), payload)


def _typed_blob(
    name: str, arr: np.ndarray, module: TensorModule, dtype: QuantDType
) -> TensorBlob:
    if dtype == QuantDType.F16:
        out = np.ascontiguousarray(arr, dtype=np.float16)
        if not np.all(np.isfinite(out)):
            raise ValueError(f"{name}: FP16 conversion overflowed")
    elif dtype == QuantDType.F32:
        out = np.ascontiguousarray(arr, dtype=np.float32)
    else:
        raise ValueError(f"Unsupported plain dtype: {dtype}")
    return TensorBlob(name, module, dtype, 0, tuple(out.shape), out.tobytes())


def build_ace_qtts(
    output_path: Path,
    *,
    prompt_emb: np.ndarray,
    lyrics_emb: np.ndarray,
    lm_text_emb: np.ndarray,
    lm_music_emb: np.ndarray,
    lm_norm_w: np.ndarray,
    loop_initial: np.ndarray,
    loop_decay: np.ndarray,
    dit_music_emb: np.ndarray,
    dit_mask_emb: np.ndarray,
    dit_time_emb: np.ndarray,
    dit_null_token: np.ndarray,
    dit_silence_latents: np.ndarray,
    vk_blob: bytes,
    tokenizer_bytes: bytes,
    embed_quant: str = "q8",
    capacity: int = 1104,
    frames: int = 768,
    prompt_max: int = 256,
    lyrics_max: int = 384,
    text_budget: int = 510,
) -> tuple[bytes, int]:
    """Serialize validated ACE Flash CPU/Vulkan tensors + tokenizer into a `.qtts` container."""
    if not vk_blob or len(vk_blob) % 256 != 0:
        raise ValueError(f"ace.decoder.vk_blob must be non-empty and 256B-aligned, got {len(vk_blob)} bytes")
    if capacity <= 0 or frames <= 0 or prompt_max <= 0 or lyrics_max <= 0 or text_budget <= 0:
        raise ValueError("capacity, frames, prompt_max, lyrics_max, and text_budget must all be > 0")

    vocab_count = _tokenizer_vocab_count(tokenizer_bytes)
    vocab = PrunedVocab(
        orig_vocab_size=vocab_count,
        pruned_to_orig_ids=np.arange(vocab_count, dtype=np.uint32),
        pruned_tokenizer_json=tokenizer_bytes,
    )
    vk_f16 = np.frombuffer(vk_blob, dtype=np.float16).copy()
    blobs = [
        _quant_blob("ace.prompt.embed_tokens", prompt_emb, TensorModule.TEXT_EMBEDDING, embed_quant),
        _quant_blob("ace.lyrics.embed_tokens", lyrics_emb, TensorModule.TEXT_EMBEDDING, embed_quant),
        _quant_blob("ace.lm.text_embed_tokens", lm_text_emb, TensorModule.TEXT_EMBEDDING, embed_quant),
        _typed_blob("ace.lm.music_embed_tokens", lm_music_emb, TensorModule.TALKER, QuantDType.F16),
        _typed_blob("ace.lm.norm.weight", lm_norm_w, TensorModule.TALKER, QuantDType.F32),
        _typed_blob("ace.lm.loop_initial", loop_initial, TensorModule.TALKER, QuantDType.F16),
        _typed_blob("ace.lm.loop_decay", loop_decay, TensorModule.TALKER, QuantDType.F32),
        _typed_blob("ace.dit.music_token_embed", dit_music_emb, TensorModule.CODE_PREDICTOR, QuantDType.F16),
        _typed_blob("ace.dit.mask_embed", dit_mask_emb, TensorModule.CODE_PREDICTOR, QuantDType.F32),
        _typed_blob("ace.dit.time_embed", dit_time_emb, TensorModule.CODE_PREDICTOR, QuantDType.F16),
        _typed_blob("ace.dit.null_token", dit_null_token, TensorModule.CODE_PREDICTOR, QuantDType.F32),
        _typed_blob("ace.dit.silence_latents", dit_silence_latents, TensorModule.CODE_PREDICTOR, QuantDType.F32),
        TensorBlob("ace.decoder.vk_blob", TensorModule.CODE2WAV, QuantDType.F16, 0, (len(vk_f16),), vk_blob),
    ]
    metadata = {
        "model_arch": "ace_music",
        "model_id": "ace_music_flash",
        "preset": "v1_flash",
        "sample_rate": 48000,
        "frame_rate_hz": 25.0,
        "model_config": {
            **SPECIAL_TOKENS,
            "embed_quant": embed_quant,
            "capacity": int(capacity),
            "frames": int(frames),
            "prompt_max": int(prompt_max),
            "lyrics_max": int(lyrics_max),
            "text_budget": int(text_budget),
        },
    }
    fp = write_qtts_container(output_path, metadata, blobs, vocab, prefix_kvs=[], flags=0)
    return fp, output_path.stat().st_size


def pack_ace_gguf_to_qtts(
    gguf_path: Path,
    output_path: Path,
    *,
    embed_quant: str = "q8",
    capacity: int = 1104,
    frames: int = 768,
    prompt_max: int = 256,
    lyrics_max: int = 384,
    text_budget: int = 510,
) -> tuple[bytes, int]:
    """Extract, strictly validate shapes, quantize embeddings, and write ACE `.qtts`."""
    tok_bytes = extract_embedded_tokenizer(gguf_path)
    reader = WeightsOnly(gguf_path)
    names = reader.fields["audiocpp.tensor_names"].contents()
    weights = dict(zip(names, reader.tensors, strict=True))

    prompt_emb = _assert_shape(_dequant_f32(weights, "dit/prompt_encoder.embed_tokens.weight"), (TEXT_VOCAB_ROWS, 1024), "ace.prompt.embed_tokens")
    lyrics_emb = _assert_shape(_dequant_f32(weights, "dit/lyrics_encoder.embed_tokens.weight"), (TEXT_VOCAB_ROWS, 1024), "ace.lyrics.embed_tokens")
    lm_emb = _assert_shape(_dequant_f32(weights, "lm/model.language_model.embed_tokens.weight"), (LM_TOTAL_ROWS, 2048), "lm.embed_tokens")
    lm_norm_w = _assert_shape(_dequant_f32(weights, "lm/model.language_model.norm.weight"), (2048,), "ace.lm.norm.weight")
    loop_init_full = _dequant_f32(weights, "loop/initial_state")
    if loop_init_full.ndim != 2 or loop_init_full.shape[1] != 2048 or capacity > loop_init_full.shape[0]:
        raise ValueError(f"Invalid loop/initial_state shape {loop_init_full.shape} for capacity={capacity}")
    loop_decay = _assert_shape(_dequant_f32(weights, "loop/decay"), (2048,), "ace.lm.loop_decay")
    dit_music_emb = _assert_shape(_dequant_f32(weights, "dit/model.embeddings.ace_music_token_embed.weight"), (LM_MUSIC_COUNT, 512), "ace.dit.music_token_embed")
    dit_mask_emb = _assert_shape(_dequant_f32(weights, "dit/model.embeddings.mask_embed.weight"), (2, 2048), "ace.dit.mask_embed")
    dit_time_emb = _assert_shape(_dequant_f32(weights, "dit/model.embeddings.time_embed.weight"), (4096, 2048), "ace.dit.time_embed")
    dit_null_token = _assert_shape(_dequant_f32(weights, "dit/model.vocal_ref_encoder.null_token"), (2048,), "ace.dit.null_token")
    dit_silence = _assert_shape(_dequant_f32(weights, "dit/silence_latents"), (10000, 128), "ace.dit.silence_latents")

    dec_weights = {
        k.removeprefix("decoder/"): _dequant_f32(weights, k)
        for k in weights
        if k.startswith("decoder/")
    }
    vk_blob = pack_weights_dict(dec_weights)

    return build_ace_qtts(
        output_path,
        prompt_emb=prompt_emb,
        lyrics_emb=lyrics_emb,
        lm_text_emb=lm_emb[:LM_MUSIC_FIRST],
        lm_music_emb=lm_emb[LM_MUSIC_FIRST:LM_TOTAL_ROWS],
        lm_norm_w=lm_norm_w,
        loop_initial=loop_init_full[:capacity],
        loop_decay=loop_decay,
        dit_music_emb=dit_music_emb,
        dit_mask_emb=dit_mask_emb,
        dit_time_emb=dit_time_emb,
        dit_null_token=dit_null_token,
        dit_silence_latents=dit_silence,
        vk_blob=vk_blob,
        tokenizer_bytes=tok_bytes,
        embed_quant=embed_quant,
        capacity=capacity,
        frames=frames,
        prompt_max=prompt_max,
        lyrics_max=lyrics_max,
        text_budget=text_budget,
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("gguf", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--embed-quant", choices=["q8", "q4"], default="q8")
    p.add_argument("--capacity", type=int, default=1104)
    p.add_argument("--frames", type=int, default=768)
    p.add_argument("--prompt-max", type=int, default=256)
    p.add_argument("--lyrics-max", type=int, default=384)
    p.add_argument("--text-budget", type=int, default=510)
    a = p.parse_args()
    fp, nbytes = pack_ace_gguf_to_qtts(
        a.gguf, a.output, embed_quant=a.embed_quant, capacity=a.capacity,
        frames=a.frames, prompt_max=a.prompt_max, lyrics_max=a.lyrics_max,
        text_budget=a.text_budget,
    )
    print(f"Packed {a.output} ({nbytes} bytes, {nbytes / 1e9:.3f} GB) model_fp={fp.hex()}")


if __name__ == "__main__":
    main()
