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

from condition import (  # noqa: E402
    DEFAULT_LYRICS_MAX,
    DEFAULT_PROMPT_MAX,
    DEFAULT_TEXT_BUDGET,
    DEFAULT_VARLEN_CAPACITY,
    DEFAULT_VARLEN_FRAMES,
    MAX_MANIFEST_CAPACITY,
    MIN_MANIFEST_CAPACITY,
)
from extract import WeightsOnly  # noqa: E402
from pack_decoder_vk import pack_weights_dict  # noqa: E402
from qtts_packer.format import (  # noqa: E402
    QuantDType,
    TensorBlob,
    TensorModule,
    write_qtts_container,
)
from qtts_packer.quant import quantize_q8_0_g32  # noqa: E402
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
MAX_BPE_TOKEN_BYTES = 256


def _is_strict_int(v: Any) -> bool:
    return isinstance(v, (int, np.integer)) and not isinstance(v, (bool, np.bool_))


def _valid_merge(entry: Any) -> bool:
    if isinstance(entry, str):
        parts = entry.split(" ")
    elif isinstance(entry, list):
        parts = entry
    else:
        return False
    return len(parts) == 2 and all(isinstance(p, str) and 0 < len(p.encode("utf-8")) <= MAX_BPE_TOKEN_BYTES for p in parts)


def _validate_tokenizer_bytes(tok_bytes: bytes) -> int:
    """Strictly validate tokenizer.json schema, LM text IDs, unique added_tokens, and BPE merges."""
    parsed = json.loads(tok_bytes.decode("utf-8", errors="strict"))
    if not isinstance(parsed, dict) or not isinstance(parsed.get("model"), dict):
        raise ValueError("tokenizer.json must be a JSON object with a model object")
    model = parsed["model"]
    vocab_map = model.get("vocab")
    if not isinstance(vocab_map, dict) or not vocab_map:
        raise ValueError("tokenizer.json model.vocab must be a non-empty object")
    merges = model.get("merges")
    if not isinstance(merges, list) or not merges or any(not _valid_merge(m) for m in merges):
        raise ValueError("tokenizer.json model.merges must be a non-empty list of valid 2-part BPE merges")

    seen_ids: set[int] = set()
    max_id = -1
    for tok, tid in vocab_map.items():
        if not isinstance(tok, str) or not _is_strict_int(tid):
            raise ValueError(f"tokenizer.json invalid vocab entry {tok!r}: {tid!r}")
        tid_i = int(tid)
        if not (0 <= tid_i < LM_MUSIC_FIRST) or tid_i in seen_ids:
            raise ValueError(f"tokenizer.json invalid or duplicate vocab ID {tid_i} (bound [0, {LM_MUSIC_FIRST}))")
        seen_ids.add(tid_i)
        max_id = max(max_id, tid_i)

    added_tokens = parsed.get("added_tokens", [])
    if not isinstance(added_tokens, list):
        raise ValueError("tokenizer.json added_tokens must be a list")
    for item in added_tokens:
        if not isinstance(item, dict) or not isinstance(item.get("content"), str) or not item["content"]:
            raise ValueError(f"tokenizer.json added_tokens entry missing non-empty content: {item!r}")
        if not _is_strict_int(item.get("id")):
            raise ValueError(f"tokenizer.json added_tokens entry missing strict int id: {item!r}")
        aid = int(item["id"])
        if not (0 <= aid < LM_MUSIC_FIRST) or aid in seen_ids:
            raise ValueError(f"tokenizer.json invalid or colliding added_token id {aid}")
        seen_ids.add(aid)
        max_id = max(max_id, aid)

    count = max(len(vocab_map), max_id + 1)
    if not (0 < count <= LM_MUSIC_FIRST):
        raise ValueError(f"tokenizer.json vocab_count {count} exceeds LM text bound {LM_MUSIC_FIRST}")
    return count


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
    raw_offsets = list(reader.fields["audiocpp.embedded_files.offsets"].contents())
    if not names or len(raw_offsets) != len(names) + 1:
        raise ValueError(f"Invalid embedded_files table: {len(names)} names, {len(raw_offsets)} offsets")
    if any(not _is_strict_int(v) for v in raw_offsets):
        raise ValueError("embedded_files.offsets must contain only strict integers")
    offsets = [int(v) for v in raw_offsets]
    if offsets[0] < 0 or any(offsets[i] > offsets[i + 1] for i in range(len(offsets) - 1)):
        raise ValueError("embedded_files.offsets must be non-negative and monotone non-decreasing")
    if entry_name not in names:
        raise ValueError(f"Embedded file {entry_name!r} not found in GGUF")
    idx = names.index(entry_name)
    start, end = offsets[idx], offsets[idx + 1]
    if end <= start or (end - start) > MAX_TOKENIZER_BYTES:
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
        if offsets[-1] > arr_len or data_start + offsets[-1] > file_size:
            raise ValueError(
                f"embedded_files.offsets exceeds file/array bounds (last={offsets[-1]}, arr_len={arr_len})"
            )
        fp.seek(data_start + start)
        tok_bytes = fp.read(end - start)
    if len(tok_bytes) != end - start:
        raise ValueError("Short read extracting embedded tokenizer.json")
    _validate_tokenizer_bytes(tok_bytes)
    return tok_bytes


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
    if embed_quant != "q8":
        raise ValueError(
            f"Unsupported embed_quant {embed_quant!r}; only 'q8' (Q8_0G32) is supported by QttsContainer"
        )
    return TensorBlob(name, module, QuantDType.Q8_0G32, 32, tuple(arr.shape), quantize_q8_0_g32(arr, group_size=32))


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
    capacity: int = DEFAULT_VARLEN_CAPACITY,
    frames: int = DEFAULT_VARLEN_FRAMES,
    prompt_max: int = DEFAULT_PROMPT_MAX,
    lyrics_max: int = DEFAULT_LYRICS_MAX,
    text_budget: int = DEFAULT_TEXT_BUDGET,
) -> tuple[bytes, int]:
    """Serialize validated ACE Flash CPU/Vulkan tensors + tokenizer into a `.qtts` container."""
    if not vk_blob or len(vk_blob) % 256 != 0:
        raise ValueError(f"ace.decoder.vk_blob must be non-empty and 256B-aligned, got {len(vk_blob)} bytes")
    if frames <= 0 or prompt_max <= 0 or lyrics_max <= 0 or text_budget <= 0:
        raise ValueError("frames, prompt_max, lyrics_max, and text_budget must all be > 0")
    if not (MIN_MANIFEST_CAPACITY <= capacity <= MAX_MANIFEST_CAPACITY) or capacity <= frames:
        raise ValueError(
            f"capacity ({capacity}) must be in [{MIN_MANIFEST_CAPACITY}, {MAX_MANIFEST_CAPACITY}] and > frames ({frames})"
        )

    vocab_count = _validate_tokenizer_bytes(tokenizer_bytes)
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
    capacity: int = DEFAULT_VARLEN_CAPACITY,
    frames: int = DEFAULT_VARLEN_FRAMES,
    prompt_max: int = DEFAULT_PROMPT_MAX,
    lyrics_max: int = DEFAULT_LYRICS_MAX,
    text_budget: int = DEFAULT_TEXT_BUDGET,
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
    p.add_argument("--embed-quant", choices=["q8"], default="q8")
    p.add_argument("--capacity", type=int, default=DEFAULT_VARLEN_CAPACITY)
    p.add_argument("--frames", type=int, default=DEFAULT_VARLEN_FRAMES)
    p.add_argument("--prompt-max", type=int, default=DEFAULT_PROMPT_MAX)
    p.add_argument("--lyrics-max", type=int, default=DEFAULT_LYRICS_MAX)
    p.add_argument("--text-budget", type=int, default=DEFAULT_TEXT_BUDGET)
    a = p.parse_args()
    fp, nbytes = pack_ace_gguf_to_qtts(
        a.gguf, a.output, embed_quant=a.embed_quant, capacity=a.capacity,
        frames=a.frames, prompt_max=a.prompt_max, lyrics_max=a.lyrics_max,
        text_budget=a.text_budget,
    )
    print(f"Packed {a.output} ({nbytes} bytes, {nbytes / 1e9:.3f} GB) model_fp={fp.hex()}")


if __name__ == "__main__":
    main()
