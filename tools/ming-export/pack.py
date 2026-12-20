"""Self-contained QTTS packer for Ming 3.0 TTS 0.5B dense (single or multi built-in IP voices)."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from qtts_packer.format import (
    QuantDType,
    TensorBlob,
    TensorModule,
    write_qtts_container,
)
from qtts_packer.packer import encode_tensor_payload
from qtts_packer.safetensors_io import iter_safetensors_file
from qtts_packer.vocab_prune import PrunedVocab

DEFAULT_SEED = 1234
SPECIAL_TOKENS = (
    "<|im_start|>",
    "<|im_end|>",
    "<|vision_start|>",
    "<|vision_pad|>",
    "<|vision_end|>",
    "<audio>",
)


@dataclass(frozen=True)
class VoiceSpec:
    voice_id: str
    display_name: str
    ip_name: str
    language_tag: str = "zh-CN"
    preview_text: str = "你好，欢迎来到青石镇。"


DEFAULT_VOICES = (VoiceSpec("lingxiaorou", "灵小柔", "灵小柔"),)


def parse_voice_spec(raw: str) -> VoiceSpec:
    """Parse `voice_id:display_name[:ip_name]` into a validated VoiceSpec."""
    parts = [p.strip() for p in raw.split(":")]
    if len(parts) not in (2, 3) or any(not p for p in parts):
        raise ValueError(
            f"invalid --voice {raw!r}; expected 'voice_id:display_name' or 'voice_id:display_name:ip_name'"
        )
    voice_id, display_name = parts[0], parts[1]
    ip_name = parts[2] if len(parts) == 3 else display_name
    return VoiceSpec(voice_id=voice_id, display_name=display_name, ip_name=ip_name)


def build_ip_prompt(tokenizer, ip_name: str, *, language: str = "Chinese") -> dict:
    """Build the upstream Ming 3.0 TTS 0.5B dense IP prompt token IDs without external repos.

    Expects a tokenizer exposing `encode(text, add_special_tokens=False)` (returning an object
    with `.ids` or a `list[int]`) and `token_to_id(token) -> int | None`.
    """
    if not ip_name or not ip_name.strip():
        raise ValueError("ip_name must be non-empty")
    specials = {}
    for tok in SPECIAL_TOKENS:
        tid = tokenizer.token_to_id(tok)
        if tid is None:
            raise ValueError(f"Ming tokenizer missing required special token: {tok}")
        specials[tok] = int(tid)

    def enc(text: str) -> list[int]:
        out = tokenizer.encode(text, add_special_tokens=False)
        ids = out.ids if hasattr(out, "ids") else out
        return [int(i) for i in ids]

    prefix = [
        specials["<|im_start|>"],
        *enc("system\nYou are a helpful assistant."),
        specials["<|im_end|>"],
        *enc("\n"),
        specials["<|im_start|>"],
        *enc(
            "user\nPlease generate speech based on the following description.\n"
            f"Target language: {language}.\n"
            "  speaker_1:"
        ),
        specials["<|vision_start|>"],
        specials["<|vision_pad|>"],
        specials["<|vision_end|>"],
        *enc("\n Text input:\n"),
    ]
    pad_slots = [i for i, tid in enumerate(prefix) if tid == specials["<|vision_pad|>"]]
    if len(pad_slots) != 1:
        raise ValueError("expected exactly one <|vision_pad|> slot in Ming prompt prefix")

    instruction = json.dumps(
        {
            "audio_sequence": [
                {
                    "序号": 1,
                    "说话人": "speaker_1",
                    "方言": None,
                    "风格": None,
                    "语速": None,
                    "基频": None,
                    "音量": None,
                    "情感": None,
                    "BGM": {
                        "Genre": None,
                        "Mood": None,
                        "Instrument": None,
                        "Theme": None,
                        "ENV": None,
                        "SNR": None,
                    },
                    "IP": ip_name,
                }
            ]
        },
        ensure_ascii=False,
    )
    suffix = [
        specials["<|im_end|>"],
        *enc("\n"),
        specials["<|im_start|>"],
        *enc(f"assistant\n{instruction}"),
        specials["<|im_end|>"],
        specials["<audio>"],
    ]
    return {
        "prefix": prefix,
        "suffix": suffix,
        "speaker_pad": pad_slots[0],
    }


def build_model_config(
    tokenizer,
    voices: tuple[VoiceSpec, ...],
    *,
    seed: int = DEFAULT_SEED,
    language: str = "Chinese",
) -> dict:
    if not isinstance(seed, int) or isinstance(seed, bool) or not (0 <= seed <= (1 << 64) - 1):
        raise ValueError(f"seed must fit in u64 [0, {(1 << 64) - 1}], got {seed!r}")
    if not voices:
        raise ValueError("at least one voice is required")
    seen: set[str] = set()
    for v in voices:
        if v.voice_id in seen:
            raise ValueError(f"duplicate voice_id: {v.voice_id!r}")
        seen.add(v.voice_id)
    if len(voices) == 1 and seed == DEFAULT_SEED:
        # Preserve legacy single-voice flat format for byte-exact backward compatibility.
        return build_ip_prompt(tokenizer, voices[0].ip_name, language=language)
    return {
        "seed": seed,
        "prompts": {
            v.voice_id: build_ip_prompt(tokenizer, v.ip_name, language=language)
            for v in voices
        },
    }


def pack(
    root: Path,
    output: Path,
    *,
    voices: tuple[VoiceSpec, ...] = DEFAULT_VOICES,
    seed: int = DEFAULT_SEED,
) -> bytes:
    from tokenizers import Tokenizer

    cfg = json.loads((root / "config.json").read_text())["llm_config"]
    expected = {
        "hidden_size": 896,
        "num_hidden_layers": 24,
        "num_attention_heads": 14,
        "num_key_value_heads": 2,
        "intermediate_size": 4864,
        "rope_theta": 1e6,
        "rms_norm_eps": 1e-6,
    }
    if any(cfg[k] != v for k, v in expected.items()):
        raise ValueError("only the 0.5B dense architecture is supported")
    tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
    metadata = {
        "model_arch": "ming_dense",
        "model_id": "ming-3.0-tts-0.5b",
        "preset": "ming_dense",
        "sample_rate": 44100,
        "frame_rate_hz": 12.5,
        "model_config": build_model_config(tokenizer, voices, seed=seed),
        "voices": [
            {
                "voice_id": v.voice_id,
                "display_name": v.display_name,
                "language_tag": v.language_tag,
                "preview_text": v.preview_text,
            }
            for v in voices
        ],
    }
    vocab = PrunedVocab(
        cfg["vocab_size"],
        np.arange(cfg["vocab_size"], dtype="<u4"),
        (root / "tokenizer.json").read_bytes(),
    )
    blobs = []

    def add(name, a, dtype=QuantDType.F32, module=TensorModule.TALKER):
        blobs.append(
            TensorBlob(
                name, module, dtype, 0, a.shape, encode_tensor_payload(a, dtype, 0)
            )
        )

    lm = {}
    for key, a, _ in iter_safetensors_file(root / "model.safetensors"):
        if key == "model.model.embed_tokens.weight":
            add("embeddings", a, QuantDType.BF16, TensorModule.TEXT_EMBEDDING)
        elif key.startswith("model.model.layers."):
            lm[key.removeprefix("model.model.layers.")] = a
        elif key in (
            "model.model.norm.weight",
            "stop_head.bias",
            "stop_head.weight",
            "audio.decoder.fc1.weight",
            "audio.decoder.fc1.bias",
        ):
            add(key, a)
    for i in range(24):

        def get(name, i=i):
            return lm.pop(f"{i}.{name}")

        prefix = f"layers.{i}."
        for key in ("input_layernorm.weight", "post_attention_layernorm.weight"):
            add(prefix + key, get(key))
        qkv = [f"self_attn.{letter}_proj" for letter in "qkv"]
        add(prefix + "bias", np.concatenate([get(k + ".bias") for k in qkv]))
        for name, keys in [
            ("qkv", qkv),
            ("out", ["self_attn.o_proj"]),
            ("gate_up", ["mlp.gate_proj", "mlp.up_proj"]),
            ("down", ["mlp.down_proj"]),
        ]:
            add(
                prefix + name,
                np.concatenate([get(k + ".weight") for k in keys]),
                QuantDType.Q8_ROW,
            )
    return write_qtts_container(output, metadata, blobs, vocab, [], 0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--voice",
        action="append",
        default=[],
        help="Built-in IP voice spec 'voice_id:display_name[:ip_name]' (repeatable; defaults to lingxiaorou:灵小柔)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Default RNG seed recorded in model_config (default: 1234)",
    )
    args = parser.parse_args()
    voice_specs = (
        tuple(parse_voice_spec(v) for v in args.voice) if args.voice else DEFAULT_VOICES
    )
    print(pack(args.root, args.output, voices=voice_specs, seed=args.seed).hex())
