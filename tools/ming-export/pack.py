"""Self-contained QTTS packer for Ming 3.0 TTS 0.5B dense (IP or speaker-embedded BASIC voices)."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_TOOLS_DIR = str(Path(__file__).resolve().parents[1])
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)

from bellbird_tools.fs_safe import make_no_dup_object_pairs_hook  # noqa: E402
from qtts_packer.format import (  # noqa: E402
    QuantDType,
    TensorBlob,
    TensorModule,
    write_qtts_container,
)
from qtts_packer.packer import encode_tensor_payload
from qtts_packer.safetensors_io import iter_safetensors_file
from qtts_packer.vocab_prune import PrunedVocab

DEFAULT_SEED = 1234
SPEAKER_EMBED_DIM = 896
DEFAULT_BASIC_SPEED = "中速"
DEFAULT_BASIC_PITCH = "中"
DEFAULT_BASIC_VOLUME = "中"
SPECIAL_TOKENS = (
    "<|im_start|>",
    "<|im_end|>",
    "<|vision_start|>",
    "<|vision_pad|>",
    "<|vision_end|>",
    "<audio>",
)


def _validate_seed(seed: object) -> int:
    if not isinstance(seed, int) or isinstance(seed, bool) or not (0 <= seed <= (1 << 64) - 1):
        raise ValueError(f"seed must fit in u64 [0, {(1 << 64) - 1}], got {seed!r}")
    return seed


def _require_str(value: object, field_name: str, *, allow_empty: bool = False) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string, got {type(value).__name__}")
    if not allow_empty and not value.strip():
        raise ValueError(f"{field_name} must be non-empty")
    return value


def default_prompt_language(language_tag: str) -> str:
    return "English" if language_tag.strip().lower().startswith("en") else "Chinese"


def speaker_embed_tensor_name(voice_id: str) -> str:
    return f"voices.{voice_id}.spk_embed"


@dataclass(frozen=True)
class VoiceSpec:
    voice_id: str
    display_name: str
    ip_name: str | None = None
    language_tag: str = "zh-CN"
    preview_text: str = "你好，欢迎来到青石镇。"
    language: str | None = None
    speaker_embed: Path | None = None
    speed: str | None = None
    pitch: str | None = None
    volume: str | None = None

    def __post_init__(self) -> None:
        _require_str(self.voice_id, "voice_id")
        _require_str(self.display_name, "display_name")
        _require_str(self.language_tag, f"voice {self.voice_id!r}: language_tag")
        _require_str(self.preview_text, f"voice {self.voice_id!r}: preview_text")
        if self.language is not None:
            _require_str(self.language, f"voice {self.voice_id!r}: language")
        if self.speaker_embed is not None:
            if not isinstance(self.speaker_embed, Path):
                raise ValueError(
                    f"voice {self.voice_id!r}: speaker_embed must be a Path, got {type(self.speaker_embed).__name__}"
                )
            if self.ip_name is not None:
                raise ValueError(
                    f"voice {self.voice_id!r}: cannot combine speaker_embed with ip_name (IP+BASIC is OOD)"
                )
            for field_name, val in (
                ("speed", self.speed),
                ("pitch", self.pitch),
                ("volume", self.volume),
            ):
                if val is not None:
                    _require_str(val, f"voice {self.voice_id!r}: {field_name}")
        else:
            if self.ip_name is None:
                raise ValueError(
                    f"voice {self.voice_id!r}: ip_name must be non-empty when speaker_embed is unset"
                )
            _require_str(self.ip_name, f"voice {self.voice_id!r}: ip_name")
            if any(v is not None for v in (self.speed, self.pitch, self.volume)):
                raise ValueError(
                    f"voice {self.voice_id!r}: BASIC prosody fields require speaker_embed (mixing IP+BASIC is OOD)"
                )

    def resolved_language(self, override: str | None = None) -> str:
        if self.language is not None:
            return self.language.strip()
        if override is not None:
            return _require_str(override, "language").strip()
        return default_prompt_language(self.language_tag)


DEFAULT_VOICES = (VoiceSpec("lingxiaorou", "灵小柔", "灵小柔"),)


def load_speaker_embed(path: Path) -> np.ndarray:
    """Load and validate an 896-d float32 speaker embedding from `.npy` or raw LE `.f32`/`.bin`."""
    if not path.is_file():
        raise ValueError(f"speaker_embed file not found: {path}")
    suffix = path.suffix.lower()
    if suffix == ".npy":
        arr = np.load(path, allow_pickle=False)
        if not np.issubdtype(arr.dtype, np.floating):
            raise ValueError(
                f"speaker_embed {path} must have floating dtype, got {arr.dtype}"
            )
        arr = np.asarray(arr, dtype="<f4")
    elif suffix in (".f32", ".bin"):
        expected_bytes = SPEAKER_EMBED_DIM * 4
        file_size = path.stat().st_size
        if file_size != expected_bytes:
            raise ValueError(
                f"raw speaker_embed {path} must be {expected_bytes} bytes ({SPEAKER_EMBED_DIM} f32), got {file_size}"
            )
        raw = path.read_bytes()
        if len(raw) != expected_bytes:
            raise ValueError(
                f"raw speaker_embed {path} must be {expected_bytes} bytes ({SPEAKER_EMBED_DIM} f32), got {len(raw)}"
            )
        arr = np.frombuffer(raw, dtype="<f4").copy()
    else:
        raise ValueError(
            f"unsupported speaker_embed suffix {path.suffix!r} for {path}; expected .npy, .f32, or .bin"
        )
    if arr.shape != (SPEAKER_EMBED_DIM,):
        raise ValueError(
            f"speaker_embed {path} must have shape ({SPEAKER_EMBED_DIM},), got {arr.shape}"
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"speaker_embed {path} contains non-finite values")
    if not np.any(arr != 0):
        raise ValueError(f"speaker_embed {path} must be non-zero")
    return arr


def parse_voice_spec(raw: str) -> VoiceSpec:
    """Parse `voice_id:display_name[:ip_name]` into a validated IP VoiceSpec."""
    parts = [p.strip() for p in raw.split(":")]
    if len(parts) not in (2, 3) or any(not p for p in parts):
        raise ValueError(
            f"invalid --voice {raw!r}; expected 'voice_id:display_name' or 'voice_id:display_name:ip_name'"
        )
    voice_id, display_name = parts[0], parts[1]
    ip_name = parts[2] if len(parts) == 3 else display_name
    return VoiceSpec(voice_id=voice_id, display_name=display_name, ip_name=ip_name)


def load_voice_manifest(path: Path) -> tuple[tuple[VoiceSpec, ...], int | None]:
    """Load declarative multi-voice config JSON (list of voice dicts or `{seed?, voices: [...]}`)."""
    raw = json.loads(
        path.read_text(encoding="utf-8"),
        object_pairs_hook=make_no_dup_object_pairs_hook(context="voice manifest"),
    )
    seed_override: int | None = None
    if isinstance(raw, dict):
        allowed_top = {"seed", "voices"}
        extra_top = set(raw.keys()) - allowed_top
        if extra_top:
            raise ValueError(f"unknown top-level voice manifest keys: {sorted(extra_top)}")
        if "seed" in raw:
            seed_override = _validate_seed(raw["seed"])
        entries = raw.get("voices")
    elif isinstance(raw, list):
        entries = raw
    else:
        raise ValueError("voice manifest must be a JSON array or object with 'voices'")
    if not isinstance(entries, list) or not entries:
        raise ValueError("voice manifest 'voices' must be a non-empty list")

    allowed_voice_keys = {
        "voice_id",
        "display_name",
        "ip_name",
        "language_tag",
        "language",
        "preview_text",
        "speaker_embed",
        "speed",
        "pitch",
        "volume",
    }
    base_dir = path.parent
    specs: list[VoiceSpec] = []
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("each voice manifest entry must be a JSON object")
        extra = set(entry.keys()) - allowed_voice_keys
        if extra:
            raise ValueError(f"unknown voice manifest keys: {sorted(extra)}")
        if "voice_id" not in entry or "display_name" not in entry:
            raise ValueError("voice manifest entry requires 'voice_id' and 'display_name'")
        spk_path: Path | None = None
        if "speaker_embed" in entry:
            spk_raw = entry["speaker_embed"]
            if not isinstance(spk_raw, str) or not spk_raw.strip():
                raise ValueError("speaker_embed must be a non-empty path string")
            p = Path(spk_raw)
            spk_path = p if p.is_absolute() else (base_dir / p)
        ip_raw = entry.get("ip_name")
        if spk_path is None and "ip_name" not in entry:
            ip_raw = entry["display_name"]
        specs.append(
            VoiceSpec(
                voice_id=entry["voice_id"],
                display_name=entry["display_name"],
                ip_name=ip_raw,
                language_tag=entry["language_tag"] if "language_tag" in entry else "zh-CN",
                preview_text=entry["preview_text"] if "preview_text" in entry else "你好，欢迎来到青石镇。",
                language=entry.get("language"),
                speaker_embed=spk_path,
                speed=entry.get("speed"),
                pitch=entry.get("pitch"),
                volume=entry.get("volume"),
            )
        )
    return tuple(specs), seed_override


def _build_prompt(
    tokenizer,
    *,
    language: str,
    ip_name: str | None,
    speed: str | None,
    pitch: str | None,
    volume: str | None,
    speaker_embed_tensor: str | None,
) -> dict:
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
                    "语速": speed,
                    "基频": pitch,
                    "音量": volume,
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
    out: dict = {
        "prefix": prefix,
        "suffix": suffix,
        "speaker_pad": pad_slots[0],
    }
    if speaker_embed_tensor is not None:
        out["speaker_embed"] = speaker_embed_tensor
    return out


def build_ip_prompt(tokenizer, ip_name: str, *, language: str = "Chinese") -> dict:
    """Build the upstream Ming 3.0 TTS 0.5B dense IP prompt token IDs without external repos.

    Expects a tokenizer exposing `encode(text, add_special_tokens=False)` (returning an object
    with `.ids` or a `list[int]`) and `token_to_id(token) -> int | None`.
    """
    if not ip_name or not ip_name.strip():
        raise ValueError("ip_name must be non-empty")
    return _build_prompt(
        tokenizer,
        language=language,
        ip_name=ip_name,
        speed=None,
        pitch=None,
        volume=None,
        speaker_embed_tensor=None,
    )


def build_basic_prompt(
    tokenizer,
    *,
    speaker_embed_tensor: str,
    language: str = "Chinese",
    speed: str = DEFAULT_BASIC_SPEED,
    pitch: str = DEFAULT_BASIC_PITCH,
    volume: str = DEFAULT_BASIC_VOLUME,
) -> dict:
    """Build an in-distribution Ming 3.0 speaker-embedded BASIC prompt (`IP=null`)."""
    if not speaker_embed_tensor or not speaker_embed_tensor.strip():
        raise ValueError("speaker_embed_tensor must be non-empty")
    for field_name, val in (("speed", speed), ("pitch", pitch), ("volume", volume)):
        if not val or not val.strip():
            raise ValueError(f"{field_name} must be non-empty")
    return _build_prompt(
        tokenizer,
        language=language,
        ip_name=None,
        speed=speed.strip(),
        pitch=pitch.strip(),
        volume=volume.strip(),
        speaker_embed_tensor=speaker_embed_tensor,
    )


def _build_voice_prompt(tokenizer, voice: VoiceSpec, *, language_override: str | None) -> dict:
    lang = voice.resolved_language(language_override)
    if voice.speaker_embed is not None:
        return build_basic_prompt(
            tokenizer,
            speaker_embed_tensor=speaker_embed_tensor_name(voice.voice_id),
            language=lang,
            speed=voice.speed or DEFAULT_BASIC_SPEED,
            pitch=voice.pitch or DEFAULT_BASIC_PITCH,
            volume=voice.volume or DEFAULT_BASIC_VOLUME,
        )
    assert voice.ip_name is not None
    return build_ip_prompt(tokenizer, voice.ip_name, language=lang)


def build_model_config(
    tokenizer,
    voices: tuple[VoiceSpec, ...],
    *,
    seed: int = DEFAULT_SEED,
    language: str | None = None,
) -> dict:
    _validate_seed(seed)
    if language is not None:
        _require_str(language, "language")
    if not voices:
        raise ValueError("at least one voice is required")
    seen: set[str] = set()
    for v in voices:
        if v.voice_id in seen:
            raise ValueError(f"duplicate voice_id: {v.voice_id!r}")
        seen.add(v.voice_id)
    if len(voices) == 1 and seed == DEFAULT_SEED and voices[0].speaker_embed is None:
        # Preserve legacy single-voice flat format for byte-exact backward compatibility.
        return _build_voice_prompt(tokenizer, voices[0], language_override=language)
    return {
        "seed": seed,
        "prompts": {
            v.voice_id: _build_voice_prompt(tokenizer, v, language_override=language)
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

    for v in voices:
        if v.speaker_embed is not None:
            add(speaker_embed_tensor_name(v.voice_id), load_speaker_embed(v.speaker_embed))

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
        "--voice-manifest",
        type=Path,
        default=None,
        help="JSON manifest defining multi-voice IP or speaker_embed+BASIC entries (mutually exclusive with --voice)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help=f"Default RNG seed recorded in model_config (default: {DEFAULT_SEED})",
    )
    args = parser.parse_args()
    if args.voice and args.voice_manifest is not None:
        parser.error("--voice and --voice-manifest are mutually exclusive")
    if args.voice_manifest is not None:
        voice_specs, manifest_seed = load_voice_manifest(args.voice_manifest)
        seed = args.seed if args.seed is not None else (manifest_seed if manifest_seed is not None else DEFAULT_SEED)
    else:
        voice_specs = (
            tuple(parse_voice_spec(v) for v in args.voice) if args.voice else DEFAULT_VOICES
        )
        seed = args.seed if args.seed is not None else DEFAULT_SEED
    print(pack(args.root, args.output, voices=voice_specs, seed=seed).hex())
