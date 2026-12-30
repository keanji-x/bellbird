"""Generate `accel_bundle_manifest.json` and all `.audit.json` files for 16-slot CoreML bundles.

100% contract-aligned with:
  - `crates/voice-apple-coreml/src/bundle.rs`
  - `crates/voice-runtime/src/accel/manifest.rs`
  - `crates/voice-ace/src/flash/config.rs`
  - `crates/voice-ace/src/flash/mod.rs`

Pure Python stdlib (zero `coremltools`, `torch`, or `numpy` dependency).
"""

from __future__ import annotations

import json
import math
import re
import struct
from pathlib import Path
from typing import Any

MODEL_FP_RE = re.compile(r"^[0-9a-f]{32}$")
MARKOV_ASSET_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def validate_markov_asset_filename(name: object) -> str:
    """Single source of truth for CoreML `dspark.markov_asset` filenames.

    Matches `scripts/bbpack.py` (`SAFE_BASENAME_RE`, <=128 chars, case-insensitive `.bin`)
    and `crates/voice-apple-coreml/src/bundle.rs`.
    """
    if (
        not isinstance(name, str)
        or not MARKOV_ASSET_NAME_RE.match(name)
        or ".." in name
        or not name.lower().endswith(".bin")
    ):
        raise ValueError(f"invalid dspark.markov_asset filename: {name!r}")
    return name
ZERO_SHA256 = "0" * 64
MAX_BUNDLE_MANIFEST_BYTES = 64 * 1024
MAX_AUDIT_JSON_BYTES = 64 * 1024
MAX_TENSOR_LEN = 16 * 1024 * 1024  # matches crates/voice-ace/src/flash/config.rs

# Production ACE Flash constants matching `crates/voice-ace/src/flash/config.rs` & `dspark/mod.rs`.
LATENT_DIM = 128
TEXT_DIM = 1024
DIT_HIDDEN_DIM = 2048
LM_WIDTH = 2048
LM_VOCAB = 32768
VARLEN_AUDIO_ROW_MULT = 37

DSPARK_BLOCK_SIZE = 8
DSPARK_VERIFY_N = 8
DSPARK_LAYERS = 5
DSPARK_KV_HEADS = 2
DSPARK_HEAD_DIM = 256
DSPARK_WIDTH = 2048
DSPARK_GDN_LAYERS_PER_SHARD = 3
DSPARK_GDN_HEADS = 16
DSPARK_GDN_HEAD_DIM = 128
DSPARK_CONV_TAPS = 3
DSPARK_CONV_WIDTH = 6144
DSPARK_GDN_ROWS = DSPARK_GDN_LAYERS_PER_SHARD * (
    DSPARK_CONV_TAPS * (DSPARK_CONV_WIDTH // DSPARK_GDN_HEAD_DIM)
    + DSPARK_GDN_HEADS * DSPARK_GDN_HEAD_DIM
)  # 6576
DSPARK_TRACE_ROWS = DSPARK_GDN_LAYERS_PER_SHARD * (
    DSPARK_BLOCK_SIZE * (DSPARK_CONV_WIDTH // DSPARK_GDN_HEAD_DIM)
    + DSPARK_GDN_HEADS * DSPARK_BLOCK_SIZE * 2
    + 1
    + DSPARK_BLOCK_SIZE
)  # 1947
DSPARK_TAP_SHARDS = frozenset({0, 1, 4, 5})
DSPARK_TAP_TOTAL_DIM = 5 * LM_WIDTH  # 10240

DEFAULT_CAPACITY = 1152
DEFAULT_FRAMES = 256
MIN_MANIFEST_CAPACITY = 64
# Matches physical ACE-Music-V1-Flash weight capacity (`voice-ace::config::MAX_CAPACITY`).
MAX_MANIFEST_CAPACITY = 24576
DEFAULT_PROMPT_MAX = 256
DEFAULT_LYRICS_MAX = 384
DEFAULT_TEXT_BUDGET = 510
DEFAULT_PREFILL = 16
DEFAULT_APPEND_SEQS: tuple[int, ...] = (1, 4, 16)
DEFAULT_MARKOV_ASSET = "dspark_markov.bin"
DEFAULT_ALIGN_SHARD = "music4"
DEFAULT_ALIGN_LOOKAHEAD_MS = 700
DEFAULT_ALIGN_BLANK_PROB = 0.20
VALID_ALIGN_SHARDS: frozenset[str] = frozenset(f"music{i}" for i in range(6))

DEFAULT_VOCODER_MODE = "two_shard"
VALID_VOCODER_MODES: tuple[str, ...] = ("two_shard", "monolithic")
DEFAULT_VOCODER_STRIP_STEPS = 160
DEFAULT_VOCODER_STRIP_HALO = 16
MIN_VOCODER_STRIP_HALO = 13
VOCODER_TOTAL_STEPS_256 = 1024
VOCODER_256_MONO_DIR = "vocoder_256.mlmodelc"
VOCODER_256_FRONT_DIR = "vocoder_256_a.mlmodelc"
VOCODER_256_TAIL_DIR = "vocoder_256_b.mlmodelc"

BASE_LOGICAL_SUBGRAPHS: tuple[str, ...] = (
    "prompt0",
    "prompt1",
    "lyrics0",
    "lyrics1",
    "music0",
    "music1",
    "music2",
    "music3",
    "music4",
    "music5",
    "write",
    "head",
    "dit0",
    "dit1",
    "dit2",
    "front_cond",
    "front_step",
    "tail",
)
DSPARK_LOGICAL_SUBGRAPHS: tuple[str, ...] = ("dspark_draft", "head_raw")


def lm_ctrl_width(capacity: int, max_n: int = 16) -> int:
    """Compute 128-aligned LM control width matching `voice_ace::config::ctrl_width`."""
    if not (8 <= capacity <= 24576) or max_n <= 0:
        raise ValueError(f"Invalid lm_ctrl_width args: capacity={capacity}, max_n={max_n}")
    return ((64 + capacity + max_n + 127) // 128) * 128


def dspark_ctrl_width(capacity: int, block_size: int = DSPARK_BLOCK_SIZE) -> int:
    """Compute 128-aligned DSpark control width matching `voice_ace::config::dspark_ctrl_width`."""
    if capacity <= 0 or block_size <= 0:
        raise ValueError(f"Invalid dspark_ctrl_width args: capacity={capacity}, block_size={block_size}")
    return ((256 + capacity + block_size + 127) // 128) * 128


def _is_strict_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def validate_bundle_dims(
    *,
    capacity: int,
    frames: int,
    prefill: int,
    prompt_max: int,
    lyrics_max: int,
    text_budget: int,
    dit_seq: int | None = None,
    append_seqs: tuple[int, ...] | list[int] = DEFAULT_APPEND_SEQS,
) -> tuple[int, list[int]]:
    """Single source of truth for bundle dimension validation matching Rust `AceConfig::validate`.

    Enforces:
      - strict ints for all dimension fields
      - `MIN_MANIFEST_CAPACITY (64) <= capacity <= MAX_MANIFEST_CAPACITY (24576)`, `0 < frames < capacity`, positive text budgets
      - `prefill in (8, 16)` and `prefill <= capacity` (rejects `prefill=1`)
      - `dit_seq == text_budget + 2 + frames` and `dit_seq % 64 == 0`
      - every materialized tensor element count `<= MAX_TENSOR_LEN (16_777_216)`
      - `append_seqs` non-empty, positive, duplicate-free, strictly ascending, containing `1`
    """
    if not all(_is_strict_int(v) for v in (capacity, frames, prompt_max, lyrics_max, text_budget, prefill)):
        raise ValueError("capacity, frames, prompt_max, lyrics_max, text_budget, and prefill must be strict ints")
    if not (MIN_MANIFEST_CAPACITY <= capacity <= MAX_MANIFEST_CAPACITY) or capacity <= frames:
        raise ValueError(
            f"capacity={capacity} must be in [{MIN_MANIFEST_CAPACITY}, {MAX_MANIFEST_CAPACITY}] and > frames={frames}"
        )
    if frames <= 0 or prompt_max <= 0 or lyrics_max <= 0 or text_budget <= 0:
        raise ValueError("frames, prompt_max, lyrics_max, and text_budget must be > 0")
    if prefill not in (8, 16) or prefill > capacity:
        raise ValueError(f"prefill={prefill} must be in (8, 16) and <= capacity={capacity}")

    expected_dit_seq = text_budget + 2 + frames
    if dit_seq is not None:
        if not _is_strict_int(dit_seq) or dit_seq != expected_dit_seq:
            raise ValueError(
                f"dit_seq={dit_seq!r} must equal text_budget + 2 + frames ({expected_dit_seq})"
            )
    if expected_dit_seq % 64 != 0:
        raise ValueError(
            f"dit_seq={expected_dit_seq} (text_budget + 2 + frames) must be a multiple of 64"
        )

    for label, count in (
        ("prompt_max * DIT_HIDDEN_DIM", prompt_max * DIT_HIDDEN_DIM),
        ("lyrics_max * DIT_HIDDEN_DIM", lyrics_max * DIT_HIDDEN_DIM),
        ("dit_seq * DIT_HIDDEN_DIM", expected_dit_seq * DIT_HIDDEN_DIM),
        ("frames * 37 * LATENT_DIM", frames * VARLEN_AUDIO_ROW_MULT * LATENT_DIM),
    ):
        if count > MAX_TENSOR_LEN:
            raise ValueError(f"{label}={count} exceeds MAX_TENSOR_LEN={MAX_TENSOR_LEN}")

    raw_seqs = list(append_seqs)
    if not raw_seqs or any(not _is_strict_int(s) or s <= 0 or s > capacity for s in raw_seqs):
        raise ValueError(
            f"append_seqs must be non-empty positive ints within 1..={capacity}: {raw_seqs!r}"
        )
    if len(set(raw_seqs)) != len(raw_seqs):
        raise ValueError(f"append_seqs contains duplicates: {raw_seqs!r}")
    if raw_seqs != sorted(raw_seqs):
        raise ValueError(f"append_seqs must be strictly ascending: {raw_seqs!r}")
    if 1 not in raw_seqs:
        raise ValueError(f"append_seqs must contain 1: {raw_seqs!r}")
    return expected_dit_seq, raw_seqs


_validate_manifest_dims = validate_bundle_dims


def _validate_align_attn(
    *,
    capacity: int,
    align_prefix_cap: int | None,
    align_lookahead_ms: int,
    align_blank_prob: float,
    align_shard: str,
) -> dict[str, Any] | None:
    if align_prefix_cap is None:
        return None
    if align_shard not in VALID_ALIGN_SHARDS:
        raise ValueError(f"align_shard={align_shard!r} must be one of music0..=music5")
    if not _is_strict_int(align_prefix_cap) or not (0 < align_prefix_cap <= capacity):
        raise ValueError(f"align_prefix_cap={align_prefix_cap!r} must be in 1..={capacity}")
    if not _is_strict_int(align_lookahead_ms) or not (0 <= align_lookahead_ms <= 5000):
        raise ValueError(f"align_lookahead_ms={align_lookahead_ms!r} must be in 0..=5000")
    if (
        isinstance(align_blank_prob, bool)
        or not isinstance(align_blank_prob, (int, float))
        or not math.isfinite(align_blank_prob)
        or not (0.0 < align_blank_prob < 1.0)
    ):
        raise ValueError(f"align_blank_prob={align_blank_prob!r} must be finite in (0.0, 1.0)")
    f32_val = struct.unpack("<f", struct.pack("<f", float(align_blank_prob)))[0]
    if not (0.0 < f32_val < 1.0):
        raise ValueError(
            f"align_blank_prob={align_blank_prob!r} rounds to {f32_val!r} in f32 (must be strictly in (0.0, 1.0))"
        )
    return {
        "shard": align_shard,
        "prefix_cap": int(align_prefix_cap),
        "lookahead_ms": int(align_lookahead_ms),
        "blank_prob": float(align_blank_prob),
    }


def build_vocoder_strip_plan(
    strip_steps: int = DEFAULT_VOCODER_STRIP_STEPS,
    strip_halo: int = DEFAULT_VOCODER_STRIP_HALO,
    total_steps: int = VOCODER_TOTAL_STEPS_256,
) -> list[dict[str, int]]:
    """Compute exact overlapping strip plan covering `0..total_steps` (matches Rust `bundle.rs` 1:1).

    Pure stdlib so `manifest_gen.py`, `compat_gate.py`, and `export_vocoder_256_ab.py` share one SSOT.
    """
    if not (_is_strict_int(total_steps) and _is_strict_int(strip_steps) and _is_strict_int(strip_halo)):
        raise ValueError("total_steps, strip_steps, and strip_halo must be strict ints")
    if total_steps <= 0:
        raise ValueError(f"total_steps must be > 0, got {total_steps}")
    if strip_halo < MIN_VOCODER_STRIP_HALO:
        raise ValueError(f"strip_halo={strip_halo} must be >= {MIN_VOCODER_STRIP_HALO}")
    if strip_steps <= 2 * strip_halo:
        raise ValueError(f"strip_steps={strip_steps} must be > 2 * strip_halo ({2 * strip_halo})")
    if strip_steps > total_steps:
        raise ValueError(f"strip_steps={strip_steps} must be <= total_steps={total_steps}")

    valid = strip_steps - 2 * strip_halo
    strips: list[dict[str, int]] = []
    pos = 0
    while pos < total_steps:
        if pos == 0:
            take = min(valid, total_steps)
            plan = {
                "src_start": 0,
                "src_end": strip_steps,
                "crop_start": 0,
                "crop_end": take,
                "dst_start": 0,
            }
        elif total_steps - pos <= valid:
            take = total_steps - pos
            plan = {
                "src_start": total_steps - strip_steps,
                "src_end": total_steps,
                "crop_start": strip_steps - take,
                "crop_end": strip_steps,
                "dst_start": pos,
            }
        else:
            src_start = min(max(0, pos - strip_halo), total_steps - strip_steps)
            crop_start = pos - src_start
            plan = {
                "src_start": src_start,
                "src_end": src_start + strip_steps,
                "crop_start": crop_start,
                "crop_end": crop_start + valid,
                "dst_start": pos,
            }
        take = plan["crop_end"] - plan["crop_start"]
        if (plan["src_start"] > 0 and plan["crop_start"] < strip_halo) or (
            plan["src_end"] < total_steps and strip_steps - plan["crop_end"] < strip_halo
        ):
            raise ValueError(f"strip plan lacks halo={strip_halo} on inner seam: {plan}")
        pos = plan["dst_start"] + take
        strips.append(plan)

    covered = 0
    for s in strips:
        if s["dst_start"] != covered:
            raise ValueError(f"strip plan gap/overlap at dst={s['dst_start']} (expected {covered})")
        covered += s["crop_end"] - s["crop_start"]
    if covered != total_steps:
        raise ValueError(f"strip plan covered {covered} != total_steps={total_steps}")
    return strips


def _build_coreml_vocoder_and_warmup(
    *,
    vocoder_mode: str,
    vocoder_strip_steps: int,
    vocoder_strip_halo: int,
) -> tuple[dict[str, str], dict[str, Any], list[dict[str, str]]]:
    if vocoder_mode not in VALID_VOCODER_MODES:
        raise ValueError(
            f"vocoder_mode={vocoder_mode!r} must be one of {VALID_VOCODER_MODES}"
        )
    warmup: list[dict[str, str]] = [
        *[{"model": f"music{i}.mlmodelc", "function": "verify_8"} for i in range(6)],
        {"model": "dspark_draft.mlmodelc"},
        {"model": "dspark_append.mlmodelc", "function": "n4"},
        {"model": "head_raw.mlmodelc", "function": "n8"},
        *[{"model": f"dit{i}_{suf}.mlmodelc"} for i in range(3) for suf in ("a", "b")],
    ]
    if vocoder_mode == "two_shard":
        _ = build_vocoder_strip_plan(
            strip_steps=vocoder_strip_steps,
            strip_halo=vocoder_strip_halo,
            total_steps=VOCODER_TOTAL_STEPS_256,
        )
        compute_units = {
            "ane_subgraphs": "cpuAndNeuralEngine",
            "vocoder_256_a": "cpuAndNeuralEngine",
            "vocoder_256_b": "cpuAndNeuralEngine",
        }
        voc_spec: dict[str, Any] = {
            "mode": "two_shard",
            "front": VOCODER_256_FRONT_DIR,
            "tail": VOCODER_256_TAIL_DIR,
            "strip_steps": int(vocoder_strip_steps),
            "strip_halo": int(vocoder_strip_halo),
        }
        warmup.extend(
            [
                {"model": VOCODER_256_FRONT_DIR},
                {"model": VOCODER_256_TAIL_DIR},
            ]
        )
    else:
        compute_units = {
            "ane_subgraphs": "cpuAndNeuralEngine",
            "vocoder_256": "cpuAndNeuralEngine",
        }
        voc_spec = {
            "mode": "monolithic",
            "model": VOCODER_256_MONO_DIR,
        }
        warmup.append({"model": VOCODER_256_MONO_DIR})
    return compute_units, voc_spec, warmup


def build_coreml_manifest(
    *,
    model_fp: str,
    capacity: int = DEFAULT_CAPACITY,
    frames: int = DEFAULT_FRAMES,
    prompt_max: int = DEFAULT_PROMPT_MAX,
    lyrics_max: int = DEFAULT_LYRICS_MAX,
    text_budget: int = DEFAULT_TEXT_BUDGET,
    dit_seq: int | None = None,
    prefill: int = DEFAULT_PREFILL,
    append_seqs: tuple[int, ...] | list[int] = DEFAULT_APPEND_SEQS,
    markov_asset: str | None = DEFAULT_MARKOV_ASSET,
    include_head: bool = True,
    quant_label: str = "p3_16slot_lm_dspark_lut6_dit_int8_ane_voc256_cpu_stages_q4",
    align_prefix_cap: int | None = None,
    align_lookahead_ms: int = DEFAULT_ALIGN_LOOKAHEAD_MS,
    align_blank_prob: float = DEFAULT_ALIGN_BLANK_PROB,
    align_shard: str = DEFAULT_ALIGN_SHARD,
    vocoder_mode: str = DEFAULT_VOCODER_MODE,
    vocoder_strip_steps: int = DEFAULT_VOCODER_STRIP_STEPS,
    vocoder_strip_halo: int = DEFAULT_VOCODER_STRIP_HALO,
) -> dict[str, Any]:
    """Build `accel_bundle_manifest.json` matching `bundle.rs`, `config.rs`, and `manifest.rs`."""
    if not MODEL_FP_RE.match(model_fp):
        raise ValueError(f"model_fp must be 32 lowercase hex chars, got {model_fp!r}")
    resolved_dit_seq, seqs = _validate_manifest_dims(
        capacity=capacity,
        frames=frames,
        prompt_max=prompt_max,
        lyrics_max=lyrics_max,
        text_budget=text_budget,
        prefill=prefill,
        append_seqs=append_seqs,
        dit_seq=dit_seq,
    )
    align_meta = _validate_align_attn(
        capacity=capacity,
        align_prefix_cap=align_prefix_cap,
        align_lookahead_ms=align_lookahead_ms,
        align_blank_prob=align_blank_prob,
        align_shard=align_shard,
    )
    compute_units, voc_spec, warmup_models = _build_coreml_vocoder_and_warmup(
        vocoder_mode=vocoder_mode,
        vocoder_strip_steps=vocoder_strip_steps,
        vocoder_strip_halo=vocoder_strip_halo,
    )
    subgraphs = [
        sg for sg in (*BASE_LOGICAL_SUBGRAPHS, *DSPARK_LOGICAL_SUBGRAPHS)
        if include_head or sg != "head"
    ]
    dspark_obj: dict[str, Any] = {
        "block_size": DSPARK_BLOCK_SIZE,
        "verify_n": DSPARK_VERIFY_N,
        "layers": DSPARK_LAYERS,
        "kv_heads": DSPARK_KV_HEADS,
        "head_dim": DSPARK_HEAD_DIM,
        "width": DSPARK_WIDTH,
        "append_seq": 1,
        "append_seqs": seqs,
    }
    if markov_asset is not None:
        dspark_obj["markov_asset"] = validate_markov_asset_filename(markov_asset)
    ace_bundle: dict[str, Any] = {
        "varlen": True,
        "capacity": int(capacity),
        "frames": int(frames),
        "prompt_max": int(prompt_max),
        "lyrics_max": int(lyrics_max),
        "text_budget": int(text_budget),
        "dit_seq": int(resolved_dit_seq),
        "prefill": int(prefill),
        "dspark": dspark_obj,
    }
    if align_meta is not None:
        ace_bundle["align_attn"] = align_meta
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "backend_id": "coreml",
        "target_tag": "coreml:ane",
        "model_fp": model_fp,
        "quant": quant_label,
        "compute_units": compute_units,
        "coreml_vocoder_256": voc_spec,
        "coreml_warmup_models": warmup_models,
        "ace_bundle": ace_bundle,
        "subgraphs": subgraphs,
    }
    encoded = json.dumps(manifest, indent=2).encode("utf-8")
    if len(encoded) > MAX_BUNDLE_MANIFEST_BYTES:
        raise ValueError(f"Manifest exceeds {MAX_BUNDLE_MANIFEST_BYTES} bytes ({len(encoded)})")
    return manifest


def build_coreml_audits(
    *,
    capacity: int = DEFAULT_CAPACITY,
    frames: int = DEFAULT_FRAMES,
    prompt_max: int = DEFAULT_PROMPT_MAX,
    lyrics_max: int = DEFAULT_LYRICS_MAX,
    text_budget: int = DEFAULT_TEXT_BUDGET,
    dit_seq: int | None = None,
    prefill: int = DEFAULT_PREFILL,
    append_seqs: tuple[int, ...] | list[int] = DEFAULT_APPEND_SEQS,
    include_head: bool = True,
    source_sha256: str = ZERO_SHA256,
    align_prefix_cap: int | None = None,
    align_lookahead_ms: int = DEFAULT_ALIGN_LOOKAHEAD_MS,
    align_blank_prob: float = DEFAULT_ALIGN_BLANK_PROB,
    align_shard: str = DEFAULT_ALIGN_SHARD,
) -> dict[str, dict[str, Any]]:
    """Build all 20 logical `<id>.audit.json` dicts matching `voice-ace` and `bundle.rs`."""
    if len(source_sha256) != 64 or not all(c in "0123456789abcdef" for c in source_sha256):
        raise ValueError(f"source_sha256 must be 64 lowercase hex chars, got {source_sha256!r}")
    resolved_dit_seq, seqs = _validate_manifest_dims(
        capacity=capacity,
        frames=frames,
        prompt_max=prompt_max,
        lyrics_max=lyrics_max,
        text_budget=text_budget,
        prefill=prefill,
        append_seqs=append_seqs,
        dit_seq=dit_seq,
    )
    align_meta = _validate_align_attn(
        capacity=capacity,
        align_prefix_cap=align_prefix_cap,
        align_lookahead_ms=align_lookahead_ms,
        align_blank_prob=align_blank_prob,
        align_shard=align_shard,
    )
    dit_seq = resolved_dit_seq
    cw = lm_ctrl_width(capacity, max(prefill, 16))
    dcw = dspark_ctrl_width(capacity, DSPARK_BLOCK_SIZE)
    max_append = max(seqs)

    audits: dict[str, dict[str, Any]] = {}

    # Stage 1 text encoders (CPU-hosted in 16-slot layout, still require .audit.json).
    for sg_id, seq_max in (
        ("prompt0", prompt_max),
        ("prompt1", prompt_max),
        ("lyrics0", lyrics_max),
        ("lyrics1", lyrics_max),
    ):
        out_dim = DIT_HIDDEN_DIM if sg_id.endswith("1") else TEXT_DIM
        audits[sg_id] = {
            "subgraph": sg_id,
            "backend": "cpu_stages",
            "source_sha256": source_sha256,
            "inputs": {"x": [seq_max, TEXT_DIM]},
            "outputs": {"y": [seq_max, out_dim]},
        }

    # Stage 2 stateful LM shards (music0..5) with decode_1, prefill, and verify_8 specs.
    for i in range(6):
        sg_id = f"music{i}"
        v8_out: dict[str, list[int]] = {
            "hidden_out": [DSPARK_VERIFY_N, LM_WIDTH],
            "gdn_out": [DSPARK_GDN_ROWS, DSPARK_GDN_HEAD_DIM],
            "k_new": [2, DSPARK_VERIFY_N, DSPARK_HEAD_DIM],
            "v_new": [2, DSPARK_VERIFY_N, DSPARK_HEAD_DIM],
            "gdn_trace": [DSPARK_TRACE_ROWS, DSPARK_GDN_HEAD_DIM],
        }
        if i in DSPARK_TAP_SHARDS:
            v8_out["tap_out"] = [DSPARK_VERIFY_N, LM_WIDTH]
        dec_out: dict[str, list[int]] = {
            "hidden_out": [1, LM_WIDTH],
            "gdn_out": [DSPARK_GDN_ROWS, DSPARK_GDN_HEAD_DIM],
            "k_new": [2, 1, DSPARK_HEAD_DIM],
            "v_new": [2, 1, DSPARK_HEAD_DIM],
        }
        pf_out: dict[str, list[int]] = {
            "hidden_out": [prefill, LM_WIDTH],
            "gdn_out": [DSPARK_GDN_ROWS, DSPARK_GDN_HEAD_DIM],
            "k_new": [2, prefill, DSPARK_HEAD_DIM],
            "v_new": [2, prefill, DSPARK_HEAD_DIM],
        }
        if align_meta is not None and sg_id == align_meta["shard"]:
            pcap = align_meta["prefix_cap"]
            dec_out["align_attn"] = [1, pcap]
            pf_out["align_attn"] = [prefill, pcap]
            v8_out["align_attn"] = [DSPARK_VERIFY_N, pcap]
        audits[sg_id] = {
            "subgraph": sg_id,
            "backend": "coreml:ane",
            "source_sha256": source_sha256,
            "inputs": {
                "hidden_in": [1, LM_WIDTH],
                "ctrl_in": [1, cw],
                "gdn_in": [DSPARK_GDN_ROWS, DSPARK_GDN_HEAD_DIM],
                "k_in": [2, capacity, DSPARK_HEAD_DIM],
                "v_in": [2, capacity, DSPARK_HEAD_DIM],
            },
            "outputs": dec_out,
            "pf_inputs": {
                "hidden_in": [prefill, LM_WIDTH],
                "ctrl_in": [prefill, cw],
                "gdn_in": [DSPARK_GDN_ROWS, DSPARK_GDN_HEAD_DIM],
                "k_in": [2, capacity, DSPARK_HEAD_DIM],
                "v_in": [2, capacity, DSPARK_HEAD_DIM],
            },
            "pf_outputs": pf_out,
            "v8_inputs": {
                "hidden_in": [DSPARK_VERIFY_N, LM_WIDTH],
                "ctrl_in": [DSPARK_VERIFY_N, cw],
                "gdn_in": [DSPARK_GDN_ROWS, DSPARK_GDN_HEAD_DIM],
                "k_in": [2, capacity, DSPARK_HEAD_DIM],
                "v_in": [2, capacity, DSPARK_HEAD_DIM],
            },
            "v8_outputs": v8_out,
        }

    # Stage 2 auxiliary graphs (`write` CPU-hosted, `head` lazy ANE fallback, `head_raw` ANE).
    write_audit: dict[str, Any] = {
        "subgraph": "write",
        "backend": "cpu_stages",
        "source_sha256": source_sha256,
        "inputs": {"x": [1, LM_WIDTH]},
        "outputs": {"y": [1, LM_WIDTH]},
        "v8_inputs": {"x": [DSPARK_VERIFY_N, LM_WIDTH]},
        "v8_outputs": {"y": [DSPARK_VERIFY_N, LM_WIDTH]},
    }
    if prefill == 16:
        write_audit["pf_inputs"] = {"x": [prefill, LM_WIDTH]}
        write_audit["pf_outputs"] = {"y": [prefill, LM_WIDTH]}
    audits["write"] = write_audit
    audits["head"] = {
        "subgraph": "head",
        "backend": "coreml:ane",
        "source_sha256": source_sha256,
        "inputs": {"x": [1, LM_WIDTH]},
        "outputs": {"y": [1, LM_VOCAB]},
    }
    audits["head_raw"] = {
        "subgraph": "head_raw",
        "backend": "coreml:ane",
        "source_sha256": source_sha256,
        "inputs": {"x": [1, LM_WIDTH]},
        "outputs": {"y": [1, LM_VOCAB]},
        "v8_inputs": {"x": [DSPARK_VERIFY_N, LM_WIDTH]},
        "v8_outputs": {"y": [DSPARK_VERIFY_N, LM_VOCAB]},
    }

    # Stage 2 DSpark speculative drafter + append metadata.
    audits["dspark_draft"] = {
        "subgraph": "dspark_draft",
        "backend": "coreml:ane",
        "source_sha256": source_sha256,
        "inputs": {
            "hidden_in": [DSPARK_BLOCK_SIZE, DSPARK_WIDTH],
            "ctrl_in": [DSPARK_BLOCK_SIZE, dcw],
            "k_in": [DSPARK_LAYERS, DSPARK_KV_HEADS, capacity, DSPARK_HEAD_DIM],
            "v_in": [DSPARK_LAYERS, DSPARK_KV_HEADS, capacity, DSPARK_HEAD_DIM],
        },
        "outputs": {"hidden_out": [DSPARK_BLOCK_SIZE, DSPARK_WIDTH]},
        "append_inputs": {
            "taps_in": [1, DSPARK_TAP_TOTAL_DIM],
            "rope_in": [1, DSPARK_HEAD_DIM],
        },
        "append_outputs": {
            "k_new": [DSPARK_LAYERS, DSPARK_KV_HEADS, 1, DSPARK_HEAD_DIM],
            "v_new": [DSPARK_LAYERS, DSPARK_KV_HEADS, 1, DSPARK_HEAD_DIM],
        },
        "append_seqs": seqs,
        "max_append_seq": max_append,
    }

    # Stage 3 Flow/DiT helpers (CPU-hosted) and chained ANE shards (`dit0..2`).
    audits["front_cond"] = {
        "subgraph": "front_cond",
        "backend": "cpu_stages",
        "source_sha256": source_sha256,
        "inputs": {"x": [frames * VARLEN_AUDIO_ROW_MULT, LATENT_DIM]},
        "outputs": {"y": [frames, DIT_HIDDEN_DIM]},
    }
    audits["front_step"] = {
        "subgraph": "front_step",
        "backend": "cpu_stages",
        "source_sha256": source_sha256,
        "inputs": {"x": [frames + 2, LATENT_DIM]},
        "outputs": {"y": [frames + 1, DIT_HIDDEN_DIM]},
    }
    for sg_id in ("dit0", "dit1", "dit2"):
        audits[sg_id] = {
            "subgraph": sg_id,
            "backend": "coreml:ane",
            "source_sha256": source_sha256,
            "inputs": {"x": [dit_seq, DIT_HIDDEN_DIM], "valid_mask": [dit_seq, 1]},
            "outputs": {"y": [dit_seq, DIT_HIDDEN_DIM]},
        }
    audits["tail"] = {
        "subgraph": "tail",
        "backend": "cpu_stages",
        "source_sha256": source_sha256,
        "inputs": {"x": [dit_seq, DIT_HIDDEN_DIM], "valid_mask": [dit_seq, 1]},
        "outputs": {"y": [frames, LATENT_DIM]},
    }

    if not include_head:
        audits.pop("head", None)
    for sg_id, doc in audits.items():
        raw = json.dumps(doc, indent=2).encode("utf-8")
        if len(raw) > MAX_AUDIT_JSON_BYTES:
            raise ValueError(f"{sg_id}.audit.json exceeds {MAX_AUDIT_JSON_BYTES} bytes")
    return audits


def write_coreml_manifest_and_audits(
    out_dir: Path,
    *,
    model_fp: str,
    capacity: int = DEFAULT_CAPACITY,
    frames: int = DEFAULT_FRAMES,
    prompt_max: int = DEFAULT_PROMPT_MAX,
    lyrics_max: int = DEFAULT_LYRICS_MAX,
    text_budget: int = DEFAULT_TEXT_BUDGET,
    dit_seq: int | None = None,
    prefill: int = DEFAULT_PREFILL,
    append_seqs: tuple[int, ...] | list[int] = DEFAULT_APPEND_SEQS,
    markov_asset: str | None = DEFAULT_MARKOV_ASSET,
    include_head: bool = True,
    quant_label: str = "p3_16slot_lm_dspark_lut6_dit_int8_ane_voc256_cpu_stages_q4",
    source_sha256: str = ZERO_SHA256,
    align_prefix_cap: int | None = None,
    align_lookahead_ms: int = DEFAULT_ALIGN_LOOKAHEAD_MS,
    align_blank_prob: float = DEFAULT_ALIGN_BLANK_PROB,
    align_shard: str = DEFAULT_ALIGN_SHARD,
    vocoder_mode: str = DEFAULT_VOCODER_MODE,
    vocoder_strip_steps: int = DEFAULT_VOCODER_STRIP_STEPS,
    vocoder_strip_halo: int = DEFAULT_VOCODER_STRIP_HALO,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Write `accel_bundle_manifest.json` and logical `<id>.audit.json` files into `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = build_coreml_manifest(
        model_fp=model_fp,
        capacity=capacity,
        frames=frames,
        prompt_max=prompt_max,
        lyrics_max=lyrics_max,
        text_budget=text_budget,
        dit_seq=dit_seq,
        prefill=prefill,
        append_seqs=append_seqs,
        markov_asset=markov_asset,
        include_head=include_head,
        quant_label=quant_label,
        align_prefix_cap=align_prefix_cap,
        align_lookahead_ms=align_lookahead_ms,
        align_blank_prob=align_blank_prob,
        align_shard=align_shard,
        vocoder_mode=vocoder_mode,
        vocoder_strip_steps=vocoder_strip_steps,
        vocoder_strip_halo=vocoder_strip_halo,
    )
    audits = build_coreml_audits(
        capacity=capacity,
        frames=frames,
        prompt_max=prompt_max,
        lyrics_max=lyrics_max,
        text_budget=text_budget,
        dit_seq=dit_seq,
        prefill=prefill,
        append_seqs=append_seqs,
        include_head=include_head,
        source_sha256=source_sha256,
        align_prefix_cap=align_prefix_cap,
        align_lookahead_ms=align_lookahead_ms,
        align_blank_prob=align_blank_prob,
        align_shard=align_shard,
    )
    for sg_id, doc in audits.items():
        (out_dir / f"{sg_id}.audit.json").write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    (out_dir / "accel_bundle_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest, audits
