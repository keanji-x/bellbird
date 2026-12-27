#!/usr/bin/env python3
"""Pack the 8 pure-Rust CPU-hosted ACE stages into `cpu_stages.qtts`.

Covers the exact tensor contract enforced by
`crates/voice-apple-coreml/src/cpu_stages/weights.rs`:
  - 4 small linear helpers (`write`, `front_cond`, `front_step`, `tail`)
    stored with F16 weights + F32 bias/norm/scale (`step_target_proj.bias` forbidden)
  - 2 x 24L text encoder towers (`prompt0/1`, `lyrics0/1`) with configurable
    weight quantization (`q4_0_g32` [default], `q8_0_g32`, or `f16`)

Strongly pins BOTH the QTTS0001 header `model_fingerprint` (bytes 16..32) and
`metadata.model_config.model_fp` to the parent `ace_flash.qtts` fingerprint so
`CpuStagesStore::open_with_fingerprint` verifies identity fail-closed.

Pure Python + numpy + `qtts_packer` (zero `coremltools` or `torch` dependency).
"""

from __future__ import annotations

import argparse
import os
import re
import struct
import sys
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
_PACKER_DIR = str(REPO_ROOT / "tools" / "qtts-packer")
if _PACKER_DIR not in sys.path:
    sys.path.insert(0, _PACKER_DIR)

from qtts_packer.format import (  # noqa: E402
    QuantDType,
    TensorBlob,
    TensorModule,
    inspect_qtts_container,
    write_qtts_container,
)
from qtts_packer.header import QTTS_HEADER_LEN, read_qtts_header  # noqa: E402
from qtts_packer.quant import quantize_q4_0_g32, quantize_q8_0_g32  # noqa: E402

CPU_STAGES_FILENAME = "cpu_stages.qtts"
MODEL_FP_RE = re.compile(r"^[0-9a-f]{32}$")
VALID_TEXT_QUANTS = ("q4_0_g32", "q8_0_g32", "f16")

LM_WIDTH = 2048
DIT_HIDDEN_DIM = 2048
LATENT_DIM = 128
MUSIC_EMB_DIM = 512
FRONT_AUDIO_IN_DIM = DIT_HIDDEN_DIM * 4  # 8192
FRONT_TIME_DIM = LATENT_DIM * 2  # 256
MAX_Q4_K = 8192
SMALL_LINEAR_OUT_THRESHOLD = 128  # keep tiny projections (e.g. in_proj_a/b [16,1024]) in F16


@dataclass(frozen=True)
class TextTowerDims:
    """Dimensional contract matching `voice-apple-coreml::cpu_stages::TextTowerDims`."""

    hidden: int = 1024
    ffn: int = 3584
    out_dim: int = DIT_HIDDEN_DIM
    total_layers: int = 24
    gdn_heads: int = 16
    gdn_head_dim: int = 128
    q_heads: int = 8
    kv_heads: int = 2
    head_dim: int = 256


PROD_TEXT_DIMS = TextTowerDims()


def validate_model_fp_hex(model_fp_hex: str) -> bytes:
    """Validate and decode a 32-char lowercase hex `model_fp` into 16 bytes."""
    if not isinstance(model_fp_hex, str) or not MODEL_FP_RE.match(model_fp_hex):
        raise ValueError(f"model_fp must be 32 lowercase hex chars, got {model_fp_hex!r}")
    return bytes.fromhex(model_fp_hex)


def read_parent_qtts_model_fp(qtts_path: Path) -> str:
    """Read the 32-char lowercase hex `model_fp` from a parent `ace_flash.qtts` header."""
    if qtts_path.is_symlink() or not qtts_path.is_file():
        raise FileNotFoundError(f"Missing or symlinked parent .qtts: {qtts_path}")
    info = read_qtts_header(qtts_path, verify_crc=True)
    fp_hex = str(info["model_fp_hex"]).lower()
    validate_model_fp_hex(fp_hex)
    return fp_hex


def validate_parent_qtts(
    qtts_path: Path,
    *,
    capacity: int,
    frames: int,
    prompt_max: int,
    lyrics_max: int,
    text_budget: int,
    require_dspark_markov: bool = True,
) -> str:
    """Validate parent `ace_flash.qtts` arch, 5 dims, and optional embedded DSpark Markov blob.

    Returns the verified 32-char lowercase hex `model_fp`.
    Matches `crates/voice-ace/src/pipeline/streaming.rs` fail-fast check for
    `ace.dspark.markov_blob` when DSpark is enabled.
    """
    if qtts_path.is_symlink() or not qtts_path.is_file():
        raise FileNotFoundError(f"Missing or symlinked parent .qtts: {qtts_path}")
    rb = inspect_qtts_container(qtts_path)
    meta = rb.metadata
    if meta.get("model_arch") != "ace_music":
        raise ValueError(
            f"Parent .qtts model_arch must be 'ace_music', got {meta.get('model_arch')!r}"
        )
    cfg = meta.get("model_config") or {}
    if not isinstance(cfg, dict):
        raise ValueError("Parent .qtts metadata.model_config must be an object")
    expected_dims = {
        "capacity": capacity,
        "frames": frames,
        "prompt_max": prompt_max,
        "lyrics_max": lyrics_max,
        "text_budget": text_budget,
    }
    for key, want in expected_dims.items():
        got = cfg.get(key)
        if type(got) is not int or got != want:
            raise ValueError(
                f"Parent .qtts model_config[{key!r}]={got!r} disagrees with requested {key}={want!r}"
            )
    if require_dspark_markov and "ace.dspark.markov_blob" not in rb.tensors:
        raise ValueError(
            "Parent .qtts is missing required tensor 'ace.dspark.markov_blob' for DSpark mode"
        )
    fp_hex = rb.model_fingerprint.hex().lower()
    validate_model_fp_hex(fp_hex)
    return fp_hex


def _patch_qtts_header_fingerprint(path: Path, fp_bytes: bytes) -> None:
    """Rewrite QTTS0001 header bytes 16..32 to `fp_bytes` and update IEEE CRC32 (bytes 100..104)."""
    if len(fp_bytes) != 16:
        raise ValueError(f"Expected 16-byte fingerprint, got {len(fp_bytes)}")
    with path.open("r+b") as f:
        hdr = bytearray(f.read(QTTS_HEADER_LEN))
        if len(hdr) != QTTS_HEADER_LEN:
            raise ValueError(f"Truncated QTTS header in {path}")
        hdr[16:32] = fp_bytes
        crc = zlib.crc32(hdr[:100]) & 0xFFFFFFFF
        hdr[100:104] = struct.pack("<I", crc)
        f.seek(0)
        f.write(hdr)
        f.flush()
        os.fsync(f.fileno())


def _to_f32_array(raw: Any, name: str) -> np.ndarray:
    if hasattr(raw, "tensor_type"):
        import gguf  # deferred so unit tests with numpy arrays need no gguf package

        arr = gguf.dequantize(raw.data, raw.tensor_type).astype(np.float32, copy=False)
    else:
        arr = np.asarray(raw, dtype=np.float32)
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Non-finite values in tensor {name!r}")
    return arr


def _req_f32(weights: Mapping[str, Any], key: str, expected_shape: tuple[int, ...] | None = None) -> np.ndarray:
    if key not in weights:
        raise KeyError(f"Missing required weight tensor: {key!r}")
    arr = _to_f32_array(weights[key], key)
    if expected_shape is not None and arr.shape != expected_shape:
        raise ValueError(f"Tensor {key!r} expected shape {expected_shape}, got {arr.shape}")
    return arr


def _opt_f32(weights: Mapping[str, Any], key: str, expected_shape: tuple[int, ...]) -> np.ndarray | None:
    if key not in weights:
        return None
    arr = _to_f32_array(weights[key], key)
    if arr.shape != expected_shape:
        raise ValueError(f"Tensor {key!r} expected shape {expected_shape}, got {arr.shape}")
    return arr


def _f32_blob(name: str, arr: np.ndarray, module: TensorModule) -> TensorBlob:
    out = np.ascontiguousarray(arr, dtype=np.float32)
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{name}: non-finite F32 tensor")
    return TensorBlob(name, module, QuantDType.F32, 0, tuple(out.shape), out.tobytes())


def _f16_blob(name: str, arr: np.ndarray, module: TensorModule) -> TensorBlob:
    out = np.ascontiguousarray(arr, dtype=np.float16)
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{name}: FP16 conversion overflowed or produced non-finite value")
    return TensorBlob(name, module, QuantDType.F16, 0, tuple(out.shape), out.tobytes())


def _linear_weight_blob(
    name: str,
    arr_2d: np.ndarray,
    module: TensorModule,
    quant: str,
) -> TensorBlob:
    if arr_2d.ndim != 2:
        raise ValueError(f"{name}: expected 2D weight, got shape {arr_2d.shape}")
    n_out, k_in = arr_2d.shape
    if quant == "f16" or n_out < SMALL_LINEAR_OUT_THRESHOLD:
        return _f16_blob(name, arr_2d, module)
    if quant == "q8_0_g32":
        if k_in % 32 != 0:
            raise ValueError(f"{name}: Q8_0_G32 requires K divisible by 32, got K={k_in}")
        payload = quantize_q8_0_g32(arr_2d, group_size=32)
        return TensorBlob(name, module, QuantDType.Q8_0G32, 32, (n_out, k_in), payload)
    if quant == "q4_0_g32":
        if k_in > MAX_Q4_K:
            raise ValueError(f"{name}: Q4_0_G32 K={k_in} exceeds MAX_Q4_K={MAX_Q4_K}")
        if k_in % 32 != 0:
            raise ValueError(f"{name}: Q4_0_G32 requires K divisible by 32, got K={k_in}")
        payload = quantize_q4_0_g32(arr_2d, group_size=32)
        return TensorBlob(name, module, QuantDType.Q4_0G32, 32, (n_out, k_in), payload)
    raise ValueError(f"Unsupported quantization {quant!r}; expected one of {VALID_TEXT_QUANTS}")


def _append_linear(
    blobs: list[TensorBlob],
    weights: Mapping[str, Any],
    src_prefix: str,
    dst_prefix: str,
    out_dim: int,
    in_dim: int,
    module: TensorModule,
    quant: str,
    *,
    allow_bias: bool = True,
) -> None:
    w = _req_f32(weights, f"{src_prefix}.weight", (out_dim, in_dim))
    blobs.append(_linear_weight_blob(f"{dst_prefix}.weight", w, module, quant))
    bias_key = f"{src_prefix}.bias"
    if allow_bias:
        b = _opt_f32(weights, bias_key, (out_dim,))
        if b is not None:
            blobs.append(_f32_blob(f"{dst_prefix}.bias", b, module))
    elif bias_key in weights:
        raise ValueError(f"Forbidden bias tensor present for strictly linear projection: {bias_key!r}")


def _append_helper_blobs(blobs: list[TensorBlob], weights: Mapping[str, Any]) -> None:
    """Append the 4 small resident helper subgraphs (`write`, `front_cond`, `front_step`, `tail`)."""
    # write (TALKER)
    _append_linear(blobs, weights, "loop/projection", "cpu.write.projection", LM_WIDTH, LM_WIDTH, TensorModule.TALKER, "f16")
    raw_scale = _req_f32(weights, "loop/scale")
    if raw_scale.ndim == 0:
        scale = raw_scale.reshape(1)
    elif raw_scale.ndim == 1 and raw_scale.shape[0] in (1, LM_WIDTH):
        scale = raw_scale
    else:
        raise ValueError(f"loop/scale expected scalar, [1], or [{LM_WIDTH}], got {raw_scale.shape}")
    blobs.append(_f32_blob("cpu.write.scale", scale, TensorModule.TALKER))

    # front_cond (CODE_PREDICTOR)
    _append_linear(blobs, weights, "dit/model.src_proj", "cpu.front.src_proj", DIT_HIDDEN_DIM, LATENT_DIM, TensorModule.CODE_PREDICTOR, "f16")
    w_proj_in = _req_f32(weights, "dit/model.proj_in.weight", (DIT_HIDDEN_DIM, FRONT_AUDIO_IN_DIM))
    blobs.append(_linear_weight_blob("cpu.front.proj_in.weight", w_proj_in, TensorModule.CODE_PREDICTOR, "f16"))
    b_proj_in = _opt_f32(weights, "dit/model.proj_in.bias", (DIT_HIDDEN_DIM,))
    if b_proj_in is not None:
        blobs.append(_f32_blob("cpu.front.proj_in.bias", b_proj_in, TensorModule.CODE_PREDICTOR))
    _append_linear(
        blobs,
        weights,
        "dit/model.embeddings.ace_music_token_proj",
        "cpu.front.music_proj",
        DIT_HIDDEN_DIM,
        MUSIC_EMB_DIM,
        TensorModule.CODE_PREDICTOR,
        "f16",
    )
    t_bias = _opt_f32(weights, "dit/model.target_proj.bias", (DIT_HIDDEN_DIM,))
    if t_bias is not None:
        blobs.append(_f32_blob("cpu.front.target_proj.bias", t_bias, TensorModule.CODE_PREDICTOR))

    # front_step (CODE_PREDICTOR): pre-multiply proj_in[:, :2048] @ target_proj with NO bias!
    w_target = _req_f32(weights, "dit/model.target_proj.weight", (DIT_HIDDEN_DIM, LATENT_DIM))
    w_step = np.ascontiguousarray(w_proj_in[:, :DIT_HIDDEN_DIM] @ w_target, dtype=np.float32)
    blobs.append(_f16_blob("cpu.front.step_target_proj.weight", w_step, TensorModule.CODE_PREDICTOR))
    _append_linear(
        blobs, weights, "dit/model.t_embed.mlp.0", "cpu.front.t_embed.mlp.0", DIT_HIDDEN_DIM, FRONT_TIME_DIM, TensorModule.CODE_PREDICTOR, "f16"
    )
    _append_linear(
        blobs, weights, "dit/model.t_embed.mlp.2", "cpu.front.t_embed.mlp.2", DIT_HIDDEN_DIM, DIT_HIDDEN_DIM, TensorModule.CODE_PREDICTOR, "f16"
    )

    # tail (CODE_PREDICTOR)
    final_norm = _req_f32(weights, "dit/model.final_norm.weight", (DIT_HIDDEN_DIM,))
    blobs.append(_f32_blob("cpu.tail.final_norm.weight", final_norm, TensorModule.CODE_PREDICTOR))
    _append_linear(blobs, weights, "dit/model.proj_out", "cpu.tail.proj_out", DIT_HIDDEN_DIM, DIT_HIDDEN_DIM, TensorModule.CODE_PREDICTOR, "f16")
    _append_linear(blobs, weights, "dit/model.flow_head", "cpu.tail.flow_head", LATENT_DIM, DIT_HIDDEN_DIM, TensorModule.CODE_PREDICTOR, "f16")


def _append_text_tower_blobs(
    blobs: list[TensorBlob],
    weights: Mapping[str, Any],
    tower: str,
    text_quant: str,
    dims: TextTowerDims = PROD_TEXT_DIMS,
) -> None:
    """Append one 24L text encoder tower (`prompt` or `lyrics`).

    Note: `lyrics` layer 23 `down_proj` is intentionally NOT divided by 32 because
    pure-Rust `TextTowerSubgraph` executes norms, recurrences, and residuals in FP32.
    """
    mod = TensorModule.TEXT_EMBEDDING
    gdn_inner = dims.gdn_heads * dims.gdn_head_dim
    qkv_dim = gdn_inner * 3
    attn_q_dim = dims.q_heads * dims.head_dim * 2
    attn_inner = dims.q_heads * dims.head_dim
    kv_dim = dims.kv_heads * dims.head_dim

    for i in range(dims.total_layers):
        src = f"dit/{tower}_encoder.layers.{i}"
        dst = f"cpu.{tower}.layers.{i}"
        blobs.append(_f32_blob(f"{dst}.input_layernorm.weight", _req_f32(weights, f"{src}.input_layernorm.weight", (dims.hidden,)), mod))
        blobs.append(
            _f32_blob(f"{dst}.post_attention_layernorm.weight", _req_f32(weights, f"{src}.post_attention_layernorm.weight", (dims.hidden,)), mod)
        )
        if i % 4 == 3:
            _append_linear(blobs, weights, f"{src}.self_attn.q_proj", f"{dst}.self_attn.q_proj", attn_q_dim, dims.hidden, mod, text_quant)
            _append_linear(blobs, weights, f"{src}.self_attn.k_proj", f"{dst}.self_attn.k_proj", kv_dim, dims.hidden, mod, text_quant)
            _append_linear(blobs, weights, f"{src}.self_attn.v_proj", f"{dst}.self_attn.v_proj", kv_dim, dims.hidden, mod, text_quant)
            _append_linear(blobs, weights, f"{src}.self_attn.o_proj", f"{dst}.self_attn.o_proj", dims.hidden, attn_inner, mod, text_quant)
            blobs.append(_f32_blob(f"{dst}.self_attn.q_norm.weight", _req_f32(weights, f"{src}.self_attn.q_norm.weight", (dims.head_dim,)), mod))
            blobs.append(_f32_blob(f"{dst}.self_attn.k_norm.weight", _req_f32(weights, f"{src}.self_attn.k_norm.weight", (dims.head_dim,)), mod))
        else:
            _append_linear(blobs, weights, f"{src}.linear_attn.in_proj_qkv", f"{dst}.linear_attn.in_proj_qkv", qkv_dim, dims.hidden, mod, text_quant)
            _append_linear(blobs, weights, f"{src}.linear_attn.in_proj_b", f"{dst}.linear_attn.in_proj_b", dims.gdn_heads, dims.hidden, mod, text_quant)
            _append_linear(blobs, weights, f"{src}.linear_attn.in_proj_a", f"{dst}.linear_attn.in_proj_a", dims.gdn_heads, dims.hidden, mod, text_quant)
            _append_linear(blobs, weights, f"{src}.linear_attn.in_proj_z", f"{dst}.linear_attn.in_proj_z", gdn_inner, dims.hidden, mod, text_quant)
            _append_linear(blobs, weights, f"{src}.linear_attn.out_proj", f"{dst}.linear_attn.out_proj", dims.hidden, gdn_inner, mod, text_quant)
            conv_raw = _req_f32(weights, f"{src}.linear_attn.conv1d.weight")
            if conv_raw.size != qkv_dim * 4:
                raise ValueError(f"{src}.linear_attn.conv1d.weight expected {qkv_dim * 4} elems, got shape {conv_raw.shape}")
            conv_2d = conv_raw.reshape(qkv_dim, 4)
            blobs.append(_f32_blob(f"{dst}.linear_attn.conv1d.weight", conv_2d, mod))
            blobs.append(_f32_blob(f"{dst}.linear_attn.dt_bias", _req_f32(weights, f"{src}.linear_attn.dt_bias", (dims.gdn_heads,)), mod))
            blobs.append(_f32_blob(f"{dst}.linear_attn.A_log", _req_f32(weights, f"{src}.linear_attn.A_log", (dims.gdn_heads,)), mod))
            blobs.append(_f32_blob(f"{dst}.linear_attn.norm.weight", _req_f32(weights, f"{src}.linear_attn.norm.weight", (dims.gdn_head_dim,)), mod))

        _append_linear(blobs, weights, f"{src}.mlp.gate_proj", f"{dst}.mlp.gate_proj", dims.ffn, dims.hidden, mod, text_quant)
        _append_linear(blobs, weights, f"{src}.mlp.up_proj", f"{dst}.mlp.up_proj", dims.ffn, dims.hidden, mod, text_quant)
        _append_linear(blobs, weights, f"{src}.mlp.down_proj", f"{dst}.mlp.down_proj", dims.hidden, dims.ffn, mod, text_quant)

    blobs.append(_f32_blob(f"cpu.{tower}.norm.weight", _req_f32(weights, f"dit/{tower}_encoder.norm.weight", (dims.hidden,)), mod))
    proj_name = "prompt_proj" if tower == "prompt" else "lyric_proj"
    _append_linear(blobs, weights, f"dit/model.{proj_name}", f"cpu.{tower}.dit_proj", dims.out_dim, dims.hidden, mod, text_quant)


def pack_cpu_stages_from_weights(
    weights: Mapping[str, Any],
    out_path: Path,
    *,
    model_fp_hex: str,
    text_quant: str = "q4_0_g32",
    text_dims: TextTowerDims = PROD_TEXT_DIMS,
) -> tuple[bytes, int]:
    """Build `cpu_stages.qtts` from an in-memory weight mapping (pure numpy + qtts_packer).

    Returns `(model_fp_bytes, file_size_bytes)`.
    """
    if text_quant not in VALID_TEXT_QUANTS:
        raise ValueError(f"Invalid text_quant {text_quant!r}; expected one of {VALID_TEXT_QUANTS}")
    fp_bytes = validate_model_fp_hex(model_fp_hex)

    blobs: list[TensorBlob] = []
    _append_helper_blobs(blobs, weights)
    _append_text_tower_blobs(blobs, weights, "prompt", text_quant, text_dims)
    _append_text_tower_blobs(blobs, weights, "lyrics", text_quant, text_dims)

    # Final safety assertion: step_target_proj must NEVER carry a bias tensor.
    if any(b.name == "cpu.front.step_target_proj.bias" for b in blobs):
        raise ValueError("Internal error: cpu.front.step_target_proj.bias must not be emitted")

    metadata: dict[str, Any] = {
        "model_arch": "ace_music",
        "model_id": "ace_music_cpu_stages",
        "preset": "v1_16slot",
        "sample_rate": 48000,
        "frame_rate_hz": 25.0,
        "model_config": {
            "model_fp": model_fp_hex,
            "text_quant": text_quant,
            "helper_quant": "f16",
        },
    }
    write_qtts_container(out_path, metadata, blobs, vocab=None, prefix_kvs=[], flags=0)
    _patch_qtts_header_fingerprint(out_path, fp_bytes)
    return fp_bytes, out_path.stat().st_size


def pack_cpu_stages_from_gguf(
    gguf_path: Path,
    out_path: Path,
    *,
    model_fp_hex: str,
    text_quant: str = "q4_0_g32",
) -> tuple[bytes, int]:
    """Extract the 8 CPU-hosted ACE stages from a GGUF file and write `cpu_stages.qtts`."""
    npu_dir = str(REPO_ROOT / "tools" / "ace-flash" / "npu")
    if npu_dir not in sys.path:
        sys.path.insert(0, npu_dir)
    from extract import WeightsOnly  # deferred to keep module importable without gguf

    if gguf_path.is_symlink() or not gguf_path.is_file():
        raise FileNotFoundError(f"Missing or symlinked GGUF model: {gguf_path}")
    reader = WeightsOnly(gguf_path)
    weights = dict(zip(reader.fields["audiocpp.tensor_names"].contents(), reader.tensors, strict=True))
    return pack_cpu_stages_from_weights(
        weights, out_path, model_fp_hex=model_fp_hex, text_quant=text_quant
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gguf", type=Path, help="Source ACE Flash GGUF model")
    parser.add_argument("output", type=Path, help="Output cpu_stages.qtts path")
    parser.add_argument(
        "--model-fp",
        default=None,
        help="32-char lowercase hex model_fp from parent ace_flash.qtts",
    )
    parser.add_argument(
        "--qtts",
        type=Path,
        default=None,
        help="Parent ace_flash.qtts to read model_fp from automatically",
    )
    parser.add_argument(
        "--text-quant",
        choices=list(VALID_TEXT_QUANTS),
        default="q4_0_g32",
        help="Weight quantization for 24L prompt/lyrics text towers (default: q4_0_g32)",
    )
    args = parser.parse_args(argv)

    if args.model_fp is None and args.qtts is None:
        parser.error("Provide --model-fp <32-hex> or --qtts <ace_flash.qtts>")

    fp_hex = args.model_fp
    if args.qtts is not None:
        qtts_fp = read_parent_qtts_model_fp(args.qtts)
        if fp_hex is not None and fp_hex != qtts_fp:
            parser.error(f"--model-fp ({fp_hex}) disagrees with --qtts fingerprint ({qtts_fp})")
        fp_hex = qtts_fp
    assert fp_hex is not None

    fp, nbytes = pack_cpu_stages_from_gguf(
        args.gguf, args.output, model_fp_hex=fp_hex, text_quant=args.text_quant
    )
    print(f"Packed {args.output} ({nbytes / (1024 * 1024):.1f} MiB, text_quant={args.text_quant}) model_fp={fp.hex()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
