"""Build the denoiser's entry and exit projections and pack a conditioning window."""

import argparse
import json
from pathlib import Path

import numpy as np
from tower import Graph, tensors

LATENT_DIM = 128
TEXT_DIM = 1024
TEXT_ROW_BYTES = TEXT_DIM * 4  # 4096 bytes per FP32 text encoder token
HIDDEN_DIM = 2048
MUSIC_EMB_DIM = 512
TIME_ROWS = 2  # cos/sin positional embedding rows packed after latent frames
VARLEN_AUDIO_ROW_MULT = 37  # src(1) + mask_emb(16) + time_emb(16) + music_emb(4)

# Shared varlen bundle defaults & manifest bounds (cache_identity.h / voice-runtime manifest.rs).
DEFAULT_VARLEN_CAPACITY = 2048
DEFAULT_VARLEN_FRAMES = 768
DEFAULT_PROMPT_MAX = 256
DEFAULT_LYRICS_MAX = 384
DEFAULT_TEXT_BUDGET = 510
MIN_MANIFEST_CAPACITY = 64
MAX_MANIFEST_CAPACITY = 24576


def varlen_front_cond_rows(frames: int) -> int:
    """Return packed row count `[frames * 37, 128]` for varlen audio-only conditioning."""
    if frames <= 0:
        raise ValueError(f"frames must be > 0, got {frames}")
    return frames * VARLEN_AUDIO_ROW_MULT


def _save_front_step(weights: dict, directory: Path, frames: int, dit_seq: int) -> None:
    """Export strictly linear per-ODE-step delta graph `front_step.onnx`."""
    gs = Graph(weights, "dit", dit_seq, frames=frames)
    gs.prefix = "dit/model."
    x_in = gs.cut("x", 0, 0, frames)
    time_in = gs.op("Reshape", gs.cut("x", 0, frames, frames + TIME_ROWS), [1, TIME_ROWS * LATENT_DIM])
    w_t, w_p = gs.get("target_proj.weight"), gs.get("proj_in.weight")
    w_step = (w_p[:, : w_t.shape[0]] @ w_t).astype(np.float32)
    dx = gs.op("MatMul", x_in, gs.c(w_step.T, "step_target_proj.weight"))
    t_row = gs.project(gs.silu(gs.project(time_in, "t_embed.mlp.0")), "t_embed.mlp.2")
    gs.save(
        "x",
        gs.op("Concat", t_row, dx, axis=0),
        [frames + TIME_ROWS, LATENT_DIM],
        [1 + frames, HIDDEN_DIM],
        directory / "front_step.onnx",
    )


def _save_tail(
    weights: dict, directory: Path, frames: int, dit_seq: int, quant=None, calib=None, *, masked: bool = False
) -> None:
    """Export DiT exit projection `tail.onnx` slicing `[dit_seq - frames .. dit_seq)`."""
    prefix = dit_seq - frames
    gt = Graph(weights, "dit", dit_seq, frames=frames, quant=quant, calib=calib, masked=masked)
    gt.prefix = "dit/model."
    tail_out = gt.project(
        gt.project(gt.norm(gt.cut("x", 0, prefix, dit_seq), "final_norm"), "proj_out"),
        "flow_head",
    )
    if masked:
        # Zero padded audio rows so proj_out.bias / flow_head.bias never leak into output.
        tail_out = gt.op("Mul", tail_out, gt.cut("valid_mask", 0, prefix, dit_seq))
    gt.save("x", tail_out, [dit_seq, HIDDEN_DIM], [frames, LATENT_DIM], directory / "tail.onnx")


def _require_bytes(path: Path, expected: int, label: str) -> None:
    if not path.is_file():
        raise ValueError(f"Missing required condition file {label}: {path}")
    actual = path.stat().st_size
    if actual != expected:
        raise ValueError(f"Unexpected size for {label} ({path.name}): got {actual} bytes, expected {expected} bytes")


def _text_token_len(path: Path, label: str) -> int:
    if not path.is_file():
        raise ValueError(f"Missing required condition file {label}: {path}")
    size = path.stat().st_size
    if size <= 0 or size % TEXT_ROW_BYTES != 0:
        raise ValueError(f"{label} ({path.name}) must be a non-empty multiple of {TEXT_ROW_BYTES} bytes, got {size}")
    return size // TEXT_ROW_BYTES


def validate_condition_inputs(
    ref: Path, frames: int | None = None, *, require_in0: bool = True
) -> tuple[int, int, int, int]:
    """Validate conditioning files in `ref` and return `(prompt_len, lyrics_len, frames, dit_seq)`."""
    prompt_len = _text_token_len(ref / "prompt.f32", "prompt.f32")
    lyrics_len = _text_token_len(ref / "lyrics.f32", "lyrics.f32")
    if frames is None:
        mask_path = ref / "mask.i32"
        if not mask_path.is_file():
            raise ValueError(f"Cannot infer frames without mask.i32: {mask_path}")
        mask_bytes = mask_path.stat().st_size
        if mask_bytes <= 0 or mask_bytes % 4 != 0:
            raise ValueError(f"mask.i32 must be a non-empty multiple of 4 bytes, got {mask_bytes}")
        frames = mask_bytes // 4
    if frames <= 0:
        raise ValueError(f"frames must be > 0, got {frames}")
    f32_bytes, i32_bytes = frames * LATENT_DIM * 4, frames * 4
    if require_in0:
        _require_bytes(ref / "in.0", f32_bytes, "in.0")
    _require_bytes(ref / "source.f32", f32_bytes, "source.f32")
    _require_bytes(ref / "mask.i32", i32_bytes, "mask.i32")
    _require_bytes(ref / "music.i32", i32_bytes, "music.i32")
    return prompt_len, lyrics_len, frames, 2 + prompt_len + lyrics_len + frames


def _checked_ids(ids: np.ndarray, table_len: int, label: str) -> np.ndarray:
    arr = np.asarray(ids)
    if arr.size == 0:
        raise ValueError(f"{label} IDs must not be empty")
    lo, hi = int(arr.min()), int(arr.max())
    if lo < 0 or hi >= table_len:
        raise ValueError(f"{label} ID out of range [0, {table_len}): min={lo}, max={hi}")
    return arr


def _lookup(weights: dict, prefix: str, name: str, ids: np.ndarray) -> np.ndarray:
    table = weights[prefix + "embeddings." + name + ".weight"].data
    checked = _checked_ids(ids, table.shape[0], name)
    return table[checked].astype(np.float32)


def _load_f32(path: Path, label: str) -> np.ndarray:
    arr = np.fromfile(path, np.float32)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Non-finite value detected in {label} ({path.name})")
    return arr


def _build_front_body(g: Graph, weights: dict, ref: Path, frames: int, x_array: np.ndarray):
    g.prefix = "dit/model."
    op, parts = g.op, []

    def pack(array: np.ndarray, width: int) -> str:
        start = sum(a.size for a in parts) // LATENT_DIM
        flat = array.flatten()
        if flat.size % LATENT_DIM != 0 or flat.size % width != 0:
            raise ValueError(f"Cannot pack array of size {flat.size} with width {width}")
        parts.append(flat)
        return op("Reshape", g.cut("x", 0, start, start + flat.size // LATENT_DIM), [flat.size // width, width])

    x = pack(x_array, LATENT_DIM)
    time = pack(np.zeros(TIME_ROWS * LATENT_DIM, dtype=np.float32), TIME_ROWS * LATENT_DIM)
    prompt = pack(_load_f32(ref / "prompt.f32", "prompt.f32"), TEXT_DIM)
    lyrics = pack(_load_f32(ref / "lyrics.f32", "lyrics.f32"), TEXT_DIM)
    src = pack(_load_f32(ref / "source.f32", "source.f32"), LATENT_DIM)
    mask = pack(_lookup(weights, g.prefix, "mask_embed", np.fromfile(ref / "mask.i32", np.int32)), HIDDEN_DIM)
    ticks = np.arange(frames)
    mark = pack(_lookup(weights, g.prefix, "time_embed", np.where(ticks % 5 == 0, ticks // 5 + 1, 0)), HIDDEN_DIM)
    music = pack(_lookup(weights, g.prefix, "ace_music_token_embed", np.fromfile(ref / "music.i32", np.int32)), MUSIC_EMB_DIM)
    audio = op("Concat", g.project(x, "target_proj"), g.project(src, "src_proj"), mask, mark, axis=1)
    audio = op("Add", g.project(audio, "proj_in"), g.project(music, "embeddings.ace_music_token_proj"))
    return parts, time, prompt, lyrics, audio


def export(gguf, ref: Path, directory: Path, frames: int | None = None, quant=None, calib=None, out_ref: Path | None = None):
    """Export front.onnx and tail.onnx for dynamic `dit_seq = 2 + prompt_len + lyrics_len + frames`."""
    _p, _l, frames, dit_seq = validate_condition_inputs(ref, frames, require_in0=True)
    prefix = dit_seq - frames
    weights = tensors(gguf)

    g = Graph(weights, "dit", dit_seq, frames=frames, quant=quant, calib=calib)
    parts, time, prompt, lyrics, audio = _build_front_body(
        g, weights, ref, frames, _load_f32(ref / "in.0", "in.0")
    )
    t = g.project(g.silu(g.project(time, "t_embed.mlp.0")), "t_embed.mlp.2")
    out = g.op(
        "Concat",
        g.project(prompt, "prompt_proj"),
        g.project(lyrics, "lyric_proj"),
        g.get("vocal_ref_encoder.null_token").reshape(1, HIDDEN_DIM),
        t,
        audio,
        axis=0,
    )
    packed = np.concatenate(parts).astype("<f4").reshape(-1, LATENT_DIM)
    args = np.exp(-np.log(10000.0) * np.arange(LATENT_DIM) / float(LATENT_DIM))
    packed[frames : frames + TIME_ROWS] = [np.cos(args), np.sin(args)]
    ref_out = out_ref or ref
    ref_out.mkdir(parents=True, exist_ok=True)
    packed.tofile(ref_out / "condition")
    g.save("x", out, list(packed.shape), [dit_seq, HIDDEN_DIM], directory / "front.onnx")
    _save_tail(weights, directory, frames, dit_seq, quant=quant, calib=calib)


def export_split_front(gguf, ref: Path, directory: Path, frames: int | None = None):
    """Export front_cond (once/window) and front_step (per-ODE-step linear delta)."""
    _p, _l, frames, dit_seq = validate_condition_inputs(ref, frames, require_in0=False)
    weights = tensors(gguf)

    g = Graph(weights, "dit", dit_seq, frames=frames)
    parts, _time, prompt, lyrics, audio = _build_front_body(
        g, weights, ref, frames, np.zeros((frames, LATENT_DIM), dtype=np.float32)
    )
    out_cond = g.op(
        "Concat",
        g.project(prompt, "prompt_proj"),
        g.project(lyrics, "lyric_proj"),
        g.get("vocal_ref_encoder.null_token").reshape(1, HIDDEN_DIM),
        np.zeros((1, HIDDEN_DIM), dtype=np.float32),
        audio,
        axis=0,
    )
    packed_rows = sum(a.size for a in parts) // LATENT_DIM
    g.save("x", out_cond, [packed_rows, LATENT_DIM], [dit_seq, HIDDEN_DIM], directory / "front_cond.onnx")
    _save_front_step(weights, directory, frames, dit_seq)


def export_varlen_audio_front(
    gguf_or_weights,
    directory: Path,
    *,
    frames: int,
    dit_seq: int,
    quant=None,
    calib=None,
) -> None:
    """Export audio-only `front_cond.onnx`, linear `front_step.onnx`, and `tail.onnx` for varlen DiT."""
    if frames <= 0:
        raise ValueError(f"frames must be > 0, got {frames}")
    text_budget = dit_seq - 2 - frames
    if text_budget <= 0:
        raise ValueError(f"text_budget = dit_seq ({dit_seq}) - 2 - frames ({frames}) must be > 0")
    weights = gguf_or_weights if isinstance(gguf_or_weights, dict) else tensors(gguf_or_weights)
    packed_rows = varlen_front_cond_rows(frames)

    g = Graph(weights, "dit", dit_seq, frames=frames, quant=quant, calib=calib)
    g.prefix = "dit/model."
    cursor = 0

    def take(rows: int, width: int) -> str:
        nonlocal cursor
        lo, hi = cursor, cursor + rows
        cursor = hi
        return g.op("Reshape", g.cut("x", 0, lo, hi), [frames, width])

    src = take(frames, LATENT_DIM)
    mask = take(frames * 16, HIDDEN_DIM)
    mark = take(frames * 16, HIDDEN_DIM)
    music = take(frames * 4, MUSIC_EMB_DIM)
    assert cursor == packed_rows

    # Preserve target_proj.bias (if present) once here; front_step is strictly linear in x.
    t_bias_key = g.prefix + "target_proj.bias"
    t_bias = g.get("target_proj.bias") if t_bias_key in weights else np.zeros((HIDDEN_DIM,), dtype=np.float32)
    t_bias_rows = np.broadcast_to(t_bias.reshape(1, HIDDEN_DIM), (frames, HIDDEN_DIM)).copy()
    audio = g.op("Concat", g.c(t_bias_rows, "target_proj.bias_rows"), g.project(src, "src_proj"), mask, mark, axis=1)
    audio_base = g.op("Add", g.project(audio, "proj_in"), g.project(music, "embeddings.ace_music_token_proj"))
    g.save("x", audio_base, [packed_rows, LATENT_DIM], [frames, HIDDEN_DIM], directory / "front_cond.onnx")

    _save_front_step(weights, directory, frames, dit_seq)
    _save_tail(weights, directory, frames, dit_seq, quant=quant, calib=calib, masked=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("gguf", type=Path)
    p.add_argument("ref", type=Path)
    p.add_argument("directory", type=Path)
    p.add_argument("--frames", type=int, default=None, help="Audio frame count (inferred from mask.i32 if omitted)")
    p.add_argument("--quant", choices=["w4a16", "w8a16", "w8a8"], default=None)
    p.add_argument("--calib", type=Path, default=None)
    a = p.parse_args()
    export(a.gguf, a.ref, a.directory, frames=a.frames, quant=a.quant, calib=json.loads(a.calib.read_text()) if a.calib else None)
