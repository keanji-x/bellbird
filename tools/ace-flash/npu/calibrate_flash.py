"""Collect real activation ranges for ACE Music Flash W4A16/W8A16/W8A8 HTP export.

Uses the exact ONNX graph lowering on golden reference activations so every MatMul
and Conv2D input/output QDQ range is grounded in real data.
"""

import argparse
import concurrent.futures
import json
import os
from pathlib import Path

import gguf
import numpy as np
import onnx
import onnxruntime as ort
from tower import Graph, tensors

LATENT_DIM, TEXT_DIM, HIDDEN_DIM = 128, 1024, 2048
MUSIC_OFFSET, MUSIC_VOCAB = 248077, 32768


def update_range(ranges, key, arr, headroom=1.15):
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Non-finite activation detected for {key}")
    lo = min(float(np.min(arr)), 0.0) * headroom
    hi = max(float(np.max(arr)), 0.0) * headroom
    if hi - lo < 1e-4:
        lo, hi = -1.0, 1.0
    if key in ranges:
        ranges[key] = [min(ranges[key][0], lo), max(ranges[key][1], hi)]
    else:
        ranges[key] = [lo, hi]


def merge_ranges(dst, src):
    for k, (lo, hi) in src.items():
        dst[k] = [min(dst[k][0], lo), max(dst[k][1], hi)] if k in dst else [lo, hi]


def _checked_rows(path: Path, width: int, label: str) -> int:
    if not path.is_file():
        raise ValueError(f"Missing calibration input {label}: {path}")
    row_bytes, size = width * 4, path.stat().st_size
    if size <= 0 or size % row_bytes != 0:
        raise ValueError(f"{label} ({path.name}) must be a non-empty multiple of {row_bytes} bytes, got {size}")
    return size // row_bytes


def infer_frames(ref_dir: Path, frames: int | None = None) -> int:
    """Resolve DiT audio frame count from explicit flag or `ref_dir/mask.i32`."""
    if frames is not None:
        if frames <= 0:
            raise ValueError(f"frames must be > 0, got {frames}")
        return frames
    mask_path = ref_dir / "mask.i32"
    if not mask_path.is_file():
        raise ValueError(f"Pass --frames explicitly when {mask_path} is absent")
    size = mask_path.stat().st_size
    if size <= 0 or size % 4 != 0:
        raise ValueError(f"mask.i32 must be a non-empty multiple of 4 bytes, got {size}")
    return size // 4


def _run_layer_block(weights, tower, n, start, end, arrs, tmp_path, local_ranges, *, frames=128, threads=6, headroom=1.15):
    g = Graph(weights, tower, n, frames=frames, record_io=True)
    cur = "x"
    for i in range(start, end):
        cur = g.layer(cur, i)
    keys = list(g.recorded.keys())
    g.save("x", cur, [n, g.width], [n, g.width], tmp_path)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    sess = ort.InferenceSession(str(tmp_path), opts, providers=["CPUExecutionProvider"])
    try:
        last_out = None
        for arr in arrs:
            outs = sess.run(None, {"x": arr.astype(np.float32, copy=False)})
            last_out = outs[0]
            for key, val in zip(keys, outs[1:], strict=True):
                update_range(local_ranges, key, val, headroom=headroom)
        return last_out
    finally:
        tmp_path.unlink(missing_ok=True)


def calibrate_shard_group(gguf_path, tower, n, start, end, arrs, tmp_dir, frames):
    local_ranges = {}
    tmp_path = tmp_dir / f"calib_{tower}_{n}_{start}_{os.getpid()}.onnx"
    _run_layer_block(tensors(gguf_path), tower, n, start, end, arrs, tmp_path, local_ranges, frames=frames)
    return f"{tower} L{start}..L{end-1}", local_ranges


def calibrate_text(gguf_path, ref_dir, tower, n, tmp_dir):
    weights = tensors(gguf_path)
    x = np.fromfile(ref_dir / f"{tower}.emb", "<f4").reshape(n, TEXT_DIM)
    local_ranges = {}
    for start in range(0, 24, 8):
        tmp_path = tmp_dir / f"calib_{tower}_{n}_{start}_{os.getpid()}.onnx"
        x = _run_layer_block(weights, tower, n, start, start + 8, [x], tmp_path, local_ranges)
    return tower, local_ranges


def calibrate_decoder(weights_npz: Path, latent_f32: Path, tmp_dir: Path):
    try:
        from export_decoder import DecoderGraph
    except ImportError as exc:
        raise RuntimeError(
            "export_decoder module is not available yet (PR 4). Omit --decoder-npz to skip decoder calibration."
        ) from exc
    frames = _checked_rows(latent_f32, LATENT_DIM, "latent_f32")
    with np.load(weights_npz, allow_pickle=False) as w:
        g = DecoderGraph(w, record_io=True)
        model, keys = g.build(frames), list(g.recorded.keys())
    tmp_path = tmp_dir / f"calib_decoder_{frames}_{os.getpid()}.onnx"
    onnx.save(model, tmp_path)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 16
    sess = ort.InferenceSession(str(tmp_path), opts, providers=["CPUExecutionProvider"])
    try:
        outs = sess.run(None, {"latent": np.fromfile(latent_f32, "<f4").reshape(frames, LATENT_DIM)})
    finally:
        tmp_path.unlink(missing_ok=True)
    local_ranges = {}
    for key, val in zip(keys, outs[1:], strict=True):
        update_range(local_ranges, key, val, headroom=1.10)
    return f"decoder ({frames}f)", local_ranges


def ortho_inject_np(state: np.ndarray, update: np.ndarray, decay: np.ndarray) -> np.ndarray:
    """Exact FP32 orthogonal loop injection matching lm_graphs.py / music.rs."""
    s = state * decay[None, :]
    scale = np.maximum(np.max(np.abs(update), axis=1, keepdims=True), 0.01)
    u_s = update / scale
    num = np.sum(s.astype(np.float64) * u_s.astype(np.float64), axis=1, keepdims=True)
    den = np.sum(u_s.astype(np.float64) * u_s.astype(np.float64), axis=1, keepdims=True)
    eps = 0.001 / scale.astype(np.float64)
    return (s - u_s * (num / (den + eps * eps)).astype(np.float32)) + update


def _load_checked_music_ids(path: Path, vocab_size: int, limit: int = 64) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"Music IDs file not found: {path}")
    ids = np.array([int(t) for t in path.read_text().split() if t.strip()][:limit], dtype=np.int64)
    if ids.size == 0:
        raise ValueError(f"Music IDs file is empty: {path}")
    lo, hi = int(ids.min()), int(ids.max())
    if lo < 0 or hi >= vocab_size:
        raise ValueError(f"Music ID out of range [0, {vocab_size}): min={lo}, max={hi}")
    return ids


def calibrate_lm_chained(gguf_path: Path, ref_dir: Path, tmp_dir: Path, music_ids_path: Path | None = None):
    """Calibrate all 24 LM layers + write + head via a true chained FP32 forward pass (depth=1 & 2)."""
    prefix_rows = _checked_rows(ref_dir / "lm.prefix", HIDDEN_DIM, "lm.prefix")
    weights = tensors(gguf_path)
    x_in = np.fromfile(ref_dir / "lm.prefix", "<f4").reshape(prefix_rows, HIDDEN_DIM)
    head_w = weights["lm/model.language_model.embed_tokens.weight"].data[
        MUSIC_OFFSET : MUSIC_OFFSET + MUSIC_VOCAB
    ].astype(np.float32)
    if music_ids_path is not None:
        ids = _load_checked_music_ids(music_ids_path, head_w.shape[0])
        x_in = np.concatenate([x_in, head_w[ids]], axis=0)

    n = x_in.shape[0]
    g_tmp = Graph(weights, "lm", 1)
    g_tmp.prefix = "loop/"
    wp, ws, decay, full_init = g_tmp.get("projection.weight"), g_tmp.get("scale"), g_tmp.get("decay"), g_tmp.get("initial_state")
    if n > full_init.shape[0]:
        raise ValueError(f"Chained LM calibration length {n} exceeds loop/initial_state rows ({full_init.shape[0]})")
    loop_init = full_init[:n]

    local_ranges = {}

    def run_4l(start: int, arr: np.ndarray, tag: str) -> np.ndarray:
        tmp_path = tmp_dir / f"calib_lm_{tag}_{start}_{os.getpid()}.onnx"
        return _run_layer_block(weights, "lm", arr.shape[0], start, start + 4, [arr], tmp_path, local_ranges, threads=8, headroom=1.20)

    # Exact 32-layer depth=2 execution: 0..7 -> write+inject -> (8..15) x2 -> 16..23 (plus depth=1 branch).
    h = run_4l(4, run_4l(0, x_in, "p0"), "p0")
    update_range(local_ranges, "loop/projection.in", h, headroom=1.20)
    w_proj = h @ wp.T
    update_range(local_ranges, "loop/projection.out", w_proj, headroom=1.20)
    write_val = w_proj * ws

    h1 = run_4l(12, run_4l(8, ortho_inject_np(loop_init, write_val, decay), "p1"), "p1")
    h_d1 = run_4l(20, run_4l(16, h1, "d1"), "d1")
    h2 = run_4l(20, run_4l(16, run_4l(12, run_4l(8, ortho_inject_np(h1, write_val, decay), "p2"), "p2"), "p2"), "p2")

    t_norm = weights["lm/model.language_model.norm.weight"]
    w_norm = gguf.dequantize(t_norm.data, t_norm.tensor_type).astype(np.float32) + 1.0
    for final_h in (h_d1, h2):
        h_norm = (final_h / np.sqrt(np.mean(final_h * final_h, axis=-1, keepdims=True) + 1e-6)) * w_norm
        update_range(local_ranges, "lm/model.language_model.head.in", h_norm, headroom=1.20)
        update_range(local_ranges, "lm/model.language_model.head.out", h_norm @ head_w.T, headroom=1.20)
    return f"lm chained (n={n})", local_ranges


def _queue_dit_groups(tasks, gguf_path: Path, ref_dir: Path, tmp_dir: Path, frames: int) -> None:
    for start in range(0, 24, 4):
        n_dit = _checked_rows(ref_dir / f"dit.0.{start}", HIDDEN_DIM, f"dit.0.{start}")
        if frames > n_dit:
            raise ValueError(f"DiT frames ({frames}) exceeds calibrated sequence length ({n_dit}) in {ref_dir}")
        arrs = [np.fromfile(ref_dir / f"dit.0.{start}", "<f4").reshape(n_dit, HIDDEN_DIM)]
        step15 = ref_dir / f"dit.15.{start}"
        if step15.is_file():
            n15 = _checked_rows(step15, HIDDEN_DIM, f"dit.15.{start}")
            if n15 != n_dit:
                raise ValueError(f"dit.15.{start} rows ({n15}) != dit.0.{start} rows ({n_dit})")
            arrs.append(np.fromfile(step15, "<f4").reshape(n_dit, HIDDEN_DIM))
        tasks.append((calibrate_shard_group, (gguf_path, "dit", n_dit, start, start + 4, arrs, tmp_dir, frames)))


def calibrate(
    gguf_path: Path, ref_dir: Path, out_json: Path, tmp_dir: Path, *,
    frames: int | None = None, decoder_npz: Path | None = None, latent_f32: Path | None = None,
    extra_dit_ref: Path | None = None, extra_dit_frames: int | None = None,
    music_ids_path: Path | None = None, workers: int = 8,
):
    tmp_dir.mkdir(parents=True, exist_ok=True)
    ranges, tasks = {}, []
    _queue_dit_groups(tasks, gguf_path, ref_dir, tmp_dir, infer_frames(ref_dir, frames))
    if extra_dit_ref is not None and (extra_dit_ref / "dit.0.0").is_file():
        _queue_dit_groups(tasks, gguf_path, extra_dit_ref, tmp_dir, infer_frames(extra_dit_ref, extra_dit_frames))
    tasks.append((calibrate_lm_chained, (gguf_path, ref_dir, tmp_dir, music_ids_path)))
    if extra_dit_ref is not None and (extra_dit_ref / "lm.prefix").is_file():
        tasks.append((calibrate_lm_chained, (gguf_path, extra_dit_ref, tmp_dir, music_ids_path)))
    for tower in ("lyrics", "prompt"):
        n_tok = _checked_rows(ref_dir / f"{tower}.emb", TEXT_DIM, f"{tower}.emb")
        tasks.append((calibrate_text, (gguf_path, ref_dir, tower, n_tok, tmp_dir)))
    if decoder_npz is not None:
        if latent_f32 is None:
            raise ValueError("--latent-f32 is required when --decoder-npz is specified")
        if not decoder_npz.is_file():
            raise FileNotFoundError(f"Decoder weights not found: {decoder_npz}")
        if not latent_f32.is_file():
            raise FileNotFoundError(f"Decoder latent file not found: {latent_f32}")
        tasks.append((calibrate_decoder, (decoder_npz, latent_f32, tmp_dir)))

    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        for fut in concurrent.futures.as_completed([pool.submit(fn, *args) for fn, args in tasks]):
            label, local = fut.result()
            merge_ranges(ranges, local)
            print(f"[calib] {label} done (+{len(local)} -> total {len(ranges)})", flush=True)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(ranges, indent=2, sort_keys=True) + "\n")
    print(f"[calib] Wrote {len(ranges)} ranges to {out_json}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("gguf", type=Path)
    p.add_argument("ref_dir", type=Path)
    p.add_argument("out_json", type=Path)
    p.add_argument("--frames", type=int, default=None, help="Primary DiT frames (inferred from mask.i32 if omitted)")
    p.add_argument("--decoder-npz", type=Path, default=None, help="Optional decoder weights.npz (requires PR 4 export_decoder)")
    p.add_argument("--latent-f32", type=Path, default=None, help="Latent FP32 file for optional decoder calibration")
    p.add_argument("--tmp-dir", type=Path, default=None)
    p.add_argument("--extra-dit-ref", type=Path, default=None)
    p.add_argument("--extra-dit-frames", type=int, default=None)
    p.add_argument("--music-ids", type=Path, default=None)
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    calibrate(
        a.gguf, a.ref_dir, a.out_json, a.tmp_dir or (a.out_json.parent / "calib_tmp"),
        frames=a.frames, decoder_npz=a.decoder_npz, latent_f32=a.latent_f32,
        extra_dit_ref=a.extra_dit_ref, extra_dit_frames=a.extra_dit_frames,
        music_ids_path=a.music_ids, workers=a.workers,
    )
