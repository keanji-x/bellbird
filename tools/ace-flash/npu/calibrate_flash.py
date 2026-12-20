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
from export_decoder import DecoderGraph
from tower import Graph, tensors


def update_range(ranges, key, arr, headroom=1.15):
    lo = float(np.min(arr))
    hi = float(np.max(arr))
    lo = min(lo, 0.0) * headroom
    hi = max(hi, 0.0) * headroom
    if hi - lo < 1e-4:
        lo, hi = -1.0, 1.0
    if key in ranges:
        ranges[key] = [min(ranges[key][0], lo), max(ranges[key][1], hi)]
    else:
        ranges[key] = [lo, hi]


def merge_ranges(dst, src):
    for k, (lo, hi) in src.items():
        if k in dst:
            dst[k] = [min(dst[k][0], lo), max(dst[k][1], hi)]
        else:
            dst[k] = [lo, hi]


def calibrate_shard_group(gguf_path, tower, n, start, end, arrs, tmp_dir, frames=128):
    weights = tensors(gguf_path)
    g = Graph(weights, tower, n, frames=frames, record_io=True)
    x = "x"
    for i in range(start, end):
        x = g.layer(x, i)
    keys = list(g.recorded.keys())
    tmp_path = tmp_dir / f"calib_{tower}_{n}_{start}_{os.getpid()}.onnx"
    g.save("x", x, [n, g.width], [n, g.width], tmp_path)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 6
    sess = ort.InferenceSession(str(tmp_path), opts, providers=["CPUExecutionProvider"])
    local_ranges = {}
    for arr in arrs:
        outs = sess.run(None, {"x": arr.astype(np.float32, copy=False)})
        for key, val in zip(keys, outs[1:], strict=True):
            update_range(local_ranges, key, val)
    tmp_path.unlink(missing_ok=True)
    return f"{tower} L{start}..L{end-1}", local_ranges


def calibrate_text(gguf_path, ref_dir, tower, n, tmp_dir):
    weights = tensors(gguf_path)
    x = np.fromfile(ref_dir / f"{tower}.emb", "<f4").reshape(n, 1024)
    local_ranges = {}
    for start in range(0, 24, 8):
        g = Graph(weights, tower, n, record_io=True)
        cur = "x"
        for i in range(start, start + 8):
            cur = g.layer(cur, i)
        keys = list(g.recorded.keys())
        tmp_path = tmp_dir / f"calib_{tower}_{n}_{start}_{os.getpid()}.onnx"
        g.save("x", cur, [n, 1024], [n, 1024], tmp_path)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 6
        sess = ort.InferenceSession(str(tmp_path), opts, providers=["CPUExecutionProvider"])
        outs = sess.run(None, {"x": x.astype(np.float32, copy=False)})
        x = outs[0]
        for key, val in zip(keys, outs[1:], strict=True):
            update_range(local_ranges, key, val)
        tmp_path.unlink(missing_ok=True)
    return tower, local_ranges


def calibrate_decoder(weights_npz: Path, latent_f32: Path, tmp_dir: Path):
    with np.load(weights_npz, allow_pickle=False) as w:
        g = DecoderGraph(w, record_io=True)
        model = g.build(128)
        keys = list(g.recorded.keys())
    tmp_path = tmp_dir / "calib_decoder.onnx"
    onnx.save(model, tmp_path)
    lat = np.fromfile(latent_f32, "<f4").reshape(128, 128)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 16
    sess = ort.InferenceSession(str(tmp_path), opts, providers=["CPUExecutionProvider"])
    outs = sess.run(None, {"latent": lat})
    local_ranges = {}
    for key, val in zip(keys, outs[1:], strict=True):
        update_range(local_ranges, key, val, headroom=1.10)
    tmp_path.unlink(missing_ok=True)
    return "decoder", local_ranges


def ortho_inject_np(state: np.ndarray, update: np.ndarray, decay: np.ndarray) -> np.ndarray:
    """Exact FP32 orthogonal loop injection matching lm_graphs.py / music.rs."""
    s = state * decay[None, :]
    scale = np.maximum(np.max(np.abs(update), axis=1, keepdims=True), 0.01)
    u_s = update / scale
    num = np.sum(s.astype(np.float64) * u_s.astype(np.float64), axis=1, keepdims=True)
    den = np.sum(u_s.astype(np.float64) * u_s.astype(np.float64), axis=1, keepdims=True)
    eps = 0.001 / scale.astype(np.float64)
    factor = (num / (den + eps * eps)).astype(np.float32)
    return (s - u_s * factor) + update


def calibrate_lm_chained(gguf_path: Path, ref_dir: Path, tmp_dir: Path, music_ids_path: Path | None = None):
    """Calibrate all 24 LM layers + write + head via a true chained FP32 forward pass.

    Feeds real `lm.prefix` (plus real music tokens when available) from layer 0 through
    both recurrent loop passes (with exact `write` + `ortho_inject`), avoiding any stale
    or pre-injection dump misalignment.
    """
    weights = tensors(gguf_path)
    prefix = np.fromfile(ref_dir / "lm.prefix", "<f4").reshape(-1, 2048)
    seqs = [prefix]
    if music_ids_path is not None and music_ids_path.is_file():
        ids = [int(t) for t in music_ids_path.read_text().split() if t.strip()][:64]
        if ids:
            emb = weights["lm/model.language_model.embed_tokens.weight"].data[248077 : 248077 + 32768].astype(np.float32)
            seqs.append(np.concatenate([prefix, emb[ids]], axis=0))

    # Calibrate on the longest sequence (covers both prefix and generated music tokens).
    x_in = seqs[-1]
    n = x_in.shape[0]
    g_tmp = Graph(weights, "lm", 1)
    g_tmp.prefix = "loop/"
    wp = g_tmp.get("projection.weight")
    ws = g_tmp.get("scale")
    decay = g_tmp.get("decay")
    loop_init = g_tmp.get("initial_state")[:n]

    local_ranges = {}
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 8

    def run_4l(start: int, arr: np.ndarray, tag: str) -> np.ndarray:
        g = Graph(weights, "lm", arr.shape[0], record_io=True)
        h = "x"
        for i in range(start, start + 4):
            h = g.layer(h, i)
        keys = list(g.recorded.keys())
        tmp_path = tmp_dir / f"calib_lm_{tag}_{start}_{os.getpid()}.onnx"
        g.save("x", h, [arr.shape[0], 2048], [arr.shape[0], 2048], tmp_path)
        sess = ort.InferenceSession(str(tmp_path), opts, providers=["CPUExecutionProvider"])
        outs = sess.run(None, {"x": arr.astype(np.float32, copy=False)})
        for key, val in zip(keys, outs[1:], strict=True):
            update_range(local_ranges, key, val, headroom=1.20)
        tmp_path.unlink(missing_ok=True)
        return outs[0]

    # Exact 32-layer depth=2 execution: 0..3 -> 4..7 -> write+inject -> 8..11 -> 12..15 -> inject -> 8..11 -> 12..15 -> 16..19 -> 20..23
    h = run_4l(0, x_in, "p0")
    h = run_4l(4, h, "p0")
    update_range(local_ranges, "loop/projection.in", h, headroom=1.20)
    w_proj = h @ wp.T
    update_range(local_ranges, "loop/projection.out", w_proj, headroom=1.20)
    write_val = w_proj * ws

    # Loop pass 1
    h1 = ortho_inject_np(loop_init, write_val, decay)
    h1 = run_4l(8, h1, "p1")
    h1 = run_4l(12, h1, "p1")
    # Also record depth=1 path into layers 16..23 directly from pass 1!
    h_d1 = run_4l(16, h1, "d1")
    h_d1 = run_4l(20, h_d1, "d1")

    # Loop pass 2
    h2 = ortho_inject_np(h1, write_val, decay)
    h2 = run_4l(8, h2, "p2")
    h2 = run_4l(12, h2, "p2")
    h2 = run_4l(16, h2, "p2")
    h2 = run_4l(20, h2, "p2")

    # Head calibration across both depth=1 and depth=2 final hidden states
    t_norm = weights["lm/model.language_model.norm.weight"]
    w_norm = gguf.dequantize(t_norm.data, t_norm.tensor_type).astype(np.float32) + 1.0
    head_w = weights["lm/model.language_model.embed_tokens.weight"].data[248077 : 248077 + 32768].astype(np.float32)
    for final_h in (h_d1, h2):
        rms = np.sqrt(np.mean(final_h * final_h, axis=-1, keepdims=True) + 1e-6)
        h_norm = (final_h / rms) * w_norm
        logits = h_norm @ head_w.T
        update_range(local_ranges, "lm/model.language_model.head.in", h_norm, headroom=1.20)
        update_range(local_ranges, "lm/model.language_model.head.out", logits, headroom=1.20)

    return f"lm chained (n={n})", local_ranges


def calibrate(
    gguf_path: Path,
    ref_dir: Path,
    decoder_npz: Path,
    latent_f32: Path,
    out_json: Path,
    tmp_dir: Path,
    extra_dit_ref: Path | None = None,
    extra_dit_frames: int = 768,
    music_ids_path: Path | None = None,
):
    tmp_dir.mkdir(parents=True, exist_ok=True)
    ranges = {}

    tasks = []
    # DiT (6 groups x 4 layers) on primary ref_dir
    for start in range(0, 24, 4):
        arrs = [
            np.fromfile(ref_dir / f"dit.0.{start}", "<f4").reshape(-1, 2048),
        ]
        if (ref_dir / f"dit.15.{start}").is_file():
            arrs.append(np.fromfile(ref_dir / f"dit.15.{start}", "<f4").reshape(-1, 2048))
        n_dit = arrs[0].shape[0]
        tasks.append((calibrate_shard_group, (gguf_path, "dit", n_dit, start, start + 4, arrs, tmp_dir, 128)))

    # Optional long-window DiT calibration (e.g. 30.72s 768f seq=1008)
    if extra_dit_ref is not None and (extra_dit_ref / "dit.0.0").is_file():
        for start in range(0, 24, 4):
            arrs = [np.fromfile(extra_dit_ref / f"dit.0.{start}", "<f4").reshape(-1, 2048)]
            if (extra_dit_ref / f"dit.15.{start}").is_file():
                arrs.append(np.fromfile(extra_dit_ref / f"dit.15.{start}", "<f4").reshape(-1, 2048))
            n_dit = arrs[0].shape[0]
            tasks.append((calibrate_shard_group, (gguf_path, "dit", n_dit, start, start + 4, arrs, tmp_dir, extra_dit_frames)))

    # Chained exact LM calibration (layers 0..23 + write + head, both depth=1 & depth=2, prefix + music tokens)
    tasks.append((calibrate_lm_chained, (gguf_path, ref_dir, tmp_dir, music_ids_path)))
    if extra_dit_ref is not None and (extra_dit_ref / "lm.prefix").is_file():
        tasks.append((calibrate_lm_chained, (gguf_path, extra_dit_ref, tmp_dir, music_ids_path)))

    # Lyrics + Prompt
    ly_n = (ref_dir / "lyrics.emb").stat().st_size // 4096
    pr_n = (ref_dir / "prompt.emb").stat().st_size // 4096
    tasks.append((calibrate_text, (gguf_path, ref_dir, "lyrics", ly_n, tmp_dir)))
    tasks.append((calibrate_text, (gguf_path, ref_dir, "prompt", pr_n, tmp_dir)))

    # Decoder
    if decoder_npz.is_file() and latent_f32.is_file():
        tasks.append((calibrate_decoder, (decoder_npz, latent_f32, tmp_dir)))

    with concurrent.futures.ProcessPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(fn, *args) for fn, args in tasks]
        for fut in concurrent.futures.as_completed(futs):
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
    p.add_argument("--decoder-npz", type=Path, default=Path("target/ace-flash/npu/weights.npz"))
    p.add_argument("--latent-f32", type=Path, default=Path("target/bird-flash/latent.out"))
    p.add_argument("--tmp-dir", type=Path, default=None)
    p.add_argument("--extra-dit-ref", type=Path, default=None)
    p.add_argument("--extra-dit-frames", type=int, default=768)
    p.add_argument("--music-ids", type=Path, default=None)
    a = p.parse_args()
    tmp_dir = a.tmp_dir if a.tmp_dir is not None else a.out_json.parent / "calib_tmp"
    calibrate(
        a.gguf,
        a.ref_dir,
        a.decoder_npz,
        a.latent_f32,
        a.out_json,
        tmp_dir,
        extra_dit_ref=a.extra_dit_ref,
        extra_dit_frames=a.extra_dit_frames,
        music_ids_path=a.music_ids,
    )
