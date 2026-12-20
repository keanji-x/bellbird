"""Collect real activation ranges for ACE Music Flash W4A16/W8A16/W8A8 HTP export.

Uses the exact ONNX graph lowering on golden reference activations so every MatMul
and Conv2D input/output QDQ range is grounded in real data.
"""

import argparse
import concurrent.futures
import json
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
    tmp_path = tmp_dir / f"calib_{tower}_{start}.onnx"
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
        tmp_path = tmp_dir / f"calib_{tower}_{start}.onnx"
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


def calibrate(gguf_path: Path, ref_dir: Path, decoder_npz: Path, latent_f32: Path, out_json: Path, tmp_dir: Path):
    tmp_dir.mkdir(parents=True, exist_ok=True)
    ranges = {}

    tasks = []
    # DiT (6 groups x 4 layers)
    for start in range(0, 24, 4):
        arrs = [
            np.fromfile(ref_dir / f"dit.0.{start}", "<f4").reshape(279, 2048),
            np.fromfile(ref_dir / f"dit.15.{start}", "<f4").reshape(279, 2048),
        ]
        tasks.append((calibrate_shard_group, (gguf_path, "dit", 279, start, start + 4, arrs, tmp_dir, 128)))

    # LM (6 groups x 4 layers; core layers 8..15 get BOTH visits)
    lm_map = {
        0: ["lm.0"],
        4: ["lm.4"],
        8: ["lm.8", "lm.16"],
        12: ["lm.12", "lm.20"],
        16: ["lm.24"],
        20: ["lm.28"],
    }
    for start, fnames in lm_map.items():
        arrs = [np.fromfile(ref_dir / fn, "<f4").reshape(200, 2048) for fn in fnames]
        tasks.append((calibrate_shard_group, (gguf_path, "lm", 200, start, start + 4, arrs, tmp_dir, 128)))

    # Lyrics + Prompt
    tasks.append((calibrate_text, (gguf_path, ref_dir, "lyrics", 27, tmp_dir)))
    tasks.append((calibrate_text, (gguf_path, ref_dir, "prompt", 122, tmp_dir)))

    # Decoder
    if decoder_npz.is_file() and latent_f32.is_file():
        tasks.append((calibrate_decoder, (decoder_npz, latent_f32, tmp_dir)))

    with concurrent.futures.ProcessPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(fn, *args) for fn, args in tasks]
        for fut in concurrent.futures.as_completed(futs):
            label, local = fut.result()
            merge_ranges(ranges, local)
            print(f"[calib] {label} done (+{len(local)} -> total {len(ranges)})", flush=True)

    # Head & Loop Write
    weights = tensors(gguf_path)
    lm32 = np.fromfile(ref_dir / "lm.32", "<f4").reshape(200, 2048)
    t_norm = weights["lm/model.language_model.norm.weight"]
    w_norm = gguf.dequantize(t_norm.data, t_norm.tensor_type).astype(np.float32) + 1.0
    rms = np.sqrt(np.mean(lm32 * lm32, axis=-1, keepdims=True) + 1e-6)
    h_norm = (lm32 / rms) * w_norm
    head_w = weights["lm/model.language_model.embed_tokens.weight"].data[248077 : 248077 + 32768].astype(np.float32)
    logits = h_norm @ head_w.T
    update_range(ranges, "lm/model.language_model.head.in", h_norm, headroom=1.2)
    update_range(ranges, "lm/model.language_model.head.out", logits, headroom=1.2)

    lm8 = np.fromfile(ref_dir / "lm.8", "<f4").reshape(200, 2048)
    g_tmp = Graph(weights, "lm", 1)
    g_tmp.prefix = "loop/"
    wp = g_tmp.get("projection.weight")
    update_range(ranges, "loop/projection.in", lm8, headroom=1.2)
    update_range(ranges, "loop/projection.out", lm8 @ wp.T, headroom=1.2)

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
    a = p.parse_args()
    tmp_dir = a.tmp_dir if a.tmp_dir is not None else a.out_json.parent / "calib_tmp"
    calibrate(a.gguf, a.ref_dir, a.decoder_npz, a.latent_f32, a.out_json, tmp_dir)
