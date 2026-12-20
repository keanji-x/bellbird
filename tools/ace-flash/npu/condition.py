"""Build the denoiser's entry and exit projections and pack the fixed test window."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from tower import Graph, tensors


def export(gguf, ref, directory, frames=128, quant=None, calib=None):
    weights = tensors(gguf)
    g = Graph(weights, "dit", 279, quant=quant, calib=calib)
    g.prefix = "dit/model."
    prefix = 2 + sum(
        (ref / (name + ".f32")).stat().st_size // 4096 for name in ("prompt", "lyrics")
    )
    hidden = 2048
    op = g.op
    parts = []

    def pack(array, width):
        start = sum(x.size for x in parts) // 128
        parts.append(array.flatten())
        return op(
            "Reshape",
            g.cut("x", 0, start, start + array.size // 128),
            [array.size // width, width],
        )

    def load(name, dtype=np.float32):
        return np.fromfile(ref / name, dtype)

    def lookup(name, ids):
        t = weights[g.prefix + "embeddings." + name + ".weight"]
        return t.data[ids].astype(np.float32)

    x = pack(load("in.0"), 128)
    time = pack(np.zeros(256, dtype=np.float32), 256)
    prompt = pack(load("prompt.f32"), 1024)
    lyrics = pack(load("lyrics.f32"), 1024)
    src = pack(load("source.f32"), 128)
    mask = pack(lookup("mask_embed", load("mask.i32", np.int32)), hidden)
    ticks = np.arange(frames)
    mark = pack(
        lookup("time_embed", np.where(ticks % 5 == 0, ticks // 5 + 1, 0)), hidden
    )
    music = pack(lookup("ace_music_token_embed", load("music.i32", np.int32)), 512)
    audio = op(
        "Concat",
        g.project(x, "target_proj"),
        g.project(src, "src_proj"),
        mask,
        mark,
        axis=1,
    )
    audio = op(
        "Add",
        g.project(audio, "proj_in"),
        g.project(music, "embeddings.ace_music_token_proj"),
    )
    t = g.project(g.silu(g.project(time, "t_embed.mlp.0")), "t_embed.mlp.2")
    out = op(
        "Concat",
        g.project(prompt, "prompt_proj"),
        g.project(lyrics, "lyric_proj"),
        g.get("vocal_ref_encoder.null_token").reshape(1, hidden),
        t,
        audio,
        axis=0,
    )
    packed = np.concatenate(parts).astype("<f4").reshape(-1, 128)
    args = np.exp(-np.log(10000.0) * np.arange(128) / 128.0)
    packed[frames : frames + 2] = [np.cos(args), np.sin(args)]
    packed.tofile(ref / "condition")
    g.save(
        "x",
        out,
        list(packed.shape),
        [prefix + frames, hidden],
        directory / "front.onnx",
    )
    g = Graph(weights, "dit", 279, quant=quant, calib=calib)
    g.prefix = "dit/model."
    out = g.project(
        g.project(
            g.norm(g.cut("x", 0, prefix, prefix + frames), "final_norm"), "proj_out"
        ),
        "flow_head",
    )
    g.save("x", out, [prefix + frames, hidden], [frames, 128], directory / "tail.onnx")


def export_split_front(gguf, ref, directory, frames=128):
    """Export front_cond (once/window) and front_step (tiny per-ODE-step delta).

    Mathematically identical to `front.onnx`:
      front(x, t, cond) == front_cond(cond) + [0; t_embed(t); x @ W_target^T @ W_proj_in_0^T]
    where `front_cond` evaluates with x=0 (absorbing target_proj.bias and proj_in.bias) and
    `front_step` applies the pre-multiplied 128->2048 linear delta + 2-layer t_embed MLP.
    """
    weights = tensors(gguf)
    prefix = 2 + sum(
        (ref / (name + ".f32")).stat().st_size // 4096 for name in ("prompt", "lyrics")
    )
    hidden = 2048

    # 1. front_cond: same packed input layout as front.onnx (with x=0, time=0), outputs [279, 2048]
    g = Graph(weights, "dit", 279)
    g.prefix = "dit/model."
    op = g.op
    parts = []

    def pack(array, width):
        start = sum(a.size for a in parts) // 128
        parts.append(array.flatten())
        return op(
            "Reshape",
            g.cut("x", 0, start, start + array.size // 128),
            [array.size // width, width],
        )

    def load(name, dtype=np.float32):
        return np.fromfile(ref / name, dtype)

    def lookup(name, ids):
        t = weights[g.prefix + "embeddings." + name + ".weight"]
        return t.data[ids].astype(np.float32)

    x_zero = pack(np.zeros((frames, 128), dtype=np.float32), 128)
    _time_unused = pack(np.zeros(256, dtype=np.float32), 256)
    prompt = pack(load("prompt.f32"), 1024)
    lyrics = pack(load("lyrics.f32"), 1024)
    src = pack(load("source.f32"), 128)
    mask = pack(lookup("mask_embed", load("mask.i32", np.int32)), hidden)
    ticks = np.arange(frames)
    mark = pack(
        lookup("time_embed", np.where(ticks % 5 == 0, ticks // 5 + 1, 0)), hidden
    )
    music = pack(lookup("ace_music_token_embed", load("music.i32", np.int32)), 512)
    audio_static = op(
        "Concat",
        g.project(x_zero, "target_proj"),
        g.project(src, "src_proj"),
        mask,
        mark,
        axis=1,
    )
    audio_static = op(
        "Add",
        g.project(audio_static, "proj_in"),
        g.project(music, "embeddings.ace_music_token_proj"),
    )
    out_cond = op(
        "Concat",
        g.project(prompt, "prompt_proj"),
        g.project(lyrics, "lyric_proj"),
        g.get("vocal_ref_encoder.null_token").reshape(1, hidden),
        np.zeros((1, hidden), dtype=np.float32),
        audio_static,
        axis=0,
    )
    packed_rows = sum(a.size for a in parts) // 128
    g.save("x", out_cond, [packed_rows, 128], [prefix + frames, hidden], directory / "front_cond.onnx")

    # 2. front_step: input [frames + 2, 128] = [x (128x128); time (2x128)], output [1 + frames, 2048] = [t_row; dx]
    gs = Graph(weights, "dit", 279)
    gs.prefix = "dit/model."
    x_in = gs.cut("x", 0, 0, frames)
    time_in = gs.op("Reshape", gs.cut("x", 0, frames, frames + 2), [1, 256])
    w_t = gs.get("target_proj.weight")  # [d_t, 128]
    w_p = gs.get("proj_in.weight")      # [2048, d_t + ...]
    w_step = (w_p[:, : w_t.shape[0]] @ w_t).astype(np.float32)  # [2048, 128]
    dx = gs.op("MatMul", x_in, gs.c(w_step.T, "step_target_proj.weight"))
    t_row = gs.project(gs.silu(gs.project(time_in, "t_embed.mlp.0")), "t_embed.mlp.2")
    out_step = gs.op("Concat", t_row, dx, axis=0)
    gs.save("x", out_step, [frames + 2, 128], [1 + frames, hidden], directory / "front_step.onnx")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("gguf", type=Path)
    p.add_argument("ref", type=Path)
    p.add_argument("directory", type=Path)
    p.add_argument("--frames", type=int, default=128)
    p.add_argument("--quant", choices=["w4a16", "w8a16", "w8a8"], default=None)
    p.add_argument("--calib", type=Path, default=None)
    a = p.parse_args()
    calib = json.loads(a.calib.read_text()) if a.calib else None
    export(a.gguf, a.ref, a.directory, frames=a.frames, quant=a.quant, calib=calib)
