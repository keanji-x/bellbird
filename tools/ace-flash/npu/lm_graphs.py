"""Causal auxiliary graphs (write, inject, head, head_raw) for the ACE Flash LM."""

import argparse
from pathlib import Path

import numpy as np
from tower import Graph, tensors

N = 328
DEFAULT_PREFIX = 200
FIRST = 248077


def export(weights, tag, path, rows=N, quant=None, calib=None):
    g = Graph(weights, "lm", rows, quant=quant, calib=calib)
    src = x = "x"
    op = g.op
    dims = [rows, 2048]
    out_shape = dims
    if tag == "write":
        g.prefix = "loop/"
        x = op("Mul", g.project(x, "projection"), g.get("scale"))
    elif tag == "inject":
        g.prefix = "loop/"
        dims = [2 * rows, 2048]
        state = op("Mul", g.cut(x, 0, 0, rows), g.get("decay"))
        update = g.cut(x, 0, rows, 2 * rows)
        # Compute the orthogonal loop injection with a shared scale for
        # both vectors to keep FP16 dot products in range.
        scale = op(
            "Max", op("ReduceMax", op("Abs", update), axes=[1], keepdims=1), 0.01
        )
        scaled = op("Div", update, scale)
        num = op("ReduceSum", op("Mul", state, scaled), [1], keepdims=1)
        den = op("ReduceSum", op("Mul", scaled, scaled), [1], keepdims=1)
        eps = op("Div", 0.001, scale)
        scale_factor = op("Div", num, op("Add", den, op("Mul", eps, eps)))
        x = op("Add", op("Sub", state, op("Mul", scaled, scale_factor)), update)
    elif tag == "head":
        g.prefix = "lm/model.language_model."
        dims = [1, 2048]
        out_shape = [1, 32768]
        x = g.norm(x, "norm")
        rows_w = weights[g.prefix + "embed_tokens.weight"].data[FIRST : FIRST + 32768].astype(np.float32)
        x = g._quant_linear(x, rows_w, g.prefix + "head")
    elif tag == "head_raw":
        g.prefix = "lm/model.language_model."
        dims = [rows, 2048]
        out_shape = [rows, 32768]
        rows_w = weights[g.prefix + "embed_tokens.weight"].data[FIRST : FIRST + 32768].astype(np.float32)
        x = g._quant_linear(x, rows_w, g.prefix + "head")
    else:
        raise ValueError(tag)
    g.save(src, x, dims, out_shape, path)


def tables(weights, ref, prefix_len=DEFAULT_PREFIX, capacity=N):
    g = Graph(weights, "lm", capacity)
    init_state = g.get("loop/initial_state")
    if not (0 < prefix_len <= capacity <= init_state.shape[0]):
        raise ValueError(f"Expected 0 < prefix_len ({prefix_len}) <= capacity ({capacity}) <= {init_state.shape[0]}")
    m = weights["lm/model.language_model.embed_tokens.weight"].data
    ids = np.fromfile(ref / "lm.ids", "<i4")
    if ids.shape != (prefix_len,) or ids.min() < 0 or ids.max() >= len(m):
        raise ValueError(f"Unexpected LM prefix (expected shape ({prefix_len},), got {ids.shape})")
    m[ids].astype("<f4").tofile(ref / "lm.prefix")
    m[FIRST : FIRST + 32768].astype("<f4").tofile(ref / "music_emb")
    weights["dit/model.embeddings.ace_music_token_embed.weight"].data.astype("<f4").tofile(ref / "dit_emb")
    init_state[:capacity].astype("<f4").tofile(ref / "loop_initial")
    g.get("loop/decay").astype("<f4").tofile(ref / "loop_decay")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--prefix-len", type=int, default=DEFAULT_PREFIX)
    p.add_argument("--capacity", type=int, default=N)
    args = p.parse_args()
    weights = tensors(args.model)
    tables(weights, args.output / "ref", prefix_len=args.prefix_len, capacity=args.capacity)
    for tag in ("write", "inject", "head"):
        export(weights, tag, args.output / "onnx" / (tag + ".onnx"), rows=args.capacity)
