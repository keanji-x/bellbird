"""Build a fixed Mandarin conditioning fixture without generating any audio."""

import argparse
import json
from pathlib import Path

import numpy as np
from condition import export
from lm_graphs import tables
from tower import tensors


def prepare(model, dest, noise=None):
    ref = dest / "ref"
    graphs = dest / "graphs"
    ref.mkdir(parents=True, exist_ok=False)
    graphs.mkdir(exist_ok=True)
    w = tensors(model)
    tokens = json.loads(Path(__file__).with_name("window_tokens.json").read_text())
    for tag, count in [("lm", 200), ("prompt", 122), ("lyrics", 27)]:
        ids = np.array(tokens[tag], dtype="<i4")
        if ids.shape != (count,) or ids.min() < 0 or ids.max() >= 248077:
            raise ValueError("invalid text fixture")
        ids.tofile(ref / f"{tag}.ids")
        if tag != "lm":
            w[f"dit/{tag}_encoder.embed_tokens.weight"].data[ids].astype("<f4").tofile(
                ref / f"{tag}.emb"
            )
            np.zeros((count, 1024), "<f4").tofile(ref / f"{tag}.f32")
    tables(w, ref)
    w["dit/silence_latents"].data[:128].astype("<f4").tofile(ref / "source.f32")
    np.ones(128, "<i4").tofile(ref / "mask.i32")
    np.zeros(128, "<i4").tofile(ref / "music.i32")
    z = (
        np.fromfile(noise, "<f4")
        if noise
        else np.random.default_rng(42).standard_normal(128 * 128)
    )
    if z.size != 128 * 128 or not np.isfinite(z).all():
        raise ValueError("invalid initial noise")
    z.astype("<f4").tofile(ref / "in.0")
    export(model, ref, graphs)
    packed = np.fromfile(ref / "condition", "<f4").reshape(6058, 128)
    packed[-512:] = 0
    packed.tofile(ref / "condition")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gguf", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--noise", type=Path)
    args = parser.parse_args()
    prepare(args.gguf, args.output, args.noise)
