"""Export and parallel-compile the optimized V79 ACE Music Flash bundle (W4A16/W8A8, O3, Chunked GDN)."""

import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from cache_graph import build as build_lm_shard
from condition import export as export_cond
from export_decoder import DecoderGraph
from lm_graphs import export as export_lm_aux
from tower import Graph, tensors

PY = sys.executable
HERE = Path(__file__).resolve().parent


def export_all_onnx(gguf_path: Path, ref_dir: Path, decoder_npz: Path, calib_path: Path, onnx_dir: Path, dit_quant: str, dec_quant: str):
    onnx_dir.mkdir(parents=True, exist_ok=True)
    calib = json.loads(calib_path.read_text())
    weights = tensors(gguf_path)

    # Also export loop_decay into ref_dir if missing
    g_tmp = Graph(weights, "lm", 1)
    g_tmp.get("loop/decay").astype("<f4").tofile(ref_dir / "loop_decay")

    # 1. Text encoders: 2 x 12L lossless FP16 each (~0.15s total on V79; avoids W4A16 prompt clipping)
    for tower, n in [("lyrics", 27), ("prompt", 122)]:
        for idx, (s, e) in enumerate([(0, 12), (12, 24)]):
            out = onnx_dir / f"{tower}{idx}.onnx"
            if not out.exists():
                g = Graph(weights, tower, n, quant=None)
                x = "x"
                for i in range(s, e):
                    x = g.layer(x, i)
                if e == 24:
                    g.prefix = f"dit/{tower}_encoder."
                    x = g.norm(x, "norm", gain=1 / 32.0 if tower == "lyrics" else 1.0)
                g.save("x", x, [n, 1024], [n, 1024], out)
                print(f"[export] {out.name} ({out.stat().st_size/1e6:.1f} MB)", flush=True)

    # 2. Music LM: 6 x 4L W4A16 plugin-resident stateful (FP16 GDN/KV + Delta-Only KV;
    #    zero VTCM spill on V79; n=1 + n=16 weight-shared pairs), write (n=1 + n=16), head W8A16.
    for idx in range(6):
        name = f"music{idx}"
        for n, suf in [(1, ""), (16, ".pf16")]:
            out = onnx_dir / f"{name}{suf}.onnx"
            if not out.exists():
                build_lm_shard(weights, name, out, n=n, capacity=328, layers=4, quant="w4a16", calib=calib, stateful=True)
                print(f"[export] {out.name} ({out.stat().st_size/1e6:.1f} MB)", flush=True)
    for n, suf in [(1, ""), (16, ".pf16")]:
        out = onnx_dir / f"write{suf}.onnx"
        if not out.exists():
            export_lm_aux(weights, "write", out, rows=n, quant="w4a16", calib=calib)
            print(f"[export] {out.name} ({out.stat().st_size/1e6:.1f} MB)", flush=True)
    head_out = onnx_dir / "head.onnx"
    if not head_out.exists():
        export_lm_aux(weights, "head", head_out, rows=1, quant="w8a16", calib=calib)
        print(f"[export] {head_out.name} ({head_out.stat().st_size/1e6:.1f} MB)", flush=True)

    # 3. DiT: front + 3 x 8L Chunked GDN + tail
    if not (onnx_dir / "front.onnx").exists() or not (onnx_dir / "tail.onnx").exists():
        export_cond(gguf_path, ref_dir, onnx_dir, frames=128)
        print(f"[export] front.onnx + tail.onnx", flush=True)
    for idx, (s, e) in enumerate([(0, 8), (8, 16), (16, 24)]):
        out = onnx_dir / f"dit{idx}.onnx"
        if not out.exists():
            g = Graph(weights, "dit", 279, frames=128, quant=dit_quant, calib=calib, chunk_size=64)
            x = "x"
            for i in range(s, e):
                x = g.layer(x, i)
            g.save("x", x, [279, 2048], [279, 2048], out)
            print(f"[export] {out.name} ({out.stat().st_size/1e6:.1f} MB, quant={dit_quant})", flush=True)

    # 4. Split-stereo Decoder: dec_pre (B=1) + dec_side (B=1)
    with np.load(decoder_npz, allow_pickle=False) as dw:
        for part, fname in [("pre", "dec_pre.onnx"), ("side", "dec_side.onnx")]:
            out = onnx_dir / fname
            if not out.exists():
                dg = DecoderGraph(dw, quant=dec_quant, calib=calib)
                m = dg.build_pre(128) if part == "pre" else dg.build_side(128)
                import onnx
                onnx.save(m, out)
                print(f"[export] {out.name} ({out.stat().st_size/1e6:.1f} MB, quant={dec_quant})", flush=True)


def compile_one(tag: str, onnx_dir: Path, out_dir: Path, opt_mode: str, pair_pf16: bool, env: dict):
    dst = out_dir / tag
    if (dst / "audit.json").is_file():
        return tag, 0.0, "cached"
    cmd = [PY, str(HERE / "compile_v79.py"), str(onnx_dir / f"{tag}.onnx"), str(dst), "--opt-mode", opt_mode]
    if pair_pf16:
        cmd += ["--pair-pf16", str(onnx_dir / f"{tag}.pf16.onnx")]
    t0 = time.time()
    log_path = out_dir / f"{tag}.compile.log"
    with log_path.open("w") as lf:
        p = subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
    dt = time.time() - t0
    if p.returncode != 0:
        tail = log_path.read_text(errors="ignore")[-1500:]
        raise RuntimeError(f"Compile failed for {tag} (rc={p.returncode}):\n{tail}")
    audit = json.loads((dst / "audit.json").read_text())
    return tag, dt, f"{audit['bytes']/1e6:.1f} MB"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("gguf", type=Path)
    p.add_argument("ref_dir", type=Path)
    p.add_argument("calib", type=Path)
    p.add_argument("out_root", type=Path)
    p.add_argument("--decoder-npz", type=Path, default=Path("target/ace-flash/npu/weights.npz"))
    p.add_argument("--dit-quant", choices=["w4a16", "w8a16", "w8a8"], default="w4a16")
    p.add_argument("--dec-quant", choices=["w8a8", "w8a16", "mixed_w8", "mixed_b7u16"], default="mixed_b7u16")
    p.add_argument("--opt-mode", default="3", choices=["1", "2", "3"])
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--only", nargs="*", default=None)
    a = p.parse_args()

    onnx_dir = a.out_root / "onnx"
    compiled_dir = a.out_root / "compiled"
    compiled_dir.mkdir(parents=True, exist_ok=True)

    export_all_onnx(a.gguf, a.ref_dir, a.decoder_npz, a.calib, onnx_dir, a.dit_quant, a.dec_quant)

    import onnxruntime_qnn as oq
    qnn_lib_dir = str(Path(oq.__file__).resolve().parent)
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{qnn_lib_dir}:{env.get('LD_LIBRARY_PATH', '')}"

    jobs = [
        ("lyrics0", False), ("lyrics1", False),
        ("prompt0", False), ("prompt1", False),
        ("music0", True), ("music1", True), ("music2", True),
        ("music3", True), ("music4", True), ("music5", True),
        ("write", True), ("head", False),
        ("front", False), ("dit0", False), ("dit1", False), ("dit2", False), ("tail", False),
        ("dec_pre", False), ("dec_side", False),
    ]
    if a.only:
        only_set = set(a.only)
        jobs = [j for j in jobs if j[0] in only_set]

    t_all = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
        futs = {pool.submit(compile_one, tag, onnx_dir, compiled_dir, a.opt_mode, pair, env): tag for tag, pair in jobs}
        for fut in concurrent.futures.as_completed(futs):
            tag, dt, info = fut.result()
            print(f"[compile] {tag:10s} OK in {dt:5.1f}s ({info})", flush=True)
    print(f"[done] All {len(jobs)} graphs compiled in {time.time() - t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
