"""Compile one static ACE graph with Bellbird's strict offline HTP pipeline."""

import argparse
import hashlib
import json
import sys
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path

import onnx

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "qnn-locdit-export"))
import compile_htp_offline as htp


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graph", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--opt-mode", default="3", choices=["1", "2", "3"])
    parser.add_argument("--pair-pf16", type=Path, default=None,
                        help="Optional prefill sibling ONNX (e.g. lm0.pf16.onnx) to weight-share")
    parser.add_argument("--pair", action="append", default=[],
                        help="Repeatable sibling ONNX to weight-share in tag=path form (e.g. pf16=a.onnx --pair v9=b.onnx)")
    args = parser.parse_args()
    if version("onnxruntime-qnn") != "2.4.0":
        parser.error("Use the Flash experiment pin onnxruntime-qnn==2.4.0")
    graph = args.graph.resolve(strict=True)
    if graph.suffix != ".onnx" or graph.name.endswith(".ctx.onnx"):
        parser.error("Pass the source ONNX graph")
    dst = args.output.resolve()
    dst.mkdir(parents=True, exist_ok=False)
    # The 2.4.0 EP cannot parse 79 as a minimum architecture. Its default
    # '0' leaves that optional constraint unset. Keep the SoC model explicit.
    target = replace(htp.HEXAGON_TARGETS["v79"], htp_arch="0")
    print(
        f"Target {target.example_socs}, soc_model={target.soc_model}, opt_mode={args.opt_mode}",
        flush=True,
    )
    sha = digest(graph)
    pairs = []
    if args.pair_pf16 is not None:
        pairs.append(("pf16", args.pair_pf16.resolve(strict=True)))
    for item in args.pair:
        if "=" not in item:
            parser.error(f"--pair must be tag=path, got {item!r}")
        tag, raw_path = item.split("=", 1)
        pairs.append((tag.strip(), Path(raw_path).resolve(strict=True)))

    if pairs:
        # Compile larger sequence-length sibling graphs FIRST in weight-sharing so QNN HTP
        # lays out shared W4A16/W8A16 weights cleanly without spilling the primary decode graph.
        in_graphs = tuple(p for _, p in pairs) + (graph,)
        out_graphs = tuple(dst / f"{graph.stem}.{tag}.ctx.onnx" for tag, _ in pairs) + (
            dst / f"{graph.stem}.ctx.onnx",
        )
        jobs = [htp.CompileJob(graph.stem, "lm_weight_shared", False, in_graphs, out_graphs)]
    else:
        jobs = htp.plan_compile_jobs(graph.parent, dst, target, [graph.stem])
    htp.execute_jobs(
        jobs,
        target,
        graph.parent,
        dst,
        opt_mode=args.opt_mode,
        intra_threads=2,
        ir_version=10,
        model_fp=sha[:32],
    )
    ctx = dst / f"{graph.stem}.ctx.onnx" if pairs else jobs[0].outputs[0]
    model = onnx.load(ctx, load_external_data=False)
    if not model.graph.node or any(n.op_type != "EPContext" for n in model.graph.node):
        raise ValueError(
            "Expected a standalone HTP context without any residual CPU nodes"
        )
    result = {
        "source_sha256": sha,
        "context_sha256": digest(ctx),
        "bytes": sum(p.stat().st_size for p in dst.iterdir() if p.is_file() and (p.name.endswith(".ctx.onnx") or p.name.endswith(".bin"))),
        "ep_context_nodes": len(model.graph.node),
        "soc_model": target.soc_model,
        "opt_mode": args.opt_mode,
        "onnxruntime": version("onnxruntime"),
        "onnxruntime-qnn": version("onnxruntime-qnn"),
    }
    for name, values in (
        ("inputs", model.graph.input),
        ("outputs", model.graph.output),
    ):
        result[name] = {
            v.name: [d.dim_value for d in v.type.tensor_type.shape.dim] for v in values
        }
    for tag, _ in pairs:
        sib_ctx = dst / f"{graph.stem}.{tag}.ctx.onnx"
        sib_model = onnx.load(sib_ctx, load_external_data=False)
        if not sib_model.graph.node or any(n.op_type != "EPContext" for n in sib_model.graph.node):
            raise ValueError(f"Sibling {sib_ctx.name} has residual CPU nodes")
        prefix = "pf" if tag == "pf16" else tag
        for name, values in (
            (f"{prefix}_inputs", sib_model.graph.input),
            (f"{prefix}_outputs", sib_model.graph.output),
        ):
            result[name] = {
                v.name: [d.dim_value for d in v.type.tensor_type.shape.dim] for v in values
            }
    print(json.dumps(result, indent=2))
    (dst / "audit.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
