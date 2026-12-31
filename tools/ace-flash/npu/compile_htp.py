"""Compile a static ACE Flash ONNX graph with Bellbird's multi-SoC HTP pipeline."""

import argparse
import hashlib
import json
import sys
from importlib.metadata import version
from pathlib import Path
from typing import List, Sequence, Tuple

import onnx

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "qnn-locdit-export"))
import compile_htp_offline as htp


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def resolve_target(target_name: str, ort_qnn_version: str) -> htp.HexagonTarget:
    """Resolve a Hexagon target from `soc_registry.toml` without mutating `htp_arch`.

    ORT QNN EP compatibility gating for `qnn_opts["htp_arch"]` is applied inside
    `compile_htp_offline.execute_jobs()` via `resolve_ort_htp_arch()`.
    """
    del ort_qnn_version
    if target_name not in htp.HEXAGON_TARGETS:
        raise ValueError(
            f"Unknown Hexagon target {target_name!r}; expected one of {sorted(htp.HEXAGON_TARGETS)}"
        )
    return htp.HEXAGON_TARGETS[target_name]


def plan_ace_compile_jobs(
    graph: Path,
    dst: Path,
    target: htp.HexagonTarget,
    pairs: Sequence[Tuple[str, Path]] = (),
) -> List[htp.CompileJob]:
    """Plan standalone or weight-shared ACE compile jobs with sibling-first ordering."""
    htp.validate_subgraph_name(graph.stem)
    validated_pairs: List[Tuple[str, Path]] = []
    seen_tags: set[str] = set()
    seen_prefixes: set[str] = set()
    for raw_tag, pair_path in pairs:
        tag = raw_tag.strip()
        if not tag or "/" in tag or "\\" in tag or ".." in tag:
            raise ValueError(f"Invalid sibling tag: {raw_tag!r}")
        htp.validate_subgraph_name(tag)
        prefix = "pf" if tag == "pf16" else tag
        if tag in seen_tags or prefix in seen_prefixes:
            raise ValueError(f"Duplicate sibling tag or audit prefix: {tag!r}")
        seen_tags.add(tag)
        seen_prefixes.add(prefix)
        validated_pairs.append((tag, pair_path))

    if validated_pairs:
        # Compile larger sequence-length sibling graphs FIRST in weight-sharing so QNN HTP
        # lays out shared W4A16/W8A16 weights cleanly without spilling the primary decode graph.
        in_graphs = tuple(p for _, p in validated_pairs) + (graph,)
        out_graphs = tuple(dst / f"{graph.stem}.{tag}.ctx.onnx" for tag, _ in validated_pairs) + (
            dst / f"{graph.stem}.ctx.onnx",
        )
        return [htp.CompileJob(graph.stem, "lm_weight_shared", False, in_graphs, out_graphs)]
    # Never delegate to VoxCPM's plan_compile_jobs (auto-pairs *.pf16.onnx and enforces 4D residual meta).
    return [htp.CompileJob(graph.stem, "ace_static", False, (graph,), (dst / f"{graph.stem}.ctx.onnx",))]


def _assert_standalone_htp(ctx_path: Path, label: str) -> onnx.ModelProto:
    model = onnx.load(ctx_path, load_external_data=False)
    if not model.graph.node or any(n.op_type != "EPContext" for n in model.graph.node):
        raise ValueError(f"{label} ({ctx_path.name}) has residual CPU nodes")
    return model


def _tensor_shapes(values) -> dict[str, list[int]]:
    return {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim] for v in values}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graph", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--target", default="v79", choices=sorted(htp.HEXAGON_TARGETS),
        help="Hexagon HTP architecture bucket from crates/voice-hal/soc_registry.toml",
    )
    parser.add_argument("--opt-mode", default="3", choices=["1", "2", "3"])
    parser.add_argument(
        "--vtcm-mb", type=int, default=None,
        help="Override QNN HTP vtcm_mb in MB (0 omits option; default: from soc_registry.toml).",
    )
    parser.add_argument("--pair-pf16", type=Path, default=None, help="Optional prefill sibling ONNX to weight-share")
    parser.add_argument("--pair", action="append", default=[], help="Repeatable sibling ONNX in tag=path form")
    args = parser.parse_args()

    graph = args.graph.resolve(strict=True)
    if graph.suffix != ".onnx" or graph.name.endswith(".ctx.onnx"):
        parser.error("Pass the source ONNX graph")
    ort_qnn_version = version("onnxruntime-qnn")
    target = resolve_target(args.target, ort_qnn_version)
    resolved_vtcm_mb = htp.resolve_vtcm_mb(target, args.vtcm_mb)
    dst = args.output.resolve()
    pairs: List[Tuple[str, Path]] = []
    if args.pair_pf16 is not None:
        pairs.append(("pf16", args.pair_pf16.resolve(strict=True)))
    for item in args.pair:
        if "=" not in item:
            parser.error(f"--pair must be tag=path, got {item!r}")
        tag, raw_path = item.split("=", 1)
        pairs.append((tag.strip(), Path(raw_path).resolve(strict=True)))

    jobs = plan_ace_compile_jobs(graph, dst, target, pairs)
    effective_opt_mode = htp.resolve_effective_opt_mode(jobs[0], target, args.opt_mode)
    dst.mkdir(parents=True, exist_ok=False)
    print(
        f"Target {target.name} ({target.example_socs}), "
        f"soc_model={target.soc_model}, htp_arch={target.htp_arch}, "
        f"vtcm_mb={resolved_vtcm_mb}, opt_mode={effective_opt_mode}",
        flush=True,
    )

    sha = digest(graph)
    htp.execute_jobs(
        jobs, target, graph.parent, dst, opt_mode=effective_opt_mode, intra_threads=2, ir_version=10,
        vtcm_mb=args.vtcm_mb, write_manifest=False,
    )

    ctx = dst / f"{graph.stem}.ctx.onnx" if pairs else jobs[0].outputs[0]
    model = _assert_standalone_htp(ctx, "Primary context")
    result = {
        "target": target.name,
        "soc_model": target.soc_model,
        "htp_arch": target.htp_arch,
        "vtcm_mb": resolved_vtcm_mb,
        "opt_mode": effective_opt_mode,
        "source_sha256": sha,
        "context_sha256": digest(ctx),
        "bytes": sum(
            p.stat().st_size
            for p in dst.iterdir()
            if p.is_file() and (p.name.endswith(".ctx.onnx") or p.name.endswith(".bin"))
        ),
        "ep_context_nodes": len(model.graph.node),
        "onnxruntime": version("onnxruntime"),
        "onnxruntime-qnn": ort_qnn_version,
        "inputs": _tensor_shapes(model.graph.input),
        "outputs": _tensor_shapes(model.graph.output),
    }
    for tag, _ in pairs:
        sib_ctx = dst / f"{graph.stem}.{tag}.ctx.onnx"
        sib_model = _assert_standalone_htp(sib_ctx, f"Sibling {tag}")
        prefix = "pf" if tag == "pf16" else tag
        result[f"{prefix}_inputs"] = _tensor_shapes(sib_model.graph.input)
        result[f"{prefix}_outputs"] = _tensor_shapes(sib_model.graph.output)
    print(json.dumps(result, indent=2))
    (dst / "audit.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
