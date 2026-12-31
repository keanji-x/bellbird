#!/usr/bin/env python3
"""Reproducible multi-SoC Linux x86_64 offline QNN HTP context binary compiler.

Compiles exported VoxCPM2 ONNX subgraphs into Android-ready QNN HTP context binaries:
- LM shards (`voxcpm2.base_lm.p0`, `voxcpm2.base_lm.p1`, `voxcpm2.res_lm`): compiled as
  1.00x weight-shared `(m=1, m=16)` pairs (`ep.share_ep_contexts=1`, `ep.context_embed_mode=0`)
  so decode and chunked prefill share a single `.ctx_qnn.bin` payload.
- Diffusion/encoder and other standalone subgraphs (`voxcpm2.locdit.b1`, `voxcpm2.locenc.b1`):
  compiled with external context binaries (`ep.context_embed_mode=0`) rather than embedded payloads.
- --full-npu-b4 adds derived LM B4 decode and exported acoustic B4 graphs to
  the five W4A16 sharing groups, with one external context per group.
- Emitted `.ctx.onnx` wrapper shells have `ir_version` capped at `10` for compatibility
  with Android `onnxruntime-android-qnn:1.29.0`.

Why x86_64 offline compilation?
Qualcomm ORT QNN EP enforces that multi-graph weight sharing is only available via offline
generation on x86_64 hosts. Compiling offline also removes the ~80-100 MB `libQnnHtpPrepare.so`
compiler library from the Android APK and avoids 1-2 minute first-launch compilation spikes.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

from qnn_targets import (
    HEXAGON_TARGETS,
    HexagonTarget,
    load_hexagon_targets as _load_hexagon_targets_from_registry,
    resolve_target,
)

import voxcpm_layout as layout
from voxcpm_layout import (
    ACOUSTIC as DEFAULT_STANDALONE_GRAPHS,
    LM_SHARDS as DEFAULT_LM_SHARDS,
)

import htp_runner as _runner
from htp_manifest import (
    ANDROID_COMPAT_IR_VERSION,
    CompileJob,
    OnnxCtxMetadata,
    VerifiedBundleArtifacts,
    _atomic_save_onnx,
    _atomic_write_json,
    _detect_qnn_versions,
    _is_safe_bundle_filename,
    _job_artifact_paths,
    _open_onnx_mmap,
    _parse_major_minor,
    _pb_read_len_bounds,
    _pb_read_varint,
    _pb_scan_graph,
    _pb_scan_metadata_prop,
    _pb_scan_sparse_tensor,
    _pb_scan_tensor,
    _pb_scan_value_info_for_k_in_0,
    _pb_skip,
    build_accel_bundle_manifest,
    build_manifest,
    cap_ir_version,
    extract_onnx_external_refs,
    inspect_onnx_ctx_file,
    is_lm_subgraph,
    map_ort_qnn_to_sdk_version,
    normalize_qnn_sdk_version,
    read_onnx_metadata_props,
    resolve_ort_htp_arch,
    sha256_file,
    stamp_onnx_metadata,
    validate_subgraph_name,
    verify_compiled_subgraph_artifacts,
)
from htp_runner import (
    _validate_unique_job_outputs,
    check_export_receipt,
    clear_previous_outputs,
    derive_lm_b4,
    plan_compile_jobs,
    plan_full_npu_b4,
    plan_migration_jobs,
    resolve_batch_opt_modes,
    resolve_effective_opt_mode,
    resolve_vtcm_mb,
    validate_inputs_and_dirs,
    validate_pf16_inputs,
)


def execute_jobs(
    jobs: Sequence[CompileJob],
    target: HexagonTarget,
    in_dir: Path,
    out_dir: Path,
    opt_mode: str,
    intra_threads: int,
    ir_version: int,
    model_fp: str = "",
    expected_qnn_sdk_version: Optional[str] = None,
    *,
    vtcm_mb: Optional[int] = None,
    write_manifest: bool = True,
) -> Dict[str, Any]:
    """Run offline HTP compile jobs, honoring monkeypatched hooks on this facade module."""
    return _runner.execute_jobs(
        jobs=jobs,
        target=target,
        in_dir=in_dir,
        out_dir=out_dir,
        opt_mode=opt_mode,
        intra_threads=intra_threads,
        ir_version=ir_version,
        model_fp=model_fp,
        expected_qnn_sdk_version=expected_qnn_sdk_version,
        vtcm_mb=vtcm_mb,
        write_manifest=write_manifest,
        detect_qnn_versions_fn=_detect_qnn_versions,
        cap_ir_version_fn=cap_ir_version,
        stamp_onnx_metadata_fn=stamp_onnx_metadata,
        check_export_receipt_fn=check_export_receipt,
        derive_lm_b4_fn=derive_lm_b4,
        compiler_path=Path(__file__),
    )


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Compile VoxCPM2 ONNX subgraphs offline into QNN HTP context binaries."
    )
    p.add_argument(
        "--arch",
        default=None,
        choices=sorted(HEXAGON_TARGETS.keys()),
        help="Target Hexagon architecture bucket (e.g. v75, v79, v81, v85).",
    )
    p.add_argument("--profile", help="Optional registered SoC profile, e.g. voxcpm2-npu-sm8750")
    p.add_argument(
        "--in-dir",
        default=None,
        type=Path,
        help="Directory with exported .onnx graphs (optional with --emit-bundle-manifest-only).",
    )
    p.add_argument("--out-dir", default=None, type=Path, help="Output directory for .ctx.onnx/.bin.")
    p.add_argument(
        "--cap-ir-only",
        nargs="+",
        type=Path,
        default=None,
        help="Cap ONNX header ir_version <= --ir-version on the given .ctx.onnx files and exit.",
    )
    p.add_argument(
        "--qnn-sdk-version",
        default=None,
        help="Optional explicit QNN SDK version override; by default extracted directly from each graph's EPContext.ep_sdk_version.",
    )
    p.add_argument(
        "--full-npu-b4", action="store_true",
        help="Compile all W4A16 LM decode/PF16 + derived B4 and voxcpm2.{locdit,locenc}.b{1,4}.onnx.",
    )
    p.add_argument(
        "--subgraphs",
        nargs="+",
        default=list(layout.PRIMARY),
        help="Subgraph names to compile (default: all 5 VoxCPM2 subgraphs).",
    )
    p.add_argument(
        "--opt-mode",
        default="3",
        choices=("1", "2", "3"),
        help="QNN htp_graph_finalization_optimization_mode (default: 3).",
    )
    p.add_argument(
        "--vtcm-mb",
        type=int,
        default=None,
        help="Override QNN HTP vtcm_mb in MB (0 omits option; default: from soc_registry.toml).",
    )
    p.add_argument(
        "--threads",
        type=int,
        default=2,
        help="Host CPU threads for offline compilation (default: 2 to bound RAM).",
    )
    p.add_argument(
        "--ir-version",
        type=int,
        default=ANDROID_COMPAT_IR_VERSION,
        help="Max ONNX ir_version for Android ORT 1.29 compatibility (default: 10).",
    )
    p.add_argument(
        "--model-fp",
        default="",
        help="32-hex model fingerprint (required for non-dry-run builds and --emit-bundle-manifest-only).",
    )
    p.add_argument(
        "--emit-bundle-manifest-only",
        action="store_true",
        help="Emit/migrate accel_bundle_manifest.json for an existing compiled --out-dir without compiling.",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the resolved compilation plan without importing onnxruntime_qnn.",
    )
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.cap_ir_only is not None:
        if args.dry_run:
            for path in args.cap_ir_only:
                print(f"[dry-run] would cap {path} ir_version <= {args.ir_version}", flush=True)
            return 0
        for path in args.cap_ir_only:
            capped = cap_ir_version(path, args.ir_version)
            print(f"{path} capped={capped}", flush=True)
        return 0
    if args.arch is None or args.out_dir is None:
        raise ValueError("--arch and --out-dir are required unless --cap-ir-only is passed")
    target = resolve_target(args.arch, args.profile)
    resolved_vtcm_mb = resolve_vtcm_mb(target, args.vtcm_mb)
    if args.full_npu_b4:
        if not target.native_w4a16 or args.subgraphs != list(layout.PRIMARY):
            raise ValueError("--full-npu-b4 requires native W4A16 and the default five subgraphs")
        if args.in_dir is None or args.emit_bundle_manifest_only:
            raise ValueError("--full-npu-b4 requires --in-dir and compilation mode")
        jobs = plan_full_npu_b4(args.in_dir, args.out_dir)
    elif args.emit_bundle_manifest_only:
        jobs = plan_migration_jobs(args.out_dir, target, args.subgraphs)
    else:
        if args.in_dir is None:
            raise ValueError("--in-dir is required unless --emit-bundle-manifest-only is passed")
        jobs = plan_compile_jobs(args.in_dir, args.out_dir, target, args.subgraphs)

    print(
        f"Target: {target.name} (htp_arch={target.htp_arch}, soc_model={target.soc_model}, "
        f"vtcm_mb={resolved_vtcm_mb}, native_w4a16={target.native_w4a16}, {target.example_socs})"
    )
    for job in jobs:
        ins = ", ".join(p.name for p in job.inputs)
        outs = ", ".join(p.name for p in job.outputs)
        print(f"  - {job.subgraph} [{job.kind}, lm={job.is_lm}]: {ins} -> {outs}")

    if args.dry_run:
        return 0

    model_fp = args.model_fp.strip().lower()
    if not re.fullmatch(r"[0-9a-f]{32}", model_fp):
        raise ValueError(
            f"--model-fp (32 lowercase hex characters) is required for ABI v3 runtime manifest verification (got {args.model_fp!r})"
        )

    if args.emit_bundle_manifest_only:
        _, bundle_opt_mode, opt_mode_overrides = resolve_batch_opt_modes(
            jobs, target, args.opt_mode
        )
        bundle = build_accel_bundle_manifest(
            out_dir=args.out_dir,
            target=target,
            jobs=jobs,
            model_fp=model_fp,
            opt_mode=bundle_opt_mode,
            max_ir_version=args.ir_version,
            qnn_sdk_version=args.qnn_sdk_version,
            opt_mode_overrides=opt_mode_overrides or None,
        )
        bundle_path = args.out_dir / "accel_bundle_manifest.json"
        _atomic_write_json(bundle_path, bundle)
        print(f"Wrote runtime bundle manifest: {bundle_path}", flush=True)
        return 0

    execute_jobs(
        jobs=jobs,
        target=target,
        in_dir=args.in_dir,
        out_dir=args.out_dir,
        opt_mode=args.opt_mode,
        intra_threads=args.threads,
        ir_version=args.ir_version,
        model_fp=model_fp,
        expected_qnn_sdk_version=args.qnn_sdk_version,
        vtcm_mb=args.vtcm_mb,
    )
    return 0


__all__ = [
    "ANDROID_COMPAT_IR_VERSION",
    "CompileJob",
    "DEFAULT_LM_SHARDS",
    "DEFAULT_STANDALONE_GRAPHS",
    "HEXAGON_TARGETS",
    "HexagonTarget",
    "OnnxCtxMetadata",
    "VerifiedBundleArtifacts",
    "_atomic_save_onnx",
    "_atomic_write_json",
    "_detect_qnn_versions",
    "_is_safe_bundle_filename",
    "_job_artifact_paths",
    "_load_hexagon_targets_from_registry",
    "_open_onnx_mmap",
    "_parse_major_minor",
    "_pb_read_len_bounds",
    "_pb_read_varint",
    "_pb_scan_graph",
    "_pb_scan_metadata_prop",
    "_pb_scan_sparse_tensor",
    "_pb_scan_tensor",
    "_pb_scan_value_info_for_k_in_0",
    "_pb_skip",
    "_validate_unique_job_outputs",
    "build_accel_bundle_manifest",
    "build_manifest",
    "cap_ir_version",
    "check_export_receipt",
    "clear_previous_outputs",
    "derive_lm_b4",
    "execute_jobs",
    "extract_onnx_external_refs",
    "inspect_onnx_ctx_file",
    "is_lm_subgraph",
    "layout",
    "main",
    "map_ort_qnn_to_sdk_version",
    "normalize_qnn_sdk_version",
    "parse_args",
    "plan_compile_jobs",
    "plan_full_npu_b4",
    "plan_migration_jobs",
    "read_onnx_metadata_props",
    "resolve_batch_opt_modes",
    "resolve_effective_opt_mode",
    "resolve_ort_htp_arch",
    "resolve_target",
    "resolve_vtcm_mb",
    "sha256_file",
    "stamp_onnx_metadata",
    "validate_inputs_and_dirs",
    "validate_pf16_inputs",
    "validate_subgraph_name",
    "verify_compiled_subgraph_artifacts",
]


if __name__ == "__main__":
    sys.exit(main())
