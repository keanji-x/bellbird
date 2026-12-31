"""HTP compile job planning and ORT QNN EP offline execution helpers."""

from __future__ import annotations

import json
import os
import resource
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from qnn_targets import HexagonTarget

import voxcpm_layout as layout
from htp_manifest import (
    CompileJob,
    _atomic_write_json,
    _detect_qnn_versions,
    _is_safe_bundle_filename,
    _job_artifact_paths,
    build_accel_bundle_manifest,
    build_manifest,
    cap_ir_version,
    inspect_onnx_ctx_file,
    is_lm_subgraph,
    read_onnx_metadata_props,
    resolve_ort_htp_arch,
    sha256_file,
    stamp_onnx_metadata,
    validate_subgraph_name,
    verify_compiled_subgraph_artifacts,
)


def _validate_unique_job_outputs(jobs: Sequence[CompileJob]) -> None:
    owner_by_output: Dict[str, str] = {}
    for job in jobs:
        for out_path in job.outputs:
            key = out_path.name
            prev = owner_by_output.get(key)
            if prev is not None:
                raise ValueError(
                    f"Overlapping job output {key!r} claimed by both {prev!r} and {job.subgraph!r}"
                )
            owner_by_output[key] = job.subgraph
    for j1 in jobs:
        prefix = f"{j1.subgraph}.ctx_"
        for j2 in jobs:
            if j1 is not j2 and j2.subgraph.startswith(prefix):
                raise ValueError(
                    f"Overlapping external context prefix {prefix!r} between "
                    f"{j1.subgraph!r} and {j2.subgraph!r}"
                )


def _validate_job_external_refs(
    job: CompileJob, out_ctx: Path, artifact_dir: Path
) -> Tuple[str, ...]:
    if not out_ctx.is_file() or out_ctx.is_symlink():
        raise FileNotFoundError(f"Expected compiled context missing: {out_ctx}")
    ctx_meta = inspect_onnx_ctx_file(out_ctx)
    bin_prefix = f"{job.subgraph}.ctx_"
    for ext_name in ctx_meta.external_refs:
        try:
            validate_subgraph_name(ext_name)
            safe = _is_safe_bundle_filename(ext_name)
        except ValueError as exc:
            raise ValueError(
                f"Graph {out_ctx.name} references non-canonical external context "
                f"{ext_name!r}; expected {bin_prefix}*.bin"
            ) from exc
        if not safe or not (
            ext_name.startswith(bin_prefix) and ext_name.endswith(".bin")
        ):
            raise ValueError(
                f"Graph {out_ctx.name} references non-canonical external context "
                f"{ext_name!r}; expected {bin_prefix}*.bin"
            )
        ext_path = artifact_dir / ext_name
        if ext_path.is_symlink() or not ext_path.is_file():
            raise FileNotFoundError(
                f"External weight {ext_name!r} referenced by {out_ctx.name} is missing or a symlink"
            )
    return ctx_meta.external_refs


def plan_compile_jobs(
    in_dir: Path,
    out_dir: Path,
    target: HexagonTarget,
    subgraphs: Sequence[str],
) -> List[CompileJob]:
    """Build deterministic compile jobs from requested subgraph names."""
    jobs: List[CompileJob] = []
    seen: set[str] = set()
    for raw_sg in subgraphs:
        sg = validate_subgraph_name(raw_sg)
        if sg in seen:
            continue
        seen.add(sg)
        src_main = in_dir / f"{sg}.onnx"
        src_pf16 = in_dir / f"{sg}.pf16.onnx"
        has_pf16 = (not sg.endswith(".pf16")) and src_pf16.is_file()
        lm = is_lm_subgraph(sg) or has_pf16 or sg.endswith(".pf16")
        if lm and not target.native_w4a16:
            raise ValueError(
                f"LM shard {sg!r} requires native W4A16 Hexagon target (v73+), "
                f"but target is {target.name!r} ({target.example_socs})."
            )
        if has_pf16:
            jobs.append(
                CompileJob(
                    subgraph=sg,
                    kind="lm_weight_shared",
                    is_lm=True,
                    inputs=(src_main, src_pf16),
                    outputs=(
                        out_dir / f"{sg}.ctx.onnx",
                        out_dir / f"{sg}.pf16.ctx.onnx",
                    ),
                )
            )
        else:
            jobs.append(
                CompileJob(
                    subgraph=sg,
                    kind="standalone",
                    is_lm=lm,
                    inputs=(src_main,),
                    outputs=(out_dir / f"{sg}.ctx.onnx",),
                )
            )
    _validate_unique_job_outputs(jobs)
    return jobs


def plan_full_npu_b4(in_dir: Path, out_dir: Path) -> List[CompileJob]:
    return [
        CompileJob(
            group.primary, "full_npu_b4", group.lm,
            tuple(in_dir / f"{name}.onnx" for name in group.sources),
            tuple(out_dir / f"{name}.ctx.onnx" for name in group.contexts),
        )
        for group in layout.GROUPS
    ]


def plan_migration_jobs(
    out_dir: Path,
    target: HexagonTarget,
    subgraphs: Sequence[str],
) -> List[CompileJob]:
    """Plan manifest-only migration jobs directly from already-compiled `.ctx.onnx` / `.pf16.ctx.onnx` in `out_dir`."""
    if not out_dir.is_dir():
        raise FileNotFoundError(f"Compiled output directory not found: {out_dir}")
    jobs: List[CompileJob] = []
    for raw_sg in subgraphs:
        sg = validate_subgraph_name(raw_sg)
        ctx_main = out_dir / f"{sg}.ctx.onnx"
        ctx_pf16 = out_dir / f"{sg}.pf16.ctx.onnx"
        has_pf16 = (not sg.endswith(".pf16")) and ctx_pf16.exists()
        lm = is_lm_subgraph(sg) or has_pf16 or sg.endswith(".pf16")
        if lm and not target.native_w4a16:
            raise ValueError(
                f"Subgraph '{sg}' requires native W4A16 (unsupported on {target.name})."
            )
        if has_pf16 and not ctx_main.exists():
            raise FileNotFoundError(
                f"Orphan sibling prefill context {ctx_pf16.name} without primary {ctx_main.name}"
            )
        if not ctx_main.exists():
            raise FileNotFoundError(f"Compiled context missing in {out_dir}: {ctx_main.name}")
        if has_pf16:
            jobs.append(
                CompileJob(
                    subgraph=sg,
                    kind="lm_weight_shared",
                    inputs=(ctx_main, ctx_pf16),
                    outputs=(ctx_main, ctx_pf16),
                    is_lm=lm,
                )
            )
        else:
            jobs.append(
                CompileJob(
                    subgraph=sg,
                    kind="standalone",
                    inputs=(ctx_main,),
                    outputs=(ctx_main,),
                    is_lm=lm,
                )
            )
    _validate_unique_job_outputs(jobs)
    return jobs


def derive_lm_b4(src: Path, dst: Path) -> None:
    """Expand the static batch axis of decode I/O, KV caches and reshape constants."""
    import onnx

    model = onnx.load(src)
    for value in (*model.graph.input, *model.graph.output):
        dims = value.type.tensor_type.shape.dim
        if not dims or dims[0].dim_value != 1:
            raise ValueError(f"{src.name}: expected batch 1 for {value.name}")
        dims[0].dim_value = 4
    for tensor in model.graph.initializer:
        if tensor.name.startswith("shape_"):
            shape = onnx.numpy_helper.to_array(tensor).copy()
            if shape.ndim != 1 or not shape.size or shape[0] != 1:
                raise ValueError(f"{src.name}: expected batch 1 for {tensor.name}")
            shape[0] = 4
            tensor.CopyFrom(onnx.numpy_helper.from_array(shape, tensor.name))
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, dst)


def validate_inputs_and_dirs(in_dir: Path, out_dir: Path, jobs: Sequence[CompileJob]) -> None:
    """Validate output directory separation and all input ONNX files upfront."""
    if in_dir.resolve() == out_dir.resolve():
        raise ValueError(
            f"Refusing to compile in-place with in_dir == out_dir ({in_dir.resolve()})."
        )
    missing = [inp for job in jobs for inp in job.inputs if not inp.is_file()]
    if missing:
        joined = ", ".join(str(p) for p in missing)
        raise FileNotFoundError(f"Missing input ONNX graph(s): {joined}")


def validate_pf16_inputs(jobs: Sequence[CompileJob]) -> None:
    """Require every LM `.pf16.onnx` input to carry verified 4D residual layout metadata."""
    for job in jobs:
        if not job.is_lm:
            continue
        for inp in job.inputs:
            if inp.name.endswith(".pf16.onnx"):
                actual = read_onnx_metadata_props(inp).get(layout.PF16_RESIDUAL_LAYOUT_KEY)
                if actual != layout.PF16_RESIDUAL_LAYOUT_VALUE:
                    raise ValueError(
                        f"LM prefill graph {inp.name} is missing required 4D residual layout metadata "
                        f"({layout.PF16_RESIDUAL_LAYOUT_KEY}={layout.PF16_RESIDUAL_LAYOUT_VALUE!r}, "
                        f"got {actual!r}); re-export with current export_real_lm.py."
                    )


def clear_previous_outputs(out_dir: Path, job: CompileJob) -> List[Path]:
    """Remove only exact prior outputs/sidecars belonging to `job` (never sibling prefixes)."""
    removed: List[Path] = []
    for p in _job_artifact_paths(out_dir, job):
        p.unlink()
        removed.append(p)
    return removed


def check_export_receipt(in_dir: Path, jobs: Sequence[CompileJob], model_fp: str) -> Dict[str, Any]:
    from model_recipe import resolve, verify_export, verify_files

    receipt = json.loads((in_dir / "export-receipt.json").read_text(encoding="utf-8"))
    if receipt["model_fp"] != model_fp:
        raise ValueError("Export receipt model fingerprint mismatch")
    verify_export(receipt, *resolve(receipt["recipe"]["id"]))
    verify_files(receipt["onnx"], {p.name: p for job in jobs for p in job.inputs})
    return receipt


_VALID_OPT_MODES: Tuple[str, ...] = ("1", "2", "3")


def _validate_opt_mode(requested_opt_mode: str) -> str:
    if not isinstance(requested_opt_mode, str) or requested_opt_mode not in _VALID_OPT_MODES:
        raise ValueError(
            f"opt_mode must be a string in {_VALID_OPT_MODES}, got {requested_opt_mode!r}"
        )
    return requested_opt_mode


def _effective_opt_mode_validated(
    job: CompileJob,
    target: HexagonTarget,
    validated_mode: str,
) -> str:
    if target.name == "v85" and job.subgraph == "dspark_draft" and validated_mode == "3":
        return "2"
    return validated_mode


def resolve_effective_opt_mode(
    job: CompileJob,
    target: HexagonTarget,
    requested_opt_mode: str,
) -> str:
    """Resolve effective QNN HTP optimization mode for a compile job.

    On Hexagon v85 (SM8950, QAIRT 2.53.0), compiling `dspark_draft` with
    `htp_graph_finalization_optimization_mode=3` produces a context binary
    rejected on-device by `libQnnHtpV85Skel.so` (QnnDsp error 5005 -> ORT
    1002). Use mode `"2"` instead; lower modes (`"1"`, `"2"`), other targets,
    and all other subgraphs keep the requested mode.
    """
    return _effective_opt_mode_validated(job, target, _validate_opt_mode(requested_opt_mode))


def resolve_batch_opt_modes(
    jobs: Sequence[CompileJob],
    target: HexagonTarget,
    requested_opt_mode: str,
) -> Tuple[List[str], str, Dict[str, str]]:
    """Resolve per-job effective opt_modes, bundle default opt_mode, and overrides."""
    mode = _validate_opt_mode(requested_opt_mode)
    job_opt_modes = [_effective_opt_mode_validated(job, target, mode) for job in jobs]
    unique_modes = set(job_opt_modes)
    bundle_opt_mode = next(iter(unique_modes)) if len(unique_modes) == 1 else mode
    overrides = {
        job.subgraph: effective
        for job, effective in zip(jobs, job_opt_modes, strict=True)
        if effective != bundle_opt_mode
    }
    return job_opt_modes, bundle_opt_mode, overrides


def resolve_vtcm_mb(target: HexagonTarget, vtcm_mb: Optional[int] = None) -> int:
    """Resolve and validate effective QNN HTP VTCM size in MB (0 omits `vtcm_mb` option)."""
    resolved = target.vtcm_mb if vtcm_mb is None else vtcm_mb
    if type(resolved) is not int or not (0 <= resolved <= 64):
        raise ValueError(
            f"vtcm_mb must be an integer in 0..=64 (0 omits option), got {resolved!r}"
        )
    return resolved


def _standalone_input(job: CompileJob, target: HexagonTarget) -> str | bytes:
    """Keep Ming attention probabilities in floating point on Hexagon v85 (#325)."""
    src = job.inputs[0]
    if target.name != "v85" or job.subgraph not in {f"ming.dec{i}" for i in range(6)}:
        return str(src)

    import onnx

    # QAIRT 2.53 on v85 corrupts the dynamic P @ V product with UINT16
    # probabilities. Extend the existing FP16 score path through Softmax
    # and Reshape (Ming decode slots 38 and 39). Keep the MatMul output
    # quantized, all INT8 projections, and the reusable source file intact.
    model = onnx.load(src)
    graph = model.graph
    if not any(n.op_type == "QuantizeLinear" for n in graph.node):
        return str(src)

    consumers: dict[str, list[int]] = {}
    for i, node in enumerate(graph.node):
        for name in node.input:
            consumers.setdefault(name, []).append(i)

    def next_node(node: onnx.NodeProto) -> int:
        uses = consumers.get(node.output[0], [])
        if len(uses) != 1 or graph.node[uses[0]].input[0] != node.output[0]:
            raise ValueError(f"{src.name}: expected a single attention path after {node.output[0]}")
        return uses[0]

    uint16 = {t.name for t in graph.initializer if t.data_type == onnx.TensorProto.UINT16}
    softmaxes = [n for n in graph.node if n.op_type == "Softmax"]
    remove: set[int] = set()
    params: set[str] = set()
    for op in softmaxes:
        for expected in ("Reshape", "MatMul"):
            idx = next_node(op)
            q = graph.node[idx]
            if q.op_type == "QuantizeLinear":
                dq_idx = next_node(q)
                dq = graph.node[dq_idx]
                if not (
                    dq.op_type == "DequantizeLinear"
                    and q.domain == dq.domain == "com.microsoft"
                    and len(q.input) == 3
                    and q.input[1:] == dq.input[1:]
                    and q.input[2] in uint16
                ):
                    raise ValueError(f"{src.name}: expected UINT16 attention QDQ at node {idx}")
                remove.update((idx, dq_idx))
                params.update(q.input[1:])
                op.output[0] = dq.output[0]
                idx = next_node(dq)
            op = graph.node[idx]
            if op.op_type != expected:
                raise ValueError(f"{src.name}: expected attention {expected} at node {idx}")

    if not remove:
        return str(src)
    if len(softmaxes) != 4:
        raise ValueError(f"{src.name}: expected four Ming decoder layers")
    for i in sorted(remove, reverse=True):
        del graph.node[i]
    used = {name for node in graph.node for name in node.input}
    for i in reversed(range(len(graph.initializer))):
        name = graph.initializer[i].name
        if name in params and name not in used:
            del graph.initializer[i]
    onnx.checker.check_model(model)
    return model.SerializeToString()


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
    detect_qnn_versions_fn: Optional[Callable[[], Tuple[str, Optional[str]]]] = None,
    cap_ir_version_fn: Optional[Callable[[Path, int], bool]] = None,
    stamp_onnx_metadata_fn: Optional[Callable[[Path, str, str], None]] = None,
    check_export_receipt_fn: Optional[Callable[[Path, Sequence[CompileJob], str], Dict[str, Any]]] = None,
    derive_lm_b4_fn: Optional[Callable[[Path, Path], None]] = None,
    compiler_path: Optional[Path] = None,
) -> Dict[str, Any]:
    _detect_versions = detect_qnn_versions_fn or _detect_qnn_versions
    _cap_ir = cap_ir_version_fn or cap_ir_version
    _stamp_meta = stamp_onnx_metadata_fn or stamp_onnx_metadata
    _check_receipt = check_export_receipt_fn or check_export_receipt
    _derive_b4 = derive_lm_b4_fn or derive_lm_b4

    resolved_vtcm_mb = resolve_vtcm_mb(target, vtcm_mb)
    job_opt_modes, bundle_opt_mode, opt_mode_overrides = resolve_batch_opt_modes(
        jobs, target, opt_mode
    )
    validate_inputs_and_dirs(in_dir, out_dir, jobs)
    validate_pf16_inputs(jobs)
    export = None
    if any(j.kind == "full_npu_b4" for j in jobs):
        export = _check_receipt(in_dir, jobs, model_fp)

    import onnxruntime as ort
    import onnxruntime_qnn as oq

    ort_qnn_pkg_ver, wheel_qnn_sdk_family = _detect_versions()

    qnn_dir = Path(oq.__file__).resolve().parent
    ep_lib = qnn_dir / "libonnxruntime_providers_qnn.so"
    ort.register_execution_provider_library("QNNExecutionProvider", str(ep_lib))
    qnn_devs = [d for d in ort.get_ep_devices() if d.ep_name == "QNNExecutionProvider"]
    if not qnn_devs:
        raise RuntimeError("No QNNExecutionProvider device registered on this host.")

    out_dir.mkdir(parents=True, exist_ok=True)

    for job, job_opt_mode in zip(jobs, job_opt_modes, strict=True):
        t0 = time.time()

        if job.kind in ("lm_weight_shared", "full_npu_b4"):
            clear_previous_outputs(out_dir, job)
            qnn_opts = {
                "backend_type": "htp",
                "soc_model": target.soc_model,
                "htp_graph_finalization_optimization_mode": job_opt_mode,
                "enable_htp_fp16_precision": "1",
                "enable_htp_weight_sharing": "1",
            }
            if resolved_vtcm_mb > 0:
                qnn_opts["vtcm_mb"] = str(resolved_vtcm_mb)
            resolved_htp_arch = resolve_ort_htp_arch(target.htp_arch, ort_qnn_pkg_ver)
            if resolved_htp_arch is not None and not (job.kind == "full_npu_b4" and not job.is_lm):
                qnn_opts["htp_arch"] = resolved_htp_arch
            with tempfile.TemporaryDirectory(dir=out_dir) as tmp:
                inputs = job.inputs
                if job.kind == "full_npu_b4" and job.is_lm:
                    b4 = Path(tmp) / job.outputs[-1].name.replace(".ctx.onnx", ".onnx")
                    _derive_b4(inputs[0], b4)
                    inputs = (*inputs, b4)
                sessions = []
                try:
                    for idx, (inp, out_ctx) in enumerate(zip(inputs, job.outputs, strict=True)):
                        is_last = idx == len(inputs) - 1
                        so = ort.SessionOptions()
                        so.intra_op_num_threads = intra_threads
                        so.inter_op_num_threads = 1
                        so.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
                        so.add_session_config_entry("ep.context_enable", "1")
                        so.add_session_config_entry("ep.context_embed_mode", "0")
                        so.add_session_config_entry("ep.context_file_path", str(out_ctx))
                        so.add_session_config_entry("ep.share_ep_contexts", "1")
                        if is_last:
                            so.add_session_config_entry("ep.stop_share_ep_contexts", "1")
                        so.add_provider_for_devices([qnn_devs[0]], qnn_opts)
                        sessions.append(ort.InferenceSession(str(inp), sess_options=so))
                finally:
                    sessions.clear()
            for out_ctx in job.outputs:
                _cap_ir(out_ctx, ir_version)
                if job.is_lm and out_ctx.name.endswith(".pf16.ctx.onnx"):
                    _stamp_meta(
                        out_ctx, layout.PF16_RESIDUAL_LAYOUT_KEY, layout.PF16_RESIDUAL_LAYOUT_VALUE
                    )
                _validate_job_external_refs(job, out_ctx, out_dir)
        else:
            # The registered SoC selects the HTP architecture. Some QNN EP
            # wheels reject the numeric htp_arch option for standalone graphs.
            qnn_opts = {
                "backend_type": "htp",
                "soc_model": target.soc_model,
                "htp_graph_finalization_optimization_mode": job_opt_mode,
                "enable_htp_fp16_precision": "1",
            }
            if resolved_vtcm_mb > 0:
                qnn_opts["vtcm_mb"] = str(resolved_vtcm_mb)
            with tempfile.TemporaryDirectory(
                dir=out_dir, prefix=f".stage_{job.subgraph}."
            ) as stage:
                stage_dir = Path(stage)
                stage_ctx = stage_dir / job.outputs[0].name
                so = ort.SessionOptions()
                so.intra_op_num_threads = intra_threads
                so.inter_op_num_threads = 1
                so.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
                so.add_session_config_entry("ep.context_enable", "1")
                so.add_session_config_entry("ep.context_embed_mode", "0")
                so.add_session_config_entry("ep.context_file_path", str(stage_ctx))
                so.add_provider_for_devices([qnn_devs[0]], qnn_opts)
                sess = ort.InferenceSession(_standalone_input(job, target), sess_options=so)
                del sess
                _cap_ir(stage_ctx, ir_version)
                if job.is_lm and stage_ctx.name.endswith(".pf16.ctx.onnx"):
                    _stamp_meta(
                        stage_ctx,
                        layout.PF16_RESIDUAL_LAYOUT_KEY,
                        layout.PF16_RESIDUAL_LAYOUT_VALUE,
                    )
                ext_refs = _validate_job_external_refs(job, stage_ctx, stage_dir)
                clear_previous_outputs(out_dir, job)
                os.replace(stage_ctx, job.outputs[0])
                for ext_name in ext_refs:
                    os.replace(stage_dir / ext_name, out_dir / ext_name)

        rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        print(
            f"[{job.subgraph} {target.name} {job.kind}] compiled in {time.time() - t0:.1f}s "
            f"| opt_mode={job_opt_mode} | peak_rss={rss_mib:.1f} MiB",
            flush=True,
        )

    # Always verify compiled artifact integrity (EPContext count, IR ceiling, external weights,
    # sibling IR/SDK consistency, and explicit SDK match) regardless of `write_manifest`.
    # `write_manifest=False` only skips `model_fp` binding and writing `accel_bundle_manifest.json`.
    verified = verify_compiled_subgraph_artifacts(
        out_dir=out_dir,
        target=target,
        jobs=jobs,
        max_ir_version=ir_version,
        qnn_sdk_version=expected_qnn_sdk_version,
    )

    bundle: Optional[Dict[str, Any]] = None
    if write_manifest and model_fp:
        # `wheel_qnn_sdk_family` is ONLY a coarse wheel-family fallback (e.g. wheel 2.9.0 bundles
        # QNN 2.53.x). Extract the exact `EPContext.ep_sdk_version` from each compiled `.ctx.onnx`,
        # enforcing exact match only if user explicitly passed `--qnn-sdk-version`.
        bundle = build_accel_bundle_manifest(
            out_dir=out_dir,
            target=target,
            jobs=jobs,
            model_fp=model_fp,
            opt_mode=bundle_opt_mode,
            max_ir_version=ir_version,
            qnn_sdk_version=expected_qnn_sdk_version,
            opt_mode_overrides=opt_mode_overrides or None,
            _verified=verified,
        )
        bundle_path = out_dir / "accel_bundle_manifest.json"
        _atomic_write_json(bundle_path, bundle)
        print(f"Wrote runtime bundle manifest: {bundle_path}", flush=True)

    resolved_sdk_for_manifest = verified.qnn_sdk_version or (
        f"{wheel_qnn_sdk_family} (wheel-family)" if wheel_qnn_sdk_family else "unknown"
    )
    resolved_ir_for_manifest = verified.onnx_ir_version
    manifest = build_manifest(
        out_dir=out_dir,
        target=target,
        jobs=jobs,
        ort_version=ort.__version__,
        ort_qnn_pkg_version=ort_qnn_pkg_ver,
        qnn_sdk_version=resolved_sdk_for_manifest,
        ir_version=resolved_ir_for_manifest,
        vtcm_mb=resolved_vtcm_mb,
    )
    if export is not None:
        manifest["export"] = export
        manifest["compiler_sha256"] = sha256_file(compiler_path or Path(__file__))
    manifest_path = out_dir / "htp_manifest.json"
    _atomic_write_json(manifest_path, manifest)
    print(f"Wrote manifest: {manifest_path} ({len(manifest['artifacts'])} artifacts)", flush=True)
    return manifest
