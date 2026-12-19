#!/usr/bin/env python3
"""Reproducible multi-SoC Linux x86_64 offline QNN HTP context binary compiler.

Compiles exported VoxCPM2 ONNX subgraphs into Android-ready QNN HTP context binaries:
- LM shards (`voxcpm2.base_lm.p0`, `voxcpm2.base_lm.p1`, `voxcpm2.res_lm`): compiled as
  1.00x weight-shared `(m=1, m=16)` pairs (`ep.share_ep_contexts=1`, `ep.context_embed_mode=0`)
  so decode and chunked prefill share a single `.ctx_qnn.bin` payload.
- Diffusion/encoder subgraphs (`voxcpm2.locdit.b1`, `voxcpm2.locenc.b1`): compiled as
  standalone embedded context graphs (`ep.context_embed_mode=1`).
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
import hashlib
import json
import mmap
import os
import re
import resource
import stat
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from qnn_targets import (
    HEXAGON_TARGETS,
    resolve_target,
    HexagonTarget,
    load_hexagon_targets as _load_hexagon_targets_from_registry,
)

import voxcpm_layout as layout
from voxcpm_layout import LM_SHARDS as DEFAULT_LM_SHARDS, ACOUSTIC as DEFAULT_STANDALONE_GRAPHS

ANDROID_COMPAT_IR_VERSION: int = 10

_SAFE_SUBGRAPH_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


@dataclass(frozen=True)
class CompileJob:
    """One offline compilation unit (standalone graph or weight-sharing group)."""

    subgraph: str
    kind: str  # "lm_weight_shared" | "standalone" | "full_npu_b4"
    is_lm: bool
    inputs: Tuple[Path, ...]
    outputs: Tuple[Path, ...]


def validate_subgraph_name(subgraph: str) -> str:
    """Ensure subgraph identifiers are safe basenames without path traversal."""
    if not subgraph or "/" in subgraph or "\\" in subgraph or ".." in subgraph:
        raise ValueError(f"Unsafe subgraph identifier: {subgraph!r}")
    if not _SAFE_SUBGRAPH_RE.match(subgraph):
        raise ValueError(f"Invalid subgraph identifier: {subgraph!r}")
    return subgraph


def is_lm_subgraph(subgraph: str) -> bool:
    """Return True for any LM shard, including standalone `.pf16` variants."""
    base_sg = subgraph.removesuffix(".pf16").removesuffix(".b4")
    return base_sg in DEFAULT_LM_SHARDS


def _parse_major_minor(version: str) -> Optional[Tuple[int, int]]:
    m = re.match(r"^\s*(\d+)\.(\d+)(?:\b|\D)", version)
    if not m:
        return None
    return int(m.group(1)), int(m.group(2))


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
        lm = is_lm_subgraph(sg)
        if lm and not target.native_w4a16:
            raise ValueError(
                f"LM shard {sg!r} requires native W4A16 Hexagon target (v73+), "
                f"but target is {target.name!r} ({target.example_socs})."
            )
        src_main = in_dir / f"{sg}.onnx"
        src_pf16 = in_dir / f"{sg}.pf16.onnx"
        if sg in DEFAULT_LM_SHARDS and src_pf16.is_file():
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


def _job_artifact_paths(out_dir: Path, job: CompileJob) -> List[Path]:
    """Return existing compiled artifacts belonging strictly to `job`."""
    expected_names = {p.name for p in job.outputs}
    bin_prefix = f"{job.subgraph}.ctx_"
    paths: List[Path] = []
    if not out_dir.is_dir():
        return paths
    for p in sorted(out_dir.iterdir()):
        if not p.is_file():
            continue
        if p.name in expected_names or (
            p.name.startswith(bin_prefix) and p.name.endswith(".bin")
        ):
            paths.append(p)
    return paths


def clear_previous_outputs(out_dir: Path, job: CompileJob) -> List[Path]:
    """Remove only exact prior outputs/sidecars belonging to `job` (never sibling prefixes)."""
    removed: List[Path] = []
    for p in _job_artifact_paths(out_dir, job):
        p.unlink()
        removed.append(p)
    return removed


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_safe_bundle_filename(name: str) -> bool:
    if not name or len(name) > 160 or name.startswith("."):
        return False
    if "/" in name or "\\" in name or ".." in name:
        return False
    return all(0x20 <= ord(c) < 0x7F for c in name)


def normalize_qnn_sdk_version(raw: Optional[str]) -> str:
    """Normalize a QNN SDK version string (e.g. `v2.48.40.260702151143` -> `2.48.40`).

    Rejects empty, `unknown`, or malformed version strings rather than fabricating defaults.
    """
    if raw is None:
        raise ValueError("missing QNN SDK version")
    s = raw.strip()
    if s.startswith(("v", "V")):
        s = s[1:]
    m = re.match(r"^(\d+)\.(\d+)(?:\.(\d+))?(?:$|[._+-])", s)
    if not m:
        raise ValueError(f"unrecognized QNN SDK version string: {raw!r}")
    major, minor, patch = m.group(1), m.group(2), m.group(3)
    return f"{major}.{minor}.{patch}" if patch is not None else f"{major}.{minor}.0"


@dataclass(frozen=True)
class OnnxCtxMetadata:
    """Verified metadata extracted directly from an ONNX `.ctx.onnx` protobuf via zero-copy mmap."""

    ir_version: int
    ep_sdk_versions: Tuple[str, ...]
    ep_context_count: int
    external_refs: Tuple[str, ...]
    lm_max_seq: Optional[int] = None
    residual_layout: Optional[str] = None


def _pb_read_varint(buf: memoryview, pos: int, end: int) -> tuple[int, int]:
    val = 0
    shift = 0
    while pos < end and shift < 64:
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if (b & 0x80) == 0:
            return val, pos
        shift += 7
    raise ValueError("malformed or truncated protobuf varint")


def _pb_read_len_bounds(buf: memoryview, pos: int, end: int) -> tuple[int, int]:
    n, pos = _pb_read_varint(buf, pos, end)
    sub_end = pos + n
    if n < 0 or sub_end > end:
        raise ValueError("truncated protobuf length-delimited field")
    return pos, sub_end


def _pb_skip(buf: memoryview, pos: int, end: int, wt: int) -> int:
    if wt == 0:
        _, pos = _pb_read_varint(buf, pos, end)
        return pos
    if wt == 1:
        if pos + 8 > end:
            raise ValueError("truncated fixed64")
        return pos + 8
    if wt == 2:
        _, sub_end = _pb_read_len_bounds(buf, pos, end)
        return sub_end
    if wt == 5:
        if pos + 4 > end:
            raise ValueError("truncated fixed32")
        return pos + 4
    raise ValueError(f"unsupported protobuf wire type {wt}")


def _pb_scan_tensor(buf: memoryview, start: int, end: int, refs: set[str]) -> None:
    pos = start
    data_loc = 0
    locs: List[str] = []
    while pos < end:
        tag, pos = _pb_read_varint(buf, pos, end)
        tf, twt = tag >> 3, tag & 7
        if tf == 14 and twt == 0:
            data_loc, pos = _pb_read_varint(buf, pos, end)
        elif tf == 13 and twt == 2:
            epos, eend = _pb_read_len_bounds(buf, pos, end)
            pos = eend
            ek = ""
            ev = ""
            while epos < eend:
                etag, epos = _pb_read_varint(buf, epos, eend)
                ef, ewt = etag >> 3, etag & 7
                if ef in (1, 2) and ewt == 2:
                    s_start, s_end = _pb_read_len_bounds(buf, epos, eend)
                    epos = s_end
                    if (s_end - s_start) > 512:
                        raise ValueError("external_data entry string too long")
                    sv = bytes(buf[s_start:s_end]).decode("utf-8", errors="replace")
                    if ef == 1:
                        ek = sv
                    else:
                        ev = sv
                else:
                    epos = _pb_skip(buf, epos, eend, ewt)
            if ek == "location":
                locs.append(ev)
        else:
            pos = _pb_skip(buf, pos, end, twt)
    if data_loc == 1:
        if not locs:
            raise ValueError("EXTERNAL TensorProto missing location")
        refs.update(locs)


def _pb_scan_sparse_tensor(buf: memoryview, start: int, end: int, refs: set[str]) -> None:
    pos = start
    while pos < end:
        tag, pos = _pb_read_varint(buf, pos, end)
        sf, swt = tag >> 3, tag & 7
        if sf in (1, 2) and swt == 2:
            t_start, t_end = _pb_read_len_bounds(buf, pos, end)
            _pb_scan_tensor(buf, t_start, t_end, refs)
            pos = t_end
        else:
            pos = _pb_skip(buf, pos, end, swt)


def _pb_scan_value_info_for_k_in_0(buf: memoryview, start: int, end: int, batch: int) -> Optional[int]:
    """Parse ValueInfoProto for `k_in_0` (`[batch, 2, MAX_SEQ, 128]`) and return static `MAX_SEQ`."""
    pos = start
    name = ""
    type_bounds: Optional[tuple[int, int]] = None
    while pos < end:
        tag, pos = _pb_read_varint(buf, pos, end)
        f, wt = tag >> 3, tag & 7
        if f == 1 and wt == 2:
            s_start, s_end = _pb_read_len_bounds(buf, pos, end)
            pos = s_end
            if (s_end - s_start) <= 64:
                name = bytes(buf[s_start:s_end]).decode("utf-8", errors="replace")
        elif f == 2 and wt == 2:
            type_bounds = _pb_read_len_bounds(buf, pos, end)
            pos = type_bounds[1]
        else:
            pos = _pb_skip(buf, pos, end, wt)
    if name != "k_in_0" or type_bounds is None:
        return None
    # TypeProto -> field 1: TypeProto.Tensor
    tpos, tend = type_bounds
    tensor_bounds: Optional[tuple[int, int]] = None
    while tpos < tend:
        tag, tpos = _pb_read_varint(buf, tpos, tend)
        f, wt = tag >> 3, tag & 7
        if f == 1 and wt == 2:
            tensor_bounds = _pb_read_len_bounds(buf, tpos, tend)
            tpos = tensor_bounds[1]
        else:
            tpos = _pb_skip(buf, tpos, tend, wt)
    if tensor_bounds is None:
        return None
    # TypeProto.Tensor -> field 1: elem_type (1 = FLOAT), field 2: TensorShapeProto
    spos, send = tensor_bounds
    elem_type: Optional[int] = None
    shape_bounds: Optional[tuple[int, int]] = None
    while spos < send:
        tag, spos = _pb_read_varint(buf, spos, send)
        f, wt = tag >> 3, tag & 7
        if f == 1 and wt == 0:
            elem_type, spos = _pb_read_varint(buf, spos, send)
        elif f == 2 and wt == 2:
            shape_bounds = _pb_read_len_bounds(buf, spos, send)
            spos = shape_bounds[1]
        else:
            spos = _pb_skip(buf, spos, send, wt)
    if elem_type != 1 or shape_bounds is None:
        return None
    # TensorShapeProto -> repeated field 1: Dimension { field 1: dim_value, field 2: dim_param }
    dpos, dend = shape_bounds
    dims: List[Optional[int]] = []
    while dpos < dend:
        tag, dpos = _pb_read_varint(buf, dpos, dend)
        f, wt = tag >> 3, tag & 7
        if f == 1 and wt == 2:
            dim_start, dim_end = _pb_read_len_bounds(buf, dpos, dend)
            dpos = dim_end
            dim_val: Optional[int] = None
            has_dim_param = False
            p = dim_start
            while p < dim_end:
                dtag, p = _pb_read_varint(buf, p, dim_end)
                df, dwt = dtag >> 3, dtag & 7
                if df == 1 and dwt == 0:
                    dim_val, p = _pb_read_varint(buf, p, dim_end)
                elif df == 2 and dwt == 2:
                    has_dim_param = True
                    p = _pb_skip(buf, p, dim_end, dwt)
                else:
                    p = _pb_skip(buf, p, dim_end, dwt)
            dims.append(None if has_dim_param else dim_val)
        else:
            dpos = _pb_skip(buf, dpos, dend, wt)
    if len(dims) == 4 and dims[0] == batch and dims[1] == 2 and dims[3] == 128:
        max_seq = dims[2]
        if max_seq is not None and 64 <= max_seq <= 4096:
            return int(max_seq)
    return None


def _pb_scan_graph(
    buf: memoryview,
    start: int,
    end: int,
    refs: set[str],
    ep_sdks: List[str],
    ep_count: List[int],
    lm_max_seq_out: List[Optional[int]],
    depth: int,
    batch: int,
) -> None:
    if depth > 8:
        raise ValueError("ONNX subgraph recursion depth exceeded")
    pos = start
    while pos < end:
        tag, pos = _pb_read_varint(buf, pos, end)
        gf, gwt = tag >> 3, tag & 7
        if gf == 1 and gwt == 2:
            npos, nend = _pb_read_len_bounds(buf, pos, end)
            pos = nend
            op_type = ""
            has_embed = False
            embed_mode = 0
            ctx_slice: Optional[tuple[int, int]] = None
            ep_sdk_slice: Optional[tuple[int, int]] = None
            while npos < nend:
                ntag, npos = _pb_read_varint(buf, npos, nend)
                nf, nwt = ntag >> 3, ntag & 7
                if nf == 4 and nwt == 2:
                    s_start, s_end = _pb_read_len_bounds(buf, npos, nend)
                    npos = s_end
                    if (s_end - s_start) <= 256:
                        op_type = bytes(buf[s_start:s_end]).decode("utf-8", errors="replace")
                elif nf == 5 and nwt == 2:
                    apos, aend = _pb_read_len_bounds(buf, npos, nend)
                    npos = aend
                    aname = ""
                    ai: Optional[int] = None
                    aslice: Optional[tuple[int, int]] = None
                    while apos < aend:
                        atag, apos = _pb_read_varint(buf, apos, aend)
                        af, awt = atag >> 3, atag & 7
                        if af == 1 and awt == 2:
                            s_start, s_end = _pb_read_len_bounds(buf, apos, aend)
                            apos = s_end
                            if (s_end - s_start) <= 256:
                                aname = bytes(buf[s_start:s_end]).decode("utf-8", errors="replace")
                        elif af == 3 and awt == 0:
                            ai, apos = _pb_read_varint(buf, apos, aend)
                        elif af == 4 and awt == 2:
                            # Zero-copy slice: skip decoding 222 MiB embedded payloads!
                            s_start, s_end = _pb_read_len_bounds(buf, apos, aend)
                            aslice = (s_start, s_end)
                            apos = s_end
                        elif af in (5, 10) and awt == 2:
                            t_start, t_end = _pb_read_len_bounds(buf, apos, aend)
                            _pb_scan_tensor(buf, t_start, t_end, refs)
                            apos = t_end
                        elif af in (6, 11) and awt == 2:
                            g_start, g_end = _pb_read_len_bounds(buf, apos, aend)
                            _pb_scan_graph(
                                buf, g_start, g_end, refs, ep_sdks, ep_count, lm_max_seq_out, depth + 1, batch
                            )
                            apos = g_end
                        elif af in (22, 23) and awt == 2:
                            st_start, st_end = _pb_read_len_bounds(buf, apos, aend)
                            _pb_scan_sparse_tensor(buf, st_start, st_end, refs)
                            apos = st_end
                        else:
                            apos = _pb_skip(buf, apos, aend, awt)
                    if aname == "embed_mode" and ai is not None:
                        has_embed = True
                        embed_mode = ai
                    elif aname == "ep_cache_context" and aslice is not None:
                        ctx_slice = aslice
                    elif aname == "ep_sdk_version" and aslice is not None:
                        ep_sdk_slice = aslice
                else:
                    npos = _pb_skip(buf, npos, nend, nwt)
            if op_type == "EPContext":
                ep_count[0] += 1
                if not has_embed or embed_mode == 0:
                    if (
                        ctx_slice is None
                        or ctx_slice[1] <= ctx_slice[0]
                        or (ctx_slice[1] - ctx_slice[0]) > 256
                    ):
                        raise ValueError("EPContext(embed_mode=0) missing or invalid ep_cache_context")
                    refs.add(bytes(buf[ctx_slice[0] : ctx_slice[1]]).decode("utf-8", errors="replace"))
                if (
                    ep_sdk_slice is None
                    or ep_sdk_slice[1] <= ep_sdk_slice[0]
                    or (ep_sdk_slice[1] - ep_sdk_slice[0]) > 128
                ):
                    raise ValueError(
                        "EPContext node missing or invalid ep_sdk_version attribute"
                    )
                raw_sdk = bytes(buf[ep_sdk_slice[0] : ep_sdk_slice[1]]).decode(
                    "utf-8", errors="replace"
                )
                ep_sdks.append(normalize_qnn_sdk_version(raw_sdk))
        elif gf == 5 and gwt == 2:
            t_start, t_end = _pb_read_len_bounds(buf, pos, end)
            _pb_scan_tensor(buf, t_start, t_end, refs)
            pos = t_end
        elif gf == 11 and gwt == 2 and depth == 0:
            v_start, v_end = _pb_read_len_bounds(buf, pos, end)
            found = _pb_scan_value_info_for_k_in_0(buf, v_start, v_end, batch)
            if found is not None:
                lm_max_seq_out[0] = found
            pos = v_end
        elif gf == 15 and gwt == 2:
            st_start, st_end = _pb_read_len_bounds(buf, pos, end)
            _pb_scan_sparse_tensor(buf, st_start, st_end, refs)
            pos = st_end
        else:
            pos = _pb_skip(buf, pos, end, gwt)


def _pb_scan_metadata_prop(buf: memoryview, start: int, end: int) -> tuple[str, str]:
    pos = start
    key = ""
    val = ""
    while pos < end:
        tag, pos = _pb_read_varint(buf, pos, end)
        f, wt = tag >> 3, tag & 7
        if f in (1, 2) and wt == 2:
            s_start, s_end = _pb_read_len_bounds(buf, pos, end)
            pos = s_end
            if (s_end - s_start) <= 512:
                sv = bytes(buf[s_start:s_end]).decode("utf-8", errors="replace")
                if f == 1:
                    key = sv
                else:
                    val = sv
        else:
            pos = _pb_skip(buf, pos, end, wt)
    return key, val


def read_onnx_metadata_props(onnx_path: Path) -> Dict[str, str]:
    """Zero-copy mmap scan of ONNX ModelProto field 14 (`metadata_props`) without reading graph weights."""
    open_flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(str(onnx_path), open_flags)
    except OSError as exc:
        raise ValueError(f"Refusing unreadable or symlink ONNX file {onnx_path}: {exc}") from exc
    props: Dict[str, str] = {}
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"Refusing non-regular ONNX file: {onnx_path}")
        size = st.st_size
        if size <= 0 or size > 2 * 1024 * 1024 * 1024:
            raise ValueError(f"Invalid ONNX file size ({size} bytes): {onnx_path}")
        mm = mmap.mmap(fd, 0, access=mmap.ACCESS_READ)
        try:
            view = memoryview(mm)
            try:
                pos = 0
                while pos < size:
                    tag, pos = _pb_read_varint(view, pos, size)
                    field, wt = tag >> 3, tag & 7
                    if field == 14 and wt == 2:
                        m_start, m_end = _pb_read_len_bounds(view, pos, size)
                        k, v = _pb_scan_metadata_prop(view, m_start, m_end)
                        if k:
                            props[k] = v
                        pos = m_end
                    else:
                        pos = _pb_skip(view, pos, size, wt)
            finally:
                view.release()
        finally:
            mm.close()
    finally:
        os.close(fd)
    return props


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


def inspect_onnx_ctx_file(onnx_path: Path) -> OnnxCtxMetadata:
    """Single-fd O_NOFOLLOW + fstat + zero-copy mmap scan for ONNX IR, EPContext SDK version, and external refs."""
    open_flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(str(onnx_path), open_flags)
    except OSError as exc:
        raise ValueError(f"Refusing unreadable or symlink ONNX file {onnx_path}: {exc}") from exc
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"Refusing non-regular ONNX file: {onnx_path}")
        size = st.st_size
        if size <= 0 or size > 2 * 1024 * 1024 * 1024:
            raise ValueError(f"Invalid ONNX file size ({size} bytes): {onnx_path}")
        mm = mmap.mmap(fd, 0, access=mmap.ACCESS_READ)
        try:
            view = memoryview(mm)
            try:
                refs: set[str] = set()
                ep_sdks: List[str] = []
                ep_count = [0]
                lm_max_seq_out: List[Optional[int]] = [None]
                ir_version: Optional[int] = None
                residual_layout: Optional[str] = None
                pos = 0
                saw_graph = False
                while pos < size:
                    tag, pos = _pb_read_varint(view, pos, size)
                    field, wt = tag >> 3, tag & 7
                    if field == 1 and wt == 0:
                        ir_version, pos = _pb_read_varint(view, pos, size)
                    elif field == 7 and wt == 2:
                        g_start, g_end = _pb_read_len_bounds(view, pos, size)
                        batch = 4 if onnx_path.name.endswith(".b4.ctx.onnx") else 1
                        _pb_scan_graph(view, g_start, g_end, refs, ep_sdks, ep_count,
                                       lm_max_seq_out, 0, batch)
                        pos = g_end
                        saw_graph = True
                    elif field == 14 and wt == 2:
                        m_start, m_end = _pb_read_len_bounds(view, pos, size)
                        k, v = _pb_scan_metadata_prop(view, m_start, m_end)
                        if k == layout.PF16_RESIDUAL_LAYOUT_KEY:
                            residual_layout = v
                        pos = m_end
                    else:
                        pos = _pb_skip(view, pos, size, wt)
            finally:
                view.release()
        finally:
            mm.close()
    finally:
        os.close(fd)
    if not saw_graph:
        raise ValueError(f"ONNX file missing GraphProto: {onnx_path}")
    if ir_version is None or ir_version <= 0:
        raise ValueError(f"ONNX file missing valid ir_version: {onnx_path}")
    return OnnxCtxMetadata(
        ir_version=ir_version,
        ep_sdk_versions=tuple(sorted(set(ep_sdks))),
        ep_context_count=ep_count[0],
        external_refs=tuple(sorted(refs)),
        lm_max_seq=lm_max_seq_out[0],
        residual_layout=residual_layout,
    )


def extract_onnx_external_refs(onnx_path: Path) -> List[str]:
    """Zero-copy mmap scan for all ONNX external file references (supports 200+ MiB embedded contexts)."""
    return list(inspect_onnx_ctx_file(onnx_path).external_refs)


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
        lm = is_lm_subgraph(sg)
        if lm and not target.native_w4a16:
            raise ValueError(
                f"Subgraph '{sg}' requires native W4A16 (unsupported on {target.name})."
            )
        ctx_main = out_dir / f"{sg}.ctx.onnx"
        ctx_pf16 = out_dir / f"{sg}.pf16.ctx.onnx"
        if ctx_pf16.exists() and not ctx_main.exists():
            raise FileNotFoundError(
                f"Orphan sibling prefill context {ctx_pf16.name} without primary {ctx_main.name}"
            )
        if not ctx_main.exists():
            raise FileNotFoundError(f"Compiled context missing in {out_dir}: {ctx_main.name}")
        if ctx_pf16.exists():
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
    return jobs


def build_accel_bundle_manifest(
    out_dir: Path,
    target: HexagonTarget,
    jobs: Sequence[CompileJob],
    model_fp: str,
    opt_mode: str = "3",
    max_ir_version: int = ANDROID_COMPAT_IR_VERSION,
    qnn_sdk_version: Optional[str] = None,
) -> Dict[str, Any]:
    """Build runtime-verified `accel_bundle_manifest.json` from REAL graph metadata.

    Reads actual `ir_version` and `EPContext.ep_sdk_version` from every `.ctx.onnx` / `.pf16.ctx.onnx`,
    cross-checks them against deployment compatibility policy (IR ceiling),
    and refuses unknown/unparseable SDK versions rather than fabricating defaults.
    """
    explicit_sdk: Optional[str] = (
        normalize_qnn_sdk_version(qnn_sdk_version)
        if qnn_sdk_version is not None and qnn_sdk_version.strip() != ""
        else None
    )
    bundle_ir_versions: set[int] = set()
    bundle_sdk_versions: set[str] = set()
    bundle_lm_max_seqs: set[int] = set()
    subgraphs: Dict[str, Any] = {}

    for job in jobs:
        files: Dict[str, str] = {}
        job_paths = _job_artifact_paths(out_dir, job)
        for p in job_paths:
            if p.is_symlink() or not p.is_file():
                raise ValueError(f"Refusing symlink or non-regular artifact: {p}")
            if not _is_safe_bundle_filename(p.name):
                raise ValueError(f"Unsafe artifact filename: {p.name}")
            files[p.name] = sha256_file(p)

        sg_ir_versions: set[int] = set()
        sg_sdk_versions: set[str] = set()
        sg_lm_max_seqs: set[int] = set()
        for out_ctx in job.outputs:
            if not out_ctx.exists():
                raise FileNotFoundError(f"Expected compiled context missing: {out_ctx}")
            meta = inspect_onnx_ctx_file(out_ctx)
            if job.kind == "full_npu_b4" and meta.external_refs != (layout.WEIGHTS[job.subgraph],):
                raise ValueError(f"{out_ctx.name} must share {job.subgraph}.ctx_qnn.bin")
            if job.is_lm:
                if meta.lm_max_seq is None:
                    raise ValueError(
                        f"LM graph {out_ctx.name} is missing a valid static FLOAT k_in_0 "
                        f"[{4 if out_ctx.name.endswith('.b4.ctx.onnx') else 1}, 2, 64..4096, 128] input descriptor"
                    )
                sg_lm_max_seqs.add(meta.lm_max_seq)
            if meta.ir_version > max_ir_version:
                raise ValueError(
                    f"Graph {out_ctx.name} has actual ONNX ir_version={meta.ir_version} > "
                    f"deployment ceiling {max_ir_version} (Android ORT 1.29 compat). "
                    f"Re-export with capped ir_version <= {max_ir_version} before migrating."
                )
            sg_ir_versions.add(meta.ir_version)
            if meta.ep_context_count <= 0:
                raise ValueError(
                    f"Graph {out_ctx.name} contains zero EPContext nodes; refusing non-compiled ONNX as QNN ctx bundle"
                )
            if len(meta.ep_sdk_versions) != 1:
                raise ValueError(
                    f"Graph {out_ctx.name} mixes multiple EPContext SDK versions: {meta.ep_sdk_versions}"
                )
            actual_sdk = meta.ep_sdk_versions[0]
            if (
                job.is_lm
                and out_ctx.name.endswith(".pf16.ctx.onnx")
                and _parse_major_minor(actual_sdk) == (2, 53)
                and meta.residual_layout != layout.PF16_RESIDUAL_LAYOUT_VALUE
            ):
                raise ValueError(
                    f"Graph {out_ctx.name} compiled with QNN {actual_sdk} is missing verified 4D "
                    f"residual layout metadata ({layout.PF16_RESIDUAL_LAYOUT_KEY}={layout.PF16_RESIDUAL_LAYOUT_VALUE!r})"
                )
            if explicit_sdk is not None and actual_sdk != explicit_sdk:
                raise ValueError(
                    f"Graph {out_ctx.name} actual ep_sdk_version={actual_sdk} conflicts with "
                    f"explicit --qnn-sdk-version={explicit_sdk}"
                )
            sg_sdk_versions.add(actual_sdk)

            for ext_name in meta.external_refs:
                if not _is_safe_bundle_filename(ext_name):
                    raise ValueError(f"Unsafe external weight reference {ext_name!r} in {out_ctx.name}")
                ext_path = out_dir / ext_name
                if ext_path.is_symlink() or not ext_path.is_file():
                    raise FileNotFoundError(
                        f"External weight {ext_name!r} referenced by {out_ctx.name} is missing or a symlink"
                    )
                files[ext_name] = sha256_file(ext_path)

        if len(sg_ir_versions) != 1:
            raise ValueError(
                f"Subgraph {job.subgraph} siblings disagree on ONNX ir_version: {sorted(sg_ir_versions)}"
            )
        if len(sg_sdk_versions) != 1:
            raise ValueError(
                f"Subgraph {job.subgraph} siblings disagree on QNN SDK version: {sorted(sg_sdk_versions)}"
            )
        if len(sg_lm_max_seqs) > 1:
            raise ValueError(
                f"Subgraph {job.subgraph} siblings disagree on LM static KV max_seq: {sorted(sg_lm_max_seqs)}"
            )
        bundle_lm_max_seqs.update(sg_lm_max_seqs)
        sg_ir = next(iter(sg_ir_versions))
        sg_sdk = next(iter(sg_sdk_versions))
        bundle_ir_versions.add(sg_ir)
        bundle_sdk_versions.add(sg_sdk)
        if job.kind == "full_npu_b4":
            # Runtime looks up B4 separately. PF16 stays with B1.
            b4 = job.outputs[-1].name
            shared = layout.WEIGHTS[job.subgraph]
            subgraphs[b4.removesuffix(".ctx.onnx")] = {
                "onnx_ir_version": sg_ir,
                "qnn_sdk_version": sg_sdk,
                "files": {b4: files.pop(b4), shared: files[shared]},
            }
        subgraphs[job.subgraph] = {
            "onnx_ir_version": sg_ir,
            "qnn_sdk_version": sg_sdk,
            "files": dict(sorted(files.items())),
        }

    if not bundle_ir_versions or not bundle_sdk_versions:
        raise ValueError("Cannot build accel_bundle_manifest.json for empty job set")
    bundle_ir = max(bundle_ir_versions)
    bundle_sdk = (
        next(iter(bundle_sdk_versions))
        if len(bundle_sdk_versions) == 1
        else sorted(bundle_sdk_versions)[-1]
    )
    if len(bundle_lm_max_seqs) > 1:
        raise ValueError(
            f"Bundle LM subgraphs disagree on static KV max_seq: {sorted(bundle_lm_max_seqs)}"
        )
    compile_options: Dict[str, Any] = {
        "htp_arch": target.name,
        "opt_mode": str(opt_mode),
        "fp16_precision": True,
        "onnx_ir_version": int(bundle_ir),
    }
    if len(bundle_lm_max_seqs) == 1:
        compile_options["lm_max_seq"] = int(next(iter(bundle_lm_max_seqs)))
    return {
        "schema_version": 1,
        "runtime_abi": 3,
        "backend_id": "qnn",
        "target_tag": f"qnn:{target.name}",
        "model_fp": model_fp,
        "compile_options": compile_options,
        "runtime_compat": {
            "qnn_sdk_version": bundle_sdk,
        },
        "subgraphs": subgraphs,
    }


def build_manifest(
    out_dir: Path,
    target: HexagonTarget,
    jobs: Sequence[CompileJob],
    ort_version: str,
    ort_qnn_pkg_version: str,
    qnn_sdk_version: str,
    ir_version: int,
) -> Dict[str, Any]:
    """Inventory only the `.ctx.onnx` and `.bin` artifacts produced for `jobs`."""
    scoped: Dict[str, Path] = {}
    for job in jobs:
        for p in _job_artifact_paths(out_dir, job):
            scoped[p.name] = p

    artifacts: List[Dict[str, Any]] = [
        {
            "name": name,
            "bytes": p.stat().st_size,
            "sha256": sha256_file(p),
        }
        for name, p in sorted(scoped.items())
    ]
    return {
        "schema": "bellbird.htp.manifest.v1",
        "target_arch": target.name,
        "htp_arch": target.htp_arch,
        "soc_model": target.soc_model,
        "native_w4a16": target.native_w4a16,
        "onnxruntime_version": ort_version,
        "onnxruntime_qnn_version": ort_qnn_pkg_version,
        "qnn_sdk_version": qnn_sdk_version,
        "onnx_ir_version": ir_version,
        "artifacts": artifacts,
    }


def map_ort_qnn_to_sdk_version(ort_qnn_pkg_version: Optional[str]) -> Optional[str]:
    """Map known `onnxruntime-qnn` wheel releases to their bundled Qualcomm QNN SDK version."""
    if not ort_qnn_pkg_version:
        return None
    mm = _parse_major_minor(ort_qnn_pkg_version)
    if mm == (2, 9):
        return "2.53.0"
    if mm == (2, 4):
        return "2.48.0"
    return None


def _detect_qnn_versions() -> Tuple[str, Optional[str]]:
    """Detect installed `onnxruntime-qnn` wheel version and mapped QNN SDK version."""
    try:
        import importlib.metadata as md

        pkg_ver = md.version("onnxruntime-qnn")
        return pkg_ver, map_ort_qnn_to_sdk_version(pkg_ver)
    except Exception:
        return "unknown", None


def cap_ir_version(ctx_onnx_path: Path, max_ir_version: int) -> bool:
    """Downgrade `.ctx.onnx` shell `ir_version` atomically if higher than `max_ir_version`."""
    import onnx

    model = onnx.load(str(ctx_onnx_path), load_external_data=False)
    if model.ir_version <= max_ir_version:
        return False
    model.ir_version = max_ir_version
    fd, tmp_name = tempfile.mkstemp(
        dir=str(ctx_onnx_path.parent),
        prefix=f".{ctx_onnx_path.name}.",
        suffix=".tmp",
    )
    os.close(fd)
    try:
        onnx.save(model, tmp_name)
        os.replace(tmp_name, ctx_onnx_path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return True


def stamp_onnx_metadata(onnx_path: Path, key: str, value: str) -> None:
    """Atomically set a `ModelProto.metadata_props` entry on a `.ctx.onnx` shell."""
    import onnx

    model = onnx.load(str(onnx_path), load_external_data=False)
    for entry in model.metadata_props:
        if entry.key == key:
            if entry.value == value:
                return
            entry.value = value
            break
    else:
        model.metadata_props.add(key=key, value=value)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(onnx_path.parent),
        prefix=f".{onnx_path.name}.",
        suffix=".tmp",
    )
    os.close(fd)
    try:
        onnx.save(model, tmp_name)
        os.replace(tmp_name, onnx_path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def check_export_receipt(in_dir: Path, jobs: Sequence[CompileJob], model_fp: str) -> Dict[str, Any]:
    from model_recipe import resolve, verify_export, verify_files

    receipt = json.loads((in_dir / "export-receipt.json").read_text(encoding="utf-8"))
    if receipt["model_fp"] != model_fp:
        raise ValueError("Export receipt model fingerprint mismatch")
    verify_export(receipt, *resolve(receipt["recipe"]["id"]))
    verify_files(receipt["onnx"], {p.name: p for job in jobs for p in job.inputs})
    return receipt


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
) -> Dict[str, Any]:
    validate_inputs_and_dirs(in_dir, out_dir, jobs)
    validate_pf16_inputs(jobs)
    export = None
    if any(j.kind == "full_npu_b4" for j in jobs):
        export = check_export_receipt(in_dir, jobs, model_fp)

    import onnxruntime as ort
    import onnxruntime_qnn as oq

    ort_qnn_pkg_ver, wheel_qnn_sdk_family = _detect_qnn_versions()

    qnn_dir = Path(oq.__file__).resolve().parent
    ep_lib = qnn_dir / "libonnxruntime_providers_qnn.so"
    ort.register_execution_provider_library("QNNExecutionProvider", str(ep_lib))
    qnn_devs = [d for d in ort.get_ep_devices() if d.ep_name == "QNNExecutionProvider"]
    if not qnn_devs:
        raise RuntimeError("No QNNExecutionProvider device registered on this host.")

    out_dir.mkdir(parents=True, exist_ok=True)

    for job in jobs:
        clear_previous_outputs(out_dir, job)
        t0 = time.time()

        if job.kind in ("lm_weight_shared", "full_npu_b4"):
            qnn_opts = {
                "backend_type": "htp",
                "soc_model": target.soc_model,
                "htp_arch": target.htp_arch,
                "htp_graph_finalization_optimization_mode": opt_mode,
                "enable_htp_fp16_precision": "1",
                "enable_htp_weight_sharing": "1",
            }
            if job.kind == "full_npu_b4" and not job.is_lm:
                del qnn_opts["htp_arch"]  # acoustic v3 uses soc_model alone
            with tempfile.TemporaryDirectory(dir=out_dir) as tmp:
                inputs = job.inputs
                if job.kind == "full_npu_b4" and job.is_lm:
                    b4 = Path(tmp) / job.outputs[-1].name.replace(".ctx.onnx", ".onnx")
                    derive_lm_b4(inputs[0], b4)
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
        else:
            qnn_opts = {
                "backend_type": "htp",
                "soc_model": target.soc_model,
                "htp_arch": target.htp_arch,
                "htp_graph_finalization_optimization_mode": opt_mode,
                "enable_htp_fp16_precision": "1",
            }
            so = ort.SessionOptions()
            so.intra_op_num_threads = intra_threads
            so.inter_op_num_threads = 1
            so.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
            so.add_session_config_entry("ep.context_enable", "1")
            so.add_session_config_entry("ep.context_embed_mode", "1")
            so.add_session_config_entry("ep.context_file_path", str(job.outputs[0]))
            so.add_provider_for_devices([qnn_devs[0]], qnn_opts)
            sess = ort.InferenceSession(str(job.inputs[0]), sess_options=so)
            del sess

        for out_ctx in job.outputs:
            cap_ir_version(out_ctx, ir_version)
            if job.is_lm and out_ctx.name.endswith(".pf16.ctx.onnx"):
                stamp_onnx_metadata(
                    out_ctx, layout.PF16_RESIDUAL_LAYOUT_KEY, layout.PF16_RESIDUAL_LAYOUT_VALUE
                )

        rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        print(
            f"[{job.subgraph} {target.name} {job.kind}] compiled in {time.time() - t0:.1f}s "
            f"| peak_rss={rss_mib:.1f} MiB",
            flush=True,
        )

    bundle: Optional[Dict[str, Any]] = None
    if model_fp:
        # `wheel_qnn_sdk_family` is ONLY a coarse wheel-family fallback (e.g. wheel 2.9.0 bundles
        # QNN 2.53.x). Extract the exact `EPContext.ep_sdk_version` from each compiled `.ctx.onnx`,
        # enforcing exact match only if user explicitly passed `--qnn-sdk-version`.
        bundle = build_accel_bundle_manifest(
            out_dir=out_dir,
            target=target,
            jobs=jobs,
            model_fp=model_fp,
            opt_mode=opt_mode,
            max_ir_version=ir_version,
            qnn_sdk_version=expected_qnn_sdk_version,
        )
        bundle_path = out_dir / "accel_bundle_manifest.json"
        bfd, tmp_bundle = tempfile.mkstemp(
            dir=str(out_dir), prefix=".accel_bundle_manifest.", suffix=".tmp"
        )
        os.close(bfd)
        try:
            Path(tmp_bundle).write_text(json.dumps(bundle, indent=2) + "\n", encoding="utf-8")
            os.replace(tmp_bundle, bundle_path)
        except Exception:
            if os.path.exists(tmp_bundle):
                os.unlink(tmp_bundle)
            raise
        print(f"Wrote runtime bundle manifest: {bundle_path}", flush=True)

    resolved_sdk_for_manifest = (
        bundle["runtime_compat"]["qnn_sdk_version"]
        if bundle is not None
        else (f"{wheel_qnn_sdk_family} (wheel-family)" if wheel_qnn_sdk_family else "unknown")
    )
    resolved_ir_for_manifest = (
        bundle["compile_options"]["onnx_ir_version"]
        if bundle is not None
        else ir_version
    )
    manifest = build_manifest(
        out_dir=out_dir,
        target=target,
        jobs=jobs,
        ort_version=ort.__version__,
        ort_qnn_pkg_version=ort_qnn_pkg_ver,
        qnn_sdk_version=resolved_sdk_for_manifest,
        ir_version=resolved_ir_for_manifest,
    )
    if export is not None:
        manifest["export"] = export
        manifest["compiler_sha256"] = sha256_file(Path(__file__))
    manifest_path = out_dir / "htp_manifest.json"
    fd, tmp_manifest = tempfile.mkstemp(
        dir=str(out_dir), prefix=".htp_manifest.", suffix=".tmp"
    )
    os.close(fd)
    try:
        Path(tmp_manifest).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp_manifest, manifest_path)
    except Exception:
        if os.path.exists(tmp_manifest):
            os.unlink(tmp_manifest)
        raise
    print(f"Wrote manifest: {manifest_path} ({len(manifest['artifacts'])} artifacts)", flush=True)
    return manifest


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Compile VoxCPM2 ONNX subgraphs offline into QNN HTP context binaries."
    )
    p.add_argument(
        "--arch",
        required=True,
        choices=sorted(HEXAGON_TARGETS.keys()),
        help="Target Hexagon architecture bucket (e.g. v75, v79, v81).",
    )
    p.add_argument("--profile", help="Optional registered SoC profile, e.g. voxcpm2-npu-sm8750")
    p.add_argument(
        "--in-dir",
        default=None,
        type=Path,
        help="Directory with exported .onnx graphs (optional with --emit-bundle-manifest-only).",
    )
    p.add_argument("--out-dir", required=True, type=Path, help="Output directory for .ctx.onnx/.bin.")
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
    target = resolve_target(args.arch, args.profile)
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
        f"native_w4a16={target.native_w4a16}, {target.example_socs})"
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
        bundle = build_accel_bundle_manifest(
            out_dir=args.out_dir,
            target=target,
            jobs=jobs,
            model_fp=model_fp,
            opt_mode=args.opt_mode,
            max_ir_version=args.ir_version,
            qnn_sdk_version=args.qnn_sdk_version,
        )
        bundle_path = args.out_dir / "accel_bundle_manifest.json"
        bfd, tmp_bundle = tempfile.mkstemp(
            dir=str(args.out_dir), prefix=".accel_bundle_manifest.", suffix=".tmp"
        )
        os.close(bfd)
        try:
            Path(tmp_bundle).write_text(json.dumps(bundle, indent=2) + "\n", encoding="utf-8")
            os.replace(tmp_bundle, bundle_path)
        except Exception:
            if os.path.exists(tmp_bundle):
                os.unlink(tmp_bundle)
            raise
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
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
