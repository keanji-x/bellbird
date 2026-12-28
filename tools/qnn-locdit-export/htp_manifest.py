"""ONNX context inspection, IR capping, and ABI v3 HTP bundle manifest helpers."""

from __future__ import annotations

import contextlib
import hashlib
import json
import mmap
import os
import re
import stat
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

from qnn_targets import HexagonTarget

import voxcpm_layout as layout
from voxcpm_layout import LM_SHARDS as DEFAULT_LM_SHARDS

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
    lm_kv_shape: Optional[Tuple[int, int, int]] = None
    has_k_in_0: bool = False
    residual_layout: Optional[str] = None


def _pb_read_varint(buf: memoryview, pos: int, end: int) -> tuple[int, int]:
    val = 0
    shift = 0
    while pos < end and shift < 64:
        b = buf[pos]
        pos += 1
        if shift == 63 and ((b & 0x80) != 0 or (b & 0xFE) != 0):
            raise ValueError("malformed or overflowing protobuf varint")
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


def _pb_scan_value_info_for_k_in_0(
    buf: memoryview, start: int, end: int, batch: int
) -> Tuple[bool, Optional[Tuple[int, int, int]]]:
    """Parse ValueInfoProto for `k_in_0`; return `(is_k_in_0, (kv_heads, max_seq, head_dim) | None)`."""
    pos = start
    name = ""
    type_bounds_list: List[tuple[int, int]] = []
    while pos < end:
        tag, pos = _pb_read_varint(buf, pos, end)
        f, wt = tag >> 3, tag & 7
        if f == 1 and wt == 2:
            s_start, s_end = _pb_read_len_bounds(buf, pos, end)
            pos = s_end
            if (s_end - s_start) <= 64:
                name = bytes(buf[s_start:s_end]).decode("utf-8", errors="replace")
        elif f == 2 and wt == 2:
            tb = _pb_read_len_bounds(buf, pos, end)
            type_bounds_list.append(tb)
            pos = tb[1]
        else:
            pos = _pb_skip(buf, pos, end, wt)
    if name != "k_in_0":
        return False, None
    if not type_bounds_list:
        return True, None
    # TypeProto -> field 1: TypeProto.Tensor (merge repeated `type` submessages)
    tensor_bounds_list: List[tuple[int, int]] = []
    for tpos, tend in type_bounds_list:
        while tpos < tend:
            tag, tpos = _pb_read_varint(buf, tpos, tend)
            f, wt = tag >> 3, tag & 7
            if f == 1 and wt == 2:
                tb = _pb_read_len_bounds(buf, tpos, tend)
                tensor_bounds_list.append(tb)
                tpos = tb[1]
            else:
                tpos = _pb_skip(buf, tpos, tend, wt)
    if not tensor_bounds_list:
        return True, None
    # TypeProto.Tensor -> field 1: elem_type (1 = FLOAT), field 2: TensorShapeProto (merge repeats)
    elem_type: Optional[int] = None
    elem_type_conflict = False
    shape_bounds_list: List[tuple[int, int]] = []
    for spos, send in tensor_bounds_list:
        while spos < send:
            tag, spos = _pb_read_varint(buf, spos, send)
            f, wt = tag >> 3, tag & 7
            if f == 1 and wt == 0:
                et, spos = _pb_read_varint(buf, spos, send)
                if elem_type is not None and elem_type != et:
                    elem_type_conflict = True
                elem_type = et
            elif f == 2 and wt == 2:
                shape_bounds = _pb_read_len_bounds(buf, spos, send)
                shape_bounds_list.append(shape_bounds)
                spos = shape_bounds[1]
            else:
                spos = _pb_skip(buf, spos, send, wt)
    if elem_type_conflict or elem_type != 1 or not shape_bounds_list:
        return True, None
    # TensorShapeProto -> repeated field 1: Dimension { field 1: dim_value, field 2: dim_param }
    dims: List[Optional[int]] = []
    for dpos, dend in shape_bounds_list:
        while dpos < dend:
            tag, dpos = _pb_read_varint(buf, dpos, dend)
            f, wt = tag >> 3, tag & 7
            if f == 1 and wt == 2:
                dim_start, dim_end = _pb_read_len_bounds(buf, dpos, dend)
                dpos = dim_end
                dim_val: Optional[int] = None
                dim_val_count = 0
                has_dim_param = False
                p = dim_start
                while p < dim_end:
                    dtag, p = _pb_read_varint(buf, p, dim_end)
                    df, dwt = dtag >> 3, dtag & 7
                    if df == 1 and dwt == 0:
                        dim_val, p = _pb_read_varint(buf, p, dim_end)
                        dim_val_count += 1
                    elif df == 2 and dwt == 2:
                        has_dim_param = True
                        p = _pb_skip(buf, p, dim_end, dwt)
                    else:
                        p = _pb_skip(buf, p, dim_end, dwt)
                if (
                    has_dim_param
                    or dim_val_count != 1
                    or dim_val is None
                    or not (1 <= dim_val < (1 << 63))
                ):
                    dims.append(None)
                else:
                    dims.append(int(dim_val))
            else:
                dpos = _pb_skip(buf, dpos, dend, wt)
    if (
        len(dims) == 4
        and dims[0] == batch
        and dims[1] is not None
        and dims[2] is not None
        and 64 <= dims[2] <= 4096
        and dims[3] is not None
    ):
        return True, (dims[1], dims[2], dims[3])
    return True, None


def _pb_scan_graph(
    buf: memoryview,
    start: int,
    end: int,
    refs: set[str],
    ep_sdks: List[str],
    ep_count: List[int],
    lm_kv_shape_out: List[Optional[Tuple[int, int, int]]],
    k_in_0_count_out: List[int],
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
                                buf, g_start, g_end, refs, ep_sdks, ep_count,
                                lm_kv_shape_out, k_in_0_count_out, depth + 1, batch,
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
            is_k_in_0, found = _pb_scan_value_info_for_k_in_0(buf, v_start, v_end, batch)
            if is_k_in_0:
                k_in_0_count_out[0] += 1
                lm_kv_shape_out[0] = found if k_in_0_count_out[0] == 1 else None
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


@contextlib.contextmanager
def _open_onnx_mmap(onnx_path: Path) -> Iterator[Tuple[memoryview, int]]:
    """Open a regular non-symlink ONNX file read-only as a zero-copy mmap `memoryview`."""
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
                yield view, size
            finally:
                view.release()
        finally:
            mm.close()
    finally:
        os.close(fd)


def read_onnx_metadata_props(onnx_path: Path) -> Dict[str, str]:
    """Zero-copy mmap scan of ONNX ModelProto field 14 (`metadata_props`) without reading graph weights."""
    props: Dict[str, str] = {}
    with _open_onnx_mmap(onnx_path) as (view, size):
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
    return props


def inspect_onnx_ctx_file(onnx_path: Path) -> OnnxCtxMetadata:
    """Single-fd O_NOFOLLOW + fstat + zero-copy mmap scan for ONNX IR, EPContext SDK version, and external refs."""
    refs: set[str] = set()
    ep_sdks: List[str] = []
    ep_count = [0]
    lm_kv_shape_out: List[Optional[Tuple[int, int, int]]] = [None]
    k_in_0_count_out: List[int] = [0]
    ir_version: Optional[int] = None
    residual_layout: Optional[str] = None
    saw_graph = False
    with _open_onnx_mmap(onnx_path) as (view, size):
        pos = 0
        while pos < size:
            tag, pos = _pb_read_varint(view, pos, size)
            field, wt = tag >> 3, tag & 7
            if field == 1 and wt == 0:
                ir_version, pos = _pb_read_varint(view, pos, size)
            elif field == 7 and wt == 2:
                g_start, g_end = _pb_read_len_bounds(view, pos, size)
                batch = 4 if onnx_path.name.endswith(".b4.ctx.onnx") else 1
                _pb_scan_graph(view, g_start, g_end, refs, ep_sdks, ep_count,
                               lm_kv_shape_out, k_in_0_count_out, 0, batch)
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
    if not saw_graph:
        raise ValueError(f"ONNX file missing GraphProto: {onnx_path}")
    if ir_version is None or ir_version <= 0:
        raise ValueError(f"ONNX file missing valid ir_version: {onnx_path}")
    kv_shape = lm_kv_shape_out[0] if k_in_0_count_out[0] == 1 else None
    return OnnxCtxMetadata(
        ir_version=ir_version,
        ep_sdk_versions=tuple(sorted(set(ep_sdks))),
        ep_context_count=ep_count[0],
        external_refs=tuple(sorted(refs)),
        lm_max_seq=kv_shape[1] if kv_shape is not None else None,
        lm_kv_shape=kv_shape,
        has_k_in_0=k_in_0_count_out[0] > 0,
        residual_layout=residual_layout,
    )


def extract_onnx_external_refs(onnx_path: Path) -> List[str]:
    """Zero-copy mmap scan for all ONNX external file references (supports 200+ MiB embedded contexts)."""
    return list(inspect_onnx_ctx_file(onnx_path).external_refs)


@dataclass(frozen=True)
class VerifiedBundleArtifacts:
    """Verified per-subgraph artifact inventory and cross-graph compatibility facts."""

    subgraphs: Dict[str, Any]
    onnx_ir_version: int
    qnn_sdk_version: str
    lm_max_seqs: Tuple[int, ...]


def verify_compiled_subgraph_artifacts(
    out_dir: Path,
    target: HexagonTarget,
    jobs: Sequence[CompileJob],
    *,
    max_ir_version: int = ANDROID_COMPAT_IR_VERSION,
    qnn_sdk_version: Optional[str] = None,
) -> VerifiedBundleArtifacts:
    """Verify compiled `.ctx.onnx` graphs and external weights against deployment invariants.

    Reads actual `ir_version`, `EPContext` counts, `ep_sdk_version`, and external weight references
    from every compiled context file, enforcing IR ceilings, external weight existence, sibling
    IR/SDK/KV consistency, and optional explicit SDK matching.
    """
    explicit_sdk: Optional[str] = (
        normalize_qnn_sdk_version(qnn_sdk_version)
        if qnn_sdk_version is not None and qnn_sdk_version.strip() != ""
        else None
    )
    bundle_ir_versions: set[int] = set()
    bundle_sdk_versions: set[str] = set()
    bundle_lm_max_seqs: set[int] = set()
    logical_kv_shapes: Dict[str, Tuple[int, int, int]] = {}
    subgraphs: Dict[str, Any] = {}

    for job in jobs:
        logical_sg = job.subgraph.removesuffix(".pf16").removesuffix(".b4")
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
        sg_lm_kv_shapes: set[Tuple[int, int, int]] = set()
        for out_ctx in job.outputs:
            if not out_ctx.exists():
                raise FileNotFoundError(f"Expected compiled context missing: {out_ctx}")
            meta = inspect_onnx_ctx_file(out_ctx)
            if job.kind == "full_npu_b4" and meta.external_refs != (layout.WEIGHTS[job.subgraph],):
                raise ValueError(f"{out_ctx.name} must share {job.subgraph}.ctx_qnn.bin")
            if (meta.has_k_in_0 or meta.lm_kv_shape is not None) and not target.native_w4a16:
                raise ValueError(
                    f"KV-stateful LM graph {out_ctx.name} requires native W4A16 Hexagon target (v73+), "
                    f"but target is {target.name!r} ({target.example_socs})."
                )
            if (job.is_lm or meta.has_k_in_0) and meta.lm_kv_shape is None:
                raise ValueError(
                    f"LM graph {out_ctx.name} is missing a valid static FLOAT k_in_0 "
                    f"[{4 if out_ctx.name.endswith('.b4.ctx.onnx') else 1}, >=1, 64..4096, >=1] input descriptor"
                )
            if meta.lm_kv_shape is not None:
                sg_lm_kv_shapes.add(meta.lm_kv_shape)
                sg_lm_max_seqs.add(meta.lm_kv_shape[1])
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
        if len(sg_lm_kv_shapes) > 1:
            raise ValueError(
                f"Subgraph {job.subgraph} siblings disagree on LM static KV shape: {sorted(sg_lm_kv_shapes)}"
            )
        if sg_lm_kv_shapes:
            sg_kv_shape = next(iter(sg_lm_kv_shapes))
            prev_logical = logical_kv_shapes.get(logical_sg)
            if prev_logical is not None and prev_logical != sg_kv_shape:
                raise ValueError(
                    f"Logical subgraph {logical_sg!r} siblings disagree on LM static KV shape: "
                    f"{prev_logical} vs {sg_kv_shape}"
                )
            logical_kv_shapes[logical_sg] = sg_kv_shape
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
    return VerifiedBundleArtifacts(
        subgraphs=subgraphs,
        onnx_ir_version=int(bundle_ir),
        qnn_sdk_version=bundle_sdk,
        lm_max_seqs=tuple(sorted(bundle_lm_max_seqs)),
    )


def build_accel_bundle_manifest(
    out_dir: Path,
    target: HexagonTarget,
    jobs: Sequence[CompileJob],
    model_fp: str,
    opt_mode: str = "3",
    max_ir_version: int = ANDROID_COMPAT_IR_VERSION,
    qnn_sdk_version: Optional[str] = None,
    *,
    _verified: Optional[VerifiedBundleArtifacts] = None,
) -> Dict[str, Any]:
    """Build runtime-verified `accel_bundle_manifest.json` from REAL graph metadata.

    Reads actual `ir_version` and `EPContext.ep_sdk_version` from every `.ctx.onnx` / `.pf16.ctx.onnx`,
    cross-checks them against deployment compatibility policy (IR ceiling),
    and refuses unknown/unparseable SDK versions rather than fabricating defaults.
    """
    verified = _verified or verify_compiled_subgraph_artifacts(
        out_dir=out_dir,
        target=target,
        jobs=jobs,
        max_ir_version=max_ir_version,
        qnn_sdk_version=qnn_sdk_version,
    )
    compile_options: Dict[str, Any] = {
        "htp_arch": target.name,
        "opt_mode": str(opt_mode),
        "fp16_precision": True,
        "onnx_ir_version": verified.onnx_ir_version,
    }
    if len(verified.lm_max_seqs) == 1:
        compile_options["lm_max_seq"] = int(verified.lm_max_seqs[0])
    return {
        "schema_version": 1,
        "runtime_abi": 3,
        "backend_id": "qnn",
        "target_tag": f"qnn:{target.name}",
        "model_fp": model_fp,
        "compile_options": compile_options,
        "runtime_compat": {
            "qnn_sdk_version": verified.qnn_sdk_version,
        },
        "subgraphs": verified.subgraphs,
    }


def build_manifest(
    out_dir: Path,
    target: HexagonTarget,
    jobs: Sequence[CompileJob],
    ort_version: str,
    ort_qnn_pkg_version: str,
    qnn_sdk_version: str,
    ir_version: int,
    vtcm_mb: int = 0,
    *,
    _verified: Optional[VerifiedBundleArtifacts] = None,
) -> Dict[str, Any]:
    """Inventory only the `.ctx.onnx` and `.bin` artifacts produced for `jobs`."""
    scoped: Dict[str, Path] = {}
    for job in jobs:
        for p in _job_artifact_paths(out_dir, job):
            scoped[p.name] = p
    if _verified is not None:
        for sg_entry in _verified.subgraphs.values():
            for name in sg_entry.get("files", ()):
                if name not in scoped:
                    p = out_dir / name
                    if p.is_file() and not p.is_symlink():
                        scoped[name] = p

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
        "vtcm_mb": int(vtcm_mb),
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


def resolve_ort_htp_arch(
    target_htp_arch: str,
    ort_qnn_pkg_version: Optional[str],
) -> Optional[str]:
    """Return the `htp_arch` EP option to pass, or `None` to omit it and rely on `soc_model`.

    - Empty/whitespace or non-positive (`<= 0`) architecture values return `None` so callers
      never pass an unset/zero `htp_arch` option to ORT QNN EP.
    - ORT QNN EP <= 2.4.x cannot parse `htp_arch >= 79` (fails/warns).
    - ORT QNN EP <= 2.9.x `ParseHtpArchitecture()` only parses up to `"81"`; passing `"85"` emits
      a warning and ignores it, whereas omitting `htp_arch` compiles cleanly via `soc_model`.
    - Unknown/unparseable versions omit `htp_arch` conservatively for `>= 85` while preserving
      explicit `htp_arch` for `<= 81` and future `> 2.9.x` releases.
    """
    if target_htp_arch is None:
        return None
    raw = str(target_htp_arch).strip()
    if not raw:
        return None
    try:
        arch = int(raw)
    except (TypeError, ValueError):
        return target_htp_arch
    if arch <= 0:
        return None
    mm = _parse_major_minor(ort_qnn_pkg_version) if ort_qnn_pkg_version else None
    if mm is not None:
        if mm <= (2, 4) and arch >= 79:
            return None
        if mm <= (2, 9) and arch >= 85:
            return None
        return str(arch)
    if arch >= 85:
        return None
    return str(arch)


def _detect_qnn_versions() -> Tuple[str, Optional[str]]:
    """Detect installed `onnxruntime-qnn` wheel version and mapped QNN SDK version."""
    try:
        import importlib.metadata as md

        pkg_ver = md.version("onnxruntime-qnn")
        return pkg_ver, map_ort_qnn_to_sdk_version(pkg_ver)
    except Exception:
        return "unknown", None


def _atomic_save_onnx(model: Any, target_path: Path) -> None:
    fd, tmp_name = tempfile.mkstemp(
        dir=str(target_path.parent),
        prefix=f".{target_path.name}.",
        suffix=".tmp",
    )
    f = None
    try:
        # Write protobuf bytes directly through the mkstemp fd: onnx.save() passes
        # `f.name` (an int for os.fdopen objects) to os.path.abspath() in onnx 1.24+.
        f = os.fdopen(fd, "wb")
        with f:
            f.write(model.SerializeToString())
        os.replace(tmp_name, target_path)
    except Exception:
        if f is None:
            os.close(fd)
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    fd, tmp_name = tempfile.mkstemp(
        dir=str(path.parent),
        prefix=f".{path.stem}.",
        suffix=".tmp",
    )
    f = None
    try:
        f = os.fdopen(fd, "w", encoding="utf-8")
        with f:
            f.write(json.dumps(payload, indent=2) + "\n")
        os.replace(tmp_name, path)
    except Exception:
        if f is None:
            os.close(fd)
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def cap_ir_version(ctx_onnx_path: Path, max_ir_version: int) -> bool:
    """Downgrade `.ctx.onnx` shell `ir_version` atomically if higher than `max_ir_version`."""
    import onnx

    model = onnx.load(str(ctx_onnx_path), load_external_data=False)
    if model.ir_version <= max_ir_version:
        return False
    model.ir_version = max_ir_version
    _atomic_save_onnx(model, ctx_onnx_path)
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
    _atomic_save_onnx(model, onnx_path)
