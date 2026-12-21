"""Stdlib-only canonical header & metadata reader for `.qtts` (`QTTS0001` v1) containers.

This module intentionally imports ONLY Python standard library modules (no `numpy`)
so both standalone `qtts-packer` wheels and zero-dependency scripts (`bbpack.py`,
`build-apk.py` via `bellbird_tools.qtts_header`) share a single parser matching
`crates/voice-runtime/src/package.rs` byte-for-byte.
"""

from __future__ import annotations

import json
import os
import struct
import zlib
from pathlib import Path
from typing import Any

QTTS_MAGIC = b"QTTS0001"
QTTS_VERSION = 1
QTTS_HEADER_LEN = 128
QTTS_SECTION_ALIGN = 64

QTTS_FLAG_ENCODER_STRIPPED = 1 << 0
QTTS_FLAG_VOCAB_PRUNED = 1 << 1
QTTS_FLAG_HAS_PREFIX_KV = 1 << 2

# Strict container section caps matching `crates/voice-runtime/src/package.rs`.
MAX_META_BYTES = 1 * 1024 * 1024
MAX_VOCAB_BYTES = 24 * 1024 * 1024
MAX_PREFIX_INDEX_BYTES = 4 * 1024 * 1024
MAX_TENSOR_INDEX_BYTES = 4 * 1024 * 1024
MAX_TENSORS = 65_536
MIN_TENSOR_INDEX_ENTRY_BYTES = 60


def _align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) & ~(alignment - 1)


def verify_qtts_header_bytes(
    header: bytes,
    *,
    verify_crc: bool = True,
    file_size: int | None = None,
    path_label: str = "<stream>",
    error_cls: type[Exception] = ValueError,
) -> dict[str, Any]:
    """Parse and validate a 128-byte `QTTS0001` header buffer matching Rust `package.rs` 1:1.

    Enforces:
    - Magic (`QTTS0001`), version (`1`), and optional IEEE CRC32 over bytes `0..100`.
    - Empty optional sections (`size == 0`) MUST have `offset == 0`.
    - Non-empty sections (`size > 0`) MUST be 64-byte aligned, monotonically ordered &
      pairwise non-overlapping starting at `offset >= 128`, within exact Rust size caps,
      and within `file_size` when provided.
    - `meta_size > 0`, `tensor_count <= 65_536`, and `tensor_count <= index_size // 60`.
    """
    if len(header) < QTTS_HEADER_LEN:
        raise error_cls(
            f"File smaller than {QTTS_HEADER_LEN}B QTTS header ({len(header)} bytes): {path_label}"
        )
    if file_size is not None and file_size < QTTS_HEADER_LEN:
        raise error_cls(
            f"File smaller than {QTTS_HEADER_LEN}B QTTS header ({file_size} bytes): {path_label}"
        )
    (
        magic,
        version,
        flags,
        fingerprint,
        meta_off,
        meta_len,
        vocab_off,
        vocab_len,
        pkv_off,
        pkv_len,
        tidx_off,
        tidx_len,
        tensor_count,
        header_crc,
    ) = struct.unpack_from("<8sII16sQQQQQQQQII", header, 0)

    if magic != QTTS_MAGIC:
        raise error_cls(
            f"Invalid QTTS0001 magic {magic!r} (expected {QTTS_MAGIC!r}): {path_label}"
        )
    if version != QTTS_VERSION:
        raise error_cls(f"Unsupported QTTS version {version}: {path_label}")
    if verify_crc:
        actual_crc = zlib.crc32(header[:100]) & 0xFFFFFFFF
        if actual_crc != header_crc:
            raise error_cls(
                f"Header CRC32 mismatch in {path_label}: "
                f"expected 0x{header_crc:08x}, got 0x{actual_crc:08x}"
            )

    end = QTTS_HEADER_LEN
    for label, off, length, max_len in (
        ("metadata", meta_off, meta_len, MAX_META_BYTES),
        ("vocab", vocab_off, vocab_len, MAX_VOCAB_BYTES),
        ("prefix_kv", pkv_off, pkv_len, MAX_PREFIX_INDEX_BYTES),
        ("tensor_index", tidx_off, tidx_len, MAX_TENSOR_INDEX_BYTES),
    ):
        if length == 0:
            if off != 0:
                raise error_cls(
                    f"Non-zero offset {off} for empty QTTS {label} section: {path_label}"
                )
            continue
        if length > max_len:
            raise error_cls(
                f"Invalid QTTS {label} size {length} (> {max_len}): {path_label}"
            )
        if off < end or off % QTTS_SECTION_ALIGN != 0:
            raise error_cls(
                f"Invalid, overlapping, or unaligned QTTS {label} section "
                f"(offset={off}, min_offset={end}, align={QTTS_SECTION_ALIGN}): {path_label}"
            )
        sec_end = off + length
        if file_size is not None and sec_end > file_size:
            raise error_cls(
                f"QTTS {label} section exceeds file_size "
                f"(offset={off}, size={length}, file_size={file_size}): {path_label}"
            )
        end = sec_end

    if meta_len == 0:
        raise error_cls(
            f"Invalid QTTS metadata size 0 (must be 1..{MAX_META_BYTES}): {path_label}"
        )
    if tensor_count > MAX_TENSORS or tensor_count > tidx_len // MIN_TENSOR_INDEX_ENTRY_BYTES:
        raise error_cls(
            f"Invalid QTTS tensor_count {tensor_count} for index_size={tidx_len}: {path_label}"
        )

    data_offset = _align_up(end, QTTS_SECTION_ALIGN)
    if file_size is not None and tidx_len > 0 and data_offset > file_size:
        raise error_cls(
            f"QTTS data_offset {data_offset} exceeds file_size {file_size}: {path_label}"
        )

    return {
        "version": version,
        "flags": flags,
        "model_fp": fingerprint,
        "model_fp_hex": fingerprint.hex(),
        "meta_offset": meta_off,
        "meta_size": meta_len,
        "vocab_offset": vocab_off,
        "vocab_size": vocab_len,
        "prefix_kv_offset": pkv_off,
        "prefix_kv_size": pkv_len,
        "index_offset": tidx_off,
        "index_size": tidx_len,
        "tensor_count": tensor_count,
        "data_offset": data_offset,
        "header_crc": header_crc,
    }


def read_qtts_header(
    path: Path,
    *,
    verify_crc: bool = True,
    error_cls: type[Exception] = ValueError,
) -> dict[str, Any]:
    """Read ONLY the 128-byte header and JSON metadata of a `.qtts` file (O(meta) RAM).

    Validates all section offsets, alignments, ordering, non-overlap, and caps matching
    `crates/voice-runtime/src/package.rs` before reading metadata or any index slice.
    """
    with path.open("rb") as f:
        file_size = os.fstat(f.fileno()).st_size
        if file_size < QTTS_HEADER_LEN:
            raise error_cls(
                f"File smaller than {QTTS_HEADER_LEN}B QTTS header ({file_size} bytes): {path}"
            )
        header = f.read(QTTS_HEADER_LEN)
        info = verify_qtts_header_bytes(
            header,
            verify_crc=verify_crc,
            file_size=file_size,
            path_label=str(path),
            error_cls=error_cls,
        )

        f.seek(info["meta_offset"])
        raw_meta = f.read(info["meta_size"])
        if len(raw_meta) != info["meta_size"]:
            raise error_cls(f"Truncated QTTS metadata section in {path}")
        try:
            parsed = json.loads(raw_meta.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise error_cls(f"Malformed QTTS metadata JSON in {path}: {exc}") from exc
        if not isinstance(parsed, dict):
            raise error_cls(f"QTTS metadata root must be a JSON object in {path}")

    info["metadata"] = parsed
    info["file_size"] = file_size
    return info
