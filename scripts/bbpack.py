#!/usr/bin/env python3
"""Bellbird `.bbpack` packer, Ed25519 signer, verifier, and inspector.

Archive layout (ZIP):
  - pack_manifest.json   Canonical sorted-keys UTF-8 JSON (ZIP_DEFLATED)
  - pack_manifest.sig    Optional 128-char lowercase hex Ed25519 signature over
                         the exact UTF-8 bytes of pack_manifest.json (ZIP_DEFLATED)
  - <modelFile>.qtts     Canonical QTTS0001 model file (ZIP_STORED)
  - accel/<backend>/*    Optional precompiled accelerator artifacts (ZIP_DEFLATED)
  - voices/*             Optional built-in voice anchors (ZIP_DEFLATED)
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import os
import re
import secrets
import shutil
import stat
import struct
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Any, Mapping

_TOOLS_DIR = str(Path(__file__).resolve().parent.parent / "tools")
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)
from bellbird_tools.fs_safe import (  # noqa: E402
    assert_no_symlink_ancestors as _fs_assert_no_symlink_ancestors,
    assert_regular_file_no_symlink as _fs_assert_regular_file_no_symlink,
    make_no_dup_object_pairs_hook as _make_no_dup_hook,
    sha256_file as _fs_sha256_file,
)
from bellbird_tools.qtts_header import (  # noqa: E402
    QTTS_HEADER_LEN as QTTS_HEADER_BYTES,
    read_qtts_header as _read_qtts_header,
    verify_qtts_header_bytes as _verify_qtts_header_bytes,
)

PACK_SCHEMA_VERSION = 1
SHARD_FORMAT_VERSION = 1
MANIFEST_NAME = "pack_manifest.json"
SIGNATURE_NAME = "pack_manifest.sig"
SHARD_FILE_SUFFIX = ".bbshard.zip"
SHARD_MANIFEST_SUFFIX = ".shards.json"
SHARD_SIGNATURE_SUFFIX = ".shards.sig"
DEFAULT_SHARD_MAX_BYTES = 520 * 1024 * 1024
DEFAULT_SHARD_TAIL_MAX_BYTES = 160 * 1024 * 1024
DEFAULT_WARMUP_TRANSIENT_BYTES = 400_000_000
MAX_SHARDS_COUNT = 128
MAX_MANIFEST_BYTES = 256 * 1024
MAX_SIGNATURE_BYTES = 256
MAX_ZIP_ENTRIES = 512
MAX_COREML_ZIP_ENTRIES = 4096
MAX_MLMODELC_DEPTH = 8
MAX_MLMODELC_ENTRIES = 2048
MAX_AUDIT_JSON_BYTES = 64 * 1024
MAX_ZIP_CD_BYTES = 16 * 1024 * 1024
MAX_ENTRY_BYTES = 6 * 1024 * 1024 * 1024
# Keep parity with Android `BbpackInstaller.kt` (`MAX_TOTAL_BYTES = 12 GiB`).
MAX_TOTAL_BYTES = 12 * 1024 * 1024 * 1024
ZIP_FIXED_DATE_TIME = (2026, 1, 1, 0, 0, 0)
SHARD_FIXED_DATE_TIME = (1980, 1, 1, 0, 0, 0)
HASH_CHUNK_BYTES = 1024 * 1024

SAFE_PACK_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}\Z")
SAFE_SHARD_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}\Z")
SAFE_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}\Z")
SAFE_ARCH_RE = re.compile(r"^[a-z0-9_]{1,24}\Z")
SAFE_BACKEND_RE = re.compile(r"^[a-z0-9_]{1,23}\Z")
SAFE_BASENAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z")
SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}\Z")
MODEL_FP_HEX_RE = re.compile(r"^[0-9a-f]{32}\Z")
ED25519_PUBKEY_HEX_RE = re.compile(r"^[0-9a-f]{64}\Z")
ED25519_SIG_HEX_RE = re.compile(r"^[0-9a-f]{128}\Z")

REQUIRED_MANIFEST_KEYS = {
    "packSchemaVersion",
    "packId",
    "modelId",
    "packVersion",
    "targetArch",
    "accelBackend",
    "qnnSdkVersion",
    "minAppVersionCode",
    "modelFile",
    "modelFp",
    "files",
}
REQUIRED_SHARD_MANIFEST_KEYS = frozenset((
    "formatVersion",
    "packId",
    "modelId",
    "packVersion",
    "targetArch",
    "accelBackend",
    "minAppVersionCode",
    "modelFile",
    "modelFp",
    "totalDownloadBytes",
    "totalUnpackedBytes",
    "installPeakBytes",
    "warmupTransientBytes",
    "shards",
))
REQUIRED_SHARD_ITEM_KEYS = frozenset((
    "id",
    "fileName",
    "sha256",
    "downloadBytes",
    "unpackedBytes",
    "entryCount",
))


class BbpackError(ValueError):
    """Validation, security, or format error raised by bbpack operations."""


def _is_safe_pack_id(value: str) -> str:
    if (
        not isinstance(value, str)
        or not SAFE_PACK_ID_RE.match(value)
        or value.lower().endswith(".qtts")
        or value.lower().endswith(".bbpack")
    ):
        raise BbpackError(f"Invalid packId (no dots or .qtts/.bbpack suffix allowed): {value!r}")
    return value


def _is_safe_slug(value: str, label: str) -> str:
    if not isinstance(value, str) or ".." in value or not SAFE_SLUG_RE.match(value):
        raise BbpackError(f"Invalid {label}: {value!r}")
    return value


def _is_safe_basename(value: str, label: str) -> str:
    if (
        not isinstance(value, str)
        or not value
        or ".." in value
        or "/" in value
        or "\\" in value
        or not SAFE_BASENAME_RE.match(value)
    ):
        raise BbpackError(f"Invalid {label}: {value!r}")
    return value


def _validate_archive_relpath(rel: str) -> str:
    if (
        not isinstance(rel, str)
        or not rel
        or len(rel) > 256
        or rel.startswith("/")
        or rel.endswith("/")
        or "\\" in rel
        or "\x00" in rel
        or "\n" in rel
        or "\r" in rel
        or "//" in rel
    ):
        raise BbpackError(f"Unsafe archive path: {rel!r}")
    parts = rel.split("/")
    for part in parts:
        if part in ("", ".", ".."):
            raise BbpackError(f"Path traversal or empty segment in archive path: {rel!r}")
        _is_safe_basename(part, f"path segment in {rel!r}")
    return rel


def _is_allowed_content_path(rel: str, model_file: str, accel_backend: str) -> bool:
    if rel == model_file:
        return True
    if accel_backend != "none" and rel.startswith(f"accel/{accel_backend}/"):
        return True
    if accel_backend == "coreml":
        # CoreML .bbpack archives may contain only `<modelFile>.qtts` and pure-data
        # `accel/coreml/...` payloads (App Store 2.5.2 coverage across 100% of entries).
        return False
    # Allow legacy `prosody/*` entries when verifying/inspecting existing signed archives.
    # New packs no longer accept `--prosody-dir`.
    if rel.startswith("voices/") or rel.startswith("prosody/"):
        return True
    return False


def _assert_no_symlink_ancestors(path: Path, boundary: Path | None = None) -> None:
    """Reject any symlink component on [path] and every ancestor up to [boundary] (or root)."""
    _fs_assert_no_symlink_ancestors(
        path,
        boundary=boundary,
        allow_missing=False,
        error_cls=BbpackError,
    )


def _assert_regular_file_no_symlink(path: Path, boundary: Path | None = None) -> os.stat_result:
    return _fs_assert_regular_file_no_symlink(
        path,
        boundary=boundary,
        check_ancestors=True,
        error_cls=BbpackError,
    )


def _assert_directory_no_symlink(path: Path, boundary: Path | None = None) -> None:
    _assert_no_symlink_ancestors(path, boundary=boundary)
    try:
        st = os.lstat(path)
    except OSError as exc:
        raise BbpackError(f"Cannot stat directory {path}: {exc}") from exc
    if stat.S_ISLNK(st.st_mode):
        raise BbpackError(f"Symlink directory rejected: {path}")
    if not stat.S_ISDIR(st.st_mode):
        raise BbpackError(f"Expected directory: {path}")


def read_qtts_model_fp(path: Path) -> str:
    """Validate QTTS0001 header (magic, version, CRC32) and return 32-char lowercase hex modelFp."""
    _assert_regular_file_no_symlink(path)
    return _read_qtts_header(path, verify_crc=True, error_cls=BbpackError)["model_fp_hex"]


def _sha256_file(path: Path) -> str:
    _assert_regular_file_no_symlink(path)
    return _fs_sha256_file(path, chunk_bytes=HASH_CHUNK_BYTES)


def _canonical_manifest_bytes(manifest: Mapping[str, Any]) -> bytes:
    return json.dumps(
        manifest,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")


_no_dup_object_pairs_hook = _make_no_dup_hook(error_cls=BbpackError, context=MANIFEST_NAME)


def _strict_parse_manifest_bytes(raw: bytes) -> dict[str, Any]:
    if not raw or len(raw) > MAX_MANIFEST_BYTES:
        raise BbpackError(f"Invalid {MANIFEST_NAME} size: {len(raw)} bytes")
    try:
        text = raw.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise BbpackError(f"{MANIFEST_NAME} is not valid UTF-8: {exc}") from exc
    try:
        parsed = json.loads(
            text,
            object_pairs_hook=_no_dup_object_pairs_hook,
            parse_constant=lambda c: (_ for _ in ()).throw(
                BbpackError(f"Invalid JSON constant in {MANIFEST_NAME}: {c}")
            ),
        )
    except json.JSONDecodeError as exc:
        raise BbpackError(f"Malformed {MANIFEST_NAME} JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise BbpackError(f"{MANIFEST_NAME} root must be a JSON object")
    return parsed


def _open_regular_file_no_symlink(
    path: Path, *, boundary: Path | None = None
) -> tuple[Any, os.stat_result]:
    """Safely open a regular non-symlink file once (O_NOFOLLOW | O_NONBLOCK) to prevent TOCTOU/FIFO hangs."""
    _assert_no_symlink_ancestors(path.parent, boundary=boundary)
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        raise BbpackError(f"Cannot safely open regular file {path}: {exc}") from exc
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise BbpackError(f"Expected regular file: {path}")
        return os.fdopen(fd, "rb"), st
    except Exception:
        os.close(fd)
        raise


def _check_case_insensitive_path_conflicts(paths: Any, context: str) -> None:
    """Reject ASCII case-insensitive duplicate paths and file/directory prefix conflicts (APFS parity)."""
    seen_lower: dict[str, str] = {}
    lower_set: set[str] = set()
    for rel in paths:
        low = rel.lower()
        prev = seen_lower.get(low)
        if prev is not None:
            raise BbpackError(
                f"Case-insensitive path collision in {context}: {prev!r} vs {rel!r}"
            )
        seen_lower[low] = rel
        lower_set.add(low)
    dir_prefixes = {
        "/".join(parts[:i])
        for low in lower_set
        for parts in (low.split("/"),)
        for i in range(1, len(parts))
    }
    if conflicts := sorted(lower_set & dir_prefixes):
        raise BbpackError(
            f"Case-insensitive file/directory prefix conflict in {context}: {[seen_lower[c] for c in conflicts]}"
        )


def _validate_common_pack_metadata(
    manifest: Mapping[str, Any], *, strict_pack_version: bool = False
) -> dict[str, Any]:
    pack_id = _is_safe_pack_id(manifest["packId"])
    model_id = _is_safe_slug(manifest["modelId"], "modelId")

    pack_version = manifest["packVersion"]
    if not isinstance(pack_version, str) or not pack_version.strip() or len(pack_version) > 64:
        raise BbpackError(f"Invalid packVersion: {pack_version!r}")
    if strict_pack_version:
        _is_safe_basename(pack_version, "packVersion")

    target_arch = manifest["targetArch"]
    if not isinstance(target_arch, str) or not SAFE_ARCH_RE.match(target_arch):
        raise BbpackError(f"Invalid targetArch: {target_arch!r}")

    accel_backend = manifest["accelBackend"]
    if not isinstance(accel_backend, str) or (
        accel_backend != "none" and not SAFE_BACKEND_RE.match(accel_backend)
    ):
        raise BbpackError(f"Invalid accelBackend: {accel_backend!r}")
    if accel_backend != "none" and target_arch.lower() == "cpu":
        raise BbpackError(
            f"accelBackend={accel_backend!r} requires a concrete targetArch, not {target_arch!r}"
        )
    if accel_backend == "litert" and target_arch.lower() not in ("litert", "litert_npu", "litert_gpu"):
        raise BbpackError(
            f"accelBackend='litert' requires targetArch in ('litert', 'litert_npu', 'litert_gpu'), got {target_arch!r}"
        )
    if accel_backend == "coreml" and target_arch.lower() != "ane":
        raise BbpackError(
            f"accelBackend='coreml' requires targetArch='ane', got {target_arch!r}"
        )

    min_app_version_code = manifest["minAppVersionCode"]
    if type(min_app_version_code) is not int or min_app_version_code < 0 or min_app_version_code > 0x7FFFFFFFFFFFFFFF:
        raise BbpackError(f"Invalid minAppVersionCode: {min_app_version_code!r}")

    model_file = _is_safe_basename(manifest["modelFile"], "modelFile")
    if not model_file.lower().endswith(".qtts"):
        raise BbpackError(f"modelFile must end in .qtts: {model_file!r}")

    model_fp = manifest["modelFp"]
    if not isinstance(model_fp, str) or not MODEL_FP_HEX_RE.match(model_fp):
        raise BbpackError(f"Invalid modelFp: {model_fp!r}")

    return {
        "packId": pack_id,
        "modelId": model_id,
        "packVersion": pack_version,
        "targetArch": target_arch,
        "accelBackend": accel_backend,
        "minAppVersionCode": min_app_version_code,
        "modelFile": model_file,
        "modelFp": model_fp,
    }


def validate_manifest(manifest: Mapping[str, Any]) -> dict[str, Any]:
    keys = set(manifest.keys())
    if keys != REQUIRED_MANIFEST_KEYS:
        missing = sorted(REQUIRED_MANIFEST_KEYS - keys)
        extra = sorted(keys - REQUIRED_MANIFEST_KEYS)
        raise BbpackError(
            f"Manifest key mismatch (missing={missing}, extra={extra})"
        )

    schema_version = manifest["packSchemaVersion"]
    if type(schema_version) is not int or schema_version != PACK_SCHEMA_VERSION:
        raise BbpackError(f"Unsupported packSchemaVersion: {schema_version!r}")

    common = _validate_common_pack_metadata(manifest)
    qnn_sdk_version = manifest["qnnSdkVersion"]
    if not isinstance(qnn_sdk_version, str) or len(qnn_sdk_version) > 64:
        raise BbpackError(f"Invalid qnnSdkVersion: {qnn_sdk_version!r}")

    model_file = common["modelFile"]
    accel_backend = common["accelBackend"]

    files_raw = manifest["files"]
    if not isinstance(files_raw, dict) or not files_raw:
        raise BbpackError("Manifest 'files' must be a non-empty object")

    files: dict[str, str] = {}
    for rel, digest in files_raw.items():
        if not isinstance(rel, str) or not isinstance(digest, str):
            raise BbpackError("Manifest 'files' entries must map string -> string")
        norm = _validate_archive_relpath(rel)
        if norm in (MANIFEST_NAME, SIGNATURE_NAME):
            raise BbpackError(f"Manifest 'files' must not list {norm!r}")
        if not _is_allowed_content_path(norm, model_file, accel_backend):
            raise BbpackError(
                f"Manifest file path {norm!r} is not allowed for modelFile={model_file!r}, accelBackend={accel_backend!r}"
            )
        if not SHA256_HEX_RE.match(digest):
            raise BbpackError(f"Invalid SHA-256 digest for {norm!r}: {digest!r}")
        files[norm] = digest

    if model_file not in files:
        raise BbpackError(f"Manifest 'files' missing modelFile {model_file!r}")
    if accel_backend != "none" and f"accel/{accel_backend}/accel_bundle_manifest.json" not in files:
        raise BbpackError(
            f"accelBackend={accel_backend!r} requires accel/{accel_backend}/accel_bundle_manifest.json"
        )

    return {
        "packSchemaVersion": schema_version,
        **common,
        "qnnSdkVersion": qnn_sdk_version,
        "files": files,
    }


def compute_install_peak_bytes(shards: list[Mapping[str, Any]]) -> int:
    """Compute exact step-by-step disk peak: max_i (sum_{j<i} unpacked[j] + zip[i] + unpacked[i])."""
    committed = 0
    peak = 0
    for shard in shards:
        step_peak = committed + int(shard["downloadBytes"]) + int(shard["unpackedBytes"])
        if step_peak > peak:
            peak = step_peak
        committed += int(shard["unpackedBytes"])
    return peak


def validate_shard_manifest(manifest: Mapping[str, Any]) -> dict[str, Any]:
    keys = set(manifest.keys())
    if keys != REQUIRED_SHARD_MANIFEST_KEYS:
        missing = sorted(REQUIRED_SHARD_MANIFEST_KEYS - keys)
        extra = sorted(keys - REQUIRED_SHARD_MANIFEST_KEYS)
        raise BbpackError(
            f"Shard manifest key mismatch (missing={missing}, extra={extra})"
        )

    fmt_ver = manifest["formatVersion"]
    if type(fmt_ver) is not int or fmt_ver != SHARD_FORMAT_VERSION:
        raise BbpackError(f"Unsupported shard manifest formatVersion: {fmt_ver!r}")

    common = _validate_common_pack_metadata(manifest, strict_pack_version=True)
    max_zip_entries = (
        MAX_COREML_ZIP_ENTRIES if common["accelBackend"] == "coreml" else MAX_ZIP_ENTRIES
    )

    shards_raw = manifest["shards"]
    if not isinstance(shards_raw, list) or not shards_raw or len(shards_raw) > MAX_SHARDS_COUNT:
        raise BbpackError(
            f"Shard manifest 'shards' must be a list of 1..={MAX_SHARDS_COUNT} entries"
        )

    seen_ids: set[str] = set()
    seen_files_lower: set[str] = set()
    shards: list[dict[str, Any]] = []
    sum_download = 0
    sum_unpacked = 0
    sum_entries = 0
    for idx, item in enumerate(shards_raw):
        if not isinstance(item, dict):
            raise BbpackError(f"Shard entry [{idx}] must be a JSON object")
        item_keys = set(item.keys())
        if item_keys != REQUIRED_SHARD_ITEM_KEYS:
            missing = sorted(REQUIRED_SHARD_ITEM_KEYS - item_keys)
            extra = sorted(item_keys - REQUIRED_SHARD_ITEM_KEYS)
            raise BbpackError(
                f"Shard entry [{idx}] key mismatch (missing={missing}, extra={extra})"
            )
        sid = item["id"]
        if not isinstance(sid, str) or not SAFE_SHARD_ID_RE.match(sid):
            raise BbpackError(f"Invalid shard id at [{idx}]: {sid!r}")
        if sid in seen_ids:
            raise BbpackError(f"Duplicate shard id: {sid!r}")
        seen_ids.add(sid)

        fname = _is_safe_basename(item["fileName"], f"shards[{idx}].fileName")
        if not fname.endswith(SHARD_FILE_SUFFIX) or len(fname) <= len(SHARD_FILE_SUFFIX):
            raise BbpackError(
                f"Shard fileName must end with {SHARD_FILE_SUFFIX!r}: {fname!r}"
            )
        fname_low = fname.lower()
        if fname_low in seen_files_lower:
            raise BbpackError(f"Duplicate shard fileName: {fname!r}")
        seen_files_lower.add(fname_low)

        sha = item["sha256"]
        if not isinstance(sha, str) or not SHA256_HEX_RE.match(sha):
            raise BbpackError(f"Invalid SHA-256 for shard {sid!r}: {sha!r}")

        dl = item["downloadBytes"]
        if type(dl) is not int or dl <= 0 or dl > MAX_ENTRY_BYTES:
            raise BbpackError(f"Invalid downloadBytes for shard {sid!r}: {dl!r}")

        unp = item["unpackedBytes"]
        if type(unp) is not int or unp <= 0 or unp > MAX_TOTAL_BYTES:
            raise BbpackError(f"Invalid unpackedBytes for shard {sid!r}: {unp!r}")

        ecnt = item["entryCount"]
        if type(ecnt) is not int or ecnt <= 0 or ecnt > max_zip_entries:
            raise BbpackError(f"Invalid entryCount for shard {sid!r}: {ecnt!r}")

        sum_download += dl
        sum_unpacked += unp
        sum_entries += ecnt
        shards.append(
            {
                "id": sid,
                "fileName": fname,
                "sha256": sha,
                "downloadBytes": dl,
                "unpackedBytes": unp,
                "entryCount": ecnt,
            }
        )

    if sum_entries > max_zip_entries:
        raise BbpackError(
            f"Total shard entryCount ({sum_entries}) exceeds limit ({max_zip_entries})"
        )

    total_dl = manifest["totalDownloadBytes"]
    if type(total_dl) is not int or total_dl <= 0 or total_dl > MAX_TOTAL_BYTES:
        raise BbpackError(f"Invalid totalDownloadBytes: {total_dl!r}")
    if total_dl != sum_download:
        raise BbpackError(
            f"totalDownloadBytes mismatch: declared={total_dl}, sum(shards)={sum_download}"
        )

    total_unp = manifest["totalUnpackedBytes"]
    if type(total_unp) is not int or total_unp <= 0 or total_unp > MAX_TOTAL_BYTES:
        raise BbpackError(f"Invalid totalUnpackedBytes: {total_unp!r}")
    if total_unp != sum_unpacked:
        raise BbpackError(
            f"totalUnpackedBytes mismatch: declared={total_unp}, sum(shards)={sum_unpacked}"
        )

    peak_bytes = manifest["installPeakBytes"]
    expected_peak = compute_install_peak_bytes(shards)
    if type(peak_bytes) is not int or peak_bytes != expected_peak:
        raise BbpackError(
            f"installPeakBytes mismatch: declared={peak_bytes!r}, computed={expected_peak}"
        )

    warmup_bytes = manifest["warmupTransientBytes"]
    if type(warmup_bytes) is not int or warmup_bytes < 0 or warmup_bytes > MAX_ENTRY_BYTES:
        raise BbpackError(f"Invalid warmupTransientBytes: {warmup_bytes!r}")
    if common["accelBackend"] == "coreml" and warmup_bytes < DEFAULT_WARMUP_TRANSIENT_BYTES:
        raise BbpackError(
            f"CoreML shard manifest warmupTransientBytes ({warmup_bytes}) must be >= {DEFAULT_WARMUP_TRANSIENT_BYTES}"
        )

    return {
        "formatVersion": fmt_ver,
        **common,
        "totalDownloadBytes": total_dl,
        "totalUnpackedBytes": total_unp,
        "installPeakBytes": peak_bytes,
        "warmupTransientBytes": warmup_bytes,
        "shards": shards,
    }


MAX_ACCEL_BUNDLE_MANIFEST_BYTES = 64 * 1024
ACCEL_BUNDLE_MANIFEST_NAME = "accel_bundle_manifest.json"
_ALLOWED_GRAPH_VARIANTS = ("fp16_mixed", "int_only")
_ALLOWED_REQUIRES_KEYS = frozenset(("fp16", "min_vtcm_mb"))
_MAX_MIN_VTCM_MB = 64
_SAFE_ACCEL_SUFFIXES = (".onnx", ".onnx.data", ".tflite", ".bin", ".json")
_COREML_SAFE_DATA_SUFFIXES = (
    ".mil",
    ".bin",
    ".json",
    ".plist",
    ".espresso.net",
    ".espresso.shape",
    ".espresso.weights",
)
_COREML_FORBIDDEN_EXEC_SUFFIXES = (
    ".dylib",
    ".so",
    ".framework",
    ".sh",
    ".py",
    ".exe",
    ".o",
    ".a",
    ".dll",
    ".bundle",
    ".app",
    ".kext",
    ".command",
    ".bash",
    ".zsh",
    ".pl",
    ".rb",
    ".js",
    ".wasm",
)
_COREML_FORBIDDEN_MAGIC_4 = (
    b"\xfe\xed\xfa\xce",  # Mach-O 32-bit BE
    b"\xce\xfa\xed\xfe",  # Mach-O 32-bit LE
    b"\xfe\xed\xfa\xcf",  # Mach-O 64-bit BE
    b"\xcf\xfa\xed\xfe",  # Mach-O 64-bit LE
    b"\xca\xfe\xba\xbe",  # Mach-O fat / universal BE
    b"\xbe\xba\xfe\xca",  # Mach-O fat / universal LE
    b"\xca\xfe\xba\xbf",  # Mach-O fat64 / universal 64-bit BE
    b"\xbf\xba\xfe\xca",  # Mach-O fat64 / universal 64-bit LE
    b"\x7fELF",           # ELF
)
_COREML_BASE_REQUIRED_SUBGRAPHS = frozenset((
    "prompt0",
    "prompt1",
    "lyrics0",
    "lyrics1",
    "music0",
    "music1",
    "music2",
    "music3",
    "music4",
    "music5",
    "write",
    "head",
    "dit0",
    "dit1",
    "dit2",
    "front_cond",
    "front_step",
    "tail",
))
_COREML_DSPARK_EXTRA_SUBGRAPHS = frozenset(("dspark_draft", "head_raw"))
COREML_CPU_STAGES_FILENAME = "cpu_stages.qtts"
CPU_HOSTED_SUBGRAPHS = (
    "write",
    "front_cond",
    "front_step",
    "tail",
    "prompt0",
    "prompt1",
    "lyrics0",
    "lyrics1",
)
_COREML_CPU_HOSTED_SET = frozenset(CPU_HOSTED_SUBGRAPHS)
_COREML_HYBRID_REQUIRED_SPLIT_DITS = frozenset(("dit0", "dit1", "dit2"))
_COREML_CHAINABLE_SUBGRAPHS = frozenset(
    ("prompt0", "prompt1", "lyrics0", "lyrics1", "dit0", "dit1", "dit2", "tail")
)
_COREML_RESERVED_NON_LOGICAL_IDS = frozenset(
    ("dspark_append", "vocoder_256", "vocoder_256_a", "vocoder_256_b", "vocoder_128")
)
_COREML_VOCODER_DIRS = (
    "vocoder_256.mlmodelc",
    "vocoder_256_a.mlmodelc",
    "vocoder_256_b.mlmodelc",
    "vocoder_128.mlmodelc",
)
_ACE_MIN_CAPACITY = 8
_ACE_MAX_CAPACITY = 24576
_ACE_MAX_TENSOR_LEN = 16 * 1024 * 1024
_ACE_TEXT_DIM = 1024
_ACE_DIT_HIDDEN_DIM = 2048
_ACE_MAX_DIT_STEPS = 64
_COREML_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z")
_COREML_SHARD_RE = re.compile(r"^([A-Za-z0-9._-]+)_([a-z])\.mlmodelc\Z")
_INT64_MIN = -(1 << 63)
_INT64_MAX = (1 << 63) - 1
_MAX_BUNDLE_JSON_DEPTH = 16
_no_dup_bundle_manifest_pairs_hook = _make_no_dup_hook(
    error_cls=BbpackError,
    context=ACCEL_BUNDLE_MANIFEST_NAME,
)


def _parse_bundle_int(token: str) -> int:
    if token == "-0":
        raise BbpackError(
            f"Negative zero integer rejected in {ACCEL_BUNDLE_MANIFEST_NAME}: {token}"
        )
    if len(token.lstrip("-")) > 19:
        raise BbpackError(
            f"Integer out of 64-bit signed range in {ACCEL_BUNDLE_MANIFEST_NAME}: {token}"
        )
    val = int(token)
    if val < _INT64_MIN or val > _INT64_MAX:
        raise BbpackError(
            f"Integer out of 64-bit signed range in {ACCEL_BUNDLE_MANIFEST_NAME}: {token}"
        )
    return val


def _parse_bundle_float(token: str) -> float:
    val = float(token)
    if not math.isfinite(val):
        raise BbpackError(
            f"Non-finite float in {ACCEL_BUNDLE_MANIFEST_NAME}: {token}"
        )
    return val


def _check_bundle_json_depth(root: Any) -> None:
    """Match Android StrictManifestJsonParser depth accounting exactly:
    parseRootObject -> parseObject(0) -> parseValue(d+1) -> parseObject/parseArray(d+2);
    any call with depth > 16 is rejected.
    """
    stack: list[tuple[Any, int]] = [(root, 0)]
    while stack:
        node, depth = stack.pop()
        if depth > _MAX_BUNDLE_JSON_DEPTH:
            raise BbpackError(
                f"{ACCEL_BUNDLE_MANIFEST_NAME} JSON nesting too deep (max depth {_MAX_BUNDLE_JSON_DEPTH})"
            )
        if isinstance(node, dict):
            for val in node.values():
                val_depth = depth + 1
                if val_depth > _MAX_BUNDLE_JSON_DEPTH:
                    raise BbpackError(
                        f"{ACCEL_BUNDLE_MANIFEST_NAME} JSON nesting too deep (max depth {_MAX_BUNDLE_JSON_DEPTH})"
                    )
                if isinstance(val, (dict, list)):
                    stack.append((val, val_depth + 1))
        elif isinstance(node, list):
            for item in node:
                item_depth = depth + 1
                if item_depth > _MAX_BUNDLE_JSON_DEPTH:
                    raise BbpackError(
                        f"{ACCEL_BUNDLE_MANIFEST_NAME} JSON nesting too deep (max depth {_MAX_BUNDLE_JSON_DEPTH})"
                    )
                if isinstance(item, (dict, list)):
                    stack.append((item, item_depth + 1))


def _is_safe_accel_asset_name(name: str) -> bool:
    if (
        not name
        or not name.strip()
        or len(name) > 160
        or name.startswith(".")
        or "/" in name
        or "\\" in name
        or ".." in name
        or any(ch in name for ch in ("\n", "\r", "\t", "\x00"))
    ):
        return False
    low = name.lower()
    return any(low.endswith(s) for s in _SAFE_ACCEL_SUFFIXES)


def _is_coreml_safe_id(value: str) -> bool:
    return (
        isinstance(value, str)
        and bool(_COREML_SAFE_ID_RE.match(value))
        and ".." not in value
    )


def _check_coreml_magic_bytes(head: bytes, label: str) -> None:
    if len(head) >= 2 and head[:2] == b"#!":
        raise BbpackError(f"Executable script shebang rejected in CoreML entry: {label!r}")
    if len(head) >= 4 and head[:4] in _COREML_FORBIDDEN_MAGIC_4:
        raise BbpackError(f"Executable binary (Mach-O/ELF) rejected in CoreML entry: {label!r}")


def _validate_coreml_entry_path(rel: str) -> tuple[str, str]:
    """Validate one `accel/coreml/...` relative path against pure-data App Store 2.5.2 rules.

    Returns `(kind, group)` where:
      - `("manifest", "accel_bundle_manifest.json")`
      - `("cpu_stages", "cpu_stages.qtts")`
      - `("audit", "<name>.audit.json")`
      - `("bin", "<name>.bin")`
      - `("mlmodelc", "<dir>.mlmodelc")`
    """
    prefix = "accel/coreml/"
    if not rel.startswith(prefix):
        raise BbpackError(f"Invalid CoreML entry prefix: {rel!r}")
    sub = rel[len(prefix) :]
    if not sub or sub.startswith("/") or sub.endswith("/") or "//" in sub or "\\" in sub:
        raise BbpackError(f"Unsafe CoreML entry path: {rel!r}")
    parts = sub.split("/")
    for seg in parts:
        if not seg or seg in (".", "..") or seg.startswith(".") or ".." in seg:
            raise BbpackError(f"Unsafe CoreML path segment in {rel!r}")
        low_seg = seg.lower()
        if any(low_seg.endswith(ext) for ext in _COREML_FORBIDDEN_EXEC_SUFFIXES):
            raise BbpackError(f"Executable/library suffix rejected in CoreML entry: {rel!r}")

    if len(parts) == 1:
        name = parts[0]
        if name == ACCEL_BUNDLE_MANIFEST_NAME:
            return ("manifest", name)
        if name == COREML_CPU_STAGES_FILENAME:
            return ("cpu_stages", name)
        low = name.lower()
        if low.endswith(".audit.json"):
            stem = name[: -len(".audit.json")]
            if not _is_coreml_safe_id(stem):
                raise BbpackError(f"Unsafe CoreML audit JSON name: {rel!r}")
            return ("audit", name)
        if low.endswith(".bin") and len(name) <= 128:
            return ("bin", name)
        raise BbpackError(f"Disallowed top-level CoreML entry: {rel!r}")

    root_dir = parts[0]
    if not root_dir.endswith(".mlmodelc") or len(root_dir) <= len(".mlmodelc"):
        raise BbpackError(f"CoreML nested entries are only allowed inside *.mlmodelc/: {rel!r}")
    dir_stem = root_dir[: -len(".mlmodelc")]
    if not _is_coreml_safe_id(dir_stem):
        raise BbpackError(f"Unsafe CoreML .mlmodelc directory name: {rel!r}")

    nested_dir_depth = len(parts) - 2
    if nested_dir_depth > MAX_MLMODELC_DEPTH:
        raise BbpackError(
            f"CoreML model entry exceeds max depth {MAX_MLMODELC_DEPTH}: {rel!r}"
        )

    leaf = parts[-1].lower()
    if not any(leaf.endswith(ext) for ext in _COREML_SAFE_DATA_SUFFIXES):
        raise BbpackError(f"Non-data file suffix rejected inside CoreML .mlmodelc: {rel!r}")
    return ("mlmodelc", root_dir)


def _validate_coreml_audit_json(raw: bytes, rel: str) -> None:
    if not raw or len(raw) > MAX_AUDIT_JSON_BYTES:
        raise BbpackError(
            f"CoreML audit JSON size ({len(raw)}) out of bounds (1..={MAX_AUDIT_JSON_BYTES}): {rel!r}"
        )
    try:
        parsed = json.loads(
            raw.decode("utf-8", errors="strict"),
            object_pairs_hook=_make_no_dup_hook(error_cls=BbpackError, context=rel),
            parse_int=_parse_bundle_int,
            parse_float=_parse_bundle_float,
            parse_constant=lambda c: (_ for _ in ()).throw(
                BbpackError(f"Invalid JSON constant in CoreML audit JSON {rel!r}: {c}")
            ),
        )
    except BbpackError:
        raise
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError, ValueError) as exc:
        raise BbpackError(f"Malformed CoreML audit JSON {rel!r}: {exc}") from exc
    if not isinstance(parsed, dict):
        raise BbpackError(f"CoreML audit JSON must be a JSON object: {rel!r}")
    _check_bundle_json_depth(parsed)


def _require_coreml_int(
    mapping: Mapping[str, Any],
    key: str,
    ctx: str,
    *,
    min_val: int | None = None,
    max_val: int | None = None,
    allowed: tuple[int, ...] | None = None,
) -> int:
    if key not in mapping:
        raise BbpackError(f"{ACCEL_BUNDLE_MANIFEST_NAME} missing required integer {ctx}.{key}")
    val = mapping[key]
    if type(val) is not int:
        raise BbpackError(
            f"{ACCEL_BUNDLE_MANIFEST_NAME} {ctx}.{key} must be an integer, got {val!r}"
        )
    if allowed is not None and val not in allowed:
        raise BbpackError(
            f"{ACCEL_BUNDLE_MANIFEST_NAME} {ctx}.{key}={val} must be one of {allowed}"
        )
    if min_val is not None and val < min_val:
        raise BbpackError(
            f"{ACCEL_BUNDLE_MANIFEST_NAME} {ctx}.{key}={val} must be >= {min_val}"
        )
    if max_val is not None and val > max_val:
        raise BbpackError(
            f"{ACCEL_BUNDLE_MANIFEST_NAME} {ctx}.{key}={val} must be <= {max_val}"
        )
    return val


def _to_coreml_f32(val: Any, ctx: str) -> float:
    if type(val) is bool or not isinstance(val, (int, float)) or not math.isfinite(val):
        raise BbpackError(f"{ACCEL_BUNDLE_MANIFEST_NAME} non-finite or non-numeric float in {ctx}")
    try:
        out = struct.unpack("<f", struct.pack("<f", float(val)))[0]
    except OverflowError as exc:
        raise BbpackError(f"{ACCEL_BUNDLE_MANIFEST_NAME} f32 overflow in {ctx}") from exc
    if not math.isfinite(out):
        raise BbpackError(f"{ACCEL_BUNDLE_MANIFEST_NAME} non-finite f32 in {ctx}")
    return out


def _is_valid_coreml_decoder_backend(val: Any) -> bool:
    if not isinstance(val, str):
        return False
    if val in ("coreml", "vulkan"):
        return True
    if val.startswith("coreml_"):
        suffix = val[len("coreml_") :]
        return bool(suffix) and all(c in "abcdefghijklmnopqrstuvwxyz0123456789_" for c in suffix)
    return False


def _validate_coreml_render_profiles(rp: Any) -> None:
    if not isinstance(rp, dict) or not set(rp) <= {"fast", "balanced", "studio"}:
        raise BbpackError(f"{ACCEL_BUNDLE_MANIFEST_NAME} invalid ace_bundle.render_profiles")
    for tier, prof in rp.items():
        ctx = f"ace_bundle.render_profiles.{tier}"
        if not isinstance(prof, dict) or set(prof) != {"loop_depth", "dit_steps", "grid", "rk2", "cache"}:
            raise BbpackError(f"{ACCEL_BUNDLE_MANIFEST_NAME} invalid {ctx} keys")
        _require_coreml_int(prof, "loop_depth", ctx, allowed=(1, 2))
        steps = _require_coreml_int(prof, "dit_steps", ctx, min_val=1, max_val=_ACE_MAX_DIT_STEPS)
        if type(prof["rk2"]) is not bool:
            raise BbpackError(f"{ACCEL_BUNDLE_MANIFEST_NAME} {ctx}.rk2 must be bool")
        grid, cache = prof["grid"], prof["cache"]
        gtype = grid.get("type") if isinstance(grid, dict) else None
        if gtype == "uniform" and set(grid) == {"type"}:
            pass
        elif gtype == "power" and set(grid) == {"type", "gamma"}:
            g = grid["gamma"]
            if type(g) is bool or not isinstance(g, (int, float)) or not math.isfinite(g) or not (0.1 <= float(g) <= 8.0):
                raise BbpackError(f"{ACCEL_BUNDLE_MANIFEST_NAME} invalid {ctx}.grid.gamma")
        elif gtype == "explicit" and set(grid) == {"type", "timesteps"}:
            ts_raw = grid["timesteps"]
            if not isinstance(ts_raw, list) or len(ts_raw) != steps + 1:
                raise BbpackError(f"{ACCEL_BUNDLE_MANIFEST_NAME} invalid {ctx}.grid.timesteps")
            ts = [_to_coreml_f32(v, f"{ctx}.grid.timesteps") for v in ts_raw]
            if ts[0] != 1.0 or ts[-1] != 0.0 or any(ts[i] <= ts[i + 1] for i in range(steps)):
                raise BbpackError(f"{ACCEL_BUNDLE_MANIFEST_NAME} invalid {ctx}.grid.timesteps")
        else:
            raise BbpackError(f"{ACCEL_BUNDLE_MANIFEST_NAME} invalid {ctx}.grid")
        ctype = cache.get("type") if isinstance(cache, dict) else None
        if ctype == "none" and set(cache) == {"type"}:
            pass
        elif ctype == "taylor_seer_dit01" and set(cache) == {"type", "min_steps", "skip_steps", "damp_d0", "damp_d1"}:
            _require_coreml_int(cache, "min_steps", f"{ctx}.cache", min_val=3, max_val=steps)
            skips = cache["skip_steps"]
            if (not isinstance(skips, list) or not skips
                    or any(type(s) is not int or not (2 <= s < steps) for s in skips)
                    or len(set(skips)) != len(skips)):
                raise BbpackError(f"{ACCEL_BUNDLE_MANIFEST_NAME} invalid {ctx}.cache.skip_steps")
            for k in ("damp_d0", "damp_d1"):
                dv = _to_coreml_f32(cache[k], f"{ctx}.cache.{k}")
                if not (0.0 <= dv <= 2.0):
                    raise BbpackError(f"{ACCEL_BUNDLE_MANIFEST_NAME} invalid {ctx}.cache damping")
        else:
            raise BbpackError(f"{ACCEL_BUNDLE_MANIFEST_NAME} invalid {ctx}.cache")


_ANYCASE_FP_HEX_RE = re.compile(r"^[0-9a-fA-F]{32}\Z")


def _validate_cpu_stages_meta_bytes(raw_meta: bytes, expected_fp: str, label: str) -> None:
    try:
        meta = json.loads(
            raw_meta.decode("utf-8", errors="strict"),
            object_pairs_hook=_no_dup_bundle_manifest_pairs_hook,
            parse_constant=lambda c: (_ for _ in ()).throw(
                BbpackError(f"Invalid JSON constant in {label} metadata: {c}")
            ),
        )
    except BbpackError:
        raise
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError, ValueError) as exc:
        raise BbpackError(f"Malformed QTTS metadata JSON in {label}: {exc}") from exc
    if not isinstance(meta, dict):
        raise BbpackError(f"{label} metadata root must be a JSON object")
    mc = meta.get("model_config")
    if isinstance(mc, dict) and "model_fp" in mc:
        val = mc["model_fp"]
        if not isinstance(val, str) or not _ANYCASE_FP_HEX_RE.match(val) or val.lower() != expected_fp:
            raise BbpackError(f"{label} metadata model_fp mismatch (expected {expected_fp}, got {val!r})")
    for key in ("model_fp", "modelFp"):
        if key in meta:
            val = meta[key]
            if not isinstance(val, str) or not _ANYCASE_FP_HEX_RE.match(val) or val.lower() != expected_fp:
                raise BbpackError(f"{label} metadata {key} mismatch (expected {expected_fp}, got {val!r})")


def _validate_coreml_bundle_manifest(
    root: Mapping[str, Any],
    files_map: Mapping[str, str],
    *,
    expected_model_fp: str | None = None,
) -> None:
    if root.get("target_tag") != "coreml:ane":
        raise BbpackError(
            f"{ACCEL_BUNDLE_MANIFEST_NAME} CoreML bundle requires target_tag == 'coreml:ane', got {root.get('target_tag')!r}"
        )

    if "model_fp" not in root:
        raise BbpackError(
            f"{ACCEL_BUNDLE_MANIFEST_NAME} CoreML bundle requires 'model_fp'"
        )
    bundle_fp = root["model_fp"]
    if not isinstance(bundle_fp, str) or not MODEL_FP_HEX_RE.match(bundle_fp):
        raise BbpackError(
            f"{ACCEL_BUNDLE_MANIFEST_NAME} invalid model_fp: {bundle_fp!r}"
        )
    if expected_model_fp is not None and bundle_fp != expected_model_fp:
        raise BbpackError(
            f"{ACCEL_BUNDLE_MANIFEST_NAME} model_fp mismatch: bundle={bundle_fp}, pack={expected_model_fp}"
        )

    if "short_dit" in root and root["short_dit"] is not None:
        raise BbpackError(
            f"{ACCEL_BUNDLE_MANIFEST_NAME} short_dit is not supported on CoreML ANE"
        )

    ace_bundle = root.get("ace_bundle")
    if not isinstance(ace_bundle, dict):
        raise BbpackError(
            f"{ACCEL_BUNDLE_MANIFEST_NAME} CoreML bundle requires 'ace_bundle' object"
        )
    if ace_bundle.get("varlen") is not True:
        raise BbpackError(
            f"{ACCEL_BUNDLE_MANIFEST_NAME} CoreML bundle requires ace_bundle.varlen == true"
        )
    if "short_dit" in ace_bundle and ace_bundle["short_dit"] is not None:
        raise BbpackError(
            f"{ACCEL_BUNDLE_MANIFEST_NAME} short_dit is not supported on CoreML ANE"
        )

    # Mirror `AceConfig::from_manifest_json` + `AceConfig::validate` dimension/runtime invariants.
    capacity = _require_coreml_int(
        ace_bundle, "capacity", "ace_bundle",
        min_val=_ACE_MIN_CAPACITY, max_val=_ACE_MAX_CAPACITY,
    )
    frames = _require_coreml_int(ace_bundle, "frames", "ace_bundle", min_val=1)
    if capacity <= frames:
        raise BbpackError(
            f"{ACCEL_BUNDLE_MANIFEST_NAME} invalid varlen dimensions: capacity ({capacity}) must be > frames ({frames})"
        )
    prefill = _require_coreml_int(
        ace_bundle, "prefill", "ace_bundle", allowed=(8, 16), max_val=capacity,
    )
    _ = prefill
    prompt_max = _require_coreml_int(ace_bundle, "prompt_max", "ace_bundle", min_val=1)
    lyrics_max = _require_coreml_int(ace_bundle, "lyrics_max", "ace_bundle", min_val=1)
    text_budget = _require_coreml_int(ace_bundle, "text_budget", "ace_bundle", min_val=1)
    dit_seq = _require_coreml_int(ace_bundle, "dit_seq", "ace_bundle", min_val=1)
    expected_dit_seq = text_budget + 2 + frames
    if dit_seq != expected_dit_seq:
        raise BbpackError(
            f"{ACCEL_BUNDLE_MANIFEST_NAME} ace_bundle.dit_seq={dit_seq} != expected {expected_dit_seq} (text_budget + 2 + frames)"
        )
    for label, length, dim in (
        ("dit_seq * DIT_HIDDEN_DIM", dit_seq, _ACE_DIT_HIDDEN_DIM),
        ("prompt_max * TEXT_DIM", prompt_max, _ACE_TEXT_DIM),
        ("prompt_max * DIT_HIDDEN_DIM", prompt_max, _ACE_DIT_HIDDEN_DIM),
        ("lyrics_max * TEXT_DIM", lyrics_max, _ACE_TEXT_DIM),
        ("lyrics_max * DIT_HIDDEN_DIM", lyrics_max, _ACE_DIT_HIDDEN_DIM),
    ):
        if length * dim > _ACE_MAX_TENSOR_LEN:
            raise BbpackError(
                f"{ACCEL_BUNDLE_MANIFEST_NAME} {label} ({length * dim}) exceeds MAX_TENSOR_LEN ({_ACE_MAX_TENSOR_LEN})"
            )

    if "loop_depth" in ace_bundle and ace_bundle["loop_depth"] is not None:
        _require_coreml_int(ace_bundle, "loop_depth", "ace_bundle", allowed=(1, 2))
    if "dit_steps" in ace_bundle and ace_bundle["dit_steps"] is not None:
        _require_coreml_int(
            ace_bundle, "dit_steps", "ace_bundle",
            min_val=1, max_val=_ACE_MAX_DIT_STEPS,
        )
    if "dit_cache" in ace_bundle and ace_bundle["dit_cache"] is not None:
        _require_coreml_int(ace_bundle, "dit_cache", "ace_bundle", allowed=(0, 3, 4))
    if "tokens" in ace_bundle and ace_bundle["tokens"] is not None:
        _require_coreml_int(
            ace_bundle, "tokens", "ace_bundle",
            min_val=1, max_val=capacity,
        )
    if "decoder_backend" in ace_bundle and ace_bundle["decoder_backend"] is not None:
        if not _is_valid_coreml_decoder_backend(ace_bundle["decoder_backend"]):
            raise BbpackError(
                f"{ACCEL_BUNDLE_MANIFEST_NAME} unsupported CoreML ace_bundle.decoder_backend: {ace_bundle['decoder_backend']!r}"
            )
    if "render_profiles" in ace_bundle:
        _validate_coreml_render_profiles(ace_bundle["render_profiles"])

    if "compile_options" in root and root["compile_options"] is not None:
        co = root["compile_options"]
        if not isinstance(co, dict):
            raise BbpackError(
                f"{ACCEL_BUNDLE_MANIFEST_NAME} 'compile_options' must be a JSON object"
            )
        if co.get("htp_arch") is not None:
            raise BbpackError(
                f"{ACCEL_BUNDLE_MANIFEST_NAME} CoreML bundle must not specify compile_options.htp_arch"
            )
        if "lm_max_seq" in co and co["lm_max_seq"] is not None:
            lm_max_seq = _require_coreml_int(co, "lm_max_seq", "compile_options")
            if lm_max_seq != capacity:
                raise BbpackError(
                    f"{ACCEL_BUNDLE_MANIFEST_NAME} compile_options.lm_max_seq={lm_max_seq} disagrees with ace_bundle.capacity={capacity}"
                )

    sgs = root.get("subgraphs")
    declared_ids: list[str] = []
    if isinstance(sgs, list):
        if not sgs:
            raise BbpackError(
                f"{ACCEL_BUNDLE_MANIFEST_NAME} 'subgraphs' must be a non-empty list or object"
            )
        seen_ids: set[str] = set()
        for item in sgs:
            if not _is_coreml_safe_id(item):
                raise BbpackError(
                    f"{ACCEL_BUNDLE_MANIFEST_NAME} invalid CoreML subgraph id: {item!r}"
                )
            if item in seen_ids:
                raise BbpackError(
                    f"{ACCEL_BUNDLE_MANIFEST_NAME} duplicate CoreML subgraph id: {item!r}"
                )
            seen_ids.add(item)
            declared_ids.append(item)
    elif isinstance(sgs, dict):
        if not sgs:
            raise BbpackError(
                f"{ACCEL_BUNDLE_MANIFEST_NAME} 'subgraphs' must be a non-empty list or object"
            )
        for key, val in sgs.items():
            if not _is_coreml_safe_id(key):
                raise BbpackError(
                    f"{ACCEL_BUNDLE_MANIFEST_NAME} invalid CoreML subgraph id: {key!r}"
                )
            if not isinstance(val, dict):
                raise BbpackError(
                    f"{ACCEL_BUNDLE_MANIFEST_NAME} subgraph entry for {key!r} must be a JSON object"
                )
            declared_ids.append(key)
    else:
        raise BbpackError(
            f"{ACCEL_BUNDLE_MANIFEST_NAME} CoreML bundle requires 'subgraphs' as a non-empty list or object"
        )

    reserved_declared = sorted(set(declared_ids) & _COREML_RESERVED_NON_LOGICAL_IDS)
    if reserved_declared:
        raise BbpackError(
            f"{ACCEL_BUNDLE_MANIFEST_NAME} physical asset id(s) must not be declared in logical 'subgraphs': {reserved_declared}"
        )

    # Classify all `accel/coreml/` entries and enforce per-.mlmodelc depth & entry-count bounds.
    prefix = "accel/coreml/"
    _check_case_insensitive_path_conflicts(files_map.keys(), "CoreML archive")
    has_cpu_stages = f"{prefix}{COREML_CPU_STAGES_FILENAME}" in files_map

    dspark = ace_bundle.get("dspark")
    if has_cpu_stages and dspark is None:
        raise BbpackError(
            f"{ACCEL_BUNDLE_MANIFEST_NAME} 16-slot {COREML_CPU_STAGES_FILENAME} hybrid bundle requires ace_bundle.dspark"
        )
    required_ids = set(_COREML_BASE_REQUIRED_SUBGRAPHS)
    if dspark is not None:
        if not isinstance(dspark, dict):
            raise BbpackError(
                f"{ACCEL_BUNDLE_MANIFEST_NAME} ace_bundle.dspark must be a JSON object"
            )
        required_ids.update(_COREML_DSPARK_EXTRA_SUBGRAPHS)
        if has_cpu_stages:
            # Slim 16-slot hybrid DSpark bundles may omit duplicate `head` and rely on `head_raw`.
            required_ids.discard("head")
    missing_req = sorted(required_ids - set(declared_ids))
    if missing_req:
        raise BbpackError(
            f"{ACCEL_BUNDLE_MANIFEST_NAME} CoreML bundle missing required subgraph(s): {missing_req}"
        )
    mlmodelc_nested: dict[str, set[str]] = {}
    top_bins: set[str] = set()
    top_audits: set[str] = set()
    for rel in files_map:
        if not rel.startswith(prefix):
            continue
        kind, group = _validate_coreml_entry_path(rel)
        if kind == "mlmodelc":
            sub_inside = rel[len(prefix) + len(group) + 1 :]
            segs = sub_inside.split("/")
            tracked = mlmodelc_nested.setdefault(group, set())
            # Count every intermediate directory and file (matching `validate_mlmodelc_dir`).
            for i in range(1, len(segs) + 1):
                tracked.add("/".join(segs[:i]))
            if len(tracked) > MAX_MLMODELC_ENTRIES:
                raise BbpackError(
                    f"CoreML model {group!r} exceeds max entry count {MAX_MLMODELC_ENTRIES}"
                )
        elif kind == "bin":
            top_bins.add(group)
        elif kind == "audit":
            top_audits.add(group)

    mlmodelc_dirs = set(mlmodelc_nested.keys())
    allowed_mlmodelc: set[str] = set()

    # Validate each declared logical subgraph has `<id>.audit.json` and single dir or exact `_a`/`_b` pair.
    for sg_id in declared_ids:
        audit_name = f"{sg_id}.audit.json"
        if audit_name not in top_audits:
            raise BbpackError(
                f"Missing CoreML audit JSON for subgraph {sg_id!r}: expected {audit_name!r}"
            )
        base_dir = f"{sg_id}.mlmodelc"
        has_base = base_dir in mlmodelc_dirs
        shard_letters: list[str] = []
        shard_prefix = f"{sg_id}_"
        for d in mlmodelc_dirs:
            if not d.startswith(shard_prefix):
                continue
            m = _COREML_SHARD_RE.match(d)
            if m and m.group(1) == sg_id:
                shard_letters.append(m.group(2))
        shard_letters.sort()

        if shard_letters and sg_id not in _COREML_CHAINABLE_SUBGRAPHS:
            raise BbpackError(
                f"CoreML subgraph {sg_id!r} does not allow physical sub-shard splitting"
            )
        if has_base and shard_letters:
            raise BbpackError(
                f"Ambiguous CoreML subgraph {sg_id!r}: both base .mlmodelc and sub-shard chain exist"
            )
        if shard_letters:
            if shard_letters != ["a", "b"]:
                raise BbpackError(
                    f"CoreML sub-shard chain for {sg_id!r} must be exact _a/_b, got {shard_letters}"
                )
            allowed_mlmodelc.add(f"{sg_id}_a.mlmodelc")
            allowed_mlmodelc.add(f"{sg_id}_b.mlmodelc")
        elif has_base:
            if has_cpu_stages and sg_id in _COREML_HYBRID_REQUIRED_SPLIT_DITS:
                raise BbpackError(
                    f"16-slot {COREML_CPU_STAGES_FILENAME} hybrid bundle requires two-shard _a/_b for {sg_id!r}"
                )
            allowed_mlmodelc.add(base_dir)
        elif has_cpu_stages and sg_id in _COREML_CPU_HOSTED_SET:
            continue
        else:
            raise BbpackError(
                f"Missing CoreML subgraph model directory for {sg_id!r}"
            )

    # Vocoder contract: monolithic vocoder_256 OR two-shard vocoder_256_a/b (mutually exclusive);
    # 16-slot hybrid requires vocoder_256 (mono or pair) and forbids vocoder_128.
    has_v256_mono = "vocoder_256.mlmodelc" in mlmodelc_dirs
    has_v256_a = "vocoder_256_a.mlmodelc" in mlmodelc_dirs
    has_v256_b = "vocoder_256_b.mlmodelc" in mlmodelc_dirs
    has_v256_pair = has_v256_a and has_v256_b
    has_v128 = "vocoder_128.mlmodelc" in mlmodelc_dirs
    if has_v256_mono and (has_v256_a or has_v256_b):
        raise BbpackError(
            "Ambiguous CoreML vocoder_256: cannot mix vocoder_256.mlmodelc with vocoder_256_a/b.mlmodelc"
        )
    if has_v256_a != has_v256_b:
        raise BbpackError(
            "Incomplete two-shard CoreML vocoder_256: requires both vocoder_256_a.mlmodelc and vocoder_256_b.mlmodelc"
        )
    if has_cpu_stages:
        if not (has_v256_mono or has_v256_pair):
            raise BbpackError(
                f"16-slot {COREML_CPU_STAGES_FILENAME} hybrid bundle requires vocoder_256.mlmodelc or vocoder_256_a/b.mlmodelc"
            )
        if has_v128:
            raise BbpackError(
                f"16-slot {COREML_CPU_STAGES_FILENAME} hybrid bundle forbids vocoder_128.mlmodelc"
            )
    elif not (has_v256_mono or has_v256_pair or has_v128):
        raise BbpackError(
            "CoreML bundle requires vocoder_256.mlmodelc, vocoder_256_a/b.mlmodelc, or vocoder_128.mlmodelc"
        )
    if "coreml_vocoder_256" in root:
        voc_meta = root["coreml_vocoder_256"]
        if not isinstance(voc_meta, dict) or voc_meta.get("mode") not in ("monolithic", "two_shard"):
            raise BbpackError(
                f"{ACCEL_BUNDLE_MANIFEST_NAME} coreml_vocoder_256 must be an object with mode 'monolithic' or 'two_shard'"
            )
        if voc_meta["mode"] == "two_shard" and not has_v256_pair:
            raise BbpackError(
                f"{ACCEL_BUNDLE_MANIFEST_NAME} coreml_vocoder_256.mode is 'two_shard' but vocoder_256_a/b.mlmodelc are missing"
            )
        if voc_meta["mode"] == "monolithic" and not has_v256_mono:
            raise BbpackError(
                f"{ACCEL_BUNDLE_MANIFEST_NAME} coreml_vocoder_256.mode is 'monolithic' but vocoder_256.mlmodelc is missing"
            )
    allowed_mlmodelc.update(v for v in _COREML_VOCODER_DIRS if v in mlmodelc_dirs)

    # Reject orphaned `<name>.audit.json` not belonging to any declared logical subgraph.
    expected_audits = {f"{sg_id}.audit.json" for sg_id in declared_ids}
    orphan_audits = sorted(top_audits - expected_audits)
    if orphan_audits:
        raise BbpackError(
            f"Orphaned CoreML audit JSON file(s) not declared in 'subgraphs': {orphan_audits}"
        )

    # Validate optional dspark metadata & assets (matching Rust `DsparkMeta` serde + validate).
    allowed_bins: set[str] = set()
    if dspark is not None:
        _require_coreml_int(dspark, "block_size", "ace_bundle.dspark", allowed=(8,))
        _require_coreml_int(dspark, "verify_n", "ace_bundle.dspark", allowed=(8,), max_val=capacity)
        # Non-Option `#[serde(default = "...")]` usize fields reject null in Rust serde_json.
        if "layers" in dspark:
            _require_coreml_int(dspark, "layers", "ace_bundle.dspark", allowed=(5,))
        if "kv_heads" in dspark:
            _require_coreml_int(dspark, "kv_heads", "ace_bundle.dspark", allowed=(2,))
        if "head_dim" in dspark:
            _require_coreml_int(dspark, "head_dim", "ace_bundle.dspark", allowed=(256,))
        if "width" in dspark:
            _require_coreml_int(dspark, "width", "ace_bundle.dspark", allowed=(2048,))
        base_append = 1
        if "append_seq" in dspark and dspark["append_seq"] is not None:
            base_append = _require_coreml_int(dspark, "append_seq", "ace_bundle.dspark", allowed=(1,))
        if "append_seqs" in dspark and dspark["append_seqs"] is not None:
            seqs = dspark["append_seqs"]
            if not isinstance(seqs, list) or not seqs:
                raise BbpackError(
                    f"{ACCEL_BUNDLE_MANIFEST_NAME} ace_bundle.dspark.append_seqs must be a non-empty list"
                )
            seen_seqs: set[int] = set()
            for s in seqs:
                if type(s) is not int or s <= 0 or s > capacity or s in seen_seqs:
                    raise BbpackError(
                        f"{ACCEL_BUNDLE_MANIFEST_NAME} invalid ace_bundle.dspark.append_seqs entry: {s!r}"
                    )
                seen_seqs.add(s)
            if base_append not in seen_seqs:
                raise BbpackError(
                    f"{ACCEL_BUNDLE_MANIFEST_NAME} ace_bundle.dspark.append_seqs must contain append_seq={base_append}"
                )
        if any(
            (m := _COREML_SHARD_RE.match(d)) and m.group(1) == "dspark_append"
            for d in mlmodelc_dirs
        ):
            raise BbpackError(
                "CoreML dspark_append does not allow physical sub-shard splitting"
            )
        if "dspark_append.mlmodelc" not in mlmodelc_dirs:
            raise BbpackError(
                "CoreML bundle with dspark requires single directory dspark_append.mlmodelc"
            )
        allowed_mlmodelc.add("dspark_append.mlmodelc")
        markov_asset = dspark.get("markov_asset")
        if markov_asset is not None:
            try:
                _is_safe_basename(markov_asset, f"{ACCEL_BUNDLE_MANIFEST_NAME} dspark.markov_asset")
            except BbpackError as exc:
                raise BbpackError(
                    f"{ACCEL_BUNDLE_MANIFEST_NAME} invalid dspark.markov_asset: {markov_asset!r}"
                ) from exc
            if not markov_asset.lower().endswith(".bin"):
                raise BbpackError(
                    f"{ACCEL_BUNDLE_MANIFEST_NAME} invalid dspark.markov_asset: {markov_asset!r}"
                )
            if markov_asset not in top_bins:
                raise BbpackError(
                    f"Missing declared CoreML dspark.markov_asset: {markov_asset!r}"
                )
            allowed_bins.add(markov_asset)

    stray_mlmodelc = sorted(mlmodelc_dirs - allowed_mlmodelc)
    if stray_mlmodelc:
        raise BbpackError(
            f"Undeclared stray CoreML .mlmodelc directories: {stray_mlmodelc}"
        )
    stray_bins = sorted(top_bins - allowed_bins)
    if stray_bins:
        raise BbpackError(
            f"Undeclared stray top-level CoreML .bin files: {stray_bins}"
        )


def _validate_bundle_requirements(accel_backend: str, root: Mapping[str, Any]) -> None:
    """Validate optional `graph_variant` / `requires` fields and cross-field contradictions."""
    graph_variant: str | None = None
    if "graph_variant" in root:
        gv = root["graph_variant"]
        if not isinstance(gv, str) or gv not in _ALLOWED_GRAPH_VARIANTS:
            raise BbpackError(
                f"{ACCEL_BUNDLE_MANIFEST_NAME} invalid graph_variant: {gv!r}"
            )
        graph_variant = gv

    req_fp16: bool | None = None
    min_vtcm_mb = 0
    if "requires" in root:
        req = root["requires"]
        if not isinstance(req, dict):
            raise BbpackError(
                f"{ACCEL_BUNDLE_MANIFEST_NAME} 'requires' must be a JSON object"
            )
        unknown = sorted(set(req.keys()) - _ALLOWED_REQUIRES_KEYS)
        if unknown:
            raise BbpackError(
                f"{ACCEL_BUNDLE_MANIFEST_NAME} unknown keys in 'requires': {unknown}"
            )
        if "fp16" in req:
            v = req["fp16"]
            if type(v) is not bool:
                raise BbpackError(
                    f"{ACCEL_BUNDLE_MANIFEST_NAME} requires.fp16 must be a boolean, got {v!r}"
                )
            req_fp16 = v
        if "min_vtcm_mb" in req:
            v = req["min_vtcm_mb"]
            if type(v) is not int or v < 0 or v > _MAX_MIN_VTCM_MB:
                raise BbpackError(
                    f"{ACCEL_BUNDLE_MANIFEST_NAME} requires.min_vtcm_mb must be an integer in 0..{_MAX_MIN_VTCM_MB}, got {v!r}"
                )
            min_vtcm_mb = v

    co_fp16: bool | None = None
    has_qnn_compile_opts = False
    if "compile_options" in root:
        co = root["compile_options"]
        if not isinstance(co, dict):
            raise BbpackError(
                f"{ACCEL_BUNDLE_MANIFEST_NAME} 'compile_options' must be a JSON object"
            )
        has_qnn_compile_opts = "htp_arch" in co or "fp16_precision" in co
        if "fp16_precision" in co:
            v = co["fp16_precision"]
            if type(v) is not bool:
                raise BbpackError(
                    f"{ACCEL_BUNDLE_MANIFEST_NAME} compile_options.fp16_precision must be a boolean, got {v!r}"
                )
            co_fp16 = v

    target_tag = root.get("target_tag")
    if accel_backend != "qnn":
        if min_vtcm_mb > 0 or has_qnn_compile_opts or graph_variant is not None or (
            isinstance(target_tag, str) and target_tag.startswith("qnn:")
        ):
            raise BbpackError(
                f"{ACCEL_BUNDLE_MANIFEST_NAME} non-QNN backend {accel_backend!r} cannot declare QNN-specific requirements or compile_options"
            )

    if graph_variant == "int_only" and req_fp16 is True:
        raise BbpackError(
            f"{ACCEL_BUNDLE_MANIFEST_NAME} contradiction: graph_variant='int_only' with requires.fp16=true"
        )
    if graph_variant == "fp16_mixed" and req_fp16 is False:
        raise BbpackError(
            f"{ACCEL_BUNDLE_MANIFEST_NAME} contradiction: graph_variant='fp16_mixed' with requires.fp16=false"
        )
    if co_fp16 is False and (
        req_fp16 is True
        or graph_variant == "fp16_mixed"
        or (accel_backend == "qnn" and req_fp16 is not False and graph_variant != "int_only")
    ):
        raise BbpackError(
            f"{ACCEL_BUNDLE_MANIFEST_NAME} contradiction: compile_options.fp16_precision=false requires explicit graph_variant='int_only' or requires.fp16=false"
        )
    if co_fp16 is True and (req_fp16 is False or graph_variant == "int_only"):
        raise BbpackError(
            f"{ACCEL_BUNDLE_MANIFEST_NAME} contradiction: compile_options.fp16_precision=true conflicts with integer-only requirement"
        )


def _validate_accel_bundle_manifest(
    accel_backend: str,
    files_map: Mapping[str, str],
    manifest_bytes: bytes,
    *,
    expected_model_fp: str | None = None,
) -> None:
    """Enforce exact Android BbpackInstaller.resolveSignedBbpackAccelPlan two-way parity,
    or CoreML pure-data `.mlmodelc` bundle parity for `accelBackend == 'coreml'`."""
    if accel_backend == "none":
        return
    if not manifest_bytes or len(manifest_bytes) > MAX_ACCEL_BUNDLE_MANIFEST_BYTES:
        raise BbpackError(
            f"{ACCEL_BUNDLE_MANIFEST_NAME} empty or exceeds {MAX_ACCEL_BUNDLE_MANIFEST_BYTES} bytes"
        )
    try:
        text = manifest_bytes.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise BbpackError(f"{ACCEL_BUNDLE_MANIFEST_NAME} is not valid UTF-8") from exc
    try:
        root = json.loads(
            text,
            object_pairs_hook=_no_dup_bundle_manifest_pairs_hook,
            parse_int=_parse_bundle_int,
            parse_float=_parse_bundle_float,
            parse_constant=lambda c: (_ for _ in ()).throw(
                BbpackError(f"Invalid JSON constant in {ACCEL_BUNDLE_MANIFEST_NAME}: {c}")
            ),
        )
    except RecursionError as exc:
        raise BbpackError(
            f"{ACCEL_BUNDLE_MANIFEST_NAME} JSON nesting too deep (max depth {_MAX_BUNDLE_JSON_DEPTH})"
        ) from exc
    except json.JSONDecodeError as exc:
        raise BbpackError(f"Malformed {ACCEL_BUNDLE_MANIFEST_NAME} JSON: {exc}") from exc
    if not isinstance(root, dict):
        raise BbpackError(f"{ACCEL_BUNDLE_MANIFEST_NAME} root must be a JSON object")
    _check_bundle_json_depth(root)

    schema_ver = root.get("schema_version")
    if type(schema_ver) is not int or schema_ver != 1:
        raise BbpackError(
            f"{ACCEL_BUNDLE_MANIFEST_NAME} requires integer schema_version == 1, got {schema_ver!r}"
        )
    if "backend_id" in root:
        if not isinstance(root["backend_id"], str) or root["backend_id"] != accel_backend:
            raise BbpackError(
                f"{ACCEL_BUNDLE_MANIFEST_NAME} backend_id={root['backend_id']!r} != {accel_backend!r}"
            )
    _validate_bundle_requirements(accel_backend, root)

    if accel_backend == "coreml":
        if root.get("backend_id") != "coreml":
            raise BbpackError(
                f"{ACCEL_BUNDLE_MANIFEST_NAME} CoreML bundle requires backend_id == 'coreml'"
            )
        _validate_coreml_bundle_manifest(
            root, files_map, expected_model_fp=expected_model_fp
        )
        return

    declared: dict[str, str] = {}

    def _collect_files(fmap: Any) -> None:
        if not isinstance(fmap, dict) or not fmap:
            raise BbpackError(f"{ACCEL_BUNDLE_MANIFEST_NAME} 'files' must be a non-empty object")
        for k, v in fmap.items():
            if not isinstance(k, str) or not isinstance(v, str):
                raise BbpackError(f"{ACCEL_BUNDLE_MANIFEST_NAME} file entries must be string -> string")
            if (
                not _is_safe_accel_asset_name(k)
                or k == ACCEL_BUNDLE_MANIFEST_NAME
                or not SHA256_HEX_RE.match(v)
            ):
                raise BbpackError(f"Invalid {ACCEL_BUNDLE_MANIFEST_NAME} file entry: {k!r}")
            prev = declared.get(k)
            if prev is not None and prev != v:
                raise BbpackError(f"Conflicting SHA-256 for {k!r} in {ACCEL_BUNDLE_MANIFEST_NAME}")
            declared[k] = v

    if "subgraphs" in root:
        sgs = root["subgraphs"]
        if not isinstance(sgs, dict) or not sgs:
            raise BbpackError(f"{ACCEL_BUNDLE_MANIFEST_NAME} 'subgraphs' must be a non-empty object")
        for sg_obj in sgs.values():
            if not isinstance(sg_obj, dict) or "files" not in sg_obj:
                raise BbpackError(f"Invalid subgraph entry in {ACCEL_BUNDLE_MANIFEST_NAME}")
            _collect_files(sg_obj["files"])
    elif "files" in root:
        _collect_files(root["files"])
    else:
        raise BbpackError(f"{ACCEL_BUNDLE_MANIFEST_NAME} requires 'subgraphs' or 'files'")

    prefix = f"accel/{accel_backend}/"
    packed_accel: dict[str, str] = {}
    for rel, digest in files_map.items():
        if not rel.startswith(prefix):
            continue
        sub = rel[len(prefix) :]
        if "/" in sub or not _is_safe_accel_asset_name(sub):
            raise BbpackError(f"Unsupported accelerator entry path for Android staging: {rel!r}")
        if sub == ACCEL_BUNDLE_MANIFEST_NAME:
            continue
        packed_accel[sub] = digest

    if set(packed_accel.keys()) != set(declared.keys()):
        extra = sorted(set(packed_accel.keys()) - set(declared.keys()))
        missing = sorted(set(declared.keys()) - set(packed_accel.keys()))
        raise BbpackError(
            f"{ACCEL_BUNDLE_MANIFEST_NAME} two-way file mismatch "
            f"(undeclared_extra={extra}, missing={missing})"
        )
    for fname, exp_sha in declared.items():
        if packed_accel[fname] != exp_sha:
            raise BbpackError(
                f"{ACCEL_BUNDLE_MANIFEST_NAME} SHA-256 mismatch for {fname!r}: "
                f"bundle={exp_sha}, file={packed_accel[fname]}"
            )


def _collect_dir_files(root_dir: Path, archive_prefix: str) -> list[tuple[str, Path]]:
    _assert_directory_no_symlink(root_dir)
    collected: list[tuple[str, Path]] = []
    for dirpath, dirnames, filenames in os.walk(root_dir, followlinks=False):
        dp = Path(dirpath)
        for dname in sorted(dirnames):
            _assert_directory_no_symlink(dp / dname)
        dirnames.sort()
        for fname in sorted(filenames):
            fpath = dp / fname
            _assert_regular_file_no_symlink(fpath)
            rel_sub = fpath.relative_to(root_dir).as_posix()
            arc_path = _validate_archive_relpath(f"{archive_prefix}/{rel_sub}")
            collected.append((arc_path, fpath))
    return collected


# Pure Python 3.11+ stdlib RFC 8032 Ed25519 & RFC 8410 PKCS#8 PEM codec
# (zero third-party Python dependencies).
_ED25519_P = (1 << 255) - 19
_ED25519_L = (1 << 252) + 27742317777372353535851937790883648493
_ED25519_D = (-121665 * pow(121666, -1, _ED25519_P)) % _ED25519_P
_ED25519_I = pow(2, (_ED25519_P - 1) // 4, _ED25519_P)
_ED25519_IDENTITY = (0, 1, 1, 0)
_PKCS8_ED25519_PREFIX = bytes.fromhex("302e020100300506032b657004220420")


def _ed25519_point_add(
    p1: tuple[int, int, int, int],
    p2: tuple[int, int, int, int],
) -> tuple[int, int, int, int]:
    x1, y1, z1, t1 = p1
    x2, y2, z2, t2 = p2
    p = _ED25519_P
    a = ((y1 - x1) * (y2 - x2)) % p
    b = ((y1 + x1) * (y2 + x2)) % p
    c = (t1 * 2 * _ED25519_D * t2) % p
    d = (z1 * 2 * z2) % p
    e = (b - a) % p
    f = (d - c) % p
    g = (d + c) % p
    h = (b + a) % p
    return ((e * f) % p, (g * h) % p, (f * g) % p, (e * h) % p)


def _ed25519_point_mul(
    point: tuple[int, int, int, int],
    scalar: int,
) -> tuple[int, int, int, int]:
    acc = _ED25519_IDENTITY
    addend = point
    k = scalar
    while k > 0:
        if k & 1:
            acc = _ed25519_point_add(acc, addend)
        addend = _ed25519_point_add(addend, addend)
        k >>= 1
    return acc


def _ed25519_point_equal(
    p1: tuple[int, int, int, int],
    p2: tuple[int, int, int, int],
) -> bool:
    x1, y1, z1, _ = p1
    x2, y2, z2, _ = p2
    p = _ED25519_P
    return (x1 * z2 - x2 * z1) % p == 0 and (y1 * z2 - y2 * z1) % p == 0


def _ed25519_encode_point(point: tuple[int, int, int, int]) -> bytes:
    x, y, z, _ = point
    p = _ED25519_P
    zinv = pow(z, -1, p)
    ax = (x * zinv) % p
    ay = (y * zinv) % p
    out = bytearray(ay.to_bytes(32, "little"))
    if ax & 1:
        out[31] |= 0x80
    return bytes(out)


def _ed25519_decode_point(raw: bytes) -> tuple[int, int, int, int]:
    if len(raw) != 32:
        raise BbpackError("Invalid Ed25519 point length")
    p = _ED25519_P
    sign = (raw[31] >> 7) & 1
    y = int.from_bytes(raw, "little") & ((1 << 255) - 1)
    if y >= p:
        raise BbpackError("Non-canonical Ed25519 y coordinate")
    u = (y * y - 1) % p
    v = (_ED25519_D * y * y + 1) % p
    x2 = (u * pow(v, -1, p)) % p
    x = pow(x2, (p + 3) // 8, p)
    if (x * x - x2) % p != 0:
        x = (x * _ED25519_I) % p
    if (x * x - x2) % p != 0:
        raise BbpackError("Invalid Ed25519 curve point")
    if x == 0 and sign == 1:
        raise BbpackError("Non-canonical Ed25519 zero x coordinate")
    if (x & 1) != sign:
        x = (p - x) % p
    return (x, y, 1, (x * y) % p)


def _ed25519_base_point() -> tuple[int, int, int, int]:
    by = (4 * pow(5, -1, _ED25519_P)) % _ED25519_P
    return _ed25519_decode_point(by.to_bytes(32, "little"))


_ED25519_BASE = _ed25519_base_point()


def _ed25519_clamp_scalar(digest_prefix: bytes) -> int:
    arr = bytearray(digest_prefix[:32])
    arr[0] &= 248
    arr[31] &= 127
    arr[31] |= 64
    return int.from_bytes(arr, "little")


def _ed25519_public_bytes_from_seed(seed: bytes) -> bytes:
    if len(seed) != 32:
        raise BbpackError("Ed25519 seed must be 32 bytes")
    h = hashlib.sha512(seed).digest()
    a = _ed25519_clamp_scalar(h[:32])
    return _ed25519_encode_point(_ed25519_point_mul(_ED25519_BASE, a))


def _ed25519_sign_seed(seed: bytes, message: bytes) -> bytes:
    if len(seed) != 32:
        raise BbpackError("Ed25519 seed must be 32 bytes")
    h = hashlib.sha512(seed).digest()
    a = _ed25519_clamp_scalar(h[:32])
    prefix = h[32:]
    pub = _ed25519_encode_point(_ed25519_point_mul(_ED25519_BASE, a))
    r = int.from_bytes(hashlib.sha512(prefix + message).digest(), "little") % _ED25519_L
    r_bytes = _ed25519_encode_point(_ed25519_point_mul(_ED25519_BASE, r))
    k = int.from_bytes(hashlib.sha512(r_bytes + pub + message).digest(), "little") % _ED25519_L
    s = (r + k * a) % _ED25519_L
    return r_bytes + s.to_bytes(32, "little")


def _ed25519_verify_raw(pub_bytes: bytes, sig_bytes: bytes, message: bytes) -> bool:
    if len(pub_bytes) != 32 or len(sig_bytes) != 64:
        return False
    try:
        a_point = _ed25519_decode_point(pub_bytes)
        if _ed25519_point_equal(_ed25519_point_mul(a_point, 8), _ED25519_IDENTITY):
            return False
        r_point = _ed25519_decode_point(sig_bytes[:32])
    except BbpackError:
        return False
    s = int.from_bytes(sig_bytes[32:], "little")
    if s >= _ED25519_L:
        return False
    k = int.from_bytes(hashlib.sha512(sig_bytes[:32] + pub_bytes + message).digest(), "little") % _ED25519_L
    lhs = _ed25519_point_mul(_ED25519_BASE, s)
    rhs = _ed25519_point_add(r_point, _ed25519_point_mul(a_point, k))
    return _ed25519_point_equal(lhs, rhs)


def _encode_ed25519_pkcs8_pem(seed: bytes) -> bytes:
    if len(seed) != 32:
        raise BbpackError("Ed25519 seed must be 32 bytes")
    der = _PKCS8_ED25519_PREFIX + seed
    b64 = base64.encodebytes(der).decode("ascii").strip()
    return f"-----BEGIN PRIVATE KEY-----\n{b64}\n-----END PRIVATE KEY-----\n".encode("ascii")


def _parse_unencrypted_pkcs8_ed25519_seed(pem_bytes: bytes) -> bytes | None:
    try:
        text = pem_bytes.decode("ascii")
    except UnicodeDecodeError:
        return None
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    if len(lines) < 3 or lines[0] != "-----BEGIN PRIVATE KEY-----" or lines[-1] != "-----END PRIVATE KEY-----":
        return None
    try:
        der = base64.b64decode("".join(lines[1:-1]), validate=True)
    except Exception:
        return None
    if len(der) == 48 and der[:16] == _PKCS8_ED25519_PREFIX:
        return der[16:48]
    return None


def _load_ed25519_seed(key_path: Path) -> bytes:
    try:
        _assert_regular_file_no_symlink(key_path)
        raw = key_path.read_bytes()
    except BbpackError:
        raise BbpackError("Invalid or symlinked Ed25519 signing key (<redacted>)") from None
    except Exception:
        raise BbpackError("Failed to load Ed25519 signing key (<redacted>)") from None

    password_env = os.environ.get("BELLBIRD_BBPACK_SIGNING_KEY_PASSWORD")
    if not password_env:
        seed = _parse_unencrypted_pkcs8_ed25519_seed(raw)
        if seed is not None:
            return seed

    # Optional fallback to `cryptography` for encrypted PEMs or non-minimal PKCS#8 wrappers.
    try:
        from cryptography.hazmat.primitives import serialization
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

        password = password_env.encode("utf-8") if password_env else None
        key = serialization.load_pem_private_key(raw, password=password)
        if not isinstance(key, Ed25519PrivateKey):
            raise BbpackError("Signing key is not an Ed25519 private key (<redacted>)")
        return key.private_bytes(
            encoding=serialization.Encoding.Raw,
            format=serialization.PrivateFormat.Raw,
            encryption_algorithm=serialization.NoEncryption(),
        )
    except BbpackError:
        raise
    except Exception:
        raise BbpackError("Failed to load Ed25519 signing key (<redacted>)") from None


def _ed25519_public_bytes_prefer_cryptography(seed: bytes) -> bytes:
    try:
        from cryptography.exceptions import UnsupportedAlgorithm
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
        from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
    except ImportError:
        return _ed25519_public_bytes_from_seed(seed)
    try:
        return (
            Ed25519PrivateKey.from_private_bytes(seed)
            .public_key()
            .public_bytes(Encoding.Raw, PublicFormat.Raw)
        )
    except (UnsupportedAlgorithm, ValueError, TypeError):
        raise BbpackError("Ed25519 public key derivation failed (<redacted>)") from None


def public_key_hex_from_private_key(key_path: Path) -> str:
    seed = _load_ed25519_seed(key_path)
    return _ed25519_public_bytes_prefer_cryptography(seed).hex()


def _sign_manifest_bytes(manifest_bytes: bytes, key_path: Path) -> bytes:
    seed = _load_ed25519_seed(key_path)
    try:
        from cryptography.exceptions import UnsupportedAlgorithm
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    except ImportError:
        return _ed25519_sign_seed(seed, manifest_bytes).hex().encode("ascii")
    try:
        sig_raw = Ed25519PrivateKey.from_private_bytes(seed).sign(manifest_bytes)
    except (UnsupportedAlgorithm, ValueError, TypeError):
        raise BbpackError("Ed25519 signing failed (<redacted>)") from None
    return sig_raw.hex().encode("ascii")


def _verify_ed25519_signature(manifest_bytes: bytes, sig_bytes: bytes, pubkey_hex: str) -> None:
    if not ED25519_PUBKEY_HEX_RE.match(pubkey_hex):
        raise BbpackError("Invalid Ed25519 public key hex (expected 64 lowercase hex chars)")
    try:
        sig_text = sig_bytes.decode("ascii").strip()
    except UnicodeDecodeError as exc:
        raise BbpackError(f"{SIGNATURE_NAME} is not valid ASCII") from exc
    if not ED25519_SIG_HEX_RE.match(sig_text):
        raise BbpackError(f"{SIGNATURE_NAME} must be 128 lowercase hex chars")
    pub_bytes = bytes.fromhex(pubkey_hex)
    sig_raw = bytes.fromhex(sig_text)
    try:
        from cryptography.exceptions import InvalidSignature, UnsupportedAlgorithm
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    except ImportError:
        if not _ed25519_verify_raw(pub_bytes, sig_raw, manifest_bytes):
            raise BbpackError("Ed25519 signature verification failed")
        return
    try:
        pub_key = Ed25519PublicKey.from_public_bytes(pub_bytes)
        pub_key.verify(sig_raw, manifest_bytes)
    except InvalidSignature as exc:
        raise BbpackError("Ed25519 signature verification failed") from exc
    except (UnsupportedAlgorithm, ValueError, TypeError) as exc:
        raise BbpackError("Ed25519 signature verification backend error") from exc


class _HashingCountingWriter:
    """Thin stream wrapper so `shutil.copyfileobj` verifies exact bytes & SHA-256 on the fly."""

    def __init__(self, fout: Any, *, compute_sha256: bool) -> None:
        self._fout = fout
        self.written = 0
        self.hasher = hashlib.sha256() if compute_sha256 else None

    def write(self, data: bytes) -> int:
        n = self._fout.write(data)
        self.written += len(data)
        if self.hasher is not None:
            self.hasher.update(data)
        return n


def _write_zip_entry_from_file(
    zf: zipfile.ZipFile,
    arc_path: str,
    src: Path,
    compress_type: int,
    use_zf_compresslevel: bool = False,
    *,
    date_time: tuple[int, int, int, int, int, int] = ZIP_FIXED_DATE_TIME,
    expected_sha256: str | None = None,
    expected_size: int | None = None,
) -> None:
    fin, _ = _open_regular_file_no_symlink(src)
    if use_zf_compresslevel:
        # Passing `str` to `ZipFile.open(..., "w")` uses the public `ZipFile.compression` and
        # `ZipFile.compresslevel` settings with a deterministic (1980, 1, 1) epoch timestamp.
        open_target: str | zipfile.ZipInfo = arc_path
    else:
        info = zipfile.ZipInfo(filename=arc_path, date_time=date_time)
        info.compress_type = compress_type
        info.external_attr = (stat.S_IFREG | 0o644) << 16
        open_target = info
    with fin, zf.open(open_target, mode="w", force_zip64=True) as fout:
        writer = _HashingCountingWriter(fout, compute_sha256=(expected_sha256 is not None))
        shutil.copyfileobj(fin, writer, length=HASH_CHUNK_BYTES)
    if use_zf_compresslevel:
        zf.getinfo(arc_path).external_attr = (stat.S_IFREG | 0o644) << 16
    if expected_size is not None and writer.written != expected_size:
        raise BbpackError(
            f"Source file changed while packing {arc_path!r}: expected {expected_size} bytes, wrote {writer.written}"
        )
    if writer.hasher is not None and writer.hasher.hexdigest() != expected_sha256:
        raise BbpackError(
            f"Source file digest changed while packing {arc_path!r}: expected {expected_sha256}, wrote {writer.hasher.hexdigest()}"
        )


def _write_zip_entry_from_bytes(
    zf: zipfile.ZipFile,
    arc_path: str,
    data: bytes,
    compress_type: int,
    *,
    date_time: tuple[int, int, int, int, int, int] = ZIP_FIXED_DATE_TIME,
) -> None:
    info = zipfile.ZipInfo(filename=arc_path, date_time=date_time)
    info.compress_type = compress_type
    info.external_attr = (stat.S_IFREG | 0o644) << 16
    with zf.open(info, mode="w") as fout:
        fout.write(data)


def _write_zip_archive_atomic(
    out_path: Path,
    entries: list[tuple[str, Path, int, bool]],
    *,
    compresslevel: int | None,
    date_time: tuple[int, int, int, int, int, int] = ZIP_FIXED_DATE_TIME,
    pre_entries: list[tuple[str, bytes, int]] | None = None,
    mode: int | None = None,
    expected_hashes: Mapping[str, str] | None = None,
    expected_sizes: Mapping[str, int] | None = None,
) -> None:
    """Atomically write a ZIP archive (shared by `cmd_pack` and `cmd_pack_shards`)."""
    if out_path.is_symlink():
        raise BbpackError(f"Refusing to write to symlink {out_path}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _assert_no_symlink_ancestors(out_path.parent)
    fd, tmp_name = tempfile.mkstemp(prefix=".bbpack_out_", suffix=".tmp", dir=out_path.parent)
    os.close(fd)
    tmp_path = Path(tmp_name)
    committed = False
    try:
        if mode is not None:
            os.chmod(tmp_path, mode)
        with zipfile.ZipFile(
            tmp_path,
            mode="w",
            compression=zipfile.ZIP_DEFLATED,
            allowZip64=True,
            compresslevel=compresslevel,
        ) as zf:
            for arc_path, data, ctype in pre_entries or ():
                _write_zip_entry_from_bytes(zf, arc_path, data, ctype, date_time=date_time)
            for arc_path, src, compress_type, use_zf_level in entries:
                _write_zip_entry_from_file(
                    zf,
                    arc_path,
                    src,
                    compress_type,
                    use_zf_level,
                    date_time=date_time,
                    expected_sha256=(expected_hashes.get(arc_path) if expected_hashes else None),
                    expected_size=(expected_sizes.get(arc_path) if expected_sizes else None),
                )
        with tmp_path.open("rb") as f:
            os.fsync(f.fileno())
        os.replace(tmp_path, out_path)
        committed = True
    finally:
        if not committed:
            tmp_path.unlink(missing_ok=True)


def cmd_keygen(args: argparse.Namespace) -> int:
    priv_path = Path(args.private_key)
    try:
        is_sym = priv_path.is_symlink()
        exists = priv_path.exists()
    except Exception:
        raise BbpackError("Failed to inspect private key path (<redacted>)") from None
    if is_sym:
        raise BbpackError("Refusing to write private key to symlink (<redacted>)")
    if exists and not args.force:
        raise BbpackError("Refusing to overwrite existing private key (<redacted>) (pass --force)")

    seed = secrets.token_bytes(32)
    pem_bytes = _encode_ed25519_pkcs8_pem(seed)
    pub_hex = _ed25519_public_bytes_prefer_cryptography(seed).hex()

    tmp_path: Path | None = None
    try:
        priv_path.parent.mkdir(parents=True, exist_ok=True)
        _assert_no_symlink_ancestors(priv_path.parent)
        fd, tmp_name = tempfile.mkstemp(prefix=".bbpack_key_", dir=priv_path.parent)
        tmp_path = Path(tmp_name)
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "wb") as f:
            f.write(pem_bytes)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, priv_path)
        tmp_path = None
    except Exception:
        raise BbpackError("Failed to create or write private key (<redacted>)") from None
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except Exception:
                pass

    if args.public_key_out:
        pub_path = Path(args.public_key_out)
        if pub_path.is_symlink():
            raise BbpackError(f"Refusing to write to symlink {pub_path}")
        pub_path.parent.mkdir(parents=True, exist_ok=True)
        pub_path.write_text(pub_hex + "\n", encoding="utf-8")

    print(pub_hex)
    return 0


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    if path.is_symlink():
        raise BbpackError(f"Refusing to write to symlink {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    _assert_no_symlink_ancestors(path.parent)
    fd, tmp_name = tempfile.mkstemp(prefix=".bbpack_out_", suffix=".tmp", dir=path.parent)
    tmp_path = Path(tmp_name)
    committed = False
    try:
        os.fchmod(fd, 0o644)
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
        committed = True
    finally:
        if not committed:
            tmp_path.unlink(missing_ok=True)


def _collect_and_validate_pack_inputs(
    args: argparse.Namespace,
    *,
    strict_pack_version: bool = False,
    require_signing: bool = False,
    enforce_case_insensitive: bool = False,
) -> dict[str, Any]:
    qnn_sdk_version = getattr(args, "qnn_sdk_version", "") or ""
    if len(qnn_sdk_version) > 64:
        raise BbpackError(f"Invalid qnnSdkVersion: {qnn_sdk_version!r}")

    model_path = Path(args.model)
    model_fp = read_qtts_model_fp(model_path)
    model_file = _is_safe_basename(args.model_file or model_path.name, "modelFile")
    common = _validate_common_pack_metadata(
        {
            "packId": args.pack_id,
            "modelId": args.model_id,
            "packVersion": args.pack_version,
            "targetArch": args.target_arch,
            "accelBackend": args.accel_backend,
            "minAppVersionCode": int(args.min_app_version_code),
            "modelFile": model_file,
            "modelFp": model_fp,
        },
        strict_pack_version=strict_pack_version,
    )
    accel_backend = common["accelBackend"]

    compress_qtts = bool(getattr(args, "compress_qtts", False))
    qtts_entry_spec = (zipfile.ZIP_DEFLATED, True) if compress_qtts else (zipfile.ZIP_STORED, False)
    entries: list[tuple[str, Path, int, bool]] = [
        (model_file, model_path, qtts_entry_spec[0], qtts_entry_spec[1])
    ]

    if args.accel_dir:
        if accel_backend == "none":
            raise BbpackError("--accel-dir requires --accel-backend != none")
        accel_files = _collect_dir_files(Path(args.accel_dir), f"accel/{accel_backend}")
        if not accel_files:
            raise BbpackError(f"No files found in --accel-dir: {args.accel_dir}")
        for arc_path, src in accel_files:
            if accel_backend == "coreml" and arc_path == f"accel/coreml/{COREML_CPU_STAGES_FILENAME}":
                entries.append((arc_path, src, qtts_entry_spec[0], qtts_entry_spec[1]))
            else:
                entries.append((arc_path, src, zipfile.ZIP_DEFLATED, False))
    elif accel_backend != "none":
        raise BbpackError(f"--accel-backend={accel_backend!r} requires --accel-dir")

    if getattr(args, "voices_dir", None):
        if accel_backend == "coreml":
            raise BbpackError("--voices-dir is not allowed for CoreML .bbpack archives")
        for arc_path, src in _collect_dir_files(Path(args.voices_dir), "voices"):
            entries.append((arc_path, src, zipfile.ZIP_DEFLATED, False))

    entries.sort(key=lambda item: item[0])
    seen: set[str] = set()
    files_map: dict[str, str] = {}
    file_sizes: dict[str, int] = {}
    for arc_path, src, _, _ in entries:
        if arc_path in seen or arc_path in (MANIFEST_NAME, SIGNATURE_NAME):
            raise BbpackError(f"Duplicate or reserved archive entry: {arc_path!r}")
        seen.add(arc_path)
        st = _assert_regular_file_no_symlink(src)
        file_sizes[arc_path] = st.st_size
        if accel_backend == "coreml" and (st.st_mode & 0o111) != 0:
            raise BbpackError(f"Executable permission bit rejected on CoreML entry: {arc_path!r}")
        if accel_backend != "none" and arc_path.startswith(f"accel/{accel_backend}/"):
            if st.st_size <= 0:
                raise BbpackError(f"Empty accelerator entry rejected: {arc_path!r}")
            if accel_backend == "coreml":
                kind, _ = _validate_coreml_entry_path(arc_path)
                with src.open("rb") as fh:
                    head = fh.read(4)
                _check_coreml_magic_bytes(head, arc_path)
                if kind == "audit":
                    if st.st_size > MAX_AUDIT_JSON_BYTES:
                        raise BbpackError(
                            f"CoreML audit JSON exceeds {MAX_AUDIT_JSON_BYTES} bytes: {arc_path!r}"
                        )
                    _validate_coreml_audit_json(src.read_bytes(), arc_path)
                elif kind == "cpu_stages":
                    cs_hdr = _read_qtts_header(src, verify_crc=True, error_cls=BbpackError)
                    if cs_hdr["model_fp_hex"] != model_fp:
                        raise BbpackError(
                            f"{COREML_CPU_STAGES_FILENAME} modelFp mismatch: sidecar={cs_hdr['model_fp_hex']}, model={model_fp}"
                        )
                    with src.open("rb") as mf:
                        mf.seek(cs_hdr["meta_offset"])
                        raw_meta = mf.read(cs_hdr["meta_size"])
                    if len(raw_meta) != cs_hdr["meta_size"]:
                        raise BbpackError(f"Truncated QTTS metadata in {arc_path!r}")
                    _validate_cpu_stages_meta_bytes(raw_meta, model_fp, arc_path)
        files_map[arc_path] = _sha256_file(src)

    if enforce_case_insensitive or accel_backend == "coreml":
        _check_case_insensitive_path_conflicts(files_map.keys(), "pack inputs")

    manifest = validate_manifest(
        {
            "packSchemaVersion": PACK_SCHEMA_VERSION,
            **common,
            "qnnSdkVersion": qnn_sdk_version,
            "files": files_map,
        }
    )
    if accel_backend != "none":
        bundle_manifest_arc = f"accel/{accel_backend}/{ACCEL_BUNDLE_MANIFEST_NAME}"
        bundle_src = next((src for arc, src, _, _ in entries if arc == bundle_manifest_arc), None)
        if bundle_src is None:
            raise BbpackError(f"Missing {bundle_manifest_arc}")
        with bundle_src.open("rb") as f:
            bundle_manifest_bytes = f.read(MAX_ACCEL_BUNDLE_MANIFEST_BYTES + 1)
        _validate_accel_bundle_manifest(
            accel_backend,
            files_map,
            bundle_manifest_bytes,
            expected_model_fp=model_fp,
        )

    signing_key_arg = args.signing_key or os.environ.get("BELLBIRD_BBPACK_SIGNING_KEY")
    has_accel = accel_backend != "none" or any(p.startswith("accel/") for p in files_map)
    if require_signing and not signing_key_arg:
        raise BbpackError(
            "Signed logical shards require --signing-key or BELLBIRD_BBPACK_SIGNING_KEY"
        )
    if has_accel and not signing_key_arg and not bool(getattr(args, "allow_unsigned_accel", False)):
        raise BbpackError(
            "Accelerated .bbpack requires --signing-key or BELLBIRD_BBPACK_SIGNING_KEY "
            "(pass --allow-unsigned-accel only for negative tests)"
        )

    return {
        "common": common,
        "manifest": manifest,
        "entries": entries,
        "files_map": files_map,
        "file_sizes": file_sizes,
        "signing_key_arg": signing_key_arg,
        "compress_qtts": compress_qtts,
    }


def cmd_pack(args: argparse.Namespace) -> int:
    prepared = _collect_and_validate_pack_inputs(args)
    common = prepared["common"]
    manifest = prepared["manifest"]
    entries = prepared["entries"]
    files_map = prepared["files_map"]
    file_sizes = prepared["file_sizes"]
    signing_key_arg = prepared["signing_key_arg"]
    compress_qtts = prepared["compress_qtts"]

    manifest_bytes = _canonical_manifest_bytes(manifest)
    if len(manifest_bytes) > MAX_MANIFEST_BYTES:
        raise BbpackError(f"{MANIFEST_NAME} exceeds {MAX_MANIFEST_BYTES} bytes")

    sig_bytes: bytes | None = None
    if signing_key_arg:
        sig_bytes = _sign_manifest_bytes(manifest_bytes, Path(signing_key_arg))

    total_archive_entries = len(entries) + 1 + (1 if sig_bytes is not None else 0)
    max_zip_entries = (
        MAX_COREML_ZIP_ENTRIES if common["accelBackend"] == "coreml" else MAX_ZIP_ENTRIES
    )
    if total_archive_entries > max_zip_entries:
        raise BbpackError(
            f"Archive entry count ({total_archive_entries}) exceeds limit ({max_zip_entries})"
        )

    pre_entries: list[tuple[str, bytes, int]] = [
        (MANIFEST_NAME, manifest_bytes, zipfile.ZIP_DEFLATED)
    ]
    if sig_bytes is not None:
        pre_entries.append((SIGNATURE_NAME, sig_bytes, zipfile.ZIP_DEFLATED))

    out_path = Path(args.output)
    _write_zip_archive_atomic(
        out_path,
        entries,
        compresslevel=(1 if compress_qtts else None),
        date_time=ZIP_FIXED_DATE_TIME,
        pre_entries=pre_entries,
        expected_hashes=files_map,
        expected_sizes=file_sizes,
    )

    summary = {
        "ok": True,
        "output": str(out_path),
        "packId": common["packId"],
        "modelFile": common["modelFile"],
        "modelFp": common["modelFp"],
        "signed": sig_bytes is not None,
        "fileCount": len(files_map),
        "sizeBytes": out_path.stat().st_size,
        "sha256": _sha256_file(out_path),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


def _slugify_shard_label(raw: str, fallback: str = "shard") -> str:
    cleaned = re.sub(r"[^a-z0-9_]+", "_", raw.lower()).strip("_")
    if not cleaned or not cleaned[0].isalnum():
        cleaned = fallback
    return cleaned[:48]


def _mlmodelc_family(dir_stem: str) -> str:
    """Group indexed multi-shard families (`dit0_a`, `music0`, `vocoder_256_a`) by base prefix."""
    m = re.match(r"^([a-z]+)(?=[0-9]|_[0-9])", dir_stem.lower())
    return m.group(1) if m else _slugify_shard_label(dir_stem, fallback="model")


def _alpha_suffix(index: int) -> str:
    if index < 26:
        return chr(ord("a") + index)
    return f"{chr(ord('a') + (index // 26) - 1)}{chr(ord('a') + (index % 26))}"


def _plan_logical_shards(
    entries: list[tuple[str, Path, int, bool]],
    file_sizes: Mapping[str, int],
    *,
    model_file: str,
    accel_backend: str,
    max_shard_bytes: int = DEFAULT_SHARD_MAX_BYTES,
    tail_max_bytes: int = DEFAULT_SHARD_TAIL_MAX_BYTES,
) -> list[tuple[str, bool, list[tuple[str, Path, int, bool]]]]:
    """Group pack entries into deterministic descending-peak logical shards.

    Each `.qtts` payload gets its own shard; each `.mlmodelc` directory stays atomic;
    small models + metadata/audits group into `core_meta`; `cmd_pack_shards` then sorts ALL
    shards globally descending by measured `downloadBytes` to minimize
    `installPeakBytes = max_i (sum_{j<i} unpacked[j] + zip[i] + unpacked[i])`.
    """
    if max_shard_bytes <= 0:
        raise BbpackError(f"max_shard_bytes must be > 0, got {max_shard_bytes}")
    if tail_max_bytes <= 0:
        raise BbpackError(f"tail_max_bytes must be > 0, got {tail_max_bytes}")

    cpu_stages_rel = (
        f"accel/coreml/{COREML_CPU_STAGES_FILENAME}" if accel_backend == "coreml" else None
    )
    mlc_prefix = "accel/coreml/"
    qtts_bins: list[tuple[str, int, int, list[tuple[str, Path, int, bool]]]] = []
    mlc_units: dict[str, list[tuple[str, Path, int, bool]]] = {}
    meta_entries: list[tuple[str, Path, int, bool]] = []

    for entry in entries:
        arc_path = entry[0]
        if arc_path == model_file:
            stem = model_file[: -len(".qtts")] if model_file.lower().endswith(".qtts") else model_file
            qtts_bins.append((_slugify_shard_label(stem, "model"), file_sizes[arc_path], 0, [entry]))
        elif cpu_stages_rel is not None and arc_path == cpu_stages_rel:
            qtts_bins.append(("cpu_stages", file_sizes[arc_path], 0, [entry]))
        elif accel_backend == "coreml" and arc_path.startswith(mlc_prefix):
            sub = arc_path[len(mlc_prefix) :]
            if "/" in sub and sub.split("/", 1)[0].endswith(".mlmodelc"):
                root_dir = sub.split("/", 1)[0]
                mlc_units.setdefault(root_dir, []).append(entry)
            else:
                meta_entries.append(entry)
        else:
            meta_entries.append(entry)

    # Group `.mlmodelc` dirs by natural family and chunk each family into <= max_shard_bytes bins.
    family_units: dict[str, list[tuple[str, int, list[tuple[str, Path, int, bool]]]]] = {}
    for root_dir in sorted(mlc_units):
        unit_entries = mlc_units[root_dir]
        unit_bytes = sum(file_sizes[e[0]] for e in unit_entries)
        stem = root_dir[: -len(".mlmodelc")]
        fam = _mlmodelc_family(stem)
        family_units.setdefault(fam, []).append((stem, unit_bytes, unit_entries))

    small_threshold = min(tail_max_bytes // 2, max_shard_bytes // 2)
    tail_cap = min(tail_max_bytes, max_shard_bytes)
    regular_bins: list[tuple[str, int, int, list[tuple[str, Path, int, bool]]]] = list(qtts_bins)
    tail_candidates: list[tuple[str, int, list[tuple[str, Path, int, bool]]]] = []

    for fam, units in sorted(family_units.items()):
        fam_total = sum(u[1] for u in units)
        if len(units) == 1 and fam_total <= small_threshold:
            tail_candidates.append(units[0])
            continue
        bins: list[tuple[int, list[tuple[str, Path, int, bool]]]] = []
        cur_entries: list[tuple[str, Path, int, bool]] = []
        cur_bytes = 0
        for _, u_bytes, u_entries in units:
            if cur_entries and cur_bytes + u_bytes > max_shard_bytes:
                bins.append((cur_bytes, cur_entries))
                cur_entries = []
                cur_bytes = 0
            cur_entries.extend(u_entries)
            cur_bytes += u_bytes
        if cur_entries:
            bins.append((cur_bytes, cur_entries))
        fam_max = max(b[0] for b in bins)
        for idx, (b_bytes, b_entries) in enumerate(bins):
            label = fam if len(bins) == 1 else f"{fam}_{_alpha_suffix(idx)}"
            regular_bins.append((label, fam_max if len(bins) > 1 else b_bytes, idx, b_entries))

    # Pack small `.mlmodelc` units with metadata into `core_meta` while respecting `tail_cap`;
    # fail closed if loose CoreML metadata itself exceeds `tail_cap` (or peel non-manifest files on non-CoreML).
    meta_bytes = sum(file_sizes[e[0]] for e in meta_entries)
    if accel_backend == "coreml" and meta_bytes > tail_cap:
        raise BbpackError(
            f"CoreML metadata entries ({meta_bytes} bytes) exceed tail shard budget ({tail_cap} bytes)"
        )
    tail_entries: list[tuple[str, Path, int, bool]] = list(meta_entries)
    tail_bytes = meta_bytes
    overflow_entries: list[tuple[str, Path, int, bool]] = []
    overflow_bytes = 0
    overflow_bins: list[tuple[int, list[tuple[str, Path, int, bool]]]] = []
    for _, u_bytes, u_entries in sorted(tail_candidates, key=lambda u: (u[1], u[0])):
        if tail_bytes + u_bytes <= tail_cap:
            tail_entries.extend(u_entries)
            tail_bytes += u_bytes
        else:
            if overflow_entries and overflow_bytes + u_bytes > max_shard_bytes:
                overflow_bins.append((overflow_bytes, overflow_entries))
                overflow_entries = []
                overflow_bytes = 0
            overflow_entries.extend(u_entries)
            overflow_bytes += u_bytes
    if overflow_entries:
        overflow_bins.append((overflow_bytes, overflow_entries))
    for idx, (ob_bytes, ob_entries) in enumerate(overflow_bins):
        label = "core_aux" if len(overflow_bins) == 1 else f"core_aux_{_alpha_suffix(idx)}"
        regular_bins.append((label, ob_bytes, idx, ob_entries))

    # If non-CoreML meta_entries alone exceed tail_cap, keep accel_bundle_manifest.json in
    # `core_meta` and peel larger non-manifest files into separate bins.
    if accel_backend != "coreml" and tail_bytes > tail_cap and len(tail_entries) > 1:
        bm_rel = f"accel/{accel_backend}/{ACCEL_BUNDLE_MANIFEST_NAME}" if accel_backend != "none" else ""
        kept: list[tuple[str, Path, int, bool]] = []
        peeled: list[tuple[str, Path, int, bool]] = []
        for entry in tail_entries:
            if entry[0] == bm_rel:
                kept.append(entry)
            else:
                peeled.append(entry)
        peeled.sort(key=lambda e: (-file_sizes[e[0]], e[0]))
        cur_p: list[tuple[str, Path, int, bool]] = []
        cur_pb = 0
        p_bins: list[tuple[int, list[tuple[str, Path, int, bool]]]] = []
        for entry in peeled:
            eb = file_sizes[entry[0]]
            if cur_p and cur_pb + eb > max_shard_bytes:
                p_bins.append((cur_pb, cur_p))
                cur_p = []
                cur_pb = 0
            cur_p.append(entry)
            cur_pb += eb
        if cur_p:
            p_bins.append((cur_pb, cur_p))
        for idx, (pb, pe) in enumerate(p_bins):
            label = "assets" if len(p_bins) == 1 else f"assets_{_alpha_suffix(idx)}"
            regular_bins.append((label, pb, idx, pe))
        tail_entries = kept
        tail_bytes = sum(file_sizes[e[0]] for e in tail_entries)
    if tail_entries and tail_bytes > tail_cap:
        raise BbpackError(
            f"Metadata entries ({tail_bytes} bytes) exceed tail shard budget ({tail_cap} bytes)"
        )

    # Return unnumbered `(base_family, is_multi_bin, sorted_entries)` groups;
    # `cmd_pack_shards` builds every shard ZIP in a staging dir, measures actual `downloadBytes`,
    # sorts ALL shards globally descending by `downloadBytes` (provably minimal peak), and
    # then assigns deterministic `01_..NN_` IDs and `_a/_b` family suffixes.
    raw_groups: list[tuple[str, bool, list[tuple[str, Path, int, bool]]]] = []
    label_counts: dict[str, int] = {}
    for label, _, _, b_entries in regular_bins:
        base_fam = label.rsplit("_", 1)[0] if re.search(r"_[a-z]{1,2}\Z", label) and any(
            other[0].startswith(label.rsplit("_", 1)[0] + "_") and other[0] != label
            for other in regular_bins
        ) else label
        label_counts[base_fam] = label_counts.get(base_fam, 0) + 1
    for label, _, _, b_entries in regular_bins:
        base_fam = label.rsplit("_", 1)[0] if re.search(r"_[a-z]{1,2}\Z", label) and label_counts.get(label.rsplit("_", 1)[0], 0) > 1 else label
        raw_groups.append((base_fam, label_counts.get(base_fam, 0) > 1, sorted(b_entries, key=lambda e: e[0])))
    if tail_entries:
        raw_groups.append(("core_meta", False, sorted(tail_entries, key=lambda e: e[0])))

    if len(raw_groups) > MAX_SHARDS_COUNT:
        raise BbpackError(
            f"Planned shard count ({len(raw_groups)}) exceeds MAX_SHARDS_COUNT ({MAX_SHARDS_COUNT})"
        )
    return raw_groups


def cmd_pack_shards(args: argparse.Namespace) -> int:
    prepared = _collect_and_validate_pack_inputs(
        args,
        strict_pack_version=True,
        require_signing=True,
        enforce_case_insensitive=True,
    )
    common = prepared["common"]
    entries = prepared["entries"]
    files_map = prepared["files_map"]
    file_sizes = prepared["file_sizes"]
    signing_key_arg = prepared["signing_key_arg"]
    compress_qtts = prepared["compress_qtts"]

    max_zip_entries = (
        MAX_COREML_ZIP_ENTRIES if common["accelBackend"] == "coreml" else MAX_ZIP_ENTRIES
    )
    if len(entries) > max_zip_entries:
        raise BbpackError(
            f"Payload entry count ({len(entries)}) exceeds limit ({max_zip_entries})"
        )

    warmup_transient_bytes = int(args.warmup_transient_bytes)
    if warmup_transient_bytes < 0 or warmup_transient_bytes > MAX_ENTRY_BYTES:
        raise BbpackError(f"Invalid --warmup-transient-bytes: {warmup_transient_bytes}")
    if common["accelBackend"] == "coreml" and warmup_transient_bytes < DEFAULT_WARMUP_TRANSIENT_BYTES:
        raise BbpackError(
            f"CoreML --warmup-transient-bytes ({warmup_transient_bytes}) must be >= {DEFAULT_WARMUP_TRANSIENT_BYTES}"
        )
    max_shard_bytes = int(args.max_shard_bytes)
    tail_max_bytes = int(args.tail_max_bytes)

    manifest_stem = _is_safe_slug(
        args.manifest_name or common["packId"], "manifestName"
    )
    # Fail fast on invalid signing key before writing multi-GB shard archives.
    assert signing_key_arg is not None
    _load_ed25519_seed(Path(signing_key_arg))

    out_dir = Path(args.output_dir)
    if out_dir.is_symlink():
        raise BbpackError(f"Refusing to write shards into symlink directory {out_dir}")
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    _assert_no_symlink_ancestors(out_dir.parent)
    if out_dir.exists():
        _assert_directory_no_symlink(out_dir)
        if any(out_dir.iterdir()):
            raise BbpackError(
                f"Refusing to overwrite non-empty output directory {out_dir} "
                "(publish into a fresh version directory)"
            )

    raw_groups = _plan_logical_shards(
        entries,
        file_sizes,
        model_file=common["modelFile"],
        accel_backend=common["accelBackend"],
        max_shard_bytes=max_shard_bytes,
        tail_max_bytes=tail_max_bytes,
    )

    stage_dir = Path(tempfile.mkdtemp(prefix=".bbpack_shards_stage_", dir=out_dir.parent))
    committed = False
    try:
        os.chmod(stage_dir, 0o755)
        built_bins: list[dict[str, Any]] = []
        for idx, (base_fam, is_multi, shard_entries) in enumerate(raw_groups):
            tmp_shard = stage_dir / f".bin_{idx:03d}{SHARD_FILE_SUFFIX}"
            _write_zip_archive_atomic(
                tmp_shard,
                shard_entries,
                compresslevel=(1 if compress_qtts else None),
                date_time=SHARD_FIXED_DATE_TIME,
                mode=0o644,
                expected_hashes=files_map,
                expected_sizes=file_sizes,
            )
            built_bins.append(
                {
                    "base_fam": base_fam,
                    "is_multi": is_multi,
                    "tmp_path": tmp_shard,
                    "sha256": _sha256_file(tmp_shard),
                    "downloadBytes": tmp_shard.stat().st_size,
                    "unpackedBytes": sum(file_sizes[e[0]] for e in shard_entries),
                    "entryCount": len(shard_entries),
                    "tie_key": shard_entries[0][0],
                }
            )

        # Globally optimal descending-peak ordering across ALL shards by actual measured
        # `downloadBytes` (exchange argument: minimizes `max_i (sum_{j<=i} unpacked[j] + download[i])`).
        ordered_bins = sorted(
            built_bins,
            key=lambda b: (-b["downloadBytes"], -b["unpackedBytes"], b["base_fam"], b["tie_key"]),
        )

        width = 2 if len(ordered_bins) < 100 else 3
        fam_seen: dict[str, int] = {}
        shard_items: list[dict[str, Any]] = []
        for pos, b in enumerate(ordered_bins, start=1):
            base_fam = b["base_fam"]
            if b["is_multi"]:
                f_idx = fam_seen.get(base_fam, 0)
                fam_seen[base_fam] = f_idx + 1
                label = f"{base_fam}_{_alpha_suffix(f_idx)}"
            else:
                label = base_fam
            sid = f"{pos:0{width}d}_{_slugify_shard_label(label)}"
            if not SAFE_SHARD_ID_RE.match(sid):
                raise BbpackError(f"Generated unsafe shard id: {sid!r}")
            file_name = f"{sid}{SHARD_FILE_SUFFIX}"
            os.replace(b["tmp_path"], stage_dir / file_name)
            shard_items.append(
                {
                    "id": sid,
                    "fileName": file_name,
                    "sha256": b["sha256"],
                    "downloadBytes": b["downloadBytes"],
                    "unpackedBytes": b["unpackedBytes"],
                    "entryCount": b["entryCount"],
                }
            )

        total_download = sum(s["downloadBytes"] for s in shard_items)
        total_unpacked = sum(s["unpackedBytes"] for s in shard_items)
        install_peak = compute_install_peak_bytes(shard_items)

        shard_manifest = validate_shard_manifest(
            {
                "formatVersion": SHARD_FORMAT_VERSION,
                **common,
                "totalDownloadBytes": total_download,
                "totalUnpackedBytes": total_unpacked,
                "installPeakBytes": install_peak,
                "warmupTransientBytes": warmup_transient_bytes,
                "shards": shard_items,
            }
        )
        manifest_bytes = _canonical_manifest_bytes(shard_manifest)
        if len(manifest_bytes) > MAX_MANIFEST_BYTES:
            raise BbpackError(f"Shard manifest exceeds {MAX_MANIFEST_BYTES} bytes")

        sig_bytes = _sign_manifest_bytes(manifest_bytes, Path(signing_key_arg))
        stage_manifest_path = stage_dir / f"{manifest_stem}{SHARD_MANIFEST_SUFFIX}"
        stage_sig_path = stage_dir / f"{manifest_stem}{SHARD_SIGNATURE_SUFFIX}"
        _atomic_write_bytes(stage_manifest_path, manifest_bytes)
        _atomic_write_bytes(stage_sig_path, sig_bytes)
        manifest_sha = _sha256_file(stage_manifest_path)

        # End-to-end self-verification of staged artifacts BEFORE atomic directory publish:
        # closes any pre-check -> digest TOCTOU window on source files before publication.
        pub_hex = public_key_hex_from_private_key(Path(signing_key_arg))
        verify_bbpack_shards(
            stage_manifest_path,
            signature_path=stage_sig_path,
            shards_dir=stage_dir,
            public_key_hex=pub_hex,
        )

        # Atomic directory publish (works both when out_dir is absent and when out_dir is empty).
        os.replace(stage_dir, out_dir)
        committed = True
    finally:
        if not committed:
            shutil.rmtree(stage_dir, ignore_errors=True)

    manifest_path = out_dir / f"{manifest_stem}{SHARD_MANIFEST_SUFFIX}"
    sig_path = out_dir / f"{manifest_stem}{SHARD_SIGNATURE_SUFFIX}"
    summary = {
        "ok": True,
        "manifest": str(manifest_path),
        "signature": str(sig_path),
        "packId": common["packId"],
        "modelId": common["modelId"],
        "packVersion": common["packVersion"],
        "modelFile": common["modelFile"],
        "modelFp": common["modelFp"],
        "signed": True,
        "shardCount": len(shard_items),
        "fileCount": len(files_map),
        "totalDownloadBytes": total_download,
        "totalUnpackedBytes": total_unpacked,
        "installPeakBytes": install_peak,
        "warmupTransientBytes": warmup_transient_bytes,
        "manifestSha256": manifest_sha,
        "shards": shard_items,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


def _check_zip_central_directory_limit(infos: list[zipfile.ZipInfo], context: str) -> None:
    cd_est_bytes = sum(
        46 + len(info.filename.encode("utf-8")) + len(info.extra) + len(info.comment)
        for info in infos
    )
    if cd_est_bytes > MAX_ZIP_CD_BYTES:
        raise BbpackError(
            f"{context} Central Directory size ({cd_est_bytes}) exceeds limit ({MAX_ZIP_CD_BYTES})"
        )


def _check_coreml_no_exec_bit(info: zipfile.ZipInfo, name: str, context: str) -> None:
    mode = info.external_attr >> 16
    if (mode & 0o111) != 0:
        raise BbpackError(
            f"Executable permission bit rejected on CoreML entry {name!r} in {context} (mode={oct(mode)})"
        )


def _verify_signature_policy(
    manifest_bytes: bytes,
    sig_bytes: bytes | None,
    *,
    pubkey_hex: str | None,
    must_verify_sig: bool,
    sig_label: str,
    strict_pubkey: bool = False,
) -> tuple[bool, bool]:
    """Shared Ed25519 signature policy gate for both single `.bbpack` and signed shards."""
    if strict_pubkey:
        pubkey_clean = pubkey_hex if isinstance(pubkey_hex, str) else ""
    else:
        pubkey_clean = (pubkey_hex or "").strip()
    has_signature = sig_bytes is not None
    sig_verified = False
    if must_verify_sig and not has_signature:
        raise BbpackError(f"Missing required {sig_label}")
    if must_verify_sig and not pubkey_clean:
        raise BbpackError("Missing required --public-key for signature verification")
    if sig_bytes is not None:
        if len(sig_bytes) > MAX_SIGNATURE_BYTES:
            raise BbpackError(f"{sig_label} exceeds {MAX_SIGNATURE_BYTES} bytes")
        if not sig_bytes.strip():
            raise BbpackError(f"Empty {sig_label}")
        if pubkey_clean:
            _verify_ed25519_signature(manifest_bytes, sig_bytes, pubkey_clean)
            sig_verified = True
    if must_verify_sig and not sig_verified:
        raise BbpackError("Signature verification required but not completed")
    return has_signature, sig_verified


def _check_zip_entry_safety(info: zipfile.ZipInfo, seen: set[str]) -> str:
    name = _validate_archive_relpath(info.filename)
    if name in seen:
        raise BbpackError(f"Duplicate ZIP entry: {name!r}")
    seen.add(name)
    mode = info.external_attr >> 16
    file_type = stat.S_IFMT(mode)
    if file_type != 0:
        if file_type == stat.S_IFLNK:
            raise BbpackError(f"Symlink ZIP entry rejected: {name!r}")
        if file_type != stat.S_IFREG:
            raise BbpackError(f"Non-regular ZIP entry rejected: {name!r} (mode={oct(mode)})")
    if info.is_dir():
        raise BbpackError(f"Directory ZIP entry rejected: {name!r}")
    return name


def _verify_zip_entry_payload(
    zf: zipfile.ZipFile,
    info: zipfile.ZipInfo,
    rel: str,
    *,
    model_file: str,
    accel_backend: str,
    expected_model_fp: str,
    bundle_manifest_rel: str | None,
    total_bytes_so_far: int,
) -> tuple[str, int, bytes | None]:
    """Stream-verify one ZIP payload entry (shared by `verify_bbpack` and `verify_bbpack_shards`)."""
    coreml_kind: str | None = None
    if accel_backend == "coreml" and rel.startswith("accel/coreml/"):
        coreml_kind, _ = _validate_coreml_entry_path(rel)
    h = hashlib.sha256()
    header = bytearray()
    entry_head = bytearray()
    bundle_buf = bytearray() if rel == bundle_manifest_rel else None
    audit_buf = bytearray() if coreml_kind == "audit" else None
    entry_bytes_read = 0
    total_bytes_read = total_bytes_so_far
    with zf.open(info, "r") as f:
        while True:
            chunk = f.read(HASH_CHUNK_BYTES)
            if not chunk:
                break
            entry_bytes_read += len(chunk)
            total_bytes_read += len(chunk)
            if entry_bytes_read > MAX_ENTRY_BYTES:
                raise BbpackError(f"Entry {rel!r} exceeds MAX_ENTRY_BYTES ({MAX_ENTRY_BYTES})")
            if total_bytes_read > MAX_TOTAL_BYTES:
                raise BbpackError(f"Archive exceeds MAX_TOTAL_BYTES ({MAX_TOTAL_BYTES})")
            if (rel == model_file or coreml_kind == "cpu_stages") and len(header) < QTTS_HEADER_BYTES:
                need = QTTS_HEADER_BYTES - len(header)
                header.extend(chunk[:need])
            if accel_backend == "coreml" and rel.startswith("accel/coreml/") and len(entry_head) < 4:
                need_h = 4 - len(entry_head)
                entry_head.extend(chunk[:need_h])
            if bundle_buf is not None:
                if len(bundle_buf) + len(chunk) > MAX_ACCEL_BUNDLE_MANIFEST_BYTES:
                    raise BbpackError(
                        f"{ACCEL_BUNDLE_MANIFEST_NAME} exceeds {MAX_ACCEL_BUNDLE_MANIFEST_BYTES} bytes"
                    )
                bundle_buf.extend(chunk)
            if audit_buf is not None:
                if len(audit_buf) + len(chunk) > MAX_AUDIT_JSON_BYTES:
                    raise BbpackError(
                        f"CoreML audit JSON exceeds {MAX_AUDIT_JSON_BYTES} bytes: {rel!r}"
                    )
                audit_buf.extend(chunk)
            h.update(chunk)

    actual_sha = h.hexdigest()
    if entry_bytes_read != info.file_size:
        raise BbpackError(
            f"ZIP entry size mismatch for {rel!r}: header={info.file_size}, actual={entry_bytes_read}"
        )
    if accel_backend != "none" and rel.startswith(f"accel/{accel_backend}/") and entry_bytes_read <= 0:
        raise BbpackError(f"Empty accelerator entry rejected: {rel!r}")
    if accel_backend == "coreml" and rel.startswith("accel/coreml/"):
        _check_coreml_magic_bytes(bytes(entry_head), rel)
        if audit_buf is not None:
            _validate_coreml_audit_json(bytes(audit_buf), rel)
    if rel == model_file or coreml_kind == "cpu_stages":
        hdr_info = _verify_qtts_header_bytes(
            bytes(header),
            verify_crc=True,
            file_size=entry_bytes_read,
            path_label=f"archive entry {rel!r}",
            error_cls=BbpackError,
        )
        actual_fp = hdr_info["model_fp_hex"]
        if actual_fp != expected_model_fp:
            raise BbpackError(
                f"modelFp mismatch for {rel!r}: expected {expected_model_fp}, got {actual_fp}"
            )
        if coreml_kind == "cpu_stages":
            with zf.open(info, "r") as mf:
                rem = hdr_info["meta_offset"]
                while rem > 0 and (skip := mf.read(min(rem, HASH_CHUNK_BYTES))):
                    rem -= len(skip)
                raw_meta = mf.read(hdr_info["meta_size"]) if rem == 0 else b""
            if len(raw_meta) != hdr_info["meta_size"]:
                raise BbpackError(f"Truncated QTTS metadata in {rel!r}")
            _validate_cpu_stages_meta_bytes(raw_meta, expected_model_fp, rel)
    return actual_sha, entry_bytes_read, (bytes(bundle_buf) if bundle_buf is not None else None)


def verify_bbpack(
    archive_path: Path,
    *,
    public_key_hex: str | None = None,
    require_signature: bool = False,
) -> dict[str, Any]:
    _assert_regular_file_no_symlink(archive_path)
    try:
        zf = zipfile.ZipFile(archive_path, mode="r")
    except zipfile.BadZipFile as exc:
        raise BbpackError(f"Invalid ZIP archive: {exc}") from exc

    with zf:
        infos = zf.infolist()
        if len(infos) > MAX_COREML_ZIP_ENTRIES:
            raise BbpackError(
                f"Archive entry count ({len(infos)}) exceeds limit ({MAX_COREML_ZIP_ENTRIES})"
            )
        _check_zip_central_directory_limit(infos, "Archive")
        seen: set[str] = set()
        infos_by_name: dict[str, zipfile.ZipInfo] = {}
        for info in infos:
            name = _check_zip_entry_safety(info, seen)
            infos_by_name[name] = info

        if MANIFEST_NAME not in infos_by_name:
            if len(infos) > MAX_ZIP_ENTRIES:
                raise BbpackError(
                    f"Archive entry count ({len(infos)}) exceeds limit ({MAX_ZIP_ENTRIES})"
                )
            raise BbpackError(f"Missing {MANIFEST_NAME}")
        manifest_info = infos_by_name[MANIFEST_NAME]
        if manifest_info.file_size > MAX_MANIFEST_BYTES:
            raise BbpackError(f"{MANIFEST_NAME} exceeds {MAX_MANIFEST_BYTES} bytes")
        with zf.open(manifest_info, "r") as f:
            manifest_bytes = f.read(MAX_MANIFEST_BYTES + 1)
        manifest = validate_manifest(_strict_parse_manifest_bytes(manifest_bytes))

        max_zip_entries = (
            MAX_COREML_ZIP_ENTRIES
            if manifest["accelBackend"] == "coreml"
            else MAX_ZIP_ENTRIES
        )
        if len(infos) > max_zip_entries:
            raise BbpackError(
                f"Archive entry count ({len(infos)}) exceeds limit ({max_zip_entries})"
            )
        if manifest["accelBackend"] == "coreml":
            for name, info in infos_by_name.items():
                _check_coreml_no_exec_bit(info, name, "archive")

        has_accel = manifest["accelBackend"] != "none" or any(
            rel.startswith("accel/") for rel in manifest["files"]
        )
        must_verify_sig = require_signature or has_accel
        sig_bytes_opt: bytes | None = None
        if SIGNATURE_NAME in infos_by_name:
            sig_info = infos_by_name[SIGNATURE_NAME]
            if sig_info.file_size > MAX_SIGNATURE_BYTES:
                raise BbpackError(f"{SIGNATURE_NAME} exceeds {MAX_SIGNATURE_BYTES} bytes")
            with zf.open(sig_info, "r") as f:
                sig_bytes_opt = f.read(MAX_SIGNATURE_BYTES + 1)
        has_signature, sig_verified = _verify_signature_policy(
            manifest_bytes,
            sig_bytes_opt,
            pubkey_hex=public_key_hex,
            must_verify_sig=must_verify_sig,
            sig_label=SIGNATURE_NAME,
        )

        actual_content_names = set(infos_by_name.keys()) - {MANIFEST_NAME, SIGNATURE_NAME}
        declared_content_names = set(manifest["files"].keys())
        if actual_content_names != declared_content_names:
            missing = sorted(declared_content_names - actual_content_names)
            extra = sorted(actual_content_names - declared_content_names)
            raise BbpackError(
                f"Archive file list mismatch with manifest (missing={missing}, extra={extra})"
            )

        model_file = manifest["modelFile"]
        accel_backend = manifest["accelBackend"]
        bundle_manifest_rel = (
            f"accel/{accel_backend}/{ACCEL_BUNDLE_MANIFEST_NAME}"
            if accel_backend != "none"
            else None
        )
        bundle_manifest_bytes: bytes | None = None
        total_bytes_read = 0
        for rel in sorted(declared_content_names):
            info = infos_by_name[rel]
            actual_sha, entry_bytes_read, b_bytes = _verify_zip_entry_payload(
                zf,
                info,
                rel,
                model_file=model_file,
                accel_backend=accel_backend,
                expected_model_fp=manifest["modelFp"],
                bundle_manifest_rel=bundle_manifest_rel,
                total_bytes_so_far=total_bytes_read,
            )
            total_bytes_read += entry_bytes_read
            expected_sha = manifest["files"][rel]
            if actual_sha != expected_sha:
                raise BbpackError(
                    f"SHA-256 mismatch for {rel!r}: expected {expected_sha}, got {actual_sha}"
                )
            if b_bytes is not None:
                bundle_manifest_bytes = b_bytes

        if bundle_manifest_rel is not None:
            if bundle_manifest_bytes is None:
                raise BbpackError(f"Missing {bundle_manifest_rel}")
            _validate_accel_bundle_manifest(
                accel_backend,
                manifest["files"],
                bundle_manifest_bytes,
                expected_model_fp=manifest["modelFp"],
            )

        return {
            "ok": True,
            "packId": manifest["packId"],
            "modelId": manifest["modelId"],
            "packVersion": manifest["packVersion"],
            "targetArch": manifest["targetArch"],
            "accelBackend": manifest["accelBackend"],
            "minAppVersionCode": manifest["minAppVersionCode"],
            "modelFile": model_file,
            "modelFp": manifest["modelFp"],
            "signed": has_signature,
            "signatureVerified": sig_verified,
            "fileCount": len(declared_content_names),
        }


def _default_shard_sig_path(manifest_path: Path) -> Path:
    if manifest_path.name.endswith(SHARD_MANIFEST_SUFFIX):
        stem = manifest_path.name[: -len(SHARD_MANIFEST_SUFFIX)]
        return manifest_path.with_name(f"{stem}{SHARD_SIGNATURE_SUFFIX}")
    return manifest_path.with_suffix(".sig")


def _hash_open_file_exact(
    fh: Any, expected_size: int, expected_sha256: str, *, err_prefix: str
) -> None:
    """Rewind an open file handle, enforce exact byte length, and verify its SHA-256."""
    fh.seek(0)
    hasher = hashlib.sha256()
    read_bytes = 0
    while True:
        chunk = fh.read(HASH_CHUNK_BYTES)
        if not chunk:
            break
        read_bytes += len(chunk)
        if read_bytes > expected_size:
            raise BbpackError(f"{err_prefix} size mismatch (exceeded {expected_size} bytes)")
        hasher.update(chunk)
    if read_bytes != expected_size:
        raise BbpackError(f"{err_prefix} size mismatch: expected {expected_size}, got {read_bytes}")
    actual_sha = hasher.hexdigest()
    if actual_sha != expected_sha256:
        raise BbpackError(f"{err_prefix} SHA-256 mismatch: expected {expected_sha256}, got {actual_sha}")


def verify_bbpack_shards(
    manifest_path: Path,
    *,
    signature_path: Path | None = None,
    shards_dir: Path | None = None,
    public_key_hex: str | None = None,
) -> dict[str, Any]:
    """Fail-closed verifier for Signed Logical Shards (`<name>.shards.json` + `.shards.sig` + shards).

    Unconditionally verifies Ed25519 signature over raw manifest bytes BEFORE parsing JSON or reading any shard.
    """
    man_fh, st_man = _open_regular_file_no_symlink(manifest_path)
    with man_fh:
        if st_man.st_size <= 0 or st_man.st_size > MAX_MANIFEST_BYTES:
            raise BbpackError(
                f"Invalid shard manifest size: {st_man.st_size} bytes (max {MAX_MANIFEST_BYTES})"
            )
        manifest_bytes = man_fh.read(MAX_MANIFEST_BYTES + 1)
    if len(manifest_bytes) <= 0 or len(manifest_bytes) > MAX_MANIFEST_BYTES:
        raise BbpackError(
            f"Invalid shard manifest size: {len(manifest_bytes)} bytes (max {MAX_MANIFEST_BYTES})"
        )

    # Verify Ed25519 signature over raw bytes BEFORE parsing untrusted JSON or touching any shard file.
    sig_path = signature_path if signature_path is not None else _default_shard_sig_path(manifest_path)
    sig_bytes_opt: bytes | None = None
    if sig_path.exists() or sig_path.is_symlink():
        sig_fh, st_sig = _open_regular_file_no_symlink(sig_path)
        with sig_fh:
            if st_sig.st_size <= 0 or st_sig.st_size > MAX_SIGNATURE_BYTES:
                raise BbpackError(
                    f"Invalid shard signature size: {st_sig.st_size} bytes (max {MAX_SIGNATURE_BYTES})"
                )
            sig_bytes_opt = sig_fh.read(MAX_SIGNATURE_BYTES + 1)
    has_signature, sig_verified = _verify_signature_policy(
        manifest_bytes,
        sig_bytes_opt,
        pubkey_hex=public_key_hex,
        must_verify_sig=True,
        sig_label=f"shard signature file: {sig_path}",
        strict_pubkey=True,
    )

    manifest = validate_shard_manifest(_strict_parse_manifest_bytes(manifest_bytes))

    base_dir = shards_dir if shards_dir is not None else manifest_path.parent
    _assert_directory_no_symlink(base_dir)

    accel_backend = manifest["accelBackend"]
    model_file = manifest["modelFile"]
    max_zip_entries = (
        MAX_COREML_ZIP_ENTRIES if accel_backend == "coreml" else MAX_ZIP_ENTRIES
    )
    bundle_manifest_rel = (
        f"accel/{accel_backend}/{ACCEL_BUNDLE_MANIFEST_NAME}"
        if accel_backend != "none"
        else None
    )
    bundle_manifest_bytes: bytes | None = None
    global_files_map: dict[str, str] = {}
    global_lower_map: dict[str, str] = {}
    total_bytes_read = 0
    total_entries_seen = 0

    for shard in manifest["shards"]:
        sid = shard["id"]
        fname = shard["fileName"]
        shard_path = base_dir / fname
        # Open once with O_NOFOLLOW; verify exact size + SHA-256 + ZIP contents on the SAME FD (zero TOCTOU).
        shard_fh, st_shard = _open_regular_file_no_symlink(shard_path, boundary=base_dir)
        with shard_fh:
            if st_shard.st_size != shard["downloadBytes"]:
                raise BbpackError(
                    f"Shard {sid!r} size mismatch: expected {shard['downloadBytes']}, got {st_shard.st_size}"
                )
            _hash_open_file_exact(
                shard_fh,
                shard["downloadBytes"],
                shard["sha256"],
                err_prefix=f"Shard {sid!r}",
            )

            shard_fh.seek(0)
            try:
                zf = zipfile.ZipFile(shard_fh, mode="r")
            except zipfile.BadZipFile as exc:
                raise BbpackError(f"Invalid ZIP in shard {sid!r}: {exc}") from exc

            with zf:
                infos = zf.infolist()
                if len(infos) != shard["entryCount"]:
                    raise BbpackError(
                        f"Shard {sid!r} entryCount mismatch: expected {shard['entryCount']}, got {len(infos)}"
                    )
                total_entries_seen += len(infos)
                if total_entries_seen > max_zip_entries:
                    raise BbpackError(
                        f"Total shard entry count ({total_entries_seen}) exceeds limit ({max_zip_entries})"
                    )
                _check_zip_central_directory_limit(infos, f"Shard {sid!r}")

                shard_seen: set[str] = set()
                shard_unpacked_actual = 0
                for info in infos:
                    rel = _check_zip_entry_safety(info, shard_seen)
                    if info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
                        raise BbpackError(
                            f"Unsupported ZIP compression method {info.compress_type} for {rel!r} in shard {sid!r} "
                            "(only ZIP_STORED=0 and ZIP_DEFLATED=8 are supported)"
                        )
                    if rel in (MANIFEST_NAME, SIGNATURE_NAME):
                        raise BbpackError(
                            f"Reserved manifest/sig entry not allowed inside shard {sid!r}: {rel!r}"
                        )
                    if not _is_allowed_content_path(rel, model_file, accel_backend):
                        raise BbpackError(
                            f"Disallowed entry path in shard {sid!r}: {rel!r} "
                            f"(modelFile={model_file!r}, accelBackend={accel_backend!r})"
                        )
                    rel_low = rel.lower()
                    if rel in global_files_map:
                        raise BbpackError(
                            f"Duplicate entry path across shards: {rel!r} (in shard {sid!r})"
                        )
                    if rel_low in global_lower_map:
                        raise BbpackError(
                            f"Case-insensitive duplicate entry path across shards: "
                            f"{global_lower_map[rel_low]!r} vs {rel!r} (in shard {sid!r})"
                        )
                    if accel_backend == "coreml":
                        _check_coreml_no_exec_bit(info, rel, f"shard {sid!r}")
                    actual_sha, entry_bytes_read, b_bytes = _verify_zip_entry_payload(
                        zf,
                        info,
                        rel,
                        model_file=model_file,
                        accel_backend=accel_backend,
                        expected_model_fp=manifest["modelFp"],
                        bundle_manifest_rel=bundle_manifest_rel,
                        total_bytes_so_far=total_bytes_read,
                    )
                    total_bytes_read += entry_bytes_read
                    shard_unpacked_actual += entry_bytes_read
                    global_files_map[rel] = actual_sha
                    global_lower_map[rel_low] = rel
                    if b_bytes is not None:
                        bundle_manifest_bytes = b_bytes

                if shard_unpacked_actual != shard["unpackedBytes"]:
                    raise BbpackError(
                        f"Shard {sid!r} unpackedBytes mismatch: expected {shard['unpackedBytes']}, got {shard_unpacked_actual}"
                    )

            # Post-parse integrity check on the same FD: detects concurrent in-place inode mutation
            # between the pre-parse SHA-256 check and ZIP extraction.
            st_after = os.fstat(shard_fh.fileno())
            if (
                st_after.st_dev != st_shard.st_dev
                or st_after.st_ino != st_shard.st_ino
                or st_after.st_size != shard["downloadBytes"]
                or st_after.st_mtime_ns != st_shard.st_mtime_ns
                or st_after.st_ctime_ns != st_shard.st_ctime_ns
            ):
                raise BbpackError(f"Shard {sid!r} modified concurrently during verification")
            _hash_open_file_exact(
                shard_fh,
                shard["downloadBytes"],
                shard["sha256"],
                err_prefix=f"Shard {sid!r} modified concurrently during verification:",
            )

    _check_case_insensitive_path_conflicts(global_files_map.keys(), "shards union")
    if total_bytes_read != manifest["totalUnpackedBytes"]:
        raise BbpackError(
            f"Total unpackedBytes mismatch: expected {manifest['totalUnpackedBytes']}, got {total_bytes_read}"
        )
    if model_file not in global_files_map:
        raise BbpackError(f"Shards union missing modelFile {model_file!r}")
    if bundle_manifest_rel is not None:
        if bundle_manifest_bytes is None:
            raise BbpackError(f"Shards union missing {bundle_manifest_rel}")
        _validate_accel_bundle_manifest(
            accel_backend,
            global_files_map,
            bundle_manifest_bytes,
            expected_model_fp=manifest["modelFp"],
        )

    return {
        "ok": True,
        "formatVersion": manifest["formatVersion"],
        "packId": manifest["packId"],
        "modelId": manifest["modelId"],
        "packVersion": manifest["packVersion"],
        "targetArch": manifest["targetArch"],
        "accelBackend": accel_backend,
        "minAppVersionCode": manifest["minAppVersionCode"],
        "modelFile": model_file,
        "modelFp": manifest["modelFp"],
        "signed": has_signature,
        "signatureVerified": sig_verified,
        "shardCount": len(manifest["shards"]),
        "fileCount": len(global_files_map),
        "totalDownloadBytes": manifest["totalDownloadBytes"],
        "totalUnpackedBytes": manifest["totalUnpackedBytes"],
        "installPeakBytes": manifest["installPeakBytes"],
        "warmupTransientBytes": manifest["warmupTransientBytes"],
    }


def cmd_verify(args: argparse.Namespace) -> int:
    result = verify_bbpack(
        Path(args.archive),
        public_key_hex=args.public_key,
        require_signature=bool(args.require_signature),
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


def cmd_verify_shards(args: argparse.Namespace) -> int:
    result = verify_bbpack_shards(
        Path(args.manifest),
        signature_path=Path(args.signature) if args.signature else None,
        shards_dir=Path(args.shards_dir) if args.shards_dir else None,
        public_key_hex=args.public_key,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


def cmd_inspect(args: argparse.Namespace) -> int:
    archive_path = Path(args.archive)
    _assert_regular_file_no_symlink(archive_path)
    with zipfile.ZipFile(archive_path, mode="r") as zf:
        seen: set[str] = set()
        infos_by_name: dict[str, zipfile.ZipInfo] = {}
        for info in zf.infolist():
            name = _check_zip_entry_safety(info, seen)
            infos_by_name[name] = info
        if MANIFEST_NAME not in infos_by_name:
            raise BbpackError(f"Missing {MANIFEST_NAME}")
        manifest_info = infos_by_name[MANIFEST_NAME]
        if manifest_info.file_size > MAX_MANIFEST_BYTES:
            raise BbpackError(f"{MANIFEST_NAME} exceeds {MAX_MANIFEST_BYTES} bytes")
        with zf.open(manifest_info, "r") as f:
            manifest_bytes = f.read(MAX_MANIFEST_BYTES + 1)
        manifest = validate_manifest(_strict_parse_manifest_bytes(manifest_bytes))
        has_sig = SIGNATURE_NAME in infos_by_name
        sig_valid: bool | None = None
        if has_sig and args.public_key:
            sig_info = infos_by_name[SIGNATURE_NAME]
            if sig_info.file_size > MAX_SIGNATURE_BYTES:
                raise BbpackError(f"{SIGNATURE_NAME} exceeds {MAX_SIGNATURE_BYTES} bytes")
            with zf.open(sig_info, "r") as f:
                sig_bytes = f.read(MAX_SIGNATURE_BYTES + 1)
            try:
                _verify_ed25519_signature(manifest_bytes, sig_bytes, args.public_key)
                sig_valid = True
            except BbpackError:
                sig_valid = False
        output = {
            "manifest": manifest,
            "signed": has_sig,
            "signatureValid": sig_valid,
            "archiveSizeBytes": archive_path.stat().st_size,
        }
        print(json.dumps(output, indent=2, ensure_ascii=False))
    return 0


def _add_common_pack_args(
    p: argparse.ArgumentParser,
    *,
    include_qnn_sdk: bool = True,
    include_allow_unsigned: bool = True,
) -> None:
    p.add_argument("--pack-id", required=True)
    p.add_argument("--model-id", required=True)
    p.add_argument("--pack-version", required=True)
    p.add_argument("--target-arch", required=True)
    p.add_argument("--accel-backend", default="none")
    if include_qnn_sdk:
        p.add_argument("--qnn-sdk-version", default="")
    p.add_argument("--min-app-version-code", type=int, default=0)
    p.add_argument("--model", required=True, help="Path to QTTS0001 .qtts file")
    p.add_argument("--model-file", help="Override basename inside archive")
    p.add_argument("--accel-dir", help="Directory containing accel/<backend> files")
    p.add_argument("--voices-dir", help="Optional directory of voice anchor files")
    p.add_argument("--signing-key", help="Ed25519 PKCS8 PEM private key path")
    p.add_argument(
        "--compress-qtts",
        action="store_true",
        help="Compress .qtts payloads with ZIP_DEFLATED level 1 instead of ZIP_STORED",
    )
    if include_allow_unsigned:
        p.add_argument(
            "--allow-unsigned-accel",
            action="store_true",
            help="Allow packaging unsigned accelerator artifacts (negative tests only)",
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Bellbird .bbpack tool")
    sub = parser.add_subparsers(dest="command", required=True)

    p_kg = sub.add_parser("keygen", help="Generate an Ed25519 signing keypair")
    p_kg.add_argument("--private-key", required=True, help="Output PKCS8 PEM path (mode 0600)")
    p_kg.add_argument("--public-key-out", help="Optional path to write 64-char hex public key")
    p_kg.add_argument("--force", action="store_true", help="Overwrite existing private key")
    p_kg.set_defaults(func=cmd_keygen)

    p_pack = sub.add_parser("pack", help="Build and optionally sign a .bbpack archive")
    p_pack.add_argument("--output", required=True, help="Output .bbpack file path")
    _add_common_pack_args(p_pack, include_qnn_sdk=True)
    p_pack.set_defaults(func=cmd_pack)

    p_ps = sub.add_parser(
        "pack-shards",
        help="Build and sign descending-peak logical .bbshard.zip files + signed .shards.json manifest",
    )
    p_ps.add_argument("--output-dir", required=True, help="Output directory for shards and manifest")
    p_ps.add_argument(
        "--manifest-name",
        help="Basename stem for <name>.shards.json / <name>.shards.sig (defaults to --pack-id)",
    )
    _add_common_pack_args(p_ps, include_qnn_sdk=False, include_allow_unsigned=False)
    p_ps.add_argument(
        "--max-shard-bytes",
        type=int,
        default=DEFAULT_SHARD_MAX_BYTES,
        help="Target maximum unpacked bytes per grouped shard (default: 520 MiB)",
    )
    p_ps.add_argument(
        "--tail-max-bytes",
        type=int,
        default=DEFAULT_SHARD_TAIL_MAX_BYTES,
        help="Maximum unpacked bytes for the core_meta metadata/small-model shard (default: 160 MiB)",
    )
    p_ps.add_argument(
        "--warmup-transient-bytes",
        type=int,
        default=DEFAULT_WARMUP_TRANSIENT_BYTES,
        help="Recorded warmup transient byte budget (default: 400000000)",
    )
    p_ps.set_defaults(func=cmd_pack_shards)

    p_ver = sub.add_parser("verify", help="Verify a .bbpack archive")
    p_ver.add_argument("archive", help="Path to .bbpack file")
    p_ver.add_argument("--public-key", help="64-char lowercase hex Ed25519 public key")
    p_ver.add_argument("--require-signature", action="store_true")
    p_ver.set_defaults(func=cmd_verify)

    p_vs = sub.add_parser("verify-shards", help="Verify signed logical shards against a .shards.json manifest")
    p_vs.add_argument("manifest", help="Path to <name>.shards.json manifest")
    p_vs.add_argument("--signature", help="Optional detached .shards.sig path (defaults to sibling .shards.sig)")
    p_vs.add_argument("--shards-dir", help="Optional directory containing .bbshard.zip files (defaults to manifest dir)")
    p_vs.add_argument("--public-key", required=True, help="64-char lowercase hex Ed25519 public key")
    p_vs.set_defaults(func=cmd_verify_shards)

    p_ins = sub.add_parser("inspect", help="Inspect .bbpack manifest JSON")
    p_ins.add_argument("archive", help="Path to .bbpack file")
    p_ins.add_argument("--public-key", help="Optional 64-char hex Ed25519 public key")
    p_ins.set_defaults(func=cmd_inspect)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except BbpackError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
