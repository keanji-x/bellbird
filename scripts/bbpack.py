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
import stat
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
MANIFEST_NAME = "pack_manifest.json"
SIGNATURE_NAME = "pack_manifest.sig"
MAX_MANIFEST_BYTES = 256 * 1024
MAX_SIGNATURE_BYTES = 256
MAX_ZIP_ENTRIES = 512
MAX_ZIP_CD_BYTES = 16 * 1024 * 1024
MAX_ENTRY_BYTES = 6 * 1024 * 1024 * 1024
# Keep parity with Android `BbpackInstaller.kt` (`MAX_TOTAL_BYTES = 12 GiB`).
MAX_TOTAL_BYTES = 12 * 1024 * 1024 * 1024
ZIP_FIXED_DATE_TIME = (2026, 1, 1, 0, 0, 0)
HASH_CHUNK_BYTES = 1024 * 1024

SAFE_PACK_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
SAFE_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
SAFE_ARCH_RE = re.compile(r"^[a-z0-9_]{1,24}$")
SAFE_BACKEND_RE = re.compile(r"^[a-z0-9_]{1,23}$")
SAFE_BASENAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
MODEL_FP_HEX_RE = re.compile(r"^[0-9a-f]{32}$")
ED25519_PUBKEY_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
ED25519_SIG_HEX_RE = re.compile(r"^[0-9a-f]{128}$")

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

    pack_id = _is_safe_pack_id(manifest["packId"])
    model_id = _is_safe_slug(manifest["modelId"], "modelId")

    pack_version = manifest["packVersion"]
    if not isinstance(pack_version, str) or not pack_version.strip() or len(pack_version) > 64:
        raise BbpackError(f"Invalid packVersion: {pack_version!r}")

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

    qnn_sdk_version = manifest["qnnSdkVersion"]
    if not isinstance(qnn_sdk_version, str) or len(qnn_sdk_version) > 64:
        raise BbpackError(f"Invalid qnnSdkVersion: {qnn_sdk_version!r}")

    min_app_version_code = manifest["minAppVersionCode"]
    if type(min_app_version_code) is not int or min_app_version_code < 0 or min_app_version_code > 0x7FFFFFFFFFFFFFFF:
        raise BbpackError(f"Invalid minAppVersionCode: {min_app_version_code!r}")

    model_file = _is_safe_basename(manifest["modelFile"], "modelFile")
    if not model_file.lower().endswith(".qtts"):
        raise BbpackError(f"modelFile must end in .qtts: {model_file!r}")

    model_fp = manifest["modelFp"]
    if not isinstance(model_fp, str) or not MODEL_FP_HEX_RE.match(model_fp):
        raise BbpackError(f"Invalid modelFp: {model_fp!r}")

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
        "packId": pack_id,
        "modelId": model_id,
        "packVersion": pack_version,
        "targetArch": target_arch,
        "accelBackend": accel_backend,
        "qnnSdkVersion": qnn_sdk_version,
        "minAppVersionCode": min_app_version_code,
        "modelFile": model_file,
        "modelFp": model_fp,
        "files": files,
    }


MAX_ACCEL_BUNDLE_MANIFEST_BYTES = 64 * 1024
ACCEL_BUNDLE_MANIFEST_NAME = "accel_bundle_manifest.json"
_ALLOWED_GRAPH_VARIANTS = ("fp16_mixed", "int_only")
_ALLOWED_REQUIRES_KEYS = frozenset(("fp16", "min_vtcm_mb"))
_MAX_MIN_VTCM_MB = 64
_SAFE_ACCEL_SUFFIXES = (".onnx", ".onnx.data", ".tflite", ".bin", ".json")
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
) -> None:
    """Enforce exact Android BbpackInstaller.resolveSignedBbpackAccelPlan two-way parity."""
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


def _write_zip_entry_from_file(zf: zipfile.ZipFile, arc_path: str, src: Path, compress_type: int) -> None:
    _assert_regular_file_no_symlink(src)
    info = zipfile.ZipInfo(filename=arc_path, date_time=ZIP_FIXED_DATE_TIME)
    info.compress_type = compress_type
    info.external_attr = (stat.S_IFREG | 0o644) << 16
    with src.open("rb") as fin, zf.open(info, mode="w", force_zip64=True) as fout:
        while True:
            chunk = fin.read(HASH_CHUNK_BYTES)
            if not chunk:
                break
            fout.write(chunk)


def _write_zip_entry_from_bytes(zf: zipfile.ZipFile, arc_path: str, data: bytes, compress_type: int) -> None:
    info = zipfile.ZipInfo(filename=arc_path, date_time=ZIP_FIXED_DATE_TIME)
    info.compress_type = compress_type
    info.external_attr = (stat.S_IFREG | 0o644) << 16
    with zf.open(info, mode="w") as fout:
        fout.write(data)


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


def cmd_pack(args: argparse.Namespace) -> int:
    pack_id = _is_safe_pack_id(args.pack_id)
    model_id = _is_safe_slug(args.model_id, "modelId")
    pack_version = args.pack_version
    if not pack_version or not pack_version.strip() or len(pack_version) > 64:
        raise BbpackError(f"Invalid packVersion: {pack_version!r}")
    target_arch = args.target_arch
    if not SAFE_ARCH_RE.match(target_arch):
        raise BbpackError(f"Invalid targetArch: {target_arch!r}")
    accel_backend = args.accel_backend
    if accel_backend != "none" and not SAFE_BACKEND_RE.match(accel_backend):
        raise BbpackError(f"Invalid accelBackend: {accel_backend!r}")
    if accel_backend != "none" and target_arch.lower() == "cpu":
        raise BbpackError(
            f"accelBackend={accel_backend!r} requires a concrete targetArch, not {target_arch!r}"
        )
    if accel_backend == "litert" and target_arch.lower() not in ("litert", "litert_npu", "litert_gpu"):
        raise BbpackError(
            f"accelBackend='litert' requires targetArch in ('litert', 'litert_npu', 'litert_gpu'), got {target_arch!r}"
        )
    qnn_sdk_version = args.qnn_sdk_version or ""
    if len(qnn_sdk_version) > 64:
        raise BbpackError(f"Invalid qnnSdkVersion: {qnn_sdk_version!r}")
    min_app_version_code = int(args.min_app_version_code)
    if min_app_version_code < 0:
        raise BbpackError(f"minAppVersionCode must be >= 0: {min_app_version_code}")

    model_path = Path(args.model)
    model_fp = read_qtts_model_fp(model_path)
    model_file = _is_safe_basename(args.model_file or model_path.name, "modelFile")
    if not model_file.lower().endswith(".qtts"):
        raise BbpackError(f"modelFile must end in .qtts: {model_file!r}")

    entries: list[tuple[str, Path, int]] = [(model_file, model_path, zipfile.ZIP_STORED)]

    if args.accel_dir:
        if accel_backend == "none":
            raise BbpackError("--accel-dir requires --accel-backend != none")
        accel_files = _collect_dir_files(Path(args.accel_dir), f"accel/{accel_backend}")
        if not accel_files:
            raise BbpackError(f"No files found in --accel-dir: {args.accel_dir}")
        for arc_path, src in accel_files:
            entries.append((arc_path, src, zipfile.ZIP_DEFLATED))
    elif accel_backend != "none":
        raise BbpackError(f"--accel-backend={accel_backend!r} requires --accel-dir")

    if args.voices_dir:
        for arc_path, src in _collect_dir_files(Path(args.voices_dir), "voices"):
            entries.append((arc_path, src, zipfile.ZIP_DEFLATED))

    entries.sort(key=lambda item: item[0])
    seen: set[str] = set()
    files_map: dict[str, str] = {}
    for arc_path, src, _ in entries:
        if arc_path in seen or arc_path in (MANIFEST_NAME, SIGNATURE_NAME):
            raise BbpackError(f"Duplicate or reserved archive entry: {arc_path!r}")
        seen.add(arc_path)
        if accel_backend != "none" and arc_path.startswith(f"accel/{accel_backend}/"):
            st = _assert_regular_file_no_symlink(src)
            if st.st_size <= 0:
                raise BbpackError(f"Empty accelerator entry rejected: {arc_path!r}")
        files_map[arc_path] = _sha256_file(src)

    manifest = validate_manifest(
        {
            "packSchemaVersion": PACK_SCHEMA_VERSION,
            "packId": pack_id,
            "modelId": model_id,
            "packVersion": pack_version,
            "targetArch": target_arch,
            "accelBackend": accel_backend,
            "qnnSdkVersion": qnn_sdk_version,
            "minAppVersionCode": min_app_version_code,
            "modelFile": model_file,
            "modelFp": model_fp,
            "files": files_map,
        }
    )
    if accel_backend != "none":
        bundle_manifest_arc = f"accel/{accel_backend}/{ACCEL_BUNDLE_MANIFEST_NAME}"
        bundle_src = next((src for arc, src, _ in entries if arc == bundle_manifest_arc), None)
        if bundle_src is None:
            raise BbpackError(f"Missing {bundle_manifest_arc}")
        with bundle_src.open("rb") as f:
            bundle_manifest_bytes = f.read(MAX_ACCEL_BUNDLE_MANIFEST_BYTES + 1)
        _validate_accel_bundle_manifest(accel_backend, files_map, bundle_manifest_bytes)
    manifest_bytes = _canonical_manifest_bytes(manifest)
    if len(manifest_bytes) > MAX_MANIFEST_BYTES:
        raise BbpackError(f"{MANIFEST_NAME} exceeds {MAX_MANIFEST_BYTES} bytes")

    signing_key_arg = args.signing_key or os.environ.get("BELLBIRD_BBPACK_SIGNING_KEY")
    has_accel = accel_backend != "none" or any(p.startswith("accel/") for p in files_map)
    if has_accel and not signing_key_arg and not bool(getattr(args, "allow_unsigned_accel", False)):
        raise BbpackError(
            "Accelerated .bbpack requires --signing-key or BELLBIRD_BBPACK_SIGNING_KEY "
            "(pass --allow-unsigned-accel only for negative tests)"
        )
    sig_bytes: bytes | None = None
    if signing_key_arg:
        sig_bytes = _sign_manifest_bytes(manifest_bytes, Path(signing_key_arg))

    total_archive_entries = len(entries) + 1 + (1 if sig_bytes is not None else 0)
    if total_archive_entries > MAX_ZIP_ENTRIES:
        raise BbpackError(
            f"Archive entry count ({total_archive_entries}) exceeds Android limit ({MAX_ZIP_ENTRIES})"
        )

    out_path = Path(args.output)
    if out_path.is_symlink():
        raise BbpackError(f"Refusing to write to symlink {out_path}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _assert_no_symlink_ancestors(out_path.parent)

    fd, tmp_name = tempfile.mkstemp(prefix=".bbpack_out_", suffix=".tmp", dir=out_path.parent)
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        with zipfile.ZipFile(tmp_path, mode="w", allowZip64=True) as zf:
            _write_zip_entry_from_bytes(zf, MANIFEST_NAME, manifest_bytes, zipfile.ZIP_DEFLATED)
            if sig_bytes is not None:
                _write_zip_entry_from_bytes(zf, SIGNATURE_NAME, sig_bytes, zipfile.ZIP_DEFLATED)
            for arc_path, src, compress_type in entries:
                _write_zip_entry_from_file(zf, arc_path, src, compress_type)
        with tmp_path.open("rb") as f:
            os.fsync(f.fileno())
        os.replace(tmp_path, out_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise

    summary = {
        "ok": True,
        "output": str(out_path),
        "packId": pack_id,
        "modelFile": model_file,
        "modelFp": model_fp,
        "signed": sig_bytes is not None,
        "fileCount": len(files_map),
        "sizeBytes": out_path.stat().st_size,
        "sha256": _sha256_file(out_path),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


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
        if len(infos) > MAX_ZIP_ENTRIES:
            raise BbpackError(
                f"Archive entry count ({len(infos)}) exceeds limit ({MAX_ZIP_ENTRIES})"
            )
        # Approximate Central Directory size (46-byte fixed header + name + extra + comment per entry).
        cd_est_bytes = sum(
            46 + len(info.filename.encode("utf-8")) + len(info.extra) + len(info.comment)
            for info in infos
        )
        if cd_est_bytes > MAX_ZIP_CD_BYTES:
            raise BbpackError(
                f"Archive Central Directory size ({cd_est_bytes}) exceeds limit ({MAX_ZIP_CD_BYTES})"
            )
        seen: set[str] = set()
        infos_by_name: dict[str, zipfile.ZipInfo] = {}
        for info in infos:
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

        has_accel = manifest["accelBackend"] != "none" or any(
            rel.startswith("accel/") for rel in manifest["files"]
        )
        must_verify_sig = require_signature or has_accel
        pubkey_clean = (public_key_hex or "").strip()

        has_signature = SIGNATURE_NAME in infos_by_name
        sig_verified = False
        if must_verify_sig and not has_signature:
            raise BbpackError(f"Missing required {SIGNATURE_NAME}")
        if must_verify_sig and not pubkey_clean:
            raise BbpackError(
                "Missing required --public-key for signature verification"
            )
        if has_signature:
            sig_info = infos_by_name[SIGNATURE_NAME]
            if sig_info.file_size > MAX_SIGNATURE_BYTES:
                raise BbpackError(f"{SIGNATURE_NAME} exceeds {MAX_SIGNATURE_BYTES} bytes")
            with zf.open(sig_info, "r") as f:
                sig_bytes = f.read(MAX_SIGNATURE_BYTES + 1)
            if len(sig_bytes) > MAX_SIGNATURE_BYTES:
                raise BbpackError(f"{SIGNATURE_NAME} exceeds {MAX_SIGNATURE_BYTES} bytes")
            if not sig_bytes.strip():
                raise BbpackError(f"Empty {SIGNATURE_NAME}")
            if pubkey_clean:
                _verify_ed25519_signature(manifest_bytes, sig_bytes, pubkey_clean)
                sig_verified = True
        if must_verify_sig and not sig_verified:
            raise BbpackError("Signature verification required but not completed")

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
            h = hashlib.sha256()
            header = bytearray()
            bundle_buf = bytearray() if rel == bundle_manifest_rel else None
            entry_bytes_read = 0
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
                    if rel == model_file and len(header) < QTTS_HEADER_BYTES:
                        need = QTTS_HEADER_BYTES - len(header)
                        header.extend(chunk[:need])
                    if bundle_buf is not None:
                        if len(bundle_buf) + len(chunk) > MAX_ACCEL_BUNDLE_MANIFEST_BYTES:
                            raise BbpackError(
                                f"{ACCEL_BUNDLE_MANIFEST_NAME} exceeds {MAX_ACCEL_BUNDLE_MANIFEST_BYTES} bytes"
                            )
                        bundle_buf.extend(chunk)
                    h.update(chunk)
            actual_sha = h.hexdigest()
            expected_sha = manifest["files"][rel]
            if actual_sha != expected_sha:
                raise BbpackError(
                    f"SHA-256 mismatch for {rel!r}: expected {expected_sha}, got {actual_sha}"
                )
            if accel_backend != "none" and rel.startswith(f"accel/{accel_backend}/") and entry_bytes_read <= 0:
                raise BbpackError(f"Empty accelerator entry rejected: {rel!r}")
            if rel == model_file:
                if entry_bytes_read != info.file_size:
                    raise BbpackError(
                        f"ZIP entry size mismatch for {model_file!r}: "
                        f"header={info.file_size}, actual={entry_bytes_read}"
                    )
                hdr_info = _verify_qtts_header_bytes(
                    bytes(header),
                    verify_crc=True,
                    file_size=entry_bytes_read,
                    path_label=f"archive entry {model_file!r}",
                    error_cls=BbpackError,
                )
                actual_fp = hdr_info["model_fp_hex"]
                if actual_fp != manifest["modelFp"]:
                    raise BbpackError(
                        f"modelFp mismatch for {model_file!r}: expected {manifest['modelFp']}, got {actual_fp}"
                    )
            if bundle_buf is not None:
                bundle_manifest_bytes = bytes(bundle_buf)

        if bundle_manifest_rel is not None:
            if bundle_manifest_bytes is None:
                raise BbpackError(f"Missing {bundle_manifest_rel}")
            _validate_accel_bundle_manifest(accel_backend, manifest["files"], bundle_manifest_bytes)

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


def cmd_verify(args: argparse.Namespace) -> int:
    result = verify_bbpack(
        Path(args.archive),
        public_key_hex=args.public_key,
        require_signature=bool(args.require_signature),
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
    p_pack.add_argument("--pack-id", required=True)
    p_pack.add_argument("--model-id", required=True)
    p_pack.add_argument("--pack-version", required=True)
    p_pack.add_argument("--target-arch", required=True)
    p_pack.add_argument("--accel-backend", default="none")
    p_pack.add_argument("--qnn-sdk-version", default="")
    p_pack.add_argument("--min-app-version-code", type=int, default=0)
    p_pack.add_argument("--model", required=True, help="Path to QTTS0001 .qtts file")
    p_pack.add_argument("--model-file", help="Override basename inside archive")
    p_pack.add_argument("--accel-dir", help="Directory containing accel/<backend> files")
    p_pack.add_argument("--voices-dir", help="Optional directory of voice anchor files")
    p_pack.add_argument("--signing-key", help="Ed25519 PKCS8 PEM private key path")
    p_pack.add_argument(
        "--allow-unsigned-accel",
        action="store_true",
        help="Allow packaging unsigned accelerator artifacts (negative tests only)",
    )
    p_pack.set_defaults(func=cmd_pack)

    p_ver = sub.add_parser("verify", help="Verify a .bbpack archive")
    p_ver.add_argument("archive", help="Path to .bbpack file")
    p_ver.add_argument("--public-key", help="64-char lowercase hex Ed25519 public key")
    p_ver.add_argument("--require-signature", action="store_true")
    p_ver.set_defaults(func=cmd_verify)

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
