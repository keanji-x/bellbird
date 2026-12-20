#!/usr/bin/env python3
"""Bellbird `.bbpack` packer, Ed25519 signer, verifier, and inspector.

Archive layout (ZIP):
  - pack_manifest.json   Canonical sorted-keys UTF-8 JSON (ZIP_DEFLATED)
  - pack_manifest.sig    Optional 128-char lowercase hex Ed25519 signature over
                         the exact UTF-8 bytes of pack_manifest.json (ZIP_DEFLATED)
  - <modelFile>.qtts     Canonical QTTS0001 model file (ZIP_STORED)
  - accel/<backend>/*    Optional precompiled accelerator artifacts (ZIP_DEFLATED)
  - voices/*             Optional built-in voice anchors (ZIP_DEFLATED)
  - prosody/*            Optional prosody model assets (ZIP_DEFLATED)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import stat
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Any, Mapping

PACK_SCHEMA_VERSION = 1
MANIFEST_NAME = "pack_manifest.json"
SIGNATURE_NAME = "pack_manifest.sig"
QTTS_MAGIC = b"QTTS0001"
QTTS_HEADER_BYTES = 128
MAX_MANIFEST_BYTES = 256 * 1024
MAX_SIGNATURE_BYTES = 256
MAX_ZIP_ENTRIES = 512
MAX_ZIP_CD_BYTES = 16 * 1024 * 1024
MAX_ENTRY_BYTES = 6 * 1024 * 1024 * 1024
MAX_TOTAL_BYTES = 8 * 1024 * 1024 * 1024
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
    if rel.startswith("voices/") or rel.startswith("prosody/"):
        return True
    return False


def _assert_no_symlink_ancestors(path: Path, boundary: Path | None = None) -> None:
    """Reject any symlink component on [path] and every ancestor up to [boundary] (or root)."""
    cur = path if path.is_absolute() else (Path.cwd() / path)
    stop = None
    if boundary is not None:
        stop = boundary if boundary.is_absolute() else (Path.cwd() / boundary)
    while True:
        try:
            st = os.lstat(cur)
        except OSError as exc:
            raise BbpackError(f"Cannot stat {cur}: {exc}") from exc
        if stat.S_ISLNK(st.st_mode):
            raise BbpackError(f"Symlink ancestor rejected: {cur}")
        if stop is not None and cur == stop:
            break
        parent = cur.parent
        if parent == cur:
            break
        cur = parent


def _assert_regular_file_no_symlink(path: Path, boundary: Path | None = None) -> os.stat_result:
    _assert_no_symlink_ancestors(path, boundary=boundary)
    try:
        st = os.lstat(path)
    except OSError as exc:
        raise BbpackError(f"Cannot stat {path}: {exc}") from exc
    if stat.S_ISLNK(st.st_mode):
        raise BbpackError(f"Symlink rejected: {path}")
    if not stat.S_ISREG(st.st_mode):
        raise BbpackError(f"Non-regular file rejected: {path}")
    return st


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
    """Validate QTTS0001 header and return 32-char lowercase hex modelFp."""
    st = _assert_regular_file_no_symlink(path)
    if st.st_size < QTTS_HEADER_BYTES:
        raise BbpackError(f"QTTS file too small ({st.st_size} bytes): {path}")
    with path.open("rb") as f:
        hdr = f.read(QTTS_HEADER_BYTES)
    if len(hdr) < QTTS_HEADER_BYTES or hdr[:8] != QTTS_MAGIC:
        raise BbpackError(f"Invalid QTTS0001 magic in {path}")
    return hdr[16:32].hex()


def _sha256_file(path: Path) -> str:
    _assert_regular_file_no_symlink(path)
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(HASH_CHUNK_BYTES)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _canonical_manifest_bytes(manifest: Mapping[str, Any]) -> bytes:
    return json.dumps(
        manifest,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")


def _no_dup_object_pairs_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for k, v in pairs:
        if k in obj:
            raise BbpackError(f"Duplicate JSON key in {MANIFEST_NAME}: {k!r}")
        obj[k] = v
    return obj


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
    if accel_backend == "qnn" and "accel/qnn/accel_bundle_manifest.json" not in files:
        raise BbpackError("accelBackend='qnn' requires accel/qnn/accel_bundle_manifest.json")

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


def _load_ed25519_private_key(key_path: Path):
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    _assert_regular_file_no_symlink(key_path)
    raw = key_path.read_bytes()
    password_env = os.environ.get("BELLBIRD_BBPACK_SIGNING_KEY_PASSWORD")
    password = password_env.encode("utf-8") if password_env else None
    key = serialization.load_pem_private_key(raw, password=password)
    if not isinstance(key, Ed25519PrivateKey):
        raise BbpackError(f"Signing key is not an Ed25519 private key: {key_path}")
    return key


def _sign_manifest_bytes(manifest_bytes: bytes, key_path: Path) -> bytes:
    key = _load_ed25519_private_key(key_path)
    sig_hex = key.sign(manifest_bytes).hex()
    return sig_hex.encode("ascii")


def _verify_ed25519_signature(manifest_bytes: bytes, sig_bytes: bytes, pubkey_hex: str) -> None:
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

    if not ED25519_PUBKEY_HEX_RE.match(pubkey_hex):
        raise BbpackError(f"Invalid Ed25519 public key hex (expected 64 lowercase hex chars)")
    try:
        sig_text = sig_bytes.decode("ascii").strip()
    except UnicodeDecodeError as exc:
        raise BbpackError(f"{SIGNATURE_NAME} is not valid ASCII") from exc
    if not ED25519_SIG_HEX_RE.match(sig_text):
        raise BbpackError(f"{SIGNATURE_NAME} must be 128 lowercase hex chars")
    pubkey = Ed25519PublicKey.from_public_bytes(bytes.fromhex(pubkey_hex))
    try:
        pubkey.verify(bytes.fromhex(sig_text), manifest_bytes)
    except InvalidSignature as exc:
        raise BbpackError("Ed25519 signature verification failed") from exc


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
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    priv_path = Path(args.private_key)
    if priv_path.exists() and not args.force:
        raise BbpackError(f"Refusing to overwrite existing key {priv_path} (pass --force)")
    if priv_path.is_symlink():
        raise BbpackError(f"Refusing to write to symlink {priv_path}")
    priv_path.parent.mkdir(parents=True, exist_ok=True)

    priv_key = Ed25519PrivateKey.generate()
    pem_bytes = priv_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )
    pub_hex = priv_key.public_key().public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    ).hex()

    fd, tmp_name = tempfile.mkstemp(prefix=".bbpack_key_", dir=priv_path.parent)
    tmp_path = Path(tmp_name)
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "wb") as f:
            f.write(pem_bytes)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, priv_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise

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

    if args.prosody_dir:
        for arc_path, src in _collect_dir_files(Path(args.prosody_dir), "prosody"):
            entries.append((arc_path, src, zipfile.ZIP_DEFLATED))

    entries.sort(key=lambda item: item[0])
    seen: set[str] = set()
    files_map: dict[str, str] = {}
    for arc_path, src, _ in entries:
        if arc_path in seen or arc_path in (MANIFEST_NAME, SIGNATURE_NAME):
            raise BbpackError(f"Duplicate or reserved archive entry: {arc_path!r}")
        seen.add(arc_path)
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
        total_bytes_read = 0
        for rel in sorted(declared_content_names):
            info = infos_by_name[rel]
            h = hashlib.sha256()
            header = bytearray()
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
                    h.update(chunk)
            actual_sha = h.hexdigest()
            expected_sha = manifest["files"][rel]
            if actual_sha != expected_sha:
                raise BbpackError(
                    f"SHA-256 mismatch for {rel!r}: expected {expected_sha}, got {actual_sha}"
                )
            if rel == model_file:
                if len(header) < QTTS_HEADER_BYTES or bytes(header[:8]) != QTTS_MAGIC:
                    raise BbpackError(f"Invalid QTTS0001 magic in archive entry {model_file!r}")
                actual_fp = bytes(header[16:32]).hex()
                if actual_fp != manifest["modelFp"]:
                    raise BbpackError(
                        f"modelFp mismatch for {model_file!r}: expected {manifest['modelFp']}, got {actual_fp}"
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
    p_pack.add_argument("--prosody-dir", help="Optional directory of prosody files")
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
