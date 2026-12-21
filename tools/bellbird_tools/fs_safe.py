"""Stdlib-only symlink-safe filesystem checks, streaming SHA-256, and strict JSON helpers."""

from __future__ import annotations

import hashlib
import os
import stat
from pathlib import Path
from typing import Any, Callable

HASH_CHUNK_BYTES = 1024 * 1024


def _raw_parts(path: Path) -> tuple[str, ...]:
    """Return path components WITHOUT collapsing `..` via `os.path.normpath`."""
    return path.parts


def assert_no_symlink_ancestors(
    path: Path | None,
    *,
    boundary: Path | None = None,
    allow_missing: bool = False,
    label: str = "path",
    redact_path: bool = False,
    error_cls: type[Exception] = ValueError,
) -> None:
    """Reject a symlink at `path` or any ancestor up to `boundary` (or filesystem root).

    Walks raw unnormalized components via `os.lstat` (never `.resolve()` or
    `os.path.normpath`) so `symlink_dir/../safe_file` is always caught BEFORE
    any `..` folding can happen. When `allow_missing=True`, stops cleanly at
    the first non-existent component (for output paths not yet created).
    """
    if path is None:
        return

    full_path = path if path.is_absolute() else (Path.cwd() / path)
    full_parts = _raw_parts(full_path)

    walk_root: Path | None = None
    rel_parts: tuple[str, ...] = ()
    check_root = False
    if boundary is not None:
        stop_path = boundary if boundary.is_absolute() else (Path.cwd() / boundary)
        stop_parts = _raw_parts(stop_path)
        if len(full_parts) >= len(stop_parts) and full_parts[: len(stop_parts)] == stop_parts:
            walk_root = stop_path
            rel_parts = full_parts[len(stop_parts) :]
            check_root = not allow_missing

    if walk_root is None:
        walk_root = Path(full_path.anchor)
        rel_parts = full_parts[1:]

    def _raise_symlink(target: Path, is_component: bool) -> None:
        kind = f"{label} component" if is_component else label
        if redact_path:
            raise error_cls(f"Refusing symlink {kind} (<redacted>)") from None
        raise error_cls(f"Refusing symlink {kind}: {target}")

    def _raise_oserror(target: Path, exc: OSError, is_component: bool) -> None:
        kind = f"{label} component" if is_component else label
        if redact_path:
            raise error_cls(f"Invalid or inaccessible {kind} (<redacted>)") from None
        if allow_missing:
            raise exc
        raise error_cls(f"Cannot stat {target}: {exc}") from exc

    cur = walk_root
    if check_root:
        try:
            st = os.lstat(cur)
        except OSError as exc:
            _raise_oserror(cur, exc, is_component=True)
        if stat.S_ISLNK(st.st_mode):
            _raise_symlink(cur, is_component=True)

    last_idx = len(rel_parts) - 1
    for idx, part in enumerate(rel_parts):
        cur = cur / part
        is_component = idx < last_idx
        try:
            st = os.lstat(cur)
        except FileNotFoundError as exc:
            if allow_missing:
                return
            _raise_oserror(cur, exc, is_component=is_component)
        except OSError as exc:
            _raise_oserror(cur, exc, is_component=is_component)
        if stat.S_ISLNK(st.st_mode):
            _raise_symlink(cur, is_component=is_component)

    if last_idx < 0:
        try:
            st = os.lstat(cur)
        except FileNotFoundError as exc:
            if allow_missing:
                return
            _raise_oserror(cur, exc, is_component=False)
        except OSError as exc:
            _raise_oserror(cur, exc, is_component=False)
        if stat.S_ISLNK(st.st_mode):
            _raise_symlink(cur, is_component=False)


def assert_regular_file_no_symlink(
    path: Path,
    *,
    boundary: Path | None = None,
    check_ancestors: bool = True,
    error_cls: type[Exception] = ValueError,
    missing_error_cls: type[Exception] | None = None,
) -> os.stat_result:
    """Assert `path` (and optionally its ancestors) is a regular non-symlink file."""
    if check_ancestors:
        assert_no_symlink_ancestors(path, boundary=boundary, error_cls=error_cls)
    try:
        st = os.lstat(path)
    except OSError as exc:
        cls = missing_error_cls if missing_error_cls is not None else error_cls
        raise cls(f"File not found: {path}") from exc
    if stat.S_ISLNK(st.st_mode):
        raise error_cls(f"Refusing symlink file: {path}")
    if not stat.S_ISREG(st.st_mode):
        raise error_cls(f"Expected regular file (not dir/fifo/device): {path}")
    return st


def sha256_file(
    path: Path,
    *,
    verify_regular: bool = False,
    error_cls: type[Exception] = ValueError,
    chunk_bytes: int = HASH_CHUNK_BYTES,
) -> str:
    """Compute lowercase hex SHA-256 of `path` using bounded streaming reads."""
    if verify_regular:
        assert_regular_file_no_symlink(path, error_cls=error_cls)
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_bytes)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def make_no_dup_object_pairs_hook(
    *,
    error_cls: type[Exception] = ValueError,
    context: str | None = None,
) -> Callable[[list[tuple[str, Any]]], dict[str, Any]]:
    """Build a `json.loads(..., object_pairs_hook=...)` hook that rejects duplicate keys."""
    prefix = f"Duplicate JSON key in {context}: " if context else "Duplicate JSON key: "

    def _hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        obj: dict[str, Any] = {}
        for k, v in pairs:
            if k in obj:
                raise error_cls(f"{prefix}{k!r}")
            obj[k] = v
        return obj

    return _hook


no_dup_object_pairs_hook = make_no_dup_object_pairs_hook()
