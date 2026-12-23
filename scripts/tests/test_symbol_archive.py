"""Unit tests for fail-closed GNU Build ID verification and native symbol archiving."""

from __future__ import annotations

import json
import os
import stat
import sys
import zipfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from build_apk.builders import (  # noqa: E402
    _archive_native_symbols,
    _extract_elf_build_id,
    _has_debug_line_section,
)


def _install_fake_readelf(ndk_home: Path, script_body: str) -> Path:
    readelf = ndk_home / "toolchains" / "llvm" / "prebuilt" / "linux-x86_64" / "bin" / "llvm-readelf"
    readelf.parent.mkdir(parents=True, exist_ok=True)
    readelf.write_text("#!/bin/sh\n" + script_body + "\n", encoding="utf-8")
    readelf.chmod(readelf.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return readelf


def _make_apk(path: Path, libs: dict[str, bytes]) -> None:
    with zipfile.ZipFile(path, "w") as zf:
        for name, data in libs.items():
            zf.writestr(f"lib/arm64-v8a/{name}", data)


def test_archive_native_symbols_verifies_build_id_and_writes_manifest(tmp_path: Path) -> None:
    ndk = tmp_path / "ndk"
    _install_fake_readelf(
        ndk,
        """
if [ "$1" = "-n" ]; then
  echo "    Build ID: DeadBeef0123456789ABCDEF0123456789ABCDEF"
  exit 0
fi
if [ "$1" = "-S" ]; then
  echo "  [28] .debug_line       PROGBITS        0000000000000000 012340 001a20 00      0   0  1"
  exit 0
fi
exit 1
""",
    )
    apk = tmp_path / "app.apk"
    _make_apk(apk, {"libvoice_engine.so": b"stripped-elf-bytes"})
    staged = tmp_path / "libvoice_engine.so"
    staged.write_bytes(b"stripped-elf-bytes")
    debug_so = tmp_path / "libvoice_engine.so.debug"
    debug_so.write_bytes(b"unstripped-debug-bytes")
    out_dir = tmp_path / "out"

    manifest_path = _archive_native_symbols(
        apk_path=apk,
        out_dir=out_dir,
        core_code=42,
        ndk_home=ndk,
        entries=[("libvoice_engine.so", staged, debug_so)],
    )
    assert manifest_path is not None and manifest_path.is_file()
    archived = out_dir / "symbols" / "arm64-v8a" / "libvoice_engine.so.debug"
    assert archived.read_bytes() == b"unstripped-debug-bytes"

    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert data["schema_version"] == 2
    assert data["core_code"] == 42
    assert len(data["libraries"]) == 1
    entry = data["libraries"][0]
    assert entry["lib"] == "libvoice_engine.so"
    assert entry["build_id"] == "deadbeef0123456789abcdef0123456789abcdef"
    assert entry["debug_file"] == "arm64-v8a/libvoice_engine.so.debug"
    assert len(entry["apk_elf_sha256"]) == 64


def test_archive_native_symbols_fails_closed_on_build_id_mismatch(tmp_path: Path) -> None:
    ndk = tmp_path / "ndk"
    _install_fake_readelf(
        ndk,
        """
if [ "$1" = "-n" ]; then
  case "$2" in
    *.debug) echo "    Build ID: aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa" ;;
    *)       echo "    Build ID: bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb" ;;
  esac
  exit 0
fi
if [ "$1" = "-S" ]; then
  echo "  [28] .debug_line       PROGBITS        0000000000000000 012340 000040 00      0   0  1"
  exit 0
fi
exit 1
""",
    )
    apk = tmp_path / "app.apk"
    _make_apk(apk, {"libvoice_jni.so": b"elf"})
    staged = tmp_path / "libvoice_jni.so"
    staged.write_bytes(b"elf")
    debug_so = tmp_path / "libvoice_jni.so.debug"
    debug_so.write_bytes(b"debug")

    with pytest.raises(RuntimeError, match="Build ID mismatch"):
        _archive_native_symbols(
            apk_path=apk,
            out_dir=tmp_path / "out",
            core_code=1,
            ndk_home=ndk,
            entries=[("libvoice_jni.so", staged, debug_so)],
        )


def test_archive_native_symbols_fails_closed_on_missing_debug_line(tmp_path: Path) -> None:
    ndk = tmp_path / "ndk"
    readelf = _install_fake_readelf(
        ndk,
        """
if [ "$1" = "-n" ]; then
  echo "    Build ID: 1111111111111111111111111111111111111111"
  exit 0
fi
if [ "$1" = "-S" ]; then
  echo "  [12] .text             PROGBITS        0000000000001000 001000 002000 00  AX  0   0 16"
  exit 0
fi
exit 1
""",
    )
    apk = tmp_path / "app.apk"
    _make_apk(apk, {"libvoice_engine.so": b"elf"})
    staged = tmp_path / "libvoice_engine.so"
    staged.write_bytes(b"elf")
    debug_so = tmp_path / "libvoice_engine.so.debug"
    debug_so.write_bytes(b"debug")

    assert _extract_elf_build_id(readelf, debug_so) == "1111111111111111111111111111111111111111"
    assert not _has_debug_line_section(readelf, debug_so)
    with pytest.raises(RuntimeError, match="missing required .debug_line"):
        _archive_native_symbols(
            apk_path=apk,
            out_dir=tmp_path / "out",
            core_code=1,
            ndk_home=ndk,
            entries=[("libvoice_engine.so", staged, debug_so)],
        )


def test_archive_native_symbols_fails_closed_on_missing_apk_entry(tmp_path: Path) -> None:
    ndk = tmp_path / "ndk"
    _install_fake_readelf(ndk, "exit 0")
    apk = tmp_path / "app.apk"
    _make_apk(apk, {})
    staged = tmp_path / "libvoice_engine.so"
    staged.write_bytes(b"elf")
    debug_so = tmp_path / "libvoice_engine.so.debug"
    debug_so.write_bytes(b"debug")

    with pytest.raises(RuntimeError, match="missing expected native library"):
        _archive_native_symbols(
            apk_path=apk,
            out_dir=tmp_path / "out",
            core_code=1,
            ndk_home=ndk,
            entries=[("libvoice_engine.so", staged, debug_so)],
        )
