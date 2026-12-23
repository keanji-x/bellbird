"""Unit tests for fail-closed GNU Build ID verification, DWARF path audit, and atomic symbol archiving."""

from __future__ import annotations

import json
import os
import shlex
import stat
import subprocess
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from build_apk import core_native_symbols_dir, doctor as doctor_mod  # noqa: E402
from build_apk.builders import (  # noqa: E402
    _archive_native_symbols,
    _audit_debug_line_paths,
    _extract_elf_build_id,
    _has_debug_line_section,
)


def _install_fake_tool(ndk_home: Path, name: str, script_body: str) -> Path:
    tool = ndk_home / "toolchains" / "llvm" / "prebuilt" / "linux-x86_64" / "bin" / name
    tool.parent.mkdir(parents=True, exist_ok=True)
    tool.write_text("#!/bin/sh\n" + script_body + "\n", encoding="utf-8")
    tool.chmod(tool.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return tool


def _install_fake_readelf(ndk_home: Path, script_body: str) -> Path:
    return _install_fake_tool(ndk_home, "llvm-readelf", script_body)


def _install_clean_dwarfdump(ndk_home: Path) -> Path:
    return _install_fake_tool(
        ndk_home,
        "llvm-dwarfdump",
        """
echo "$2:\tfile format elf64-littleaarch64"
echo "include_directories[  0] = \\"/src/crates/voice-service\\""
exit 0
""",
    )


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
    _install_clean_dwarfdump(ndk)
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
    _install_clean_dwarfdump(ndk)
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
    _install_clean_dwarfdump(ndk)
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
    _install_clean_dwarfdump(ndk)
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


def test_extract_elf_build_id_rejects_nonzero_exit_with_partial_stdout(tmp_path: Path) -> None:
    ndk = tmp_path / "ndk"
    readelf = _install_fake_readelf(
        ndk,
        """
echo "    Build ID: 1111111111111111111111111111111111111111"
exit 2
""",
    )
    elf = tmp_path / "lib.so"
    elf.write_bytes(b"elf")
    assert _extract_elf_build_id(readelf, elf) == ""


@pytest.mark.parametrize(
    "build_id_output",
    [
        "    Build ID: deadbeef",  # too short
        "    Build ID: zzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz",  # non-hex
        "    Build ID: 11111111111111111111111111111111",  # 32-char MD5
        "    Build ID: 1111111111111111111111111111111111111111111111111111111111111111",  # 64-char SHA-256
        "    Build ID:",  # empty
        "    Build ID: 1111111111111111111111111111111111111111\n    Build ID: 2222222222222222222222222222222222222222",  # conflicting
        "    Build ID: 1111111111111111111111111111111111111111\n    Build ID: 1111111111111111111111111111111111111111",  # duplicate
    ],
)
def test_extract_elf_build_id_rejects_malformed_or_multiple(tmp_path: Path, build_id_output: str) -> None:
    ndk = tmp_path / "ndk"
    readelf = _install_fake_readelf(
        ndk,
        f"printf '%s\\n' {shlex.quote(build_id_output)}\nexit 0",
    )
    elf = tmp_path / "lib.so"
    elf.write_bytes(b"elf")
    assert _extract_elf_build_id(readelf, elf) == ""


def test_archive_native_symbols_fails_closed_on_missing_dwarfdump(tmp_path: Path) -> None:
    ndk = tmp_path / "ndk"
    _install_fake_readelf(
        ndk,
        """
if [ "$1" = "-n" ]; then
  echo "    Build ID: 1111111111111111111111111111111111111111"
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
    _make_apk(apk, {"libvoice_engine.so": b"elf"})
    staged = tmp_path / "libvoice_engine.so"
    staged.write_bytes(b"elf")
    debug_so = tmp_path / "libvoice_engine.so.debug"
    debug_so.write_bytes(b"debug")

    with pytest.raises(RuntimeError, match="llvm-dwarfdump missing"):
        _archive_native_symbols(
            apk_path=apk,
            out_dir=tmp_path / "out",
            core_code=1,
            ndk_home=ndk,
            entries=[("libvoice_engine.so", staged, debug_so)],
        )


@pytest.mark.parametrize(
    "leaked_line",
    [
        'include_directories[  0] = "/mnt/data2/fixture/repo/crates/voice-service"',
        'include_directories[  0] = "/home/alice/repo/crates/voice-service"',
        'include_directories[  0] = "/Users/bob/repo/crates/voice-service"',
    ],
)
def test_audit_debug_line_paths_rejects_leaked_local_path_and_ignores_header(
    tmp_path: Path, leaked_line: str
) -> None:
    ndk = tmp_path / "ndk"
    dwarfdump = _install_fake_tool(
        ndk,
        "llvm-dwarfdump",
        f"""
echo "/home/ci/build/libvoice_engine.so.debug:	file format elf64-littleaarch64"
echo {json.dumps(leaked_line)}
exit 0
""",
    )
    debug_so = tmp_path / "libvoice_engine.so.debug"
    debug_so.write_bytes(b"debug")
    with pytest.raises(RuntimeError, match="Local filesystem path leaked"):
        _audit_debug_line_paths(dwarfdump, debug_so)


def test_audit_debug_line_paths_rejects_home_env_and_nonzero_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_home = tmp_path / "custom-user-dir"
    monkeypatch.setenv("HOME", str(fake_home))
    ndk = tmp_path / "ndk"
    dwarfdump = _install_fake_tool(
        ndk,
        "llvm-dwarfdump",
        f"""
echo "/mnt/data2/ignored-header/lib.so.debug: file format elf64-littleaarch64"
echo "{fake_home}/secret/file.rs"
exit 0
""",
    )
    debug_so = tmp_path / "lib.so.debug"
    debug_so.write_bytes(b"debug")
    with pytest.raises(RuntimeError, match="Local filesystem path leaked"):
        _audit_debug_line_paths(dwarfdump, debug_so)

    failing_dump = _install_fake_tool(ndk, "llvm-dwarfdump", "echo boom >&2\nexit 1")
    with pytest.raises(RuntimeError, match="llvm-dwarfdump --debug-line failed"):
        _audit_debug_line_paths(failing_dump, debug_so)


def test_archive_native_symbols_is_atomic_when_second_lib_fails(tmp_path: Path) -> None:
    ndk = tmp_path / "ndk"
    _install_fake_readelf(
        ndk,
        """
if [ "$1" = "-n" ]; then
  case "$2" in
    *libfirst.so*)  echo "    Build ID: aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa" ;;
    *libsecond.so.debug) echo "    Build ID: bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb" ;;
    *libsecond.so*) echo "    Build ID: cccccccccccccccccccccccccccccccccccccccc" ;;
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
    _install_clean_dwarfdump(ndk)

    out_dir = tmp_path / "out"
    existing_arch = out_dir / "symbols" / "arm64-v8a"
    existing_arch.mkdir(parents=True, exist_ok=True)
    old_first = existing_arch / "libfirst.so.debug"
    old_first.write_bytes(b"old-first-debug")
    old_manifest = out_dir / "symbols" / "symbols-manifest.json"
    old_manifest_bytes = json.dumps({"schema_version": 2, "core_code": 7, "libraries": []}) + "\n"
    old_manifest.write_text(old_manifest_bytes, encoding="utf-8")

    apk = tmp_path / "app.apk"
    _make_apk(apk, {"libfirst.so": b"new-first-elf", "libsecond.so": b"new-second-elf"})
    staged_1 = tmp_path / "libfirst.so"
    staged_1.write_bytes(b"new-first-elf")
    debug_1 = tmp_path / "libfirst.so.debug"
    debug_1.write_bytes(b"new-first-debug")
    staged_2 = tmp_path / "libsecond.so"
    staged_2.write_bytes(b"new-second-elf")
    debug_2 = tmp_path / "libsecond.so.debug"
    debug_2.write_bytes(b"new-second-debug")

    with pytest.raises(RuntimeError, match="Build ID mismatch archiving libsecond.so"):
        _archive_native_symbols(
            apk_path=apk,
            out_dir=out_dir,
            core_code=8,
            ndk_home=ndk,
            entries=[
                ("libfirst.so", staged_1, debug_1),
                ("libsecond.so", staged_2, debug_2),
            ],
        )

    assert old_first.read_bytes() == b"old-first-debug"
    assert old_manifest.read_text(encoding="utf-8") == old_manifest_bytes
    assert not any(p.name.startswith(".symbols.") for p in out_dir.iterdir())


def test_doctor_checks_companion_debug_symbols_for_skip_native_and_prebuilt_plugin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_repo = tmp_path / "repo"
    fake_repo.mkdir()
    monkeypatch.setattr(doctor_mod, "_repo_root", lambda: fake_repo)

    ndk = tmp_path / "ndk"
    clang = ndk / "toolchains" / "llvm" / "prebuilt" / "linux-x86_64" / "bin" / "aarch64-linux-android31-clang"
    clang.parent.mkdir(parents=True, exist_ok=True)
    clang.write_text("#!/bin/sh\n", encoding="utf-8")

    plugin_so = tmp_path / "plugins" / "libvoice_plugin_qnn.so"
    plugin_so.parent.mkdir(parents=True, exist_ok=True)
    plugin_so.write_bytes(b"plugin")

    plan = SimpleNamespace(
        mode="core",
        profile_id="test-core",
        android_sdk=None,
        android_ndk=ndk,
        android_api=31,
        flutter_cmd=None,
        java_home=None,
        skip_native=True,
        require_release_keystore=False,
        allow_debug_sign=True,
        bbpack_signing_key=None,
        accel_backend="qnn",
        model_qtts=None,
        runtime_libs_dir=None,
        required_runtime_libs=(),
        optional_arch_runtime_libs=(),
        plugin_mode="prebuilt",
        prebuilt_plugin_so=plugin_so,
        with_litert_sdk=None,
        with_prosody=False,
        bundle_prosody=False,
        prosody_qtts=None,
        push=False,
        version_tag="v0.0.0",
        build_number=1,
        allow_downgrade=True,
    )

    _, checks_missing, _ = doctor_mod.run_doctor(plan)
    by_id = {c.id: c for c in checks_missing}
    assert by_id["native_symbols"].status == "fail"
    assert "libvoice_engine.so.debug" in by_id["native_symbols"].summary
    assert "libvoice_jni.so.debug" in by_id["native_symbols"].summary
    assert by_id["accel_plugin"].status == "fail"
    assert "libvoice_plugin_qnn.so.debug" in by_id["accel_plugin"].summary

    core_sym_dir = fake_repo / "app" / "android" / "app" / "src" / "main" / "symbols" / "arm64-v8a"
    core_sym_dir.mkdir(parents=True, exist_ok=True)
    (core_sym_dir / "libvoice_engine.so.debug").write_bytes(b"dbg")
    (core_sym_dir / "libvoice_jni.so.debug").write_bytes(b"dbg")
    plugin_dbg = plugin_so.parent / "symbols" / "libvoice_plugin_qnn.so.debug"
    plugin_dbg.parent.mkdir(parents=True, exist_ok=True)
    plugin_dbg.write_bytes(b"dbg")

    _, checks_ok, _ = doctor_mod.run_doctor(plan)
    by_id_ok = {c.id: c for c in checks_ok}
    assert by_id_ok["native_symbols"].status == "ok"
    assert by_id_ok["accel_plugin"].status == "ok"


def test_build_scripts_remap_home_to_user_with_correct_precedence() -> None:
    native_sh = (REPO_ROOT / "app" / "scripts" / "build_native.sh").read_text(encoding="utf-8")
    qnn_sh = (REPO_ROOT / "plugins" / "voice-plugin-qnn" / "build.sh").read_text(encoding="utf-8")
    litert_sh = (REPO_ROOT / "plugins" / "voice-plugin-litert" / "build.sh").read_text(encoding="utf-8")

    for content in (native_sh, qnn_sh, litert_sh):
        assert "HOME}=/home" not in content
        assert "HOME}=/user" in content
        assert "llvm-dwarfdump not found or not executable" in content

    # rustc: later wins -> HOME=/user must appear before REPO_ROOT=/src and CARGO_HOME_DIR=/cargo
    rust_section = native_sh.split("JNI_PREFIX_FLAGS=", 1)[0]
    assert rust_section.index("--remap-path-prefix=${HOME}=/user") < rust_section.index(
        "--remap-path-prefix=${CARGO_HOME_DIR}=/cargo"
    )
    assert rust_section.index("--remap-path-prefix=${CARGO_HOME_DIR}=/cargo") < rust_section.index(
        "--remap-path-prefix=${REPO_ROOT}=/src"
    )
    assert rust_section.index("--remap-path-prefix=${NDK}=/ndk") < rust_section.index(
        "--remap-path-prefix=${TOOLCHAIN}=/toolchain"
    )

    # clang: earlier wins -> specific mappings before HOME=/user
    cc_section = native_sh.split("JNI_PREFIX_FLAGS=(", 1)[1].split("CC_PREFIX_FLAGS=", 1)[0]
    assert cc_section.index("-ffile-prefix-map=${REPO_ROOT}=/src") < cc_section.index(
        "-ffile-prefix-map=${HOME}=/user"
    )
    assert cc_section.index("-ffile-prefix-map=${TOOLCHAIN}=/toolchain") < cc_section.index(
        "-ffile-prefix-map=${NDK}=/ndk"
    )
    assert cc_section.index("-ffile-prefix-map=${NDK}=/ndk") < cc_section.index(
        "-ffile-prefix-map=${HOME}=/user"
    )


def test_archive_native_symbols_fails_closed_when_atomic_exchange_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import build_apk.builders as builders_mod

    ndk = tmp_path / "ndk"
    _install_fake_readelf(
        ndk,
        """
if [ "$1" = "-n" ]; then
  echo "    Build ID: 1111111111111111111111111111111111111111"
  exit 0
fi
if [ "$1" = "-S" ]; then
  echo "  [28] .debug_line       PROGBITS        0000000000000000 012340 000040 00      0   0  1"
  exit 0
fi
exit 1
""",
    )
    _install_clean_dwarfdump(ndk)

    out_dir = tmp_path / "out"
    prior_arch = out_dir / "symbols" / "arm64-v8a"
    prior_arch.mkdir(parents=True, exist_ok=True)
    prior_dbg = prior_arch / "libvoice_engine.so.debug"
    prior_dbg.write_bytes(b"old-debug")
    prior_manifest = out_dir / "symbols" / "symbols-manifest.json"
    prior_manifest.write_text('{"core_code": 7}\n', encoding="utf-8")

    apk = tmp_path / "app.apk"
    _make_apk(apk, {"libvoice_engine.so": b"new-elf"})
    staged = tmp_path / "libvoice_engine.so"
    staged.write_bytes(b"new-elf")
    debug_so = tmp_path / "libvoice_engine.so.debug"
    debug_so.write_bytes(b"new-debug")

    monkeypatch.setattr(builders_mod, "_try_atomic_dir_exchange", lambda _s, _f: False)
    with pytest.raises(RuntimeError, match="RENAME_EXCHANGE"):
        _archive_native_symbols(
            apk_path=apk,
            out_dir=out_dir,
            core_code=8,
            ndk_home=ndk,
            entries=[("libvoice_engine.so", staged, debug_so)],
        )

    assert prior_dbg.read_bytes() == b"old-debug"
    assert prior_manifest.read_text(encoding="utf-8") == '{"core_code": 7}\n'
    assert not list(out_dir.glob(".symbols.staging-*"))
    assert not list(out_dir.glob(".symbols.backup-*"))


def test_core_native_symbols_dir_ssot_outside_jnilibs() -> None:
    expected = REPO_ROOT / "app" / "android" / "app" / "src" / "main" / "symbols" / "arm64-v8a"
    jnilibs_root = REPO_ROOT / "app" / "android" / "app" / "src" / "main" / "jniLibs"
    actual = core_native_symbols_dir(REPO_ROOT)
    assert actual == expected
    assert jnilibs_root not in actual.parents
    assert actual != jnilibs_root

    doctor_src = (REPO_ROOT / "scripts" / "build_apk" / "doctor.py").read_text(encoding="utf-8")
    builders_src = (REPO_ROOT / "scripts" / "build_apk" / "builders.py").read_text(encoding="utf-8")
    native_sh = (REPO_ROOT / "app" / "scripts" / "build_native.sh").read_text(encoding="utf-8")
    assert "core_native_symbols_dir(_repo_root())" in doctor_src
    assert "core_native_symbols_dir(_repo_root())" in builders_src
    assert 'jnilibs_dir.parent / "symbols"' not in builders_src
    assert (
        'SYMBOLS_DIR="${SYMBOLS_DIR:-$REPO_ROOT/app/android/app/src/main/symbols/arm64-v8a}"'
        in native_sh
    )
    assert "$JNILIBS_DIR/../symbols" not in native_sh

    gitignore = (REPO_ROOT / "app" / "android" / ".gitignore").read_text(encoding="utf-8")
    assert "app/src/main/symbols/" in gitignore
    assert "app/src/main/jniLibs/symbols/" in gitignore


def test_build_scripts_avoid_early_exit_awk_on_elf_pipes() -> None:
    import re

    scripts = (
        REPO_ROOT / "app" / "scripts" / "build_native.sh",
        REPO_ROOT / "plugins" / "voice-plugin-qnn" / "build.sh",
        REPO_ROOT / "plugins" / "voice-plugin-litert" / "build.sh",
    )
    early_exit_re = re.compile(r"(READELF|NM|llvm-nm).*\|.*awk\s+'.*\bexit\b")
    for script in scripts:
        text = script.read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), 1):
            assert not early_exit_re.search(line), f"{script}:{lineno}: early exit in awk pipe: {line}"
        assert "!found {print $3; found=1}" in text
        assert "!found {print $1; found=1}" in text


def test_nm_awk_pipe_drains_large_stdout_without_epipe(tmp_path: Path) -> None:
    import re

    fake_nm = tmp_path / "llvm-nm"
    fake_nm.write_text(
        """#!/usr/bin/env bash
set -euo pipefail
echo "0000000000012340 T voice_accel_probe_v3"
i=0
while [ "$i" -lt 8000 ]; do
  echo "0000000000020000 T filler_symbol_with_a_longer_name_to_exceed_pipe_buffer_${i}"
  i=$((i + 1))
done
""",
        encoding="utf-8",
    )
    fake_nm.chmod(fake_nm.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    qnn_sh = (REPO_ROOT / "plugins" / "voice-plugin-qnn" / "build.sh").read_text(encoding="utf-8")
    match = re.search(r"PROBE_ADDR=\$\([^\n]+\)", qnn_sh)
    assert match is not None
    cmd = f'set -euo pipefail; NM={shlex.quote(str(fake_nm))}; OUT_SO=/dev/null; {match.group(0)}; echo "$PROBE_ADDR"'
    proc = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stderr={proc.stderr!r}"
    assert proc.stdout.strip() == "0000000000012340"

    native_sh = (REPO_ROOT / "app" / "scripts" / "build_native.sh").read_text(encoding="utf-8")
    match_native = re.search(r"addr=\$\([^\n]+\)", native_sh)
    assert match_native is not None
    cmd_native = (
        f'set -euo pipefail; TOOLCHAIN={shlex.quote(str(tmp_path))}; '
        f'stripped=/dev/null; known_sym=voice_accel_probe_v3; {match_native.group(0)}; echo "$addr"'
    )
    proc_native = subprocess.run(["bash", "-c", cmd_native], capture_output=True, text=True, check=False)
    assert proc_native.returncode == 0, f"stderr={proc_native.stderr!r}"
    assert proc_native.stdout.strip() == "0000000000012340"
