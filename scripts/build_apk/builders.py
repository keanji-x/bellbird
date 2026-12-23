"""Artifact staging, Core APK/.bbpack/all-in-one builders, release gates, and ADB push."""

from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import (
    LITERT_DUAL_ACCELERATOR_LIBS,
    LITERT_DUAL_OPTIONAL_LIBS,
    LITERT_DUAL_REQUIRED_LIBS,
    QttsInfo,
    ResolvedPlan,
    _assert_direct_regular_file,
    _assert_no_symlink_in_path,
    _assert_non_symlink_dir,
    _call_run,
    _collect_builtin_voice_anchors,
    _copy_file_exclusive_nofollow,
    _iter_direct_regular_files,
    _link_or_copy,
    _repo_root,
    _sha256_file,
    core_native_symbols_dir,
    inspect_qtts_header,
    model_recipe,
    validate_accel_backend_id,
    validate_so_basename,
)
from .doctor import (
    ACE_MODEL_ID,
    _import_compile_htp_offline,
    emit_litert_bundle_manifest,
    find_litert_subgraph_artifacts,
    find_subgraph_artifacts,
    validate_ace_bundle_dir,
)
from .profiles import resolve_bbpack_target_arch
from .toolchains import (
    _expected_keystore_sha256,
    _find_build_tools,
    discover_runtime_libs,
    list_online_adb_devices,
    resolve_adb_serial,
)

def stage_jni_libraries(
    jnilibs_dir: Path,
    plugin_so: Path,
    runtime_libs_dir: Path,
    required_runtime_libs: Sequence[str],
    *,
    optional_arch_runtime_libs: Sequence[str] = (),
    require_hexagon_arch_pair: bool = True,
    stop_at: Optional[Path] = None,
) -> List[Path]:
    """Exclusively stage accelerator plugin and runtime `.so` files into `jnilibs_dir`.

    Validates all basenames, rejects symlinks on source/destination paths and ancestor dirs,
    resolves present `optional_arch_runtime_libs` (enforcing Stub+Skel pair completeness),
    uses atomic `O_CREAT | O_EXCL | O_NOFOLLOW`, and rolls back ONLY files exclusively created
    by this call if any later file fails (never modifying or deleting pre-existing files or symlinks).
    """
    _assert_no_symlink_in_path(jnilibs_dir, stop_at=stop_at, label="jniLibs directory")
    validate_so_basename(plugin_so.name)
    _assert_direct_regular_file(plugin_so)

    disc = discover_runtime_libs(
        runtime_libs_dir,
        required_runtime_libs,
        optional_arch_runtime_libs,
        stop_at=stop_at,
    )
    if disc.required_missing:
        raise FileNotFoundError(
            f"Missing required runtime library(s) in {runtime_libs_dir}: {disc.required_missing}"
        )
    if disc.incomplete_arch_pairs:
        raise ValueError(
            f"Incomplete Hexagon Stub/Skel pair(s) in {runtime_libs_dir}: {disc.incomplete_arch_pairs}"
        )
    if require_hexagon_arch_pair and optional_arch_runtime_libs and not disc.detected_hexagon_arches:
        raise FileNotFoundError(
            f"No complete Hexagon Stub/Skel arch pair found in {runtime_libs_dir}"
        )

    validated_libs: List[Tuple[str, Path]] = []
    seen_names: set[str] = {plugin_so.name}
    for lib_name in disc.staged_libs:
        validate_so_basename(lib_name)
        if lib_name in seen_names:
            raise ValueError(f"Duplicate JNI library basename: {lib_name!r}")
        seen_names.add(lib_name)
        src_lib = runtime_libs_dir / lib_name
        _assert_direct_regular_file(src_lib)
        validated_libs.append((lib_name, src_lib))

    jnilibs_dir.mkdir(parents=True, exist_ok=True)
    _assert_non_symlink_dir(jnilibs_dir)

    owned_created: List[Path] = []
    try:
        dst_plugin = jnilibs_dir / plugin_so.name
        _copy_file_exclusive_nofollow(plugin_so, dst_plugin)
        owned_created.append(dst_plugin)

        for lib_name, src_lib in validated_libs:
            dst_lib = jnilibs_dir / lib_name
            _copy_file_exclusive_nofollow(src_lib, dst_lib)
            owned_created.append(dst_lib)
    except Exception:
        for created in reversed(owned_created):
            created.unlink(missing_ok=True)
        raise

    return owned_created


def audit_core_apk_zip(
    apk_path: Path,
    *,
    accel_backend: str = "none",
    required_runtime_libs: Sequence[str] = (),
    extra_accel_backends: Sequence[str] = (),
) -> None:
    """Audit a final signed `--mode core` APK ZIP to guarantee zero model/graph contamination and
    presence of expected lightweight accelerator `.so` runtime/plugin libraries."""
    validated_backend = validate_accel_backend_id(accel_backend)
    validated_extras = [validate_accel_backend_id(b) for b in extra_accel_backends if b and b != "none"]
    with zipfile.ZipFile(apk_path, "r") as zf:
        entries = zf.namelist()
    contaminated: List[str] = []
    for name in entries:
        low = name.lower()
        if (
            low.endswith(".qtts")
            or low.endswith(".qtts.bin")
            or low.endswith(".ctx.onnx")
            or low.endswith(".tflite")
            or (".ctx_" in low and low.endswith(".bin"))
            or low.startswith("assets/accel/")
            or low.startswith("assets/htp/")
            or low.startswith("assets/voices/")
            or low.startswith("assets/prosody/")
        ):
            contaminated.append(name)
    if contaminated:
        raise RuntimeError(
            f"Release gate FAILED: Core APK contains forbidden heavy model/accel assets: {contaminated}"
        )

    expected_backends: List[str] = []
    if validated_backend != "none":
        expected_backends.append(validated_backend)
    for extra in validated_extras:
        if extra not in expected_backends:
            expected_backends.append(extra)
    if expected_backends:
        entry_set = set(entries)
        expected_libs = [f"lib/arm64-v8a/libvoice_plugin_{b}.so" for b in expected_backends] + [
            f"lib/arm64-v8a/{lib}" for lib in required_runtime_libs
        ]
        missing_libs = [lib for lib in expected_libs if lib not in entry_set]
        if missing_libs:
            raise RuntimeError(
                f"Release gate FAILED: Core APK missing expected accelerator libraries: {missing_libs}"
            )


def _should_bundle_vk_ace_decoder(
    plan: ResolvedPlan,
    *,
    is_core: bool,
    is_bbpack: bool,
    vk_ndk_dir: Optional[Path],
    vk_build_sh: Path,
) -> bool:
    """Bundle `libvk_ace_decoder.so` only for Universal Core or ACE QNN all-in-one APKs."""
    needs_vk_ace = (
        is_core
        or (plan.model_id == ACE_MODEL_ID)
        or plan.profile_id == "ace"
        or plan.profile_id.startswith(("ace-", "ace_"))
    )
    return bool(
        needs_vk_ace
        and plan.accel_backend == "qnn"
        and not is_bbpack
        and vk_ndk_dir
        and vk_ndk_dir.is_dir()
        and vk_build_sh.is_file()
    )


def _fetch_ort_headers(version: str, cache_dir: Path) -> Path:
    hdr_dir = cache_dir / "headers"
    if (hdr_dir / "onnxruntime_cxx_api.h").is_file():
        return hdr_dir
    cache_dir.mkdir(parents=True, exist_ok=True)
    aar_path = cache_dir / f"onnxruntime-android-qnn-{version}.aar"
    url = (
        f"https://repo1.maven.org/maven2/com/microsoft/onnxruntime/"
        f"onnxruntime-android-qnn/{version}/onnxruntime-android-qnn-{version}.aar"
    )
    print(f"==> Downloading ORT Android QNN {version} headers from Maven Central...", flush=True)
    urllib.request.urlretrieve(url, aar_path)
    with zipfile.ZipFile(aar_path, "r") as zf:
        for member in zf.namelist():
            if member.startswith("headers/") and not member.endswith("/"):
                rel = Path(member)
                if ".." in rel.parts:
                    continue
                target = cache_dir / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(member) as src_f, target.open("wb") as dst_f:
                    shutil.copyfileobj(src_f, dst_f)
    if not (hdr_dir / "onnxruntime_cxx_api.h").is_file():
        raise RuntimeError(f"Extracted AAR missing headers/onnxruntime_cxx_api.h: {aar_path}")
    return hdr_dir


_SHA1_BUILD_ID_RE = re.compile(r"^[0-9a-f]{40}$")


def _extract_elf_build_id(readelf: Path, elf_path: Path) -> str:
    if not readelf.is_file() or not elf_path.is_file():
        return ""
    proc = subprocess.run(
        [str(readelf), "-n", str(elf_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return ""
    matches: List[str] = []
    for line in proc.stdout.splitlines():
        if "Build ID:" not in line:
            continue
        parts = line.split("Build ID:", 1)[1].strip().split()
        if not parts:
            return ""
        candidate = parts[0].lower()
        if not _SHA1_BUILD_ID_RE.fullmatch(candidate):
            return ""
        matches.append(candidate)
    if len(matches) != 1:
        return ""
    return matches[0]


def _audit_debug_line_paths(dwarfdump: Path, debug_so: Path) -> None:
    """Run `llvm-dwarfdump --debug-line` and fail closed on missing tool, error, or leaked local paths."""
    if not dwarfdump.is_file() or not os.access(dwarfdump, os.X_OK):
        raise RuntimeError(
            f"llvm-dwarfdump missing or not executable at {dwarfdump}; cannot audit DWARF paths"
        )
    if not debug_so.is_file():
        raise RuntimeError(f"Debug file missing for DWARF path audit: {debug_so}")
    proc = subprocess.run(
        [str(dwarfdump), "--debug-line", str(debug_so)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"llvm-dwarfdump --debug-line failed (rc={proc.returncode}) for {debug_so}: {proc.stderr.strip()}"
        )
    lines = proc.stdout.splitlines()
    if lines and re.search(r":\s+file format ", lines[0]):
        lines = lines[1:]
    body = "\n".join(lines)
    forbidden_tokens = ["/mnt/data2/", "/home/", "/Users/"]
    try:
        home_dir = str(Path.home())
    except RuntimeError:
        home_dir = ""
    if home_dir and home_dir != "/":
        forbidden_tokens.append(home_dir)
    leaked = [tok for tok in forbidden_tokens if tok in body]
    if leaked:
        raise RuntimeError(
            f"Local filesystem path leaked into DWARF .debug_line of {debug_so} (matched: {leaked})"
        )


def _has_debug_line_section(readelf: Path, elf_path: Path) -> bool:
    proc = subprocess.run(
        [str(readelf), "-S", "-W", str(elf_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return False
    for line in proc.stdout.splitlines():
        if "]" not in line:
            continue
        fields = line.split("]", 1)[1].split()
        # Columns after "[Nr]": Name Type Address Off Size ...
        if len(fields) >= 5 and fields[0] == ".debug_line":
            try:
                return int(fields[4], 16) > 0
            except ValueError:
                return False
    return False


def _try_atomic_dir_exchange(stage_dir: Path, final_dir: Path) -> bool:
    """Atomically swap two existing directories in a single Linux `renameat2(RENAME_EXCHANGE)` syscall."""
    if sys.platform != "linux":
        return False
    import ctypes
    import errno

    try:
        libc = ctypes.CDLL(None, use_errno=True)
        renameat2 = libc.renameat2
    except (OSError, AttributeError):
        return False
    renameat2.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    renameat2.restype = ctypes.c_int
    at_fdcwd = -100
    rename_exchange = 2
    rc = renameat2(at_fdcwd, os.fsencode(stage_dir), at_fdcwd, os.fsencode(final_dir), rename_exchange)
    if rc == 0:
        return True
    err = ctypes.get_errno()
    if err in (errno.ENOSYS, errno.EINVAL, errno.EOPNOTSUPP):
        return False
    raise OSError(err, os.strerror(err), str(stage_dir), None, str(final_dir))


def _publish_symbol_dir(stage_dir: Path, final_dir: Path) -> None:
    """Publish staged symbol archive into `final_dir` atomically; fail closed if atomic exchange is unavailable."""
    if not final_dir.exists() and not final_dir.is_symlink():
        os.rename(stage_dir, final_dir)
        return
    if not final_dir.is_dir() or final_dir.is_symlink():
        raise RuntimeError(f"Refusing to overwrite non-directory or symlink symbol path: {final_dir}")
    if _try_atomic_dir_exchange(stage_dir, final_dir):
        # Single atomic swap succeeded; `stage_dir` now holds the previous archive.
        shutil.rmtree(stage_dir, ignore_errors=True)
        return
    raise RuntimeError(
        f"Atomic directory exchange (renameat2 RENAME_EXCHANGE) unavailable for {final_dir}; "
        "existing symbol archive left intact — remove it explicitly or use a filesystem supporting atomic exchange"
    )


def _archive_native_symbols(
    *,
    apk_path: Path,
    out_dir: Path,
    core_code: int,
    ndk_home: Path,
    entries: Sequence[Tuple[str, Path, Path]],
) -> Optional[Path]:
    """Verify final packaged APK ELFs match unstripped `.debug` Build IDs, contain `.debug_line`,
    and leak zero local paths, then atomically publish `out_dir/symbols/` (fail-closed)."""
    if not entries:
        return None

    bin_dir = ndk_home / "toolchains" / "llvm" / "prebuilt" / "linux-x86_64" / "bin"
    readelf = bin_dir / "llvm-readelf"
    dwarfdump = bin_dir / "llvm-dwarfdump"
    if not readelf.is_file():
        raise RuntimeError(f"llvm-readelf missing at {readelf}; cannot verify symbol archive")
    if not dwarfdump.is_file() or not os.access(dwarfdump, os.X_OK):
        raise RuntimeError(
            f"llvm-dwarfdump missing or not executable at {dwarfdump}; cannot audit DWARF paths"
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    final_dir = out_dir / "symbols"
    stage_dir = Path(tempfile.mkdtemp(prefix=".symbols.staging-", dir=out_dir))
    os.chmod(stage_dir, 0o755)
    stage_arch_dir = stage_dir / "arm64-v8a"
    manifest_entries: List[Dict[str, Any]] = []
    swapped = False
    try:
        with zipfile.ZipFile(apk_path, "r") as zf, tempfile.TemporaryDirectory(prefix="bellbird-apk-elf-") as td:
            tmp_dir = Path(td)
            zip_names = set(zf.namelist())
            for lib_name, _staged_so, debug_so in entries:
                zip_entry = f"lib/arm64-v8a/{lib_name}"
                if zip_entry not in zip_names:
                    raise RuntimeError(f"Final APK {apk_path.name} missing expected native library {zip_entry}")
                if not debug_so.is_file():
                    raise RuntimeError(f"Missing unstripped debug symbols for {lib_name}: {debug_so}")
                if not _has_debug_line_section(readelf, debug_so):
                    raise RuntimeError(f"Unstripped debug file {debug_so} is missing required .debug_line section")
                _audit_debug_line_paths(dwarfdump, debug_so)
                raw_elf = zf.read(zip_entry)
                apk_elf_sha = hashlib.sha256(raw_elf).hexdigest()
                apk_elf_path = tmp_dir / lib_name
                apk_elf_path.write_bytes(raw_elf)
                apk_bid = _extract_elf_build_id(readelf, apk_elf_path)
                if not apk_bid:
                    raise RuntimeError(f"Final APK ELF {zip_entry} is missing GNU Build ID")
                debug_bid = _extract_elf_build_id(readelf, debug_so)
                if not debug_bid:
                    raise RuntimeError(f"Unstripped debug file {debug_so} is missing GNU Build ID")
                if apk_bid != debug_bid:
                    raise RuntimeError(
                        f"Build ID mismatch archiving {lib_name}: apk={apk_bid} debug={debug_bid}"
                    )
                stage_arch_dir.mkdir(parents=True, exist_ok=True)
                dst_debug = stage_arch_dir / f"{lib_name}.debug"
                shutil.copy2(debug_so, dst_debug)
                manifest_entries.append(
                    {
                        "core_code": core_code,
                        "abi": "arm64-v8a",
                        "lib": lib_name,
                        "build_id": apk_bid,
                        "apk_elf_sha256": apk_elf_sha,
                        "debug_file": f"arm64-v8a/{dst_debug.name}",
                    }
                )
        staged_manifest = stage_dir / "symbols-manifest.json"
        staged_manifest.write_text(
            json.dumps(
                {"schema_version": 2, "core_code": core_code, "libraries": manifest_entries},
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        _publish_symbol_dir(stage_dir, final_dir)
        swapped = True
        return final_dir / "symbols-manifest.json"
    finally:
        if not swapped and stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)


def _verify_apk_release_gates(
    *,
    apk_path: Path,
    zipalign: Path,
    apksigner: Path,
    aapt2: Path,
    base_env: Dict[str, str],
    key_props: Optional[Path],
    java_home: Optional[Path],
    require_16kb_align: bool,
    allow_debug_sign: bool,
    forbid_permissions: Sequence[str],
    expected_version_code: Optional[int] = None,
    expected_version_name: Optional[str] = None,
) -> Tuple[str, List[str]]:
    if require_16kb_align:
        _call_run([str(zipalign), "-c", "-P", "16", "4", str(apk_path)], env=base_env)

    sig_res = subprocess.run(
        [str(apksigner), "verify", "--print-certs", str(apk_path)],
        capture_output=True,
        text=True,
        env=base_env,
        check=True,
    )
    cert_out = sig_res.stdout
    if "CN=Android Debug" in cert_out and not allow_debug_sign:
        raise RuntimeError(
            "Refusing debug-signed APK (CN=Android Debug). Configure key.properties or pass --allow-debug-sign."
        )
    m_sha = re.search(
        r"^(?:V\d+(?:\.\d+)?\s+)?Signer(?:\s+(?:#1|\([^)\n]*\))|:)\s+certificate SHA-256 digest:\s*([0-9a-fA-F:]{64,95})\s*$",
        cert_out,
        flags=re.MULTILINE,
    )
    raw_sha = m_sha.group(1).replace(":", "").lower() if m_sha else ""
    actual_cert_sha = raw_sha if len(raw_sha) == 64 else ""
    if key_props and key_props.is_file() and not allow_debug_sign:
        expected_sha = _expected_keystore_sha256(key_props, java_home)
        if expected_sha and actual_cert_sha != expected_sha:
            raise RuntimeError(
                f"APK signer SHA-256 mismatch: expected={expected_sha}, actual={actual_cert_sha} "
                f"(apksigner stdout={cert_out.strip()!r})"
            )

    perm_dump = subprocess.run(
        [str(aapt2), "dump", "permissions", str(apk_path)],
        capture_output=True,
        text=True,
        env=base_env,
        check=True,
    ).stdout
    declared_perms = re.findall(r"uses-permission(?:-[a-z0-9-]+)?:\s+name='([^']+)'", perm_dump)
    for forbidden in forbid_permissions:
        if forbidden in declared_perms:
            raise RuntimeError(f"Release gate FAILED: forbidden permission '{forbidden}' present in APK!")

    if expected_version_code is not None or expected_version_name is not None:
        badging = subprocess.run(
            [str(aapt2), "dump", "badging", str(apk_path)],
            capture_output=True,
            text=True,
            env=base_env,
            check=True,
        ).stdout
        m_vc = re.search(r"versionCode='(\d+)'", badging)
        m_vn = re.search(r"versionName='([^']*)'", badging)
        actual_vc = int(m_vc.group(1)) if m_vc else None
        actual_vn = m_vn.group(1) if m_vn else None
        if expected_version_code is not None and actual_vc != expected_version_code:
            raise RuntimeError(
                f"Release gate FAILED: APK versionCode mismatch (expected={expected_version_code}, actual={actual_vc})"
            )
        if expected_version_name is not None and actual_vn != expected_version_name:
            raise RuntimeError(
                f"Release gate FAILED: APK versionName mismatch (expected={expected_version_name!r}, actual={actual_vn!r})"
            )

    return actual_cert_sha, declared_perms


def build_bbpack_archive(
    *,
    pack_id: str,
    model_id: str,
    pack_version: str,
    target_arch: str,
    min_app_version_code: int,
    out_bbpack: Path,
    model_qtts: Path,
    model_asset_name: str,
    accel_backend: str = "none",
    accel_bundle_dir: Optional[Path] = None,
    qnn_sdk_version: str = "",
    voices_dir: Optional[Path] = None,
    prosody_qtts: Optional[Path] = None,
    signing_key: Optional[Path] = None,
) -> Dict[str, Any]:
    """Build and optionally Ed25519-sign a `.bbpack` archive via `scripts/bbpack.py`."""
    accel_backend = validate_accel_backend_id(accel_backend)
    _assert_direct_regular_file(model_qtts)
    if accel_backend != "none" and (signing_key is None or not signing_key.is_file()):
        raise ValueError(
            "Ed25519 signing key is required to build a .bbpack with accelerator artifacts"
        )
    if not model_asset_name or "/" in model_asset_name or "\\" in model_asset_name or not model_asset_name.endswith(".qtts"):
        raise ValueError(f"Invalid model_asset_name for .bbpack: {model_asset_name!r}")

    stage_root = Path(tempfile.mkdtemp(prefix="bellbird-bbpack-stage-"))
    try:
        cmd: List[str] = [
            sys.executable,
            str(_repo_root() / "scripts" / "bbpack.py"),
            "pack",
            "--output",
            str(out_bbpack),
            "--pack-id",
            pack_id,
            "--model-id",
            model_id,
            "--pack-version",
            pack_version,
            "--target-arch",
            target_arch,
            "--accel-backend",
            accel_backend,
            "--qnn-sdk-version",
            qnn_sdk_version,
            "--min-app-version-code",
            str(min_app_version_code),
            "--model",
            str(model_qtts),
            "--model-file",
            model_asset_name,
        ]
        if accel_backend != "none" and accel_bundle_dir is not None:
            cmd.extend(["--accel-dir", str(accel_bundle_dir)])

        if voices_dir is not None and (voices_dir.exists() or voices_dir.is_symlink()):
            anchors = _collect_builtin_voice_anchors(voices_dir)
            if anchors:
                voices_stage = stage_root / "voices"
                voices_stage.mkdir(parents=True, exist_ok=True)
                for p in anchors:
                    _link_or_copy(p, voices_stage / p.name)
                cmd.extend(["--voices-dir", str(voices_stage)])

        if prosody_qtts is not None and (prosody_qtts.exists() or prosody_qtts.is_symlink()):
            _assert_direct_regular_file(prosody_qtts)
            prosody_stage = stage_root / "prosody"
            prosody_stage.mkdir(parents=True, exist_ok=True)
            bundled_name = (
                prosody_qtts.name if prosody_qtts.name.endswith(".qtts.bin") else f"{prosody_qtts.stem}.qtts.bin"
            )
            _link_or_copy(prosody_qtts, prosody_stage / bundled_name)
            cmd.extend(["--prosody-dir", str(prosody_stage)])

        pack_env = os.environ.copy()
        if signing_key is not None and signing_key.is_file():
            # Pass signing key via environment so the private key path never enters argv/logs.
            pack_env["BELLBIRD_BBPACK_SIGNING_KEY"] = str(signing_key)
        else:
            pack_env.pop("BELLBIRD_BBPACK_SIGNING_KEY", None)

        out_bbpack.parent.mkdir(parents=True, exist_ok=True)
        _call_run(cmd, env=pack_env, label=f"Packing .bbpack archive ({out_bbpack.name})")

        scripts_dir = str(_repo_root() / "scripts")
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        import bbpack as bbpack_mod  # type: ignore

        pub_hex: Optional[str] = None
        if signing_key is not None and signing_key.is_file():
            pub_hex = bbpack_mod.public_key_hex_from_private_key(signing_key)

        verify_info = bbpack_mod.verify_bbpack(
            out_bbpack,
            public_key_hex=pub_hex,
            require_signature=(accel_backend != "none"),
        )
        return {
            "pack_id": verify_info["packId"],
            "model_id": verify_info["modelId"],
            "model_file": verify_info["modelFile"],
            "min_app_version_code": verify_info["minAppVersionCode"],
            "signed": verify_info["signed"],
            "file_count": verify_info["fileCount"],
            "apk_sha256": _sha256_file(out_bbpack),
            "apk_size_bytes": out_bbpack.stat().st_size,
        }
    finally:
        shutil.rmtree(stage_root, ignore_errors=True)


def execute_build(plan: ResolvedPlan, qtts_info: Optional[QttsInfo]) -> Dict[str, Any]:
    is_core = plan.mode == "core"
    is_bbpack = plan.mode == "bbpack"

    base_env = os.environ.copy()
    bt: Optional[Path] = None
    zipalign: Optional[Path] = None
    apksigner: Optional[Path] = None
    aapt2: Optional[Path] = None
    if not is_bbpack:
        assert plan.android_sdk is not None
        assert plan.java_home is not None
        assert plan.android_ndk is not None
        assert plan.flutter_cmd is not None
        bt = _find_build_tools(plan.android_sdk)
        assert bt is not None
        zipalign = bt / "zipalign"
        apksigner = bt / "apksigner"
        aapt2 = bt / "aapt2"
        base_env["ANDROID_HOME"] = str(plan.android_sdk)
        base_env["ANDROID_SDK_ROOT"] = str(plan.android_sdk)
        base_env["ANDROID_NDK_HOME"] = str(plan.android_ndk)
        base_env["ANDROID_API"] = str(plan.android_api)
        base_env["JAVA_HOME"] = str(plan.java_home)
        path_parts = [str(plan.flutter_cmd.parent), str(plan.java_home / "bin")]
        base_env["PATH"] = f"{':'.join(path_parts)}:{base_env.get('PATH', '')}"
        base_env["RUSTC_WRAPPER"] = ""
        base_env["CARGO_TARGET_DIR"] = str(plan.cargo_target_dir)
        base_env["CARGO_BUILD_JOBS"] = str(plan.cargo_build_jobs)
        base_env["RAYON_NUM_THREADS"] = str(plan.cargo_build_jobs)
        base_env["VOICE_BACKEND"] = plan.voice_backend

    assets_dir = _repo_root() / "app" / "android" / "app" / "src" / "main" / "assets"
    jnilibs_dir = _repo_root() / "app" / "android" / "app" / "src" / "main" / "jniLibs" / "arm64-v8a"
    core_sym_dir = core_native_symbols_dir(_repo_root())
    built_apk = _repo_root() / "app" / "build" / "app" / "outputs" / "flutter-apk" / "app-release.apk"

    staged_files: List[Path] = []
    staged_dirs: List[Path] = []
    work_dir = Path(tempfile.mkdtemp(prefix=f"bellbird-build-{plan.profile_id}-"))

    try:
        # Step 1: Build core native engine + JNI bridge (All-in-One & Core only; bbpack is pure data)
        if is_bbpack:
            print("==> [1/6] Skipping native Rust/JNI build (--mode bbpack)", flush=True)
        elif not plan.skip_native:
            native_env = base_env.copy()
            native_env["SYMBOLS_DIR"] = str(core_sym_dir)
            _call_run(
                [str(_repo_root() / "app" / "scripts" / "build_native.sh")],
                env=native_env,
                label=f"[1/6] Building libvoice_engine.so + libvoice_jni.so ({plan.voice_backend})",
            )
        else:
            print("==> [1/6] Skipping native rebuild (--skip-native)", flush=True)

        # Step 2: Prepare ABI v3 accelerator plugin & verify compliance (All-in-One & Core only)
        plugin_so: Optional[Path] = None
        if plan.accel_backend != "none" and not is_bbpack:
            if plan.plugin_mode == "prebuilt":
                assert plan.prebuilt_plugin_so is not None
                plugin_so = plan.prebuilt_plugin_so
            elif plan.accel_backend == "litert":
                assert plan.runtime_libs_dir is not None
                if not plan.litert_headers_dir or not (
                    plan.litert_headers_dir / "litert" / "c" / "litert_compiled_model.h"
                ).is_file():
                    raise RuntimeError(
                        "Missing LiteRT headers; run scripts/fetch-litert-sdk.sh and pass --litert-headers-dir"
                    )
                plugin_out_dir = work_dir / "plugins" / "arm64-v8a"
                plugin_env = base_env.copy()
                plugin_env["LITERT_HEADERS_DIR"] = str(plan.litert_headers_dir)
                plugin_env["LITERT_LIBS_DIR"] = str(plan.runtime_libs_dir)
                plugin_env["OUT_DIR"] = str(plugin_out_dir)
                plugin_env["SYMBOLS_DIR"] = str(plugin_out_dir / "symbols")
                _call_run(
                    [
                        str(_repo_root() / "plugins" / "voice-plugin-litert" / "build.sh"),
                        "--target",
                        "android",
                    ],
                    env=plugin_env,
                    label="[2/6] Building ABI v3 libvoice_plugin_litert.so",
                )
                plugin_so = plugin_out_dir / "libvoice_plugin_litert.so"
            else:
                assert plan.runtime_libs_dir is not None
                ort_hdrs = plan.ort_headers_dir
                if not ort_hdrs or not (ort_hdrs / "onnxruntime_cxx_api.h").is_file():
                    if not plan.fetch_ort_headers:
                        raise RuntimeError("Missing ORT headers; pass --ort-headers-dir or --fetch-ort-headers")
                    ort_hdrs = _fetch_ort_headers(
                        plan.ort_aar_version,
                        Path(tempfile.gettempdir()) / f"bellbird-ort-android-{plan.ort_aar_version}",
                    )
                plugin_out_dir = work_dir / "plugins" / "arm64-v8a"
                plugin_env = base_env.copy()
                plugin_env["ORT_HEADERS_DIR"] = str(ort_hdrs)
                plugin_env["ORT_LIBS_DIR"] = str(plan.runtime_libs_dir)
                plugin_env["OUT_DIR"] = str(plugin_out_dir)
                plugin_env["SYMBOLS_DIR"] = str(plugin_out_dir / "symbols")
                _call_run(
                    [str(_repo_root() / "plugins" / f"voice-plugin-{plan.accel_backend}" / "build.sh")],
                    env=plugin_env,
                    label=f"[2/6] Building ABI v3 libvoice_plugin_{plan.accel_backend}.so",
                )
                plugin_so = plugin_out_dir / f"libvoice_plugin_{plan.accel_backend}.so"

            _call_run(
                ["cargo", "run", "-p", "voice-cli", "--", "verify-plugin", str(plugin_so)],
                env={**base_env, "CARGO_TARGET_DIR": str(plan.cargo_target_dir)},
                label=f"[2/6] Auditing {plugin_so.name} with voice-cli verify-plugin",
            )

        litert_plugin_so: Optional[Path] = None
        if plan.with_litert_sdk is not None and is_core:
            litert_hdrs = plan.with_litert_sdk / "include"
            litert_libs = plan.with_litert_sdk / "lib" / "arm64-v8a"
            if not (litert_hdrs / "litert" / "c" / "litert_compiled_model.h").is_file():
                raise RuntimeError(
                    f"Missing LiteRT headers in --with-litert-sdk: {litert_hdrs}"
                )
            litert_out_dir = work_dir / "plugins-litert" / "arm64-v8a"
            litert_env = base_env.copy()
            litert_env["LITERT_HEADERS_DIR"] = str(litert_hdrs)
            litert_env["LITERT_LIBS_DIR"] = str(litert_libs)
            litert_env["OUT_DIR"] = str(litert_out_dir)
            litert_env["SYMBOLS_DIR"] = str(litert_out_dir / "symbols")
            _call_run(
                [
                    str(_repo_root() / "plugins" / "voice-plugin-litert" / "build.sh"),
                    "--target",
                    "android",
                ],
                env=litert_env,
                label="[2/6] Building co-located ABI v3 libvoice_plugin_litert.so",
            )
            litert_plugin_so = litert_out_dir / "libvoice_plugin_litert.so"
            _call_run(
                ["cargo", "run", "-p", "voice-cli", "--", "verify-plugin", str(litert_plugin_so)],
                env={**base_env, "CARGO_TARGET_DIR": str(plan.cargo_target_dir)},
                label="[2/6] Auditing libvoice_plugin_litert.so with voice-cli verify-plugin",
            )

        vk_ace_decoder_so: Optional[Path] = None
        vk_build_sh = _repo_root() / "tools" / "ace-flash" / "npu" / "vk_decoder" / "build.sh"
        vk_ndk_dir = plan.android_ndk or (
            Path(base_env["ANDROID_NDK_HOME"]) if base_env.get("ANDROID_NDK_HOME") else None
        )
        if _should_bundle_vk_ace_decoder(
            plan,
            is_core=is_core,
            is_bbpack=is_bbpack,
            vk_ndk_dir=vk_ndk_dir,
            vk_build_sh=vk_build_sh,
        ):
            vk_out_dir = work_dir / "vk-ace-decoder"
            vk_env = base_env.copy()
            vk_env["ANDROID_NDK_HOME"] = str(vk_ndk_dir)
            _call_run(
                [str(vk_build_sh), str(vk_out_dir)],
                env=vk_env,
                label="[2/6] Building 16KB Vulkan music decoder libvk_ace_decoder.so",
            )
            candidate_vk = vk_out_dir / "libvk_ace_decoder.so"
            _assert_direct_regular_file(candidate_vk)
            vk_ace_decoder_so = candidate_vk

        # Step 2.5: Optional Full-NPU slim .qtts pruning (All-in-One & bbpack only; Core has no .qtts)
        effective_model_qtts = None if is_core else plan.model_qtts
        if is_core:
            qtts_info = None
        elif plan.recipe and plan.model_qtts and (
            _sha256_file(plan.model_qtts) == model_recipe.resolve(plan.recipe)[1]["slim_sha256"]
        ):
            # Exact reference asset, already pruned. Re-verified before packaging.
            _assert_direct_regular_file(plan.model_qtts)
        elif plan.slim_npu and plan.model_qtts is not None:
            if plan.accel_backend == "none":
                raise ValueError("slim_npu=true requires a Full-NPU accel backend")
            _assert_direct_regular_file(plan.model_qtts)
            packer_dir = str(_repo_root() / "tools" / "qtts-packer")
            if packer_dir not in sys.path:
                sys.path.insert(0, packer_dir)
            from prune_npu_slim import prune_qtts_for_full_npu  # type: ignore

            slim_dst = work_dir / f"{plan.model_qtts.stem}.npu_slim.qtts"
            print(
                f"==> [2.5/6] Pruning redundant CPU weights for Full-NPU slim .qtts ({plan.model_qtts.name})...",
                flush=True,
            )
            prune_res = prune_qtts_for_full_npu(
                plan.model_qtts,
                slim_dst,
                quantize_embed_q8=plan.quantize_embed_q8,
            )
            print(
                f"    Pruned {prune_res['pruned_tensors']}/{prune_res['src_tensors']} tensors: "
                f"{prune_res['src_bytes'] / (1024**2):.1f} MiB -> {prune_res['dst_bytes'] / (1024**2):.1f} MiB "
                f"(saved {prune_res['saved_bytes'] / (1024**2):.1f} MiB, fp={prune_res['fingerprint'][:12]}...)",
                flush=True,
            )
            effective_model_qtts = slim_dst
            qtts_info = inspect_qtts_header(effective_model_qtts)

        recipe_receipt = None
        # Step 3: Prepare accel bundle & emit accel_bundle_manifest.json (All-in-One & bbpack only)
        bundle_stage_dir = work_dir / "accel-bundle"
        if plan.accel_backend == "litert" and not is_core:
            assert qtts_info is not None
            bundle_stage_dir.mkdir(parents=True, exist_ok=True)
            found_litert, missing_litert = find_litert_subgraph_artifacts(plan.graph_dirs, plan.subgraphs)
            if missing_litert:
                raise FileNotFoundError(f"Missing LiteRT .tflite subgraphs: {missing_litert}")
            for sg, paths in found_litert.items():
                for src in paths:
                    _link_or_copy(src, bundle_stage_dir / src.name)
            emit_litert_bundle_manifest(
                bundle_stage_dir,
                target_tag=plan.target_tag,
                model_fp=qtts_info.model_fp,
                subgraphs=plan.subgraphs,
                litert_version=plan.litert_version,
            )
        elif plan.accel_backend != "none" and not is_core and plan.model_id == ACE_MODEL_ID:
            assert qtts_info is not None
            bundle_stage_dir.mkdir(parents=True, exist_ok=True)
            found_graphs, missing_sgs = find_subgraph_artifacts(plan.graph_dirs, plan.subgraphs)
            if missing_sgs:
                raise FileNotFoundError(f"Missing ACE HTP subgraphs: {missing_sgs}")
            ace_info = validate_ace_bundle_dir(
                found_graphs=found_graphs,
                expected_subgraphs=plan.subgraphs,
                expected_target_tag=plan.target_tag,
                expected_htp_arch=plan.hexagon_arch,
                max_ir_version=plan.max_ir_version,
                expected_opt_mode=plan.opt_mode,
                qtts_info=qtts_info,
                verify_hashes=True,
            )
            bundle_dir: Path = ace_info["bundle_dir"]
            for fname in sorted(ace_info["declared_files"]):
                _link_or_copy(bundle_dir / fname, bundle_stage_dir / fname)
            _link_or_copy(
                bundle_dir / "accel_bundle_manifest.json",
                bundle_stage_dir / "accel_bundle_manifest.json",
            )
        elif plan.accel_backend != "none" and not is_core:
            assert qtts_info is not None
            bundle_stage_dir.mkdir(parents=True, exist_ok=True)
            found_graphs, missing_sgs = find_subgraph_artifacts(plan.graph_dirs, plan.subgraphs)
            if missing_sgs:
                raise FileNotFoundError(f"Missing HTP subgraphs: {missing_sgs}")
            compiler = _import_compile_htp_offline()
            need_cap: List[Path] = []
            for sg, paths in found_graphs.items():
                for src in paths:
                    dst = bundle_stage_dir / src.name
                    if src.name.endswith(".ctx.onnx"):
                        meta = compiler.inspect_onnx_ctx_file(src)
                        if meta.ir_version > plan.max_ir_version:
                            if not plan.auto_cap_ir:
                                raise ValueError(
                                    f"{src.name} has ir_version={meta.ir_version} > {plan.max_ir_version}; pass --auto-cap-ir"
                                )
                            _copy_file_exclusive_nofollow(src, dst)
                            need_cap.append(dst)
                            continue
                    _link_or_copy(src, dst)

            if need_cap:
                py_onnx = str(plan.python_onnx or sys.executable)
                compile_script = _repo_root() / "tools" / "qnn-locdit-export" / "compile_htp_offline.py"
                _call_run(
                    [
                        py_onnx,
                        str(compile_script),
                        "--cap-ir-only",
                        *(str(p) for p in need_cap),
                        "--ir-version",
                        str(plan.max_ir_version),
                    ],
                    env=base_env,
                    label=f"[3/6] Capping ONNX header ir_version <= {plan.max_ir_version} on staged copies",
                )

            _call_run(
                [
                    sys.executable,
                    str(_repo_root() / "tools" / "qnn-locdit-export" / "compile_htp_offline.py"),
                    "--arch",
                    plan.hexagon_arch,
                    *(["--profile", plan.profile_id] if plan.recipe else []),
                    "--out-dir",
                    str(bundle_stage_dir),
                    "--model-fp",
                    qtts_info.model_fp,
                    "--opt-mode",
                    plan.opt_mode,
                    "--ir-version",
                    str(plan.max_ir_version),
                    "--subgraphs",
                    *plan.subgraphs,
                    "--emit-bundle-manifest-only",
                ],
                env=base_env,
                label=f"[3/6] Emitting accel_bundle_manifest.json (fp={qtts_info.model_fp[:12]}...)",
            )

            if plan.recipe:
                recipe_receipt = model_recipe.pack_metadata(plan.recipe, plan.graph_dirs[0], plan.quantization_plan)
                spec, lock = recipe_receipt["recipe"], recipe_receipt["lock"]
                manifest = json.loads((bundle_stage_dir / "accel_bundle_manifest.json").read_text())
                model_recipe.verify_files(lock["files"], {
                    p.name: p for p in bundle_stage_dir.iterdir() if p.suffix in (".bin", ".onnx")
                })
                if (qtts_info.model_fp != lock["model_fp"]
                        or model_recipe.digest(effective_model_qtts) != lock["slim_sha256"]
                        or manifest["compile_options"]["lm_max_seq"] != spec["kv_length"]
                        or manifest["runtime_compat"]["qnn_sdk_version"] != lock["qnn_sdk_version"]):
                    raise ValueError("Staged model or QNN settings do not match the recipe")

        prosody_bundled_fp: Optional[str] = None
        effective_runtime_libs: List[str] = []
        bundled_hexagon_arches: List[str] = []
        key_props = _repo_root() / "app" / "android" / "key.properties"

        if is_bbpack:
            assert effective_model_qtts is not None
            if plan.bundle_prosody and plan.prosody_qtts is not None:
                prosody_bundled_fp = inspect_qtts_header(plan.prosody_qtts).model_fp
            qnn_sdk_version = ""
            manifest_path = bundle_stage_dir / "accel_bundle_manifest.json"
            if plan.accel_backend != "none" and manifest_path.is_file():
                try:
                    m_data = json.loads(manifest_path.read_text(encoding="utf-8"))
                    qnn_sdk_version = str(m_data.get("runtime_compat", {}).get("qnn_sdk_version", "")).strip()
                except (OSError, ValueError, TypeError):
                    qnn_sdk_version = ""
            plan.out_dir.mkdir(parents=True, exist_ok=True)
            pack_res = build_bbpack_archive(
                pack_id=plan.package_name,
                model_id=plan.model_id or (qtts_info.model_id if qtts_info else "voxcpm2") or "voxcpm2",
                pack_version=plan.version_tag,
                target_arch=resolve_bbpack_target_arch(
                    plan.accel_backend, plan.hexagon_arch, plan.target_tag
                ),
                min_app_version_code=plan.min_app_version_code,
                out_bbpack=plan.out_apk,
                model_qtts=effective_model_qtts,
                model_asset_name=plan.model_asset_name,
                accel_backend=plan.accel_backend,
                accel_bundle_dir=bundle_stage_dir if plan.accel_backend != "none" else None,
                qnn_sdk_version=qnn_sdk_version,
                voices_dir=plan.voices_dir,
                prosody_qtts=plan.prosody_qtts if plan.bundle_prosody else None,
                signing_key=plan.bbpack_signing_key,
            )
            actual_cert_sha = ""
            declared_perms = []
            apk_sha256 = pack_res["apk_sha256"]
            apk_size = pack_res["apk_size_bytes"]
            bbpack_signed = bool(pack_res["signed"])
        else:
            # Step 4: Atomically stage assets + jniLibs into app/
            print("==> [4/6] Staging APK assets and native accelerator libraries...", flush=True)
            _assert_no_symlink_in_path(assets_dir, stop_at=_repo_root(), label="assets directory")
            _assert_no_symlink_in_path(jnilibs_dir, stop_at=_repo_root(), label="jniLibs directory")
            assets_dir.mkdir(parents=True, exist_ok=True)
            jnilibs_dir.mkdir(parents=True, exist_ok=True)

            if effective_model_qtts and not is_core:
                dst_qtts = assets_dir / plan.model_asset_name
                _link_or_copy(effective_model_qtts, dst_qtts)
                staged_files.append(dst_qtts)

            if not is_core and plan.voices_dir is not None and (plan.voices_dir.exists() or plan.voices_dir.is_symlink()):
                anchors = _collect_builtin_voice_anchors(plan.voices_dir)
                if anchors:
                    voices_dst = assets_dir / "voices"
                    if voices_dst.exists():
                        raise FileExistsError(f"Refusing to overwrite pre-existing {voices_dst}")
                    voices_dst.mkdir(parents=True, exist_ok=True)
                    staged_dirs.append(voices_dst)
                    for p in anchors:
                        _link_or_copy(p, voices_dst / p.name)

            if plan.bundle_prosody and not is_core:
                assert plan.prosody_qtts is not None
                prosody_dir = assets_dir / "prosody"
                if prosody_dir.exists():
                    raise FileExistsError(f"Refusing to overwrite pre-existing {prosody_dir}")
                prosody_dir.mkdir(parents=True, exist_ok=True)
                staged_dirs.append(prosody_dir)
                # Store as `.qtts.bin` so Gradle Deflate-compresses it inside the APK (~44 MiB smaller)
                # while ProsodyModelManager streams & validates it once into filesDir/prosody_models/.
                bundled_name = (
                    plan.prosody_qtts.name
                    if plan.prosody_qtts.name.endswith(".qtts.bin")
                    else f"{plan.prosody_qtts.stem}.qtts.bin"
                )
                _link_or_copy(plan.prosody_qtts, prosody_dir / bundled_name)
                prosody_bundled_fp = inspect_qtts_header(plan.prosody_qtts).model_fp

            if plan.accel_backend != "none":
                assert plan.runtime_libs_dir is not None
                assert plugin_so is not None
                if not is_core:
                    accel_root = assets_dir / "accel"
                    accel_dst = accel_root / plan.accel_backend
                    if accel_root.exists():
                        raise FileExistsError(f"Refusing to overwrite pre-existing {accel_root}")
                    accel_dst.mkdir(parents=True, exist_ok=True)
                    staged_dirs.append(accel_root)
                    for item in _iter_direct_regular_files(bundle_stage_dir):
                        _link_or_copy(item, accel_dst / item.name)

                disc = discover_runtime_libs(
                    plan.runtime_libs_dir,
                    plan.required_runtime_libs,
                    plan.optional_arch_runtime_libs,
                    stop_at=_repo_root(),
                )
                effective_runtime_libs = disc.staged_libs
                bundled_hexagon_arches = disc.detected_hexagon_arches
                staged_files.extend(
                    stage_jni_libraries(
                        jnilibs_dir=jnilibs_dir,
                        plugin_so=plugin_so,
                        runtime_libs_dir=plan.runtime_libs_dir,
                        required_runtime_libs=plan.required_runtime_libs,
                        optional_arch_runtime_libs=plan.optional_arch_runtime_libs,
                        require_hexagon_arch_pair=(plan.accel_backend == "qnn"),
                        stop_at=_repo_root(),
                    )
                )

            if vk_ace_decoder_so is not None:
                dst_vk = jnilibs_dir / "libvk_ace_decoder.so"
                _copy_file_exclusive_nofollow(vk_ace_decoder_so, dst_vk)
                staged_files.append(dst_vk)

            if litert_plugin_so is not None and plan.with_litert_sdk is not None:
                litert_libs_dir = plan.with_litert_sdk / "lib" / "arm64-v8a"
                litert_disc = discover_runtime_libs(
                    litert_libs_dir,
                    LITERT_DUAL_REQUIRED_LIBS,
                    LITERT_DUAL_OPTIONAL_LIBS,
                    stop_at=_repo_root(),
                )
                if not any(
                    lib in LITERT_DUAL_ACCELERATOR_LIBS for lib in litert_disc.optional_present
                ):
                    raise FileNotFoundError(
                        "Dual-plugin LiteRT SDK has no NPU/GPU accelerator library in "
                        f"{litert_libs_dir} (expected at least one of {list(LITERT_DUAL_ACCELERATOR_LIBS)})"
                    )
                effective_runtime_libs = list(effective_runtime_libs) + litert_disc.staged_libs
                staged_files.extend(
                    stage_jni_libraries(
                        jnilibs_dir=jnilibs_dir,
                        plugin_so=litert_plugin_so,
                        runtime_libs_dir=litert_libs_dir,
                        required_runtime_libs=LITERT_DUAL_REQUIRED_LIBS,
                        optional_arch_runtime_libs=LITERT_DUAL_OPTIONAL_LIBS,
                        require_hexagon_arch_pair=False,
                        stop_at=_repo_root(),
                    )
                )

            # Step 5: Flutter Release APK build
            assert plan.flutter_cmd is not None
            flutter_env = base_env.copy()
            if litert_plugin_so is not None:
                existing_opts = flutter_env.get("GRADLE_OPTS", "").strip()
                prop_opt = "-Dorg.gradle.project.bellbird.accelBackends=qnn,litert"
                flutter_env["GRADLE_OPTS"] = f"{existing_opts} {prop_opt}".strip()
            _call_run(
                [
                    str(plan.flutter_cmd),
                    "build",
                    "apk",
                    "--release",
                    "--target-platform",
                    "android-arm64",
                    f"--build-name={plan.build_name}",
                    f"--build-number={plan.build_number}",
                    f"--dart-define=BELLBIRD_VERSION={plan.version_tag}",
                ],
                cwd=_repo_root() / "app",
                env=flutter_env,
                label=f"[5/6] Building Release APK ({plan.build_name}, versionCode={plan.build_number})",
            )
            if not built_apk.is_file():
                raise FileNotFoundError(f"Expected Gradle APK not found: {built_apk}")

            plan.out_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(built_apk, plan.out_apk)
            if not plan.keep_gradle_apk:
                built_apk.unlink(missing_ok=True)

            # Step 6: Hard Release Gates (16 KB alignment, signing, QUERY_ALL_PACKAGES / per-profile
            # forbid_permissions, Core ZIP contamination audit, SHA-256)
            print(f"==> [6/6] Running release gates on {plan.out_apk.name}...", flush=True)
            if is_core:
                audit_core_apk_zip(
                    plan.out_apk,
                    accel_backend=plan.accel_backend,
                    required_runtime_libs=effective_runtime_libs,
                    extra_accel_backends=("litert",) if litert_plugin_so is not None else (),
                )
            assert zipalign is not None and apksigner is not None and aapt2 is not None
            actual_cert_sha, declared_perms = _verify_apk_release_gates(
                apk_path=plan.out_apk,
                zipalign=zipalign,
                apksigner=apksigner,
                aapt2=aapt2,
                base_env=base_env,
                key_props=key_props if key_props.is_file() else None,
                java_home=plan.java_home,
                require_16kb_align=plan.require_16kb_align,
                allow_debug_sign=plan.allow_debug_sign,
                forbid_permissions=plan.forbid_permissions,
                expected_version_code=plan.build_number,
                expected_version_name=plan.build_name,
            )
            apk_sha256 = _sha256_file(plan.out_apk)
            apk_size = plan.out_apk.stat().st_size
            bbpack_signed = False
            sym_entries: List[Tuple[str, Path, Path]] = []
            for core_lib in ("libvoice_engine.so", "libvoice_jni.so"):
                sym_entries.append(
                    (core_lib, jnilibs_dir / core_lib, core_sym_dir / f"{core_lib}.debug")
                )
            if plugin_so is not None:
                sym_entries.append(
                    (plugin_so.name, plugin_so, plugin_so.parent / "symbols" / f"{plugin_so.name}.debug")
                )
            if litert_plugin_so is not None:
                sym_entries.append(
                    (
                        litert_plugin_so.name,
                        litert_plugin_so,
                        litert_plugin_so.parent / "symbols" / f"{litert_plugin_so.name}.debug",
                    )
                )
            if plan.android_ndk is not None:
                _archive_native_symbols(
                    apk_path=plan.out_apk,
                    out_dir=plan.out_dir,
                    core_code=plan.build_number,
                    ndk_home=plan.android_ndk,
                    entries=sym_entries,
                )

        (plan.out_dir / "SHA256SUMS.txt").write_text(
            f"{apk_sha256}  {plan.out_apk.name}\n", encoding="utf-8"
        )

        git_rev = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(_repo_root()),
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip()

        pushed_paths: List[str] = []
        if plan.push:
            online = list_online_adb_devices()
            serial, err = resolve_adb_serial(plan.adb_serial, online)
            if err or not serial:
                raise RuntimeError(err or "No ADB device available for --push")
            remote_apk = f"/sdcard/Download/{plan.out_apk.name}"
            _call_run(
                ["adb", "-s", serial, "push", str(plan.out_apk), remote_apk],
                env=base_env,
                label=f"Pushing APK to {serial}:{remote_apk}",
            )
            pushed_paths.append(f"{serial}:{remote_apk}")
            if plan.with_prosody:
                assert plan.prosody_qtts is not None
                remote_prosody = f"/sdcard/Download/{plan.prosody_qtts.name}"
                _call_run(
                    ["adb", "-s", serial, "push", str(plan.prosody_qtts), remote_prosody],
                    env=base_env,
                    label=f"Pushing prosody model to {serial}:{remote_prosody}",
                )
                pushed_paths.append(f"{serial}:{remote_prosody}")

        receipt = {
            "quantization": recipe_receipt,
            "quantization_plan": plan.quantization_plan,
            "git_rev": git_rev,
            "mode": plan.mode,
            "package_name": plan.package_name,
            "profile_id": plan.profile_id,
            "version_tag": plan.version_tag,
            "version_name": plan.build_name,
            "version_code": plan.build_number,
            "release_naming": plan.release_naming,
            "is_universal_core": plan.is_universal_core,
            "apk_path": str(plan.out_apk),
            "apk_size_bytes": apk_size,
            "apk_sha256": apk_sha256,
            **({"bbpack_path": str(plan.out_apk), "pack_id": plan.package_name, "min_app_version_code": plan.min_app_version_code, "signed": bbpack_signed, "bbpack_signing_key_configured": bool(plan.bbpack_signing_key)} if is_bbpack else {}),
            "signer_cert_sha256": actual_cert_sha,
            "permissions": declared_perms,
            "accel_backend": plan.accel_backend,
            "bundled_accel_backends": (
                [plan.accel_backend, "litert"]
                if litert_plugin_so is not None
                else ([plan.accel_backend] if plan.accel_backend != "none" else [])
            ),
            "with_litert_sdk": str(plan.with_litert_sdk) if plan.with_litert_sdk else None,
            "target_tag": plan.target_tag,
            "bundled_runtime_libs": effective_runtime_libs,
            "bundled_hexagon_arches": bundled_hexagon_arches,
            "subgraphs": [] if is_core else plan.subgraphs,
            "model_qtts": None if is_core else (str(plan.model_qtts) if plan.model_qtts else None),
            "model_fp": qtts_info.model_fp if qtts_info else None,
            "model_bytes": qtts_info.size_bytes if qtts_info else 0,
            "slim_npu": False if is_core else plan.slim_npu,
            "quantize_embed_q8": False if is_core else plan.quantize_embed_q8,
            "bundle_prosody": plan.bundle_prosody,
            "prosody_fp": prosody_bundled_fp,
            "voice_cloning": qtts_info.has_encoder if qtts_info else False,
            "pushed": pushed_paths,
        }
        (plan.out_dir / "build-receipt.json").write_text(
            json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        return receipt
    finally:
        for f in staged_files:
            f.unlink(missing_ok=True)
        for d in staged_dirs:
            shutil.rmtree(d, ignore_errors=True)
        shutil.rmtree(work_dir, ignore_errors=True)

