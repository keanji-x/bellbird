"""Config-driven Bellbird Android APK builder package (stdlib only)."""

from __future__ import annotations

import os
import re
import shutil
import stat
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
TOOLS_DIR = str(REPO_ROOT / "tools")
if TOOLS_DIR not in sys.path:
    sys.path.insert(0, TOOLS_DIR)
from bellbird_tools.fs_safe import (  # noqa: E402
    assert_no_symlink_ancestors as _fs_assert_no_symlink_ancestors,
    assert_regular_file_no_symlink as _fs_assert_regular_file_no_symlink,
    sha256_file as _sha256_file,
)
from bellbird_tools.qtts_header import (  # noqa: E402
    QTTS_FLAG_ENCODER_STRIPPED,
    QTTS_MAGIC,
    read_qtts_header as _read_qtts_header,
)

SCRIPTS_DIR = str(REPO_ROOT / "scripts")
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)
import release_catalog  # noqa: E402

QNN_TOOLS_DIR = str(REPO_ROOT / "tools" / "qnn-locdit-export")
if QNN_TOOLS_DIR not in sys.path:
    sys.path.insert(0, QNN_TOOLS_DIR)
import qnn_targets  # noqa: E402
import model_recipe  # noqa: E402
import voxcpm_layout as layout  # noqa: E402

PROFILES_DIR = REPO_ROOT / "build" / "profiles"
SOC_REGISTRY_PATH = qnn_targets.SOC_REGISTRY_PATH
DEFAULT_LOCAL_CONFIG = REPO_ROOT / "build" / "local.toml"
DEFAULT_PROFILE_ID = "voxcpm2-npu-v79"
# x18test (40200) shipped this Flutter source. Keep its home screen and
# interaction model independent of later changes to the mainline app.
XIAOMI18_UI_REV = "2b80659e2c8a5c650b93b67fe69ce46a2a16d6ba"
BUILD_MODES = ("all-in-one", "core", "bbpack")
HOST_PACKAGE_NAME = "io.bellbird.tts"
MAX_PROFILE_EXTENDS_DEPTH = 4
PROFILE_STEM_REGEX = re.compile(r"^[A-Za-z0-9_-]+$")
HEXAGON_ARCH_REGEX = re.compile(r"^[vV]?([0-9]+)$")
UNIVERSAL_HEXAGON_ARCH = "universal"
UNIVERSAL_QNN_TARGET_TAG = "qnn:universal"
QNN_ARCH_LIB_REGEX = re.compile(r"^libQnnHtpV([0-9]+)(Skel|Stub)\.so$")
COMMON_QNN_RUNTIME_LIBS = (
    "libonnxruntime.so",
    "libQnnHtp.so",
    "libQnnSystem.so",
)
LITERT_DUAL_REQUIRED_LIBS = ("libLiteRt.so",)
LITERT_DUAL_ACCELERATOR_LIBS = (
    "libLiteRtDispatch_MediaTek.so",
    "libLiteRtDispatch_GoogleTensor.so",
    "libLiteRtClGlAccelerator.so",
)
LITERT_DUAL_OPTIONAL_LIBS = (
    "libLiteRtClGlAccelerator.so",
    "libLiteRtDispatch_MediaTek.so",
    "libLiteRtCompilerPlugin_MediaTek.so",
    "libLiteRtDispatch_GoogleTensor.so",
    "libLiteRtCompilerPlugin_google_tensor.so",
)
BACKEND_ID_REGEX = re.compile(r"^[a-z0-9_]{1,23}$")
SAFE_BASENAME_REGEX = re.compile(r"^[A-Za-z0-9._-]+$")
SO_BASENAME_REGEX = re.compile(r"^[A-Za-z0-9._-]+\.so$")
DEFAULT_FORBID_PERMISSIONS = (
    "android.permission.QUERY_ALL_PACKAGES",
)

SUPPORTED_SCHEMA_VERSION = 1


@dataclass
class QttsInfo:
    path: Path
    size_bytes: int
    version: int
    flags: int
    model_fp: str
    has_encoder: bool
    model_arch: str
    model_id: str


@dataclass
class CheckItem:
    id: str
    status: str  # "ok" | "warn" | "fail"
    summary: str
    detail: Dict[str, Any] = field(default_factory=dict)
    fix: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "id": self.id,
            "status": self.status,
            "summary": self.summary,
        }
        if self.detail:
            d["detail"] = self.detail
        if self.fix:
            d["fix"] = self.fix
        return d


@dataclass
class RuntimeLibDiscovery:
    required_present: List[str]
    required_missing: List[str]
    optional_present: List[str]
    optional_missing: List[str]
    detected_hexagon_arches: List[str]
    incomplete_arch_pairs: List[str]
    staged_libs: List[str]


@dataclass
class ResolvedPlan:
    profile_path: Path
    local_config_path: Optional[Path]
    profile_id: str
    profile_name: str
    description: str
    mode: str
    package_name: str
    version_tag: str
    build_name: str
    build_number: int
    artifact_name: str
    release_naming: bool
    release_slug: str
    out_dir: Path
    out_apk: Path
    voice_backend: str
    android_api: int
    model_qtts: Optional[Path]
    model_asset_name: str
    voices_dir: Optional[Path]
    require_voice_cloning: bool
    slim_npu: bool
    quantize_embed_q8: bool
    accel_backend: str
    target_tag: str
    hexagon_arch: str
    is_universal_core: bool
    graph_dirs: List[Path]
    subgraphs: List[str]
    runtime_libs_dir: Optional[Path]
    required_runtime_libs: List[str]
    optional_arch_runtime_libs: List[str]
    plugin_mode: str
    prebuilt_plugin_so: Optional[Path]
    ort_aar_version: str
    opt_mode: str
    max_ir_version: int
    require_release_keystore: bool
    require_16kb_align: bool
    forbid_permissions: List[str]
    # Toolchains
    android_sdk: Optional[Path]
    android_ndk: Optional[Path]
    flutter_cmd: Optional[Path]
    java_home: Optional[Path]
    cargo_target_dir: Path
    cargo_build_jobs: int
    ort_headers_dir: Optional[Path]
    python_onnx: Optional[Path]
    # Execution options
    adb_serial: str
    auto_cap_ir: bool
    fetch_ort_headers: bool
    allow_debug_sign: bool
    skip_native: bool
    push: bool
    allow_downgrade: bool
    keep_gradle_apk: bool
    recipe: Optional[str] = None
    quantization_plan: Optional[Dict[str, Any]] = None
    bbpack_signing_key: Optional[Path] = None
    min_app_version_code: int = 0
    model_id: str = ""
    litert_headers_dir: Optional[Path] = None
    litert_version: str = "2.5.0"
    with_litert_sdk: Optional[Path] = None


# Optional compatibility shim module (set by `scripts/build-apk.py`) so tests that
# monkeypatch attributes (`REPO_ROOT`, `PROFILES_DIR`, `_run`) on the loaded script
# module affect package internals without silent no-ops.
_compat_module: Any = None


def set_compat_module(mod: Any) -> None:
    global _compat_module
    _compat_module = mod


def _repo_root() -> Path:
    if _compat_module is not None and hasattr(_compat_module, "REPO_ROOT"):
        return _compat_module.REPO_ROOT
    return REPO_ROOT


def core_native_symbols_dir(repo_root: Optional[Path] = None) -> Path:
    """Return the canonical core native `.debug` symbol directory (outside `jniLibs/`)."""
    base = _repo_root() if repo_root is None else repo_root
    return base / "app" / "android" / "app" / "src" / "main" / "symbols" / "arm64-v8a"


def _profiles_dir() -> Path:
    if _compat_module is not None and hasattr(_compat_module, "PROFILES_DIR"):
        return _compat_module.PROFILES_DIR
    return PROFILES_DIR


def _call_run(
    cmd: Sequence[str],
    *,
    cwd: Optional[Path] = None,
    env: Optional[Dict[str, str]] = None,
    label: str = "",
) -> None:
    fn = _run
    if _compat_module is not None and hasattr(_compat_module, "_run"):
        fn = _compat_module._run
    fn(cmd, cwd=cwd if cwd is not None else _repo_root(), env=env, label=label)

def _resolve_path(raw: Optional[str], base: Optional[Path] = None) -> Optional[Path]:
    if not raw or not str(raw).strip():
        return None
    effective_base = _repo_root() if base is None else base
    p = Path(os.path.expanduser(str(raw).strip()))
    if not p.is_absolute():
        p = (effective_base / p).resolve()
    return p


def _resolve_lexical_path(raw: Optional[str], base: Optional[Path] = None) -> Optional[Path]:
    """Join relative paths against `base` lexically WITHOUT `.resolve()` so symlinks remain visible to `lstat`."""
    if not raw or not str(raw).strip():
        return None
    effective_base = _repo_root() if base is None else base
    p = Path(os.path.expanduser(str(raw).strip()))
    if not p.is_absolute():
        return Path(os.path.normpath(str(effective_base / p)))
    return Path(os.path.normpath(str(p)))


def _assert_no_symlink_in_path(
    path: Optional[Path],
    *,
    stop_at: Optional[Path] = None,
    label: str = "path",
    redact_path: bool = False,
) -> None:
    """Reject a symlink at `path` itself OR at ANY ancestor component (both inside `stop_at` and for external paths)."""
    _fs_assert_no_symlink_ancestors(
        path,
        boundary=stop_at,
        allow_missing=True,
        label=label,
        redact_path=redact_path,
        error_cls=ValueError,
    )


def inspect_qtts_header(path: Path) -> QttsInfo:
    """Zero-copy header + JSON metadata reader for QTTS0001 files (stdlib only, CRC32-verified)."""
    _assert_direct_regular_file(path)
    info = _read_qtts_header(path, verify_crc=True, error_cls=ValueError)
    meta = info["metadata"]
    flags = info["flags"]
    return QttsInfo(
        path=path,
        size_bytes=info["file_size"],
        version=info["version"],
        flags=flags,
        model_fp=info["model_fp_hex"],
        has_encoder=not bool(flags & QTTS_FLAG_ENCODER_STRIPPED),
        model_arch=str(meta.get("model_arch", "")),
        model_id=str(meta.get("model_id", "")),
    )


def validate_safe_basename(name: str, *, label: str = "filename") -> str:
    """Reject path separators, `..`, NUL, control characters, and unsafe filenames."""
    if (
        not name
        or name in (".", "..")
        or ".." in name
        or "/" in name
        or "\\" in name
        or "\x00" in name
        or not SAFE_BASENAME_REGEX.fullmatch(name)
    ):
        raise ValueError(f"Invalid {label}: {name!r}")
    return name


def validate_so_basename(name: str) -> str:
    """Validate a shared library basename (`*.so`, zero path separators or traversal)."""
    validate_safe_basename(name, label="shared library name")
    if not SO_BASENAME_REGEX.fullmatch(name):
        raise ValueError(f"Shared library name must end with '.so': {name!r}")
    return name


def _check_unique_so_list(libs: Sequence[Any], *, label: str) -> List[str]:
    seen: set[str] = set()
    out: List[str] = []
    for raw_lib in libs:
        lib = validate_so_basename(str(raw_lib))
        if lib in seen:
            raise ValueError(f"Duplicate shared library {lib!r} in {label}")
        seen.add(lib)
        out.append(lib)
    return out


def validate_accel_backend_id(backend: str) -> str:
    """Validate accelerator backend ID (`none` or strict `^[a-z0-9_]{1,23}$` matching Kotlin)."""
    cleaned = backend.strip()
    if cleaned == "none":
        return "none"
    if not BACKEND_ID_REGEX.fullmatch(cleaned):
        raise ValueError(
            f"Invalid accel backend ID {backend!r}: must be 'none' or match ^[a-z0-9_]{{1,23}}$"
        )
    return cleaned


def _assert_non_symlink_dir(path: Path) -> None:
    try:
        st = os.lstat(path)
    except OSError as exc:
        raise FileNotFoundError(f"Directory not found: {path}") from exc
    if stat.S_ISLNK(st.st_mode):
        raise ValueError(f"Refusing symlink directory: {path}")
    if not stat.S_ISDIR(st.st_mode):
        raise NotADirectoryError(f"Expected regular directory: {path}")


def _assert_direct_regular_file(path: Path) -> None:
    _fs_assert_regular_file_no_symlink(
        path,
        check_ancestors=False,
        error_cls=ValueError,
        missing_error_cls=FileNotFoundError,
    )


def _iter_direct_regular_files(directory: Path, *, suffix: Optional[str] = None) -> List[Path]:
    """List direct regular files in `directory`, explicitly rejecting any symlink directory or entry."""
    _assert_non_symlink_dir(directory)
    out: List[Path] = []
    for item in sorted(directory.iterdir()):
        st = os.lstat(item)
        if stat.S_ISLNK(st.st_mode):
            raise ValueError(f"Refusing symlink entry inside {directory}: {item.name}")
        if not stat.S_ISREG(st.st_mode):
            continue
        if suffix is not None and not item.name.endswith(suffix):
            continue
        out.append(item)
    return out


BUILTIN_VOICE_ANCHOR_FILES: Tuple[str, ...] = ("voxcpm_default.wav",)


def _collect_builtin_voice_anchors(voices_dir: Path) -> List[Path]:
    """Collect only explicitly allowlisted built-in anchor WAVs (never sweep arbitrary or custom_*.wav)."""
    _assert_non_symlink_dir(voices_dir)
    out: List[Path] = []
    for name in BUILTIN_VOICE_ANCHOR_FILES:
        item = voices_dir / name
        try:
            os.lstat(item)
        except FileNotFoundError:
            continue
        _assert_direct_regular_file(item)
        out.append(item)
    return out


def _copy_file_exclusive_nofollow(src: Path, dst: Path) -> None:
    """Copy a direct regular file `src` to `dst` using `O_CREAT | O_EXCL | O_NOFOLLOW`.

    Guarantees that any pre-existing regular file or symlink (including a broken symlink) at `dst`
    causes an immediate `FileExistsError` without modifying, following, or deleting the target.
    """
    _assert_direct_regular_file(src)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(str(dst), flags, 0o644)
    try:
        with os.fdopen(fd, "wb") as out_f:
            fd = -1
            with src.open("rb") as in_f:
                shutil.copyfileobj(in_f, out_f, 1024 * 1024)
    except Exception:
        if fd >= 0:
            os.close(fd)
        dst.unlink(missing_ok=True)
        raise


def _link_or_copy(src: Path, dst: Path) -> None:
    _assert_direct_regular_file(src)
    if dst.exists() or dst.is_symlink():
        raise FileExistsError(f"Refusing to overwrite existing staged file: {dst}")
    try:
        os.link(src, dst)
    except OSError:
        _copy_file_exclusive_nofollow(src, dst)


def _run(cmd: Sequence[str], *, cwd: Optional[Path] = None, env: Optional[Dict[str, str]] = None, label: str = "") -> None:
    if cwd is None:
        cwd = _repo_root()
    if label:
        print(f"==> {label}", flush=True)
    subprocess.run(list(cmd), cwd=str(cwd), env=env, check=True)



from .toolchains import (  # noqa: E402
    _expected_keystore_sha256,
    _find_android_jar,
    _find_build_tools,
    _read_key_properties,
    _resolve_flutter_cmd,
    _resolve_java_home,
    discover_runtime_libs,
    list_online_adb_devices,
    query_installed_version_code,
    resolve_adb_serial,
)
from .profiles import (  # noqa: E402
    _deep_merge_dicts,
    _default_qnn_runtime_libs,
    _default_universal_optional_arch_libs,
    _load_profile_with_extends,
    _load_soc_registry_hexagon_arches,
    _load_toml,
    _parse_hexagon_arch_num,
    _resolve_qnn_soc_fields,
    _validate_profile_stem,
    list_profiles,
    plan_to_dict,
    resolve_bbpack_target_arch,
    resolve_plan,
    sanitize_bbpack_id,
    sanitize_release_slug,
    sanitize_release_version,
)
from .doctor import (  # noqa: E402
    _import_compile_htp_offline,
    _verify_recipe_inputs,
    emit_litert_bundle_manifest,
    find_litert_subgraph_artifacts,
    find_subgraph_artifacts,
    run_doctor,
)
from .builders import (  # noqa: E402
    _fetch_ort_headers,
    _verify_apk_release_gates,
    audit_core_apk_zip,
    build_bbpack_archive,
    execute_build,
    stage_jni_libraries,
)
from .cli import main, parse_args  # noqa: E402
