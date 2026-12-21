"""Android SDK/NDK/Flutter/JDK/QNN runtime lib/ADB discovery helpers."""

from __future__ import annotations

import os
import re
import shutil
import stat
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from . import (
    COMMON_QNN_RUNTIME_LIBS,
    HOST_PACKAGE_NAME,
    QNN_ARCH_LIB_REGEX,
    RuntimeLibDiscovery,
    _assert_direct_regular_file,
    _assert_no_symlink_in_path,
    _assert_non_symlink_dir,
    _check_unique_so_list,
    _iter_direct_regular_files,
    _repo_root,
    validate_so_basename,
)

def discover_runtime_libs(
    runtime_libs_dir: Path,
    required_runtime_libs: Sequence[str],
    optional_arch_runtime_libs: Sequence[str] = (),
    *,
    stop_at: Optional[Path] = None,
) -> RuntimeLibDiscovery:
    """Safely discover required and optional multi-arch runtime `.so` files in `runtime_libs_dir`.

    Enforces no-follow symlink checks on `runtime_libs_dir` and every candidate `.so` file,
    validates basenames, and ensures any configured Stub+Skel Hexagon arch pair is complete
    (rejecting half-pairs such as Stub without Skel).
    """
    _assert_no_symlink_in_path(runtime_libs_dir, stop_at=stop_at, label="runtime_libs_dir")
    _assert_non_symlink_dir(runtime_libs_dir)

    required_list = _check_unique_so_list(required_runtime_libs, label="required_runtime_libs")
    optional_list = _check_unique_so_list(optional_arch_runtime_libs, label="optional_arch_runtime_libs")
    overlap = [lib for lib in optional_list if lib in required_list]
    if overlap:
        raise ValueError(f"Duplicate library(s) across required and optional runtime libs: {overlap}")

    def _probe(lib_name: str) -> bool:
        p = runtime_libs_dir / lib_name
        try:
            st = os.lstat(p)
        except FileNotFoundError:
            return False
        if stat.S_ISLNK(st.st_mode):
            raise ValueError(f"Refusing symlink runtime library: {p}")
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"Expected regular file (not dir/fifo/device): {p}")
        return True

    required_present: List[str] = []
    required_missing: List[str] = []
    for lib in required_list:
        if _probe(lib):
            required_present.append(lib)
        else:
            required_missing.append(lib)

    optional_present: List[str] = []
    optional_missing: List[str] = []
    for lib in optional_list:
        if _probe(lib):
            optional_present.append(lib)
        else:
            optional_missing.append(lib)

    configured_roles: Dict[int, set[str]] = {}
    for lib in (*required_list, *optional_list):
        m = QNN_ARCH_LIB_REGEX.fullmatch(lib)
        if m:
            configured_roles.setdefault(int(m.group(1)), set()).add(m.group(2))

    present_roles: Dict[int, set[str]] = {}
    for lib in (*required_present, *optional_present):
        m = QNN_ARCH_LIB_REGEX.fullmatch(lib)
        if m:
            present_roles.setdefault(int(m.group(1)), set()).add(m.group(2))

    detected_arches: List[str] = []
    incomplete_pairs: List[str] = []
    for arch_num in sorted(present_roles):
        roles = present_roles[arch_num]
        if roles == {"Stub", "Skel"}:
            detected_arches.append(f"v{arch_num}")
        elif configured_roles.get(arch_num) == {"Stub", "Skel"}:
            missing_role = "Skel" if "Stub" in roles else "Stub"
            incomplete_pairs.append(f"v{arch_num} (missing libQnnHtpV{arch_num}{missing_role}.so)")

    return RuntimeLibDiscovery(
        required_present=required_present,
        required_missing=required_missing,
        optional_present=optional_present,
        optional_missing=optional_missing,
        detected_hexagon_arches=detected_arches,
        incomplete_arch_pairs=incomplete_pairs,
        staged_libs=[*required_present, *optional_present],
    )


def _find_android_jar(android_sdk: Optional[Path], preferred_api: int = 35) -> Optional[Path]:
    if not android_sdk:
        return None
    platforms_root = android_sdk / "platforms"
    if not platforms_root.is_dir():
        return None
    preferred = platforms_root / f"android-{preferred_api}" / "android.jar"
    if preferred.is_file():
        return preferred
    candidates: List[Tuple[int, Path]] = []
    for d in platforms_root.iterdir():
        jar = d / "android.jar"
        if d.is_dir() and jar.is_file():
            m = re.search(r"(\d+)", d.name)
            api = int(m.group(1)) if m else 0
            candidates.append((api, jar))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0])
    return candidates[-1][1]


def _find_build_tools(android_sdk: Optional[Path]) -> Optional[Path]:
    if not android_sdk:
        return None
    bt_root = android_sdk / "build-tools"
    if not bt_root.is_dir():
        return None
    dirs = [d for d in bt_root.iterdir() if d.is_dir()]
    if not dirs:
        return None

    def _ver_key(p: Path) -> Tuple[int, ...]:
        nums = [int(x) for x in re.findall(r"\d+", p.name)]
        return tuple(nums) if nums else (0,)

    return sorted(dirs, key=_ver_key)[-1]


def _resolve_flutter_cmd(flutter_override: Optional[str]) -> Optional[Path]:
    candidates: List[str] = []
    if flutter_override:
        candidates.append(flutter_override)
    env_fb = os.environ.get("FLUTTER_BIN", "")
    if env_fb:
        candidates.append(env_fb)
    for raw in candidates:
        p = Path(os.path.expanduser(raw))
        if p.is_dir():
            p = p / "flutter"
        if p.is_file() and os.access(p, os.X_OK):
            return p
    found = shutil.which("flutter")
    return Path(found) if found else None


def _resolve_java_home(java_override: Optional[str]) -> Optional[Path]:
    for raw in (java_override, os.environ.get("JAVA_HOME")):
        if raw:
            p = Path(os.path.expanduser(raw))
            if (p / "bin" / "java").is_file():
                return p
    javac = shutil.which("java")
    if javac:
        return Path(javac).resolve().parent.parent
    return None


def _read_key_properties(key_props: Path) -> Dict[str, str]:
    props: Dict[str, str] = {}
    for line in key_props.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, v = s.split("=", 1)
        props[k.strip()] = v.strip()
    return props


def _expected_keystore_sha256(key_props: Path, java_home: Optional[Path]) -> Optional[str]:
    props = _read_key_properties(key_props)
    store_file = props.get("storeFile", "")
    store_pass = props.get("storePassword", "")
    key_alias = props.get("keyAlias", "")
    if not store_file or not store_pass or not key_alias:
        return None
    sf = Path(store_file)
    if not sf.is_absolute():
        sf = key_props.parent / sf
    if not sf.is_file():
        return None
    keytool = (java_home / "bin" / "keytool") if java_home and (java_home / "bin" / "keytool").is_file() else Path(shutil.which("keytool") or "")
    if not keytool or not keytool.is_file():
        return None
    env = os.environ.copy()
    env["KEYTOOL_STOREPASS"] = store_pass
    res = subprocess.run(
        [str(keytool), "-list", "-v", "-keystore", str(sf), "-alias", key_alias, "-storepass:env", "KEYTOOL_STOREPASS"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    if res.returncode != 0:
        return None
    for line in res.stdout.splitlines():
        if "SHA256:" in line:
            digest = line.split("SHA256:", 1)[1].strip().replace(":", "").lower()
            if re.fullmatch(r"[0-9a-f]{64}", digest):
                return digest
    return None


def list_online_adb_devices() -> List[Dict[str, str]]:
    adb = shutil.which("adb")
    if not adb:
        return []
    res = subprocess.run([adb, "devices", "-l"], capture_output=True, text=True, check=False)
    if res.returncode != 0:
        return []
    devices: List[Dict[str, str]] = []
    for line in res.stdout.splitlines()[1:]:
        parts = line.strip().split()
        if len(parts) >= 2 and parts[1] == "device":
            serial = parts[0]
            meta = {"serial": serial}
            for tok in parts[2:]:
                if ":" in tok:
                    k, v = tok.split(":", 1)
                    meta[k] = v
            devices.append(meta)
    return devices


def resolve_adb_serial(requested_serial: str, online_devices: Sequence[Dict[str, str]]) -> Tuple[Optional[str], Optional[str]]:
    """Return `(serial, error_message)`. Never guesses when >= 2 devices are attached."""
    if requested_serial:
        for d in online_devices:
            if d["serial"] == requested_serial:
                return requested_serial, None
        avail = ", ".join(f"{d['serial']} ({d.get('model', '?')})" for d in online_devices) or "(none)"
        return None, f"Requested ADB device '{requested_serial}' is not online. Online devices: {avail}"
    if len(online_devices) == 1:
        return online_devices[0]["serial"], None
    if len(online_devices) == 0:
        return None, "No online ADB devices detected. Connect phone or check `adb devices`."
    avail = ", ".join(f"{d['serial']} ({d.get('model', '?')})" for d in online_devices)
    return None, (
        f"Multiple ADB devices are online ({avail}). "
        f"Refusing to guess — pass `--device <serial>` or set `[device].adb_serial` in `build/local.toml`."
    )


def query_installed_version_code(serial: str, package_name: str = HOST_PACKAGE_NAME) -> Optional[int]:
    adb = shutil.which("adb")
    if not adb:
        return None
    res = subprocess.run(
        [adb, "-s", serial, "shell", "dumpsys", "package", package_name],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        return None
    m = re.search(r"versionCode=(\d+)", res.stdout)
    return int(m.group(1)) if m else None

