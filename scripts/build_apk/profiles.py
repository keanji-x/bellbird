"""TOML profile loading, inheritance, SoC/QNN lib derivation, and `resolve_plan`."""

from __future__ import annotations

import argparse
import os
import re
import sys
import tomllib
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import (
    BUILD_MODES,
    COMMON_QNN_RUNTIME_LIBS,
    DEFAULT_FORBID_PERMISSIONS,
    DEFAULT_LOCAL_CONFIG,
    DEFAULT_PROFILE_ID,
    HEXAGON_ARCH_REGEX,
    HOST_PACKAGE_NAME,
    MAX_PROFILE_EXTENDS_DEPTH,
    PROFILE_STEM_REGEX,
    QNN_ARCH_LIB_REGEX,
    ResolvedPlan,
    SOC_REGISTRY_PATH,
    SUPPORTED_SCHEMA_VERSION,
    UNIVERSAL_HEXAGON_ARCH,
    UNIVERSAL_QNN_TARGET_TAG,
    _assert_direct_regular_file,
    _assert_no_symlink_in_path,
    _assert_non_symlink_dir,
    _check_unique_so_list,
    _profiles_dir,
    _repo_root,
    _resolve_lexical_path,
    _resolve_path,
    layout,
    model_recipe,
    qnn_targets,
    release_catalog,
    validate_accel_backend_id,
    validate_safe_basename,
    validate_so_basename,
)
from .toolchains import _resolve_flutter_cmd, _resolve_java_home

def _load_toml(path: Path) -> Dict[str, Any]:
    with path.open("rb") as f:
        return tomllib.load(f)


def _deep_merge_dicts(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Deep-merge TOML tables: child overrides parent keys; lists replace parent lists."""
    merged: Dict[str, Any] = {}
    for k, v in base.items():
        if isinstance(v, dict):
            merged[k] = _deep_merge_dicts(v, {})
        elif isinstance(v, list):
            merged[k] = list(v)
        else:
            merged[k] = v
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = _deep_merge_dicts(merged[k], v)
        elif isinstance(v, dict):
            merged[k] = _deep_merge_dicts(v, {})
        elif isinstance(v, list):
            merged[k] = list(v)
        else:
            merged[k] = v
    return merged


def _validate_profile_stem(stem: str, *, label: str = "profile") -> str:
    if (
        not isinstance(stem, str)
        or not stem
        or "/" in stem
        or "\\" in stem
        or ".." in stem
        or "\x00" in stem
        or not PROFILE_STEM_REGEX.fullmatch(stem)
    ):
        raise ValueError(
            f"Invalid {label} name {stem!r}: must be a single stem matching ^[A-Za-z0-9_-]+$"
        )
    return stem


def _load_profile_with_extends(
    profile_path: Path,
    *,
    profiles_dir: Optional[Path] = None,
    _seen: Optional[Tuple[Path, ...]] = None,
    _depth: int = 0,
) -> Dict[str, Any]:
    """Safely load a profile TOML with recursive `extends` inheritance strictly inside `profiles_dir`."""
    if _depth > MAX_PROFILE_EXTENDS_DEPTH:
        raise ValueError(
            f"Profile extends depth exceeds maximum ({MAX_PROFILE_EXTENDS_DEPTH}) at {profile_path}"
        )
    effective_profiles_dir = _profiles_dir() if profiles_dir is None else profiles_dir
    _assert_no_symlink_in_path(profile_path, stop_at=_repo_root(), label="profile")
    _assert_direct_regular_file(profile_path)
    resolved = profile_path.resolve()
    seen = () if _seen is None else _seen
    if resolved in seen:
        chain = " -> ".join(p.name for p in (*seen, resolved))
        raise ValueError(f"Profile inheritance cycle detected: {chain}")

    raw = _load_toml(profile_path)
    if "extends" not in raw:
        return raw

    extends_raw = raw.get("extends")
    if not isinstance(extends_raw, str):
        raise ValueError(f"Profile 'extends' must be a string stem in {profile_path}")
    parent_stem = _validate_profile_stem(extends_raw.strip(), label="extends profile")
    _assert_no_symlink_in_path(effective_profiles_dir, stop_at=_repo_root(), label="profiles dir")
    _assert_non_symlink_dir(effective_profiles_dir)
    parent_path = effective_profiles_dir / f"{parent_stem}.toml"
    _assert_no_symlink_in_path(parent_path, stop_at=_repo_root(), label="extends profile")
    if not parent_path.exists():
        raise FileNotFoundError(
            f"Parent profile '{parent_stem}' referenced by {profile_path.name} not found at {parent_path}"
        )
    if parent_path.resolve().parent != effective_profiles_dir.resolve():
        raise ValueError(f"Parent profile '{parent_stem}' escapes {effective_profiles_dir}")

    parent_cfg = _load_profile_with_extends(
        parent_path,
        profiles_dir=effective_profiles_dir,
        _seen=(*seen, resolved),
        _depth=_depth + 1,
    )
    child_cfg = {k: v for k, v in raw.items() if k != "extends"}
    return _deep_merge_dicts(parent_cfg, child_cfg)


def _load_soc_registry_hexagon_arches(
    registry_path: Optional[Path] = None,
) -> Dict[int, Dict[str, Any]]:
    """Parse `[[hexagon_arch]]` entries from `crates/voice-hal/soc_registry.toml`."""
    path = registry_path if registry_path is not None else SOC_REGISTRY_PATH
    _assert_direct_regular_file(path)
    targets = (
        qnn_targets.HEXAGON_TARGETS
        if registry_path is None and path == qnn_targets.SOC_REGISTRY_PATH
        else qnn_targets.load_hexagon_targets(path)
    )
    return {
        int(target.htp_arch): {
            "arch": int(target.htp_arch),
            "target_tag": target.target_tag,
            "native_w4a16": target.native_w4a16,
            "preferred_weight_bits": target.preferred_weight_bits,
            "default_qnn_soc_model": int(target.soc_model),
        }
        for target in targets.values()
    }


def _parse_hexagon_arch_num(raw: str) -> int:
    m = HEXAGON_ARCH_REGEX.fullmatch(raw.strip())
    if not m:
        raise ValueError(f"Invalid hexagon_arch {raw!r}: expected e.g. 'v69', 'v75', 'v79', 'v81', 'v85'")
    return int(m.group(1))


def _default_qnn_runtime_libs(arch_num: int) -> List[str]:
    return [
        "libonnxruntime.so",
        "libQnnHtp.so",
        f"libQnnHtpV{arch_num}Skel.so",
        f"libQnnHtpV{arch_num}Stub.so",
        "libQnnSystem.so",
    ]


def _default_universal_optional_arch_libs(
    arches: Dict[int, Dict[str, Any]],
    *,
    excluded: Sequence[str] = (),
) -> List[str]:
    excluded_set = set(excluded)
    out: List[str] = []
    for arch_num in sorted(arches):
        for role in ("Stub", "Skel"):
            lib = f"libQnnHtpV{arch_num}{role}.so"
            if lib not in excluded_set:
                out.append(lib)
    return out


def _resolve_qnn_soc_fields(
    accel: Dict[str, Any],
    *,
    registry_path: Optional[Path] = None,
) -> Tuple[str, List[str], List[str], Dict[str, Any], str]:
    """Validate & auto-derive QNN `target_tag`, `required_runtime_libs`, and `optional_arch_runtime_libs` from `soc_registry.toml`."""
    hexagon_arch = str(accel.get("hexagon_arch", "")).strip()
    explicit_tag = str(accel.get("target_tag", "")).strip()
    has_explicit_libs = "required_runtime_libs" in accel
    explicit_libs = _check_unique_so_list(
        accel.get("required_runtime_libs", []),
        label="accel.required_runtime_libs",
    )
    has_explicit_optional = "optional_arch_runtime_libs" in accel
    explicit_optional = _check_unique_so_list(
        accel.get("optional_arch_runtime_libs", []),
        label="accel.optional_arch_runtime_libs",
    )

    if not hexagon_arch:
        raise ValueError(
            "accel.backend='qnn' requires a registered accel.hexagon_arch "
            "(e.g. 'v69', 'v75', 'v79', 'v81', 'v85', or 'universal') from crates/voice-hal/soc_registry.toml"
        )

    arches = _load_soc_registry_hexagon_arches(registry_path)
    known = ", ".join(f"v{k}" for k in sorted(arches))

    if hexagon_arch.lower() == UNIVERSAL_HEXAGON_ARCH:
        if explicit_tag and explicit_tag != UNIVERSAL_QNN_TARGET_TAG:
            raise ValueError(
                f"Conflicting accel.target_tag={explicit_tag!r} for hexagon_arch='universal' "
                f"(expected {UNIVERSAL_QNN_TARGET_TAG!r})"
            )
        target_tag = explicit_tag or UNIVERSAL_QNN_TARGET_TAG
        if has_explicit_libs:
            missing_common = [lib for lib in COMMON_QNN_RUNTIME_LIBS if lib not in explicit_libs]
            if missing_common:
                raise ValueError(
                    "accel.required_runtime_libs for hexagon_arch='universal' is missing "
                    f"baseline common QNN runtime library(s): {missing_common}"
                )
            for lib in explicit_libs:
                m = QNN_ARCH_LIB_REGEX.fullmatch(lib)
                if m and int(m.group(1)) not in arches:
                    raise ValueError(
                        f"accel.required_runtime_libs contains unregistered Hexagon arch library {lib!r} "
                        f"(known: {known})"
                    )
            runtime_libs = explicit_libs
        else:
            runtime_libs = list(COMMON_QNN_RUNTIME_LIBS)

        if has_explicit_optional:
            overlap = [lib for lib in explicit_optional if lib in runtime_libs]
            if overlap:
                raise ValueError(
                    f"Library(s) {overlap} cannot appear in both accel.required_runtime_libs "
                    "and accel.optional_arch_runtime_libs"
                )
            roles_by_arch: Dict[int, set[str]] = {}
            for lib in explicit_optional:
                m = QNN_ARCH_LIB_REGEX.fullmatch(lib)
                if not m:
                    raise ValueError(
                        f"accel.optional_arch_runtime_libs entry {lib!r} must match "
                        "libQnnHtpV<N>Stub.so or libQnnHtpV<N>Skel.so"
                    )
                arch_num = int(m.group(1))
                if arch_num not in arches:
                    raise ValueError(
                        f"accel.optional_arch_runtime_libs contains unregistered Hexagon arch library {lib!r} "
                        f"(known: {known})"
                    )
                roles_by_arch.setdefault(arch_num, set()).add(m.group(2))
            for lib in runtime_libs:
                m = QNN_ARCH_LIB_REGEX.fullmatch(lib)
                if m:
                    roles_by_arch.setdefault(int(m.group(1)), set()).add(m.group(2))
            unpaired = [
                f"v{a} (only {sorted(roles)})"
                for a, roles in sorted(roles_by_arch.items())
                if roles != {"Stub", "Skel"}
            ]
            if unpaired:
                raise ValueError(
                    "accel.optional_arch_runtime_libs must declare complete Stub+Skel pairs for every "
                    f"Hexagon arch; unpaired: {unpaired}"
                )
            optional_libs = explicit_optional
        else:
            optional_libs = _default_universal_optional_arch_libs(arches, excluded=runtime_libs)

        has_any_arch_lib = any(
            QNN_ARCH_LIB_REGEX.fullmatch(lib) for lib in (*runtime_libs, *optional_libs)
        )
        if not has_any_arch_lib:
            raise ValueError(
                "hexagon_arch='universal' requires at least one registered Hexagon Stub+Skel arch pair "
                "in accel.optional_arch_runtime_libs or accel.required_runtime_libs"
            )

        universal_info: Dict[str, Any] = {
            "universal": True,
            "arches": sorted(arches.keys()),
            "target_tag": target_tag,
            "native_w4a16": False,
        }
        return target_tag, runtime_libs, optional_libs, universal_info, UNIVERSAL_HEXAGON_ARCH

    arch_num = _parse_hexagon_arch_num(hexagon_arch)
    arch_info = arches.get(arch_num)
    if arch_info is None:
        raise ValueError(
            f"Unknown hexagon_arch {hexagon_arch!r}: not registered in crates/voice-hal/soc_registry.toml (known: {known})"
        )
    derived_tag = str(arch_info["target_tag"])
    if explicit_tag and explicit_tag != derived_tag:
        raise ValueError(
            f"Conflicting accel.target_tag={explicit_tag!r} for hexagon_arch={hexagon_arch!r} "
            f"(soc_registry.toml specifies {derived_tag!r})"
        )
    target_tag = explicit_tag or derived_tag
    baseline_libs = _default_qnn_runtime_libs(arch_num)
    if has_explicit_libs:
        wrong_arch_libs = []
        for lib in explicit_libs:
            m = QNN_ARCH_LIB_REGEX.fullmatch(lib)
            if m and int(m.group(1)) != arch_num:
                wrong_arch_libs.append(lib)
        if wrong_arch_libs:
            raise ValueError(
                f"accel.required_runtime_libs contains wrong-generation QNN library(s) "
                f"{wrong_arch_libs} for hexagon_arch='v{arch_num}'"
            )
        missing_libs = [lib for lib in baseline_libs if lib not in explicit_libs]
        if missing_libs:
            raise ValueError(
                f"accel.required_runtime_libs for hexagon_arch='v{arch_num}' is missing "
                f"baseline QNN runtime library(s): {missing_libs}"
            )
        runtime_libs = explicit_libs
    else:
        runtime_libs = baseline_libs

    if has_explicit_optional and explicit_optional:
        raise ValueError(
            f"accel.optional_arch_runtime_libs is only supported with hexagon_arch='universal' "
            f"(profile has hexagon_arch='v{arch_num}')"
        )

    return target_tag, runtime_libs, [], arch_info, f"v{arch_num}"


def list_profiles(profiles_dir: Optional[Path] = None) -> List[Dict[str, Any]]:
    effective_dir = _profiles_dir() if profiles_dir is None else profiles_dir
    _assert_no_symlink_in_path(effective_dir, stop_at=_repo_root(), label="profiles dir")
    if not effective_dir.is_dir():
        return []
    out: List[Dict[str, Any]] = []
    for p in sorted(effective_dir.glob("*.toml")):
        if p.stem.startswith("_"):
            continue
        try:
            data = _load_profile_with_extends(p, profiles_dir=effective_dir)
            prof = data.get("profile", {})
            accel = data.get("accel", {})
            backend = str(accel.get("backend", "none"))
            if backend == "qnn":
                target_tag, _, _, _, _ = _resolve_qnn_soc_fields(accel)
            else:
                target_tag = str(accel.get("target_tag", ""))
            out.append(
                {
                    "id": str(prof.get("id", p.stem)),
                    "name": str(prof.get("name", p.stem)),
                    "description": str(prof.get("description", "")),
                    "backend": backend,
                    "target_tag": target_tag,
                    "default_mode": str(prof.get("default_mode", "all-in-one")),
                    "path": str(p.relative_to(_repo_root())) if p.is_relative_to(_repo_root()) else str(p),
                }
            )
        except Exception as exc:
            out.append({"id": p.stem, "name": p.stem, "error": str(exc), "path": str(p)})
    return out


def sanitize_bbpack_id(raw: str) -> str:
    """Convert a profile ID or slug into a safe `.bbpack` packId matching `^[a-z0-9][a-z0-9_-]{0,63}$`."""
    cleaned = re.sub(r"[^a-z0-9_-]+", "-", raw.strip().lower()).strip("-_")
    if not cleaned:
        cleaned = "default"
    if not cleaned[0].isalnum():
        cleaned = f"p-{cleaned}"
    cleaned = cleaned[:64].rstrip("-_") or "default"
    if cleaned.endswith(".qtts") or cleaned.endswith(".bbpack"):
        cleaned = cleaned.rsplit(".", 1)[0]
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", cleaned):
        raise ValueError(f"Unable to derive valid .bbpack packId from {raw!r}: {cleaned!r}")
    return cleaned


def sanitize_release_slug(raw: str) -> str:
    """Normalize a profile ID or slug into a safe lowercase hyphenated release token."""
    cleaned = re.sub(r"[^a-z0-9]+", "-", raw.strip().lower()).strip("-")
    if not cleaned:
        raise ValueError(f"Invalid empty release slug from {raw!r}")
    validate_safe_basename(cleaned, label="release slug")
    return cleaned


def sanitize_release_version(version_tag: str) -> str:
    """Normalize a SemVer version tag for lowercase hyphenated release artifact naming."""
    cleaned = version_tag.strip().lower()
    validate_safe_basename(cleaned, label="version tag")
    if not re.fullmatch(r"[a-z0-9][a-z0-9._-]*", cleaned):
        raise ValueError(f"Invalid version tag for release naming: {version_tag!r}")
    return cleaned


def resolve_plan(args: argparse.Namespace) -> ResolvedPlan:
    # 1. Locate profile TOML (defaults to Full-NPU v79 profile when omitted)
    if args.config:
        raw_profile_path = _resolve_lexical_path(args.config, base=Path.cwd())
        assert raw_profile_path is not None
        _assert_no_symlink_in_path(raw_profile_path, stop_at=_repo_root(), label="profile")
        profile_path = raw_profile_path.resolve()
        cfg = _load_profile_with_extends(profile_path, profiles_dir=_profiles_dir())
    else:
        prof_name = _validate_profile_stem(args.profile or DEFAULT_PROFILE_ID, label="profile")
        if prof_name.startswith("_"):
            avail = ", ".join(p["id"] for p in list_profiles())
            raise ValueError(
                f"Profile '{prof_name}' is an internal template and cannot be selected directly. "
                f"Available profiles: {avail or '(none)'}"
            )
        _assert_no_symlink_in_path(_profiles_dir(), stop_at=_repo_root(), label="profiles dir")
        cand = _profiles_dir() / f"{prof_name}.toml"
        _assert_no_symlink_in_path(cand, stop_at=_repo_root(), label="profile")
        if not cand.is_file():
            avail = ", ".join(p["id"] for p in list_profiles())
            raise FileNotFoundError(
                f"Profile '{prof_name}' not found at {cand}. Available profiles: {avail or '(none)'}"
            )
        profile_path = cand.resolve()
        cfg = _load_profile_with_extends(profile_path, profiles_dir=_profiles_dir())

    if cfg.get("schema_version") != SUPPORTED_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported profile schema_version={cfg.get('schema_version')!r} in {profile_path}"
        )

    # 2. Optional local overrides (`build/local.toml`)
    local_path: Optional[Path] = None
    local_cfg: Dict[str, Any] = {}
    if not args.no_local_config:
        cand_local = (
            Path(os.path.expanduser(args.local_config)).resolve()
            if args.local_config
            else DEFAULT_LOCAL_CONFIG
        )
        if cand_local.is_file():
            local_path = cand_local
            local_cfg = _load_toml(cand_local)
        elif args.local_config:
            raise FileNotFoundError(f"Explicit --local-config not found: {cand_local}")

    prof = cfg.get("profile", {})
    native = cfg.get("native", {})
    model = cfg.get("model", {})
    accel = cfg.get("accel", {})
    signing = cfg.get("signing", {})
    audit = cfg.get("audit", {})
    companion = cfg.get("companion", {})

    profile_id = str(prof.get("id", profile_path.stem))
    local_tc = local_cfg.get("toolchains", {})
    local_paths = local_cfg.get("paths", {})
    local_by_prof = local_paths.get("by_profile", {}).get(profile_id, {})
    local_dev = local_cfg.get("device", {})

    raw_mode = getattr(args, "mode", None)
    mode = str(raw_mode if raw_mode is not None else prof.get("default_mode", "all-in-one")).strip().lower()
    if mode not in BUILD_MODES:
        raise ValueError(f"Unsupported --mode {mode!r}; expected one of {BUILD_MODES}")

    version_tag = args.version or str(prof.get("default_version", "v1.0.0-beta.7"))
    validate_safe_basename(version_tag, label="version tag")
    derived_version_code = release_catalog.derive_version_code_from_tag(version_tag)
    if args.build_number is not None:
        build_number = int(args.build_number)
    elif derived_version_code is not None:
        build_number = derived_version_code
    else:
        build_number = int(prof.get("default_build_number", 1))
    if build_number <= 0:
        raise ValueError(f"--build-number must be >= 1 (got {build_number})")

    # Accel backend & SoC / multi-arch validation (resolved early so Universal Core rules apply to mode & naming)
    accel_backend = validate_accel_backend_id(str(accel.get("backend", "none")))
    if accel_backend == "qnn":
        (
            target_tag,
            required_runtime_libs,
            optional_arch_runtime_libs,
            qnn_arch_info,
            normalized_hexagon_arch,
        ) = _resolve_qnn_soc_fields(accel)
    else:
        target_tag = str(accel.get("target_tag", "")).strip()
        required_runtime_libs = _check_unique_so_list(
            accel.get("required_runtime_libs", []),
            label="accel.required_runtime_libs",
        )
        optional_arch_runtime_libs = _check_unique_so_list(
            accel.get("optional_arch_runtime_libs", []),
            label="accel.optional_arch_runtime_libs",
        )
        qnn_arch_info = None
        normalized_hexagon_arch = str(accel.get("hexagon_arch", "")).strip()

    is_universal_core = (
        accel_backend == "qnn" and normalized_hexagon_arch == UNIVERSAL_HEXAGON_ARCH
    )
    if is_universal_core and mode != "core":
        raise ValueError(
            f"Universal Core profile '{profile_id}' (hexagon_arch='universal') only supports --mode core "
            f"(got --mode '{mode}'). Use a target-specific profile (e.g. 'voxcpm2-npu-v79') for '{mode}' builds."
        )

    ver_clean = version_tag.lstrip("v")
    version_suffix = str(prof.get("version_suffix", profile_id)).strip()
    bundle_prosody = (
        bool(args.bundle_prosody)
        if args.bundle_prosody is not None
        else bool(companion.get("bundle_prosody", False))
    )
    if mode == "core":
        # Core App APK intentionally skips heavy prosody / model assets.
        bundle_prosody = False
    if bundle_prosody and "director" not in version_suffix.lower():
        version_suffix = f"{version_suffix}-director" if version_suffix else "director"

    release_naming = (
        bool(args.release_naming)
        if getattr(args, "release_naming", None) is not None
        else bool(prof.get("release_naming", False))
    )
    raw_vendor_slug = str(prof.get("release_vendor_slug", "")).strip()
    if not raw_vendor_slug and is_universal_core:
        raw_vendor_slug = "qcom"
    is_vendor_core = bool(raw_vendor_slug)

    cli_release_slug = getattr(args, "release_slug", None)
    if mode == "core" and is_vendor_core:
        raw_release_slug = cli_release_slug or raw_vendor_slug
    else:
        raw_release_slug = (
            cli_release_slug
            or str(prof.get("release_chip_slug", "")).strip()
            or str(prof.get("release_slug", "")).strip()
            or profile_id
        )
    release_slug = sanitize_release_slug(raw_release_slug)
    if bundle_prosody and "director" not in release_slug.split("-"):
        release_slug = f"{release_slug}-director"

    if mode == "core":
        core_suffix = f"{version_suffix}-core" if version_suffix else "core"
        build_name = f"{ver_clean}-{core_suffix}"
        if release_naming:
            ver_rel = sanitize_release_version(version_tag)
            if is_vendor_core:
                artifact_name = f"bellbird-{ver_rel}-{release_slug}-arm64.apk"
            else:
                artifact_name = f"bellbird-core-{ver_rel}-{release_slug}-arm64.apk"
        else:
            artifact_name = f"Bellbird-Core-{profile_id}-{version_tag}.apk"
        package_name = HOST_PACKAGE_NAME
        default_out_dir = _repo_root() / "dist" / "release" / f"{version_tag}-{profile_id}-core"
    elif mode == "bbpack":
        pack_suffix = f"{version_suffix}-pack" if version_suffix else "pack"
        build_name = f"{ver_clean}-{pack_suffix}"
        if release_naming:
            ver_rel = sanitize_release_version(version_tag)
            artifact_name = f"bellbird-model-{ver_rel}-{release_slug}.bbpack"
        else:
            artifact_name = f"Bellbird-ModelPack-{profile_id}-{version_tag}.bbpack"
        package_name = sanitize_bbpack_id(profile_id)
        default_out_dir = _repo_root() / "dist" / "release" / f"{version_tag}-{profile_id}-bbpack"
    else:
        build_name = f"{ver_clean}-{version_suffix}" if version_suffix else ver_clean
        if release_naming:
            ver_rel = sanitize_release_version(version_tag)
            artifact_name = f"bellbird-{ver_rel}-{release_slug}-arm64.apk"
        else:
            artifact_stem = str(prof.get("artifact_stem", profile_id)).strip()
            if bundle_prosody and "director" not in artifact_stem.lower():
                artifact_stem = f"{artifact_stem}-Director"
            artifact_name = f"Bellbird-{version_tag}-{artifact_stem}-arm64.apk"
        package_name = HOST_PACKAGE_NAME
        default_out_dir = _repo_root() / "dist" / "release" / f"{version_tag}-{profile_id}"

    # Model path: CLI > local by_profile > local global > profile default
    model_raw = args.model
    if model_raw is None:
        if "qtts" in local_by_prof:
            model_raw = local_by_prof["qtts"]
        elif model.get("qtts") and "qtts" in local_paths:
            model_raw = local_paths["qtts"]
        else:
            model_raw = model.get("qtts", "")
    model_qtts = _resolve_lexical_path(model_raw)
    _assert_no_symlink_in_path(model_qtts, stop_at=_repo_root(), label="model_qtts")
    model_asset_name = str(model.get("asset_name", "")).strip()
    if model_qtts and not model_asset_name:
        model_asset_name = model_qtts.name
    if model_asset_name:
        validate_safe_basename(model_asset_name, label="model asset name")
    voices_raw = (
        getattr(args, "voices_dir", None)
        or local_by_prof.get("voices_dir")
        or local_paths.get("voices_dir")
        or model.get("voices_dir", "")
    )
    voices_dir = _resolve_lexical_path(voices_raw)
    _assert_no_symlink_in_path(voices_dir, stop_at=_repo_root(), label="voices_dir")
    slim_npu = (
        bool(args.slim_npu)
        if args.slim_npu is not None
        else bool(model.get("slim_npu", False))
    )
    quantize_embed_q8 = (
        bool(args.quantize_embed_q8)
        if args.quantize_embed_q8 is not None
        else bool(model.get("quantize_embed_q8", False))
    )

    # Accel graph paths & subgraphs
    raw_graph_dirs: List[str]
    if args.graph_dir:
        raw_graph_dirs = list(args.graph_dir)
    elif "graph_dirs" in local_by_prof:
        raw_graph_dirs = list(local_by_prof["graph_dirs"])
    else:
        raw_graph_dirs = list(accel.get("graph_dirs", []))
    graph_dirs = [p for p in (_resolve_lexical_path(d) for d in raw_graph_dirs) if p is not None]
    for gd in graph_dirs:
        _assert_no_symlink_in_path(gd, stop_at=_repo_root(), label="graph_dir")

    subgraphs = [validate_safe_basename(str(sg), label="subgraph id") for sg in accel.get("subgraphs", [])]

    recipe = getattr(args, "recipe", None)
    if recipe is not None and not recipe.strip():
        raise ValueError("--recipe cannot be empty")
    full_b4 = getattr(args, "full_npu_b4", False) or any(
        sg in layout.LM_B4 for sg in subgraphs
    )
    if mode == "bbpack" and full_b4 and recipe is None:
        recipe = "voxcpm2-v3"
    rebuild = getattr(args, "rebuild_recipe", False)
    if rebuild and not recipe:
        raise ValueError("--rebuild-recipe requires a bbpack recipe")
    quantization_plan = None
    if recipe or full_b4:
        if not slim_npu or accel_backend != "qnn" or not qnn_arch_info or not qnn_arch_info["native_w4a16"]:
            raise ValueError("Full-NPU B4 requires a slim QNN profile with native W4A16")
        subgraphs.extend(sg for sg in layout.B4 if sg not in subgraphs)
    if recipe:
        if mode != "bbpack" or not quantize_embed_q8 or len(graph_dirs) != 1:
            raise ValueError("Recipe requires --mode bbpack, slim Q8 and exactly one --graph-dir")
        quantization_plan = model_recipe.build_plan(recipe, profile_id, normalized_hexagon_arch, rebuild=rebuild)
        if not quantization_plan["archive"]:
            validate_safe_basename(profile_id, label="profile id")
            key = f"{recipe}-{quantization_plan['policy_sha256'][:12]}-{build_number}"
            ext = ".bbpack" if mode == "bbpack" else ".apk"
            artifact_name = f"{Path(artifact_name).stem}-candidate-{key}{ext}"
            default_out_dir = _repo_root() / "dist" / "candidates"

    validate_safe_basename(artifact_name, label="artifact name")
    out_dir = _resolve_path(args.out_dir) if args.out_dir else default_out_dir
    assert out_dir is not None
    if quantization_plan and not quantization_plan["archive"]:
        out_dir = out_dir / profile_id / version_tag / key
    out_apk = out_dir / artifact_name

    if slim_npu:
        if accel_backend == "none":
            raise ValueError(
                f"slim_npu=true requires a Full-NPU accel backend (profile '{profile_id}' has backend='none')"
            )
        if accel_backend == "qnn":
            if qnn_arch_info is None or not bool(qnn_arch_info.get("native_w4a16", False)):
                raise ValueError(
                    f"slim_npu=true is incompatible with hexagon_arch={normalized_hexagon_arch!r}: "
                    f"crates/voice-hal/soc_registry.toml declares native_w4a16=false"
                )
        missing_full = [sg for sg in layout.PRIMARY if sg not in subgraphs]
        if missing_full:
            raise ValueError(
                f"slim_npu=true requires all 5 Full-NPU subgraphs {list(layout.PRIMARY)}; "
                f"missing {missing_full} in profile '{profile_id}'"
            )

    runtime_libs_raw = (
        args.runtime_libs_dir
        or local_by_prof.get("runtime_libs_dir")
        or accel.get("runtime_libs_dir")
    )
    runtime_libs_dir = _resolve_lexical_path(runtime_libs_raw) if accel_backend != "none" else None
    _assert_no_symlink_in_path(runtime_libs_dir, stop_at=_repo_root(), label="runtime_libs_dir")

    prebuilt_plugin_raw = (
        args.plugin_so
        or local_by_prof.get("plugin_so")
        or accel.get("plugin_so")
    )
    prebuilt_plugin_so = _resolve_lexical_path(prebuilt_plugin_raw)
    _assert_no_symlink_in_path(prebuilt_plugin_so, stop_at=_repo_root(), label="plugin_so")

    # Prosody companion path
    prosody_raw = (
        args.prosody_model
        or local_by_prof.get("prosody_qtts")
        or local_paths.get("prosody_qtts")
        or companion.get("prosody_qtts", "")
    )
    prosody_qtts = _resolve_lexical_path(prosody_raw)
    _assert_no_symlink_in_path(prosody_qtts, stop_at=_repo_root(), label="prosody_qtts")

    # Toolchains: CLI/env > local.toml > sensible defaults
    sdk_raw = (
        args.android_sdk
        or os.environ.get("ANDROID_HOME")
        or os.environ.get("ANDROID_SDK_ROOT")
        or local_tc.get("android_sdk")
    )
    ndk_raw = (
        args.android_ndk
        or os.environ.get("ANDROID_NDK_HOME")
        or local_tc.get("android_ndk")
        or "/opt/android-ndk-r29"
    )
    cargo_target_raw = (
        os.environ.get("CARGO_TARGET_DIR")
        or local_tc.get("cargo_target_dir")
        or "/tmp/bellbird-android-target"
    )
    cargo_jobs = int(
        os.environ.get("CARGO_BUILD_JOBS")
        or local_tc.get("cargo_build_jobs")
        or 2
    )
    ort_headers_raw = (
        args.ort_headers_dir
        or os.environ.get("ORT_HEADERS_DIR")
        or local_tc.get("ort_headers_dir")
    )
    litert_headers_raw = (
        getattr(args, "litert_headers_dir", None)
        or os.environ.get("LITERT_HEADERS_DIR")
        or local_tc.get("litert_headers_dir")
    )
    with_litert_sdk_raw = getattr(args, "with_litert_sdk", None)
    with_litert_sdk = _resolve_lexical_path(with_litert_sdk_raw)
    if with_litert_sdk is not None:
        if mode != "core" or accel_backend != "qnn":
            raise ValueError(
                "--with-litert-sdk is only supported on QNN Core APK profiles (--mode core, accel.backend='qnn')"
            )
        _assert_no_symlink_in_path(
            with_litert_sdk, stop_at=_repo_root(), label="with_litert_sdk"
        )
    python_onnx_raw = (
        args.python_onnx
        or local_tc.get("python_onnx")
        or sys.executable
    )
    adb_serial = (
        args.device
        or local_dev.get("adb_serial")
        or ""
    ).strip()

    profile_forbid = list(audit.get("forbid_permissions", []))
    forbid_permissions: List[str] = []
    for perm in (*DEFAULT_FORBID_PERMISSIONS, *profile_forbid):
        if perm and perm not in forbid_permissions:
            forbid_permissions.append(perm)

    local_signing = local_cfg.get("signing", {})
    bbpack_key_raw = (
        getattr(args, "bbpack_signing_key", None)
        or os.environ.get("BELLBIRD_BBPACK_SIGNING_KEY")
        or local_signing.get("bbpack_signing_key")
        or signing.get("bbpack_signing_key")
    )
    bbpack_signing_key = _resolve_lexical_path(bbpack_key_raw)
    _assert_no_symlink_in_path(
        bbpack_signing_key,
        stop_at=_repo_root(),
        label="bbpack_signing_key",
        redact_path=True,
    )

    cli_min_app_vc = getattr(args, "min_app_version_code", None)
    if cli_min_app_vc is not None:
        if cli_min_app_vc < 0:
            raise ValueError(f"--min-app-version-code must be >= 0 (got {cli_min_app_vc})")
        min_app_version_code = int(cli_min_app_vc)
    else:
        min_app_version_code = int(build_number)

    model_id = str(model.get("id", "")).strip() or "voxcpm2"

    return ResolvedPlan(
        profile_path=profile_path,
        local_config_path=local_path,
        profile_id=profile_id,
        profile_name=str(prof.get("name", profile_id)),
        description=str(prof.get("description", "")),
        mode=mode,
        package_name=package_name,
        version_tag=version_tag,
        build_name=build_name,
        build_number=build_number,
        artifact_name=artifact_name,
        release_naming=release_naming,
        release_slug=release_slug,
        out_dir=out_dir,
        out_apk=out_apk,
        voice_backend=str(native.get("voice_backend", "kleidiai-backend")),
        android_api=int(native.get("android_api", 31)),
        model_qtts=model_qtts,
        model_asset_name=model_asset_name,
        voices_dir=voices_dir,
        require_voice_cloning=bool(model.get("require_voice_cloning", False)),
        slim_npu=slim_npu,
        quantize_embed_q8=quantize_embed_q8,
        accel_backend=accel_backend,
        target_tag=target_tag,
        hexagon_arch=normalized_hexagon_arch,
        is_universal_core=is_universal_core,
        graph_dirs=graph_dirs,
        subgraphs=subgraphs,
        runtime_libs_dir=runtime_libs_dir,
        required_runtime_libs=required_runtime_libs,
        optional_arch_runtime_libs=optional_arch_runtime_libs,
        plugin_mode=str(accel.get("plugin_mode", "auto")),
        prebuilt_plugin_so=prebuilt_plugin_so,
        ort_aar_version=str(accel.get("ort_aar_version", "1.29.0")),
        opt_mode=str(accel.get("opt_mode", "3")),
        max_ir_version=int(accel.get("max_ir_version", 10)),
        require_release_keystore=bool(signing.get("require_release_keystore", True)),
        require_16kb_align=bool(audit.get("require_16kb_align", True)),
        forbid_permissions=forbid_permissions,
        prosody_qtts=prosody_qtts,
        android_sdk=_resolve_path(sdk_raw),
        android_ndk=_resolve_path(ndk_raw),
        flutter_cmd=_resolve_flutter_cmd(local_tc.get("flutter_bin")),
        java_home=_resolve_java_home(local_tc.get("java_home")),
        cargo_target_dir=Path(os.path.expanduser(str(cargo_target_raw))),
        cargo_build_jobs=max(1, cargo_jobs),
        ort_headers_dir=_resolve_path(ort_headers_raw),
        python_onnx=_resolve_path(python_onnx_raw),
        adb_serial=adb_serial,
        auto_cap_ir=bool(args.auto_cap_ir),
        fetch_ort_headers=bool(args.fetch_ort_headers),
        allow_debug_sign=bool(args.allow_debug_sign),
        skip_native=bool(args.skip_native),
        push=bool(args.push),
        with_prosody=bool(args.with_prosody),
        bundle_prosody=bundle_prosody,
        allow_downgrade=bool(args.allow_downgrade),
        keep_gradle_apk=bool(args.keep_gradle_apk),
        recipe=recipe,
        quantization_plan=quantization_plan,
        bbpack_signing_key=bbpack_signing_key,
        min_app_version_code=min_app_version_code,
        model_id=model_id,
        litert_headers_dir=_resolve_path(litert_headers_raw),
        litert_version=str(accel.get("litert_version", "2.5.0")),
        with_litert_sdk=with_litert_sdk,
    )


def resolve_bbpack_target_arch(accel_backend: str, hexagon_arch: str, target_tag: str) -> str:
    """Resolve a SAFE_ARCH_RE-compliant (`^[a-z0-9_]{1,24}$`) targetArch for .bbpack manifests."""
    if accel_backend == "qnn":
        return hexagon_arch or "cpu"
    if accel_backend == "litert":
        tag = target_tag.strip().lower()
        if tag in ("litert:npu", "litert_npu"):
            return "litert_npu"
        if tag in ("litert:gpu", "litert_gpu"):
            return "litert_gpu"
        return "litert"
    if accel_backend == "none":
        return "cpu"
    return hexagon_arch or accel_backend


def plan_to_dict(plan: ResolvedPlan) -> Dict[str, Any]:
    return {
        "recipe": plan.recipe,
        "quantization_plan": plan.quantization_plan,
        "mode": plan.mode,
        "package_name": plan.package_name,
        "profile_id": plan.profile_id,
        "profile_name": plan.profile_name,
        "profile_path": str(plan.profile_path),
        "local_config_path": str(plan.local_config_path) if plan.local_config_path else None,
        "version_tag": plan.version_tag,
        "version_name": plan.build_name,
        "version_code": plan.build_number,
        "artifact_name": plan.artifact_name,
        "release_naming": plan.release_naming,
        "release_slug": plan.release_slug,
        "out_apk": str(plan.out_apk),
        "voice_backend": plan.voice_backend,
        "model_qtts": None if plan.mode == "core" else (str(plan.model_qtts) if plan.model_qtts else None),
        "model_asset_name": "" if plan.mode == "core" else plan.model_asset_name,
        "voices_dir": None if plan.mode == "core" else (str(plan.voices_dir) if plan.voices_dir else None),
        "require_voice_cloning": plan.require_voice_cloning,
        "slim_npu": False if plan.mode == "core" else plan.slim_npu,
        "quantize_embed_q8": False if plan.mode == "core" else plan.quantize_embed_q8,
        "accel_backend": plan.accel_backend,
        "target_tag": plan.target_tag,
        "hexagon_arch": plan.hexagon_arch,
        "is_universal_core": plan.is_universal_core,
        "graph_dirs": [] if plan.mode == "core" else [str(d) for d in plan.graph_dirs],
        "subgraphs": [] if plan.mode == "core" else plan.subgraphs,
        "runtime_libs_dir": None if plan.mode == "bbpack" else (str(plan.runtime_libs_dir) if plan.runtime_libs_dir else None),
        "required_runtime_libs": [] if plan.mode == "bbpack" else plan.required_runtime_libs,
        "optional_arch_runtime_libs": [] if plan.mode == "bbpack" else plan.optional_arch_runtime_libs,
        "bbpack_signing_key_configured": bool(plan.bbpack_signing_key),
        "min_app_version_code": plan.min_app_version_code,
        "plugin_mode": plan.plugin_mode,
        "max_ir_version": plan.max_ir_version,
        "auto_cap_ir": plan.auto_cap_ir,
        "fetch_ort_headers": plan.fetch_ort_headers,
        "push": plan.push,
        "adb_serial": plan.adb_serial or None,
        "with_prosody": plan.with_prosody,
        "bundle_prosody": plan.bundle_prosody,
        "prosody_qtts": str(plan.prosody_qtts) if plan.prosody_qtts else None,
    }

