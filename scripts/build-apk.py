#!/usr/bin/env python3
"""Config-driven Bellbird Android APK builder (Human-friendly & AI-friendly).

Thin executable shim delegating to the `scripts/build_apk/` stdlib-only package.
Zero third-party Python dependencies (Python 3.11+ stdlib only).
"""

from __future__ import annotations

import sys
from pathlib import Path

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

import build_apk as _pkg  # noqa: E402
from build_apk import *  # noqa: E402, F401, F403
from build_apk import (  # noqa: E402, F401
    _assert_direct_regular_file,
    _assert_no_symlink_in_path,
    _assert_non_symlink_dir,
    _check_unique_so_list,
    _collect_builtin_voice_anchors,
    _copy_file_exclusive_nofollow,
    _deep_merge_dicts,
    _default_qnn_runtime_libs,
    _default_universal_optional_arch_libs,
    _expected_keystore_sha256,
    _fetch_ort_headers,
    _find_android_jar,
    _find_build_tools,
    _import_compile_htp_offline,
    _iter_direct_regular_files,
    _link_or_copy,
    _load_profile_with_extends,
    _load_soc_registry_hexagon_arches,
    _load_toml,
    _parse_hexagon_arch_num,
    _read_key_properties,
    _resolve_flutter_cmd,
    _resolve_java_home,
    _resolve_lexical_path,
    _resolve_path,
    _resolve_qnn_soc_fields,
    _run,
    _sha256_file,
    _validate_profile_stem,
    _verify_apk_release_gates,
    _verify_recipe_inputs,
)

# Register this shim module so monkeypatching `REPO_ROOT`, `PROFILES_DIR`, or `_run`
# on a dynamically loaded `build-apk.py` propagates cleanly into package internals.
_pkg.set_compat_module(sys.modules[__name__])

if __name__ == "__main__":
    sys.exit(main())
