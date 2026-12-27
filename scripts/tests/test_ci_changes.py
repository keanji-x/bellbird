"""Unit tests for fail-closed CI path lane classification."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from unittest import mock

_SCRIPT = Path(__file__).resolve().parents[1] / "ci_changes.py"
_SPEC = importlib.util.spec_from_file_location("ci_changes", _SCRIPT)
assert _SPEC and _SPEC.loader
ci_changes = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(ci_changes)


def test_docs_and_allowlisted_metadata_skip_all_heavy_lanes() -> None:
    lanes = ci_changes.classify_paths(
        [
            "README.md",
            "docs/BUILD_APK.md",
            "app/README.md",
            "crates/README.md",
            "design/icons/bellbird_logo.svg",
            ".github/CODEOWNERS",
            ".github/workflows/deploy-pages.yml",
        ]
    )
    assert lanes == {
        "full": False,
        "rust_cpp": False,
        "python_heavy": False,
        "flutter": False,
        "android": False,
        "apple": False,
    }


def test_empty_diff_fails_closed_to_full() -> None:
    assert all(ci_changes.classify_paths([]).values())


def test_flutter_only_pr_skips_rust_python_android() -> None:
    lanes = ci_changes.classify_paths(
        [
            "app/lib/features/infinity_fm/player/music_radio_controller.dart",
            "app/test/stories/smoke_stories_test.dart",
        ]
    )
    assert lanes == {
        "full": False,
        "rust_cpp": False,
        "python_heavy": False,
        "flutter": True,
        "android": False,
        "apple": False,
    }


def test_android_only_pr_skips_rust_python_flutter() -> None:
    lanes = ci_changes.classify_paths(
        [
            "app/android/app/src/main/kotlin/io/bellbird/tts/music/StereoMusicPlayer.kt",
            "app/android/app/src/test/kotlin/io/bellbird/tts/BridgeWireContractTest.kt",
        ]
    )
    assert lanes == {
        "full": False,
        "rust_cpp": False,
        "python_heavy": False,
        "flutter": False,
        "android": True,
        "apple": False,
    }


def test_cross_domain_test_fixtures_and_manifests_route_to_all_consumers() -> None:
    # Diagnostics fixture markdown is read by Android DiagnosticsTest and Python bellbird-prof tests.
    diag = ci_changes.classify_paths(
        ["app/android/app/src/test/resources/diagnostics-v2.md"]
    )
    assert diag["android"] is True and diag["python_heavy"] is True

    # AndroidManifest & locales_config are validated by Flutter localization_test.dart.
    for path in (
        "app/android/app/src/main/AndroidManifest.xml",
        "app/android/app/src/main/res/xml/locales_config.xml",
    ):
        loc = ci_changes.classify_paths([path])
        assert loc["android"] is True and loc["flutter"] is True

    # Symbol archive & device guide sync Python tests inspect these build/source files.
    for path in (
        "app/scripts/build_native.sh",
        "plugins/voice-plugin-qnn/build.sh",
        "plugins/voice-plugin-litert/build.sh",
        "app/android/.gitignore",
        "app/android/app/src/main/kotlin/io/bellbird/tts/packaging/DeviceModelGuide.kt",
        "app/lib/core/platform/models/model_guide_info.dart",
    ):
        lanes = ci_changes.classify_paths([path])
        assert lanes["python_heavy"] is True, f"expected python_heavy for {path}"


def test_shared_wire_contract_triggers_both_flutter_and_android() -> None:
    lanes = ci_changes.classify_paths(["app/test_contracts/bridge_wire_contracts.json"])
    assert lanes["flutter"] is True
    assert lanes["android"] is True
    assert lanes["rust_cpp"] is False
    assert lanes["python_heavy"] is False


def test_rust_crate_only_triggers_rust_cpp() -> None:
    lanes = ci_changes.classify_paths(["crates/voice-ace/src/pipeline/mod.rs"])
    assert lanes == {
        "full": False,
        "rust_cpp": True,
        "python_heavy": False,
        "flutter": False,
        "android": False,
        "apple": False,
    }


def test_jni_header_triggers_rust_android_and_apple() -> None:
    lanes = ci_changes.classify_paths(["crates/voice-service/include/bellbird_bridge.h"])
    assert lanes["rust_cpp"] is True
    assert lanes["android"] is True
    assert lanes["apple"] is True
    assert lanes["flutter"] is False


def test_apple_only_pr_triggers_only_apple_lane() -> None:
    lanes = ci_changes.classify_paths(
        [
            "apple/Package.swift",
            "apple/Sources/BellbirdCore/Engine/BellbirdEngineClient.swift",
        ]
    )
    assert lanes == {
        "full": False,
        "rust_cpp": False,
        "python_heavy": False,
        "flutter": False,
        "android": False,
        "apple": True,
    }


def test_apple_rust_crates_and_xcframework_script_trigger_apple_lane() -> None:
    for path, expected_extra in (
        ("crates/voice-ios/src/lib.rs", "rust_cpp"),
        ("crates/voice-apple-coreml/src/lib.rs", "rust_cpp"),
        ("scripts/build-ios-xcframework.sh", "python_heavy"),
        ("crates/voice-contract/include/voice_engine.h", "android"),
    ):
        lanes = ci_changes.classify_paths([path])
        assert lanes["apple"] is True, f"expected apple lane for {path}"
        assert lanes[expected_extra] is True, f"expected {expected_extra} for {path}"


def test_trademarks_and_app_meta_files_do_not_trigger_apple_lane() -> None:
    assert not any(ci_changes.classify_paths(["TRADEMARKS.md"]).values())
    for path in ("app/.metadata", "app/.gitignore", "app/LICENSE", "app/NOTICE"):
        lanes = ci_changes.classify_paths([path])
        assert lanes["flutter"] is True and lanes["apple"] is False, path


def test_ssot_registry_triggers_all_four_product_lanes() -> None:
    for path in (
        "crates/voice-hal/soc_registry.toml",
        "crates/voice-models/language_registry.toml",
    ):
        lanes = ci_changes.classify_paths([path])
        assert lanes["rust_cpp"] is True
        assert lanes["python_heavy"] is True
        assert lanes["flutter"] is True
        assert lanes["android"] is True


def test_models_json_triggers_flutter_and_python_heavy() -> None:
    for path in ("site/models.json", "app/assets/models.json"):
        lanes = ci_changes.classify_paths([path])
        assert lanes["flutter"] is True
        assert lanes["python_heavy"] is True
        assert lanes["rust_cpp"] is False


def test_ci_workflow_new_workflow_or_unknown_file_fails_closed_to_full() -> None:
    for path in (
        ".github/workflows/ci.yml",
        ".github/workflows/new-unreviewed.yml",
        "scripts/ci_changes.py",
        "scripts/verify-all.sh",
        "unexpected_root_config.toml",
    ):
        lanes = ci_changes.classify_paths([path])
        assert all(lanes.values()), f"expected fail-closed full CI for {path}"


def test_git_changed_paths_uses_no_renames_nul_delimited_output() -> None:
    payload = b"crates/voice-hal/old.rs\0app/lib/new file.dart\0"
    with mock.patch("subprocess.check_output", return_value=payload) as mocked:
        got = ci_changes.git_changed_paths("abc123", "HEAD")
    assert got == ["crates/voice-hal/old.rs", "app/lib/new file.dart"]
    cmd = mocked.call_args.args[0]
    assert "--no-renames" in cmd and "-z" in cmd
