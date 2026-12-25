"""Unit tests for fail-closed CI path lane classification."""

from __future__ import annotations

import importlib.util
from pathlib import Path

_SCRIPT = Path(__file__).resolve().parents[1] / "ci_changes.py"
_SPEC = importlib.util.spec_from_file_location("ci_changes", _SCRIPT)
assert _SPEC and _SPEC.loader
ci_changes = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(ci_changes)


def test_docs_and_metadata_skip_all_heavy_lanes() -> None:
    lanes = ci_changes.classify_paths(
        [
            "README.md",
            "docs/BUILD_APK.md",
            "app/README.md",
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
    }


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
    }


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
    }


def test_jni_header_triggers_rust_and_android() -> None:
    lanes = ci_changes.classify_paths(["crates/voice-service/include/bellbird_bridge.h"])
    assert lanes["rust_cpp"] is True
    assert lanes["android"] is True
    assert lanes["flutter"] is False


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


def test_ci_workflow_or_unknown_root_file_fails_closed_to_full() -> None:
    for path in (
        ".github/workflows/ci.yml",
        "scripts/ci_changes.py",
        "scripts/verify-all.sh",
        "unexpected_root_config.toml",
    ):
        lanes = ci_changes.classify_paths([path])
        assert all(lanes.values()), f"expected fail-closed full CI for {path}"
