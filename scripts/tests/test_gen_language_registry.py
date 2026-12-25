from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "gen_language_registry.py"

spec = importlib.util.spec_from_file_location("gen_language_registry", SCRIPT_PATH)
assert spec is not None and spec.loader is not None
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)


EXPECTED_30 = {
    "zh", "en", "th", "es", "ja", "ko", "de", "fr", "vi", "id",
    "ar", "ru", "pt", "it", "tr", "pl", "nl", "hi", "ms", "tl",
    "sv", "da", "fi", "no", "el", "he", "sw", "my", "km", "lo",
}


def test_registry_has_expected_30_languages_and_valid_schema() -> None:
    data = mod.load_language_registry(mod.REGISTRY_PATH)
    entries = data["language"]
    assert len(entries) == 30
    assert {e["code"] for e in entries} == EXPECTED_30
    for entry in entries:
        assert entry["script_class"] in mod.ALLOWED_SCRIPT_CLASSES
        assert entry["endonym"].strip()
        assert entry["sample_text"].strip()


def test_generated_outputs_are_in_sync() -> None:
    assert mod.main(["--check"]) == 0


def test_render_kotlin_includes_runtime_language_normalizer() -> None:
    data = mod.load_language_registry(mod.REGISTRY_PATH)
    kt = mod.render_kotlin(data)
    assert "fun normalizeSupportedLanguages(raw: Iterable<String>): List<String>" in kt
    assert "fun normalizeRuntimeLanguageCodes(raw: Iterable<String>): List<String>" in kt
    assert 'private val FUTURE_TAG_RE = Regex("^[a-z]{2,3}$")' in kt


def test_render_dart_contains_all_30_languages_and_script_classes() -> None:
    data = mod.load_language_registry(mod.REGISTRY_PATH)
    dart = mod.render_dart(data)

    assert "package:flutter" not in dart
    assert "dart:ui" not in dart
    assert "enum LanguageScriptClass { cjk, spaced, unspacedSeasia, rtl }" in dart
    assert "class LanguageMetadata" in dart
    assert "abstract final class LanguageRegistryGen" in dart
    assert "defaultSupportedLanguages = ['zh', 'en']" in dart
    assert "static const List<LanguageMetadata> all = [" in dart
    assert "static const Map<String, LanguageMetadata> byCode = {" in dart
    assert "static const Map<String, String> aliasToCode = {" in dart

    for entry in data["language"]:
        code = entry["code"]
        endonym = entry["endonym"]
        dart_script = mod._DART_SCRIPT_CLASS[entry["script_class"]]
        assert f"code: '{code}'" in dart
        assert f"endonym: '{endonym}'" in dart
        assert f"scriptClass: LanguageScriptClass.{dart_script}" in dart
        for tag in [code, entry["iso639_3"], *entry.get("iso639_aliases", [])]:
            assert f"'{tag}': '{code}'," in dart

    # Explicit script-class guarantees for RTL and tall Southeast Asian scripts.
    for rtl_code in ("ar", "he"):
        line = next(ln for ln in dart.splitlines() if f"code: '{rtl_code}'" in ln)
        assert "LanguageScriptClass.rtl" in line
    for tall_code in ("th", "my", "km", "lo"):
        line = next(ln for ln in dart.splitlines() if f"code: '{tall_code}'" in ln)
        assert "LanguageScriptClass.unspacedSeasia" in line


def test_dart_and_kotlin_string_escaping_safety() -> None:
    raw = "a'b\"c\\d$e\nf\rg\th\x01\x7f"
    dart_lit = mod._dart_str(raw)
    assert dart_lit == "'a\\'b\"c\\\\d\\$e\\nf\\rg\\th\\u0001\\u007f'"
    assert dart_lit.startswith("'") and dart_lit.endswith("'")
    kt_lit = mod._kt_str(raw)
    assert kt_lit == '"a\'b\\"c\\\\d\\$e\\nf\\rg\\th\\u0001\\u007f"'
    assert kt_lit.startswith('"') and kt_lit.endswith('"')


def test_check_detects_dart_and_kotlin_drift(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    data = mod.load_language_registry(mod.REGISTRY_PATH)
    kt_file = tmp_path / "LanguageRegistryGen.kt"
    dart_file = tmp_path / "language_registry_gen.dart"
    monkeypatch.setattr(mod, "KOTLIN_GEN_PATH", kt_file)
    monkeypatch.setattr(mod, "DART_GEN_PATH", dart_file)

    assert mod.main(["--write"]) == 0
    assert kt_file.read_text(encoding="utf-8") == mod.render_kotlin(data)
    assert dart_file.read_text(encoding="utf-8") == mod.render_dart(data)
    assert mod.main(["--check"]) == 0

    # Drift in Dart output fails --check.
    dart_file.write_text(dart_file.read_text(encoding="utf-8") + "// drift\n", encoding="utf-8")
    assert mod.main(["--check"]) == 1

    # Restore Dart, drift Kotlin output -> fails --check.
    dart_file.write_text(mod.render_dart(data), encoding="utf-8")
    kt_file.write_text(kt_file.read_text(encoding="utf-8") + "// drift\n", encoding="utf-8")
    assert mod.main(["--check"]) == 1

    # Missing Dart file fails --check.
    kt_file.write_text(mod.render_kotlin(data), encoding="utf-8")
    dart_file.unlink()
    assert mod.main(["--check"]) == 1


def test_rejects_alias_collision(tmp_path: Path) -> None:
    bad = tmp_path / "bad.toml"
    bad.write_text(
        """
schema_version = 1

[[language]]
code = "zh"
default_region = "CN"
iso639_3 = "zho"
iso639_aliases = ["cmn"]
iso3166_3 = "CHN"
endonym = "简体中文"
script_class = "cjk"
sample_text = "你好。"

[[language]]
code = "en"
default_region = "US"
iso639_3 = "eng"
iso639_aliases = ["cmn"]
iso3166_3 = "USA"
endonym = "English"
script_class = "spaced"
sample_text = "Hello."
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="collision"):
        mod.load_language_registry(bad)


def test_rejects_invalid_script_class(tmp_path: Path) -> None:
    bad = tmp_path / "bad.toml"
    bad.write_text(
        """
schema_version = 1

[[language]]
code = "th"
default_region = "TH"
iso639_3 = "tha"
iso639_aliases = []
iso3166_3 = "THA"
endonym = "ไทย"
script_class = "unknown_script"
sample_text = "สวัสดี"
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="script_class"):
        mod.load_language_registry(bad)
