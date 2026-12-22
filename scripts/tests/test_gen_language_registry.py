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


def test_generated_kotlin_is_in_sync() -> None:
    assert mod.main(["--check"]) == 0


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
