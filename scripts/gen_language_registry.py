#!/usr/bin/env python3
"""Generate or verify Kotlin language metadata from `crates/voice-models/language_registry.toml`.

Usage:
    python3 scripts/gen_language_registry.py --write
    python3 scripts/gen_language_registry.py --check
"""

from __future__ import annotations

import argparse
import re
import sys
import tomllib
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
REGISTRY_PATH = REPO_ROOT / "crates" / "voice-models" / "language_registry.toml"
KOTLIN_GEN_PATH = (
    REPO_ROOT
    / "app/android/app/src/main/kotlin/io/bellbird/tts/speech/LanguageRegistryGen.kt"
)

ALLOWED_SCRIPT_CLASSES = frozenset({"cjk", "spaced", "unspaced_seasia", "rtl"})
ALLOWED_KEYS = frozenset(
    {
        "code",
        "default_region",
        "iso639_3",
        "iso639_aliases",
        "iso3166_3",
        "endonym",
        "script_class",
        "sample_text",
    }
)
_RE_CODE = re.compile(r"^[a-z]{2}$")
_RE_TAG = re.compile(r"^[a-z]{2,3}$")
_RE_ISO3 = re.compile(r"^[a-z]{3}$")
_RE_REGION = re.compile(r"^[A-Z]{2}$")
_RE_ISO3166_3 = re.compile(r"^[A-Z]{3}$")


def _kt_str(value: str) -> str:
    escaped = (
        value.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("$", "\\$")
        .replace("\n", "\\n")
        .replace("\r", "\\r")
        .replace("\t", "\\t")
    )
    return f'"{escaped}"'


def load_language_registry(registry_path: Path = REGISTRY_PATH) -> dict[str, Any]:
    with registry_path.open("rb") as f:
        data = tomllib.load(f)
    if set(data.keys()) != {"schema_version", "language"} or data["schema_version"] != 1:
        raise ValueError(f"Invalid header in {registry_path}")
    entries = data["language"]
    if not isinstance(entries, list) or not entries:
        raise ValueError("language_registry.toml must define at least one [[language]] entry")

    seen_tags: dict[str, str] = {}
    for idx, entry in enumerate(entries):
        if not isinstance(entry, dict) or set(entry.keys()) - ALLOWED_KEYS:
            raise ValueError(f"Invalid keys in [[language]][{idx}]")
        code = entry.get("code", "")
        region = entry.get("default_region", "")
        iso3 = entry.get("iso639_3", "")
        iso3166 = entry.get("iso3166_3", "")
        aliases = entry.get("iso639_aliases", [])
        script_class = entry.get("script_class", "")
        endonym = entry.get("endonym", "")
        sample = entry.get("sample_text", "")

        if not (_RE_CODE.match(code) and _RE_REGION.match(region) and _RE_ISO3.match(iso3) and _RE_ISO3166_3.match(iso3166)):
            raise ValueError(f"Invalid ISO/region fields for `{code}`")
        if script_class not in ALLOWED_SCRIPT_CLASSES:
            raise ValueError(f"Invalid script_class `{script_class}` for `{code}`")
        if not (isinstance(endonym, str) and endonym.strip() and isinstance(sample, str) and sample.strip()):
            raise ValueError(f"Empty endonym/sample_text for `{code}`")
        if not isinstance(aliases, list) or not all(isinstance(a, str) and _RE_TAG.match(a) for a in aliases):
            raise ValueError(f"Invalid iso639_aliases for `{code}`")

        for tag in [code, iso3, *aliases]:
            if tag in seen_tags:
                raise ValueError(f"Language tag collision `{tag}` between `{seen_tags[tag]}` and `{code}`")
            seen_tags[tag] = code
    return data


def render_kotlin(data: dict[str, Any]) -> str:
    lines = [
        "// AUTO-GENERATED from crates/voice-models/language_registry.toml. DO NOT EDIT BY HAND.",
        "// Regenerate with: python3 scripts/gen_language_registry.py --write",
        "// Verify sync with: python3 scripts/gen_language_registry.py --check",
        "package io.bellbird.tts.speech",
        "",
        "import java.util.Locale",
        "",
        "enum class ScriptClass { CJK, SPACED, UNSPACED_SEASIA, RTL }",
        "",
        "data class LanguageSpec(",
        "    val code: String,",
        "    val defaultRegion: String,",
        "    val iso639_3: String,",
        "    val iso639Aliases: List<String>,",
        "    val iso3166_3: String,",
        "    val endonym: String,",
        "    val scriptClass: ScriptClass,",
        "    val sampleText: String,",
        ") {",
        '    val bcp47: String get() = "$code-$defaultRegion"',
        '    val androidVoiceTag: String get() = "$iso639_3-$iso3166_3"',
        '    val syntheticAliasId: String get() = "${code}_default"',
        "}",
        "",
        "object LanguageRegistryGen {",
        '    val DEFAULT_SUPPORTED_LANGUAGES: List<String> = listOf("zh", "en")',
        "",
        "    val ALL: List<LanguageSpec> = listOf(",
    ]
    for e in data["language"]:
        aliases = ", ".join(_kt_str(a) for a in e.get("iso639_aliases", []))
        aliases_expr = f"listOf({aliases})" if aliases else "emptyList()"
        lines.append(
            f"        LanguageSpec({_kt_str(e['code'])}, {_kt_str(e['default_region'])}, "
            f"{_kt_str(e['iso639_3'])}, {aliases_expr}, {_kt_str(e['iso3166_3'])}, "
            f"{_kt_str(e['endonym'])}, ScriptClass.{e['script_class'].upper()}, {_kt_str(e['sample_text'])}),"
        )
    lines += [
        "    )",
        "",
        "    private val BY_CODE: Map<String, LanguageSpec> = ALL.associateBy { it.code }",
        "    private val BY_TAG: Map<String, LanguageSpec> = buildMap {",
        "        for (spec in ALL) {",
        "            put(spec.code, spec)",
        "            put(spec.iso639_3, spec)",
        "            for (alias in spec.iso639Aliases) put(alias, spec)",
        "        }",
        "    }",
        "    private val BY_ALIAS_ID: Map<String, LanguageSpec> = ALL.associateBy { it.syntheticAliasId }",
        "",
        "    fun primarySubtag(tag: String?): String? {",
        "        val norm = tag?.trim()?.lowercase(Locale.ROOT)?.takeIf { it.isNotEmpty() } ?: return null",
        "        val sep = norm.indexOfAny(charArrayOf('-', '_'))",
        "        return if (sep >= 0) norm.substring(0, sep) else norm",
        "    }",
        "",
        "    fun lookupByCode(code: String): LanguageSpec? = BY_CODE[code.trim().lowercase(Locale.ROOT)]",
        "    fun lookupByTag(tag: String?): LanguageSpec? = primarySubtag(tag)?.let(BY_TAG::get)",
        "    fun canonicalCode(tag: String?): String? = lookupByTag(tag)?.code",
        "    fun languageByAliasId(aliasId: String?): LanguageSpec? = aliasId?.trim()?.lowercase(Locale.ROOT)?.let(BY_ALIAS_ID::get)",
        "    fun syntheticAliasIdFor(code: String): String? = BY_CODE[code.trim().lowercase(Locale.ROOT)]?.syntheticAliasId",
        "    fun androidVoiceTagFor(code: String): String? = BY_CODE[code.trim().lowercase(Locale.ROOT)]?.androidVoiceTag",
        "    fun allSyntheticAliasIds(): Set<String> = BY_ALIAS_ID.keys",
        "",
        "    fun normalizeSupportedLanguages(raw: Iterable<String>): List<String> {",
        "        val out = linkedSetOf<String>()",
        "        for (item in raw) canonicalCode(item)?.let(out::add)",
        "        return if (out.isEmpty()) DEFAULT_SUPPORTED_LANGUAGES else out.toList()",
        "    }",
        "",
        "    fun sampleTextFor(tag: String?): String =",
        '        (lookupByTag(tag) ?: BY_CODE.getValue("zh")).sampleText',
        "}",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--write", action="store_true")
    group.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)

    rendered = render_kotlin(load_language_registry())
    if args.write:
        KOTLIN_GEN_PATH.parent.mkdir(parents=True, exist_ok=True)
        KOTLIN_GEN_PATH.write_text(rendered, encoding="utf-8")
        print(f"[wrote] {KOTLIN_GEN_PATH.relative_to(REPO_ROOT)}")
        return 0
    if not KOTLIN_GEN_PATH.exists() or KOTLIN_GEN_PATH.read_text(encoding="utf-8") != rendered:
        print(f"[out-of-sync] {KOTLIN_GEN_PATH.relative_to(REPO_ROOT)} (run --write)", file=sys.stderr)
        return 1
    print(f"[ok] {KOTLIN_GEN_PATH.relative_to(REPO_ROOT)} is in sync with language_registry.toml")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
