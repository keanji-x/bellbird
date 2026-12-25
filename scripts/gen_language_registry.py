#!/usr/bin/env python3
"""Generate or verify Kotlin and Dart language metadata from `crates/voice-models/language_registry.toml`.

Outputs:
    - `app/android/app/src/main/kotlin/io/bellbird/tts/speech/LanguageRegistryGen.kt`
    - `app/lib/core/platform/models/language_registry_gen.dart`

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
DART_GEN_PATH = (
    REPO_ROOT / "app/lib/core/platform/models/language_registry_gen.dart"
)

ALLOWED_SCRIPT_CLASSES = frozenset({"cjk", "spaced", "unspaced_seasia", "rtl"})
_DART_SCRIPT_CLASS = {
    "cjk": "cjk",
    "spaced": "spaced",
    "unspaced_seasia": "unspacedSeasia",
    "rtl": "rtl",
}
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
    """Return a safely escaped Kotlin double-quoted string literal."""
    if not isinstance(value, str):
        raise ValueError(f"Expected string for Kotlin literal, got {type(value).__name__}")
    out: list[str] = ['"']
    for ch in value:
        code = ord(ch)
        if ch == "\\":
            out.append("\\\\")
        elif ch == '"':
            out.append('\\"')
        elif ch == "$":
            out.append("\\$")
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\r":
            out.append("\\r")
        elif ch == "\t":
            out.append("\\t")
        elif code < 0x20 or code == 0x7F:
            out.append(f"\\u{code:04x}")
        else:
            out.append(ch)
    out.append('"')
    return "".join(out)


def _dart_str(value: str) -> str:
    """Return a safely escaped Dart single-quoted string literal."""
    if not isinstance(value, str):
        raise ValueError(f"Expected string for Dart literal, got {type(value).__name__}")
    out: list[str] = ["'"]
    for ch in value:
        code = ord(ch)
        if ch == "\\":
            out.append("\\\\")
        elif ch == "'":
            out.append("\\'")
        elif ch == "$":
            out.append("\\$")
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\r":
            out.append("\\r")
        elif ch == "\t":
            out.append("\\t")
        elif code < 0x20 or code == 0x7F:
            out.append(f"\\u{code:04x}")
        else:
            out.append(ch)
    out.append("'")
    return "".join(out)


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
        '    private val FUTURE_TAG_RE = Regex("^[a-z]{2,3}$")',
        "",
        "    fun normalizeRuntimeLanguageCodes(raw: Iterable<String>): List<String> {",
        "        val out = linkedSetOf<String>()",
        "        for (item in raw) {",
        "            val sub = primarySubtag(item) ?: continue",
        "            val canonical = BY_TAG[sub]?.code ?: if (FUTURE_TAG_RE.matches(sub)) sub else null",
        "            if (canonical != null) out.add(canonical)",
        "        }",
        "        return out.toList()",
        "    }",
        "",
        "    fun sampleTextFor(tag: String?): String =",
        '        (lookupByTag(tag) ?: BY_CODE.getValue("zh")).sampleText',
        "}",
        "",
    ]
    return "\n".join(lines)


def render_dart(data: dict[str, Any]) -> str:
    lines = [
        "// AUTO-GENERATED from crates/voice-models/language_registry.toml. DO NOT EDIT BY HAND.",
        "// Regenerate with: python3 scripts/gen_language_registry.py --write",
        "// Verify sync with: python3 scripts/gen_language_registry.py --check",
        "",
        "enum LanguageScriptClass { cjk, spaced, unspacedSeasia, rtl }",
        "",
        "class LanguageMetadata {",
        "  const LanguageMetadata({",
        "    required this.code,",
        "    required this.defaultRegion,",
        "    required this.endonym,",
        "    required this.scriptClass,",
        "    required this.sampleText,",
        "  });",
        "",
        "  final String code;",
        "  final String defaultRegion;",
        "  final String endonym;",
        "  final LanguageScriptClass scriptClass;",
        "  final String sampleText;",
        "",
        "  bool get isRtl => scriptClass == LanguageScriptClass.rtl;",
        "  bool get isTallScript => scriptClass == LanguageScriptClass.unspacedSeasia;",
        "}",
        "",
        "abstract final class LanguageRegistryGen {",
        "  static const List<String> defaultSupportedLanguages = ['zh', 'en'];",
        "",
        "  static final RegExp _futureTagRe = RegExp(r'^[a-z]{2,3}$');",
        "",
    ]
    for e in data["language"]:
        dart_script = _DART_SCRIPT_CLASS[e["script_class"]]
        const_name = f"_{e['code']}"
        lines.append(
            f"  static const LanguageMetadata {const_name} = LanguageMetadata("
            f"code: {_dart_str(e['code'])}, "
            f"defaultRegion: {_dart_str(e['default_region'])}, "
            f"endonym: {_dart_str(e['endonym'])}, "
            f"scriptClass: LanguageScriptClass.{dart_script}, "
            f"sampleText: {_dart_str(e['sample_text'])});"
        )
    lines += [
        "",
        "  static const List<LanguageMetadata> all = [",
    ]
    for e in data["language"]:
        lines.append(f"    _{e['code']},")
    lines += [
        "  ];",
        "",
        "  static const Map<String, LanguageMetadata> byCode = {",
    ]
    for e in data["language"]:
        lines.append(f"    {_dart_str(e['code'])}: _{e['code']},")
    lines += [
        "  };",
        "",
        "  static const Map<String, String> aliasToCode = {",
    ]
    for e in data["language"]:
        code = e["code"]
        tags = [code, e["iso639_3"], *e.get("iso639_aliases", [])]
        for tag in tags:
            lines.append(f"    {_dart_str(tag)}: {_dart_str(code)},")
    lines += [
        "  };",
        "",
        "  static String? primarySubtag(String? tag) {",
        "    if (tag == null) return null;",
        "    final norm = tag.trim().toLowerCase();",
        "    if (norm.isEmpty) return null;",
        "    final dashIdx = norm.indexOf('-');",
        "    final underIdx = norm.indexOf('_');",
        "    var sep = -1;",
        "    if (dashIdx >= 0 && underIdx >= 0) {",
        "      sep = dashIdx < underIdx ? dashIdx : underIdx;",
        "    } else if (dashIdx >= 0) {",
        "      sep = dashIdx;",
        "    } else if (underIdx >= 0) {",
        "      sep = underIdx;",
        "    }",
        "    final sub = sep >= 0 ? norm.substring(0, sep) : norm;",
        "    return sub.isEmpty ? null : sub;",
        "  }",
        "",
        "  static String? canonicalCode(String? tag) {",
        "    final sub = primarySubtag(tag);",
        "    if (sub == null) return null;",
        "    return aliasToCode[sub];",
        "  }",
        "",
        "  static LanguageMetadata? lookup(String? tag) {",
        "    final code = canonicalCode(tag);",
        "    return code == null ? null : byCode[code];",
        "  }",
        "",
        "  static List<String> normalizeSupportedLanguages(Iterable<Object?> raw) {",
        "    final seen = <String>{};",
        "    final out = <String>[];",
        "    for (final item in raw) {",
        "      if (item is! String) continue;",
        "      final sub = primarySubtag(item);",
        "      if (sub == null) continue;",
        "      final canonical = aliasToCode[sub] ?? (_futureTagRe.hasMatch(sub) ? sub : null);",
        "      if (canonical != null && seen.add(canonical)) {",
        "        out.add(canonical);",
        "      }",
        "    }",
        "    if (out.isEmpty) return const [];",
        "    return List.unmodifiable(out);",
        "  }",
        "}",
        "",
    ]
    return "\n".join(lines)


def rendered_outputs(data: dict[str, Any]) -> dict[Path, str]:
    return {
        KOTLIN_GEN_PATH: render_kotlin(data),
        DART_GEN_PATH: render_dart(data),
    }


def _display_path(path: Path) -> str:
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--write", action="store_true")
    group.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)

    outputs = rendered_outputs(load_language_registry())
    if args.write:
        for path, rendered in outputs.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(rendered.encode("utf-8"))
            print(f"[wrote] {_display_path(path)}")
        return 0

    stale = False
    for path, rendered in outputs.items():
        rel = _display_path(path)
        if not path.is_file() or path.read_bytes() != rendered.encode("utf-8"):
            print(f"[out-of-sync] {rel} (run --write)", file=sys.stderr)
            stale = True
            continue
        print(f"[ok] {rel} is in sync with language_registry.toml")
    return 1 if stale else 0


if __name__ == "__main__":
    raise SystemExit(main())
