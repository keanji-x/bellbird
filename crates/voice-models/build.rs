use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::fmt::Write as _;
use std::fs;
use std::path::PathBuf;

struct RegistryFile {
    schema_version: u32,
    language: Vec<RawLanguage>,
}

struct RawLanguage {
    code: String,
    default_region: String,
    iso639_3: String,
    iso639_aliases: Vec<String>,
    iso3166_3: String,
    endonym: String,
    script_class: String,
    sample_text: String,
}

fn strip_toml_comment(line: &str) -> &str {
    let mut in_quotes = false;
    let mut escaped = false;
    for (idx, ch) in line.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        match ch {
            '\\' if in_quotes => escaped = true,
            '"' => in_quotes = !in_quotes,
            '#' if !in_quotes => return &line[..idx],
            _ => {}
        }
    }
    line
}

fn parse_toml_string_prefix<'a>(s: &'a str, ctx: &str) -> (String, &'a str) {
    let Some(after_open) = s.strip_prefix('"') else {
        panic!("language_registry.toml: expected quoted string for {ctx}, got `{s}`");
    };
    let mut out = String::new();
    let mut chars = after_open.char_indices();
    while let Some((idx, ch)) = chars.next() {
        match ch {
            '"' => return (out, &after_open[idx + 1..]),
            '\\' => {
                let (_, esc) = chars.next().unwrap_or_else(|| {
                    panic!("language_registry.toml: unterminated escape in {ctx}")
                });
                match esc {
                    '"' => out.push('"'),
                    '\\' => out.push('\\'),
                    'n' => out.push('\n'),
                    't' => out.push('\t'),
                    'r' => out.push('\r'),
                    'u' => {
                        let mut code: u32 = 0;
                        for _ in 0..4 {
                            let (_, hex) = chars.next().unwrap_or_else(|| {
                                panic!("language_registry.toml: truncated \\uXXXX escape in {ctx}")
                            });
                            let digit = hex.to_digit(16).unwrap_or_else(|| {
                                panic!(
                                    "language_registry.toml: invalid hex digit `{hex}` in \\uXXXX escape for {ctx}"
                                )
                            });
                            code = (code << 4) | digit;
                        }
                        let decoded = char::from_u32(code).unwrap_or_else(|| {
                            panic!(
                                "language_registry.toml: invalid Unicode scalar \\u{code:04X} in {ctx}"
                            )
                        });
                        out.push(decoded);
                    }
                    other => {
                        panic!("language_registry.toml: unsupported escape `\\{other}` in {ctx}");
                    }
                }
            }
            c if (c as u32) < 0x20 || c == '\x7f' => {
                panic!("language_registry.toml: unescaped control character in {ctx}");
            }
            c => out.push(c),
        }
    }
    panic!("language_registry.toml: unterminated string literal in {ctx}");
}

fn parse_toml_string(val: &str, ctx: &str) -> String {
    let (decoded, rest) = parse_toml_string_prefix(val.trim(), ctx);
    assert!(
        rest.trim().is_empty(),
        "language_registry.toml: unexpected trailing tokens after string for {ctx}: `{rest}`"
    );
    decoded
}

fn parse_toml_u32(val: &str, ctx: &str) -> u32 {
    let s = val.trim();
    assert!(
        !s.is_empty()
            && s.bytes().all(|b| b.is_ascii_digit())
            && (s.len() == 1 || !s.starts_with('0')),
        "language_registry.toml: expected unsigned integer for {ctx}, got `{s}`"
    );
    s.parse::<u32>()
        .unwrap_or_else(|e| panic!("language_registry.toml: invalid u32 for {ctx}: `{s}` ({e})"))
}

fn parse_toml_string_array(val: &str, ctx: &str) -> Vec<String> {
    let s = val.trim();
    let Some(mut rest) = s.strip_prefix('[') else {
        panic!("language_registry.toml: expected string array for {ctx}, got `{s}`");
    };
    let mut items = Vec::new();
    loop {
        rest = rest.trim_start();
        if let Some(after_close) = rest.strip_prefix(']') {
            assert!(
                after_close.trim().is_empty(),
                "language_registry.toml: unexpected trailing tokens after array for {ctx}: `{after_close}`"
            );
            return items;
        }
        let (item, after_item) = parse_toml_string_prefix(rest, ctx);
        items.push(item);
        rest = after_item.trim_start();
        if let Some(after_comma) = rest.strip_prefix(',') {
            rest = after_comma;
        } else if let Some(after_close) = rest.strip_prefix(']') {
            assert!(
                after_close.trim().is_empty(),
                "language_registry.toml: unexpected trailing tokens after array for {ctx}: `{after_close}`"
            );
            return items;
        } else {
            panic!("language_registry.toml: expected `,` or `]` in array for {ctx}, got `{rest}`");
        }
    }
}

fn is_valid_bare_key(key: &str) -> bool {
    !key.is_empty()
        && key
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

fn flush_language(fields: &BTreeMap<String, (usize, String)>, languages: &mut Vec<RawLanguage>) {
    let allowed = [
        "code",
        "default_region",
        "iso639_3",
        "iso639_aliases",
        "iso3166_3",
        "endonym",
        "script_class",
        "sample_text",
    ];
    for (k, (line_no, _)) in fields {
        assert!(
            allowed.contains(&k.as_str()),
            "language_registry.toml:{line_no}: unknown key `{k}` in [[language]]"
        );
    }
    let get = |k: &str| -> (usize, &str) {
        let (line_no, v) = fields
            .get(k)
            .unwrap_or_else(|| panic!("language_registry.toml: missing `{k}` in [[language]]"));
        (*line_no, v.as_str())
    };

    let (code_ln, code_val) = get("code");
    let code = parse_toml_string(code_val, &format!("line {code_ln} language.code"));
    let (region_ln, region_val) = get("default_region");
    let default_region =
        parse_toml_string(region_val, &format!("line {region_ln} language.default_region"));
    let (iso639_ln, iso639_val) = get("iso639_3");
    let iso639_3 = parse_toml_string(iso639_val, &format!("line {iso639_ln} language.iso639_3"));
    let iso639_aliases = match fields.get("iso639_aliases") {
        Some((ln, v)) => parse_toml_string_array(v, &format!("line {ln} language.iso639_aliases")),
        None => Vec::new(),
    };
    let (iso3166_ln, iso3166_val) = get("iso3166_3");
    let iso3166_3 =
        parse_toml_string(iso3166_val, &format!("line {iso3166_ln} language.iso3166_3"));
    let (endonym_ln, endonym_val) = get("endonym");
    let endonym = parse_toml_string(endonym_val, &format!("line {endonym_ln} language.endonym"));
    let (script_ln, script_val) = get("script_class");
    let script_class =
        parse_toml_string(script_val, &format!("line {script_ln} language.script_class"));
    let (sample_ln, sample_val) = get("sample_text");
    let sample_text =
        parse_toml_string(sample_val, &format!("line {sample_ln} language.sample_text"));

    languages.push(RawLanguage {
        code,
        default_region,
        iso639_3,
        iso639_aliases,
        iso3166_3,
        endonym,
        script_class,
        sample_text,
    });
}

fn scan_array_brackets(s: &str) -> (i32, bool) {
    let mut depth: i32 = 0;
    let mut in_quotes = false;
    let mut escaped = false;
    for ch in s.chars() {
        if escaped {
            escaped = false;
            continue;
        }
        match ch {
            '\\' if in_quotes => escaped = true,
            '"' => in_quotes = !in_quotes,
            '[' if !in_quotes => depth += 1,
            ']' if !in_quotes => depth -= 1,
            _ => {}
        }
    }
    (depth, in_quotes)
}

fn parse_registry(raw: &str) -> RegistryFile {
    let mut schema_version: Option<u32> = None;
    let mut in_language = false;
    let mut current_fields: BTreeMap<String, (usize, String)> = BTreeMap::new();
    let mut languages: Vec<RawLanguage> = Vec::new();
    let mut pending_array: Option<(String, usize, String, i32)> = None;

    for (line_idx, raw_line) in raw.lines().enumerate() {
        let line_no = line_idx + 1;
        let line = strip_toml_comment(raw_line).trim();
        if line.is_empty() {
            continue;
        }
        if let Some((key, start_ln, mut buf, mut depth)) = pending_array.take() {
            let (delta, unclosed) = scan_array_brackets(line);
            assert!(
                !unclosed,
                "language_registry.toml:{line_no}: unterminated string literal in array `{key}`"
            );
            buf.push('\n');
            buf.push_str(line);
            depth += delta;
            if depth <= 0 {
                current_fields.insert(key, (start_ln, buf));
            } else {
                pending_array = Some((key, start_ln, buf, depth));
            }
            continue;
        }
        if line.starts_with('[') {
            assert!(
                line.starts_with("[[") && line.ends_with("]]"),
                "language_registry.toml:{line_no}: expected `[[language]]`, got `{line}`"
            );
            let header = line[2..line.len() - 2].trim();
            assert!(
                header == "language",
                "language_registry.toml:{line_no}: unknown table section `[[{header}]]`"
            );
            if in_language {
                flush_language(&current_fields, &mut languages);
                current_fields.clear();
            }
            in_language = true;
            continue;
        }
        let Some((k, v)) = line.split_once('=') else {
            panic!("language_registry.toml:{line_no}: expected `key = value`, got `{line}`");
        };
        let key = k.trim();
        let val = v.trim();
        assert!(
            is_valid_bare_key(key),
            "language_registry.toml:{line_no}: invalid key `{key}`"
        );
        if !in_language {
            assert!(
                key == "schema_version",
                "language_registry.toml:{line_no}: unknown top-level key `{key}`"
            );
            let sv = parse_toml_u32(val, &format!("line {line_no} schema_version"));
            assert!(
                schema_version.replace(sv).is_none(),
                "language_registry.toml:{line_no}: duplicate schema_version"
            );
        } else {
            assert!(
                !current_fields.contains_key(key),
                "language_registry.toml:{line_no}: duplicate key `{key}` in [[language]]"
            );
            if val.starts_with('[') {
                let (depth, unclosed) = scan_array_brackets(val);
                if !unclosed && depth > 0 {
                    pending_array = Some((key.to_string(), line_no, val.to_string(), depth));
                    continue;
                }
            }
            current_fields.insert(key.to_string(), (line_no, val.to_string()));
        }
    }
    if let Some((key, start_ln, _, _)) = pending_array {
        panic!("language_registry.toml:{start_ln}: unclosed array for `{key}`");
    }
    if in_language {
        flush_language(&current_fields, &mut languages);
    }

    let schema_version = schema_version
        .unwrap_or_else(|| panic!("language_registry.toml: missing `schema_version`"));
    RegistryFile {
        schema_version,
        language: languages,
    }
}

fn main() {
    println!("cargo:rerun-if-changed=language_registry.toml");
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let raw = fs::read_to_string(manifest_dir.join("language_registry.toml"))
        .expect("read language_registry.toml");
    let registry = parse_registry(&raw);
    assert_eq!(registry.schema_version, 1, "expected schema_version = 1");
    assert!(
        !registry.language.is_empty(),
        "language_registry.toml must not be empty"
    );

    let mut seen_tags = BTreeSet::new();
    let mut out = String::from("// AUTO-GENERATED from language_registry.toml. DO NOT EDIT.\n");
    out.push_str("pub const LANGUAGE_REGISTRY: &[LanguageSpec] = &[\n");

    for lang in &registry.language {
        assert!(
            lang.code.len() == 2 && lang.code.bytes().all(|b| b.is_ascii_lowercase()),
            "invalid code `{}`",
            lang.code
        );
        assert!(
            lang.default_region.len() == 2
                && lang.default_region.bytes().all(|b| b.is_ascii_uppercase()),
            "invalid default_region `{}` for `{}`",
            lang.default_region,
            lang.code
        );
        assert!(
            lang.iso639_3.len() == 3 && lang.iso639_3.bytes().all(|b| b.is_ascii_lowercase()),
            "invalid iso639_3 `{}` for `{}`",
            lang.iso639_3,
            lang.code
        );
        assert!(
            lang.iso3166_3.len() == 3 && lang.iso3166_3.bytes().all(|b| b.is_ascii_uppercase()),
            "invalid iso3166_3 `{}` for `{}`",
            lang.iso3166_3,
            lang.code
        );
        assert!(
            !lang.endonym.trim().is_empty(),
            "empty endonym for `{}`",
            lang.code
        );
        assert!(
            !lang.sample_text.trim().is_empty(),
            "empty sample_text for `{}`",
            lang.code
        );

        for tag in std::iter::once(lang.code.as_str())
            .chain(std::iter::once(lang.iso639_3.as_str()))
            .chain(lang.iso639_aliases.iter().map(String::as_str))
        {
            assert!(
                (2..=3).contains(&tag.len()) && tag.bytes().all(|b| b.is_ascii_lowercase()),
                "invalid language tag `{tag}` for `{}`",
                lang.code
            );
            assert!(seen_tags.insert(tag.to_owned()), "duplicate language tag `{tag}`");
        }

        let script = match lang.script_class.as_str() {
            "cjk" => "ScriptClass::Cjk",
            "spaced" => "ScriptClass::Spaced",
            "unspaced_seasia" => "ScriptClass::UnspacedSeasia",
            "rtl" => "ScriptClass::Rtl",
            other => panic!("invalid script_class `{other}` for `{}`", lang.code),
        };
        let bcp47 = format!("{}-{}", lang.code, lang.default_region);
        let aliases: Vec<String> = lang.iso639_aliases.iter().map(|a| format!("{a:?}")).collect();

        writeln!(
            out,
            "    LanguageSpec {{ code: {:?}, default_region: {:?}, bcp47: {:?}, iso639_3: {:?}, iso639_aliases: &[{}], iso3166_3: {:?}, endonym: {:?}, script_class: {script}, sample_text: {:?} }},",
            lang.code,
            lang.default_region,
            bcp47,
            lang.iso639_3,
            aliases.join(", "),
            lang.iso3166_3,
            lang.endonym,
            lang.sample_text,
        )
        .unwrap();
    }

    out.push_str("];\n");
    fs::write(out_dir.join("language_registry_gen.rs"), out)
        .expect("write language_registry_gen.rs");
}
