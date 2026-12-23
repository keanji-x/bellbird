use std::collections::BTreeSet;
use std::env;
use std::fmt::Write as _;
use std::fs;
use std::path::PathBuf;

use serde::Deserialize;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RegistryFile {
    schema_version: u32,
    language: Vec<RawLanguage>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawLanguage {
    code: String,
    default_region: String,
    iso639_3: String,
    #[serde(default)]
    iso639_aliases: Vec<String>,
    iso3166_3: String,
    endonym: String,
    script_class: String,
    sample_text: String,
}

fn main() {
    println!("cargo:rerun-if-changed=language_registry.toml");
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let raw = fs::read_to_string(manifest_dir.join("language_registry.toml"))
        .expect("read language_registry.toml");
    let registry: RegistryFile =
        toml::from_str(&raw).expect("parse crates/voice-models/language_registry.toml");
    assert_eq!(registry.schema_version, 1, "expected schema_version = 1");
    assert!(!registry.language.is_empty(), "language_registry.toml must not be empty");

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
        assert!(!lang.endonym.trim().is_empty(), "empty endonym for `{}`", lang.code);
        assert!(!lang.sample_text.trim().is_empty(), "empty sample_text for `{}`", lang.code);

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
