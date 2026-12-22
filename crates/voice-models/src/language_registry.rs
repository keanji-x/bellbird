//! Single Source of Truth language registry generated from `crates/voice-models/language_registry.toml`.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScriptClass {
    Cjk,
    Spaced,
    UnspacedSeasia,
    Rtl,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LanguageSpec {
    pub code: &'static str,
    pub default_region: &'static str,
    pub bcp47: &'static str,
    pub iso639_3: &'static str,
    pub iso639_aliases: &'static [&'static str],
    pub iso3166_3: &'static str,
    pub endonym: &'static str,
    pub script_class: ScriptClass,
    pub sample_text: &'static str,
}

include!(concat!(env!("OUT_DIR"), "/language_registry_gen.rs"));

fn extract_primary_subtag(raw: &str) -> &str {
    let trimmed = raw.trim();
    match trimmed.find(['-', '_']) {
        Some(idx) => &trimmed[..idx],
        None => trimmed,
    }
}

/// Look up a registered language by canonical code (`"th"`), ISO-639-3 (`"tha"`),
/// alias (`"cmn"`, `"fil"`, `"iw"`, `"in"`, `"nb"`, ...), or BCP-47 tag (`"th-TH"`, `"es_MX"`).
pub fn lookup_language(tag: &str) -> Option<&'static LanguageSpec> {
    let primary = extract_primary_subtag(tag);
    if primary.is_empty() {
        return None;
    }
    LANGUAGE_REGISTRY.iter().find(|entry| {
        entry.code.eq_ignore_ascii_case(primary)
            || entry.iso639_3.eq_ignore_ascii_case(primary)
            || entry
                .iso639_aliases
                .iter()
                .any(|alias| alias.eq_ignore_ascii_case(primary))
    })
}

/// Return `true` iff `code` is an exact canonical lowercase BCP-47 primary code in the registry.
pub fn is_registered_language(code: &str) -> bool {
    LANGUAGE_REGISTRY.iter().any(|entry| entry.code == code)
}

/// Return the default offline sample/preview text for `tag`, falling back to Simplified Chinese.
pub fn default_sample_text(tag: &str) -> &'static str {
    lookup_language(tag)
        .or_else(|| lookup_language("zh"))
        .map_or("", |entry| entry.sample_text)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registry_contains_all_30_voxcpm2_languages() {
        assert_eq!(LANGUAGE_REGISTRY.len(), 30);
        for code in [
            "zh", "en", "th", "es", "ja", "ko", "de", "fr", "vi", "id", "ar", "ru", "pt", "it",
            "tr", "pl", "nl", "hi", "ms", "tl", "sv", "da", "fi", "no", "el", "he", "sw", "my",
            "km", "lo",
        ] {
            assert!(
                is_registered_language(code),
                "missing language `{code}` in LANGUAGE_REGISTRY"
            );
        }
    }

    #[test]
    fn lookup_supports_codes_iso639_3_aliases_and_bcp47() {
        assert_eq!(lookup_language("th").map(|l| l.bcp47), Some("th-TH"));
        assert_eq!(lookup_language("tha").map(|l| l.code), Some("th"));
        assert_eq!(lookup_language("th-TH").map(|l| l.iso3166_3), Some("THA"));
        assert_eq!(lookup_language("cmn").map(|l| l.code), Some("zh"));
        assert_eq!(lookup_language("fil").map(|l| l.code), Some("tl"));
        assert_eq!(lookup_language("iw").map(|l| l.code), Some("he"));
        assert_eq!(lookup_language("in").map(|l| l.code), Some("id"));
        assert_eq!(lookup_language("nb-NO").map(|l| l.code), Some("no"));
        assert_eq!(lookup_language("es_MX").map(|l| l.code), Some("es"));
        assert!(lookup_language("xx").is_none());
        assert!(lookup_language("").is_none());
    }

    #[test]
    fn sample_text_resolves_thai_english_spanish_and_fallback() {
        assert!(default_sample_text("th").contains("สายลม"));
        assert!(default_sample_text("en-GB").starts_with("The evening breeze"));
        assert!(default_sample_text("es-MX").starts_with("La brisa"));
        assert!(default_sample_text("unknown").starts_with("夜色如墨"));
    }
}
