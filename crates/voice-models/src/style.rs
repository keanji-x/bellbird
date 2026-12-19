//! Curated native voice style / pace control presets and input sanitization.
//!
//! VoxCPM2 natively understands `({control})text` instructions placed inside its
//! `[103, ref_audio, 104, control_tokens...]` reference-isolated KV prefix cache
//! with zero additional warm prefill latency and zero WSOLA audio stretching.

/// Maximum character count accepted for a sanitized style/pace control instruction.
pub const MAX_CONTROL_PROMPT_CHARS: usize = 64;

/// Hard upper bound on tokenized `({control})` prefix tokens (including enclosing parentheses)
/// for cold-start Voice Design and `KV >= 512` / CPU paths. Fits a full 64-char CJK prompt.
pub const MAX_CONTROL_PROMPT_TOKENS: usize = 80;

/// Tighter token bound for delivery style prompts stacked on top of a 30-patch reference audio
/// prefix inside a 256-slot static HTP LM KV window (`30 + 2 + 48 = 80`, leaving 176 slots for
/// text tokens and audio decode patches).
pub const MAX_COMPACT_DELIVERY_PROMPT_TOKENS: usize = 48;

/// Identifier of the built-in neutral preset (no control tag injected).
pub const DEFAULT_STYLE_PRESET_ID: &str = "natural";

/// Built-in curated speaking style / pace preset (Single Source of Truth in Rust).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StylePreset {
    pub id: &'static str,
    pub display_name: &'static str,
    /// Clean semantic instruction WITHOUT enclosing parentheses (empty for neutral).
    pub control_prompt: &'static str,
    pub description: &'static str,
}

const BUILTIN_STYLE_PRESETS: &[StylePreset] = &[
    StylePreset {
        id: "natural",
        display_name: "标准自然",
        control_prompt: "",
        description: "原生态播音节奏，无额外控制词",
    },
    StylePreset {
        id: "brisk",
        display_name: "轻快流畅",
        control_prompt: "语速偏快，自然流畅",
        description: "略微提速的日常听书节奏（实测约 1.10×）",
    },
    StylePreset {
        id: "fast_crisp",
        display_name: "紧凑利落",
        control_prompt: "语速很快，紧凑利落",
        description: "自然快读且节省 14%–23% 算力（实测约 1.17×–1.30×）",
    },
    StylePreset {
        id: "calm_low",
        display_name: "沉稳低声",
        control_prompt: "沉稳克制，语调低沉舒缓",
        description: "适合睡前、悬疑与长篇旁白",
    },
    StylePreset {
        id: "warm_gentle",
        display_name: "温暖舒缓",
        control_prompt: "温柔舒缓，娓娓道来",
        description: "适合散文、情感与轻松故事",
    },
];

/// Return the curated built-in style presets exposed to clients.
pub fn builtin_style_presets() -> &'static [StylePreset] {
    BUILTIN_STYLE_PRESETS
}

/// Look up a built-in style preset by stable `id`.
pub fn find_builtin_style_preset(id: &str) -> Option<&'static StylePreset> {
    BUILTIN_STYLE_PRESETS.iter().find(|p| p.id == id)
}

/// Sanitize a caller-provided style/pace control instruction.
///
/// - Strips ASCII/CJK parentheses (`(`, `)`, `（`, `）`), special-token delimiters (`<`, `>`, `|`),
///   and control/newline characters so user input can never break `({control})text` framing or
///   mimic tokenizer control tags.
/// - Collapses runs of Unicode whitespace (including NBSP `\u{00A0}`) into a single ASCII space
///   and trims ends.
/// - Caps length to [`MAX_CONTROL_PROMPT_CHARS`] Unicode scalar characters.
/// - Returns `None` when the sanitized result is empty (equivalent to neutral reading).
pub fn sanitize_control_prompt(raw: &str) -> Option<String> {
    let mut out = String::with_capacity(raw.len().min(MAX_CONTROL_PROMPT_CHARS * 3));
    let mut chars_written = 0usize;
    let mut pending_space = false;

    for ch in raw.chars() {
        if matches!(ch, '(' | ')' | '（' | '）' | '<' | '>' | '|') || ch.is_control() {
            if chars_written > 0 {
                pending_space = true;
            }
            continue;
        }
        if ch.is_whitespace() {
            if chars_written > 0 {
                pending_space = true;
            }
            continue;
        }
        if pending_space {
            if chars_written + 1 >= MAX_CONTROL_PROMPT_CHARS {
                break;
            }
            out.push(' ');
            chars_written += 1;
            pending_space = false;
        }
        if chars_written >= MAX_CONTROL_PROMPT_CHARS {
            break;
        }
        out.push(ch);
        chars_written += 1;
    }

    if out.is_empty() {
        None
    } else {
        Some(out)
    }
}

/// Format a raw style instruction into VoxCPM2's canonical `({control})` prefix tag.
/// Returns `None` if the sanitized instruction is empty.
pub fn format_voxcpm2_control_tag(raw: &str) -> Option<String> {
    sanitize_control_prompt(raw).map(|clean| format!("({clean})"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builtin_presets_have_unique_ids_valid_prompts_and_bmp_strings() {
        let presets = builtin_style_presets();
        assert!(!presets.is_empty());
        assert!(find_builtin_style_preset(DEFAULT_STYLE_PRESET_ID).is_some());
        let mut ids = std::collections::HashSet::new();
        for preset in presets {
            assert!(ids.insert(preset.id), "duplicate preset id: {}", preset.id);
            assert!(!preset.display_name.is_empty());
            // Keep built-in JSON strictly BMP so JNI `NewStringUTF` never encounters surrogates.
            for field in [
                preset.id,
                preset.display_name,
                preset.control_prompt,
                preset.description,
            ] {
                assert!(
                    field.chars().all(|ch| (ch as u32) <= 0xFFFF),
                    "non-BMP char in built-in preset {}: {field}",
                    preset.id
                );
            }
            if preset.id == DEFAULT_STYLE_PRESET_ID {
                assert!(preset.control_prompt.is_empty());
            } else {
                let sanitized = sanitize_control_prompt(preset.control_prompt)
                    .expect("non-default preset must sanitize to non-empty prompt");
                assert_eq!(sanitized, preset.control_prompt);
            }
        }
    }

    #[test]
    fn sanitize_strips_brackets_special_delims_nbsp_and_caps_length() {
        assert_eq!(sanitize_control_prompt(""), None);
        assert_eq!(sanitize_control_prompt("   () （） <>| \u{00A0}\u{2007}\u{202F}\n\t "), None);
        assert_eq!(
            sanitize_control_prompt(" (语速很快，紧凑利落)\n "),
            Some("语速很快，紧凑利落".to_string())
        );
        assert_eq!(
            sanitize_control_prompt("（fast）\u{00A0}speaking\tpace"),
            Some("fast speaking pace".to_string())
        );
        assert_eq!(
            sanitize_control_prompt("<|audio_start|>温柔</s>"),
            Some("audio_start 温柔 /s".to_string())
        );
        assert_eq!(
            format_voxcpm2_control_tag("语速偏快，自然流畅"),
            Some("(语速偏快，自然流畅)".to_string())
        );

        let long = "一".repeat(MAX_CONTROL_PROMPT_CHARS + 1);
        let capped = sanitize_control_prompt(&long).unwrap();
        assert_eq!(capped.chars().count(), MAX_CONTROL_PROMPT_CHARS);
    }
}
