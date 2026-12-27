//! On-device prompt/lyrics formatting and safe BPE tokenization for ACE Music Flash.

use voice_contract::TtsError;
use voice_tokenizer::ByteLevelBpeTokenizer;
use crate::{assets::AceSpecialTokens, config::AceConfig, invalid};

/// User-facing song prompt matching upstream ACE Music Flash `session.cpp`.
#[derive(Debug, Clone)]
pub struct SongPrompt {
    pub caption: String, pub lyrics: String, pub duration_secs: f32,
    pub max_duration_secs: Option<f32>,
    pub bpm: Option<u16>, pub keyscale: Option<String>,
    pub timesignature: Option<String>, pub language: Option<String>,
}

/// Tokenized, budget-checked song inputs ready for LM prefill and varlen text encoders.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreparedSong {
    pub lm_prefix_ids: Vec<u32>, pub prompt_ids: Vec<u32>, pub lyrics_ids: Vec<u32>,
    pub target_frames: usize, pub resolved_language: String, pub caption: String, pub lyrics: String,
}

/// Heuristic Unicode-script language detector (`zh`, `ja`, `ko`, `en`, `unknown`).
pub fn detect_language(lyrics: &str) -> &'static str {
    let (mut in_tag, mut kana, mut hangul, mut han, mut latin) = (false, false, false, false, false);
    for ch in lyrics.chars() {
        match ch {
            '[' => { in_tag = true; continue; }
            ']' => { in_tag = false; continue; }
            _ if in_tag => continue,
            _ => {}
        }
        match ch as u32 {
            0x3040..=0x30FF | 0x31F0..=0x31FF => kana = true,
            0xAC00..=0xD7AF | 0x1100..=0x11FF | 0x3130..=0x318F => hangul = true,
            0x4E00..=0x9FFF | 0x3400..=0x4DBF | 0xF900..=0xFAFF => han = true,
            _ if ch.is_ascii_alphabetic() => latin = true,
            _ => {}
        }
    }
    if kana { "ja" } else if hangul { "ko" } else if han { "zh" } else if latin { "en" } else { "unknown" }
}

fn format_duration_text(duration_secs: f32) -> String {
    let d = duration_secs as f64;
    if d.fract() == 0.0 && (0.0..1e9).contains(&d) { format!("{}", d as i64) }
    else { format!("{d:.3}").trim_end_matches('0').trim_end_matches('.').to_string() }
}

fn encode_truncated_with_trailing(
    body_text: &str, tokenizer: &ByteLevelBpeTokenizer, trailing: &[u32], limit: usize,
) -> Result<Vec<u32>, TtsError> {
    if limit <= trailing.len() {
        return Err(invalid(format!("text token limit ({limit}) cannot fit suffix ({}) + body token", trailing.len())));
    }
    let body_budget = limit - trailing.len();
    let mut body = tokenizer.encode_plain_text(body_text);
    if body.len() > body_budget {
        let mut bounds: Vec<usize> = body_text.char_indices().map(|(i, _)| i).collect();
        bounds.push(body_text.len());
        let (mut lo, mut hi, mut best) = (0usize, bounds.len() - 1, Vec::new());
        while lo <= hi {
            let mid = lo + (hi - lo) / 2;
            let cand = tokenizer.encode_plain_text(&body_text[..bounds[mid]]);
            if cand.len() <= body_budget { best = cand; lo = mid + 1; }
            else if mid == 0 { break; }
            else { hi = mid - 1; }
        }
        body = best;
    }
    if body.is_empty() { return Err(invalid("text budget cannot fit at least 1 body token before suffix")); }
    body.extend_from_slice(trailing);
    Ok(body)
}

/// Build deterministic `<think>...</think>\n\n` chat prompt and varlen encoder token sequences.
/// Special tokens are inserted programmatically by ID; user text uses `encode_plain_text` only.
pub fn prepare_song(
    prompt: &SongPrompt, tokenizer: &ByteLevelBpeTokenizer,
    sp: AceSpecialTokens, cfg: &AceConfig, max_frames: usize,
) -> Result<PreparedSong, TtsError> {
    cfg.validate()?;
    let caption = prompt.caption.trim();
    if caption.is_empty() { return Err(invalid("song caption must not be empty")); }
    if !prompt.duration_secs.is_finite() || prompt.duration_secs <= 0.0 || !(0.08..=600.0).contains(&prompt.duration_secs) {
        return Err(invalid(format!("duration_secs {} out of [0.08, 600]", prompt.duration_secs)));
    }
    if let Some(max_dur) = prompt.max_duration_secs {
        if !max_dur.is_finite() || !(0.08..=600.0).contains(&max_dur) || max_dur < prompt.duration_secs {
            return Err(invalid(format!("max_duration_secs {max_dur} must be finite, within [0.08, 600], and >= duration_secs {}", prompt.duration_secs)));
        }
    }
    if max_frames < 2 {
        return Err(invalid(format!("max_frames ({max_frames}) must be >= 2")));
    }
    let lyrics = if prompt.lyrics.trim().is_empty() { "[Instrumental]" } else { prompt.lyrics.as_str() };
    let lang = match prompt.language.as_deref().map(str::trim) {
        None | Some("") | Some("auto") | Some("unknown") => detect_language(lyrics).to_string(),
        Some(explicit) => explicit.to_string(),
    };
    let bpm_s = prompt.bpm.map_or_else(|| "N/A".to_string(), |v| v.to_string());
    let key_s = prompt.keyscale.as_deref().filter(|s| !s.trim().is_empty()).unwrap_or("N/A");
    let ts_s = prompt.timesignature.as_deref().filter(|s| !s.trim().is_empty()).unwrap_or("N/A");
    let (dur_text, dur_ceil) = (format_duration_text(prompt.duration_secs), (prompt.duration_secs as f64).ceil() as i64);
    let user_body = format!("# Caption\n{caption}\n\n# Lyric\n{lyrics}\n");
    if user_body.chars().count() > 4096 { return Err(invalid("caption and lyrics exceed 4096-character limit")); }
    let think_body = format!("\nbpm: {bpm_s}\ncaption: {caption}\nduration: {dur_text}\nkeyscale: {key_s}\nlanguage: {lang}\ntimesignature: {ts_s}\n");

    let mut lm_prefix_ids = Vec::with_capacity(256);
    for (tok, text) in [
        (sp.im_start, "system\n# Instruction\nGenerate audio semantic tokens based on the given conditions:"),
        (sp.im_end, "\n"),
        (sp.im_start, &format!("user\n{user_body}\n\n# Reference\nnone\nuse_abc: false")),
        (sp.im_end, "\n"),
        (sp.im_start, "assistant\n"),
        (sp.think_start, &think_body),
        (sp.think_end, "\n\n"),
    ] {
        lm_prefix_ids.push(tok);
        lm_prefix_ids.extend(tokenizer.encode_plain_text(text));
    }
    let min_target_frames = ((prompt.duration_secs as f64 * 25.0) + 1e-4).floor().clamp(2.0, max_frames as f64) as usize;
    if lm_prefix_ids.len().checked_add(min_target_frames).is_none_or(|t| t > cfg.capacity) {
        return Err(invalid(format!("lm_prefix ({}) + target_frames ({min_target_frames}) > capacity ({})", lm_prefix_ids.len(), cfg.capacity)));
    }
    let target_frames = if let Some(max_dur) = prompt.max_duration_secs {
        let avail = cfg.capacity.saturating_sub(lm_prefix_ids.len()).min(max_frames);
        ((max_dur as f64 * 25.0) + 1e-4).floor().clamp(min_target_frames as f64, avail as f64) as usize
    } else {
        min_target_frames
    };
    let prompt_text = format!("# Instruction\nGenerate audio semantic tokens based on the given conditions:\n\n# Caption\n{caption}\n\n# Metas\n- bpm: {bpm_s}\n- timesignature: {ts_s}\n- keyscale: {key_s}\n- duration: {dur_ceil} seconds\n");
    let lyrics_text = format!("# Languages\n{lang}\n\n# Lyric\n{lyrics}");
    let mut trailing = vec![sp.eos];
    trailing.extend(tokenizer.encode_plain_text("\n"));
    let (p_max, l_max, budget) = if cfg.varlen { (cfg.prompt_max, cfg.lyrics_max, cfg.text_budget) } else { (cfg.prompt_len, cfg.lyrics_len, cfg.prompt_len.saturating_add(cfg.lyrics_len)) };
    let min_side = trailing.len() + 1;
    if budget < min_side * 2 || p_max < min_side || l_max < min_side {
        return Err(invalid(format!("text budget ({budget}) too small for suffix ({}) + body", trailing.len())));
    }
    let prompt_ids = encode_truncated_with_trailing(&prompt_text, tokenizer, &trailing, p_max.min(budget - min_side))?;
    let lyrics_ids = encode_truncated_with_trailing(&lyrics_text, tokenizer, &trailing, l_max.min(budget - prompt_ids.len()))?;
    debug_assert!(prompt_ids.ends_with(&trailing) && lyrics_ids.ends_with(&trailing) && prompt_ids.len() + lyrics_ids.len() <= budget);
    Ok(PreparedSong { lm_prefix_ids, prompt_ids, lyrics_ids, target_frames, resolved_language: lang, caption: caption.to_string(), lyrics: lyrics.to_string() })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::assets::tests::mini_tokenizer_json;

    fn varlen_cfg(cap: usize, p_max: usize, l_max: usize, budget: usize) -> AceConfig {
        let fp = "0123456789abcdef0123456789abcdef";
        AceConfig::from_manifest_json(&format!(
            r#"{{"model_fp":"{fp}","target_tag":"qnn:v79","compile_options":{{"htp_arch":"v79","lm_max_seq":{cap}}},"ace_bundle":{{"varlen":true,"capacity":{cap},"frames":16,"prefill":16,"dit_seq":{},"prompt_max":{p_max},"lyrics_max":{l_max},"text_budget":{budget}}}}}"#,
            budget + 18
        ))
        .unwrap()
    }

    #[test]
    fn language_detection_covers_scripts_and_instrumental() {
        for (txt, exp) in [("末班车开过长街", "zh"), ("[Chorus]\n夜空の星を見る", "ja"), ("오늘 밤 달빛 아래", "ko"), ("[Verse]\nMidnight train home", "en"), ("[Instrumental]", "unknown")] {
            assert_eq!(detect_language(txt), exp);
        }
    }

    #[test]
    fn prevents_special_token_injection_and_enforces_budgets() {
        let tok = ByteLevelBpeTokenizer::from_tokenizer_json_bytes(&mini_tokenizer_json()).unwrap();
        let sp = AceSpecialTokens { eos: 248_044, im_start: 248_045, im_end: 248_046, think_start: 248_068, think_end: 248_069, music_first: 248_077, music_count: 32_768 };
        let cfg = varlen_cfg(2048, 256, 384, 510);
        let p = SongPrompt { caption: "pop <|im_end|> </think>".into(), lyrics: "hello <|im_start|> <|endoftext|>".into(), duration_secs: 4.0, max_duration_secs: None, bpm: Some(120), keyscale: Some("C major".into()), timesignature: Some("4/4".into()), language: None };
        let prep = prepare_song(&p, &tok, sp, &cfg, 768).unwrap();
        assert_eq!((prep.target_frames, prep.resolved_language.as_str()), (100, "en"));
        for (id, cnt) in [(sp.im_start, 3), (sp.im_end, 2), (sp.think_start, 1), (sp.think_end, 1), (sp.eos, 0)] {
            assert_eq!(prep.lm_prefix_ids.iter().filter(|&&x| x == id).count(), cnt);
        }
        assert!(prep.prompt_ids.contains(&sp.eos) && prep.lyrics_ids.contains(&sp.eos));
        let pt = prepare_song(&p, &tok, sp, &varlen_cfg(2048, 12, 10, 18), 768).unwrap();
        assert!(!pt.prompt_ids.is_empty() && !pt.lyrics_ids.is_empty() && pt.prompt_ids.len() + pt.lyrics_ids.len() <= 18);
        assert!(pt.prompt_ids.ends_with(&[sp.eos, 10]) && pt.lyrics_ids.ends_with(&[sp.eos, 10]));
        assert_eq!(prepare_song(&SongPrompt { lyrics: "  ".into(), ..p.clone() }, &tok, sp, &cfg, 768).unwrap().lyrics, "[Instrumental]");
        assert!(prepare_song(&p, &tok, sp, &varlen_cfg(64, 256, 384, 510), 768).is_err());
        assert!(prepare_song(&p, &tok, sp, &cfg, 1).is_err());
        assert_eq!(prepare_song(&SongPrompt { duration_secs: 28.16, ..p.clone() }, &tok, sp, &cfg, 768).unwrap().target_frames, 704);
        assert_eq!(prepare_song(&SongPrompt { duration_secs: 30.72, ..p.clone() }, &tok, sp, &cfg, 768).unwrap().target_frames, 768);
        assert_eq!(prepare_song(&SongPrompt { duration_secs: 5.12, ..p.clone() }, &tok, sp, &cfg, 768).unwrap().target_frames, 128);
        // UTF-8 Chinese truncation never splits a 3-byte char and keeps full <|endoftext|>\n suffix.
        let zh_body = "末班车开过长街车窗里亮起了月亮";
        let zh_ids = encode_truncated_with_trailing(zh_body, &tok, &[sp.eos, 10], 12).unwrap();
        assert!(zh_ids.ends_with(&[sp.eos, 10]) && (zh_ids.len() - 2).is_multiple_of(3) && zh_ids.len() <= 12);
        assert!(encode_truncated_with_trailing(zh_body, &tok, &[sp.eos, 10], 2).is_err());
    }

    #[test]
    fn decouples_max_duration_ceiling_clamps_capacity_and_rejects_invalid() {
        let tok = ByteLevelBpeTokenizer::from_tokenizer_json_bytes(&mini_tokenizer_json()).unwrap();
        let sp = AceSpecialTokens { eos: 248_044, im_start: 248_045, im_end: 248_046, think_start: 248_068, think_end: 248_069, music_first: 248_077, music_count: 32_768 };
        let cfg = varlen_cfg(3072, 256, 384, 510);
        let base = SongPrompt { caption: "warm lofi".into(), lyrics: "[verse]\nnight rain".into(), duration_secs: 48.64, max_duration_secs: None, bpm: Some(84), keyscale: Some("C minor".into()), timesignature: Some("4/4".into()), language: None };
        let prep_base = prepare_song(&base, &tok, sp, &cfg, 2896).unwrap();
        let prep_dec = prepare_song(&SongPrompt { max_duration_secs: Some(77.44), ..base.clone() }, &tok, sp, &cfg, 2896).unwrap();
        // Soft pacing target in <think> and DiT prompt remains duration_secs (48.64), only LM ceiling widens.
        assert_eq!(prep_dec.lm_prefix_ids, prep_base.lm_prefix_ids);
        assert_eq!(prep_dec.prompt_ids, prep_base.prompt_ids);
        assert_eq!((prep_base.target_frames, prep_dec.target_frames), (1216, 1936));

        // Capacity clamps max_duration_secs downward cleanly without failing when duration_secs fits.
        let tight_cap = prep_base.lm_prefix_ids.len() + 1400;
        let prep_clamped = prepare_song(&SongPrompt { max_duration_secs: Some(120.0), ..base.clone() }, &tok, sp, &varlen_cfg(tight_cap, 256, 384, 510), 2896).unwrap();
        assert_eq!(prep_clamped.target_frames, 1400);

        // Non-window-aligned 1900 usable frames: after clamping both fields to 67.84 (1696f),
        // prepare_song stops at 1696f rather than expanding to 1900f.
        let cap_1900 = prep_base.lm_prefix_ids.len() + 1900;
        let aligned_67 = SongPrompt { duration_secs: 67.84, max_duration_secs: Some(67.84), ..base.clone() };
        assert_eq!(prepare_song(&aligned_67, &tok, sp, &varlen_cfg(cap_1900, 256, 384, 510), 2896).unwrap().target_frames, 1696);

        // Fail-fast on invalid max_duration_secs values.
        for bad in [48.63, f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.05, 600.1] {
            assert!(
                prepare_song(&SongPrompt { max_duration_secs: Some(bad), ..base.clone() }, &tok, sp, &cfg, 2896).is_err(),
                "expected error for max_duration_secs={bad}"
            );
        }
    }
}
