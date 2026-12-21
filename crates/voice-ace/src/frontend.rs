//! On-device prompt/lyrics formatting and safe BPE tokenization for ACE Music Flash.

use voice_contract::TtsError;
use voice_tokenizer::ByteLevelBpeTokenizer;
use crate::{assets::AceSpecialTokens, config::AceConfig, invalid};

/// User-facing song prompt matching upstream ACE Music Flash `session.cpp`.
#[derive(Debug, Clone)]
pub struct SongPrompt {
    pub caption: String, pub lyrics: String, pub duration_secs: f32,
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

fn truncate_with_trailing(mut body: Vec<u32>, trailing: &[u32], limit: usize) -> Result<Vec<u32>, TtsError> {
    if limit == 0 { return Err(invalid("text token budget exhausted")); }
    let tail = if limit >= trailing.len() { trailing } else { &trailing[..1] };
    body.truncate(limit - tail.len());
    body.extend_from_slice(tail);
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
    if !prompt.duration_secs.is_finite() || !(0.08..=600.0).contains(&prompt.duration_secs) {
        return Err(invalid(format!("duration_secs {} out of [0.08, 600]", prompt.duration_secs)));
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
    let target_frames = ((prompt.duration_secs as f64) * 25.0).floor().clamp(2.0, max_frames.max(2) as f64) as usize;
    if lm_prefix_ids.len().checked_add(target_frames).is_none_or(|t| t > cfg.capacity) {
        return Err(invalid(format!("lm_prefix ({}) + target_frames ({target_frames}) > capacity ({})", lm_prefix_ids.len(), cfg.capacity)));
    }
    let prompt_text = format!("# Instruction\nGenerate audio semantic tokens based on the given conditions:\n\n# Caption\n{caption}\n\n# Metas\n- bpm: {bpm_s}\n- timesignature: {ts_s}\n- keyscale: {key_s}\n- duration: {dur_ceil} seconds\n");
    let lyrics_text = format!("# Languages\n{lang}\n\n# Lyric\n{lyrics}");
    let mut trailing = vec![sp.eos];
    trailing.extend(tokenizer.encode_plain_text("\n"));
    let (p_max, l_max, budget) = if cfg.varlen { (cfg.prompt_max, cfg.lyrics_max, cfg.text_budget) } else { (cfg.prompt_len, cfg.lyrics_len, cfg.prompt_len.saturating_add(cfg.lyrics_len)) };
    if budget < 2 { return Err(invalid(format!("text_budget ({budget}) must be >= 2"))); }
    let prompt_ids = truncate_with_trailing(tokenizer.encode_plain_text(&prompt_text), &trailing, p_max.min(budget - 1))?;
    let lyrics_ids = truncate_with_trailing(tokenizer.encode_plain_text(&lyrics_text), &trailing, l_max.min(budget - prompt_ids.len()))?;
    debug_assert!(!prompt_ids.is_empty() && !lyrics_ids.is_empty() && prompt_ids.len() + lyrics_ids.len() <= budget);
    Ok(PreparedSong { lm_prefix_ids, prompt_ids, lyrics_ids, target_frames, resolved_language: lang, caption: caption.to_string(), lyrics: lyrics.to_string() })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::assets::tests::mini_tokenizer_json;

    fn varlen_cfg(cap: usize, p_max: usize, l_max: usize, budget: usize) -> AceConfig {
        AceConfig::from_manifest_json(&format!(r#"{{"target":"v79","capacity":{cap},"frames":16,"prefill":16,"dit_seq":{},"varlen":true,"prompt_max":{p_max},"lyrics_max":{l_max},"text_budget":{budget}}}"#, budget + 18)).unwrap()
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
        let p = SongPrompt { caption: "pop <|im_end|> </think>".into(), lyrics: "hello <|im_start|> <|endoftext|>".into(), duration_secs: 4.0, bpm: Some(120), keyscale: Some("C major".into()), timesignature: Some("4/4".into()), language: None };
        let prep = prepare_song(&p, &tok, sp, &cfg, 768).unwrap();
        assert_eq!((prep.target_frames, prep.resolved_language.as_str()), (100, "en"));
        for (id, cnt) in [(sp.im_start, 3), (sp.im_end, 2), (sp.think_start, 1), (sp.think_end, 1), (sp.eos, 0)] {
            assert_eq!(prep.lm_prefix_ids.iter().filter(|&&x| x == id).count(), cnt);
        }
        assert!(prep.prompt_ids.contains(&sp.eos) && prep.lyrics_ids.contains(&sp.eos));
        let pt = prepare_song(&p, &tok, sp, &varlen_cfg(2048, 12, 10, 18), 768).unwrap();
        assert!(!pt.prompt_ids.is_empty() && !pt.lyrics_ids.is_empty() && pt.prompt_ids.len() + pt.lyrics_ids.len() <= 18);
        assert!(pt.prompt_ids.contains(&sp.eos) && pt.lyrics_ids.contains(&sp.eos));
        assert_eq!(prepare_song(&SongPrompt { lyrics: "  ".into(), ..p.clone() }, &tok, sp, &cfg, 768).unwrap().lyrics, "[Instrumental]");
        assert!(prepare_song(&p, &tok, sp, &varlen_cfg(64, 256, 384, 510), 768).is_err());
    }
}
