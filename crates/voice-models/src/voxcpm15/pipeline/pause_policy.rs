//! Per-sentence style control selection and pause-rate scaling heuristics.

use super::anchor::VoiceAnchorMode;

/// Resolve per-sentence static control prompt for the active [`VoiceAnchorMode`].
///
/// Never apply the baked design a second time during playback.
pub(crate) fn select_sentence_control_for_mode(
    anchor_mode: VoiceAnchorMode,
    is_custom_voice: bool,
    fallback_control: Option<&str>,
) -> Option<String> {
    if anchor_mode == VoiceAnchorMode::VoiceDesignPreview && !is_custom_voice {
        return None;
    }
    fallback_control.map(str::to_owned)
}

fn has_ascii_word(lower: &str, word: &str) -> bool {
    lower
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '_' && c != '\'')
        .any(|tok| tok == word)
}

fn has_ascii_phrase(lower: &str, w1: &str, w2: &str) -> bool {
    let mut prev: Option<&str> = None;
    for tok in lower
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '_' && c != '\'')
        .filter(|t| !t.is_empty())
    {
        if prev == Some(w1) && tok == w2 {
            return true;
        }
        prev = Some(tok);
    }
    false
}

/// Compute the effective speed multiplier used to tighten inter-sentence pauses.
///
/// - Only infers pause tightening from `control_prompt` on VoxCPM2 when `speech_rate` is near
///   native `1.0x` (`(speech_rate - 1.0).abs() < 0.05`) so explicit slow (`0.8x`) or fast
///   (`1.5x`) rates are never overridden.
/// - Skips inference when negation or slow cues (`不快`, `不要加快`, `别加快`, `慢`, `缓`,
///   `not`, `don't`, `never`, `no`, `without`, `slow`, etc.) appear, checks mild/brisk cues
///   (`slightly faster`, `语速偏快`, `轻快`, `brisk`) BEFORE strong fast cues (`语速很快`,
///   `语速极快`, `紧凑`, `fast`), and matches ASCII words/phrases cleanly.
pub(crate) fn effective_pause_scale_rate(
    speech_rate: f32,
    is_v2: bool,
    control_prompt: Option<&str>,
) -> f32 {
    if !speech_rate.is_finite() || !is_v2 || (speech_rate - 1.0).abs() >= 0.05 {
        return speech_rate;
    }
    let Some(ctrl) = control_prompt.map(str::trim).filter(|s| !s.is_empty()) else {
        return speech_rate;
    };
    let lower = ctrl.to_ascii_lowercase();

    // Reject negation or slow/gentle cues first so negated or slow prompts never tighten pauses.
    if ctrl.contains("不快")
        || ctrl.contains("不要快")
        || ctrl.contains("别快")
        || ctrl.contains("不要加快")
        || ctrl.contains("别加快")
        || ctrl.contains("别太快")
        || ctrl.contains("不太快")
        || ctrl.contains("不要太快")
        || ctrl.contains("不急")
        || ctrl.contains("慢")
        || ctrl.contains("缓")
        || ctrl.contains("舒缓")
        || ctrl.contains("轻柔")
        || ctrl.contains("柔和")
        || has_ascii_word(&lower, "not")
        || has_ascii_word(&lower, "don't")
        || has_ascii_word(&lower, "dont")
        || has_ascii_word(&lower, "never")
        || has_ascii_word(&lower, "no")
        || has_ascii_word(&lower, "without")
        || has_ascii_word(&lower, "slow")
        || has_ascii_word(&lower, "slower")
        || has_ascii_word(&lower, "slowly")
    {
        return speech_rate;
    }

    // Check mild/brisk cues BEFORE fast cues (so `"slightly faster"` -> 1.15, not 1.30).
    if ctrl.contains("语速偏快")
        || ctrl.contains("略快")
        || ctrl.contains("轻快")
        || ctrl.contains("稍快")
        || ctrl.contains("加快")
        || has_ascii_phrase(&lower, "slightly", "faster")
        || has_ascii_phrase(&lower, "slightly", "fast")
        || has_ascii_word(&lower, "brisk")
        || has_ascii_word(&lower, "faster")
        || has_ascii_word(&lower, "quick")
    {
        return 1.15;
    }

    // Strong fast-pace cues (~1.30x pause tightening).
    if ctrl.contains("语速很快")
        || ctrl.contains("语速极快")
        || ctrl.contains("紧凑")
        || ctrl.contains("飞快")
        || has_ascii_word(&lower, "fast_crisp")
        || has_ascii_phrase(&lower, "very", "fast")
        || has_ascii_word(&lower, "fast")
    {
        return 1.30;
    }

    speech_rate
}
