//! Model-agnostic Partial-End Line-Contiguous CTC-Blank Viterbi lyric aligner.
//!
//! Operates solely on row-major `[frames * tokens]` attention probability matrices
//! with zero external dependencies and zero `unsafe` code.

use std::fmt;

/// Empirically validated blank emission probability across EN/ZH/JA songs (68-150 BPM).
pub const DEFAULT_LYRIC_BLANK_PROB: f32 = 0.20;
/// Empirically validated causal lookahead shift in milliseconds.
pub const DEFAULT_LYRIC_LOOKAHEAD_MS: u32 = 700;
/// Maximum supported frame count (~10.9 min at 25 Hz).
pub const MAX_LYRIC_ALIGN_FRAMES: usize = 16_384;
/// Maximum supported lyric token count.
pub const MAX_LYRIC_ALIGN_TOKENS: usize = 1_024;
/// Minimum frames required to mark a line as sung (120 ms at 25 Hz).
pub const MIN_SUNG_LINE_FRAMES: usize = 3;

const MAX_LOOKAHEAD_MS: u32 = 5_000;
const MAX_PROB_ROUNDING_OVERSHOOT: f32 = 1.001;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LyricAlignError {
    InvalidDims(String),
    NonFiniteProb(String),
    InvalidParam(String),
    InvalidLineSpec(String),
    LimitExceeded(String),
}

impl fmt::Display for LyricAlignError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidDims(m) => write!(f, "invalid lyric alignment dimensions: {m}"),
            Self::NonFiniteProb(m) => write!(f, "non-finite attention probability: {m}"),
            Self::InvalidParam(m) => write!(f, "invalid lyric alignment parameter: {m}"),
            Self::InvalidLineSpec(m) => write!(f, "invalid lyric line spec: {m}"),
            Self::LimitExceeded(m) => write!(f, "lyric alignment limit exceeded: {m}"),
        }
    }
}

impl std::error::Error for LyricAlignError {}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LyricWordSpec {
    pub text: String,
    pub token_start: usize,
    pub token_end: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LyricLineSpec {
    pub line_index: usize,
    pub text: String,
    pub token_start: usize,
    pub token_end: usize,
    pub words: Vec<LyricWordSpec>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct LyricAttentionInput<'a> {
    pub probs: &'a [f32],
    pub frames: usize,
    pub tokens: usize,
    pub frame_ms: f32,
    pub lookahead_ms: u32,
    pub blank_prob: f32,
    pub lines: &'a [LyricLineSpec],
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AlignedLyricWord {
    pub text: String,
    pub start_ms: u32,
    pub end_ms: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AlignedLyricLine {
    pub line_index: usize,
    pub text: String,
    pub sung: bool,
    pub start_ms: u32,
    pub end_ms: u32,
    /// Observed words within `[start_ms, end_ms)` satisfying strict
    /// `line.start_ms <= w.start_ms < w.end_ms <= line.end_ms` and `prev.end_ms <= cur.start_ms`.
    /// Trailing unobserved words (mid-line cutoff or clipped past `duration_ms`) are omitted.
    pub words: Vec<AlignedLyricWord>,
}

impl AlignedLyricLine {
    fn unsung(line: &LyricLineSpec) -> Self {
        Self { line_index: line.line_index, text: line.text.clone(), sung: false, start_ms: 0, end_ms: 0, words: Vec::new() }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct LyricAlignmentTimeline {
    pub duration_ms: u32,
    pub confidence: f32,
    pub lines: Vec<AlignedLyricLine>,
}

#[derive(Clone, Copy)]
enum ViterbiState {
    Blank,
    Token { line_pos: usize, tok_idx: usize, line_start: bool },
}

fn frame_to_ms(frame: usize, frame_ms: f32, lookahead_ms: u32, duration_ms: u32) -> u32 {
    let raw = (frame as f64 * frame_ms as f64).round().clamp(0.0, u32::MAX as f64) as u32;
    raw.saturating_add(lookahead_ms).min(duration_ms)
}

fn validate_input(input: &LyricAttentionInput<'_>) -> Result<u32, LyricAlignError> {
    if !input.frame_ms.is_finite() || input.frame_ms <= 0.0 {
        return Err(LyricAlignError::InvalidParam(format!("frame_ms must be finite and > 0, got {}", input.frame_ms)));
    }
    if !input.blank_prob.is_finite() || !(0.0..1.0).contains(&input.blank_prob) {
        return Err(LyricAlignError::InvalidParam(format!("blank_prob must be finite in [0.0, 1.0), got {}", input.blank_prob)));
    }
    if input.lookahead_ms > MAX_LOOKAHEAD_MS {
        return Err(LyricAlignError::InvalidParam(format!("lookahead_ms={} exceeds max {MAX_LOOKAHEAD_MS}", input.lookahead_ms)));
    }
    if input.frames > MAX_LYRIC_ALIGN_FRAMES {
        return Err(LyricAlignError::LimitExceeded(format!("frames={} exceeds max {MAX_LYRIC_ALIGN_FRAMES}", input.frames)));
    }
    if input.tokens > MAX_LYRIC_ALIGN_TOKENS {
        return Err(LyricAlignError::LimitExceeded(format!("tokens={} exceeds max {MAX_LYRIC_ALIGN_TOKENS}", input.tokens)));
    }
    let expected = input.frames.checked_mul(input.tokens)
        .ok_or_else(|| LyricAlignError::InvalidDims("frames * tokens overflow".into()))?;
    if input.probs.len() != expected {
        return Err(LyricAlignError::InvalidDims(format!(
            "probs.len()={} != frames({}) * tokens({}) = {expected}", input.probs.len(), input.frames, input.tokens
        )));
    }
    let dur_f64 = (input.frames as f64 * input.frame_ms as f64).round();
    if !dur_f64.is_finite() || dur_f64 > u32::MAX as f64 {
        return Err(LyricAlignError::InvalidParam(format!("duration_ms overflows u32 for frames={} frame_ms={}", input.frames, input.frame_ms)));
    }
    if (input.frames == 0 || input.tokens == 0) && !input.lines.is_empty() {
        return Err(LyricAlignError::InvalidDims(format!("non-empty lines with frames={} tokens={}", input.frames, input.tokens)));
    }

    let mut prev_line_end = 0usize;
    for (i, line) in input.lines.iter().enumerate() {
        if line.token_start >= line.token_end || line.token_end > input.tokens {
            return Err(LyricAlignError::InvalidLineSpec(format!("line[{i}] range [{}..{}) invalid for tokens={}", line.token_start, line.token_end, input.tokens)));
        }
        if i > 0 && line.token_start < prev_line_end {
            return Err(LyricAlignError::InvalidLineSpec(format!("line[{i}] token_start={} overlaps previous end={prev_line_end}", line.token_start)));
        }
        let mut prev_word_end = line.token_start;
        for (wi, w) in line.words.iter().enumerate() {
            if w.token_start >= w.token_end || w.token_start < line.token_start || w.token_end > line.token_end {
                return Err(LyricAlignError::InvalidLineSpec(format!("line[{i}].words[{wi}] range [{}..{}) outside line [{}..{})", w.token_start, w.token_end, line.token_start, line.token_end)));
            }
            if wi > 0 && w.token_start < prev_word_end {
                return Err(LyricAlignError::InvalidLineSpec(format!("line[{i}].words[{wi}] token_start={} overlaps previous end={prev_word_end}", w.token_start)));
            }
            prev_word_end = w.token_end;
        }
        prev_line_end = line.token_end;
    }

    for (idx, &p) in input.probs.iter().enumerate() {
        if !p.is_finite() {
            return Err(LyricAlignError::NonFiniteProb(format!("prob[{idx}]={p}")));
        }
        if !(0.0..=MAX_PROB_ROUNDING_OVERSHOOT).contains(&p) {
            return Err(LyricAlignError::InvalidParam(format!("prob[{idx}]={p} outside [0.0, {MAX_PROB_ROUNDING_OVERSHOOT}]")));
        }
    }
    Ok(dur_f64 as u32)
}

fn align_words_in_line(
    input: &LyricAttentionInput<'_>,
    line: &LyricLineSpec,
    path: &[usize],
    states: &[ViterbiState],
    line_pos: usize,
    span_ms: (u32, u32),
    duration_ms: u32,
) -> Vec<AlignedLyricWord> {
    let (line_start_ms, line_end_ms) = span_ms;
    if line.words.is_empty() {
        return Vec::new();
    }
    let mut spans: Vec<Option<(u32, u32)>> = vec![None; line.words.len()];
    let mut wc = 0usize;
    for (t, &state_idx) in path.iter().enumerate() {
        let ViterbiState::Token { line_pos: lp, tok_idx, .. } = states[state_idx] else { continue };
        if lp != line_pos {
            continue;
        }
        while wc < line.words.len() && line.words[wc].token_end <= tok_idx {
            wc += 1;
        }
        if line.words.get(wc).is_some_and(|w| tok_idx >= w.token_start && tok_idx < w.token_end) {
            let s_ms = frame_to_ms(t, input.frame_ms, input.lookahead_ms, duration_ms).clamp(line_start_ms, line_end_ms);
            let e_ms = frame_to_ms(t + 1, input.frame_ms, input.lookahead_ms, duration_ms).clamp(line_start_ms, line_end_ms);
            spans[wc] = Some(spans[wc].map_or((s_ms, e_ms), |(cur_s, _)| (cur_s, e_ms)));
        }
    }

    let mut out = Vec::with_capacity(line.words.len());
    let mut prev_end = line_start_ms;
    for (word, span) in line.words.iter().zip(spans) {
        let Some((raw_s, raw_e)) = span else { continue };
        let start_ms = raw_s.max(prev_end).min(line_end_ms);
        let end_ms = raw_e.min(line_end_ms);
        if start_ms < end_ms {
            out.push(AlignedLyricWord { text: word.text.clone(), start_ms, end_ms });
            prev_end = end_ms;
        }
    }
    out
}

/// Decode a monotonic lyric & word timeline from an attention probability matrix.
pub fn decode_lyric_alignment(input: &LyricAttentionInput<'_>) -> Result<LyricAlignmentTimeline, LyricAlignError> {
    let duration_ms = validate_input(input)?;
    if input.frames == 0 || input.tokens == 0 || input.lines.is_empty() {
        return Ok(LyricAlignmentTimeline { duration_ms, confidence: 0.0, lines: Vec::new() });
    }

    // Compact state sequence: [B_0, L0_toks..., B_1, L1_toks..., ..., B_K].
    let total_toks: usize = input.lines.iter().map(|l| l.token_end - l.token_start).sum();
    let mut states = Vec::with_capacity(total_toks + input.lines.len() + 1);
    states.push(ViterbiState::Blank);
    for (line_pos, line) in input.lines.iter().enumerate() {
        for tok_idx in line.token_start..line.token_end {
            states.push(ViterbiState::Token { line_pos, tok_idx, line_start: tok_idx == line.token_start });
        }
        states.push(ViterbiState::Blank);
    }

    let n_states = states.len();
    let blank_emit = input.blank_prob as f64;
    let emit = |frame: usize, s: usize| -> f64 {
        match states[s] {
            ViterbiState::Blank => blank_emit,
            ViterbiState::Token { tok_idx, .. } => input.probs[frame * input.tokens + tok_idx].clamp(0.0, 1.0) as f64,
        }
    };

    let mut prev_dp = vec![f64::NEG_INFINITY; n_states];
    let mut cur_dp = vec![f64::NEG_INFINITY; n_states];
    // Backpointer codes: 0 = stay (s), 1 = advance (s - 1), 2 = skip inter-line blank (s - 2).
    let mut backptr = vec![0u8; input.frames * n_states];
    prev_dp[0] = emit(0, 0);
    if n_states > 1 {
        prev_dp[1] = emit(0, 1);
    }

    for t in 1..input.frames {
        let row_off = t * n_states;
        for (s, &st) in states.iter().enumerate() {
            let (mut best, mut step) = (prev_dp[s], 0u8);
            if s >= 1 && prev_dp[s - 1] > best {
                (best, step) = (prev_dp[s - 1], 1);
            }
            if s >= 2 && matches!(st, ViterbiState::Token { line_start: true, .. }) && prev_dp[s - 2] > best {
                (best, step) = (prev_dp[s - 2], 2);
            }
            cur_dp[s] = if best.is_finite() { best + emit(t, s) } else { f64::NEG_INFINITY };
            backptr[row_off + s] = step;
        }
        std::mem::swap(&mut prev_dp, &mut cur_dp);
    }

    // Partial-end backtracking: ties favor earlier state so trailing unsung lines stay blank.
    let (mut end_s, mut best_end) = (0usize, prev_dp[0]);
    for (s, &score) in prev_dp.iter().enumerate().skip(1) {
        if score > best_end {
            (end_s, best_end) = (s, score);
        }
    }
    let mut path = vec![0usize; input.frames];
    let mut cur_s = end_s;
    for t in (0..input.frames).rev() {
        path[t] = cur_s;
        if t > 0 {
            cur_s -= backptr[t * n_states + cur_s] as usize;
        }
    }

    let mut line_stats = vec![(usize::MAX, 0usize, 0usize, 0.0f64); input.lines.len()];
    for (t, &s) in path.iter().enumerate() {
        if let ViterbiState::Token { line_pos, .. } = states[s] {
            let e = &mut line_stats[line_pos];
            if e.0 == usize::MAX {
                e.0 = t;
            }
            e.1 = t + 1;
            e.2 += 1;
            e.3 += emit(t, s);
        }
    }

    let mut aligned_lines = Vec::with_capacity(input.lines.len());
    let (mut prev_sung_end, mut total_prob, mut total_frames) = (0u32, 0.0f64, 0usize);
    for (line_pos, line) in input.lines.iter().enumerate() {
        let (f_start, f_end_excl, count, sum_prob) = line_stats[line_pos];
        let mean_prob = if count > 0 { sum_prob / count as f64 } else { 0.0 };
        if count < MIN_SUNG_LINE_FRAMES || mean_prob <= blank_emit {
            aligned_lines.push(AlignedLyricLine::unsung(line));
            continue;
        }
        let start_ms = frame_to_ms(f_start, input.frame_ms, input.lookahead_ms, duration_ms).max(prev_sung_end);
        let end_ms = frame_to_ms(f_end_excl, input.frame_ms, input.lookahead_ms, duration_ms);
        if start_ms >= end_ms {
            aligned_lines.push(AlignedLyricLine::unsung(line));
            continue;
        }
        let words = align_words_in_line(input, line, &path, &states, line_pos, (start_ms, end_ms), duration_ms);
        aligned_lines.push(AlignedLyricLine { line_index: line.line_index, text: line.text.clone(), sung: true, start_ms, end_ms, words });
        prev_sung_end = end_ms;
        total_prob += sum_prob;
        total_frames += count;
    }

    let confidence = if total_frames > 0 { (total_prob / total_frames as f64) as f32 } else { 0.0 };
    Ok(LyricAlignmentTimeline { duration_ms, confidence, lines: aligned_lines })
}

#[cfg(test)]
#[path = "lyric_align_tests.rs"]
mod tests;
