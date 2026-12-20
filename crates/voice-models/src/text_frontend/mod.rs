//! Shared audiobook text preprocessing and segmentation.
//!
//! Pipeline:
//! 1. `preclean` (`preclean.rs` + `emoji.rs` + `markup.rs` + `mapping.rs`): strips invisible/control
//!    chars, UTS #51 emoji clusters, decorative rules/symbols, strict Markdown chrome/links, and
//!    web URLs while normalizing fullwidth ASCII and whitespace — preserving an exact UTF-8 byte
//!    map back to the original text.
//! 2. `split_with_ranges` (`mod.rs` + `numbers.rs`): segments on blank lines and atomic punctuation
//!    runs while expanding high-confidence audiobook forms (ranges, chapters, dates, clocks,
//!    temperatures, percentages) and protecting decimals, versions, identifiers, and English titles.
//! 3. `finalize_spoken` (`prosody.rs`): NFC normalization, inline Markdown unwrapping, 4-tier pause
//!    normalization, asymmetric empty-pair removal, and speakable-content guard.

mod alignment;
pub use alignment::{plan_alignment_for_spoken, plan_alignment_for_spoken_with_budget};

mod emoji;
mod mapping;
mod markup;
mod numbers;
mod preclean;
mod prosody;

#[cfg(test)]
mod tests;

use std::ops::Range;

use numbers::{
    chapter, clock, date, percentage, percentage_range, protected, temperature, temperature_range,
};
use preclean::{is_cjk, preclean};
use prosody::{finalize_spoken, is_hard_wrap_join};

/// Hard per-chunk character ceiling (keeps VoxCPM2 safely within HTP static KV `max_seq = 256`).
const HARD_MAX_CHARS: usize = 64;
/// Chunk 0 fast-start minimum for minimal Time-To-First-Audio (TTFA).
const FAST_START_MIN_CHARS: usize = 10;
/// Steady-state (Chunk 1..N) cross-sentence breath-group packing window for `KV <= 256`.
/// Consecutive short declarative sentences within the same paragraph pack up to
/// `PACK_SOFT_MAX_CHARS` to cut cold-start resets while staying well below HTP 256 / AR drift.
const PACK_MIN_CHARS: usize = 32;
const PACK_SOFT_MAX_CHARS: usize = 48;
/// Minimum speakable characters on each side of a newline before splitting as a dialogue turn,
/// preventing 1-character replies (`"嗯。"`) from becoming isolated glitchy utterances.
const DIALOGUE_TURN_MIN_CHARS: usize = 6;
const DIALOGUE_TURN_NEXT_MIN_SPEAKABLE: usize = 4;
/// Mid-sentence clause split threshold (comma/colon/pause-run) when approaching `HARD_MAX_CHARS`.
const CLAUSE_SPLIT_MIN_CHARS: usize = 52;

/// Deterministic chunking budget selected from the active LM KV window.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ChunkBudget {
    /// Conservative window for static HTP `KV <= 256` and CPU/Hybrid paths
    /// (Chunk 1..N packs `32..=48` chars, clause split at `52`, hard cap at `64`).
    #[default]
    Standard,
    /// Wider breath-group window unlocked when an active HTP LM supports `KV >= 512`
    /// (Chunk 1..N packs `60..=90` chars, clause split at `96`, hard cap at `120`;
    /// Chunk 0 remains fast-start `>= 10` chars for zero TTFA regression).
    Extended,
    /// Preserve sentence boundaries and prefer short clauses, without packing.
    Short(ShortChunks),
}

/// Thresholds count cleaned characters. Tokens and punctuation runs stay atomic.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShortChunks {
    terminal: usize,
    pause: usize,
    target: usize,
    limit: usize,
}

impl ShortChunks {
    pub const fn new(terminal: usize, pause: usize, target: usize, limit: usize) -> Option<Self> {
        if terminal == 0 || terminal > pause || pause > target || target > limit {
            return None;
        }
        Some(Self {
            terminal,
            pause,
            target,
            limit,
        })
    }

    fn cut_at_pause(self, count: usize, rest: &str) -> bool {
        if count < self.terminal {
            return false;
        }
        let budget = self.limit.saturating_sub(count);
        let mut ahead = 0;
        for c in rest.chars().take(budget.saturating_add(1)) {
            ahead += 1;
            if ahead > budget {
                return true;
            }
            if matches!(c, '。' | '！' | '？' | '；' | '!' | '?' | '\n') {
                break;
            }
            if count < self.pause && matches!(c, '，' | ',' | '：' | ':') {
                return false;
            }
        }
        count >= self.pause && count + ahead > self.target && ahead >= self.terminal
    }
}

impl ChunkBudget {
    pub const fn for_lm_max_seq(lm_max_seq: Option<usize>) -> Self {
        match lm_max_seq {
            Some(m) if m >= 512 => Self::Extended,
            _ => Self::Standard,
        }
    }

    const fn pack_min_chars(self) -> usize {
        match self {
            Self::Standard => PACK_MIN_CHARS,
            Self::Extended => 60,
            Self::Short(_) => 0,
        }
    }

    const fn pack_soft_max_chars(self) -> usize {
        match self {
            Self::Standard => PACK_SOFT_MAX_CHARS,
            Self::Extended => 90,
            Self::Short(_) => 0,
        }
    }

    const fn clause_split_min_chars(self) -> usize {
        match self {
            Self::Standard => CLAUSE_SPLIT_MIN_CHARS,
            Self::Extended => 96,
            Self::Short(profile) => profile.pause,
        }
    }

    const fn hard_max_chars(self) -> usize {
        match self {
            Self::Standard => HARD_MAX_CHARS,
            Self::Extended => 120,
            Self::Short(profile) => profile.limit,
        }
    }
}

/// Deterministic boundary classification emitted after each segmented chunk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BreakKind {
    /// Forced mid-sentence split at a comma/colon/pause-run or hard char cap.
    Clause,
    /// Standard sentence terminator (`。`, `.`, `；`) or plain line break.
    Sentence,
    /// Expressive sentence terminator (`！`, `？`).
    Expressive,
    /// Dialogue speaker-turn boundary across a line break.
    DialogueTurn,
    /// Explicit blank-line paragraph break (L3).
    Paragraph,
    /// Final chunk in the request (`0 ms` trailing pause).
    End,
}

impl BreakKind {
    /// Base inter-chunk pause in milliseconds at `1.0x` speech rate (added after the normalized
    /// ~45 ms leading/trailing envelope of `StreamingSilenceTrimmer`).
    pub(crate) const fn default_pause_ms(self) -> u32 {
        match self {
            Self::Clause => 45,
            Self::Sentence => 180,
            Self::Expressive => 230,
            Self::DialogueTurn => 280,
            Self::Paragraph => 420,
            Self::End => 0,
        }
    }
}

#[derive(Debug, PartialEq)]
pub(crate) struct Sentence {
    /// Half-open UTF-8 byte range in the original request, including consumed whitespace.
    pub(crate) source: Range<usize>,
    pub(crate) spoken: String,
    /// Boundary kind immediately following this chunk.
    pub(crate) break_after: BreakKind,
}

pub fn split_sentences(text: &str) -> Vec<String> {
    split_with_ranges(text)
        .into_iter()
        .map(|s| s.spoken)
        .collect()
}

fn is_closing_punct(c: char) -> bool {
    matches!(
        c,
        '。' | '；' | '”' | '’' | '」' | '』' | '》' | '）' | '"' | '\'' | '！' | '？' | '!' | '?'
    )
}

/// If `s` (starting at `'\n'`) contains a blank line (`\n[spaces]*\n+`), returns the byte length
/// of the blank-line run (leaving any indentation spaces of the next non-blank line untouched).
fn match_blank_line_run(s: &str) -> Option<usize> {
    if !s.starts_with('\n') {
        return None;
    }
    let mut pos = 1usize;
    let mut newlines = 1usize;
    while pos < s.len() {
        let b = s.as_bytes()[pos];
        if b == b'\n' {
            newlines += 1;
            pos += 1;
        } else if b == b' ' {
            pos += 1;
        } else {
            break;
        }
    }
    if newlines >= 2 {
        while pos > 0 && s.as_bytes()[pos - 1] == b' ' {
            pos -= 1;
        }
        Some(pos)
    } else {
        None
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PunctRunKind {
    /// Ellipsis / em-dash / tilde run (`...`, `......`, `。。。`, `……`, `——`, `～～`):
    /// kept atomic and treated as a mid-sentence pause (never triggers premature char-10 split).
    PauseRun,
    /// Terminal sentence punctuation burst (`！`, `？`, `？！？！`, `。`, `.`, `；`).
    Terminal,
}

/// Recognizes multi-character punctuation runs as atomic tokens BEFORE segmentation decisions
/// so `He paused... then left.` or `等一下......马上来。` never splits mid-ellipsis at char 10.
fn match_atomic_punct_run(s: &str) -> Option<(usize, PunctRunKind)> {
    let first = s.chars().next()?;
    match first {
        '.' => {
            let n = s.bytes().take_while(|&b| b == b'.').count();
            if n >= 2 {
                Some((n, PunctRunKind::PauseRun))
            } else {
                Some((1, PunctRunKind::Terminal))
            }
        }
        '。' => {
            let mut len = 0usize;
            let mut count = 0usize;
            for c in s.chars() {
                if c == '。' {
                    len += c.len_utf8();
                    count += 1;
                } else {
                    break;
                }
            }
            if count >= 2 {
                Some((len, PunctRunKind::PauseRun))
            } else {
                Some((len, PunctRunKind::Terminal))
            }
        }
        '…' | '—' | '―' | '~' | '～' => {
            let len: usize = s
                .chars()
                .take_while(|&c| c == first || (matches!(first, '~' | '～') && matches!(c, '~' | '～')) || (matches!(first, '—' | '―') && matches!(c, '—' | '―')))
                .map(char::len_utf8)
                .sum();
            Some((len, PunctRunKind::PauseRun))
        }
        '！' | '!' | '？' | '?' => {
            let len: usize = s
                .chars()
                .take_while(|&c| matches!(c, '！' | '!' | '？' | '?'))
                .map(char::len_utf8)
                .sum();
            Some((len, PunctRunKind::Terminal))
        }
        '；' => Some((first.len_utf8(), PunctRunKind::Terminal)),
        _ => None,
    }
}

fn is_opening_dialogue_quote(c: char) -> bool {
    matches!(c, '“' | '「' | '『')
}

fn is_closing_dialogue_quote(c: char) -> bool {
    matches!(c, '”' | '」' | '』')
}

fn is_expressive_run(s: &str) -> bool {
    s.chars().any(|c| matches!(c, '！' | '!' | '？' | '?'))
}

fn is_speakable_scalar(c: char) -> bool {
    use unicode_properties::{GeneralCategoryGroup, UnicodeGeneralCategory};
    matches!(
        c.general_category_group(),
        GeneralCategoryGroup::Letter | GeneralCategoryGroup::Number
    )
}

/// True when a single newline separates a quoted utterance from the adjacent line (speaker turn or
/// dialogue/narration switch), excluding blank-line paragraph breaks.
fn is_dialogue_turn_newline(prev_buf: &str, rest_after_nl: &str) -> bool {
    let next_trimmed = rest_after_nl.trim_start_matches(' ');
    if next_trimmed.is_empty() || next_trimmed.starts_with('\n') {
        return false;
    }
    let prev_ends_quote = prev_buf
        .trim_end()
        .chars()
        .next_back()
        .is_some_and(is_closing_dialogue_quote);
    let next_starts_quote = next_trimmed
        .chars()
        .next()
        .is_some_and(is_opening_dialogue_quote);
    prev_ends_quote || next_starts_quote
}

fn next_line_speakable_chars(rest_after_nl: &str) -> usize {
    rest_after_nl
        .split('\n')
        .next()
        .unwrap_or("")
        .chars()
        .filter(|&c| is_speakable_scalar(c))
        .count()
}

/// Inspect the remaining text immediately after a sentence terminator to determine whether an
/// explicit paragraph break or dialogue-turn newline follows on the same boundary.
fn peek_following_break(prev_buf: &str, rest: &str) -> Option<BreakKind> {
    let after_spaces = rest.trim_start_matches(' ');
    if match_blank_line_run(after_spaces).is_some() {
        return Some(BreakKind::Paragraph);
    }
    if let Some(after_nl) = after_spaces.strip_prefix('\n') {
        if is_dialogue_turn_newline(prev_buf, after_nl)
            && next_line_speakable_chars(after_nl) >= DIALOGUE_TURN_NEXT_MIN_SPEAKABLE
        {
            return Some(BreakKind::DialogueTurn);
        }
    }
    None
}

struct TokenStep {
    len: usize,
    width: usize,
    reading: Option<String>,
    punct_run: Option<PunctRunKind>,
}

/// Decode one atomic token at `text[pos..]` (expanded audiobook reading, atomic punctuation run,
/// protected ASCII/decimal/version/title token, or single Unicode scalar). Shared identically by
/// `split_impl` and `next_packable_sentence_chars` so lookahead never disagrees with main splitting.
fn next_token_step(text: &str, pos: usize, chinese: bool, keep_words: bool) -> TokenStep {
    let s = &text[pos..];
    let c = s.chars().next().unwrap();
    let prev = text[..pos].chars().next_back();
    let boundary = !prev.is_some_and(|p| {
        p.is_ascii_alphanumeric()
            || matches!(p, '.' | '_' | '-' | '−')
            || (matches!(p, ':' | '：')
                && text[..pos]
                    .chars()
                    .rev()
                    .nth(1)
                    .is_some_and(|x| x.is_ascii_digit()))
    });
    let prefix = &text[..pos];
    let ratio = prefix.ends_with("比分") || prefix.ends_with("比例") || prefix.ends_with("比值");
    let reading = match c {
        '第' => chapter(s),
        '0'..='9' if boundary => date(s)
            .or_else(|| temperature_range(s))
            .or_else(|| temperature(s))
            .or_else(|| chinese.then(|| percentage_range(s)).flatten())
            .or_else(|| chinese.then(|| percentage(s)).flatten())
            .or_else(|| (chinese && !ratio).then(|| clock(s)).flatten()),
        '-' | '−' if boundary => temperature_range(s)
            .or_else(|| temperature(s))
            .or_else(|| chinese.then(|| percentage_range(s)).flatten())
            .or_else(|| chinese.then(|| percentage(s)).flatten()),
        _ => None,
    };

    let punct_run = if reading.is_none() {
        match_atomic_punct_run(s)
    } else {
        None
    };

    let len = match (&reading, punct_run) {
        (Some((len, _)), _) => *len,
        (None, Some((len, _))) => len,
        (None, None)
            if c.is_ascii_alphanumeric()
                && !prev.is_some_and(|p| p.is_ascii_alphanumeric() || p == '.') =>
        {
            protected(s).max(if keep_words {
                s.bytes().take_while(u8::is_ascii_alphanumeric).count()
            } else {
                1
            })
        }
        (None, None) => c.len_utf8(),
    };
    let width = s[..len].chars().count();
    TokenStep {
        len,
        width,
        reading: reading.map(|(_, spoken)| spoken),
        punct_run: punct_run.map(|(_, kind)| kind),
    }
}

/// Deterministic lookahead for steady-state (Chunk 1..N) cross-sentence breath-group packing.
/// Returns `Some(next_chars)` iff the immediately following sentence stays within the same
/// paragraph, does not cross a dialogue-turn newline, contains speakable content, and fits inside
/// `max_budget` under the exact same tokenization rules as `split_impl`.
fn next_packable_sentence_chars(
    prev_buf: &str,
    text: &str,
    start_pos: usize,
    start_line_chars: usize,
    chinese: bool,
    max_budget: usize,
) -> Option<usize> {
    if max_budget == 0 || start_pos >= text.len() {
        return None;
    }
    let rest = &text[start_pos..];
    let after_spaces = rest.trim_start_matches(' ');
    if after_spaces.is_empty() || match_blank_line_run(after_spaces).is_some() {
        return None;
    }
    if let Some(after_nl) = after_spaces.strip_prefix('\n') {
        if is_dialogue_turn_newline(prev_buf, after_nl) {
            return None;
        }
    }
    let mut pos = start_pos;
    let mut line_chars = start_line_chars;
    let mut width = 0usize;
    let mut speakable = 0usize;
    while pos < text.len() {
        let s = &text[pos..];
        if match_blank_line_run(s).is_some() {
            break;
        }
        let step = next_token_step(text, pos, chinese, false);
        let tok = &text[pos..pos + step.len];
        let ch = tok.chars().next()?;
        if ch == '\n' {
            let prev_char = if pos > start_pos {
                text[..pos].chars().next_back()
            } else {
                prev_buf.chars().next_back()
            };
            let hard_wrap = is_hard_wrap_join(
                line_chars,
                prev_char,
                text[pos + step.len..].trim_start_matches(' ').chars().next(),
            );
            width += step.width;
            pos += step.len;
            line_chars = 0;
            if width > max_budget {
                return None;
            }
            if hard_wrap {
                continue;
            }
            if speakable > 0 {
                break;
            }
            if is_dialogue_turn_newline(prev_buf, &text[pos..]) {
                return None;
            }
            continue;
        }
        speakable += tok.chars().filter(|&c| is_speakable_scalar(c)).count();
        width += step.width;
        pos += step.len;
        line_chars += step.width;
        if width > max_budget {
            return None;
        }
        if step.punct_run == Some(PunctRunKind::Terminal) {
            while let Some(close) = text[pos..]
                .chars()
                .next()
                .filter(|&c| is_closing_punct(c))
            {
                width += 1;
                pos += close.len_utf8();
                if width > max_budget {
                    return None;
                }
            }
            break;
        }
    }
    (speakable > 0 && width <= max_budget).then_some(width)
}

pub(crate) fn split_with_ranges(raw_text: &str) -> Vec<Sentence> {
    split_with_ranges_budget(raw_text, ChunkBudget::Standard)
}

pub(crate) fn split_with_ranges_budget(raw_text: &str, budget: ChunkBudget) -> Vec<Sentence> {
    split_impl(raw_text, budget, None)
}

fn split_impl(
    raw_text: &str,
    budget: ChunkBudget,
    mut trace: Option<&mut alignment::Trace>,
) -> Vec<Sentence> {
    let hard_max_chars = budget.hard_max_chars();
    let clause_split_min_chars = budget.clause_split_min_chars();
    let pack_min_chars = budget.pack_min_chars();
    let pack_soft_max_chars = budget.pack_soft_max_chars();
    let mapped = preclean(raw_text);
    let text = mapped.text.as_str();
    let mut out = Vec::new();
    let mut buf = String::new();
    let (mut start, mut pos, mut count, mut line_chars) = (0usize, 0usize, 0usize, 0usize);
    let mut emitted_chunks = 0usize;
    let chinese = text.chars().any(is_cjk);

    let emit = |out: &mut Vec<Sentence>,
                emitted_chunks: &mut usize,
                buf: &mut String,
                mapped_start: usize,
                mapped_end: usize,
                break_after: BreakKind,
                trace: Option<&mut alignment::Trace>| {
        let spoken = finalize_spoken(buf);
        if !spoken.is_empty() {
            *emitted_chunks += 1;
        }
        if let Some(trace) = trace {
            trace.emit(buf, &spoken);
        } else if !spoken.is_empty() {
            let raw_start = if mapped_start == 0 {
                0
            } else {
                mapped.raw_offset(mapped_start)
            };
            let raw_end = mapped.raw_offset(mapped_end);
            out.push(Sentence {
                source: raw_start..raw_end,
                spoken,
                break_after,
            });
        }
        buf.clear();
    };

    while pos < text.len() {
        let s = &text[pos..];

        // L3: explicit blank-line paragraph break always emits current chunk regardless of length.
        if let Some(blank_len) = match_blank_line_run(s) {
            pos += blank_len;
            let prev_len = out.len();
            if !buf.is_empty() {
                emit(
                    &mut out,
                    &mut emitted_chunks,
                    &mut buf,
                    start,
                    pos,
                    BreakKind::Paragraph,
                    trace.as_deref_mut(),
                );
                count = 0;
            }
            if out.len() == prev_len {
                if let Some(prev) = out.last_mut() {
                    prev.break_after = BreakKind::Paragraph;
                }
            }
            line_chars = 0;
            start = pos;
            continue;
        }

        let TokenStep {
            len,
            width,
            reading,
            punct_run,
        } = next_token_step(text, pos, chinese, matches!(budget, ChunkBudget::Short(_)));
        let c = s.chars().next().unwrap();

        // A protected token or atomic punctuation run can exceed the soft limit; never cut mid-token.
        if count > 0 && count + width > hard_max_chars {
            emit(
                &mut out,
                &mut emitted_chunks,
                &mut buf,
                start,
                pos,
                BreakKind::Clause,
                trace.as_deref_mut(),
            );
            start = pos;
            count = 0;
        }

        let is_hard_wrap_nl = c == '\n'
            && is_hard_wrap_join(
                line_chars,
                buf.chars().next_back(),
                text[pos + len..].trim_start_matches(' ').chars().next(),
            );
        let is_dialogue_nl = c == '\n'
            && !is_hard_wrap_nl
            && is_dialogue_turn_newline(&buf, &text[pos + len..])
            && next_line_speakable_chars(&text[pos + len..]) >= DIALOGUE_TURN_NEXT_MIN_SPEAKABLE;

        if let Some(trace) = trace.as_deref_mut() {
            trace.record(&mapped, pos, &s[..len], reading.as_deref());
        }
        if let Some(spoken) = reading {
            buf.push_str(&spoken);
        } else {
            buf.push_str(&s[..len]);
        }
        count += width;
        pos += len;
        if c == '\n' {
            line_chars = 0;
        } else {
            line_chars += width;
        }

        let is_terminal_run = punct_run == Some(PunctRunKind::Terminal);
        let is_expressive_term = is_terminal_run && is_expressive_run(&s[..len]);
        let is_pause_run = punct_run == Some(PunctRunKind::PauseRun);
        let split_on_nl = c == '\n' && !is_hard_wrap_nl;
        let is_clause_punct = matches!(c, '，' | ',' | '：' | ':') || is_pause_run;

        let terminal_min = match budget {
            ChunkBudget::Short(p) => p.terminal,
            _ => FAST_START_MIN_CHARS,
        };
        let cut_pause = is_clause_punct
            && match budget {
                ChunkBudget::Short(p) => p.cut_at_pause(count, &text[pos..]),
                _ => count >= clause_split_min_chars,
            };
        let candidate_break = if is_dialogue_nl && count >= DIALOGUE_TURN_MIN_CHARS {
            Some(BreakKind::DialogueTurn)
        } else if (count >= terminal_min || count >= hard_max_chars)
            && (is_terminal_run || split_on_nl)
        {
            if is_expressive_term {
                Some(BreakKind::Expressive)
            } else {
                Some(BreakKind::Sentence)
            }
        } else if count >= hard_max_chars || cut_pause {
            Some(BreakKind::Clause)
        } else {
            None
        };

        if let Some(mut break_kind) = candidate_break {
            while let Some(close) = text[pos..]
                .chars()
                .next()
                .filter(|&ch| is_closing_punct(ch))
            {
                if let Some(trace) = trace.as_deref_mut() {
                    trace.record(&mapped, pos, &text[pos..pos + close.len_utf8()], None);
                }
                if break_kind == BreakKind::Clause {
                    if matches!(close, '！' | '!' | '？' | '?') {
                        break_kind = BreakKind::Expressive;
                    } else if matches!(close, '。' | '；') {
                        break_kind = BreakKind::Sentence;
                    }
                }
                buf.push(close);
                pos += close.len_utf8();
                count += 1;
                line_chars += 1;
            }

            if let Some(following) = peek_following_break(&buf, &text[pos..]) {
                break_kind = following;
            }

            // Steady-state (Chunk 1..N) cross-sentence breath-group packing:
            // keep Chunk 0 fast for minimal TTFA, and pack short declarative sentences within the
            // same paragraph into [pack_min_chars, pack_soft_max_chars] chunks without crossing
            // paragraph breaks, dialogue turns, or expressive terminators (`！`/`？`).
            let should_pack = emitted_chunks >= 1
                && break_kind == BreakKind::Sentence
                && count < pack_min_chars
                && next_packable_sentence_chars(
                    &buf,
                    text,
                    pos,
                    line_chars,
                    chinese,
                    pack_soft_max_chars.saturating_sub(count),
                )
                .is_some();

            if !should_pack {
                emit(
                    &mut out,
                    &mut emitted_chunks,
                    &mut buf,
                    start,
                    pos,
                    break_kind,
                    trace.as_deref_mut(),
                );
                start = pos;
                count = 0;
            }
        }
    }
    emit(
        &mut out,
        &mut emitted_chunks,
        &mut buf,
        start,
        pos,
        BreakKind::End,
        trace,
    );
    if let Some(last) = out.last_mut() {
        last.break_after = BreakKind::End;
    }
    out
}
