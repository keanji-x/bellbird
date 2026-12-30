//! Shared audiobook text preprocessing and unified 2-pass structural segmentation.
//!
//! Pipeline:
//! 1. `preclean` (`preclean.rs` + `emoji.rs` + `markup.rs` + `mapping.rs`): strips invisible/control
//!    chars, UTS #51 emoji clusters, decorative rules/symbols, strict Markdown chrome/links, and
//!    web URLs while normalizing fullwidth ASCII and whitespace — preserving an exact UTF-8 byte
//!    map back to the original text.
//! 2. Pass 1 (`parse_sentence_units`): single linear scan over `MappedText` emitting atomic
//!    tokens and complete natural `SentenceUnit` spans with ranked internal clause split points
//!    (`；` > `：`/`:` > `，`/`,`/`PauseRun` > `、` > whitespace).
//! 3. Pass 2 (`plan_chunks`): declarative [`SynthesisWindow`] planner shared by all models.
//!    Packs consecutive whole `BreakKind::Sentence` units only when the combined whole units fit
//!    `<= pack_soft_max`, never crossing `Paragraph`/`DialogueTurn`/`Expressive` boundaries and
//!    never skipping past a terminal period to chop the next sentence. Splits internally at the
//!    highest-priority boundary closest to the midpoint only when a single unit exceeds the window.
//! 4. Pass 3 (`finalize_spoken` in `prosody.rs`): NFC normalization, inline Markdown unwrapping,
//!    pause normalization, and break-aware synthetic `'。'` (never added on `BreakKind::Clause`).

mod alignment;
pub use alignment::{plan_alignment_for_spoken, plan_alignment_for_spoken_with_budget};

mod emoji;
mod mapping;
mod markup;
mod numbers;
mod preclean;
mod prosody;
mod script;

#[cfg(test)]
mod tests;

use std::ops::Range;

use numbers::{
    chapter, clock, date, percentage, percentage_range, protected, temperature, temperature_range,
};
use preclean::{is_cjk, preclean};
use prosody::{finalize_spoken, has_speakable_char, is_hard_wrap_join};
pub(crate) use script::{
    char_budget_weight, is_chinese_context, is_local_chinese_context, is_unspaced_seasia_char,
    seasia_word_segmenter, str_budget_weight,
};

/// Hard ceiling on combining marks glued to a single base character so pathological inputs
/// (e.g. `ก` + 100× `\u{0E34}`) cannot form an oversized token that overflows HTP 256.
const MAX_COMBINING_MARKS_PER_BASE: usize = 8;

/// Cap for SE-Asian B=4 batch segments in weighted units (`32` Thai chars = max `96` tokens
/// even under 100% 3-byte fallback, leaving `>= 100` decode slots on HTP static KV=256).
const MAX_SEASIA_BATCH_SEGMENT_UNITS: usize = 64;

/// Minimum speakable characters on each side of a newline before splitting as a dialogue turn,
/// preventing 1-character replies (`"去。"`, `"嗯。"`) from becoming isolated glitchy utterances.
const DIALOGUE_TURN_NEXT_MIN_SPEAKABLE: usize = 4;

/// How token lengths are measured when comparing against a [`SynthesisWindow`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeightMode {
    /// Exact cleaned character count (VoxCPM2 `Standard` and `Extended`).
    Char,
    /// Linguistic unit estimate: CJK/non-ASCII chars count as 1 unit; ASCII/Latin
    /// alphanumeric runs count roughly 1 unit per 3 chars (`ceil(len / 3)`), while
    /// `max_chars` enforces a hard raw-character ceiling for static NPU prefill caches.
    Linguistic,
}

/// Declarative segmentation window shared across all TTS models.
/// Fields are private so invariants are enforced by [`SynthesisWindow::new`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SynthesisWindow {
    first_target: usize,
    pack_min: usize,
    pack_soft_max: usize,
    max_units: usize,
    max_chars: usize,
    weight: WeightMode,
}

impl SynthesisWindow {
    pub const fn new(
        first_target: usize,
        pack_min: usize,
        pack_soft_max: usize,
        max_units: usize,
        max_chars: usize,
        weight: WeightMode,
    ) -> Option<Self> {
        if first_target == 0
            || max_units == 0
            || max_chars == 0
            || first_target > max_units
            || pack_min > pack_soft_max
            || pack_soft_max > max_units
        {
            return None;
        }
        Some(Self {
            first_target,
            pack_min,
            pack_soft_max,
            max_units,
            max_chars,
            weight,
        })
    }

    pub const fn first_target(self) -> usize {
        self.first_target
    }

    pub const fn pack_min(self) -> usize {
        self.pack_min
    }

    pub const fn pack_soft_max(self) -> usize {
        self.pack_soft_max
    }

    pub const fn max_units(self) -> usize {
        self.max_units
    }

    pub const fn max_chars(self) -> usize {
        self.max_chars
    }

    pub const fn weight(self) -> WeightMode {
        self.weight
    }

    /// Standard VoxCPM2 window (`KV <= 256`): Chunk 0 fast-start `>= 10`, Chunk 1..N packs
    /// `32..=48`, hard cap `64` chars.
    pub const STANDARD: Self = Self {
        first_target: 10,
        pack_min: 32,
        pack_soft_max: 48,
        max_units: 64,
        max_chars: 64,
        weight: WeightMode::Char,
    };

    /// Extended VoxCPM2 window (`KV >= 512`): Chunk 0 fast-start `>= 10`, Chunk 1..N packs
    /// `60..=90`, hard cap `120` chars.
    pub const EXTENDED: Self = Self {
        first_target: 10,
        pack_min: 60,
        pack_soft_max: 90,
        max_units: 120,
        max_chars: 120,
        weight: WeightMode::Char,
    };

    /// Compact linguistic window (e.g. Ming 0.5B): Chunk 0 target `14`, packs `18..=34` units,
    /// max `48` units and `180` raw chars (CJK stays capped at `48` chars via `max_units`, while
    /// English/Latin gets full `~26–30`-word sentence headroom without mid-phrase cuts).
    pub const COMPACT: Self = Self {
        first_target: 14,
        pack_min: 18,
        pack_soft_max: 34,
        max_units: 48,
        max_chars: 180,
        weight: WeightMode::Linguistic,
    };
}

/// Deterministic chunking budget selected from the active model's window.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ChunkBudget {
    /// Conservative window for static HTP `KV <= 256` and CPU/Hybrid paths.
    #[default]
    Standard,
    /// Wider breath-group window unlocked when an active HTP LM supports `KV >= 512`.
    Extended,
    /// Explicit declarative window (e.g. Ming 0.5B compact linguistic reading budget).
    Window(SynthesisWindow),
}

impl ChunkBudget {
    pub const fn for_lm_max_seq(lm_max_seq: Option<usize>) -> Self {
        match lm_max_seq {
            Some(m) if m >= 512 => Self::Extended,
            _ => Self::Standard,
        }
    }

    pub const fn window(self) -> SynthesisWindow {
        match self {
            Self::Standard => SynthesisWindow::STANDARD,
            Self::Extended => SynthesisWindow::EXTENDED,
            Self::Window(w) => w,
        }
    }
}

/// Deterministic boundary classification emitted after each segmented chunk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BreakKind {
    /// Forced mid-sentence split at an internal clause boundary or hard token cap.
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
    pub const fn default_pause_ms(self) -> u32 {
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
pub struct Sentence {
    /// Half-open UTF-8 byte range in the original request, including consumed whitespace.
    pub source: Range<usize>,
    pub spoken: String,
    /// Boundary kind immediately following this chunk.
    pub break_after: BreakKind,
}

pub fn split_sentences(text: &str) -> Vec<String> {
    split_with_ranges(text)
        .into_iter()
        .map(|s| s.spoken)
        .collect()
}

pub(crate) fn split_with_ranges(raw_text: &str) -> Vec<Sentence> {
    split_with_ranges_budget(raw_text, ChunkBudget::Standard)
}

pub fn split_with_ranges_budget(raw_text: &str, budget: ChunkBudget) -> Vec<Sentence> {
    split_impl(raw_text, budget, None)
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
    /// Ellipsis / em-dash / tilde run (`...`, `......`, `。。。`, `……`, `——`, `～～`).
    PauseRun,
    /// Terminal sentence punctuation burst (`！`, `？`, `？！？！`, `。`, `.`, `；`).
    Terminal,
}

/// Recognizes multi-character punctuation runs as atomic tokens BEFORE segmentation decisions.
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
                .take_while(|&c| {
                    c == first
                        || (matches!(first, '~' | '～') && matches!(c, '~' | '～'))
                        || (matches!(first, '—' | '―') && matches!(c, '—' | '―'))
                })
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
/// explicit paragraph break, dialogue-turn newline, or tiny dialogue reply follows.
fn peek_following_newline(prev_buf: &str, rest: &str) -> Option<FollowNewline> {
    let after_spaces = rest.trim_start_matches(' ');
    if match_blank_line_run(after_spaces).is_some() {
        return Some(FollowNewline::Paragraph);
    }
    if let Some(after_nl) = after_spaces.strip_prefix('\n') {
        if is_dialogue_turn_newline(prev_buf, after_nl) {
            if next_line_speakable_chars(after_nl) >= DIALOGUE_TURN_NEXT_MIN_SPEAKABLE {
                return Some(FollowNewline::DialogueTurn);
            } else {
                return Some(FollowNewline::TinyReplyGlue);
            }
        }
    }
    None
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum FollowNewline {
    Paragraph,
    DialogueTurn,
    TinyReplyGlue,
}

fn linguistic_token_units(tok: &str) -> usize {
    let mut non_ascii = 0usize;
    let mut ascii_alnum = 0usize;
    let mut has_non_space = false;
    for c in tok.chars() {
        if c.is_ascii_alphanumeric() {
            ascii_alnum += 1;
            has_non_space = true;
        } else if !c.is_ascii() {
            non_ascii += char_budget_weight(c);
            has_non_space = true;
        } else if !c.is_ascii_whitespace() {
            has_non_space = true;
        }
    }
    if non_ascii == 0 && ascii_alnum == 0 {
        return usize::from(has_non_space);
    }
    non_ascii + ascii_alnum.div_ceil(3)
}

struct TokenStep {
    len: usize,
    width: usize,
    reading: Option<String>,
    punct_run: Option<PunctRunKind>,
}

/// Decode one atomic token at `text[pos..]` (expanded audiobook reading, atomic punctuation run,
/// protected ASCII/decimal/version/title token, or single Unicode scalar).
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
    let local_chinese = is_local_chinese_context(text, pos);
    let reading = match c {
        '第' => chapter(s),
        '0'..='9' if boundary => date(s)
            .or_else(|| local_chinese.then(|| temperature_range(s)).flatten())
            .or_else(|| local_chinese.then(|| temperature(s)).flatten())
            .or_else(|| chinese.then(|| percentage_range(s)).flatten())
            .or_else(|| chinese.then(|| percentage(s)).flatten())
            .or_else(|| (chinese && !ratio).then(|| clock(s)).flatten()),
        '-' | '−' if boundary => local_chinese
            .then(|| temperature_range(s))
            .flatten()
            .or_else(|| local_chinese.then(|| temperature(s)).flatten())
            .or_else(|| chinese.then(|| percentage_range(s)).flatten())
            .or_else(|| chinese.then(|| percentage(s)).flatten()),
        _ => None,
    };

    let punct_run = if reading.is_none() {
        match_atomic_punct_run(s)
    } else {
        None
    };

    let mut len = match (&reading, punct_run) {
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
    if (keep_words || is_unspaced_seasia_char(c)) && reading.is_none() && punct_run.is_none() {
        use unicode_properties::{GeneralCategoryGroup, UnicodeGeneralCategory};
        let mut attached = 0usize;
        for m in s[len..].chars() {
            if attached < MAX_COMBINING_MARKS_PER_BASE
                && m.general_category_group() == GeneralCategoryGroup::Mark
            {
                len += m.len_utf8();
                attached += 1;
            } else {
                break;
            }
        }
    }
    let width = s[..len].chars().count();
    TokenStep {
        len,
        width,
        reading: reading.map(|(_, spoken)| spoken),
        punct_run: punct_run.map(|(_, kind)| kind),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum ClausePriority {
    SeAsiaWord = 1,     // ICU4X LSTM word boundary in unspaced Thai/Lao/Khmer/Myanmar
    Whitespace = 2,
    Enumeration = 3,    // 、
    Comma = 4,          // ， , PauseRun
    Colon = 5,          // ： :
    Semicolon = 6,      // ； ;
    InlineFootnote = 7, // terminal punctuation followed by inline `[1]` citation
}

struct ParsedToken {
    mapped_start: usize,
    mapped_end: usize,
    reading: Option<String>,
    chars: usize,
    units: usize,
    clause_after: Option<ClausePriority>,
    break_override: Option<BreakKind>,
    is_closing: bool,
    is_non_leading: bool,
    is_whitespace: bool,
    speakable: bool,
}

/// Match a short same-line inline bracket citation such as `[1]` or `[注1]` right after
/// terminal punctuation (`Stop![1]`, `走！[1]`).
fn match_inline_bracket_citation(s: &str) -> Option<usize> {
    let rest = s.strip_prefix('[')?;
    let mut len = 1usize;
    let mut chars = 0usize;
    for c in rest.chars() {
        if c == '\n' {
            return None;
        }
        len += c.len_utf8();
        chars += 1;
        if c == ']' {
            return Some(len);
        }
        if chars > 16 {
            return None;
        }
    }
    None
}

struct SentenceUnit {
    tok_start: usize,
    tok_end: usize,
    mapped_start: usize,
    mapped_end: usize,
    chars: usize,
    units: usize,
    speakable: bool,
    break_after: BreakKind,
}

fn token_clause_priority(tok: &str, punct_run: Option<PunctRunKind>) -> Option<ClausePriority> {
    if punct_run == Some(PunctRunKind::PauseRun) {
        return Some(ClausePriority::Comma);
    }
    if tok.chars().count() != 1 {
        return None;
    }
    match tok.chars().next()? {
        '；' | ';' => Some(ClausePriority::Semicolon),
        '：' | ':' => Some(ClausePriority::Colon),
        '，' | ',' => Some(ClausePriority::Comma),
        '、' => Some(ClausePriority::Enumeration),
        ' ' => Some(ClausePriority::Whitespace),
        _ => None,
    }
}

/// Inject ICU4X LSTM word-level soft split points inside contiguous unspaced SE-Asian runs so
/// long spaceless Thai/Lao/Khmer/Myanmar prose breaks cleanly at real word boundaries without
/// splitting combining marks or separating Thai repetition sign `ๆ` (U+0E46) from its word.
fn inject_seasia_word_boundaries(text: &str, tokens: &mut [ParsedToken]) {
    use unicode_properties::{GeneralCategoryGroup, UnicodeGeneralCategory};
    let seg = seasia_word_segmenter();
    let mut i = 0usize;
    while i < tokens.len() {
        let slice = &text[tokens[i].mapped_start..tokens[i].mapped_end];
        if tokens[i].reading.is_some() || !slice.chars().any(is_unspaced_seasia_char) {
            i += 1;
            continue;
        }
        let run_start = i;
        let run_byte_start = tokens[run_start].mapped_start;
        let mut j = i + 1;
        while j < tokens.len() {
            let tok = &tokens[j];
            if tok.reading.is_some() || tok.mapped_start != tokens[j - 1].mapped_end {
                break;
            }
            let s = &text[tok.mapped_start..tok.mapped_end];
            if !s.chars().any(is_unspaced_seasia_char) {
                break;
            }
            j += 1;
        }
        let run_byte_end = tokens[j - 1].mapped_end;
        let run_str = &text[run_byte_start..run_byte_end];
        if j - run_start >= 2 {
            let mut tok_idx = run_start;
            for b in seg.segment_str(run_str) {
                if b == 0 || b == run_str.len() {
                    continue;
                }
                let abs_b = run_byte_start + b;
                while tok_idx < j && tokens[tok_idx].mapped_end < abs_b {
                    tok_idx += 1;
                }
                if tok_idx + 1 >= j || tokens[tok_idx].mapped_end != abs_b {
                    continue;
                }
                let next_first = text[tokens[tok_idx + 1].mapped_start..].chars().next();
                if let Some(nc) = next_first {
                    if nc == '\u{0E46}'
                        || nc.general_category_group() == GeneralCategoryGroup::Mark
                    {
                        continue;
                    }
                }
                if tokens[tok_idx + 1].is_closing {
                    continue;
                }
                tokens[tok_idx].clause_after = tokens[tok_idx]
                    .clause_after
                    .max(Some(ClausePriority::SeAsiaWord));
            }
        }
        i = j;
    }
}

/// Pass 1: single linear scan over `MappedText` producing atomic tokens and complete natural
/// `SentenceUnit` spans (never breaking mid-token, mid-sentence, or away from tiny replies).
fn parse_sentence_units(text: &str, window: SynthesisWindow) -> (Vec<ParsedToken>, Vec<SentenceUnit>) {
    let chinese = is_chinese_context(text);
    let has_seasia = text.chars().any(is_unspaced_seasia_char);
    let keep_words = window.weight == WeightMode::Linguistic;
    let use_linguistic = window.weight == WeightMode::Linguistic;
    let mut tokens = Vec::new();
    let mut units = Vec::new();

    let mut pos = 0usize;
    let mut unit_tok_start = 0usize;
    let mut unit_mapped_start = 0usize;
    let mut unit_chars = 0usize;
    let mut unit_units = 0usize;
    let mut unit_speakable = false;
    let mut line_chars = 0usize;
    let mut buf = String::new();

    let flush_unit = |units: &mut Vec<SentenceUnit>,
                      unit_tok_start: &mut usize,
                      tok_end: usize,
                      unit_mapped_start: &mut usize,
                      mapped_end: usize,
                      unit_chars: &mut usize,
                      unit_units: &mut usize,
                      unit_speakable: &mut bool,
                      buf: &mut String,
                      break_after: BreakKind| {
        if *unit_tok_start < tok_end {
            units.push(SentenceUnit {
                tok_start: *unit_tok_start,
                tok_end,
                mapped_start: *unit_mapped_start,
                mapped_end,
                chars: *unit_chars,
                units: *unit_units,
                speakable: *unit_speakable,
                break_after,
            });
        }
        *unit_tok_start = tok_end;
        *unit_mapped_start = mapped_end;
        *unit_chars = 0;
        *unit_units = 0;
        *unit_speakable = false;
        buf.clear();
    };

    while pos < text.len() {
        let s = &text[pos..];

        // L3: explicit blank-line paragraph break always terminates the current unit.
        if let Some(blank_len) = match_blank_line_run(s) {
            pos += blank_len;
            let prev_len = units.len();
            flush_unit(
                &mut units,
                &mut unit_tok_start,
                tokens.len(),
                &mut unit_mapped_start,
                pos,
                &mut unit_chars,
                &mut unit_units,
                &mut unit_speakable,
                &mut buf,
                BreakKind::Paragraph,
            );
            if units.len() == prev_len {
                if let Some(prev) = units.last_mut() {
                    prev.break_after = BreakKind::Paragraph;
                }
            } else if !units[prev_len].speakable {
                if let Some(prev) = units[..prev_len].iter_mut().rev().find(|u| u.speakable) {
                    prev.break_after = BreakKind::Paragraph;
                }
            }
            unit_mapped_start = pos;
            line_chars = 0;
            continue;
        }

        let TokenStep {
            len,
            width,
            reading,
            punct_run,
        } = next_token_step(text, pos, chinese, keep_words);
        let tok_str = &s[..len];
        let c = tok_str.chars().next().unwrap();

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

        let measured = if use_linguistic {
            reading.as_deref().unwrap_or(tok_str)
        } else {
            tok_str
        };
        let tok_chars = if use_linguistic {
            measured.chars().count()
        } else {
            width
        };
        let tok_units = if use_linguistic {
            linguistic_token_units(measured)
        } else {
            str_budget_weight(tok_str)
        };
        let clause_after = if reading.is_none() {
            token_clause_priority(tok_str, punct_run)
        } else {
            None
        };

        let tok_speakable = reading
            .as_deref()
            .map_or_else(|| has_speakable_char(tok_str), has_speakable_char);
        if let Some(ref spoken) = reading {
            buf.push_str(spoken);
        } else {
            buf.push_str(tok_str);
        }
        unit_speakable |= tok_speakable;
        tokens.push(ParsedToken {
            mapped_start: pos,
            mapped_end: pos + len,
            reading,
            chars: tok_chars,
            units: tok_units,
            clause_after,
            break_override: None,
            is_closing: len == c.len_utf8() && is_closing_punct(c),
            is_non_leading: c == '\u{0E46}',
            is_whitespace: tok_str.chars().all(char::is_whitespace),
            speakable: tok_speakable,
        });
        unit_chars += tok_chars;
        unit_units += tok_units;
        pos += len;
        if c == '\n' {
            line_chars = 0;
        } else {
            line_chars += width;
        }

        let is_terminal_run = punct_run == Some(PunctRunKind::Terminal);
        let is_expressive_term = is_terminal_run && is_expressive_run(tok_str);
        let split_on_nl = c == '\n' && !is_hard_wrap_nl;

        let mut break_kind = if is_dialogue_nl && unit_speakable {
            Some(BreakKind::DialogueTurn)
        } else if is_terminal_run || split_on_nl {
            if is_expressive_term {
                Some(BreakKind::Expressive)
            } else {
                Some(BreakKind::Sentence)
            }
        } else {
            None
        };

        if let Some(mut bk) = break_kind {
            // Attach immediately following closing quotes/brackets/punctuation to this unit.
            while let Some(close) = text[pos..]
                .chars()
                .next()
                .filter(|&ch| is_closing_punct(ch))
            {
                let clen = close.len_utf8();
                let tok = &text[pos..pos + clen];
                let u = if use_linguistic {
                    linguistic_token_units(tok)
                } else {
                    1
                };
                tokens.push(ParsedToken {
                    mapped_start: pos,
                    mapped_end: pos + clen,
                    reading: None,
                    chars: 1,
                    units: u,
                    clause_after: None,
                    break_override: None,
                    is_closing: true,
                    is_non_leading: false,
                    is_whitespace: false,
                    speakable: false,
                });
                buf.push(close);
                unit_chars += 1;
                unit_units += u;
                pos += clen;
                line_chars += 1;
            }

            // Preserve tiny dialogue replies (`"“你去吗？”\n“去。”"`) glued inside one unit,
            // and keep short inline bracket citations (`"Stop![1] He ran away."`, `"走！[1]..."`)
            // attached while recording a top-priority split point carrying the terminal BreakKind.
            if is_terminal_run {
                if let Some(cite_len) = match_inline_bracket_citation(&text[pos..]) {
                    let cite_str = &text[pos..pos + cite_len];
                    let cite_chars = cite_str.chars().count();
                    let cite_units = if use_linguistic {
                        linguistic_token_units(cite_str)
                    } else {
                        cite_chars
                    };
                    tokens.push(ParsedToken {
                        mapped_start: pos,
                        mapped_end: pos + cite_len,
                        reading: None,
                        chars: cite_chars,
                        units: cite_units,
                        clause_after: Some(ClausePriority::InlineFootnote),
                        break_override: Some(bk),
                        is_closing: false,
                        is_non_leading: false,
                        is_whitespace: false,
                        speakable: has_speakable_char(cite_str),
                    });
                    buf.push_str(cite_str);
                    unit_chars += cite_chars;
                    unit_units += cite_units;
                    unit_speakable |= has_speakable_char(cite_str);
                    pos += cite_len;
                    line_chars += cite_chars;
                    break_kind = None;
                }
            }
            match peek_following_newline(&buf, &text[pos..]) {
                Some(FollowNewline::TinyReplyGlue) => {
                    break_kind = None;
                }
                Some(FollowNewline::Paragraph) => {
                    bk = BreakKind::Paragraph;
                }
                Some(FollowNewline::DialogueTurn) => {
                    bk = BreakKind::DialogueTurn;
                }
                None => {}
            }

            if break_kind.is_some() {
                flush_unit(
                    &mut units,
                    &mut unit_tok_start,
                    tokens.len(),
                    &mut unit_mapped_start,
                    pos,
                    &mut unit_chars,
                    &mut unit_units,
                    &mut unit_speakable,
                    &mut buf,
                    bk,
                );
            }
        }
    }

    flush_unit(
        &mut units,
        &mut unit_tok_start,
        tokens.len(),
        &mut unit_mapped_start,
        pos,
        &mut unit_chars,
        &mut unit_units,
        &mut unit_speakable,
        &mut buf,
        BreakKind::End,
    );

    if has_seasia {
        inject_seasia_word_boundaries(text, &mut tokens);
    }

    (tokens, units)
}

struct PlannedChunk {
    tok_start: usize,
    tok_end: usize,
    mapped_start: usize,
    mapped_end: usize,
    break_after: BreakKind,
}

/// Split a single oversized `SentenceUnit` into balanced sub-chunks that fit inside `window`.
/// Picks the highest-priority internal clause boundary closest to the ideal midpoint; falls back
/// to the last whole-token boundary within limits if no clause candidate fits.
fn split_oversized_unit(
    tokens: &[ParsedToken],
    unit: &SentenceUnit,
    window: SynthesisWindow,
    out: &mut Vec<PlannedChunk>,
) {
    let base = unit.tok_start;
    let end = unit.tok_end;
    let n = end - base;
    let mut prefix_u = Vec::with_capacity(n + 1);
    let mut prefix_c = Vec::with_capacity(n + 1);
    prefix_u.push(0usize);
    prefix_c.push(0usize);
    for tok in &tokens[base..end] {
        prefix_u.push(prefix_u.last().copied().unwrap() + tok.units);
        prefix_c.push(prefix_c.last().copied().unwrap() + tok.chars);
    }
    let total_u = prefix_u[n];
    let total_c = prefix_c[n];

    let mut start = base;
    let mut cur_mapped_start = unit.mapped_start;

    while start < end {
        let rem_units = total_u - prefix_u[start - base];
        let rem_chars = total_c - prefix_c[start - base];
        if rem_units <= window.max_units && rem_chars <= window.max_chars {
            out.push(PlannedChunk {
                tok_start: start,
                tok_end: end,
                mapped_start: cur_mapped_start,
                mapped_end: unit.mapped_end,
                break_after: unit.break_after,
            });
            break;
        }

        let chunks_by_units = rem_units.div_ceil(window.max_units);
        let chunks_by_chars = rem_chars.div_ceil(window.max_chars);
        let num_chunks = chunks_by_units.max(chunks_by_chars).max(2);
        let target_units = rem_units / num_chunks;
        let target_chars = rem_chars / num_chunks;

        let mut prefix_units = 0usize;
        let mut prefix_chars = 0usize;
        let mut prefix_speakable = false;
        let mut last_fit: Option<usize> = None;
        let mut best_balanced: Option<(ClausePriority, usize, usize, usize)> = None;
        let mut best_any_clause: Option<(ClausePriority, usize, usize, usize)> = None;

        for (idx, tok) in tokens[start..end].iter().enumerate().map(|(o, t)| (start + o, t)) {
            if idx > start
                && (prefix_units + tok.units > window.max_units
                    || prefix_chars + tok.chars > window.max_chars)
            {
                break;
            }
            prefix_units += tok.units;
            prefix_chars += tok.chars;
            prefix_speakable |= tok.speakable;
            let split_at = idx + 1;
            last_fit = Some(split_at);

            if split_at >= end {
                break;
            }
            if !prefix_speakable {
                continue;
            }
            if let Some(prio) = tok.clause_after {
                // Skip splits that would orphan an immediately following closing quote/bracket
                // or a Thai repetition sign `ๆ` (including spaced `ก ๆ`).
                let mut next_ns = split_at;
                while next_ns < end && tokens[next_ns].is_whitespace {
                    next_ns += 1;
                }
                if tokens[split_at].is_closing
                    || (next_ns < end && tokens[next_ns].is_non_leading)
                {
                    continue;
                }
                let dist_units = prefix_units.abs_diff(target_units);
                let dist_chars = prefix_chars.abs_diff(target_chars);
                let score = (prio, dist_units, dist_chars, split_at);

                let better = |cur: Option<(ClausePriority, usize, usize, usize)>| match cur {
                    None => true,
                    Some((bp, bu, bc, _)) => {
                        prio > bp || (prio == bp && (dist_units, dist_chars) < (bu, bc))
                    }
                };
                if better(best_any_clause) {
                    best_any_clause = Some(score);
                }
                let right_units = rem_units.saturating_sub(prefix_units);
                let right_chars = rem_chars.saturating_sub(prefix_chars);
                if right_units <= window.max_units
                    && right_chars <= window.max_chars
                    && better(best_balanced)
                {
                    best_balanced = Some(score);
                }
            }
        }

        // Real sentence-level footnote boundaries (`走！[1]`) always outrank mid-sentence
        // balanced clause splits (e.g. a comma inside the following sentence). Otherwise prefer
        // balanced splits where both halves fit, then any feasible clause, then last token fit.
        let mut cut = match (best_balanced, best_any_clause) {
            (Some(bal), Some(any))
                if any.0 == ClausePriority::InlineFootnote && any.0 > bal.0 =>
            {
                any.3
            }
            (Some(bal), _) => bal.3,
            (None, Some(any)) => any.3,
            (None, None) => last_fit.unwrap_or(start + 1),
        };

        // Never split right before trailing closing punctuation (e.g. `3.14` | `。` or `甲*64` | `。`).
        while cut < end && tokens[cut].is_closing {
            cut += 1;
        }
        // Never orphan Thai repetition sign `ๆ` at the start of the next chunk (including spaced
        // `ก ๆ`), even on hard cuts.
        while cut > start + 1 && cut < end {
            let mut next_ns = cut;
            while next_ns < end && tokens[next_ns].is_whitespace {
                next_ns += 1;
            }
            if next_ns < end && tokens[next_ns].is_non_leading {
                cut -= 1;
            } else {
                break;
            }
        }
        let break_after = if cut == end {
            unit.break_after
        } else {
            tokens[cut - 1].break_override.unwrap_or(BreakKind::Clause)
        };

        let cut_mapped_end = tokens[cut - 1].mapped_end;
        out.push(PlannedChunk {
            tok_start: start,
            tok_end: cut,
            mapped_start: cur_mapped_start,
            mapped_end: cut_mapped_end,
            break_after,
        });
        cur_mapped_start = cut_mapped_end;
        start = cut;
    }
}

/// Pass 2: declarative whole-sentence planner shared by all models.
fn plan_chunks(
    tokens: &[ParsedToken],
    units: &[SentenceUnit],
    window: SynthesisWindow,
) -> Vec<PlannedChunk> {
    let mut planned: Vec<PlannedChunk> = Vec::new();
    let mut emitted_speakable = 0usize;
    let mut i = 0usize;

    while i < units.len() {
        let cur = &units[i];
        if !cur.speakable {
            // Skip pure-punctuation / whitespace-only units without losing paragraph breaks.
            if cur.break_after == BreakKind::Paragraph {
                if let Some(prev) = planned.last_mut() {
                    prev.break_after = BreakKind::Paragraph;
                }
            }
            i += 1;
            continue;
        }

        if cur.units > window.max_units || cur.chars > window.max_chars {
            split_oversized_unit(tokens, cur, window, &mut planned);
            emitted_speakable += 1;
            i += 1;
            continue;
        }

        let mut group_end = i + 1;
        let mut group_units = cur.units;
        let mut group_chars = cur.chars;
        let mut group_break = cur.break_after;
        let is_first_chunk = emitted_speakable == 0;

        // Whole-sentence packing only: never cross Paragraph, DialogueTurn, or Expressive,
        // and never glue onto a partial next sentence.
        while group_end < units.len() && group_break == BreakKind::Sentence {
            let next = &units[group_end];
            if !next.speakable {
                // Absorb trailing non-speakable noise only if it upgrades the boundary to Paragraph.
                if next.break_after == BreakKind::Paragraph {
                    group_break = BreakKind::Paragraph;
                    group_end += 1;
                    break;
                }
                group_end += 1;
                continue;
            }
            if next.units > window.max_units || next.chars > window.max_chars {
                break;
            }
            if group_units + next.units > window.pack_soft_max
                || group_chars + next.chars > window.max_chars
            {
                break;
            }
            let needs_more = if is_first_chunk {
                group_units < window.first_target
            } else {
                group_units < window.pack_min
            };
            if !needs_more {
                break;
            }
            group_units += next.units;
            group_chars += next.chars;
            group_break = next.break_after;
            group_end += 1;
        }

        let last = &units[group_end - 1];
        planned.push(PlannedChunk {
            tok_start: cur.tok_start,
            tok_end: last.tok_end,
            mapped_start: cur.mapped_start,
            mapped_end: last.mapped_end,
            break_after: group_break,
        });
        emitted_speakable += 1;
        i = group_end;
    }

    if let Some(last) = planned.last_mut() {
        last.break_after = BreakKind::End;
    }
    planned
}

fn split_impl(
    raw_text: &str,
    budget: ChunkBudget,
    mut trace: Option<&mut alignment::Trace>,
) -> Vec<Sentence> {
    let window = budget.window();
    let mapped = preclean(raw_text);
    let text = mapped.text.as_str();
    let (tokens, units) = parse_sentence_units(text, window);
    let planned = plan_chunks(&tokens, &units, window);

    let mut out = Vec::with_capacity(planned.len());
    let mut buf = String::new();
    let planned_len = planned.len();
    for (idx, chunk) in planned.into_iter().enumerate() {
        buf.clear();
        for tok in &tokens[chunk.tok_start..chunk.tok_end] {
            let slice = &text[tok.mapped_start..tok.mapped_end];
            if let Some(trace) = trace.as_deref_mut() {
                trace.record(&mapped, tok.mapped_start, slice, tok.reading.as_deref());
            }
            if let Some(ref spoken) = tok.reading {
                buf.push_str(spoken);
            } else {
                buf.push_str(slice);
            }
        }
        let break_after = if idx + 1 == planned_len {
            BreakKind::End
        } else {
            chunk.break_after
        };
        let spoken = finalize_spoken(&buf, break_after);
        if let Some(trace) = trace.as_deref_mut() {
            trace.emit(&buf, &spoken);
        } else if !spoken.is_empty() {
            let raw_start = if chunk.mapped_start == 0 {
                0
            } else {
                mapped.raw_offset(chunk.mapped_start)
            };
            let raw_end = mapped.raw_offset(chunk.mapped_end);
            out.push(Sentence {
                source: raw_start..raw_end,
                spoken,
                break_after,
            });
        }
    }

    if let Some(last) = out.last_mut() {
        last.break_after = BreakKind::End;
    }
    out
}

/// Maximum weighted unit length of a single owner segment emitted for batched synthesis (`B=4`).
/// ASCII/CJK scalars count as 1 unit; high byte-fallback SE-Asian scalars count as 2 units so
/// Thai B=4 segments stay well below the HTP 256-slot static KV limit.
pub const MAX_BATCH_SEGMENT_CHARS: usize = 96;

/// Split a raw string into trimmed, grapheme-safe, `MAX_BATCH_SEGMENT_CHARS`-unit-bounded segments
/// matching batched synthesis (`B=4`) planning and reader-side alignment.
pub fn split_batch_segments(raw: &str) -> Vec<String> {
    use unicode_segmentation::UnicodeSegmentation;
    let mut parts = Vec::new();
    for piece in split_sentences(raw) {
        let trimmed = piece.trim();
        if trimmed.is_empty() {
            continue;
        }
        let has_seasia = trimmed.chars().any(is_unspaced_seasia_char);
        let segment_unit_cap = if has_seasia {
            MAX_SEASIA_BATCH_SEGMENT_UNITS
        } else {
            MAX_BATCH_SEGMENT_CHARS
        };
        if str_budget_weight(trimmed) <= segment_unit_cap {
            parts.push(trimmed.to_owned());
            continue;
        }
        let word_breaks: Vec<usize> = if has_seasia {
            seasia_word_segmenter()
                .segment_str(trimmed)
                .filter(|&b| b > 0 && b < trimmed.len())
                .collect()
        } else {
            Vec::new()
        };
        // Grapheme-safe weighted split preferring whitespace or ICU4X LSTM word boundaries
        // (and never splitting immediately before Thai repetition sign `ๆ`, even when spaced).
        let g_list: Vec<(usize, &str)> = trimmed.grapheme_indices(true).collect();
        let next_non_ws_is_rep = |from_idx: usize| -> bool {
            let mut j = from_idx;
            while j < g_list.len() && g_list[j].1.chars().all(char::is_whitespace) {
                j += 1;
            }
            j < g_list.len() && g_list[j].1.starts_with('\u{0E46}')
        };
        let mut start_byte = 0usize;
        let mut cur_weight = 0usize;
        let mut last_soft_break: Option<usize> = None;
        let mut wb_idx = 0usize;
        for (gi, &(byte_idx, g)) in g_list.iter().enumerate() {
            let g_end = byte_idx + g.len();
            let g_weight = str_budget_weight(g);
            if cur_weight > 0 && cur_weight + g_weight > segment_unit_cap {
                let cut = match last_soft_break.filter(|&b| b > start_byte) {
                    Some(b) => b,
                    None if next_non_ws_is_rep(gi) => {
                        // Back up before the repeated base grapheme (and any intervening spaces)
                        // so `trimmed[cut..].trim()` never begins with `ๆ`.
                        let mut k = gi;
                        while k > 0 && g_list[k - 1].0 > start_byte {
                            let prev_g = g_list[k - 1].1;
                            k -= 1;
                            if !prev_g.chars().all(char::is_whitespace) {
                                break;
                            }
                        }
                        if g_list[k].0 > start_byte {
                            g_list[k].0
                        } else {
                            byte_idx
                        }
                    }
                    None => byte_idx,
                };
                let chunk = trimmed[start_byte..cut].trim();
                if !chunk.is_empty() {
                    parts.push(chunk.to_owned());
                }
                start_byte = cut;
                cur_weight = str_budget_weight(&trimmed[start_byte..byte_idx]);
                last_soft_break = None;
            }
            cur_weight += g_weight;
            while wb_idx < word_breaks.len() && word_breaks[wb_idx] < g_end {
                wb_idx += 1;
            }
            if !next_non_ws_is_rep(gi + 1) && g_end < trimmed.len() {
                let is_space_break = g.chars().all(char::is_whitespace);
                let is_word_break = wb_idx < word_breaks.len() && word_breaks[wb_idx] == g_end;
                if is_space_break || is_word_break {
                    last_soft_break = Some(g_end);
                }
            }
        }
        let tail = trimmed[start_byte..].trim();
        if !tail.is_empty() {
            parts.push(tail.to_owned());
        }
    }
    parts
}
