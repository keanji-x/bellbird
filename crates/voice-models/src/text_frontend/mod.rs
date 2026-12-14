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
pub use alignment::plan_alignment_for_spoken;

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

#[derive(Debug, PartialEq)]
pub(crate) struct Sentence {
    /// Half-open UTF-8 byte range in the original request, including consumed whitespace.
    pub(crate) source: Range<usize>,
    pub(crate) spoken: String,
}

pub(crate) fn split_sentences(text: &str) -> Vec<String> {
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

pub(crate) fn split_with_ranges(raw_text: &str) -> Vec<Sentence> {
    split_impl(raw_text, None)
}

fn split_impl(raw_text: &str, mut trace: Option<&mut alignment::Trace>) -> Vec<Sentence> {
    let mapped = preclean(raw_text);
    let text = mapped.text.as_str();
    let mut out = Vec::new();
    let mut buf = String::new();
    let (mut start, mut pos, mut count, mut line_chars) = (0usize, 0usize, 0usize, 0usize);
    let chinese = text.chars().any(is_cjk);

    let emit = |out: &mut Vec<Sentence>,
                buf: &mut String,
                mapped_start: usize,
                mapped_end: usize,
                trace: Option<&mut alignment::Trace>| {
        let spoken = finalize_spoken(buf);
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
            });
        }
        buf.clear();
    };

    while pos < text.len() {
        let s = &text[pos..];

        // L3: explicit blank-line paragraph break always emits current chunk regardless of length.
        if let Some(blank_len) = match_blank_line_run(s) {
            pos += blank_len;
            if !buf.is_empty() {
                emit(&mut out, &mut buf, start, pos, trace.as_deref_mut());
                count = 0;
            }
            line_chars = 0;
            start = pos;
            continue;
        }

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
        let ratio =
            prefix.ends_with("比分") || prefix.ends_with("比例") || prefix.ends_with("比值");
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
                protected(s).max(1)
            }
            (None, None) => c.len_utf8(),
        };
        let width = s[..len].chars().count();

        // A protected token or atomic punctuation run can exceed the soft limit; never cut mid-token.
        if count > 0 && count + width > 64 {
            emit(&mut out, &mut buf, start, pos, trace.as_deref_mut());
            start = pos;
            count = 0;
        }

        let is_hard_wrap_nl = c == '\n'
            && is_hard_wrap_join(
                line_chars,
                buf.chars().next_back(),
                text[pos + len..].trim_start_matches(' ').chars().next(),
            );

        if let Some(trace) = trace.as_deref_mut() {
            trace.record(
                &mapped,
                pos,
                &s[..len],
                reading.as_ref().map(|(_, s)| s.as_str()),
            );
        }
        if let Some((_, spoken)) = reading {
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

        let is_terminal_run = punct_run.is_some_and(|(_, kind)| kind == PunctRunKind::Terminal);
        let is_pause_run = punct_run.is_some_and(|(_, kind)| kind == PunctRunKind::PauseRun);
        let split_on_nl = c == '\n' && !is_hard_wrap_nl;
        if count >= 64
            || (count >= 10 && (is_terminal_run || split_on_nl))
            || (count >= 42 && (matches!(c, '，' | ',' | '：' | ':') || is_pause_run))
        {
            while let Some(close) = text[pos..]
                .chars()
                .next()
                .filter(|&ch| is_closing_punct(ch))
            {
                if let Some(trace) = trace.as_deref_mut() {
                    trace.record(&mapped, pos, &text[pos..pos + close.len_utf8()], None);
                }
                buf.push(close);
                pos += close.len_utf8();
                line_chars += 1;
            }
            emit(&mut out, &mut buf, start, pos, trace.as_deref_mut());
            start = pos;
            count = 0;
        }
    }
    emit(&mut out, &mut buf, start, pos, trace);
    out
}
