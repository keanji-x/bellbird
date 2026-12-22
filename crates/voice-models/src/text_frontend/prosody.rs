//! Pass 3: Audiobook prosody & 4-tier pause normalization (`finalize_spoken`).
//!
//! - L0 (zero pause): CJK inter-character spaces, fixed-width hard wraps, leading `——`
//! - L1 (light breath `，`): mid-sentence `……`/`——`/`～`, short unpunctuated lines, leading `【...】`
//! - L2 (sentence end `。`/`！`/`？`): sentence-final `……`/`——`/`～`, folded bursts
//! - L3 (paragraph break): handled in `mod.rs` on blank lines & horizontal rules

use unicode_normalization::UnicodeNormalization;
use unicode_properties::{GeneralCategoryGroup, UnicodeGeneralCategory};

use super::markup::unwrap_inline_markdown;
use super::preclean::{is_cjk, is_cjk_punctuation};

/// Minimum unpunctuated Chinese line length treated as a fixed-width TXT hard wrap (L0 glue).
pub(crate) const HARD_WRAP_LINE_CHARS: usize = 28;

/// Shared single-source predicate for fixed-width Chinese hard wraps.
pub(crate) fn is_hard_wrap_join(prev_line_chars: usize, prev_char: Option<char>, next_char: Option<char>) -> bool {
    prev_line_chars >= HARD_WRAP_LINE_CHARS
        && prev_char.is_some_and(is_cjk)
        && next_char.is_some_and(is_cjk)
}

/// Returns true iff `s` contains at least one speakable Unicode Letter or Number (UAX #44).
/// Prevents pure-punctuation / pure-symbol strings (`……`, `——`, `？！`) from reaching TTS models.
pub(crate) fn has_speakable_char(s: &str) -> bool {
    s.chars().any(|c| {
        matches!(
            c.general_category_group(),
            GeneralCategoryGroup::Letter | GeneralCategoryGroup::Number
        )
    })
}

fn is_exclam_or_quest(c: char) -> bool {
    matches!(c, '！' | '!' | '？' | '?')
}

fn is_sentence_closer(c: char) -> bool {
    matches!(c, '”' | '’' | '」' | '』' | '》' | '）' | '】' | '"' | '\'' | ')')
}

fn is_at_sentence_end(rest: &[char]) -> bool {
    rest.iter().all(|&c| c.is_whitespace() || is_sentence_closer(c))
}

fn is_at_sentence_start(out: &str) -> bool {
    !has_speakable_char(out)
}

/// Normalize whitespace & single newlines inside a single sentence chunk.
fn clean_whitespace_and_newlines(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len() + 3);
    let mut pending_space = false;
    let mut pending_newline = false;
    let mut line_chars = 0usize;
    let mut prev_line_chars = 0usize;

    for c in raw.trim().chars() {
        if c == '\n' {
            if !pending_newline {
                prev_line_chars = line_chars;
            }
            line_chars = 0;
            pending_newline = true;
            pending_space = false;
            continue;
        }
        if c == ' ' {
            if !out.is_empty() && !pending_newline {
                pending_space = true;
            }
            continue;
        }

        if pending_newline {
            pending_newline = false;
            pending_space = false;
            let prev = out.chars().next_back();
            if is_hard_wrap_join(prev_line_chars, prev, Some(c)) {
                // L0: fixed-width hard line wrap inside a Chinese phrase -> glue without comma.
            } else if is_cjk(c)
                || is_cjk_punctuation(c)
                || prev.is_some_and(|p| is_cjk(p) || is_cjk_punctuation(p))
            {
                if !out.ends_with([
                    '，', '。', '！', '？', '；', '：', '、', ',', '.', '!', '?', ';', ':', '—',
                    '―', '…', '”', '’', '」', '』', '》', '）', '】',
                ]) {
                    out.push('，');
                }
            } else if !out.is_empty() && !out.ends_with(' ') {
                out.push(' ');
            }
        } else if pending_space {
            pending_space = false;
            let prev = out.chars().next_back();
            let drop_space = prev.is_some_and(|p| {
                (is_cjk(p) && is_cjk(c)) || is_cjk_punctuation(p) || is_cjk_punctuation(c)
            });
            if !drop_space && !out.ends_with(' ') {
                out.push(' ');
            }
        }

        out.push(c);
        line_chars += 1;
    }

    out
}

/// Unwrap web-novel lenticular brackets `【系统提示】任务完成` -> `系统提示，任务完成`
/// (adding a light pause only when `【...】` introduces a sentence before more content).
fn unwrap_lenticular_brackets(s: &str) -> String {
    if !s.contains('【') {
        return s.to_string();
    }
    let chars: Vec<char> = s.chars().collect();
    let mut out = String::with_capacity(s.len());
    let mut i = 0usize;
    while i < chars.len() {
        if chars[i] == '【' {
            if let Some(rel_close) = chars[i + 1..].iter().position(|&c| c == '】') {
                let close = i + 1 + rel_close;
                let inner: String = chars[i + 1..close].iter().collect();
                let inner_trimmed = inner.trim();
                let at_start = is_at_sentence_start(&out);
                if !inner_trimmed.is_empty() {
                    out.push_str(inner_trimmed);
                    let next = chars.get(close + 1).copied();
                    let next_is_particle_or_punct = next.is_none()
                        || next.is_some_and(|n| {
                            matches!(
                                n,
                                '的' | '地'
                                    | '得'
                                    | '，'
                                    | '。'
                                    | '！'
                                    | '？'
                                    | '；'
                                    | '：'
                                    | '、'
                                    | ','
                                    | '.'
                                    | '!'
                                    | '?'
                            ) || is_sentence_closer(n)
                        });
                    if at_start
                        && !next_is_particle_or_punct
                        && !inner_trimmed.ends_with(['，', '。', '！', '？', '；', '：', '、'])
                    {
                        out.push('，');
                    }
                }
                i = close + 1;
                continue;
            }
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}

/// Fold compatibility punctuation, repeated punctuation bursts, and audiobook long-pause symbols.
/// When `allow_terminal_pause` is `false` (mid-sentence `BreakKind::Clause` split), trailing
/// pause symbols (`……`/`——`/`～`/`。。。`/`...`) downgrade to `'，'` instead of `'。'`.
fn normalize_punctuation(s: &str, chinese: bool, allow_terminal_pause: bool) -> String {
    let mut expanded = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '‼' => expanded.push('！'),
            '⁉' => expanded.push_str("！？"),
            '⁈' => expanded.push_str("？！"),
            '⁇' | '﹖' => expanded.push('？'),
            '﹗' => expanded.push('！'),
            '﹐' => expanded.push('，'),
            '｡' => expanded.push('。'),
            '､' => expanded.push('、'),
            '―' => expanded.push('—'),
            _ => expanded.push(c),
        }
    }

    let chars: Vec<char> = expanded.chars().collect();
    let mut out = String::with_capacity(expanded.len());
    let mut i = 0usize;

    let push_downgraded_pause = |out: &mut String, rest: &[char]| {
        if is_at_sentence_start(out) {
            // L0: leading `——` / `……` before any speech -> drop to avoid dead air at start.
        } else if is_at_sentence_end(rest) && allow_terminal_pause {
            if !out.ends_with(['。', '！', '？', '!', '?']) {
                out.push('。');
            }
        } else if !out.ends_with(['，', '。', '！', '？', '；', '：', '、', ',', '.', '!', '?']) {
            out.push('，');
        }
    };

    while i < chars.len() {
        let c = chars[i];

        if is_exclam_or_quest(c) {
            let start = i;
            let mut has_q = false;
            let mut has_e = false;
            let mut has_fullwidth = false;
            while i < chars.len() && is_exclam_or_quest(chars[i]) {
                if matches!(chars[i], '？' | '?') {
                    has_q = true;
                } else {
                    has_e = true;
                }
                if matches!(chars[i], '！' | '？') {
                    has_fullwidth = true;
                }
                i += 1;
            }
            let use_full = has_fullwidth || chinese;
            let q = if use_full { '？' } else { '?' };
            let e = if use_full { '！' } else { '!' };
            match (has_q, has_e) {
                (true, true) => {
                    if matches!(chars[start], '？' | '?') {
                        out.push(q);
                        out.push(e);
                    } else {
                        out.push(e);
                        out.push(q);
                    }
                }
                (true, false) => out.push(q),
                (false, true) => out.push(e),
                (false, false) => {}
            }
            continue;
        }

        if c == '…' {
            while i < chars.len() && chars[i] == '…' {
                i += 1;
            }
            if chinese {
                push_downgraded_pause(&mut out, &chars[i..]);
            } else {
                out.push('…');
            }
            continue;
        }

        if c == '。' {
            let start = i;
            while i < chars.len() && chars[i] == '。' {
                i += 1;
            }
            if i - start >= 2 && chinese {
                push_downgraded_pause(&mut out, &chars[i..]);
            } else {
                out.push('。');
            }
            continue;
        }

        if c == '.' {
            let start = i;
            while i < chars.len() && chars[i] == '.' {
                i += 1;
            }
            let count = i - start;
            if count >= 3 {
                if chinese {
                    push_downgraded_pause(&mut out, &chars[i..]);
                } else {
                    out.push_str("...");
                }
            } else {
                for _ in 0..count {
                    out.push('.');
                }
            }
            continue;
        }

        if c == '—' {
            let start = i;
            while i < chars.len() && chars[i] == '—' {
                i += 1;
            }
            if chinese {
                push_downgraded_pause(&mut out, &chars[i..]);
            } else if i - start >= 2 {
                out.push_str("——");
            } else {
                out.push('—');
            }
            continue;
        }

        if matches!(c, '~' | '～') {
            let prev_digit = out.chars().next_back().is_some_and(|p| p.is_ascii_digit());
            while i < chars.len() && matches!(chars[i], '~' | '～') {
                i += 1;
            }
            let next_digit = chars.get(i).is_some_and(|n| n.is_ascii_digit());
            if chinese {
                if prev_digit && next_digit {
                    out.push('到');
                } else {
                    push_downgraded_pause(&mut out, &chars[i..]);
                }
            } else {
                out.push('~');
            }
            continue;
        }

        if matches!(c, '，' | ',' | '、' | '；' | ';' | '：' | ':') {
            while i < chars.len() && chars[i] == c {
                i += 1;
            }
            out.push(c);
            continue;
        }

        out.push(c);
        i += 1;
    }

    // Resolve adjacent pause-punctuation collisions (e.g. `：，` -> `，`, `，。` -> `。`).
    let mut cleaned = String::with_capacity(out.len());
    for c in out.chars() {
        let is_pause = matches!(c, '，' | ',' | '、' | '；' | ';' | '：' | ':');
        let is_term = matches!(c, '。' | '！' | '？' | '!' | '?');
        if is_pause || is_term {
            while cleaned.ends_with(['，', ',', '、', '；', ';', '：', ':']) {
                cleaned.pop();
            }
        }
        cleaned.push(c);
    }

    cleaned
}

/// Only asymmetric paired brackets and directional quotes are stripped when empty.
/// Symmetric ASCII quotes (`"` / `'`) are excluded so adjacent quoted utterances such as
/// `"Go" "Now"` are never merged into `"GoNow"`.
const ASYMMETRIC_PAIRS: &[(char, char)] = &[
    ('(', ')'),
    ('（', '）'),
    ('[', ']'),
    ('【', '】'),
    ('{', '}'),
    ('《', '》'),
    ('<', '>'),
    ('“', '”'),
    ('‘', '’'),
    ('「', '」'),
    ('『', '』'),
];

fn strip_empty_pairs(s: &str) -> String {
    let mut cur = s.to_string();
    loop {
        let chars: Vec<char> = cur.chars().collect();
        let mut next = String::with_capacity(cur.len());
        let mut i = 0usize;
        let mut changed = false;

        while i < chars.len() {
            let c = chars[i];
            if let Some(&(_, close)) = ASYMMETRIC_PAIRS.iter().find(|&&(open, _)| open == c) {
                let mut j = i + 1;
                while j < chars.len()
                    && chars[j] != close
                    && (chars[j].is_whitespace()
                        || matches!(
                            chars[j],
                            '，' | ',' | '、' | '；' | ';' | '：' | ':' | '。' | '.'
                        ))
                {
                    j += 1;
                }
                if j < chars.len() && chars[j] == close {
                    i = j + 1;
                    changed = true;
                    continue;
                }
            }
            next.push(c);
            i += 1;
        }

        if !changed {
            return next;
        }
        cur = next;
    }
}

/// Pass 3: finalize a segmented sentence chunk into clean NFC spoken text for Qwen3 / VoxCPM / Ming.
///
/// Synthetic terminal `'。'` is only appended on natural sentence endings
/// (`break_after != BreakKind::Clause`), never on forced mid-sentence clause splits.
pub(crate) fn finalize_spoken(raw: &str, break_after: super::BreakKind) -> String {
    let nfc: String = raw.nfc().collect();
    let unwrapped = unwrap_inline_markdown(&nfc);
    let compact = clean_whitespace_and_newlines(&unwrapped);
    if compact.is_empty() {
        return String::new();
    }
    let chinese = super::is_chinese_context(&compact);
    let shells = strip_empty_pairs(&compact);
    let unbracketed = if chinese {
        unwrap_lenticular_brackets(&shells)
    } else {
        shells
    };
    let allow_terminal_pause = break_after != super::BreakKind::Clause;
    let punct = normalize_punctuation(&unbracketed, chinese, allow_terminal_pause);
    let shells = strip_empty_pairs(&punct);
    let trimmed = shells
        .trim()
        .trim_start_matches(['，', ',', '、', '；', ';', '：', ':'])
        .trim();
    if !has_speakable_char(trimmed) {
        return String::new();
    }
    let mut out = trimmed.to_string();
    if allow_terminal_pause && out.ends_with(is_cjk) {
        out.push('。');
    }
    out
}
