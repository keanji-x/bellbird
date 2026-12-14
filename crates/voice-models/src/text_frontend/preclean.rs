//! Pass 1: Unicode, whitespace, emoji, decorative-symbol, and markup pre-cleaning
//! with exact original UTF-8 byte-offset tracking.

use unicode_properties::{GeneralCategory, UnicodeGeneralCategory};

use super::emoji::match_emoji_cluster;
use super::mapping::MappedText;
use super::markup::{
    find_web_url_spans, match_markdown_image, match_markdown_link, match_markdown_line_prefix,
};

pub(crate) fn is_cjk(c: char) -> bool {
    let cp = c as u32;
    matches!(
        cp,
        0x3400..=0x4DBF | 0x4E00..=0x9FFF | 0xF900..=0xFAFF | 0x20000..=0x323AF
    )
}

pub(crate) fn is_cjk_punctuation(c: char) -> bool {
    matches!(
        c,
        '，' | '。'
            | '！'
            | '？'
            | '；'
            | '：'
            | '、'
            | '“'
            | '”'
            | '‘'
            | '’'
            | '（'
            | '）'
            | '《'
            | '》'
            | '【'
            | '】'
            | '「'
            | '」'
            | '『'
            | '』'
            | '—'
            | '―'
            | '…'
            | '·'
            | '・'
            | '～'
    )
}

pub(crate) fn is_horizontal_space(c: char) -> bool {
    c == '\t' || c.general_category() == GeneralCategory::SpaceSeparator
}

pub(crate) fn is_unicode_line_break(c: char) -> bool {
    matches!(
        c.general_category(),
        GeneralCategory::LineSeparator | GeneralCategory::ParagraphSeparator
    )
}

pub(crate) fn is_invisible_or_control(c: char) -> bool {
    if matches!(c, '\r' | '\n' | '\t') || is_unicode_line_break(c) {
        return false;
    }
    matches!(
        c.general_category(),
        GeneralCategory::Control
            | GeneralCategory::Format
            | GeneralCategory::Surrogate
            | GeneralCategory::PrivateUse
            | GeneralCategory::Unassigned
    ) || matches!(c, '\u{FE0E}' | '\u{FE0F}' | '\u{FFFC}' | '\u{FFFD}')
}

fn is_decorative_symbol(c: char) -> bool {
    let cp = c as u32;
    matches!(
        cp,
        0x2500..=0x259F // Box Drawing & Block Elements
            | 0x25A0..=0x25FF // Geometric Shapes (■□◆◇●○▲△▼▽▶▷◀◁▪▫)
            | 0x2022 // • bullet
            | 0x2023 // ‣ triangular bullet
            | 0x203B // ※ reference mark
            | 0x2043 // ⁃ hyphen bullet
            | 0x2720..=0x274B // ornamental stars/florettes (✦✧★☆ etc.)
            | 0x2756 // ❖
            | 0x2765..=0x2767 // ❥❦❧
    )
}

fn is_rule_char(c: char) -> bool {
    matches!(
        c,
        '=' | '-' | '*' | '_' | '~' | '～' | '—' | '―' | '─' | '━' | '═' | '·' | '•' | '#' | '+'
    ) || is_decorative_symbol(c)
}

fn is_non_cjk_alnum(c: char) -> bool {
    c.is_alphanumeric() && !is_cjk(c)
}

fn normalize_fullwidth_char(c: char, prev: Option<char>, next: Option<char>) -> char {
    match c {
        '０'..='９' => char::from_u32('0' as u32 + (c as u32 - '０' as u32)).unwrap_or(c),
        'Ａ'..='Ｚ' => char::from_u32('A' as u32 + (c as u32 - 'Ａ' as u32)).unwrap_or(c),
        'ａ'..='ｚ' => char::from_u32('a' as u32 + (c as u32 - 'ａ' as u32)).unwrap_or(c),
        '－' => '-',
        '％' => '%',
        '．' => {
            let prev_digit = prev.is_some_and(|p| p.is_ascii_digit() || ('０'..='９').contains(&p));
            let next_digit = next.is_some_and(|n| n.is_ascii_digit() || ('０'..='９').contains(&n));
            if prev_digit && next_digit {
                '.'
            } else {
                '。'
            }
        }
        _ => c,
    }
}

/// Returns the byte length of a line (excluding line break) if it is purely a decorative
/// horizontal rule (e.g. `======`, `------`, `******`, `————`, `┌────┐`).
fn match_horizontal_rule_line(s: &str) -> Option<usize> {
    let line_end = s
        .find(|c: char| matches!(c, '\r' | '\n') || is_unicode_line_break(c))
        .unwrap_or(s.len());
    let line = &s[..line_end];
    let mut rule_chars = 0usize;
    let mut has_box_drawing = false;
    for c in line.chars() {
        if is_horizontal_space(c) || is_invisible_or_control(c) {
            continue;
        }
        if !is_rule_char(c) {
            return None;
        }
        if ('\u{2500}'..='\u{259F}').contains(&c) {
            has_box_drawing = true;
        }
        rule_chars += 1;
    }
    if rule_chars >= 3 || (has_box_drawing && rule_chars >= 1) {
        Some(line_end)
    } else {
        None
    }
}

/// Matches an inline repeated decorative symbol run (3+ identical chars like `====`, `~~~~`,
/// `****`, `----`, `····`).
fn match_inline_decorative_run(s: &str) -> usize {
    let Some(first) = s.chars().next() else {
        return 0;
    };
    if !matches!(first, '=' | '~' | '～' | '_' | '*' | '#' | '·' | '•' | '-') {
        return 0;
    }
    let mut count = 0usize;
    let mut len = 0usize;
    for c in s.chars() {
        if c == first {
            count += 1;
            len += c.len_utf8();
        } else {
            break;
        }
    }
    if count >= 3 {
        len
    } else {
        0
    }
}

fn maybe_insert_gap_space(mapped: &mut MappedText, next_str: &str, orig_start: usize) {
    let Some(prev) = mapped.text.chars().next_back() else {
        return;
    };
    let Some(next) = next_str.chars().next() else {
        return;
    };
    let next_norm = normalize_fullwidth_char(next, Some(prev), None);
    if is_non_cjk_alnum(prev) && is_non_cjk_alnum(next_norm) {
        mapped.push_synthetic(' ', orig_start);
    }
}

fn push_inline_cleaned(mapped: &mut MappedText, slice: &str, base_offset: usize) {
    let mut i = 0;
    while i < slice.len() {
        let rest = &slice[i..];
        let emoji_len = match_emoji_cluster(rest);
        if emoji_len > 0 {
            maybe_insert_gap_space(mapped, &rest[emoji_len..], base_offset + i);
            i += emoji_len;
            continue;
        }
        let c = rest.chars().next().unwrap();
        let clen = c.len_utf8();
        if is_invisible_or_control(c) || is_decorative_symbol(c) {
            maybe_insert_gap_space(mapped, &rest[clen..], base_offset + i);
            i += clen;
            continue;
        }
        if is_horizontal_space(c) {
            mapped.push_char(' ', base_offset + i);
            i += clen;
            continue;
        }
        let prev = slice[..i].chars().next_back();
        let next = rest[clen..].chars().next();
        let norm = normalize_fullwidth_char(c, prev, next);
        mapped.push_char(norm, base_offset + i);
        i += clen;
    }
}

/// Pass 1: clean raw audiobook text in a single linear pass while keeping exact original byte offsets.
pub(crate) fn preclean(raw: &str) -> MappedText {
    let url_spans = find_web_url_spans(raw);
    let mut url_idx = 0usize;
    let mut mapped = MappedText::with_capacity(raw.len());
    let mut pos = 0usize;
    let mut at_line_start = true;

    while pos < raw.len() {
        while url_idx < url_spans.len() && url_spans[url_idx].1 <= pos {
            url_idx += 1;
        }
        let s = &raw[pos..];

        // Normalize CRLF / CR / LF / Unicode Line & Paragraph Separators.
        if s.starts_with("\r\n") {
            mapped.push_char('\n', pos);
            pos += 2;
            at_line_start = true;
            continue;
        }
        if let Some(first) = s.chars().next() {
            if matches!(first, '\r' | '\n') || is_unicode_line_break(first) {
                mapped.push_char('\n', pos);
                pos += first.len_utf8();
                at_line_start = true;
                continue;
            }
        }

        // Line-level rules execute at most once per physical line (O(n), never rescans spaces).
        if at_line_start {
            at_line_start = false;
            if let Some(rule_len) = match_horizontal_rule_line(s) {
                if !mapped.text.is_empty() && !mapped.ends_with_double_newline() {
                    if !mapped.ends_with_newline() {
                        mapped.push_synthetic('\n', pos);
                    }
                    mapped.push_synthetic('\n', pos);
                }
                pos += rule_len;
                continue;
            }
            let prefix_len = match_markdown_line_prefix(s);
            if prefix_len > 0 {
                pos += prefix_len;
                continue;
            }
        }

        // Emoji grapheme cluster (UAX #29 + UTS #51).
        let emoji_len = match_emoji_cluster(s);
        if emoji_len > 0 {
            maybe_insert_gap_space(&mut mapped, &s[emoji_len..], pos);
            pos += emoji_len;
            continue;
        }

        // Strict Markdown image `![alt](url)` -> skip completely.
        if let Some(img_len) = match_markdown_image(s) {
            maybe_insert_gap_space(&mut mapped, &s[img_len..], pos);
            pos += img_len;
            continue;
        }

        // Strict Markdown link `[label](url)` -> keep label only.
        if let Some((l_start, l_end, total_len)) = match_markdown_link(s) {
            push_inline_cleaned(&mut mapped, &s[l_start..l_end], pos + l_start);
            pos += total_len;
            continue;
        }

        // Web URLs discovered by `linkify` -> skip in audiobook reading.
        if let Some(&(u_start, u_end)) = url_spans.get(url_idx) {
            if u_start == pos && u_end > pos {
                maybe_insert_gap_space(&mut mapped, &raw[u_end..], pos);
                pos = u_end;
                url_idx += 1;
                continue;
            }
        }

        // Inline repeated decorative runs (`====`, `----`, `****`, `~~~~`, `····`).
        let run_len = match_inline_decorative_run(s);
        if run_len > 0 {
            maybe_insert_gap_space(&mut mapped, &s[run_len..], pos);
            pos += run_len;
            continue;
        }

        let prev_raw = raw[..pos].chars().next_back();
        let c = s.chars().next().unwrap();
        let clen = c.len_utf8();

        if is_invisible_or_control(c) || is_decorative_symbol(c) {
            maybe_insert_gap_space(&mut mapped, &s[clen..], pos);
            pos += clen;
            continue;
        }

        if is_horizontal_space(c) {
            mapped.push_char(' ', pos);
            pos += clen;
            continue;
        }

        let next_raw = s[clen..].chars().next();
        let norm = normalize_fullwidth_char(c, prev_raw, next_raw);
        mapped.push_char(norm, pos);
        pos += clen;
    }

    mapped.finish(raw.len())
}
