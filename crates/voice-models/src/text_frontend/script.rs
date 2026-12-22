//! Script classification, local Chinese context detection, byte-fallback budget weighting,
//! and ICU4X LSTM word segmentation for unspaced Southeast Asian scripts.

use unicode_script::{Script, UnicodeScript};

/// True when `text` represents Chinese prose (contains Han characters and no Japanese kana).
pub(crate) fn is_chinese_context(text: &str) -> bool {
    let mut has_han = false;
    for c in text.chars() {
        match c.script() {
            Script::Hiragana | Script::Katakana => return false,
            Script::Han => has_han = true,
            _ => {}
        }
    }
    has_han
}

/// Local sentence/line context check around byte offset `pos` for temperature TN gating.
/// Scans up to ±24 non-space chars within the current sentence/line: returns `true` iff
/// `Script::Han` is present and no Japanese kana or unspaced SE-Asian script appears locally.
pub(crate) fn is_local_chinese_context(text: &str, pos: usize) -> bool {
    const WINDOW_NON_SPACE: usize = 24;
    let scan = |iter: &mut dyn Iterator<Item = char>| -> Option<bool> {
        let mut has_han = false;
        let mut seen = 0usize;
        for c in iter {
            if matches!(c, '\n' | '。' | '！' | '？' | '!' | '?' | ';' | '；') {
                break;
            }
            if c.is_whitespace() {
                continue;
            }
            seen += 1;
            match c.script() {
                Script::Hiragana
                | Script::Katakana
                | Script::Thai
                | Script::Lao
                | Script::Khmer
                | Script::Myanmar => return None,
                Script::Han => has_han = true,
                _ => {}
            }
            if seen >= WINDOW_NON_SPACE {
                break;
            }
        }
        Some(has_han)
    };
    let Some(left_han) = scan(&mut text[..pos].chars().rev()) else {
        return false;
    };
    let Some(right_han) = scan(&mut text[pos..].chars()) else {
        return false;
    };
    left_han || right_han
}

/// True for unspaced SE-Asian scripts that also suffer high UTF-8 byte-fallback ratios (~1.8-2.1
/// tok/char) under MiniCPM-4/VoxCPM2 BPE tokenizers.
pub(crate) fn is_unspaced_seasia_char(c: char) -> bool {
    matches!(
        c.script(),
        Script::Thai | Script::Lao | Script::Khmer | Script::Myanmar
    )
}

/// Unicode ICU4X LSTM word segmenter backed by compiled-in `'static` data (zero heap alloc).
#[inline]
pub(crate) fn seasia_word_segmenter() -> icu_segmenter::WordSegmenterBorrowed<'static> {
    icu_segmenter::WordSegmenter::new_lstm(Default::default())
}

/// Token-budget weight of a single Unicode scalar inside `WeightMode::Char`.
/// SE-Asian byte-fallback scripts count as 2 units (~32 chars / ~60 tokens in `Standard`), and
/// rare 4-byte supplementary scalars (always 4 byte-fallback tokens) count as 3 units.
#[inline]
pub(crate) fn char_budget_weight(c: char) -> usize {
    if is_unspaced_seasia_char(c) {
        2
    } else if c.len_utf8() >= 4 {
        3
    } else {
        1
    }
}

#[inline]
pub(crate) fn str_budget_weight(s: &str) -> usize {
    s.chars().map(char_budget_weight).sum()
}
