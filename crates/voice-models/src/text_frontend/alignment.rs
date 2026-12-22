//! Optional origin trace of the production splitter. Never infer a character's
//! end from its successor: the intervening source may have been deleted.
use unicode_normalization::UnicodeNormalization;
use unicode_segmentation::UnicodeSegmentation;
use voice_align::{AlignmentPlan, Atom};

use super::mapping::{MappedText, Origin};
use super::prosody::has_speakable_char;
use super::{
    is_cjk, is_unspaced_seasia_char, seasia_word_segmenter, split_impl, split_with_ranges_budget,
    ChunkBudget,
};

// Budget per item (KiB): byte map + cleaned text 19, original EGC table 8,
// current scalar origins 4, actual segment storage 10, compact atoms 3.
// Leave the remainder of 64 KiB for temporary sentence normalization.
const MAX_BYTES: usize = 2048;
const MAX_CHARS: usize = 1024;

#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct Span {
    id: u16,
    end: u16,
}

pub(super) struct Trace {
    original: Vec<Origin>,
    spans: Vec<Span>,
    actual: std::vec::IntoIter<String>,
    last_id: Option<u16>,
    word_end: Option<u16>,
    plan: AlignmentPlan,
}

/// Input is the exact string passed to synthesis after the caller's trim.
/// Only B=1 applies an additional Rust trim. Both offsets are in UTF-16 units.
pub fn plan_alignment_for_spoken(
    spoken_input: &str,
    leading_trim_utf16: u32,
    is_batch4: bool,
) -> AlignmentPlan {
    plan_alignment_for_spoken_with_budget(
        spoken_input,
        leading_trim_utf16,
        is_batch4,
        ChunkBudget::Standard,
    )
}

/// Same as [`plan_alignment_for_spoken`], using the caller pipeline's active [`ChunkBudget`] so
/// alignment traces stay 1:1 with `KV >= 512` extended breath-group chunking on `B=1` streams.
pub fn plan_alignment_for_spoken_with_budget(
    spoken_input: &str,
    leading_trim_utf16: u32,
    is_batch4: bool,
    budget: ChunkBudget,
) -> AlignmentPlan {
    let effective_budget = if is_batch4 {
        ChunkBudget::Standard
    } else {
        budget
    };
    if spoken_input.len() > MAX_BYTES
        || spoken_input.chars().count() > MAX_CHARS
        || leading_trim_utf16 > u16::MAX as u32 - spoken_input.encode_utf16().count() as u32
    {
        return AlignmentPlan::default();
    }
    let raw = if is_batch4 {
        spoken_input
    } else {
        spoken_input.trim()
    };
    let removed = spoken_input.len() - spoken_input.trim_start().len();
    let extra = if is_batch4 {
        0
    } else {
        spoken_input[..removed].encode_utf16().count()
    };
    let actual: Vec<String> = if is_batch4 {
        crate::text_frontend::split_batch_segments(raw)
    } else {
        split_with_ranges_budget(raw, effective_budget)
            .into_iter()
            .map(|s| s.spoken)
            .collect()
    };
    if actual.is_empty()
        || actual.capacity() > 128
        || actual.iter().map(String::capacity).sum::<usize>() > 7 * 1024
    {
        return AlignmentPlan::default();
    }
    let mut trace = Trace {
        original: Origin::capture(raw, leading_trim_utf16 as u16 + extra as u16),
        spans: Vec::with_capacity(MAX_CHARS),
        actual: actual.into_iter(),
        last_id: None,
        word_end: None,
        plan: AlignmentPlan::new(),
    };
    split_impl(raw, effective_budget, Some(&mut trace));
    if trace.actual.len() != 0 || trace.plan.atoms().is_empty() {
        trace.plan.reliable = false;
    }
    trace.plan
}

impl Trace {
    /// Called at the exact point the splitter appends an original or expanded
    /// string. Every scalar in one expansion inherits one contiguous atom.
    pub(super) fn record(
        &mut self,
        mapped: &MappedText,
        pos: usize,
        input: &str,
        reading: Option<&str>,
    ) {
        if !self.plan.reliable {
            return;
        }
        let count = reading.unwrap_or(input).chars().count();
        if self.spans.len() + count > MAX_CHARS {
            self.plan.reliable = false;
            return;
        }
        let mut expansion = Span::default();
        for (i, _) in input.char_indices() {
            let span = mapped
                .origin(pos + i, &self.original)
                .map_or(Span::default(), |o| Span {
                    id: o.atom_id,
                    end: o.end,
                });
            if reading.is_none() {
                self.spans.push(span);
            } else if span.end == 0 || (i > 0 && expansion.end != span.id) {
                self.plan.reliable = false;
                return;
            } else {
                if i == 0 {
                    expansion.id = span.id;
                }
                expansion.end = span.end;
            }
        }
        if reading.is_some() {
            self.spans.extend(std::iter::repeat_n(expansion, count));
        }
    }

    pub(super) fn emit(&mut self, buf: &str, spoken: &str) {
        if self.plan.reliable && self.project(buf, spoken).is_none() {
            self.plan.reliable = false;
        }
        self.spans.clear();
    }

    fn project(&mut self, buf: &str, spoken: &str) -> Option<()> {
        if self.spans.is_empty() {
            return spoken.is_empty().then_some(());
        }
        if self
            .last_id
            .is_some_and(|id| self.spans[0].id == id && self.spans[0].end != 0)
        {
            return None; // soft cut through an original EGC, even if the tail is silent
        }
        self.last_id = self.spans.last().filter(|s| s.end != 0).map(|s| s.id);
        if spoken.is_empty() {
            return Some(());
        }

        // Pass 3 may change punctuation and whitespace freely. Require exact
        // NFC equality of every voiced cluster in order, without searching
        // ahead for a match or assigning origins to synthetic punctuation.
        let mut offset = 0;
        let mut source = buf.graphemes(true).filter_map(|g| {
            let start = offset;
            offset += g.chars().count();
            has_speakable_char(g).then_some((g, start..offset))
        });
        let mut remaining = spoken;
        let mut clause_start = true;
        let mut pending: Option<Atom> = None;
        let mut latin = false;
        let mut seasia = false;
        let mut vowel = false;
        let mut has_vowel = false;
        while !remaining.is_empty() {
            let segment = self.actual.next()?;
            if segment.is_empty() {
                return None;
            }
            remaining = remaining.strip_prefix(segment.as_str())?.trim_start();
            let seg_word_breaks: Vec<usize> = if segment.chars().any(is_unspaced_seasia_char) {
                seasia_word_segmenter()
                    .segment_str(segment.as_str())
                    .filter(|&b| b > 0 && b < segment.len())
                    .collect()
            } else {
                Vec::new()
            };
            let mut wb_idx = 0usize;
            let mut at_cut = true;
            for (g_byte_idx, g) in segment.grapheme_indices(true) {
                while wb_idx < seg_word_breaks.len() && seg_word_breaks[wb_idx] < g_byte_idx {
                    wb_idx += 1;
                }
                let at_seasia_word_break = !seg_word_breaks.is_empty()
                    && wb_idx < seg_word_breaks.len()
                    && seg_word_breaks[wb_idx] == g_byte_idx
                    && !g.starts_with('\u{0E46}');
                let c = g.chars().next()?;
                if !has_speakable_char(g) {
                    clause_start |= matches!(
                        c,
                        '，' | ','
                            | '。'
                            | '.'
                            | '！'
                            | '!'
                            | '？'
                            | '?'
                            | '；'
                            | ';'
                            | '：'
                            | ':'
                            | '、'
                    );
                    latin = false;
                    seasia = false;
                    continue;
                }
                let (original, range) = source.next()?;
                let spans = self.spans.get(range)?;
                let span = *spans.first()?;
                if span.end == 0
                    || !spans.iter().all(|&s| s == span)
                    || !original.nfc().eq(g.chars())
                {
                    return None;
                }
                let is_seasia_char = is_unspaced_seasia_char(c);
                let letter = c.is_alphabetic() && !is_cjk(c) && !is_seasia_char;
                if letter && self.word_end == Some(span.id) {
                    return None; // production soft cut inside a word
                }
                self.word_end = None;
                let is_vowel = matches!(c.to_ascii_lowercase(), 'a' | 'e' | 'i' | 'o' | 'u' | 'y');
                let continue_word = (latin && letter) || (seasia && is_seasia_char && !at_seasia_word_break);
                if let Some(atom) = pending
                    .as_mut()
                    .filter(|a| a.start == span.id || (continue_word && a.end == span.id))
                {
                    // The batch hard cut can also divide a single expanded reading.
                    if at_cut {
                        return None;
                    }
                    if atom.start == span.id || (latin && letter && is_vowel && !vowel && has_vowel) {
                        atom.syllables += 1;
                    } else if seasia && is_seasia_char {
                        atom.syllables = atom.syllables.saturating_add(1);
                    }
                    atom.end = span.end;
                } else {
                    if let Some(prev) = pending.take() {
                        self.plan.push(prev);
                    }
                    has_vowel = false;
                    pending = Some(Atom {
                        start: span.id,
                        end: span.end,
                        syllables: 1,
                        clause_start,
                    });
                }
                at_cut = false;
                latin = letter;
                seasia = is_seasia_char;
                vowel = is_vowel;
                has_vowel |= is_vowel;
                clause_start = false;
            }
        }
        if let Some(prev) = pending {
            self.word_end = latin.then_some(prev.end);
            self.plan.push(prev);
        }
        source.next().is_none().then_some(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::text_frontend::split_sentences;

    fn spans(input: &str, leading: u32, batch: bool) -> Vec<(u16, u16)> {
        let plan = plan_alignment_for_spoken(input, leading, batch);
        assert!(plan.reliable, "{input:?} {batch}");
        plan.atoms().iter().map(|a| (a.start, a.end)).collect()
    }

    #[test]
    fn exact_trim_and_segmentation_for_both_paths() {
        let text = format!(" {}", "甲".repeat(64));
        assert_eq!(
            split_sentences(text.trim()),
            [format!("{}。", "甲".repeat(64))]
        );
        assert_eq!(
            crate::text_frontend::split_batch_segments(&text),
            ["甲".repeat(63), "甲。".into()]
        );
        for batch in [false, true] {
            let mapped = spans(&text, 3, batch);
            assert_eq!(mapped.len(), 64);
            assert_eq!(mapped[0], (4, 5));
            assert_eq!(mapped[63], (67, 68));
            assert_eq!(spans(" \u{3000}𠮷乙  ", 2, batch), [(4, 6), (6, 7)]);
            for s in ["   ", "！！", "1️⃣"] {
                assert!(!plan_alignment_for_spoken(s, 0, batch).reliable);
            }
        }
    }

    #[test]
    fn real_graphemes_exclude_deleted_material_and_synthetic_pauses() {
        for batch in [false, true] {
            assert_eq!(spans("甲😀乙", 0, batch), [(0, 1), (3, 4)]);
            assert_eq!(spans("甲1️⃣乙", 0, batch), [(0, 1), (4, 5)]);
            // The existing strict parser speaks a bare "url" but removes "/go".
            assert_eq!(
                spans("甲[label](url)乙", 0, batch),
                [(0, 1), (2, 7), (9, 12), (13, 14)]
            );
            assert_eq!(
                spans("甲[label](/go)乙", 0, batch),
                [(0, 1), (2, 7), (13, 14)]
            );
            assert_eq!(
                spans("【甲】e\u{301}乙", 2, batch),
                [(3, 4), (5, 7), (7, 8)]
            );
            assert_eq!(spans("甲**乙**丙", 0, batch), [(0, 1), (3, 4), (6, 7)]);
            assert_eq!(spans("甲👨‍👩‍👧乙", 0, batch), [(0, 1), (9, 10)]);
        }
    }

    #[test]
    fn expanded_readings_are_indivisible_and_cannot_bridge_holes() {
        for batch in [false, true] {
            assert_eq!(spans("甲38.5℃乙", 0, batch), [(0, 1), (1, 6), (6, 7)]);
            assert_eq!(
                spans("2026年12月14日，第12章", 0, batch),
                [(0, 11), (12, 16)]
            );
            assert!(!plan_alignment_for_spoken("甲38.5😀℃乙", 0, batch).reliable);
            let plan = plan_alignment_for_spoken("甲，38.5℃乙", 0, batch);
            assert_eq!(plan.atoms()[1].syllables, 8);
            assert!(plan.atoms()[1].clause_start);
        }
    }

    #[test]
    fn soft_and_hard_cuts_through_atoms_fall_back_without_changing_text() {
        let soft = format!("{}e\u{301}乙", "甲".repeat(63));
        let before = split_sentences(&soft);
        assert_eq!(before.len(), 2);
        for batch in [false, true] {
            assert!(!plan_alignment_for_spoken(&soft, 0, batch).reliable);
            assert!(!plan_alignment_for_spoken(&"a".repeat(65), 0, batch).reliable);
        }
        assert_eq!(split_sentences(&soft), before);
        // Each 1%甲 expands to five characters. The production B=4 cut
        // at 96 lands inside the 20th expanded reading.
        let hard = "1%甲".repeat(20);
        assert!(plan_alignment_for_spoken(&hard, 0, false).reliable);
        assert!(crate::text_frontend::split_batch_segments(&hard).len() > 1);
        assert!(!plan_alignment_for_spoken(&hard, 0, true).reliable);
    }

    #[test]
    fn rejects_mismatched_spoken_output_and_excessive_plans() {
        let mut trace = Trace {
            original: Origin::capture("甲", 0),
            spans: Vec::new(),
            actual: vec!["乙。".to_owned()].into_iter(),
            last_id: None,
            word_end: None,
            plan: AlignmentPlan::new(),
        };
        split_impl("甲", ChunkBudget::Standard, Some(&mut trace));
        assert!(!trace.plan.reliable);
        assert!(!plan_alignment_for_spoken("甲", u32::MAX, false).reliable);
        assert!(!plan_alignment_for_spoken(&"甲".repeat(385), 0, false).reliable);
        assert!(!plan_alignment_for_spoken(&"a".repeat(65536), 0, true).reliable);
    }
}
