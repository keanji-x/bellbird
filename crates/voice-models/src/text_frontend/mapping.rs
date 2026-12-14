//! Byte-offset mapping between pre-cleaned text and the original input string.

use unicode_segmentation::UnicodeSegmentation;

// Synthetic gap spaces and rule breaks retain their old segmentation offset,
// but have no spoken origin. Rust string offsets never use the high bit.
const SYNTHETIC: usize = 1 << (usize::BITS - 1);

/// Original grapheme boundaries, captured before preclean deletes any text.
/// The UTF-16 start uniquely identifies an atom in this item.
#[derive(Clone, Copy)]
pub(super) struct Origin {
    raw_lo: u16,
    raw_hi: u16,
    pub atom_id: u16,
    pub end: u16,
}

impl Origin {
    pub(super) fn capture(raw: &str, leading: u16) -> Vec<Self> {
        let mut out = Vec::with_capacity(raw.chars().count());
        let mut offset = leading;
        for (i, g) in raw.grapheme_indices(true) {
            let end = offset + g.encode_utf16().count() as u16;
            out.push(Self {
                raw_lo: i as u16,
                raw_hi: (i + g.len()) as u16,
                atom_id: offset,
                end,
            });
            offset = end;
        }
        out
    }
}

/// Normalized text paired with a byte-level mapping back to the original input string.
pub(crate) struct MappedText {
    pub(crate) text: String,
    /// Length `text.len() + 1`: `byte_to_raw[i]` is the UTF-8 byte boundary in the
    /// original input corresponding to byte `i` of `text`, and `byte_to_raw[text.len()] = raw.len()`.
    byte_to_raw: Vec<usize>,
}

impl MappedText {
    pub(crate) fn with_capacity(raw_len: usize) -> Self {
        Self {
            text: String::with_capacity(raw_len),
            byte_to_raw: Vec::with_capacity(raw_len + 1),
        }
    }

    pub(crate) fn raw_offset(&self, mapped_pos: usize) -> usize {
        self.byte_to_raw[mapped_pos] & !SYNTHETIC
    }

    pub(super) fn origin(&self, mapped_pos: usize, original: &[Origin]) -> Option<Origin> {
        let raw = *self.byte_to_raw.get(mapped_pos)?;
        if raw & SYNTHETIC != 0 {
            return None;
        }
        let i = original.partition_point(|o| usize::from(o.raw_hi) <= raw);
        original
            .get(i)
            .copied()
            .filter(|o| usize::from(o.raw_lo) <= raw)
    }

    pub(super) fn push_synthetic(&mut self, c: char, pos: usize) {
        self.push_char(c, pos | SYNTHETIC);
    }

    pub(crate) fn push_char(&mut self, c: char, orig_start: usize) {
        let len = c.len_utf8();
        self.text.push(c);
        for _ in 0..len {
            self.byte_to_raw.push(orig_start);
        }
    }

    pub(crate) fn finish(mut self, raw_len: usize) -> Self {
        self.byte_to_raw.push(raw_len);
        self
    }

    pub(crate) fn ends_with_double_newline(&self) -> bool {
        self.text.ends_with("\n\n")
    }

    pub(crate) fn ends_with_newline(&self) -> bool {
        self.text.ends_with('\n')
    }
}
