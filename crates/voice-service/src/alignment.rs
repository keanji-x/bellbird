//! Private, single-reader state. Never accessed by the producer or the cancel thread.
use std::hash::{DefaultHasher, Hash, Hasher};

use unicode_segmentation::UnicodeSegmentation;
use voice_align::{AlignmentMode, ItemAlignmentCollector};
use voice_contract::CancelToken;
use voice_models::text_frontend::{plan_alignment_for_spoken_with_budget, ChunkBudget};

// Keep no extra copy of the request. Check the caller's UTF-16 slice against
// the actual synthesis input before accepting any origin information.
#[derive(Default, Clone, Copy)]
struct Input {
    len: usize,
    fingerprint: u64,
}

fn fingerprint(text: &str) -> u64 {
    let mut hash = DefaultHasher::new();
    text.hash(&mut hash);
    hash.finish()
}

impl Input {
    fn spoken<'a>(&self, raw: &'a str, leading: u32) -> Option<&'a str> {
        if leading > u16::MAX as u32 || raw.len() > u16::MAX as usize * 3 {
            return None;
        }
        let mut offset = 0;
        let mut start = 0;
        for cluster in raw.graphemes(true) {
            if offset >= leading {
                break;
            }
            offset += cluster.encode_utf16().count() as u32;
            start += cluster.len();
        }
        let end = start.checked_add(self.len)?;
        let spoken = raw.get(start..end)?;
        // The caller may trim the tail but cannot truncate a source cluster.
        (offset == leading
            && raw[end..].trim().is_empty()
            && fingerprint(spoken) == self.fingerprint)
            .then_some(spoken)
    }
}

struct Tap {
    collector: ItemAlignmentCollector,
    done: bool,
}

#[derive(Default)]
pub(super) struct ReaderAlignment {
    inputs: [Input; 4],
    count: usize,
    chunk_budget: ChunkBudget,
    cancel: CancelToken,
    taps: Vec<Option<Tap>>,
}

impl ReaderAlignment {
    pub(super) fn new(
        sentences: &[String],
        chunk_budget: ChunkBudget,
        cancel: CancelToken,
    ) -> Self {
        let mut inputs = [Input::default(); 4];
        if sentences.len() <= inputs.len() {
            for (input, text) in inputs.iter_mut().zip(sentences) {
                *input = Input {
                    len: text.len(),
                    fingerprint: fingerprint(text),
                };
            }
        }
        Self {
            inputs,
            count: sentences.len(),
            chunk_budget,
            cancel,
            taps: Vec::new(),
        }
    }

    pub(super) fn enable<'a>(
        &mut self,
        count: usize,
        mode: u8,
        batch: bool,
        mut item: impl FnMut(usize) -> Option<(&'a str, u32)>,
    ) {
        let expected = std::mem::take(&mut self.count);
        if count != expected || !(1..=4).contains(&count) || mode != AlignmentMode::WordDsp as u8 {
            return;
        }
        let budget = self.chunk_budget;
        self.taps = (0..count)
            .map(|i| {
                if self.cancel.is_cancelled() {
                    return None;
                }
                let (raw, leading) = item(i)?;
                let spoken = self.inputs[i].spoken(raw, leading)?;
                let plan = std::panic::catch_unwind(|| {
                    plan_alignment_for_spoken_with_budget(spoken, leading, batch, budget)
                })
                .ok()?;
                Some(Tap {
                    collector: ItemAlignmentCollector::new(plan)?,
                    done: false,
                })
            })
            .collect();
    }

    pub(super) fn read(&mut self, index: usize, bytes: Option<&[u8]>, done: bool) {
        self.count = 0; // no late enabling after the first read
        let Some(Some(tap)) = self.taps.get_mut(index) else {
            return;
        };
        let Some(bytes) = bytes else {
            self.taps.clear();
            return;
        };
        if tap.done {
            return;
        }
        for chunk in bytes.chunks(8192) {
            if self.cancel.is_cancelled() {
                self.taps.clear();
                return;
            }
            tap.collector.feed_pcm16_le(chunk);
        }
        tap.done = done;
    }

    pub(super) fn abort(&mut self) {
        self.count = 0;
        self.taps.clear();
    }

    pub(super) fn take(&mut self, index: usize) -> Vec<voice_align::AlignmentToken> {
        let Some(slot) = self.taps.get_mut(index) else {
            return Vec::new();
        };
        if !slot.as_ref().is_some_and(|tap| tap.done) {
            return Vec::new();
        }
        let Some(tap) = slot.take() else {
            return Vec::new();
        };
        std::panic::catch_unwind(|| tap.collector.finish(|| self.cancel.is_cancelled()))
            .unwrap_or_default()
    }
}
