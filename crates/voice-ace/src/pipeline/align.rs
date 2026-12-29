//! Compact per-frame Music LM attention collector for native lyric alignment.

use voice_align::lyric_align::{decode_lyric_alignment, LyricAlignmentTimeline, LyricAttentionInput};
use voice_contract::TtsError;

use crate::{
    config::{AceConfig, AlignAttnMeta},
    frontend::PreparedLyricsAlignment,
    invalid, Flash,
};

pub(crate) fn parse_music_shard_idx(shard: &str) -> Result<usize, TtsError> {
    match shard {
        "music0" => Ok(0),
        "music1" => Ok(1),
        "music2" => Ok(2),
        "music3" => Ok(3),
        "music4" => Ok(4),
        "music5" => Ok(5),
        other => Err(invalid(format!(
            "unsupported align_attn.shard {other:?} (expected music0..=music5)"
        ))),
    }
}

/// Compact collector gathering only vocal lyric token columns per emitted music token frame.
#[derive(Debug, Clone)]
pub(crate) struct AlignAttnCollector {
    pub(crate) shard_idx: usize,
    pub(crate) prefix_cap: usize,
    prefix_token_indices: Vec<usize>,
    probs: Vec<f32>,
    frames: usize,
}

impl AlignAttnCollector {
    /// Construct a collector only when manifest metadata, active shard capability, and prepared
    /// vocal lyric token indices are all present and mutually compatible.
    pub(crate) fn try_new(
        cfg: &AceConfig,
        flash: &Flash,
        lyric_align: Option<&PreparedLyricsAlignment>,
    ) -> Result<Option<Self>, TtsError> {
        let (Some(meta), Some(la)) = (cfg.align_attn.as_ref(), lyric_align) else {
            return Ok(None);
        };
        if la.prefix_token_indices.is_empty() {
            return Ok(None);
        }
        if flash.recurrent_align_attn_cap(&meta.shard)? != Some(meta.prefix_cap) {
            return Ok(None);
        }
        if la.prefix_token_indices.iter().any(|&idx| idx >= meta.prefix_cap) {
            return Ok(None);
        }
        let shard_idx = parse_music_shard_idx(&meta.shard)?;
        Ok(Some(Self {
            shard_idx,
            prefix_cap: meta.prefix_cap,
            prefix_token_indices: la.prefix_token_indices.clone(),
            probs: Vec::new(),
            frames: 0,
        }))
    }

    pub(crate) fn push_row(&mut self, full_row: &[f32]) -> Result<(), TtsError> {
        if full_row.len() != self.prefix_cap {
            return Err(invalid(format!(
                "align_attn row len {} != prefix_cap {}",
                full_row.len(),
                self.prefix_cap
            )));
        }
        self.probs.reserve(self.prefix_token_indices.len());
        for &idx in &self.prefix_token_indices {
            self.probs.push(full_row[idx]);
        }
        self.frames += 1;
        Ok(())
    }

    pub(crate) fn frame_count(&self) -> usize {
        self.frames
    }

    #[cfg(test)]
    pub(crate) fn frames(&self) -> usize {
        self.frames
    }

    #[cfg(test)]
    pub(crate) fn raw_probs(&self) -> &[f32] {
        &self.probs
    }

    fn decode(
        &self,
        la: &PreparedLyricsAlignment,
        meta: &AlignAttnMeta,
    ) -> Option<LyricAlignmentTimeline> {
        let input = LyricAttentionInput {
            probs: &self.probs,
            frames: self.frames,
            tokens: self.prefix_token_indices.len(),
            frame_ms: 40.0,
            lookahead_ms: meta.lookahead_ms,
            blank_prob: meta.blank_prob,
            lines: &la.lines,
        };
        match decode_lyric_alignment(&input) {
            Ok(tl) if !tl.lines.is_empty() && tl.confidence.is_finite() => Some(tl),
            Ok(_) | Err(_) => None,
        }
    }

    pub(crate) fn snapshot(
        &self,
        la: &PreparedLyricsAlignment,
        meta: &AlignAttnMeta,
    ) -> Option<LyricAlignmentTimeline> {
        if self.frames == 0 {
            return None;
        }
        self.decode(la, meta)
            .filter(|tl| tl.lines.iter().any(|l| l.sung))
    }

    pub(crate) fn finish(
        self,
        la: &PreparedLyricsAlignment,
        meta: &AlignAttnMeta,
    ) -> Option<LyricAlignmentTimeline> {
        self.decode(la, meta)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use voice_align::lyric_align::LyricLineSpec;

    fn make_collector(tokens: usize) -> AlignAttnCollector {
        AlignAttnCollector {
            shard_idx: 4,
            prefix_cap: tokens,
            prefix_token_indices: (0..tokens).collect(),
            probs: Vec::new(),
            frames: 0,
        }
    }

    #[test]
    fn snapshot_skips_empty_and_intro_then_emits_partial_without_consuming() {
        let la = PreparedLyricsAlignment {
            prefix_token_indices: vec![0, 1, 2, 3],
            lines: vec![
                LyricLineSpec {
                    line_index: 0,
                    text: "Line one".into(),
                    token_start: 0,
                    token_end: 2,
                    words: Vec::new(),
                },
                LyricLineSpec {
                    line_index: 1,
                    text: "Line two".into(),
                    token_start: 2,
                    token_end: 4,
                    words: Vec::new(),
                },
            ],
        };
        let meta = AlignAttnMeta {
            shard: "music4".into(),
            prefix_cap: 4,
            lookahead_ms: 0,
            blank_prob: 0.20,
        };

        let mut col = make_collector(4);
        assert_eq!(col.frame_count(), 0);
        assert!(col.snapshot(&la, &meta).is_none());

        // Pure intro prefix: all lines stay unsung -> snapshot returns None.
        for _ in 0..10 {
            col.push_row(&[0.0, 0.0, 0.0, 0.0]).unwrap();
        }
        assert_eq!(col.frame_count(), 10);
        assert!(col.snapshot(&la, &meta).is_none());

        // Line 0 enters -> snapshot returns Some(partial) without consuming collector.
        for _ in 0..5 {
            col.push_row(&[0.95, 0.0, 0.0, 0.0]).unwrap();
        }
        for _ in 0..5 {
            col.push_row(&[0.0, 0.95, 0.0, 0.0]).unwrap();
        }
        let snap = col.snapshot(&la, &meta).expect("expected vocal snapshot");
        assert_eq!(snap.duration_ms, 20 * 40);
        assert!(snap.lines[0].sung);
        assert!(!snap.lines[1].sung);
        assert_eq!(col.frame_count(), 20);

        // Line 1 enters -> finish() consumes collector and returns full authoritative timeline.
        for _ in 0..5 {
            col.push_row(&[0.0, 0.0, 0.95, 0.0]).unwrap();
        }
        for _ in 0..5 {
            col.push_row(&[0.0, 0.0, 0.0, 0.95]).unwrap();
        }
        let final_tl = col.finish(&la, &meta).expect("expected final timeline");
        assert_eq!(final_tl.duration_ms, 30 * 40);
        assert!(final_tl.lines[0].sung);
        assert!(final_tl.lines[1].sung);
        assert!(final_tl.confidence.is_finite());
    }

    #[test]
    fn snapshot_returns_none_for_invalid_probs() {
        let la = PreparedLyricsAlignment {
            prefix_token_indices: vec![0],
            lines: vec![LyricLineSpec {
                line_index: 0,
                text: "Hi".into(),
                token_start: 0,
                token_end: 1,
                words: Vec::new(),
            }],
        };
        let meta = AlignAttnMeta {
            shard: "music4".into(),
            prefix_cap: 1,
            lookahead_ms: 0,
            blank_prob: 0.20,
        };
        let mut col = make_collector(1);
        for _ in 0..5 {
            col.push_row(&[f32::NAN]).unwrap();
        }
        assert!(col.snapshot(&la, &meta).is_none());
        assert!(col.finish(&la, &meta).is_none());
    }
}
