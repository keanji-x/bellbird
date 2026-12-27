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

    #[cfg(test)]
    pub(crate) fn frames(&self) -> usize {
        self.frames
    }

    #[cfg(test)]
    pub(crate) fn raw_probs(&self) -> &[f32] {
        &self.probs
    }

    pub(crate) fn finish(
        self,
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
            Ok(tl) if !tl.lines.is_empty() => Some(tl),
            Ok(_) | Err(_) => None,
        }
    }

    pub(crate) fn finish_with_skip(
        self,
        la: &PreparedLyricsAlignment,
        meta: &AlignAttnMeta,
        skip_frames: usize,
    ) -> Option<LyricAlignmentTimeline> {
        let mut tl = self.finish(la, meta)?;
        rebase_timeline_for_skip(&mut tl, skip_frames);
        Some(tl)
    }
}

/// Shift and clip a decoded timeline after discarding `skip_frames` leading rolling-reference frames.
pub(crate) fn rebase_timeline_for_skip(timeline: &mut LyricAlignmentTimeline, skip_frames: usize) {
    if skip_frames == 0 {
        return;
    }
    let skip_ms = u32::try_from(skip_frames).unwrap_or(u32::MAX).saturating_mul(40);
    let new_dur = timeline.duration_ms.saturating_sub(skip_ms);
    timeline.duration_ms = new_dur;
    let mut any_sung = false;
    for line in &mut timeline.lines {
        if !line.sung {
            continue;
        }
        let s = line.start_ms.saturating_sub(skip_ms).min(new_dur);
        let e = line.end_ms.saturating_sub(skip_ms).min(new_dur);
        if s >= e {
            line.sung = false;
            line.start_ms = 0;
            line.end_ms = 0;
            line.words.clear();
            continue;
        }
        line.start_ms = s;
        line.end_ms = e;
        line.words.retain_mut(|w| {
            let ws = w.start_ms.saturating_sub(skip_ms).clamp(s, e);
            let we = w.end_ms.saturating_sub(skip_ms).clamp(s, e);
            if ws >= we {
                false
            } else {
                w.start_ms = ws;
                w.end_ms = we;
                true
            }
        });
        any_sung = true;
    }
    if !any_sung {
        timeline.confidence = 0.0;
    }
}
