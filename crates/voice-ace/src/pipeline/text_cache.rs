//! Stage 1 text conditioning LRU cache, rolling reference clamping, and flow group routing.

use std::{collections::VecDeque, sync::Arc};
use voice_contract::{CancelToken, TtsError};
use voice_runtime::PerfHint;
use crate::{
    config::{AceConfig, DIT_HIDDEN_DIM},
    flow::FlowShards,
    frontend::PreparedSong,
    invalid, wall_ms,
};
use super::{flow, AceMusicPipeline, MusicProgress, MusicStage, ROLLING_REDO_FRAMES};

pub(super) const TEXT_COND_CACHE_CAP: usize = 4;

type TextCondKey = (Vec<u32>, Vec<u32>);
pub(super) type TextCondVal = (Arc<Vec<f32>>, Arc<Vec<f32>>);

/// Fixed-capacity LRU cache for Stage 1 projected text conditioning (`prompt_proj`, `lyrics_proj`).
pub(super) struct TextCondCache {
    capacity: usize,
    entries: VecDeque<(TextCondKey, TextCondVal)>,
}

impl TextCondCache {
    pub(super) fn new(capacity: usize) -> Self {
        Self { capacity: capacity.max(1), entries: VecDeque::with_capacity(capacity.max(1)) }
    }

    pub(super) fn get(&mut self, prompt_ids: &[u32], lyrics_ids: &[u32]) -> Option<TextCondVal> {
        let pos = self.entries.iter().position(|((p, l), _)| p.as_slice() == prompt_ids && l.as_slice() == lyrics_ids)?;
        let entry = self.entries.remove(pos)?;
        let val = (entry.1 .0.clone(), entry.1 .1.clone());
        self.entries.push_back(entry);
        Some(val)
    }

    pub(super) fn insert(&mut self, prompt_ids: Vec<u32>, lyrics_ids: Vec<u32>, prompt_proj: Arc<Vec<f32>>, lyrics_proj: Arc<Vec<f32>>) {
        if let Some(pos) = self.entries.iter().position(|((p, l), _)| p.as_slice() == prompt_ids.as_slice() && l.as_slice() == lyrics_ids.as_slice()) {
            self.entries.remove(pos);
        } else if self.entries.len() >= self.capacity {
            self.entries.pop_front();
        }
        self.entries.push_back(((prompt_ids, lyrics_ids), (prompt_proj, lyrics_proj)));
    }
}

/// Clamp or drop `initial_reference_latents` against the actual LM token count `total_frames`
/// and window width `window_frames` so early EOS never fails flow rendering and at least 50%
/// of each segment is fresh audio.
///
/// Always retains a contiguous trailing suffix of the previous segment's tail.
pub fn resolve_effective_reference(
    initial_reference: Option<&[f32]>,
    total_frames: usize,
    window_frames: usize,
    redo_frames: usize,
) -> Option<(&[f32], usize)> {
    let ref_lat = initial_reference?;
    if ref_lat.is_empty() || !ref_lat.len().is_multiple_of(crate::config::LATENT_DIM) {
        return None;
    }
    if ref_lat.iter().any(|v| !v.is_finite()) {
        return None;
    }
    if window_frames <= 1 {
        return None;
    }
    // Unconditionally cap reference latents to <= 50% of actual LM tokens and < window width,
    // guaranteeing at least half of emitted PCM is fresh audio (never 1 frame / 40 ms).
    let max_ref = (total_frames / 2).min(window_frames.saturating_sub(1));
    if max_ref == 0 || max_ref <= redo_frames {
        return None;
    }
    let ref_frames = ref_lat.len() / crate::config::LATENT_DIM;
    let keep_frames = ref_frames.min(max_ref);
    let start_elem = (ref_frames - keep_frames) * crate::config::LATENT_DIM;
    Some((&ref_lat[start_elem..], keep_frames))
}

pub(super) fn choose_flow_group(
    cfg: &AceConfig,
    p_len: usize,
    l_len: usize,
    music_tokens_len: Option<usize>,
    resolved_reference: Option<&[f32]>,
) -> (bool, FlowShards, usize, usize, usize) {
    let use_short_dit = cfg.short_dit.as_ref().is_some_and(|sd| {
        if sd.frames < 4 || p_len.checked_add(l_len).is_none_or(|s| s > sd.effective_text_budget(cfg)) {
            return false;
        }
        if sd.frames == cfg.frames {
            // ace-v3 dual-text short_dit applies to any song length (incl. multi-window).
            return true;
        }
        let Some(tok_len) = music_tokens_len else {
            return false;
        };
        if tok_len > sd.frames {
            return false;
        }
        if resolved_reference.is_none() {
            return true;
        }
        let sd_redo = flow::window_overlap(sd.frames).min(ROLLING_REDO_FRAMES);
        let long_redo = flow::window_overlap(cfg.frames).min(ROLLING_REDO_FRAMES);
        let short_ref = resolve_effective_reference(resolved_reference, tok_len, sd.frames, sd_redo);
        let long_ref = resolve_effective_reference(resolved_reference, tok_len, cfg.frames, long_redo);
        matches!((short_ref, long_ref), (None, None))
            || matches!((short_ref, long_ref), (Some((_, sn)), Some((_, ln))) if sn == ln)
    });
    match (&cfg.short_dit, use_short_dit) {
        (Some(sd), true) => (
            true,
            FlowShards::short_for(cfg, sd),
            sd.frames,
            sd.dit_seq,
            sd.effective_text_budget(cfg),
        ),
        _ => (
            false,
            FlowShards::long(),
            cfg.frames,
            cfg.dit_seq,
            cfg.text_budget,
        ),
    }
}

impl AceMusicPipeline {
    pub(super) fn ensure_text_cond(
        &self,
        cfg: &AceConfig,
        prepared: &PreparedSong,
        text_perf: PerfHint,
        cancel: &CancelToken,
        on_progress: &mut dyn FnMut(MusicProgress),
    ) -> Result<(TextCondVal, f64), TtsError> {
        let (p_len, l_len) = (prepared.prompt_ids.len(), prepared.lyrics_ids.len());
        let exp_l = cfg.lyrics_max.checked_mul(DIT_HIDDEN_DIM).ok_or_else(|| invalid("lyrics_max * DIT_HIDDEN_DIM overflow"))?;
        let keep_l = l_len.checked_mul(DIT_HIDDEN_DIM).ok_or_else(|| invalid("l_len * DIT_HIDDEN_DIM overflow"))?;
        let exp_p = cfg.prompt_max.checked_mul(DIT_HIDDEN_DIM).ok_or_else(|| invalid("prompt_max * DIT_HIDDEN_DIM overflow"))?;
        let keep_p = p_len.checked_mul(DIT_HIDDEN_DIM).ok_or_else(|| invalid("p_len * DIT_HIDDEN_DIM overflow"))?;

        let t_text = wall_ms();
        let cached = self.text_cache.lock().ok().and_then(|mut c| c.get(&prepared.prompt_ids, &prepared.lyrics_ids));
        if let Some(pair) = cached {
            on_progress(MusicProgress { stage: MusicStage::EncodingText, current: 2, total: 2 });
            return Ok((pair, 0.0));
        }
        let lyrics_in = self.assets.embed_lyrics(&prepared.lyrics_ids, cfg.lyrics_max)?;
        let mut lyrics_vec = self.with_ephemeral_group(cfg, &["lyrics0", "lyrics1"], text_perf, cancel, |m| {
            let mid = m.run("lyrics0", &lyrics_in, cancel)?; m.run("lyrics1", &mid, cancel)
        })?;
        if lyrics_vec.len() != exp_l { return Err(invalid("lyrics1 output length mismatch")); }
        lyrics_vec.truncate(keep_l);
        on_progress(MusicProgress { stage: MusicStage::EncodingText, current: 1, total: 2 });
        if cancel.is_cancelled() { return Err(TtsError::Cancelled); }

        let prompt_in = self.assets.embed_prompt(&prepared.prompt_ids, cfg.prompt_max)?;
        let mut prompt_vec = self.with_ephemeral_group(cfg, &["prompt0", "prompt1"], text_perf, cancel, |m| {
            let mid = m.run("prompt0", &prompt_in, cancel)?; m.run("prompt1", &mid, cancel)
        })?;
        if prompt_vec.len() != exp_p { return Err(invalid("prompt1 output length mismatch")); }
        prompt_vec.truncate(keep_p);
        on_progress(MusicProgress { stage: MusicStage::EncodingText, current: 2, total: 2 });
        let pp = Arc::new(prompt_vec);
        let lp = Arc::new(lyrics_vec);
        if let Ok(mut c) = self.text_cache.lock() {
            c.insert(prepared.prompt_ids.clone(), prepared.lyrics_ids.clone(), pp.clone(), lp.clone());
        }
        Ok(((pp, lp), wall_ms() - t_text))
    }
}
