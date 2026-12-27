//! `Flash`-backed [`DsparkBackend`] and end-to-end lossless DSpark v8 Music LM runner.

use voice_contract::{CancelToken, TtsError};

use crate::{
    assets::AceAssets,
    config::{AceConfig, LM_VOCAB, LM_WIDTH},
    dspark::{
        copy_roundtrip_f16_parallel, dspark_draft_ctrl, rollback_gdn_states_parallel,
        DsparkBackend, DsparkSession, MarkovHead, VerifyOutput, VerifySingleOutput,
        DSPARK_BLOCK_SIZE, DSPARK_GDN_HEAD_DIM, DSPARK_GDN_LAYERS_PER_SHARD,
        DSPARK_GDN_ROWS_PER_SHARD, DSPARK_TRACE_ROWS_PER_SHARD,
    },
    invalid,
    music::{self, control_rows_direct, ortho_inject_cpu, rms_norm_dot_pair, SampleParams},
    Flash, RecurrentExtArgs,
};
#[cfg(test)]
use crate::dspark::DsparkResult;

pub const DSPARK_SHARD_IDS: [&str; 9] = [
    "music0", "music1", "music2", "music3", "music4", "music5", "write", "head_raw", "dspark_draft",
];
pub const DSPARK_NUM_TAPS: usize = 5;
pub const DSPARK_TAP_TOTAL_DIM: usize = DSPARK_NUM_TAPS * LM_WIDTH;
const GDN_SHARD_ELEMS: usize = DSPARK_GDN_ROWS_PER_SHARD * DSPARK_GDN_HEAD_DIM;
const TRACE_SHARD_ELEMS: usize = DSPARK_TRACE_ROWS_PER_SHARD * DSPARK_GDN_HEAD_DIM;
const LM_SHARDS: [&str; 6] = ["music0", "music1", "music2", "music3", "music4", "music5"];

pub use super::prefix_cache::{PrefixPrefillCache, PrefixPrefillKey};
use super::prefix_cache::cache_entry_shape_valid;

type PrefillState = (Vec<f32>, Vec<Vec<f32>>, bool, Option<Vec<f32>>, Option<Vec<f32>>);

fn last_music3_step(visits: &[(usize, u8)]) -> Result<usize, TtsError> {
    visits
        .iter()
        .rposition(|&(shard_idx, _)| shard_idx == 3)
        .ok_or_else(|| invalid("visit schedule missing music3 shard"))
}

/// Map `(shard_idx, step_idx)` to the DSpark tap slot `0..5`.
///
/// Exact mapping from `tools/ace-flash/npu/cache_graph.py`:
/// - tap 0: `music0` visit 0 `tap_out`
/// - tap 1: `music1` visit 0 `tap_out`
/// - tap 2: `music3` LAST visit `hidden_out` (step 3 for depth=1, step 5 for depth=2)
/// - tap 3: `music4` visit 0 `tap_out`
/// - tap 4: `music5` visit 0 `tap_out`
#[inline]
fn tap_slot(shard_idx: usize, step_idx: usize, last_m3: usize) -> Option<(usize, bool)> {
    match shard_idx {
        0 if step_idx == 0 => Some((0, true)),
        1 if step_idx == 1 => Some((1, true)),
        3 if step_idx == last_m3 => Some((2, false)),
        4 => Some((3, true)),
        5 => Some((4, true)),
        _ => None,
    }
}

fn copy_tap_rows(taps: &mut [f32], src: &[f32], slot: usize, n: usize) {
    let dst_off = slot * LM_WIDTH;
    for r in 0..n {
        let dst_start = r * DSPARK_TAP_TOTAL_DIM + dst_off;
        taps[dst_start..dst_start + LM_WIDTH].copy_from_slice(&src[r * LM_WIDTH..(r + 1) * LM_WIDTH]);
    }
}

/// Exact FP32 RMSNorm (`weight + 1.0`, `eps = 1e-6`, matching `music::rms_norm_dot_pair`).
///
/// Validates dimensions and delegates to L0 `voice_hal::ops::rmsnorm_batch_plus_one_f64acc`.
pub fn rms_norm_rows(src: &[f32], weight: &[f32], dst: &mut [f32]) -> Result<(), TtsError> {
    let w = weight.len();
    if w == 0 || !src.len().is_multiple_of(w) || dst.len() != src.len() {
        return Err(invalid("rms_norm_rows dimension mismatch"));
    }
    voice_hal::ops::rmsnorm_batch_plus_one_f64acc(src, weight, 1e-6_f64, dst);
    Ok(())
}

fn fill_loop_initial(assets: &AceAssets, pos: usize, dst: &mut [f32]) -> Result<(), TtsError> {
    for (r, row) in dst.as_chunks_mut::<LM_WIDTH>().0.iter_mut().enumerate() {
        assets.loop_initial_row(pos + r, row)?;
    }
    Ok(())
}

fn run_write(model: &Flash, hidden: &[f32], n: usize, cancel: &CancelToken) -> Result<Vec<f32>, TtsError> {
    let span = n * LM_WIDTH;
    if n == 1 || model.supports_input_len("write", span) {
        let out = model.run("write", hidden, cancel)?;
        if out.len() != span {
            return Err(invalid(format!("write output len {} != expected {span}", out.len())));
        }
        Ok(out)
    } else {
        let mut out = vec![0.0f32; span];
        for r in 0..n {
            if cancel.is_cancelled() {
                return Err(TtsError::Cancelled);
            }
            let row = model.run("write", &hidden[r * LM_WIDTH..(r + 1) * LM_WIDTH], cancel)?;
            if row.len() != LM_WIDTH {
                return Err(invalid(format!("write output len {} != expected {LM_WIDTH}", row.len())));
            }
            out[r * LM_WIDTH..(r + 1) * LM_WIDTH].copy_from_slice(&row);
        }
        Ok(out)
    }
}

/// [`DsparkBackend`] wired over an activated [`Flash`] DSpark shard group.
pub struct FlashDsparkBackend<'a> {
    model: &'a Flash,
    assets: &'a AceAssets,
    cfg: &'a AceConfig,
    ctrl_w: usize,
    visits: Vec<(usize, u8)>,
    last_m3: usize,
    emb_eos: Vec<f32>,
    emb_im_end: Vec<f32>,
    mask_emb: Vec<f32>,
    hidden_buf: Vec<f32>,
    next_buf: Vec<f32>,
    tap_buf: Vec<f32>,
    norm_buf: Vec<f32>,
    draft_in: Vec<f32>,
    draft_out: Vec<f32>,
    align_target: Option<(usize, usize)>,
}

impl<'a> FlashDsparkBackend<'a> {
    pub fn new(
        model: &'a Flash,
        assets: &'a AceAssets,
        cfg: &'a AceConfig,
    ) -> Result<Self, TtsError> {
        model.verify_bound_assets(cfg, assets)?;
        let ds = cfg.dspark.as_ref().ok_or_else(|| invalid("AceConfig missing dspark metadata"))?;
        ds.validate(cfg.capacity)?;
        let ctrl_w = cfg.ctrl_width()?;
        let visits = music::visit_schedule(cfg.loop_depth)?;
        let last_m3 = last_music3_step(&visits)?;
        for &(shard_idx, _) in &visits {
            let id = LM_SHARDS[shard_idx];
            model.verify_recurrent_shard(id, cfg.capacity, LM_WIDTH, ctrl_w)?;
            let vi = model
                .recurrent_verify_info(id)?
                .ok_or_else(|| invalid(format!("{id}: missing .v8 verify sibling for DSpark")))?;
            if vi.verify_n != DSPARK_BLOCK_SIZE
                || vi.gdn_shape != (DSPARK_GDN_ROWS_PER_SHARD, DSPARK_GDN_HEAD_DIM)
                || vi.trace_shape != Some((DSPARK_TRACE_ROWS_PER_SHARD, DSPARK_GDN_HEAD_DIM))
            {
                return Err(invalid(format!("{id}: incompatible .v8 verify metadata: {vi:?}")));
            }
            if matches!(shard_idx, 0 | 1 | 4 | 5) && vi.tap_cols != Some(LM_WIDTH) {
                return Err(invalid(format!("{id}: missing tap_out [8, {LM_WIDTH}]")));
            }
        }
        if !model.supports_input_len("head_raw", LM_WIDTH)
            || !model.supports_input_len("head_raw", DSPARK_BLOCK_SIZE * LM_WIDTH)
        {
            return Err(invalid("head_raw must support both n=1 and n=8 inputs"));
        }
        if !model.supports_input_len("write", LM_WIDTH) {
            return Err(invalid("write must support n=1 input"));
        }
        let (emb_eos, emb_im_end) = assets.eos_embeddings()?;
        let mut mask_emb = vec![0.0f32; LM_WIDTH];
        assets.lm_music_embed_row(0, &mut mask_emb)?;
        let b = DSPARK_BLOCK_SIZE;
        Ok(Self {
            model,
            assets,
            cfg,
            ctrl_w,
            visits,
            last_m3,
            emb_eos,
            emb_im_end,
            mask_emb,
            hidden_buf: vec![0.0f32; b * LM_WIDTH],
            next_buf: vec![0.0f32; b * LM_WIDTH],
            tap_buf: vec![0.0f32; b * LM_WIDTH],
            norm_buf: vec![0.0f32; b * LM_WIDTH],
            draft_in: vec![0.0f32; b * LM_WIDTH],
            draft_out: vec![0.0f32; b * LM_WIDTH],
            align_target: None,
        })
    }

    pub(crate) fn set_align_target(&mut self, target: Option<(usize, usize)>) -> Result<(), TtsError> {
        if let Some((shard_idx, cap)) = target {
            if shard_idx >= LM_SHARDS.len() || cap == 0 {
                return Err(invalid(format!("invalid align target ({shard_idx}, {cap})")));
            }
            if self.model.recurrent_align_attn_cap(LM_SHARDS[shard_idx])? != Some(cap) {
                return Err(invalid(format!(
                    "{}: align_attn cap mismatch vs requested {cap}",
                    LM_SHARDS[shard_idx]
                )));
            }
        }
        self.align_target = target;
        Ok(())
    }

    pub fn model_instance_id(&self) -> u64 {
        self.model.instance_id()
    }

    #[allow(clippy::too_many_arguments)]
    fn run_visits(
        &mut self,
        pos: usize,
        n: usize,
        gdn_overrides: &[Option<&[f32]>],
        mut taps_out: Option<&mut [f32]>,
        mut gdn_outs: Option<&mut [Vec<f32>]>,
        mut gdn_traces: Option<&mut [Vec<f32>]>,
        mut align_out: Option<&mut [f32]>,
        cancel: &CancelToken,
    ) -> Result<(), TtsError> {
        if gdn_overrides.len() != self.visits.len() {
            return Err(invalid("gdn_overrides count != visit schedule len"));
        }
        let ctrl = control_rows_direct(pos, n, self.cfg.capacity, self.ctrl_w)?;
        let span = n * LM_WIDTH;
        let decay = self.assets.loop_decay();
        let mut write_buf = Vec::new();
        let mut align_captured = false;
        for (step_idx, &(shard_idx, slot_id)) in self.visits.iter().enumerate() {
            if cancel.is_cancelled() {
                return Err(TtsError::Cancelled);
            }
            if shard_idx == 2 {
                if step_idx == 2 {
                    write_buf = run_write(self.model, &self.hidden_buf[..span], n, cancel)?;
                    fill_loop_initial(self.assets, pos, &mut self.hidden_buf[..span])?;
                }
                ortho_inject_cpu(&mut self.hidden_buf[..span], &write_buf, decay, n);
            }
            let ts = if taps_out.is_some() { tap_slot(shard_idx, step_idx, self.last_m3) } else { None };
            let align_attn_out = match (align_out.as_deref_mut(), self.align_target) {
                (Some(buf), Some((a_shard, a_cap))) if shard_idx == a_shard && !align_captured => {
                    align_captured = true;
                    Some(&mut buf[..n * a_cap])
                }
                _ => None,
            };
            let ext = RecurrentExtArgs {
                gdn_override: gdn_overrides[step_idx],
                tap_out: if matches!(ts, Some((_, true))) { Some(&mut self.tap_buf[..span]) } else { None },
                gdn_trace_out: gdn_traces.as_deref_mut().map(|v| v[step_idx].as_mut_slice()),
                gdn_out: gdn_outs.as_deref_mut().map(|v| v[step_idx].as_mut_slice()),
                align_attn_out,
            };
            self.model.run_recurrent_slot_ext(
                LM_SHARDS[shard_idx],
                &self.hidden_buf[..span],
                &ctrl,
                n,
                slot_id,
                pos,
                &mut self.next_buf[..span],
                ext,
                cancel,
            )?;
            std::mem::swap(&mut self.hidden_buf, &mut self.next_buf);
            if let (Some(taps), Some((slot, from_tap))) = (taps_out.as_deref_mut(), ts) {
                let src = if from_tap { &self.tap_buf[..span] } else { &self.hidden_buf[..span] };
                copy_tap_rows(taps, src, slot, n);
            }
        }
        Ok(())
    }

    fn prefill_prefix(
        &mut self,
        prefix_emb: &[f32],
        prefix_len: usize,
        collect_taps: bool,
        cancel: &CancelToken,
    ) -> Result<PrefillState, TtsError> {
        let b = DSPARK_BLOCK_SIZE;
        let padded = prefix_len.div_ceil(b) * b;
        if padded > self.cfg.capacity {
            return Err(invalid(format!("DSpark padded prefix ({padded}) > capacity ({})", self.cfg.capacity)));
        }
        let n_visits = self.visits.len();
        let mut prev_gdn = vec![vec![0.0f32; GDN_SHARD_ELEMS]; n_visits];
        let mut gdn_outs = vec![vec![0.0f32; GDN_SHARD_ELEMS]; n_visits];
        let mut gdn_traces = vec![vec![0.0f32; TRACE_SHARD_ELEMS]; n_visits];
        let mut taps = vec![0.0f32; b * DSPARK_TAP_TOTAL_DIM];
        let mut prefix_taps = if collect_taps {
            let total_taps = prefix_len
                .checked_mul(DSPARK_TAP_TOTAL_DIM)
                .ok_or_else(|| invalid("prefix_taps size overflow"))?;
            Some(vec![0.0f32; total_taps])
        } else {
            None
        };
        let mut last_hidden = vec![0.0f32; LM_WIDTH];
        let mut last_align_row = self.align_target.map(|(_, cap)| vec![0.0f32; cap]);
        let mut align_block = self.align_target.map(|(_, cap)| vec![0.0f32; b * cap]);
        let mut initial_has_override = false;
        let no_ov = vec![None; n_visits];

        for pos in (0..prefix_len).step_by(b) {
            if cancel.is_cancelled() {
                return Err(TtsError::Cancelled);
            }
            let keep = (prefix_len - pos).min(b);
            self.hidden_buf.fill(0.0);
            self.hidden_buf[..keep * LM_WIDTH].copy_from_slice(&prefix_emb[pos * LM_WIDTH..(pos + keep) * LM_WIDTH]);
            let is_partial = keep < b;
            let is_last_chunk = pos + keep == prefix_len;
            let tr_opt = if is_partial { Some(gdn_traces.as_mut_slice()) } else { None };
            let align_opt = if is_last_chunk { align_block.as_deref_mut() } else { None };
            self.run_visits(pos, b, &no_ov, Some(&mut taps), Some(&mut gdn_outs), tr_opt, align_opt, cancel)?;
            last_hidden.copy_from_slice(&self.hidden_buf[(keep - 1) * LM_WIDTH..keep * LM_WIDTH]);
            if let (Some(dst), Some(blk), Some((_, cap))) = (last_align_row.as_mut(), align_block.as_deref(), self.align_target) {
                if is_last_chunk {
                    dst.copy_from_slice(&blk[(keep - 1) * cap..keep * cap]);
                }
            }
            let keep_taps = &taps[..keep * DSPARK_TAP_TOTAL_DIM];
            self.model.append_kv_pair_rows("dspark_draft", 0, pos, keep_taps, keep, cancel)?;
            if let Some(buf) = prefix_taps.as_mut() {
                let off = pos * DSPARK_TAP_TOTAL_DIM;
                buf[off..off + keep_taps.len()].copy_from_slice(keep_taps);
            }
            if is_partial {
                let mut scratch = vec![vec![0.0f32; GDN_SHARD_ELEMS]; n_visits];
                rollback_gdn_states_parallel(
                    &mut prev_gdn, &gdn_traces, keep, DSPARK_GDN_LAYERS_PER_SHARD, &mut scratch, true, None,
                )?;
                initial_has_override = true;
            } else {
                copy_roundtrip_f16_parallel(&gdn_outs, &mut prev_gdn, None)?;
            }
        }
        Ok((last_hidden, prev_gdn, initial_has_override, prefix_taps, last_align_row))
    }
}

impl DsparkBackend for FlashDsparkBackend<'_> {
    fn block_size(&self) -> usize { DSPARK_BLOCK_SIZE }
    fn vocab_size(&self) -> usize { LM_VOCAB }
    fn capacity(&self) -> usize { self.cfg.capacity }
    fn gdn_layers_per_shard(&self) -> usize { DSPARK_GDN_LAYERS_PER_SHARD }
    fn num_visits(&self) -> usize { self.visits.len() }

    fn draft_logits(&mut self, pos: usize, anchor_tok: usize, cancel: &CancelToken) -> Result<Vec<f32>, TtsError> {
        let b = DSPARK_BLOCK_SIZE;
        self.assets.lm_music_embed_row(anchor_tok, &mut self.draft_in[..LM_WIDTH])?;
        for r in 1..b {
            self.draft_in[r * LM_WIDTH..(r + 1) * LM_WIDTH].copy_from_slice(&self.mask_emb);
        }
        let ctrl = dspark_draft_ctrl(pos, self.cfg.capacity, b)?;
        self.model.run_kv_pair_draft("dspark_draft", &self.draft_in, &ctrl, 0, pos, &mut self.draft_out, cancel)?;
        let logits = self.model.run("head_raw", &self.draft_out, cancel)?;
        if logits.len() != b * LM_VOCAB {
            return Err(invalid(format!("dspark draft head_raw len {} != {}", logits.len(), b * LM_VOCAB)));
        }
        Ok(logits)
    }

    fn verify_block(&mut self, pos: usize, tokens: &[usize], gdn_overrides: &[Option<&[f32]>], cancel: &CancelToken) -> Result<VerifyOutput, TtsError> {
        let mut out = VerifyOutput { logits: Vec::new(), eos_logits: Vec::new(), taps: Vec::new(), gdn_outs: Vec::new(), gdn_traces: Vec::new(), align_attn: None };
        self.verify_block_into(pos, tokens, gdn_overrides, &mut out, cancel)?;
        Ok(out)
    }

    fn verify_block_into(
        &mut self,
        pos: usize,
        tokens: &[usize],
        gdn_overrides: &[Option<&[f32]>],
        out: &mut VerifyOutput,
        cancel: &CancelToken,
    ) -> Result<(), TtsError> {
        let b = DSPARK_BLOCK_SIZE;
        if tokens.len() != b {
            return Err(invalid(format!("verify_block expected {b} tokens, got {}", tokens.len())));
        }
        for (r, &tok) in tokens.iter().enumerate() {
            self.assets.lm_music_embed_row(tok, &mut self.hidden_buf[r * LM_WIDTH..(r + 1) * LM_WIDTH])?;
        }
        let n_visits = self.visits.len();
        let taps_len = b * DSPARK_TAP_TOTAL_DIM;
        if out.taps.len() != taps_len {
            out.taps.resize(taps_len, 0.0);
        }
        if out.gdn_outs.len() != n_visits || out.gdn_outs.iter().any(|v| v.len() != GDN_SHARD_ELEMS) {
            out.gdn_outs = vec![vec![0.0f32; GDN_SHARD_ELEMS]; n_visits];
        }
        if out.gdn_traces.len() != n_visits || out.gdn_traces.iter().any(|v| v.len() != TRACE_SHARD_ELEMS) {
            out.gdn_traces = vec![vec![0.0f32; TRACE_SHARD_ELEMS]; n_visits];
        }
        let align_opt = match self.align_target {
            Some((_, cap)) => {
                let buf = out.align_attn.get_or_insert_with(Vec::new);
                buf.resize(b * cap, 0.0);
                Some(buf.as_mut_slice())
            }
            None => {
                out.align_attn = None;
                None
            }
        };
        self.run_visits(pos, b, gdn_overrides, Some(&mut out.taps), Some(&mut out.gdn_outs), Some(&mut out.gdn_traces), align_opt, cancel)?;
        let norm_w = self.assets.lm_norm_weight();
        rms_norm_rows(&self.hidden_buf, norm_w, &mut self.norm_buf)?;
        let logits = self.model.run("head_raw", &self.norm_buf, cancel)?;
        if logits.len() != b * LM_VOCAB {
            return Err(invalid(format!("verify_block head_raw len {} != {}", logits.len(), b * LM_VOCAB)));
        }
        out.logits = logits;
        out.eos_logits.clear();
        out.eos_logits.reserve(b);
        for row in self.hidden_buf.as_chunks::<LM_WIDTH>().0 {
            out.eos_logits.push(rms_norm_dot_pair(row, norm_w, &self.emb_eos, &self.emb_im_end));
        }
        Ok(())
    }

    fn verify_single(&mut self, pos: usize, token: usize, gdn_overrides: &[Option<&[f32]>], cancel: &CancelToken) -> Result<VerifySingleOutput, TtsError> {
        self.assets.lm_music_embed_row(token, &mut self.hidden_buf[..LM_WIDTH])?;
        let mut gdn_outs = vec![vec![0.0f32; GDN_SHARD_ELEMS]; self.visits.len()];
        let mut align_single = self.align_target.map(|(_, cap)| vec![0.0f32; cap]);
        self.run_visits(pos, 1, gdn_overrides, None, Some(&mut gdn_outs), None, align_single.as_deref_mut(), cancel)?;
        let norm_w = self.assets.lm_norm_weight();
        rms_norm_rows(&self.hidden_buf[..LM_WIDTH], norm_w, &mut self.norm_buf[..LM_WIDTH])?;
        let logits = self.model.run("head_raw", &self.norm_buf[..LM_WIDTH], cancel)?;
        if logits.len() != LM_VOCAB {
            return Err(invalid(format!("verify_single head_raw len {} != {LM_VOCAB}", logits.len())));
        }
        let eos_logit = rms_norm_dot_pair(&self.hidden_buf[..LM_WIDTH], norm_w, &self.emb_eos, &self.emb_im_end);
        Ok(VerifySingleOutput { logits, eos_logit, gdn_outs, align_attn: align_single })
    }

    fn append_kv(&mut self, pos: usize, taps: &[f32], m: usize, cancel: &CancelToken) -> Result<(), TtsError> {
        self.model.append_kv_pair_rows("dspark_draft", 0, pos, taps, m, cancel)
    }

    fn outputs_prevalidated_finite(&self) -> bool {
        // Every shard output in `run_visits` flows through `CompiledSubgraph::run_guarded`,
        // which validates full-buffer IEEE-754 finiteness via ARM64 NEON `all_f32_finite`.
        true
    }
}

fn validate_dspark_start(
    cfg: &AceConfig,
    lm_prefix_ids: &[u32],
    max_tokens: usize,
    params: SampleParams,
) -> Result<usize, TtsError> {
    params.validate()?;
    let prefix_len = lm_prefix_ids.len();
    if prefix_len == 0 || max_tokens == 0 {
        return Err(invalid("lm_prefix_ids and max_tokens must be non-empty"));
    }
    if prefix_len.checked_add(max_tokens).is_none_or(|t| t > cfg.capacity) {
        return Err(invalid(format!("prefix_len ({prefix_len}) + max_tokens ({max_tokens}) > capacity ({})", cfg.capacity)));
    }
    Ok(prefix_len)
}

#[allow(clippy::too_many_arguments)]
fn finalize_dspark_session_start<'a>(
    model: &'a Flash,
    assets: &'a AceAssets,
    markov: &MarkovHead,
    backend: FlashDsparkBackend<'a>,
    prefix_len: usize,
    last_hidden: &[f32],
    prev_gdn: Vec<Vec<f32>>,
    initial_has_override: bool,
    max_tokens: usize,
    seed: u64,
    params: SampleParams,
    cancel: &CancelToken,
) -> Result<(FlashDsparkBackend<'a>, DsparkSession), TtsError> {
    let mut normed = vec![0.0f32; LM_WIDTH];
    rms_norm_rows(last_hidden, assets.lm_norm_weight(), &mut normed)?;
    let mut first_logits = model.run("head_raw", &normed, cancel)?;
    if first_logits.len() != LM_VOCAB {
        return Err(invalid(format!("initial head_raw len {} != {LM_VOCAB}", first_logits.len())));
    }
    if first_logits.iter().any(|v| !v.is_finite()) {
        return Err(invalid("non-finite initial head_raw logits"));
    }
    first_logits.push(f32::NEG_INFINITY);
    first_logits.push(f32::NEG_INFINITY);
    let mut rng_seed = seed;
    let first_token = music::choose(first_logits, &[], &params, &mut rng_seed);
    if first_token >= LM_VOCAB {
        return Err(invalid("invalid initial music token"));
    }
    let session = DsparkSession::new(
        &backend, markov, prefix_len, first_token, prev_gdn, initial_has_override, max_tokens, rng_seed,
    )?;
    Ok((backend, session))
}

/// Prefill prefix and return `(backend, session)` ready for incremental `step_until` calls.
#[allow(clippy::too_many_arguments)]
pub fn start_dspark_flash_session<'a>(
    model: &'a Flash,
    assets: &'a AceAssets,
    cfg: &'a AceConfig,
    markov: &MarkovHead,
    lm_prefix_ids: &[u32],
    max_tokens: usize,
    seed: u64,
    params: SampleParams,
    cancel: &CancelToken,
) -> Result<(FlashDsparkBackend<'a>, DsparkSession), TtsError> {
    let prefix_len = validate_dspark_start(cfg, lm_prefix_ids, max_tokens, params)?;
    let mut backend = FlashDsparkBackend::new(model, assets, cfg)?;
    let prefix_emb = assets.embed_lm_ids(lm_prefix_ids)?;
    let (last_hidden, prev_gdn, initial_has_override, _, _) =
        backend.prefill_prefix(&prefix_emb, prefix_len, false, cancel)?;
    finalize_dspark_session_start(
        model, assets, markov, backend, prefix_len, &last_hidden, prev_gdn,
        initial_has_override, max_tokens, seed, params, cancel,
    )
}

/// Prefill prefix using an optional resident [`PrefixPrefillCache`] slot, returning
/// `(backend, session, cache_hit)`.
///
/// Cross-`Flash` reuse is strictly rejected by matching `cache.flash_instance_id` against
/// `model.instance_id()`. Callers must still ensure the resident `Flash`'s `music0..5` KV slots
/// `[0..prefix_len)` remain intact (i.e. `valid_len >= prefix_len` and not overwritten).
///
/// On a hit, `music0..5` prefill is skipped completely, `dspark_draft`'s append-only KV bank
/// is replayed from `pos = 0` using `prefix_taps`, and `initial_has_override` is always forced
/// `true` so the first verify (or tail single-step) call resets GDN state at `pos = prefix_len`
/// (even when `prefix_len` is a multiple of 8). On a miss, `cache_slot` is cleared before
/// prefill runs and repopulated only after prefill completes successfully.
#[allow(clippy::too_many_arguments)]
pub fn start_dspark_flash_session_with_cache<'a>(
    model: &'a Flash,
    assets: &'a AceAssets,
    cfg: &'a AceConfig,
    markov: &MarkovHead,
    lm_prefix_ids: &[u32],
    max_tokens: usize,
    seed: u64,
    params: SampleParams,
    cache_slot: &mut Option<PrefixPrefillCache>,
    cancel: &CancelToken,
) -> Result<(FlashDsparkBackend<'a>, DsparkSession, bool), TtsError> {
    start_dspark_flash_session_with_cache_and_align(
        model, assets, cfg, markov, lm_prefix_ids, max_tokens, seed, params, cache_slot, 0, None, cancel,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn start_dspark_flash_session_with_cache_and_align<'a>(
    model: &'a Flash,
    assets: &'a AceAssets,
    cfg: &'a AceConfig,
    markov: &MarkovHead,
    lm_prefix_ids: &[u32],
    max_tokens: usize,
    seed: u64,
    params: SampleParams,
    cache_slot: &mut Option<PrefixPrefillCache>,
    seg_id: u64,
    align_collector: Option<crate::pipeline::align::AlignAttnCollector>,
    cancel: &CancelToken,
) -> Result<(FlashDsparkBackend<'a>, DsparkSession, bool), TtsError> {
    let t_pf0 = crate::perf::enabled().then(std::time::Instant::now);
    let prefix_len = validate_dspark_start(cfg, lm_prefix_ids, max_tokens, params)?;
    let mut backend = FlashDsparkBackend::new(model, assets, cfg)?;
    let align_target = align_collector.as_ref().map(|c| (c.shard_idx, c.prefix_cap));
    let align_key_target = align_target.map(|(idx, cap)| (LM_SHARDS[idx], cap));
    let align_cap = align_target.map(|(_, cap)| cap);
    backend.set_align_target(align_target)?;
    let flash_id = backend.model_instance_id();
    let key = PrefixPrefillKey::from_run_with_align(cfg, assets, lm_prefix_ids, align_key_target);
    let n_visits = backend.visits.len();

    let hit = cache_slot.as_ref().is_some_and(|c| {
        c.matches_for_flash(flash_id, &key)
            && cache_entry_shape_valid(c, prefix_len, n_visits, align_cap)
    });

    let (last_hidden, prev_gdn, initial_has_override, last_align_row, cache_hit) = if hit {
        let cached = cache_slot.as_ref().expect("checked above");
        backend
            .model
            .append_kv_pair_rows("dspark_draft", 0, 0, &cached.prefix_taps, prefix_len, cancel)?;
        (
            cached.last_hidden.clone(),
            cached.prev_gdn.clone(),
            true,
            cached.last_align_row.clone(),
            true,
        )
    } else {
        *cache_slot = None;
        let prefix_emb = assets.embed_lm_ids(lm_prefix_ids)?;
        let (lh, pg, init_ov, taps_opt, align_row_opt) =
            backend.prefill_prefix(&prefix_emb, prefix_len, true, cancel)?;
        let prefix_taps = taps_opt.expect("prefix_taps collected when collect_taps=true");
        *cache_slot = Some(PrefixPrefillCache {
            flash_instance_id: flash_id,
            key,
            last_hidden: lh.clone(),
            prev_gdn: pg.clone(),
            prefix_taps,
            last_align_row: align_row_opt.clone(),
        });
        (lh, pg, init_ov, align_row_opt, false)
    };

    let (backend, mut session) = finalize_dspark_session_start(
        model, assets, markov, backend, prefix_len, &last_hidden, prev_gdn,
        initial_has_override, max_tokens, seed, params, cancel,
    )?;
    if let (Some(col), Some(row)) = (align_collector, last_align_row.as_deref()) {
        session.attach_align_collector(col, row)?;
    }
    if let Some(t0) = t_pf0 {
        let wall_ms = crate::perf::us_to_ms(crate::perf::elapsed_us(t0));
        let cached = u8::from(cache_hit);
        crate::perf::emit(|| {
            format!(
                "ev=lm_prefill t_ms={} seg={seg_id} wall_ms={wall_ms:.2} cached={cached} tokens={prefix_len}",
                crate::perf::mono_ms(),
            )
        });
    }
    Ok((backend, session, cache_hit))
}

/// Run end-to-end lossless DSpark v8 prefix prefill + speculative decoding over an activated [`Flash`] group.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub fn generate_dspark_flash(
    model: &Flash,
    assets: &AceAssets,
    cfg: &AceConfig,
    markov: &MarkovHead,
    lm_prefix_ids: &[u32],
    max_tokens: usize,
    seed: u64,
    params: SampleParams,
    on_progress: Option<&mut dyn FnMut(usize, usize)>,
    cancel: &CancelToken,
) -> Result<DsparkResult, TtsError> {
    let (mut backend, mut session) = start_dspark_flash_session(
        model, assets, cfg, markov, lm_prefix_ids, max_tokens, seed, params, cancel,
    )?;
    let _ = session.step_until(&mut backend, markov, max_tokens, params, on_progress, None, cancel)?;
    Ok(session.into_result())
}

#[cfg(test)]
#[path = "flash_tests.rs"]
mod tests;
