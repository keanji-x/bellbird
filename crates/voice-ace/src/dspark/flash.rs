//! `Flash`-backed [`DsparkBackend`] and end-to-end lossless DSpark v8 Music LM runner.

use voice_contract::{CancelToken, TtsError};

use crate::{
    assets::AceAssets,
    config::{AceConfig, LM_VOCAB, LM_WIDTH},
    dspark::{
        copy_roundtrip_f16_parallel, dspark_draft_ctrl, rollback_gdn_states_parallel,
        DsparkBackend, DsparkResult, DsparkSession, MarkovHead, VerifyOutput, VerifySingleOutput,
        DSPARK_BLOCK_SIZE, DSPARK_GDN_HEAD_DIM, DSPARK_GDN_LAYERS_PER_SHARD,
        DSPARK_GDN_ROWS_PER_SHARD, DSPARK_TRACE_ROWS_PER_SHARD,
    },
    invalid,
    music::{self, control_rows_direct, ortho_inject_cpu, rms_norm_dot_pair, SampleParams},
    Flash, RecurrentExtArgs,
};

pub const DSPARK_SHARD_IDS: [&str; 9] = [
    "music0", "music1", "music2", "music3", "music4", "music5", "write", "head_raw", "dspark_draft",
];
pub const DSPARK_NUM_TAPS: usize = 5;
pub const DSPARK_TAP_TOTAL_DIM: usize = DSPARK_NUM_TAPS * LM_WIDTH;
const GDN_SHARD_ELEMS: usize = DSPARK_GDN_ROWS_PER_SHARD * DSPARK_GDN_HEAD_DIM;
const TRACE_SHARD_ELEMS: usize = DSPARK_TRACE_ROWS_PER_SHARD * DSPARK_GDN_HEAD_DIM;
const LM_SHARDS: [&str; 6] = ["music0", "music1", "music2", "music3", "music4", "music5"];

type PrefillState = (Vec<f32>, Vec<Vec<f32>>, bool, Option<Vec<f32>>);

/// Complete lossless cache key for a resident DSpark LM prefix prefill snapshot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrefixPrefillKey {
    pub prefix_ids: Vec<u32>,
    pub loop_depth: usize,
    pub capacity: usize,
    pub model_fp: Option<[u8; 16]>,
    pub assets_fp: [u8; 16],
    pub dspark_append_seq: Option<usize>,
}

impl PrefixPrefillKey {
    pub fn from_run(cfg: &AceConfig, assets: &AceAssets, prefix_ids: &[u32]) -> Self {
        Self {
            prefix_ids: prefix_ids.to_vec(),
            loop_depth: cfg.loop_depth,
            capacity: cfg.capacity,
            model_fp: cfg.model_fp,
            assets_fp: assets.model_fp(),
            dspark_append_seq: cfg.dspark.as_ref().and_then(|d| d.append_seq),
        }
    }
}

/// Cached post-prefill state tied strictly to a single live resident LM `Flash` instance.
///
/// Storing `prefix_taps` lets cache hits replay `dspark_draft`'s append-only KV bank from
/// `pos = 0` with zero plugin changes, while `music0..5` reuse their resident KV prefix
/// `[0..prefix_len)` and reset GDN state via `gdn_override = Some(&prev_gdn[step_idx])` at
/// `pos = prefix_len`.
pub struct PrefixPrefillCache {
    pub flash_instance_id: u64,
    pub key: PrefixPrefillKey,
    pub last_hidden: Vec<f32>,
    pub prev_gdn: Vec<Vec<f32>>,
    pub prefix_taps: Vec<f32>,
}

impl PrefixPrefillCache {
    pub fn matches(&self, key: &PrefixPrefillKey) -> bool {
        &self.key == key
    }

    pub fn matches_for_flash(&self, flash_instance_id: u64, key: &PrefixPrefillKey) -> bool {
        self.flash_instance_id == flash_instance_id && self.matches(key)
    }

    pub fn byte_len(&self) -> usize {
        let gdn: usize = self.prev_gdn.iter().map(|v| v.len()).sum();
        (self.last_hidden.len() + gdn + self.prefix_taps.len()) * std::mem::size_of::<f32>()
    }
}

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
pub fn rms_norm_rows(src: &[f32], weight: &[f32], dst: &mut [f32]) -> Result<(), TtsError> {
    let w = weight.len();
    if w == 0 || !src.len().is_multiple_of(w) || dst.len() != src.len() {
        return Err(invalid("rms_norm_rows dimension mismatch"));
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: baseline ARMv8.0-A NEON unconditionally provides float64x2_t and f32<->f64 cvt.
        unsafe {
            use core::arch::aarch64::*;
            let ones = vdupq_n_f64(1.0);
            for (x, y) in src.chunks_exact(w).zip(dst.chunks_exact_mut(w)) {
                let mut acc0 = vdupq_n_f64(0.0);
                let mut acc1 = vdupq_n_f64(0.0);
                let mut i = 0usize;
                let xp = x.as_ptr();
                while i + 4 <= w {
                    let xv = vld1q_f32(xp.add(i));
                    let d0 = vcvt_f64_f32(vget_low_f32(xv));
                    let d1 = vcvt_high_f64_f32(xv);
                    acc0 = vaddq_f64(acc0, vmulq_f64(d0, d0));
                    acc1 = vaddq_f64(acc1, vmulq_f64(d1, d1));
                    i += 4;
                }
                let mut sum_sq = vaddvq_f64(vaddq_f64(acc0, acc1));
                while i < w {
                    let v = x[i] as f64;
                    sum_sq += v * v;
                    i += 1;
                }
                let inv_rms = vdupq_n_f64((sum_sq / (w as f64) + 1e-6_f64).sqrt().recip());
                let inv_rms_s = vgetq_lane_f64(inv_rms, 0);
                let wp = weight.as_ptr();
                let yp = y.as_mut_ptr();
                let mut j = 0usize;
                while j + 4 <= w {
                    let xv = vld1q_f32(xp.add(j));
                    let wv = vld1q_f32(wp.add(j));
                    let x0 = vcvt_f64_f32(vget_low_f32(xv));
                    let x1 = vcvt_high_f64_f32(xv);
                    let w0 = vaddq_f64(vcvt_f64_f32(vget_low_f32(wv)), ones);
                    let w1 = vaddq_f64(vcvt_high_f64_f32(wv), ones);
                    let o0 = vcvt_f32_f64(vmulq_f64(vmulq_f64(x0, inv_rms), w0));
                    let o1 = vcvt_f32_f64(vmulq_f64(vmulq_f64(x1, inv_rms), w1));
                    vst1q_f32(yp.add(j), vcombine_f32(o0, o1));
                    j += 4;
                }
                while j < w {
                    y[j] = ((x[j] as f64) * inv_rms_s * ((weight[j] as f64) + 1.0)) as f32;
                    j += 1;
                }
            }
        }
        return Ok(());
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        for (x, y) in src.chunks_exact(w).zip(dst.chunks_exact_mut(w)) {
            let mean_sq = x.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / (w as f64);
            let inv_rms = (mean_sq + 1e-6_f64).sqrt().recip();
            for i in 0..w {
                y[i] = ((x[i] as f64) * inv_rms * ((weight[i] as f64) + 1.0)) as f32;
            }
        }
        Ok(())
    }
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
        })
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
        cancel: &CancelToken,
    ) -> Result<(), TtsError> {
        if gdn_overrides.len() != self.visits.len() {
            return Err(invalid("gdn_overrides count != visit schedule len"));
        }
        let ctrl = control_rows_direct(pos, n, self.cfg.capacity, self.ctrl_w)?;
        let span = n * LM_WIDTH;
        let decay = self.assets.loop_decay();
        let mut write_buf = Vec::new();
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
            let ext = RecurrentExtArgs {
                gdn_override: gdn_overrides[step_idx],
                tap_out: if matches!(ts, Some((_, true))) { Some(&mut self.tap_buf[..span]) } else { None },
                gdn_trace_out: gdn_traces.as_deref_mut().map(|v| v[step_idx].as_mut_slice()),
                gdn_out: gdn_outs.as_deref_mut().map(|v| v[step_idx].as_mut_slice()),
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
            let tr_opt = if is_partial { Some(gdn_traces.as_mut_slice()) } else { None };
            self.run_visits(pos, b, &no_ov, Some(&mut taps), Some(&mut gdn_outs), tr_opt, cancel)?;
            last_hidden.copy_from_slice(&self.hidden_buf[(keep - 1) * LM_WIDTH..keep * LM_WIDTH]);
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
        Ok((last_hidden, prev_gdn, initial_has_override, prefix_taps))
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
        let mut out = VerifyOutput { logits: Vec::new(), eos_logits: Vec::new(), taps: Vec::new(), gdn_outs: Vec::new(), gdn_traces: Vec::new() };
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
        self.run_visits(pos, b, gdn_overrides, Some(&mut out.taps), Some(&mut out.gdn_outs), Some(&mut out.gdn_traces), cancel)?;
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
        self.run_visits(pos, 1, gdn_overrides, None, Some(&mut gdn_outs), None, cancel)?;
        let norm_w = self.assets.lm_norm_weight();
        rms_norm_rows(&self.hidden_buf[..LM_WIDTH], norm_w, &mut self.norm_buf[..LM_WIDTH])?;
        let logits = self.model.run("head_raw", &self.norm_buf[..LM_WIDTH], cancel)?;
        if logits.len() != LM_VOCAB {
            return Err(invalid(format!("verify_single head_raw len {} != {LM_VOCAB}", logits.len())));
        }
        let eos_logit = rms_norm_dot_pair(&self.hidden_buf[..LM_WIDTH], norm_w, &self.emb_eos, &self.emb_im_end);
        Ok(VerifySingleOutput { logits, eos_logit, gdn_outs })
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

fn cache_entry_shape_valid(
    entry: &PrefixPrefillCache,
    prefix_len: usize,
    n_visits: usize,
) -> bool {
    let Some(exp_taps) = prefix_len.checked_mul(DSPARK_TAP_TOTAL_DIM) else {
        return false;
    };
    entry.last_hidden.len() == LM_WIDTH
        && entry.prev_gdn.len() == n_visits
        && entry.prev_gdn.iter().all(|g| g.len() == GDN_SHARD_ELEMS)
        && entry.prefix_taps.len() == exp_taps
        && entry.last_hidden.iter().all(|v| v.is_finite())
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
    let (last_hidden, prev_gdn, initial_has_override, _) =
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
    let prefix_len = validate_dspark_start(cfg, lm_prefix_ids, max_tokens, params)?;
    let mut backend = FlashDsparkBackend::new(model, assets, cfg)?;
    let flash_id = backend.model_instance_id();
    let key = PrefixPrefillKey::from_run(cfg, assets, lm_prefix_ids);
    let n_visits = backend.visits.len();

    let hit = cache_slot.as_ref().is_some_and(|c| {
        c.matches_for_flash(flash_id, &key) && cache_entry_shape_valid(c, prefix_len, n_visits)
    });

    let (last_hidden, prev_gdn, initial_has_override, cache_hit) = if hit {
        let cached = cache_slot.as_ref().expect("checked above");
        backend
            .model
            .append_kv_pair_rows("dspark_draft", 0, 0, &cached.prefix_taps, prefix_len, cancel)?;
        (cached.last_hidden.clone(), cached.prev_gdn.clone(), true, true)
    } else {
        *cache_slot = None;
        let prefix_emb = assets.embed_lm_ids(lm_prefix_ids)?;
        let (lh, pg, init_ov, taps_opt) =
            backend.prefill_prefix(&prefix_emb, prefix_len, true, cancel)?;
        let prefix_taps = taps_opt.expect("prefix_taps collected when collect_taps=true");
        *cache_slot = Some(PrefixPrefillCache {
            flash_instance_id: flash_id,
            key,
            last_hidden: lh.clone(),
            prev_gdn: pg.clone(),
            prefix_taps,
        });
        (lh, pg, init_ov, false)
    };

    let (backend, session) = finalize_dspark_session_start(
        model, assets, markov, backend, prefix_len, &last_hidden, prev_gdn,
        initial_has_override, max_tokens, seed, params, cancel,
    )?;
    Ok((backend, session, cache_hit))
}

/// Run end-to-end lossless DSpark v8 prefix prefill + speculative decoding over an activated [`Flash`] group.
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
mod tests {
    use super::*;
    use crate::config::{DsparkMeta, DIT_HIDDEN_DIM};
    use crate::ExpectedRecurrent;
    use std::sync::{Arc, Mutex};
    use voice_hal::plugin_abi::{AccelInfo, AccelRunParams, TensorIn, TensorOut};
    use voice_runtime::{AccelBackend, AccelBackendHealth, AccelTarget, CompiledSubgraph, LoadedModel, PerfHint};

    const ZERO_SHA: &str = "0000000000000000000000000000000000000000000000000000000000000000";

    #[derive(Default)]
    struct TraceState {
        calls: Vec<(String, u32, usize, bool, bool)>, // (id, seq_pos, h_len, has_gdn_in, has_tap_out)
        appended: Vec<(usize, Vec<f32>)>,
        draft_first_vals: Vec<Vec<f32>>,
        write_lens: Vec<usize>,
        head_lens: Vec<usize>,
        head_first_vals: Vec<(usize, f32)>,
        first_gdn_override: Option<(usize, [f32; 4])>, // (pos, [conv0, conv1, conv2, state0])
    }

    struct MockSg { id: String, health: Arc<AccelBackendHealth>, info: AccelInfo, state: Arc<Mutex<TraceState>> }
    impl CompiledSubgraph for MockSg {
        fn subgraph_id(&self) -> &str { &self.id }
        fn backend_name(&self) -> &str { "mock" }
        fn info(&self) -> &AccelInfo { &self.info }
        fn health(&self) -> &Arc<AccelBackendHealth> { &self.health }
        fn run_raw(&self, ins: &[TensorIn<'_>], outs: &mut [TensorOut<'_>], params: &AccelRunParams) -> Result<(), String> {
            use crate::dspark::{DSPARK_BLOCK_SIZE as B, DSPARK_CONV_KERN_TAPS as CT, DSPARK_CONV_WIDTH as CW, DSPARK_GDN_HEADS as GH};
            const CE: usize = CT * CW;
            const PE: usize = B * CW;
            const KU: usize = GH * B * DSPARK_GDN_HEAD_DIM;
            const DE: usize = GH * B;
            let mut st = self.state.lock().unwrap();
            let gdn_in = ins.iter().find(|i| i.name.to_str() == Ok("gdn_in"));
            let has_tap = outs.iter().any(|o| o.name.to_str() == Ok("tap_out"));
            let pos = (params.seq_pos & 0x00FF_FFFF) as usize;
            st.calls.push((self.id.clone(), params.seq_pos, ins[0].data.len(), gdn_in.is_some(), has_tap));
            if self.id == "music0" && st.first_gdn_override.is_none() {
                if let Some(g) = gdn_in {
                    st.first_gdn_override = Some((pos, [g.data[0], g.data[CW], g.data[2 * CW], g.data[CE]]));
                }
            }
            if self.id == "write" {
                st.write_lens.push(ins[0].data.len() / LM_WIDTH);
            } else if self.id == "head_raw" {
                let rows = ins[0].data.len() / LM_WIDTH;
                st.head_lens.push(rows);
                st.head_first_vals.push((rows, ins[0].data[0]));
            } else if self.id == "dspark_draft" && outs.is_empty() {
                st.appended.push((pos, ins[0].data.to_vec()));
                return Ok(());
            } else if self.id == "dspark_draft" {
                st.draft_first_vals.push(ins[0].data.as_chunks::<LM_WIDTH>().0.iter().map(|r| r[0]).collect());
            }
            for o in outs {
                o.data.fill(0.0);
                match o.name.to_str().unwrap_or("") {
                    "tap_out" => {
                        let tag = match self.id.as_str() { "music0" => 10.0, "music1" => 20.0, "music4" => 40.0, "music5" => 50.0, _ => 99.0 };
                        o.data.fill(tag);
                    }
                    "hidden_out" if self.id == "music3" => {
                        o.data.fill(30.0 + (params.seq_pos >> 24) as f32);
                    }
                    "hidden_out" if self.id == "music5" => {
                        o.data.fill(4.0); // Target LM outputs 4.0 -> CPU rms_norm turns this into 1.0
                    }
                    "hidden_out" if self.id == "dspark_draft" => {
                        o.data.fill(7.0); // Drafter already normed -> head_raw must see raw 7.0
                    }
                    "gdn_out" if self.id == "music0" && pos == 0 => {
                        for r in 0..CT { o.data[r * CW] = 100.0 + r as f32; }
                        o.data[CE] = 2.0;
                    }
                    "gdn_trace" if self.id == "music0" => {
                        for t in 0..B { o.data[t * CW] = 1.0 + t as f32; }
                        let (ko, uo, doff, wo) = (PE, PE + KU, PE + 2 * KU, PE + 2 * KU + DE);
                        o.data[ko] = 1.0;
                        o.data[uo] = 0.25;
                        for p in 0..B { o.data[doff + p] = 0.5; o.data[wo + p * B] = 1.0; }
                    }
                    "y" if self.id == "head_raw" => {
                        let rows = o.data.len() / LM_VOCAB;
                        for r in 0..rows { o.data[r * LM_VOCAB + 2] = 10.0; }
                    }
                    _ => {}
                }
            }
            Ok(())
        }
    }

    struct MockBe { health: Arc<AccelBackendHealth>, state: Arc<Mutex<TraceState>> }
    impl AccelBackend for MockBe {
        fn backend_id(&self) -> &str { "qnn" }
        fn target(&self) -> AccelTarget { AccelTarget::from_tag("qnn:v79").unwrap() }
        fn health(&self) -> &Arc<AccelBackendHealth> { &self.health }
        fn open_subgraph(&self, id: &str, _: &Path, _: [u8; 16], _: PerfHint) -> Result<Arc<dyn CompiledSubgraph>, TtsError> {
            let info = AccelInfo { abi_version: 3, max_batch: 1, flags: 0, backend_id: "qnn".into(), target_tag: "qnn:v79".into(), backend_name: "mock".into() };
            Ok(Arc::new(MockSg { id: id.to_string(), health: self.health.clone(), info, state: self.state.clone() }))
        }
    }

    use std::path::Path;

    fn write_dspark_audits(dir: &Path, cfg: &AceConfig, write_has_v8: bool) {
        let (cap, cw, dcw) = (cfg.capacity, cfg.ctrl_width().unwrap(), cfg.dspark_ctrl_width().unwrap());
        let (gr, tr) = (DSPARK_GDN_ROWS_PER_SHARD, DSPARK_TRACE_ROWS_PER_SHARD);
        for (i, id) in LM_SHARDS.iter().enumerate() {
            let tap = if matches!(i, 0 | 1 | 4 | 5) { format!(r#","tap_out":[8,{LM_WIDTH}]"#) } else { String::new() };
            let audit = format!(
                r#"{{"source_sha256":"{ZERO_SHA}","inputs":{{"hidden_in":[1,{LM_WIDTH}],"ctrl_in":[1,{cw}],"gdn_in":[{gr},128],"k_in":[2,{cap},256],"v_in":[2,{cap},256]}},"outputs":{{"hidden_out":[1,{LM_WIDTH}],"gdn_out":[{gr},128],"k_new":[2,1,256],"v_new":[2,1,256]}},"v8_inputs":{{"hidden_in":[8,{LM_WIDTH}],"ctrl_in":[8,{cw}],"gdn_in":[{gr},128],"k_in":[2,{cap},256],"v_in":[2,{cap},256]}},"v8_outputs":{{"hidden_out":[8,{LM_WIDTH}],"gdn_out":[{gr},128],"k_new":[2,8,256],"v_new":[2,8,256]{tap},"gdn_trace":[{tr},128]}}}}"#
            );
            std::fs::write(dir.join(format!("{id}.audit.json")), audit).unwrap();
            std::fs::write(dir.join(format!("{id}.v8.ctx.onnx")), b"stub").unwrap();
        }
        let w_v8 = if write_has_v8 { format!(r#","v8_inputs":{{"x":[8,{LM_WIDTH}]}},"v8_outputs":{{"y":[8,{LM_WIDTH}]}}"#) } else { String::new() };
        std::fs::write(dir.join("write.audit.json"), format!(r#"{{"source_sha256":"{ZERO_SHA}","inputs":{{"x":[1,{LM_WIDTH}]}},"outputs":{{"y":[1,{LM_WIDTH}]}}{w_v8}}}"#)).unwrap();
        if write_has_v8 { std::fs::write(dir.join("write.v8.ctx.onnx"), b"stub").unwrap(); }
        std::fs::write(dir.join("head_raw.audit.json"), format!(r#"{{"source_sha256":"{ZERO_SHA}","inputs":{{"x":[1,{LM_WIDTH}]}},"outputs":{{"y":[1,{LM_VOCAB}]}},"v8_inputs":{{"x":[8,{LM_WIDTH}]}},"v8_outputs":{{"y":[8,{LM_VOCAB}]}}}}"#)).unwrap();
        std::fs::write(dir.join("head_raw.v8.ctx.onnx"), b"stub").unwrap();
        std::fs::write(dir.join("dspark_draft.audit.json"), format!(r#"{{"source_sha256":"{ZERO_SHA}","inputs":{{"hidden_in":[8,{LM_WIDTH}],"ctrl_in":[8,{dcw}],"k_in":[5,2,{cap},256],"v_in":[5,2,{cap},256]}},"outputs":{{"hidden_out":[8,{LM_WIDTH}]}},"append_inputs":{{"taps_in":[1,{DSPARK_TAP_TOTAL_DIM}],"rope_in":[1,256]}},"append_outputs":{{"k_new":[5,2,1,256],"v_new":[5,2,1,256]}}}}"#)).unwrap();
        std::fs::write(dir.join("dspark_draft.append.ctx.onnx"), b"stub").unwrap();
    }

    #[test]
    fn flash_dspark_backend_handles_depth1_depth2_taps_partial_prefix_and_head_raw() {
        for (depth, prefix_len, write_has_v8, expected_tap2, exp_override) in [
            (1usize, 11usize, false, 30.0f32, Some([1.0, 2.0, 3.0, 1.25])),   // depth=1, keep=3, prev_state=2.0 -> 2*0.5+0.25
            (2usize, 10usize, true, 31.0f32, Some([102.0, 1.0, 2.0, 1.25])),  // depth=2, keep=2 -> conv[0] pulls prev_conv[2]=102
            (1usize, 8usize, true, 30.0f32, None),                             // exact multiple of 8 -> no initial override
            (1usize, 3usize, true, 30.0f32, Some([1.0, 2.0, 3.0, 0.25])),     // prefix < 8 -> rollback from zero state
        ] {
            let tmp = crate::TempTestDir::new(&format!("dsf_d{depth}_p{prefix_len}"));
            let (cap, frames, pmax, lmax, budget, fp) = (64, 16, 16, 16, 24, [0x33; 16]);
            let assets = crate::assets::tests::open_synth_assets(&tmp.0.join("m.qtts"), cap, frames, pmax, lmax, budget, fp);
            let cfg = AceConfig {
                target: "v79".into(), capacity: cap, frames, prefill: 16, prompt_len: pmax, lyrics_len: lmax,
                dit_seq: budget + 2 + frames, include_decoder: false, loop_depth: depth, dit_steps: 2, dit_cache: 0,
                tokens: frames, varlen: true, prompt_max: pmax, lyrics_max: lmax, text_budget: budget,
                dit_masked: true, front_split: true, flat_layout: true, model_fp: Some(fp),
                dspark: Some(DsparkMeta { block_size: 8, verify_n: 8, layers: 5, kv_heads: 2, head_dim: 256, width: DIT_HIDDEN_DIM, append_seq: Some(1), markov_asset: None }),
                short_dit: None,
            };
            write_dspark_audits(&tmp.0, &cfg, write_has_v8);
            let state = Arc::new(Mutex::new(TraceState::default()));
            let exp = ExpectedRecurrent { capacity: cap, hidden: LM_WIDTH, ctrl_w: cfg.ctrl_width().unwrap(), prefill: cfg.prefill };
            let flash = Flash::from_backend(Arc::new(MockBe { health: Arc::new(AccelBackendHealth::new()), state: state.clone() }), &tmp.0, &DSPARK_SHARD_IDS, PerfHint::Burst, Some(exp), true, Some(fp), Some((assets.model_fp(), assets.dims_tuple()))).unwrap();
            flash.activate_npu().unwrap();
            let mut mk_bytes = Vec::with_capacity(16 + 4 * LM_VOCAB);
            mk_bytes.extend_from_slice(crate::dspark::MARKOV_MAGIC);
            mk_bytes.extend_from_slice(&(LM_VOCAB as u32).to_le_bytes());
            mk_bytes.extend_from_slice(&1u32.to_le_bytes());
            mk_bytes.resize(16 + 4 * LM_VOCAB, 0);
            let markov = MarkovHead::from_bytes(&mk_bytes).unwrap();
            let prefix_ids = vec![256u32; prefix_len];
            let res = generate_dspark_flash(
                &flash, &assets, &cfg, &markov, &prefix_ids, 9, 7,
                SampleParams { temperature: 0.0, rep_penalty: 1.0, ..Default::default() },
                None, &CancelToken::new(),
            ).unwrap();
            assert_eq!(res.tokens, vec![2; 9]);
            let st = state.lock().unwrap();
            assert_eq!((st.appended[0].0, st.appended[prefix_len - 1].0), (0, prefix_len - 1));
            for (pos, row) in &st.appended[..prefix_len] {
                for (slot, exp_v) in [(0, 10.0), (1, 20.0), (2, expected_tap2), (3, 40.0), (4, 50.0)] {
                    assert_eq!(row[slot * LM_WIDTH], exp_v, "d={depth} p={prefix_len} pos={pos} slot={slot}");
                }
            }
            let first_verify = st.calls.iter().find(|c| c.0 == "music0" && (c.1 & 0x00FF_FFFF) == prefix_len as u32).unwrap();
            assert_eq!(first_verify.3, exp_override.is_some(), "d={depth} p={prefix_len}");
            if let Some(exp_vals) = exp_override {
                assert_eq!(st.first_gdn_override, Some((prefix_len, exp_vals)), "d={depth} p={prefix_len}");
            } else {
                assert!(st.first_gdn_override.is_none());
            }
            assert_eq!(st.draft_first_vals[0], vec![4.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
            if write_has_v8 { assert!(st.write_lens.iter().all(|&l| l == 8)); } else { assert!(st.write_lens.iter().all(|&l| l == 1)); }
            // head_raw sequence: [0] initial target n=1 (normed 4.0 -> 1.0), [1] draft n=8 (raw 7.0), [2] verify n=8 (normed 4.0 -> 1.0).
            assert_eq!(st.head_lens, vec![1, 8, 8]);
            assert!((st.head_first_vals[0].1 - 1.0).abs() < 1e-4);
            assert!((st.head_first_vals[1].1 - 7.0).abs() < 1e-5);
            assert!((st.head_first_vals[2].1 - 1.0).abs() < 1e-4);
        }
    }

    #[test]
    fn verify_block_into_reuses_buffers_across_rounds() {
        let tmp = crate::TempTestDir::new("dsf_reuse");
        let (cap, frames, pmax, lmax, budget, fp) = (64, 16, 16, 16, 24, [0x44; 16]);
        let assets = crate::assets::tests::open_synth_assets(&tmp.0.join("m.qtts"), cap, frames, pmax, lmax, budget, fp);
        let cfg = AceConfig {
            target: "v79".into(), capacity: cap, frames, prefill: 16, prompt_len: pmax, lyrics_len: lmax,
            dit_seq: budget + 2 + frames, include_decoder: false, loop_depth: 1, dit_steps: 2, dit_cache: 0,
            tokens: frames, varlen: true, prompt_max: pmax, lyrics_max: lmax, text_budget: budget,
            dit_masked: true, front_split: true, flat_layout: true, model_fp: Some(fp),
            dspark: Some(DsparkMeta { block_size: 8, verify_n: 8, layers: 5, kv_heads: 2, head_dim: 256, width: DIT_HIDDEN_DIM, append_seq: Some(1), markov_asset: None }),
            short_dit: None,
        };
        write_dspark_audits(&tmp.0, &cfg, true);
        let state = Arc::new(Mutex::new(TraceState::default()));
        let exp = ExpectedRecurrent { capacity: cap, hidden: LM_WIDTH, ctrl_w: cfg.ctrl_width().unwrap(), prefill: cfg.prefill };
        let flash = Flash::from_backend(Arc::new(MockBe { health: Arc::new(AccelBackendHealth::new()), state }), &tmp.0, &DSPARK_SHARD_IDS, PerfHint::Burst, Some(exp), true, Some(fp), Some((assets.model_fp(), assets.dims_tuple()))).unwrap();
        flash.activate_npu().unwrap();
        let mut backend = FlashDsparkBackend::new(&flash, &assets, &cfg).unwrap();
        let ov = vec![None; backend.num_visits()];
        let toks = [0usize; DSPARK_BLOCK_SIZE];
        let mut out = VerifyOutput { logits: Vec::new(), eos_logits: Vec::new(), taps: Vec::new(), gdn_outs: Vec::new(), gdn_traces: Vec::new() };
        backend.verify_block_into(0, &toks, &ov, &mut out, &CancelToken::new()).unwrap();
        let taps_ptr = out.taps.as_ptr();
        let gdn_ptr = out.gdn_outs[0].as_ptr();
        let trace_ptr = out.gdn_traces[0].as_ptr();
        let eos_ptr = out.eos_logits.as_ptr();
        backend.verify_block_into(8, &toks, &ov, &mut out, &CancelToken::new()).unwrap();
        assert_eq!(out.taps.as_ptr(), taps_ptr);
        assert_eq!(out.gdn_outs[0].as_ptr(), gdn_ptr);
        assert_eq!(out.gdn_traces[0].as_ptr(), trace_ptr);
        assert_eq!(out.eos_logits.as_ptr(), eos_ptr);
        assert!(backend.outputs_prevalidated_finite());
    }

    #[test]
    fn rms_norm_rows_matches_fp64_reference_across_widths() {
        let mut seed = 0x1357_2468u64;
        let mut rnd = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (((seed >> 40) as f32 / 16_777_216.0) - 0.5) * 6.0
        };
        for &w in &[1usize, 3, 4, 7, 15, LM_WIDTH] {
            let rows = 3usize;
            let src: Vec<f32> = (0..rows * w).map(|_| rnd()).collect();
            let weight: Vec<f32> = (0..w).map(|_| rnd() * 0.25).collect();
            let mut got = vec![0.0f32; rows * w];
            rms_norm_rows(&src, &weight, &mut got).unwrap();
            for (r, (x, y)) in src.chunks_exact(w).zip(got.chunks_exact(w)).enumerate() {
                let mean_sq = x.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / (w as f64);
                let inv_rms = (mean_sq + 1e-6_f64).sqrt().recip();
                for i in 0..w {
                    let exp = ((x[i] as f64) * inv_rms * ((weight[i] as f64) + 1.0)) as f32;
                    assert!((y[i] - exp).abs() <= 1e-5 + 1e-6 * exp.abs(), "w={w} r={r} i={i} got={} exp={exp}", y[i]);
                }
            }
        }
        assert!(rms_norm_rows(&[1.0, 2.0], &[0.0, 0.0, 0.0], &mut [0.0, 0.0]).is_err());
    }

    #[test]
    fn flash_dspark_prevalidated_flag_still_rejects_nan_in_run_guarded() {
        struct NanGdnSg { id: String, health: Arc<AccelBackendHealth>, info: AccelInfo }
        impl CompiledSubgraph for NanGdnSg {
            fn subgraph_id(&self) -> &str { &self.id }
            fn backend_name(&self) -> &str { "mock" }
            fn info(&self) -> &AccelInfo { &self.info }
            fn health(&self) -> &Arc<AccelBackendHealth> { &self.health }
            fn run_raw(&self, _: &[TensorIn<'_>], outs: &mut [TensorOut<'_>], _: &AccelRunParams) -> Result<(), String> {
                for o in outs {
                    o.data.fill(0.0);
                    if self.id == "music0" && o.name.to_str() == Ok("gdn_trace") {
                        o.data[7] = f32::NAN;
                    }
                }
                Ok(())
            }
        }
        struct NanGdnBe { health: Arc<AccelBackendHealth> }
        impl AccelBackend for NanGdnBe {
            fn backend_id(&self) -> &str { "qnn" }
            fn target(&self) -> AccelTarget { AccelTarget::from_tag("qnn:v79").unwrap() }
            fn health(&self) -> &Arc<AccelBackendHealth> { &self.health }
            fn open_subgraph(&self, id: &str, _: &Path, _: [u8; 16], _: PerfHint) -> Result<Arc<dyn CompiledSubgraph>, TtsError> {
                let info = AccelInfo { abi_version: 3, max_batch: 1, flags: 0, backend_id: "qnn".into(), target_tag: "qnn:v79".into(), backend_name: "mock".into() };
                Ok(Arc::new(NanGdnSg { id: id.to_string(), health: self.health.clone(), info }))
            }
        }
        let tmp = crate::TempTestDir::new("dsf_nan_guard");
        let (cap, frames, pmax, lmax, budget, fp) = (64, 16, 16, 16, 24, [0x55; 16]);
        let assets = crate::assets::tests::open_synth_assets(&tmp.0.join("m.qtts"), cap, frames, pmax, lmax, budget, fp);
        let cfg = AceConfig {
            target: "v79".into(), capacity: cap, frames, prefill: 16, prompt_len: pmax, lyrics_len: lmax,
            dit_seq: budget + 2 + frames, include_decoder: false, loop_depth: 1, dit_steps: 2, dit_cache: 0,
            tokens: frames, varlen: true, prompt_max: pmax, lyrics_max: lmax, text_budget: budget,
            dit_masked: true, front_split: true, flat_layout: true, model_fp: Some(fp),
            dspark: Some(DsparkMeta { block_size: 8, verify_n: 8, layers: 5, kv_heads: 2, head_dim: 256, width: DIT_HIDDEN_DIM, append_seq: Some(1), markov_asset: None }),
            short_dit: None,
        };
        write_dspark_audits(&tmp.0, &cfg, true);
        let exp = ExpectedRecurrent { capacity: cap, hidden: LM_WIDTH, ctrl_w: cfg.ctrl_width().unwrap(), prefill: cfg.prefill };
        let flash = Flash::from_backend(Arc::new(NanGdnBe { health: Arc::new(AccelBackendHealth::new()) }), &tmp.0, &DSPARK_SHARD_IDS, PerfHint::Burst, Some(exp), true, Some(fp), Some((assets.model_fp(), assets.dims_tuple()))).unwrap();
        flash.activate_npu().unwrap();
        let mut backend = FlashDsparkBackend::new(&flash, &assets, &cfg).unwrap();
        assert!(backend.outputs_prevalidated_finite());
        let ov = vec![None; backend.num_visits()];
        let mut out = VerifyOutput { logits: Vec::new(), eos_logits: Vec::new(), taps: Vec::new(), gdn_outs: Vec::new(), gdn_traces: Vec::new() };
        assert!(backend.verify_block_into(0, &[0; DSPARK_BLOCK_SIZE], &ov, &mut out, &CancelToken::new()).is_err());
    }

    // Shared stateful recurrent + kv_pair simulator enforcing `exec_recurrent.cpp`
    // rewind tail zeroing and full `[0..cap)` finite-mask (-10000) attention reads.
    #[derive(Default)]
    struct RecSlot {
        valid_len: usize,
        gdn: f32,
        kv: Vec<f32>,
    }
    #[derive(Default)]
    struct StatefulSim {
        rec_slots: std::collections::BTreeMap<(String, u8), RecSlot>,
        draft_valid_len: usize,
        draft_kv: Vec<f32>,
        calls: Vec<(String, u8, usize, bool)>, // (id, slot, pos, has_gdn_in)
        gdn_inputs_at: Vec<(String, u8, usize, Vec<f32>)>,
        head_inputs: Vec<(usize, Vec<f32>)>,
        head_outputs: Vec<(usize, Vec<f32>)>,
        appended: Vec<(usize, Vec<f32>)>,
        rewinds_zeroed: usize,
    }
    struct SimSg {
        id: String,
        cap: usize,
        health: Arc<AccelBackendHealth>,
        info: AccelInfo,
        sim: Arc<Mutex<StatefulSim>>,
    }
    impl CompiledSubgraph for SimSg {
        fn subgraph_id(&self) -> &str { &self.id }
        fn backend_name(&self) -> &str { "mock" }
        fn info(&self) -> &AccelInfo { &self.info }
        fn health(&self) -> &Arc<AccelBackendHealth> { &self.health }
        fn run_raw(&self, ins: &[TensorIn<'_>], outs: &mut [TensorOut<'_>], params: &AccelRunParams) -> Result<(), String> {
            use crate::dspark::{DSPARK_BLOCK_SIZE as B, DSPARK_CONV_KERN_TAPS as CT, DSPARK_CONV_WIDTH as CW, DSPARK_GDN_HEADS as GH};
            const CE: usize = CT * CW;
            const PE: usize = B * CW;
            const KU: usize = GH * B * DSPARK_GDN_HEAD_DIM;
            const DE: usize = GH * B;
            // Representable finite leakage weight modelling a finite -10000 attention mask so any
            // non-zero stale KV entry in `[pos..cap)` measurably contaminates outputs.
            const FINITE_MASK_LEAK: f32 = 1e-4;
            let slot_id = (params.seq_pos >> 24) as u8;
            let pos = (params.seq_pos & 0x00FF_FFFF) as usize;
            let mut st = self.sim.lock().unwrap();
            let is_rec = self.id.starts_with("music");
            if is_rec {
                let h_in = ins.iter().find(|i| i.name.to_str() == Ok("hidden_in")).unwrap();
                let gdn_in = ins.iter().find(|i| i.name.to_str() == Ok("gdn_in"));
                let n = h_in.dims[0] as usize;
                st.calls.push((self.id.clone(), slot_id, pos, gdn_in.is_some()));
                if let Some(g) = gdn_in {
                    st.gdn_inputs_at.push((self.id.clone(), slot_id, pos, g.data.to_vec()));
                }
                let slot = st.rec_slots.entry((self.id.clone(), slot_id)).or_insert_with(|| RecSlot {
                    valid_len: 0,
                    gdn: 0.0,
                    kv: vec![0.0; self.cap],
                });
                // Enforce exact `plugins/voice-plugin-qnn/src/exec_recurrent.cpp` contract.
                let ok_pos = if gdn_in.is_some() {
                    pos <= slot.valid_len
                } else {
                    pos == 0 || pos == slot.valid_len
                };
                if !ok_pos {
                    return Err(format!(
                        "non-contiguous recurrent {} slot={slot_id} pos={pos} valid_len={} override={}",
                        self.id, slot.valid_len, gdn_in.is_some()
                    ));
                }
                let is_reset = pos == 0;
                if is_reset && gdn_in.is_none() {
                    slot.kv.fill(0.0);
                    slot.gdn = 0.0;
                    slot.valid_len = 0;
                }
                let mut did_rewind = false;
                let zero_view: Vec<f32>;
                let kv_view: &[f32] = if is_reset && gdn_in.is_some() && slot.valid_len > 0 {
                    // Matches `bank.zero_kv_buf` passed at pos == 0 with gdn_override.
                    zero_view = vec![0.0; self.cap];
                    &zero_view
                } else {
                    if !is_reset && gdn_in.is_some() && pos < slot.valid_len {
                        // Matches `zero_recurrent_kv_tail_u16` in `exec_recurrent.cpp`.
                        slot.kv[pos..slot.valid_len].fill(0.0);
                        did_rewind = true;
                    }
                    &slot.kv
                };
                let roundtrip_f16 = |v: f32| -> f32 {
                    let mut buf = [v];
                    assert!(voice_hal::f16_kernels::roundtrip_f16_slice(&mut buf));
                    buf[0]
                };
                let base_gdn = if let Some(g) = gdn_in {
                    // Matches `convert_f32_to_f16_checked` on `gdn_in` in `exec_recurrent.cpp`.
                    roundtrip_f16(g.data[CE])
                } else if pos == 0 {
                    0.0
                } else {
                    slot.gdn
                };
                let shard_bias = (self.id.as_bytes()[5] - b'0') as f32 + 1.0;
                // Read FULL [0..cap) KV buffer with finite -10000 mask leakage:
                // un-zeroed stale KV in [pos..cap) strictly contaminates `kv_sum`.
                let kv_sum: f32 = kv_view
                    .iter()
                    .enumerate()
                    .map(|(i, &v)| if i < pos { v } else { v * FINITE_MASK_LEAK })
                    .sum();
                let mut h_out = vec![0.0f32; n * LM_WIDTH];
                let mut new_gdn_steps = Vec::with_capacity(n);
                let mut g = base_gdn;
                for r in 0..n {
                    let tok_sig = h_in.data[r * LM_WIDTH] + h_in.data[r * LM_WIDTH + 1] * 0.5;
                    g = (g * 0.5 + tok_sig * 0.1 + kv_sum * 0.05 + shard_bias * 0.01).clamp(-100.0, 100.0);
                    new_gdn_steps.push(g);
                    h_out[r * LM_WIDTH] = g;
                    h_out[r * LM_WIDTH + 1] = tok_sig * 0.25 + kv_sum * 0.01;
                }
                // Commit KV update (pos==0 && gdn_in clears entire buffer first, matching plugin).
                if is_reset && gdn_in.is_some() {
                    slot.kv.fill(0.0);
                }
                for r in 0..n {
                    let tok_sig = h_in.data[r * LM_WIDTH] + h_in.data[r * LM_WIDTH + 1] * 0.5;
                    slot.kv[pos + r] = tok_sig * 0.01 + shard_bias * 0.001;
                }
                // Matches `slot.gdn_buf[nxt]` stored as FP16 in `exec_recurrent.cpp`.
                let final_gdn = roundtrip_f16(*new_gdn_steps.last().unwrap());
                slot.gdn = final_gdn;
                slot.valid_len = pos + n;
                if did_rewind {
                    st.rewinds_zeroed += 1;
                }
                for o in outs {
                    o.data.fill(0.0);
                    match o.name.to_str().unwrap_or("") {
                        "hidden_out" => o.data.copy_from_slice(&h_out),
                        "tap_out" => {
                            for r in 0..n {
                                o.data[r * LM_WIDTH] = new_gdn_steps[r] + shard_bias;
                            }
                        }
                        "gdn_out" => o.data[CE] = final_gdn,
                        "gdn_trace" => {
                            let (ko, uo, doff, wo) = (PE, PE + KU, PE + 2 * KU, PE + 2 * KU + DE);
                            for p in 0..n {
                                o.data[ko] = 0.0;
                                if n > 1 {
                                    // Exact linear recurrence: S_p = 0.5^(p+1) * S_{-1} + delta_p.
                                    let delta = new_gdn_steps[p] - base_gdn * 0.5f32.powi((p + 1) as i32);
                                    o.data[uo + p * DSPARK_GDN_HEAD_DIM] = delta;
                                    o.data[doff + p] = 0.5f32.powi((p + 1) as i32);
                                } else {
                                    let prev_s = if p == 0 { base_gdn } else { new_gdn_steps[p - 1] };
                                    o.data[uo + p * DSPARK_GDN_HEAD_DIM] = new_gdn_steps[p] - prev_s * 0.5;
                                    o.data[doff + p] = 0.5;
                                }
                                o.data[wo + p * B + p] = 1.0;
                            }
                        }
                        _ => {}
                    }
                }
                return Ok(());
            }
            if self.id == "dspark_draft" && outs.is_empty() {
                if pos != 0 && pos != st.draft_valid_len {
                    return Err(format!("non-contiguous kv_pair append pos={pos} valid_len={}", st.draft_valid_len));
                }
                if pos == 0 {
                    st.draft_kv.clear();
                    st.draft_kv.resize(self.cap, 0.0);
                }
                let taps = ins.iter().find(|i| i.name.to_str() == Ok("taps_in")).unwrap();
                st.draft_kv[pos] = taps.data[0];
                st.draft_valid_len = pos + 1;
                st.appended.push((pos, taps.data.to_vec()));
                return Ok(());
            }
            if self.id == "dspark_draft" {
                if pos != st.draft_valid_len {
                    return Err(format!("kv_pair draft pos mismatch: pos={pos} valid_len={}", st.draft_valid_len));
                }
                let kv_sig: f32 = st
                    .draft_kv
                    .iter()
                    .enumerate()
                    .map(|(i, &v)| if i < pos { v } else { v * FINITE_MASK_LEAK })
                    .sum();
                for o in outs {
                    o.data.fill(0.0);
                    for r in 0..(o.data.len() / LM_WIDTH) {
                        o.data[r * LM_WIDTH] = kv_sig * 0.01 + r as f32;
                    }
                }
                return Ok(());
            }
            if self.id == "write" {
                for o in outs { o.data.copy_from_slice(ins[0].data); }
                return Ok(());
            }
            if self.id == "head_raw" {
                let rows = ins[0].data.len() / LM_WIDTH;
                let o = &mut outs[0];
                for r in 0..rows {
                    let base = ins[0].data[r * LM_WIDTH];
                    let aux = ins[0].data[r * LM_WIDTH + 1];
                    let pick = ((base.abs() * 13.0) as usize) % 4;
                    let row = &mut o.data[r * LM_VOCAB..(r + 1) * LM_VOCAB];
                    for (c, val) in row.iter_mut().enumerate() {
                        *val = base * 0.01 + aux * 0.001 + (c as f32) * 1e-5;
                    }
                    row[pick] += 10.0;
                }
                st.head_inputs.push((rows, ins[0].data.to_vec()));
                st.head_outputs.push((rows, o.data.to_vec()));
                return Ok(());
            }
            Err(format!("unexpected subgraph {}", self.id))
        }
    }
    struct SimBe { cap: usize, health: Arc<AccelBackendHealth>, sim: Arc<Mutex<StatefulSim>> }
    impl AccelBackend for SimBe {
        fn backend_id(&self) -> &str { "qnn" }
        fn target(&self) -> AccelTarget { AccelTarget::from_tag("qnn:v79").unwrap() }
        fn health(&self) -> &Arc<AccelBackendHealth> { &self.health }
        fn open_subgraph(&self, id: &str, _: &Path, _: [u8; 16], _: PerfHint) -> Result<Arc<dyn CompiledSubgraph>, TtsError> {
            let info = AccelInfo { abi_version: 3, max_batch: 1, flags: 0, backend_id: "qnn".into(), target_tag: "qnn:v79".into(), backend_name: "mock".into() };
            Ok(Arc::new(SimSg { id: id.to_string(), cap: self.cap, health: self.health.clone(), info, sim: self.sim.clone() }))
        }
    }

    fn assert_f32_slice_bits_eq(got: &[f32], exp: &[f32], label: &str) {
        assert_eq!(got.len(), exp.len(), "{label}: len mismatch");
        if let Some((idx, (&g, &e))) = got
            .iter()
            .zip(exp.iter())
            .enumerate()
            .find(|(_, (&g, &e))| g.to_bits() != e.to_bits())
        {
            panic!("{label}: bit mismatch at [{idx}]: got={g} (0x{:08x}) exp={e} (0x{:08x})", g.to_bits(), e.to_bits());
        }
    }

    #[test]
    fn prefix_prefill_cache_matches_cold_bit_for_bit_across_depths_and_lengths() {
        for (depth, cap, prefix_len, max_tokens) in [
            (1usize, 64usize, 8usize, 18usize),   // exact multiple of 8, depth=1
            (1usize, 64usize, 11usize, 18usize),  // non-multiple of 8, depth=1
            (1usize, 64usize, 3usize, 18usize),   // prefix < 8, depth=1
            (2usize, 64usize, 16usize, 18usize),  // exact multiple of 8, depth=2 (slot 0 & 1)
            (2usize, 64usize, 10usize, 18usize),  // non-multiple of 8, depth=2 (slot 0 & 1)
            (1usize, 32usize, 27usize, 5usize),   // immediate verify_single tail (27+8 > 32)
        ] {
            let tmp = crate::TempTestDir::new(&format!("dsf_pfcache_d{depth}_p{prefix_len}"));
            let (frames, pmax, lmax, budget, fp) = (16, 16, 16, 24, [0x77; 16]);
            let assets = crate::assets::tests::open_synth_assets(&tmp.0.join("m.qtts"), cap, frames, pmax, lmax, budget, fp);
            let cfg = AceConfig {
                target: "v79".into(), capacity: cap, frames, prefill: 16, prompt_len: pmax, lyrics_len: lmax,
                dit_seq: budget + 2 + frames, include_decoder: false, loop_depth: depth, dit_steps: 2, dit_cache: 0,
                tokens: frames, varlen: true, prompt_max: pmax, lyrics_max: lmax, text_budget: budget,
                dit_masked: true, front_split: true, flat_layout: true, model_fp: Some(fp),
                dspark: Some(DsparkMeta { block_size: 8, verify_n: 8, layers: 5, kv_heads: 2, head_dim: 256, width: DIT_HIDDEN_DIM, append_seq: Some(1), markov_asset: None }),
                short_dit: None,
            };
            write_dspark_audits(&tmp.0, &cfg, true);
            let sim = Arc::new(Mutex::new(StatefulSim::default()));
            let exp = ExpectedRecurrent { capacity: cap, hidden: LM_WIDTH, ctrl_w: cfg.ctrl_width().unwrap(), prefill: cfg.prefill };
            let flash = Flash::from_backend(
                Arc::new(SimBe { cap, health: Arc::new(AccelBackendHealth::new()), sim: sim.clone() }),
                &tmp.0, &DSPARK_SHARD_IDS, PerfHint::Burst, Some(exp), true, Some(fp),
                Some((assets.model_fp(), assets.dims_tuple())),
            ).unwrap();
            flash.activate_npu().unwrap();
            let mut mk_bytes = Vec::with_capacity(16 + 4 * LM_VOCAB);
            mk_bytes.extend_from_slice(crate::dspark::MARKOV_MAGIC);
            mk_bytes.extend_from_slice(&(LM_VOCAB as u32).to_le_bytes());
            mk_bytes.extend_from_slice(&1u32.to_le_bytes());
            mk_bytes.resize(16 + 4 * LM_VOCAB, 0);
            let markov = MarkovHead::from_bytes(&mk_bytes).unwrap();
            let prefix_ids: Vec<u32> = (0..prefix_len).map(|i| 100 + (i as u32 % 13)).collect();
            let params = SampleParams { temperature: 0.0, rep_penalty: 1.0, ..Default::default() };

            // Capture independent cold reference `last_hidden` & `prev_gdn` directly.
            let ref_sim = Arc::new(Mutex::new(StatefulSim::default()));
            let ref_flash = Flash::from_backend(
                Arc::new(SimBe { cap, health: Arc::new(AccelBackendHealth::new()), sim: ref_sim }),
                &tmp.0, &DSPARK_SHARD_IDS, PerfHint::Burst, Some(exp), true, Some(fp),
                Some((assets.model_fp(), assets.dims_tuple())),
            ).unwrap();
            ref_flash.activate_npu().unwrap();
            let mut ref_backend = FlashDsparkBackend::new(&ref_flash, &assets, &cfg).unwrap();
            let ref_emb = assets.embed_lm_ids(&prefix_ids).unwrap();
            let (ref_last_hidden, ref_prev_gdn, _, _) =
                ref_backend.prefill_prefix(&ref_emb, prefix_len, false, &CancelToken::new()).unwrap();
            drop(ref_backend);

            // Run 1: cold prefill populates `cache_slot`.
            let mut cache_slot: Option<PrefixPrefillCache> = None;
            let (mut b1, mut s1, hit1) = start_dspark_flash_session_with_cache(
                &flash, &assets, &cfg, &markov, &prefix_ids, max_tokens, 42, params, &mut cache_slot, &CancelToken::new(),
            ).unwrap();
            assert!(!hit1, "first run must miss cache");
            let cached_entry = cache_slot.as_ref().unwrap();
            assert_eq!(cached_entry.flash_instance_id, flash.instance_id());
            assert_f32_slice_bits_eq(&cached_entry.last_hidden, &ref_last_hidden, &format!("last_hidden d={depth} p={prefix_len}"));
            assert_eq!(cached_entry.prev_gdn.len(), ref_prev_gdn.len());
            for (step, (g, e)) in cached_entry.prev_gdn.iter().zip(ref_prev_gdn.iter()).enumerate() {
                assert_f32_slice_bits_eq(g, e, &format!("prev_gdn[{step}] d={depth} p={prefix_len}"));
            }
            let _ = s1.step_until(&mut b1, &markov, max_tokens, params, None, None, &CancelToken::new()).unwrap();
            drop(b1);
            let cold_tokens = s1.into_result().tokens;
            let (cold_draft_kv, cold_head_inputs, cold_head_outputs, cold_gdn_at_prefix) = {
                let st = sim.lock().unwrap();
                let gdn_at_p: Vec<(String, u8, Vec<f32>)> = st
                    .gdn_inputs_at
                    .iter()
                    .filter(|(_, _, p, _)| *p == prefix_len)
                    .map(|(id, sl, _, v)| (id.clone(), *sl, v.clone()))
                    .collect();
                (st.draft_kv[..prefix_len].to_vec(), st.head_inputs.clone(), st.head_outputs.clone(), gdn_at_p)
            };

            // Poison real stale KV entries in `[prefix_len..valid_len)` to prove rewind zeroing
            // prevents finite -10000 mask leakage into outputs.
            {
                let mut st = sim.lock().unwrap();
                for slot in st.rec_slots.values_mut() {
                    let vlen = slot.valid_len;
                    assert!(vlen > prefix_len, "expected generated tokens beyond prefix_len");
                    for v in &mut slot.kv[prefix_len..vlen] { *v = 9999.0; }
                }
                st.calls.clear();
                st.gdn_inputs_at.clear();
                st.head_inputs.clear();
                st.head_outputs.clear();
                st.appended.clear();
                st.rewinds_zeroed = 0;
            }

            // Run 2: cache hit skips ALL `music0..5` prefill calls, replays `dspark_draft.append`,
            // zeros stale KV tail [prefix_len..valid_len), forces `gdn_override = true` at
            // `pos = prefix_len`, and matches `last_hidden`, `logits`, `prev_gdn`, and `tokens` bit-for-bit.
            let (mut b2, mut s2, hit2) = start_dspark_flash_session_with_cache(
                &flash, &assets, &cfg, &markov, &prefix_ids, max_tokens, 42, params, &mut cache_slot, &CancelToken::new(),
            ).unwrap();
            assert!(hit2, "second run must hit cache (d={depth}, p={prefix_len})");
            let _ = s2.step_until(&mut b2, &markov, max_tokens, params, None, None, &CancelToken::new()).unwrap();
            drop(b2);
            let hit_tokens = s2.into_result().tokens;
            assert_eq!(hit_tokens, cold_tokens, "cold vs cache-hit token mismatch (d={depth}, p={prefix_len})");

            let st = sim.lock().unwrap();
            assert!(st.rewinds_zeroed >= ref_prev_gdn.len(), "expected rewind zeroing on every visit");
            assert!(
                st.calls.iter().all(|c| c.2 >= prefix_len),
                "cache hit must NOT invoke music0..5 at pos < {prefix_len}: {:?}", st.calls
            );
            assert!(
                st.calls.iter().filter(|c| c.2 == prefix_len).all(|c| c.3),
                "cache hit must pass gdn_override=true on every visit at pos={prefix_len}: {:?}", st.calls
            );
            // Bit-for-bit check on every head_raw input (starts with RMS-normed last_hidden) and output (full logits).
            assert_eq!(st.head_inputs.len(), cold_head_inputs.len());
            assert_eq!(st.head_outputs.len(), cold_head_outputs.len());
            for (call_idx, ((hr, hin), (cr, cin))) in st.head_inputs.iter().zip(cold_head_inputs.iter()).enumerate() {
                assert_eq!(*hr, *cr);
                assert_f32_slice_bits_eq(hin, cin, &format!("head_in[{call_idx}] d={depth} p={prefix_len}"));
            }
            for (call_idx, ((hr, hout), (cr, cout))) in st.head_outputs.iter().zip(cold_head_outputs.iter()).enumerate() {
                assert_eq!(*hr, *cr);
                assert_f32_slice_bits_eq(hout, cout, &format!("logits[{call_idx}] d={depth} p={prefix_len}"));
            }
            // Bit-for-bit check on every visit's `prev_gdn` override passed at `pos = prefix_len`.
            let hit_gdn_at_p: Vec<&Vec<f32>> = st
                .gdn_inputs_at
                .iter()
                .filter(|(_, _, p, _)| *p == prefix_len)
                .map(|(_, _, _, v)| v)
                .collect();
            assert_eq!(hit_gdn_at_p.len(), ref_prev_gdn.len());
            for (step, (got_g, exp_g)) in hit_gdn_at_p.iter().zip(ref_prev_gdn.iter()).enumerate() {
                assert_f32_slice_bits_eq(got_g, exp_g, &format!("hit gdn_in[{step}] d={depth} p={prefix_len}"));
            }
            if !cold_gdn_at_prefix.is_empty() {
                assert_eq!(cold_gdn_at_prefix.len(), ref_prev_gdn.len());
                for (step, ((_, _, cold_g), exp_g)) in cold_gdn_at_prefix.iter().zip(ref_prev_gdn.iter()).enumerate() {
                    assert_f32_slice_bits_eq(cold_g, exp_g, &format!("cold gdn_in[{step}] d={depth} p={prefix_len}"));
                }
            }
            assert!(
                st.appended.len() >= prefix_len
                    && st.appended[..prefix_len].iter().enumerate().all(|(i, (p, _))| *p == i),
                "dspark_draft.append must replay 0..{prefix_len}: {:?}",
                st.appended.iter().map(|a| a.0).collect::<Vec<_>>()
            );
            assert_f32_slice_bits_eq(&st.draft_kv[..prefix_len], &cold_draft_kv, "draft_kv");
        }

        // Verify cache key invalidates on any mismatch (flash_instance_id, prefix_ids, loop_depth,
        // capacity, model_fp, assets_fp, append_seq).
        let base_key = PrefixPrefillKey {
            prefix_ids: vec![1, 2, 3], loop_depth: 1, capacity: 64,
            model_fp: Some([1; 16]), assets_fp: [2; 16], dspark_append_seq: Some(1),
        };
        let entry = PrefixPrefillCache {
            flash_instance_id: 42,
            key: base_key.clone(), last_hidden: Vec::new(), prev_gdn: Vec::new(), prefix_taps: Vec::new(),
        };
        assert!(entry.matches(&base_key));
        assert!(entry.matches_for_flash(42, &base_key));
        assert!(!entry.matches_for_flash(43, &base_key));
        for mutated in [
            PrefixPrefillKey { prefix_ids: vec![1, 2, 4], ..base_key.clone() },
            PrefixPrefillKey { loop_depth: 2, ..base_key.clone() },
            PrefixPrefillKey { capacity: 128, ..base_key.clone() },
            PrefixPrefillKey { model_fp: Some([9; 16]), ..base_key.clone() },
            PrefixPrefillKey { assets_fp: [9; 16], ..base_key.clone() },
            PrefixPrefillKey { dspark_append_seq: Some(2), ..base_key.clone() },
        ] {
            assert!(!entry.matches(&mutated));
            assert!(!entry.matches_for_flash(42, &mutated));
        }
    }

    #[test]
    fn prefix_prefill_cache_rejects_different_flash_instance() {
        let tmp = crate::TempTestDir::new("dsf_pfcache_cross_flash");
        let (cap, frames, pmax, lmax, budget, fp) = (64, 16, 16, 16, 24, [0x88; 16]);
        let assets = crate::assets::tests::open_synth_assets(&tmp.0.join("m.qtts"), cap, frames, pmax, lmax, budget, fp);
        let cfg = AceConfig {
            target: "v79".into(), capacity: cap, frames, prefill: 16, prompt_len: pmax, lyrics_len: lmax,
            dit_seq: budget + 2 + frames, include_decoder: false, loop_depth: 1, dit_steps: 2, dit_cache: 0,
            tokens: frames, varlen: true, prompt_max: pmax, lyrics_max: lmax, text_budget: budget,
            dit_masked: true, front_split: true, flat_layout: true, model_fp: Some(fp),
            dspark: Some(DsparkMeta { block_size: 8, verify_n: 8, layers: 5, kv_heads: 2, head_dim: 256, width: DIT_HIDDEN_DIM, append_seq: Some(1), markov_asset: None }),
            short_dit: None,
        };
        write_dspark_audits(&tmp.0, &cfg, true);
        let exp = ExpectedRecurrent { capacity: cap, hidden: LM_WIDTH, ctrl_w: cfg.ctrl_width().unwrap(), prefill: cfg.prefill };
        let sim_a = Arc::new(Mutex::new(StatefulSim::default()));
        let sim_b = Arc::new(Mutex::new(StatefulSim::default()));
        let flash_a = Flash::from_backend(
            Arc::new(SimBe { cap, health: Arc::new(AccelBackendHealth::new()), sim: sim_a.clone() }),
            &tmp.0, &DSPARK_SHARD_IDS, PerfHint::Burst, Some(exp), true, Some(fp),
            Some((assets.model_fp(), assets.dims_tuple())),
        ).unwrap();
        let flash_b = Flash::from_backend(
            Arc::new(SimBe { cap, health: Arc::new(AccelBackendHealth::new()), sim: sim_b.clone() }),
            &tmp.0, &DSPARK_SHARD_IDS, PerfHint::Burst, Some(exp), true, Some(fp),
            Some((assets.model_fp(), assets.dims_tuple())),
        ).unwrap();
        assert_ne!(flash_a.instance_id(), flash_b.instance_id());
        flash_a.activate_npu().unwrap();
        flash_b.activate_npu().unwrap();

        let mut mk_bytes = Vec::with_capacity(16 + 4 * LM_VOCAB);
        mk_bytes.extend_from_slice(crate::dspark::MARKOV_MAGIC);
        mk_bytes.extend_from_slice(&(LM_VOCAB as u32).to_le_bytes());
        mk_bytes.extend_from_slice(&1u32.to_le_bytes());
        mk_bytes.resize(16 + 4 * LM_VOCAB, 0);
        let markov = MarkovHead::from_bytes(&mk_bytes).unwrap();
        let prefix_ids: Vec<u32> = (0..11).map(|i| 100 + i).collect();
        let params = SampleParams { temperature: 0.0, rep_penalty: 1.0, ..Default::default() };

        let mut cache_slot: Option<PrefixPrefillCache> = None;
        let (mut ba, mut sa, hit_a) = start_dspark_flash_session_with_cache(
            &flash_a, &assets, &cfg, &markov, &prefix_ids, 10, 42, params, &mut cache_slot, &CancelToken::new(),
        ).unwrap();
        assert!(!hit_a);
        let _ = sa.step_until(&mut ba, &markov, 10, params, None, None, &CancelToken::new()).unwrap();
        drop(ba);
        let snap_a_lh = cache_slot.as_ref().unwrap().last_hidden.clone();
        let snap_a_gdn = cache_slot.as_ref().unwrap().prev_gdn.clone();
        assert_eq!(cache_slot.as_ref().unwrap().flash_instance_id, flash_a.instance_id());
        let toks_a = sa.into_result().tokens;

        // Pass `flash_a`'s cache snapshot into `flash_b`: MUST miss, run cold prefill from pos=0,
        // and repopulate `cache_slot` bound to `flash_b.instance_id()`.
        let (mut bb, mut sb, hit_b) = start_dspark_flash_session_with_cache(
            &flash_b, &assets, &cfg, &markov, &prefix_ids, 10, 42, params, &mut cache_slot, &CancelToken::new(),
        ).unwrap();
        assert!(!hit_b, "cross-Flash cache entry MUST be rejected");
        assert_eq!(cache_slot.as_ref().unwrap().flash_instance_id, flash_b.instance_id());
        assert_f32_slice_bits_eq(&cache_slot.as_ref().unwrap().last_hidden, &snap_a_lh, "cross-flash last_hidden");
        for (i, (gb, ga)) in cache_slot.as_ref().unwrap().prev_gdn.iter().zip(snap_a_gdn.iter()).enumerate() {
            assert_f32_slice_bits_eq(gb, ga, &format!("cross-flash prev_gdn[{i}]"));
        }
        let _ = sb.step_until(&mut bb, &markov, 10, params, None, None, &CancelToken::new()).unwrap();
        drop(bb);
        let toks_b = sb.into_result().tokens;
        assert_eq!(toks_b, toks_a);

        {
            let sa_st = sim_a.lock().unwrap();
            let sb_st = sim_b.lock().unwrap();
            assert!(sb_st.calls.iter().any(|c| c.0 == "music0" && c.2 == 0), "flash_b must run cold prefill from pos=0");
            assert_eq!(sb_st.head_outputs.len(), sa_st.head_outputs.len());
            for (i, ((_, hb), (_, ha))) in sb_st.head_outputs.iter().zip(sa_st.head_outputs.iter()).enumerate() {
                assert_f32_slice_bits_eq(hb, ha, &format!("cross-flash logits[{i}]"));
            }
        }

        // Subsequent run on `flash_b` hits its own snapshot.
        let (mut bb2, mut sb2, hit_b2) = start_dspark_flash_session_with_cache(
            &flash_b, &assets, &cfg, &markov, &prefix_ids, 10, 42, params, &mut cache_slot, &CancelToken::new(),
        ).unwrap();
        assert!(hit_b2, "subsequent run on flash_b must hit");
        let _ = sb2.step_until(&mut bb2, &markov, 10, params, None, None, &CancelToken::new()).unwrap();
        drop(bb2);
        assert_eq!(sb2.into_result().tokens, toks_b);
    }
}
