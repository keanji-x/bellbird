//! Stateful Music LM generation aligned with `ExecMode::RecurrentStateful`.

use std::path::Path;

use voice_contract::{CancelToken, TtsError};

use crate::{
    assets::AceAssets,
    config::{AceConfig, LM_VOCAB, LM_WIDTH},
    invalid, Flash, RecurrentExtArgs,
};

const SHARD_IDS: [&str; 8] = [
    "music0", "music1", "music2", "music3", "music4", "music5", "write", "head",
];

/// Stateful fallback shard set for slim DSpark bundles that omit the duplicate `head` subgraph
/// and compute final RMSNorm on CPU before calling `head_raw`.
const SHARD_IDS_RAW: [&str; 8] = [
    "music0", "music1", "music2", "music3", "music4", "music5", "write", "head_raw",
];

/// Single-source LM output-head mode for stateful fallback decoding, resolved once per bundle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FallbackLmHead {
    /// Standard bundle containing `head` (fused RMSNorm + LM head).
    FusedHead,
    /// Slim DSpark bundle omitting `head`; applies CPU RMSNorm + `head_raw`.
    RawHeadWithCpuNorm,
}

impl FallbackLmHead {
    pub(crate) const fn shard_ids(self) -> &'static [&'static str] {
        match self {
            Self::FusedHead => &SHARD_IDS,
            Self::RawHeadWithCpuNorm => &SHARD_IDS_RAW,
        }
    }
}

/// Determine a bundle's fallback LM head mode once from its validated layout & config.
pub(crate) fn resolve_fallback_lm_head(bundle_dir: &Path, cfg: &AceConfig) -> FallbackLmHead {
    let has_head_audit = if cfg.flat_layout {
        bundle_dir.join("head.audit.json").is_file()
    } else {
        bundle_dir.join("head").join("audit.json").is_file()
    };
    if cfg.dspark.is_some() && !has_head_audit {
        FallbackLmHead::RawHeadWithCpuNorm
    } else {
        FallbackLmHead::FusedHead
    }
}

/// Build direct-indexed RoPE + causal mask control rows matching `cache_graph.controls`.
pub fn control_rows_direct(start: usize, n: usize, capacity: usize, ctrl_w: usize) -> Result<Vec<f32>, TtsError> {
    let end = start.checked_add(n).ok_or_else(|| invalid("control span overflow"))?;
    let required_w = 64usize.checked_add(capacity).and_then(|v| v.checked_add(n)).ok_or_else(|| invalid("control width overflow"))?;
    if n == 0 || end > capacity || ctrl_w < required_w {
        return Err(invalid(format!("invalid control args: start={start}, n={n}, cap={capacity}, ctrl_w={ctrl_w}")));
    }
    let mut buf = vec![0.0f32; n.checked_mul(ctrl_w).ok_or_else(|| invalid("control buffer overflow"))?];
    for i in 0..n {
        let pos = start + i;
        let row = &mut buf[i * ctrl_w..(i + 1) * ctrl_w];
        for j in 0..32 {
            let theta = pos as f64 * 1e7_f64.powf(-(j as f64) / 32.0);
            (row[j], row[j + 32]) = (theta.cos() as f32, theta.sin() as f32);
        }
        if start < capacity { row[64 + start..64 + capacity].fill(-10000.0); }
        if i + 1 < n { row[64 + capacity + i + 1..64 + capacity + n].fill(-10000.0); }
    }
    Ok(buf)
}

/// Exact FP32 orthogonal loop injection on CPU (avoids extra FastRPC roundtrips per token).
///
/// Delegates to L0 `voice_hal::ops::ortho_inject_rows`.
pub fn ortho_inject_cpu(state: &mut [f32], update: &[f32], decay: &[f32], rows: usize) {
    voice_hal::ops::ortho_inject_rows(state, update, decay, LM_WIDTH, rows);
}

/// Sampling parameters for the Music LM head.
#[derive(Debug, Clone, Copy)]
pub struct SampleParams { pub temperature: f32, pub top_k: usize, pub top_p: f32, pub rep_penalty: f32, pub rep_window: usize }

impl Default for SampleParams {
    fn default() -> Self { Self { temperature: 1.0, top_k: 100, top_p: 0.95, rep_penalty: 1.2, rep_window: 50 } }
}

impl SampleParams {
    pub fn validate(&self) -> Result<(), TtsError> {
        if !self.temperature.is_finite() || self.temperature < 0.0
            || !self.top_p.is_finite() || self.top_p <= 0.0 || self.top_p > 1.0
            || !self.rep_penalty.is_finite() || self.rep_penalty <= 0.0
        {
            return Err(invalid("invalid SampleParams"));
        }
        Ok(())
    }
}

/// Official ACE Music sampling with repetition penalty, top-k, top-p, and temperature.
///
/// Filters `NaN` and `+Inf` logits (treating them as `-Inf`) so corrupted logits can never
/// win via `f32::total_cmp`, while preserving intentional `-Inf` EOS masking.
pub fn choose(mut scores: Vec<f32>, history: &[usize], params: &SampleParams, seed: &mut u64) -> usize {
    if scores.is_empty() { return 0; }
    for v in &mut scores {
        if v.is_nan() || *v == f32::INFINITY {
            *v = f32::NEG_INFINITY;
        }
    }
    let pen = params.rep_penalty.max(1e-6);
    for &i in history.iter().rev().take(params.rep_window) {
        if let Some(v) = scores.get_mut(i) {
            if v.is_finite() {
                let updated = if *v < 0.0 { *v * pen } else { *v / pen };
                *v = if updated.is_finite() {
                    updated
                } else if updated.is_sign_positive() {
                    f32::MAX
                } else {
                    f32::MIN
                };
            }
        }
    }
    if params.temperature <= 0.0 {
        let Some((best, val)) = scores
            .iter()
            .enumerate()
            .max_by(|(i, a), (j, b)| a.total_cmp(b).then(j.cmp(i)))
        else {
            return 0;
        };
        return if val.is_finite() { best } else { 0 };
    }
    let k = params.top_k.clamp(1, scores.len());
    let mut order: Vec<usize> = (0..scores.len()).collect();
    if k < order.len() {
        order.select_nth_unstable_by(k, |&i, &j| scores[j].total_cmp(&scores[i]).then(i.cmp(&j)));
        order.truncate(k);
    }
    order.sort_unstable_by(|&i, &j| scores[j].total_cmp(&scores[i]).then(i.cmp(&j)));
    let max = scores[order[0]];
    if !max.is_finite() {
        return 0;
    }
    let (mut total, mut sum) = (0.0f32, 0.0f32);
    for &i in &order { scores[i] = ((scores[i] - max) / params.temperature).exp(); total += scores[i]; }
    if !total.is_finite() || total <= 0.0 {
        return order[0];
    }
    for &i in &order { sum += scores[i]; if sum >= total * params.top_p { break; } }
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    let mut draw = ((*seed >> 40) as f32 / 16_777_216.0) * sum;
    for &i in &order { draw -= scores[i]; if draw < 0.0 { return i; } }
    order[0]
}

pub fn shard_ids() -> &'static [&'static str] { &SHARD_IDS }

/// Logical `(shard_index, slot_id)` execution schedule for `loop_depth` 1 or 2.
pub fn visit_schedule(loop_depth: usize) -> Result<Vec<(usize, u8)>, TtsError> {
    match loop_depth {
        1 => Ok(vec![(0, 0), (1, 0), (2, 0), (3, 0), (4, 0), (5, 0)]),
        2 => Ok(vec![(0, 0), (1, 0), (2, 0), (3, 0), (2, 1), (3, 1), (4, 0), (5, 0)]),
        _ => Err(invalid(format!("unsupported loop_depth {loop_depth}"))),
    }
}

fn check_write_len(actual: usize, n: usize) -> Result<(), TtsError> {
    let expected = n.checked_mul(LM_WIDTH).ok_or_else(|| invalid("write size overflow"))?;
    if actual != expected {
        return Err(invalid(format!("write output len {actual} != expected {expected}")));
    }
    Ok(())
}

/// Compute exact FP32 RMSNorm (`weight + 1.0`, `eps = 1e-6`, matching Qwen3.5 `tower.py:norm`)
/// dotted against `(emb_eos, emb_im_end)` for CPU-side EOS / `<|im_end|>` stopping.
pub fn rms_norm_dot_pair(x: &[f32], weight: &[f32], emb_eos: &[f32], emb_im_end: &[f32]) -> (f32, f32) {
    debug_assert_eq!(x.len(), weight.len());
    debug_assert_eq!(x.len(), emb_eos.len());
    debug_assert_eq!(x.len(), emb_im_end.len());
    let mean_sq = x.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / (x.len() as f64);
    let inv_rms = (mean_sq + 1e-6_f64).sqrt().recip();
    let (mut d_eos, mut d_im) = (0.0f64, 0.0f64);
    for i in 0..x.len() {
        let y = (x[i] as f64) * inv_rms * ((weight[i] as f64) + 1.0);
        d_eos += y * (emb_eos[i] as f64);
        d_im += y * (emb_im_end[i] as f64);
    }
    (d_eos as f32, d_im as f32)
}

fn append_eos_logits(logits: &mut Vec<f32>, step: usize, eos_logit: f32, im_end_logit: f32) -> Result<(), TtsError> {
    if !eos_logit.is_finite() || !im_end_logit.is_finite() {
        return Err(invalid("non-finite CPU EOS/im_end logit"));
    }
    if step < 2 {
        logits.push(f32::NEG_INFINITY);
        logits.push(f32::NEG_INFINITY);
    } else {
        logits.push(eos_logit);
        logits.push(im_end_logit);
    }
    Ok(())
}

fn prepare_recurrent_prefill(
    model: &Flash,
    cfg: &AceConfig,
    visits: &[(usize, u8)],
    ctrl_w: usize,
) -> Result<usize, TtsError> {
    for &(idx, _) in visits {
        model.verify_recurrent_shard(SHARD_IDS[idx], cfg.capacity, LM_WIDTH, ctrl_w)?;
    }
    visits
        .iter()
        .map(|&(idx, _)| SHARD_IDS[idx])
        .chain(std::iter::once("write"))
        .try_fold(cfg.prefill, |acc, id| {
            model.effective_prefill_chunk(id).map(|c| acc.min(c))
        })
}

type FillInitialFn<'a> = dyn FnMut(usize, &mut [f32]) -> Result<(), TtsError> + 'a;

struct RecurrentRunner<'a> {
    model: &'a Flash,
    cfg: &'a AceConfig,
    ctrl_w: usize,
    visits: &'a [(usize, u8)],
    decay: &'a [f32],
    cancel: &'a CancelToken,
    next_x: Vec<f32>,
    write: Vec<f32>,
}

impl<'a> RecurrentRunner<'a> {
    fn new(
        model: &'a Flash,
        cfg: &'a AceConfig,
        ctrl_w: usize,
        visits: &'a [(usize, u8)],
        decay: &'a [f32],
        pf_chunk: usize,
        cancel: &'a CancelToken,
    ) -> Self {
        Self {
            model,
            cfg,
            ctrl_w,
            visits,
            decay,
            cancel,
            next_x: vec![0.0f32; pf_chunk * LM_WIDTH],
            write: Vec::new(),
        }
    }

    fn advance(
        &mut self,
        hidden: &mut Vec<f32>,
        pos: usize,
        n: usize,
        fill_initial: &mut FillInitialFn<'_>,
        align_target: Option<(usize, usize)>,
        align_out: Option<&mut Vec<f32>>,
    ) -> Result<(), TtsError> {
        let ctrl = control_rows_direct(pos, n, self.cfg.capacity, self.ctrl_w)?;
        let span = n * LM_WIDTH;
        self.next_x.resize(span, 0.0);
        let mut align_captured = false;
        let mut align_slot = align_out;
        for (step_idx, &(shard_idx, slot_id)) in self.visits.iter().enumerate() {
            if shard_idx == 2 {
                if step_idx == 2 {
                    self.write = self.model.run("write", hidden, self.cancel)?;
                    check_write_len(self.write.len(), n)?;
                    fill_initial(pos, hidden)?;
                }
                ortho_inject_cpu(hidden, &self.write, self.decay, n);
            }
            let align_buf = match (align_slot.as_deref_mut(), align_target) {
                (Some(buf), Some((a_shard, a_cap))) if shard_idx == a_shard && !align_captured => {
                    align_captured = true;
                    buf.resize(n * a_cap, 0.0);
                    Some(&mut buf[..n * a_cap])
                }
                _ => None,
            };
            self.model.run_recurrent_slot_ext(
                SHARD_IDS[shard_idx],
                hidden,
                &ctrl,
                n,
                slot_id,
                pos,
                &mut self.next_x[..span],
                RecurrentExtArgs { align_attn_out: align_buf, ..RecurrentExtArgs::default() },
                self.cancel,
            )?;
            std::mem::swap(hidden, &mut self.next_x);
        }
        Ok(())
    }

    fn prefill_prefix(
        &mut self,
        prefix: &[f32],
        prefix_len: usize,
        pf_chunk: usize,
        fill_initial: &mut FillInitialFn<'_>,
        align_target: Option<(usize, usize)>,
    ) -> Result<(Vec<f32>, Option<Vec<f32>>), TtsError> {
        let mut x = vec![0.0f32; pf_chunk * LM_WIDTH];
        let mut step_x = vec![0.0f32; LM_WIDTH];
        let mut align_chunk = Vec::new();
        let mut last_align_row = None;
        let mut pos = 0usize;
        while pos < prefix_len {
            if self.cancel.is_cancelled() {
                return Err(TtsError::Cancelled);
            }
            let n = if pf_chunk > 1 && pos + pf_chunk <= prefix_len { pf_chunk } else { 1 };
            let is_last = pos + n == prefix_len;
            x.resize(n * LM_WIDTH, 0.0);
            x.copy_from_slice(&prefix[pos * LM_WIDTH..(pos + n) * LM_WIDTH]);
            let want_align = is_last && align_target.is_some();
            self.advance(
                &mut x,
                pos,
                n,
                fill_initial,
                align_target,
                want_align.then_some(&mut align_chunk),
            )?;
            if is_last {
                step_x.copy_from_slice(&x[(n - 1) * LM_WIDTH..n * LM_WIDTH]);
                if let Some((_, cap)) = align_target {
                    last_align_row = Some(align_chunk[(n - 1) * cap..n * cap].to_vec());
                }
            }
            pos += n;
        }
        Ok((step_x, last_align_row))
    }
}

/// Run in-memory stateful Music LM prefill + EOS-aware generation with zero disk I/O.
#[allow(clippy::too_many_arguments)]
pub fn generate_stateful_in_memory(
    model: &Flash,
    assets: &AceAssets,
    cfg: &AceConfig,
    lm_prefix_ids: &[u32],
    max_tokens: usize,
    seed: u64,
    params: SampleParams,
    on_progress: Option<&mut dyn FnMut(usize, usize)>,
    cancel: &CancelToken,
) -> Result<Vec<usize>, TtsError> {
    generate_stateful_in_memory_with_align(
        model,
        assets,
        cfg,
        lm_prefix_ids,
        max_tokens,
        seed,
        params,
        FallbackLmHead::FusedHead,
        on_progress,
        None,
        cancel,
    )
}

/// Run in-memory stateful Music LM generation while optionally collecting `align_attn` rows
/// with exact 1:1 parity against accepted non-EOS `history` tokens.
#[allow(clippy::too_many_arguments)]
pub(crate) fn generate_stateful_in_memory_with_align(
    model: &Flash,
    assets: &AceAssets,
    cfg: &AceConfig,
    lm_prefix_ids: &[u32],
    max_tokens: usize,
    seed: u64,
    params: SampleParams,
    fallback_head: FallbackLmHead,
    mut on_progress: Option<&mut dyn FnMut(usize, usize)>,
    mut align_collector: Option<&mut super::align::AlignAttnCollector>,
    cancel: &CancelToken,
) -> Result<Vec<usize>, TtsError> {
    model.verify_bound_assets(cfg, assets)?;
    params.validate()?;
    let prefix_len = lm_prefix_ids.len();
    if prefix_len == 0 || max_tokens < 2 {
        return Err(invalid("lm_prefix_ids must be non-empty and max_tokens >= 2"));
    }
    if prefix_len.checked_add(max_tokens).is_none_or(|t| t > cfg.capacity) {
        return Err(invalid(format!("prefix_len ({prefix_len}) + max_tokens ({max_tokens}) > capacity ({})", cfg.capacity)));
    }
    let ctrl_w = cfg.ctrl_width()?;
    let visits = visit_schedule(cfg.loop_depth)?;
    let pf_chunk = prepare_recurrent_prefill(model, cfg, &visits, ctrl_w)?;
    let prefix_emb = assets.embed_lm_ids(lm_prefix_ids)?;
    let decay = assets.loop_decay();
    let norm_w = assets.lm_norm_weight();
    let (emb_eos, emb_im_end) = assets.eos_embeddings()?;
    let align_target = align_collector.as_ref().map(|c| (c.shard_idx, c.prefix_cap));

    let mut runner = RecurrentRunner::new(model, cfg, ctrl_w, &visits, decay, pf_chunk, cancel);
    let mut fill_initial = |pos: usize, dst: &mut [f32]| -> Result<(), TtsError> {
        for (r, row) in dst.as_chunks_mut::<LM_WIDTH>().0.iter_mut().enumerate() {
            assets.loop_initial_row(pos + r, row)?;
        }
        Ok(())
    };
    let (mut step_x, mut pending_align) =
        runner.prefill_prefix(&prefix_emb, prefix_len, pf_chunk, &mut fill_initial, align_target)?;

    let use_head_raw = fallback_head == FallbackLmHead::RawHeadWithCpuNorm;
    let mut norm_buf = if use_head_raw { vec![0.0f32; LM_WIDTH] } else { Vec::new() };
    let (mut rng_seed, mut history) = (seed, Vec::with_capacity(max_tokens));
    for step in 0..max_tokens {
        if cancel.is_cancelled() { return Err(TtsError::Cancelled); }
        let mut logits = if use_head_raw {
            crate::dspark::flash::rms_norm_rows(&step_x, norm_w, &mut norm_buf)?;
            model.run("head_raw", &norm_buf, cancel)?
        } else {
            model.run("head", &step_x, cancel)?
        };
        if logits.len() != LM_VOCAB {
            return Err(invalid(format!("bad logit len {}", logits.len())));
        }
        let (eos_l, im_l) = rms_norm_dot_pair(&step_x, norm_w, &emb_eos, &emb_im_end);
        append_eos_logits(&mut logits, step, eos_l, im_l)?;
        let id = choose(logits, &history, &params, &mut rng_seed);
        if id >= LM_VOCAB {
            if history.len() < max_tokens {
                if let Some(cb) = on_progress.as_deref_mut() {
                    cb(history.len(), history.len());
                }
            }
            break; // eos (LM_VOCAB) or im_end (LM_VOCAB + 1)
        }
        history.push(id);
        if let (Some(col), Some(row)) = (align_collector.as_deref_mut(), pending_align.as_deref()) {
            col.push_row(row)?;
        }
        if let Some(cb) = on_progress.as_deref_mut() {
            cb(history.len(), max_tokens);
        }
        if step + 1 == max_tokens { break; }
        assets.embed_lm_music(id, &mut step_x)?;
        runner.advance(
            &mut step_x,
            prefix_len + step,
            1,
            &mut fill_initial,
            align_target,
            pending_align.as_mut(),
        )?;
    }
    Ok(history)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::ctrl_width;

    #[test]
    fn control_rows_direct_matches_reference_across_capacities() {
        for (cap, start, n) in [(328, 0, 16), (328, 200, 1), (1104, 317, 8), (1104, 317, 16)] {
            let cw = ctrl_width(cap, 16).unwrap();
            let buf = control_rows_direct(start, n, cap, cw).unwrap();
            assert_eq!(buf.len(), n * cw);
            for i in 0..n {
                let row = &buf[i * cw..(i + 1) * cw];
                for j in 0..32 {
                    let theta = (start + i) as f64 * 1e7_f64.powf(-(j as f64) / 32.0);
                    assert!((row[j] - theta.cos() as f32).abs() < 1e-6);
                    assert!((row[j + 32] - theta.sin() as f32).abs() < 1e-6);
                }
                assert!(row[64..64 + start].iter().all(|&v| v == 0.0));
                assert!(row[64 + start..64 + cap].iter().all(|&v| v == -10000.0));
                assert!(row[64 + cap..=64 + cap + i].iter().all(|&v| v == 0.0));
                if i + 1 < n {
                    assert!(row[64 + cap + i + 1..64 + cap + n].iter().all(|&v| v == -10000.0));
                }
            }
        }
        assert!(control_rows_direct(320, 16, 328, 512).is_err());
        assert!(control_rows_direct(0, 1, 328, 300).is_err());
    }

    #[test]
    fn visit_schedule_and_sampling_invariants() {
        assert_eq!(visit_schedule(1).unwrap(), vec![(0, 0), (1, 0), (2, 0), (3, 0), (4, 0), (5, 0)]);
        let d2 = visit_schedule(2).unwrap();
        assert_eq!((d2.len(), d2[2], d2[4], d2[3], d2[5]), (8, (2, 0), (2, 1), (3, 0), (3, 1)));
        assert!(visit_schedule(3).is_err());

        let mut values = vec![-100.0f32; LM_VOCAB];
        values[50] = 100.0;
        assert_eq!(choose(values, &[], &SampleParams::default(), &mut 43), 50);

        // Non-finite NaN / +Inf logits must never beat finite logits in greedy or stochastic mode.
        let mut poisoned = vec![-10.0f32; 8];
        poisoned[1] = f32::NAN;
        poisoned[2] = f32::INFINITY;
        poisoned[5] = 1.0;
        assert_eq!(
            choose(poisoned.clone(), &[], &SampleParams { temperature: 0.0, ..Default::default() }, &mut 7),
            5
        );
        for s in 0..16u64 {
            assert_eq!(
                choose(poisoned.clone(), &[], &SampleParams { temperature: 1.0, top_k: 4, top_p: 1.0, rep_penalty: 1.0, rep_window: 0 }, &mut s.clone()),
                5
            );
        }
        assert_eq!(
            choose(vec![f32::NAN, f32::INFINITY, f32::NEG_INFINITY], &[], &SampleParams::default(), &mut 1),
            0
        );

        // Repeated tiny rep_penalty must saturate overflow instead of producing +Inf/-Inf that breaks selection.
        let overflow_hist = [1usize; 7];
        for scores in [vec![f32::NAN, 1.0, 2.0], vec![-5.0, 1.0, 2.0]] {
            assert_eq!(
                choose(
                    scores.clone(),
                    &overflow_hist,
                    &SampleParams { temperature: 0.0, rep_penalty: 1e-6, rep_window: 50, ..Default::default() },
                    &mut 7,
                ),
                1
            );
            for s in 0..16u64 {
                assert_eq!(
                    choose(
                        scores.clone(),
                        &overflow_hist,
                        &SampleParams { temperature: 1.0, top_k: 3, top_p: 1.0, rep_penalty: 1e-6, rep_window: 50 },
                        &mut s.clone(),
                    ),
                    1
                );
            }
        }
        // Huge rep_penalty on a negative finite logit must saturate to f32::MIN rather than turning into -Inf.
        assert_eq!(
            choose(
                vec![f32::NAN, -1e30, f32::NEG_INFINITY],
                &[1],
                &SampleParams { temperature: 0.0, rep_penalty: 1e20, rep_window: 50, ..Default::default() },
                &mut 3,
            ),
            1
        );

        let (mut state, mut update, decay) = (vec![0.0; LM_WIDTH], vec![0.0; LM_WIDTH], vec![1.0; LM_WIDTH]);
        (state[0], state[1], update[0]) = (3.0, 4.0, 2.0);
        ortho_inject_cpu(&mut state, &update, &decay, 1);
        assert!((state[0] - 2.0).abs() < 1e-3 && (state[1] - 4.0).abs() < 1e-3);
        // Multi-row exactness check against independent scalar FP64 reference.
        let mut seed = 0x9988_7766u64;
        let mut rnd = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (((seed >> 40) as f32 / 16_777_216.0) - 0.5) * 4.0
        };
        let rows = 3usize;
        let mut got_s: Vec<f32> = (0..rows * LM_WIDTH).map(|_| rnd()).collect();
        let mut ref_s = got_s.clone();
        let upd: Vec<f32> = (0..rows * LM_WIDTH).map(|_| rnd()).collect();
        let dec: Vec<f32> = (0..LM_WIDTH).map(|i| 0.5 + 0.5 * ((i % 17) as f32 / 17.0)).collect();
        ortho_inject_cpu(&mut got_s, &upd, &dec, rows);
        for r in 0..rows {
            let s = &mut ref_s[r * LM_WIDTH..(r + 1) * LM_WIDTH];
            let u = &upd[r * LM_WIDTH..(r + 1) * LM_WIDTH];
            let mut max_abs = 0.01f32;
            for i in 0..LM_WIDTH { s[i] *= dec[i]; max_abs = max_abs.max(u[i].abs()); }
            let inv = 1.0f32 / max_abs;
            let (mut num, mut den) = (0.0f64, 0.0f64);
            for i in 0..LM_WIDTH {
                let sc = (u[i] * inv) as f64;
                num += (s[i] as f64) * sc;
                den += sc * sc;
            }
            let eps = (0.001f32 * inv) as f64;
            let factor = (num / (den + eps * eps)) as f32;
            for i in 0..LM_WIDTH { s[i] = (s[i] - u[i] * inv * factor) + u[i]; }
        }
        let max_diff = got_s.iter().zip(&ref_s).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_diff <= 1e-6, "ortho_inject_cpu max_diff={max_diff}");
        assert!(check_write_len(LM_WIDTH, 1).is_ok() && check_write_len(LM_WIDTH - 1, 1).is_err() && check_write_len(0, usize::MAX).is_err());
    }

    #[test]
    fn rms_norm_eos_dots_and_min_two_frames_guard() {
        let x = vec![3.0f32, 4.0, 0.0, 0.0];
        let w = vec![0.0f32, 1.0, 0.0, 0.0]; // weight + 1.0 => [1.0, 2.0, 1.0, 1.0]
        let eos = vec![1.0f32, 0.0, 0.0, 0.0];
        let im_end = vec![0.0f32, 1.0, 0.0, 0.0];
        let rms = ((9.0 + 16.0) / 4.0_f64 + 1e-6).sqrt();
        let (d_eos, d_im) = rms_norm_dot_pair(&x, &w, &eos, &im_end);
        assert!((d_eos - (3.0 / rms) as f32).abs() < 1e-5);
        assert!((d_im - (8.0 / rms) as f32).abs() < 1e-5);

        // step < 2 masks out EOS/im_end even when logits are huge; step >= 2 exposes them.
        let mut s0 = vec![-10.0f32; LM_VOCAB];
        s0[7] = 0.0;
        append_eos_logits(&mut s0, 1, 100.0, 99.0).unwrap();
        assert_eq!(choose(s0, &[], &SampleParams { temperature: 0.0, ..Default::default() }, &mut 1), 7);

        let mut s2 = vec![-10.0f32; LM_VOCAB];
        s2[7] = 0.0;
        append_eos_logits(&mut s2, 2, 100.0, 99.0).unwrap();
        assert_eq!(choose(s2, &[], &SampleParams { temperature: 0.0, ..Default::default() }, &mut 1), LM_VOCAB);
        assert!(append_eos_logits(&mut vec![], 2, f32::NAN, 0.0).is_err());
        assert!(append_eos_logits(&mut vec![], 2, 0.0, f32::INFINITY).is_err());
        for bad in [
            SampleParams { temperature: -0.1, ..Default::default() },
            SampleParams { top_p: 0.0, ..Default::default() },
            SampleParams { rep_penalty: 0.0, ..Default::default() },
            SampleParams { temperature: f32::NAN, ..Default::default() },
        ] {
            assert!(bad.validate().is_err());
        }
    }

}
