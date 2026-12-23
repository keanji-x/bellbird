//! Stateful Music LM generation aligned with `ExecMode::RecurrentStateful`.

use std::{
    fs::File,
    io::{Read, Seek, SeekFrom, Write},
    path::Path,
};

use voice_contract::{CancelToken, TtsError};

use crate::{
    assets::AceAssets,
    config::{AceConfig, LM_VOCAB, LM_WIDTH},
    invalid, load_f32, save_f32, wall_ms, Flash,
};

const SHARD_IDS: [&str; 8] = [
    "music0", "music1", "music2", "music3", "music4", "music5", "write", "head",
];

/// Read and validate `expected_tokens` whitespace-separated music token IDs in `[0, LM_VOCAB)`.
pub fn read_ids(path: &Path, expected_tokens: usize) -> Result<Vec<usize>, TtsError> {
    if expected_tokens == 0 { return Err(invalid("expected_tokens must be > 0")); }
    let text = std::fs::read_to_string(path).map_err(|e| invalid(format!("read {}: {e}", path.display())))?;
    let ids: Vec<usize> = text.split_whitespace().map(str::parse).collect::<Result<_, _>>()
        .map_err(|e| invalid(format!("parse {}: {e}", path.display())))?;
    if ids.len() != expected_tokens || ids.iter().any(|&i| i >= LM_VOCAB) {
        return Err(invalid(format!("invalid sequence in {}: got {}, expected {expected_tokens}", path.display(), ids.len())));
    }
    Ok(ids)
}

/// Infer and validate `prefix_len` from the byte size of `lm.prefix`.
pub fn infer_prefix_len(prefix_path: &Path, capacity: usize, tokens: usize) -> Result<usize, TtsError> {
    let meta = std::fs::metadata(prefix_path).map_err(|e| invalid(format!("stat {}: {e}", prefix_path.display())))?;
    let row_bytes = (LM_WIDTH * 4) as u64;
    if meta.len() == 0 || meta.len() % row_bytes != 0 {
        return Err(invalid(format!("{} must be a non-empty multiple of {row_bytes} bytes", prefix_path.display())));
    }
    let prefix_len = usize::try_from(meta.len() / row_bytes).map_err(|_| invalid("prefix_len overflow"))?;
    let total = prefix_len.checked_add(tokens).ok_or_else(|| invalid("prefix_len + tokens overflow"))?;
    if total > capacity {
        return Err(invalid(format!("prefix_len ({prefix_len}) + tokens ({tokens}) > capacity ({capacity})")));
    }
    Ok(prefix_len)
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
/// Uses baseline ARMv8.0-A NEON with FP64 dot-product accumulation on `aarch64`.
pub fn ortho_inject_cpu(state: &mut [f32], update: &[f32], decay: &[f32], rows: usize) {
    #[cfg(target_arch = "aarch64")]
    {
        assert!(decay.len() >= LM_WIDTH, "ortho_inject_cpu decay shorter than LM_WIDTH");
        const { assert!(LM_WIDTH.is_multiple_of(4)); }
        // SAFETY: baseline ARMv8.0-A NEON unconditionally provides float32x4_t / float64x2_t.
        unsafe {
            use core::arch::aarch64::*;
            for r in 0..rows {
                let s = &mut state[r * LM_WIDTH..(r + 1) * LM_WIDTH];
                let u = &update[r * LM_WIDTH..(r + 1) * LM_WIDTH];
                let sp = s.as_mut_ptr();
                let up = u.as_ptr();
                let dp = decay.as_ptr();
                let mut max_v = vdupq_n_f32(0.01f32);
                let mut i = 0usize;
                while i < LM_WIDTH {
                    let sv = vmulq_f32(vld1q_f32(sp.add(i)), vld1q_f32(dp.add(i)));
                    vst1q_f32(sp.add(i), sv);
                    let uv = vabsq_f32(vld1q_f32(up.add(i)));
                    max_v = vmaxnmq_f32(max_v, uv);
                    i += 4;
                }
                let max_abs = vmaxnmvq_f32(max_v);
                let inv = 1.0f32 / max_abs;
                let inv_v = vdupq_n_f32(inv);
                let mut num0 = vdupq_n_f64(0.0);
                let mut num1 = vdupq_n_f64(0.0);
                let mut den0 = vdupq_n_f64(0.0);
                let mut den1 = vdupq_n_f64(0.0);
                i = 0;
                while i < LM_WIDTH {
                    let sv = vld1q_f32(sp.add(i));
                    let scv = vmulq_f32(vld1q_f32(up.add(i)), inv_v);
                    let s0 = vcvt_f64_f32(vget_low_f32(sv));
                    let s1 = vcvt_high_f64_f32(sv);
                    let c0 = vcvt_f64_f32(vget_low_f32(scv));
                    let c1 = vcvt_high_f64_f32(scv);
                    num0 = vaddq_f64(num0, vmulq_f64(s0, c0));
                    num1 = vaddq_f64(num1, vmulq_f64(s1, c1));
                    den0 = vaddq_f64(den0, vmulq_f64(c0, c0));
                    den1 = vaddq_f64(den1, vmulq_f64(c1, c1));
                    i += 4;
                }
                let num = vaddvq_f64(vaddq_f64(num0, num1));
                let den = vaddvq_f64(vaddq_f64(den0, den1));
                let eps = (0.001f32 * inv) as f64;
                let factor = (num / (den + eps * eps)) as f32;
                let factor_v = vdupq_n_f32(factor);
                i = 0;
                while i < LM_WIDTH {
                    let sv = vld1q_f32(sp.add(i));
                    let uv = vld1q_f32(up.add(i));
                    let proj = vmulq_f32(vmulq_f32(uv, inv_v), factor_v);
                    vst1q_f32(sp.add(i), vaddq_f32(vsubq_f32(sv, proj), uv));
                    i += 4;
                }
            }
        }
        return;
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        for r in 0..rows {
            let s = &mut state[r * LM_WIDTH..(r + 1) * LM_WIDTH];
            let u = &update[r * LM_WIDTH..(r + 1) * LM_WIDTH];
            let mut max_abs = 0.01f32;
            for i in 0..LM_WIDTH {
                s[i] *= decay[i];
                max_abs = max_abs.max(u[i].abs());
            }
            let inv = 1.0 / max_abs;
            let (mut num, mut den) = (0.0f64, 0.0f64);
            for i in 0..LM_WIDTH {
                let sc = (u[i] * inv) as f64;
                num += (s[i] as f64) * sc;
                den += sc * sc;
            }
            let eps = (0.001 * inv) as f64;
            let factor = (num / (den + eps * eps)) as f32;
            for i in 0..LM_WIDTH {
                s[i] = (s[i] - u[i] * inv * factor) + u[i];
            }
        }
    }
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

pub struct LmRequest<'a> {
    pub cfg: &'a AceConfig, pub data_dir: &'a Path, pub out_dir: &'a Path,
    pub seed: u64, pub replay_ids: Option<&'a Path>, pub sample_params: SampleParams,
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
    ) -> Result<(), TtsError> {
        let ctrl = control_rows_direct(pos, n, self.cfg.capacity, self.ctrl_w)?;
        let span = n * LM_WIDTH;
        self.next_x.resize(span, 0.0);
        for (step_idx, &(shard_idx, slot_id)) in self.visits.iter().enumerate() {
            if shard_idx == 2 {
                if step_idx == 2 {
                    self.write = self.model.run("write", hidden, self.cancel)?;
                    check_write_len(self.write.len(), n)?;
                    fill_initial(pos, hidden)?;
                }
                ortho_inject_cpu(hidden, &self.write, self.decay, n);
            }
            self.model.run_recurrent_slot(
                SHARD_IDS[shard_idx],
                hidden,
                &ctrl,
                n,
                slot_id,
                pos,
                &mut self.next_x[..span],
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
    ) -> Result<Vec<f32>, TtsError> {
        let mut x = vec![0.0f32; pf_chunk * LM_WIDTH];
        let mut step_x = vec![0.0f32; LM_WIDTH];
        let mut pos = 0usize;
        while pos < prefix_len {
            if self.cancel.is_cancelled() {
                return Err(TtsError::Cancelled);
            }
            let n = if pf_chunk > 1 && pos + pf_chunk <= prefix_len { pf_chunk } else { 1 };
            x.resize(n * LM_WIDTH, 0.0);
            x.copy_from_slice(&prefix[pos * LM_WIDTH..(pos + n) * LM_WIDTH]);
            self.advance(&mut x, pos, n, fill_initial)?;
            if pos + n == prefix_len {
                step_x.copy_from_slice(&x[(n - 1) * LM_WIDTH..n * LM_WIDTH]);
            }
            pos += n;
        }
        Ok(step_x)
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
    mut on_progress: Option<&mut dyn FnMut(usize, usize)>,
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

    let mut runner = RecurrentRunner::new(model, cfg, ctrl_w, &visits, decay, pf_chunk, cancel);
    let mut fill_initial = |pos: usize, dst: &mut [f32]| -> Result<(), TtsError> {
        for (r, row) in dst.as_chunks_mut::<LM_WIDTH>().0.iter_mut().enumerate() {
            assets.loop_initial_row(pos + r, row)?;
        }
        Ok(())
    };
    let mut step_x = runner.prefill_prefix(&prefix_emb, prefix_len, pf_chunk, &mut fill_initial)?;

    let (mut rng_seed, mut history) = (seed, Vec::with_capacity(max_tokens));
    for step in 0..max_tokens {
        if cancel.is_cancelled() { return Err(TtsError::Cancelled); }
        let mut logits = model.run("head", &step_x, cancel)?;
        if logits.len() != LM_VOCAB {
            return Err(invalid(format!("bad logit len {}", logits.len())));
        }
        let (eos_l, im_l) = rms_norm_dot_pair(&step_x, norm_w, &emb_eos, &emb_im_end);
        append_eos_logits(&mut logits, step, eos_l, im_l)?;
        let id = choose(logits, &history, &params, &mut rng_seed);
        if id >= LM_VOCAB {
            break; // eos (LM_VOCAB) or im_end (LM_VOCAB + 1)
        }
        history.push(id);
        if let Some(cb) = on_progress.as_deref_mut() {
            cb(history.len(), max_tokens);
        }
        if step + 1 == max_tokens { break; }
        assets.embed_lm_music(id, &mut step_x)?;
        runner.advance(&mut step_x, prefix_len + step, 1, &mut fill_initial)?;
    }
    Ok(history)
}

/// Run stateful Music LM prefill and token generation on an activated [`Flash`] group.
pub fn generate_stateful(
    model: &Flash,
    req: &LmRequest<'_>,
    cancel: &CancelToken,
) -> Result<Vec<usize>, TtsError> {
    if model.is_flat_layout() || req.cfg.flat_layout {
        return Err(invalid("flat/bound Flash handles must use generate_stateful_in_memory"));
    }
    req.cfg.validate()?;
    req.sample_params.validate()?;
    let cfg = req.cfg;
    let ctrl_w = cfg.ctrl_width()?;
    let prefix_path = req.data_dir.join("lm.prefix");
    let prefix_len = infer_prefix_len(&prefix_path, cfg.capacity, cfg.tokens)?;
    let prefix = load_f32(&prefix_path, prefix_len * LM_WIDTH)?;
    let initial = load_f32(&req.data_dir.join("loop_initial"), cfg.capacity * LM_WIDTH)?;
    let decay = load_f32(&req.data_dir.join("loop_decay"), LM_WIDTH)?;
    let mut table = File::open(req.data_dir.join("music_emb"))
        .map_err(|e| invalid(format!("open music_emb: {e}")))?;
    let fixed = req.replay_ids.map(|p| read_ids(p, cfg.tokens)).transpose()?;
    let visits = visit_schedule(cfg.loop_depth)?;
    let pf_chunk = prepare_recurrent_prefill(model, cfg, &visits, ctrl_w)?;
    if cancel.is_cancelled() {
        return Err(TtsError::Cancelled);
    }
    let out_name = if fixed.is_some() { "replay.ids" } else { "sample.ids" };
    let mut output = File::create(req.out_dir.join(out_name)).map_err(|e| invalid(format!("create {out_name}: {e}")))?;

    let t_start = wall_ms();
    let mut runner = RecurrentRunner::new(model, cfg, ctrl_w, &visits, &decay, pf_chunk, cancel);
    let mut fill_initial = |pos: usize, dst: &mut [f32]| -> Result<(), TtsError> {
        let start = pos * LM_WIDTH;
        dst.copy_from_slice(&initial[start..start + dst.len()]);
        Ok(())
    };
    let mut step_x = runner.prefill_prefix(&prefix, prefix_len, pf_chunk, &mut fill_initial)?;
    let t_prefill = wall_ms();
    let (mut seed, mut history, mut emb_buf) = (req.seed, Vec::with_capacity(cfg.tokens), vec![0u8; LM_WIDTH * 4]);
    for step in 0..cfg.tokens {
        if cancel.is_cancelled() { return Err(TtsError::Cancelled); }
        let logits = model.run("head", &step_x, cancel)?;
        if logits.len() != LM_VOCAB {
            return Err(invalid(format!("bad logit len {}", logits.len())));
        }
        let id = if let Some(ref ids) = fixed {
            save_f32(&req.out_dir.join(format!("scores{step}.f32")), &logits)?;
            ids[step]
        } else {
            choose(logits, &history, &req.sample_params, &mut seed)
        };
        history.push(id);
        writeln!(output, "{id}").map_err(|e| invalid(format!("write {out_name}: {e}")))?;
        if step + 1 == cfg.tokens {
            break;
        }
        table
            .seek(SeekFrom::Start((id * LM_WIDTH * 4) as u64))
            .and_then(|_| table.read_exact(&mut emb_buf))
            .map_err(|e| invalid(format!("read music_emb[{id}]: {e}")))?;
        for (dst, &chunk) in step_x.iter_mut().zip(emb_buf.as_chunks::<4>().0.iter()) {
            *dst = f32::from_le_bytes(chunk);
        }
        runner.advance(&mut step_x, prefix_len + step, 1, &mut fill_initial)?;
    }
    let decode_ms = wall_ms() - t_prefill;
    println!(
        "music_stateful depth={} pf={} prefix={} tokens={} prefill_ms={:.1} decode_ms={:.1} ms_per_tok={:.2} decode_rtf={:.3}",
        cfg.loop_depth, pf_chunk, prefix_len, cfg.tokens, t_prefill - t_start,
        decode_ms, decode_ms / (cfg.tokens as f64), (decode_ms / 1000.0) / cfg.window_secs(),
    );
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

    #[test]
    fn generate_stateful_honors_cancellation_before_prefill_and_decode() {
        use std::sync::{atomic::{AtomicUsize, Ordering}, Arc};
        use voice_hal::plugin_abi::{AccelInfo, AccelRunParams, TensorIn, TensorOut};
        use voice_runtime::{AccelBackend, AccelBackendHealth, AccelTarget, CompiledSubgraph, LoadedModel, PerfHint};

        struct CancelSg {
            id: String,
            h: Arc<AccelBackendHealth>,
            info: AccelInfo,
            cancel_on_id: Option<String>,
            cancel: CancelToken,
            head_calls: Arc<AtomicUsize>,
            total_calls: Arc<AtomicUsize>,
        }
        impl CompiledSubgraph for CancelSg {
            fn subgraph_id(&self) -> &str { &self.id }
            fn backend_name(&self) -> &str { "mock" }
            fn info(&self) -> &AccelInfo { &self.info }
            fn health(&self) -> &Arc<AccelBackendHealth> { &self.h }
            fn run_raw(&self, _: &[TensorIn<'_>], outs: &mut [TensorOut<'_>], _: &AccelRunParams) -> Result<(), String> {
                for out in outs.iter_mut() {
                    out.data.fill(0.0);
                }
                Ok(())
            }
            fn run_guarded(
                &self,
                _stage: &str,
                _inputs: &[TensorIn<'_>],
                outs: &mut [TensorOut<'_>],
                _params: &AccelRunParams,
                cancel: &CancelToken,
            ) -> Result<(), TtsError> {
                if cancel.is_cancelled() {
                    return Err(TtsError::Cancelled);
                }
                self.total_calls.fetch_add(1, Ordering::Relaxed);
                if self.id == "head" {
                    self.head_calls.fetch_add(1, Ordering::Relaxed);
                }
                for out in outs.iter_mut() {
                    out.data.fill(0.0);
                }
                // Intentionally return Ok(()) after cancelling so the caller's own
                // loop-entry `if cancel.is_cancelled()` guard is exercised directly.
                if self.cancel_on_id.as_deref() == Some(self.id.as_str()) {
                    self.cancel.cancel();
                }
                Ok(())
            }
        }
        struct CancelBackend {
            health: Arc<AccelBackendHealth>,
            cancel_on_id: Option<String>,
            cancel: CancelToken,
            head_calls: Arc<AtomicUsize>,
            total_calls: Arc<AtomicUsize>,
        }
        impl AccelBackend for CancelBackend {
            fn backend_id(&self) -> &str { "qnn" }
            fn target(&self) -> AccelTarget { AccelTarget::from_tag("qnn:v79").unwrap() }
            fn health(&self) -> &Arc<AccelBackendHealth> { &self.health }
            fn open_subgraph(&self, id: &str, _: &Path, _: [u8; 16], _: PerfHint) -> Result<Arc<dyn CompiledSubgraph>, TtsError> {
                let info = AccelInfo {
                    abi_version: 3, max_batch: 1, flags: 0,
                    backend_id: "qnn".into(), target_tag: "qnn:v79".into(), backend_name: "mock".into(),
                };
                Ok(Arc::new(CancelSg {
                    id: id.to_string(),
                    h: self.health.clone(),
                    info,
                    cancel_on_id: self.cancel_on_id.clone(),
                    cancel: self.cancel.clone(),
                    head_calls: self.head_calls.clone(),
                    total_calls: self.total_calls.clone(),
                }))
            }
        }

        let tmp = crate::TempTestDir::new("music_cancel");
        let data_dir = tmp.0.join("data");
        let out_dir = tmp.0.join("out");
        let bundle_dir = tmp.0.join("bundle");
        std::fs::create_dir_all(&data_dir).unwrap();
        std::fs::create_dir_all(&out_dir).unwrap();
        let zero_sha = "0".repeat(64);
        let cfg = AceConfig {
            target: "v79".into(), capacity: 8, frames: 4, prefill: 8, prompt_len: 2, lyrics_len: 2,
            dit_seq: 10, include_decoder: false, loop_depth: 1, dit_steps: 1, dit_cache: 0, tokens: 2,
            varlen: false, prompt_max: 0, lyrics_max: 0, text_budget: 0, dit_masked: false, front_split: false,
            flat_layout: false, model_fp: None, dspark: None, short_dit: None,
        };
        let cw = cfg.ctrl_width().unwrap();
        for id in shard_ids() {
            let dir = bundle_dir.join(id);
            std::fs::create_dir_all(&dir).unwrap();
            let audit = match *id {
                "write" => format!(r#"{{"source_sha256":"{zero_sha}","inputs":{{"x":[1,{LM_WIDTH}]}},"outputs":{{"y":[1,{LM_WIDTH}]}}}}"#),
                "head" => format!(r#"{{"source_sha256":"{zero_sha}","inputs":{{"x":[1,{LM_WIDTH}]}},"outputs":{{"y":[1,{LM_VOCAB}]}}}}"#),
                _ => format!(r#"{{"source_sha256":"{zero_sha}","inputs":{{"hidden_in":[1,{LM_WIDTH}],"ctrl_in":[1,{cw}],"gdn_in":[1,128],"k_in":[1,8,128],"v_in":[1,8,128]}},"outputs":{{"hidden_out":[1,{LM_WIDTH}]}}}}"#),
            };
            std::fs::write(dir.join("audit.json"), audit).unwrap();
        }
        save_f32(&data_dir.join("lm.prefix"), &vec![0.0f32; LM_WIDTH]).unwrap();
        save_f32(&data_dir.join("loop_initial"), &vec![0.0f32; cfg.capacity * LM_WIDTH]).unwrap();
        save_f32(&data_dir.join("loop_decay"), &vec![1.0f32; LM_WIDTH]).unwrap();
        std::fs::write(data_dir.join("music_emb"), vec![0u8; LM_WIDTH * 4]).unwrap();

        let exp = crate::ExpectedRecurrent { capacity: cfg.capacity, hidden: LM_WIDTH, ctrl_w: cw, prefill: cfg.prefill };
        let req = LmRequest {
            cfg: &cfg, data_dir: &data_dir, out_dir: &out_dir, seed: 42, replay_ids: None, sample_params: SampleParams::default(),
        };

        // 1. Pre-cancelled token exits before running any shard AND never truncates existing .ids.
        let sample_ids_path = out_dir.join("sample.ids");
        std::fs::write(&sample_ids_path, "KEEP_ME\n").unwrap();
        let pre_cancel = CancelToken::new();
        pre_cancel.cancel();
        let (head_pre, total_pre) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
        let be_pre = Arc::new(CancelBackend {
            health: Arc::new(AccelBackendHealth::new()), cancel_on_id: None, cancel: pre_cancel.clone(),
            head_calls: head_pre.clone(), total_calls: total_pre.clone(),
        });
        let flash_pre = Flash::from_backend(be_pre, &bundle_dir, shard_ids(), PerfHint::Sustained, Some(exp), false, None, None).unwrap();
        flash_pre.activate_npu().unwrap();
        assert_eq!(generate_stateful(&flash_pre, &req, &pre_cancel).unwrap_err(), TtsError::Cancelled);
        assert_eq!(total_pre.load(Ordering::Relaxed), 0);
        assert_eq!(std::fs::read_to_string(&sample_ids_path).unwrap(), "KEEP_ME\n");

        // 2. Cancelled at the end of prefill ("music5") exits at the top of the token loop before "head".
        let mid_cancel = CancelToken::new();
        let (head_mid, total_mid) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
        let be_mid = Arc::new(CancelBackend {
            health: Arc::new(AccelBackendHealth::new()), cancel_on_id: Some("music5".into()), cancel: mid_cancel.clone(),
            head_calls: head_mid.clone(), total_calls: total_mid.clone(),
        });
        let flash_mid = Flash::from_backend(be_mid, &bundle_dir, shard_ids(), PerfHint::Sustained, Some(exp), false, None, None).unwrap();
        flash_mid.activate_npu().unwrap();
        assert_eq!(generate_stateful(&flash_mid, &req, &mid_cancel).unwrap_err(), TtsError::Cancelled);
        // loop_depth=1 prefill executes music0, music1, write, music2, music3, music4, music5 (7 calls).
        assert_eq!(total_mid.load(Ordering::Relaxed), 7);
        assert_eq!(head_mid.load(Ordering::Relaxed), 0);

        // 3. Cancelled during step-0 "head" stops cleanly before any step-1 "head" inference.
        let step0_req = LmRequest {
            sample_params: SampleParams { temperature: 0.0, ..Default::default() },
            ..req
        };
        let step0_cancel = CancelToken::new();
        let (head_s0, total_s0) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
        let be_s0 = Arc::new(CancelBackend {
            health: Arc::new(AccelBackendHealth::new()), cancel_on_id: Some("head".into()), cancel: step0_cancel.clone(),
            head_calls: head_s0.clone(), total_calls: total_s0.clone(),
        });
        let flash_s0 = Flash::from_backend(be_s0, &bundle_dir, shard_ids(), PerfHint::Sustained, Some(exp), false, None, None).unwrap();
        flash_s0.activate_npu().unwrap();
        assert_eq!(generate_stateful(&flash_s0, &step0_req, &step0_cancel).unwrap_err(), TtsError::Cancelled);
        assert_eq!(head_s0.load(Ordering::Relaxed), 1);
    }
}
