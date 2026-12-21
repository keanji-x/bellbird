//! Lossless DSpark speculative decoding helpers for ACE Music Flash.
//!
//! Matches `tools/ace-flash/npu/export_dspark.py` (`mlx-dspark==0.21.3` semantics:
//! raw draft block embeddings without `hidden_norm`, full bidirectional block
//! attention, `ACMK0001` FP16 Markov head) and `cache_graph.py` / `tower.py`
//! WY Gated DeltaNet + causal conv1d rollback trace layout.

use std::path::Path;

use voice_contract::{CancelToken, TtsError};
use voice_hal::quant::f16_to_f32;

use crate::{config::dspark_ctrl_width, invalid, music::SampleParams};

pub const MARKOV_MAGIC: &[u8; 8] = b"ACMK0001";
pub const MARKOV_HEADER_BYTES: usize = 16;
pub const DSPARK_BLOCK_SIZE: usize = 8;
pub const DSPARK_ROPE_HALF: usize = 128;
pub const DSPARK_HEAD_DIM: usize = 256;
pub const DSPARK_GDN_LAYERS_PER_SHARD: usize = 3;
pub const DSPARK_GDN_HEADS: usize = 16;
pub const DSPARK_GDN_HEAD_DIM: usize = 128;
pub const DSPARK_CONV_KERN_TAPS: usize = 3;
pub const DSPARK_CONV_WIDTH: usize = 6144;
pub const DSPARK_CONV_ROWS_PER_LAYER: usize = DSPARK_CONV_KERN_TAPS * (DSPARK_CONV_WIDTH / DSPARK_GDN_HEAD_DIM);
pub const DSPARK_GDN_STATE_ROWS_PER_LAYER: usize = DSPARK_GDN_HEADS * DSPARK_GDN_HEAD_DIM;
pub const DSPARK_GDN_ROWS_PER_LAYER: usize = DSPARK_CONV_ROWS_PER_LAYER + DSPARK_GDN_STATE_ROWS_PER_LAYER;
pub const DSPARK_GDN_ROWS_PER_SHARD: usize = DSPARK_GDN_LAYERS_PER_SHARD * DSPARK_GDN_ROWS_PER_LAYER;
pub const DSPARK_TRACE_CONV_ROWS: usize = DSPARK_BLOCK_SIZE * (DSPARK_CONV_WIDTH / DSPARK_GDN_HEAD_DIM);
pub const DSPARK_TRACE_ROWS_PER_LAYER: usize =
    DSPARK_TRACE_CONV_ROWS + DSPARK_GDN_HEADS * DSPARK_BLOCK_SIZE * 2 + 1 + DSPARK_BLOCK_SIZE;
pub const DSPARK_TRACE_ROWS_PER_SHARD: usize = DSPARK_GDN_LAYERS_PER_SHARD * DSPARK_TRACE_ROWS_PER_LAYER;

/// Low-rank FP16 bigram Markov head (`ACMK0001`: `logits += w2 @ w1[prev_token]`).
#[derive(Debug, Clone)]
pub struct MarkovHead {
    vocab: usize,
    dim: usize,
    w1_f16: Vec<u16>,
    w2_f16: Vec<u16>,
}

#[inline]
fn is_f16_finite(bits: u16) -> bool {
    (bits & 0x7C00) != 0x7C00
}

impl MarkovHead {
    /// Parse and validate an `ACMK0001` binary buffer (exact byte length, finite FP16 values).
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, TtsError> {
        if bytes.len() < MARKOV_HEADER_BYTES || &bytes[..8] != MARKOV_MAGIC {
            return Err(invalid("invalid ACMK0001 Markov header or magic"));
        }
        let vocab = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
        let dim = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        if vocab == 0 || dim == 0 {
            return Err(invalid("Markov vocab and dim must be > 0"));
        }
        let table_elems = vocab.checked_mul(dim).ok_or_else(|| invalid("Markov size overflow"))?;
        let table_bytes = table_elems.checked_mul(2).ok_or_else(|| invalid("Markov byte overflow"))?;
        let expected = MARKOV_HEADER_BYTES
            .checked_add(table_bytes.checked_mul(2).ok_or_else(|| invalid("Markov total overflow"))?)
            .ok_or_else(|| invalid("Markov total overflow"))?;
        if bytes.len() != expected {
            return Err(invalid(format!("Markov byte len {} != expected {expected}", bytes.len())));
        }
        let parse_table = |slice: &[u8]| -> Result<Vec<u16>, TtsError> {
            let mut out = Vec::with_capacity(table_elems);
            for &pair in slice.as_chunks::<2>().0 {
                let h = u16::from_le_bytes(pair);
                if !is_f16_finite(h) {
                    return Err(invalid("non-finite FP16 weight in Markov table"));
                }
                out.push(h);
            }
            Ok(out)
        };
        let w1_f16 = parse_table(&bytes[MARKOV_HEADER_BYTES..MARKOV_HEADER_BYTES + table_bytes])?;
        let w2_f16 = parse_table(&bytes[MARKOV_HEADER_BYTES + table_bytes..expected])?;
        Ok(Self { vocab, dim, w1_f16, w2_f16 })
    }

    /// Load and validate a `dspark_markov.bin` file from disk.
    pub fn from_file(path: &Path) -> Result<Self, TtsError> {
        let bytes = std::fs::read(path).map_err(|e| invalid(format!("read {}: {e}", path.display())))?;
        Self::from_bytes(&bytes)
    }

    pub fn vocab(&self) -> usize { self.vocab }
    pub fn dim(&self) -> usize { self.dim }

    /// Add `dot(w1[prev_token], w2[v])` into `out[v]` for all `v in 0..vocab`.
    pub fn add_bias(&self, prev_token: usize, out: &mut [f32]) -> Result<(), TtsError> {
        if prev_token >= self.vocab || out.len() != self.vocab {
            return Err(invalid(format!(
                "Markov add_bias mismatch: prev_token={prev_token}, out_len={}, vocab={}",
                out.len(), self.vocab
            )));
        }
        let w1_row = &self.w1_f16[prev_token * self.dim..(prev_token + 1) * self.dim];
        let w1_f32: Vec<f32> = w1_row.iter().map(|&h| f16_to_f32(h)).collect();
        for (dst, w2_row) in out.iter_mut().zip(self.w2_f16.chunks_exact(self.dim)) {
            let mut acc = 0.0f32;
            for (&a, &b) in w1_f32.iter().zip(w2_row.iter()) {
                acc += a * f16_to_f32(b);
            }
            *dst += acc;
        }
        Ok(())
    }
}

/// Compute DSpark RoPE `(cos, sin)` tables (`[n, 128]` each, `theta = 1e7`) matching `export_dspark.py`.
pub fn dspark_rope_factors(start: usize, n: usize) -> (Vec<f32>, Vec<f32>) {
    let mut cos = vec![0.0f32; n * DSPARK_ROPE_HALF];
    let mut sin = vec![0.0f32; n * DSPARK_ROPE_HALF];
    for row in 0..n {
        let pos = (start + row) as f64;
        for j in 0..DSPARK_ROPE_HALF {
            let inv = 1e7_f64.powf(-((2 * j) as f64) / (DSPARK_HEAD_DIM as f64));
            let ang = pos * inv;
            cos[row * DSPARK_ROPE_HALF + j] = ang.cos() as f32;
            sin[row * DSPARK_ROPE_HALF + j] = ang.sin() as f32;
        }
    }
    (cos, sin)
}

/// Build `[n, ctrl_w]` FP32 control matrix for `dspark_draft` (full bidirectional block attention).
pub fn dspark_draft_ctrl(ctx: usize, capacity: usize, n: usize) -> Result<Vec<f32>, TtsError> {
    if ctx > capacity {
        return Err(invalid(format!("dspark ctx ({ctx}) > capacity ({capacity})")));
    }
    let ctrl_w = dspark_ctrl_width(capacity, n)?;
    let total = n.checked_mul(ctrl_w).ok_or_else(|| invalid("dspark_draft_ctrl overflow"))?;
    let mut out = vec![0.0f32; total];
    let (cos, sin) = dspark_rope_factors(ctx, n);
    for r in 0..n {
        let row = &mut out[r * ctrl_w..(r + 1) * ctrl_w];
        row[..DSPARK_ROPE_HALF].copy_from_slice(&cos[r * DSPARK_ROPE_HALF..(r + 1) * DSPARK_ROPE_HALF]);
        row[DSPARK_ROPE_HALF..DSPARK_HEAD_DIM].copy_from_slice(&sin[r * DSPARK_ROPE_HALF..(r + 1) * DSPARK_ROPE_HALF]);
        // Slots [0..ctx) and [capacity..capacity+n) remain 0.0 (unmasked full bidirectional block).
        if ctx < capacity {
            row[DSPARK_HEAD_DIM + ctx..DSPARK_HEAD_DIM + capacity].fill(-10000.0);
        }
    }
    Ok(out)
}

/// Build `[n, 256]` FP32 `[cos, sin]` input rows for `dspark_append`.
pub fn dspark_append_rope(start: usize, n: usize) -> Result<Vec<f32>, TtsError> {
    let total = n.checked_mul(DSPARK_HEAD_DIM).ok_or_else(|| invalid("dspark_append_rope overflow"))?;
    let (cos, sin) = dspark_rope_factors(start, n);
    let mut out = vec![0.0f32; total];
    for r in 0..n {
        let row = &mut out[r * DSPARK_HEAD_DIM..(r + 1) * DSPARK_HEAD_DIM];
        row[..DSPARK_ROPE_HALF].copy_from_slice(&cos[r * DSPARK_ROPE_HALF..(r + 1) * DSPARK_ROPE_HALF]);
        row[DSPARK_ROPE_HALF..].copy_from_slice(&sin[r * DSPARK_ROPE_HALF..(r + 1) * DSPARK_ROPE_HALF]);
    }
    Ok(out)
}

/// Exact CPU WY Gated DeltaNet + causal conv1d rollback from a `.v8` `gdn_trace`.
///
/// Matches `cache_graph.py` / `tower.py`:
///   - `prev_gdn` / `out_gdn`: `[gdn_layers * (3 * conv_cols + heads * d * d)]`
///   - `gdn_trace`: `[gdn_layers * (8 * conv_cols + 2 * heads * 8 * d + heads * 8 + heads * 64)]`
///   - For accepted prefix length `m` in `1..=DSPARK_BLOCK_SIZE`:
///     - `new_conv[r] = prev_conv[m + r]` if `m + r < 3` else `p8[m + r - 3]`
///     - `S(m) = S(0) * d[h, m-1] + sum_{t=0}^{m-1} (k[h, t]^T * w[h, m-1, t]) * u[h, t]`
pub fn rollback_gdn_state(
    prev_gdn: &[f32],
    gdn_trace: &[f32],
    accepted_m: usize,
    gdn_layers: usize,
    out_gdn: &mut [f32],
) -> Result<(), TtsError> {
    if !(1..=DSPARK_BLOCK_SIZE).contains(&accepted_m) || gdn_layers == 0 {
        return Err(invalid(format!("invalid rollback args: m={accepted_m}, layers={gdn_layers}")));
    }
    const H: usize = DSPARK_GDN_HEADS;
    const D: usize = DSPARK_GDN_HEAD_DIM;
    const B: usize = DSPARK_BLOCK_SIZE;
    const C: usize = DSPARK_CONV_WIDTH;
    const CONV_ELEMS: usize = DSPARK_CONV_KERN_TAPS * C;
    const STATE_ELEMS: usize = H * D * D;
    const GDN_LAYER_ELEMS: usize = CONV_ELEMS + STATE_ELEMS;
    const P8_ELEMS: usize = B * C;
    const K_ELEMS: usize = H * B * D;
    const U_ELEMS: usize = H * B * D;
    const D_ELEMS: usize = H * B;
    const W_ELEMS: usize = H * B * B;
    const TRACE_LAYER_ELEMS: usize = P8_ELEMS + K_ELEMS + U_ELEMS + D_ELEMS + W_ELEMS;

    let exp_gdn = gdn_layers.checked_mul(GDN_LAYER_ELEMS).ok_or_else(|| invalid("gdn size overflow"))?;
    let exp_tr = gdn_layers.checked_mul(TRACE_LAYER_ELEMS).ok_or_else(|| invalid("trace size overflow"))?;
    if prev_gdn.len() != exp_gdn || out_gdn.len() != exp_gdn || gdn_trace.len() != exp_tr {
        return Err(invalid(format!(
            "rollback buffer mismatch: gdn={}/{} (exp {exp_gdn}), trace={} (exp {exp_tr})",
            prev_gdn.len(), out_gdn.len(), gdn_trace.len()
        )));
    }
    let p_idx = accepted_m - 1;
    let mut kw = vec![0.0f32; B * D];
    for layer in 0..gdn_layers {
        let g_base = layer * GDN_LAYER_ELEMS;
        let t_base = layer * TRACE_LAYER_ELEMS;
        let prev_conv = &prev_gdn[g_base..g_base + CONV_ELEMS];
        let prev_state = &prev_gdn[g_base + CONV_ELEMS..g_base + GDN_LAYER_ELEMS];
        let (out_conv, out_state) = out_gdn[g_base..g_base + GDN_LAYER_ELEMS].split_at_mut(CONV_ELEMS);

        let p8 = &gdn_trace[t_base..t_base + P8_ELEMS];
        let k_t = &gdn_trace[t_base + P8_ELEMS..t_base + P8_ELEMS + K_ELEMS];
        let u_t = &gdn_trace[t_base + P8_ELEMS + K_ELEMS..t_base + P8_ELEMS + K_ELEMS + U_ELEMS];
        let d_t = &gdn_trace[t_base + P8_ELEMS + K_ELEMS + U_ELEMS..t_base + P8_ELEMS + K_ELEMS + U_ELEMS + D_ELEMS];
        let w_t = &gdn_trace[t_base + P8_ELEMS + K_ELEMS + U_ELEMS + D_ELEMS..t_base + TRACE_LAYER_ELEMS];

        for r in 0..DSPARK_CONV_KERN_TAPS {
            let src_idx = accepted_m + r;
            let src = if src_idx < DSPARK_CONV_KERN_TAPS {
                &prev_conv[src_idx * C..(src_idx + 1) * C]
            } else {
                let p_row = src_idx - DSPARK_CONV_KERN_TAPS;
                &p8[p_row * C..(p_row + 1) * C]
            };
            out_conv[r * C..(r + 1) * C].copy_from_slice(src);
        }

        for h in 0..H {
            let damp = d_t[h * B + p_idx];
            let w_row = &w_t[h * B * B + p_idx * B..h * B * B + p_idx * B + accepted_m];
            let kh_base = h * B * D;
            for (t, &wt) in w_row.iter().enumerate() {
                let k_row = &k_t[kh_base + t * D..kh_base + (t + 1) * D];
                for i in 0..D {
                    kw[t * D + i] = k_row[i] * wt;
                }
            }
            let s_off = h * D * D;
            for i in 0..D {
                let src_row = &prev_state[s_off + i * D..s_off + (i + 1) * D];
                let dst_row = &mut out_state[s_off + i * D..s_off + (i + 1) * D];
                for j in 0..D {
                    dst_row[j] = src_row[j] * damp;
                }
                for t in 0..accepted_m {
                    let kw_ti = kw[t * D + i];
                    let u_row = &u_t[kh_base + t * D..kh_base + (t + 1) * D];
                    for j in 0..D {
                        dst_row[j] += kw_ti * u_row[j];
                    }
                }
            }
        }
    }
    Ok(())
}

/// Output from a target LM `.v8` verify pass.
#[derive(Debug, Clone)]
pub struct VerifyOutput {
    pub logits: Vec<f32>,
    pub eos_logits: Vec<(f32, f32)>,
    pub taps: Vec<f32>,
    pub gdn_outs: Vec<Vec<f32>>,
    pub gdn_traces: Vec<Vec<f32>>,
}

/// Telemetry counters returned by [`generate_dspark_in_memory`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DsparkStats {
    pub rounds: usize,
    pub drafted: usize,
    pub accepted: usize,
    pub rollbacks: usize,
}

/// Generated tokens plus speculative decoding stats.
#[derive(Debug, Clone)]
pub struct DsparkResult {
    pub tokens: Vec<usize>,
    pub stats: DsparkStats,
}

/// Abstract backend for lossless DSpark speculative decoding (real NPU or deterministic fake).
pub trait DsparkBackend {
    fn block_size(&self) -> usize;
    fn vocab_size(&self) -> usize;
    fn capacity(&self) -> usize;
    fn gdn_layers_per_shard(&self) -> usize;
    fn num_visits(&self) -> usize;
    fn draft_logits(&mut self, pos: usize, anchor_tok: usize, cancel: &CancelToken) -> Result<Vec<f32>, TtsError>;
    fn verify_block(
        &mut self,
        pos: usize,
        tokens: &[usize],
        gdn_overrides: &[Option<&[f32]>],
        cancel: &CancelToken,
    ) -> Result<VerifyOutput, TtsError>;
    fn append_kv(&mut self, pos: usize, taps: &[f32], m: usize, cancel: &CancelToken) -> Result<(), TtsError>;
}

#[inline]
fn next_uniform(seed: &mut u64) -> f32 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    (*seed >> 40) as f32 / 16_777_216.0
}

fn apply_rep_penalty(scores: &mut [f32], history: &[usize], params: &SampleParams) {
    let pen = params.rep_penalty.max(1e-6);
    for &i in history.iter().rev().take(params.rep_window) {
        if let Some(v) = scores.get_mut(i) {
            *v = if *v < 0.0 { *v * pen } else { *v / pen };
        }
    }
}

/// Compute normalized sampling probabilities matching `music::choose` exactly.
pub fn sampling_probs(mut scores: Vec<f32>, history: &[usize], params: &SampleParams) -> Vec<f32> {
    if scores.is_empty() {
        return Vec::new();
    }
    apply_rep_penalty(&mut scores, history, params);
    let mut probs = vec![0.0f32; scores.len()];
    if params.temperature <= 0.0 {
        let best = scores.iter().enumerate()
            .max_by(|(i, a), (j, b)| a.total_cmp(b).then(j.cmp(i)))
            .map(|(i, _)| i).unwrap_or(0);
        probs[best] = 1.0;
        return probs;
    }
    let k = params.top_k.clamp(1, scores.len());
    let mut order: Vec<usize> = (0..scores.len()).collect();
    if k < order.len() {
        order.select_nth_unstable_by(k, |&i, &j| scores[j].total_cmp(&scores[i]).then(i.cmp(&j)));
        order.truncate(k);
    }
    order.sort_unstable_by(|&i, &j| scores[j].total_cmp(&scores[i]).then(i.cmp(&j)));
    let (max, mut total, mut sum) = (scores[order[0]], 0.0f32, 0.0f32);
    for &i in &order {
        scores[i] = ((scores[i] - max) / params.temperature).exp();
        total += scores[i];
    }
    let mut cutoff = 0usize;
    for (idx, &i) in order.iter().enumerate() {
        sum += scores[i];
        cutoff = idx + 1;
        if sum >= total * params.top_p {
            break;
        }
    }
    let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
    for &i in &order[..cutoff] {
        probs[i] = scores[i] * inv;
    }
    probs
}

fn sample_from_probs(probs: &[f32], seed: &mut u64) -> usize {
    let mut draw = next_uniform(seed);
    let mut fallback = 0usize;
    for (i, &p) in probs.iter().enumerate() {
        if p > 0.0 {
            fallback = i;
            draw -= p;
            if draw < 0.0 {
                return i;
            }
        }
    }
    fallback
}

fn sample_residual(p: &[f32], q: &[f32], seed: &mut u64) -> usize {
    let mut sum = 0.0f32;
    let mut res = Vec::with_capacity(p.len());
    for (i, &pv) in p.iter().enumerate() {
        let qv = q.get(i).copied().unwrap_or(0.0);
        let d = (pv - qv).max(0.0);
        res.push(d);
        sum += d;
    }
    if sum <= 0.0 {
        return sample_from_probs(p, seed);
    }
    let mut draw = next_uniform(seed) * sum;
    let mut fallback = 0usize;
    for (i, &d) in res.iter().enumerate() {
        if d > 0.0 {
            fallback = i;
            draw -= d;
            if draw < 0.0 {
                return i;
            }
        }
    }
    fallback
}

fn target_row_with_eos(base: &[f32], step: usize, eos_l: f32, im_l: f32) -> Result<Vec<f32>, TtsError> {
    if !eos_l.is_finite() || !im_l.is_finite() {
        return Err(invalid("non-finite CPU EOS/im_end logit"));
    }
    let mut row = Vec::with_capacity(base.len() + 2);
    row.extend_from_slice(base);
    if step < 2 {
        row.push(f32::NEG_INFINITY);
        row.push(f32::NEG_INFINITY);
    } else {
        row.push(eos_l);
        row.push(im_l);
    }
    Ok(row)
}

/// Run lossless DSpark speculative decoding for `depth=1` or `depth=2` targets.
///
/// Caller runs prefill, samples `first_token` (anchor at `prefix_len`), captures each
/// target visit's post-prefill GDN state into `initial_gdn`, and appends prefix taps
/// to the drafter KV cache before invoking this loop.
#[allow(clippy::too_many_arguments)]
pub fn generate_dspark_in_memory(
    backend: &mut dyn DsparkBackend,
    markov: &MarkovHead,
    prefix_len: usize,
    first_token: usize,
    mut prev_gdn: Vec<Vec<f32>>,
    max_tokens: usize,
    seed: u64,
    params: SampleParams,
    mut on_progress: Option<&mut dyn FnMut(usize, usize)>,
    cancel: &CancelToken,
) -> Result<DsparkResult, TtsError> {
    params.validate()?;
    let b = backend.block_size();
    let v = backend.vocab_size();
    let cap = backend.capacity();
    let n_visits = backend.num_visits();
    if b < 2 || v == 0 || markov.vocab() != v || prefix_len == 0 || max_tokens == 0 || first_token >= v {
        return Err(invalid("invalid DSpark generation dimensions or first_token"));
    }
    if prefix_len.checked_add(b).is_none_or(|t| t > cap) {
        return Err(invalid("prefix_len + block_size exceeds capacity"));
    }
    if prev_gdn.len() != n_visits || n_visits == 0 {
        return Err(invalid(format!("expected {n_visits} initial GDN states, got {}", prev_gdn.len())));
    }

    let mut history = Vec::with_capacity(max_tokens);
    history.push(first_token);
    if let Some(cb) = on_progress.as_deref_mut() {
        cb(history.len(), max_tokens);
    }
    let mut stats = DsparkStats::default();
    let mut rng = seed;
    let mut has_override = false;
    let mut gdn_scratch: Vec<Vec<f32>> = prev_gdn.iter().map(|s| vec![0.0f32; s.len()]).collect();
    let gdn_layers = backend.gdn_layers_per_shard();

    while history.len() < max_tokens {
        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }
        let pos = prefix_len + history.len() - 1;
        if pos + b > cap {
            break;
        }
        let anchor = *history.last().unwrap();
        let draft_base = backend.draft_logits(pos, anchor, cancel)?;
        if draft_base.len() != b * v {
            return Err(invalid(format!("draft_logits len {} != {}", draft_base.len(), b * v)));
        }

        // Sequential draft with Markov bias matching mlx-dspark==0.21.3.
        let mut block_toks = Vec::with_capacity(b);
        block_toks.push(anchor);
        let mut draft_hist = history.clone();
        let mut draft_probs = Vec::with_capacity(b - 1);
        for j in 1..b {
            let prev_tok = block_toks[j - 1];
            let mut row = draft_base[j * v..(j + 1) * v].to_vec();
            markov.add_bias(prev_tok, &mut row)?;
            let q = sampling_probs(row, &draft_hist, &params);
            let tok = sample_from_probs(&q, &mut rng);
            block_toks.push(tok);
            draft_hist.push(tok);
            draft_probs.push(q);
        }

        // Target verify over [anchor, d_0, ..., d_{b-2}].
        let overrides: Vec<Option<&[f32]>> = if has_override {
            prev_gdn.iter().map(|s| Some(s.as_slice())).collect()
        } else {
            vec![None; n_visits]
        };
        let verify = backend.verify_block(pos, &block_toks, &overrides, cancel)?;
        if verify.logits.len() != b * v
            || verify.eos_logits.len() != b
            || verify.gdn_outs.len() != n_visits
            || verify.gdn_outs.iter().zip(&prev_gdn).any(|(o, p)| o.len() != p.len())
            || verify.gdn_traces.len() != n_visits
            || verify.taps.is_empty()
            || !verify.taps.len().is_multiple_of(b)
        {
            return Err(invalid("verify_block returned malformed tensor dimensions"));
        }
        let taps_dim = verify.taps.len() / b;
        stats.rounds += 1;
        stats.drafted += b - 1;

        // Exact lossless greedy equivalence / stochastic rejection sampling.
        let mut m = 0usize;
        let mut stopped = false;
        let mut rejected_or_bonus = false;
        for slot in 0..b {
            if history.len() >= max_tokens {
                break;
            }
            let step = history.len();
            let (eos_l, im_l) = verify.eos_logits[slot];
            let t_row = target_row_with_eos(&verify.logits[slot * v..(slot + 1) * v], step, eos_l, im_l)?;
            let p = sampling_probs(t_row, &history, &params);
            if slot + 1 < b {
                let d_tok = block_toks[slot + 1];
                let q = &draft_probs[slot];
                let accept = if params.temperature <= 0.0 {
                    p.get(d_tok).copied().unwrap_or(0.0) >= 1.0 && p[v] == 0.0 && p[v + 1] == 0.0
                } else {
                    let qx = q.get(d_tok).copied().unwrap_or(0.0);
                    qx > 0.0 && next_uniform(&mut rng) < (p[d_tok] / qx).min(1.0)
                };
                m = slot + 1;
                if accept {
                    history.push(d_tok);
                    stats.accepted += 1;
                    if let Some(cb) = on_progress.as_deref_mut() {
                        cb(history.len(), max_tokens);
                    }
                    continue;
                }
                let repl = if params.temperature <= 0.0 {
                    sample_from_probs(&p, &mut rng)
                } else {
                    sample_residual(&p, q, &mut rng)
                };
                rejected_or_bonus = true;
                if repl >= v {
                    stopped = true;
                } else {
                    history.push(repl);
                    if let Some(cb) = on_progress.as_deref_mut() {
                        cb(history.len(), max_tokens);
                    }
                }
                break;
            } else {
                // All b-1 drafts accepted: commit all b rows and emit bonus token.
                m = b;
                rejected_or_bonus = true;
                let bonus = sample_from_probs(&p, &mut rng);
                if bonus >= v {
                    stopped = true;
                } else {
                    history.push(bonus);
                    if let Some(cb) = on_progress.as_deref_mut() {
                        cb(history.len(), max_tokens);
                    }
                }
            }
        }
        debug_assert!(m >= 1 && (rejected_or_bonus || history.len() >= max_tokens));
        if m == b {
            for vi in 0..n_visits {
                prev_gdn[vi].copy_from_slice(&verify.gdn_outs[vi]);
            }
            has_override = false;
        } else {
            for vi in 0..n_visits {
                rollback_gdn_state(&prev_gdn[vi], &verify.gdn_traces[vi], m, gdn_layers, &mut gdn_scratch[vi])?;
                std::mem::swap(&mut prev_gdn[vi], &mut gdn_scratch[vi]);
            }
            has_override = true;
            stats.rollbacks += 1;
        }
        backend.append_kv(pos, &verify.taps[..m * taps_dim], m, cancel)?;
        if stopped {
            break;
        }
    }
    Ok(DsparkResult { tokens: history, stats })
}

#[cfg(test)]
mod tests {
    use super::*;
    use voice_hal::quant::f16_from_f32_finite;

    fn make_markov_bytes(w1: &[f32], w2: &[f32], vocab: usize, dim: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(16 + 4 * vocab * dim);
        out.extend_from_slice(MARKOV_MAGIC);
        out.extend_from_slice(&(vocab as u32).to_le_bytes());
        out.extend_from_slice(&(dim as u32).to_le_bytes());
        for &x in w1.iter().chain(w2.iter()) {
            out.extend_from_slice(&f16_from_f32_finite(x).to_le_bytes());
        }
        out
    }

    #[test]
    fn markov_head_parse_validate_and_bias_math() {
        let (vocab, dim) = (4, 2);
        let w1 = vec![1.0, 2.0, -1.0, 0.5, 0.0, 1.0, 2.0, -2.0];
        let w2 = vec![1.0, 0.0, 0.0, 1.0, 2.0, -1.0, -0.5, 1.5];
        let bytes = make_markov_bytes(&w1, &w2, vocab, dim);
        let mh = MarkovHead::from_bytes(&bytes).unwrap();
        assert_eq!((mh.vocab(), mh.dim()), (4, 2));
        let mut out = vec![10.0f32; vocab];
        mh.add_bias(0, &mut out).unwrap(); // w1[0] = [1, 2]
        assert_eq!(out, vec![11.0, 12.0, 10.0, 12.5]);
        assert!(mh.add_bias(4, &mut out).is_err());

        // Reject bad magic, truncated buffer, and NaN/Inf FP16 weight.
        let mut bad_magic = bytes.clone();
        bad_magic[0] = b'X';
        assert!(MarkovHead::from_bytes(&bad_magic).is_err());
        assert!(MarkovHead::from_bytes(&bytes[..bytes.len() - 1]).is_err());
        let mut bad_nan = bytes;
        bad_nan[16] = 0x00;
        bad_nan[17] = 0x7C; // +Inf
        assert!(MarkovHead::from_bytes(&bad_nan).is_err());
    }

    #[test]
    fn rope_and_draft_ctrl_match_export_dspark() {
        let (cap, ctx, n) = (1104, 317, 8);
        let ctrl = dspark_draft_ctrl(ctx, cap, n).unwrap();
        let cw = 1408;
        assert_eq!(ctrl.len(), n * cw);
        for r in 0..n {
            let row = &ctrl[r * cw..(r + 1) * cw];
            for j in 0..DSPARK_ROPE_HALF {
                assert!((row[j] * row[j] + row[DSPARK_ROPE_HALF + j] * row[DSPARK_ROPE_HALF + j] - 1.0).abs() < 1e-5);
            }
            assert!(row[256..256 + ctx].iter().all(|&v| v == 0.0));
            assert!(row[256 + ctx..256 + cap].iter().all(|&v| v == -10000.0));
            assert!(row[256 + cap..256 + cap + n].iter().all(|&v| v == 0.0));
        }
        assert!(dspark_draft_ctrl(cap + 1, cap, n).is_err());
        let rope = dspark_append_rope(10, 4).unwrap();
        assert_eq!(rope.len(), 4 * DSPARK_HEAD_DIM);
    }

    #[test]
    fn rollback_gdn_state_matches_sequential_reference() {
        const H: usize = DSPARK_GDN_HEADS;
        const D: usize = DSPARK_GDN_HEAD_DIM;
        const B: usize = DSPARK_BLOCK_SIZE;
        const C: usize = DSPARK_CONV_WIDTH;
        const CONV_E: usize = DSPARK_CONV_KERN_TAPS * C;
        const STATE_E: usize = H * D * D;
        const G_E: usize = CONV_E + STATE_E;
        const T_E: usize = B * C + H * B * D * 2 + H * B + H * B * B;

        let mut seed = 0x1234_5678u64;
        let mut rnd = |scale: f32| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (((seed >> 40) as f32 / 16_777_216.0) - 0.5) * scale
        };
        let prev_gdn: Vec<f32> = (0..G_E).map(|_| rnd(0.2)).collect();
        let p8: Vec<f32> = (0..B * C).map(|_| rnd(0.5)).collect();
        let k: Vec<f32> = (0..H * B * D).map(|_| rnd(0.2)).collect();
        let u: Vec<f32> = (0..H * B * D).map(|_| rnd(0.2)).collect();
        let mut d = vec![0.0f32; H * B];
        let mut w = vec![0.0f32; H * B * B];
        let mut b_vec = vec![0.0f32; H * B];
        let mut v_vec = vec![0.0f32; H * B * D];
        let mut rates = vec![0.0f32; H * B];
        for h in 0..H {
            for t in 0..B {
                rates[h * B + t] = -0.05 - 0.02 * (t as f32);
                b_vec[h * B + t] = 0.3 + 0.05 * ((t % 3) as f32);
                let cum: f32 = rates[h * B..=h * B + t].iter().sum();
                d[h * B + t] = cum.exp();
                for s in 0..=t {
                    let gap: f32 = rates[h * B + s + 1..=h * B + t].iter().sum();
                    w[h * B * B + t * B + s] = gap.exp();
                }
            }
        }
        // Build exact u (WY updates) by solving sequential step-by-step recurrence S(t) and recovering u_t.
        let mut u_exact = u.clone();
        let mut seq_states = Vec::with_capacity(B);
        let mut cur_s = prev_gdn[CONV_E..].to_vec();
        for t in 0..B {
            for h in 0..H {
                let dec = rates[h * B + t].exp();
                let bt = b_vec[h * B + t];
                let s_off = h * D * D;
                let kt = &k[(h * B + t) * D..(h * B + t + 1) * D];
                for j in 0..D {
                    let mut proj = 0.0f32;
                    for i in 0..D {
                        cur_s[s_off + i * D + j] *= dec;
                        proj += kt[i] * cur_s[s_off + i * D + j];
                    }
                    let vt = rnd(0.2);
                    v_vec[(h * B + t) * D + j] = vt;
                    let diff = bt * (vt - proj);
                    u_exact[(h * B + t) * D + j] = diff;
                    for i in 0..D {
                        cur_s[s_off + i * D + j] += kt[i] * diff;
                    }
                }
            }
            seq_states.push(cur_s.clone());
        }
        let mut trace = Vec::with_capacity(T_E);
        trace.extend_from_slice(&p8);
        trace.extend_from_slice(&k);
        trace.extend_from_slice(&u_exact);
        trace.extend_from_slice(&d);
        trace.extend_from_slice(&w);
        let mut out = vec![0.0f32; G_E];
        for m in 1..=B {
            rollback_gdn_state(&prev_gdn, &trace, m, 1, &mut out).unwrap();
            // Conv window check.
            for r in 0..DSPARK_CONV_KERN_TAPS {
                let expected = if m + r < DSPARK_CONV_KERN_TAPS {
                    &prev_gdn[(m + r) * C..(m + r + 1) * C]
                } else {
                    let pr = m + r - DSPARK_CONV_KERN_TAPS;
                    &p8[pr * C..(pr + 1) * C]
                };
                assert_eq!(&out[r * C..(r + 1) * C], expected);
            }
            // GDN recurrent state matches exact sequential execution S(m).
            let max_err = out[CONV_E..].iter().zip(seq_states[m - 1].iter())
                .map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_err < 1e-5, "m={m} max_err={max_err}");
        }
        assert!(rollback_gdn_state(&prev_gdn, &trace, 0, 1, &mut out).is_err());
        assert!(rollback_gdn_state(&prev_gdn, &trace, 9, 1, &mut out).is_err());
    }

    struct FakeDspark {
        b: usize,
        v: usize,
        cap: usize,
        visits: usize,
        target_seq: Vec<usize>,
        draft_seq: Vec<usize>,
        prefix_len: usize,
        eos_at_step: Option<usize>,
        cancel_after_round: Option<usize>,
        cancel: CancelToken,
        rounds: usize,
        appended: Vec<(usize, usize)>,
        saw_override: Vec<bool>,
    }

    impl DsparkBackend for FakeDspark {
        fn block_size(&self) -> usize { self.b }
        fn vocab_size(&self) -> usize { self.v }
        fn capacity(&self) -> usize { self.cap }
        fn gdn_layers_per_shard(&self) -> usize { 1 }
        fn num_visits(&self) -> usize { self.visits }
        fn draft_logits(&mut self, pos: usize, _anchor: usize, _c: &CancelToken) -> Result<Vec<f32>, TtsError> {
            let mut logits = vec![-10.0f32; self.b * self.v];
            let base = pos - self.prefix_len;
            for j in 1..self.b {
                let tok = self.draft_seq.get(base + j).copied().unwrap_or(0) % self.v;
                logits[j * self.v + tok] = 10.0;
            }
            Ok(logits)
        }
        fn verify_block(&mut self, pos: usize, _toks: &[usize], ov: &[Option<&[f32]>], _c: &CancelToken) -> Result<VerifyOutput, TtsError> {
            self.rounds += 1;
            self.saw_override.push(ov.iter().any(Option::is_some));
            if self.cancel_after_round == Some(self.rounds) {
                self.cancel.cancel();
            }
            let base = pos - self.prefix_len;
            let mut logits = vec![-10.0f32; self.b * self.v];
            let mut eos = vec![(-10.0f32, -10.0f32); self.b];
            for j in 0..self.b {
                let step = base + j + 1;
                if self.eos_at_step == Some(step) {
                    eos[j] = (20.0, -10.0);
                } else {
                    let tok = self.target_seq.get(step).copied().unwrap_or(0) % self.v;
                    logits[j * self.v + tok] = 10.0;
                }
            }
            let gdn_len = DSPARK_GDN_ROWS_PER_LAYER * DSPARK_GDN_HEAD_DIM;
            let tr_len = DSPARK_TRACE_ROWS_PER_LAYER * DSPARK_GDN_HEAD_DIM;
            Ok(VerifyOutput {
                logits, eos_logits: eos, taps: vec![1.0; self.b * 4],
                gdn_outs: vec![vec![0.0; gdn_len]; self.visits],
                gdn_traces: vec![vec![0.0; tr_len]; self.visits],
            })
        }
        fn append_kv(&mut self, pos: usize, taps: &[f32], m: usize, _c: &CancelToken) -> Result<(), TtsError> {
            assert_eq!(taps.len(), m * 4);
            self.appended.push((pos, m));
            Ok(())
        }
    }

    #[test]
    fn greedy_dspark_depth1_and_depth2_match_target_rollback_eos_and_cancel() {
        let (b, v, cap, prefix) = (8, 8, 64, 4);
        let mh = MarkovHead::from_bytes(&make_markov_bytes(&vec![0.0; v * 2], &vec![0.0; v * 2], v, 2)).unwrap();
        let target: Vec<usize> = (0..18).map(|i| (i * 3 + 1) % v).collect();
        let mut draft = target.clone();
        draft[4] = (draft[4] + 1) % v; // force mismatch -> partial accept & WY rollback
        draft[11] = (draft[11] + 2) % v;
        let gdn_len = DSPARK_GDN_ROWS_PER_LAYER * DSPARK_GDN_HEAD_DIM;
        let greedy = SampleParams { temperature: 0.0, rep_penalty: 1.0, ..Default::default() };

        for visits in [6usize, 8usize] { // depth=1 (6 visits) and depth=2 (8 visits)
            let mut fake = FakeDspark {
                b, v, cap, visits, target_seq: target.clone(), draft_seq: draft.clone(),
                prefix_len: prefix, eos_at_step: None, cancel_after_round: None,
                cancel: CancelToken::new(), rounds: 0, appended: Vec::new(), saw_override: Vec::new(),
            };
            let fc = fake.cancel.clone();
            let mut prog = Vec::new();
            let res = generate_dspark_in_memory(
                &mut fake, &mh, prefix, target[0], vec![vec![0.0; gdn_len]; visits],
                target.len(), 7, greedy, Some(&mut |cur, tot| prog.push((cur, tot))), &fc,
            ).unwrap();
            assert_eq!(res.tokens, target);
            assert!(res.stats.rollbacks >= 1 && fake.saw_override.iter().any(|&x| x));
            assert_eq!(prog.last().copied(), Some((target.len(), target.len())));
            assert_eq!(fake.appended.iter().map(|x| x.1).sum::<usize>() + 1, target.len());
        }

        // EOS masked at step < 2, honoured at step == 5.
        let mut eos_fake = FakeDspark {
            b, v, cap, visits: 6, target_seq: target.clone(), draft_seq: target.clone(),
            prefix_len: prefix, eos_at_step: Some(5), cancel_after_round: None,
            cancel: CancelToken::new(), rounds: 0, appended: Vec::new(), saw_override: Vec::new(),
        };
        let ec = eos_fake.cancel.clone();
        let eos_res = generate_dspark_in_memory(
            &mut eos_fake, &mh, prefix, target[0], vec![vec![0.0; gdn_len]; 6],
            target.len(), 7, greedy, None, &ec,
        ).unwrap();
        assert_eq!(eos_res.tokens, target[..5]);

        // Cancellation aborts cleanly between rounds.
        let c = CancelToken::new();
        let mut can_fake = FakeDspark {
            b, v, cap, visits: 6, target_seq: target.clone(), draft_seq: draft,
            prefix_len: prefix, eos_at_step: None, cancel_after_round: Some(1),
            cancel: c.clone(), rounds: 0, appended: Vec::new(), saw_override: Vec::new(),
        };
        assert_eq!(
            generate_dspark_in_memory(
                &mut can_fake, &mh, prefix, target[0], vec![vec![0.0; gdn_len]; 6],
                target.len(), 7, greedy, None, &c,
            ).unwrap_err(),
            TtsError::Cancelled
        );

        // Stochastic rejection sampling produces valid in-range sequence matching sampling_probs.
        let stoch = SampleParams { temperature: 1.0, top_k: 4, top_p: 0.9, rep_penalty: 1.0, rep_window: 8 };
        let mut st_fake = FakeDspark {
            b, v, cap, visits: 6, target_seq: target.clone(), draft_seq: target.clone(),
            prefix_len: prefix, eos_at_step: None, cancel_after_round: None,
            cancel: CancelToken::new(), rounds: 0, appended: Vec::new(), saw_override: Vec::new(),
        };
        let sc = st_fake.cancel.clone();
        let st_res = generate_dspark_in_memory(
            &mut st_fake, &mh, prefix, target[0], vec![vec![0.0; gdn_len]; 6],
            12, 99, stoch, None, &sc,
        ).unwrap();
        assert_eq!(st_res.tokens.len(), 12);
        assert!(st_res.tokens.iter().all(|&t| t < v));
        let probs = sampling_probs(vec![1.0, 2.0, 3.0, 0.0], &[], &stoch);
        assert!((probs.iter().sum::<f32>() - 1.0).abs() < 1e-5);
    }
}
