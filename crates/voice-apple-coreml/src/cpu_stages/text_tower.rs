//! Pure Rust CPU implementation of the 2x24L ACE Flash text encoders (`prompt0/1`, `lyrics0/1`).
//!
//! Strictly matches `tools/ace-flash/npu/tower.py` (hybrid Gated DeltaNet + Causal GQA Attention
//! with partial NeoX RoPE on the first 64 dims, `theta = 1e7`, SwiGLU MLP, and final RMSNorm +
//! `dit_proj`).
//!
//! Precision note: linear projections dispatch across `F32`, `F16`, `Q8_0G32`, and `Q4_0G32`
//! weights (Apple `F16` kernels may accumulate in half precision, and quantized weights carry
//! quantization error). GDN/attention recurrences, norms, and residual accumulation execute in
//! FP32 (with FP64 variance accumulation in `rmsnorm_batch_plus_one_f64acc`), avoiding the FP16
//! `/32` residual scaling hack needed on HTP for `lyrics` layer 23.
//!
//! Optimizations & guarantees:
//! - **Exact full-sequence execution**: evaluates all `0..n` rows with no heuristic zero-row
//!   pruning, guaranteeing exact output even when the final valid token is all-zero and
//!   `dit_proj.bias` is non-zero.
//! - **Zero resident heap**: any `Q4_0G32` weights owned by this shard are repacked ephemerally
//!   on `new(...)` and freed on `Drop`, while `advise_dontneed_tensor` reclaims clean mmap pages.
//! - **100% safe Rust**.

use std::ops::Range;
use std::sync::Arc;

use voice_ace::config::DIT_HIDDEN_DIM;
use voice_contract::TtsError;
use voice_hal::ops::{rmsnorm_batch, rmsnorm_batch_plus_one_f64acc, silu_mul, softmax_inplace};
use voice_hal::plugin_abi::{AccelInfo, AccelRunParams, TensorIn, TensorOut};
use voice_runtime::{AccelBackendHealth, CompiledSubgraph};

use crate::cpu_stages::helpers::cpu_subgraph_info;
use crate::cpu_stages::weights::{
    check_all_finite, invalid, text_tower_linear_specs, CpuStagesStore, Q4Cache,
};

const RMSNORM_EPS_F64: f64 = 1e-6;
const RMSNORM_EPS_F32: f32 = 1e-6;
const ROPE_THETA: f64 = 1e7;

/// Dimensional contract for a hybrid GDN + GQA text encoder tower.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TextTowerDims {
    pub hidden: usize,
    pub ffn: usize,
    pub out_dim: usize,
    pub total_layers: usize,
    pub split_layer: usize,
    pub gdn_heads: usize,
    pub gdn_head_dim: usize,
    pub q_heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub rope_pairs: usize,
}

impl TextTowerDims {
    pub(crate) const PROD: Self = Self {
        hidden: 1024,
        ffn: 3584,
        out_dim: DIT_HIDDEN_DIM,
        total_layers: 24,
        split_layer: 12,
        gdn_heads: 16,
        gdn_head_dim: 128,
        q_heads: 8,
        kv_heads: 2,
        head_dim: 256,
        rope_pairs: 32,
    };
}

#[inline]
fn silu_f32(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Matches `tower.py:281` exactly: `max(x, 0) + ln(1 + exp(max(-|x|, -14)))`.
#[inline]
pub(crate) fn softplus_f32(x: f32) -> f32 {
    x.max(0.0) + (1.0 + (-x.abs()).max(-14.0).exp()).ln()
}

/// Reusable scratch buffers for [`run_gdn_recurrence_head_with_scratch`].
struct GdnHeadScratch {
    state: Vec<f32>,
    q_vec: Vec<f32>,
    k_vec: Vec<f32>,
    pred: Vec<f32>,
    diff: Vec<f32>,
}

impl GdnHeadScratch {
    fn new(d: usize) -> Self {
        Self {
            state: vec![0.0f32; d * d],
            q_vec: vec![0.0f32; d],
            k_vec: vec![0.0f32; d],
            pred: vec![0.0f32; d],
            diff: vec![0.0f32; d],
        }
    }
}

/// Production single-head FP32 Gated DeltaNet recurrence used by [`TextTowerSubgraph::run_gdn`].
///
/// `q_src`, `k_src`, `v_src`, and `out` are row-major `[seq_len, d]` slices; `decays` and `betas`
/// have length `seq_len`.
#[cfg_attr(not(test), allow(dead_code))]
#[allow(clippy::too_many_arguments)]
pub(super) fn run_gdn_recurrence_head(
    q_src: &[f32],
    k_src: &[f32],
    v_src: &[f32],
    decays: &[f32],
    betas: &[f32],
    seq_len: usize,
    d: usize,
    out: &mut [f32],
) {
    let mut scratch = GdnHeadScratch::new(d);
    run_gdn_recurrence_head_with_scratch(
        q_src,
        k_src,
        v_src,
        decays,
        betas,
        seq_len,
        d,
        &mut scratch,
        out,
    );
}

#[allow(clippy::too_many_arguments)]
fn run_gdn_recurrence_head_with_scratch(
    q_src: &[f32],
    k_src: &[f32],
    v_src: &[f32],
    decays: &[f32],
    betas: &[f32],
    seq_len: usize,
    d: usize,
    scratch: &mut GdnHeadScratch,
    out: &mut [f32],
) {
    let scale = (d as f32).sqrt().recip();
    scratch.state.fill(0.0);

    for t in 0..seq_len {
        let q_row = &q_src[t * d..(t + 1) * d];
        let k_row = &k_src[t * d..(t + 1) * d];
        let v_row = &v_src[t * d..(t + 1) * d];

        // L2-norm matching tower.py: `y / sqrt(max(sum(y^2), 1e-4))`
        let q_sq: f32 = q_row.iter().map(|&v| v * v).sum();
        let k_sq: f32 = k_row.iter().map(|&v| v * v).sum();
        let q_inv = q_sq.max(1e-4).sqrt().recip();
        let k_inv = k_sq.max(1e-4).sqrt().recip();
        for j in 0..d {
            scratch.q_vec[j] = q_row[j] * q_inv;
            scratch.k_vec[j] = k_row[j] * k_inv;
        }

        let decay = decays[t];
        let b = betas[t];

        // state *= decay; pred = k @ state
        scratch.pred.fill(0.0);
        for (i, &ki) in scratch.k_vec.iter().enumerate() {
            let s_row = &mut scratch.state[i * d..(i + 1) * d];
            for (j, s_val) in s_row.iter_mut().enumerate() {
                let old = *s_val * decay;
                *s_val = old;
                scratch.pred[j] += ki * old;
            }
        }

        // diff = b * (v - pred)
        for j in 0..d {
            scratch.diff[j] = b * (v_row[j] - scratch.pred[j]);
        }

        // state += k^T @ diff; out_t = (q @ state) * d^-0.5
        let out_row = &mut out[t * d..(t + 1) * d];
        out_row.fill(0.0);
        for i in 0..d {
            let ki = scratch.k_vec[i];
            let qi = scratch.q_vec[i];
            let s_row = &mut scratch.state[i * d..(i + 1) * d];
            for (j, s_val) in s_row.iter_mut().enumerate() {
                let updated = *s_val + ki * scratch.diff[j];
                *s_val = updated;
                out_row[j] += qi * updated;
            }
        }
        for v in out_row.iter_mut() {
            *v *= scale;
        }
    }
}

struct RopeTables {
    cos: Vec<f32>,
    sin: Vec<f32>,
}

fn build_rope_tables(seq_len: usize, rope_pairs: usize) -> RopeTables {
    let inv_freq: Vec<f64> = (0..rope_pairs)
        .map(|j| ROPE_THETA.powf(-(j as f64) / (rope_pairs as f64)))
        .collect();
    let mut cos = vec![0.0f32; seq_len * rope_pairs];
    let mut sin = vec![0.0f32; seq_len * rope_pairs];
    for pos in 0..seq_len {
        let p = pos as f64;
        for (j, &freq) in inv_freq.iter().enumerate() {
            let angle = p * freq;
            cos[pos * rope_pairs + j] = angle.cos() as f32;
            sin[pos * rope_pairs + j] = angle.sin() as f32;
        }
    }
    RopeTables { cos, sin }
}

#[inline]
fn apply_partial_rope_inplace(
    head_row: &mut [f32],
    cos_row: &[f32],
    sin_row: &[f32],
    rope_pairs: usize,
) {
    for j in 0..rope_pairs {
        let l = head_row[j];
        let r = head_row[rope_pairs + j];
        let c = cos_row[j];
        let s = sin_row[j];
        head_row[j] = l * c - r * s;
        head_row[rope_pairs + j] = r * c + l * s;
    }
}

/// Preloaded lightweight norm/conv/decay parameters for a 12-layer text tower shard.
struct GdnLayerScalars {
    conv1d_weight: Vec<f32>, // [qkv_dim, 4]
    dt_bias: Vec<f32>,       // [gdn_heads]
    neg_exp_a_log: Vec<f32>, // [gdn_heads]
    norm_weight: Vec<f32>,   // [gdn_head_dim]
}

struct AttnLayerScalars {
    q_norm_weight: Vec<f32>, // [head_dim]
    k_norm_weight: Vec<f32>, // [head_dim]
}

enum LayerKindScalars {
    Gdn(GdnLayerScalars),
    Attn(AttnLayerScalars),
}

struct LayerScalars {
    layer_idx: usize,
    input_norm: Vec<f32>,
    post_attn_norm: Vec<f32>,
    kind: LayerKindScalars,
}

/// One 12-layer shard (`prompt0`, `prompt1`, `lyrics0`, or `lyrics1`) of the ACE Flash text tower.
pub struct TextTowerSubgraph {
    store: Arc<CpuStagesStore>,
    health: Arc<AccelBackendHealth>,
    info: AccelInfo,
    subgraph_id: &'static str,
    tower: &'static str,
    dims: TextTowerDims,
    layers: Vec<LayerScalars>,
    final_norm: Option<Vec<f32>>,
    /// Ephemeral Q4 repack cache for THIS shard only; freed immediately when dropped.
    q4_cache: Option<Q4Cache>,
    drop_prefixes: Vec<String>,
}

impl TextTowerSubgraph {
    pub(crate) fn new(
        store: Arc<CpuStagesStore>,
        health: Arc<AccelBackendHealth>,
        subgraph_id: &'static str,
        tower: &'static str,
        layer_range: Range<usize>,
        with_final_proj: bool,
    ) -> Result<Self, TtsError> {
        let dims = *store.text_dims();
        let qkv_dim = dims.gdn_heads * dims.gdn_head_dim * 3;
        if layer_range.is_empty() || layer_range.end > dims.total_layers {
            return Err(invalid(format!(
                "{subgraph_id}: invalid layer range {layer_range:?}"
            )));
        }

        let shard_specs =
            text_tower_linear_specs(tower, layer_range.clone(), with_final_proj, &dims);
        let q4_cache = store.build_ephemeral_q4_cache(&shard_specs)?;

        let mut layers = Vec::with_capacity(layer_range.len());
        let mut drop_prefixes = Vec::with_capacity(layer_range.len() + 2);
        for layer_idx in layer_range {
            let lp = format!("cpu.{tower}.layers.{layer_idx}");
            let input_norm = store.load_f32_vec(&format!("{lp}.input_layernorm.weight"), dims.hidden)?;
            let post_attn_norm =
                store.load_f32_vec(&format!("{lp}.post_attention_layernorm.weight"), dims.hidden)?;
            let kind = if layer_idx % 4 == 3 {
                LayerKindScalars::Attn(AttnLayerScalars {
                    q_norm_weight: store
                        .load_f32_vec(&format!("{lp}.self_attn.q_norm.weight"), dims.head_dim)?,
                    k_norm_weight: store
                        .load_f32_vec(&format!("{lp}.self_attn.k_norm.weight"), dims.head_dim)?,
                })
            } else {
                let a_log = store.load_f32_vec(&format!("{lp}.linear_attn.A_log"), dims.gdn_heads)?;
                let neg_exp_a_log: Vec<f32> = a_log.into_iter().map(|v| -v.exp()).collect();
                LayerKindScalars::Gdn(GdnLayerScalars {
                    conv1d_weight: store
                        .load_f32_vec(&format!("{lp}.linear_attn.conv1d.weight"), qkv_dim * 4)?,
                    dt_bias: store
                        .load_f32_vec(&format!("{lp}.linear_attn.dt_bias"), dims.gdn_heads)?,
                    neg_exp_a_log,
                    norm_weight: store
                        .load_f32_vec(&format!("{lp}.linear_attn.norm.weight"), dims.gdn_head_dim)?,
                })
            };
            drop_prefixes.push(format!("{lp}."));
            layers.push(LayerScalars {
                layer_idx,
                input_norm,
                post_attn_norm,
                kind,
            });
        }

        let final_norm = if with_final_proj {
            drop_prefixes.push(format!("cpu.{tower}.norm."));
            drop_prefixes.push(format!("cpu.{tower}.dit_proj."));
            Some(store.load_f32_vec(&format!("cpu.{tower}.norm.weight"), dims.hidden)?)
        } else {
            None
        };

        Ok(Self {
            store,
            health,
            info: cpu_subgraph_info(),
            subgraph_id,
            tower,
            dims,
            layers,
            final_norm,
            q4_cache,
            drop_prefixes,
        })
    }

    fn run_gdn(
        &self,
        lp: &str,
        sc: &GdnLayerScalars,
        y: &[f32],
        seq_len: usize,
        out: &mut [f32],
    ) -> Result<(), String> {
        let dims = &self.dims;
        let heads = dims.gdn_heads;
        let d = dims.gdn_head_dim;
        let inner = heads * d;
        let qkv_dim = inner * 3;

        let mut qkv_raw = vec![0.0f32; seq_len * qkv_dim];
        self.store.linear_forward_with_cache(
            self.q4_cache.as_ref(),
            &format!("{lp}.linear_attn.in_proj_qkv"),
            qkv_dim,
            dims.hidden,
            seq_len,
            y,
            &mut qkv_raw,
        )?;

        // Exact causal depthwise conv1d (kernel=4, left-pad=3) followed by SiLU.
        let mut mixed = vec![0.0f32; seq_len * qkv_dim];
        self.store
            .pool()
            .parallel_chunks_mut(&mut mixed, qkv_dim, |chunk_start, sub| {
                for (local_t, dst) in sub.chunks_exact_mut(qkv_dim).enumerate() {
                    let t = chunk_start + local_t;
                    for (c, out_v) in dst.iter_mut().enumerate() {
                        let w0 = sc.conv1d_weight[c * 4];
                        let w1 = sc.conv1d_weight[c * 4 + 1];
                        let w2 = sc.conv1d_weight[c * 4 + 2];
                        let w3 = sc.conv1d_weight[c * 4 + 3];
                        let mut acc = qkv_raw[t * qkv_dim + c] * w3;
                        if t >= 1 {
                            acc += qkv_raw[(t - 1) * qkv_dim + c] * w2;
                        }
                        if t >= 2 {
                            acc += qkv_raw[(t - 2) * qkv_dim + c] * w1;
                        }
                        if t >= 3 {
                            acc += qkv_raw[(t - 3) * qkv_dim + c] * w0;
                        }
                        *out_v = silu_f32(acc);
                    }
                }
            });

        let mut b_proj = vec![0.0f32; seq_len * heads];
        let mut a_proj = vec![0.0f32; seq_len * heads];
        self.store.linear_forward_with_cache(
            self.q4_cache.as_ref(),
            &format!("{lp}.linear_attn.in_proj_b"),
            heads,
            dims.hidden,
            seq_len,
            y,
            &mut b_proj,
        )?;
        self.store.linear_forward_with_cache(
            self.q4_cache.as_ref(),
            &format!("{lp}.linear_attn.in_proj_a"),
            heads,
            dims.hidden,
            seq_len,
            y,
            &mut a_proj,
        )?;
        for t in 0..seq_len {
            let b_row = &mut b_proj[t * heads..(t + 1) * heads];
            let a_row = &mut a_proj[t * heads..(t + 1) * heads];
            for h in 0..heads {
                b_row[h] = sigmoid_f32(b_row[h]);
                let rate = softplus_f32(a_row[h] + sc.dt_bias[h]) * sc.neg_exp_a_log[h];
                a_row[h] = rate.clamp(-14.0, 0.0).exp();
            }
        }

        // Per-head independent FP32 recurrent delta update with row-major [d, d] state.
        let mut gdn_out = vec![0.0f32; seq_len * inner];
        let head_chunks = gdn_out.as_mut_slice();
        let mut head_major = vec![0.0f32; heads * seq_len * d];
        self.store
            .pool()
            .parallel_chunks_mut(&mut head_major, seq_len * d, |chunk_start, sub| {
                let mut q_src = vec![0.0f32; seq_len * d];
                let mut k_src = vec![0.0f32; seq_len * d];
                let mut v_src = vec![0.0f32; seq_len * d];
                let mut decays = vec![0.0f32; seq_len];
                let mut betas = vec![0.0f32; seq_len];
                let mut scratch = GdnHeadScratch::new(d);
                for (local_h, h_out) in sub.chunks_exact_mut(seq_len * d).enumerate() {
                    let h = chunk_start + local_h;
                    let q_off = h * d;
                    let k_off = inner + h * d;
                    let v_off = inner * 2 + h * d;
                    for t in 0..seq_len {
                        let row = &mixed[t * qkv_dim..(t + 1) * qkv_dim];
                        q_src[t * d..(t + 1) * d].copy_from_slice(&row[q_off..q_off + d]);
                        k_src[t * d..(t + 1) * d].copy_from_slice(&row[k_off..k_off + d]);
                        v_src[t * d..(t + 1) * d].copy_from_slice(&row[v_off..v_off + d]);
                        decays[t] = a_proj[t * heads + h];
                        betas[t] = b_proj[t * heads + h];
                    }
                    run_gdn_recurrence_head_with_scratch(
                        &q_src,
                        &k_src,
                        &v_src,
                        &decays,
                        &betas,
                        seq_len,
                        d,
                        &mut scratch,
                        h_out,
                    );
                }
            });

        // Transpose head-major [heads, seq_len, d] -> [seq_len, heads, d]
        for h in 0..heads {
            let h_base = h * seq_len * d;
            for t in 0..seq_len {
                head_chunks[t * inner + h * d..t * inner + (h + 1) * d]
                    .copy_from_slice(&head_major[h_base + t * d..h_base + (t + 1) * d]);
            }
        }

        // Gated RMSNorm (plus = false!) * silu(in_proj_z(y))
        let mut normed = vec![0.0f32; seq_len * inner];
        rmsnorm_batch(&gdn_out, &sc.norm_weight, d, RMSNORM_EPS_F32, &mut normed);

        let mut z = vec![0.0f32; seq_len * inner];
        self.store.linear_forward_with_cache(
            self.q4_cache.as_ref(),
            &format!("{lp}.linear_attn.in_proj_z"),
            inner,
            dims.hidden,
            seq_len,
            y,
            &mut z,
        )?;
        let mut gated = vec![0.0f32; seq_len * inner];
        silu_mul(&z, &normed, &mut gated);

        self.store.linear_forward_with_cache(
            self.q4_cache.as_ref(),
            &format!("{lp}.linear_attn.out_proj"),
            dims.hidden,
            inner,
            seq_len,
            &gated,
            out,
        )
    }

    fn run_attn(
        &self,
        lp: &str,
        sc: &AttnLayerScalars,
        y: &[f32],
        active_len: usize,
        rope: &RopeTables,
        out: &mut [f32],
    ) -> Result<(), String> {
        let dims = &self.dims;
        let qh = dims.q_heads;
        let kvh = dims.kv_heads;
        let hd = dims.head_dim;
        let q_stride = hd * 2;
        let inner = qh * hd;
        let kv_dim = kvh * hd;
        let gqa_group = qh / kvh;
        let scale = (hd as f32).sqrt().recip();

        let mut qg = vec![0.0f32; active_len * qh * q_stride];
        let mut k_raw = vec![0.0f32; active_len * kv_dim];
        let mut v_all = vec![0.0f32; active_len * kv_dim];
        self.store.linear_forward_with_cache(
            self.q4_cache.as_ref(),
            &format!("{lp}.self_attn.q_proj"),
            qh * q_stride,
            dims.hidden,
            active_len,
            y,
            &mut qg,
        )?;
        self.store.linear_forward_with_cache(
            self.q4_cache.as_ref(),
            &format!("{lp}.self_attn.k_proj"),
            kv_dim,
            dims.hidden,
            active_len,
            y,
            &mut k_raw,
        )?;
        self.store.linear_forward_with_cache(
            self.q4_cache.as_ref(),
            &format!("{lp}.self_attn.v_proj"),
            kv_dim,
            dims.hidden,
            active_len,
            y,
            &mut v_all,
        )?;

        // Pack q/gate/k into contiguous per-head buffers, apply QK RMSNorm (plus=true) + partial RoPE.
        let mut q_unnorm = vec![0.0f32; inner * active_len];
        let mut gate_all = vec![0.0f32; inner * active_len];
        for h in 0..qh {
            let h_base = h * active_len * hd;
            for t in 0..active_len {
                let src = &qg[t * qh * q_stride + h * q_stride..t * qh * q_stride + (h + 1) * q_stride];
                q_unnorm[h_base + t * hd..h_base + (t + 1) * hd].copy_from_slice(&src[..hd]);
                gate_all[h_base + t * hd..h_base + (t + 1) * hd].copy_from_slice(&src[hd..]);
            }
        }
        let mut q_all = vec![0.0f32; inner * active_len];
        rmsnorm_batch_plus_one_f64acc(&q_unnorm, &sc.q_norm_weight, RMSNORM_EPS_F64, &mut q_all);
        for h in 0..qh {
            let h_base = h * active_len * hd;
            for t in 0..active_len {
                apply_partial_rope_inplace(
                    &mut q_all[h_base + t * hd..h_base + (t + 1) * hd],
                    &rope.cos[t * dims.rope_pairs..(t + 1) * dims.rope_pairs],
                    &rope.sin[t * dims.rope_pairs..(t + 1) * dims.rope_pairs],
                    dims.rope_pairs,
                );
            }
        }

        let mut k_unnorm = vec![0.0f32; kv_dim * active_len];
        let mut v_hm = vec![0.0f32; kv_dim * active_len];
        for kh in 0..kvh {
            let kh_base = kh * active_len * hd;
            for t in 0..active_len {
                k_unnorm[kh_base + t * hd..kh_base + (t + 1) * hd]
                    .copy_from_slice(&k_raw[t * kv_dim + kh * hd..t * kv_dim + (kh + 1) * hd]);
                v_hm[kh_base + t * hd..kh_base + (t + 1) * hd]
                    .copy_from_slice(&v_all[t * kv_dim + kh * hd..t * kv_dim + (kh + 1) * hd]);
            }
        }
        let mut k_all = vec![0.0f32; kv_dim * active_len];
        rmsnorm_batch_plus_one_f64acc(&k_unnorm, &sc.k_norm_weight, RMSNORM_EPS_F64, &mut k_all);
        for kh in 0..kvh {
            let kh_base = kh * active_len * hd;
            for t in 0..active_len {
                apply_partial_rope_inplace(
                    &mut k_all[kh_base + t * hd..kh_base + (t + 1) * hd],
                    &rope.cos[t * dims.rope_pairs..(t + 1) * dims.rope_pairs],
                    &rope.sin[t * dims.rope_pairs..(t + 1) * dims.rope_pairs],
                    dims.rope_pairs,
                );
            }
        }

        // Parallel causal GQA scaled dot-product attention with sigmoid output gate.
        let mut attn_hm = vec![0.0f32; inner * active_len];
        self.store
            .pool()
            .parallel_chunks_mut(&mut attn_hm, active_len * hd, |chunk_start, sub| {
                let mut scores = vec![0.0f32; active_len];
                for (local_h, h_out) in sub.chunks_exact_mut(active_len * hd).enumerate() {
                    let h = chunk_start + local_h;
                    let kh = h / gqa_group;
                    let q_base = h * active_len * hd;
                    let kv_base = kh * active_len * hd;
                    for t in 0..active_len {
                        let qt = &q_all[q_base + t * hd..q_base + (t + 1) * hd];
                        for (s, score) in scores[..=t].iter_mut().enumerate() {
                            let ks = &k_all[kv_base + s * hd..kv_base + (s + 1) * hd];
                            let dot: f32 = qt.iter().zip(ks.iter()).map(|(&a, &b)| a * b).sum();
                            *score = dot * scale;
                        }
                        softmax_inplace(&mut scores[..=t]);
                        let out_row = &mut h_out[t * hd..(t + 1) * hd];
                        out_row.fill(0.0);
                        for (s, &w) in scores[..=t].iter().enumerate() {
                            let vs = &v_hm[kv_base + s * hd..kv_base + (s + 1) * hd];
                            for (dst_v, &vv) in out_row.iter_mut().zip(vs.iter()) {
                                *dst_v += w * vv;
                            }
                        }
                        let gt = &gate_all[q_base + t * hd..q_base + (t + 1) * hd];
                        for (dst_v, &gv) in out_row.iter_mut().zip(gt.iter()) {
                            *dst_v *= sigmoid_f32(gv);
                        }
                    }
                }
            });

        let mut attn_tm = vec![0.0f32; active_len * inner];
        for h in 0..qh {
            let h_base = h * active_len * hd;
            for t in 0..active_len {
                attn_tm[t * inner + h * hd..t * inner + (h + 1) * hd]
                    .copy_from_slice(&attn_hm[h_base + t * hd..h_base + (t + 1) * hd]);
            }
        }

        self.store.linear_forward_with_cache(
            self.q4_cache.as_ref(),
            &format!("{lp}.self_attn.o_proj"),
            dims.hidden,
            inner,
            active_len,
            &attn_tm,
            out,
        )
    }
}

impl CompiledSubgraph for TextTowerSubgraph {
    fn subgraph_id(&self) -> &str {
        self.subgraph_id
    }

    fn backend_name(&self) -> &str {
        &self.info.backend_name
    }

    fn info(&self) -> &AccelInfo {
        &self.info
    }

    fn health(&self) -> &Arc<AccelBackendHealth> {
        &self.health
    }

    fn run_raw(
        &self,
        inputs: &[TensorIn],
        outputs: &mut [TensorOut],
        _params: &AccelRunParams,
    ) -> Result<(), String> {
        if inputs.len() != 1 || outputs.len() != 1 {
            return Err(format!("{}: expected 1 input and 1 output", self.subgraph_id));
        }
        let inp = &inputs[0];
        let out = &mut outputs[0];
        let dims = &self.dims;
        let expected_out_dim = if self.final_norm.is_some() {
            dims.out_dim
        } else {
            dims.hidden
        };
        if inp.rank != 2 || out.rank != 2 {
            return Err(format!("{}: expected rank 2 input and output", self.subgraph_id));
        }
        let (n, c_in) = (inp.dims[0] as usize, inp.dims[1] as usize);
        let (n_out, c_out) = (out.dims[0] as usize, out.dims[1] as usize);
        if n == 0
            || n != n_out
            || c_in != dims.hidden
            || c_out != expected_out_dim
            || inp.data.len() != n * c_in
            || out.data.len() != n_out * c_out
        {
            return Err(format!(
                "{}: shape mismatch (in=[{n},{c_in}], out=[{n_out},{c_out}], expected out_dim={expected_out_dim})",
                self.subgraph_id
            ));
        }
        check_all_finite(self.subgraph_id, inp.data)?;

        // Always evaluate every row `0..n` without heuristic zero-row pruning so valid all-zero
        // trailing tokens with non-zero `dit_proj.bias` remain exact.
        let rope = if self
            .layers
            .iter()
            .any(|l| matches!(l.kind, LayerKindScalars::Attn(_)))
        {
            build_rope_tables(n, dims.rope_pairs)
        } else {
            RopeTables {
                cos: Vec::new(),
                sin: Vec::new(),
            }
        };

        let mut x = inp.data.to_vec();
        let mut y = vec![0.0f32; n * dims.hidden];
        let mut branch_out = vec![0.0f32; n * dims.hidden];
        let mut mlp_gate = vec![0.0f32; n * dims.ffn];
        let mut mlp_up = vec![0.0f32; n * dims.ffn];
        let mut mlp_hidden = vec![0.0f32; n * dims.ffn];

        for layer in &self.layers {
            let lp = format!("cpu.{}.layers.{}", self.tower, layer.layer_idx);
            rmsnorm_batch_plus_one_f64acc(&x, &layer.input_norm, RMSNORM_EPS_F64, &mut y);
            match &layer.kind {
                LayerKindScalars::Gdn(sc) => {
                    self.run_gdn(&lp, sc, &y, n, &mut branch_out)?;
                }
                LayerKindScalars::Attn(sc) => {
                    self.run_attn(&lp, sc, &y, n, &rope, &mut branch_out)?;
                }
            }
            for (xv, &bv) in x.iter_mut().zip(branch_out.iter()) {
                *xv += bv;
            }

            rmsnorm_batch_plus_one_f64acc(&x, &layer.post_attn_norm, RMSNORM_EPS_F64, &mut y);
            self.store.linear_forward_with_cache(
                self.q4_cache.as_ref(),
                &format!("{lp}.mlp.gate_proj"),
                dims.ffn,
                dims.hidden,
                n,
                &y,
                &mut mlp_gate,
            )?;
            self.store.linear_forward_with_cache(
                self.q4_cache.as_ref(),
                &format!("{lp}.mlp.up_proj"),
                dims.ffn,
                dims.hidden,
                n,
                &y,
                &mut mlp_up,
            )?;
            silu_mul(&mlp_gate, &mlp_up, &mut mlp_hidden);
            self.store.linear_forward_with_cache(
                self.q4_cache.as_ref(),
                &format!("{lp}.mlp.down_proj"),
                dims.hidden,
                dims.ffn,
                n,
                &mlp_hidden,
                &mut branch_out,
            )?;
            for (xv, &mv) in x.iter_mut().zip(branch_out.iter()) {
                *xv += mv;
            }
        }

        if let Some(final_norm) = &self.final_norm {
            rmsnorm_batch_plus_one_f64acc(&x, final_norm, RMSNORM_EPS_F64, &mut y);
            self.store.linear_forward_with_cache(
                self.q4_cache.as_ref(),
                &format!("cpu.{}.dit_proj", self.tower),
                dims.out_dim,
                dims.hidden,
                n,
                &y,
                out.data,
            )?;
        } else {
            out.data.copy_from_slice(&x);
        }
        Ok(())
    }
}

impl Drop for TextTowerSubgraph {
    fn drop(&mut self) {
        // Explicitly release ephemeral Q4 repack heap and arena before advising clean mmap pages.
        let _ = self.q4_cache.take();
        for prefix in &self.drop_prefixes {
            let _ = self.store.advise_dontneed_prefix(prefix);
        }
    }
}
