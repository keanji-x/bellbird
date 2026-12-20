//! Core model-agnostic Voice operator primitives (`voice-hal`).
//!
//! Covers all 6 Voice primitive families:
//! - Normalization & RoPE (`rmsnorm`, `rope_apply_inplace`)
//! - Gated MLP activations (`silu_mul` SwiGLU)
//! - Ultra-short-sequence L1-resident GQA Attention (`gqa_short_seq_attn`, specialized for `L <= 16`)
//! - Quantized `Q8_0_G32` head projection (`matmul_q8_g32`, used for Code Predictor 15 `lm_head`s)
//! - Speech Decoder primitives (`causal_conv1d`, `snake_activation`)

use std::mem::MaybeUninit;

#[cfg(target_arch = "aarch64")]
use crate::kleidiai::{
    voice_kai_matmul_q8_g32_dotprod_slice, voice_kai_sgemm_nt_f32_f16_native_slice,
};
use crate::kleidiai::{
    voice_kai_matmul_q8_g32_i8mm_slice, voice_kai_matmul_q8_g32_slice, voice_kai_pack_b_w8_smmla,
    voice_kai_quantize_lhs_q8_g32, voice_kai_quantize_rows_i8,
    voice_kai_sgemm_nt_f32_f16_bias_slice, voice_kai_sgemm_nt_f32_f16_slice,
    voice_kai_sgemm_nt_f32_f32_bias_slice, voice_kai_sgemm_nt_f32_f32_slice,
    voice_kai_sgemm_nt_w8a8_i8mm_slice, voice_kai_sgemm_nt_w8a8_portable_slice,
    voice_kai_snake_beta_f32,
};
use crate::quant::{CanonicalQ8G32, CanonicalQ8G32View};
use crate::thread_pool::ClusterThreadPool;
use crate::topology::runtime_features;

#[inline]
fn elements(rows: usize, cols: usize) -> usize {
    rows.checked_mul(cols).expect("matrix dimensions overflow")
}

#[inline]
fn check_stride(len: usize, rows: usize, cols: usize, stride: usize) {
    assert!(
        stride >= cols
            && elements(rows - 1, stride)
                .checked_add(cols)
                .is_some_and(|end| end <= len),
        "invalid matrix stride or truncated buffer"
    );
}

/// Fast, accurate 4-lane AArch64 NEON `exp(x)` using Cody-Waite range reduction and a degree-6
/// Taylor polynomial (< 3 ULP relative error across `[-87.3, 88.3]`). Lanes below `-87.33655`
/// (including `-inf` attention masks) flush to exact `0.0`.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn neon_exp_f32x4(x: std::arch::aarch64::float32x4_t) -> std::arch::aarch64::float32x4_t {
    use std::arch::aarch64::*;
    let lo = vdupq_n_f32(-87.336_55_f32);
    let hi = vdupq_n_f32(88.376_26_f32);
    let underflow = vcltq_f32(x, lo);
    let xc = vminq_f32(vmaxq_f32(x, lo), hi);
    let log2e = vdupq_n_f32(std::f32::consts::LOG2_E);
    let n_f = vrndnq_f32(vmulq_f32(xc, log2e));
    let ln2_hi = vdupq_n_f32(0.693_145_75_f32);
    let ln2_lo = vdupq_n_f32(1.428_606_8e-6_f32);
    let r = vfmsq_f32(vfmsq_f32(xc, n_f, ln2_hi), n_f, ln2_lo);
    let mut p = vdupq_n_f32(1.388_888_9e-3_f32);
    p = vfmaq_f32(vdupq_n_f32(8.333_334e-3_f32), p, r);
    p = vfmaq_f32(vdupq_n_f32(4.166_666_8e-2_f32), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.666_666_7e-1_f32), p, r);
    p = vfmaq_f32(vdupq_n_f32(0.5_f32), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0_f32), p, r);
    let poly = vfmaq_f32(vdupq_n_f32(1.0_f32), p, r);
    let n_i = vcvtnq_s32_f32(n_f);
    let pow2 = vreinterpretq_f32_s32(vshlq_n_s32::<23>(vaddq_s32(n_i, vdupq_n_s32(127))));
    let res = vmulq_f32(poly, pow2);
    vbslq_f32(underflow, vdupq_n_f32(0.0), res)
}

/// Numerically stable in-place softmax over `scores`, using 4-wide NEON `exp` on AArch64.
#[inline]
pub fn softmax_inplace(scores: &mut [f32]) {
    let n = scores.len();
    if n == 0 {
        return;
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let ps = scores.as_mut_ptr();
        let mut vmax = vdupq_n_f32(f32::NEG_INFINITY);
        let mut i = 0usize;
        while i + 4 <= n {
            vmax = vmaxq_f32(vmax, vld1q_f32(ps.add(i)));
            i += 4;
        }
        let mut max_s = vmaxvq_f32(vmax);
        while i < n {
            max_s = max_s.max(*ps.add(i));
            i += 1;
        }
        let vmax = vdupq_n_f32(max_s);
        let mut vsum = vdupq_n_f32(0.0);
        let mut j = 0usize;
        while j + 4 <= n {
            let e = neon_exp_f32x4(vsubq_f32(vld1q_f32(ps.add(j)), vmax));
            vst1q_f32(ps.add(j), e);
            vsum = vaddq_f32(vsum, e);
            j += 4;
        }
        let mut sum_exp = vaddvq_f32(vsum);
        while j < n {
            let e = (*ps.add(j) - max_s).exp();
            *ps.add(j) = e;
            sum_exp += e;
            j += 1;
        }
        let inv_sum = 1.0f32 / sum_exp;
        let vinv = vdupq_n_f32(inv_sum);
        let mut k = 0usize;
        while k + 4 <= n {
            vst1q_f32(ps.add(k), vmulq_f32(vld1q_f32(ps.add(k)), vinv));
            k += 4;
        }
        while k < n {
            *ps.add(k) *= inv_sum;
            k += 1;
        }
        return;
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let mut max_s = f32::NEG_INFINITY;
        for &s in scores.iter() {
            if s > max_s {
                max_s = s;
            }
        }
        let mut sum_exp = 0.0f32;
        for s in scores.iter_mut() {
            let e = (*s - max_s).exp();
            *s = e;
            sum_exp += e;
        }
        let inv_sum = 1.0f32 / sum_exp;
        for s in scores.iter_mut() {
            *s *= inv_sum;
        }
    }
}

/// RMSNorm: `out[i] = x[i] / sqrt(mean(x^2) + eps) * weight[i]`.
#[inline]
pub fn rmsnorm(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len();
    assert_eq!(weight.len(), n);
    assert_eq!(out.len(), n);

    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let px = x.as_ptr();
        let pw = weight.as_ptr();
        let po = out.as_mut_ptr();
        let mut s0 = vdupq_n_f32(0.0);
        let mut s1 = vdupq_n_f32(0.0);
        let mut s2 = vdupq_n_f32(0.0);
        let mut s3 = vdupq_n_f32(0.0);
        let mut i = 0usize;
        while i + 16 <= n {
            let v0 = vld1q_f32(px.add(i));
            let v1 = vld1q_f32(px.add(i + 4));
            let v2 = vld1q_f32(px.add(i + 8));
            let v3 = vld1q_f32(px.add(i + 12));
            s0 = vfmaq_f32(s0, v0, v0);
            s1 = vfmaq_f32(s1, v1, v1);
            s2 = vfmaq_f32(s2, v2, v2);
            s3 = vfmaq_f32(s3, v3, v3);
            i += 16;
        }
        let mut sum_sq = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
        while i < n {
            let v = *px.add(i);
            sum_sq += v * v;
            i += 1;
        }
        let inv_rms = 1.0f32 / (sum_sq / (n as f32) + eps).sqrt();
        let vinv = vdupq_n_f32(inv_rms);
        let mut j = 0usize;
        while j + 16 <= n {
            vst1q_f32(po.add(j), vmulq_f32(vmulq_f32(vld1q_f32(px.add(j)), vinv), vld1q_f32(pw.add(j))));
            vst1q_f32(po.add(j + 4), vmulq_f32(vmulq_f32(vld1q_f32(px.add(j + 4)), vinv), vld1q_f32(pw.add(j + 4))));
            vst1q_f32(po.add(j + 8), vmulq_f32(vmulq_f32(vld1q_f32(px.add(j + 8)), vinv), vld1q_f32(pw.add(j + 8))));
            vst1q_f32(po.add(j + 12), vmulq_f32(vmulq_f32(vld1q_f32(px.add(j + 12)), vinv), vld1q_f32(pw.add(j + 12))));
            j += 16;
        }
        while j < n {
            *po.add(j) = *px.add(j) * inv_rms * *pw.add(j);
            j += 1;
        }
        return;
    }

    #[cfg(not(target_arch = "aarch64"))]
    {
        let mut sum_sq = 0.0f32;
        for &v in x {
            sum_sq += v * v;
        }
        let inv_rms = 1.0f32 / (sum_sq / (n as f32) + eps).sqrt();
        for i in 0..n {
            out[i] = x[i] * inv_rms * weight[i];
        }
    }
}

/// In-place RMSNorm: `x[i] = x[i] / sqrt(mean(x^2) + eps) * weight[i]` (used for QK-Norm per head).
#[inline]
pub fn rmsnorm_inplace(x: &mut [f32], weight: &[f32], eps: f32) {
    let n = x.len();
    assert_eq!(weight.len(), n);
    let mut sum_sq = 0.0f32;
    for &v in x.iter() {
        sum_sq += v * v;
    }
    let inv_rms = 1.0f32 / (sum_sq / (n as f32) + eps).sqrt();
    for i in 0..n {
        x[i] = x[i] * inv_rms * weight[i];
    }
}

/// Batched RMSNorm over `batch` contiguous rows of length `hidden`.
pub fn rmsnorm_batch(x: &[f32], weight: &[f32], hidden: usize, eps: f32, out: &mut [f32]) {
    assert!(hidden > 0 && x.len().is_multiple_of(hidden));
    assert_eq!(x.len(), out.len());
    assert_eq!(weight.len(), hidden);
    let batch = x.len() / hidden;
    for b in 0..batch {
        rmsnorm(
            &x[b * hidden..(b + 1) * hidden],
            weight,
            eps,
            &mut out[b * hidden..(b + 1) * hidden],
        );
    }
}

/// Fused SwiGLU: `out[i] = silu(gate[i]) * up[i]`.
#[inline]
pub fn silu_mul(gate: &[f32], up: &[f32], out: &mut [f32]) {
    let n = gate.len();
    assert_eq!(up.len(), n);
    assert_eq!(out.len(), n);
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let pg = gate.as_ptr();
        let pu = up.as_ptr();
        let po = out.as_mut_ptr();
        let one = vdupq_n_f32(1.0_f32);
        let mut i = 0usize;
        while i + 4 <= n {
            let g = vld1q_f32(pg.add(i));
            let u = vld1q_f32(pu.add(i));
            let e = neon_exp_f32x4(vnegq_f32(g));
            let sig = vdivq_f32(one, vaddq_f32(one, e));
            vst1q_f32(po.add(i), vmulq_f32(vmulq_f32(g, sig), u));
            i += 4;
        }
        while i < n {
            let g = *pg.add(i);
            let sig = 1.0f32 / (1.0f32 + (-g).exp());
            *po.add(i) = (g * sig) * *pu.add(i);
            i += 1;
        }
        return;
    }
    #[cfg(not(target_arch = "aarch64"))]
    for i in 0..n {
        let g = gate[i];
        let sig = 1.0f32 / (1.0f32 + (-g).exp());
        out[i] = (g * sig) * up[i];
    }
}

/// Parallel fused SwiGLU across `pool` for wide MLP vectors (e.g. `FF = 4864`), avoiding
/// single-threaded stalls between consecutive parallel GEMVs.
pub fn silu_mul_parallel(pool: &ClusterThreadPool, gate: &[f32], up: &[f32], out: &mut [f32]) {
    let n = gate.len();
    assert_eq!(up.len(), n);
    assert_eq!(out.len(), n);
    if n < 1024 || pool.num_threads() <= 1 {
        silu_mul(gate, up, out);
        return;
    }
    pool.parallel_chunks_mut(out, 256, |chunk, dst| {
        let start = chunk * 256;
        let end = start + dst.len();
        silu_mul(&gate[start..end], &up[start..end], dst);
    });
}

/// Precomputed Rotary Positional Embedding (RoPE) cos/sin table for positions `[0, max_seq)`.
#[derive(Debug, Clone)]
pub struct RopeTable {
    pub head_dim: usize,
    pub max_seq: usize,
    pub cos: Vec<f32>, // [max_seq, head_dim / 2]
    pub sin: Vec<f32>, // [max_seq, head_dim / 2]
}

impl RopeTable {
    pub fn new(head_dim: usize, max_seq: usize, theta: f32) -> Self {
        assert!(head_dim > 0 && head_dim.is_multiple_of(2));
        let half = head_dim / 2;
        let mut cos = vec![0.0f32; elements(max_seq, half)];
        let mut sin = vec![0.0f32; elements(max_seq, half)];
        for pos in 0..max_seq {
            for i in 0..half {
                let freq = 1.0f32 / theta.powf((2 * i) as f32 / head_dim as f32);
                let angle = (pos as f32) * freq;
                cos[pos * half + i] = angle.cos();
                sin[pos * half + i] = angle.sin();
            }
        }
        Self {
            head_dim,
            max_seq,
            cos,
            sin,
        }
    }

    /// Apply NeoX-style half-split RoPE in-place to `num_heads` contiguous heads at `pos`.
    #[inline]
    pub fn apply_inplace(&self, vec: &mut [f32], num_heads: usize, pos: usize) {
        let half = self.head_dim / 2;
        assert!(pos < self.max_seq && self.head_dim > 0 && self.head_dim.is_multiple_of(2));
        assert_eq!(self.cos.len(), elements(self.max_seq, half));
        assert_eq!(self.sin.len(), self.cos.len());
        assert_eq!(vec.len(), elements(num_heads, self.head_dim));
        let c = &self.cos[pos * half..(pos + 1) * half];
        let s = &self.sin[pos * half..(pos + 1) * half];
        for h in 0..num_heads {
            let head = &mut vec[h * self.head_dim..(h + 1) * self.head_dim];
            for i in 0..half {
                let x0 = head[i];
                let x1 = head[i + half];
                head[i] = x0 * c[i] - x1 * s[i];
                head[i + half] = x1 * c[i] + x0 * s[i];
            }
        }
    }
}

/// Branchless stack-allocated GQA Attention specialized for ultra-short sequences (`L <= 16`)
/// in Qwen3-TTS 5-layer Code Predictor!
///
/// Zero heap allocations, zero thread synchronization overhead: the entire KV cache for a
/// single Code Predictor step (`L <= 16`, `kv_heads=8`, `head_dim=128`) is only `<= 64 KB`,
/// staying 100% resident in Oryon L1/L2 cache.
///
/// Layout:
/// - `q`: `[num_heads, head_dim]`
/// - `k_cache`: `[max_seq, num_kv_heads, head_dim]`
/// - `v_cache`: `[max_seq, num_kv_heads, head_dim]`
/// - `out`: `[num_heads, head_dim]`
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn gqa_short_seq_attn(
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    seq_len: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    out: &mut [f32],
) {
    assert!((1..=16).contains(&seq_len));
    assert!(num_heads > 0 && num_kv_heads > 0 && head_dim > 0);
    assert_eq!(num_heads % num_kv_heads, 0);
    assert_eq!(q.len(), elements(num_heads, head_dim));
    assert_eq!(out.len(), q.len());
    let needed = elements(seq_len, elements(num_kv_heads, head_dim));
    assert!(k_cache.len() >= needed && v_cache.len() >= needed);
    let group_size = num_heads / num_kv_heads;
    let inv_sqrt_d = 1.0f32 / (head_dim as f32).sqrt();
    let kv_step_stride = num_kv_heads * head_dim;

    let mut scores = [0.0f32; 16];

    for h in 0..num_heads {
        let kv_h = h / group_size;
        let q_head = &q[h * head_dim..(h + 1) * head_dim];
        let out_head = &mut out[h * head_dim..(h + 1) * head_dim];

        // 1. Dot products Q · K[t] for t in 0..seq_len
        let mut max_score = f32::NEG_INFINITY;
        for t in 0..seq_len {
            let k_head = &k_cache[t * kv_step_stride + kv_h * head_dim..][..head_dim];
            let mut dot = 0.0f32;
            for d in 0..head_dim {
                dot += q_head[d] * k_head[d];
            }
            let sc = dot * inv_sqrt_d;
            scores[t] = sc;
            if sc > max_score {
                max_score = sc;
            }
        }

        // 2. Numerically stable inline Softmax over `seq_len <= 16`
        let mut sum_exp = 0.0f32;
        for sc in &mut scores[..seq_len] {
            let e = (*sc - max_score).exp();
            *sc = e;
            sum_exp += e;
        }
        let inv_sum = 1.0f32 / sum_exp;
        for sc in &mut scores[..seq_len] {
            *sc *= inv_sum;
        }

        // 3. Weighted sum over V[t]
        out_head.fill(0.0);
        for t in 0..seq_len {
            let w = scores[t];
            let v_head = &v_cache[t * kv_step_stride + kv_h * head_dim..][..head_dim];
            for d in 0..head_dim {
                out_head[d] += w * v_head[d];
            }
        }
    }
}

/// Parallel `Q8_0_G32` MatMul (`dst[M, N] = lhs[M, K] * W_q8[N, K]^T`) for Code Predictor
/// 15 `lm_head` projections and sensitive `v_proj`/`down_proj` layers.
pub fn matmul_q8_g32(
    pool: &ClusterThreadPool,
    m: usize,
    lhs_f32: &[f32],
    weight: &CanonicalQ8G32,
    dst_f32: &mut [f32],
) {
    matmul_q8_g32_view(pool, m, lhs_f32, weight.as_view(), dst_f32);
}

/// Zero-copy borrowed-weight variant of `matmul_q8_g32` operating directly on `mmap`'d `.qtts` slices.
///
/// Packs LHS once per call into symmetric per-block INT8 (`bl=32`, zero-point = 0) using a
/// zero-allocation stack fast path for typical decode batches (`m * k <= 32 KiB`), then dispatches
/// N-column slices across `pool` into the ARM64 NEON `vdotq_s32` C microkernel (or exact portable C).
pub fn matmul_q8_g32_view(
    pool: &ClusterThreadPool,
    m: usize,
    lhs_f32: &[f32],
    weight: CanonicalQ8G32View<'_>,
    dst_f32: &mut [f32],
) {
    let n = weight.n;
    let k = weight.k;
    let bl = weight.group_size;
    assert!(
        k > 0
            && bl > 0
            && bl.is_multiple_of(32)
            && k.is_multiple_of(bl)
            && bl <= i32::MAX as usize / (128 * 128)
    );
    let blocks_per_row = k / bl;
    assert!(weight.quants_i8.len() >= elements(n, k));
    assert!(weight.scales_bf16.len() >= elements(n, blocks_per_row));
    assert_eq!(lhs_f32.len(), elements(m, k));
    assert_eq!(dst_f32.len(), elements(m, n));
    if m == 0 || n == 0 {
        return;
    }

    const STACK_Q8_CAP: usize = 32 * 1024;
    const STACK_SC_CAP: usize = 1024;
    let need_q8 = elements(m, k);
    let need_sc = elements(m, blocks_per_row);

    let mut stack_q8 = MaybeUninit::<[i8; STACK_Q8_CAP]>::uninit();
    let mut stack_sc = MaybeUninit::<[f32; STACK_SC_CAP]>::uninit();
    let mut heap_q8: Vec<i8> = Vec::new();
    let mut heap_sc: Vec<f32> = Vec::new();

    let (lhs_q8_ptr, lhs_sc_ptr): (*mut i8, *mut f32) =
        if need_q8 <= STACK_Q8_CAP && need_sc <= STACK_SC_CAP {
            (
                stack_q8.as_mut_ptr() as *mut i8,
                stack_sc.as_mut_ptr() as *mut f32,
            )
        } else {
            heap_q8.resize(need_q8, 0);
            heap_sc.resize(need_sc, 0.0);
            (heap_q8.as_mut_ptr(), heap_sc.as_mut_ptr())
        };

    // Pack LHS once prior to parallel N-column slicing.
    let rc_pack = unsafe {
        voice_kai_quantize_lhs_q8_g32(m, k, bl, lhs_f32.as_ptr(), lhs_q8_ptr, lhs_sc_ptr)
    };
    assert_eq!(rc_pack, 0, "voice_kai_quantize_lhs_q8_g32 failed");

    let lhs_q8_addr = lhs_q8_ptr as usize;
    let lhs_sc_addr = lhs_sc_ptr as usize;
    let rhs_q8_addr = weight.quants_i8.as_ptr() as usize;
    let rhs_sc_addr = weight.scales_bf16.as_ptr() as usize;
    let dst_addr = dst_f32.as_mut_ptr() as usize;
    let grain = if n >= 64 { 16 } else { 4 };
    let features = runtime_features();
    // The i8mm tail uses SDOT too. SME2 alone guarantees neither.
    let mut kernel =
        voice_kai_matmul_q8_g32_slice as unsafe extern "C" fn(_, _, _, _, _, _, _, _, _, _, _) -> _;
    #[cfg(target_arch = "aarch64")]
    if features.arm_dotprod {
        kernel = voice_kai_matmul_q8_g32_dotprod_slice;
    }
    if m >= 2 && features.arm_i8mm && features.arm_dotprod {
        kernel = voice_kai_matmul_q8_g32_i8mm_slice;
    }

    pool.parallel_for(n, grain, |n_start, n_end| {
        let n_count = n_end - n_start;
        // Safety: each worker writes disjoint columns `[n_start, n_end)` of every row in `dst_f32`.
        let rc = unsafe {
            kernel(
                m,
                n_start,
                n_count,
                k,
                bl,
                lhs_q8_addr as *const i8,
                lhs_sc_addr as *const f32,
                rhs_q8_addr as *const i8,
                rhs_sc_addr as *const u16,
                dst_addr as *mut f32,
                n,
            )
        };
        assert_eq!(rc, 0, "voice_kai_matmul_q8_g32_slice failed");
    });
}

/// Reusable LHS quantization scratch buffers for zero-allocation batched `Q8_0_G32` MatMul
/// (allows sharing one LHS quantization across sibling projections such as Q/K/V and Gate/Up).
#[derive(Default)]
pub struct Q8LhsScratch {
    q8: Vec<i8>,
    scales: Vec<f32>,
    m: usize,
    k: usize,
    bl: usize,
}

impl Q8LhsScratch {
    pub fn with_capacity(max_m: usize, max_k: usize, bl: usize) -> Self {
        let blocks = max_k.checked_div(bl).unwrap_or(0);
        Self {
            q8: Vec::with_capacity(elements(max_m, max_k)),
            scales: Vec::with_capacity(elements(max_m, blocks)),
            m: 0,
            k: 0,
            bl: 0,
        }
    }
}

/// Quantize `lhs_f32[M, K]` once into reusable [`Q8LhsScratch`] buffers (`bl=32`, symmetric INT8).
pub fn quantize_lhs_q8_g32(
    m: usize,
    k: usize,
    bl: usize,
    lhs_f32: &[f32],
    scratch: &mut Q8LhsScratch,
) {
    assert!(
        k > 0
            && bl > 0
            && bl.is_multiple_of(32)
            && k.is_multiple_of(bl)
            && bl <= i32::MAX as usize / (128 * 128)
    );
    assert_eq!(lhs_f32.len(), elements(m, k));
    scratch.m = m;
    scratch.k = k;
    scratch.bl = bl;
    if m == 0 {
        return;
    }
    let need_q8 = elements(m, k);
    let need_sc = elements(m, k / bl);
    if scratch.q8.len() < need_q8 {
        scratch.q8.resize(need_q8, 0);
    }
    if scratch.scales.len() < need_sc {
        scratch.scales.resize(need_sc, 0.0);
    }
    let rc_pack = unsafe {
        voice_kai_quantize_lhs_q8_g32(
            m,
            k,
            bl,
            lhs_f32.as_ptr(),
            scratch.q8.as_mut_ptr(),
            scratch.scales.as_mut_ptr(),
        )
    };
    assert_eq!(rc_pack, 0, "voice_kai_quantize_lhs_q8_g32 failed");
}

/// Zero-allocation `Q8_0_G32` MatMul using a pre-quantized [`Q8LhsScratch`] from
/// [`quantize_lhs_q8_g32`] and a zero-copy `mmap`'d [`CanonicalQ8G32View`].
pub fn matmul_q8_g32_prequant(
    pool: &ClusterThreadPool,
    scratch: &Q8LhsScratch,
    weight: CanonicalQ8G32View<'_>,
    dst_f32: &mut [f32],
) {
    let m = scratch.m;
    let n = weight.n;
    let k = weight.k;
    let bl = weight.group_size;
    assert_eq!(scratch.k, k);
    assert_eq!(scratch.bl, bl);
    assert!(
        k > 0
            && bl > 0
            && bl.is_multiple_of(32)
            && k.is_multiple_of(bl)
            && bl <= i32::MAX as usize / (128 * 128)
    );
    let blocks_per_row = k / bl;
    assert!(weight.quants_i8.len() >= elements(n, k));
    assert!(weight.scales_bf16.len() >= elements(n, blocks_per_row));
    assert_eq!(dst_f32.len(), elements(m, n));
    if m == 0 || n == 0 {
        return;
    }

    let lhs_q8_addr = scratch.q8.as_ptr() as usize;
    let lhs_sc_addr = scratch.scales.as_ptr() as usize;
    let rhs_q8_addr = weight.quants_i8.as_ptr() as usize;
    let rhs_sc_addr = weight.scales_bf16.as_ptr() as usize;
    let dst_addr = dst_f32.as_mut_ptr() as usize;
    let grain = if n >= 64 { 16 } else { 4 };
    let features = runtime_features();
    let mut kernel =
        voice_kai_matmul_q8_g32_slice as unsafe extern "C" fn(_, _, _, _, _, _, _, _, _, _, _) -> _;
    #[cfg(target_arch = "aarch64")]
    if features.arm_dotprod {
        kernel = voice_kai_matmul_q8_g32_dotprod_slice;
    }
    if m >= 2 && features.arm_i8mm && features.arm_dotprod {
        kernel = voice_kai_matmul_q8_g32_i8mm_slice;
    }

    pool.parallel_for(n, grain, |n_start, n_end| {
        let n_count = n_end - n_start;
        let rc = unsafe {
            kernel(
                m,
                n_start,
                n_count,
                k,
                bl,
                lhs_q8_addr as *const i8,
                lhs_sc_addr as *const f32,
                rhs_q8_addr as *const i8,
                rhs_sc_addr as *const u16,
                dst_addr as *mut f32,
                n,
            )
        };
        assert_eq!(rc, 0, "voice_kai_matmul_q8_g32_slice failed");
    });
}

/// Fused Snake activation used in Qwen3-TTS `Code2Wav` (BigVGAN/Mimi-derived Vocoder):
/// `y[c, t] = x[c, t] + (1 / alpha[c]) * sin^2(alpha[c] * x[c, t])`.
/// Always kept in FP32 accumulation to prevent metallic high-frequency artifacts.
pub fn snake_activation_inplace(data: &mut [f32], channels: usize, frames: usize, alpha: &[f32]) {
    assert_eq!(data.len(), elements(channels, frames));
    assert_eq!(alpha.len(), channels);
    for c in 0..channels {
        let a = alpha[c];
        let inv_a = if a.abs() > 1e-8 { 1.0 / a } else { 0.0 };
        let row = &mut data[c * frames..(c + 1) * frames];
        for v in row.iter_mut() {
            let s = (a * *v).sin();
            *v += inv_a * s * s;
        }
    }
}

/// Streaming Causal 1D Convolution (`[C_in, T] -> [C_out, T]`) with left-only causal padding.
/// `weight`: `[C_out, C_in, kernel_size]`, `bias`: optional `[C_out]`.
#[allow(clippy::too_many_arguments)]
pub fn causal_conv1d(
    input: &[f32],
    c_in: usize,
    frames: usize,
    weight: &[f32],
    bias: Option<&[f32]>,
    c_out: usize,
    kernel_size: usize,
    dilation: usize,
    output: &mut [f32],
) {
    assert!(kernel_size > 0 && (kernel_size - 1).checked_mul(dilation).is_some());
    if let Some(b) = bias {
        assert!(b.len() >= c_out);
    }
    assert_eq!(input.len(), elements(c_in, frames));
    assert_eq!(weight.len(), elements(elements(c_out, c_in), kernel_size));
    assert_eq!(output.len(), elements(c_out, frames));

    for oc in 0..c_out {
        let b_val = bias.map_or(0.0, |b| b[oc]);
        let out_row = &mut output[oc * frames..(oc + 1) * frames];
        for t in 0..frames {
            let mut acc = b_val;
            for ic in 0..c_in {
                let in_row = &input[ic * frames..(ic + 1) * frames];
                let w_row = &weight[(oc * c_in + ic) * kernel_size..][..kernel_size];
                for (k, &w) in w_row.iter().enumerate() {
                    let tap = (kernel_size - 1 - k) * dilation;
                    if t >= tap {
                        acc += in_row[t - tap] * w;
                    }
                }
            }
            out_row[t] = acc;
        }
    }
}

/// Multi-threaded, NEON-accelerated strided NT SGEMM (`FP32` activations × `FP32` weights):
/// `C[r * c_stride + col] = beta * C[...] + dot(A[r, ..k], B[col, ..k]) + bias[col]`.
#[allow(clippy::too_many_arguments)]
pub fn sgemm_nt_f32_f32(
    pool: &ClusterThreadPool,
    m: usize,
    n: usize,
    k: usize,
    a: &[f32],
    a_stride: usize,
    b: &[f32],
    b_stride: usize,
    bias: Option<&[f32]>,
    c: &mut [f32],
    c_stride: usize,
    beta: f32,
) {
    if m == 0 || n == 0 {
        return;
    }
    check_stride(c.len(), m, n, c_stride);
    if let Some(bv) = bias {
        assert!(bv.len() >= n);
    }
    if k == 0 {
        for row in c.chunks_mut(c_stride).take(m) {
            for (col, value) in row[..n].iter_mut().enumerate() {
                *value = bias.map_or(0., |v| v[col]) + if beta == 0. { 0. } else { beta * *value };
            }
        }
        return;
    }
    check_stride(a.len(), m, k, a_stride);
    check_stride(b.len(), n, k, b_stride);

    let a_addr = a.as_ptr() as usize;
    let b_addr = b.as_ptr() as usize;
    let c_addr = c.as_mut_ptr() as usize;
    let bias_addr = bias.map_or(0usize, |s| s.as_ptr() as usize);
    let threads = pool.num_threads();

    let call_slice = |m_start: usize, m_count: usize, n_start: usize, n_count: usize| {
        let a_ptr = unsafe { (a_addr as *const f32).add(m_start * a_stride) };
        let b_ptr = b_addr as *const f32;
        let c_ptr = unsafe { (c_addr as *mut f32).add(m_start * c_stride) };
        let rc = unsafe {
            if bias_addr == 0 {
                voice_kai_sgemm_nt_f32_f32_slice(
                    m_count, n_start, n_count, k, a_ptr, a_stride, b_ptr, b_stride, c_ptr,
                    c_stride, beta,
                )
            } else {
                voice_kai_sgemm_nt_f32_f32_bias_slice(
                    m_count,
                    n_start,
                    n_count,
                    k,
                    a_ptr,
                    a_stride,
                    b_ptr,
                    b_stride,
                    bias_addr as *const f32,
                    c_ptr,
                    c_stride,
                    beta,
                )
            }
        };
        assert_eq!(rc, 0, "voice_kai_sgemm_nt_f32_f32 failed");
    };

    if threads <= 1 || (m < 8 && n < 8) {
        call_slice(0, m, 0, n);
        return;
    }

    let split_m = m >= threads * 8 || n < threads * 16;
    if split_m {
        let raw_grain = (m / threads).clamp(8, 256);
        let grain = (raw_grain / 8 * 8).max(8);
        pool.parallel_for(m, grain, |m_start, m_end| {
            call_slice(m_start, m_end - m_start, 0, n);
        });
    } else {
        let grain = ((n / (threads * 2)) / 16 * 16).clamp(16, 64);
        pool.parallel_for(n, grain, |n_start, n_end| {
            call_slice(0, m, n_start, n_end - n_start);
        });
    }
}

/// Multi-threaded, ARMv8.2-FP16 NEON-accelerated strided NT SGEMM (`FP32` activations × `FP16` weights):
/// `C[r * c_stride + col] = beta * C[...] + dot(A[r, ..k], f16_to_f32(B_f16[col, ..k])) + bias[col]`.
///
/// Directly reads IEEE-754 `u16` FP16 weights with native ARM64 `vcvt_f32_f16`, cutting weight
/// memory bandwidth in half and eliminating scalar FP16 decoding overhead in `Code2Wav`.
#[allow(clippy::too_many_arguments)]
pub fn sgemm_nt_f32_f16(
    pool: &ClusterThreadPool,
    m: usize,
    n: usize,
    k: usize,
    a: &[f32],
    a_stride: usize,
    b_f16: &[u16],
    b_stride: usize,
    bias: Option<&[f32]>,
    c: &mut [f32],
    c_stride: usize,
    beta: f32,
) {
    if m == 0 || n == 0 {
        return;
    }
    check_stride(c.len(), m, n, c_stride);
    if let Some(bv) = bias {
        assert!(bv.len() >= n);
    }
    if k == 0 {
        for row in c.chunks_mut(c_stride).take(m) {
            for (col, value) in row[..n].iter_mut().enumerate() {
                *value = bias.map_or(0., |v| v[col]) + if beta == 0. { 0. } else { beta * *value };
            }
        }
        return;
    }
    check_stride(a.len(), m, k, a_stride);
    check_stride(b_f16.len(), n, k, b_stride);

    let a_addr = a.as_ptr() as usize;
    let b_addr = b_f16.as_ptr() as usize;
    let c_addr = c.as_mut_ptr() as usize;
    let bias_addr = bias.map_or(0usize, |s| s.as_ptr() as usize);
    let threads = pool.num_threads();

    let call_slice = |m_start: usize, m_count: usize, n_start: usize, n_count: usize| {
        let a_ptr = unsafe { (a_addr as *const f32).add(m_start * a_stride) };
        let b_ptr = b_addr as *const u16;
        let c_ptr = unsafe { (c_addr as *mut f32).add(m_start * c_stride) };
        #[cfg(target_arch = "aarch64")]
        if runtime_features().arm_fp16 && m_count >= 4 && n_count >= 16 {
            let rc = unsafe {
                voice_kai_sgemm_nt_f32_f16_native_slice(
                    m_count,
                    n_start,
                    n_count,
                    k,
                    a_ptr,
                    a_stride,
                    b_ptr,
                    b_stride,
                    bias_addr as *const f32,
                    c_ptr,
                    c_stride,
                    beta,
                )
            };
            assert_eq!(rc, 0, "native FP16 SGEMM failed");
            return;
        }
        let rc = unsafe {
            if bias_addr == 0 {
                voice_kai_sgemm_nt_f32_f16_slice(
                    m_count, n_start, n_count, k, a_ptr, a_stride, b_ptr, b_stride, c_ptr,
                    c_stride, beta,
                )
            } else {
                voice_kai_sgemm_nt_f32_f16_bias_slice(
                    m_count,
                    n_start,
                    n_count,
                    k,
                    a_ptr,
                    a_stride,
                    b_ptr,
                    b_stride,
                    bias_addr as *const f32,
                    c_ptr,
                    c_stride,
                    beta,
                )
            }
        };
        assert_eq!(rc, 0, "voice_kai_sgemm_nt_f32_f16 failed");
    };

    if threads <= 1 || (m < 8 && n < 8) {
        call_slice(0, m, 0, n);
        return;
    }

    let split_m = m >= threads * 8 || n < threads * 16;
    if split_m {
        let raw_grain = (m / threads).clamp(8, 256);
        let grain = (raw_grain / 8 * 8).max(8);
        pool.parallel_for(m, grain, |m_start, m_end| {
            call_slice(m_start, m_end - m_start, 0, n);
        });
    } else {
        let grain = ((n / (threads * 2)) / 16 * 16).clamp(16, 64);
        pool.parallel_for(n, grain, |n_start, n_end| {
            call_slice(0, m, n_start, n_end - n_start);
        });
    }
}

/// Returns `true` if this CPU supports the hardware ARMv8.6-A `i8mm` (`SMMLA`) W8A8 GEMM path.
#[inline]
pub fn has_arm_i8mm_w8a8() -> bool {
    let f = runtime_features();
    f.arm_i8mm && f.arm_dotprod
}

/// Quantize `a_f32[m, k]` (`k % 16 == 0`) per-row into symmetric `int8` (`a_q8[m, k]`) and
/// `a_scales[m]`. Parallelizes across `pool` for large `m`.
pub fn quantize_rows_i8(
    pool: &ClusterThreadPool,
    m: usize,
    k: usize,
    a_f32: &[f32],
    a_q8_out: &mut [i8],
    a_scales_out: &mut [f32],
) {
    assert!(k > 0 && k.is_multiple_of(16));
    assert_eq!(a_f32.len(), elements(m, k));
    assert_eq!(a_q8_out.len(), elements(m, k));
    assert_eq!(a_scales_out.len(), m);
    if m == 0 {
        return;
    }
    let threads = pool.num_threads();
    if threads <= 1 || m < 128 {
        let rc = unsafe {
            voice_kai_quantize_rows_i8(
                m,
                k,
                a_f32.as_ptr(),
                a_q8_out.as_mut_ptr(),
                a_scales_out.as_mut_ptr(),
            )
        };
        assert_eq!(rc, 0, "voice_kai_quantize_rows_i8 failed");
        return;
    }
    let src_addr = a_f32.as_ptr() as usize;
    let dst_addr = a_q8_out.as_mut_ptr() as usize;
    let sc_addr = a_scales_out.as_mut_ptr() as usize;
    let grain = (m / (threads * 2)).clamp(32, 256);
    pool.parallel_for(m, grain, |r0, r1| {
        let rc = unsafe {
            voice_kai_quantize_rows_i8(
                r1 - r0,
                k,
                (src_addr as *const f32).add(r0 * k),
                (dst_addr as *mut i8).add(r0 * k),
                (sc_addr as *mut f32).add(r0),
            )
        };
        assert_eq!(rc, 0, "voice_kai_quantize_rows_i8 slice failed");
    });
}

/// Pack row-major per-channel INT8 weights `[n, k]` (`n % 8 == 0`, `k % 16 == 0`) into the
/// sequential cache-line `[n/8][k/8][64B]` layout expected by `sgemm_nt_w8a8`.
pub fn pack_b_w8_smmla(n: usize, k: usize, b_nxk: &[i8], b_packed_out: &mut [i8]) {
    assert!(n > 0 && n.is_multiple_of(8) && k > 0 && k.is_multiple_of(16));
    assert_eq!(b_nxk.len(), elements(n, k));
    assert_eq!(b_packed_out.len(), elements(n, k));
    let rc = unsafe { voice_kai_pack_b_w8_smmla(n, k, b_nxk.as_ptr(), b_packed_out.as_mut_ptr()) };
    assert_eq!(rc, 0, "voice_kai_pack_b_w8_smmla failed");
}

/// Multi-threaded W8A8 NT GEMM using pure-INT32-loop `6x8` ARMv8.6-A `i8mm SMMLA` (`vmmlaq_s32`)
/// when available (and exact portable reference otherwise).
///
/// Computes `C[r * c_stride + col] = beta * C[...] + (a_scales[r] * b_scales[col]) * dot(a_q8[r], b[col]) + bias[col]`.
#[allow(clippy::too_many_arguments)]
pub fn sgemm_nt_w8a8(
    pool: &ClusterThreadPool,
    m: usize,
    n: usize,
    k: usize,
    a_q8: &[i8],
    a_scales: &[f32],
    b_packed: &[i8],
    b_scales: &[f32],
    bias: Option<&[f32]>,
    c: &mut [f32],
    c_stride: usize,
    beta: f32,
) {
    assert!(n > 0 && n.is_multiple_of(8) && k > 0 && k.is_multiple_of(16));
    // Even a public caller using -128 for both operands must fit an int32 dot product.
    assert!(k <= i32::MAX as usize / (128 * 128), "W8A8 accumulation overflow");
    assert_eq!(a_q8.len(), elements(m, k));
    assert_eq!(a_scales.len(), m);
    assert_eq!(b_packed.len(), elements(n, k));
    assert_eq!(b_scales.len(), n);
    if let Some(bv) = bias {
        assert!(bv.len() >= n);
    }
    if m == 0 {
        return;
    }

    check_stride(c.len(), m, n, c_stride);
    let features = runtime_features();
    let kernel = if features.arm_i8mm && features.arm_dotprod {
        voice_kai_sgemm_nt_w8a8_i8mm_slice
    } else {
        voice_kai_sgemm_nt_w8a8_portable_slice
    };

    let a_addr = a_q8.as_ptr() as usize;
    let as_addr = a_scales.as_ptr() as usize;
    let b_addr = b_packed.as_ptr() as usize;
    let bs_addr = b_scales.as_ptr() as usize;
    let c_addr = c.as_mut_ptr() as usize;
    let bias_addr = bias.map_or(0usize, |s| s.as_ptr() as usize);
    let threads = pool.num_threads();

    let call_slice = |m_start: usize, m_count: usize, n_start: usize, n_count: usize| {
        let rc = unsafe {
            kernel(
                m_count,
                n_start,
                n_count,
                k,
                (a_addr as *const i8).add(m_start * k),
                (as_addr as *const f32).add(m_start),
                b_addr as *const i8,
                bs_addr as *const f32,
                bias_addr as *const f32,
                (c_addr as *mut f32).add(m_start * c_stride),
                c_stride,
                beta,
            )
        };
        assert_eq!(rc, 0, "voice_kai_sgemm_nt_w8a8 failed");
    };

    if threads <= 1 || (m < 12 && n < 16) {
        call_slice(0, m, 0, n);
        return;
    }

    let split_m = m >= threads * 12 || n < threads * 16;
    if split_m {
        let raw_grain = (m / threads).clamp(12, 288);
        let grain = ((raw_grain / 6) * 6).max(6);
        pool.parallel_for(m, grain, |m_start, m_end| {
            call_slice(m_start, m_end - m_start, 0, n);
        });
    } else {
        let grain = ((n / (threads * 2)) / 8 * 8).clamp(8, 64);
        pool.parallel_for(n, grain, |n_start, n_end| {
            call_slice(0, m, n_start, n_end - n_start);
        });
    }
}

/// Multi-threaded, NEON-vectorized time-major `SnakeBeta` activation (out-of-place):
/// `dst[t, ch] = src[t, ch] + inv_beta[ch] * sin^2(src[t, ch] * alpha_exp[ch])`.
pub fn snake_beta_time_major(
    pool: &ClusterThreadPool,
    src: &[f32],
    dst: &mut [f32],
    frames: usize,
    alpha_exp: &[f32],
    inv_beta: &[f32],
) {
    let channels = alpha_exp.len();
    assert_eq!(inv_beta.len(), channels);
    assert_eq!(src.len(), elements(frames, channels));
    assert_eq!(dst.len(), elements(frames, channels));
    if frames == 0 || channels == 0 {
        return;
    }
    let src_addr = src.as_ptr() as usize;
    let dst_addr = dst.as_mut_ptr() as usize;
    let a_addr = alpha_exp.as_ptr() as usize;
    let b_addr = inv_beta.as_ptr() as usize;
    let grain = (4096 / channels).max(1);

    pool.parallel_for(frames, grain, |t_start, t_end| {
        let rc = unsafe {
            voice_kai_snake_beta_f32(
                (src_addr as *const f32).add(t_start * channels),
                (dst_addr as *mut f32).add(t_start * channels),
                t_end - t_start,
                channels,
                a_addr as *const f32,
                b_addr as *const f32,
            )
        };
        assert_eq!(rc, 0, "voice_kai_snake_beta_f32 failed");
    });
}

/// Multi-threaded, NEON-vectorized time-major `SnakeBeta` activation (in-place).
pub fn snake_beta_inplace_time_major(
    pool: &ClusterThreadPool,
    data: &mut [f32],
    frames: usize,
    alpha_exp: &[f32],
    inv_beta: &[f32],
) {
    let channels = alpha_exp.len();
    assert_eq!(inv_beta.len(), channels);
    assert_eq!(data.len(), elements(frames, channels));
    if frames == 0 || channels == 0 {
        return;
    }
    let data_addr = data.as_mut_ptr() as usize;
    let a_addr = alpha_exp.as_ptr() as usize;
    let b_addr = inv_beta.as_ptr() as usize;
    let grain = (4096 / channels).max(1);

    pool.parallel_for(frames, grain, |t_start, t_end| {
        let ptr = unsafe { (data_addr as *mut f32).add(t_start * channels) };
        let rc = unsafe {
            voice_kai_snake_beta_f32(
                ptr as *const f32,
                ptr,
                t_end - t_start,
                channels,
                a_addr as *const f32,
                b_addr as *const f32,
            )
        };
        assert_eq!(rc, 0, "voice_kai_snake_beta_f32 failed");
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_seq_gqa_attention_is_normalized_and_exact() {
        let num_heads = 4;
        let num_kv_heads = 2;
        let head_dim = 8;
        let seq_len = 5;
        let q = vec![0.5f32; num_heads * head_dim];
        let mut k = vec![0.0f32; seq_len * num_kv_heads * head_dim];
        let mut v = vec![0.0f32; seq_len * num_kv_heads * head_dim];
        for t in 0..seq_len {
            for i in 0..(num_kv_heads * head_dim) {
                k[t * num_kv_heads * head_dim + i] = (t as f32 + 1.0) * 0.1;
                v[t * num_kv_heads * head_dim + i] = (t as f32) * 2.0;
            }
        }
        let mut out = vec![0.0f32; num_heads * head_dim];
        gqa_short_seq_attn(
            &q,
            &k,
            &v,
            seq_len,
            num_heads,
            num_kv_heads,
            head_dim,
            &mut out,
        );
        // Since keys increase monotonically with t and q > 0, attention weights skew toward larger v.
        assert!(out[0] > 4.0 && out[0] < 8.0);
        // Heads sharing the same kv group with identical q must match identically.
        assert!((out[0] - out[head_dim]).abs() < 1e-6);
    }

    #[test]
    fn snake_and_causal_conv1d_behave_causally() {
        let mut x = vec![0.5f32, -0.5, 1.0, 0.0];
        snake_activation_inplace(&mut x, 2, 2, &[1.0, 2.0]);
        assert!(x[0] > 0.5);
        assert!((x[3] - 0.0).abs() < 1e-6);

        let inp = vec![1.0f32, 2.0, 3.0, 4.0]; // C_in=1, T=4
        let w = vec![0.5f32, 1.0]; // kernel=2: w[0]*x[t-1] + w[1]*x[t]
        let mut out = vec![0.0f32; 4];
        causal_conv1d(&inp, 1, 4, &w, None, 1, 2, 1, &mut out);
        assert_eq!(out, vec![1.0, 2.5, 4.0, 5.5]);
    }

    #[test]
    fn matmul_q8_g32_matches_fp32_reference_for_m1_and_m4() {
        use crate::thread_pool::ClusterRole;
        use crate::topology::DeviceProfile;

        let profile = DeviceProfile::probe();
        let pool = ClusterThreadPool::for_role(&profile, ClusterRole::PerfSteady, Some(4));

        // Test both aligned N=128 and tail-column N=67 (exercises 4-col vector + 1-col tail paths)
        for &(n, k) in &[(128usize, 256usize), (67usize, 128usize)] {
            let weights: Vec<f32> = (0..n * k)
                .map(|i| (((i * 37 + 11) % 103) as f32 / 51.0) - 1.0)
                .collect();
            let q8 = CanonicalQ8G32::quantize_from_f32(&weights, n, k, 32);

            for m in [1usize, 2usize, 3usize, 4usize] {
                let lhs: Vec<f32> = (0..m * k)
                    .map(|i| (((i * 23 + 5) % 89) as f32 / 44.0) - 1.0)
                    .collect();
                let mut out = vec![0.0f32; m * n];
                matmul_q8_g32(&pool, m, &lhs, &q8, &mut out);

                let mut ref_fp32 = vec![0.0f32; m * n];
                for row in 0..m {
                    for col in 0..n {
                        let mut acc = 0.0f32;
                        for kk in 0..k {
                            acc += lhs[row * k + kk] * weights[col * k + kk];
                        }
                        ref_fp32[row * n + col] = acc;
                    }
                }

                let mut dot = 0.0f64;
                let mut na = 0.0f64;
                let mut nb = 0.0f64;
                for (&a, &b) in ref_fp32.iter().zip(out.iter()) {
                    dot += (a as f64) * (b as f64);
                    na += (a as f64) * (a as f64);
                    nb += (b as f64) * (b as f64);
                }
                let cos = dot / (na.sqrt() * nb.sqrt());
                assert!(
                    cos > 0.999,
                    "Q8_0_G32 matmul (n={n}, k={k}, m={m}) cosine_sim too low: {cos}"
                );
            }

            // Replicated M=4 input must match M=1 per lane within 1e-5
            let lhs1: Vec<f32> = (0..k).map(|i| ((i as f32) * 0.13).sin()).collect();
            let mut out1 = vec![0.0f32; n];
            matmul_q8_g32(&pool, 1, &lhs1, &q8, &mut out1);

            let mut lhs4 = Vec::with_capacity(4 * k);
            for _ in 0..4 {
                lhs4.extend_from_slice(&lhs1);
            }
            let mut out4 = vec![0.0f32; 4 * n];
            matmul_q8_g32(&pool, 4, &lhs4, &q8, &mut out4);
            for b in 0..4 {
                for col in 0..n {
                    let diff = (out4[b * n + col] - out1[col]).abs();
                    assert!(
                        diff < 1e-5,
                        "M=4 lane {b} col {col} diverged from M=1: diff={diff}"
                    );
                }
            }
        }
    }

    #[test]
    fn sgemm_nt_f32_f32_and_f16_match_scalar_reference_within_1e4() {
        use crate::quant::{f16_from_f32, f16_to_f32};
        use crate::thread_pool::ClusterRole;
        use crate::topology::DeviceProfile;

        let profile = DeviceProfile::probe();
        let pool = ClusterThreadPool::for_role(&profile, ClusterRole::PerfSteady, Some(4));

        // Cover large blocked 8x8 path (M>=8, N>=8, K>256), unaligned tails, small M<8, and N=1.
        let cases = [
            (32usize, 24usize, 300usize, 304usize, 28usize, 48usize),
            (13usize, 19usize, 37usize, 37usize, 19usize, 38usize),
            (3usize, 17usize, 65usize, 65usize, 17usize, 17usize),
            (19usize, 1usize, 96usize, 96usize, 1usize, 3usize),
        ];

        for &(m, n, k, a_stride, c_stride_tight, c_stride_wide) in &cases {
            let a: Vec<f32> = (0..m * a_stride)
                .map(|i| (((i * 29 + 7) % 101) as f32 / 50.0) - 1.0)
                .collect();
            let b_raw: Vec<f32> = (0..n * k)
                .map(|i| (((i * 31 + 13) % 97) as f32 / 48.0) - 1.0)
                .collect();
            let b_f16: Vec<u16> = b_raw.iter().map(|&v| f16_from_f32(v)).collect();
            let b_f16_deq: Vec<f32> = b_f16.iter().map(|&h| f16_to_f32(h)).collect();
            let bias: Vec<f32> = (0..n).map(|i| (i as f32) * 0.03 - 0.25).collect();

            for &(c_stride, beta, use_bias) in &[
                (c_stride_tight, 0.0f32, false),
                (c_stride_wide, 0.0f32, true),
                (c_stride_wide, 1.0f32, false),
                (c_stride_wide, 1.0f32, true),
                (c_stride_tight, 0.5f32, true),
            ] {
                let c_init: Vec<f32> = (0..m * c_stride)
                    .map(|i| ((i as f32) * 0.11).sin() * 0.5)
                    .collect();

                // 1. Test sgemm_nt_f32_f32 vs scalar FP32 reference
                let mut c_f32 = c_init.clone();
                sgemm_nt_f32_f32(
                    &pool,
                    m,
                    n,
                    k,
                    &a,
                    a_stride,
                    &b_raw,
                    k,
                    use_bias.then_some(bias.as_slice()),
                    &mut c_f32,
                    c_stride,
                    beta,
                );

                let mut max_err_f32 = 0.0f32;
                for row in 0..m {
                    for col in 0..n {
                        let mut acc = 0.0f64;
                        for p in 0..k {
                            acc += (a[row * a_stride + p] as f64) * (b_raw[col * k + p] as f64);
                        }
                        if use_bias {
                            acc += bias[col] as f64;
                        }
                        let expected = if beta == 0.0 {
                            acc as f32
                        } else {
                            (beta as f64 * c_init[row * c_stride + col] as f64 + acc) as f32
                        };
                        let err = (c_f32[row * c_stride + col] - expected).abs();
                        if err > max_err_f32 {
                            max_err_f32 = err;
                        }
                    }
                    // Verify strided gap columns were not clobbered
                    for gap in n..c_stride {
                        assert_eq!(c_f32[row * c_stride + gap], c_init[row * c_stride + gap]);
                    }
                }
                assert!(
                    max_err_f32 < 1e-4,
                    "sgemm_nt_f32_f32 err={max_err_f32} (m={m}, n={n}, k={k}, beta={beta}, bias={use_bias})"
                );

                // 2. Test sgemm_nt_f32_f16 vs scalar FP32 reference on the same F16 weights
                let mut c_f16 = c_init.clone();
                sgemm_nt_f32_f16(
                    &pool,
                    m,
                    n,
                    k,
                    &a,
                    a_stride,
                    &b_f16,
                    k,
                    use_bias.then_some(bias.as_slice()),
                    &mut c_f16,
                    c_stride,
                    beta,
                );

                let mut max_err_f16 = 0.0f32;
                for row in 0..m {
                    for col in 0..n {
                        let mut acc = 0.0f64;
                        for p in 0..k {
                            acc += (a[row * a_stride + p] as f64) * (b_f16_deq[col * k + p] as f64);
                        }
                        if use_bias {
                            acc += bias[col] as f64;
                        }
                        let expected = if beta == 0.0 {
                            acc as f32
                        } else {
                            (beta as f64 * c_init[row * c_stride + col] as f64 + acc) as f32
                        };
                        let err = (c_f16[row * c_stride + col] - expected).abs();
                        if err > max_err_f16 {
                            max_err_f16 = err;
                        }
                    }
                    for gap in n..c_stride {
                        assert_eq!(c_f16[row * c_stride + gap], c_init[row * c_stride + gap]);
                    }
                }
                assert!(
                    max_err_f16 < 1e-4,
                    "sgemm_nt_f32_f16 err={max_err_f16} (m={m}, n={n}, k={k}, beta={beta}, bias={use_bias})"
                );
            }
        }
    }

    #[test]
    fn sgemm_nt_w8a8_matches_fp32_with_high_sqnr_across_tiles_and_strides() {
        use crate::thread_pool::ClusterRole;
        use crate::topology::DeviceProfile;

        let profile = DeviceProfile::probe();
        let pool = ClusterThreadPool::for_role(&profile, ClusterRole::PerfSteady, Some(4));

        for &(m, n, k, c_stride) in &[
            (1usize, 32usize, 32usize, 32usize),
            (7, 48, 64, 96),
            (13, 64, 96, 64),
            (103, 96, 128, 192),
        ] {
            let a: Vec<f32> = (0..m * k).map(|i| ((i as f32) * 0.17).sin() * 1.4).collect();
            let b: Vec<f32> = (0..n * k).map(|i| ((i as f32) * 0.23).cos() * 0.9).collect();
            let bias: Vec<f32> = (0..n).map(|i| (i as f32) * 0.01 - 0.2).collect();

            let mut b_i8 = vec![0i8; n * k];
            let mut b_sc = vec![0.0f32; n];
            for oc in 0..n {
                let row = &b[oc * k..(oc + 1) * k];
                let max_abs = row.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
                b_sc[oc] = max_abs / 127.0;
                let inv = 127.0 / max_abs;
                for ic in 0..k {
                    b_i8[oc * k + ic] = (row[ic] * inv).round().clamp(-127.0, 127.0) as i8;
                }
            }
            let mut b_packed = vec![0i8; n * k];
            pack_b_w8_smmla(n, k, &b_i8, &mut b_packed);

            let mut a_q8 = vec![0i8; m * k];
            let mut a_sc = vec![0.0f32; m];
            quantize_rows_i8(&pool, m, k, &a, &mut a_q8, &mut a_sc);

            for &(beta, use_bias) in &[(0.0f32, false), (0.0, true), (1.0, false), (1.0, true)] {
                let c_init: Vec<f32> = (0..m * c_stride)
                    .map(|i| ((i as f32) * 0.07).sin() * 0.5)
                    .collect();
                let mut c_ref = c_init.clone();
                sgemm_nt_f32_f32(
                    &pool,
                    m,
                    n,
                    k,
                    &a,
                    k,
                    &b,
                    k,
                    if use_bias { Some(&bias) } else { None },
                    &mut c_ref,
                    c_stride,
                    beta,
                );
                let mut c_w8 = c_init.clone();
                sgemm_nt_w8a8(
                    &pool,
                    m,
                    n,
                    k,
                    &a_q8,
                    &a_sc,
                    &b_packed,
                    &b_sc,
                    if use_bias { Some(&bias) } else { None },
                    &mut c_w8,
                    c_stride,
                    beta,
                );

                let mut sig_pow = 0.0f64;
                let mut err_pow = 0.0f64;
                for r in 0..m {
                    for col in 0..n {
                        let rv = c_ref[r * c_stride + col] as f64;
                        let wv = c_w8[r * c_stride + col] as f64;
                        sig_pow += rv * rv;
                        err_pow += (rv - wv) * (rv - wv);
                    }
                    for gap in n..c_stride {
                        assert_eq!(c_w8[r * c_stride + gap], c_init[r * c_stride + gap]);
                    }
                }
                let snr_db = 10.0 * (sig_pow / err_pow.max(1e-20)).log10();
                assert!(
                    snr_db > 40.0,
                    "sgemm_nt_w8a8 SQNR too low: {snr_db:.2} dB (m={m}, n={n}, k={k}, beta={beta}, bias={use_bias})"
                );
            }
        }
    }

    #[test]
    fn snake_beta_time_major_matches_scalar_reference_within_1e5() {
        use crate::thread_pool::ClusterRole;
        use crate::topology::DeviceProfile;

        let profile = DeviceProfile::probe();
        let pool = ClusterThreadPool::for_role(&profile, ClusterRole::PerfSteady, Some(2));
        let frames = 17usize;
        let channels = 19usize; // non-multiple of 4 to test vector + scalar tail
        let alpha_exp: Vec<f32> = (0..channels)
            .map(|c| (0.2 * c as f32 - 1.5).exp())
            .collect();
        let inv_beta: Vec<f32> = (0..channels)
            .map(|c| 1.0 / ((0.15 * c as f32 - 0.8).exp() + 1e-9))
            .collect();
        let src: Vec<f32> = (0..frames * channels)
            .map(|i| ((i as f32) * 0.37).sin() * 12.0)
            .collect();

        let mut dst = vec![0.0f32; frames * channels];
        snake_beta_time_major(&pool, &src, &mut dst, frames, &alpha_exp, &inv_beta);

        let mut inplace = src.clone();
        snake_beta_inplace_time_major(&pool, &mut inplace, frames, &alpha_exp, &inv_beta);

        for t in 0..frames {
            for ch in 0..channels {
                let idx = t * channels + ch;
                let x = src[idx];
                let s = (x * alpha_exp[ch]).sin();
                let expected = x + inv_beta[ch] * s * s;
                assert!(
                    (dst[idx] - expected).abs() < 1e-5,
                    "out-of-place SnakeBeta mismatch at ({t},{ch}): got={} exp={expected}",
                    dst[idx]
                );
                assert!(
                    (inplace[idx] - expected).abs() < 1e-5,
                    "in-place SnakeBeta mismatch at ({t},{ch}): got={} exp={expected}",
                    inplace[idx]
                );
            }
        }
    }

    #[test]
    fn rejects_truncated_q8_strides_and_overflow_before_ffi() {
        use std::panic::{catch_unwind, AssertUnwindSafe};
        let pool = ClusterThreadPool::with_cores(crate::ClusterRole::PerfSteady, vec![0, 1]);
        let mut out = [7.; 4];
        for (scales, quants) in [(1, 64), (2, 63)] {
            let view = CanonicalQ8G32View {
                n: 2,
                k: 32,
                group_size: 32,
                scales_bf16: &[0; 2][..scales],
                quants_i8: &[0; 64][..quants],
            };
            assert!(catch_unwind(AssertUnwindSafe(|| matmul_q8_g32_view(
                &pool, 2, &[0.; 64], view, &mut out
            )))
            .is_err());
        }
        for stride in [1, 3, usize::MAX] {
            assert!(catch_unwind(AssertUnwindSafe(|| sgemm_nt_f32_f16(
                &pool, 2, 2, 2, &[0.; 4], stride, &[0; 4], 2, None, &mut out, 2, 0.
            )))
            .is_err());
        }
        assert!(catch_unwind(AssertUnwindSafe(|| sgemm_nt_f32_f32(
            &pool,
            2,
            2,
            2,
            &[0.; 4],
            2,
            &[0.; 4],
            2,
            Some(&[0.]),
            &mut out,
            2,
            0.
        )))
        .is_err());
        assert_eq!(out, [7.; 4]);
        assert!(
            catch_unwind(AssertUnwindSafe(|| snake_beta_inplace_time_major(
                &pool,
                &mut out,
                usize::MAX / 2 + 3,
                &[1.; 2],
                &[1.; 2]
            )))
            .is_err()
        );
    }

    #[test]
    fn fp16_extremes_use_fp32_without_reapplying_beta_or_bias() {
        use crate::quant::f16_from_f32;
        let pool = ClusterThreadPool::with_cores(crate::ClusterRole::PerfSteady, vec![0]);
        // Trigger 8/4/1 row kernels, second K panel, and a trailing column.
        let (m, n, k) = (13, 17, 65);
        for (x, w) in [(48., 1024.), (131072., 1.), (1., 65504.), (2., -16.)] {
            let a = vec![x; m * k];
            let b = vec![f16_from_f32(w); n * k];
            let mut c = vec![4.; m * n];
            sgemm_nt_f32_f16(
                &pool,
                m,
                n,
                k,
                &a,
                k,
                &b,
                k,
                Some(&[3.; 17]),
                &mut c,
                n,
                0.5,
            );
            assert!(c.iter().all(|&v| v == x * w * k as f32 + 5.));
        }
    }

    #[test]
    fn fp16_nonfinite_fallback_preserves_ieee_and_neighbor_columns() {
        use crate::quant::f16_from_f32;
        let pool = ClusterThreadPool::with_cores(crate::ClusterRole::PerfSteady, vec![0]);
        let mut a = [1.; 4 * 9];
        let mut b = [f16_from_f32(1.); 16 * 9];
        let mut c = [f32::NAN; 4 * 16];
        a[8] = f32::NAN;
        b[0] = f16_from_f32(f32::INFINITY);
        b[9] = f16_from_f32(f32::NAN);
        sgemm_nt_f32_f16(&pool, 4, 16, 9, &a, 9, &b, 9, None, &mut c, 16, 0.);
        assert!(c[..16].iter().all(|v| v.is_nan()));
        for row in c[16..].as_chunks::<16>().0 {
            assert_eq!(row[0], f32::INFINITY);
            assert!(row[1].is_nan());
            assert_eq!(&row[2..], &[9.; 14]);
        }
    }

    #[test]
    fn empty_w8a8_does_not_evaluate_last_row_stride() {
        let pool = ClusterThreadPool::with_cores(crate::ClusterRole::PerfSteady, vec![0]);
        let mut dst = [17.; 8];
        sgemm_nt_w8a8(&pool, 0, 8, 16, &[], &[], &[0; 128], &[1.; 8], None, &mut dst, 8, 0.);
        assert_eq!(dst, [17.; 8]);
    }

    #[test]
    #[should_panic(expected = "W8A8 accumulation overflow")]
    fn reject_overwide_w8a8_dot() {
        let pool = ClusterThreadPool::with_cores(crate::ClusterRole::PerfSteady, vec![0]);
        sgemm_nt_w8a8(&pool, 1, 8, 131072, &[], &[], &[], &[], None, &mut [0.; 8], 8, 0.);
    }
}
