//! Attention primitives: single-query GQA attention and NEON/portable 128-dim dot/AXPY kernels.

#[cfg(not(target_arch = "aarch64"))]
use voice_hal::quant::bf16_to_f32;

/// Single-token grouped-query attention over `[0..kv_len)` key/value rows in `[T, kv_dim]` layout.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn gqa_attend_single(
    q_tok: &[f32],
    k_seq: &[f32],
    v_seq: &[f32],
    kv_len: usize,
    num_heads: usize,
    group_size: usize,
    head_dim: usize,
    kv_dim: usize,
    scale: f32,
    scores: &mut [f32],
    o_tok: &mut [f32],
) {
    #[cfg(target_arch = "aarch64")]
    if head_dim == 64 && kv_len > 0 {
        // SAFETY: NEON is mandatory on AArch64; slice bounds are verified inside helper.
        unsafe {
            gqa_attend_single_d64_neon(
                q_tok, k_seq, v_seq, kv_len, num_heads, group_size, kv_dim, scale, scores, o_tok,
            );
        }
        return;
    }

    for head in 0..num_heads {
        let kv_h = head / group_size;
        let q_h = &q_tok[head * head_dim..(head + 1) * head_dim];
        let o_h = &mut o_tok[head * head_dim..(head + 1) * head_dim];

        let mut max_s = f32::NEG_INFINITY;
        for t in 0..kv_len {
            let k_h = &k_seq[t * kv_dim + kv_h * head_dim..][..head_dim];
            let mut dot = 0.0f32;
            for d in 0..head_dim {
                dot += q_h[d] * k_h[d];
            }
            let sc = dot * scale;
            scores[t] = sc;
            if sc > max_s {
                max_s = sc;
            }
        }

        let mut sum_exp = 0.0f32;
        for s in &mut scores[..kv_len] {
            let e = (*s - max_s).exp();
            *s = e;
            sum_exp += e;
        }
        let inv_sum = 1.0f32 / sum_exp;

        o_h.fill(0.0);
        for t in 0..kv_len {
            let w = scores[t] * inv_sum;
            let v_h = &v_seq[t * kv_dim + kv_h * head_dim..][..head_dim];
            for d in 0..head_dim {
                o_h[d] += w * v_h[d];
            }
        }
    }
}

/// AArch64 NEON fast path for `head_dim == 64`: keeps the 64-dim query and output accumulators
/// resident in 16 NEON registers across the sequence scan and uses 4-wide NEON `exp` for softmax.
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
unsafe fn gqa_attend_single_d64_neon(
    q_tok: &[f32],
    k_seq: &[f32],
    v_seq: &[f32],
    kv_len: usize,
    num_heads: usize,
    group_size: usize,
    kv_dim: usize,
    scale: f32,
    scores: &mut [f32],
    o_tok: &mut [f32],
) {
    use std::arch::aarch64::*;
    assert!(group_size > 0, "gqa group_size must be positive");
    assert!(scores.len() >= kv_len);
    let q_elems = num_heads.checked_mul(64).expect("gqa num_heads overflow");
    assert!(q_tok.len() >= q_elems && o_tok.len() >= q_elems);
    if num_heads == 0 {
        return;
    }
    let max_kv_h = (num_heads - 1) / group_size;
    let head_end = max_kv_h
        .checked_add(1)
        .and_then(|h| h.checked_mul(64))
        .expect("gqa kv head overflow");
    let needed_kv = (kv_len - 1)
        .checked_mul(kv_dim)
        .and_then(|row_off| row_off.checked_add(head_end))
        .expect("gqa kv buffer size overflow");
    assert!(k_seq.len() >= needed_kv && v_seq.len() >= needed_kv);

    let pk_base = k_seq.as_ptr();
    let pv_base = v_seq.as_ptr();

    for head in 0..num_heads {
        let kv_h = head / group_size;
        let kv_off = kv_h * 64;
        let pq = q_tok.as_ptr().add(head * 64);
        let q: [float32x4_t; 16] = [
            vld1q_f32(pq),
            vld1q_f32(pq.add(4)),
            vld1q_f32(pq.add(8)),
            vld1q_f32(pq.add(12)),
            vld1q_f32(pq.add(16)),
            vld1q_f32(pq.add(20)),
            vld1q_f32(pq.add(24)),
            vld1q_f32(pq.add(28)),
            vld1q_f32(pq.add(32)),
            vld1q_f32(pq.add(36)),
            vld1q_f32(pq.add(40)),
            vld1q_f32(pq.add(44)),
            vld1q_f32(pq.add(48)),
            vld1q_f32(pq.add(52)),
            vld1q_f32(pq.add(56)),
            vld1q_f32(pq.add(60)),
        ];

        for (t, score_slot) in scores[..kv_len].iter_mut().enumerate() {
            // Compute exact in-bounds row pointer per step so no past-the-end pointer is formed.
            let pk = pk_base.add(t * kv_dim + kv_off);
            let mut s0 = vmulq_f32(q[0], vld1q_f32(pk));
            let mut s1 = vmulq_f32(q[1], vld1q_f32(pk.add(4)));
            let mut s2 = vmulq_f32(q[2], vld1q_f32(pk.add(8)));
            let mut s3 = vmulq_f32(q[3], vld1q_f32(pk.add(12)));
            s0 = vfmaq_f32(s0, q[4], vld1q_f32(pk.add(16)));
            s1 = vfmaq_f32(s1, q[5], vld1q_f32(pk.add(20)));
            s2 = vfmaq_f32(s2, q[6], vld1q_f32(pk.add(24)));
            s3 = vfmaq_f32(s3, q[7], vld1q_f32(pk.add(28)));
            s0 = vfmaq_f32(s0, q[8], vld1q_f32(pk.add(32)));
            s1 = vfmaq_f32(s1, q[9], vld1q_f32(pk.add(36)));
            s2 = vfmaq_f32(s2, q[10], vld1q_f32(pk.add(40)));
            s3 = vfmaq_f32(s3, q[11], vld1q_f32(pk.add(44)));
            s0 = vfmaq_f32(s0, q[12], vld1q_f32(pk.add(48)));
            s1 = vfmaq_f32(s1, q[13], vld1q_f32(pk.add(52)));
            s2 = vfmaq_f32(s2, q[14], vld1q_f32(pk.add(56)));
            s3 = vfmaq_f32(s3, q[15], vld1q_f32(pk.add(60)));
            *score_slot = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3))) * scale;
        }

        voice_hal::ops::softmax_inplace(&mut scores[..kv_len]);

        let mut o = [vdupq_n_f32(0.0); 16];
        for (ti, &w) in scores[..kv_len].iter().enumerate() {
            let pv = pv_base.add(ti * kv_dim + kv_off);
            o[0] = vfmaq_n_f32(o[0], vld1q_f32(pv), w);
            o[1] = vfmaq_n_f32(o[1], vld1q_f32(pv.add(4)), w);
            o[2] = vfmaq_n_f32(o[2], vld1q_f32(pv.add(8)), w);
            o[3] = vfmaq_n_f32(o[3], vld1q_f32(pv.add(12)), w);
            o[4] = vfmaq_n_f32(o[4], vld1q_f32(pv.add(16)), w);
            o[5] = vfmaq_n_f32(o[5], vld1q_f32(pv.add(20)), w);
            o[6] = vfmaq_n_f32(o[6], vld1q_f32(pv.add(24)), w);
            o[7] = vfmaq_n_f32(o[7], vld1q_f32(pv.add(28)), w);
            o[8] = vfmaq_n_f32(o[8], vld1q_f32(pv.add(32)), w);
            o[9] = vfmaq_n_f32(o[9], vld1q_f32(pv.add(36)), w);
            o[10] = vfmaq_n_f32(o[10], vld1q_f32(pv.add(40)), w);
            o[11] = vfmaq_n_f32(o[11], vld1q_f32(pv.add(44)), w);
            o[12] = vfmaq_n_f32(o[12], vld1q_f32(pv.add(48)), w);
            o[13] = vfmaq_n_f32(o[13], vld1q_f32(pv.add(52)), w);
            o[14] = vfmaq_n_f32(o[14], vld1q_f32(pv.add(56)), w);
            o[15] = vfmaq_n_f32(o[15], vld1q_f32(pv.add(60)), w);
        }
        let po = o_tok.as_mut_ptr().add(head * 64);
        for (j, reg) in o.iter().enumerate() {
            vst1q_f32(po.add(j * 4), *reg);
        }
    }
}

/// 128-dim `f32 · f32` dot product (AArch64 NEON 4-accumulator FMA with portable fallback).
#[inline(always)]
pub fn dot_128_f32(a: &[f32; 128], b: &[f32; 128]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let mut s0 = vdupq_n_f32(0.0);
        let mut s1 = vdupq_n_f32(0.0);
        let mut s2 = vdupq_n_f32(0.0);
        let mut s3 = vdupq_n_f32(0.0);
        let pa = a.as_ptr();
        let pb = b.as_ptr();
        let mut i = 0usize;
        while i < 128 {
            s0 = vfmaq_f32(s0, vld1q_f32(pa.add(i)), vld1q_f32(pb.add(i)));
            s1 = vfmaq_f32(s1, vld1q_f32(pa.add(i + 4)), vld1q_f32(pb.add(i + 4)));
            s2 = vfmaq_f32(s2, vld1q_f32(pa.add(i + 8)), vld1q_f32(pb.add(i + 8)));
            s3 = vfmaq_f32(s3, vld1q_f32(pa.add(i + 12)), vld1q_f32(pb.add(i + 12)));
            i += 16;
        }
        vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)))
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let mut s = 0.0f32;
        for d in 0..128 {
            s += a[d] * b[d];
        }
        s
    }
}

/// 128-dim `f32 · bf16` dot product (AArch64 NEON shift-unpack + FMA with portable fallback).
#[inline(always)]
pub fn dot_128_bf16(a: &[f32; 128], b_bf16: &[u16; 128]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let mut s0 = vdupq_n_f32(0.0);
        let mut s1 = vdupq_n_f32(0.0);
        let mut s2 = vdupq_n_f32(0.0);
        let mut s3 = vdupq_n_f32(0.0);
        let pa = a.as_ptr();
        let pb = b_bf16.as_ptr();
        let mut i = 0usize;
        while i < 128 {
            let b0 = vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(pb.add(i)), 16));
            let b1 = vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(pb.add(i + 4)), 16));
            let b2 = vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(pb.add(i + 8)), 16));
            let b3 = vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(pb.add(i + 12)), 16));
            s0 = vfmaq_f32(s0, vld1q_f32(pa.add(i)), b0);
            s1 = vfmaq_f32(s1, vld1q_f32(pa.add(i + 4)), b1);
            s2 = vfmaq_f32(s2, vld1q_f32(pa.add(i + 8)), b2);
            s3 = vfmaq_f32(s3, vld1q_f32(pa.add(i + 12)), b3);
            i += 16;
        }
        vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)))
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let mut s = 0.0f32;
        for d in 0..128 {
            s += a[d] * bf16_to_f32(b_bf16[d]);
        }
        s
    }
}

/// 128-dim `out += w * v` AXPY for `f32` value vectors.
#[inline(always)]
pub fn axpy_128_f32(out: &mut [f32; 128], w: f32, v: &[f32; 128]) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let vw = vdupq_n_f32(w);
        let po = out.as_mut_ptr();
        let pv = v.as_ptr();
        let mut i = 0usize;
        while i < 128 {
            let o0 = vfmaq_f32(vld1q_f32(po.add(i)), vw, vld1q_f32(pv.add(i)));
            let o1 = vfmaq_f32(vld1q_f32(po.add(i + 4)), vw, vld1q_f32(pv.add(i + 4)));
            let o2 = vfmaq_f32(vld1q_f32(po.add(i + 8)), vw, vld1q_f32(pv.add(i + 8)));
            let o3 = vfmaq_f32(vld1q_f32(po.add(i + 12)), vw, vld1q_f32(pv.add(i + 12)));
            vst1q_f32(po.add(i), o0);
            vst1q_f32(po.add(i + 4), o1);
            vst1q_f32(po.add(i + 8), o2);
            vst1q_f32(po.add(i + 12), o3);
            i += 16;
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        for d in 0..128 {
            out[d] += w * v[d];
        }
    }
}

/// 128-dim `out += w * bf16(v)` AXPY for BF16 cached value vectors.
#[inline(always)]
pub fn axpy_128_bf16(out: &mut [f32; 128], w: f32, v_bf16: &[u16; 128]) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let vw = vdupq_n_f32(w);
        let po = out.as_mut_ptr();
        let pv = v_bf16.as_ptr();
        let mut i = 0usize;
        while i < 128 {
            let v0 = vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(pv.add(i)), 16));
            let v1 = vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(pv.add(i + 4)), 16));
            let v2 = vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(pv.add(i + 8)), 16));
            let v3 = vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(pv.add(i + 12)), 16));
            vst1q_f32(po.add(i), vfmaq_f32(vld1q_f32(po.add(i)), vw, v0));
            vst1q_f32(po.add(i + 4), vfmaq_f32(vld1q_f32(po.add(i + 4)), vw, v1));
            vst1q_f32(po.add(i + 8), vfmaq_f32(vld1q_f32(po.add(i + 8)), vw, v2));
            vst1q_f32(po.add(i + 12), vfmaq_f32(vld1q_f32(po.add(i + 12)), vw, v3));
            i += 16;
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        for d in 0..128 {
            out[d] += w * bf16_to_f32(v_bf16[d]);
        }
    }
}

/// Parallel single-token GQA. Partition queries only, preserving the scalar
/// accumulation order for each head and sharing the existing CPU pool.
/// Each worker owns a bounded stack buffer sized to the model context.
pub fn gqa_parallel<const CAP: usize>(
    pool: &voice_hal::ClusterThreadPool,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    len: usize,
    head_dim: usize,
    out: &mut [f32],
) {
    assert!(len > 0 && len <= CAP && head_dim > 0);
    assert_eq!(q.len(), out.len());
    assert!(q.len().is_multiple_of(head_dim));
    assert_eq!(k.len(), v.len());
    assert!(k.len().is_multiple_of(len));
    let stride = k.len() / len;
    assert!(stride > 0 && stride.is_multiple_of(head_dim) && q.len().is_multiple_of(stride));
    let group_size = q.len() / stride;
    let scale = 1.0 / (head_dim as f32).sqrt();
    pool.parallel_chunks_mut(out, head_dim, |first, heads| {
        let mut scores = [0.; CAP];
        for (i, dst) in heads.chunks_exact_mut(head_dim).enumerate() {
            let head = first + i;
            let offset = (head / group_size) * head_dim;
            gqa_attend_single(
                &q[head * head_dim..][..head_dim],
                &k[offset..],
                &v[offset..],
                len,
                1,
                1,
                head_dim,
                stride,
                scale,
                &mut scores,
                dst,
            );
        }
    });
}

#[test]
fn grouped_parallel_matches_serial_across_uneven_partitions() {
    use voice_hal::{ClusterRole, ClusterThreadPool};
    let pool = ClusterThreadPool::with_cores(ClusterRole::PerfSteady, vec![0, 1, 2, 3]);
    let values = |n| (0..n).map(|i| (i as f32 * 0.03).sin()).collect::<Vec<_>>();
    let (q, k, v) = (values(896), values(128 * 17), values(128 * 17));
    let mut expected = [0.; 896];
    let mut actual = [0.; 896];
    gqa_attend_single(
        &q,
        &k,
        &v,
        17,
        14,
        7,
        64,
        128,
        0.125,
        &mut [0.; 17],
        &mut expected,
    );
    gqa_parallel::<32>(&pool, &q, &k, &v, 17, 64, &mut actual);
    assert_eq!(actual, expected);
}
