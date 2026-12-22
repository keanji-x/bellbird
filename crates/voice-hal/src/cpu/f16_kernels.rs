//! Layer-0 IEEE-754 FP16 / FP32 SIMD kernels with AArch64 NEON + runtime `fp16` gating
//! and portable scalar fallbacks.

use crate::quant::{f16_from_f32_finite, f16_to_f32};

/// Return true when the current CPU advertises ARMv8.2-A `FEAT_FP16` (`HWCAP_ASIMDHP`).
#[inline]
pub fn has_arm_fp16() -> bool {
    crate::topology::runtime_features().arm_fp16
}

#[inline]
fn is_f16_finite(bits: u16) -> bool {
    (bits & 0x7C00) != 0x7C00
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "fp16")]
#[inline]
unsafe fn f16x8_to_f32x4_pair(
    hw: core::arch::aarch64::uint16x8_t,
) -> (core::arch::aarch64::float32x4_t, core::arch::aarch64::float32x4_t) {
    let lo: core::arch::aarch64::float32x4_t;
    let hi: core::arch::aarch64::float32x4_t;
    unsafe {
        core::arch::asm!(
            "fcvtl {lo:v}.4s, {hw:v}.4h",
            "fcvtl2 {hi:v}.4s, {hw:v}.8h",
            hw = in(vreg) hw,
            lo = out(vreg) lo,
            hi = out(vreg) hi,
            options(pure, nomem, nostack),
        );
    }
    (lo, hi)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "fp16")]
#[inline]
unsafe fn f16_roundtrip_4_checked(
    v: core::arch::aarch64::float32x4_t,
) -> (core::arch::aarch64::float32x4_t, core::arch::aarch64::uint16x4_t) {
    let h: core::arch::aarch64::uint16x4_t;
    let out: core::arch::aarch64::float32x4_t;
    unsafe {
        core::arch::asm!(
            "fcvtn {h:v}.4h, {v:v}.4s",
            "fcvtl {o:v}.4s, {h:v}.4h",
            v = in(vreg) v,
            h = out(vreg) h,
            o = out(vreg) out,
            options(pure, nomem, nostack),
        );
    }
    (out, h)
}

/// Fast IEEE-754 float32 finiteness check (exponent bits 23..30 are all-ones iff NaN or Inf).
#[inline]
pub fn all_f32_finite(vals: &[f32]) -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        use core::arch::aarch64::*;
        let n = vals.len();
        let ptr = vals.as_ptr();
        let mut i = 0usize;
        unsafe {
            let exp_mask = vdupq_n_u32(0x7F80_0000u32);
            let mut bad = vdupq_n_u32(0u32);
            while i + 16 <= n {
                let v0 = vceqq_u32(
                    vandq_u32(vreinterpretq_u32_f32(vld1q_f32(ptr.add(i))), exp_mask),
                    exp_mask,
                );
                let v1 = vceqq_u32(
                    vandq_u32(vreinterpretq_u32_f32(vld1q_f32(ptr.add(i + 4))), exp_mask),
                    exp_mask,
                );
                let v2 = vceqq_u32(
                    vandq_u32(vreinterpretq_u32_f32(vld1q_f32(ptr.add(i + 8))), exp_mask),
                    exp_mask,
                );
                let v3 = vceqq_u32(
                    vandq_u32(vreinterpretq_u32_f32(vld1q_f32(ptr.add(i + 12))), exp_mask),
                    exp_mask,
                );
                bad = vorrq_u32(bad, vorrq_u32(vorrq_u32(v0, v1), vorrq_u32(v2, v3)));
                i += 16;
            }
            while i + 4 <= n {
                let v0 = vceqq_u32(
                    vandq_u32(vreinterpretq_u32_f32(vld1q_f32(ptr.add(i))), exp_mask),
                    exp_mask,
                );
                bad = vorrq_u32(bad, v0);
                i += 4;
            }
            if vmaxvq_u32(bad) != 0 {
                return false;
            }
        }
        vals[i..]
            .iter()
            .all(|v| (v.to_bits() & 0x7F80_0000u32) != 0x7F80_0000u32)
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let mut bad = 0u32;
        for v in vals {
            bad |= u32::from((v.to_bits() & 0x7F80_0000u32) == 0x7F80_0000u32);
        }
        bad == 0
    }
}

#[inline]
fn roundtrip_f16_slice_scalar(vals: &mut [f32]) -> bool {
    for v in vals.iter_mut() {
        if !v.is_finite() || v.abs() >= 65_520.0 {
            return false;
        }
        let h = f16_from_f32_finite(*v);
        if !is_f16_finite(h) {
            return false;
        }
        *v = f16_to_f32(h);
    }
    true
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "fp16")]
unsafe fn roundtrip_f16_slice_neon(vals: &mut [f32]) -> bool {
    use core::arch::aarch64::*;
    let n = vals.len();
    let ptr = vals.as_mut_ptr();
    let mut i = 0usize;
    unsafe {
        let limit = vdupq_n_f32(65_520.0);
        let exp_mask = vdup_n_u16(0x7C00u16);
        let mut ok = vdupq_n_u32(u32::MAX);
        let mut bad_h = vdup_n_u16(0u16);
        while i + 8 <= n {
            let v0 = vld1q_f32(ptr.add(i));
            let v1 = vld1q_f32(ptr.add(i + 4));
            ok = vandq_u32(ok, vcltq_f32(vabsq_f32(v0), limit));
            ok = vandq_u32(ok, vcltq_f32(vabsq_f32(v1), limit));
            let (r0, h0) = f16_roundtrip_4_checked(v0);
            let (r1, h1) = f16_roundtrip_4_checked(v1);
            bad_h = vorr_u16(bad_h, vceq_u16(vand_u16(h0, exp_mask), exp_mask));
            bad_h = vorr_u16(bad_h, vceq_u16(vand_u16(h1, exp_mask), exp_mask));
            vst1q_f32(ptr.add(i), r0);
            vst1q_f32(ptr.add(i + 4), r1);
            i += 8;
        }
        while i + 4 <= n {
            let v0 = vld1q_f32(ptr.add(i));
            ok = vandq_u32(ok, vcltq_f32(vabsq_f32(v0), limit));
            let (r0, h0) = f16_roundtrip_4_checked(v0);
            bad_h = vorr_u16(bad_h, vceq_u16(vand_u16(h0, exp_mask), exp_mask));
            vst1q_f32(ptr.add(i), r0);
            i += 4;
        }
        if vminvq_u32(ok) != u32::MAX || vmaxv_u16(bad_h) != 0 {
            return false;
        }
    }
    roundtrip_f16_slice_scalar(&mut vals[i..])
}

/// Round-trip every element in-place through IEEE-754 binary16.
///
/// Returns `false` if any element is non-finite or satisfies `|v| >= 65_520.0`
/// (matching `voice_plugin_qnn.cpp::convert_f32_to_f16_checked`).
#[inline]
pub fn roundtrip_f16_slice(vals: &mut [f32]) -> bool {
    #[cfg(target_arch = "aarch64")]
    if has_arm_fp16() {
        // SAFETY: guarded by runtime `has_arm_fp16()` check.
        return unsafe { roundtrip_f16_slice_neon(vals) };
    }
    roundtrip_f16_slice_scalar(vals)
}

#[inline]
fn copy_roundtrip_f16_slice_scalar(src: &[f32], dst: &mut [f32]) -> bool {
    for (d, &s) in dst.iter_mut().zip(src) {
        if !s.is_finite() || s.abs() >= 65_520.0 {
            return false;
        }
        let h = f16_from_f32_finite(s);
        if !is_f16_finite(h) {
            return false;
        }
        *d = f16_to_f32(h);
    }
    true
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "fp16")]
unsafe fn copy_roundtrip_f16_slice_neon(src: &[f32], dst: &mut [f32]) -> bool {
    use core::arch::aarch64::*;
    let n = src.len();
    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    let mut i = 0usize;
    unsafe {
        let limit = vdupq_n_f32(65_520.0);
        let exp_mask = vdup_n_u16(0x7C00u16);
        let mut ok = vdupq_n_u32(u32::MAX);
        let mut bad_h = vdup_n_u16(0u16);
        while i + 8 <= n {
            let v0 = vld1q_f32(sp.add(i));
            let v1 = vld1q_f32(sp.add(i + 4));
            ok = vandq_u32(ok, vcltq_f32(vabsq_f32(v0), limit));
            ok = vandq_u32(ok, vcltq_f32(vabsq_f32(v1), limit));
            let (r0, h0) = f16_roundtrip_4_checked(v0);
            let (r1, h1) = f16_roundtrip_4_checked(v1);
            bad_h = vorr_u16(bad_h, vceq_u16(vand_u16(h0, exp_mask), exp_mask));
            bad_h = vorr_u16(bad_h, vceq_u16(vand_u16(h1, exp_mask), exp_mask));
            vst1q_f32(dp.add(i), r0);
            vst1q_f32(dp.add(i + 4), r1);
            i += 8;
        }
        while i + 4 <= n {
            let v0 = vld1q_f32(sp.add(i));
            ok = vandq_u32(ok, vcltq_f32(vabsq_f32(v0), limit));
            let (r0, h0) = f16_roundtrip_4_checked(v0);
            bad_h = vorr_u16(bad_h, vceq_u16(vand_u16(h0, exp_mask), exp_mask));
            vst1q_f32(dp.add(i), r0);
            i += 4;
        }
        if vminvq_u32(ok) != u32::MAX || vmaxv_u16(bad_h) != 0 {
            return false;
        }
    }
    copy_roundtrip_f16_slice_scalar(&src[i..], &mut dst[i..])
}

/// Copy `src` into `dst` while round-tripping every element through IEEE-754 binary16.
///
/// Returns `false` if slice lengths differ, or if any element is non-finite or overflows FP16.
#[inline]
pub fn copy_roundtrip_f16_slice(src: &[f32], dst: &mut [f32]) -> bool {
    if src.len() != dst.len() {
        return false;
    }
    #[cfg(target_arch = "aarch64")]
    if has_arm_fp16() {
        // SAFETY: guarded by runtime `has_arm_fp16()` check and length equality check.
        return unsafe { copy_roundtrip_f16_slice_neon(src, dst) };
    }
    copy_roundtrip_f16_slice_scalar(src, dst)
}

#[inline]
fn markov_add_bias_f16_scalar(w1: &[f32], w2_chunk: &[u16], out_chunk: &mut [f32], dim: usize) {
    for (dst, w2) in out_chunk.iter_mut().zip(w2_chunk.chunks_exact(dim)) {
        let acc: f32 = w1.iter().zip(w2).map(|(&a, &b)| a * f16_to_f32(b)).sum();
        *dst += acc;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "fp16")]
unsafe fn markov_add_bias_f16_neon(w1: &[f32], w2_chunk: &[u16], out_chunk: &mut [f32], dim: usize) {
    use core::arch::aarch64::*;
    assert!(w1.len() >= dim, "markov w1 shorter than dim");
    let w1_ptr = w1.as_ptr();
    for (dst, w2) in out_chunk.iter_mut().zip(w2_chunk.chunks_exact(dim)) {
        let w2_ptr = w2.as_ptr();
        let mut j = 0usize;
        let mut acc = unsafe {
            let mut a0 = vdupq_n_f32(0.0);
            let mut a1 = vdupq_n_f32(0.0);
            let mut a2 = vdupq_n_f32(0.0);
            let mut a3 = vdupq_n_f32(0.0);
            while j + 16 <= dim {
                let hw0 = vld1q_u16(w2_ptr.add(j));
                let (lo0, hi0) = f16x8_to_f32x4_pair(hw0);
                a0 = vfmaq_f32(a0, vld1q_f32(w1_ptr.add(j)), lo0);
                a1 = vfmaq_f32(a1, vld1q_f32(w1_ptr.add(j + 4)), hi0);
                let hw1 = vld1q_u16(w2_ptr.add(j + 8));
                let (lo1, hi1) = f16x8_to_f32x4_pair(hw1);
                a2 = vfmaq_f32(a2, vld1q_f32(w1_ptr.add(j + 8)), lo1);
                a3 = vfmaq_f32(a3, vld1q_f32(w1_ptr.add(j + 12)), hi1);
                j += 16;
            }
            while j + 8 <= dim {
                let hw0 = vld1q_u16(w2_ptr.add(j));
                let (lo0, hi0) = f16x8_to_f32x4_pair(hw0);
                a0 = vfmaq_f32(a0, vld1q_f32(w1_ptr.add(j)), lo0);
                a1 = vfmaq_f32(a1, vld1q_f32(w1_ptr.add(j + 4)), hi0);
                j += 8;
            }
            vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)))
        };
        while j < dim {
            acc += w1[j] * f16_to_f32(w2[j]);
            j += 1;
        }
        *dst += acc;
    }
}

/// Accumulate `out[r] += dot(w1[..dim], f16(w2_chunk[r*dim..(r+1)*dim]))` for every row `r`.
///
/// On `aarch64` with `FEAT_FP16`, uses `fcvtl`/`fcvtl2` + 4-accumulator `vfmaq_f32`
/// (contiguous NEON lane reduction may differ in low-order FP32 ULPs from scalar left-to-right).
#[inline]
pub fn markov_add_bias_f16(w1: &[f32], w2_chunk: &[u16], out_chunk: &mut [f32], dim: usize) {
    #[cfg(target_arch = "aarch64")]
    if has_arm_fp16() {
        // SAFETY: guarded by runtime `has_arm_fp16()` check.
        unsafe {
            markov_add_bias_f16_neon(w1, w2_chunk, out_chunk, dim);
        }
        return;
    }
    markov_add_bias_f16_scalar(w1, w2_chunk, out_chunk, dim);
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "fp16")]
#[inline]
unsafe fn fmla_f16x8(
    mut acc: core::arch::aarch64::uint16x8_t,
    a: core::arch::aarch64::uint16x8_t,
    b: core::arch::aarch64::uint16x8_t,
) -> core::arch::aarch64::uint16x8_t {
    unsafe {
        core::arch::asm!(
            "fmla {acc:v}.8h, {a:v}.8h, {b:v}.8h",
            acc = inout(vreg) acc,
            a = in(vreg) a,
            b = in(vreg) b,
            options(pure, nomem, nostack),
        );
    }
    acc
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "fp16")]
#[inline]
unsafe fn hsum_f16x8_pair_to_f32(
    a0: core::arch::aarch64::uint16x8_t,
    a1: core::arch::aarch64::uint16x8_t,
) -> f32 {
    use core::arch::aarch64::*;
    unsafe {
        let (lo0, hi0) = f16x8_to_f32x4_pair(a0);
        let (lo1, hi1) = f16x8_to_f32x4_pair(a1);
        vaddvq_f32(vaddq_f32(vaddq_f32(lo0, hi0), vaddq_f32(lo1, hi1)))
    }
}

#[inline]
fn markov_add_bias_f16_row_f32(w1_f16: &[u16], w2_row: &[u16], dim: usize) -> f32 {
    w1_f16[..dim]
        .iter()
        .zip(&w2_row[..dim])
        .map(|(&a, &b)| f16_to_f32(a) * f16_to_f32(b))
        .sum()
}

#[inline]
fn markov_add_bias_f16_packed_scalar(
    w1_f16: &[u16],
    w2_chunk: &[u16],
    out_chunk: &mut [f32],
    dim: usize,
) {
    assert!(w1_f16.len() >= dim, "markov w1_f16 shorter than dim");
    if dim == 0 {
        return;
    }
    for (dst, w2) in out_chunk.iter_mut().zip(w2_chunk.chunks_exact(dim)) {
        *dst += markov_add_bias_f16_row_f32(w1_f16, w2, dim);
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "fp16")]
unsafe fn markov_add_bias_f16_packed_neon(
    w1_f16: &[u16],
    w2_chunk: &[u16],
    out_chunk: &mut [f32],
    dim: usize,
) {
    use core::arch::aarch64::*;
    assert!(w1_f16.len() >= dim, "markov w1_f16 shorter than dim");
    if dim == 0 {
        return;
    }
    let rows = out_chunk.len().min(w2_chunk.len() / dim);
    let w1_ptr = w1_f16.as_ptr();
    let mut r = 0usize;

    while r + 4 <= rows {
        let row0 = &w2_chunk[r * dim..(r + 1) * dim];
        let row1 = &w2_chunk[(r + 1) * dim..(r + 2) * dim];
        let row2 = &w2_chunk[(r + 2) * dim..(r + 3) * dim];
        let row3 = &w2_chunk[(r + 3) * dim..(r + 4) * dim];
        let p0 = row0.as_ptr();
        let p1 = row1.as_ptr();
        let p2 = row2.as_ptr();
        let p3 = row3.as_ptr();
        let mut j = 0usize;
        let (mut s0, mut s1, mut s2, mut s3) = unsafe {
            let mut a0_0 = vdupq_n_u16(0);
            let mut a0_1 = vdupq_n_u16(0);
            let mut a1_0 = vdupq_n_u16(0);
            let mut a1_1 = vdupq_n_u16(0);
            let mut a2_0 = vdupq_n_u16(0);
            let mut a2_1 = vdupq_n_u16(0);
            let mut a3_0 = vdupq_n_u16(0);
            let mut a3_1 = vdupq_n_u16(0);
            while j + 16 <= dim {
                let x0 = vld1q_u16(w1_ptr.add(j));
                let x1 = vld1q_u16(w1_ptr.add(j + 8));
                a0_0 = fmla_f16x8(a0_0, x0, vld1q_u16(p0.add(j)));
                a0_1 = fmla_f16x8(a0_1, x1, vld1q_u16(p0.add(j + 8)));
                a1_0 = fmla_f16x8(a1_0, x0, vld1q_u16(p1.add(j)));
                a1_1 = fmla_f16x8(a1_1, x1, vld1q_u16(p1.add(j + 8)));
                a2_0 = fmla_f16x8(a2_0, x0, vld1q_u16(p2.add(j)));
                a2_1 = fmla_f16x8(a2_1, x1, vld1q_u16(p2.add(j + 8)));
                a3_0 = fmla_f16x8(a3_0, x0, vld1q_u16(p3.add(j)));
                a3_1 = fmla_f16x8(a3_1, x1, vld1q_u16(p3.add(j + 8)));
                j += 16;
            }
            while j + 8 <= dim {
                let x0 = vld1q_u16(w1_ptr.add(j));
                a0_0 = fmla_f16x8(a0_0, x0, vld1q_u16(p0.add(j)));
                a1_0 = fmla_f16x8(a1_0, x0, vld1q_u16(p1.add(j)));
                a2_0 = fmla_f16x8(a2_0, x0, vld1q_u16(p2.add(j)));
                a3_0 = fmla_f16x8(a3_0, x0, vld1q_u16(p3.add(j)));
                j += 8;
            }
            (
                hsum_f16x8_pair_to_f32(a0_0, a0_1),
                hsum_f16x8_pair_to_f32(a1_0, a1_1),
                hsum_f16x8_pair_to_f32(a2_0, a2_1),
                hsum_f16x8_pair_to_f32(a3_0, a3_1),
            )
        };
        while j < dim {
            let x = f16_to_f32(w1_f16[j]);
            s0 += x * f16_to_f32(row0[j]);
            s1 += x * f16_to_f32(row1[j]);
            s2 += x * f16_to_f32(row2[j]);
            s3 += x * f16_to_f32(row3[j]);
            j += 1;
        }
        if !s0.is_finite() {
            s0 = markov_add_bias_f16_row_f32(w1_f16, row0, dim);
        }
        if !s1.is_finite() {
            s1 = markov_add_bias_f16_row_f32(w1_f16, row1, dim);
        }
        if !s2.is_finite() {
            s2 = markov_add_bias_f16_row_f32(w1_f16, row2, dim);
        }
        if !s3.is_finite() {
            s3 = markov_add_bias_f16_row_f32(w1_f16, row3, dim);
        }
        out_chunk[r] += s0;
        out_chunk[r + 1] += s1;
        out_chunk[r + 2] += s2;
        out_chunk[r + 3] += s3;
        r += 4;
    }

    while r < rows {
        let row = &w2_chunk[r * dim..(r + 1) * dim];
        let p = row.as_ptr();
        let mut j = 0usize;
        let mut s = unsafe {
            let mut a0 = vdupq_n_u16(0);
            let mut a1 = vdupq_n_u16(0);
            while j + 16 <= dim {
                let x0 = vld1q_u16(w1_ptr.add(j));
                let x1 = vld1q_u16(w1_ptr.add(j + 8));
                a0 = fmla_f16x8(a0, x0, vld1q_u16(p.add(j)));
                a1 = fmla_f16x8(a1, x1, vld1q_u16(p.add(j + 8)));
                j += 16;
            }
            while j + 8 <= dim {
                let x0 = vld1q_u16(w1_ptr.add(j));
                a0 = fmla_f16x8(a0, x0, vld1q_u16(p.add(j)));
                j += 8;
            }
            hsum_f16x8_pair_to_f32(a0, a1)
        };
        while j < dim {
            s += f16_to_f32(w1_f16[j]) * f16_to_f32(row[j]);
            j += 1;
        }
        if !s.is_finite() {
            s = markov_add_bias_f16_row_f32(w1_f16, row, dim);
        }
        out_chunk[r] += s;
        r += 1;
    }
}

/// Accumulate `out[r] += dot(f16(w1_f16[..dim]), f16(w2_chunk[r*dim..(r+1)*dim]))` for every row `r`.
///
/// On `aarch64` with `FEAT_FP16`, executes 4-row-batched native FP16 `fmla .8h` accumulation
/// with zero `fcvtl`/`fcvtl2` inside the inner dot-product loop, reducing once per row to `f32`.
/// If any row's FP16 accumulation overflows or becomes non-finite, that row transparently falls
/// back to exact FP32 accumulation so finite inputs never produce `NaN`/`Inf`.
#[inline]
pub fn markov_add_bias_f16_packed(
    w1_f16: &[u16],
    w2_chunk: &[u16],
    out_chunk: &mut [f32],
    dim: usize,
) {
    #[cfg(target_arch = "aarch64")]
    if has_arm_fp16() {
        // SAFETY: guarded by runtime `has_arm_fp16()` check.
        unsafe {
            markov_add_bias_f16_packed_neon(w1_f16, w2_chunk, out_chunk, dim);
        }
        return;
    }
    markov_add_bias_f16_packed_scalar(w1_f16, w2_chunk, out_chunk, dim);
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn gdn_rollback_head_update_scalar(
    prev_state: &[f32],
    out_state: &mut [f32],
    kw: &[f32],
    u_head: &[f32],
    damp: f32,
    accepted_m: usize,
    head_dim: usize,
    fuse_roundtrip_f16: bool,
) -> bool {
    for i in 0..head_dim {
        let sr = &prev_state[i * head_dim..(i + 1) * head_dim];
        let dr = &mut out_state[i * head_dim..(i + 1) * head_dim];
        for j in 0..head_dim {
            dr[j] = sr[j] * damp;
        }
        for t in 0..accepted_m {
            let kw_ti = kw[t * head_dim + i];
            let ur = &u_head[t * head_dim..(t + 1) * head_dim];
            for j in 0..head_dim {
                dr[j] += kw_ti * ur[j];
            }
        }
        if fuse_roundtrip_f16 && !roundtrip_f16_slice_scalar(dr) {
            return false;
        }
    }
    true
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "fp16")]
#[allow(clippy::too_many_arguments)]
unsafe fn gdn_rollback_head_update_neon(
    prev_state: &[f32],
    out_state: &mut [f32],
    kw: &[f32],
    u_head: &[f32],
    damp: f32,
    accepted_m: usize,
    head_dim: usize,
    fuse_roundtrip_f16: bool,
) -> bool {
    use core::arch::aarch64::*;
    let mat_elems = head_dim.checked_mul(head_dim).expect("gdn head_dim overflow");
    let step_elems = accepted_m.checked_mul(head_dim).expect("gdn step overflow");
    assert!(
        head_dim.is_multiple_of(16)
            && prev_state.len() >= mat_elems
            && out_state.len() >= mat_elems
            && kw.len() >= step_elems
            && u_head.len() >= step_elems
    );

    let mut neon_ok = vdupq_n_u32(u32::MAX);
    let mut neon_bad_h = vdup_n_u16(0u16);
    let f16_exp_mask = vdup_n_u16(0x7C00u16);
    let limit = vdupq_n_f32(65_520.0);

    for i in 0..head_dim {
        unsafe {
            let sr_ptr = prev_state.as_ptr().add(i * head_dim);
            let dr_ptr = out_state.as_mut_ptr().add(i * head_dim);
            let mut j = 0usize;
            while j < head_dim {
                let mut d0 = vmulq_n_f32(vld1q_f32(sr_ptr.add(j)), damp);
                let mut d1 = vmulq_n_f32(vld1q_f32(sr_ptr.add(j + 4)), damp);
                let mut d2 = vmulq_n_f32(vld1q_f32(sr_ptr.add(j + 8)), damp);
                let mut d3 = vmulq_n_f32(vld1q_f32(sr_ptr.add(j + 12)), damp);
                for t in 0..accepted_m {
                    let kw_ti = *kw.get_unchecked(t * head_dim + i);
                    let ur_ptr = u_head.as_ptr().add(t * head_dim + j);
                    // Keep separate IEEE-754 mul + add (no FMA) to match scalar rollback bit-for-bit.
                    d0 = vaddq_f32(d0, vmulq_n_f32(vld1q_f32(ur_ptr), kw_ti));
                    d1 = vaddq_f32(d1, vmulq_n_f32(vld1q_f32(ur_ptr.add(4)), kw_ti));
                    d2 = vaddq_f32(d2, vmulq_n_f32(vld1q_f32(ur_ptr.add(8)), kw_ti));
                    d3 = vaddq_f32(d3, vmulq_n_f32(vld1q_f32(ur_ptr.add(12)), kw_ti));
                }
                if fuse_roundtrip_f16 {
                    neon_ok = vandq_u32(neon_ok, vcltq_f32(vabsq_f32(d0), limit));
                    neon_ok = vandq_u32(neon_ok, vcltq_f32(vabsq_f32(d1), limit));
                    neon_ok = vandq_u32(neon_ok, vcltq_f32(vabsq_f32(d2), limit));
                    neon_ok = vandq_u32(neon_ok, vcltq_f32(vabsq_f32(d3), limit));
                    let (r0, h0) = f16_roundtrip_4_checked(d0);
                    let (r1, h1) = f16_roundtrip_4_checked(d1);
                    let (r2, h2) = f16_roundtrip_4_checked(d2);
                    let (r3, h3) = f16_roundtrip_4_checked(d3);
                    neon_bad_h = vorr_u16(neon_bad_h, vceq_u16(vand_u16(h0, f16_exp_mask), f16_exp_mask));
                    neon_bad_h = vorr_u16(neon_bad_h, vceq_u16(vand_u16(h1, f16_exp_mask), f16_exp_mask));
                    neon_bad_h = vorr_u16(neon_bad_h, vceq_u16(vand_u16(h2, f16_exp_mask), f16_exp_mask));
                    neon_bad_h = vorr_u16(neon_bad_h, vceq_u16(vand_u16(h3, f16_exp_mask), f16_exp_mask));
                    d0 = r0;
                    d1 = r1;
                    d2 = r2;
                    d3 = r3;
                }
                vst1q_f32(dr_ptr.add(j), d0);
                vst1q_f32(dr_ptr.add(j + 4), d1);
                vst1q_f32(dr_ptr.add(j + 8), d2);
                vst1q_f32(dr_ptr.add(j + 12), d3);
                j += 16;
            }
        }
    }

    if fuse_roundtrip_f16 && (vminvq_u32(neon_ok) != u32::MAX || vmaxv_u16(neon_bad_h) != 0) {
        return false;
    }
    true
}

/// Per-head WY Gated DeltaNet state rollback update:
/// `out_state[i, j] = prev_state[i, j] * damp + sum_{t=0..accepted_m} kw[t, i] * u_head[t, j]`.
///
/// Keeps separate IEEE-754 mul + add (no FMA) to match scalar rollback bit-for-bit.
/// When `fuse_roundtrip_f16` is true, performs an in-register checked IEEE-754 binary16
/// round-trip and returns `false` if any output element is non-finite or overflows FP16.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn gdn_rollback_head_update(
    prev_state: &[f32],
    out_state: &mut [f32],
    kw: &[f32],
    u_head: &[f32],
    damp: f32,
    accepted_m: usize,
    head_dim: usize,
    fuse_roundtrip_f16: bool,
) -> bool {
    #[cfg(target_arch = "aarch64")]
    if has_arm_fp16() && head_dim.is_multiple_of(16) {
        // SAFETY: guarded by runtime `has_arm_fp16()` check and `head_dim % 16 == 0`.
        return unsafe {
            gdn_rollback_head_update_neon(
                prev_state,
                out_state,
                kw,
                u_head,
                damp,
                accepted_m,
                head_dim,
                fuse_roundtrip_f16,
            )
        };
    }
    gdn_rollback_head_update_scalar(
        prev_state,
        out_state,
        kw,
        u_head,
        damp,
        accepted_m,
        head_dim,
        fuse_roundtrip_f16,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_f32_finite_handles_tails_and_specials() {
        assert!(all_f32_finite(&[]));
        assert!(all_f32_finite(&[0.0, -0.0, 1.0, -65_504.0, f32::MAX, f32::MIN_POSITIVE]));
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            for len in 1..=20 {
                let mut v = vec![1.0f32; len];
                v[len - 1] = bad;
                assert!(!all_f32_finite(&v), "bad={bad} len={len}");
            }
        }
    }

    #[test]
    fn roundtrip_f16_bounds_and_copy() {
        let mut ok = vec![0.0f32, -0.0, 1.5, -65_504.0, 65_519.996, 1.0 + 2.0f32.powi(-12)];
        let mut dst = vec![0.0f32; ok.len()];
        assert!(copy_roundtrip_f16_slice(&ok, &mut dst));
        assert!(roundtrip_f16_slice(&mut ok));
        assert_eq!(ok, dst);
        assert_eq!(ok[5], 1.0);
        assert!(!roundtrip_f16_slice(&mut [65_520.0]));
        assert!(!roundtrip_f16_slice(&mut [-65_520.0]));
        assert!(!roundtrip_f16_slice(&mut [f32::NAN]));
        assert!(!roundtrip_f16_slice(&mut [f32::INFINITY]));
        assert!(!copy_roundtrip_f16_slice(&[1.0], &mut []));
    }

    #[test]
    fn markov_and_gdn_update_match_scalar() {
        let dim = 32usize;
        let w1: Vec<f32> = (0..dim).map(|i| (i as f32 - 16.0) * 0.05).collect();
        let w2: Vec<u16> = (0..4 * dim)
            .map(|i| f16_from_f32_finite(((i % 19) as f32 - 9.0) * 0.1))
            .collect();
        let mut out_pub = vec![0.5f32; 4];
        let mut out_ref = vec![0.5f32; 4];
        markov_add_bias_f16(&w1, &w2, &mut out_pub, dim);
        markov_add_bias_f16_scalar(&w1, &w2, &mut out_ref, dim);
        for (a, b) in out_pub.iter().zip(&out_ref) {
            assert!((a - b).abs() < 1e-5, "{a} vs {b}");
        }

        let hd = 16usize;
        let m = 2usize;
        let prev: Vec<f32> = (0..hd * hd).map(|i| (i as f32) * 0.001 - 0.1).collect();
        let kw: Vec<f32> = (0..m * hd).map(|i| (i as f32) * 0.01).collect();
        let u: Vec<f32> = (0..m * hd).map(|i| -0.05 + (i as f32) * 0.005).collect();
        let mut out_g = vec![0.0f32; hd * hd];
        let mut ref_g = vec![0.0f32; hd * hd];
        assert!(gdn_rollback_head_update(&prev, &mut out_g, &kw, &u, 0.9, m, hd, true));
        assert!(gdn_rollback_head_update_scalar(&prev, &mut ref_g, &kw, &u, 0.9, m, hd, true));
        for (a, b) in out_g.iter().zip(&ref_g) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }

    #[test]
    fn markov_packed_matches_fp32_across_tails_and_overflow_fallback() {
        let mut seed = 0x5EED_CAFE_1234u64;
        let mut rnd = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((seed >> 40) as f32 / 16_777_216.0) - 0.5) * 0.4
        };
        // Cover realistic Markov dim=256 as well as non-multiple-of-16 dims and non-multiple-of-4 rows.
        for &dim in &[1usize, 7, 8, 13, 16, 25, 256] {
            for &rows in &[0usize, 1, 2, 3, 4, 5, 7, 9] {
                let w1_f16: Vec<u16> = (0..dim).map(|_| f16_from_f32_finite(rnd())).collect();
                let w2_f16: Vec<u16> = (0..rows * dim).map(|_| f16_from_f32_finite(rnd())).collect();
                let mut out_packed = vec![0.25f32; rows];
                let mut out_ref = vec![0.25f32; rows];
                markov_add_bias_f16_packed(&w1_f16, &w2_f16, &mut out_packed, dim);
                markov_add_bias_f16_packed_scalar(&w1_f16, &w2_f16, &mut out_ref, dim);
                let tol = if has_arm_fp16() { 2e-2 } else { 1e-6 };
                for (r, (&got, &exp)) in out_packed.iter().zip(&out_ref).enumerate() {
                    assert!(
                        got.is_finite() && (got - exp).abs() <= tol + tol * exp.abs(),
                        "dim={dim} rows={rows} r={r} got={got} exp={exp}"
                    );
                }
            }
        }
        // Overflow guard: large finite values whose dot product exceeds FP16 max (65504)
        // must fall back per-row to exact FP32 accumulation instead of returning Inf/NaN.
        let dim = 32usize;
        let rows = 6usize;
        let w1_big = vec![f16_from_f32_finite(200.0); dim];
        let mut w2_big = vec![f16_from_f32_finite(0.1); rows * dim];
        // Row 1 overflows positively (> 65504); row 4 overflows and cancels across halves.
        for j in 0..dim {
            w2_big[dim + j] = f16_from_f32_finite(500.0);
            w2_big[4 * dim + j] = f16_from_f32_finite(if j < 16 { 500.0 } else { -500.0 });
        }
        let mut out_big = vec![1.0f32; rows];
        let mut ref_big = vec![1.0f32; rows];
        markov_add_bias_f16_packed(&w1_big, &w2_big, &mut out_big, dim);
        markov_add_bias_f16_packed_scalar(&w1_big, &w2_big, &mut ref_big, dim);
        for (r, (&got, &exp)) in out_big.iter().zip(&ref_big).enumerate() {
            assert!(got.is_finite(), "overflow fallback failed at row {r}: got={got}");
            assert!((got - exp).abs() <= 1e-2 + 1e-2 * exp.abs(), "row={r} got={got} exp={exp}");
        }
        assert!((out_big[1] - (1.0 + 32.0 * 200.0 * 500.0)).abs() < 1e-2);
        assert!((out_big[4] - 1.0).abs() < 1e-2);
    }
}
