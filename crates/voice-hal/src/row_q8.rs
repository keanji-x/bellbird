//! Single-vector projection using one symmetric FP32 scale per output row.
use crate::thread_pool::ClusterThreadPool;

/// Row-major canonical storage. No ISA-specific packing is needed.
pub struct RowQ8<'a> {
    weights: &'a [u8],
    scales: Vec<f32>,
    k: usize,
}

impl<'a> RowQ8<'a> {
    pub fn from_payload(n: usize, k: usize, bytes: &'a [u8]) -> Option<Self> {
        // Each accumulator adds at most 128*127 per element.
        if n == 0
            || k == 0
            || k > i32::MAX as usize / (128 * 127)
            || bytes.len() != n.checked_mul(k + 4)?
        {
            return None;
        }
        let (s, weights) = bytes.split_at(n * 4);
        let scales: Vec<_> = s
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        if !scales.iter().all(|v| v.is_finite() && *v > 0.) {
            return None;
        }
        Some(Self { weights, scales, k })
    }

    pub fn shape(&self) -> (usize, usize) {
        (self.scales.len(), self.k)
    }

    pub fn project(&self, pool: &ClusterThreadPool, x: &[f32], y: &mut [f32], scratch: &mut [i8]) {
        assert_eq!(self.shape(), (y.len(), x.len()));
        let (hi, lo) = scratch[..2 * self.k].split_at_mut(self.k);
        let unit = quantize_activation(x, hi, lo);
        #[cfg(target_arch = "aarch64")]
        let fast = std::arch::is_aarch64_feature_detected!("dotprod") && self.k.is_multiple_of(16);
        pool.parallel_chunks_mut(y, 16, |chunk, ys| {
            let start = chunk * 16;
            #[cfg(target_arch = "aarch64")]
            if fast {
                let mut j = 0;
                while j + 4 <= ys.len() {
                    let row = start + j;
                    let w0 = &self.weights[row * self.k..(row + 1) * self.k];
                    let w1 = &self.weights[(row + 1) * self.k..(row + 2) * self.k];
                    let w2 = &self.weights[(row + 2) * self.k..(row + 3) * self.k];
                    let w3 = &self.weights[(row + 3) * self.k..(row + 4) * self.k];
                    // SAFETY: runtime dotprod check, equal slice lengths divisible by 16.
                    let sums = unsafe { dotprod4(w0, w1, w2, w3, hi, lo) };
                    for r in 0..4 {
                        let (h, l) = sums[r];
                        ys[j + r] =
                            (h as f32 + l as f32 * (1.0 / 128.0)) * self.scales[row + r] * unit;
                    }
                    j += 4;
                }
                while j < ys.len() {
                    let row = start + j;
                    let w = &self.weights[row * self.k..(row + 1) * self.k];
                    // SAFETY: runtime dotprod check, equal slice lengths divisible by 16.
                    let (h, l) = unsafe { dotprod(w, hi, lo) };
                    ys[j] = (h as f32 + l as f32 * (1.0 / 128.0)) * self.scales[row] * unit;
                    j += 1;
                }
                return;
            }
            for (j, out) in ys.iter_mut().enumerate() {
                let row = start + j;
                let w = &self.weights[row * self.k..(row + 1) * self.k];
                let sums = scalar(w, hi, lo);
                *out = (sums.0 as f32 + sums.1 as f32 * (1.0 / 128.0)) * self.scales[row] * unit;
            }
        });
    }
}

#[inline]
fn quantize_activation(x: &[f32], hi: &mut [i8], lo: &mut [i8]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on AArch64; slice lengths are guaranteed equal by caller.
        unsafe { quantize_activation_neon(x, hi, lo) }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let unit = x.iter().fold(1e-12_f32, |p, v| p.max(v.abs())) / 127.;
        for (i, &v) in x.iter().enumerate() {
            let a = v / unit;
            hi[i] = a.round_ties_even() as i8;
            lo[i] = ((a - hi[i] as f32) * 128.).round_ties_even() as i8;
        }
        unit
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn quantize_activation_neon(x: &[f32], hi: &mut [i8], lo: &mut [i8]) -> f32 {
    use std::arch::aarch64::*;
    let n = x.len();
    let px = x.as_ptr();
    let mut peak = vdupq_n_f32(1e-12_f32);
    let mut i = 0usize;
    while i + 4 <= n {
        peak = vmaxq_f32(peak, vabsq_f32(vld1q_f32(px.add(i))));
        i += 4;
    }
    let mut max_abs = vmaxvq_f32(peak);
    while i < n {
        max_abs = max_abs.max(x[i].abs());
        i += 1;
    }
    let unit = max_abs / 127.0_f32;
    let vunit = vdupq_n_f32(unit);
    let phi = hi.as_mut_ptr();
    let plo = lo.as_mut_ptr();
    let mut j = 0usize;
    while j + 8 <= n {
        let a = vdivq_f32(vld1q_f32(px.add(j)), vunit);
        let b = vdivq_f32(vld1q_f32(px.add(j + 4)), vunit);
        let ah = vrndnq_f32(a);
        let bh = vrndnq_f32(b);
        let h8 = vmovn_s16(vcombine_s16(
            vmovn_s32(vcvtnq_s32_f32(ah)),
            vmovn_s32(vcvtnq_s32_f32(bh)),
        ));
        vst1_s8(phi.add(j), h8);
        let al = vmulq_n_f32(vsubq_f32(a, ah), 128.0);
        let bl = vmulq_n_f32(vsubq_f32(b, bh), 128.0);
        let l8 = vmovn_s16(vcombine_s16(
            vmovn_s32(vcvtnq_s32_f32(al)),
            vmovn_s32(vcvtnq_s32_f32(bl)),
        ));
        vst1_s8(plo.add(j), l8);
        j += 8;
    }
    while j < n {
        let a = x[j] / unit;
        hi[j] = a.round_ties_even() as i8;
        lo[j] = ((a - hi[j] as f32) * 128.).round_ties_even() as i8;
        j += 1;
    }
    unit
}

fn scalar(w: &[u8], hi: &[i8], lo: &[i8]) -> (i32, i32) {
    let (mut h, mut l) = (0, 0);
    for i in 0..w.len() {
        let v = w[i] as i8 as i32;
        h += v * hi[i] as i32;
        l += v * lo[i] as i32;
    }
    (h, l)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn dotprod4(
    w0: &[u8],
    w1: &[u8],
    w2: &[u8],
    w3: &[u8],
    hi: &[i8],
    lo: &[i8],
) -> [(i32, i32); 4] {
    use std::arch::aarch64::*;
    let mut h0 = vdupq_n_s32(0);
    let mut l0 = h0;
    let mut h1 = h0;
    let mut l1 = h0;
    let mut h2 = h0;
    let mut l2 = h0;
    let mut h3 = h0;
    let mut l3 = h0;
    let p0 = w0.as_ptr().cast::<i8>();
    let p1 = w1.as_ptr().cast::<i8>();
    let p2 = w2.as_ptr().cast::<i8>();
    let p3 = w3.as_ptr().cast::<i8>();
    let phi = hi.as_ptr();
    let plo = lo.as_ptr();
    let len = w0.len();
    let mut i = 0usize;
    while i + 32 <= len {
        // SAFETY: caller guarantees all slices have equal length `len` divisible by 16.
        unsafe {
            let a0 = vld1q_s8(phi.add(i));
            let b0 = vld1q_s8(plo.add(i));
            let v00 = vld1q_s8(p0.add(i));
            let v10 = vld1q_s8(p1.add(i));
            let v20 = vld1q_s8(p2.add(i));
            let v30 = vld1q_s8(p3.add(i));
            h0 = vdotq_s32(h0, v00, a0);
            l0 = vdotq_s32(l0, v00, b0);
            h1 = vdotq_s32(h1, v10, a0);
            l1 = vdotq_s32(l1, v10, b0);
            h2 = vdotq_s32(h2, v20, a0);
            l2 = vdotq_s32(l2, v20, b0);
            h3 = vdotq_s32(h3, v30, a0);
            l3 = vdotq_s32(l3, v30, b0);

            let a1 = vld1q_s8(phi.add(i + 16));
            let b1 = vld1q_s8(plo.add(i + 16));
            let v01 = vld1q_s8(p0.add(i + 16));
            let v11 = vld1q_s8(p1.add(i + 16));
            let v21 = vld1q_s8(p2.add(i + 16));
            let v31 = vld1q_s8(p3.add(i + 16));
            h0 = vdotq_s32(h0, v01, a1);
            l0 = vdotq_s32(l0, v01, b1);
            h1 = vdotq_s32(h1, v11, a1);
            l1 = vdotq_s32(l1, v11, b1);
            h2 = vdotq_s32(h2, v21, a1);
            l2 = vdotq_s32(l2, v21, b1);
            h3 = vdotq_s32(h3, v31, a1);
            l3 = vdotq_s32(l3, v31, b1);
        }
        i += 32;
    }
    while i < len {
        // SAFETY: `len` is divisible by 16 so `i + 16 <= len`.
        unsafe {
            let a0 = vld1q_s8(phi.add(i));
            let b0 = vld1q_s8(plo.add(i));
            let v00 = vld1q_s8(p0.add(i));
            let v10 = vld1q_s8(p1.add(i));
            let v20 = vld1q_s8(p2.add(i));
            let v30 = vld1q_s8(p3.add(i));
            h0 = vdotq_s32(h0, v00, a0);
            l0 = vdotq_s32(l0, v00, b0);
            h1 = vdotq_s32(h1, v10, a0);
            l1 = vdotq_s32(l1, v10, b0);
            h2 = vdotq_s32(h2, v20, a0);
            l2 = vdotq_s32(l2, v20, b0);
            h3 = vdotq_s32(h3, v30, a0);
            l3 = vdotq_s32(l3, v30, b0);
        }
        i += 16;
    }
    [
        (vaddvq_s32(h0), vaddvq_s32(l0)),
        (vaddvq_s32(h1), vaddvq_s32(l1)),
        (vaddvq_s32(h2), vaddvq_s32(l2)),
        (vaddvq_s32(h3), vaddvq_s32(l3)),
    ]
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn dotprod(w: &[u8], hi: &[i8], lo: &[i8]) -> (i32, i32) {
    use std::arch::aarch64::*;
    let mut h = vdupq_n_s32(0);
    let mut l = h;
    for i in (0..w.len()).step_by(16) {
        // SAFETY: caller guarantees all three buffers contain this full stripe.
        unsafe {
            let v = vld1q_s8(w.as_ptr().add(i).cast());
            h = vdotq_s32(h, v, vld1q_s8(hi.as_ptr().add(i)));
            l = vdotq_s32(l, v, vld1q_s8(lo.as_ptr().add(i)));
        }
    }
    (vaddvq_s32(h), vaddvq_s32(l))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::thread_pool::ClusterRole;
    #[test]
    fn validates_scales_size_and_accumulator() {
        assert!(RowQ8::from_payload(usize::MAX, 16, &[]).is_none());
        assert!(RowQ8::from_payload(1, usize::MAX, &[]).is_none());
        for scale in [0., -1., f32::INFINITY, f32::NAN] {
            let mut bytes = scale.to_le_bytes().to_vec();
            bytes.push(1);
            assert!(RowQ8::from_payload(1, 1, &bytes).is_none());
        }
    }
    #[test]
    fn projection_handles_signed_rows_and_partial_chunks() {
        let pool = ClusterThreadPool::with_cores(ClusterRole::PerfSteady, vec![0, 1]);
        let mut data = Vec::new();
        for i in 1..=67 {
            data.extend((i as f32).to_le_bytes());
        }
        data.extend([1, 255, 2, 254].repeat(4 * 67));
        let matrix = RowQ8::from_payload(67, 16, &data).unwrap();
        let mut out = [0.; 67];
        matrix.project(
            &pool,
            &[127., -1.25, 0.5, -2.].repeat(4),
            &mut out,
            &mut [0; 32],
        );
        for (i, v) in out.iter().enumerate() {
            assert_eq!(*v, 533. * (i + 1) as f32);
        }
    }
}
