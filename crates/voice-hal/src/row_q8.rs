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
        let unit = x.iter().fold(1e-12_f32, |p, v| p.max(v.abs())) / 127.;
        for (i, &v) in x.iter().enumerate() {
            let a = v / unit;
            hi[i] = a.round_ties_even() as i8;
            lo[i] = ((a - hi[i] as f32) * 128.).round_ties_even() as i8;
        }
        #[cfg(target_arch = "aarch64")]
        let fast = std::arch::is_aarch64_feature_detected!("dotprod") && self.k.is_multiple_of(16);
        pool.parallel_chunks_mut(y, 32, |chunk, ys| {
            let start = chunk * 32;
            for (j, out) in ys.iter_mut().enumerate() {
                let row = start + j;
                let w = &self.weights[row * self.k..(row + 1) * self.k];
                #[cfg(target_arch = "aarch64")]
                let sums = if fast {
                    // SAFETY: runtime feature check, equal slice lengths divisible by 16.
                    unsafe { dotprod(w, hi, lo) }
                } else {
                    scalar(w, hi, lo)
                };
                #[cfg(not(target_arch = "aarch64"))]
                let sums = scalar(w, hi, lo);
                *out = (sums.0 as f32 + sums.1 as f32 / 128.) * self.scales[row] * unit;
            }
        });
    }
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
