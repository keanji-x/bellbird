//! Single-vector projection using one symmetric FP32 scale per output row.
use crate::thread_pool::ClusterThreadPool;
#[cfg(target_arch = "aarch64")]
use crate::topology::runtime_features;

/// Row-major canonical storage. No ISA-specific packing is needed.
pub struct RowQ8<'a> {
    weights: &'a [u8],
    scales: Vec<f32>,
    k: usize,
}

impl<'a> RowQ8<'a> {
    pub fn from_payload(n: usize, k: usize, bytes: &'a [u8]) -> Option<Self> {
        // Each accumulator adds at most 128*128 per element (even if a caller passes -128
        // directly to `project_rows_prequant`).
        if n == 0
            || k == 0
            || k > i32::MAX as usize / (128 * 128)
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

    /// Quantize a single FP32 activation vector into split `(hi, lo)` int8 buffers, returning `unit`.
    #[inline]
    pub fn quantize_activation(x: &[f32], hi: &mut [i8], lo: &mut [i8]) -> f32 {
        assert_eq!(x.len(), hi.len());
        assert_eq!(x.len(), lo.len());
        quantize_activation(x, hi, lo)
    }

    /// Project pre-quantized activation `(hi, lo, unit)` onto output rows `row_start..row_start+out.len()`.
    /// Designed for use inside [`ClusterThreadPool::run_team`] without nested pool dispatches.
    #[inline]
    pub fn project_rows_prequant(
        &self,
        hi: &[i8],
        lo: &[i8],
        unit: f32,
        row_start: usize,
        out: &mut [f32],
    ) {
        assert_eq!(hi.len(), self.k);
        assert_eq!(lo.len(), self.k);
        assert!(row_start
            .checked_add(out.len())
            .is_some_and(|end| end <= self.scales.len()));
        #[cfg(target_arch = "aarch64")]
        let fast = runtime_features().arm_dotprod && self.k.is_multiple_of(16);
        #[cfg(target_arch = "aarch64")]
        if fast {
            let mut j = 0;
            while j + 4 <= out.len() {
                let row = row_start + j;
                let w0 = &self.weights[row * self.k..(row + 1) * self.k];
                let w1 = &self.weights[(row + 1) * self.k..(row + 2) * self.k];
                let w2 = &self.weights[(row + 2) * self.k..(row + 3) * self.k];
                let w3 = &self.weights[(row + 3) * self.k..(row + 4) * self.k];
                // SAFETY: runtime dotprod check, equal slice lengths divisible by 16.
                let sums = unsafe { dotprod4(w0, w1, w2, w3, hi, lo) };
                for r in 0..4 {
                    let (h, l) = sums[r];
                    out[j + r] =
                        (h as f32 + l as f32 * (1.0 / 128.0)) * self.scales[row + r] * unit;
                }
                j += 4;
            }
            while j < out.len() {
                let row = row_start + j;
                let w = &self.weights[row * self.k..(row + 1) * self.k];
                // SAFETY: runtime dotprod check, equal slice lengths divisible by 16.
                let (h, l) = unsafe { dotprod(w, hi, lo) };
                out[j] = (h as f32 + l as f32 * (1.0 / 128.0)) * self.scales[row] * unit;
                j += 1;
            }
            return;
        }
        for (j, dst) in out.iter_mut().enumerate() {
            let row = row_start + j;
            let w = &self.weights[row * self.k..(row + 1) * self.k];
            let sums = scalar(w, hi, lo);
            *dst = (sums.0 as f32 + sums.1 as f32 * (1.0 / 128.0)) * self.scales[row] * unit;
        }
    }

    pub fn project(&self, pool: &ClusterThreadPool, x: &[f32], y: &mut [f32], scratch: &mut [i8]) {
        assert_eq!(self.shape(), (y.len(), x.len()));
        let (hi, lo) = scratch[..2 * self.k].split_at_mut(self.k);
        let unit = quantize_activation(x, hi, lo);
        pool.parallel_chunks_mut(y, 16, |chunk, ys| {
            self.project_rows_prequant(hi, lo, unit, chunk * 16, ys);
        });
    }

    /// Batched projection `y[m, n] = x[m, k] * W[n, k]^T`, reading each weight row once across
    /// up to 4 input tokens (using ARM `i8mm` `SMMLA` or `dotprod` on AArch64).
    pub fn project_batch(&self, pool: &ClusterThreadPool, m: usize, x: &[f32], y: &mut [f32]) {
        let (n, k) = self.shape();
        assert_eq!(x.len(), m.checked_mul(k).expect("project_batch x overflow"));
        assert_eq!(y.len(), m.checked_mul(n).expect("project_batch y overflow"));
        if m == 0 {
            return;
        }
        if m == 1 {
            let mut scratch = vec![0i8; 2 * k];
            self.project(pool, x, y, &mut scratch);
            return;
        }

        let mut hi_all = vec![0i8; m * k];
        let mut lo_all = vec![0i8; m * k];
        let mut units = vec![0.0_f32; m];
        {
            struct SendMutPtr<T>(*mut T);
            unsafe impl<T: Send> Sync for SendMutPtr<T> {}
            impl<T> SendMutPtr<T> {
                #[inline]
                fn ptr(&self) -> *mut T {
                    self.0
                }
            }
            let phi = SendMutPtr(hi_all.as_mut_ptr());
            let plo = SendMutPtr(lo_all.as_mut_ptr());
            pool.parallel_chunks_mut(&mut units, 1, |first_t, u_slice| {
                for (local_t, u_slot) in u_slice.iter_mut().enumerate() {
                    let t = first_t + local_t;
                    // SAFETY: disjoint `[t*k..(t+1)*k)` slices per token `t`.
                    let (hi_t, lo_t) = unsafe {
                        (
                            std::slice::from_raw_parts_mut(phi.ptr().add(t * k), k),
                            std::slice::from_raw_parts_mut(plo.ptr().add(t * k), k),
                        )
                    };
                    *u_slot = quantize_activation(&x[t * k..(t + 1) * k], hi_t, lo_t);
                }
            });
        }

        // Write into row-major `y[t * n + row]` by partitioning disjoint output row ranges across workers.
        struct SendMutF32(*mut f32);
        unsafe impl Sync for SendMutF32 {}
        impl SendMutF32 {
            #[inline]
            fn ptr(&self) -> *mut f32 {
                self.0
            }
        }
        let py = SendMutF32(y.as_mut_ptr());

        #[cfg(target_arch = "aarch64")]
        let use_i8mm = runtime_features().arm_i8mm && k.is_multiple_of(8);
        #[cfg(target_arch = "aarch64")]
        let use_dot = runtime_features().arm_dotprod && k.is_multiple_of(16);

        pool.parallel_for(n, 16, |row_start, row_end| {
            let mut row = row_start;
            #[cfg(target_arch = "aarch64")]
            if use_i8mm {
                while row + 4 <= row_end {
                    let w0 = &self.weights[row * k..(row + 1) * k];
                    let w1 = &self.weights[(row + 1) * k..(row + 2) * k];
                    let w2 = &self.weights[(row + 2) * k..(row + 3) * k];
                    let w3 = &self.weights[(row + 3) * k..(row + 4) * k];
                    let mut t = 0usize;
                    while t + 4 <= m {
                        // SAFETY: runtime i8mm check, k % 8 == 0, disjoint output columns `row..row+4`.
                        let res = unsafe {
                            i8mm_4x4(
                                w0,
                                w1,
                                w2,
                                w3,
                                &hi_all[t * k..(t + 4) * k],
                                &lo_all[t * k..(t + 4) * k],
                                k,
                            )
                        };
                        for ti in 0..4 {
                            let u = units[t + ti];
                            for r in 0..4 {
                                let (h, l) = res[ti][r];
                                let val = (h as f32 + l as f32 * (1.0 / 128.0))
                                    * self.scales[row + r]
                                    * u;
                                // SAFETY: disjoint `(t + ti, row + r)` write within `y`.
                                unsafe { *py.ptr().add((t + ti) * n + row + r) = val };
                            }
                        }
                        t += 4;
                    }
                    while t + 2 <= m {
                        let res = unsafe {
                            i8mm_2x4(
                                w0,
                                w1,
                                w2,
                                w3,
                                &hi_all[t * k..(t + 2) * k],
                                &lo_all[t * k..(t + 2) * k],
                                k,
                            )
                        };
                        for ti in 0..2 {
                            let u = units[t + ti];
                            for r in 0..4 {
                                let (h, l) = res[ti][r];
                                let val = (h as f32 + l as f32 * (1.0 / 128.0))
                                    * self.scales[row + r]
                                    * u;
                                unsafe { *py.ptr().add((t + ti) * n + row + r) = val };
                            }
                        }
                        t += 2;
                    }
                    while t < m {
                        let hi_t = &hi_all[t * k..(t + 1) * k];
                        let lo_t = &lo_all[t * k..(t + 1) * k];
                        let u = units[t];
                        for r in 0..4 {
                            let w = &self.weights[(row + r) * k..(row + r + 1) * k];
                            let (h, l) = if use_dot {
                                unsafe { dotprod(w, hi_t, lo_t) }
                            } else {
                                scalar(w, hi_t, lo_t)
                            };
                            let val =
                                (h as f32 + l as f32 * (1.0 / 128.0)) * self.scales[row + r] * u;
                            unsafe { *py.ptr().add(t * n + row + r) = val };
                        }
                        t += 1;
                    }
                    row += 4;
                }
            } else if use_dot {
                while row + 4 <= row_end {
                    let w0 = &self.weights[row * k..(row + 1) * k];
                    let w1 = &self.weights[(row + 1) * k..(row + 2) * k];
                    let w2 = &self.weights[(row + 2) * k..(row + 3) * k];
                    let w3 = &self.weights[(row + 3) * k..(row + 4) * k];
                    for t in 0..m {
                        let hi_t = &hi_all[t * k..(t + 1) * k];
                        let lo_t = &lo_all[t * k..(t + 1) * k];
                        let sums = unsafe { dotprod4(w0, w1, w2, w3, hi_t, lo_t) };
                        let u = units[t];
                        for r in 0..4 {
                            let (h, l) = sums[r];
                            let val =
                                (h as f32 + l as f32 * (1.0 / 128.0)) * self.scales[row + r] * u;
                            unsafe { *py.ptr().add(t * n + row + r) = val };
                        }
                    }
                    row += 4;
                }
            }
            while row < row_end {
                let w = &self.weights[row * k..(row + 1) * k];
                let scale = self.scales[row];
                for t in 0..m {
                    let hi_t = &hi_all[t * k..(t + 1) * k];
                    let lo_t = &lo_all[t * k..(t + 1) * k];
                    #[cfg(target_arch = "aarch64")]
                    let (h, l) = if use_dot {
                        unsafe { dotprod(w, hi_t, lo_t) }
                    } else {
                        scalar(w, hi_t, lo_t)
                    };
                    #[cfg(not(target_arch = "aarch64"))]
                    let (h, l) = scalar(w, hi_t, lo_t);
                    let val = (h as f32 + l as f32 * (1.0 / 128.0)) * scale * units[t];
                    // SAFETY: disjoint `(t, row)` write within `y`.
                    unsafe { *py.ptr().add(t * n + row) = val };
                }
                row += 1;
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
#[target_feature(enable = "i8mm")]
#[inline]
unsafe fn smmla_s32(
    mut acc: std::arch::aarch64::int32x4_t,
    a: std::arch::aarch64::int8x16_t,
    b: std::arch::aarch64::int8x16_t,
) -> std::arch::aarch64::int32x4_t {
    // SAFETY: caller enforces `#[target_feature(enable = "i8mm")]` and runtime feature check.
    unsafe {
        std::arch::asm!(
            "smmla {acc:v}.4s, {a:v}.16b, {b:v}.16b",
            acc = inout(vreg) acc,
            a = in(vreg) a,
            b = in(vreg) b,
            options(pure, nomem, nostack),
        );
    }
    acc
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "i8mm")]
unsafe fn i8mm_4x4(
    w0: &[u8],
    w1: &[u8],
    w2: &[u8],
    w3: &[u8],
    hi: &[i8],
    lo: &[i8],
    k: usize,
) -> [[(i32, i32); 4]; 4] {
    use std::arch::aarch64::*;
    let p0 = w0.as_ptr().cast::<i8>();
    let p1 = w1.as_ptr().cast::<i8>();
    let p2 = w2.as_ptr().cast::<i8>();
    let p3 = w3.as_ptr().cast::<i8>();
    let h0_ptr = hi.as_ptr();
    let h1_ptr = hi.as_ptr().add(k);
    let h2_ptr = hi.as_ptr().add(2 * k);
    let h3_ptr = hi.as_ptr().add(3 * k);
    let l0_ptr = lo.as_ptr();
    let l1_ptr = lo.as_ptr().add(k);
    let l2_ptr = lo.as_ptr().add(2 * k);
    let l3_ptr = lo.as_ptr().add(3 * k);

    let mut h01_01 = vdupq_n_s32(0);
    let mut l01_01 = h01_01;
    let mut h01_23 = h01_01;
    let mut l01_23 = h01_01;
    let mut h23_01 = h01_01;
    let mut l23_01 = h01_01;
    let mut h23_23 = h01_01;
    let mut l23_23 = h01_01;

    let mut i = 0usize;
    while i < k {
        // SAFETY: `k` is divisible by 8; all weight/activation slices cover `k` bytes per row.
        unsafe {
            let b01 = vcombine_s8(vld1_s8(p0.add(i)), vld1_s8(p1.add(i)));
            let b23 = vcombine_s8(vld1_s8(p2.add(i)), vld1_s8(p3.add(i)));
            let ah01 = vcombine_s8(vld1_s8(h0_ptr.add(i)), vld1_s8(h1_ptr.add(i)));
            let al01 = vcombine_s8(vld1_s8(l0_ptr.add(i)), vld1_s8(l1_ptr.add(i)));
            let ah23 = vcombine_s8(vld1_s8(h2_ptr.add(i)), vld1_s8(h3_ptr.add(i)));
            let al23 = vcombine_s8(vld1_s8(l2_ptr.add(i)), vld1_s8(l3_ptr.add(i)));

            h01_01 = smmla_s32(h01_01, ah01, b01);
            l01_01 = smmla_s32(l01_01, al01, b01);
            h01_23 = smmla_s32(h01_23, ah01, b23);
            l01_23 = smmla_s32(l01_23, al01, b23);
            h23_01 = smmla_s32(h23_01, ah23, b01);
            l23_01 = smmla_s32(l23_01, al23, b01);
            h23_23 = smmla_s32(h23_23, ah23, b23);
            l23_23 = smmla_s32(l23_23, al23, b23);
        }
        i += 8;
    }

    let mut h_a = [0i32; 4];
    let mut l_a = [0i32; 4];
    let mut h_b = [0i32; 4];
    let mut l_b = [0i32; 4];
    let mut h_c = [0i32; 4];
    let mut l_c = [0i32; 4];
    let mut h_d = [0i32; 4];
    let mut l_d = [0i32; 4];
    unsafe {
        vst1q_s32(h_a.as_mut_ptr(), h01_01);
        vst1q_s32(l_a.as_mut_ptr(), l01_01);
        vst1q_s32(h_b.as_mut_ptr(), h01_23);
        vst1q_s32(l_b.as_mut_ptr(), l01_23);
        vst1q_s32(h_c.as_mut_ptr(), h23_01);
        vst1q_s32(l_c.as_mut_ptr(), l23_01);
        vst1q_s32(h_d.as_mut_ptr(), h23_23);
        vst1q_s32(l_d.as_mut_ptr(), l23_23);
    }
    [
        [(h_a[0], l_a[0]), (h_a[1], l_a[1]), (h_b[0], l_b[0]), (h_b[1], l_b[1])],
        [(h_a[2], l_a[2]), (h_a[3], l_a[3]), (h_b[2], l_b[2]), (h_b[3], l_b[3])],
        [(h_c[0], l_c[0]), (h_c[1], l_c[1]), (h_d[0], l_d[0]), (h_d[1], l_d[1])],
        [(h_c[2], l_c[2]), (h_c[3], l_c[3]), (h_d[2], l_d[2]), (h_d[3], l_d[3])],
    ]
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "i8mm")]
unsafe fn i8mm_2x4(
    w0: &[u8],
    w1: &[u8],
    w2: &[u8],
    w3: &[u8],
    hi: &[i8],
    lo: &[i8],
    k: usize,
) -> [[(i32, i32); 4]; 2] {
    use std::arch::aarch64::*;
    let p0 = w0.as_ptr().cast::<i8>();
    let p1 = w1.as_ptr().cast::<i8>();
    let p2 = w2.as_ptr().cast::<i8>();
    let p3 = w3.as_ptr().cast::<i8>();
    let h0_ptr = hi.as_ptr();
    let h1_ptr = hi.as_ptr().add(k);
    let l0_ptr = lo.as_ptr();
    let l1_ptr = lo.as_ptr().add(k);

    let mut h01_01 = vdupq_n_s32(0);
    let mut l01_01 = h01_01;
    let mut h01_23 = h01_01;
    let mut l01_23 = h01_01;

    let mut i = 0usize;
    while i < k {
        unsafe {
            let b01 = vcombine_s8(vld1_s8(p0.add(i)), vld1_s8(p1.add(i)));
            let b23 = vcombine_s8(vld1_s8(p2.add(i)), vld1_s8(p3.add(i)));
            let ah01 = vcombine_s8(vld1_s8(h0_ptr.add(i)), vld1_s8(h1_ptr.add(i)));
            let al01 = vcombine_s8(vld1_s8(l0_ptr.add(i)), vld1_s8(l1_ptr.add(i)));
            h01_01 = smmla_s32(h01_01, ah01, b01);
            l01_01 = smmla_s32(l01_01, al01, b01);
            h01_23 = smmla_s32(h01_23, ah01, b23);
            l01_23 = smmla_s32(l01_23, al01, b23);
        }
        i += 8;
    }

    let mut h_a = [0i32; 4];
    let mut l_a = [0i32; 4];
    let mut h_b = [0i32; 4];
    let mut l_b = [0i32; 4];
    unsafe {
        vst1q_s32(h_a.as_mut_ptr(), h01_01);
        vst1q_s32(l_a.as_mut_ptr(), l01_01);
        vst1q_s32(h_b.as_mut_ptr(), h01_23);
        vst1q_s32(l_b.as_mut_ptr(), l01_23);
    }
    [
        [(h_a[0], l_a[0]), (h_a[1], l_a[1]), (h_b[0], l_b[0]), (h_b[1], l_b[1])],
        [(h_a[2], l_a[2]), (h_a[3], l_a[3]), (h_b[2], l_b[2]), (h_b[3], l_b[3])],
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

    #[test]
    fn project_batch_matches_single_vector_across_sizes() {
        let pool = ClusterThreadPool::with_cores(ClusterRole::PerfSteady, vec![0, 1, 2, 3]);
        // Cover i8mm-eligible non-16-byte K (8, 24, 40) as well as full 16-byte K (32).
        for (n, k) in [(13, 8), (21, 24), (37, 32), (19, 40)] {
            let mut data = Vec::with_capacity(n * (k + 4));
            for row in 0..n {
                let scale = 0.01 * (row as f32 + 1.0);
                data.extend(scale.to_le_bytes());
            }
            for row in 0..n {
                for col in 0..k {
                    let v = (((row * 17 + col * 31) % 251) as i32 - 125) as i8;
                    data.push(v as u8);
                }
            }
            let mat = RowQ8::from_payload(n, k, &data).unwrap();
            for m in [1, 2, 3, 4, 5, 11] {
                let x: Vec<f32> = (0..m * k)
                    .map(|i| ((i as f32) * 0.17).sin() * 3.0)
                    .collect();
                let mut batch_out = vec![0.0_f32; m * n];
                mat.project_batch(&pool, m, &x, &mut batch_out);
                let mut scratch = vec![0i8; 2 * k];
                for t in 0..m {
                    let mut single_out = vec![0.0_f32; n];
                    mat.project(&pool, &x[t * k..(t + 1) * k], &mut single_out, &mut scratch);
                    assert_eq!(
                        &batch_out[t * n..(t + 1) * n],
                        &single_out[..],
                        "mismatch for n={n} k={k} m={m} t={t}"
                    );
                }
            }
        }
    }
}
