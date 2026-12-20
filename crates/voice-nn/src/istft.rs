//! Center-cropped inverse real STFT with a periodic Hann window.
use rustfft::{num_complex::Complex, Fft, FftPlanner};
use std::sync::Arc;
use voice_hal::ClusterThreadPool;

pub struct InverseStft {
    n: usize,
    half_fft: Arc<dyn Fft<f32>>,
    /// Precomputed `i * exp(+i * 2*pi*k / n)` for `k in 0..n/2` (half-size real IFFT pack).
    twiddles: Vec<Complex<f32>>,
    window: Vec<f32>,
    window_sq: Vec<f32>,
    hop: usize,
}

impl InverseStft {
    pub fn new(n: usize, hop: usize) -> Self {
        assert!(hop > 0 && hop < n && n.is_multiple_of(2));
        let half = n / 2;
        let twiddles = (0..half)
            .map(|k| {
                let angle = std::f64::consts::TAU * (k as f64) / (n as f64);
                let (s, c) = angle.sin_cos();
                // Multiply `i * (c + i*s) = -s + i*c`.
                Complex::new(-s as f32, c as f32)
            })
            .collect();
        let window: Vec<f32> = (0..n)
            .map(|i| 0.5 - 0.5 * (std::f32::consts::TAU * i as f32 / n as f32).cos())
            .collect();
        let window_sq: Vec<f32> = window.iter().map(|&w| w * w).collect();
        // Verify finite center-cropped NOLA on a 1-frame output (`window_sq[pad..pad+hop]`).
        // Since adding more frames only adds non-negative `window_sq`, strictly positive 1-frame
        // denominators guarantee every finite frame count >= 1 is nonzero everywhere (rejects
        // degenerate edge cases like `n=8, hop=7` where `pad=0` and `window[0]=0`).
        let pad = (n - hop) / 2;
        for (i, &w2) in window_sq[pad..pad + hop].iter().enumerate() {
            assert!(
                w2 > 1e-8,
                "InverseStft(n={n}, hop={hop}) violates center-cropped NOLA at output offset {i}"
            );
        }
        Self {
            n,
            half_fft: FftPlanner::new().plan_fft_inverse(half),
            twiddles,
            window,
            window_sq,
            hop,
        }
    }

    #[inline]
    fn frame_to_windowed_time(
        &self,
        row: &[f32],
        magnitude_cap: f32,
        bins: &mut [Complex<f32>],
        z: &mut [Complex<f32>],
        scratch: &mut [Complex<f32>],
        out: &mut [f32],
    ) {
        let half = self.n / 2;
        let (log, phase) = row.split_at(half + 1);
        for k in 0..=half {
            let mag = log[k].exp().min(magnitude_cap);
            let (s, c) = phase[k].sin_cos();
            bins[k] = Complex::new(mag * c, mag * s);
        }
        // Only the real part of DC and Nyquist contributes to Re(IFFT(X)).
        bins[0].im = 0.0;
        bins[half].im = 0.0;
        // Pack conjugate-symmetric length-N spectrum into length-N/2 complex spectrum:
        // Z[k] = (X[k] + conj(X[M-k])) + i*exp(+i*2*pi*k/N) * (X[k] - conj(X[M-k])).
        for k in 0..half {
            let xk = bins[k];
            let xm_conj = bins[half - k].conj();
            let sum = xk + xm_conj;
            let diff = xk - xm_conj;
            z[k] = sum + self.twiddles[k] * diff;
        }
        self.half_fft.process_with_scratch(z, scratch);
        for (m, &val) in z.iter().enumerate() {
            let j = 2 * m;
            out[j] = val.re * self.window[j];
            out[j + 1] = val.im * self.window[j + 1];
        }
    }

    /// Rows contain log magnitudes followed by phases. Return exactly hop samples per row.
    pub fn decode(&self, rows: &[f32], magnitude_cap: f32) -> Option<Vec<f32>> {
        self.decode_impl(None, rows, magnitude_cap)
    }

    /// Parallel variant of [`Self::decode`] distributing STFT frames across `pool` while
    /// preserving exact deterministic overlap-add order.
    pub fn decode_parallel(
        &self,
        pool: &ClusterThreadPool,
        rows: &[f32],
        magnitude_cap: f32,
    ) -> Option<Vec<f32>> {
        self.decode_impl(Some(pool), rows, magnitude_cap)
    }

    #[inline]
    fn overlap_add_frame(
        &self,
        frame_idx: usize,
        pad: usize,
        frame: &[f32],
        pcm: &mut [f32],
        denom: &mut [f32],
    ) {
        let base = frame_idx * self.hop;
        let j_start = pad.saturating_sub(base);
        let pos_start = base.saturating_sub(pad);
        let count = (self.n - j_start).min(pcm.len().saturating_sub(pos_start));
        let dst = &mut pcm[pos_start..pos_start + count];
        let den = &mut denom[pos_start..pos_start + count];
        let src = &frame[j_start..j_start + count];
        let wsq = &self.window_sq[j_start..j_start + count];
        for k in 0..count {
            dst[k] += src[k];
            den[k] += wsq[k];
        }
    }

    fn decode_impl(
        &self,
        pool: Option<&ClusterThreadPool>,
        rows: &[f32],
        magnitude_cap: f32,
    ) -> Option<Vec<f32>> {
        let n = self.n;
        let row_len = n + 2;
        if rows.is_empty()
            || !rows.len().is_multiple_of(row_len)
            || !magnitude_cap.is_finite()
            || magnitude_cap <= 0.
            || !rows.iter().all(|v| v.is_finite())
        {
            return None;
        }
        let num_frames = rows.len() / row_len;
        let pad = (n - self.hop) / 2;
        let out_len = num_frames * self.hop;
        let mut pcm = vec![0.0_f32; out_len];
        let mut denom = vec![0.0_f32; out_len];
        let half = n / 2;
        let scratch_len = self.half_fft.get_inplace_scratch_len();

        if let Some(pool) = pool.filter(|p| p.num_threads() > 1 && num_frames >= 8) {
            let mut framed = vec![0.0_f32; num_frames * n];
            pool.parallel_chunks_mut(&mut framed, n, |first_frame, chunk| {
                let mut bins = vec![Complex::default(); half + 1];
                let mut z = vec![Complex::default(); half];
                let mut scratch = vec![Complex::default(); scratch_len];
                for (local_i, dst) in chunk.chunks_exact_mut(n).enumerate() {
                    let frame_i = first_frame + local_i;
                    let row = &rows[frame_i * row_len..(frame_i + 1) * row_len];
                    self.frame_to_windowed_time(
                        row,
                        magnitude_cap,
                        &mut bins,
                        &mut z,
                        &mut scratch,
                        dst,
                    );
                }
            });
            for (i, frame) in framed.chunks_exact(n).enumerate() {
                self.overlap_add_frame(i, pad, frame, &mut pcm, &mut denom);
            }
        } else {
            let mut bins = vec![Complex::default(); half + 1];
            let mut z = vec![Complex::default(); half];
            let mut scratch = vec![Complex::default(); scratch_len];
            let mut frame = vec![0.0_f32; n];
            for (i, row) in rows.chunks_exact(row_len).enumerate() {
                self.frame_to_windowed_time(
                    row,
                    magnitude_cap,
                    &mut bins,
                    &mut z,
                    &mut scratch,
                    &mut frame,
                );
                self.overlap_add_frame(i, pad, &frame, &mut pcm, &mut denom);
            }
        }

        let inv_n = 1.0_f32 / (n as f32);
        for (v, d) in pcm.iter_mut().zip(denom) {
            *v *= inv_n / d;
        }
        pcm.iter().all(|v| v.is_finite()).then_some(pcm)
    }
}

/// Incremental center-cropped inverse STFT that emits samples as soon as all contributing
/// overlap-add windows have arrived, producing output bit-identical to [`InverseStft::decode`].
///
/// The first successful [`Self::push_rows`] call binds the stream to that [`InverseStft`]'s
/// `(n, hop)` geometry until [`Self::reset`] or [`Self::finish`] is called; mismatched configs
/// fail closed with `None` without panicking. Any numerical overflow resets internal state
/// before returning `None`.
pub struct StreamingIstft {
    bound: Option<(usize, usize)>,
    frames_pushed: usize,
    emitted_samples: usize,
    pcm_buf: Vec<f32>,
    denom_buf: Vec<f32>,
}

impl Default for StreamingIstft {
    fn default() -> Self {
        Self::new()
    }
}

impl StreamingIstft {
    pub fn new() -> Self {
        Self {
            bound: None,
            frames_pushed: 0,
            emitted_samples: 0,
            pcm_buf: Vec::new(),
            denom_buf: Vec::new(),
        }
    }

    pub fn reset(&mut self) {
        self.bound = None;
        self.frames_pushed = 0;
        self.emitted_samples = 0;
        self.pcm_buf.clear();
        self.denom_buf.clear();
    }

    /// Push one or more STFT frames (`rows.len() == num_frames * (istft.n + 2)`) and return
    /// every finalized PCM sample whose overlap-add window can no longer be touched by future
    /// frames.
    pub fn push_rows(
        &mut self,
        istft: &InverseStft,
        pool: Option<&ClusterThreadPool>,
        rows: &[f32],
        magnitude_cap: f32,
    ) -> Option<Vec<f32>> {
        let geom = (istft.n, istft.hop);
        if let Some(bound) = self.bound {
            if bound != geom {
                return None;
            }
        }
        let n = istft.n;
        let row_len = n + 2;
        if rows.is_empty()
            || !rows.len().is_multiple_of(row_len)
            || !magnitude_cap.is_finite()
            || magnitude_cap <= 0.
            || !rows.iter().all(|v| v.is_finite())
        {
            return None;
        }
        self.bound = Some(geom);
        let num_frames = rows.len() / row_len;
        let pad = (n - istft.hop) / 2;
        let last_frame = self.frames_pushed + num_frames - 1;
        let max_written = (last_frame * istft.hop + n).saturating_sub(pad);
        let needed = max_written.saturating_sub(self.emitted_samples);
        if self.pcm_buf.len() < needed {
            self.pcm_buf.resize(needed, 0.0);
            self.denom_buf.resize(needed, 0.0);
        }

        let half = n / 2;
        let scratch_len = istft.half_fft.get_inplace_scratch_len();
        let mut accumulate = |frame_idx: usize, frame: &[f32]| {
            let base = frame_idx * istft.hop;
            let j_start = pad.saturating_sub(base);
            let abs_start = base.saturating_sub(pad);
            debug_assert!(abs_start >= self.emitted_samples);
            let rel_start = abs_start - self.emitted_samples;
            let count = n - j_start;
            let dst = &mut self.pcm_buf[rel_start..rel_start + count];
            let den = &mut self.denom_buf[rel_start..rel_start + count];
            let src = &frame[j_start..j_start + count];
            let wsq = &istft.window_sq[j_start..j_start + count];
            for k in 0..count {
                dst[k] += src[k];
                den[k] += wsq[k];
            }
        };

        if let Some(pool) = pool.filter(|p| p.num_threads() > 1 && num_frames >= 8) {
            let mut framed = vec![0.0_f32; num_frames * n];
            pool.parallel_chunks_mut(&mut framed, n, |first_frame, chunk| {
                let mut bins = vec![Complex::default(); half + 1];
                let mut z = vec![Complex::default(); half];
                let mut scratch = vec![Complex::default(); scratch_len];
                for (local_i, dst) in chunk.chunks_exact_mut(n).enumerate() {
                    let frame_i = first_frame + local_i;
                    let row = &rows[frame_i * row_len..(frame_i + 1) * row_len];
                    istft.frame_to_windowed_time(
                        row,
                        magnitude_cap,
                        &mut bins,
                        &mut z,
                        &mut scratch,
                        dst,
                    );
                }
            });
            for (local_i, frame) in framed.chunks_exact(n).enumerate() {
                accumulate(self.frames_pushed + local_i, frame);
            }
        } else {
            let mut bins = vec![Complex::default(); half + 1];
            let mut z = vec![Complex::default(); half];
            let mut scratch = vec![Complex::default(); scratch_len];
            let mut frame = vec![0.0_f32; n];
            for (local_i, row) in rows.chunks_exact(row_len).enumerate() {
                istft.frame_to_windowed_time(
                    row,
                    magnitude_cap,
                    &mut bins,
                    &mut z,
                    &mut scratch,
                    &mut frame,
                );
                accumulate(self.frames_pushed + local_i, &frame);
            }
        }

        self.frames_pushed += num_frames;
        let ready = (self.frames_pushed * istft.hop).saturating_sub(pad);
        let emit_count = ready.saturating_sub(self.emitted_samples);
        match self.drain_samples(istft, emit_count) {
            Some(out) => Some(out),
            None => {
                self.reset();
                None
            }
        }
    }

    /// Flush the remaining center-cropped tail samples (`frames_pushed * hop - emitted_samples`)
    /// and reset internal state for the next stream.
    pub fn finish(&mut self, istft: &InverseStft) -> Option<Vec<f32>> {
        if self.frames_pushed == 0 {
            self.reset();
            return Some(Vec::new());
        }
        if self.bound != Some((istft.n, istft.hop)) {
            return None;
        }
        let total = self.frames_pushed * istft.hop;
        let remaining = total.saturating_sub(self.emitted_samples);
        let out = self.drain_samples(istft, remaining);
        self.reset();
        out
    }

    fn drain_samples(&mut self, istft: &InverseStft, count: usize) -> Option<Vec<f32>> {
        if count == 0 {
            return Some(Vec::new());
        }
        let inv_n = 1.0_f32 / (istft.n as f32);
        let mut out = Vec::with_capacity(count);
        for (&v, &d) in self.pcm_buf[..count].iter().zip(&self.denom_buf[..count]) {
            let sample = v * (inv_n / d);
            if !sample.is_finite() {
                return None;
            }
            out.push(sample);
        }
        self.pcm_buf.drain(..count);
        self.denom_buf.drain(..count);
        self.emitted_samples += count;
        Some(out)
    }
}

#[test]
fn streaming_istft_is_bit_exact_with_batch_decode() {
    use voice_hal::{ClusterRole, ClusterThreadPool};
    let n = 64;
    let hop = 16;
    let istft = InverseStft::new(n, hop);
    let pool = ClusterThreadPool::with_cores(ClusterRole::PerfSteady, vec![0, 1, 2, 3]);

    for total_frames in [1usize, 2, 5, 12, 37] {
        let mut rows = Vec::with_capacity(total_frames * (n + 2));
        for f in 0..total_frames {
            for k in 0..=n / 2 {
                rows.push(((f * 7 + k * 3) as f32 * 0.13).sin() * 1.5);
            }
            for k in 0..=n / 2 {
                rows.push(((f * 5 + k * 11) as f32 * 0.19).cos() * std::f32::consts::PI);
            }
        }
        let expected = istft.decode_parallel(&pool, &rows, 100.).unwrap();

        for chunk_frames in [1usize, 3, 8, 16] {
            let mut stream = StreamingIstft::new();
            let mut actual = Vec::with_capacity(expected.len());
            for chunk in rows.chunks(chunk_frames * (n + 2)) {
                let part = stream
                    .push_rows(&istft, Some(&pool), chunk, 100.)
                    .unwrap();
                actual.extend_from_slice(&part);
            }
            actual.extend_from_slice(&stream.finish(&istft).unwrap());
            assert_eq!(actual.len(), expected.len());
            for (i, (a, e)) in actual.iter().zip(&expected).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    e.to_bits(),
                    "bit mismatch at sample {i} for total_frames={total_frames}, chunk_frames={chunk_frames}"
                );
            }
            // Repeated finish after reset returns empty cleanly.
            assert!(stream.finish(&istft).unwrap().is_empty());
        }
    }
}

#[test]
fn streaming_istft_rejects_mismatched_config_and_recovers_after_error() {
    let small = InverseStft::new(8, 2);
    let large = InverseStft::new(64, 16);
    let mut stream = StreamingIstft::new();

    // Bind to `small`, then reject `large` on both push_rows and finish without panicking.
    assert!(stream.push_rows(&small, None, &[0.0; 10], 100.0).is_some());
    assert!(stream.push_rows(&large, None, &[0.0; 66], 100.0).is_none());
    assert!(stream.finish(&large).is_none());
    // Still bound to `small`; finishing with `small` succeeds and unbinds for reuse.
    assert_eq!(stream.finish(&small).unwrap().len(), 2);
    assert!(stream.push_rows(&large, None, &[0.0; 66], 100.0).is_some());
    assert_eq!(stream.finish(&large).unwrap().len(), 16);

    // Numerical overflow inside push_rows resets stream cleanly so subsequent pushes work.
    let overflow_rows = vec![100.0_f32; 4 * 10];
    assert!(stream
        .push_rows(&small, None, &overflow_rows, f32::MAX)
        .is_none());
    let valid = stream.push_rows(&small, None, &[0.0; 10], 100.0).unwrap();
    let tail = stream.finish(&small).unwrap();
    assert_eq!(valid.len() + tail.len(), 2);
}

#[test]
fn centered_impulse() {
    let fft = InverseStft::new(8, 2);
    let v = fft
        .decode(
            &[
                0.,
                0.,
                0.,
                0.,
                0.,
                0.,
                std::f32::consts::PI,
                0.,
                std::f32::consts::PI,
                0.,
            ],
            100.,
        )
        .unwrap();
    assert!(v[0].abs() < 1e-5 && (v[1] - 1.).abs() < 1e-5);
    assert!(fft.decode(&[0.; 9], 100.).is_none());
}

#[test]
fn half_size_parallel_matches_full_complex_ifft() {
    use voice_hal::{ClusterRole, ClusterThreadPool};
    let n = 64;
    let hop = 16;
    let frames = 12;
    let mut rows = Vec::with_capacity(frames * (n + 2));
    for f in 0..frames {
        for k in 0..=n / 2 {
            rows.push(((f * 7 + k * 3) as f32 * 0.13).sin() * 1.5);
        }
        for k in 0..=n / 2 {
            rows.push(((f * 5 + k * 11) as f32 * 0.19).cos() * std::f32::consts::PI);
        }
    }
    let istft = InverseStft::new(n, hop);
    let serial = istft.decode(&rows, 100.).unwrap();
    let pool = ClusterThreadPool::with_cores(ClusterRole::PerfSteady, vec![0, 1, 2, 3]);
    let parallel = istft.decode_parallel(&pool, &rows, 100.).unwrap();
    assert_eq!(serial, parallel);

    // Reference full-size N-point complex IFFT.
    let full_fft = FftPlanner::new().plan_fft_inverse(n);
    let window: Vec<f32> = (0..n)
        .map(|i| 0.5 - 0.5 * (std::f32::consts::TAU * i as f32 / n as f32).cos())
        .collect();
    let pad = (n - hop) / 2;
    let mut expected = vec![0.0_f32; frames * hop];
    let mut denom = vec![0.0_f32; frames * hop];
    let mut scratch = vec![Complex::default(); full_fft.get_inplace_scratch_len()];
    let mut spec = vec![Complex::default(); n];
    for (i, row) in rows.chunks_exact(n + 2).enumerate() {
        let (log, phase) = row.split_at(n / 2 + 1);
        for k in 0..=n / 2 {
            spec[k] = Complex::from_polar(log[k].exp().min(100.), phase[k]);
            if k > 0 && k < n / 2 {
                spec[n - k] = spec[k].conj();
            }
        }
        full_fft.process_with_scratch(&mut spec, &mut scratch);
        for (j, (s, w)) in spec.iter().zip(&window).enumerate() {
            if let Some(pos) = (i * hop + j).checked_sub(pad) {
                if pos < expected.len() {
                    expected[pos] += s.re * w;
                    denom[pos] += w * w;
                }
            }
        }
    }
    for (v, d) in expected.iter_mut().zip(denom) {
        *v /= n as f32 * d;
    }
    for (a, b) in parallel.iter().zip(&expected) {
        assert!((a - b).abs() < 1e-4, "mismatch: {a} vs {b}");
    }
}

#[test]
#[should_panic(expected = "center-cropped NOLA")]
fn rejects_zero_denom_edge_crop() {
    let _ = InverseStft::new(8, 7);
}
