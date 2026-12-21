fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

const RESAMPLER_HALF_TAPS: usize = 8;
const RESAMPLER_TAPS: usize = 2 * RESAMPLER_HALF_TAPS + 1;
const POLYPHASE_MAX_PHASES: usize = 256;

/// Compute raw (un-normalized) 17-tap Hann-windowed sinc weights in `f64` for fractional phase
/// `frac in [0, 1)`, returning their exact `f64` sum `w_sum`.
#[inline]
fn compute_sinc_taps(cutoff: f64, frac: f64, taps_out: &mut [f64; RESAMPLER_TAPS]) -> f64 {
    let win_radius = (RESAMPLER_HALF_TAPS as f64) + 1.0;
    let ht = RESAMPLER_HALF_TAPS as isize;
    let mut w_sum = 0.0f64;
    for (tap_idx, k) in (-ht..=ht).enumerate() {
        let dx = (k as f64) - frac;
        if dx.abs() < win_radius {
            let sinc = if dx.abs() < 1e-9 {
                2.0 * cutoff
            } else {
                let a = 2.0 * std::f64::consts::PI * cutoff * dx;
                a.sin() / (std::f64::consts::PI * dx)
            };
            let w_hann = 0.5 * (1.0 + (std::f64::consts::PI * dx / win_radius).cos());
            let w = sinc * w_hann;
            taps_out[tap_idx] = w;
            w_sum += w;
        } else {
            taps_out[tap_idx] = 0.0;
        }
    }
    w_sum
}

/// Convolve one output sample using raw `f64` taps and exact `f64` denominator `w_sum`,
/// matching the legacy `f64` filter arithmetic bit-for-bit.
#[inline(always)]
fn convolve_resampler_sample(
    history: &[f32],
    sample_idx: usize,
    w: &[f64],
    w_sum: f64,
) -> f32 {
    let len = history.len();
    let acc = if sample_idx >= RESAMPLER_HALF_TAPS && sample_idx + RESAMPLER_HALF_TAPS < len {
        let slice =
            &history[sample_idx - RESAMPLER_HALF_TAPS..sample_idx + RESAMPLER_HALF_TAPS + 1];
        let mut sum = 0.0f64;
        for (&s, &wk) in slice.iter().zip(w.iter()) {
            sum += (s as f64) * wk;
        }
        sum
    } else {
        let center = sample_idx as isize;
        let ht_i = RESAMPLER_HALF_TAPS as isize;
        let mut sum = 0.0f64;
        for (tap_idx, &wk) in w.iter().enumerate() {
            let idx = center + (tap_idx as isize - ht_i);
            if idx >= 0 && (idx as usize) < len {
                sum += (history[idx as usize] as f64) * wk;
            }
        }
        sum
    };
    let val = if w_sum.abs() > 1e-9 {
        (acc / w_sum) as f32
    } else {
        0.0
    };
    val.clamp(-1.0, 1.0)
}

struct PolyphaseTable {
    /// Raw (un-normalized) `[out_phases, RESAMPLER_TAPS]` Hann-windowed sinc filter bank in `f64`.
    weights: Vec<f64>,
    /// Exact `f64` denominator `w_sum` per phase (`[out_phases]`), preserving bit-exact
    /// `(acc / w_sum) as f32` parity with the legacy `f64` filter arithmetic.
    w_sums: Vec<f64>,
}

/// High-quality, click-free stateful streaming resampler from `44,100 Hz` / `48,000 Hz` -> `24,000 Hz`
/// (and arbitrary rational sample-rate ratios) using a 17-tap Hann-windowed low-pass sinc kernel.
///
/// Uses exact integer quotient/remainder stepping `(sample_idx, phase_rem, in_step, out_phases)`
/// in BOTH cached (`out_phases <= 256`) and on-demand fallback (`out_phases > 256`) paths.
/// Exact rational stepping intentionally eliminates legacy repeated-addition `pos += step` drift
/// (for example, `44,100 -> 24,000` on 7,056 samples emits exact 3,840 samples, and
/// `32,000 -> 44,100` on 32,000 samples emits exact 44,100 samples).
///
/// When `out_rate / gcd(in, out) <= 256`, raw `f64` taps and per-phase `f64` denominators `w_sum`
/// are precomputed once (zero per-sample `sin()`/`cos()`, bit-exact `f64` accumulation).
pub struct StreamingResampler {
    in_rate_u32: u32,
    out_rate_u32: u32,
    in_step: u64,
    out_phases: u64,
    cutoff: f64,
    half_taps: usize,
    polyphase: Option<PolyphaseTable>,
    sample_idx: usize,
    phase_rem: u64,
    history: Vec<f32>,
}

impl StreamingResampler {
    pub fn new(in_rate: u32, out_rate: u32) -> Self {
        let half_taps = RESAMPLER_HALF_TAPS;
        if in_rate == 0 || out_rate == 0 {
            return Self {
                in_rate_u32: in_rate,
                out_rate_u32: out_rate,
                in_step: 0,
                out_phases: 0,
                cutoff: 0.46,
                half_taps,
                polyphase: None,
                sample_idx: 0,
                phase_rem: 0,
                history: Vec::new(),
            };
        }

        let in_f = in_rate as f64;
        let out_f = out_rate as f64;
        // Cutoff slightly below Nyquist of output rate to suppress aliasing
        let cutoff = if out_f < in_f {
            0.46 * (out_f / in_f)
        } else {
            0.46
        };

        let g = gcd_u64(u64::from(in_rate), u64::from(out_rate));
        let in_step = u64::from(in_rate) / g;
        let out_phases = u64::from(out_rate) / g;

        let polyphase = if in_rate != out_rate && out_phases <= POLYPHASE_MAX_PHASES as u64 {
            let out_phases_usize = out_phases as usize;
            let mut weights = vec![0.0f64; out_phases_usize * RESAMPLER_TAPS];
            let mut w_sums = vec![0.0f64; out_phases_usize];
            let mut tap_buf = [0.0f64; RESAMPLER_TAPS];
            for (p, w_sum_slot) in w_sums.iter_mut().enumerate() {
                let frac = (p as f64) / (out_phases as f64);
                let w_sum = compute_sinc_taps(cutoff, frac, &mut tap_buf);
                weights[p * RESAMPLER_TAPS..(p + 1) * RESAMPLER_TAPS].copy_from_slice(&tap_buf);
                *w_sum_slot = w_sum;
            }
            Some(PolyphaseTable { weights, w_sums })
        } else {
            None
        };

        Self {
            in_rate_u32: in_rate,
            out_rate_u32: out_rate,
            in_step,
            out_phases,
            cutoff,
            half_taps,
            polyphase,
            sample_idx: 0,
            phase_rem: 0,
            history: Vec::new(),
        }
    }

    /// Reset streaming history and phase position for a new sentence without reallocating the filter table.
    pub fn reset(&mut self) {
        self.history.clear();
        self.sample_idx = 0;
        self.phase_rem = 0;
    }

    /// Push a chunk of input samples and emit resampled output samples.
    pub fn push(&mut self, input: &[f32], is_final: bool) -> Vec<f32> {
        self.convert(input, is_final).into_owned()
    }

    /// Borrow decoder samples when the consumer accepts the native rate.
    pub fn convert<'a>(&mut self, input: &'a [f32], is_final: bool) -> std::borrow::Cow<'a, [f32]> {
        if self.in_rate_u32 == 0 || self.out_rate_u32 == 0 {
            if is_final {
                self.reset();
            }
            return std::borrow::Cow::Borrowed(&[]);
        }
        if self.in_rate_u32 == self.out_rate_u32 {
            return std::borrow::Cow::Borrowed(input);
        }
        self.history.extend_from_slice(input);
        let len = self.history.len();
        if len == 0 {
            if is_final {
                self.reset();
            }
            return std::borrow::Cow::Borrowed(&[]);
        }

        let safe_end_idx = if is_final {
            len
        } else {
            len.saturating_sub(self.half_taps + 2)
        };
        if safe_end_idx <= self.sample_idx {
            if is_final {
                self.reset();
            }
            return std::borrow::Cow::Borrowed(&[]);
        }

        let remaining = safe_end_idx - self.sample_idx;
        let in_step = self.in_step;
        let out_phases = self.out_phases;
        let est = ((remaining as u64).saturating_mul(out_phases) / in_step.max(1))
            .min(usize::MAX as u64) as usize
            + 2;
        let mut out = Vec::with_capacity(est);
        let history = &self.history;

        if let Some(ref poly) = self.polyphase {
            let weights = &poly.weights;
            let w_sums = &poly.w_sums;
            while self.sample_idx < safe_end_idx {
                let p = self.phase_rem as usize;
                let w = &weights[p * RESAMPLER_TAPS..(p + 1) * RESAMPLER_TAPS];
                let w_sum = w_sums[p];
                out.push(convolve_resampler_sample(history, self.sample_idx, w, w_sum));

                let next_num = self.phase_rem + in_step;
                self.sample_idx += (next_num / out_phases) as usize;
                self.phase_rem = next_num % out_phases;
            }
        } else {
            let mut tap_buf = [0.0f64; RESAMPLER_TAPS];
            while self.sample_idx < safe_end_idx {
                let frac = (self.phase_rem as f64) / (out_phases as f64);
                let w_sum = compute_sinc_taps(self.cutoff, frac, &mut tap_buf);
                out.push(convolve_resampler_sample(
                    history,
                    self.sample_idx,
                    &tap_buf,
                    w_sum,
                ));

                let next_num = self.phase_rem + in_step;
                self.sample_idx += (next_num / out_phases) as usize;
                self.phase_rem = next_num % out_phases;
            }
        }

        // Trim consumed prefix while keeping `half_taps + 1` left context
        let drop_n = self.sample_idx.saturating_sub(self.half_taps + 1);
        if drop_n > 0 && drop_n <= self.history.len() {
            self.history.drain(0..drop_n);
            self.sample_idx -= drop_n;
        }
        if is_final {
            self.reset();
        }
        out.into()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    /// Exact f64 windowed-sinc reference matching the legacy `StreamingResampler` filter arithmetic
    /// evaluated at exact rational positions `n * in_step / out_phases`.
    ///
    /// Note: Exact rational integer stepping intentionally fixes legacy repeated-addition `pos += step`
    /// floating-point drift (for example, `44,100 -> 24,000` on 7,056 samples emits exact 3,840
    /// samples instead of drifting across long streams).
    fn reference_resample_f64(input: &[f32], in_rate: u32, out_rate: u32) -> Vec<f32> {
        if in_rate == 0 || out_rate == 0 {
            return Vec::new();
        }
        if in_rate == out_rate {
            return input.to_vec();
        }
        if input.is_empty() {
            return Vec::new();
        }
        let in_f = in_rate as f64;
        let out_f = out_rate as f64;
        let cutoff = if out_f < in_f {
            0.46 * (out_f / in_f)
        } else {
            0.46
        };
        let half_taps = 8isize;
        let win_radius = (half_taps as f64) + 1.0;
        let g = gcd_u64(u64::from(in_rate), u64::from(out_rate));
        let in_step = u64::from(in_rate) / g;
        let out_phases = u64::from(out_rate) / g;

        let len = input.len();
        let mut out = Vec::new();
        let mut n = 0u64;
        loop {
            let num = n * in_step;
            let sample_idx = (num / out_phases) as usize;
            if sample_idx >= len {
                break;
            }
            let frac = ((num % out_phases) as f64) / (out_phases as f64);
            let center = sample_idx as isize;
            let mut acc = 0.0f64;
            let mut w_sum = 0.0f64;
            for k in -half_taps..=half_taps {
                let idx = center + k;
                let sample = if idx >= 0 && (idx as usize) < len {
                    input[idx as usize] as f64
                } else {
                    0.0
                };
                let dx = (k as f64) - frac;
                if dx.abs() < win_radius {
                    let sinc = if dx.abs() < 1e-9 {
                        2.0 * cutoff
                    } else {
                        let a = 2.0 * std::f64::consts::PI * cutoff * dx;
                        a.sin() / (std::f64::consts::PI * dx)
                    };
                    let w_hann = 0.5 * (1.0 + (std::f64::consts::PI * dx / win_radius).cos());
                    let w = sinc * w_hann;
                    acc += sample * w;
                    w_sum += w;
                }
            }
            let val = if w_sum.abs() > 1e-9 {
                (acc / w_sum) as f32
            } else {
                0.0
            };
            out.push(val.clamp(-1.0, 1.0));
            n += 1;
        }
        out
    }

    fn f32_sample_to_pcm16(sample: f32) -> i16 {
        let mut bytes = [0u8; 2];
        crate::sonic::f32_to_pcm16_le(&[sample], &mut bytes);
        i16::from_le_bytes(bytes)
    }

    #[test]
    fn native_chunks_borrow_decoder_storage_and_leave_no_tail() {
        let samples = [0.25, -0.75, 0.0, 0.5, 0.125];
        for hz in [44_100, 48_000] {
            let mut rs = StreamingResampler::new(hz, hz);
            for chunk in samples.chunks(2) {
                let output = rs.convert(chunk, false);
                assert!(std::ptr::eq(output.as_ref(), chunk));
            }
            assert!(rs.convert(&[], true).is_empty());
            assert_eq!(rs.convert(&samples, true).as_ref(), samples);
        }
    }

    #[test]
    fn streaming_resampler_polyphase_matches_f64_reference_and_reset_parity() {
        let signal: Vec<f32> = (0..4096)
            .map(|i| {
                let t = i as f32;
                0.45 * (t * 0.073).sin() + 0.30 * (t * 0.191).cos() + 0.15 * (t * 0.41).sin()
            })
            .collect();

        // Cover polyphase ratios (<= 256 phases), passthrough (1:1), and on-demand f64 fallback (> 256 phases).
        let cases = [
            (48_000u32, 24_000u32, true),
            (44_100u32, 24_000u32, true),
            (16_000u32, 24_000u32, true),
            (22_050u32, 24_000u32, true),
            (24_000u32, 24_000u32, false),
            (44_100u32, 22_051u32, false),
        ];

        for (in_sr, out_sr, expect_poly) in cases {
            let mut rs_one = StreamingResampler::new(in_sr, out_sr);
            assert_eq!(
                rs_one.polyphase.is_some(),
                expect_poly,
                "unexpected polyphase dispatch for {in_sr}->{out_sr}"
            );
            let one_shot = rs_one.push(&signal, true);
            let expected = reference_resample_f64(&signal, in_sr, out_sr);
            assert_eq!(
                one_shot.len(),
                expected.len(),
                "length mismatch for {in_sr}->{out_sr}"
            );
            assert!(
                one_shot.iter().all(|v| v.is_finite()),
                "non-finite output for {in_sr}->{out_sr}"
            );
            assert!(
                one_shot
                    .iter()
                    .zip(expected.iter())
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "one-shot did not match exact f64 reference bit-for-bit for {in_sr}->{out_sr}"
            );

            // Multi-chunk streaming parity (varying chunk sizes including smaller than half_taps).
            let mut rs_stream = StreamingResampler::new(in_sr, out_sr);
            let mut streamed = Vec::new();
            let chunk_sizes = [3usize, 17, 1, 251, 509, 97];
            let mut off = 0usize;
            let mut ci = 0usize;
            while off < signal.len() {
                let take = chunk_sizes[ci % chunk_sizes.len()].min(signal.len() - off);
                streamed.extend_from_slice(&rs_stream.push(&signal[off..off + take], false));
                off += take;
                ci += 1;
            }
            streamed.extend_from_slice(&rs_stream.push(&[], true));
            assert_eq!(
                streamed.len(),
                one_shot.len(),
                "streaming length mismatch for {in_sr}->{out_sr}"
            );
            assert!(
                streamed
                    .iter()
                    .zip(one_shot.iter())
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "streaming vs one-shot was not bit-exact for {in_sr}->{out_sr}"
            );

            // reset() parity: feed partial state, reset, then re-run and assert exact match.
            let _ = rs_stream.push(&signal[..123], false);
            rs_stream.reset();
            let after_reset = rs_stream.push(&signal, true);
            assert_eq!(
                after_reset, one_shot,
                "reset() failed to restore exact initial state for {in_sr}->{out_sr}"
            );
        }

        // Degenerate zero rates must not panic or hang.
        for (in_sr, out_sr) in [(0u32, 24_000u32), (24_000u32, 0u32), (0u32, 0u32)] {
            let mut rs = StreamingResampler::new(in_sr, out_sr);
            assert!(rs.push(&signal[..32], false).is_empty());
            assert!(rs.push(&signal[32..64], true).is_empty());
            rs.reset();
        }
    }

    #[test]
    fn streaming_resampler_exact_pcm16_parity_and_rational_period_lengths() {
        // Targeted PCM16 rounding-boundary parity check at 48,000 -> 24,000 (phase 0):
        // Pre-normalizing taps in f32 drifted 1 LSB (2892 vs legacy f64 2893) on this impulse.
        const BOUNDARY_SAMPLE: f32 = 6297.0 / 32768.0; // exact 0.192169189453125
        assert_eq!(BOUNDARY_SAMPLE as f64, 0.192169189453125f64);
        let impulse = [BOUNDARY_SAMPLE];
        let legacy_out = reference_resample_f64(&impulse, 48_000, 24_000);
        let mut rs = StreamingResampler::new(48_000, 24_000);
        let fast_out = rs.push(&impulse, true);
        assert_eq!(legacy_out.len(), 1);
        assert_eq!(fast_out.len(), 1);
        assert_eq!(fast_out[0].to_bits(), legacy_out[0].to_bits());
        assert_eq!(f32_sample_to_pcm16(legacy_out[0]), 2893);
        assert_eq!(f32_sample_to_pcm16(fast_out[0]), 2893);

        // Verify exact PCM16 parity on a longer 48,000 -> 24,000 waveform containing the boundary value.
        let mut sig48: Vec<f32> = (0..1024)
            .map(|i| ((i as f32) * 0.137).sin() * 0.65)
            .collect();
        sig48[0] = BOUNDARY_SAMPLE;
        sig48[128] = BOUNDARY_SAMPLE;
        let ref48 = reference_resample_f64(&sig48, 48_000, 24_000);
        let out48 = StreamingResampler::new(48_000, 24_000).push(&sig48, true);
        assert_eq!(out48.len(), 512);
        for (i, (&a, &b)) in out48.iter().zip(ref48.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "48k->24k sample {i} f32 bit mismatch"
            );
            assert_eq!(
                f32_sample_to_pcm16(a),
                f32_sample_to_pcm16(b),
                "48k->24k sample {i} PCM16 mismatch"
            );
        }

        // Exact rational integer stepping intentionally fixes legacy repeated-addition `pos += step`
        // floating-point drift: 44,100 -> 24,000 over 7,056 samples (48 * 147 = 0.16s) emits exact 3,840.
        let sig441: Vec<f32> = (0..7056)
            .map(|i| ((i as f32) * 0.053).sin() * 0.5)
            .collect();
        let out441 = StreamingResampler::new(44_100, 24_000).push(&sig441, true);
        assert_eq!(
            out441.len(),
            3840,
            "44.1k->24k over 7056 samples must emit exact rational period count 3840"
        );
        let ref441 = reference_resample_f64(&sig441, 44_100, 24_000);
        assert_eq!(out441.len(), ref441.len());
        assert!(
            out441
                .iter()
                .zip(ref441.iter())
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "44.1k->24k must match exact rational f64 reference bit-for-bit"
        );
    }

    #[test]
    fn streaming_resampler_fallback_large_denominator_exact_period_and_chunk_parity() {
        // 32,000 -> 44,100 reduces to in_step=320, out_phases=441 (> POLYPHASE_MAX_PHASES=256),
        // exercising the on-demand f64 fallback with unified exact integer stepping.
        let signal: Vec<f32> = (0..32_000)
            .map(|i| {
                let t = i as f32;
                0.5 * (t * 0.041).sin() + 0.25 * (t * 0.173).cos()
            })
            .collect();

        let mut rs_one = StreamingResampler::new(32_000, 44_100);
        assert!(
            rs_one.polyphase.is_none(),
            "32000->44100 has 441 phases > 256 and must use on-demand fallback"
        );
        let one_shot = rs_one.push(&signal, true);
        assert_eq!(
            one_shot.len(),
            44_100,
            "32000->44100 over 32000 samples must emit exact full-period count 44100"
        );
        assert!(one_shot.iter().all(|v| v.is_finite()));

        let mut rs_chunked = StreamingResampler::new(32_000, 44_100);
        let mut streamed = Vec::with_capacity(44_100);
        for chunk in signal.chunks(257) {
            streamed.extend_from_slice(&rs_chunked.push(chunk, false));
        }
        streamed.extend_from_slice(&rs_chunked.push(&[], true));
        assert_eq!(streamed.len(), 44_100);
        assert!(
            streamed
                .iter()
                .zip(one_shot.iter())
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "32000->44100 chunked(257) + final flush must match one-shot bit-for-bit"
        );
    }

}
