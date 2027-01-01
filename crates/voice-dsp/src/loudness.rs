//! Streaming bounded audiobook loudness leveler.
//!
//! Tracks active-speech RMS on 20 ms frames (gating silence below `-40 dBFS` so background
//! noise never corrupts the estimate and never receives positive boost), smoothly ramps gain
//! toward `-21.0 dBFS` within `[-6.0, +6.0] dB` at most `0.5 dB` per 20 ms frame, and applies
//! the shared C1-smooth soft peak limiter.

use crate::sonic::soft_limit_sample;

/// Target active-speech RMS level in dBFS, calibrated across Ming 3.0 and VoxCPM2 voices.
pub const AUDIOBOOK_TARGET_RMS_DBFS: f32 = -21.0;
/// Symmetric hard bound on automatic gain boost/cut in dB.
pub const AUDIOBOOK_MAX_GAIN_DB: f32 = 6.0;
/// Minimum frame RMS required to update the speech loudness estimator (`-40 dBFS`).
pub const AUDIOBOOK_ACTIVE_GATE_RMS: f32 = 0.01;
/// Maximum gain slew per 20 ms frame (`0.5 dB / 20 ms = 25 dB/s`).
pub const AUDIOBOOK_SLEW_DB_PER_FRAME: f32 = 0.5;
/// Exponential moving average smoothing factor after warmup (`tau ~ 330 ms` of active speech).
pub const AUDIOBOOK_EMA_ALPHA: f64 = 0.06;
/// Initial active frames using cumulative mean for fast, overshoot-free sentence lock (`240 ms`).
pub const AUDIOBOOK_WARMUP_ACTIVE_FRAMES: u32 = 12;
/// Upper bound on 20 ms frame length (384 kHz -> 7,680 samples) to prevent OOM on adversarial inputs.
const MAX_FRAME_LEN: usize = 7_680;

const ACTIVE_GATE_MEAN_SQ: f64 =
    (AUDIOBOOK_ACTIVE_GATE_RMS as f64) * (AUDIOBOOK_ACTIVE_GATE_RMS as f64);

struct LevelerCore {
    frame_len: usize,
    /// Short crossfade length (`1 ms`, `frame_len / 20`, at least 1 sample) used when releasing
    /// positive speech boost down to unity on below-gate silence/noise frames or tails.
    gate_ramp_len: usize,
    active_frames: u32,
    mean_sq: f64,
    estimated_gain_db: f32,
    /// Smoothed active-speech gain persisted across silent pauses and chunk boundaries.
    speech_gain_db: f32,
    /// Gain actually applied to the most recent processed slice (`<= 0 dB` on below-gate slices).
    applied_gain_db: f32,
    prev_linear_gain: f32,
}

impl LevelerCore {
    fn new(sample_rate: usize) -> Self {
        let frame_len = (sample_rate / 50).clamp(1, MAX_FRAME_LEN); // 20 ms frame, bounded
        let gate_ramp_len = (frame_len / 20).max(1); // 1 ms smooth click-free release ramp
        Self {
            frame_len,
            gate_ramp_len,
            active_frames: 0,
            mean_sq: 0.0,
            estimated_gain_db: 0.0,
            speech_gain_db: 0.0,
            applied_gain_db: 0.0,
            prev_linear_gain: 1.0,
        }
    }

    fn reset(&mut self) {
        self.active_frames = 0;
        self.mean_sq = 0.0;
        self.estimated_gain_db = 0.0;
        self.speech_gain_db = 0.0;
        self.applied_gain_db = 0.0;
        self.prev_linear_gain = 1.0;
    }

    fn apply_gain_ramp(
        slice: &[f32],
        start_gain: f32,
        end_gain: f32,
        ramp_len: usize,
        out: &mut Vec<f32>,
    ) {
        if (start_gain - 1.0).abs() < 1e-6 && (end_gain - 1.0).abs() < 1e-6 {
            for &s in slice {
                let finite = if s.is_finite() { s } else { 0.0 };
                out.push(if finite.abs() <= 0.88 {
                    finite
                } else {
                    soft_limit_sample(finite)
                });
            }
            return;
        }
        let ramp = ramp_len.clamp(1, slice.len());
        let inv_ramp = 1.0 / (ramp as f32);
        let span = end_gain - start_gain;
        for (i, &s) in slice[..ramp].iter().enumerate() {
            let g = start_gain + span * ((i + 1) as f32 * inv_ramp);
            let finite = if s.is_finite() { s } else { 0.0 };
            out.push(soft_limit_sample(finite * g));
        }
        if ramp < slice.len() {
            if (end_gain - 1.0).abs() < 1e-6 {
                for &s in &slice[ramp..] {
                    let finite = if s.is_finite() { s } else { 0.0 };
                    out.push(if finite.abs() <= 0.88 {
                        finite
                    } else {
                        soft_limit_sample(finite)
                    });
                }
            } else {
                for &s in &slice[ramp..] {
                    let finite = if s.is_finite() { s } else { 0.0 };
                    out.push(soft_limit_sample(finite * end_gain));
                }
            }
        }
    }

    /// Unified processor for both full 20 ms frames and trailing `< 20 ms` flush slices.
    fn process_slice(&mut self, slice: &[f32], out: &mut Vec<f32>) {
        if slice.is_empty() {
            return;
        }
        let mut sum_sq = 0.0_f64;
        for &s in slice {
            if s.is_finite() {
                let d = s as f64;
                sum_sq += d * d;
            }
        }
        let msq = sum_sq / (slice.len() as f64);

        let ramp_len = if msq >= ACTIVE_GATE_MEAN_SQ {
            if slice.len() == self.frame_len || self.active_frames == 0 {
                if self.active_frames < AUDIOBOOK_WARMUP_ACTIVE_FRAMES {
                    self.active_frames += 1;
                    self.mean_sq += (msq - self.mean_sq) / (self.active_frames as f64);
                } else {
                    self.mean_sq =
                        (1.0 - AUDIOBOOK_EMA_ALPHA) * self.mean_sq + AUDIOBOOK_EMA_ALPHA * msq;
                }
                let est_db = (10.0 * self.mean_sq.max(1e-12).log10()) as f32;
                self.estimated_gain_db = (AUDIOBOOK_TARGET_RMS_DBFS - est_db)
                    .clamp(-AUDIOBOOK_MAX_GAIN_DB, AUDIOBOOK_MAX_GAIN_DB);
            }
            let max_step = AUDIOBOOK_SLEW_DB_PER_FRAME * (slice.len() as f32 / self.frame_len as f32);
            let delta = (self.estimated_gain_db - self.speech_gain_db).clamp(-max_step, max_step);
            self.speech_gain_db = (self.speech_gain_db + delta)
                .clamp(-AUDIOBOOK_MAX_GAIN_DB, AUDIOBOOK_MAX_GAIN_DB);
            self.applied_gain_db = self.speech_gain_db;
            slice.len()
        } else {
            // Below-gate silence/noise: never apply positive gain (keep any negative attenuation
            // so loud-speaker pauses do not step up), while preserving `speech_gain_db` and
            // `estimated_gain_db` for the next active speech frame/chunk.
            self.applied_gain_db = self.speech_gain_db.min(0.0);
            self.gate_ramp_len.min(slice.len())
        };

        let start_gain = self.prev_linear_gain;
        let end_gain = 10.0_f32.powf(self.applied_gain_db / 20.0);
        Self::apply_gain_ramp(slice, start_gain, end_gain, ramp_len, out);
        self.prev_linear_gain = end_gain;
    }
}

/// Streaming frame-based loudness leveler with active-speech gating and bounded gain slew.
pub struct BoundedLoudnessLeveler {
    core: LevelerCore,
    remainder: Vec<f32>,
}

impl BoundedLoudnessLeveler {
    /// Construct a leveler configured for `sample_rate` Hz mono speech.
    pub fn new(sample_rate: usize) -> Self {
        let core = LevelerCore::new(sample_rate);
        let remainder = Vec::with_capacity(core.frame_len);
        Self { core, remainder }
    }

    /// Current applied smoothed gain in dB (always finite, within
    /// `[-AUDIOBOOK_MAX_GAIN_DB, +AUDIOBOOK_MAX_GAIN_DB]`, and `<= 0.0` after any below-gate slice).
    pub fn current_gain_db(&self) -> f32 {
        self.core.applied_gain_db
    }

    /// Learned active-speech target gain in dB (persisted across pauses and chunks).
    pub fn estimated_gain_db(&self) -> f32 {
        self.core.estimated_gain_db
    }

    /// Process streaming mono f32 samples, returning leveled samples for every complete 20 ms
    /// frame and buffering at most `frame_len - 1` trailing samples until the next call or
    /// [`Self::flush_chunk`].
    pub fn push(&mut self, samples: &[f32]) -> Vec<f32> {
        if samples.is_empty() {
            return Vec::new();
        }
        let frame_len = self.core.frame_len;
        let total = self.remainder.len().saturating_add(samples.len());
        let complete_frames = total / frame_len;
        let mut out = Vec::with_capacity(complete_frames * frame_len);
        let mut idx = 0usize;

        if !self.remainder.is_empty() {
            let need = frame_len - self.remainder.len();
            if samples.len() < need {
                self.remainder.extend_from_slice(samples);
                return out;
            }
            self.remainder.extend_from_slice(&samples[..need]);
            self.core.process_slice(&self.remainder, &mut out);
            self.remainder.clear();
            idx = need;
        }

        while idx + frame_len <= samples.len() {
            self.core.process_slice(&samples[idx..idx + frame_len], &mut out);
            idx += frame_len;
        }

        if idx < samples.len() {
            self.remainder.extend_from_slice(&samples[idx..]);
        }
        out
    }

    /// Flush buffered `< 20 ms` tail samples using the exact same gating policy as full frames
    /// while preserving the learned speech loudness envelope across consecutive chunks in the
    /// same audiobook stream.
    pub fn flush_chunk(&mut self) -> Vec<f32> {
        if self.remainder.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(self.remainder.len());
        self.core.process_slice(&self.remainder, &mut out);
        self.remainder.clear();
        out
    }

    /// Fully reset buffered samples and loudness envelope state (used between unrelated streams).
    pub fn reset(&mut self) {
        self.remainder.clear();
        self.core.reset();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::TAU;

    fn sine(sr: usize, ms: usize, freq_hz: f32, rms_dbfs: f32) -> Vec<f32> {
        let rms = 10.0_f32.powf(rms_dbfs / 20.0);
        let amp = rms * std::f32::consts::SQRT_2;
        let n = (sr * ms) / 1000;
        (0..n)
            .map(|i| amp * (TAU * freq_hz * i as f32 / sr as f32).sin())
            .collect()
    }

    fn rms_dbfs(samples: &[f32]) -> f32 {
        let mean_sq: f64 = samples
            .iter()
            .map(|&s| (s as f64) * (s as f64))
            .sum::<f64>()
            / samples.len().max(1) as f64;
        (10.0 * mean_sq.max(1e-12).log10()) as f32
    }

    #[test]
    fn quiet_and_loud_streams_converge_within_bounded_gain() {
        let sr = 24_000usize;
        let quiet = sine(sr, 1200, 220.0, -26.0);
        let loud = sine(sr, 1200, 220.0, -16.0);

        let mut lvl_q = BoundedLoudnessLeveler::new(sr);
        let mut out_q = lvl_q.push(&quiet);
        out_q.extend(lvl_q.flush_chunk());

        let mut lvl_l = BoundedLoudnessLeveler::new(sr);
        let mut out_l = lvl_l.push(&loud);
        out_l.extend(lvl_l.flush_chunk());

        // Inspect steady tail (after 400 ms convergence).
        let tail_start = (sr * 400) / 1000;
        let q_db = rms_dbfs(&out_q[tail_start..]);
        let l_db = rms_dbfs(&out_l[tail_start..]);
        assert!(
            (q_db - AUDIOBOOK_TARGET_RMS_DBFS).abs() < 0.4,
            "quiet tail {q_db:.2} dBFS did not converge near {AUDIOBOOK_TARGET_RMS_DBFS}"
        );
        assert!(
            (l_db - AUDIOBOOK_TARGET_RMS_DBFS).abs() < 0.4,
            "loud tail {l_db:.2} dBFS did not converge near {AUDIOBOOK_TARGET_RMS_DBFS}"
        );
        assert!((q_db - l_db).abs() < 0.5);
        assert!(lvl_q.current_gain_db() <= AUDIOBOOK_MAX_GAIN_DB + 1e-5);
        assert!(lvl_l.current_gain_db() >= -AUDIOBOOK_MAX_GAIN_DB - 1e-5);
    }

    #[test]
    fn first_frame_and_partial_tail_below_gate_pass_through_bit_exact() {
        let sr = 24_000usize;

        // Full 20 ms first frame below gate passes through bit-exact at 0 dB.
        let frame_noise = sine(sr, 20, 180.0, -50.0);
        let mut lvl_full = BoundedLoudnessLeveler::new(sr);
        let out_full = lvl_full.push(&frame_noise);
        assert_eq!(lvl_full.current_gain_db(), 0.0);
        assert_eq!(lvl_full.estimated_gain_db(), 0.0);
        assert_eq!(out_full, frame_noise);

        // Sub-frame 10 ms first input flushed immediately also passes through bit-exact at 0 dB.
        let tail_noise = sine(sr, 10, 180.0, -50.0);
        let mut lvl_part = BoundedLoudnessLeveler::new(sr);
        assert!(lvl_part.push(&tail_noise).is_empty());
        let out_part = lvl_part.flush_chunk();
        assert_eq!(lvl_part.current_gain_db(), 0.0);
        assert_eq!(lvl_part.estimated_gain_db(), 0.0);
        assert_eq!(out_part, tail_noise);
    }

    #[test]
    fn warm_positive_gain_immediately_releases_on_below_gate_flush_tail_without_clicks() {
        let sr = 24_000usize;
        let ms = |n: usize| (sr * n) / 1000;

        // Warm up to ~+6 dB with quiet speech.
        let mut warm = BoundedLoudnessLeveler::new(sr);
        let quiet_speech = sine(sr, 600, 220.0, -27.0);
        let _ = warm.push(&quiet_speech);
        assert!(warm.current_gain_db() > 5.5);
        assert!(warm.estimated_gain_db() > 5.5);

        // Immediately feed a 10 ms -50 dBFS tail and flush: must release to 0 dB right away,
        // NOT remain boosted at +5.75 dB.
        let tail_noise = sine(sr, 10, 180.0, -50.0);
        assert!(warm.push(&tail_noise).is_empty());
        let tail_out = warm.flush_chunk();
        assert_eq!(tail_out.len(), tail_noise.len());
        assert_eq!(
            warm.current_gain_db(),
            0.0,
            "below-gate flush tail must release positive boost to 0 dB"
        );
        assert!(
            warm.estimated_gain_db() > 5.5,
            "learned speech estimate must survive below-gate tail"
        );
        // After the 1 ms smooth click-free release ramp, the remaining 9 ms is bit-exact unity.
        assert_eq!(&tail_out[ms(1)..], &tail_noise[ms(1)..]);
        let whole_tail_db = rms_dbfs(&tail_out);
        assert!(
            whole_tail_db < -49.2,
            "10 ms below-gate tail was excessively boosted: {whole_tail_db:.2} dBFS"
        );

        // Subsequent full below-gate frames stay bit-exact at -50 dBFS.
        let next_noise = sine(sr, 100, 180.0, -50.0);
        let next_out = warm.push(&next_noise);
        assert_eq!(warm.current_gain_db(), 0.0);
        assert_eq!(next_out, next_noise);

        // Verify transition continuity (no step click) across a continuous decaying waveform
        // from -27 dBFS active speech (+6 dB boost) into a -50 dBFS below-gate flush tail.
        let mut cont = BoundedLoudnessLeveler::new(sr);
        let mut signal = Vec::with_capacity(ms(630));
        let amp_hi = 10.0_f32.powf(-27.0 / 20.0) * std::f32::consts::SQRT_2;
        let amp_lo = 10.0_f32.powf(-50.0 / 20.0) * std::f32::consts::SQRT_2;
        for i in 0..ms(630) {
            let amp = if i < ms(600) {
                amp_hi
            } else if i < ms(620) {
                let t = (i - ms(600)) as f32 / ms(20) as f32;
                amp_hi + (amp_lo - amp_hi) * t
            } else {
                amp_lo
            };
            signal.push(amp * (TAU * 220.0 * i as f32 / sr as f32).sin());
        }
        let mut leveled = cont.push(&signal);
        leveled.extend(cont.flush_chunk());
        assert_eq!(leveled.len(), signal.len());
        assert_eq!(cont.current_gain_db(), 0.0);

        // Measure max sample-to-sample step across the active -> below-gate boundary [618..623 ms].
        let mut max_step = 0.0_f32;
        for w in leveled[ms(618)..ms(623)].windows(2) {
            max_step = max_step.max((w[1] - w[0]).abs());
        }
        assert!(
            max_step < 0.015,
            "discontinuous click across active->below-gate boundary: max_step={max_step:.5}"
        );
    }

    #[test]
    fn remainder_buffer_reuses_capacity_across_pushes_and_flushes() {
        let sr = 24_000usize;
        let mut lvl = BoundedLoudnessLeveler::new(sr);
        let initial_cap = lvl.remainder.capacity();
        assert!(initial_cap >= lvl.core.frame_len);

        let chunk = sine(sr, 25, 240.0, -25.0);
        for _ in 0..8 {
            let _ = lvl.push(&chunk);
            assert_eq!(lvl.remainder.capacity(), initial_cap);
            let _ = lvl.flush_chunk();
            assert_eq!(lvl.remainder.capacity(), initial_cap);
        }
    }

    #[test]
    fn arbitrary_chunk_splits_match_single_shot_bit_for_bit() {
        let sr = 44_100usize;
        let mut sig = sine(sr, 500, 260.0, -25.0);
        sig.extend(sine(sr, 333, 310.0, -17.0));

        let mut single = BoundedLoudnessLeveler::new(sr);
        let mut expected = single.push(&sig);
        expected.extend(single.flush_chunk());
        assert_eq!(expected.len(), sig.len());

        for chunk_size in [1usize, 137, 881, 882, 2000] {
            let mut streamed = BoundedLoudnessLeveler::new(sr);
            let mut actual = Vec::with_capacity(sig.len());
            for part in sig.chunks(chunk_size) {
                actual.extend(streamed.push(part));
            }
            actual.extend(streamed.flush_chunk());
            assert_eq!(actual, expected, "mismatch for chunk_size={chunk_size}");
        }
    }

    #[test]
    fn flush_chunk_preserves_envelope_while_reset_clears_it() {
        let sr = 24_000usize;
        let quiet = sine(sr, 600, 220.0, -26.0);
        let mut lvl = BoundedLoudnessLeveler::new(sr);
        let _ = lvl.push(&quiet);
        let _ = lvl.flush_chunk();
        let learned = lvl.current_gain_db();
        assert!(learned > 4.0, "expected positive learned gain, got {learned}");

        // Even after a silent tail releases applied gain to 0 dB, the next active speech chunk
        // immediately inherits the learned speech gain instead of re-warming from scratch.
        let tail_silence = sine(sr, 40, 180.0, -50.0);
        let _ = lvl.push(&tail_silence);
        let _ = lvl.flush_chunk();
        assert_eq!(lvl.current_gain_db(), 0.0);

        let mut next = lvl.push(&quiet[..1920]);
        next.extend(lvl.flush_chunk());
        assert!(
            (rms_dbfs(&next[480..]) - AUDIOBOOK_TARGET_RMS_DBFS).abs() < 1.0,
            "second chunk should inherit learned gain"
        );

        lvl.reset();
        assert_eq!(lvl.current_gain_db(), 0.0);
        assert_eq!(lvl.estimated_gain_db(), 0.0);
    }

    #[test]
    fn soft_limiter_caps_peaks_and_handles_non_finite_and_extreme_sr() {
        // Very loud input still stays below the 0.985 soft ceiling.
        let sr = 24_000usize;
        let hot = sine(sr, 400, 200.0, -1.0);
        let mut lvl = BoundedLoudnessLeveler::new(sr);
        let mut out = lvl.push(&hot);
        out.extend(lvl.flush_chunk());
        let peak = out.iter().fold(0.0_f32, |m, &x| m.max(x.abs()));
        assert!(peak <= 0.986, "soft limiter ceiling exceeded: peak={peak}");

        // Non-finite samples (both in full frames and flush remainder) must not poison state or output.
        let mut dirty = sine(sr, 210, 220.0, -25.0);
        dirty[10] = f32::NAN;
        dirty[20] = f32::INFINITY;
        dirty[30] = f32::NEG_INFINITY;
        let last = dirty.len() - 1;
        dirty[last] = f32::INFINITY;
        let mut lvl_dirty = BoundedLoudnessLeveler::new(sr);
        let mut clean = lvl_dirty.push(&dirty);
        clean.extend(lvl_dirty.flush_chunk());
        assert!(clean.iter().all(|x| x.is_finite()));
        assert!(lvl_dirty.current_gain_db().is_finite());

        // Zero and extreme sample rates must not panic or OOM.
        let mut lvl_zero = BoundedLoudnessLeveler::new(0);
        assert_eq!(lvl_zero.push(&[0.1, -0.1, 0.2]).len(), 3);

        let mut lvl_max = BoundedLoudnessLeveler::new(usize::MAX);
        assert_eq!(lvl_max.core.frame_len, MAX_FRAME_LEN);
        let mut out_max = lvl_max.push(&[0.05, -0.05]);
        out_max.extend(lvl_max.flush_chunk());
        assert_eq!(out_max.len(), 2);
    }
}
