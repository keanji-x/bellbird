//! Streaming bounded audiobook loudness leveler.
//!
//! Tracks active-speech RMS on 20 ms frames (gating silence below `-40 dBFS` so background
//! noise never corrupts the estimate and smoothly releasing positive boost back toward `0 dB`
//! during sustained pauses), smoothly ramps gain toward `-21.0 dBFS` within `[-6.0, +6.0] dB`
//! at most `0.5 dB` per 20 ms frame, and applies the shared C1-smooth soft peak limiter.

use crate::sonic::soft_limit_sample;

/// Target active-speech RMS level in dBFS, calibrated across Ming 3.0 and VoxCPM2 voices.
pub const AUDIOBOOK_TARGET_RMS_DBFS: f32 = -21.0;
/// Symmetric hard bound on automatic gain boost/cut in dB.
pub const AUDIOBOOK_MAX_GAIN_DB: f32 = 6.0;
/// Minimum 20 ms frame RMS required to update the speech loudness estimator (`-40 dBFS`).
pub const AUDIOBOOK_ACTIVE_GATE_RMS: f32 = 0.01;
/// Maximum gain slew per 20 ms frame (`0.5 dB / 20 ms = 25 dB/s`).
pub const AUDIOBOOK_SLEW_DB_PER_FRAME: f32 = 0.5;
/// Exponential moving average smoothing factor after warmup (`tau ~ 330 ms` of active speech).
pub const AUDIOBOOK_EMA_ALPHA: f64 = 0.06;
/// Initial active frames using cumulative mean for fast, overshoot-free sentence lock (`240 ms`).
pub const AUDIOBOOK_WARMUP_ACTIVE_FRAMES: u32 = 12;
/// Brief hold before releasing positive boost on below-gate frames (`2 * 20 ms = 40 ms` covers
/// short intra-word plosive gaps while releasing pauses/noise floor back to unity).
const SILENCE_HOLD_FRAMES: u32 = 2;
/// Upper bound on 20 ms frame length (384 kHz -> 7,680 samples) to prevent OOM on adversarial inputs.
const MAX_FRAME_LEN: usize = 7_680;

const ACTIVE_GATE_MEAN_SQ: f64 =
    (AUDIOBOOK_ACTIVE_GATE_RMS as f64) * (AUDIOBOOK_ACTIVE_GATE_RMS as f64);

/// Streaming frame-based loudness leveler with active-speech gating and bounded gain slew.
pub struct BoundedLoudnessLeveler {
    frame_len: usize,
    remainder: Vec<f32>,
    active_frames: u32,
    silent_frames: u32,
    mean_sq: f64,
    estimated_gain_db: f32,
    applied_gain_db: f32,
    prev_linear_gain: f32,
}

impl BoundedLoudnessLeveler {
    /// Construct a leveler configured for `sample_rate` Hz mono speech.
    pub fn new(sample_rate: usize) -> Self {
        let frame_len = (sample_rate / 50).clamp(1, MAX_FRAME_LEN); // 20 ms frame, bounded
        Self {
            frame_len,
            remainder: Vec::with_capacity(frame_len),
            active_frames: 0,
            silent_frames: 0,
            mean_sq: 0.0,
            estimated_gain_db: 0.0,
            applied_gain_db: 0.0,
            prev_linear_gain: 1.0,
        }
    }

    /// Current applied smoothed gain in dB (always finite and within
    /// `[-AUDIOBOOK_MAX_GAIN_DB, +AUDIOBOOK_MAX_GAIN_DB]`).
    pub fn current_gain_db(&self) -> f32 {
        self.applied_gain_db
    }

    /// Learned active-speech target gain in dB (persisted across pauses and chunks).
    pub fn estimated_gain_db(&self) -> f32 {
        self.estimated_gain_db
    }

    /// Process streaming mono f32 samples, returning leveled samples for every complete 20 ms
    /// frame and buffering at most `frame_len - 1` trailing samples until the next call or
    /// [`Self::flush_chunk`].
    pub fn push(&mut self, samples: &[f32]) -> Vec<f32> {
        if samples.is_empty() {
            return Vec::new();
        }
        let total = self.remainder.len().saturating_add(samples.len());
        let complete_frames = total / self.frame_len;
        let mut out = Vec::with_capacity(complete_frames * self.frame_len);
        let mut idx = 0usize;

        if !self.remainder.is_empty() {
            let need = self.frame_len - self.remainder.len();
            if samples.len() < need {
                self.remainder.extend_from_slice(samples);
                return out;
            }
            self.remainder.extend_from_slice(&samples[..need]);
            let frame = std::mem::take(&mut self.remainder);
            self.process_frame(&frame, &mut out);
            idx = need;
        }

        while idx + self.frame_len <= samples.len() {
            self.process_frame(&samples[idx..idx + self.frame_len], &mut out);
            idx += self.frame_len;
        }

        if idx < samples.len() {
            self.remainder.extend_from_slice(&samples[idx..]);
        }
        out
    }

    /// Flush buffered `< 20 ms` tail samples while preserving the learned loudness envelope
    /// across consecutive chunks in the same audiobook stream.
    ///
    /// If the trailing remainder itself is below the `-40 dBFS` speech gate and positive boost is
    /// still active, the gain ramps smoothly down toward unity across the remainder so quiet tails
    /// are never amplified above unity without introducing a step click.
    pub fn flush_chunk(&mut self) -> Vec<f32> {
        if self.remainder.is_empty() {
            return Vec::new();
        }
        let rem = std::mem::take(&mut self.remainder);
        let mut out = Vec::with_capacity(rem.len());
        let start_gain = self.prev_linear_gain;
        let mut sum_sq = 0.0_f64;
        for &s in &rem {
            if s.is_finite() {
                let d = s as f64;
                sum_sq += d * d;
            }
        }
        let rem_msq = sum_sq / (rem.len() as f64);
        let end_gain = if rem_msq < ACTIVE_GATE_MEAN_SQ && self.applied_gain_db > 0.0 {
            let drop_db = AUDIOBOOK_SLEW_DB_PER_FRAME * (rem.len() as f32 / self.frame_len as f32);
            self.applied_gain_db = (self.applied_gain_db - drop_db).max(0.0);
            10.0_f32.powf(self.applied_gain_db / 20.0)
        } else {
            start_gain
        };
        Self::apply_ramp(&rem, start_gain, end_gain, &mut out);
        self.prev_linear_gain = end_gain;
        out
    }

    /// Fully reset buffered samples and loudness envelope state (used between unrelated streams).
    pub fn reset(&mut self) {
        self.remainder.clear();
        self.active_frames = 0;
        self.silent_frames = 0;
        self.mean_sq = 0.0;
        self.estimated_gain_db = 0.0;
        self.applied_gain_db = 0.0;
        self.prev_linear_gain = 1.0;
    }

    fn apply_ramp(frame: &[f32], start_gain: f32, end_gain: f32, out: &mut Vec<f32>) {
        if (start_gain - 1.0).abs() < 1e-6 && (end_gain - 1.0).abs() < 1e-6 {
            for &s in frame {
                let finite = if s.is_finite() { s } else { 0.0 };
                out.push(if finite.abs() <= 0.88 {
                    finite
                } else {
                    soft_limit_sample(finite)
                });
            }
        } else {
            let inv_len = 1.0 / (frame.len() as f32);
            let span = end_gain - start_gain;
            for (i, &s) in frame.iter().enumerate() {
                let g = start_gain + span * (i as f32 * inv_len);
                let finite = if s.is_finite() { s } else { 0.0 };
                out.push(soft_limit_sample(finite * g));
            }
        }
    }

    fn process_frame(&mut self, frame: &[f32], out: &mut Vec<f32>) {
        debug_assert_eq!(frame.len(), self.frame_len);
        let mut sum_sq = 0.0_f64;
        for &s in frame {
            if s.is_finite() {
                let d = s as f64;
                sum_sq += d * d;
            }
        }
        let msq = sum_sq / (frame.len() as f64);

        if msq >= ACTIVE_GATE_MEAN_SQ {
            self.silent_frames = 0;
            if self.active_frames < AUDIOBOOK_WARMUP_ACTIVE_FRAMES {
                self.active_frames += 1;
                self.mean_sq += (msq - self.mean_sq) / (self.active_frames as f64);
            } else {
                self.mean_sq =
                    (1.0 - AUDIOBOOK_EMA_ALPHA) * self.mean_sq + AUDIOBOOK_EMA_ALPHA * msq;
            }
            let est_db = (10.0 * self.mean_sq.max(1e-12).log10()) as f32;
            self.estimated_gain_db =
                (AUDIOBOOK_TARGET_RMS_DBFS - est_db).clamp(-AUDIOBOOK_MAX_GAIN_DB, AUDIOBOOK_MAX_GAIN_DB);
            let delta = (self.estimated_gain_db - self.applied_gain_db)
                .clamp(-AUDIOBOOK_SLEW_DB_PER_FRAME, AUDIOBOOK_SLEW_DB_PER_FRAME);
            self.applied_gain_db = (self.applied_gain_db + delta)
                .clamp(-AUDIOBOOK_MAX_GAIN_DB, AUDIOBOOK_MAX_GAIN_DB);
        } else {
            self.silent_frames = self.silent_frames.saturating_add(1);
            // Smoothly release positive boost back toward unity during sustained below-gate
            // pauses so background noise is never continuously amplified, while keeping
            // `estimated_gain_db` intact for the next active speech segment.
            if self.silent_frames > SILENCE_HOLD_FRAMES && self.applied_gain_db > 0.0 {
                self.applied_gain_db =
                    (self.applied_gain_db - AUDIOBOOK_SLEW_DB_PER_FRAME).max(0.0);
            }
        }

        let start_gain = self.prev_linear_gain;
        let end_gain = 10.0_f32.powf(self.applied_gain_db / 20.0);
        Self::apply_ramp(frame, start_gain, end_gain, out);
        self.prev_linear_gain = end_gain;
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
    fn silence_is_never_boosted_cold_or_after_warm_positive_gain() {
        let sr = 24_000usize;
        let ms = |n: usize| (sr * n) / 1000;

        // 1. Cold silence passes through bit-exact at unity.
        let quiet_noise = sine(sr, 800, 180.0, -50.0);
        let mut cold = BoundedLoudnessLeveler::new(sr);
        let mut out_cold = cold.push(&quiet_noise);
        out_cold.extend(cold.flush_chunk());
        assert_eq!(cold.current_gain_db(), 0.0);
        assert_eq!(out_cold, quiet_noise);

        // 2. Warm positive gain (+6 dB after quiet speech) must smoothly release back to 0 dB
        // during sustained -50 dBFS background noise while keeping estimated_gain_db intact.
        let mut warm = BoundedLoudnessLeveler::new(sr);
        let quiet_speech = sine(sr, 600, 220.0, -27.0);
        let _ = warm.push(&quiet_speech);
        assert!(warm.current_gain_db() > 5.0);
        assert!(warm.estimated_gain_db() > 5.0);

        let mut noise_out = warm.push(&quiet_noise);
        // Include a partial trailing noise remainder to exercise flush_chunk() quiet release.
        let partial_noise = sine(sr, 10, 180.0, -50.0);
        noise_out.extend(warm.push(&partial_noise));
        noise_out.extend(warm.flush_chunk());

        assert_eq!(warm.current_gain_db(), 0.0, "positive boost must release to unity on noise");
        assert!(
            warm.estimated_gain_db() > 5.0,
            "learned speech estimate must survive pause"
        );
        // After release window (~300 ms), noise floor must remain at original -50 dBFS (not -44 dBFS).
        let tail_db = rms_dbfs(&noise_out[ms(350)..]);
        assert!(
            (tail_db - (-50.0)).abs() < 0.3,
            "warm noise tail was boosted: {tail_db:.2} dBFS"
        );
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

        // Next chunk starts immediately at learned gain instead of dropping back to 0 dB.
        let mut next = lvl.push(&quiet[..960]);
        next.extend(lvl.flush_chunk());
        assert!(
            (rms_dbfs(&next) - AUDIOBOOK_TARGET_RMS_DBFS).abs() < 1.0,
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
        assert_eq!(lvl_max.frame_len, MAX_FRAME_LEN);
        let mut out_max = lvl_max.push(&[0.05, -0.05]);
        out_max.extend(lvl_max.flush_chunk());
        assert_eq!(out_max.len(), 2);
    }
}
