//! Streaming bounded audiobook loudness leveler.
//!
//! Tracks active-speech RMS on 20 ms frames (gating silence below `-40 dBFS` so background
//! noise never corrupts the estimate and never receives positive boost), smoothly ramps gain
//! toward `-21.0 dBFS` within `[-6.0, +6.0] dB` at most `0.5 dB` per 20 ms frame, reserves a
//! `1 ms` lookahead tail at the end of each active frame so positive boost ramps smoothly back
//! to unity *before* the first sample of any subsequent below-gate silence/noise slice, and
//! applies the shared C1-smooth soft peak limiter.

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

#[inline]
fn push_unity_sample(s: f32, out: &mut Vec<f32>) {
    let finite = if s.is_finite() { s } else { 0.0 };
    out.push(if finite.abs() <= 0.88 {
        finite
    } else {
        soft_limit_sample(finite)
    });
}

struct LevelerCore {
    frame_len: usize,
    /// `1 ms` lookahead tail length (`frame_len / 20`, at least 1 sample) held at the end of
    /// each active frame so a transition into a below-gate frame/tail finishes ramping down to
    /// `<= 0 dB` strictly *before* sample 0 of the below-gate noise.
    gate_ramp_len: usize,
    pending_tail: Vec<f32>,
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
        let gate_ramp_len = (frame_len / 20).max(1); // 1 ms lookahead release window
        Self {
            frame_len,
            gate_ramp_len,
            pending_tail: Vec::with_capacity(gate_ramp_len),
            active_frames: 0,
            mean_sq: 0.0,
            estimated_gain_db: 0.0,
            speech_gain_db: 0.0,
            applied_gain_db: 0.0,
            prev_linear_gain: 1.0,
        }
    }

    fn reset(&mut self) {
        self.pending_tail.clear();
        self.active_frames = 0;
        self.mean_sq = 0.0;
        self.estimated_gain_db = 0.0;
        self.speech_gain_db = 0.0;
        self.applied_gain_db = 0.0;
        self.prev_linear_gain = 1.0;
    }

    fn apply_constant(slice: &[f32], gain: f32, out: &mut Vec<f32>) {
        if (gain - 1.0).abs() < 1e-6 {
            for &s in slice {
                push_unity_sample(s, out);
            }
        } else {
            for &s in slice {
                let finite = if s.is_finite() { s } else { 0.0 };
                out.push(soft_limit_sample(finite * gain));
            }
        }
    }

    fn apply_ramp(
        first: &[f32],
        second: &[f32],
        start_gain: f32,
        end_gain: f32,
        out: &mut Vec<f32>,
    ) {
        let total = first.len() + second.len();
        if total == 0 {
            return;
        }
        if (start_gain - end_gain).abs() < 1e-6 {
            Self::apply_constant(first, end_gain, out);
            Self::apply_constant(second, end_gain, out);
            return;
        }
        let inv_len = 1.0 / (total as f32);
        let span = end_gain - start_gain;
        for (i, &s) in first.iter().chain(second.iter()).enumerate() {
            let g = start_gain + span * ((i + 1) as f32 * inv_len);
            let finite = if s.is_finite() { s } else { 0.0 };
            out.push(soft_limit_sample(finite * g));
        }
    }

    fn flush_pending_tail_constant(&mut self, out: &mut Vec<f32>) {
        if self.pending_tail.is_empty() {
            return;
        }
        Self::apply_constant(&self.pending_tail, self.prev_linear_gain, out);
        self.pending_tail.clear();
    }

    fn flush_pending_tail_release(&mut self, out: &mut Vec<f32>) {
        let release_db = self.speech_gain_db.min(0.0);
        let release_gain = 10.0_f32.powf(release_db / 20.0);
        if !self.pending_tail.is_empty() {
            Self::apply_ramp(
                &self.pending_tail,
                &[],
                self.prev_linear_gain,
                release_gain,
                out,
            );
            self.pending_tail.clear();
        }
        self.applied_gain_db = release_db;
        self.prev_linear_gain = release_gain;
    }

    /// Unified processor for both full 20 ms frames (`hold_tail = true`) and trailing `< 20 ms`
    /// flush slices (`hold_tail = false`).
    fn process_slice(&mut self, slice: &[f32], hold_tail: bool, out: &mut Vec<f32>) {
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

        if msq >= ACTIVE_GATE_MEAN_SQ {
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
            let max_step =
                AUDIOBOOK_SLEW_DB_PER_FRAME * (slice.len() as f32 / self.frame_len as f32);
            let delta = (self.estimated_gain_db - self.speech_gain_db).clamp(-max_step, max_step);
            self.speech_gain_db = (self.speech_gain_db + delta)
                .clamp(-AUDIOBOOK_MAX_GAIN_DB, AUDIOBOOK_MAX_GAIN_DB);

            let start_gain = self.prev_linear_gain;
            let end_gain = 10.0_f32.powf(self.speech_gain_db / 20.0);
            let attack_len = self.frame_len.saturating_sub(self.gate_ramp_len);
            if hold_tail {
                // Next full frame is active speech: emit previous active tail at constant gain.
                self.flush_pending_tail_constant(out);
                let body_len = slice.len().saturating_sub(self.gate_ramp_len);
                Self::apply_ramp(&slice[..body_len], &[], start_gain, end_gain, out);
                self.pending_tail.extend_from_slice(&slice[body_len..]);
                self.applied_gain_db = self.speech_gain_db;
                self.prev_linear_gain = end_gain;
            } else {
                // Chunk flush: treat `pending_tail` + active `slice` as one contiguous tail stream
                // and place the smooth release ramp across the final `min(total, gate_ramp_len)`
                // samples. Cap any attack recovery over `s_keep` proportionally to `attack_len`
                // so a short active tail after a below-gate frame never jumps in 1 sample.
                let p = self.pending_tail.len();
                let total = p + slice.len();
                let release_len = total.min(self.gate_ramp_len);
                let ramp_start = total - release_len;
                let p_keep = p.min(ramp_start);
                let s_keep = ramp_start.saturating_sub(p);

                let peak_gain = if s_keep > 0 {
                    let frac = (s_keep as f32 / attack_len.max(1) as f32).min(1.0);
                    start_gain + (end_gain - start_gain) * frac
                } else {
                    start_gain
                };

                Self::apply_constant(&self.pending_tail[..p_keep], start_gain, out);
                Self::apply_ramp(&slice[..s_keep], &[], start_gain, peak_gain, out);

                let release_db = self.speech_gain_db.min(0.0);
                let release_gain = 10.0_f32.powf(release_db / 20.0);
                Self::apply_ramp(
                    &self.pending_tail[p_keep..],
                    &slice[s_keep..],
                    peak_gain,
                    release_gain,
                    out,
                );
                self.pending_tail.clear();
                self.applied_gain_db = release_db;
                self.prev_linear_gain = release_gain;
            }
        } else {
            // Next slice is below-gate silence/noise: release any positive gain smoothly across
            // the held tail of the preceding active frame so every single sample of this
            // below-gate slice strictly receives gain <= 1.0 (zero positive boost).
            self.flush_pending_tail_release(out);
            Self::apply_constant(slice, self.prev_linear_gain, out);
        }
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
    /// frame (with at most `1 ms` active-tail lookahead) and buffering at most `frame_len - 1`
    /// trailing samples until the next call or [`Self::flush_chunk`].
    pub fn push(&mut self, samples: &[f32]) -> Vec<f32> {
        if samples.is_empty() {
            return Vec::new();
        }
        let frame_len = self.core.frame_len;
        let total = self.remainder.len().saturating_add(samples.len());
        let complete_frames = total / frame_len;
        if complete_frames == 0 {
            self.remainder.extend_from_slice(samples);
            return Vec::new();
        }
        let mut out = Vec::with_capacity(
            complete_frames
                .saturating_mul(frame_len)
                .saturating_add(self.core.pending_tail.len()),
        );
        let mut idx = 0usize;

        if !self.remainder.is_empty() {
            let need = frame_len - self.remainder.len();
            self.remainder.extend_from_slice(&samples[..need]);
            self.core.process_slice(&self.remainder, true, &mut out);
            self.remainder.clear();
            idx = need;
        }

        while idx + frame_len <= samples.len() {
            self.core
                .process_slice(&samples[idx..idx + frame_len], true, &mut out);
            idx += frame_len;
        }

        if idx < samples.len() {
            self.remainder.extend_from_slice(&samples[idx..]);
        }
        out
    }

    /// Flush buffered `< 20 ms` tail samples and any held `1 ms` active-tail lookahead using the
    /// exact same gating policy as full frames while preserving the learned speech loudness
    /// envelope across consecutive chunks in the same audiobook stream.
    pub fn flush_chunk(&mut self) -> Vec<f32> {
        let cap = self.core.pending_tail.len() + self.remainder.len();
        if cap == 0 {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(cap);
        if !self.remainder.is_empty() {
            self.core.process_slice(&self.remainder, false, &mut out);
            self.remainder.clear();
        } else {
            self.core.flush_pending_tail_release(&mut out);
        }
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

    fn cosine_samples(sr: usize, count: usize, freq_hz: f32, rms_dbfs: f32) -> Vec<f32> {
        let rms = 10.0_f32.powf(rms_dbfs / 20.0);
        let amp = rms * std::f32::consts::SQRT_2;
        (0..count)
            .map(|i| amp * (TAU * freq_hz * i as f32 / sr as f32).cos())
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

        // Full 20 ms first frame below gate with non-zero starting phase passes bit-exact at 0 dB.
        let frame_noise = cosine_samples(sr, (sr * 20) / 1000, 180.0, -50.0);
        let mut lvl_full = BoundedLoudnessLeveler::new(sr);
        let out_full = lvl_full.push(&frame_noise);
        assert_eq!(lvl_full.current_gain_db(), 0.0);
        assert_eq!(lvl_full.estimated_gain_db(), 0.0);
        assert_eq!(out_full, frame_noise);

        // Sub-1 ms first input flushed immediately also passes bit-exact at 0 dB.
        let sub_ms_noise = cosine_samples(sr, 12, 180.0, -50.0); // 0.5 ms at 24 kHz
        let mut lvl_part = BoundedLoudnessLeveler::new(sr);
        assert!(lvl_part.push(&sub_ms_noise).is_empty());
        let out_part = lvl_part.flush_chunk();
        assert_eq!(lvl_part.current_gain_db(), 0.0);
        assert_eq!(lvl_part.estimated_gain_db(), 0.0);
        assert_eq!(out_part, sub_ms_noise);
    }

    #[test]
    fn below_gate_tail_gets_strict_zero_positive_gain_per_sample_with_smooth_transition() {
        let sr = 24_000usize;
        let ms = |n: usize| (sr * n) / 1000;
        let quiet_speech = sine(sr, 600, 220.0, -27.0);

        // Test both 10 ms and sub-1 ms (0.5 ms = 12 samples) non-zero-phase cosine noise tails
        // immediately after +6 dB warm speech.
        for tail_samples in [ms(10), 12usize, 1usize] {
            let tail_noise = cosine_samples(sr, tail_samples, 180.0, -50.0);
            assert!(tail_noise[0].abs() > 0.003, "tail must start at non-zero phase");

            let mut warm = BoundedLoudnessLeveler::new(sr);
            let mut out = warm.push(&quiet_speech);
            assert!(warm.current_gain_db() > 5.5);
            assert!(warm.estimated_gain_db() > 5.5);

            out.extend(warm.push(&tail_noise));
            out.extend(warm.flush_chunk());
            assert_eq!(out.len(), quiet_speech.len() + tail_noise.len());
            assert_eq!(
                warm.current_gain_db(),
                0.0,
                "below-gate tail ({tail_samples} samples) must release positive boost to 0 dB"
            );
            assert!(
                warm.estimated_gain_db() > 5.5,
                "learned speech estimate must survive below-gate tail"
            );

            // Every single sample of the below-gate tail (including sample 0 at non-zero phase)
            // must receive strictly zero positive gain (bit-exact unity passthrough).
            let tail_out = &out[quiet_speech.len()..];
            assert_eq!(
                tail_out,
                tail_noise.as_slice(),
                "sample-level boost leaked into {tail_samples}-sample below-gate tail"
            );
        }

        // Verify transition continuity (no step click) across a continuous decaying waveform
        // from -27 dBFS active speech (+6 dB boost) into a -50 dBFS non-zero-phase tail.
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
            signal.push(amp * (TAU * 220.0 * i as f32 / sr as f32).cos());
        }
        let mut leveled = cont.push(&signal);
        leveled.extend(cont.flush_chunk());
        assert_eq!(leveled.len(), signal.len());
        assert_eq!(cont.current_gain_db(), 0.0);
        // Every sample in the below-gate tail [620..630 ms] is strictly bit-exact unity.
        assert_eq!(&leveled[ms(620)..], &signal[ms(620)..]);

        // Measure max sample-to-sample step across the release window [618..622 ms].
        let mut max_step = 0.0_f32;
        for w in leveled[ms(618)..ms(622)].windows(2) {
            max_step = max_step.max((w[1] - w[0]).abs());
        }
        assert!(
            max_step < 0.015,
            "discontinuous click across active->below-gate boundary: max_step={max_step:.5}"
        );
    }

    #[test]
    fn cross_flush_chunk_into_below_gate_frame_is_continuous_and_preserves_envelope() {
        let sr = 24_000usize;
        let frame_len = sr / 50; // 480 samples (20 ms)

        // Next chunk begins with a below-gate frame whose sample 0 matches the previous chunk's
        // final level (0.04) and remaining 479 samples are 0.0 (RMS = 0.04 / sqrt(480) < 0.01).
        let mut below_gate_next = vec![0.0_f32; frame_len];
        below_gate_next[0] = 0.04;

        // Warm with 12 full 20 ms frames of constant 0.04 (-28 dBFS -> +6 dB boost), plus
        // trailing active remainder sizes covering exact frame boundary (0), short remainders
        // spanning pending_tail (1, 23, 24), and longer remainders (25, 240).
        for rem_samples in [0usize, 1, 23, 24, 25, frame_len / 2] {
            let input_len = 12 * frame_len + rem_samples;
            let active_in = vec![0.04_f32; input_len];

            let mut lvl = BoundedLoudnessLeveler::new(sr);
            let mut chunk1 = lvl.push(&active_in);
            assert!(lvl.current_gain_db() > 5.5);
            chunk1.extend(lvl.flush_chunk());
            assert_eq!(
                chunk1.len(),
                input_len,
                "sample count mismatch for rem_samples={rem_samples}"
            );
            assert_eq!(
                lvl.current_gain_db(),
                0.0,
                "flush_chunk must release positive boost to 0 dB (rem_samples={rem_samples})"
            );
            assert!(
                lvl.estimated_gain_db() > 5.0,
                "flush_chunk must preserve learned speech estimate"
            );

            // Check the entire chunk1 output (including inside flush_chunk) for zero jumps.
            let max_chunk1_step = chunk1
                .windows(2)
                .map(|w| (w[1] - w[0]).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_chunk1_step < 0.003,
                "step jump inside chunk1/flush_chunk for rem_samples={rem_samples}: max_step={max_chunk1_step:.6}"
            );

            // Final sample emitted by flush_chunk meets sample 0 of the below-gate next chunk
            // seamlessly at 0.04 (no ~0.0798 -> 0.04 step jump).
            let chunk2_out = lvl.push(&below_gate_next);
            assert_eq!(chunk2_out, below_gate_next);
            let last_chunk1 = *chunk1.last().unwrap();
            assert!(
                (last_chunk1 - 0.04).abs() < 1e-5,
                "expected seamless 0.04 end of flush_chunk (rem={rem_samples}), got {last_chunk1:.6}"
            );
            assert!(
                (chunk2_out[0] - last_chunk1).abs() < 1e-5,
                "cross-flush discontinuity (rem={rem_samples}): {last_chunk1:.6} -> {:.6}",
                chunk2_out[0]
            );
        }
    }

    #[test]
    fn below_gate_frame_into_short_active_flush_never_spikes() {
        let sr = 24_000usize;
        let frame_len = sr / 50; // 480 samples (20 ms)

        // Below-gate frame ending with 0.04 so the input waveform itself is continuous into the
        // following short active remainder of 0.04 samples (`pending_tail` empty, applied = 0 dB,
        // `speech_gain_db` = +6 dB).
        let mut below_gate = vec![0.0_f32; frame_len];
        below_gate[frame_len - 1] = 0.04;

        for rem_samples in [1usize, 24, 25, frame_len / 2] {
            let mut lvl = BoundedLoudnessLeveler::new(sr);
            let warmup = vec![0.04_f32; 12 * frame_len];
            let mut out = lvl.push(&warmup);
            assert!(lvl.current_gain_db() > 5.5);

            out.extend(lvl.push(&below_gate));
            assert_eq!(lvl.current_gain_db(), 0.0);

            let active_rem = vec![0.04_f32; rem_samples];
            let rem_start = out.len();
            out.extend(lvl.push(&active_rem));
            out.extend(lvl.flush_chunk());

            assert_eq!(out.len(), warmup.len() + below_gate.len() + rem_samples);
            assert_eq!(lvl.current_gain_db(), 0.0);
            assert!(lvl.estimated_gain_db() > 5.0);

            // Inspect from the final sample of `below_gate` (0.04) across the entire flushed
            // active remainder: must never jump from 0 dB to +6 dB in a single sample.
            let max_step = out[rem_start - 1..]
                .windows(2)
                .map(|w| (w[1] - w[0]).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_step < 0.003,
                "single-sample spike after below-gate frame for rem={rem_samples}: max_step={max_step:.6}"
            );
            assert!(
                (*out.last().unwrap() - 0.04).abs() < 1e-5,
                "flush tail did not finish at unity 0.04 for rem={rem_samples}"
            );
        }
    }

    #[test]
    fn internal_buffers_reuse_capacity_and_subframe_push_does_not_allocate() {
        let sr = 24_000usize;
        let mut lvl = BoundedLoudnessLeveler::new(sr);
        let rem_cap = lvl.remainder.capacity();
        let tail_cap = lvl.core.pending_tail.capacity();
        assert!(rem_cap >= lvl.core.frame_len);
        assert!(tail_cap >= lvl.core.gate_ramp_len);

        let chunk = sine(sr, 25, 240.0, -25.0);
        for _ in 0..8 {
            let _ = lvl.push(&chunk);
            assert_eq!(lvl.remainder.capacity(), rem_cap);
            assert_eq!(lvl.core.pending_tail.capacity(), tail_cap);

            // With non-empty pending_tail, a sub-frame push producing 0 complete frames must
            // return a zero-capacity Vec (zero heap allocation).
            let sub = lvl.push(&[0.05; 10]);
            assert!(sub.is_empty());
            assert_eq!(sub.capacity(), 0);
            assert_eq!(lvl.remainder.capacity(), rem_cap);
            assert_eq!(lvl.core.pending_tail.capacity(), tail_cap);

            let _ = lvl.flush_chunk();
            assert_eq!(lvl.remainder.capacity(), rem_cap);
            assert_eq!(lvl.core.pending_tail.capacity(), tail_cap);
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
        assert!(
            lvl.current_gain_db() > 4.0,
            "expected positive active gain before flush, got {}",
            lvl.current_gain_db()
        );
        let _ = lvl.flush_chunk();
        assert_eq!(
            lvl.current_gain_db(),
            0.0,
            "flush_chunk releases applied gain to 0 dB at chunk boundary"
        );
        assert!(
            lvl.estimated_gain_db() > 4.0,
            "expected positive learned estimate after flush, got {}",
            lvl.estimated_gain_db()
        );

        // Next active speech chunk immediately inherits the learned speech gain instead of
        // re-warming from scratch.
        let mut next = lvl.push(&quiet[..1920]);
        next.extend(lvl.flush_chunk());
        assert!(
            (rms_dbfs(&next[480..1800]) - AUDIOBOOK_TARGET_RMS_DBFS).abs() < 1.0,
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
        let mut out_zero = lvl_zero.push(&[0.1, -0.1, 0.2]);
        out_zero.extend(lvl_zero.flush_chunk());
        assert_eq!(out_zero.len(), 3);

        let mut lvl_max = BoundedLoudnessLeveler::new(usize::MAX);
        assert_eq!(lvl_max.core.frame_len, MAX_FRAME_LEN);
        let mut out_max = lvl_max.push(&[0.05, -0.05]);
        out_max.extend(lvl_max.flush_chunk());
        assert_eq!(out_max.len(), 2);
    }
}
