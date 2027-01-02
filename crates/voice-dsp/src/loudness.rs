//! Streaming bounded audiobook loudness leveler.
//!
//! Tracks active-speech RMS on 20 ms frames (gating silence below `-40 dBFS` so background
//! noise never corrupts the estimate), smoothly slews gain toward `-21.0 dBFS` within
//! `[-6.0, +6.0] dB` at most `0.5 dB` per 20 ms frame (`25 dB/s`), holds gain steady across
//! short intra-word consonant closures and breaths (`200 ms` hangover) before slowly releasing
//! positive boost back to `0 dB` during sustained pauses (`0.5 dB / 20 ms`), and applies the
//! shared C1-smooth soft peak limiter.

use crate::sonic::soft_limit_sample;

/// Target active-speech RMS level in dBFS, calibrated across Ming 3.0 and VoxCPM2 voices.
pub const AUDIOBOOK_TARGET_RMS_DBFS: f32 = -21.0;
/// Symmetric hard bound on automatic gain boost/cut in dB.
pub const AUDIOBOOK_MAX_GAIN_DB: f32 = 6.0;
/// Minimum frame RMS required to update the speech loudness estimator (`-40 dBFS`).
pub const AUDIOBOOK_ACTIVE_GATE_RMS: f32 = 0.01;
/// Maximum gain slew per 20 ms frame (`0.5 dB / 20 ms = 25 dB/s`), enforced identically on
/// active speech, sustained silence release, and chunk flushes to prevent audible clicks/pumping.
pub const AUDIOBOOK_SLEW_DB_PER_FRAME: f32 = 0.5;
/// Exponential moving average smoothing factor after warmup (`tau ~ 330 ms` of active speech).
pub const AUDIOBOOK_EMA_ALPHA: f64 = 0.06;
/// Initial active frames using cumulative mean for fast, overshoot-free sentence lock (`240 ms`).
pub const AUDIOBOOK_WARMUP_ACTIVE_FRAMES: u32 = 12;
/// Broadcast hangover duration before releasing positive boost on below-gate pauses (`200 ms`),
/// covering intra-word plosive closures, stop consonants, and brief breaths without gain pumping.
const SILENCE_HOLD_MS: u64 = 200;
/// Maximum gain slew rate in dB per second (`0.5 dB / 20 ms = 25.0 dB/s`).
const MAX_SLEW_DB_PER_SEC: f64 = (AUDIOBOOK_SLEW_DB_PER_FRAME as f64) * 50.0;
/// Upper bound on 20 ms frame length (384 kHz -> 7,680 samples) to prevent OOM on adversarial inputs.
const MAX_FRAME_LEN: usize = 7_680;
/// Upper bound on effective sample rate matching `MAX_FRAME_LEN` (384 kHz).
const MAX_SAMPLE_RATE: usize = MAX_FRAME_LEN * 50;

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
    max_slew_db_per_sample: f64,
    silence_hold_samples: usize,
    active_frames: u32,
    silent_samples: usize,
    mean_sq: f64,
    estimated_gain_db: f64,
    applied_gain_db: f64,
}

impl LevelerCore {
    fn new(sample_rate: usize) -> Self {
        let effective_sr = sample_rate.clamp(1, MAX_SAMPLE_RATE);
        let frame_len = (effective_sr / 50).clamp(1, MAX_FRAME_LEN); // ~20 ms frame, bounded
        let max_slew_db_per_sample = MAX_SLEW_DB_PER_SEC / (effective_sr as f64);
        // Ceiling division guarantees hold window is always >= 200 ms even on non-divisible rates
        // (e.g. 11,025 Hz -> 2,205 samples instead of truncated 10 * 220 = 2,200).
        let silence_hold_samples = ((effective_sr as u64)
            .saturating_mul(SILENCE_HOLD_MS)
            .saturating_add(999)
            / 1000) as usize;
        Self {
            frame_len,
            max_slew_db_per_sample,
            silence_hold_samples,
            active_frames: 0,
            silent_samples: 0,
            mean_sq: 0.0,
            estimated_gain_db: 0.0,
            applied_gain_db: 0.0,
        }
    }

    fn reset(&mut self) {
        self.active_frames = 0;
        self.silent_samples = 0;
        self.mean_sq = 0.0;
        self.estimated_gain_db = 0.0;
        self.applied_gain_db = 0.0;
    }

    /// Apply a dB-uniform (geometric) gain ramp from `start_db` to `end_db` across `slice`,
    /// guaranteeing exact per-sample dB slew `<= 25.0 dB/s` with a single multiply per sample.
    fn apply_ramp(slice: &[f32], start_db: f64, end_db: f64, out: &mut Vec<f32>) {
        if slice.is_empty() {
            return;
        }
        let end_gain = 10.0_f64.powf(end_db / 20.0) as f32;
        if (end_db - start_db).abs() < 1e-12 {
            if (end_gain - 1.0).abs() < 1e-6 {
                for &s in slice {
                    push_unity_sample(s, out);
                }
            } else {
                for &s in slice {
                    let finite = if s.is_finite() { s } else { 0.0 };
                    out.push(soft_limit_sample(finite * end_gain));
                }
            }
            return;
        }
        let mut gain = 10.0_f64.powf(start_db / 20.0);
        let step_mul = 10.0_f64.powf((end_db - start_db) / (20.0 * slice.len() as f64));
        for &s in slice {
            gain *= step_mul;
            let finite = if s.is_finite() { s } else { 0.0 };
            out.push(soft_limit_sample(finite * (gain as f32)));
        }
    }

    /// Unified processor for both full 20 ms frames and trailing `< 20 ms` flush slices.
    /// Gain slew is strictly bounded to `<= 25.0 dB/s` in the dB domain across every speech,
    /// silence-release, and chunk-flush transition.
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
        let start_db = self.applied_gain_db;
        let max_gain = AUDIOBOOK_MAX_GAIN_DB as f64;

        if msq >= ACTIVE_GATE_MEAN_SQ {
            self.silent_samples = 0;
            if slice.len() == self.frame_len || self.active_frames == 0 {
                if self.active_frames < AUDIOBOOK_WARMUP_ACTIVE_FRAMES {
                    self.active_frames += 1;
                    self.mean_sq += (msq - self.mean_sq) / (self.active_frames as f64);
                } else {
                    self.mean_sq =
                        (1.0 - AUDIOBOOK_EMA_ALPHA) * self.mean_sq + AUDIOBOOK_EMA_ALPHA * msq;
                }
                let est_db = 10.0 * self.mean_sq.max(1e-12).log10();
                self.estimated_gain_db =
                    (AUDIOBOOK_TARGET_RMS_DBFS as f64 - est_db).clamp(-max_gain, max_gain);
            }
            let max_step = self.max_slew_db_per_sample * (slice.len() as f64);
            let delta = (self.estimated_gain_db - self.applied_gain_db).clamp(-max_step, max_step);
            self.applied_gain_db = (self.applied_gain_db + delta).clamp(-max_gain, max_gain);
            Self::apply_ramp(slice, start_db, self.applied_gain_db, out);
        } else {
            // Accumulate below-gate duration by sample count so repeated short flushes cannot
            // hold positive boost indefinitely. Hold steady within the >= 200 ms hangover window
            // and release only the portion beyond 200 ms at <= 25.0 dB/s.
            let prev_silent = self.silent_samples;
            self.silent_samples = prev_silent.saturating_add(slice.len());
            let hold_part = slice
                .len()
                .min(self.silence_hold_samples.saturating_sub(prev_silent));
            let release_part = slice.len() - hold_part;

            Self::apply_ramp(&slice[..hold_part], start_db, start_db, out);
            if release_part > 0 {
                if self.applied_gain_db > 0.0 {
                    let rel_step = self.max_slew_db_per_sample * (release_part as f64);
                    self.applied_gain_db = (self.applied_gain_db - rel_step).max(0.0);
                }
                Self::apply_ramp(&slice[hold_part..], start_db, self.applied_gain_db, out);
            }
        }
    }
}

/// Streaming frame-based loudness leveler with active-speech gating, broadcast hangover, and
/// strictly bounded gain slew (`<= 25 dB/s`).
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

    /// Current applied smoothed gain in dB (always finite and within
    /// `[-AUDIOBOOK_MAX_GAIN_DB, +AUDIOBOOK_MAX_GAIN_DB]`).
    pub fn current_gain_db(&self) -> f32 {
        self.core.applied_gain_db as f32
    }

    /// Learned active-speech target gain in dB (persisted across pauses and chunks).
    pub fn estimated_gain_db(&self) -> f32 {
        self.core.estimated_gain_db as f32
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
        if complete_frames == 0 {
            self.remainder.extend_from_slice(samples);
            return Vec::new();
        }
        let mut out = Vec::with_capacity(complete_frames.saturating_mul(frame_len));
        let mut idx = 0usize;

        if !self.remainder.is_empty() {
            let need = frame_len - self.remainder.len();
            self.remainder.extend_from_slice(&samples[..need]);
            self.core.process_slice(&self.remainder, &mut out);
            self.remainder.clear();
            idx = need;
        }

        while idx + frame_len <= samples.len() {
            self.core
                .process_slice(&samples[idx..idx + frame_len], &mut out);
            idx += frame_len;
        }

        if idx < samples.len() {
            self.remainder.extend_from_slice(&samples[idx..]);
        }
        out
    }

    /// Flush buffered `< 20 ms` tail samples while preserving the learned speech loudness
    /// envelope across consecutive chunks in the same audiobook stream.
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
    fn cold_below_gate_frames_and_tails_pass_through_bit_exact() {
        let sr = 24_000usize;

        let frame_noise = cosine_samples(sr, (sr * 20) / 1000, 180.0, -50.0);
        let mut lvl_full = BoundedLoudnessLeveler::new(sr);
        let out_full = lvl_full.push(&frame_noise);
        assert_eq!(lvl_full.current_gain_db(), 0.0);
        assert_eq!(lvl_full.estimated_gain_db(), 0.0);
        assert_eq!(out_full, frame_noise);

        let sub_ms_noise = cosine_samples(sr, 12, 180.0, -50.0);
        let mut lvl_part = BoundedLoudnessLeveler::new(sr);
        assert!(lvl_part.push(&sub_ms_noise).is_empty());
        let out_part = lvl_part.flush_chunk();
        assert_eq!(lvl_part.current_gain_db(), 0.0);
        assert_eq!(lvl_part.estimated_gain_db(), 0.0);
        assert_eq!(out_part, sub_ms_noise);
    }

    #[test]
    fn intra_speech_gaps_never_slam_gain_while_sustained_silence_releases_smoothly() {
        let sr = 24_000usize;
        let ms = |n: usize| (sr * n) / 1000;
        let frame_len = sr / 50; // 480 samples (20 ms)

        // Warm up to +6 dB on quiet speech (-27 dBFS).
        let mut lvl = BoundedLoudnessLeveler::new(sr);
        let _ = lvl.push(&sine(sr, 600, 220.0, -27.0));
        let warm_db = lvl.current_gain_db();
        assert!(warm_db > 5.5, "expected warm +6 dB boost, got {warm_db:.2}");

        // Alternate 120 ms speech with 40 ms / 80 ms / 160 ms intra-word consonant/breath gaps
        // (< 200 ms hangover): gain MUST stay rock-steady (zero 1 ms slams, zero pumping).
        for gap_ms in [40usize, 80, 160, 40, 80] {
            let gap = sine(sr, gap_ms, 180.0, -50.0);
            let _ = lvl.push(&gap);
            assert!(
                (lvl.current_gain_db() - warm_db).abs() < 0.05,
                "gain pumped/slammed across {gap_ms} ms intra-speech gap: {:.2} -> {:.2} dB",
                warm_db,
                lvl.current_gain_db()
            );
            let speech = sine(sr, 120, 220.0, -27.0);
            let _ = lvl.push(&speech);
            assert!(
                (lvl.current_gain_db() - warm_db).abs() < 0.05,
                "gain drifted after resuming from {gap_ms} ms gap"
            );
        }

        // Sustained silence (800 ms of -50 dBFS): after 200 ms hangover, smoothly releases at
        // <= 0.5 dB / 20 ms down to 0.0 dB (takes ~240 ms) while keeping estimated_gain_db intact.
        let sustained_noise = sine(sr, 800, 180.0, -50.0);
        let mut noise_out = Vec::with_capacity(sustained_noise.len());
        let mut prev_db = lvl.current_gain_db();
        for frame in sustained_noise.chunks_exact(frame_len) {
            noise_out.extend(lvl.push(frame));
            let cur_db = lvl.current_gain_db();
            assert!(
                (cur_db - prev_db).abs() <= AUDIOBOOK_SLEW_DB_PER_FRAME + 1e-4,
                "gain slew exceeded 0.5 dB/20ms: {prev_db:.2} -> {cur_db:.2} dB"
            );
            prev_db = cur_db;
        }
        assert_eq!(lvl.current_gain_db(), 0.0);
        assert!(
            lvl.estimated_gain_db() > 5.5,
            "learned speech estimate must survive sustained silence"
        );
        // After 200 ms hold + 240 ms release = 440 ms, noise tail stays bit-exact at -50 dBFS.
        assert_eq!(&noise_out[ms(500)..], &sustained_noise[ms(500)..]);
    }

    #[test]
    fn db_slew_rate_never_exceeds_25_db_per_sec_rising_and_falling_including_non_divisible_sr() {
        let amp_active = 0.04_f32; // -28 dBFS constant active signal -> demands +6 dB boost
        let amp_below = 0.003_f32; // -50.5 dBFS constant below-gate signal

        for sr in [24_000usize, 11_025] {
            let max_db_per_sample = MAX_SLEW_DB_PER_SEC / (sr as f64);
            let mut lvl = BoundedLoudnessLeveler::new(sr);
            let mut rising_out = Vec::new();
            let mut prev_internal_db = lvl.core.applied_gain_db;

            // 1. Rising (attack) direction across 1-sample, 10 ms, full frame, and cross-chunk.
            for len in [1usize, sr / 100, sr / 50, sr / 50, sr / 100, 1] {
                let chunk = vec![amp_active; len];
                rising_out.extend(lvl.push(&chunk));
                rising_out.extend(lvl.flush_chunk());
                let cur_db = lvl.core.applied_gain_db;
                let step_db = (cur_db - prev_internal_db).abs() / (len as f64);
                assert!(
                    step_db <= max_db_per_sample + 1e-12,
                    "sr={sr} rising internal slew exceeded 25 dB/s: {:.6} dB/s",
                    step_db * sr as f64
                );
                prev_internal_db = cur_db;
            }
            assert!(lvl.current_gain_db() > 1.0);

            let mut prev_gain = 1.0_f64;
            for (i, &y) in rising_out.iter().enumerate() {
                let gain = (y as f64) / (amp_active as f64);
                let rate_db_per_sec = (20.0 * (gain / prev_gain).log10()).abs() * (sr as f64);
                assert!(
                    rate_db_per_sec <= 25.1,
                    "sr={sr} rising sample {i} exceeded 25.1 dB/s: {rate_db_per_sec:.4} dB/s"
                );
                prev_gain = gain;
            }

            // 2. Falling (silence release) direction crossing the exact >= 200 ms hold boundary,
            // including a single frame straddling the boundary on non-divisible 11,025 Hz.
            let warm_len = sr / 2;
            let _ = lvl.push(&vec![amp_active; warm_len]);
            let _ = lvl.flush_chunk();
            assert!(lvl.current_gain_db() > 5.5);
            let mut prev_rel_db = lvl.core.applied_gain_db;
            let mut prev_rel_gain = 10.0_f64.powf(prev_rel_db / 20.0);

            let frame_len = lvl.core.frame_len;
            let mut falling_out = Vec::new();
            for _ in 0..35 {
                let frame = vec![amp_below; frame_len];
                falling_out.extend(lvl.push(&frame));
                let cur_db = lvl.core.applied_gain_db;
                let step_db = (cur_db - prev_rel_db).abs() / (frame_len as f64);
                assert!(
                    step_db <= max_db_per_sample + 1e-12,
                    "sr={sr} falling internal slew exceeded 25 dB/s: {:.6} dB/s",
                    step_db * sr as f64
                );
                prev_rel_db = cur_db;
            }
            assert_eq!(lvl.current_gain_db(), 0.0);

            for (i, &y) in falling_out.iter().enumerate() {
                let gain = (y as f64) / (amp_below as f64);
                let rate_db_per_sec = (20.0 * (gain / prev_rel_gain).log10()).abs() * (sr as f64);
                assert!(
                    rate_db_per_sec <= 25.1,
                    "sr={sr} falling sample {i} exceeded 25.1 dB/s: {rate_db_per_sec:.4} dB/s"
                );
                prev_rel_gain = gain;
            }
        }
    }

    #[test]
    fn sample_accurate_hangover_releases_across_short_flushes_10_frame_tail_and_straddling_slice() {
        let sr = 24_000usize;
        let frame_len = sr / 50; // 20 ms
        let quiet_speech = sine(sr, 600, 220.0, -27.0);

        // 1. Exact 10 silent frames (200 ms) + 10 ms silent flush tail must begin releasing
        // smoothly by 0.25 dB on the trailing 10 ms tail.
        let mut lvl1 = BoundedLoudnessLeveler::new(sr);
        let _ = lvl1.push(&quiet_speech);
        let warm_db = lvl1.current_gain_db();
        assert!(warm_db > 5.5);

        let ten_silent_frames = sine(sr, 200, 180.0, -50.0);
        assert_eq!(ten_silent_frames.len(), 10 * frame_len);
        let _ = lvl1.push(&ten_silent_frames);
        assert!(
            (lvl1.current_gain_db() - warm_db).abs() < 1e-5,
            "first 200 ms should stay held"
        );
        let tail_10ms = sine(sr, 10, 180.0, -50.0);
        let _ = lvl1.push(&tail_10ms);
        let _ = lvl1.flush_chunk();
        let expected_after_tail = (warm_db - 0.25).max(0.0);
        assert!(
            (lvl1.current_gain_db() - expected_after_tail).abs() < 1e-3,
            "expected {expected_after_tail:.3} dB after 10ms tail beyond 200ms hold, got {:.3}",
            lvl1.current_gain_db()
        );
        assert!(lvl1.estimated_gain_db() > 5.5);

        // 2. Repeated 10 ms silent flush_chunk calls (60 * 10 ms = 600 ms) must not hold
        // positive boost forever; they must release smoothly to 0.0 dB after 440 ms.
        let mut lvl2 = BoundedLoudnessLeveler::new(sr);
        let _ = lvl2.push(&quiet_speech);
        assert!(lvl2.current_gain_db() > 5.5);
        for _ in 0..60 {
            let _ = lvl2.push(&tail_10ms);
            let _ = lvl2.flush_chunk();
        }
        assert_eq!(
            lvl2.current_gain_db(),
            0.0,
            "repeated 10 ms silent flushes must release positive boost to 0 dB"
        );
        assert!(
            lvl2.estimated_gain_db() > 5.5,
            "estimated_gain_db must survive repeated silent flushes"
        );

        // 3. Non-divisible sample rate (11,025 Hz): frame_len = 220, exact 200 ms hold = 2,205
        // samples. Pushing 10 frames (2,200 samples) must keep gain 100% held; the 11th frame
        // (220 samples) straddles the 2,205-sample boundary (5 held + 215 released at 25 dB/s).
        let sr_nd = 11_025usize;
        let mut lvl3 = BoundedLoudnessLeveler::new(sr_nd);
        assert_eq!(lvl3.core.frame_len, 220);
        assert_eq!(lvl3.core.silence_hold_samples, 2_205);
        let _ = lvl3.push(&vec![0.04_f32; 40 * 220]);
        let warm3 = lvl3.core.applied_gain_db;
        assert!(warm3 > 5.5);

        let _ = lvl3.push(&vec![0.003_f32; 10 * 220]);
        assert!(
            (lvl3.core.applied_gain_db - warm3).abs() < 1e-12,
            "2,200 samples at 11,025 Hz (< 200 ms) must stay held"
        );
        let straddle_out = lvl3.push(&vec![0.003_f32; 220]);
        let expected_gain_start = 10.0_f64.powf(warm3 / 20.0) as f32;
        // First 5 samples of the straddling frame remain held at warm3.
        for &y in &straddle_out[..5] {
            assert!((y - 0.003_f32 * expected_gain_start).abs() < 1e-6);
        }
        // Remaining 215 samples release by exact 215 * (25 / 11025) dB.
        let expected_after_straddle = warm3 - 215.0 * (25.0 / 11_025.0);
        assert!(
            (lvl3.core.applied_gain_db - expected_after_straddle).abs() < 1e-12,
            "straddling release mismatch: got {:.9}, expected {:.9}",
            lvl3.core.applied_gain_db,
            expected_after_straddle
        );
    }

    #[test]
    fn internal_buffer_reuses_capacity_and_subframe_push_does_not_allocate() {
        let sr = 24_000usize;
        let mut lvl = BoundedLoudnessLeveler::new(sr);
        let rem_cap = lvl.remainder.capacity();
        assert!(rem_cap >= lvl.core.frame_len);

        let chunk = sine(sr, 25, 240.0, -25.0);
        for _ in 0..8 {
            let _ = lvl.push(&chunk);
            assert_eq!(lvl.remainder.capacity(), rem_cap);

            let sub = lvl.push(&[0.05; 10]);
            assert!(sub.is_empty());
            assert_eq!(sub.capacity(), 0);
            assert_eq!(lvl.remainder.capacity(), rem_cap);

            let _ = lvl.flush_chunk();
            assert_eq!(lvl.remainder.capacity(), rem_cap);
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
        assert!(
            lvl.current_gain_db() > 4.0,
            "expected positive active gain preserved across chunk flush, got {}",
            lvl.current_gain_db()
        );
        assert!(
            lvl.estimated_gain_db() > 4.0,
            "expected positive learned estimate after flush, got {}",
            lvl.estimated_gain_db()
        );

        let mut next = lvl.push(&quiet[..1920]);
        next.extend(lvl.flush_chunk());
        assert!(
            (rms_dbfs(&next) - AUDIOBOOK_TARGET_RMS_DBFS).abs() < 1.0,
            "second chunk should inherit learned gain immediately"
        );

        lvl.reset();
        assert_eq!(lvl.current_gain_db(), 0.0);
        assert_eq!(lvl.estimated_gain_db(), 0.0);
    }

    #[test]
    fn soft_limiter_caps_peaks_and_handles_non_finite_and_extreme_sr() {
        let sr = 24_000usize;
        let hot = sine(sr, 400, 200.0, -1.0);
        let mut lvl = BoundedLoudnessLeveler::new(sr);
        let mut out = lvl.push(&hot);
        out.extend(lvl.flush_chunk());
        let peak = out.iter().fold(0.0_f32, |m, &x| m.max(x.abs()));
        assert!(peak <= 0.986, "soft limiter ceiling exceeded: peak={peak}");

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
