//! Audio DSP primitives (`voice-dsp`): pitch-synchronous WSOLA/Sonic streaming time-scale
//! modification (`0.5x .. 2.5x` audiobook speed with 3-zone Content-Adaptive TSM: silence
//! compression, steady-vowel debt repayment, and transient/consonant protection), nonlinear
//! pause scaling, stateful leading/trailing silence trimming, and PCM16 LE encoding.

use std::f32::consts::PI;

use voice_contract::AUDIO_SAMPLE_RATE;

/// `-55 dBFS` linear RMS threshold (`~0.0018`) for leading/trailing silence trimming.
/// Combined with [`TRIMMER_SILENCE_PEAK_THRESH`] so only high-confidence digital silence / noise
/// floor is trimmed and quiet whispers or weak consonants are never discarded.
const TRIMMER_SILENCE_RMS_THRESH: f32 = 0.0018;
const TRIMMER_SILENCE_PEAK_THRESH: f32 = 0.0045;

/// `-52 dBFS` linear RMS threshold (`~0.0025`) + peak ceiling `0.006` for Smart Speed
/// intra-sentence silence detection so quiet/whispered speech (RMS 0.006–0.007) is never capped.
const SMART_SPEED_SILENCE_RMS_THRESH: f32 = 0.0025;
const SMART_SPEED_SILENCE_PEAK_THRESH: f32 = 0.006;

/// Minimum RMS energy jump ratio (`cur_rms > prev_rms * 2.2`) to flag an active onset transient
/// (plosives / rapid syllable onsets).
const TRANSIENT_ONSET_RATIO: f32 = 2.2;
/// Minimum RMS floor (`0.006`) for onset-jump transient detection so tiny noise-floor fluctuations
/// never trigger false transient protection.
const TRANSIENT_ONSET_MIN_RMS: f32 = 0.006;
/// High zero-crossing rate threshold at 24 kHz (`0.22` ≈ dominant energy > ~2.64 kHz) for
/// unvoiced fricatives/sibilants/plosives (`s/sh/x/q/ch/p/t/k`), scaled linearly with sample rate.
const TRANSIENT_ZCR_THRESH_24K: f32 = 0.22;

/// Maximum consecutive active frames receiving transient-consonant protection (`3 × 15 ms = 45 ms`),
/// sufficient for any plosive/fricative onset while preventing sustained high-ZCR speech from
/// permanently dragging playback rate below target.
const MAX_CONSECUTIVE_TRANSIENT_FRAMES: usize = 3;

/// Sanitize a caller-provided playback speed multiplier into `[0.5, 2.5]`, falling back to `1.0`
/// for non-finite values (`NaN`, `+Inf`, `-Inf`) so fractional step accumulators can never stall.
#[inline]
fn sanitize_speed(speed: f32) -> f32 {
    if speed.is_finite() {
        speed.clamp(0.5, 2.5)
    } else {
        1.0
    }
}

#[inline]
fn slice_rms_and_peak(samples: &[f32]) -> (f32, f32) {
    if samples.is_empty() {
        return (0.0, 0.0);
    }
    let mut sum_sq = 0.0f32;
    let mut peak = 0.0f32;
    for &x in samples {
        let ax = if x.is_finite() {
            x.abs()
        } else if x.is_infinite() {
            // `f32_to_pcm16_le` clamps ±Inf to full-scale ±1.0; never classify ±Inf as silence.
            1.0
        } else {
            continue;
        };
        sum_sq += ax * ax;
        if ax > peak {
            peak = ax;
        }
    }
    ((sum_sq / (samples.len() as f32)).sqrt(), peak)
}

#[inline]
fn is_trimmer_active(samples: &[f32]) -> bool {
    let (rms, peak) = slice_rms_and_peak(samples);
    rms >= TRIMMER_SILENCE_RMS_THRESH || peak >= TRIMMER_SILENCE_PEAK_THRESH
}

/// Returns `true` when `samples` is high-confidence low-energy silence
/// (`rms < 0.0018 && peak < 0.0045`, approximately `-55 dBFS`).
///
/// Shared single source of truth for [`StreamingSilenceTrimmer`] and downstream
/// output-side tail-silence accounting.
#[inline]
pub fn is_low_energy_silence(samples: &[f32]) -> bool {
    !is_trimmer_active(samples)
}

#[cfg(test)]
#[inline]
fn is_smart_speed_silence(samples: &[f32]) -> bool {
    let (rms, peak) = slice_rms_and_peak(samples);
    rms < SMART_SPEED_SILENCE_RMS_THRESH && peak < SMART_SPEED_SILENCE_PEAK_THRESH
}

#[inline]
fn slice_zcr(samples: &[f32]) -> f32 {
    if samples.len() < 2 {
        return 0.0;
    }
    let mut crossings = 0usize;
    for w in samples.windows(2) {
        let a = w[0];
        let b = w[1];
        if a.is_finite() && b.is_finite() && ((a >= 0.0) != (b >= 0.0)) {
            crossings += 1;
        }
    }
    crossings as f32 / (samples.len() - 1) as f32
}

#[inline]
fn apply_cosine_fade_in(samples: &mut [f32], max_fade_len: usize) {
    let n = samples.len().min(max_fade_len);
    if n == 0 {
        return;
    }
    let denom = n as f32;
    for (i, s) in samples.iter_mut().take(n).enumerate() {
        let w = 0.5 * (1.0 - (PI * (i as f32) / denom).cos());
        *s *= w;
    }
}

#[inline]
fn apply_cosine_fade_out(samples: &mut [f32], max_fade_len: usize) {
    let n = samples.len().min(max_fade_len);
    if n == 0 {
        return;
    }
    let start = samples.len() - n;
    let denom = n as f32;
    for (i, s) in samples[start..].iter_mut().enumerate() {
        let w = 0.5 * (1.0 + (PI * ((i + 1) as f32) / denom).cos());
        *s *= w;
    }
}

/// Nonlinearly compress inter-sentence pauses at higher playback rates so fast listening (`1.5x..2.5x`)
/// feels crisp and rhythmic instead of fast words separated by sluggish 1× dead air.
///
/// - `base_pause_ms == 0` -> `0`
/// - `speech_rate <= 1.0` (or non-finite) -> `base_pause_ms`
/// - `speech_rate > 1.0` -> `round(base / rate^1.35)` clamped to `[min(45, base), min(max_cap, base)]`,
///   where `max_cap = round(260 / rate^1.25).clamp(75, 260)`.
pub fn scale_pause_ms(base_pause_ms: usize, speech_rate: f32) -> usize {
    if base_pause_ms == 0 {
        return 0;
    }
    let rate = sanitize_speed(speech_rate);
    if rate <= 1.0 {
        return base_pause_ms;
    }
    let scaled = ((base_pause_ms as f32) / rate.powf(1.35)).round() as usize;
    let max_cap = ((260.0 / rate.powf(1.25)).round().clamp(75.0, 260.0) as usize).min(base_pause_ms);
    let min_floor = 45usize.min(base_pause_ms);
    scaled.clamp(min_floor, max_cap)
}

/// Find the sample index nearest to `target` within `±max_radius` that crosses zero (sign change
/// between `samples[i - 1]` and `samples[i]`) or has minimum absolute amplitude. Guarantees
/// click-free trim cuts without overlapping voiced speech (zero comb filtering / transient smear).
fn snap_to_zero_crossing(samples: &[f32], target: usize, max_radius: usize) -> usize {
    if samples.len() < 2 || max_radius == 0 {
        return target.min(samples.len());
    }
    let target = target.min(samples.len() - 1);
    let lo = target.saturating_sub(max_radius).max(1);
    let hi = target.saturating_add(max_radius).min(samples.len() - 1);
    if lo > hi {
        return target;
    }
    let mut best_zc: Option<(usize, usize)> = None;
    let mut best_abs_idx = target;
    let mut best_abs_val = if samples[target].is_finite() {
        samples[target].abs()
    } else {
        f32::INFINITY
    };
    for i in lo..=hi {
        let prev = samples[i - 1];
        let cur = samples[i];
        if prev.is_finite() && cur.is_finite()
            && ((prev <= 0.0 && cur >= 0.0) || (prev >= 0.0 && cur <= 0.0))
        {
            let pick = if cur.abs() < prev.abs()
                || (cur.abs() == prev.abs() && i.abs_diff(target) < (i - 1).abs_diff(target))
            {
                i
            } else {
                i - 1
            };
            let pick_dist = pick.abs_diff(target);
            if pick_dist <= max_radius && best_zc.is_none_or(|(best_d, _)| pick_dist < best_d) {
                best_zc = Some((pick_dist, pick));
            }
        }
        if cur.is_finite() {
            let a = cur.abs();
            if a < best_abs_val {
                best_abs_val = a;
                best_abs_idx = i;
            }
        }
    }
    best_zc.map_or(best_abs_idx, |(_, idx)| idx)
}

/// Stateful per-sentence streaming leading & trailing air trimmer (`O(N)`, `< 0.2%` CPU).
///
/// - **High-confidence silence only**: a 10 ms frame is considered silent ONLY when
///   [`is_low_energy_silence`] returns `true` (`rms < 0.0018`, ~`-55 dBFS`, AND `peak < 0.0045`),
///   preserving whispers and weak consonants.
/// - **Leading trim (bounded `45 ms` pre-roll ring, `<= 240 ms` whisper window, `1000 ms` safety cap)**:
///   buffers pre-trigger audio up to `240 ms` so short ultra-quiet utterances (`<= 240 ms`) are
///   still preserved untouched on `flush()`. Once leading silence exceeds `240 ms`, stops growing
///   and maintains a rolling `45 ms` pre-roll ring instead of dumping `240 ms` of dead air. When
///   active speech arrives, emits the zero-crossing-snapped `~45 ms` pre-roll with an `8 ms` cosine
///   fade-in so plosives and low-energy voiceless fricatives (`sh/s/f/x/q`) are never swallowed and
///   boundary clicks never occur. If leading silence hits `1000 ms` with no active onset, transitions
///   into clamped-silence mode while keeping only the rolling `45 ms` ring so broken all-silent
///   streams never stall or flood dead air.
/// - **Trailing trim (bounded `<= 180 ms` holdback, `340 ms` continuous silence ceiling)**: once
///   active, speech streams out immediately while consecutive silent frames are held in a strictly
///   bounded `180 ms` trailing buffer. On every `push()`, excess beyond `180 ms` drains promptly up
///   to `340 ms` so natural intra-sentence breaths (`<= 340 ms`) stay untouched; if continuous
///   silence exceeds `340 ms`, smoothly terminates emission with a zero-crossing-snapped `~25 ms`
///   release + `16 ms` cosine fade-out and rolls a `45 ms` pre-roll ring until speech resumes
///   (re-entering with a zero-crossing-snapped `8 ms` cosine fade-in). On `flush()` while unclamped,
///   trailing silence inside the `<= 180 ms` holdback is trimmed to a `~25 ms`
///   zero-crossing-aligned release ending with a `16 ms` cosine fade-out.
pub struct StreamingSilenceTrimmer {
    sample_rate: usize,
    frame_len: usize,
    pre_roll_len: usize,
    fade_in_len: usize,
    release_len: usize,
    fade_out_len: usize,
    zc_radius: usize,
    max_leading_buf_len: usize,
    max_leading_silence_len: usize,
    max_holdback_len: usize,
    max_continuous_silence_len: usize,
    in_buf: Vec<f32>,
    leading_buf: Vec<f32>,
    trailing_buf: Vec<f32>,
    triggered: bool,
    leading_silent_samples: usize,
    leading_trimmed: bool,
    consecutive_silence_samples: usize,
    silence_clamped: bool,
}

impl StreamingSilenceTrimmer {
    pub fn new(sample_rate: usize) -> Self {
        let sr = sample_rate.max(100);
        let frame_len = (sr / 100).max(1); // 10 ms
        let pre_roll_len = ((sr * 45) / 1000).max(frame_len); // 45 ms (protects unvoiced fricatives sh/s/f/x/q)
        let fade_in_len = ((sr * 8) / 1000).max(1); // 8 ms (leaves ~37 ms onset pre-roll at unity)
        let release_len = ((sr * 25) / 1000).max(1); // 25 ms
        let fade_out_len = ((sr * 16) / 1000).max(1); // 16 ms smooth release taper
        let zc_radius = (sr * 2) / 1000; // ±2 ms zero-crossing alignment window
        let max_leading_buf_len = ((sr * 240) / 1000).max(pre_roll_len); // 240 ms short-whisper preservation window
        let max_leading_silence_len = ((sr * 1000) / 1000).max(max_leading_buf_len); // 1000 ms broken-stream safety cap
        let max_holdback_len = ((sr * 180) / 1000).max(release_len); // 180 ms bounded trailing holdback
        let max_continuous_silence_len = ((sr * 340) / 1000).max(max_holdback_len); // 340 ms continuous dead-air ceiling
        Self {
            sample_rate: sr,
            frame_len,
            pre_roll_len,
            fade_in_len,
            release_len,
            fade_out_len,
            zc_radius,
            max_leading_buf_len,
            max_leading_silence_len,
            max_holdback_len,
            max_continuous_silence_len,
            in_buf: Vec::new(),
            leading_buf: Vec::new(),
            trailing_buf: Vec::new(),
            triggered: false,
            leading_silent_samples: 0,
            leading_trimmed: false,
            consecutive_silence_samples: 0,
            silence_clamped: false,
        }
    }

    pub fn sample_rate(&self) -> usize {
        self.sample_rate
    }

    pub fn reset(&mut self) {
        self.in_buf.clear();
        self.leading_buf.clear();
        self.trailing_buf.clear();
        self.triggered = false;
        self.leading_silent_samples = 0;
        self.leading_trimmed = false;
        self.consecutive_silence_samples = 0;
        self.silence_clamped = false;
    }

    fn drain_rolling_to_len(buf: &mut Vec<f32>, keep_len: usize) {
        if buf.len() > keep_len {
            let drop_n = buf.len() - keep_len;
            buf.drain(0..drop_n);
        }
    }

    fn drain_with_preroll(
        buf: &mut Vec<f32>,
        pre_roll_len: usize,
        fade_in_len: usize,
        zc_radius: usize,
        force_fade_in: bool,
        out: &mut Vec<f32>,
    ) {
        if buf.is_empty() {
            return;
        }
        let needs_trim = buf.len() > pre_roll_len;
        if needs_trim {
            let nominal_drop = buf.len() - pre_roll_len;
            let max_drop = buf.len().saturating_sub(fade_in_len);
            let drop_n = snap_to_zero_crossing(buf, nominal_drop, zc_radius).min(max_drop);
            buf.drain(0..drop_n);
        } else if force_fade_in {
            let max_drop = buf.len().saturating_sub(fade_in_len);
            let drop_n = snap_to_zero_crossing(buf, 0, zc_radius).min(max_drop);
            if drop_n > 0 {
                buf.drain(0..drop_n);
            }
        }
        if needs_trim || force_fade_in {
            apply_cosine_fade_in(buf, fade_in_len);
        }
        out.extend_from_slice(buf);
        buf.clear();
    }

    fn emit_faded_release(
        trailing_buf: &[f32],
        release_len: usize,
        fade_out_len: usize,
        zc_radius: usize,
        out: &mut Vec<f32>,
    ) {
        if trailing_buf.is_empty() {
            return;
        }
        let keep = if trailing_buf.len() > release_len {
            let min_len = fade_out_len.min(trailing_buf.len());
            snap_to_zero_crossing(trailing_buf, release_len, zc_radius)
                .clamp(min_len, trailing_buf.len())
        } else {
            trailing_buf.len()
        };
        let mut release = trailing_buf[..keep].to_vec();
        apply_cosine_fade_out(&mut release, fade_out_len);
        out.extend_from_slice(&release);
    }

    /// Push streaming mono `f32` samples and receive trimmed samples.
    pub fn push(&mut self, input: &[f32]) -> Vec<f32> {
        if input.is_empty() {
            return Vec::new();
        }
        self.in_buf.extend_from_slice(input);
        let mut out = Vec::new();
        let mut consumed = 0usize;

        while consumed + self.frame_len <= self.in_buf.len() {
            let frame = &self.in_buf[consumed..consumed + self.frame_len];
            consumed += self.frame_len;
            let active = !is_low_energy_silence(frame);

            if !self.triggered {
                if active {
                    self.triggered = true;
                    Self::drain_with_preroll(
                        &mut self.leading_buf,
                        self.pre_roll_len,
                        self.fade_in_len,
                        self.zc_radius,
                        self.leading_trimmed,
                        &mut out,
                    );
                    out.extend_from_slice(frame);
                } else {
                    self.leading_silent_samples =
                        self.leading_silent_samples.saturating_add(frame.len());
                    self.leading_buf.extend_from_slice(frame);
                    if self.leading_buf.len() > self.max_leading_buf_len {
                        // Past the 240 ms short-whisper window: roll a 45 ms pre-roll ring
                        // instead of dumping 240 ms of dead air.
                        self.leading_trimmed = true;
                    }
                    if self.leading_trimmed {
                        Self::drain_rolling_to_len(&mut self.leading_buf, self.pre_roll_len);
                    }
                    if self.leading_silent_samples >= self.max_leading_silence_len {
                        // Safety cap for broken all-silent streams: enter clamped-silence mode
                        // retaining only the rolling 45 ms pre-roll ring without flooding dead air.
                        self.leading_trimmed = true;
                        Self::drain_rolling_to_len(&mut self.leading_buf, self.pre_roll_len);
                        std::mem::swap(&mut self.trailing_buf, &mut self.leading_buf);
                        self.leading_buf.clear();
                        self.triggered = true;
                        self.silence_clamped = true;
                        self.consecutive_silence_samples = self.leading_silent_samples;
                    }
                }
            } else if active {
                if self.silence_clamped {
                    self.silence_clamped = false;
                    self.consecutive_silence_samples = 0;
                    Self::drain_with_preroll(
                        &mut self.trailing_buf,
                        self.pre_roll_len,
                        self.fade_in_len,
                        self.zc_radius,
                        true,
                        &mut out,
                    );
                } else {
                    self.consecutive_silence_samples = 0;
                    if !self.trailing_buf.is_empty() {
                        out.extend_from_slice(&self.trailing_buf);
                        self.trailing_buf.clear();
                    }
                }
                out.extend_from_slice(frame);
            } else {
                self.consecutive_silence_samples =
                    self.consecutive_silence_samples.saturating_add(frame.len());
                self.trailing_buf.extend_from_slice(frame);
                if self.silence_clamped {
                    Self::drain_rolling_to_len(&mut self.trailing_buf, self.pre_roll_len);
                } else if self.consecutive_silence_samples > self.max_continuous_silence_len {
                    // Exceeded continuous dead-air ceiling (340 ms): smoothly terminate emitted
                    // silence with a zero-crossing cosine fade-out, then roll a 45 ms pre-roll ring.
                    self.silence_clamped = true;
                    Self::emit_faded_release(
                        &self.trailing_buf,
                        self.release_len,
                        self.fade_out_len,
                        self.zc_radius,
                        &mut out,
                    );
                    Self::drain_rolling_to_len(&mut self.trailing_buf, self.pre_roll_len);
                } else if self.trailing_buf.len() > self.max_holdback_len {
                    let excess = self.trailing_buf.len() - self.max_holdback_len;
                    out.extend_from_slice(&self.trailing_buf[..excess]);
                    self.trailing_buf.drain(0..excess);
                }
            }
        }

        if consumed > 0 {
            self.in_buf.drain(0..consumed);
        }
        // Strictly cap total undelivered samples (`trailing_buf + in_buf`) to `max_holdback_len`
        // (180 ms) after trigger while unclamped and below the continuous silence ceiling,
        // accounting for partial `< 10 ms` residual samples. Once `consecutive_silence_samples`
        // reaches `max_continuous_silence_len`, the very next completed frame either triggers
        // clamping or ends the silence run, so avoiding pre-drain keeps clamping bit-exact across
        // arbitrary streaming chunk sizes (1-sample push == single-shot).
        if self.triggered
            && !self.silence_clamped
            && self.consecutive_silence_samples < self.max_continuous_silence_len
            && self.trailing_buf.len() + self.in_buf.len() > self.max_holdback_len
        {
            let excess = (self.trailing_buf.len() + self.in_buf.len() - self.max_holdback_len)
                .min(self.trailing_buf.len());
            if excess > 0 {
                out.extend_from_slice(&self.trailing_buf[..excess]);
                self.trailing_buf.drain(0..excess);
            }
        }
        out
    }

    /// Flush remaining buffered audio at sentence end, trimming trailing dead air inside the
    /// bounded `<= 180 ms` holdback down to a natural `~25 ms` zero-crossing-aligned release +
    /// `16 ms` cosine fade-out, and reset cleanly for the next sentence.
    pub fn flush(&mut self) -> Vec<f32> {
        let mut out = Vec::new();
        if !self.triggered {
            if !self.in_buf.is_empty() && is_trimmer_active(&self.in_buf) {
                Self::drain_with_preroll(
                    &mut self.leading_buf,
                    self.pre_roll_len,
                    self.fade_in_len,
                    self.zc_radius,
                    self.leading_trimmed,
                    &mut out,
                );
                out.extend_from_slice(&self.in_buf);
            } else if !self.leading_trimmed
                && self.leading_buf.len() + self.in_buf.len() <= self.max_leading_buf_len
            {
                // Short (<= 240 ms including partial remainder) sub-threshold clip/whisper:
                // emit untouched so quiet utterances are preserved.
                out.extend_from_slice(&self.leading_buf);
                out.extend_from_slice(&self.in_buf);
            }
            // Otherwise (> 240 ms pure sub-threshold dead air): emit empty instead of flooding.
            self.reset();
            return out;
        }

        if self.silence_clamped {
            if !self.in_buf.is_empty() && is_trimmer_active(&self.in_buf) {
                Self::drain_with_preroll(
                    &mut self.trailing_buf,
                    self.pre_roll_len,
                    self.fade_in_len,
                    self.zc_radius,
                    true,
                    &mut out,
                );
                out.extend_from_slice(&self.in_buf);
            }
            self.reset();
            return out;
        }

        if !self.in_buf.is_empty() {
            if is_trimmer_active(&self.in_buf) {
                if !self.trailing_buf.is_empty() {
                    out.extend_from_slice(&self.trailing_buf);
                }
                out.extend_from_slice(&self.in_buf);
                self.reset();
                return out;
            }
            self.trailing_buf.extend_from_slice(&self.in_buf);
        }

        if self.trailing_buf.len() > self.release_len {
            let min_len = self.fade_out_len.min(self.trailing_buf.len());
            let keep = snap_to_zero_crossing(&self.trailing_buf, self.release_len, self.zc_radius)
                .clamp(min_len, self.trailing_buf.len());
            self.trailing_buf.truncate(keep);
            apply_cosine_fade_out(&mut self.trailing_buf, self.fade_out_len);
        }
        if !self.trailing_buf.is_empty() {
            out.extend_from_slice(&self.trailing_buf);
        }

        self.reset();
        out
    }
}

/// Streaming stateful pitch-synchronous WSOLA time-scaler (`0.5x .. 2.5x`) for mono speech
/// with 3-zone Content-Adaptive TSM when `speed > 1.05`.
///
/// Key broadcast-grade properties:
/// - **50% Hann overlap (`window_len = 30 ms`, `overlap_len = 15 ms`)**: exact Constant-Overlap-Add
///   (COLA) unity gain with zero amplitude tremolo or splice clicks.
/// - **Full pitch-period search (`search_len = 15 ms`, `±7.5 ms`)**: covers deep male voices down
///   to ~65 Hz as well as bright female voices without out-of-phase cancellation.
/// - **Normalized Cross-Correlation (NCC)** with 2× coarse + fine refinement: amplitude-invariant
///   pitch locking so rising consonants/vowels never get skipped or chewed up.
/// - **3-Zone Content-Adaptive TSM + Time-Debt Accumulator (`speed > 1.05`)**:
///   1. **Silence zone**: compresses sustained intra-sentence silence (`rms < 0.0025 && peak < 0.006`
///      past a 60 ms natural breath grace period) faster than active speech and caps runaway spans
///      while scanning ahead to preserve speech onsets with zero clicks.
///   2. **Transient / Consonant zone**: protects high-ZCR fricatives/sibilants and sharp syllable
///      onsets at gentle speed (`1.0 + (speed - 1.0) * 0.25`, clamped to `<= 1.15x`) so consonants
///      stay razor-sharp up to `1.5x` and beyond.
///   3. **Steady Vowel zone**: smoothly repays bounded time debt (`±120 ms`) accumulated during
///      transient protection so long-term speech cadence accurately tracks `speed`.
/// - **Stateful chunk carry-over (`push` + `flush`)**: **ZERO samples dropped** across streaming
///   chunk boundaries or sentence tails, and deterministic chunk-invariant stepping!
pub struct SonicStreamScaler {
    sample_rate: usize,
    window_len: usize,
    overlap_len: usize,
    syn_hop: usize,
    half_search: usize,
    silence_grace_samples: usize,
    hann_fade_in: Vec<f32>,
    pending_in: Vec<f32>,
    /// Trailing `overlap_len` samples of the last placed analysis frame, waiting to be crossfaded
    /// with the next frame (or emitted directly on `flush()`).
    tail_overlap: Vec<f32>,
    /// Next nominal analysis position inside `pending_in` (fractional for exact long-term rate).
    ana_pos: f64,
    /// Consecutive input samples processed within sustained silence.
    silent_input_samples: usize,
    /// Consecutive output samples emitted within sustained silence (used for Smart Speed cap).
    silent_emitted_samples: usize,
    /// Previous analysis window RMS energy for deterministic onset-jump transient detection.
    prev_window_rms: f32,
    /// Bounded cumulative time debt (input samples): positive when transient protection slowed
    /// advance below `syn_hop * speed`, negative when silence compression saved extra time.
    time_debt_samples: f64,
    /// Maximum absolute time debt (`±120 ms` in samples) preventing overshoot or instability.
    max_debt_samples: f64,
    /// Consecutive transient-protected frames since the last non-transient frame (capped at
    /// [`MAX_CONSECUTIVE_TRANSIENT_FRAMES`] so sustained high-ZCR input cannot stall pacing).
    consecutive_transient_frames: usize,
    /// Start index in `pending_in` of the last actually placed/processed window.
    last_placed_off: usize,
    /// Exclusive end index (`best_off + window_len`) in `pending_in` of the last actually
    /// covered/verified window so NCC offsets or fast hops never leave unchecked active gaps.
    last_covered_end: usize,
    initialized: bool,
}

impl SonicStreamScaler {
    pub fn new(sample_rate: usize) -> Self {
        // 30 ms analysis window, 15 ms (50%) Hann overlap, ±7.5 ms correlation search
        let overlap_len = ((sample_rate * 15) / 1000).max(32);
        let window_len = overlap_len * 2;
        let syn_hop = overlap_len; // Exact 50% overlap (COLA)
        let half_search = ((sample_rate * 15) / 2000).max(24);
        let silence_grace_samples = ((sample_rate * 60) / 1000).max(overlap_len);
        // Strictly positive finite bound even if caller passes `sample_rate == 0`.
        let max_debt_samples = ((sample_rate as f64) * 0.12).max(window_len as f64).max(1.0); // ±120 ms
        let hann_fade_in: Vec<f32> = (0..overlap_len)
            .map(|i| 0.5 * (1.0 - (PI * (i as f32) / (overlap_len as f32)).cos()))
            .collect();
        Self {
            sample_rate,
            window_len,
            overlap_len,
            syn_hop,
            half_search,
            silence_grace_samples,
            hann_fade_in,
            pending_in: Vec::new(),
            tail_overlap: Vec::new(),
            ana_pos: 0.0,
            silent_input_samples: 0,
            silent_emitted_samples: 0,
            prev_window_rms: 0.0,
            time_debt_samples: 0.0,
            max_debt_samples,
            consecutive_transient_frames: 0,
            last_placed_off: 0,
            last_covered_end: 0,
            initialized: false,
        }
    }

    pub fn sample_rate(&self) -> usize {
        self.sample_rate
    }

    pub fn reset(&mut self) {
        self.pending_in.clear();
        self.tail_overlap.clear();
        self.ana_pos = 0.0;
        self.silent_input_samples = 0;
        self.silent_emitted_samples = 0;
        self.prev_window_rms = 0.0;
        self.time_debt_samples = 0.0;
        self.consecutive_transient_frames = 0;
        self.last_placed_off = 0;
        self.last_covered_end = 0;
        self.initialized = false;
    }

    #[inline]
    fn activity_subframe_len(&self) -> usize {
        // 5 ms sub-frame (120 samples @ 24 kHz): guarantees any 10 ms weak consonant has at least
        // one full un-diluted sub-frame inside it regardless of alignment.
        (self.sample_rate / 200).max(16)
    }

    #[inline]
    fn transient_zcr_threshold(&self) -> f32 {
        (TRANSIENT_ZCR_THRESH_24K * (24_000.0 / (self.sample_rate.max(1) as f32))).clamp(0.05, 0.45)
    }

    #[inline]
    fn is_subframe_active(&self, sub: &[f32]) -> bool {
        if sub.is_empty() {
            return false;
        }
        let (rms, peak) = slice_rms_and_peak(sub);
        if rms >= SMART_SPEED_SILENCE_RMS_THRESH || peak >= SMART_SPEED_SILENCE_PEAK_THRESH {
            return true;
        }
        sub.len() >= 8
            && rms >= TRIMMER_SILENCE_RMS_THRESH
            && slice_zcr(sub) >= self.transient_zcr_threshold()
    }

    /// Returns the offset of the first active short sub-frame inside `slice`, or `None` if all
    /// sub-frames are high-confidence silence. Used uniformly by silence classification,
    /// silence-cap gating, silence-hop lookahead, and uncovered-gap verification so weak short
    /// consonants (e.g. 10 ms `3600 Hz @ 0.005`) are never diluted and skipped.
    fn find_first_active_subframe(&self, slice: &[f32]) -> Option<usize> {
        if slice.is_empty() {
            return None;
        }
        let sub_len = self.activity_subframe_len();
        let mut pos = 0usize;
        while pos < slice.len() {
            let end = (pos + sub_len).min(slice.len());
            if self.is_subframe_active(&slice[pos..end]) {
                return Some(pos);
            }
            pos = end;
        }
        None
    }

    #[inline]
    fn has_active_subframe(&self, slice: &[f32]) -> bool {
        self.find_first_active_subframe(slice).is_some()
    }

    #[inline]
    fn transient_ana_hop(&self, speed: f32) -> f64 {
        let transient_speed = (1.0 + (speed - 1.0) * 0.25).clamp(1.0, 1.15) as f64;
        (self.syn_hop as f64) * transient_speed
    }

    #[inline]
    fn max_steady_speed(&self, speed: f32) -> f32 {
        // Acoustic ceiling with genuine debt-repayment headroom across the full [1.05, 2.5] range.
        (speed * 1.22).min(2.75).max(speed)
    }

    #[inline]
    fn max_steady_ana_hop(&self, speed: f32) -> f64 {
        (self.syn_hop as f64) * (self.max_steady_speed(speed) as f64)
    }

    #[inline]
    fn min_steady_ana_hop(&self, speed: f32) -> f64 {
        let floor = (1.0 + (speed - 1.0) * 0.65).max(1.0) as f64;
        (self.syn_hop as f64) * floor
    }

    #[inline]
    fn steady_debt_ana_hop(&self, speed: f32, normal_hop: f64) -> f64 {
        let max_steady = self.max_steady_ana_hop(speed);
        let min_steady = self.min_steady_ana_hop(speed);
        if self.time_debt_samples > 0.0 {
            let max_extra = (max_steady - normal_hop).max(0.0);
            let repay = (self.time_debt_samples * 0.35).min(max_extra);
            (normal_hop + repay).min(max_steady)
        } else if self.time_debt_samples < 0.0 {
            let max_relax = (normal_hop - min_steady).max(0.0);
            let relax = (-self.time_debt_samples * 0.15).min(max_relax);
            (normal_hop - relax).max(min_steady)
        } else {
            normal_hop
        }
    }

    #[inline]
    fn update_time_debt(&mut self, nominal_ana_hop: f64, actual_hop: f64) {
        let next = self.time_debt_samples + (nominal_ana_hop - actual_hop);
        let bound = self.max_debt_samples.max(1.0);
        self.time_debt_samples = if next.is_finite() {
            next.clamp(-bound, bound)
        } else {
            0.0
        };
    }

    #[inline]
    fn max_emitted_silence_samples(&self, speed: f32) -> usize {
        // ~98 ms at 1.5x, ~77 ms at 2.0x, ~65 ms at 2.5x.
        let cap_ms = (138.0 / speed.powf(0.85)).clamp(65.0, 115.0);
        (((self.sample_rate as f32) * cap_ms) / 1000.0)
            .round()
            .max(self.overlap_len as f32) as usize
    }

    #[inline]
    fn silence_ana_hop(&self, speed: f32) -> f64 {
        let silence_speed = (speed * 2.2).clamp(2.5, 5.5) as f64;
        (self.syn_hop as f64) * silence_speed
    }

    #[inline]
    fn push_lookahead_extra(&self, speed: f32, ana_hop: f64) -> usize {
        if speed > 1.05 {
            self.silence_ana_hop(speed)
                .max(self.max_steady_ana_hop(speed))
                .max(ana_hop)
                .ceil() as usize
        } else {
            0
        }
    }

    /// Verify every short sub-frame in `[scan_start .. scan_end)` before allowing a silence hop
    /// that spans beyond the current window. If any active audio (including weak short consonants)
    /// is found at `pos`, clamp the hop so the next analysis window lands cleanly on the onset.
    fn verified_silence_hop(&self, best_off: usize, target_hop: f64) -> f64 {
        let target_next = (self.ana_pos + target_hop).round() as usize;
        let scan_start = (best_off + self.window_len).min(self.pending_in.len());
        let scan_end = (target_next + self.window_len).min(self.pending_in.len());
        if scan_start >= scan_end {
            return target_hop;
        }
        if let Some(rel) = self.find_first_active_subframe(&self.pending_in[scan_start..scan_end]) {
            let pos = scan_start + rel;
            let desired_next = pos.saturating_sub(self.overlap_len / 2) as f64;
            let min_step = self.overlap_len as f64;
            return (desired_next - self.ana_pos).clamp(min_step, target_hop);
        }
        target_hop
    }

    /// Inspect an actual uncovered gap `[self.last_covered_end .. candidate_off)` created when an
    /// NCC shift or fast hop (`> window_len`) places the next window strictly past the previous
    /// window's exclusive end.
    ///
    /// Returns `Some(clamped_off)` if the gap contains any audio that MUST NOT be skipped:
    /// - active audio after a silent trailing edge or silent sub-frame (catches short speech
    ///   islands/tails regardless of trailing zeros),
    /// - active audio immediately preceding a silent candidate window,
    /// - a high-ZCR consonant/fricative (even weak `10 ms @ 0.005`), or
    /// - a sharp energy onset jump (`> 2.2×` with `rms >= 0.006`).
    ///
    /// Steady continuous vowels at `2.0x..2.5x` are not clamped so fast steady speech keeps its
    /// full requested speed.
    fn clamp_candidate_for_uncovered_gap(&self, candidate_off: usize) -> Option<usize> {
        if candidate_off <= self.last_covered_end || self.last_covered_end >= self.pending_in.len()
        {
            return None;
        }
        let sub_len = self.activity_subframe_len();
        let edge_start = self.last_covered_end.saturating_sub(sub_len);
        let prev_edge = &self.pending_in[edge_start..self.last_covered_end];
        let prev_edge_silent = !self.has_active_subframe(prev_edge);
        let cur_win_end = (candidate_off + self.window_len).min(self.pending_in.len());
        let cur_win_silent = !self.has_active_subframe(&self.pending_in[candidate_off..cur_win_end]);

        let zcr_thresh = self.transient_zcr_threshold();
        let (prev_edge_rms, _) = slice_rms_and_peak(prev_edge);
        let prev_edge_high_zcr = prev_edge.len() >= 8
            && prev_edge_rms >= TRIMMER_SILENCE_RMS_THRESH
            && slice_zcr(prev_edge) >= zcr_thresh;
        let mut saw_silence = prev_edge_silent;
        let mut prev_rms = prev_edge_rms;
        let mut prev_high_zcr = prev_edge_high_zcr;
        let gap_end = candidate_off.min(self.pending_in.len());
        let mut pos = self.last_covered_end;

        while pos < gap_end {
            let end = (pos + sub_len).min(gap_end);
            let sub = &self.pending_in[pos..end];
            if !self.is_subframe_active(sub) {
                saw_silence = true;
                prev_rms = slice_rms_and_peak(sub).0;
                prev_high_zcr = false;
            } else {
                let (sub_rms, _) = slice_rms_and_peak(sub);
                let is_onset = sub_rms >= TRANSIENT_ONSET_MIN_RMS
                    && sub_rms > prev_rms * TRANSIENT_ONSET_RATIO;
                let sub_high_zcr = sub.len() >= 8
                    && sub_rms >= TRIMMER_SILENCE_RMS_THRESH
                    && slice_zcr(sub) >= zcr_thresh;
                let is_new_high_zcr = sub_high_zcr && !prev_high_zcr;
                if saw_silence || cur_win_silent || is_onset || is_new_high_zcr {
                    // Place the window slightly before `pos` for clean Hann crossfade while
                    // guaranteeing strict forward progress past `last_placed_off`.
                    let min_off = self.last_placed_off.saturating_add(1);
                    let pre_roll = if saw_silence || cur_win_silent {
                        self.overlap_len / 2
                    } else {
                        sub_len / 2
                    };
                    let clamped = pos
                        .saturating_sub(pre_roll)
                        .clamp(min_off, candidate_off);
                    return Some(clamped);
                }
                prev_rms = sub_rms;
                prev_high_zcr = sub_high_zcr;
            }
            pos = end;
        }
        None
    }

    fn init_first_frame(&mut self, speed: f32, ana_hop: f64, out: &mut Vec<f32>) {
        // Emit the leading `syn_hop` directly and retain the trailing `overlap_len` for
        // seamless Hann crossfading into frame 1.
        out.extend_from_slice(&self.pending_in[..self.syn_hop]);
        self.tail_overlap.clear();
        self.tail_overlap
            .extend_from_slice(&self.pending_in[self.syn_hop..self.window_len]);

        let first_win = &self.pending_in[..self.window_len];
        let (f0_rms, _) = slice_rms_and_peak(first_win);
        self.prev_window_rms = f0_rms;
        self.last_placed_off = 0;
        self.last_covered_end = self.window_len;
        self.ana_pos = 0.0;

        let chosen_first_hop = if speed > 1.05 {
            let f0_silent = !self.has_active_subframe(first_win);
            if f0_silent {
                let hop = if ana_hop > self.window_len as f64 {
                    self.verified_silence_hop(0, ana_hop)
                } else {
                    ana_hop
                };
                self.silent_input_samples = hop.round() as usize;
                self.silent_emitted_samples = self.syn_hop;
                self.consecutive_transient_frames = 0;
                hop
            } else {
                let head = &first_win[..self.overlap_len];
                let (head_rms, _) = slice_rms_and_peak(head);
                let zcr_thresh = self.transient_zcr_threshold();
                let is_high_zcr = (f0_rms >= SMART_SPEED_SILENCE_RMS_THRESH
                    && slice_zcr(first_win) >= zcr_thresh)
                    || (head_rms >= SMART_SPEED_SILENCE_RMS_THRESH
                        && slice_zcr(head) >= zcr_thresh);
                if is_high_zcr {
                    let headroom = (self.max_steady_speed(speed) - speed).max(0.0);
                    let headroom_factor = (headroom / (0.15 * speed)).clamp(0.0, 1.0) as f64;
                    let base_tr = self.transient_ana_hop(speed);
                    self.consecutive_transient_frames = 1;
                    ana_hop - (ana_hop - base_tr) * headroom_factor
                } else {
                    self.consecutive_transient_frames = 0;
                    ana_hop
                }
            }
        } else {
            self.consecutive_transient_frames = 0;
            ana_hop
        };

        self.ana_pos = chosen_first_hop;
        if speed > 1.05 {
            self.update_time_debt(ana_hop, chosen_first_hop);
        }
        self.initialized = true;
    }

    fn process_one_frame(&mut self, speed: f32, normal_hop: f64, out: &mut Vec<f32>) {
        let old_ana_pos = self.ana_pos;
        let nominal = self.ana_pos.round() as usize;
        let search_start = nominal.saturating_sub(self.half_search);
        let search_end = (nominal + self.half_search).min(self.pending_in.len() - self.window_len);
        let mut best_off = self.find_best_match(search_start, search_end, nominal);
        let smart_speed = speed > 1.05;

        // P1-1 / P1-2 / P1-3 invariant: if NCC or a fast hop placed `best_off` strictly past
        // `last_covered_end`, verify the uncovered gap `[last_covered_end .. best_off)` and clamp
        // left whenever an onset, silence-bounded tail, or weak/strong consonant sits in the gap.
        let mut gap_clamped = false;
        if smart_speed {
            if let Some(clamped_off) = self.clamp_candidate_for_uncovered_gap(best_off) {
                best_off = clamped_off;
                self.ana_pos = clamped_off as f64;
                gap_clamped = true;
            }
        }

        let win = &self.pending_in[best_off..best_off + self.window_len];
        let (win_rms, _) = slice_rms_and_peak(win);

        if !smart_speed {
            self.silent_input_samples = 0;
            self.silent_emitted_samples = 0;
            self.time_debt_samples = 0.0;
            self.consecutive_transient_frames = 0;
            out.reserve(self.overlap_len);
            for i in 0..self.overlap_len {
                let w = self.hann_fade_in[i];
                let s = self.tail_overlap[i] * (1.0 - w) + self.pending_in[best_off + i] * w;
                out.push(s);
            }
            self.tail_overlap.copy_from_slice(
                &self.pending_in[best_off + self.overlap_len..best_off + self.window_len],
            );
            self.prev_window_rms = win_rms;
            self.last_placed_off = best_off;
            self.last_covered_end = self.last_covered_end.max(best_off + self.window_len);
            self.ana_pos += normal_hop;
            return;
        }

        // P1-3: sub-frame silence check prevents weak 10 ms consonants from being diluted across
        // the 30 ms window and skipped by the silence cap.
        let is_silent =
            !self.has_active_subframe(win) && !self.has_active_subframe(&self.tail_overlap);

        if is_silent {
            self.consecutive_transient_frames = 0;
            let max_silence = self.max_emitted_silence_samples(speed);
            if self.silent_input_samples >= self.silence_grace_samples
                && self.silent_emitted_samples + self.overlap_len > max_silence
            {
                // Consecutive silence cap reached: skip emitting redundant silence WITHOUT
                // overwriting `self.tail_overlap` so the actual last emitted frame's tail blends
                // glitch-free into resumed speech, while stepping deterministically by `overlap_len`.
                self.ana_pos += self.overlap_len as f64;
                self.silent_input_samples =
                    self.silent_input_samples.saturating_add(self.overlap_len);
                self.prev_window_rms = 0.0;
                self.last_placed_off = best_off;
                self.last_covered_end = self.last_covered_end.max(best_off + self.window_len);
                self.update_time_debt(0.0, self.overlap_len as f64);
                return;
            }

            // Crossfade silent frame normally (during 60 ms breath grace or accelerated silence ramp).
            out.reserve(self.overlap_len);
            for i in 0..self.overlap_len {
                let w = self.hann_fade_in[i];
                let s = self.tail_overlap[i] * (1.0 - w) + self.pending_in[best_off + i] * w;
                out.push(s);
            }
            self.tail_overlap.copy_from_slice(
                &self.pending_in[best_off + self.overlap_len..best_off + self.window_len],
            );
            self.silent_emitted_samples = self
                .silent_emitted_samples
                .saturating_add(self.overlap_len);

            // Verified, chunk-invariant silence hop: verify whenever accelerated OR spanning
            // past `window_len` (e.g. `speed > 2.0`), so short speech tails/onsets are never lost.
            let raw_hop = if self.silent_input_samples >= self.silence_grace_samples {
                self.silence_ana_hop(speed)
            } else {
                normal_hop
            };
            let chosen_hop = if self.silent_input_samples >= self.silence_grace_samples
                || raw_hop > self.window_len as f64
            {
                self.verified_silence_hop(best_off, raw_hop)
            } else {
                raw_hop
            };
            self.ana_pos += chosen_hop;
            self.silent_input_samples = self
                .silent_input_samples
                .saturating_add(chosen_hop.round() as usize);
            self.prev_window_rms = win_rms;
            self.last_placed_off = best_off;
            self.last_covered_end = self.last_covered_end.max(best_off + self.window_len);
            let actual_advance = (self.ana_pos - old_ana_pos).max(0.0);
            self.update_time_debt(normal_hop, actual_advance);
            return;
        }

        // Active speech window: classify as Transient / Consonant vs Steady Vowel.
        // Check both the full 30 ms window and the emitted first half (`overlap_len`) for high ZCR
        // so consonant tails transitioning into a vowel remain protected instead of being averaged out.
        let head = &win[..self.overlap_len];
        let (head_rms, _) = slice_rms_and_peak(head);
        let zcr_thresh = self.transient_zcr_threshold();
        let is_onset_jump = win_rms >= TRANSIENT_ONSET_MIN_RMS
            && win_rms > self.prev_window_rms * TRANSIENT_ONSET_RATIO;
        let is_high_zcr = (win_rms >= SMART_SPEED_SILENCE_RMS_THRESH
            && slice_zcr(win) >= zcr_thresh)
            || (head_rms >= SMART_SPEED_SILENCE_RMS_THRESH && slice_zcr(head) >= zcr_thresh);
        let is_transient = is_onset_jump || is_high_zcr;

        if self.silent_input_samples > 0 && self.time_debt_samples < 0.0 {
            // Leaving a silence gap: attenuate silence-earned negative debt so resumed consonant
            // protection and steady speech cadence stay crisp and responsive.
            self.time_debt_samples *= 0.25;
        }
        self.silent_input_samples = 0;
        self.silent_emitted_samples = 0;
        out.reserve(self.overlap_len);
        for i in 0..self.overlap_len {
            let w = self.hann_fade_in[i];
            let s = self.tail_overlap[i] * (1.0 - w) + self.pending_in[best_off + i] * w;
            out.push(s);
        }
        self.tail_overlap.copy_from_slice(
            &self.pending_in[best_off + self.overlap_len..best_off + self.window_len],
        );

        let chosen_hop = if is_transient {
            // P1-4: cap consecutive transient protection (45 ms max streak) and taper smoothly as
            // positive debt rises or repayment headroom narrows so sustained high-ZCR speech never
            // drags effective playback rate far below target.
            let streak = self.consecutive_transient_frames;
            let streak_factor = if streak < MAX_CONSECUTIVE_TRANSIENT_FRAMES {
                1.0
            } else {
                0.0
            };
            self.consecutive_transient_frames = streak.saturating_add(1);

            let headroom = (self.max_steady_speed(speed) - speed).max(0.0);
            let headroom_factor = (headroom / (0.15 * speed)).clamp(0.0, 1.0) as f64;
            let pos_debt_ratio =
                (self.time_debt_samples.max(0.0) / self.max_debt_samples.max(1.0)).clamp(0.0, 1.0);
            let debt_factor = if pos_debt_ratio < 0.25 {
                1.0
            } else {
                ((0.60 - pos_debt_ratio) / 0.35).clamp(0.0, 1.0)
            };
            let protection_scale = streak_factor * headroom_factor * debt_factor;
            if protection_scale > 0.0 {
                let base_tr = self.transient_ana_hop(speed);
                normal_hop - (normal_hop - base_tr) * protection_scale
            } else if streak > MAX_CONSECUTIVE_TRANSIENT_FRAMES || debt_factor == 0.0 {
                // Beyond a 1-frame neutral cushion past the streak cap (or at saturated debt),
                // allow bounded debt repayment so continuous high-ZCR input converges to target speed
                // without accelerating the tail of a normal 60 ms consonant.
                self.steady_debt_ana_hop(speed, normal_hop)
            } else {
                normal_hop
            }
        } else {
            self.consecutive_transient_frames = 0;
            self.steady_debt_ana_hop(speed, normal_hop)
        };

        self.ana_pos += chosen_hop;
        self.prev_window_rms = win_rms;
        self.last_placed_off = best_off;
        self.last_covered_end = self.last_covered_end.max(best_off + self.window_len);
        if self.time_debt_samples < 0.0 {
            // Gently decay negative (silence-earned) credit on active speech before applying
            // this frame's debt delta so steady cadence never drags below natural pacing.
            self.time_debt_samples *= 0.50;
        }
        let actual_advance = if gap_clamped {
            (self.ana_pos - old_ana_pos).max(0.0)
        } else {
            chosen_hop
        };
        self.update_time_debt(normal_hop, actual_advance);
    }

    /// Push a streaming PCM chunk and return time-scaled samples without losing boundary audio.
    pub fn push(&mut self, input: &[f32], speed: f32) -> Vec<f32> {
        let speed = sanitize_speed(speed);
        if (speed - 1.0).abs() < 1e-3 && self.pending_in.is_empty() && self.tail_overlap.is_empty()
        {
            return input.to_vec();
        }
        if !input.is_empty() {
            self.pending_in.extend_from_slice(input);
        }

        let ana_hop = (self.syn_hop as f64) * (speed as f64);
        let lookahead_extra = self.push_lookahead_extra(speed, ana_hop);
        let mut out = Vec::new();

        if !self.initialized {
            // Hold deterministic lookahead before initializing frame 0 so any >window_len first-hop
            // gap verification is 100% chunk-invariant.
            if self.pending_in.len() < self.window_len + lookahead_extra {
                return out;
            }
            self.init_first_frame(speed, ana_hop, &mut out);
        }

        loop {
            let nominal = self.ana_pos.round() as usize;
            let needed_end = nominal + lookahead_extra + self.half_search + self.window_len;
            if needed_end > self.pending_in.len() {
                break;
            }
            self.process_one_frame(speed, ana_hop, &mut out);
        }

        // Trim consumed prefix from `pending_in`, keeping lookbehind margin for both NCC search
        // and `last_covered_end` trailing-edge inspection (never draining past `last_covered_end`).
        let lookbehind = self.half_search.max(self.activity_subframe_len()) + 4;
        let safe_floor = (self.ana_pos.floor() as usize).min(self.last_covered_end);
        let keep_from = safe_floor.saturating_sub(lookbehind);
        if keep_from > 0 && keep_from < self.pending_in.len() {
            self.pending_in.drain(0..keep_from);
            self.ana_pos -= keep_from as f64;
            self.last_covered_end = self.last_covered_end.saturating_sub(keep_from);
            self.last_placed_off = self.last_placed_off.saturating_sub(keep_from);
        }

        out
    }

    /// Flush all remaining buffered tail audio at sentence end (zero swallowed final syllables!)
    /// and reset internal state cleanly for the next sentence.
    pub fn flush(&mut self, speed: f32) -> Vec<f32> {
        let speed = sanitize_speed(speed);
        let mut out = Vec::new();
        let ana_hop = (self.syn_hop as f64) * (speed as f64);

        if !self.initialized {
            if self.pending_in.len() < self.window_len {
                // Very short input (< 30 ms): emit untouched so nothing is lost.
                out.extend_from_slice(&self.pending_in);
                self.reset();
                return out;
            }
            self.init_first_frame(speed, ana_hop, &mut out);
        }

        // Process any final hop(s) that still fit with clamped search window
        while (self.ana_pos.round() as usize) + self.window_len <= self.pending_in.len() {
            self.process_one_frame(speed, ana_hop, &mut out);
        }

        // Emit the final `tail_overlap` + any remaining unread tail samples.
        // P1-1 / P1-2: if `ana_pos` stepped past `last_covered_end` leaving an uncovered active
        // trailing span before EOF (e.g. `2.5x` short tail with 0 or +1 trailing zeros), pull
        // `tail_start` back to cover the active tail with a clean pre-roll.
        let mut tail_start = (self.ana_pos.round() as usize).min(self.pending_in.len());
        if speed > 1.05 && self.last_covered_end < tail_start {
            if let Some(rel) =
                self.find_first_active_subframe(&self.pending_in[self.last_covered_end..tail_start])
            {
                let active_pos = self.last_covered_end + rel;
                tail_start = active_pos.saturating_sub(self.overlap_len / 2);
            }
        }
        let rem = &self.pending_in[tail_start..];
        let silence_capped = speed > 1.05
            && self.silent_input_samples >= self.silence_grace_samples
            && self.silent_emitted_samples + self.overlap_len
                > self.max_emitted_silence_samples(speed)
            && !self.has_active_subframe(rem)
            && !self.has_active_subframe(&self.tail_overlap);

        if silence_capped {
            // If the preserved last-emitted tail has a tiny residual DC/floor offset, fade it
            // smoothly to zero so EOF never introduces a step click.
            if slice_rms_and_peak(&self.tail_overlap).1 > 1e-5 {
                let mut tail = self.tail_overlap.clone();
                apply_cosine_fade_out(&mut tail, self.overlap_len);
                out.extend_from_slice(&tail);
            }
        } else if rem.len() > self.overlap_len {
            // Crossfade `tail_overlap` into the start of `rem`, then emit the rest of `rem`
            for i in 0..self.overlap_len {
                let w = self.hann_fade_in[i];
                out.push(self.tail_overlap[i] * (1.0 - w) + rem[i] * w);
            }
            out.extend_from_slice(&rem[self.overlap_len..]);
        } else if !self.tail_overlap.is_empty() {
            // Preserve the unblended prefix of `tail_overlap` before smoothly blending the short final tail
            // (eliminates the length discontinuity when `rem.len()` crosses 16 samples).
            let blend_n = rem.len();
            if blend_n >= 16 {
                let prefix_len = self.overlap_len - blend_n;
                if prefix_len > 0 {
                    out.extend_from_slice(&self.tail_overlap[..prefix_len]);
                }
                for i in 0..blend_n {
                    let w = 0.5 * (1.0 - (PI * (i as f32) / (blend_n as f32)).cos());
                    let base = self.tail_overlap[prefix_len + i];
                    out.push(base * (1.0 - w) + rem[i] * w);
                }
            } else {
                out.extend_from_slice(&self.tail_overlap);
            }
        }

        self.reset();
        out
    }

    #[inline]
    fn ncc_score(&self, cand: usize, ref_energy: f32, stride: usize) -> f32 {
        let mut dot = 0.0f32;
        let mut cand_energy = 0.0f32;
        let ref_s = &self.tail_overlap;
        let cand_s = &self.pending_in[cand..cand + self.overlap_len];
        let mut i = 0usize;
        while i < self.overlap_len {
            let r = ref_s[i];
            let c = cand_s[i];
            dot += r * c;
            cand_energy += c * c;
            i += stride;
        }
        let denom = (ref_energy * cand_energy).sqrt() + 1e-8;
        dot / denom
    }

    fn find_best_match(&self, search_start: usize, search_end: usize, nominal: usize) -> usize {
        if search_start >= search_end {
            return nominal.clamp(search_start, search_end);
        }

        // Compute decimated reference energy; if near-silence, keep nominal offset cleanly.
        let mut ref_e2 = 0.0f32;
        let mut i = 0usize;
        while i < self.overlap_len {
            let r = self.tail_overlap[i];
            ref_e2 += r * r;
            i += 2;
        }
        if ref_e2 < 1e-6 {
            return nominal.clamp(search_start, search_end);
        }

        // Coarse search (stride 2 in both lag & samples) with tiny nominal-proximity tie-breaker
        // so periodic signals lock to the in-phase peak closest to `nominal` rather than drifting
        // arbitrarily by ±7.5 ms across transient/vowel boundaries.
        let mut best_off = nominal.clamp(search_start, search_end);
        let mut best_score = f32::NEG_INFINITY;
        let mut cand = search_start;
        while cand <= search_end {
            let sc = self.ncc_score(cand, ref_e2, 2) - (cand.abs_diff(nominal) as f32) * 1e-4;
            if sc > best_score {
                best_score = sc;
                best_off = cand;
            }
            cand += 2;
        }

        // Full-resolution ±2 sample refinement around coarse peak
        let ref_e1: f32 = self.tail_overlap.iter().map(|&r| r * r).sum();
        let fine_start = best_off.saturating_sub(2).max(search_start);
        let fine_end = (best_off + 2).min(search_end);
        let mut fine_best = best_off;
        let mut fine_score = f32::NEG_INFINITY;
        for c in fine_start..=fine_end {
            let sc = self.ncc_score(c, ref_e1, 1) - (c.abs_diff(nominal) as f32) * 1e-4;
            if sc > fine_score {
                fine_score = sc;
                fine_best = c;
            }
        }
        fine_best
    }
}

/// Stateless one-shot pitch-preserving WSOLA time-scaler backed by [`SonicStreamScaler`].
pub struct SonicTimeScaler {
    sample_rate: usize,
}

impl Default for SonicTimeScaler {
    fn default() -> Self {
        Self::new(AUDIO_SAMPLE_RATE as usize)
    }
}

impl SonicTimeScaler {
    pub fn new(sample_rate: usize) -> Self {
        Self { sample_rate }
    }

    pub fn sample_rate(&self) -> usize {
        self.sample_rate
    }

    /// Time-scale mono `f32` audio by `speed` (`0.5..=2.5`, where `2.0` = 2× faster / half duration)
    /// while preserving vocal pitch and the full sentence tail.
    pub fn process(&self, input: &[f32], speed: f32) -> Vec<f32> {
        let speed = sanitize_speed(speed);
        if (speed - 1.0).abs() < 1e-3 {
            return input.to_vec();
        }
        let mut st = SonicStreamScaler::new(self.sample_rate);
        let mut out = st.push(input, speed);
        out.extend_from_slice(&st.flush(speed));
        out
    }
}

/// Convert mono `f32` samples in `[-1.0, 1.0]` to 16-bit Signed Little-Endian PCM bytes.
pub(crate) fn f32_to_pcm16_le(samples: &[f32], out_bytes: &mut [u8]) -> usize {
    let count = samples.len().min(out_bytes.len() / 2);
    for i in 0..count {
        let clamped = samples[i].clamp(-1.0, 1.0);
        let q = (clamped * i16::MAX as f32).round() as i16;
        let le = q.to_le_bytes();
        out_bytes[i * 2] = le[0];
        out_bytes[i * 2 + 1] = le[1];
    }
    count * 2
}

/// C1-smooth soft peak limiter (linear below `0.88`, `tanh` soft ceiling approaching `0.985`).
/// Preserves `±Inf -> ±0.985` saturation and maps `NaN -> 0.0`.
#[inline]
pub(crate) fn soft_limit_sample(x: f32) -> f32 {
    const KNEE: f32 = 0.88;
    const HEADROOM: f32 = 0.105; // KNEE + HEADROOM = 0.985 ceiling
    if x.is_nan() {
        return 0.0;
    }
    let ax = x.abs();
    if ax > KNEE {
        let excess = (ax - KNEE) / HEADROOM;
        x.signum() * (KNEE + HEADROOM * excess.tanh())
    } else {
        x
    }
}

/// Apply a bounded per-sentence gain (in dB, clamped to `[-6.0, +6.0]`) followed by a C1-smooth
/// soft peak limiter (linear below `0.88`, `tanh` soft ceiling approaching `0.985`) before
/// converting directly to 16-bit Signed Little-Endian PCM bytes.
///
/// When `gain_db.abs() < 1e-3`, delegates directly to [`f32_to_pcm16_le`] (bit-exact bypass).
pub fn f32_to_pcm16_le_with_gain_limit(
    samples: &[f32],
    gain_db: f32,
    out_bytes: &mut [u8],
) -> usize {
    if !gain_db.is_finite() || gain_db.abs() < 1e-3 {
        return f32_to_pcm16_le(samples, out_bytes);
    }
    let linear_gain = 10.0f32.powf(gain_db.clamp(-6.0, 6.0) / 20.0);
    let count = samples.len().min(out_bytes.len() / 2);
    for i in 0..count {
        let x = soft_limit_sample(samples[i] * linear_gain);
        let q = (x.clamp(-1.0, 1.0) * i16::MAX as f32).round() as i16;
        let le = q.to_le_bytes();
        out_bytes[i * 2] = le[0];
        out_bytes[i * 2 + 1] = le[1];
    }
    count * 2
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::TAU;

    #[test]
    fn sonic_time_scaler_adjusts_duration_without_clipping() {
        let sr = 24_000usize;
        let input: Vec<f32> = (0..sr)
            .map(|i| 0.5 * (TAU * 220.0 * i as f32 / sr as f32).sin())
            .collect();
        let scaler = SonicTimeScaler::new(sr);

        let fast = scaler.process(&input, 2.0);
        assert!(
            (fast.len() as f32 / input.len() as f32 - 0.5).abs() < 0.08,
            "2x speed length ratio off: {}",
            fast.len() as f32 / input.len() as f32
        );
        assert!(fast.iter().all(|&x| x.is_finite() && x.abs() <= 0.55));

        let slow = scaler.process(&input, 0.5);
        assert!(
            (slow.len() as f32 / input.len() as f32 - 2.0).abs() < 0.12,
            "0.5x speed length ratio off: {}",
            slow.len() as f32 / input.len() as f32
        );

        // Verify streaming push()+flush() matches one-shot process() within tiny boundary tolerance
        let mut st = SonicStreamScaler::new(sr);
        let mut streamed = Vec::new();
        for ch in input.chunks(4096) {
            streamed.extend_from_slice(&st.push(ch, 1.25));
        }
        streamed.extend_from_slice(&st.flush(1.25));
        let oneshot = scaler.process(&input, 1.25);
        assert!(
            (streamed.len() as isize - oneshot.len() as isize).abs() <= 32,
            "streamed len {} vs oneshot len {}",
            streamed.len(),
            oneshot.len()
        );
        let ratio = streamed.len() as f32 / input.len() as f32;
        assert!((ratio - 0.80).abs() < 0.04, "1.25x ratio off: {ratio}");

        // Regression test (GPT-6.3-Astra P1 #2): no length cliff when `rem.len()` crosses 16 samples
        let out_735 = scaler.process(&input[..735], 2.0);
        let out_736 = scaler.process(&input[..736], 2.0);
        assert!(
            (out_735.len() as isize - out_736.len() as isize).abs() <= 4,
            "unexpected flush length cliff: len(735)={} vs len(736)={}",
            out_735.len(),
            out_736.len()
        );
    }

    #[test]
    fn scale_pause_ms_is_monotonic_bounded_and_matches_targets() {
        assert_eq!(scale_pause_ms(0, 1.0), 0);
        assert_eq!(scale_pause_ms(0, 2.0), 0);
        assert_eq!(scale_pause_ms(180, 0.75), 180);
        assert_eq!(scale_pause_ms(180, 1.0), 180);
        assert_eq!(scale_pause_ms(180, f32::NAN), 180);

        let p125 = scale_pause_ms(180, 1.25);
        let p150 = scale_pause_ms(180, 1.50);
        let p200 = scale_pause_ms(180, 2.00);
        assert!((128..=138).contains(&p125), "1.25x 180ms={p125}");
        assert!((98..=110).contains(&p150), "1.50x 180ms={p150}");
        assert!((66..=76).contains(&p200), "2.00x 180ms={p200}");

        let p260_2x = scale_pause_ms(260, 2.0);
        assert!((96..=109).contains(&p260_2x), "2.00x 260ms={p260_2x}");

        // Tighter cap at 2.0x keeps long prosody pauses crisp.
        assert!(scale_pause_ms(500, 2.0) <= 110);
        // Very small base pauses never exceed their original duration or panic.
        assert_eq!(scale_pause_ms(20, 2.0), 20);

        // Monotonically non-increasing with speed.
        let rates = [0.5f32, 0.8, 1.0, 1.15, 1.25, 1.5, 1.75, 2.0, 2.5];
        for base in [40usize, 120, 180, 260, 400] {
            let mut prev = usize::MAX;
            for &r in &rates {
                let cur = scale_pause_ms(base, r);
                assert!(cur <= base, "base={base} rate={r} cur={cur}");
                assert!(cur <= prev, "non-monotonic base={base} rate={r}: {cur} > {prev}");
                prev = cur;
            }
        }
    }

    #[test]
    fn streaming_silence_trimmer_preserves_plosives_trims_air_and_matches_single_shot() {
        let sr = 24_000usize;
        let ms = |n: usize| (sr * n) / 1000;

        // Build: 200ms leading silence (with a soft plosive precursor 10ms before vowel)
        //      + 500ms active speech
        //      + 180ms trailing silence (within bounded holdback).
        let mut input = vec![0.0f32; ms(200)];
        let precursor_start = ms(190);
        for (i, s) in input[precursor_start..ms(200)].iter_mut().enumerate() {
            // Soft `-58 dBFS` plosive aspiration inside the 20 ms pre-roll window (below trigger).
            *s = 0.0012 * (TAU * 1800.0 * i as f32 / sr as f32).sin();
        }
        for i in 0..ms(500) {
            input.push(0.4 * (TAU * 220.0 * i as f32 / sr as f32).sin());
        }
        input.extend(std::iter::repeat_n(0.0f32, ms(180)));

        // Single-shot push + flush
        let mut oneshot_trimmer = StreamingSilenceTrimmer::new(sr);
        let mut oneshot = oneshot_trimmer.push(&input);
        oneshot.extend_from_slice(&oneshot_trimmer.flush());

        // Total margin over 500 ms speech should be ~70 ms (45 ms pre-roll + 25 ms release).
        let expected_len = ms(500 + 70);
        assert!(
            (oneshot.len() as isize - expected_len as isize).abs() <= ms(10) as isize,
            "trimmed len={} (~{:.1}ms), expected ~{} (~570ms)",
            oneshot.len(),
            oneshot.len() as f32 * 1000.0 / sr as f32,
            expected_len
        );
        assert!(oneshot.iter().all(|&x| x.is_finite()));
        // Leading edge fades in smoothly from ~0 and trailing edge fades out to ~0 (zero clicks).
        assert!(oneshot[0].abs() < 1e-4);
        assert!(oneshot.last().copied().unwrap().abs() < 1e-4);

        // Pre-roll plosive precursor (10ms before vowel -> located at 35..45ms of trimmed output,
        // well past the 8ms fade-in) must remain intact at unity gain!
        let precursor_out = &oneshot[ms(35)..ms(45)];
        let peak_precursor = precursor_out
            .iter()
            .fold(0.0f32, |acc, &x| acc.max(x.abs()));
        assert!(
            peak_precursor > 0.0011,
            "leading plosive precursor was attenuated/swallowed: peak={peak_precursor}"
        );

        // Streaming in odd chunk sizes must match single-shot bit-for-bit!
        let mut streamed_trimmer = StreamingSilenceTrimmer::new(sr);
        let mut streamed = Vec::new();
        for ch in input.chunks(137) {
            streamed.extend_from_slice(&streamed_trimmer.push(ch));
        }
        streamed.extend_from_slice(&streamed_trimmer.flush());
        assert_eq!(streamed, oneshot);

        // Empty input emits empty cleanly.
        let mut empty_st = StreamingSilenceTrimmer::new(sr);
        assert!(empty_st.push(&[]).is_empty());
        assert!(empty_st.flush().is_empty());
    }

    #[test]
    fn streaming_silence_trimmer_preserves_voiceless_fricative_onset() {
        let sr = 24_000usize;
        let ms = |n: usize| (sr * n) / 1000;

        // 165 ms pure silence + 35 ms soft voiceless fricative (`sh` onset below trigger, -58 dBFS)
        // + 300 ms voiced vowel + 100 ms trailing silence.
        let mut input = vec![0.0f32; ms(200)];
        for (i, s) in input[ms(165)..ms(200)].iter_mut().enumerate() {
            *s = 0.0012 * (TAU * 4500.0 * i as f32 / sr as f32).sin();
        }
        for i in 0..ms(300) {
            input.push(0.35 * (TAU * 220.0 * i as f32 / sr as f32).sin());
        }
        input.extend(std::iter::repeat_n(0.0f32, ms(100)));

        let mut trimmer = StreamingSilenceTrimmer::new(sr);
        let mut out = trimmer.push(&input);
        out.extend_from_slice(&trimmer.flush());

        // With 45 ms pre-roll, the 35 ms fricative lands at ~10..45 ms (entirely past the 8 ms
        // fade-in) and must survive at full amplitude instead of being truncated by a 20 ms pre-roll.
        let early_fricative = &out[ms(12)..ms(22)];
        let early_peak = early_fricative
            .iter()
            .fold(0.0f32, |acc, &x| acc.max(x.abs()));
        assert!(
            early_peak > 0.0011,
            "early voiceless fricative onset was clipped: early_peak={early_peak}"
        );
    }

    #[test]
    fn quiet_speech_and_weak_consonants_are_preserved_by_trimmer_and_smart_speed() {
        let sr = 24_000usize;
        let ms = |n: usize| (sr * n) / 1000;

        // 1. P1-1 exact repro: 60ms zero + 100ms 200Hz sine at peak 0.006 (RMS 0.004243).
        let mut quiet_utterance = vec![0.0f32; ms(60)];
        for i in 0..ms(100) {
            quiet_utterance.push(0.006 * (TAU * 200.0 * i as f32 / sr as f32).sin());
        }
        let mut tr = StreamingSilenceTrimmer::new(sr);
        let mut out = tr.push(&quiet_utterance);
        out.extend_from_slice(&tr.flush());
        let (rms, peak) = slice_rms_and_peak(&out);
        assert!(
            peak >= 0.0055 && rms >= 0.003,
            "quiet speech was dropped/attenuated: len={} rms={rms} peak={peak}",
            out.len()
        );
        // 20ms pre-roll + 100ms speech = 120ms preserved (NOT dropped to 40ms zeros!).
        assert!(
            out.len() >= ms(110),
            "quiet speech truncated too short: {} samples",
            out.len()
        );

        // 2. Ultra-quiet sub-threshold whisper (< 240ms) is conservatively bypassed untouched on flush.
        let mut whisper = vec![0.0f32; ms(40)];
        for i in 0..ms(120) {
            whisper.push(0.001 * (TAU * 250.0 * i as f32 / sr as f32).sin());
        }
        let mut tr_w = StreamingSilenceTrimmer::new(sr);
        let mut out_w = tr_w.push(&whisper);
        out_w.extend_from_slice(&tr_w.flush());
        assert_eq!(out_w, whisper);

        // 3. Weak trailing consonant (peak 0.005) after speech + 120ms digital silence is preserved.
        let mut weak_tail = Vec::new();
        for i in 0..ms(200) {
            weak_tail.push(0.35 * (TAU * 220.0 * i as f32 / sr as f32).sin());
        }
        for i in 0..ms(40) {
            weak_tail.push(0.005 * (TAU * 2400.0 * i as f32 / sr as f32).sin());
        }
        weak_tail.extend(std::iter::repeat_n(0.0f32, ms(120)));
        let mut tr_c = StreamingSilenceTrimmer::new(sr);
        let mut out_c = tr_c.push(&weak_tail);
        out_c.extend_from_slice(&tr_c.flush());
        let tail_cons_region = &out_c[ms(200)..ms(240)];
        assert!(
            slice_rms_and_peak(tail_cons_region).1 >= 0.0045,
            "weak trailing consonant was trimmed"
        );
        assert!(
            out_c.len() <= ms(275),
            "trailing silence after weak consonant was not trimmed: {} samples",
            out_c.len()
        );

        // 4. Smart Speed at 2.0x MUST NOT cap sustained quiet speech (RMS ~0.0065, peak ~0.0092).
        let quiet_long: Vec<f32> = (0..ms(1200))
            .map(|i| 0.0092 * (TAU * 210.0 * i as f32 / sr as f32).sin())
            .collect();
        let mut sc = SonicStreamScaler::new(sr);
        let mut out_q = sc.push(&quiet_long, 2.0);
        out_q.extend_from_slice(&sc.flush(2.0));
        let ratio = out_q.len() as f32 / quiet_long.len() as f32;
        assert!(
            (ratio - 0.50).abs() < 0.06,
            "Smart Speed mistakenly capped quiet speech: ratio={ratio}"
        );
    }

    #[test]
    fn streaming_silence_trimmer_bounds_leading_wait_and_trailing_holdback() {
        let sr = 24_000usize;
        let ms = |n: usize| (sr * n) / 1000;

        // 1. Leading dead air past 240 ms rolls a 45 ms pre-roll ring instead of dumping 240 ms.
        let mut tr_lead = StreamingSilenceTrimmer::new(sr);
        let c1 = tr_lead.push(&vec![0.0f32; ms(160)]);
        let c2 = tr_lead.push(&vec![0.0f32; ms(160)]);
        assert!(c1.is_empty());
        assert!(c2.is_empty(), "leading dead air should stay rolled in 45 ms ring");
        assert!(tr_lead.leading_trimmed);
        assert_eq!(tr_lead.leading_buf.len(), ms(45));
        let active: Vec<f32> = (0..ms(200))
            .map(|i| 0.3 * (TAU * 220.0 * i as f32 / sr as f32).sin())
            .collect();
        let onset = tr_lead.push(&active);
        assert_eq!(onset.len(), ms(45 + 200));

        // 2. After active speech, pushing consecutive 160 ms quiet chunks drains excess beyond the
        //    180 ms holdback until the 340 ms continuous silence ceiling clamps emission cleanly.
        let mut tr = StreamingSilenceTrimmer::new(sr);
        assert_eq!(tr.push(&active).len(), ms(200));

        let q1 = tr.push(&vec![0.0f32; ms(160)]); // 160 ms <= 180 ms holdback
        let q2 = tr.push(&vec![0.0f32; ms(160)]); // 320 ms <= 340 ms -> emits 140 ms immediately
        let q3 = tr.push(&vec![0.0f32; ms(160)]); // 20 ms drains to 340 ms ceiling + 25 ms faded release = 45 ms
        let q4 = tr.push(&vec![0.0f32; ms(160)]); // clamped -> emits nothing
        assert!(q1.is_empty());
        assert_eq!(q2.len(), ms(140), "chunk 2 should drain excess over 180ms holdback");
        assert_eq!(q3.len(), ms(45), "chunk 3 should drain 20ms to ceiling then clamp with 25ms release");
        assert!(q4.is_empty(), "clamped silence must emit nothing further");

        // 3. N2 strict 180ms (4320 samples) total undelivered holdback including `in_buf` residue!
        for silent_len in [4321usize, 4559usize] {
            let mut tr_n2 = StreamingSilenceTrimmer::new(sr);
            let pushed_active = tr_n2.push(&active);
            assert_eq!(pushed_active.len(), active.len());
            let emitted_silent = tr_n2.push(&vec![0.0f32; silent_len]);
            let undelivered = silent_len - emitted_silent.len();
            assert!(
                undelivered <= ms(180),
                "total undelivered ({undelivered}) exceeded 180ms (4320) for silent_len={silent_len}"
            );
            assert_eq!(undelivered, ms(180));
        }
    }

    #[test]
    fn streaming_silence_trimmer_rolls_long_leading_dead_air_and_fades_preroll() {
        let sr = 24_000usize;
        let ms = |n: usize| (sr * n) / 1000;

        for lead_ms in [350usize, 800usize] {
            let mut input = Vec::with_capacity(ms(lead_ms + 200));
            // Use a non-zero sub-threshold hum (-58 dBFS) so fade-in and ZC snap are verified.
            for i in 0..ms(lead_ms) {
                input.push(0.0012 * (TAU * 180.0 * i as f32 / sr as f32 + 0.9).sin());
            }
            for i in 0..ms(200) {
                input.push(0.35 * (TAU * 220.0 * i as f32 / sr as f32).sin());
            }

            let mut oneshot_tr = StreamingSilenceTrimmer::new(sr);
            let mut oneshot = oneshot_tr.push(&input);
            oneshot.extend_from_slice(&oneshot_tr.flush());

            let expected = ms(45 + 200);
            assert!(
                oneshot.len().abs_diff(expected) <= ms(3),
                "lead_ms={lead_ms}: len={} expected ~{expected}",
                oneshot.len()
            );
            assert!(
                oneshot[0].abs() < 1e-4,
                "lead_ms={lead_ms}: missing cosine fade-in at sample 0: {}",
                oneshot[0]
            );
            // Mid-preroll (after 8 ms fade-in) retains sub-threshold onset floor at unity.
            let pre_mid = &oneshot[ms(15)..ms(35)];
            assert!(slice_rms_and_peak(pre_mid).1 > 0.0010);

            // Streamed chunks match single-shot bit-for-bit.
            let mut stream_tr = StreamingSilenceTrimmer::new(sr);
            let mut streamed = Vec::new();
            for ch in input.chunks(193) {
                streamed.extend_from_slice(&stream_tr.push(ch));
            }
            streamed.extend_from_slice(&stream_tr.flush());
            assert_eq!(streamed, oneshot);
        }

        // Exact 240 ms short quiet whisper is still preserved untouched on flush().
        let mut whisper_240 = Vec::with_capacity(ms(240));
        for i in 0..ms(240) {
            whisper_240.push(0.001 * (TAU * 250.0 * i as f32 / sr as f32).sin());
        }
        let mut tr_w = StreamingSilenceTrimmer::new(sr);
        let mut out_w = tr_w.push(&whisper_240);
        out_w.extend_from_slice(&tr_w.flush());
        assert_eq!(out_w, whisper_240);

        // Pure > 240 ms sub-threshold dead air (e.g. 350 ms) emits empty on flush().
        let dead_350 = vec![0.0005f32; ms(350)];
        let mut tr_d = StreamingSilenceTrimmer::new(sr);
        let mut out_d = tr_d.push(&dead_350);
        out_d.extend_from_slice(&tr_d.flush());
        assert!(out_d.is_empty(), "350 ms dead air should emit empty, got {}", out_d.len());

        // Broken > 1000 ms all-silent chunk (1500 ms) never floods dead air.
        let dead_1500 = vec![0.0f32; ms(1500)];
        let mut tr_broken = StreamingSilenceTrimmer::new(sr);
        let mut out_broken = tr_broken.push(&dead_1500);
        out_broken.extend_from_slice(&tr_broken.flush());
        assert!(out_broken.is_empty(), "broken 1500 ms silence leaked {} samples", out_broken.len());
    }

    #[test]
    fn streaming_silence_trimmer_preserves_natural_breath_and_clamps_runaway_silence() {
        let sr = 24_000usize;
        let ms = |n: usize| (sr * n) / 1000;
        let tone = |len_ms: usize, freq: f32| -> Vec<f32> {
            (0..ms(len_ms))
                .map(|i| 0.35 * (TAU * freq * i as f32 / sr as f32).sin())
                .collect()
        };

        // 1. Natural 220 ms intra-sentence breath is preserved 100% untouched.
        let mut natural = tone(200, 220.0);
        natural.extend(std::iter::repeat_n(0.0f32, ms(220)));
        natural.extend_from_slice(&tone(200, 260.0));
        let mut tr_nat = StreamingSilenceTrimmer::new(sr);
        let mut out_nat = tr_nat.push(&natural);
        out_nat.extend_from_slice(&tr_nat.flush());
        assert_eq!(out_nat, natural, "220 ms natural breath must remain untouched");

        // 2. Runaway 700 ms intra-sentence silence hole is clamped cleanly with ZC cosine fade-out
        //    and fade-in (no step click, smooth re-entry).
        let mut hole = tone(200, 220.0);
        for i in 0..ms(700) {
            hole.push(0.0012 * (TAU * 170.0 * i as f32 / sr as f32 + 0.5).sin());
        }
        hole.extend_from_slice(&tone(200, 260.0));

        let mut tr_hole = StreamingSilenceTrimmer::new(sr);
        let mut out_hole = tr_hole.push(&hole);
        out_hole.extend_from_slice(&tr_hole.flush());

        // Expect ~200 (speech1) + ~185 (160ms drain + ~25ms faded release) + ~45 (faded pre-roll)
        //      + ~200 (speech2) = ~630 ms (far shorter than raw 1100 ms!).
        let expected_hole = ms(200 + 185 + 45 + 200);
        assert!(
            out_hole.len().abs_diff(expected_hole) <= ms(10),
            "hole out len={} (~{:.1}ms), expected ~{expected_hole} (~630ms)",
            out_hole.len(),
            out_hole.len() as f32 * 1000.0 / sr as f32
        );
        // Verify adjacent sample step inside the clamped gap stays tiny (zero click).
        let gap_slice = &out_hole[ms(205)..ms(425)];
        let max_gap_step = gap_slice
            .windows(2)
            .map(|w| (w[1] - w[0]).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_gap_step < 0.0005,
            "step click detected in clamped intra-sentence gap: max_gap_step={max_gap_step}"
        );
        // Verify exact fade-out -> zero -> fade-in seam exists inside the gap.
        let min_gap_amp = gap_slice
            .iter()
            .fold(f32::INFINITY, |acc, &x| acc.min(x.abs()));
        assert!(min_gap_amp < 1e-4, "missing zero-tapered clamp seam: min_gap_amp={min_gap_amp}");

        // Streamed chunking matches single-shot bit-for-bit on complete-frame boundaries.
        let mut tr_hole_stream = StreamingSilenceTrimmer::new(sr);
        let mut out_hole_stream = Vec::new();
        for ch in hole.chunks(ms(40)) {
            out_hole_stream.extend_from_slice(&tr_hole_stream.push(ch));
        }
        out_hole_stream.extend_from_slice(&tr_hole_stream.flush());
        assert_eq!(out_hole_stream, out_hole);

        // 3. Runaway 800 ms trailing silence is capped cleanly (both single-shot and odd streaming).
        let mut tail_800 = tone(200, 220.0);
        for i in 0..ms(800) {
            tail_800.push(0.0012 * (TAU * 170.0 * i as f32 / sr as f32 + 0.8).sin());
        }
        let mut tr_tail = StreamingSilenceTrimmer::new(sr);
        let mut out_tail = tr_tail.push(&tail_800);
        out_tail.extend_from_slice(&tr_tail.flush());

        let mut tr_tail_stream = StreamingSilenceTrimmer::new(sr);
        let mut out_tail_stream = Vec::new();
        for ch in tail_800.chunks(193) {
            out_tail_stream.extend_from_slice(&tr_tail_stream.push(ch));
        }
        out_tail_stream.extend_from_slice(&tr_tail_stream.flush());

        // Single-shot: ~200 ms speech + ~185 ms clamped tail (160 ms holdback drain + ~25 ms release).
        let expected_tail = ms(200 + 185);
        assert!(
            out_tail.len().abs_diff(expected_tail) <= ms(5),
            "tail_800 single-shot len={} expected ~{expected_tail}",
            out_tail.len()
        );
        // Odd chunk streaming drains at most < 1 frame (10 ms) earlier due to the strict 180 ms holdback cap.
        assert!(
            out_tail_stream.len().abs_diff(expected_tail) <= ms(15),
            "tail_800 streamed len={} expected ~{expected_tail}",
            out_tail_stream.len()
        );
        assert!(
            out_tail.last().copied().unwrap().abs() < 1e-4,
            "runaway tail missing fade-out at EOF"
        );
        assert!(
            out_tail_stream.last().copied().unwrap().abs() < 1e-4,
            "streamed runaway tail missing fade-out at EOF"
        );
    }

    #[test]
    fn smart_speed_compresses_intra_sentence_silence_more_than_linear_while_preserving_speech() {
        let sr = 24_000usize;
        let ms = |n: usize| (sr * n) / 1000;

        // Synthetic `[speech 500ms | silence 600ms | speech 500ms]`.
        let mut input = Vec::with_capacity(ms(1600));
        for i in 0..ms(500) {
            input.push(0.45 * (TAU * 210.0 * i as f32 / sr as f32).sin());
        }
        input.extend(std::iter::repeat_n(0.0f32, ms(600)));
        for i in 0..ms(500) {
            input.push(0.45 * (TAU * 260.0 * i as f32 / sr as f32).sin());
        }

        // 1.0x must remain bit-exact passthrough.
        let mut st1 = SonicStreamScaler::new(sr);
        let mut out1 = st1.push(&input, 1.0);
        out1.extend_from_slice(&st1.flush(1.0));
        assert_eq!(out1, input);

        // 2.0x Smart Speed: speech ~250ms + compressed silence (<= 110ms vs linear 300ms) + speech ~250ms.
        let mut st2 = SonicStreamScaler::new(sr);
        let mut out2 = Vec::new();
        for ch in input.chunks(2048) {
            out2.extend_from_slice(&st2.push(ch, 2.0));
        }
        out2.extend_from_slice(&st2.flush(2.0));
        assert!(out2.iter().all(|&x| x.is_finite() && x.abs() <= 0.55));

        // Measure speech1, silence gap, and speech2 durations in 10ms energy frames.
        let frame_len = ms(10);
        let active_flags: Vec<bool> = out2
            .chunks(frame_len)
            .map(|c| !is_smart_speed_silence(c))
            .collect();
        let first_active = active_flags.iter().position(|&a| a).expect("speech 1");
        let speech1_end = active_flags[first_active..]
            .iter()
            .position(|&a| !a)
            .map(|p| first_active + p)
            .expect("silence gap");
        let speech2_start = active_flags[speech1_end..]
            .iter()
            .position(|&a| a)
            .map(|p| speech1_end + p)
            .expect("speech 2");
        let speech2_end = active_flags
            .iter()
            .rposition(|&a| a)
            .map(|p| p + 1)
            .expect("speech 2 end");

        let speech1_ms = (speech1_end - first_active) * 10;
        let gap_ms = (speech2_start - speech1_end) * 10;
        let speech2_ms = (speech2_end - speech2_start) * 10;

        assert!(
            gap_ms <= 110,
            "Smart Speed 2.0x failed to compress 600ms silence <= 110ms: gap={gap_ms}ms (linear=300ms)"
        );
        assert!(
            (210..=290).contains(&speech1_ms),
            "speech1 duration distorted at 2.0x: {speech1_ms}ms"
        );
        assert!(
            (210..=290).contains(&speech2_ms),
            "speech2 duration distorted at 2.0x: {speech2_ms}ms"
        );

        // P2-1 multi-chunk invariance: 1 chunk vs 3060-sample chunks vs 480-sample chunks
        // MUST produce bit-identical Smart Speed output!
        let run_chunked = |chunk_size: usize| {
            let mut st = SonicStreamScaler::new(sr);
            let mut buf = Vec::new();
            for ch in input.chunks(chunk_size) {
                buf.extend_from_slice(&st.push(ch, 2.0));
            }
            buf.extend_from_slice(&st.flush(2.0));
            buf
        };
        let one_shot = run_chunked(input.len());
        let chunk_3060 = run_chunked(3060);
        let chunk_480 = run_chunked(480);
        assert_eq!(one_shot, chunk_3060, "Smart Speed drifted on 3060-sample chunks");
        assert_eq!(one_shot, chunk_480, "Smart Speed drifted on 480-sample chunks");
    }

    #[test]
    fn non_finite_speed_guards_prevent_infinite_loop_and_nan_output() {
        let sr = 24_000usize;
        let scaler = SonicTimeScaler::new(sr);
        let tone_900: Vec<f32> = (0..900)
            .map(|i| 0.3 * (TAU * 220.0 * i as f32 / sr as f32).sin())
            .collect();

        for bad_speed in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            // 720 samples and 900 samples one-shot
            let out_720 = scaler.process(&tone_900[..720], bad_speed);
            let out_900 = scaler.process(&tone_900, bad_speed);
            assert_eq!(out_720, &tone_900[..720]);
            assert_eq!(out_900, tone_900);

            // Mid-stream switch from valid speed -> non-finite speed -> flush
            let mut st = SonicStreamScaler::new(sr);
            let mut streamed = st.push(&tone_900, 1.5);
            streamed.extend_from_slice(&st.push(&tone_900, bad_speed));
            streamed.extend_from_slice(&st.flush(bad_speed));
            assert!(!streamed.is_empty());
            assert!(streamed.iter().all(|x| x.is_finite()));

            // scale_pause_ms with non-finite speeds returns base untouched.
            assert_eq!(scale_pause_ms(180, bad_speed), 180);
        }
    }

    #[test]
    fn smart_speed_preserves_last_emitted_tail_overlap_across_silence_cap_skips() {
        let sr = 24_000usize;
        let ms = |n: usize| (sr * n) / 1000;

        // Speech -> 500ms sub-threshold ramp with DC shift (+0.001 -> -0.002) -> sudden speech resumption.
        // Preserving the last actually-emitted `tail_overlap` ensures zero step click at the
        // skip seam when Hann crossfading into resumed speech.
        let mut input = Vec::new();
        for i in 0..ms(120) {
            input.push(0.3 * (TAU * 220.0 * i as f32 / sr as f32).sin());
        }
        let silence_n = ms(500);
        for i in 0..silence_n {
            let t = i as f32 / silence_n as f32;
            // Stays strictly below SMART_SPEED_SILENCE_RMS_THRESH (0.0025) and PEAK (0.006),
            // shifting DC from +0.0018 down to -0.0020 across the skipped span.
            input.push(0.0018 - 0.0038 * t);
        }
        // Resume with a smooth low-frequency onset starting from 0.0 so any discontinuous step
        // from overwriting `tail_overlap` shows up immediately in adjacent sample delta.
        for i in 0..ms(120) {
            let env = (i as f32 / ms(15) as f32).min(1.0);
            input.push(env * 0.25 * (TAU * 180.0 * i as f32 / sr as f32).sin());
        }

        let mut st = SonicStreamScaler::new(sr);
        let mut out = st.push(&input, 2.0);
        out.extend_from_slice(&st.flush(2.0));
        assert!(out.iter().all(|x| x.is_finite()));

        // Measure the exact silent-gap + resumption crossfade seam (skipping speech1 zero-crossings).
        let frame_len = ms(10);
        let active_flags: Vec<bool> = out
            .chunks(frame_len)
            .map(|c| !is_smart_speed_silence(c))
            .collect();
        let first_active = active_flags.iter().position(|&a| a).expect("speech 1");
        let silence_start_frame = active_flags[first_active..]
            .iter()
            .position(|&a| !a)
            .map(|p| first_active + p)
            .expect("silence start");
        let resume_frame = active_flags[silence_start_frame..]
            .iter()
            .position(|&a| a)
            .map(|p| silence_start_frame + p)
            .expect("speech resume");

        // Inspect from `silence_start_frame` through the first 3 ms of the resumed frame.
        // Without preserving `tail_overlap`, overwriting it across the 500ms DC shift (+0.0018 -> -0.0020)
        // creates a ~0.003+ step click right at the resumption boundary; with preservation, adjacent
        // sample delta across the entire silence-to-resume seam stays tiny (< 0.0006).
        let seam_start = silence_start_frame * frame_len;
        let seam_end = (resume_frame * frame_len + ms(3)).min(out.len());
        let max_seam_delta = out[seam_start..seam_end]
            .windows(2)
            .map(|w| (w[1] - w[0]).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_seam_delta < 0.0006,
            "detected step glitch across Smart Speed silence-cap seam: max_seam_delta={max_seam_delta}"
        );
    }

    #[test]
    fn smart_speed_never_jumps_over_short_trailing_speech_or_onset_and_stays_chunk_invariant() {
        let sr = 24_000usize;
        let ms = |n: usize| (sr * n) / 1000;

        // 1. N1 exact Astra repro at 24 kHz, 2.0x:
        //    10ms 200Hz sine (peak 0.2) + 110ms zero + 30ms 200Hz sine (peak 0.0092 and peak 0.3).
        for tail_peak in [0.0092f32, 0.3f32] {
            let mut input = Vec::with_capacity(ms(150));
            for i in 0..ms(10) {
                input.push(0.2 * (TAU * 200.0 * i as f32 / sr as f32).sin());
            }
            input.extend(std::iter::repeat_n(0.0f32, ms(110)));
            for i in 0..ms(30) {
                input.push(tail_peak * (TAU * 200.0 * i as f32 / sr as f32).sin());
            }

            let run = |chunk_size: usize| {
                let mut st = SonicStreamScaler::new(sr);
                let mut out = Vec::new();
                for ch in input.chunks(chunk_size) {
                    out.extend_from_slice(&st.push(ch, 2.0));
                }
                out.extend_from_slice(&st.flush(2.0));
                out
            };
            let oneshot = run(input.len());
            let chunk_3060 = run(3060);
            let chunk_480 = run(480);
            assert_eq!(
                oneshot, chunk_3060,
                "N1 repro drifted on 3060-sample chunks (tail_peak={tail_peak})"
            );
            assert_eq!(
                oneshot, chunk_480,
                "N1 repro drifted on 480-sample chunks (tail_peak={tail_peak})"
            );

            // Tail energy in the second half of output MUST clearly preserve the 30 ms sine!
            let tail_slice = &oneshot[oneshot.len() / 2..];
            let (tail_rms, tail_obs_peak) = slice_rms_and_peak(tail_slice);
            assert!(
                tail_obs_peak >= tail_peak * 0.75 && tail_rms > tail_peak * 0.25,
                "Smart Speed jumped over 30ms tail (tail_peak={tail_peak}): obs_peak={tail_obs_peak}, rms={tail_rms}, out_len={}",
                oneshot.len()
            );
        }

        // 2. Short 15 ms onset right after 200 ms silence at 2.0x must be preserved & chunk-invariant.
        let mut onset_case = Vec::new();
        for i in 0..ms(100) {
            onset_case.push(0.35 * (TAU * 220.0 * i as f32 / sr as f32).sin());
        }
        onset_case.extend(std::iter::repeat_n(0.0f32, ms(200)));
        for i in 0..ms(15) {
            onset_case.push(0.28 * (TAU * 440.0 * i as f32 / sr as f32).sin());
        }
        onset_case.extend(std::iter::repeat_n(0.0f32, ms(80)));

        let run_onset = |chunk_size: usize| {
            let mut st = SonicStreamScaler::new(sr);
            let mut out = Vec::new();
            for ch in onset_case.chunks(chunk_size) {
                out.extend_from_slice(&st.push(ch, 2.0));
            }
            out.extend_from_slice(&st.flush(2.0));
            out
        };
        let oneshot = run_onset(onset_case.len());
        assert_eq!(oneshot, run_onset(3060));
        assert_eq!(oneshot, run_onset(480));
        // Skip first 55 ms (speech1) and confirm the 15 ms onset burst survived intact!
        let after_speech1 = &oneshot[ms(60).min(oneshot.len())..];
        let onset_peak = slice_rms_and_peak(after_speech1).1;
        assert!(
            onset_peak >= 0.20,
            "Smart Speed skipped 15ms onset after 200ms silence: onset_peak={onset_peak}"
        );
    }

    #[test]
    fn adaptive_3zone_tsm_preserves_transients_tracks_speech_pacing_and_is_chunk_invariant() {
        let sr = 24_000usize;
        let ms = |n: usize| (sr * n) / 1000;

        // Build 3-zone synthetic speech (total 1030 ms: 680 ms active speech + 350 ms silence):
        //   [60ms high-ZCR fricative/plosive transient (3.6 kHz, amp 0.28)
        //  | 280ms steady 220 Hz vowel (amp 0.40)
        //  | 350ms silence
        //  | 60ms high-ZCR fricative/plosive transient (3.6 kHz, amp 0.28)
        //  | 280ms steady 220 Hz vowel (amp 0.40)]
        let mut input = Vec::with_capacity(ms(1030));
        let append_transient = |buf: &mut Vec<f32>| {
            let n = ms(60);
            for i in 0..n {
                // Smooth 3 ms attack/release envelope so adjacent sample delta reflects real audio.
                let env_in = (i as f32 / ms(3) as f32).min(1.0);
                let env_out = ((n - 1 - i) as f32 / ms(3) as f32).min(1.0);
                let env = env_in.min(env_out);
                buf.push(env * 0.28 * (TAU * 3600.0 * i as f32 / sr as f32).sin());
            }
        };
        let append_vowel = |buf: &mut Vec<f32>, freq: f32| {
            let n = ms(280);
            for i in 0..n {
                let env_in = (i as f32 / ms(5) as f32).min(1.0);
                let env_out = ((n - 1 - i) as f32 / ms(5) as f32).min(1.0);
                let env = env_in.min(env_out);
                buf.push(env * 0.40 * (TAU * freq * i as f32 / sr as f32).sin());
            }
        };

        append_transient(&mut input);
        append_vowel(&mut input, 220.0);
        input.extend(std::iter::repeat_n(0.0f32, ms(350)));
        append_transient(&mut input);
        append_vowel(&mut input, 240.0);

        let frame_len = ms(10);
        let classify_frames = |samples: &[f32]| -> (usize, usize, usize) {
            let mut transient_frames = 0usize;
            let mut vowel_frames = 0usize;
            let mut silent_frames = 0usize;
            for ch in samples.chunks_exact(frame_len) {
                let (rms, peak) = slice_rms_and_peak(ch);
                if rms < SMART_SPEED_SILENCE_RMS_THRESH && peak < SMART_SPEED_SILENCE_PEAK_THRESH {
                    silent_frames += 1;
                } else if slice_zcr(ch) >= TRANSIENT_ZCR_THRESH_24K {
                    transient_frames += 1;
                } else {
                    vowel_frames += 1;
                }
            }
            (transient_frames, vowel_frames, silent_frames)
        };

        let (in_tr, in_vw, in_si) = classify_frames(&input);
        let in_speech_ms = (in_tr + in_vw) * 10;
        assert!(in_tr >= 10 && in_vw >= 52 && in_si >= 33);

        for &speed in &[1.25f32, 1.50f32] {
            let run = |chunk_size: usize| {
                let mut st = SonicStreamScaler::new(sr);
                let mut out = Vec::new();
                for ch in input.chunks(chunk_size) {
                    out.extend_from_slice(&st.push(ch, speed));
                }
                out.extend_from_slice(&st.flush(speed));
                out
            };

            let oneshot = run(input.len());
            let chunk_3060 = run(3060);
            let chunk_480 = run(480);

            // 1. Chunk invariance: bit-identical across arbitrary chunk sizes.
            assert_eq!(
                oneshot, chunk_3060,
                "3-zone TSM drifted on 3060-sample chunks at {speed}x"
            );
            assert_eq!(
                oneshot, chunk_480,
                "3-zone TSM drifted on 480-sample chunks at {speed}x"
            );

            // 2. Finite, zero clipping.
            assert!(
                oneshot.iter().all(|&x| x.is_finite() && x.abs() <= 0.50),
                "3-zone TSM produced non-finite or clipped samples at {speed}x"
            );

            // 3. Acoustic zone retention & Time-Debt speech pacing accuracy.
            let (out_tr, out_vw, out_si) = classify_frames(&oneshot);
            let tr_retention = out_tr as f32 / in_tr as f32;
            let vw_retention = out_vw as f32 / in_vw as f32;
            let out_speech_ms = (out_tr + out_vw) * 10;
            let speech_pacing_rate = in_speech_ms as f32 / out_speech_ms.max(1) as f32;
            let pacing_rel_err = (speech_pacing_rate - speed).abs() / speed;

            // Transient zones must retain significantly more relative duration than steady vowels
            // (protected near 1.0x–1.15x -> retention ~0.92 at 1.25x, ~0.83 at 1.50x).
            let min_margin = (speed - 1.0) * 0.30;
            assert!(
                tr_retention > vw_retention + min_margin,
                "at {speed}x transient retention ({tr_retention:.3}) did not exceed vowel retention ({vw_retention:.3}) by >{min_margin:.3}"
            );
            assert!(
                tr_retention >= 0.78,
                "at {speed}x transient retention too low: {tr_retention:.3} (in={in_tr}, out={out_tr})"
            );

            // Speech-only pacing must track target speed within ±8% via Time-Debt Accumulator.
            assert!(
                pacing_rel_err <= 0.08,
                "at {speed}x speech-only pacing {speech_pacing_rate:.3}x deviated >8% from {speed}x (in={in_speech_ms}ms, out={out_speech_ms}ms, tr={tr_retention:.3}, vw={vw_retention:.3}, si={out_si}*10ms)"
            );

            // Overall [speech + silence] must compress faster than naive linear due to silence compression.
            let linear_total = (input.len() as f32 / speed).round() as usize;
            assert!(
                oneshot.len() < linear_total,
                "at {speed}x total len {} was not shorter than linear {linear_total}",
                oneshot.len()
            );

            // Smooth boundary genuinely spanning BEFORE and AFTER the first actual non-zero
            // resumed speech sample after the silence gap (with negative click-detection control).
            let mut active_flags = Vec::new();
            for ch in oneshot.chunks_exact(frame_len) {
                active_flags.push(!is_smart_speed_silence(ch));
            }
            let first_si = active_flags.iter().position(|&a| !a).expect("silence gap");
            let search_from = first_si * frame_len;
            let first_active = oneshot[search_from..]
                .iter()
                .position(|&x| x.abs() >= SMART_SPEED_SILENCE_PEAK_THRESH)
                .map(|p| search_from + p)
                .expect("resumed speech sample");
            let seam_start = first_active.saturating_sub(72);
            let seam_end = (first_active + 72).min(oneshot.len());
            let pre_peak = slice_rms_and_peak(&oneshot[seam_start..first_active]).1;
            let post_peak = slice_rms_and_peak(&oneshot[first_active..seam_end]).1;
            assert!(
                seam_start < first_active
                    && seam_end > first_active
                    && pre_peak < SMART_SPEED_SILENCE_PEAK_THRESH
                    && post_peak >= 0.05,
                "seam window [{seam_start}..{seam_end}) did not span silence->speech at {speed}x (pre_peak={pre_peak}, post_peak={post_peak})"
            );
            let max_seam_step = oneshot[seam_start..seam_end]
                .windows(2)
                .map(|w| (w[1] - w[0]).abs())
                .fold(0.0f32, f32::max);
            // Resumed 3.6 kHz transient has peak 0.28 and 3 ms fade-in; smooth Hann resumption
            // stays well below 0.25 while a hard DC step click exceeds it.
            assert!(
                max_seam_step < 0.25,
                "unexpected discontinuity across silence->resume seam at {speed}x: max_step={max_seam_step}"
            );
            let mut clicked = oneshot[seam_start..seam_end].to_vec();
            let rel = first_active - seam_start;
            for s in &mut clicked[rel..] {
                *s += 0.35;
            }
            let clicked_step = clicked
                .windows(2)
                .map(|w| (w[1] - w[0]).abs())
                .fold(0.0f32, f32::max);
            assert!(
                clicked_step >= 0.25,
                "negative control failed to catch injected discontinuity: clicked_step={clicked_step}"
            );
        }

        // 4. Verify reset() clears `prev_window_rms` and `time_debt_samples` cleanly.
        let mut reused = SonicStreamScaler::new(sr);
        let first = {
            let mut b = reused.push(&input, 1.5);
            b.extend_from_slice(&reused.flush(1.5));
            b
        };
        let second = {
            let mut b = reused.push(&input, 1.5);
            b.extend_from_slice(&reused.flush(1.5));
            b
        };
        assert_eq!(first, second, "reset() left residual 3-zone TSM state");
    }

    #[test]
    fn fast_25x_short_trailing_speech_is_not_skipped_and_stays_chunk_invariant() {
        let sr = 24_000usize;
        let ms = |n: usize| (sr * n) / 1000;

        // Astra Phase 1 P2 exact repro at 24 kHz, 2.5x:
        //   10 ms 200 Hz sine (peak 0.2) + 57.5 ms zero (1380 samples) + 7.5 ms 200 Hz sine (180 samples, peak 0.2).
        let mut input = Vec::with_capacity(ms(10) + 1380 + 180);
        for i in 0..ms(10) {
            input.push(0.2 * (TAU * 200.0 * i as f32 / sr as f32).sin());
        }
        input.extend(std::iter::repeat_n(0.0f32, 1380));
        for i in 0..180 {
            input.push(0.2 * (TAU * 200.0 * i as f32 / sr as f32).sin());
        }
        assert_eq!(input.len(), 1800);

        let run = |chunk_size: usize| {
            let mut st = SonicStreamScaler::new(sr);
            let mut out = Vec::new();
            for ch in input.chunks(chunk_size) {
                out.extend_from_slice(&st.push(ch, 2.5));
            }
            out.extend_from_slice(&st.flush(2.5));
            out
        };

        let oneshot = run(input.len());
        let chunk_3060 = run(3060);
        let chunk_480 = run(480);
        assert_eq!(oneshot, chunk_3060, "2.5x short-tail drifted on 3060-sample chunks");
        assert_eq!(oneshot, chunk_480, "2.5x short-tail drifted on 480-sample chunks");
        assert!(oneshot.iter().all(|x| x.is_finite()));

        // Final 7.5 ms sine tail MUST be preserved in the latter half of output (not jumped over!).
        let tail_slice = &oneshot[oneshot.len() / 2..];
        let (tail_rms, tail_peak) = slice_rms_and_peak(tail_slice);
        assert!(
            tail_peak >= 0.14 && tail_rms >= 0.04,
            "2.5x skipped 7.5ms trailing speech: tail_peak={tail_peak}, tail_rms={tail_rms}, out_len={}",
            oneshot.len()
        );
    }

    #[test]
    fn ncc_offset_gap_never_skips_high_freq_burst_at_15x() {
        let sr = 24_000usize;
        let sine = |len: usize, freq: f32, amp: f32| -> Vec<f32> {
            (0..len)
                .map(|i| amp * (TAU * freq * i as f32 / sr as f32).sin())
                .collect()
        };

        // Astra P1-1 exact repro: T = S(1080, 60, 0.2), compare
        //   T + S(180, 3600, 0.5) + T[720..] + Z(2000)
        // vs same with middle 180 samples zeroed at 1.5x.
        let t = sine(1080, 60.0, 0.2);
        let burst = sine(180, 3600.0, 0.5);

        let mut with_burst = Vec::new();
        with_burst.extend_from_slice(&t);
        with_burst.extend_from_slice(&burst);
        with_burst.extend_from_slice(&t[720..]);
        with_burst.extend(std::iter::repeat_n(0.0f32, 2000));

        let mut zero_mid = Vec::new();
        zero_mid.extend_from_slice(&t);
        zero_mid.extend(std::iter::repeat_n(0.0f32, 180));
        zero_mid.extend_from_slice(&t[720..]);
        zero_mid.extend(std::iter::repeat_n(0.0f32, 2000));

        let run = |sig: &[f32], chunk_size: usize| {
            let mut st = SonicStreamScaler::new(sr);
            let mut out = Vec::new();
            for ch in sig.chunks(chunk_size) {
                out.extend_from_slice(&st.push(ch, 1.5));
            }
            out.extend_from_slice(&st.flush(1.5));
            out
        };

        let out_burst = run(&with_burst, with_burst.len());
        assert_eq!(out_burst, run(&with_burst, 3060));
        assert_eq!(out_burst, run(&with_burst, 480));

        let out_zero = run(&zero_mid, zero_mid.len());
        assert_eq!(out_zero, run(&zero_mid, 3060));
        assert_eq!(out_zero, run(&zero_mid, 480));

        // Burst MUST NOT be skipped: outputs must differ strongly and preserve high-freq energy.
        let max_diff = out_burst
            .iter()
            .zip(out_zero.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let burst_peak = slice_rms_and_peak(&out_burst).1;
        assert!(
            out_burst != out_zero && (max_diff >= 0.15 || burst_peak >= 0.28),
            "P1-1: NCC gap skipped 3600Hz burst at 1.5x (max_diff={max_diff}, burst_peak={burst_peak}, len_b={}, len_z={})",
            out_burst.len(),
            out_zero.len()
        );
    }

    #[test]
    fn fast_25x_short_tail_preserved_with_arbitrary_trailing_zeros_and_large_offset() {
        let sr = 24_000usize;
        let sine = |len: usize, freq: f32, amp: f32| -> Vec<f32> {
            (0..len)
                .map(|i| amp * (TAU * freq * i as f32 / sr as f32).sin())
                .collect()
        };
        let run = |sig: &[f32], chunk_size: usize| {
            let mut st = SonicStreamScaler::new(sr);
            let mut out = Vec::new();
            for ch in sig.chunks(chunk_size) {
                out.extend_from_slice(&st.push(ch, 2.5));
            }
            out.extend_from_slice(&st.flush(2.5));
            out
        };

        // Astra P1-2: S(240, 200, 0.2) + Z(480) + S(180, 200, 0.2) + Z(0 | 1 | 4000)
        // plus P2-3 >3060-sample offset variant: S(240, 200, 0.2) + Z(3600) + S(180, 200, 0.2) + Z(2000).
        let cases: &[(usize, usize)] = &[
            (480, 0),
            (480, 1),
            (480, 4000),
            (3600, 2000),
        ];

        for &(gap_zeros, trail_zeros) in cases {
            let mut with_tail = Vec::new();
            with_tail.extend_from_slice(&sine(240, 200.0, 0.2));
            with_tail.extend(std::iter::repeat_n(0.0f32, gap_zeros));
            with_tail.extend_from_slice(&sine(180, 200.0, 0.2));
            with_tail.extend(std::iter::repeat_n(0.0f32, trail_zeros));

            let mut zero_tail = Vec::new();
            zero_tail.extend_from_slice(&sine(240, 200.0, 0.2));
            zero_tail.extend(std::iter::repeat_n(0.0f32, gap_zeros + 180 + trail_zeros));

            let out_tail = run(&with_tail, with_tail.len());
            assert_eq!(
                out_tail,
                run(&with_tail, 3060),
                "2.5x tail drifted on 3060 chunks (gap={gap_zeros}, trail={trail_zeros})"
            );
            assert_eq!(
                out_tail,
                run(&with_tail, 480),
                "2.5x tail drifted on 480 chunks (gap={gap_zeros}, trail={trail_zeros})"
            );

            let out_ctrl = run(&zero_tail, zero_tail.len());
            assert_eq!(out_ctrl, run(&zero_tail, 3060));
            assert_eq!(out_ctrl, run(&zero_tail, 480));

            // After the first 240-sample head, the short 180-sample tail must survive intact.
            let tail_region = &out_tail[360.min(out_tail.len())..];
            let tail_peak = slice_rms_and_peak(tail_region).1;
            let ctrl_region = &out_ctrl[360.min(out_ctrl.len())..];
            let ctrl_peak = slice_rms_and_peak(ctrl_region).1;
            assert!(
                tail_peak >= 0.12 && tail_peak > ctrl_peak + 0.10 && out_tail != out_ctrl,
                "P1-2/P2-3: 2.5x dropped 180-sample tail (gap={gap_zeros}, trail={trail_zeros}): tail_peak={tail_peak}, ctrl_peak={ctrl_peak}"
            );
        }
    }

    #[test]
    fn silence_cap_never_skips_weak_short_consonant_at_15x() {
        let sr = 24_000usize;
        let sine = |len: usize, freq: f32, amp: f32| -> Vec<f32> {
            (0..len)
                .map(|i| amp * (TAU * freq * i as f32 / sr as f32).sin())
                .collect()
        };
        let run = |sig: &[f32], chunk_size: usize| {
            let mut st = SonicStreamScaler::new(sr);
            let mut out = Vec::new();
            for ch in sig.chunks(chunk_size) {
                out.extend_from_slice(&st.push(ch, 1.5));
            }
            out.extend_from_slice(&st.flush(1.5));
            out
        };

        // 1. Standalone: Z(7200) + S(240, 3600, 0.005) + Z(7200)
        let mut standalone = vec![0.0f32; 7200];
        standalone.extend_from_slice(&sine(240, 3600.0, 0.005));
        standalone.extend(std::iter::repeat_n(0.0f32, 7200));
        let zero_standalone = vec![0.0f32; standalone.len()];

        let out_s = run(&standalone, standalone.len());
        assert_eq!(out_s, run(&standalone, 3060));
        assert_eq!(out_s, run(&standalone, 480));
        let out_sz = run(&zero_standalone, zero_standalone.len());
        let peak_s = slice_rms_and_peak(&out_s).1;
        assert!(
            peak_s >= 0.0025 && out_s != out_sz,
            "P1-3 standalone weak consonant skipped by silence cap: peak={peak_s}"
        );

        // 2. Flanked by 200ms 220Hz speech on both sides
        let speech = sine(4800, 220.0, 0.3);
        let mut flanked = Vec::new();
        flanked.extend_from_slice(&speech);
        flanked.extend(std::iter::repeat_n(0.0f32, 7200));
        flanked.extend_from_slice(&sine(240, 3600.0, 0.005));
        flanked.extend(std::iter::repeat_n(0.0f32, 7200));
        flanked.extend_from_slice(&speech);

        let mut flanked_ctrl = Vec::new();
        flanked_ctrl.extend_from_slice(&speech);
        flanked_ctrl.extend(std::iter::repeat_n(0.0f32, 7200 + 240 + 7200));
        flanked_ctrl.extend_from_slice(&speech);

        let out_f = run(&flanked, flanked.len());
        assert_eq!(out_f, run(&flanked, 3060));
        assert_eq!(out_f, run(&flanked, 480));
        let out_fc = run(&flanked_ctrl, flanked_ctrl.len());
        assert_eq!(out_fc, run(&flanked_ctrl, 3060));
        assert_eq!(out_fc, run(&flanked_ctrl, 480));

        let min_len = out_f.len().min(out_fc.len());
        let max_diff = out_f[..min_len]
            .iter()
            .zip(out_fc[..min_len].iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            out_f != out_fc && (max_diff >= 0.0025 || out_f.len() != out_fc.len()),
            "P1-3 flanked weak consonant skipped by silence cap: max_diff={max_diff}, len_f={}, len_fc={}",
            out_f.len(),
            out_fc.len()
        );
    }

    #[test]
    fn sustained_high_zcr_and_fast_rates_track_target_without_drag() {
        let sr = 24_000usize;
        let ms = |n: usize| (sr * n) / 1000;
        let ramped_sine = |len_ms: usize, freq: f32, amp: f32, ramp_ms: usize| -> Vec<f32> {
            let n = ms(len_ms);
            let r = ms(ramp_ms).max(1);
            (0..n)
                .map(|i| {
                    let e_in = (i as f32 / r as f32).min(1.0);
                    let e_out = ((n - 1 - i) as f32 / r as f32).min(1.0);
                    e_in.min(e_out) * amp * (TAU * freq * i as f32 / sr as f32).sin()
                })
                .collect()
        };
        let run = |sig: &[f32], speed: f32, chunk_size: usize| {
            let mut st = SonicStreamScaler::new(sr);
            let mut out = Vec::new();
            for ch in sig.chunks(chunk_size) {
                out.extend_from_slice(&st.push(ch, speed));
            }
            out.extend_from_slice(&st.flush(speed));
            out
        };

        // 1. Astra P1-4a: 12x (80ms 3600Hz + 60ms 220Hz, peak 0.2, 3/5ms ramps) at 1.5x -> within ±6%
        let mut cyc15 = Vec::new();
        for _ in 0..12 {
            cyc15.extend_from_slice(&ramped_sine(80, 3600.0, 0.2, 3));
            cyc15.extend_from_slice(&ramped_sine(60, 220.0, 0.2, 5));
        }
        let out15 = run(&cyc15, 1.5, cyc15.len());
        assert_eq!(out15, run(&cyc15, 1.5, 3060));
        assert_eq!(out15, run(&cyc15, 1.5, 480));
        let rate15 = cyc15.len() as f32 / out15.len().max(1) as f32;
        assert!(
            (1.41..=1.59).contains(&rate15),
            "P1-4a: 12x(80ms 3.6kHz + 60ms 220Hz) at 1.5x drifted outside ±6%: got {rate15:.3}x"
        );

        // 2. Astra P1-4b: 8x (60ms 3600Hz + 120ms 220Hz, peak 0.2, 3/5ms ramps) at 2.5x -> within ±8%
        let mut cyc25 = Vec::new();
        for _ in 0..8 {
            cyc25.extend_from_slice(&ramped_sine(60, 3600.0, 0.2, 3));
            cyc25.extend_from_slice(&ramped_sine(120, 220.0, 0.2, 5));
        }
        let out25 = run(&cyc25, 2.5, cyc25.len());
        assert_eq!(out25, run(&cyc25, 2.5, 3060));
        assert_eq!(out25, run(&cyc25, 2.5, 480));
        let rate25 = cyc25.len() as f32 / out25.len().max(1) as f32;
        assert!(
            (2.30..=2.70).contains(&rate25),
            "P1-4b: 8x(60ms 3600Hz + 120ms 220Hz) at 2.5x drifted outside ±8%: got {rate25:.3}x"
        );

        // 3. Continuous pure 3600 Hz signal (1000 ms) at 1.5x, 2.0x, and 2.5x -> within ±8%
        let pure_hf = ramped_sine(1000, 3600.0, 0.2, 5);
        for &target in &[1.5f32, 2.0f32, 2.5f32] {
            let out = run(&pure_hf, target, pure_hf.len());
            assert_eq!(out, run(&pure_hf, target, 3060));
            assert_eq!(out, run(&pure_hf, target, 480));
            let rate = pure_hf.len() as f32 / out.len().max(1) as f32;
            let rel_err = (rate - target).abs() / target;
            assert!(
                rel_err <= 0.08,
                "P1-4c/P2-2: continuous 3600Hz at {target}x drifted >8%: got {rate:.3}x (err={:.2}%)",
                rel_err * 100.0
            );
        }
    }

    #[test]
    fn zero_sample_rate_terminates_cleanly_with_finite_output_and_state() {
        let input = [0.2f32, -0.2].repeat(128);

        let mut scaler = SonicStreamScaler::new(0);
        let mut out = scaler.push(&input, 1.5);
        assert!(scaler.ana_pos.is_finite());
        assert!(scaler.time_debt_samples.is_finite());
        assert!(scaler.max_debt_samples.is_finite() && scaler.max_debt_samples >= 1.0);
        out.extend_from_slice(&scaler.flush(1.5));
        assert!(!out.is_empty());
        assert!(out.iter().all(|x| x.is_finite()));
        assert!(scaler.ana_pos.is_finite());
        assert!(scaler.time_debt_samples.is_finite());

        // StreamingSilenceTrimmer::new(0) must also handle zero sample rate without panic/NaN.
        let mut trimmer = StreamingSilenceTrimmer::new(0);
        let mut trimmed = trimmer.push(&input);
        trimmed.extend_from_slice(&trimmer.flush());
        assert!(!trimmed.is_empty());
        assert!(trimmed.iter().all(|x| x.is_finite()));
    }

    #[test]
    fn streaming_silence_trimmer_snaps_cuts_to_zero_crossings_with_smooth_envelope() {
        let sr = 24_000usize;
        let ms = |n: usize| (sr * n) / 1000;
        // Build [120ms sub-threshold 170Hz floor | 200ms active speech | 120ms sub-threshold 170Hz floor]
        // so nominal drop/truncate points land on non-zero waveform phases.
        let mut input = Vec::with_capacity(ms(440));
        for i in 0..ms(120) {
            input.push(0.0012 * (TAU * 170.0 * i as f32 / sr as f32 + 0.7).sin());
        }
        for i in 0..ms(200) {
            input.push(0.35 * (TAU * 220.0 * i as f32 / sr as f32).sin());
        }
        for i in 0..ms(120) {
            input.push(0.0012 * (TAU * 170.0 * i as f32 / sr as f32 + 1.1).sin());
        }

        let mut oneshot_tr = StreamingSilenceTrimmer::new(sr);
        let mut oneshot = oneshot_tr.push(&input);
        oneshot.extend_from_slice(&oneshot_tr.flush());

        // Snapping stays within ±2ms of the 45ms + 25ms = 70ms envelope margin.
        let expected = ms(200 + 70);
        assert!(
            oneshot.len().abs_diff(expected) <= ms(4),
            "len={} expected ~{}",
            oneshot.len(),
            expected
        );
        assert!(oneshot[0].abs() < 1e-4, "leading edge click: {}", oneshot[0]);
        assert!(
            oneshot.last().copied().unwrap().abs() < 1e-4,
            "trailing edge click: {}",
            oneshot.last().copied().unwrap()
        );

        // Streaming in arbitrary chunk sizes must remain bit-exact with single-shot.
        let mut stream_tr = StreamingSilenceTrimmer::new(sr);
        let mut streamed = Vec::new();
        for ch in input.chunks(193) {
            streamed.extend_from_slice(&stream_tr.push(ch));
        }
        streamed.extend_from_slice(&stream_tr.flush());
        assert_eq!(streamed, oneshot);

        // Unit check for snap_to_zero_crossing on a non-zero cosine peak and exact zeros.
        let cos_wave: Vec<f32> = (0..200)
            .map(|i| (TAU * 300.0 * i as f32 / sr as f32).cos())
            .collect();
        let snapped = snap_to_zero_crossing(&cos_wave, 80, 48);
        assert!(
            cos_wave[snapped].abs() < 0.08,
            "expected zero crossing near 80, got idx={snapped} val={}",
            cos_wave[snapped]
        );
        let zeros = vec![0.0f32; 200];
        assert_eq!(snap_to_zero_crossing(&zeros, 80, 48), 80);

        // NaN at target must fall back to a finite minimum-amplitude index rather than returning NaN.
        let mut with_nan = vec![0.5f32; 20];
        with_nan[10] = f32::NAN;
        with_nan[12] = 0.05;
        assert_eq!(snap_to_zero_crossing(&with_nan, 10, 4), 12);

        // Pick distance must strictly honor <= max_radius and prefer exact target distance 0.
        let mut tie_wave = vec![0.5f32; 20];
        tie_wave[8] = -0.02;
        tie_wave[9] = 0.4;
        tie_wave[10] = 0.01;
        tie_wave[11] = -0.4;
        assert_eq!(snap_to_zero_crossing(&tie_wave, 10, 2), 10);
    }

    #[test]
    fn streaming_silence_trimmer_clamp_is_bit_exact_across_arbitrary_chunk_sizes() {
        for sr in [16_000usize, 24_000usize] {
            let ms = |n: usize| (sr * n) / 1000;
            // Speech -> 500 ms silence (crosses 340 ms clamp) -> speech -> 500 ms tail silence.
            let mut input = Vec::with_capacity(ms(1400));
            for i in 0..ms(200) {
                input.push(0.35 * (TAU * 220.0 * i as f32 / sr as f32).sin());
            }
            for i in 0..ms(500) {
                input.push(0.0008 * (TAU * 130.0 * i as f32 / sr as f32).sin());
            }
            for i in 0..ms(200) {
                input.push(0.30 * (TAU * 310.0 * i as f32 / sr as f32).sin());
            }
            for i in 0..ms(500) {
                input.push(0.0008 * (TAU * 150.0 * i as f32 / sr as f32).sin());
            }

            let mut oneshot_tr = StreamingSilenceTrimmer::new(sr);
            let mut oneshot = oneshot_tr.push(&input);
            oneshot.extend_from_slice(&oneshot_tr.flush());

            for chunk_size in [1usize, 7, 13, 159, 160, 319, 3840] {
                let mut tr = StreamingSilenceTrimmer::new(sr);
                let mut streamed = Vec::new();
                for ch in input.chunks(chunk_size) {
                    streamed.extend_from_slice(&tr.push(ch));
                }
                streamed.extend_from_slice(&tr.flush());
                assert_eq!(
                    streamed, oneshot,
                    "chunk-size divergence at sr={sr}, chunk_size={chunk_size}"
                );
            }
        }
    }

    #[test]
    fn streaming_silence_trimmer_enforces_240ms_leading_cap_with_remainder_and_inf_not_silent() {
        let sr = 16_000usize;
        let ms = |n: usize| (sr * n) / 1000;

        // 240 ms + 159 samples (249.94 ms > 240 ms) pure dead air must NOT bypass on flush().
        let over_240 = vec![0.0f32; ms(240) + 159];
        let mut tr = StreamingSilenceTrimmer::new(sr);
        let mut out = tr.push(&over_240);
        out.extend_from_slice(&tr.flush());
        assert!(
            out.is_empty(),
            "249.94 ms pure dead air leaked {} samples on flush()",
            out.len()
        );

        // Exact 240 ms sub-threshold clip stays preserved on flush().
        let exact_240: Vec<f32> = (0..ms(240))
            .map(|i| 0.001 * (TAU * 250.0 * i as f32 / sr as f32).sin())
            .collect();
        let mut tr_ok = StreamingSilenceTrimmer::new(sr);
        let mut out_ok = tr_ok.push(&exact_240);
        out_ok.extend_from_slice(&tr_ok.flush());
        assert_eq!(out_ok, exact_240);

        // ±Inf clamps to full-scale ±1.0 in PCM16 and must NEVER be classified as silence.
        assert!(!is_low_energy_silence(&[f32::INFINITY; 16]));
        assert!(!is_low_energy_silence(&[f32::NEG_INFINITY; 16]));
        assert!(is_low_energy_silence(&[f32::NAN; 16]));
    }
}
