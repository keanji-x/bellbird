//! Reference audio preprocessing for high-quality zero-shot voice cloning (`VoxCPM2`).
//!
//! Prepares raw user-imported or microphone-recorded mono PCM16 audio into a clean,
//! loudness-normalized, silence-trimmed `16 kHz` float slice bounded to `<= max_patches`
//! (e.g., `30` patches = `4.80 s` for VoxCPM2), preventing silent starts, excessive dead air,
//! background noise, word-splitting cuts, or volume extremes from degrading reference timbre.

use nnnoiseless::DenoiseState;
use voice_contract::TtsError;

use voice_dsp::StreamingResampler;

/// Minimum and maximum supported input sample rates (Hz).
pub const MIN_INPUT_SAMPLE_RATE: u32 = 8_000;
pub const MAX_INPUT_SAMPLE_RATE: u32 = 192_000;

/// Cap raw input ingestion to 60 seconds so oversized audio files cannot cause unbounded RAM use.
pub const MAX_INPUT_DURATION_SECS: usize = 60;

/// Minimum effective speech duration after VAD trimming (6 patches = 0.96 s @ 16 kHz).
pub const MIN_REF_PATCHES: usize = 6;

/// Native sample rate required by `nnnoiseless::DenoiseState` (RNNoise).
const RNNOISE_SAMPLE_RATE: u32 = 48_000;

/// Fixed 2nd-order Butterworth high-pass cutoff to strip rumble, plosives, and low-frequency hum.
const HPF_CUTOFF_HZ: f64 = 80.0;

/// Binary SNR gate threshold: clips at or above this SNR bypass RNNoise to keep natural harmonics.
const CLEAN_SNR_BYPASS_DB: f32 = 25.0;

/// Neural VAD probability thresholds for estimating speech vs background noise floor SNR.
const VAD_SPEECH_PROB_THRESHOLD: f32 = 0.70;
const VAD_NOISE_PROB_THRESHOLD: f32 = 0.15;
const MIN_SNR_SPEECH_FRAMES: usize = 5;
const MIN_SNR_NOISE_FRAMES: usize = 5;

/// Safety fallback against RNNoise severely attenuating speech frames after engaging.
const MIN_SPEECH_RMS_RETENTION_RATIO: f64 = 0.25;

/// Crossfade duration applied across compressed internal pause splices (milliseconds).
const PAUSE_XFADE_MS: usize = 8;

/// Cosine fade-in and fade-out duration at the edges of the selected reference clip (ms).
const EDGE_FADE_MS: usize = 20;

/// Search radius for snapping continuous-speech fallback window edges to a local energy valley.
const FALLBACK_SNAP_MS: usize = 100;

/// Preferred minimum duration when ranking silence-valley boundary-aligned reference windows.
const IDEAL_MIN_WINDOW_MS: usize = 2_800;

/// Target RMS level (`-20 dBFS`) and safe peak ceiling (`-0.9 dBFS`) after normalization.
const TARGET_SPEECH_RMS: f32 = 0.10;
const MAX_NORMALIZED_PEAK: f32 = 0.90;
const MIN_SILENCE_PEAK_RMS: f32 = 0.005;

/// Optional preprocessing controls for reference audio preparation.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RefAudioOptions {
    /// Enable conditional 48 kHz RNNoise denoising with SNR-based clean-speech bypass.
    ///
    /// Should be enabled for external user-provided (`Cloned` / `Imported`) audio and disabled
    /// for clean engine-generated or bundled reference anchors.
    pub denoise: bool,
}

/// Diagnostic summary returned alongside the preprocessed reference waveform.
#[derive(Debug, Clone, Copy)]
pub struct RefAudioStats {
    pub input_secs: f32,
    pub trimmed_secs: f32,
    pub output_secs: f32,
    pub speech_rms_before: f32,
    pub gain_applied: f32,
    /// Whether RNNoise-denoised samples were actually selected (false on bypass or fallback).
    pub denoised: bool,
    /// Estimated input SNR in dB derived from RNNoise neural VAD frames when denoising ran.
    pub estimated_snr_db: Option<f32>,
}

/// Output of the pure 48 kHz RNNoise stage (sample-aligned with input).
struct RnnoiseOutput {
    /// Denoised 48 kHz waveform when RNNoise was applied; `None` on clean bypass or safety fallback.
    denoised_48k: Option<Vec<f32>>,
    estimated_snr_db: Option<f32>,
}

/// Preprocess mono PCM16 reference audio with default options (denoising disabled).
pub fn preprocess_reference_pcm16(
    pcm_i16: &[i16],
    input_sample_rate: u32,
    target_sample_rate: u32,
    patch_samples: usize,
    max_patches: usize,
) -> Result<(Vec<f32>, RefAudioStats), TtsError> {
    preprocess_reference_pcm16_with_options(
        pcm_i16,
        input_sample_rate,
        target_sample_rate,
        patch_samples,
        max_patches,
        RefAudioOptions::default(),
    )
}

/// Preprocess mono PCM16 reference audio for `AudioVaeEncoder`:
/// 1. Validates sample rate & caps raw duration to 60 s.
/// 2. Converts `i16 -> f32` with DC-offset removal and fixed 2nd-order Butterworth 80 Hz HPF.
/// 3. Optionally runs 48 kHz RNNoise denoising with SNR-based clean-speech bypass and
///    energy-collapse safety fallback (no unaligned dry/wet phase-comb mixing).
/// 4. Resamples to `target_sample_rate` (e.g. `16_000 Hz`) via windowed-sinc resampling.
/// 5. Trims leading/trailing silence, compresses long internal pauses (`> 360 ms -> 160 ms`),
///    and tracks silence-valley midpoints using adaptive 20 ms energy VAD.
/// 6. Selects a silence-valley boundary-aligned `<= max_patches` window when longer (falling
///    back to a snapped sliding window on continuous speech), then applies 20 ms cosine edge fades.
/// 7. Applies gentle RMS loudness normalization with strict peak clamping (`<= 0.90`).
pub fn preprocess_reference_pcm16_with_options(
    pcm_i16: &[i16],
    input_sample_rate: u32,
    target_sample_rate: u32,
    patch_samples: usize,
    max_patches: usize,
    options: RefAudioOptions,
) -> Result<(Vec<f32>, RefAudioStats), TtsError> {
    if !(MIN_INPUT_SAMPLE_RATE..=MAX_INPUT_SAMPLE_RATE).contains(&input_sample_rate) {
        return Err(TtsError::InvalidArgument(format!(
            "unsupported reference audio sample rate: {input_sample_rate} Hz (expected {MIN_INPUT_SAMPLE_RATE}..={MAX_INPUT_SAMPLE_RATE})"
        )));
    }
    if !(MIN_INPUT_SAMPLE_RATE..=MAX_INPUT_SAMPLE_RATE).contains(&target_sample_rate)
        || patch_samples == 0
        || max_patches < MIN_REF_PATCHES
    {
        return Err(TtsError::InvalidArgument(
            "invalid reference audio target parameters".into(),
        ));
    }
    if pcm_i16.is_empty() {
        return Err(TtsError::InvalidArgument(
            "reference audio is empty".into(),
        ));
    }

    let max_input_samples = (input_sample_rate as usize).saturating_mul(MAX_INPUT_DURATION_SECS);
    let capped_i16 = &pcm_i16[..pcm_i16.len().min(max_input_samples)];
    let input_secs = capped_i16.len() as f32 / input_sample_rate as f32;

    // 1. i16 -> f32 + DC-offset removal + 80 Hz 2nd-order Butterworth high-pass filter
    let mut mono = Vec::with_capacity(capped_i16.len());
    let mut sum = 0.0f64;
    for &s in capped_i16 {
        let v = f32::from(s) / 32768.0;
        mono.push(v);
        sum += f64::from(v);
    }
    let mean = (sum / mono.len() as f64) as f32;
    for v in &mut mono {
        *v -= mean;
    }
    apply_butterworth_hpf_80hz(&mut mono, input_sample_rate);

    // 2. Conditional 48 kHz RNNoise + binary SNR gate, resampling directly from `mono` on bypass
    //    so clean / fallback clips avoid a redundant `input -> 48k -> target` round-trip.
    let (resampled, denoised, estimated_snr_db) = if options.denoise {
        let pcm_48k = resample_mono(&mono, input_sample_rate, RNNOISE_SAMPLE_RATE);
        let rn = denoise_48k_rnnoise(&pcm_48k);
        if let Some(denoised_48k) = rn.denoised_48k {
            (
                resample_mono(&denoised_48k, RNNOISE_SAMPLE_RATE, target_sample_rate),
                true,
                rn.estimated_snr_db,
            )
        } else {
            (
                resample_mono(&mono, input_sample_rate, target_sample_rate),
                false,
                rn.estimated_snr_db,
            )
        }
    } else {
        (
            resample_mono(&mono, input_sample_rate, target_sample_rate),
            false,
            None,
        )
    };

    // 3. Adaptive 20 ms energy VAD: trim outer silence, compress > 360 ms pauses, track valleys
    let frame_len = ((target_sample_rate as usize) / 50).max(1); // 20 ms (320 @ 16 kHz)
    let num_frames = resampled.len() / frame_len;
    if num_frames == 0 {
        return Err(TtsError::InvalidArgument(
            "reference audio is too short (need at least 1 second of clear speech)".into(),
        ));
    }

    let mut frame_rms = Vec::with_capacity(num_frames);
    let mut peak_rms = 0.0f32;
    for f in 0..num_frames {
        let seg = &resampled[f * frame_len..(f + 1) * frame_len];
        let r = slice_rms(seg);
        if r > peak_rms {
            peak_rms = r;
        }
        frame_rms.push(r);
    }
    if !peak_rms.is_finite() || peak_rms < MIN_SILENCE_PEAK_RMS {
        return Err(TtsError::InvalidArgument(
            "reference audio is silent or too quiet".into(),
        ));
    }

    let thresh = (peak_rms * 0.06).clamp(0.006, 0.04);
    let active: Vec<bool> = frame_rms.iter().map(|&r| r >= thresh).collect();

    // Expand active mask by +/- 3 frames (60 ms) for natural consonant onset & tail release.
    let margin = 3usize;
    let mut keep = vec![false; num_frames];
    for (idx, &is_speech) in active.iter().enumerate() {
        if is_speech {
            let lo = idx.saturating_sub(margin);
            let hi = (idx + margin + 1).min(num_frames);
            for slot in &mut keep[lo..hi] {
                *slot = true;
            }
        }
    }

    let first_speech = keep.iter().position(|&k| k).ok_or_else(|| {
        TtsError::InvalidArgument("reference audio contains no detectable speech".into())
    })?;
    let last_speech = keep.iter().rposition(|&k| k).unwrap_or(first_speech);

    // Assemble trimmed waveform, compressing internal silent gaps > 18 frames (360 ms) to 8 frames (160 ms),
    // and record silence-valley boundary midpoints for word-safe window selection.
    let max_pause_frames = 18usize;
    let kept_pause_frames = 8usize;
    let mut trimmed = Vec::with_capacity((last_speech - first_speech + 1) * frame_len);
    let mut boundaries = vec![0usize];
    let mut f = first_speech;
    while f <= last_speech {
        if keep[f] {
            trimmed.extend_from_slice(&resampled[f * frame_len..(f + 1) * frame_len]);
            f += 1;
        } else {
            let run_start = f;
            while f <= last_speech && !keep[f] {
                f += 1;
            }
            let run_len = f - run_start;
            let take_frames = if run_len > max_pause_frames {
                kept_pause_frames
            } else {
                run_len
            };
            let pause = &resampled[run_start * frame_len..f * frame_len];
            let fade_samples = ((target_sample_rate as usize) * PAUSE_XFADE_MS) / 1_000;
            let pause_start = trimmed.len();
            let kept_len = take_frames * frame_len;
            append_pause(&mut trimmed, pause, kept_len, fade_samples);
            let mid = pause_start + kept_len / 2;
            if boundaries.last().copied() != Some(mid) {
                boundaries.push(mid);
            }
        }
    }
    if boundaries.last().copied() != Some(trimmed.len()) {
        boundaries.push(trimmed.len());
    }

    let min_samples = MIN_REF_PATCHES * patch_samples;
    if trimmed.len() < min_samples {
        return Err(TtsError::InvalidArgument(format!(
            "reference audio has only {:.2}s of clear speech; please provide at least {:.1}s",
            trimmed.len() as f32 / target_sample_rate as f32,
            min_samples as f32 / target_sample_rate as f32,
        )));
    }
    let trimmed_secs = trimmed.len() as f32 / target_sample_rate as f32;

    // 4. Silence-valley boundary-aware window selection + 20 ms cosine edge fades
    let max_samples = max_patches * patch_samples;
    let mut selected = select_reference_window(
        trimmed,
        &boundaries,
        target_sample_rate,
        patch_samples,
        min_samples,
        max_samples,
        frame_len,
        thresh,
    );
    apply_cosine_edge_fades(&mut selected, target_sample_rate, EDGE_FADE_MS);

    // 5. Gentle RMS loudness normalization with strict peak ceiling
    let mut peak = 0.0f32;
    let mut speech_sq = 0.0f64;
    let mut speech_cnt = 0usize;
    for chunk in selected.chunks(frame_len) {
        let mut c_sq = 0.0f64;
        for &x in chunk {
            let a = x.abs();
            if a > peak {
                peak = a;
            }
            c_sq += f64::from(x) * f64::from(x);
        }
        let r = (c_sq / chunk.len().max(1) as f64).sqrt() as f32;
        if r >= thresh * 0.5 {
            speech_sq += c_sq;
            speech_cnt += chunk.len();
        }
    }
    let speech_rms = if speech_cnt > 0 {
        (speech_sq / speech_cnt as f64).sqrt() as f32
    } else {
        peak * 0.35
    };
    let mut gain = if speech_rms > 1e-6 {
        (TARGET_SPEECH_RMS / speech_rms).clamp(0.25, 8.0)
    } else {
        1.0
    };
    if peak * gain > MAX_NORMALIZED_PEAK && peak > 1e-6 {
        gain = MAX_NORMALIZED_PEAK / peak;
    }
    for v in &mut selected {
        *v = (*v * gain).clamp(-MAX_NORMALIZED_PEAK, MAX_NORMALIZED_PEAK);
    }

    let output_secs = selected.len() as f32 / target_sample_rate as f32;
    Ok((
        selected,
        RefAudioStats {
            input_secs,
            trimmed_secs,
            output_secs,
            speech_rms_before: speech_rms,
            gain_applied: gain,
            denoised,
            estimated_snr_db,
        },
    ))
}

fn resample_mono(input: &[f32], in_rate: u32, out_rate: u32) -> Vec<f32> {
    if in_rate == out_rate {
        return input.to_vec();
    }
    let mut rs = StreamingResampler::new(in_rate, out_rate);
    let mut out = rs.push(input, false);
    out.extend_from_slice(&rs.push(&[], true));
    out
}

fn slice_rms(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let sq: f64 = samples.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
    (sq / samples.len() as f64).sqrt() as f32
}

/// Apply a fixed 2nd-order Butterworth high-pass biquad at 80 Hz (RBJ cookbook, `f64` state).
fn apply_butterworth_hpf_80hz(samples: &mut [f32], sample_rate: u32) {
    let w0 = 2.0 * std::f64::consts::PI * HPF_CUTOFF_HZ / f64::from(sample_rate);
    let cos_w0 = w0.cos();
    let alpha = w0.sin() * std::f64::consts::FRAC_1_SQRT_2; // sin(w0) / (2 * Q) with Q = 1/sqrt(2)
    let a0 = 1.0 + alpha;
    let b0 = ((1.0 + cos_w0) * 0.5) / a0;
    let b1 = -(1.0 + cos_w0) / a0;
    let b2 = b0;
    let a1 = (-2.0 * cos_w0) / a0;
    let a2 = (1.0 - alpha) / a0;

    let mut z1 = 0.0f64;
    let mut z2 = 0.0f64;
    for s in samples.iter_mut() {
        let x = f64::from(*s);
        let y = b0 * x + z1;
        z1 = b1 * x - a1 * y + z2;
        z2 = b2 * x - a2 * y;
        *s = if y.is_finite() {
            y.clamp(-1.0, 1.0) as f32
        } else {
            0.0
        };
    }
}

/// Decide whether RNNoise's denoised output should replace the raw waveform.
///
/// Engages RNNoise strictly when both high-confidence speech and noise-floor frame counts meet
/// their minimums (giving a reliable SNR estimate), estimated SNR is below `CLEAN_SNR_BYPASS_DB`,
/// and denoised high-confidence speech frames retain at least `MIN_SPEECH_RMS_RETENTION_RATIO` of
/// the raw speech-frame RMS.
fn should_apply_rnnoise(
    speech_cnt: usize,
    noise_cnt: usize,
    speech_rms_before: f64,
    noise_rms_before: f64,
    speech_rms_after: f64,
) -> (Option<f32>, bool) {
    if speech_cnt < MIN_SNR_SPEECH_FRAMES
        || noise_cnt < MIN_SNR_NOISE_FRAMES
        || speech_rms_before <= 1e-6
    {
        return (None, false);
    }
    let snr = (20.0 * (speech_rms_before / noise_rms_before.max(1e-6)).log10())
        .clamp(-20.0, 80.0) as f32;
    if snr >= CLEAN_SNR_BYPASS_DB {
        return (Some(snr), false);
    }
    if speech_rms_after < speech_rms_before * MIN_SPEECH_RMS_RETENTION_RATIO {
        return (Some(snr), false);
    }
    (Some(snr), true)
}

/// Run `nnnoiseless` (RNNoise) on normalized 48 kHz mono audio (`[-1.0, 1.0]`).
///
/// Accounts for RNNoise's 1-frame (10 ms = 480 samples) overlap-add delay by warming up on one
/// leading zero frame, discarding the corresponding warmup outputs, and flushing with one trailing
/// zero frame so output aligns sample-for-sample with `pcm_48k`. Uses binary gating only (no
/// unaligned dry/wet waveform mixing): safely bypasses RNNoise (`denoised_48k: None`) whenever
/// VAD evidence is insufficient to estimate SNR, estimated SNR >= 25 dB, or denoised speech
/// frames lose > 75% of their RMS energy.
fn denoise_48k_rnnoise(pcm_48k: &[f32]) -> RnnoiseOutput {
    if pcm_48k.is_empty() {
        return RnnoiseOutput {
            denoised_48k: None,
            estimated_snr_db: None,
        };
    }

    let frame_size = DenoiseState::FRAME_SIZE;
    let mut state = DenoiseState::new();
    let zeros = [0.0f32; DenoiseState::FRAME_SIZE];
    let mut in_buf = [0.0f32; DenoiseState::FRAME_SIZE];
    let mut out_buf = [0.0f32; DenoiseState::FRAME_SIZE];

    // Warmup frame: initializes HP filter / RNN state; output is zeros (discarded).
    let _ = state.process_frame(&mut out_buf, &zeros);

    let num_frames = pcm_48k.len().div_ceil(frame_size);
    let mut denoised = Vec::with_capacity(num_frames * frame_size);
    let mut speech_frames = Vec::new();
    let mut speech_sq_sum = 0.0f64;
    let mut noise_sq_sum = 0.0f64;
    let mut noise_cnt = 0usize;

    for f in 0..num_frames {
        let start = f * frame_size;
        let end = (start + frame_size).min(pcm_48k.len());
        let valid = end - start;
        in_buf.fill(0.0);
        let mut raw_sq = 0.0f64;
        for (i, &s) in pcm_48k[start..end].iter().enumerate() {
            let clamped = if s.is_finite() {
                s.clamp(-1.0, 1.0)
            } else {
                0.0
            };
            in_buf[i] = clamped * 32768.0;
            raw_sq += f64::from(clamped) * f64::from(clamped);
        }
        let raw_frame_power = raw_sq / valid.max(1) as f64;

        let vad_prob = state.process_frame(&mut out_buf, &in_buf);
        if vad_prob.is_finite() {
            if vad_prob >= VAD_SPEECH_PROB_THRESHOLD {
                speech_sq_sum += raw_frame_power;
                speech_frames.push(f);
            } else if vad_prob <= VAD_NOISE_PROB_THRESHOLD {
                noise_sq_sum += raw_frame_power;
                noise_cnt += 1;
            }
        }

        // First real-frame call still emits the leading zero warmup frame; discard it.
        if f > 0 {
            for &y in &out_buf {
                let s = y / 32768.0;
                denoised.push(if s.is_finite() {
                    s.clamp(-1.0, 1.0)
                } else {
                    0.0
                });
            }
        }
    }

    // Flush the final real frame delayed by the 1-frame overlap-add window.
    let _ = state.process_frame(&mut out_buf, &zeros);
    for &y in &out_buf {
        let s = y / 32768.0;
        denoised.push(if s.is_finite() {
            s.clamp(-1.0, 1.0)
        } else {
            0.0
        });
    }
    denoised.truncate(pcm_48k.len());

    let speech_cnt = speech_frames.len();
    if speech_cnt < MIN_SNR_SPEECH_FRAMES || noise_cnt < MIN_SNR_NOISE_FRAMES {
        return RnnoiseOutput {
            denoised_48k: None,
            estimated_snr_db: None,
        };
    }

    let speech_rms_before = (speech_sq_sum / speech_cnt as f64).sqrt();
    let noise_rms_before = (noise_sq_sum / noise_cnt as f64).sqrt();
    let mut denoised_speech_sq_sum = 0.0f64;
    for &f in &speech_frames {
        let start = f * frame_size;
        let end = (start + frame_size).min(denoised.len());
        let valid = (end - start).max(1) as f64;
        let sq: f64 = denoised[start..end]
            .iter()
            .map(|&v| f64::from(v) * f64::from(v))
            .sum();
        denoised_speech_sq_sum += sq / valid;
    }
    let speech_rms_after = (denoised_speech_sq_sum / speech_cnt as f64).sqrt();

    let (estimated_snr_db, apply) = should_apply_rnnoise(
        speech_cnt,
        noise_cnt,
        speech_rms_before,
        noise_rms_before,
        speech_rms_after,
    );
    RnnoiseOutput {
        denoised_48k: apply.then_some(denoised),
        estimated_snr_db,
    }
}

/// Select a `<= max_samples` reference window, preferring complete silence-valley boundary-aligned
/// spans `[b_i, b_j]` so words/syllables are never sliced mid-utterance. Falls back to a sliding
/// window with edge snapping onto the nearest local energy valley on continuous speech.
#[allow(clippy::too_many_arguments)]
fn select_reference_window(
    trimmed: Vec<f32>,
    boundaries: &[usize],
    target_sample_rate: u32,
    patch_samples: usize,
    min_samples: usize,
    max_samples: usize,
    frame_len: usize,
    voiced_thresh: f32,
) -> Vec<f32> {
    if trimmed.len() <= max_samples {
        return trimmed;
    }

    // Pass 1: score all valid silence-valley boundary-aligned spans `[b_i, b_j]`.
    let ideal_min = ((target_sample_rate as usize) * IDEAL_MIN_WINDOW_MS / 1_000).min(max_samples);
    let mut best_span: Option<(usize, usize, f64)> = None;
    for (i, &start) in boundaries.iter().enumerate() {
        for &end in &boundaries[i + 1..] {
            let len = end.saturating_sub(start);
            if len < min_samples {
                continue;
            }
            if len > max_samples {
                break;
            }
            let win = &trimmed[start..end];
            let mut sum_sq = 0.0f64;
            let mut clipped = 0usize;
            for &x in win {
                sum_sq += f64::from(x) * f64::from(x);
                if x.abs() >= 0.98 {
                    clipped += 1;
                }
            }
            let rms = (sum_sq / len as f64).sqrt();
            let mut voiced_frames = 0usize;
            let mut total_frames = 0usize;
            for chunk in win.chunks(frame_len) {
                total_frames += 1;
                if slice_rms(chunk) >= voiced_thresh * 0.5 {
                    voiced_frames += 1;
                }
            }
            let voiced_ratio = voiced_frames as f64 / total_frames.max(1) as f64;
            let duration_bonus = if len >= ideal_min {
                1.0 + 0.15 * ((len - ideal_min) as f64 / (max_samples - ideal_min).max(1) as f64)
            } else {
                len as f64 / ideal_min.max(1) as f64
            };
            let clip_penalty = (clipped as f64 / len as f64) * 5.0;
            let score = duration_bonus + rms.min(0.35) * 0.5 + voiced_ratio * 0.3 - clip_penalty;
            if best_span.is_none_or(|(_, _, prev)| score > prev) {
                best_span = Some((start, end, score));
            }
        }
    }

    if let Some((start, end, _)) = best_span {
        return trimmed[start..end].to_vec();
    }

    // Pass 2 (fallback for continuous speech with no usable internal silence valley):
    // sliding window + snap edges within +/- 100 ms to lowest-energy 20 ms valley frame.
    let step = patch_samples.max(1);
    let mut best_start = 0usize;
    let mut best_score = f64::NEG_INFINITY;
    let mut start = 0usize;
    while start + max_samples <= trimmed.len() {
        let win = &trimmed[start..start + max_samples];
        let mut sum_sq = 0.0f64;
        let mut clipped = 0usize;
        for &x in win {
            sum_sq += f64::from(x) * f64::from(x);
            if x.abs() >= 0.98 {
                clipped += 1;
            }
        }
        let rms = (sum_sq / win.len() as f64).sqrt();
        let clip_penalty = (clipped as f64) * 0.002;
        let score = rms - clip_penalty;
        if score > best_score {
            best_score = score;
            best_start = start;
        }
        start += step;
    }
    let best_end = best_start + max_samples;
    let snap_radius = ((target_sample_rate as usize) * FALLBACK_SNAP_MS) / 1_000;
    let snapped_start = snap_edge_to_energy_valley(
        &trimmed,
        best_start,
        best_start.saturating_sub(snap_radius),
        (best_start + snap_radius).min(trimmed.len().saturating_sub(min_samples)),
        frame_len,
    );
    let end_lo = best_end
        .saturating_sub(snap_radius)
        .max(snapped_start + min_samples);
    let end_hi = (best_end + snap_radius)
        .min(snapped_start + max_samples)
        .min(trimmed.len());
    let snapped_end = if end_lo <= end_hi {
        snap_edge_to_energy_valley(&trimmed, best_end, end_lo, end_hi, frame_len)
    } else {
        best_end.clamp(
            snapped_start + min_samples,
            (snapped_start + max_samples).min(trimmed.len()),
        )
    };
    trimmed[snapped_start..snapped_end].to_vec()
}

/// Find the sample position in `[lo, hi]` whose surrounding `frame_len` window has minimum RMS.
/// Only moves off `anchor` when a genuine energy valley (`< 75%` of anchor RMS) is found,
/// preventing random waveform-phase jitter on steady continuous tones.
fn snap_edge_to_energy_valley(
    samples: &[f32],
    anchor: usize,
    lo: usize,
    hi: usize,
    frame_len: usize,
) -> usize {
    if lo >= hi || samples.is_empty() {
        return anchor.clamp(lo.min(hi), hi);
    }
    let half = frame_len / 2;
    let energy_at = |pos: usize| -> f32 {
        let a = pos.saturating_sub(half);
        let b = (a + frame_len).min(samples.len());
        slice_rms(&samples[a..b])
    };
    let anchor = anchor.clamp(lo, hi);
    let anchor_rms = energy_at(anchor);
    let valley_ceiling = anchor_rms * 0.75;
    let mut best_pos = anchor;
    let mut best_rms = valley_ceiling;
    let step = (frame_len / 2).max(1);
    let mut pos = lo;
    while pos <= hi {
        let rms = energy_at(pos);
        if rms < best_rms {
            best_rms = rms;
            best_pos = pos;
        }
        pos += step;
    }
    best_pos
}

/// Apply symmetric raised-cosine fade-in and fade-out at clip boundaries to eliminate step edges.
fn apply_cosine_edge_fades(samples: &mut [f32], sample_rate: u32, fade_ms: usize) {
    let fade = ((sample_rate as usize) * fade_ms / 1_000).min(samples.len() / 2);
    if fade == 0 {
        return;
    }
    for i in 0..fade {
        let w = 0.5 * (1.0 - (std::f32::consts::PI * i as f32 / fade as f32).cos());
        samples[i] *= w;
        let j = samples.len() - 1 - i;
        samples[j] *= w;
    }
}

/// Blend only a compressed pause. Borrow `fade` samples (8 ms) from its discarded middle so
/// the retained length and subsequent patch alignment stay unchanged.
fn append_pause(out: &mut Vec<f32>, pause: &[f32], keep: usize, fade: usize) {
    if keep >= pause.len() {
        out.extend_from_slice(pause);
        return;
    }
    let left = keep / 2;
    let right = pause.len() - (keep - left);
    let fade = fade.min(right - left).min(keep - left);
    out.extend_from_slice(&pause[..left]);
    for i in 0..fade {
        let t = (i + 1) as f32 / (fade + 1) as f32;
        out.push(pause[left + i] * (1.0 - t) + pause[right + i] * t);
    }
    out.extend_from_slice(&pause[right + fade..]);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sine_i16(sr: u32, secs: f32, amp: f32, freq: f32) -> Vec<i16> {
        let n = (sr as f32 * secs) as usize;
        (0..n)
            .map(|i| {
                let t = i as f32 / sr as f32;
                let s = (2.0 * std::f32::consts::PI * freq * t).sin() * amp;
                (s * 32767.0).round().clamp(-32768.0, 32767.0) as i16
            })
            .collect()
    }

    #[test]
    fn rejects_silence_too_short_and_bad_sample_rate() {
        let silence = vec![0i16; 48_000];
        assert!(matches!(
            preprocess_reference_pcm16(&silence, 16_000, 16_000, 2560, 32),
            Err(TtsError::InvalidArgument(_))
        ));
        let too_short = sine_i16(16_000, 0.4, 0.3, 220.0);
        assert!(matches!(
            preprocess_reference_pcm16(&too_short, 16_000, 16_000, 2560, 32),
            Err(TtsError::InvalidArgument(_))
        ));
        assert!(matches!(
            preprocess_reference_pcm16(&too_short, 4_000, 16_000, 2560, 32),
            Err(TtsError::InvalidArgument(_))
        ));
    }

    #[test]
    fn pause_splice_smooths_offset_without_changing_length() {
        let mut pause = vec![0.002; 8000];
        pause[4000..].fill(-0.002);
        let mut out = Vec::new();
        append_pause(&mut out, &pause, 2560, 128);
        assert_eq!(out.len(), 2560);
        assert!(out.windows(2).all(|w| (w[1] - w[0]).abs() < 0.00004));
        out.clear();
        append_pause(&mut out, &pause, pause.len(), 128);
        assert_eq!(out, pause);
        out.clear();
        append_pause(&mut out, &pause, pause.len() + 64, 128);
        assert_eq!(out, pause);
    }

    #[test]
    fn trims_outer_silence_compresses_long_pause_and_normalizes() {
        // 1.5s silence + 1.2s quiet speech + 1.0s silence + 1.2s speech + 1.5s silence @ 48kHz
        let mut raw = vec![0i16; 72_000];
        raw.extend(sine_i16(48_000, 1.2, 0.03, 220.0));
        raw.extend(vec![0i16; 48_000]);
        raw.extend(sine_i16(48_000, 1.2, 0.03, 330.0));
        raw.extend(vec![0i16; 72_000]);

        let (out, stats) =
            preprocess_reference_pcm16(&raw, 48_000, 16_000, 2560, 32).expect("preprocess ok");
        // Outer 3.0s silence trimmed + internal 1.0s pause compressed to ~0.16s -> ~2.6-2.9s
        assert!(
            stats.output_secs > 2.2 && stats.output_secs < 3.2,
            "unexpected trimmed duration: {:.2}s",
            stats.output_secs
        );
        let peak = out.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        assert!(peak > 0.08 && peak <= MAX_NORMALIZED_PEAK + 1e-5, "peak={peak}");
        assert!(out.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn selects_bounded_window_for_long_reference_audio() {
        // 10s continuous speech @ 16kHz -> capped cleanly to <= 32 patches (5.12s) with edge fades
        let raw = sine_i16(16_000, 10.0, 0.25, 240.0);
        let (out, stats) =
            preprocess_reference_pcm16(&raw, 16_000, 16_000, 2560, 32).expect("preprocess ok");
        assert_eq!(out.len(), 32 * 2560);
        assert!((stats.output_secs - 5.12).abs() < 0.01);
        assert!(!stats.denoised);
        assert!(stats.estimated_snr_db.is_none());
        // 20 ms cosine edge fades force endpoints smoothly to zero
        assert!(out[0].abs() < 1e-6);
        assert!(out[out.len() - 1].abs() < 1e-6);
        assert!(out[320].abs() > out[10].abs());
    }

    fn voiced_harmonic_segment(sr: u32, secs: f32, amp: f32, f0: f32) -> Vec<f32> {
        let n = (sr as f32 * secs) as usize;
        let mut out = Vec::with_capacity(n);
        let mut phase = 0.0f32;
        for i in 0..n {
            let t = i as f32 / sr as f32;
            // Gentle pitch contour + syllable envelope to resemble voiced human speech.
            let freq = f0 * (1.0 + 0.06 * (2.0 * std::f32::consts::PI * 2.3 * t).sin());
            phase += 2.0 * std::f32::consts::PI * freq / sr as f32;
            let mut s = 0.0f32;
            for h in 1..=10 {
                let hf = h as f32;
                let formant = 1.0 / (1.0 + ((hf * f0 - 700.0) / 500.0).powi(2));
                s += (phase * hf).sin() * (formant / hf.sqrt());
            }
            let env = (t / 0.03).min(1.0) * ((secs - t) / 0.03).clamp(0.0, 1.0);
            out.push(s * env * amp);
        }
        // Normalize segment peak to `amp`.
        let peak = out.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        if peak > 1e-6 {
            let scale = amp / peak;
            for v in &mut out {
                *v *= scale;
            }
        }
        out
    }

    fn deterministic_noise(len: usize, amp: f32) -> Vec<f32> {
        let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
        (0..len)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let u = ((state >> 32) as f32 / u32::MAX as f32) * 2.0 - 1.0;
                u * amp
            })
            .collect()
    }

    fn to_i16(samples: &[f32]) -> Vec<i16> {
        samples
            .iter()
            .map(|&v| (v.clamp(-1.0, 1.0) * 32767.0).round() as i16)
            .collect()
    }

    #[test]
    fn hpf_80hz_attenuates_rumble_and_preserves_speech_band() {
        for &sr in &[16_000u32, 48_000u32, 192_000u32] {
            let n = sr as usize;
            let mut low: Vec<f32> = (0..n)
                .map(|i| 0.5 * (2.0 * std::f32::consts::PI * 25.0 * i as f32 / sr as f32).sin())
                .collect();
            let mut mid: Vec<f32> = (0..n)
                .map(|i| 0.5 * (2.0 * std::f32::consts::PI * 440.0 * i as f32 / sr as f32).sin())
                .collect();
            let low_before = slice_rms(&low[n / 4..]);
            let mid_before = slice_rms(&mid[n / 4..]);
            apply_butterworth_hpf_80hz(&mut low, sr);
            apply_butterworth_hpf_80hz(&mut mid, sr);
            let low_after = slice_rms(&low[n / 4..]);
            let mid_after = slice_rms(&mid[n / 4..]);
            assert!(
                low_after < low_before * 0.12,
                "25 Hz rumble not sufficiently attenuated at {sr} Hz: before={low_before}, after={low_after}"
            );
            assert!(
                mid_after > mid_before * 0.95,
                "440 Hz tone over-attenuated at {sr} Hz: before={mid_before}, after={mid_after}"
            );
        }
    }

    #[test]
    fn denoise_48k_reduces_noise_floor_on_noisy_speech_and_aligns_non_multiple_length() {
        let sr = 48_000u32;
        let frame_size = DenoiseState::FRAME_SIZE; // 480
        // Non-multiple of 480 lead + full-amplitude trailing partial frame (240 samples).
        let lead = sr as usize + frame_size / 2; // 48_240
        let seg1 = voiced_harmonic_segment(sr, 1.5, 0.35, 165.0);
        let gap = (sr / 2) as usize; // 24_000
        let seg2_full = voiced_harmonic_segment(sr, 1.54, 0.35, 180.0);
        let seg2 = &seg2_full[..72_000]; // cut before fade-out so tail stays voiced

        let mut sig = vec![0.0f32; lead];
        sig.extend_from_slice(&seg1);
        sig.extend(vec![0.0f32; gap]);
        sig.extend_from_slice(seg2);
        let rem = sig.len() % frame_size;
        assert_eq!(rem, frame_size / 2, "test input must end mid-frame");

        let noise = deterministic_noise(sig.len(), 0.045);
        let noise_mean = noise.iter().map(|&v| f64::from(v)).sum::<f64>() / noise.len() as f64;
        assert!(
            noise_mean.abs() < 0.045 * 0.05,
            "noise must be zero-mean, got {noise_mean:.6}"
        );
        let noisy: Vec<f32> = sig
            .iter()
            .zip(noise.iter())
            .map(|(s, n)| (s + n).clamp(-1.0, 1.0))
            .collect();

        let res = denoise_48k_rnnoise(&noisy);
        let denoised = res
            .denoised_48k
            .expect("noisy speech should engage RNNoise");
        assert_eq!(denoised.len(), noisy.len());
        assert!(denoised.iter().all(|v| v.is_finite()));

        let noise_before = slice_rms(&noisy[10_000..40_000]);
        let noise_after = slice_rms(&denoised[10_000..40_000]);
        // True zero-mean broadband white noise should drop by >6 dB (~7.2 dB observed).
        assert!(
            noise_after < noise_before * 0.5,
            "expected >6 dB noise floor reduction: before={noise_before:.4}, after={noise_after:.4}"
        );

        // Cross-correlation lag check over [-700, 700] rules out any 480-sample frame shift.
        let win_start = lead + 10_000;
        let win_len = 24_000;
        let mut best_lag = 0isize;
        let mut best_corr = f64::NEG_INFINITY;
        for lag in -700isize..=700 {
            let mut dot = 0.0f64;
            for i in 0..win_len {
                let d_idx = (win_start as isize + i as isize + lag) as usize;
                dot += f64::from(sig[win_start + i]) * f64::from(denoised[d_idx]);
            }
            if dot > best_corr {
                best_corr = dot;
                best_lag = lag;
            }
        }
        assert!(
            best_lag.abs() < 120,
            "expected alignment within <120 samples (no 480-sample shift), got lag={best_lag}"
        );

        // Final partial (<480 sample) tail frame must retain significant voiced energy.
        let tail_ref_rms = slice_rms(&sig[sig.len() - rem..]);
        let tail_out_rms = slice_rms(&denoised[denoised.len() - rem..]);
        assert!(
            tail_ref_rms > 0.05 && tail_out_rms > tail_ref_rms * 0.25,
            "partial tail frame dropped or zeroed: ref={tail_ref_rms:.4}, out={tail_out_rms:.4}"
        );
    }

    #[test]
    fn denoise_48k_bypasses_studio_clean_speech_above_25db_snr() {
        let sr = 48_000u32;
        let mut clean = vec![0.0f32; sr as usize];
        clean.extend(voiced_harmonic_segment(sr, 2.0, 0.40, 175.0));
        clean.extend(vec![0.0f32; sr as usize]);
        // Ultra-low room tone (-60 dB below speech)
        let floor = deterministic_noise(clean.len(), 0.0005);
        let input: Vec<f32> = clean.iter().zip(floor.iter()).map(|(a, b)| a + b).collect();

        let res = denoise_48k_rnnoise(&input);
        let snr = res.estimated_snr_db.expect("expected SNR estimate on clean speech");
        assert!(snr >= CLEAN_SNR_BYPASS_DB, "expected clean SNR >= 25 dB, got {snr:.1}");
        assert!(res.denoised_48k.is_none(), "studio-clean clip must bypass RNNoise");
    }

    #[test]
    fn rnnoise_gate_bypasses_low_vad_no_noise_floor_and_energy_collapse() {
        // Isolated single-frame VAD peak / insufficient speech frames -> bypass
        assert_eq!(should_apply_rnnoise(1, 50, 0.12, 0.02, 0.10), (None, false));
        assert_eq!(
            should_apply_rnnoise(MIN_SNR_SPEECH_FRAMES - 1, 50, 0.12, 0.02, 0.10),
            (None, false)
        );
        // Continuous dry speech with insufficient noise-floor frames -> bypass
        assert_eq!(should_apply_rnnoise(100, 0, 0.20, 0.0, 0.18), (None, false));
        assert_eq!(
            should_apply_rnnoise(100, MIN_SNR_NOISE_FRAMES - 1, 0.20, 0.001, 0.18),
            (None, false)
        );
        // Reliable SNR < 25 dB but speech-frame RMS collapses below 0.25x -> bypass
        let (snr, apply) = should_apply_rnnoise(50, 50, 0.20, 0.04, 0.04);
        assert!(snr.is_some_and(|v| v < CLEAN_SNR_BYPASS_DB));
        assert!(!apply, "severe speech-frame RMS collapse must fall back to dry");
        // Reliable SNR < 25 dB with healthy speech retention -> apply
        let (snr_ok, apply_ok) = should_apply_rnnoise(50, 50, 0.20, 0.04, 0.16);
        assert!(snr_ok.is_some_and(|v| v < CLEAN_SNR_BYPASS_DB));
        assert!(apply_ok);
    }

    #[test]
    fn denoise_48k_bypasses_continuous_dry_speech_without_noise_floor() {
        let sr = 48_000u32;
        let seg = voiced_harmonic_segment(sr, 2.5, 0.35, 170.0);
        let res = denoise_48k_rnnoise(&seg);
        assert!(
            res.denoised_48k.is_none(),
            "continuous dry speech without noise-floor frames must bypass RNNoise"
        );
    }

    #[test]
    fn denoise_16k_bypass_matches_non_denoised_output_bit_for_bit() {
        let sr = 16_000u32;
        // 16 kHz dry speech with prominent 7 kHz component so any redundant 16->48->16 resample
        // would measurably attenuate the high-frequency band.
        let n = (sr as f32 * 2.5) as usize;
        let sig: Vec<f32> = (0..n)
            .map(|i| {
                let t = i as f32 / sr as f32;
                let speech = 0.22 * (2.0 * std::f32::consts::PI * 220.0 * t).sin();
                let hf_7k = 0.12 * (2.0 * std::f32::consts::PI * 7_000.0 * t).sin();
                (speech + hf_7k).clamp(-1.0, 1.0)
            })
            .collect();
        let raw = to_i16(&sig);

        let (out_off, stats_off) = preprocess_reference_pcm16_with_options(
            &raw,
            sr,
            sr,
            2560,
            30,
            RefAudioOptions { denoise: false },
        )
        .expect("denoise=false ok");
        let (out_on, stats_on) = preprocess_reference_pcm16_with_options(
            &raw,
            sr,
            sr,
            2560,
            30,
            RefAudioOptions { denoise: true },
        )
        .expect("denoise=true ok");

        assert!(!stats_off.denoised);
        assert!(!stats_on.denoised, "16 kHz dry signal should bypass RNNoise");
        assert_eq!(out_on, out_off, "bypassed 16 kHz path must skip 16->48->16 resampling");
    }

    #[test]
    fn denoise_pipeline_handles_pure_sine_without_wiping_out_signal() {
        let raw = sine_i16(16_000, 2.5, 0.25, 300.0);
        let (out, stats) = preprocess_reference_pcm16_with_options(
            &raw,
            16_000,
            16_000,
            2560,
            30,
            RefAudioOptions { denoise: true },
        )
        .expect("pure sine with denoise must not fail or collapse");
        assert!(!stats.denoised);
        assert!(out.len() >= MIN_REF_PATCHES * 2560);
        assert!(slice_rms(&out) > 0.05);
        assert!(out.iter().all(|v| v.is_finite()));
        assert!((stats.output_secs - out.len() as f32 / 16_000.0).abs() < 1e-4);
    }

    #[test]
    fn long_reference_with_silence_valleys_avoids_mid_word_cut_and_fades_edges() {
        let sr = 16_000u32;
        // Three 2.1s voiced utterances separated by 0.5s silent pauses (total trimmed ~6.62s > 4.80s).
        // Ideal span is two full utterances + one compressed pause (~4.36s <= 4.80s).
        let mut raw = Vec::new();
        raw.extend(to_i16(&voiced_harmonic_segment(sr, 2.1, 0.30, 170.0)));
        raw.extend(vec![0i16; 8_000]);
        raw.extend(to_i16(&voiced_harmonic_segment(sr, 2.1, 0.30, 185.0)));
        raw.extend(vec![0i16; 8_000]);
        raw.extend(to_i16(&voiced_harmonic_segment(sr, 2.1, 0.30, 195.0)));

        let max_patches = 30;
        let patch_samples = 2560; // 4.80 s max
        let (out, stats) =
            preprocess_reference_pcm16(&raw, sr, sr, patch_samples, max_patches)
                .expect("preprocess ok");
        let max_samples = max_patches * patch_samples;
        assert!(out.len() <= max_samples);
        assert!(
            out.len() >= (2.8 * sr as f32) as usize,
            "expected substantial complete span, got {:.2}s",
            stats.output_secs
        );
        // Should be strictly shorter than max_samples because it snapped to a silence valley!
        assert!(
            out.len() < max_samples,
            "expected boundary-aligned span (<4.80s), got {} samples",
            out.len()
        );
        // Endpoints must be faded smoothly to zero.
        assert!(out[0].abs() < 1e-6);
        assert!(out[out.len() - 1].abs() < 1e-6);
        // Adjacent samples near the ends must not exhibit a hard step.
        assert!((out[1] - out[0]).abs() < 0.02);
        assert!((out[out.len() - 1] - out[out.len() - 2]).abs() < 0.02);
    }

    #[test]
    fn continuous_speech_fallback_snaps_near_local_energy_valley() {
        let sr = 16_000u32;
        // 4.92 s continuous clip so `best_start = 0, best_end = 4.80 s` is the sole sliding window
        // (step = 0.16 s), and a brief 40 ms dip at 4.74 s is strictly within the +/- 100 ms snap radius.
        let n = (sr as f32 * 4.92) as usize;
        let mut sig: Vec<f32> = (0..n)
            .map(|i| 0.30 * (2.0 * std::f32::consts::PI * 220.0 * i as f32 / sr as f32).sin())
            .collect();
        let dip_center = (4.74 * sr as f32) as usize;
        for s in &mut sig[dip_center - 320..dip_center + 320] {
            *s *= 0.05;
        }
        let raw = to_i16(&sig);
        let max_samples = 30 * 2560; // 4.80 s
        let (out, _) = preprocess_reference_pcm16(&raw, sr, sr, 2560, 30).expect("preprocess ok");
        assert!(out.len() <= max_samples);
        assert!(
            out.len() < max_samples,
            "expected fallback end edge to snap left into local energy valley, got {}",
            out.len()
        );
        assert!(out[0].abs() < 1e-6);
        assert!(out[out.len() - 1].abs() < 1e-6);
    }
}
