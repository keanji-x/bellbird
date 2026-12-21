//! Reference audio preprocessing for high-quality zero-shot voice cloning (`VoxCPM2`).
//!
//! Prepares raw user-imported or microphone-recorded mono PCM16 audio into a clean,
//! loudness-normalized, silence-trimmed `16 kHz` float slice bounded to `<= max_patches`
//! (e.g., `30` patches = `4.80 s` for VoxCPM2), preventing silent starts, excessive dead air, or
//! volume extremes from degrading reference timbre quality.

use voice_contract::TtsError;

use voice_nn::resample::StreamingResampler;

/// Minimum and maximum supported input sample rates (Hz).
pub const MIN_INPUT_SAMPLE_RATE: u32 = 8_000;
pub const MAX_INPUT_SAMPLE_RATE: u32 = 192_000;

/// Cap raw input ingestion to 60 seconds so oversized audio files cannot cause unbounded RAM use.
pub const MAX_INPUT_DURATION_SECS: usize = 60;

/// Minimum effective speech duration after VAD trimming (6 patches = 0.96 s @ 16 kHz).
pub const MIN_REF_PATCHES: usize = 6;

/// Crossfade duration applied across compressed internal pause splices (milliseconds).
const PAUSE_XFADE_MS: usize = 8;

/// Target RMS level (`-20 dBFS`) and safe peak ceiling (`-0.9 dBFS`) after normalization.
const TARGET_SPEECH_RMS: f32 = 0.10;
const MAX_NORMALIZED_PEAK: f32 = 0.90;
const MIN_SILENCE_PEAK_RMS: f32 = 0.005;

/// Diagnostic summary returned alongside the preprocessed reference waveform.
#[derive(Debug, Clone, Copy)]
pub struct RefAudioStats {
    pub input_secs: f32,
    pub trimmed_secs: f32,
    pub output_secs: f32,
    pub speech_rms_before: f32,
    pub gain_applied: f32,
}

/// Preprocess mono PCM16 reference audio for `AudioVaeEncoder`:
/// 1. Validates sample rate & caps raw duration to 60 s.
/// 2. Converts `i16 -> f32` with DC-offset removal.
/// 3. Resamples to `target_sample_rate` (e.g. `16_000 Hz`) via windowed-sinc resampling.
/// 4. Trims leading/trailing silence and compresses long internal pauses (`> 360 ms -> 160 ms`)
///    using adaptive 20 ms energy VAD.
/// 5. Selects the cleanest contiguous `<= max_patches` (e.g. `4.80 s` for VoxCPM2) window if longer.
/// 6. Applies gentle RMS loudness normalization with strict peak clamping (`<= 0.90`).
pub fn preprocess_reference_pcm16(
    pcm_i16: &[i16],
    input_sample_rate: u32,
    target_sample_rate: u32,
    patch_samples: usize,
    max_patches: usize,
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

    // 1. i16 -> f32 + DC-offset removal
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

    // 2. Resample to target_sample_rate (16 kHz for VoxCPM2 AudioVAE encoder)
    let resampled = if input_sample_rate == target_sample_rate {
        mono
    } else {
        let mut rs = StreamingResampler::new(input_sample_rate, target_sample_rate);
        let mut out = rs.push(&mono, false);
        out.extend_from_slice(&rs.push(&[], true));
        out
    };

    // 3. Adaptive 20 ms energy VAD: trim outer silence & compress > 360 ms internal pauses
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
        let e: f32 = seg.iter().map(|&x| x * x).sum::<f32>() / (frame_len as f32);
        let r = e.sqrt();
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

    // Assemble trimmed waveform, compressing internal silent gaps > 18 frames (360 ms) to 8 frames (160 ms).
    let max_pause_frames = 18usize;
    let kept_pause_frames = 8usize;
    let mut trimmed = Vec::with_capacity((last_speech - first_speech + 1) * frame_len);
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
            append_pause(&mut trimmed, pause, take_frames * frame_len, fade_samples);
        }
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

    // 4. If trimmed speech exceeds `max_patches * patch_samples`, choose cleanest contiguous window.
    let max_samples = max_patches * patch_samples;
    let mut selected = if trimmed.len() <= max_samples {
        trimmed
    } else {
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
        trimmed[best_start..best_start + max_samples].to_vec()
    };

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
        },
    ))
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
        // 10s speech @ 16kHz -> capped cleanly to <= 32 patches (5.12s)
        let raw = sine_i16(16_000, 10.0, 0.25, 240.0);
        let (out, stats) =
            preprocess_reference_pcm16(&raw, 16_000, 16_000, 2560, 32).expect("preprocess ok");
        assert_eq!(out.len(), 32 * 2560);
        assert!((stats.output_secs - 5.12).abs() < 0.01);
    }
}
