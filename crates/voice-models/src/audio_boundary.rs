//! Model-agnostic streaming audio boundary assembly shared across TTS pipelines.
//!
//! Pipeline per chunk:
//! 1. Resample native PCM (`StreamingResampler`) to `output_hz`.
//! 2. Normalize leading/trailing dead air with zero-crossing cosine fades (`StreamingSilenceTrimmer`).
//! 3. Optional pitch-preserving time-stretch (`SonicStreamScaler`) when `speech_rate != 1.0`.
//! 4. Gain-limited PCM16-LE encoding (`f32_to_pcm16_le_with_gain_limit`).
//! 5. Semantic inter-chunk silence scaled nonlinearly by playback rate (`scale_pause_ms`).

use voice_contract::TtsError;
use voice_hal::dsp::{
    f32_to_pcm16_le_with_gain_limit, scale_pause_ms, SonicStreamScaler, StreamingSilenceTrimmer,
};
use voice_nn::resample::StreamingResampler;

use crate::text_frontend::BreakKind;

const AUDIO_BYTES_PER_SAMPLE: usize = 2;
const MAX_PAUSE_MS: u32 = 1500;

/// Optional lightweight observer invoked around resample and Sonic time-stretch stages
/// so pipelines can preserve stage telemetry without duplicating DSP logic.
pub trait BoundaryObserver {
    fn measure_resample<R>(&mut self, f: impl FnOnce() -> R) -> R {
        f()
    }

    fn measure_sonic<R>(&mut self, f: impl FnOnce() -> R) -> R {
        f()
    }
}

/// Zero-overhead observer for pipelines that do not record per-stage DSP timers.
pub struct NoopBoundaryObserver;

impl BoundaryObserver for NoopBoundaryObserver {}

pub struct AudioBoundaryAssembler {
    resampler: StreamingResampler,
    trimmer: StreamingSilenceTrimmer,
    scaler: SonicStreamScaler,
    output_hz: u32,
    speech_rate: f32,
    use_rate: bool,
}

impl AudioBoundaryAssembler {
    pub fn new(native_hz: u32, output_hz: u32, speech_rate: f32) -> Self {
        let rate = if speech_rate.is_finite() {
            speech_rate
        } else {
            1.0
        };
        Self {
            resampler: StreamingResampler::new(native_hz, output_hz),
            trimmer: StreamingSilenceTrimmer::new(output_hz as usize),
            scaler: SonicStreamScaler::new(output_hz as usize),
            output_hz,
            speech_rate: rate,
            use_rate: (rate - 1.0).abs() >= 1e-3,
        }
    }

    pub fn output_hz(&self) -> u32 {
        self.output_hz
    }

    pub fn push_native(
        &mut self,
        samples: &[f32],
        gain_db: f32,
        observer: &mut impl BoundaryObserver,
        emit: &mut impl FnMut(Vec<u8>) -> Result<(), TtsError>,
    ) -> Result<(), TtsError> {
        if samples.is_empty() {
            return Ok(());
        }
        let pcm = observer.measure_resample(|| self.resampler.convert(samples, false));
        let trimmed = self.trimmer.push(&pcm);
        let scaled = if self.use_rate {
            observer.measure_sonic(|| self.scaler.push(&trimmed, self.speech_rate))
        } else {
            trimmed
        };
        emit_pcm16(&scaled, gain_db, emit)
    }

    /// Flush all per-chunk DSP buffers, emit trailing PCM16, append the rate-scaled semantic
    /// pause defined by `break_after` (`BreakKind::End` always emits 0 ms), and reset state.
    pub fn finish_chunk(
        &mut self,
        break_after: BreakKind,
        pause_scale_rate: f32,
        gain_db: f32,
        observer: &mut impl BoundaryObserver,
        emit: &mut impl FnMut(Vec<u8>) -> Result<(), TtsError>,
    ) -> Result<(), TtsError> {
        self.finish_chunk_with_pause_ms(
            break_after.default_pause_ms(),
            pause_scale_rate,
            gain_db,
            observer,
            emit,
        )
    }

    /// Flush all per-chunk DSP buffers, emit trailing PCM16, append an explicit rate-scaled
    /// pause duration (`0..=1500 ms`), and reset per-chunk DSP state for the next chunk.
    pub fn finish_chunk_with_pause_ms(
        &mut self,
        pause_ms: u32,
        pause_scale_rate: f32,
        gain_db: f32,
        observer: &mut impl BoundaryObserver,
        emit: &mut impl FnMut(Vec<u8>) -> Result<(), TtsError>,
    ) -> Result<(), TtsError> {
        let tail = observer.measure_resample(|| self.resampler.convert(&[], true));
        let mut trimmed_tail = self.trimmer.push(&tail);
        trimmed_tail.extend_from_slice(&self.trimmer.flush());
        let out_tail = if self.use_rate {
            let mut s = observer.measure_sonic(|| self.scaler.push(&trimmed_tail, self.speech_rate));
            s.extend_from_slice(&observer.measure_sonic(|| self.scaler.flush(self.speech_rate)));
            s
        } else {
            trimmed_tail
        };
        emit_pcm16(&out_tail, gain_db, emit)?;

        let clamped_ms = pause_ms.min(MAX_PAUSE_MS) as usize;
        let scaled_ms = scale_pause_ms(clamped_ms, pause_scale_rate);
        let pause_samples = (self.output_hz as usize * scaled_ms) / 1000;
        if pause_samples > 0 {
            emit(vec![0u8; pause_samples * AUDIO_BYTES_PER_SAMPLE])?;
        }

        self.reset();
        Ok(())
    }

    pub fn reset(&mut self) {
        self.resampler.reset();
        self.trimmer.reset();
        self.scaler.reset();
    }
}

fn emit_pcm16(
    samples: &[f32],
    gain_db: f32,
    emit: &mut impl FnMut(Vec<u8>) -> Result<(), TtsError>,
) -> Result<(), TtsError> {
    if samples.is_empty() {
        return Ok(());
    }
    let mut bytes = vec![0u8; samples.len() * AUDIO_BYTES_PER_SAMPLE];
    let n = f32_to_pcm16_le_with_gain_limit(samples, gain_db, &mut bytes);
    bytes.truncate(n);
    if !bytes.is_empty() {
        emit(bytes)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn collect_bytes(samples: &[f32], sr: u32, rate: f32, break_after: BreakKind) -> Vec<u8> {
        let mut asm = AudioBoundaryAssembler::new(sr, sr, rate);
        let mut out = Vec::new();
        let mut obs = NoopBoundaryObserver;
        asm.push_native(samples, 0.0, &mut obs, &mut |b| {
            out.extend_from_slice(&b);
            Ok(())
        })
        .unwrap();
        asm.finish_chunk(break_after, rate, 0.0, &mut obs, &mut |b| {
            out.extend_from_slice(&b);
            Ok(())
        })
        .unwrap();
        out
    }

    fn voiced_sine(sr: u32, ms: usize, freq_hz: f32, amp: f32) -> Vec<f32> {
        let n = (sr as usize * ms) / 1000;
        (0..n)
            .map(|i| amp * (std::f32::consts::TAU * freq_hz * i as f32 / sr as f32).sin())
            .collect()
    }

    #[test]
    fn trims_leading_and_trailing_dead_air() {
        let sr = 24_000u32;
        // Within StreamingSilenceTrimmer's bounded windows (240 ms leading / 180 ms trailing).
        let mut sig = vec![0.0f32; (sr as usize * 200) / 1000];
        sig.extend_from_slice(&voiced_sine(sr, 200, 440.0, 0.4));
        sig.extend_from_slice(&vec![0.0f32; (sr as usize * 180) / 1000]);

        let pcm = collect_bytes(&sig, sr, 1.0, BreakKind::End);
        let out_samples = pcm.len() / 2;
        // Original is 580 ms (13,920 samples); trimmed should be ~270 ms (45 ms pre-roll + 200 ms + 25 ms).
        let expected = (sr as usize * 270) / 1000;
        let tol = (sr as usize * 15) / 1000;
        assert!(
            out_samples.abs_diff(expected) <= tol,
            "out_samples={out_samples}, expected={expected}"
        );
    }

    #[test]
    fn emits_exact_break_kind_pauses_and_scales_with_rate() {
        let sr = 24_000u32;
        let tone = voiced_sine(sr, 200, 440.0, 0.4);
        let base_len = collect_bytes(&tone, sr, 1.0, BreakKind::End).len() / 2;

        for bk in [
            BreakKind::Clause,
            BreakKind::Sentence,
            BreakKind::Expressive,
            BreakKind::DialogueTurn,
            BreakKind::Paragraph,
        ] {
            let total = collect_bytes(&tone, sr, 1.0, bk).len() / 2;
            let expected_pause = (sr as usize * bk.default_pause_ms() as usize) / 1000;
            assert_eq!(total - base_len, expected_pause, "break={bk:?}");
        }

        // At 1.5x, pause must be compressed via `scale_pause_ms`.
        let mut asm = AudioBoundaryAssembler::new(sr, sr, 1.0);
        let mut obs = NoopBoundaryObserver;
        let mut pause_only = Vec::new();
        asm.finish_chunk(BreakKind::Paragraph, 1.5, 0.0, &mut obs, &mut |b| {
            pause_only.extend_from_slice(&b);
            Ok(())
        })
        .unwrap();
        let expected_15 = (sr as usize * scale_pause_ms(420, 1.5)) / 1000;
        assert_eq!(pause_only.len() / 2, expected_15);
    }

    #[test]
    fn reset_isolates_consecutive_chunks_and_gain_limiter_prevents_wrap() {
        let sr = 24_000u32;
        let loud = voiced_sine(sr, 120, 300.0, 0.9);

        let mut asm = AudioBoundaryAssembler::new(sr, sr, 1.0);
        let mut obs = NoopBoundaryObserver;
        let mut chunk1 = Vec::new();
        let mut chunk2 = Vec::new();

        asm.push_native(&loud, 12.0, &mut obs, &mut |b| {
            chunk1.extend_from_slice(&b);
            Ok(())
        })
        .unwrap();
        asm.finish_chunk_with_pause_ms(0, 1.0, 12.0, &mut obs, &mut |b| {
            chunk1.extend_from_slice(&b);
            Ok(())
        })
        .unwrap();

        asm.push_native(&loud, 12.0, &mut obs, &mut |b| {
            chunk2.extend_from_slice(&b);
            Ok(())
        })
        .unwrap();
        asm.finish_chunk_with_pause_ms(0, 1.0, 12.0, &mut obs, &mut |b| {
            chunk2.extend_from_slice(&b);
            Ok(())
        })
        .unwrap();

        assert_eq!(chunk1, chunk2);
        assert!(!chunk1.is_empty());
        // Gain-limited PCM16 must never wrap to i16::MIN on overflow.
        let mut peak = 0u16;
        for &[lo, hi] in chunk1.as_chunks::<2>().0 {
            let s = i16::from_le_bytes([lo, hi]);
            assert_ne!(s, i16::MIN);
            peak = peak.max(s.unsigned_abs());
        }
        // Loud +12dB sine should hit the limiter cleanly near full scale.
        assert!(peak >= 30_000, "peak={peak}");
    }
}
