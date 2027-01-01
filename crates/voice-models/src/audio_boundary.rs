//! Model-agnostic streaming audio boundary assembly shared across TTS pipelines.
//!
//! Pipeline per chunk:
//! 1. Resample native PCM (`StreamingResampler`) to `output_hz`.
//! 2. Normalize leading/trailing dead air with zero-crossing cosine fades (`StreamingSilenceTrimmer`).
//! 3. Optional pitch-preserving time-stretch (`SonicStreamScaler`) when `speech_rate != 1.0`.
//! 4. Gain-limited PCM16-LE encoding (`f32_to_pcm16_le_with_gain_limit`).
//! 5. Semantic inter-chunk silence scaled nonlinearly by playback rate (`scale_pause_ms`).

use voice_contract::TtsError;
use voice_dsp::{
    f32_to_pcm16_le_with_gain_limit, is_low_energy_silence, scale_pause_ms,
    BoundedLoudnessLeveler, SonicStreamScaler, StreamingResampler, StreamingSilenceTrimmer,
};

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

struct TailSilenceTracker {
    frame_len: usize,
    remainder: Vec<f32>,
    tail_silence_samples: usize,
    saw_active: bool,
}

impl TailSilenceTracker {
    fn new(output_hz: u32) -> Self {
        Self {
            frame_len: (output_hz as usize / 100).max(1),
            remainder: Vec::new(),
            tail_silence_samples: 0,
            saw_active: false,
        }
    }

    fn observe_frame(&mut self, frame: &[f32]) {
        if is_low_energy_silence(frame) {
            if self.saw_active {
                self.tail_silence_samples =
                    self.tail_silence_samples.saturating_add(frame.len());
            }
        } else {
            self.saw_active = true;
            self.tail_silence_samples = 0;
        }
    }

    fn push(&mut self, samples: &[f32]) {
        if samples.is_empty() {
            return;
        }
        let mut idx = 0usize;
        if !self.remainder.is_empty() {
            let need = self.frame_len - self.remainder.len();
            let take = need.min(samples.len());
            self.remainder.extend_from_slice(&samples[..take]);
            idx += take;
            if self.remainder.len() == self.frame_len {
                let frame = std::mem::take(&mut self.remainder);
                self.observe_frame(&frame);
            }
        }
        while idx + self.frame_len <= samples.len() {
            let frame = &samples[idx..idx + self.frame_len];
            self.observe_frame(frame);
            idx += self.frame_len;
        }
        if idx < samples.len() {
            self.remainder.extend_from_slice(&samples[idx..]);
        }
    }

    fn finish(&mut self) -> usize {
        if !self.remainder.is_empty() {
            let rem = std::mem::take(&mut self.remainder);
            self.observe_frame(&rem);
        }
        if self.saw_active {
            self.tail_silence_samples
        } else {
            0
        }
    }

    fn reset(&mut self) {
        self.remainder.clear();
        self.tail_silence_samples = 0;
        self.saw_active = false;
    }
}

/// Loudness leveling policy for [`AudioBoundaryAssembler`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoudnessMode {
    /// Bypass leveling completely: zero gain modification, zero limiter intervention, and zero
    /// extra frame buffering delay (used for short single-chunk utterances and self-checks).
    Bypass,
    /// Streaming bounded audiobook loudness leveling (`-21 dBFS` target, `±6 dB` clamp,
    /// active-speech gated) to keep multi-chunk / audiobook streams consistent across chunks.
    AudiobookBounded,
}

impl LoudnessMode {
    /// Unified stream-plan policy shared across TTS pipelines:
    /// - Public self-check probes always bypass leveling so diagnostics inspect raw acoustics.
    /// - Multi-chunk reading/audiobook streams (`planned_chunks > 1`) enable bounded leveling.
    /// - Single-chunk short utterances bypass leveling to preserve original PCM bit-for-bit.
    pub fn for_stream_plan(planned_chunks: usize, is_self_check: bool) -> Self {
        if !is_self_check && planned_chunks > 1 {
            Self::AudiobookBounded
        } else {
            Self::Bypass
        }
    }
}

pub struct AudioBoundaryAssembler {
    resampler: StreamingResampler,
    trimmer: StreamingSilenceTrimmer,
    scaler: SonicStreamScaler,
    tail_tracker: TailSilenceTracker,
    leveler: Option<BoundedLoudnessLeveler>,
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
            tail_tracker: TailSilenceTracker::new(output_hz),
            leveler: None,
            output_hz,
            speech_rate: rate,
            use_rate: (rate - 1.0).abs() >= 1e-3,
        }
    }

    /// Configure streaming loudness leveling according to [`LoudnessMode`].
    ///
    /// When [`LoudnessMode::AudiobookBounded`] is active, the leveler owns gain adjustment and
    /// C1 soft peak limiting; any manual `gain_db` passed to `push_native` / `finish_chunk*` is
    /// bypassed to avoid double-boost stacking (`> 6 dB`) or double soft-limiting.
    pub fn with_loudness_mode(mut self, mode: LoudnessMode) -> Self {
        self.leveler = match mode {
            LoudnessMode::Bypass => None,
            LoudnessMode::AudiobookBounded => {
                Some(BoundedLoudnessLeveler::new(self.output_hz as usize))
            }
        };
        self
    }

    /// Active loudness leveling mode for this assembler.
    pub fn loudness_mode(&self) -> LoudnessMode {
        if self.leveler.is_some() {
            LoudnessMode::AudiobookBounded
        } else {
            LoudnessMode::Bypass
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
        // Track tail silence before loudness leveling so silence accounting stays invariant to gain.
        self.tail_tracker.push(&scaled);
        let (leveled, effective_gain_db) = match self.leveler.as_mut() {
            Some(leveler) => (leveler.push(&scaled), 0.0),
            None => (scaled, gain_db),
        };
        emit_pcm16(&leveled, effective_gain_db, emit)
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
    /// pause duration (`0..=1500 ms`) minus any already-emitted post-DSP tail silence beyond the
    /// normal ~30 ms release baseline, and reset per-chunk DSP state for the next chunk.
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
        self.tail_tracker.push(&out_tail);
        let emitted_tail_silence_samples = self.tail_tracker.finish();
        let (leveled_tail, effective_gain_db) = match self.leveler.as_mut() {
            Some(leveler) => {
                let mut out = leveler.push(&out_tail);
                out.extend(leveler.flush_chunk());
                (out, 0.0)
            }
            None => (out_tail, gain_db),
        };
        emit_pcm16(&leveled_tail, effective_gain_db, emit)?;

        let clamped_ms = pause_ms.min(MAX_PAUSE_MS) as usize;
        let scaled_ms = scale_pause_ms(clamped_ms, pause_scale_rate);
        let pause_samples = (self.output_hz as usize * scaled_ms) / 1000;
        let baseline_release_samples = (self.output_hz as usize * 30) / 1000;
        let excess_tail = emitted_tail_silence_samples.saturating_sub(baseline_release_samples);
        let effective_pause_samples = pause_samples.saturating_sub(excess_tail);
        if effective_pause_samples > 0 {
            emit(vec![0u8; effective_pause_samples * AUDIO_BYTES_PER_SAMPLE])?;
        }

        // Reset per-chunk DSP state while preserving the learned loudness envelope across chunks
        // of the same stream.
        self.reset_chunk_dsp();
        Ok(())
    }

    fn reset_chunk_dsp(&mut self) {
        self.resampler.reset();
        self.trimmer.reset();
        self.scaler.reset();
        self.tail_tracker.reset();
    }

    pub fn reset(&mut self) {
        self.reset_chunk_dsp();
        if let Some(leveler) = self.leveler.as_mut() {
            leveler.reset();
        }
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

    fn pcm16_to_f32(bytes: &[u8]) -> Vec<f32> {
        bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&[lo, hi]| i16::from_le_bytes([lo, hi]) as f32 / i16::MAX as f32)
            .collect()
    }

    /// Measure contiguous low-energy silence gaps (in ms) between active speech segments.
    fn measure_silence_gaps_ms(pcm_bytes: &[u8], sr: u32) -> Vec<usize> {
        let samples = pcm16_to_f32(pcm_bytes);
        let frame_len = (sr as usize / 100).max(1); // 10 ms
        let active: Vec<bool> = samples
            .chunks(frame_len)
            .map(|f| !is_low_energy_silence(f))
            .collect();
        let mut gaps = Vec::new();
        let mut i = 0usize;
        while i < active.len() && !active[i] {
            i += 1;
        }
        while i < active.len() {
            while i < active.len() && active[i] {
                i += 1;
            }
            let start = i;
            while i < active.len() && !active[i] {
                i += 1;
            }
            if i < active.len() && i > start {
                gaps.push((i - start) * 10);
            }
        }
        gaps
    }

    #[test]
    fn deducts_overflow_tail_silence_from_sentence_pause() {
        let sr = 24_000u32;
        let ms = |n: usize| (sr as usize * n) / 1000;

        // Baseline normal chunk (200 ms speech + 100 ms tail) + Sentence (180 ms).
        let mut normal = voiced_sine(sr, 200, 440.0, 0.4);
        normal.extend(std::iter::repeat_n(0.0f32, ms(100)));
        let normal_samples = collect_bytes(&normal, sr, 1.0, BreakKind::Sentence).len() / 2;

        // Overflow chunk (200 ms speech + 320 ms tail) + Sentence (180 ms).
        let mut overflow = voiced_sine(sr, 200, 440.0, 0.4);
        overflow.extend(std::iter::repeat_n(0.0f32, ms(320)));
        let overflow_samples = collect_bytes(&overflow, sr, 1.0, BreakKind::Sentence).len() / 2;

        // Without budget deduction, 320 ms tail overflows 140 ms + 180 ms pause = +140 ms longer.
        // With deduction, total output matches the normal sentence within ±15 ms!
        assert!(
            overflow_samples.abs_diff(normal_samples) <= ms(15),
            "overflow_samples={overflow_samples} ({:.1}ms) vs normal_samples={normal_samples} ({:.1}ms)",
            overflow_samples as f32 * 1000.0 / sr as f32,
            normal_samples as f32 * 1000.0 / sr as f32
        );
    }

    #[test]
    fn caps_runaway_800ms_tail_and_deducts_sentence_pause() {
        let sr = 24_000u32;
        let ms = |n: usize| (sr as usize * n) / 1000;

        let mut runaway = voiced_sine(sr, 200, 440.0, 0.4);
        runaway.extend(std::iter::repeat_n(0.0f32, ms(800)));

        // Compare Clause (45 ms): injects strictly 0 extra pause (identical to End).
        let clause_len = collect_bytes(&runaway, sr, 1.0, BreakKind::Clause).len() / 2;
        let end_len = collect_bytes(&runaway, sr, 1.0, BreakKind::End).len() / 2;
        assert_eq!(clause_len, end_len, "runaway tail must inject 0 pause for Clause");

        // Sentence (180 ms): trimmer clamps 800 ms tail to ~185 ms, and budget deduction brings
        // the total chunk length right back to a normal sentence (~200 ms + ~25 ms + 180 ms = 405 ms).
        let sent_len = collect_bytes(&runaway, sr, 1.0, BreakKind::Sentence).len() / 2;
        let expected_sent = ms(200 + 25 + 180);
        assert!(
            sent_len.abs_diff(expected_sent) <= ms(15),
            "runaway sent_len={sent_len} ({:.1}ms) vs expected={expected_sent} (~405ms)",
            sent_len as f32 * 1000.0 / sr as f32
        );
    }

    #[test]
    fn deducts_post_sonic_tail_silence_at_15x_speech_rate() {
        let sr = 24_000u32;
        let ms = |n: usize| (sr as usize * n) / 1000;

        let mut normal = voiced_sine(sr, 300, 330.0, 0.4);
        normal.extend(std::iter::repeat_n(0.0f32, ms(80)));
        let normal_len = collect_bytes(&normal, sr, 1.5, BreakKind::Sentence).len() / 2;

        let mut overflow = voiced_sine(sr, 300, 330.0, 0.4);
        overflow.extend(std::iter::repeat_n(0.0f32, ms(320)));
        let overflow_len = collect_bytes(&overflow, sr, 1.5, BreakKind::Sentence).len() / 2;

        // Post-Sonic tail accounting must accurately deduct overflow from the rate-scaled pause
        // (104 ms at 1.5x) so the overflow chunk stays tightly aligned with the normal chunk.
        assert!(
            overflow_len.abs_diff(normal_len) <= ms(25),
            "1.5x overflow_len={overflow_len} ({:.1}ms) vs normal_len={normal_len} ({:.1}ms)",
            overflow_len as f32 * 1000.0 / sr as f32,
            normal_len as f32 * 1000.0 / sr as f32
        );
    }

    #[test]
    fn consecutive_mixed_chunks_produce_deterministic_acoustic_gaps() {
        let sr = 24_000u32;
        let ms = |n: usize| (sr as usize * n) / 1000;

        let make_chunk = |lead_ms: usize, speech_ms: usize, tail_ms: usize, freq: f32| {
            let mut v = vec![0.0f32; ms(lead_ms)];
            v.extend_from_slice(&voiced_sine(sr, speech_ms, freq, 0.4));
            v.extend(std::iter::repeat_n(0.0f32, ms(tail_ms)));
            v
        };

        let chunks = [
            make_chunk(60, 200, 100, 260.0),  // normal
            make_chunk(350, 200, 100, 320.0), // 350 ms leading dead air
            make_chunk(60, 200, 350, 380.0),  // 350 ms trailing dead air
            make_chunk(350, 200, 100, 440.0), // 350 ms leading after 350 ms trailing!
        ];

        let mut asm = AudioBoundaryAssembler::new(sr, sr, 1.0);
        let mut obs = NoopBoundaryObserver;
        let mut stream = Vec::new();

        for (idx, chunk) in chunks.iter().enumerate() {
            let bk = if idx + 1 == chunks.len() {
                BreakKind::End
            } else {
                BreakKind::Sentence
            };
            // Push in odd streaming slice sizes to exercise TailSilenceTracker remainder carry-over.
            for part in chunk.chunks(193) {
                asm.push_native(part, 0.0, &mut obs, &mut |b| {
                    stream.extend_from_slice(&b);
                    Ok(())
                })
                .unwrap();
            }
            asm.finish_chunk(bk, 1.0, 0.0, &mut obs, &mut |b| {
                stream.extend_from_slice(&b);
                Ok(())
            })
            .unwrap();
        }

        let gaps_ms = measure_silence_gaps_ms(&stream, sr);
        assert_eq!(gaps_ms.len(), 3, "expected 3 inter-chunk gaps, got {gaps_ms:?}");
        // All 3 sentence gaps must land tightly around ~250 ms (25 ms release + 180 ms pause + 45 ms pre-roll).
        for (i, &g) in gaps_ms.iter().enumerate() {
            assert!(
                (230..=275).contains(&g),
                "gap[{i}] = {g} ms outside expected [230, 275] ms (all gaps={gaps_ms:?})"
            );
        }
    }

    #[test]
    fn short_sub_threshold_whisper_preserves_full_semantic_pause() {
        let sr = 24_000u32;
        let ms = |n: usize| (sr as usize * n) / 1000;
        // 160 ms sub-threshold whisper preserved by StreamingSilenceTrimmer must NOT be miscounted
        // as post-speech trailing silence that eats its BreakKind::Sentence (180 ms) pause.
        let whisper: Vec<f32> = (0..ms(160))
            .map(|i| 0.001 * (std::f32::consts::TAU * 250.0 * i as f32 / sr as f32).sin())
            .collect();

        let base_len = collect_bytes(&whisper, sr, 1.0, BreakKind::End).len() / 2;
        let sentence_len = collect_bytes(&whisper, sr, 1.0, BreakKind::Sentence).len() / 2;
        assert_eq!(base_len, ms(160));
        assert_eq!(
            sentence_len - base_len,
            ms(BreakKind::Sentence.default_pause_ms() as usize),
            "whisper pause was eaten by tail-silence accounting"
        );
    }

    #[test]
    fn loudness_mode_stream_plan_bypasses_single_chunk_and_self_check() {
        assert_eq!(LoudnessMode::for_stream_plan(0, false), LoudnessMode::Bypass);
        assert_eq!(LoudnessMode::for_stream_plan(1, false), LoudnessMode::Bypass);
        assert_eq!(
            LoudnessMode::for_stream_plan(2, false),
            LoudnessMode::AudiobookBounded
        );
        assert_eq!(LoudnessMode::for_stream_plan(2, true), LoudnessMode::Bypass);
        assert_eq!(LoudnessMode::for_stream_plan(8, true), LoudnessMode::Bypass);

        let sr = 24_000u32;
        let sub_frame = voiced_sine(sr, 10, 300.0, 0.25);
        let mut raw = AudioBoundaryAssembler::new(sr, sr, 1.0);
        let mut bypass =
            AudioBoundaryAssembler::new(sr, sr, 1.0).with_loudness_mode(LoudnessMode::Bypass);
        assert_eq!(bypass.loudness_mode(), LoudnessMode::Bypass);

        let mut obs = NoopBoundaryObserver;
        let mut raw_bytes = Vec::new();
        let mut bypass_bytes = Vec::new();
        raw.push_native(&sub_frame, 0.0, &mut obs, &mut |b| {
            raw_bytes.extend_from_slice(&b);
            Ok(())
        })
        .unwrap();
        bypass
            .push_native(&sub_frame, 0.0, &mut obs, &mut |b| {
                bypass_bytes.extend_from_slice(&b);
                Ok(())
            })
            .unwrap();
        // Bypass mode introduces zero <20 ms frame buffering and matches raw PCM bit-for-bit.
        assert_eq!(bypass_bytes, raw_bytes);
        raw.finish_chunk(BreakKind::End, 1.0, 0.0, &mut obs, &mut |b| {
            raw_bytes.extend_from_slice(&b);
            Ok(())
        })
        .unwrap();
        bypass
            .finish_chunk(BreakKind::End, 1.0, 0.0, &mut obs, &mut |b| {
                bypass_bytes.extend_from_slice(&b);
                Ok(())
            })
            .unwrap();
        assert_eq!(bypass_bytes, raw_bytes);
    }

    #[test]
    fn audiobook_loudness_leveling_converges_chunks_and_preserves_pauses() {
        let sr = 24_000u32;
        let ms = |n: usize| (sr as usize * n) / 1000;
        let rms_dbfs = |s: &[f32]| -> f32 {
            let msq = s.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>() / s.len().max(1) as f64;
            (10.0 * msq.max(1e-12).log10()) as f32
        };

        // Quiet (-26 dBFS) vs loud (-16 dBFS) speech chunks with trailing silence.
        let amp_quiet = 10.0_f32.powf(-26.0 / 20.0) * std::f32::consts::SQRT_2;
        let amp_loud = 10.0_f32.powf(-16.0 / 20.0) * std::f32::consts::SQRT_2;
        let mut quiet_chunk = voiced_sine(sr, 900, 260.0, amp_quiet);
        quiet_chunk.extend(std::iter::repeat_n(0.0f32, ms(100)));
        let mut loud_chunk = voiced_sine(sr, 900, 310.0, amp_loud);
        loud_chunk.extend(std::iter::repeat_n(0.0f32, ms(100)));

        let run_stream = |chunk: &[f32], mode: LoudnessMode| -> Vec<u8> {
            let mut asm = AudioBoundaryAssembler::new(sr, sr, 1.0).with_loudness_mode(mode);
            let mut obs = NoopBoundaryObserver;
            let mut out = Vec::new();
            for part in chunk.chunks(317) {
                asm.push_native(part, 0.0, &mut obs, &mut |b| {
                    out.extend_from_slice(&b);
                    Ok(())
                })
                .unwrap();
            }
            asm.finish_chunk(BreakKind::Sentence, 1.0, 0.0, &mut obs, &mut |b| {
                out.extend_from_slice(&b);
                Ok(())
            })
            .unwrap();
            out
        };

        let quiet_raw = run_stream(&quiet_chunk, LoudnessMode::Bypass);
        let quiet_lvl = run_stream(&quiet_chunk, LoudnessMode::AudiobookBounded);
        let loud_lvl = run_stream(&loud_chunk, LoudnessMode::AudiobookBounded);

        // Exact sample count and pause duration must stay invariant when leveling is enabled.
        assert_eq!(quiet_lvl.len(), quiet_raw.len());
        assert_eq!(loud_lvl.len(), quiet_raw.len());

        // Compare steady active slice [400 ms .. 850 ms] of both leveled outputs.
        let q_pcm = pcm16_to_f32(&quiet_lvl);
        let l_pcm = pcm16_to_f32(&loud_lvl);
        let q_db = rms_dbfs(&q_pcm[ms(400)..ms(850)]);
        let l_db = rms_dbfs(&l_pcm[ms(400)..ms(850)]);
        assert!((q_db - (-21.0)).abs() < 0.6, "quiet leveled={q_db:.2} dBFS");
        assert!((l_db - (-21.0)).abs() < 0.6, "loud leveled={l_db:.2} dBFS");
        assert!((q_db - l_db).abs() < 0.6, "spread={:.2} dB", (q_db - l_db).abs());

        // Consecutive chunks inside one stream keep the learned gain; explicit reset() clears it.
        let mut asm = AudioBoundaryAssembler::new(sr, sr, 1.0)
            .with_loudness_mode(LoudnessMode::AudiobookBounded);
        assert_eq!(asm.loudness_mode(), LoudnessMode::AudiobookBounded);
        let mut obs = NoopBoundaryObserver;
        let mut first = Vec::new();
        let mut second = Vec::new();
        let mut after_reset = Vec::new();
        for (buf, do_reset) in [(&mut first, false), (&mut second, true), (&mut after_reset, false)] {
            asm.push_native(&quiet_chunk[..ms(600)], 0.0, &mut obs, &mut |b| {
                buf.extend_from_slice(&b);
                Ok(())
            })
            .unwrap();
            asm.finish_chunk(BreakKind::End, 1.0, 0.0, &mut obs, &mut |b| {
                buf.extend_from_slice(&b);
                Ok(())
            })
            .unwrap();
            if do_reset {
                asm.reset();
            }
        }
        let first_head_db = rms_dbfs(&pcm16_to_f32(&first)[ms(20)..ms(120)]);
        let second_head_db = rms_dbfs(&pcm16_to_f32(&second)[ms(20)..ms(120)]);
        let reset_head_db = rms_dbfs(&pcm16_to_f32(&after_reset)[ms(20)..ms(120)]);
        assert!(
            second_head_db > first_head_db + 2.0,
            "second chunk head ({second_head_db:.2} dBFS) should inherit learned boost over cold first ({first_head_db:.2} dBFS)"
        );
        assert!(
            (reset_head_db - first_head_db).abs() < 0.1,
            "reset() must restore cold start ({reset_head_db:.2} vs {first_head_db:.2} dBFS)"
        );

        // Manual non-zero gain_db must not stack on top of active audiobook leveling.
        let mut stacked = Vec::new();
        let mut asm_stack = AudioBoundaryAssembler::new(sr, sr, 1.0)
            .with_loudness_mode(LoudnessMode::AudiobookBounded);
        asm_stack
            .push_native(&quiet_chunk, 6.0, &mut obs, &mut |b| {
                stacked.extend_from_slice(&b);
                Ok(())
            })
            .unwrap();
        asm_stack
            .finish_chunk(BreakKind::Sentence, 1.0, 6.0, &mut obs, &mut |b| {
                stacked.extend_from_slice(&b);
                Ok(())
            })
            .unwrap();
        assert_eq!(stacked, quiet_lvl, "manual gain_db must be bypassed when leveler is active");
    }
}
