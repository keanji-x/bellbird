//! Day 1 Mock Pipeline for zero-blocking parallel Track B development.
//!
//! Generates clean, pleasant 24kHz PCM syllable envelopes proportional to text length,
//! voice identity, and speech_rate, with instantaneous `< 1ms` `CancelToken` responsiveness.

use std::any::Any;
use std::f32::consts::TAU;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::Arc;
use voice_contract::{
    CancelToken, ChunkMeta, SynthesisRequest, ThermalLevel, TtsError, VoiceInfo,
    AUDIO_BYTES_PER_SAMPLE, AUDIO_SAMPLE_RATE,
};
use voice_runtime::{
    LoadedModel, MemoryFootprint, ModelFactory, ModelLoadRequest, NpuPolicy, ResidencyState,
};

use crate::{BatchChunkMeta, BatchPcmStream, BatchSynthesisPipeline, PcmStream, VoicePipeline};

pub struct MockPipeline {
    voices: Vec<VoiceInfo>,
    model_id: String,
    npu_policy: NpuPolicy,
    residency: AtomicU8,
}

impl Default for MockPipeline {
    fn default() -> Self {
        Self::new()
    }
}

impl MockPipeline {
    pub fn new() -> Self {
        Self {
            voices: vec![
                VoiceInfo {
                    voice_id: "zh_narrator_calm".into(),
                    display_name: "沉稳男旁白（悬疑 / 历史）".into(),
                    language_tag: "zh-CN".into(),
                    preview_text: "夜色如墨，风穿过青石长街，远处的灯笼在雨雾里轻轻摇晃。".into(),
                },
                VoiceInfo {
                    voice_id: "zh_story_warm".into(),
                    display_name: "温润女播音（文学 / 都市）".into(),
                    language_tag: "zh-CN".into(),
                    preview_text: "那年秋天的风总是来得很轻，像一封迟迟没有寄出的旧信。".into(),
                },
                VoiceInfo {
                    voice_id: "zh_youth_clear".into(),
                    display_name: "清朗青年音（玄幻 / 轻小说）".into(),
                    language_tag: "zh-CN".into(),
                    preview_text: "少年抬起头望向云海深处，剑鸣声在山谷间久久回荡。".into(),
                },
                VoiceInfo {
                    voice_id: "en_narrator_studio".into(),
                    display_name: "Studio English Narrator".into(),
                    language_tag: "en-US".into(),
                    preview_text: "Across the quiet harbor, the first morning light touched the sails.".into(),
                },
            ],
            model_id: "mock_voice_v1".into(),
            npu_policy: NpuPolicy::CoResident,
            residency: AtomicU8::new(ResidencyState::Active as u8),
        }
    }

    #[must_use]
    pub fn with_model_id(mut self, model_id: impl Into<String>) -> Self {
        self.model_id = model_id.into();
        self
    }

    #[must_use]
    pub fn with_npu_policy(mut self, policy: NpuPolicy) -> Self {
        self.npu_policy = policy;
        self
    }

    fn ensure_active(&self) -> Result<(), TtsError> {
        if self.residency() == ResidencyState::Parked {
            return Err(TtsError::Internal(
                "mock model is parked; activate before synthesis".into(),
            ));
        }
        Ok(())
    }

    fn base_freq_for_voice(voice_id: &str) -> f32 {
        match voice_id {
            "zh_narrator_calm" => 165.0,
            "zh_story_warm" => 262.0,
            "zh_youth_clear" => 210.0,
            "en_narrator_studio" => 196.0,
            _ => 220.0,
        }
    }
}

impl VoicePipeline for MockPipeline {
    fn pipeline_name(&self) -> &'static str {
        "mock-voice-pipeline-v1"
    }

    fn list_voices(&self) -> Vec<VoiceInfo> {
        self.voices.clone()
    }

    fn supported_languages(&self) -> &'static [&'static str] {
        &["zh", "en"]
    }

    fn synthesize_stream(
        &self,
        req: SynthesisRequest,
        cancel: CancelToken,
        _thermal: ThermalLevel,
    ) -> Result<Box<dyn PcmStream>, TtsError> {
        self.ensure_active()?;
        if !self.voices.iter().any(|v| v.voice_id == req.voice_id) {
            return Err(TtsError::UnknownVoice(req.voice_id));
        }
        let char_count = req.text.chars().filter(|c| !c.is_whitespace()).count().max(1);
        let rate = req.clamped_rate();
        // ~180ms per spoken character at 1.0x speed, scaled by speech_rate
        let total_secs = ((char_count as f32) * 0.18 / rate).clamp(0.25, 120.0);
        let total_samples = (total_secs * AUDIO_SAMPLE_RATE as f32) as usize;

        Ok(Box::new(MockPcmStream {
            base_freq: Self::base_freq_for_voice(&req.voice_id),
            total_samples,
            emitted_samples: 0,
            cancel,
        }))
    }

    fn batch_synthesis(&self) -> Option<&dyn BatchSynthesisPipeline> {
        Some(self)
    }
}

impl BatchSynthesisPipeline for MockPipeline {
    fn supports_batch4(&self) -> bool {
        false
    }

    fn synthesize_batch_stream(
        &self,
        sentences: Vec<String>,
        voice_id: String,
        speech_rate: f32,
        _control_prompt: Option<String>,
        cancel: CancelToken,
        _thermal: ThermalLevel,
    ) -> Result<Box<dyn BatchPcmStream>, TtsError> {
        self.ensure_active()?;
        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }
        if !speech_rate.is_finite() {
            return Err(TtsError::InvalidArgument(
                "speech_rate must be finite".into(),
            ));
        }
        if !self.voices.iter().any(|v| v.voice_id == voice_id) {
            return Err(TtsError::UnknownVoice(voice_id));
        }
        let rate = speech_rate.clamp(0.5, 2.5);
        let sample_counts: Vec<usize> = sentences
            .iter()
            .map(|s| {
                let spoken: usize = s.chars().filter(|c| c.is_alphanumeric()).count();
                if spoken == 0 {
                    0
                } else {
                    (((spoken as f32) * 0.08 / rate).clamp(0.05, 5.0) * AUDIO_SAMPLE_RATE as f32)
                        as usize
                }
            })
            .collect();
        Ok(Box::new(MockBatchPcmStream {
            base_freq: Self::base_freq_for_voice(&voice_id),
            sample_counts,
            current_sentence: 0,
            emitted_in_sentence: 0,
            finished: false,
            cancel,
        }))
    }
}

impl LoadedModel for MockPipeline {
    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn arch(&self) -> &str {
        "mock"
    }

    fn npu_policy(&self) -> NpuPolicy {
        self.npu_policy
    }

    fn residency(&self) -> ResidencyState {
        match self.residency.load(Ordering::Acquire) {
            0 => ResidencyState::Active,
            1 => ResidencyState::Parked,
            _ => ResidencyState::Unloaded,
        }
    }

    fn memory_footprint(&self) -> MemoryFootprint {
        MemoryFootprint::default()
    }

    fn park_npu(&self) -> Result<(), TtsError> {
        self.residency
            .store(ResidencyState::Parked as u8, Ordering::Release);
        Ok(())
    }

    fn activate_npu(&self) -> Result<(), TtsError> {
        self.residency
            .store(ResidencyState::Active as u8, Ordering::Release);
        Ok(())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn into_any_arc(self: Arc<Self>) -> Arc<dyn Any + Send + Sync> {
        self
    }
}

/// [`ModelFactory`] creating [`MockPipeline`] instances for the `"mock"` architecture.
pub struct MockModelFactory;

impl crate::factory::TtsFactory for MockModelFactory {
    type Pipeline = MockPipeline;
}

impl ModelFactory for MockModelFactory {
    fn supports_arch(&self, arch: &str) -> bool {
        arch.trim().eq_ignore_ascii_case("mock")
    }

    fn npu_policy(&self) -> NpuPolicy {
        NpuPolicy::CoResident
    }

    fn load(&self, _req: &ModelLoadRequest<'_>) -> Result<Arc<dyn LoadedModel>, TtsError> {
        Ok(Arc::new(MockPipeline::new()))
    }
}

struct MockBatchPcmStream {
    base_freq: f32,
    sample_counts: Vec<usize>,
    current_sentence: usize,
    emitted_in_sentence: usize,
    finished: bool,
    cancel: CancelToken,
}

impl BatchPcmStream for MockBatchPcmStream {
    fn read_pcm_into(&mut self, out_buf: &mut [u8]) -> Result<Option<BatchChunkMeta>, TtsError> {
        if self.finished {
            return Ok(None);
        }
        if self.cancel.is_cancelled() {
            self.finished = true;
            return Err(TtsError::Cancelled);
        }
        let max_samples = out_buf.len() / AUDIO_BYTES_PER_SAMPLE;
        if max_samples == 0 {
            return Err(TtsError::InvalidArgument(
                "output buffer must hold at least 1 PCM16 sample (2 bytes)".into(),
            ));
        }
        if self.current_sentence >= self.sample_counts.len() {
            self.finished = true;
            return Ok(Some(BatchChunkMeta {
                bytes_written: 0,
                sentence_index: 0,
                sentence_done: false,
                is_final: true,
            }));
        }

        let sentence_idx = self.current_sentence;
        let total = self.sample_counts[sentence_idx];
        let remaining = total.saturating_sub(self.emitted_in_sentence);
        let to_write = remaining.min(max_samples);
        let sr = AUDIO_SAMPLE_RATE as f32;
        for i in 0..to_write {
            let idx = self.emitted_in_sentence + i;
            let t = idx as f32 / sr;
            let wave = (TAU * self.base_freq * t).sin() * 0.25;
            let sample_i16 = (wave.clamp(-1.0, 1.0) * i16::MAX as f32) as i16;
            let bytes = sample_i16.to_le_bytes();
            out_buf[i * 2] = bytes[0];
            out_buf[i * 2 + 1] = bytes[1];
        }
        self.emitted_in_sentence += to_write;
        let sentence_done = self.emitted_in_sentence >= total;
        if sentence_done {
            self.current_sentence += 1;
            self.emitted_in_sentence = 0;
        }
        Ok(Some(BatchChunkMeta {
            bytes_written: (to_write * AUDIO_BYTES_PER_SAMPLE) as u32,
            sentence_index: sentence_idx as u32,
            sentence_done,
            is_final: false,
        }))
    }
}

struct MockPcmStream {
    base_freq: f32,
    total_samples: usize,
    emitted_samples: usize,
    cancel: CancelToken,
}

impl PcmStream for MockPcmStream {
    fn read_pcm_into(&mut self, out_buf: &mut [u8]) -> Result<Option<ChunkMeta>, TtsError> {
        if self.cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }
        if self.emitted_samples >= self.total_samples {
            return Ok(None);
        }
        let max_samples = out_buf.len() / AUDIO_BYTES_PER_SAMPLE;
        if max_samples == 0 {
            return Err(TtsError::InvalidArgument(
                "output buffer must hold at least 1 PCM16 sample (2 bytes)".into(),
            ));
        }

        let remaining = self.total_samples - self.emitted_samples;
        let to_write = remaining.min(max_samples);
        let sr = AUDIO_SAMPLE_RATE as f32;

        for i in 0..to_write {
            let idx = self.emitted_samples + i;
            let t = idx as f32 / sr;
            // Gentle syllable-like amplitude envelope (4 Hz) + soft harmonic tone
            let syllable_env = 0.5 + 0.5 * (TAU * 4.0 * t).sin().max(0.0);
            let fade_in = (idx as f32 / (sr * 0.02)).min(1.0);
            let fade_out = ((self.total_samples - idx) as f32 / (sr * 0.03)).min(1.0);
            let wave = 0.7 * (TAU * self.base_freq * t).sin()
                + 0.3 * (TAU * self.base_freq * 1.5 * t).sin();
            let sample_f = wave * syllable_env * fade_in * fade_out * 0.28;
            let sample_i16 = (sample_f.clamp(-1.0, 1.0) * i16::MAX as f32) as i16;
            let bytes = sample_i16.to_le_bytes();
            out_buf[i * 2] = bytes[0];
            out_buf[i * 2 + 1] = bytes[1];
        }

        self.emitted_samples += to_write;
        let is_final = self.emitted_samples >= self.total_samples;

        Ok(Some(ChunkMeta {
            bytes_written: (to_write * AUDIO_BYTES_PER_SAMPLE) as u32,
            is_final,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mock_pipeline_park_fails_fast_and_activate_recovers() {
        let pipe = MockPipeline::new().with_npu_policy(NpuPolicy::ExclusiveNpu);
        assert_eq!(pipe.residency(), ResidencyState::Active);
        assert_eq!(pipe.npu_policy(), NpuPolicy::ExclusiveNpu);

        pipe.park_npu().unwrap();
        assert_eq!(pipe.residency(), ResidencyState::Parked);

        let err = pipe.synthesize_stream(
            SynthesisRequest {
                text: "测试".into(),
                voice_id: "zh_narrator_calm".into(),
                speech_rate: 1.0,
            },
            CancelToken::new(),
            ThermalLevel::None,
        );
        assert!(matches!(err, Err(TtsError::Internal(_))));

        let berr = pipe.synthesize_batch_stream(
            vec!["测试".into()],
            "zh_narrator_calm".into(),
            1.0,
            None,
            CancelToken::new(),
            ThermalLevel::None,
        );
        assert!(matches!(berr, Err(TtsError::Internal(_))));

        pipe.activate_npu().unwrap();
        assert_eq!(pipe.residency(), ResidencyState::Active);
        assert!(pipe
            .synthesize_stream(
                SynthesisRequest {
                    text: "测试".into(),
                    voice_id: "zh_narrator_calm".into(),
                    speech_rate: 1.0,
                },
                CancelToken::new(),
                ThermalLevel::None,
            )
            .is_ok());
    }

    #[test]
    fn mock_supported_languages_are_registered_and_unique() {
        let pipe = MockPipeline::new();
        let mut seen = std::collections::BTreeSet::new();
        for &code in pipe.supported_languages() {
            assert!(seen.insert(code), "duplicate mock language `{code}`");
            assert!(
                crate::language_registry::is_registered_language(code),
                "mock declares unregistered language `{code}`"
            );
        }
    }
}
