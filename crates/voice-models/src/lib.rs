//! Layer 1: Voice Model Pipelines built on top of `voice-hal`.
//!
//! - `mock`: Zero-weight mock pipeline for host/integration testing without quantized weights.
//! - `voxcpm15`: VoxCPM 1.5 / VoxCPM2 end-to-end streaming neural TTS pipeline.

pub mod mock;
pub mod ref_audio;
pub mod style;
pub mod text_frontend;
pub mod voice_store;
pub mod voxcpm15;

use std::path::Path;
use std::sync::Arc;

use voice_contract::{
    CancelToken, ProsodyControlIntent, ProsodyResolver, SynthesisRequest, ThermalLevel, TtsError,
    VoiceInfo,
};

pub use voice_runtime::stream::{BatchChunkMeta, BatchPcmStream, PcmStream};

/// Model-agnostic Voice synthesis pipeline trait.
pub trait VoicePipeline: Send + Sync {
    /// Opt-in only. No request or voice argument can reach the public sample.
    fn public_self_check(&self, _thermal: ThermalLevel) -> Result<Box<dyn PcmStream>, TtsError> {
        Err(TtsError::InvalidModel("self-check unsupported".into()))
    }

    /// Rate of the final mono PCM delivered by single and batch streams.
    fn output_sample_rate(&self) -> u32 {
        voice_contract::AUDIO_SAMPLE_RATE
    }

    fn pipeline_name(&self) -> &'static str;
    fn list_voices(&self) -> Vec<VoiceInfo>;

    /// Whether this pipeline natively supports semantic style/pace control prompts
    /// (e.g. VoxCPM2 `({control})text` inside its reference-isolated KV prefix cache).
    fn supports_style_control(&self) -> bool {
        false
    }

    /// Whether this pipeline supports zero-shot reference-audio voice cloning & character creation
    /// (requires VoxCPM2 + bundled `AudioVAE V2` encoder weights).
    fn supports_voice_cloning(&self) -> bool {
        false
    }

    /// Configure the durable directory for persisted custom character `.bbvoice` files and load
    /// any existing compatible characters into memory.
    fn set_voices_dir(&self, _dir: &Path) -> Result<(), TtsError> {
        Ok(())
    }

    /// List metadata for all persisted/enrolled custom characters.
    fn list_custom_voices(&self) -> Vec<voice_store::StoredVoiceMeta> {
        Vec::new()
    }

    /// Enroll a new persistent character voice from raw mono PCM16 audio (imported file or
    /// microphone recording). Runs VAD silence trimming, loudness normalization, on-demand
    /// `AudioVAE` encoding, and atomic `.bbvoice` persistence.
    fn create_voice_from_pcm(
        &self,
        _display_name: &str,
        _pcm_i16: &[i16],
        _sample_rate: u32,
        _language_tag: Option<&str>,
        _cancel: &CancelToken,
    ) -> Result<voice_store::StoredVoiceMeta, TtsError> {
        Err(TtsError::InvalidModel(
            "voice cloning is not supported by the active model".into(),
        ))
    }

    /// Synthesize or freeze a text-designed character voice from a semantic style control prompt
    /// and persist it as a permanent `.bbvoice` acoustic anchor.
    fn create_voice_from_style(
        &self,
        _display_name: &str,
        _control_prompt: &str,
        _language_tag: Option<&str>,
        _cancel: &CancelToken,
    ) -> Result<voice_store::StoredVoiceMeta, TtsError> {
        Err(TtsError::InvalidModel(
            "voice design anchor creation is not supported by the active model".into(),
        ))
    }

    /// Delete a persisted custom character voice by ID (built-in voices cannot be deleted).
    fn delete_custom_voice(&self, _voice_id: &str) -> Result<bool, TtsError> {
        Ok(false)
    }

    /// Rename a persisted custom character voice by ID.
    fn rename_custom_voice(
        &self,
        voice_id: &str,
        _display_name: &str,
    ) -> Result<voice_store::StoredVoiceMeta, TtsError> {
        Err(TtsError::UnknownVoice(voice_id.to_owned()))
    }

    /// Import an external standard WAV (`PCM16 RIFF WAVE`, optional `bban` v1 chunk) as a new
    /// local custom voice anchor (assigns a fresh `custom_*` ID, sets `origin = Imported`, and
    /// resets `transcript.confirmed = false`).
    fn import_anchor_wav(
        &self,
        _wav_bytes: &[u8],
        _display_name_override: Option<&str>,
        _cancel: &CancelToken,
    ) -> Result<voice_store::StoredVoiceMeta, TtsError> {
        Err(TtsError::InvalidModel(
            "external anchor WAV import is not supported by the active model".into(),
        ))
    }

    /// Export a persisted custom voice as a sanitized, shareable standard WAV + `bban` v1 buffer
    /// (strips local ID/origin/timestamp and omits `transcript` unless explicitly requested).
    fn export_anchor_wav(
        &self,
        _voice_id: &str,
        _include_transcript: bool,
    ) -> Result<Vec<u8>, TtsError> {
        Err(TtsError::InvalidModel(
            "anchor WAV export is not supported by the active model".into(),
        ))
    }

    /// Whether this pipeline currently has an active, non-poisoned HTP accelerator backend.
    fn is_htp_active(&self) -> bool {
        false
    }

    /// Whether this pipeline has an active multi-sentence `Batch=4` execution path
    /// (e.g. VoxCPM2 Hybrid CPU LM `decode_step_batch` + HTP `locdit.b4`/`locenc.b4`).
    fn supports_batch4(&self) -> bool {
        false
    }

    /// Active text chunking budget for single-stream synthesis (`Standard` for `KV <= 256`,
    /// `Extended` when an active HTP LM supports `KV >= 512`).
    fn stream_chunk_budget(&self) -> text_frontend::ChunkBudget {
        text_frontend::ChunkBudget::Standard
    }

    fn synthesize_stream(
        &self,
        req: SynthesisRequest,
        cancel: CancelToken,
        thermal: ThermalLevel,
    ) -> Result<Box<dyn PcmStream>, TtsError>;

    /// Open a synthesis stream with an optional semantic style/pace control prompt.
    /// Pipelines that do not natively support style control fall back to [`Self::synthesize_stream`].
    fn synthesize_stream_with_control(
        &self,
        req: SynthesisRequest,
        _control_prompt: Option<String>,
        cancel: CancelToken,
        thermal: ThermalLevel,
    ) -> Result<Box<dyn PcmStream>, TtsError> {
        self.synthesize_stream(req, cancel, thermal)
    }

    /// Open a synthesis stream with explicit manual-vs-auto [`ProsodyControlIntent`] and an
    /// optional model-agnostic [`ProsodyResolver`]. Pipelines without dynamic per-sentence control
    /// fall back cleanly to [`Self::synthesize_stream_with_control`].
    fn synthesize_stream_with_intent(
        &self,
        req: SynthesisRequest,
        intent: ProsodyControlIntent,
        _prosody: Option<Arc<dyn ProsodyResolver>>,
        cancel: CancelToken,
        thermal: ThermalLevel,
    ) -> Result<Box<dyn PcmStream>, TtsError> {
        let fallback = match intent {
            ProsodyControlIntent::ManualOverride(c) => c,
            ProsodyControlIntent::FollowSettings { fallback_control } => fallback_control,
        };
        self.synthesize_stream_with_control(req, fallback, cancel, thermal)
    }

    /// Open an explicit unsaved Voice Design preview stream for a text-only description.
    ///
    /// Separated from normal [`Self::synthesize_stream_with_intent`] so built-in style presets
    /// never discard the locked base voice anchor, while Voice Design previews isolate their
    /// temporary style-keyed anchor and never double-apply `control_prompt` once captured.
    fn synthesize_voice_design_preview(
        &self,
        req: SynthesisRequest,
        control_prompt: String,
        cancel: CancelToken,
        thermal: ThermalLevel,
    ) -> Result<Box<dyn PcmStream>, TtsError> {
        self.synthesize_stream_with_control(req, Some(control_prompt), cancel, thermal)
    }

    /// Open a pull-based multi-sentence batched synthesis stream (`batch_size = 4` waves).
    /// Yields exact per-sentence PCM boundaries in strict input order.
    fn synthesize_batch_stream(
        &self,
        _sentences: Vec<String>,
        _voice_id: String,
        _speech_rate: f32,
        _control_prompt: Option<String>,
        _cancel: CancelToken,
        _thermal: ThermalLevel,
    ) -> Result<Box<dyn BatchPcmStream>, TtsError> {
        Err(TtsError::InvalidArgument(
            "batch4 synthesis not supported by active pipeline".into(),
        ))
    }
}
