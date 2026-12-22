//! Layer 1: Shared Voice Model Pipeline contracts, text frontend, and voice storage.
//!
//! Concrete model engines live in sibling crates (`voice-voxcpm`, `voice-ming`, `voice-ace`).
//!
//! - `mock`: Zero-weight mock pipeline for host/integration testing without quantized weights.

pub mod audio_boundary;
pub mod factory;
pub mod language_registry;
pub mod mock;
pub mod ref_audio;
pub mod style;
pub mod text_frontend;
pub mod voice_store;

/// Fixed public self-check phrase shared by model diagnostics (never accepts user text).
pub const PUBLIC_SELF_CHECK_TEXT: &str = "清晨的阳光照进窗台，小鸟在树上轻轻歌唱。";

/// Default pause inserted between consecutive synthesized sentences (milliseconds).
pub const INTER_SENTENCE_PAUSE_MS: usize = 180;

use std::path::Path;
use std::sync::Arc;

use voice_contract::{
    CancelToken, ProsodyControlIntent, ProsodyResolver, SynthesisRequest, ThermalLevel, TtsError,
    VoiceInfo,
};

pub use voice_runtime::stream::{BatchChunkMeta, BatchPcmStream, PcmStream};

/// Model-agnostic core voice synthesis pipeline trait.
///
/// Optional capabilities (voice anchor storage, semantic style control, batched synthesis,
/// and diagnostics) are exposed via orthogonal sub-traits returned as `Option<&dyn ...>`.
pub trait VoicePipeline: Send + Sync {
    fn pipeline_name(&self) -> &'static str;

    /// Rate of the final mono PCM delivered by single and batch streams.
    fn output_sample_rate(&self) -> u32 {
        voice_contract::AUDIO_SAMPLE_RATE
    }

    fn list_voices(&self) -> Vec<VoiceInfo>;

    /// Canonical BCP-47 primary language codes natively supported by this model
    /// (every code MUST exist in `language_registry.toml`).
    fn supported_languages(&self) -> &'static [&'static str] {
        &["zh", "en"]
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

    /// Open a synthesis stream with explicit manual-vs-auto [`ProsodyControlIntent`] and an
    /// optional model-agnostic [`ProsodyResolver`]. Pipelines without dynamic per-sentence control
    /// fall back via [`Self::style_control`] when present, or else [`Self::synthesize_stream`].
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
        match self.style_control() {
            Some(sc) => sc.synthesize_stream_with_control(req, fallback, cancel, thermal),
            None => self.synthesize_stream(req, cancel, thermal),
        }
    }

    /// Optional custom voice anchor persistence and cloning capability.
    fn voice_store(&self) -> Option<&dyn VoiceAnchorStore> {
        None
    }

    /// Optional native semantic style/pace control and Voice Design preview capability.
    fn style_control(&self) -> Option<&dyn StyleControlPipeline> {
        None
    }

    /// Optional multi-sentence batched synthesis capability.
    fn batch_synthesis(&self) -> Option<&dyn BatchSynthesisPipeline> {
        None
    }

    /// Optional accelerator health and self-check diagnostics capability.
    fn diagnostics(&self) -> Option<&dyn PipelineDiagnostics> {
        None
    }
}

/// Optional capability for persisting, cloning, renaming, deleting, and importing/exporting
/// custom voice anchors (`.bbvoice` / WAV+`bban`).
pub trait VoiceAnchorStore: Send + Sync {
    /// Whether this pipeline supports zero-shot reference-audio voice cloning & character creation
    /// (requires VoxCPM2 + bundled `AudioVAE V2` encoder weights).
    fn supports_voice_cloning(&self) -> bool;

    /// Configure the durable directory for persisted custom character `.bbvoice` files and load
    /// any existing compatible characters into memory.
    fn set_voices_dir(&self, dir: &Path) -> Result<(), TtsError>;

    /// List metadata for all persisted/enrolled custom characters.
    fn list_custom_voices(&self) -> Vec<voice_store::StoredVoiceMeta>;

    /// Enroll a new persistent character voice from raw mono PCM16 audio (imported file or
    /// microphone recording). Runs VAD silence trimming, loudness normalization, on-demand
    /// `AudioVAE` encoding, and atomic `.bbvoice` persistence.
    fn create_voice_from_pcm(
        &self,
        display_name: &str,
        pcm_i16: &[i16],
        sample_rate: u32,
        language_tag: Option<&str>,
        cancel: &CancelToken,
    ) -> Result<voice_store::StoredVoiceMeta, TtsError>;

    /// Synthesize or freeze a text-designed character voice from a semantic style control prompt
    /// and persist it as a permanent `.bbvoice` acoustic anchor.
    fn create_voice_from_style(
        &self,
        display_name: &str,
        control_prompt: &str,
        language_tag: Option<&str>,
        cancel: &CancelToken,
    ) -> Result<voice_store::StoredVoiceMeta, TtsError>;

    /// Delete a persisted custom character voice by ID (built-in voices cannot be deleted).
    fn delete_custom_voice(&self, voice_id: &str) -> Result<bool, TtsError>;

    /// Rename a persisted custom character voice by ID.
    fn rename_custom_voice(
        &self,
        voice_id: &str,
        display_name: &str,
    ) -> Result<voice_store::StoredVoiceMeta, TtsError>;

    /// Import an external standard WAV (`PCM16 RIFF WAVE`, optional `bban` v1 chunk) as a new
    /// local custom voice anchor (assigns a fresh `custom_*` ID, sets `origin = Imported`, and
    /// resets `transcript.confirmed = false`).
    fn import_anchor_wav(
        &self,
        wav_bytes: &[u8],
        display_name_override: Option<&str>,
        cancel: &CancelToken,
    ) -> Result<voice_store::StoredVoiceMeta, TtsError>;

    /// Export a persisted custom voice as a sanitized, shareable standard WAV + `bban` v1 buffer
    /// (strips local ID/origin/timestamp and omits `transcript` unless explicitly requested).
    fn export_anchor_wav(
        &self,
        voice_id: &str,
        include_transcript: bool,
    ) -> Result<Vec<u8>, TtsError>;
}

/// Optional capability for native semantic style/pace control prompts and isolated Voice Design
/// previews (e.g. VoxCPM2 `({control})text` inside its reference-isolated KV prefix cache).
pub trait StyleControlPipeline: Send + Sync {
    /// Open a synthesis stream with an optional semantic style/pace control prompt.
    fn synthesize_stream_with_control(
        &self,
        req: SynthesisRequest,
        control_prompt: Option<String>,
        cancel: CancelToken,
        thermal: ThermalLevel,
    ) -> Result<Box<dyn PcmStream>, TtsError>;

    /// Open an explicit unsaved Voice Design preview stream for a text-only description.
    ///
    /// Separated from normal [`VoicePipeline::synthesize_stream_with_intent`] so built-in style
    /// presets never discard the locked base voice anchor, while Voice Design previews isolate
    /// their temporary style-keyed anchor and never double-apply `control_prompt` once captured.
    fn synthesize_voice_design_preview(
        &self,
        req: SynthesisRequest,
        control_prompt: String,
        cancel: CancelToken,
        thermal: ThermalLevel,
    ) -> Result<Box<dyn PcmStream>, TtsError>;
}

/// Optional capability for pull-based multi-sentence batched synthesis (`batch_size = 4` waves).
pub trait BatchSynthesisPipeline: Send + Sync {
    /// Whether this pipeline has an active multi-sentence `Batch=4` execution path
    /// (e.g. VoxCPM2 Hybrid CPU LM `decode_step_batch` + HTP `locdit.b4`/`locenc.b4`).
    fn supports_batch4(&self) -> bool;

    /// Open a pull-based multi-sentence batched synthesis stream (`batch_size = 4` waves).
    /// Yields exact per-sentence PCM boundaries in strict input order.
    fn synthesize_batch_stream(
        &self,
        sentences: Vec<String>,
        voice_id: String,
        speech_rate: f32,
        control_prompt: Option<String>,
        cancel: CancelToken,
        thermal: ThermalLevel,
    ) -> Result<Box<dyn BatchPcmStream>, TtsError>;
}

/// Active execution profile and acoustic backend metadata for diagnostics and Level-1 NPU checks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PipelineExecutionInfo {
    /// Active execution profile (e.g. `CpuOnly`, `HybridAccel(qnn:v79)`, `FullAccel(qnn:v79)`).
    pub execution_profile: String,
    /// Active acoustic/local-diffusion backend label (e.g. `cpu-kleidiai`, `qnn-htp-v79`).
    pub loc_dit_backend: String,
}

/// Optional capability for accelerator status reporting and public self-check synthesis.
pub trait PipelineDiagnostics: Send + Sync {
    /// Whether this pipeline currently has an active, non-poisoned HTP accelerator backend.
    fn is_htp_active(&self) -> bool;

    /// Active execution profile and backend identifier for CLI / Level-1 NPU verification.
    fn execution_info(&self) -> Option<PipelineExecutionInfo> {
        None
    }

    /// Opt-in only. No request or voice argument can reach the public sample.
    fn public_self_check(&self, thermal: ThermalLevel) -> Result<Box<dyn PcmStream>, TtsError>;
}
