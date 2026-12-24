//! ACE Music Flash adapter for Bellbird's `EngineRuntime` and ABI v3 plugins.
//!
//! Organized into domain folders:
//! - `flash/`: ABI v3 subgraph runner (`Flash`), bundle specs, config, and `.qtts` assets
//! - `dspark/`: lossless DSpark speculative decoding (`dspark::flash` for Flash runtime)
//! - `pipeline/`: end-to-end streaming pipeline, LM loop, flow solver, audio/WAV, Vulkan decoder
//! - `frontend/`: text/lyrics/metadata prompt formatting

pub mod dspark;
pub mod flash;
pub mod frontend;
pub(crate) mod perf;
pub mod pipeline;

// Backward-compatible flat re-exports for downstream crates (`voice-service`, CLI, tests).
pub use dspark::flash as dspark_flash;
pub use flash::{
    assets, config, perf_hint_from_env, resolve_prefill_chunk,
    select_decoder_perf_hint, select_decoder_perf_hint_with_env,
    select_decoder_tail_perf_hint, select_decoder_tail_perf_hint_with_env,
    select_stage_perf_hints, select_stage_perf_hints_with_env,
    select_text_perf_hint, select_text_perf_hint_with_env,
    validate_subgraph_id, wall_ms, AceConfig, Flash, RecurrentExtArgs, RecurrentVerifyInfo,
    RenderProfile, RenderProfiles,
};
pub use flash::config::{
    decode_base64_f32_le, resolve_decoder_backend, resolve_decoder_backend_with_env,
    DecoderBackendChoice, NpuDecoderFrontMeta, NpuDecoderMeta, NpuDecoderMicroKernelMeta,
    NpuDecoderPreMeta, NpuDecoderSnakeInputMeta, NpuDecoderStripMeta, NpuDecoderTailMeta,
};
pub use pipeline::{
    audio, factory, flow, music, vk_decoder, AceLoadedModel, AceModelFactory, AceMusicCapabilities,
    AceMusicPipeline, AceMusicRunner, AceStreamHooks, GeneratedSong, GeneratedSongInfo,
    MusicProgress, MusicRequest, MusicStage, StageTimings,
};
pub use pipeline::flow::{
    FlowCachePolicy, FlowResidualCache, FlowSolverSpec, QualityProfile, TimeGrid,
};

pub(crate) use flash::{invalid, ExpectedRecurrent};
#[cfg(test)]
pub(crate) use flash::TempTestDir;
