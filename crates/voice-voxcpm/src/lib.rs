//! End-to-end **VoxCPM 1.5 / 2** (`44.1 kHz` / `48 kHz`) model crate.
//!
//! Architecture (100% faithful to `OpenBMB/VoxCPM`, reusing `voice-hal`, `voice-nn`,
//! `voice-dsp`, and `voice-tokenizer` primitives):
//! - **Tokenizer**: `VoxCpmTokenizer` adapter over `voice_tokenizer::SentencePieceBpeTokenizer`
//!   + `mask_multichar_chinese_tokens` post-pass + `<|audio_start|>` (`101`).
//! - **Unified `MiniCpmBlock`**: powering `base_lm`, `residual_lm`, `feat_encoder` (`LocEnc`),
//!   and `feat_decoder` (`LocDiT` + `UnifiedCFM` CFG-Zero* Euler solver), with optional ABI v3
//!   NPU plugin offload via `accel/`.
//! - **FSQ + Stop Predictor**: `ScalarQuantizationLayer` and `stop_proj -> SiLU -> stop_head`.
//! - **Causal `AudioVAE` Decoder / Encoder**: stateful causal ConvNet streaming with exact
//!   ring-buffer state reuse.
//! - **Unified `VoicePipeline`**: `VoxCpm15Pipeline` resamples native rate to 24 kHz for the
//!   frozen `voice-contract` C-ABI while exposing native-rate output to CLI/benchmarks.

pub mod accel;
mod audio_vae;
pub mod audio_vae_encoder;
mod backbone;
mod engine;
mod local_modules;
mod pipeline;
mod profile;
mod scheduler;
mod shared_cache;
#[cfg(test)]
mod tests;
mod tokenizer;
mod voice_cache;

pub use audio_vae::{AudioVaeDecoder, AudioVaeStage, AudioVaeStreamState};
#[cfg(test)]
pub(crate) use engine::{
    compute_prefill_effective_max_len, encode_cold_start_prompt_tokens, is_empty_prompt_tokens,
    resolve_ref_controlled_prompt_tokens, MIN_HTP_CONTROL_DECODE_HEADROOM,
};
pub(crate) use engine::{BatchGenRequest, BatchPatchEvent, BatchThermalOpts};
pub use engine::{
    VoxCpm15Dims, VoxCpm15Engine, VoxCpmBatchStats, VoxCpmGenerateConfig, VoxCpmNativeSynthOutput,
    VoxCpmStageBreakdown, VoxCpmSynthStats,
};
pub(crate) use local_modules::{solve_cfm_euler_cfg_guarded, CfmSolveSpec};
pub use local_modules::{
    cfg_zero_star_scale, cfm_sway_t_span, fill_deterministic_gaussian, fsq_quantize_inplace,
    sinusoidal_pos_emb, solve_cfm_euler_cfg, MAX_DIFFUSION_STEPS,
};
pub use pipeline::{VoxCpm15Pipeline, VoxCpmLoadStats, VoxCpmModelFactory};
#[cfg(test)]
pub(crate) use shared_cache::{
    hash_ref_audio_prefix, MAX_STYLE_PROMPT_CACHE_ENTRIES, STYLE_PROMPT_KEY_SEP,
};
pub(crate) use shared_cache::{is_style_prompt_cache_key, prompt_cache_key};
pub use shared_cache::{VoxCpmSharedCache, VoxCpmVoicePrompt};
pub use tokenizer::VoxCpmTokenizer;
pub use voice_nn::{LongRopeTable, Snake1dParams};

pub const VOXCPM15_SAMPLE_RATE: u32 = 44_100;
pub const VOXCPM15_AUDIO_START_TOKEN: u32 = 101;
pub const VOXCPM15_AUDIO_END_TOKEN: u32 = 102;
pub const VOXCPM2_REF_AUDIO_START_TOKEN: u32 = 103;
pub const VOXCPM2_REF_AUDIO_END_TOKEN: u32 = 104;
/// Maximum reference audio patches kept in the VoxCPM2 reference-only prefix
/// (`103 + <=30 ref patches + 104` => `<= 32` tokens, aligned with two `m=16` HTP prefill chunks).
pub const VOXCPM2_REF_PREFIX_MAX_PATCHES: usize = 30;
pub const VOXCPM15_DEFAULT_PATCH_SIZE: usize = 4;
pub const VOXCPM15_DEFAULT_FEAT_DIM: usize = 64;
pub const VOXCPM15_DEFAULT_HOP_LENGTH: usize = 1764;
pub const VOXCPM15_DEFAULT_PATCH_SAMPLES: usize =
    VOXCPM15_DEFAULT_PATCH_SIZE * VOXCPM15_DEFAULT_HOP_LENGTH; // 7056 @ 44.1kHz

const DEFAULT_RMS_EPS: f32 = 1e-5;
const DEFAULT_ROPE_THETA: f32 = 10_000.0;
const RESUNIT_DILATIONS: [usize; 3] = [1, 3, 9];
const PREFILL_CHUNK: usize = 32;
const VOCODER_JOB_QUEUE_CAPACITY: usize = 32;
