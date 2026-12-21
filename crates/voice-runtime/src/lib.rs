//! Model-agnostic runtime infrastructure for Bellbird multi-model NPU & CPU inference.
//!
//! Houses zero-copy weight packaging (`package`), subgraph-level accelerator abstractions
//! (`accel`), pull-mode streaming & backpressure (`stream`, `buffering`), stateful streaming
//! decoder boundaries (`decoder`), thermal thread scheduling (`thermal`), and numeric telemetry
//! & crash breadcrumbs (`observation`, `diagnostics`).
//!
//! Strictly decoupled from concrete model implementations (`voice-models`, `voice-prosody`,
//! `voice-service`).

pub mod accel;
pub mod buffering;
pub mod decoder;
pub mod diagnostics;
pub mod observation;
pub mod package;
pub mod registry;
pub mod scheduler;
pub mod stream;
pub mod thermal;

use voice_contract::TtsError;

pub use accel::{
    AccelBackend, AccelBackendHealth, AccelOffloadConfig, AccelPolicy, AccelTarget,
    CompiledSubgraph, ExecutionProfile, PerfHint, PluginAccelBackend, PluginCompiledSubgraph,
};
pub use buffering::{BackpressurePolicy, BufferState, Buffering, FixedBudget, Watermark};
pub use decoder::{
    DecoderFactory, DecoderSession, SlidingWindow, SlidingWindowSchedule, StreamingDecoder,
};
pub use observation::Observation;
pub use package::{ModelArch, QttsContainer, QttsMetadata, WeightPackage};
pub use registry::{
    EngineRuntime, LoadedModel, LoadedModelInfo, ModelFactory, ModelHandle, ModelLoadRequest,
    ProtectedHandle,
};
pub use scheduler::{MemoryFootprint, NpuLeaseGuard, NpuPolicy, NpuScheduler, ResidencyState};
pub use stream::{BatchChunkMeta, BatchPcmStream, PcmStream, WorkerPcmStream};

/// Vocoder convolution precision requested at model load (never changes mid-stream).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum VocoderPrecision {
    /// Use the floating-point path on every device.
    #[default]
    Fp16,
    /// Use W8A8 (`i8mm SMMLA`) for eligible layers on supported devices with FP16 fallback.
    Auto,
}

impl VocoderPrecision {
    pub fn parse(value: &str) -> Result<Self, TtsError> {
        match value.trim().to_ascii_lowercase().as_str() {
            "fp16" | "0" | "false" | "off" => Ok(Self::Fp16),
            "auto" | "int8" | "1" | "true" | "on" => Ok(Self::Auto),
            other => Err(TtsError::InvalidArgument(format!(
                "invalid vocoder precision `{other}` (expected `fp16` or `auto`)"
            ))),
        }
    }

    pub const fn use_int8(self, available: bool) -> bool {
        matches!(self, Self::Auto) && available
    }
}

/// Explicit load-time configuration for model pipelines (zero process-global env vars).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ModelLoadConfig {
    /// Override model default vocoder precision (`None` keeps model default).
    pub vocoder_precision: Option<VocoderPrecision>,
    /// Optional external accelerator offload configuration.
    pub accel: AccelOffloadConfig,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_load_config_defaults_are_explicit_and_env_free() {
        let cfg = ModelLoadConfig::default();
        assert_eq!(cfg.vocoder_precision, None);
        assert_eq!(cfg.accel.policy, AccelPolicy::Auto);
        assert!(cfg.accel.plugin_dir.is_none());
        assert!(cfg.accel.graph_dir.is_none());
        assert_eq!(cfg.accel.initial_perf_hint, PerfHint::Balanced);
    }
}
