//! Model-agnostic runtime infrastructure for Bellbird multi-model NPU & CPU inference.
//!
//! Houses zero-copy weight packaging (`package`), subgraph-level accelerator abstractions
//! (`accel`), pull-mode streaming & backpressure (`stream`, `buffering`), stateful streaming
//! decoder boundaries (`decoder`), thermal thread scheduling (`thermal`), numeric telemetry &
//! crash breadcrumbs (`observation`, `profile`, `diagnostics`), and shared control prompt
//! sanitization.
//!
//! Strictly decoupled from concrete model implementations (`voice-models`, `voice-prosody`,
//! `voice-service`).

pub mod accel;
pub mod buffering;
pub mod decoder;
pub mod diagnostics;
pub mod observation;
pub mod package;
pub mod profile;
pub mod registry;
pub mod scheduler;
pub mod stream;
pub mod thermal;

use voice_contract::TtsError;

pub use accel::{
    AccelBackend, AccelBackendHealth, AccelOffloadConfig, AccelPolicy, AccelTarget,
    CompiledSubgraph, ExecutionProfile, HtpOffloadConfig, PerfHint, PluginAccelBackend,
    PluginCompiledSubgraph,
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
pub use stream::{BackgroundPcmStream, BatchChunkMeta, BatchPcmStream, PcmStream, WorkerPcmStream};

pub const INTER_SENTENCE_PAUSE_MS: usize = 180;

/// Maximum character count accepted for a sanitized style/pace control instruction.
pub const MAX_CONTROL_PROMPT_CHARS: usize = 64;

/// Sanitize a caller-provided style/pace control instruction.
///
/// - Strips ASCII/CJK parentheses (`(`, `)`, `（`, `）`), special-token delimiters (`<`, `>`, `|`),
///   and control/newline characters so user input can never break `({control})text` framing or
///   mimic tokenizer control tags.
/// - Collapses runs of Unicode whitespace (including NBSP `\u{00A0}`) into a single ASCII space
///   and trims ends.
/// - Caps length to [`MAX_CONTROL_PROMPT_CHARS`] Unicode scalar characters.
/// - Returns `None` when the sanitized result is empty (equivalent to neutral reading).
pub fn sanitize_control_prompt(raw: &str) -> Option<String> {
    let mut out = String::with_capacity(raw.len().min(MAX_CONTROL_PROMPT_CHARS * 3));
    let mut chars_written = 0usize;
    let mut pending_space = false;

    for ch in raw.chars() {
        if matches!(ch, '(' | ')' | '（' | '）' | '<' | '>' | '|') || ch.is_control() {
            if chars_written > 0 {
                pending_space = true;
            }
            continue;
        }
        if ch.is_whitespace() {
            if chars_written > 0 {
                pending_space = true;
            }
            continue;
        }
        if pending_space {
            if chars_written + 1 >= MAX_CONTROL_PROMPT_CHARS {
                break;
            }
            out.push(' ');
            chars_written += 1;
            pending_space = false;
        }
        if chars_written >= MAX_CONTROL_PROMPT_CHARS {
            break;
        }
        out.push(ch);
        chars_written += 1;
    }

    if out.is_empty() {
        None
    } else {
        Some(out)
    }
}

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

    #[test]
    fn sanitize_control_prompt_strips_delims_and_caps_length() {
        assert_eq!(sanitize_control_prompt(""), None);
        assert_eq!(
            sanitize_control_prompt("   () （） <>| \u{00A0}\u{2007}\u{202F}\n\t "),
            None
        );
        assert_eq!(
            sanitize_control_prompt(" (语速很快，紧凑利落)\n "),
            Some("语速很快，紧凑利落".to_string())
        );
        assert_eq!(
            sanitize_control_prompt("<|audio_start|>温柔</s>"),
            Some("audio_start 温柔 /s".to_string())
        );
        let long = "一".repeat(MAX_CONTROL_PROMPT_CHARS + 5);
        assert_eq!(
            sanitize_control_prompt(&long).unwrap().chars().count(),
            MAX_CONTROL_PROMPT_CHARS
        );
    }
}
