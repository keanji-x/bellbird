//! Apple Silicon CoreML ANE backend, sequential vocoder decoder, and ACE [`ModelFactory`].
//!
//! Strictly isolated from Android `libvoice_engine.so`: Objective-C++ bindings compile and link
//! only on `target_vendor = "apple"` (macOS 15+ / iOS 18+). Non-Apple targets compile cleanly
//! with fail-closed stubs.

pub mod backend;
pub mod bundle;
pub mod cpu_stages;
pub mod factory;
pub mod ffi;
pub mod layout;
pub mod perf;
pub mod vocoder;

pub use backend::{CoreMlAccelBackend, CoreMlBackendConfig};
pub use bundle::{
    required_logical_subgraphs, resolve_subgraph_model_paths, resolve_vocoder_paths,
    validate_audit_json, validate_coreml_bundle, validate_coreml_bundle_with_chain_limit,
    validate_mlmodelc_dir, MlModelcStats, ValidatedCoreMlBundle, DEFAULT_MAX_CHAIN_SHARDS,
    HYBRID_PEAK_ANE_FUNCTIONS, HYBRID_STEADY_ANE_FUNCTIONS, MAX_AUDIT_JSON_BYTES,
    MAX_MLMODELC_DEPTH, MAX_MLMODELC_ENTRIES,
};
pub use cpu_stages::{
    is_cpu_hosted_subgraph, validate_cpu_stages_container, validate_cpu_stages_fingerprint,
    CpuStagesStore, CPU_HOSTED_SUBGRAPHS, CPU_STAGES_FILENAME, MAX_EPHEMERAL_Q4_REPACK_BYTES,
    MAX_Q4_K, MAX_RESIDENT_Q4_REPACK_BYTES, MAX_SAFE_ACT_ABS, MIN_SAFE_ACT_RANGE,
};
pub use factory::AppleAceModelFactory;
pub use ffi::{
    is_apple_ane_available, map_apple_thermal_state, query_apple_thermal_level,
    CoreMlComputeUnits, CoreMlInput, CoreMlModel, CoreMlOutput, CoreMlPlanSummary,
    CoreMlPredictTiming,
};
pub use perf::{
    apple_os_log_enabled, emit_apple_hw_sample, emit_coreml_open, format_apple_hw_sample_line,
    format_coreml_open_line, format_coreml_stat_line, query_apple_phys_footprint_mb,
    register_apple_os_log_sink, write_apple_os_log, CoreMlModelPerf,
};
pub use vocoder::{decode_128_via_256, CoreMlLatentDecoder, CoreMlVocoderConfig};
