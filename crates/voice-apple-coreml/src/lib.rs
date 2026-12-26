//! Apple Silicon CoreML ANE backend, sequential vocoder decoder, and ACE [`ModelFactory`].
//!
//! Strictly isolated from Android `libvoice_engine.so`: Objective-C++ bindings compile and link
//! only on `target_vendor = "apple"` (macOS 15+ / iOS 18+). Non-Apple targets compile cleanly
//! with fail-closed stubs.

pub mod backend;
pub mod bundle;
pub mod factory;
pub mod ffi;
pub mod layout;
pub mod vocoder;

pub use backend::{CoreMlAccelBackend, CoreMlBackendConfig};
pub use bundle::{
    required_logical_subgraphs, resolve_subgraph_model_paths, resolve_vocoder_paths,
    validate_audit_json, validate_coreml_bundle, validate_coreml_bundle_with_chain_limit,
    validate_mlmodelc_dir, MlModelcStats, ValidatedCoreMlBundle, DEFAULT_MAX_CHAIN_SHARDS,
    MAX_AUDIT_JSON_BYTES, MAX_MLMODELC_DEPTH, MAX_MLMODELC_ENTRIES,
};
pub use factory::AppleAceModelFactory;
pub use ffi::{
    is_apple_ane_available, map_apple_thermal_state, query_apple_thermal_level,
    CoreMlComputeUnits, CoreMlInput, CoreMlModel, CoreMlOutput, CoreMlPlanSummary,
    CoreMlPredictTiming,
};
pub use vocoder::{decode_128_via_256, CoreMlLatentDecoder, CoreMlVocoderConfig};
