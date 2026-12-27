//! Apple Silicon CoreML ANE backend and [`ModelFactory`](voice_runtime::ModelFactory) for
//! Ming 3.0 TTS 0.5B (`ming_dense`).
//!
//! 100% safe Rust (0 `unsafe`), zero Metal GPU calls, and unconditionally locks
//! `CoreMlComputeUnits::CpuAndNeuralEngine`.

pub mod backend;
pub mod bundle;
pub mod factory;

pub use backend::{CoreMlMingBackend, CoreMlMingSubgraph};
pub use bundle::{
    validate_ming_coreml_bundle, ResolvedMingSubgraph, ValidatedMingCoreMlBundle,
    MAX_MING_MANIFEST_BYTES, MING_REQUIRED_SUBGRAPHS,
};
pub use factory::AppleMingModelFactory;
