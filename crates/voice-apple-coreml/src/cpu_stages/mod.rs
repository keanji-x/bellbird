//! Pure Rust CPU execution of the 8 non-primary ACE Flash subgraphs (`write`, `front_cond`,
//! `front_step`, `tail`, `prompt0`, `prompt1`, `lyrics0`, `lyrics1`).
//!
//! When an optional `cpu_stages.qtts` sidecar is present inside a CoreML bundle directory, these
//! 8 logical subgraphs execute directly on Apple Silicon P-cores via `voice-hal` / `voice-nn` /
//! zero-copy `mmap` (`QttsContainer`), keeping active CoreML ANE slots at **16** (32 E5RT bundles).
//!
//! Safety guarantees:
//! - **100% safe Rust** in the entire `cpu_stages/` module.
//! - Zero direct SIMD intrinsics (R2 compliance: SIMD lives exclusively in `voice-hal`).
//! - Ephemeral text tower shards call `advise_dontneed_tensor` on `Drop` to reclaim clean mmap pages.

pub mod helpers;
pub mod text_tower;
pub mod weights;

pub use weights::{
    is_cpu_hosted_subgraph, is_regular_cpu_stages_file, validate_cpu_stages_container,
    validate_cpu_stages_fingerprint, CpuStagesStore, CPU_HOSTED_SUBGRAPHS, CPU_STAGES_FILENAME,
    MAX_EPHEMERAL_Q4_REPACK_BYTES, MAX_Q4_K, MAX_RESIDENT_Q4_REPACK_BYTES, MAX_SAFE_ACT_ABS,
    MIN_SAFE_ACT_RANGE,
};

#[cfg(test)]
pub(crate) mod tests;
