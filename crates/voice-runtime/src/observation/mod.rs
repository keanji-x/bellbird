//! Numeric, per-stream probes and cross-model fault taxonomy.
//!
//! - [`fault`]: model-agnostic [`FaultKind`] / [`Fault`] classification shared with
//!   `voice_runtime::diagnostics` (`BellbirdPerf v2`).
//! - [`breadcrumb`]: lightweight mmap-backed stage word ([`Phase`], [`enter`], [`Guard`],
//!   [`install`]).
//! - [`voxcpm_wire`]: frozen legacy VoxCPM2 / Android `Observation.kt` fixed-layout wire codec.

mod breadcrumb;
mod fault;
mod voxcpm_wire;

#[cfg(unix)]
pub use breadcrumb::install;
pub use breadcrumb::{enter, Guard, Phase};
pub use fault::{Fault, FaultKind};
pub use voxcpm_wire::{
    checking, public_check, record, Backend, Catalog, CheckScope, Facts, Metric, Observation, Op,
    Probe, Scope, StreamLmBackend, LATEST,
};

#[cfg(test)]
mod tests;
