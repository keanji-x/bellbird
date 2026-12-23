//! Concrete VoxCPM subgraph adapters (`PluginLocDiTSolver`, `PluginPatchEncoder`,
//! `PluginLmBackbone`) and bundle resolver built on top of `voice_runtime::accel`.

mod bundle;
mod lm;
mod locdit;
mod locenc;

pub(crate) use bundle::resolve_voxcpm_accel_bundle_with_publish;
pub use bundle::{resolve_voxcpm_accel_bundle, resolve_voxcpm_htp_bundle};
pub use lm::PluginLmBackbone;
#[cfg(test)]
pub(super) use lm::{guarded_batch_step, LmPrefixCacheState, LmSessionGate, LmSessionPermit};
pub use locdit::PluginLocDiTSolver;
pub use locenc::PluginPatchEncoder;
