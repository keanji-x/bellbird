//! Layer 0: Model-agnostic Multi-Device Voice Hardware Abstraction Layer (`voice-hal`).
//!
//! Responsibilities:
//! - Runtime hardware topology & ISA auto-discovery (`getauxval(AT_HWCAP/AT_HWCAP2)` on ARM64)
//! - Affinity-pinned cluster thread pool (`ClusterThreadPool`, excluding little cores)
//! - Canonical-to-device weight layout online repack cache (`RepackCache`, `.qtts` -> `.repack`)
//! - Arm KleidiAI v1.34.0 C/ASM static microkernel bridge (`SME2 -> i8mm -> sdot -> portable`)
//! - Core Voice operator primitives (`StaticArena`, `RMSNorm`, `RoPE`, `SwiGLU`, `L<=16 GQA`,
//!   `CausalConv1D`, `Snake`, `SonicTimeScaler`).

pub mod adpf;
pub mod arena;
pub mod dsp;
pub mod kleidiai;
pub mod neon_attn;
pub mod ops;
pub mod plugin_abi;
#[cfg(feature = "device-probe")]
pub mod probe_report;
pub mod quant;
pub mod row_q8;
pub mod repack;
pub mod soc_registry;
pub mod thread_pool;
pub mod topology;

pub use adpf::{query_thermal_headroom, AdpfHintSession, ThermalHeadroom};
pub use arena::StaticArena;
pub use dsp::{f32_to_pcm16_le, SonicTimeScaler};
pub use kleidiai::{has_arm_kleidiai_kernels, KleidiCpuBackend, RepackedQ4Matrix, RepackedQ4View};
pub use quant::{CanonicalQ4G32, CanonicalQ8G32, CanonicalQ8G32View, QuantDType};
pub use repack::{CanonicalQ4Source, RepackCache, REPACK_MAGIC};
pub use soc_registry::{
    authorize_accel, find_hexagon_arch, resolve_soc_identity, AccelAuthPolicy, HexagonArchSpec,
    SocEntry, SocIdentityResolution, SocSignals, SocSupportStatus, HEXAGON_ARCH_SPECS,
    SOC_REGISTRY_ENTRIES, SOC_REGISTRY_SCHEMA_VERSION,
};
pub use thread_pool::{
    pin_current_thread_to_mask, ClusterRole, ClusterThreadPool, TeamBarrier, WorkerCapGuard,
};
pub use topology::{
    ClusterKind, CpuCluster, DeviceProfile, HexagonCapabilities, IsaFeatures, IsaTier,
    NpuCapability, NpuVendor,
};
