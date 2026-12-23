//! Layer 0: Model-agnostic Multi-Device Voice Hardware Abstraction Layer (`voice-hal`).
//!
//! Organized into domain folders:
//! - `cpu/`: Arm KleidiAI bridge, NEON/FP16 kernels, quantization formats, and repack cache
//! - `runtime/`: hardware topology & ISA auto-discovery, cluster thread pool, ADPF, and arena
//! - `abi/`: standalone ABI v3 NPU plugin loader and safe runner (`plugin_abi`)
//! - `device/`: SoC registry & accelerator authorization (`soc_registry`)
//! - `probe_report/`: zero-permission hardware profiler (`--features device-probe`)

pub mod abi;
pub mod cpu;
pub mod device;
#[cfg(feature = "device-probe")]
pub mod probe_report;
pub mod runtime;

// Backward-compatible flat re-exports for downstream crates.
pub use abi::plugin_abi;
pub use cpu::{f16_kernels, kleidiai, neon_attn, ops, quant, repack, row_q8};
pub use device::soc_registry;
pub use runtime::{adpf, arena, overlapped_pool, thread_pool, topology};

pub use adpf::{query_thermal_headroom, AdpfHintSession, ThermalHeadroom};
pub use arena::StaticArena;
pub use f16_kernels::{all_f32_finite, has_arm_fp16};
pub use kleidiai::{has_arm_kleidiai_kernels, KleidiCpuBackend, RepackedQ4Matrix, RepackedQ4View};
pub use overlapped_pool::{plan_big_core_worker_masks, OverlappedWorkerPool};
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
