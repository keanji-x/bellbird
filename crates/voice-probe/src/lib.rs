//! Shared hardware & sandbox capability probe report (`schema_version = 1`).
//!
//! Lives in the standalone leaf crate `voice-probe` (used by `voice-cli` and
//! `Bellbird-Detect.apk`), never inside production `libvoice_engine.so`.
//!
//! Design invariants:
//! - Zero vendor NPU SDK static linking (`dlopen` only for `libcdsprpc.so`, `libneuralnetworks.so`,
//!   and `libvulkan.so`, with RAII teardown on every exit path).
//! - Strict privacy allowlist: NEVER reads or emits IMEI, Android ID, serial numbers, MAC
//!   addresses, IMSI, Wi-Fi SSIDs, usernames, or arbitrary host paths.
//! - Modular staged probes so Android's same-UID `:probe` service can execute risky probes
//!   separately with a watchdog and preserve partial results on driver crash/timeout.
//! - Zero extra crate dependencies (self-contained JSON and Markdown serializers with independent
//!   escaping and non-finite float -> `null` handling).


mod bench;
mod fastrpc;
mod format;
mod nnapi;
mod sanitize;
mod vulkan;

#[cfg(target_os = "android")]
use std::ffi::{c_void, CString};

use voice_hal::soc_registry::{
    authorize_accel, resolve_soc_identity, AccelAuthPolicy, SocIdentityResolution,
};
use voice_hal::topology::{
    probe_raw_core_signals, read_android_sysprop, ClusterKind, CoreRawSignals, DeviceProfile,
    OwnedSocSignals,
};

#[cfg(target_os = "android")]
use self::fastrpc::{dlsym_opt, probe_dlopen_flags, ProbeDlHandle};
use self::sanitize::sanitize_strict_ident;

pub use self::bench::probe_kleidiai_microbench;
pub use self::fastrpc::{
    decode_hexagon_arch_ver, filter_vendor_public_lib_lines, probe_qualcomm_fastrpc,
    probe_qualcomm_fastrpc_dlopen, probe_qualcomm_fastrpc_runtime, probe_qualcomm_fastrpc_safe,
};
#[cfg(test)]
use self::fastrpc::select_mtk_neuron_probe_status;
pub use self::format::{
    assemble_staged_report_json, assemble_staged_report_markdown, compute_readiness_verdict,
    fastrpc_md_values, fastrpc_to_json, json_str, kleidi_bench_md_value, kleidi_bench_to_json,
    md_code_span, md_escape, nnapi_md_value, nnapi_to_json, vulkan_md_value, vulkan_to_json,
};
#[cfg(test)]
use self::format::json_opt_f64;
pub use self::nnapi::probe_nnapi;
pub use self::sanitize::{sanitize_display, sanitize_token};
pub use self::vulkan::probe_vulkan_compute;

pub const PROBE_REPORT_SCHEMA_VERSION: u32 = 1;
pub const PROBE_REPORT_KIND: &str = "bellbird-device-report";

/// Metadata identifying the collector surface (`detect-apk` vs `voice-cli`).
#[derive(Debug, Clone)]
pub struct ProbeCollectorInfo {
    pub source: String,
    pub app_version: String,
    pub sandbox_context: String,
}

impl ProbeCollectorInfo {
    pub fn cli(version: &str) -> Self {
        Self {
            source: "voice-cli".to_string(),
            app_version: sanitize_token(version, 32),
            sandbox_context: "shell".to_string(),
        }
    }

    pub fn detect_apk(version: &str) -> Self {
        Self {
            source: "detect-apk".to_string(),
            app_version: sanitize_token(version, 32),
            sandbox_context: "untrusted_app".to_string(),
        }
    }
}

/// Sanitized device & OS metadata (strict privacy allowlist).
#[derive(Debug, Clone, Default)]
pub struct DeviceOsInfo {
    pub brand: Option<String>,
    pub manufacturer: Option<String>,
    pub model: Option<String>,
    pub device: Option<String>,
    pub android_release: Option<String>,
    pub sdk_int: Option<u32>,
    pub abi: String,
    pub total_ram_mb: Option<u64>,
    pub available_ram_mb: Option<u64>,
    pub swap_total_mb: Option<u64>,
    pub page_size_bytes: u64,
    pub adpf_hint_api: bool,
    pub thermal_api: bool,
    pub audio_output_sample_rate_hz: Option<u32>,
    pub audio_output_frames_per_buffer: Option<u32>,
}

/// Sanitized SoC identity and registry match outcome.
#[derive(Debug, Clone, Default)]
pub struct SocProbeInfo {
    pub ro_soc_manufacturer: Option<String>,
    pub ro_soc_model: Option<String>,
    pub ro_hardware: Option<String>,
    pub ro_hardware_chipname: Option<String>,
    pub ro_board_platform: Option<String>,
    pub ro_mediatek_platform: Option<String>,
    pub ro_product_board: Option<String>,
    pub soc0_machine: Option<String>,
    pub soc0_id: Option<String>,
    pub soc0_family: Option<String>,
    pub matched_id: Option<String>,
    pub marketing_name: Option<String>,
    pub vendor: Option<String>,
    pub backend: Option<String>,
    pub target_tag: Option<String>,
    pub status: String,
    pub conflict: bool,
    pub auth_policy: String,
    pub auth_reason: Option<String>,
}

/// Cluster summary in the report.
#[derive(Debug, Clone)]
pub struct ClusterReport {
    pub kind: &'static str,
    pub core_ids: Vec<usize>,
    pub max_freq_khz: u64,
    pub l2_cache_kb: u64,
}

/// Bounded 2-second KleidiAI microbenchmark outcome.
#[derive(Debug, Clone)]
pub struct KleidiBenchReport {
    pub status: String,
    pub isa_tier: String,
    pub has_arm_kernels: bool,
    pub threads: usize,
    pub n: usize,
    pub k: usize,
    pub duration_ms: u64,
    pub m1_ms: Option<f64>,
    pub m4_ms: Option<f64>,
    pub m1_gflops: Option<f64>,
    pub m4_gflops: Option<f64>,
}

impl KleidiBenchReport {
    pub fn skipped() -> Self {
        Self {
            status: "skipped".to_string(),
            isa_tier: "unknown".to_string(),
            has_arm_kernels: false,
            threads: 0,
            n: 0,
            k: 0,
            duration_ms: 0,
            m1_ms: None,
            m4_ms: None,
            m1_gflops: None,
            m4_gflops: None,
        }
    }

    pub fn failed(status: &str) -> Self {
        Self {
            status: sanitize_token(status, 24),
            ..Self::skipped()
        }
    }
}

/// CPU topology, ISA features, raw per-core signals, and KleidiAI benchmark.
#[derive(Debug, Clone)]
pub struct CpuProbeInfo {
    pub arch: String,
    pub logical_cores: usize,
    pub isa_tier: String,
    pub hwcap_hex: String,
    pub hwcap2_hex: String,
    pub arm_fp16: bool,
    pub arm_dotprod: bool,
    pub arm_i8mm: bool,
    pub arm_bf16: bool,
    pub arm_sve2: bool,
    pub arm_sme: bool,
    pub arm_sme2: bool,
    pub x86_avx2: bool,
    pub x86_avx512f: bool,
    pub live_allowed_cpus: Vec<usize>,
    pub clusters: Vec<ClusterReport>,
    pub cores: Vec<CoreRawSignals>,
    pub kleidiai_bench: KleidiBenchReport,
}

/// Discrete filesystem/access check status (never conflating EACCES / ENOENT / unknown).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PathAccessStatus {
    Ok,
    Denied,
    NotFound,
    Other,
}

impl PathAccessStatus {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ok => "ok",
            Self::Denied => "eacces",
            Self::NotFound => "enoent",
            Self::Other => "other",
        }
    }
}

/// Isolated runtime `dlopen` + Qualcomm CDSP silicon capability probe result.
#[derive(Debug, Clone)]
pub struct FastRpcRuntimeProbe {
    pub dlopen_status: String,
    pub dlopen_error_code: Option<String>,
    pub cdsp_hexagon_arch: Option<u16>,
    pub cdsp_arch_ver_hex: Option<String>,
    pub cdsp_vtcm_mb: Option<u32>,
    pub cdsp_hvx_128b_units: Option<u32>,
    pub cdsp_unsigned_pd: Option<bool>,
    pub opencl_dlopen_status: String,
    pub mtk_neuron_dlopen_status: String,
}

impl FastRpcRuntimeProbe {
    pub fn failed(status: &str) -> Self {
        let st = sanitize_token(status, 24);
        Self {
            dlopen_status: st.clone(),
            dlopen_error_code: Some(st),
            cdsp_hexagon_arch: None,
            cdsp_arch_ver_hex: None,
            cdsp_vtcm_mb: None,
            cdsp_hvx_128b_units: None,
            cdsp_unsigned_pd: None,
            opencl_dlopen_status: "skipped".to_string(),
            mtk_neuron_dlopen_status: "skipped".to_string(),
        }
    }

    /// Encode as a compact, single-line ASCII `key=val;` string for IPC between `:probe` and UI.
    pub fn encode_ipc(&self) -> String {
        let mut parts = Vec::with_capacity(9);
        parts.push(format!("dl={}", sanitize_token(&self.dlopen_status, 24)));
        if let Some(err) = &self.dlopen_error_code {
            let clean = sanitize_token(err, 32);
            if !clean.is_empty() {
                parts.push(format!("err={clean}"));
            }
        }
        if let Some(arch) = self.cdsp_hexagon_arch {
            parts.push(format!("arch={arch}"));
        }
        if let Some(hex) = &self.cdsp_arch_ver_hex {
            let clean = sanitize_token(hex, 24);
            if !clean.is_empty() {
                parts.push(format!("arch_hex={clean}"));
            }
        }
        if let Some(vtcm) = self.cdsp_vtcm_mb {
            parts.push(format!("vtcm_mb={vtcm}"));
        }
        if let Some(hvx) = self.cdsp_hvx_128b_units {
            parts.push(format!("hvx128={hvx}"));
        }
        if let Some(upd) = self.cdsp_unsigned_pd {
            parts.push(format!("upd={}", if upd { 1 } else { 0 }));
        }
        parts.push(format!("ocl={}", sanitize_token(&self.opencl_dlopen_status, 24)));
        parts.push(format!(
            "mtk={}",
            sanitize_token(&self.mtk_neuron_dlopen_status, 24)
        ));
        parts.join(";")
    }

    /// Decode an IPC string (also accepts legacy plain status strings like `"crashed"` / `"timeout"`).
    pub fn decode_ipc(raw: &str, legacy_err: Option<&str>) -> Self {
        let trimmed = raw.trim();
        if !trimmed.contains('=') {
            let st = if trimmed.is_empty() { "skipped" } else { trimmed };
            let mut out = Self::failed(st);
            out.dlopen_error_code = legacy_err
                .filter(|s| !s.is_empty())
                .map(|s| sanitize_token(s, 32));
            return out;
        }
        let mut out = Self {
            dlopen_status: "skipped".to_string(),
            dlopen_error_code: None,
            cdsp_hexagon_arch: None,
            cdsp_arch_ver_hex: None,
            cdsp_vtcm_mb: None,
            cdsp_hvx_128b_units: None,
            cdsp_unsigned_pd: None,
            opencl_dlopen_status: "skipped".to_string(),
            mtk_neuron_dlopen_status: "skipped".to_string(),
        };
        for pair in trimmed.split(';') {
            let Some((k, v)) = pair.split_once('=') else {
                continue;
            };
            match k {
                "dl" => out.dlopen_status = sanitize_token(v, 24),
                "err" => out.dlopen_error_code = Some(sanitize_token(v, 32)),
                "arch" => out.cdsp_hexagon_arch = v.parse::<u16>().ok(),
                "arch_hex" => out.cdsp_arch_ver_hex = Some(sanitize_token(v, 24)),
                "vtcm_mb" => out.cdsp_vtcm_mb = v.parse::<u32>().ok(),
                "hvx128" => out.cdsp_hvx_128b_units = v.parse::<u32>().ok(),
                "upd" => out.cdsp_unsigned_pd = Some(v == "1"),
                "ocl" => out.opencl_dlopen_status = sanitize_token(v, 24),
                "mtk" => out.mtk_neuron_dlopen_status = sanitize_token(v, 24),
                _ => {}
            }
        }
        out
    }
}

/// Layered Qualcomm FastRPC & cross-vendor runtime library sandbox diagnostic.
#[derive(Debug, Clone)]
pub struct FastRpcProbeInfo {
    pub status: String,
    pub nodes: Vec<(String, PathAccessStatus)>,
    pub vendor_libcdsprpc_stat: PathAccessStatus,
    pub vendor_dsp_cdsp_stat: PathAccessStatus,
    pub dlopen_libcdsprpc_status: String,
    pub dlopen_error_code: Option<String>,
    pub cdsp_hexagon_arch: Option<u16>,
    pub cdsp_arch_ver_hex: Option<String>,
    pub cdsp_vtcm_mb: Option<u32>,
    pub cdsp_hvx_128b_units: Option<u32>,
    pub cdsp_unsigned_pd: Option<bool>,
    pub opencl_dlopen_status: String,
    pub mtk_neuron_dlopen_status: String,
    pub public_libs_status: String,
    pub vendor_public_libs: Vec<String>,
}

impl FastRpcProbeInfo {
    pub fn failed(status: &str) -> Self {
        Self {
            status: sanitize_token(status, 24),
            nodes: Vec::new(),
            vendor_libcdsprpc_stat: PathAccessStatus::Other,
            vendor_dsp_cdsp_stat: PathAccessStatus::Other,
            dlopen_libcdsprpc_status: sanitize_token(status, 24),
            dlopen_error_code: Some(sanitize_token(status, 32)),
            cdsp_hexagon_arch: None,
            cdsp_arch_ver_hex: None,
            cdsp_vtcm_mb: None,
            cdsp_hvx_128b_units: None,
            cdsp_unsigned_pd: None,
            opencl_dlopen_status: "skipped".to_string(),
            mtk_neuron_dlopen_status: "skipped".to_string(),
            public_libs_status: sanitize_token(status, 24),
            vendor_public_libs: Vec::new(),
        }
    }

    /// Combine already-collected safe layers (nodes/stat/public libs) with a separately
    /// executed `dlopen("libcdsprpc.so")` status (e.g. from `:probe` isolated worker).
    pub fn with_dlopen_result(
        mut self,
        dlopen_status: &str,
        dlopen_error_code: Option<&str>,
    ) -> Self {
        self.dlopen_libcdsprpc_status = sanitize_token(dlopen_status, 24);
        self.dlopen_error_code = dlopen_error_code.map(|s| sanitize_token(s, 32));
        if self.dlopen_libcdsprpc_status == "crashed" || self.dlopen_libcdsprpc_status == "timeout"
        {
            self.status = "partial".to_string();
        }
        self
    }

    /// Combine safe layers with the full isolated runtime probe (FastRPC + CDSP caps + OpenCL/Neuron).
    pub fn with_runtime_probe(mut self, rt: FastRpcRuntimeProbe) -> Self {
        self.dlopen_libcdsprpc_status = sanitize_token(&rt.dlopen_status, 24);
        self.dlopen_error_code = rt.dlopen_error_code.map(|s| sanitize_token(&s, 32));
        self.cdsp_hexagon_arch = rt.cdsp_hexagon_arch;
        self.cdsp_arch_ver_hex = rt.cdsp_arch_ver_hex;
        self.cdsp_vtcm_mb = rt.cdsp_vtcm_mb;
        self.cdsp_hvx_128b_units = rt.cdsp_hvx_128b_units;
        self.cdsp_unsigned_pd = rt.cdsp_unsigned_pd;
        self.opencl_dlopen_status = sanitize_token(&rt.opencl_dlopen_status, 24);
        self.mtk_neuron_dlopen_status = sanitize_token(&rt.mtk_neuron_dlopen_status, 24);
        if self.dlopen_libcdsprpc_status == "crashed" || self.dlopen_libcdsprpc_status == "timeout"
        {
            self.status = "partial".to_string();
        }
        self
    }
}

/// One discovered Android `ANeuralNetworks` device.
#[derive(Debug, Clone)]
pub struct NnapiDeviceInfo {
    pub name: String,
    pub version: String,
    pub device_type: String,
    pub feature_level: Option<i64>,
}

/// `ANeuralNetworks` dynamic enumeration outcome.
#[derive(Debug, Clone)]
pub struct NnapiProbeInfo {
    pub status: String,
    pub deprecated_on_android_15: bool,
    pub devices: Vec<NnapiDeviceInfo>,
}

impl NnapiProbeInfo {
    pub fn failed(status: &str) -> Self {
        Self {
            status: sanitize_token(status, 24),
            deprecated_on_android_15: false,
            devices: Vec::new(),
        }
    }
}

/// One discovered Vulkan Compute physical device.
#[derive(Debug, Clone)]
pub struct VulkanDeviceInfo {
    pub name: String,
    pub vendor_id_hex: String,
    pub device_type: String,
    pub api_version: String,
    pub driver_version_hex: String,
    pub compute_queue_count: u32,
    pub max_compute_shared_memory_bytes: u32,
    pub max_compute_workgroup_invocations: u32,
    pub max_compute_workgroup_size: [u32; 3],
    pub subgroup_size: Option<u32>,
    pub subgroup_arithmetic: Option<bool>,
    pub subgroup_shuffle: Option<bool>,
    pub shader_float16: Option<bool>,
    pub shader_int8: Option<bool>,
    pub storage_16bit: Option<bool>,
    pub storage_8bit: Option<bool>,
    pub shader_integer_dot_product: Option<bool>,
    pub cooperative_matrix: Option<bool>,
    pub device_local_mb: u64,
    pub uma_inferred: bool,
}

/// Vulkan Compute dynamic probe outcome.
#[derive(Debug, Clone)]
pub struct VulkanProbeInfo {
    pub status: String,
    pub devices: Vec<VulkanDeviceInfo>,
}

impl VulkanProbeInfo {
    pub fn failed(status: &str) -> Self {
        Self {
            status: sanitize_token(status, 24),
            devices: Vec::new(),
        }
    }
}

/// Complete sanitized hardware & sandbox probe report (`bellbird-device-report.v1`).
#[derive(Debug, Clone)]
pub struct DeviceProbeReport {
    pub collector: ProbeCollectorInfo,
    pub device: DeviceOsInfo,
    pub soc: SocProbeInfo,
    pub cpu: CpuProbeInfo,
    pub qualcomm_fastrpc: FastRpcProbeInfo,
    pub nnapi: NnapiProbeInfo,
    pub vulkan_compute: VulkanProbeInfo,
}

/// Configuration for running `DeviceProbeReport::collect`.
#[derive(Debug, Clone)]
pub struct ProbeOptions {
    pub collector: ProbeCollectorInfo,
    pub run_bench: bool,
    pub bench_budget_ms: u64,
    pub run_fastrpc: bool,
    pub run_nnapi: bool,
    pub run_vulkan: bool,
}

impl ProbeOptions {
    pub fn cli_default(version: &str, run_bench: bool) -> Self {
        Self {
            collector: ProbeCollectorInfo::cli(version),
            run_bench,
            bench_budget_ms: 2000,
            run_fastrpc: true,
            run_nnapi: true,
            run_vulkan: true,
        }
    }
}

impl DeviceProbeReport {
    /// Collect all enabled probe sections synchronously.
    pub fn collect(opts: &ProbeOptions) -> Self {
        let (device, soc, mut cpu) = probe_base_info();
        if opts.run_bench {
            cpu.kleidiai_bench = probe_kleidiai_microbench(opts.bench_budget_ms);
        }
        let qualcomm_fastrpc = if opts.run_fastrpc {
            probe_qualcomm_fastrpc()
        } else {
            FastRpcProbeInfo::failed("skipped")
        };
        let nnapi = if opts.run_nnapi {
            probe_nnapi(device.sdk_int)
        } else {
            NnapiProbeInfo::failed("skipped")
        };
        let vulkan_compute = if opts.run_vulkan {
            probe_vulkan_compute()
        } else {
            VulkanProbeInfo::failed("skipped")
        };
        Self {
            collector: opts.collector.clone(),
            device,
            soc,
            cpu,
            qualcomm_fastrpc,
            nnapi,
            vulkan_compute,
        }
    }

    /// Render strict, sanitized JSON matching `bellbird-device-report` schema v1.
    pub fn to_json(&self) -> String {
        let bench_json = kleidi_bench_to_json(&self.cpu.kleidiai_bench);
        let fastrpc_json = fastrpc_to_json(&self.qualcomm_fastrpc);
        let nnapi_json = nnapi_to_json(&self.nnapi);
        let vulkan_json = vulkan_to_json(&self.vulkan_compute);
        assemble_staged_report_json(
            &self.collector,
            &self.device,
            &self.soc,
            &self.cpu,
            &bench_json,
            &fastrpc_json,
            &nnapi_json,
            &vulkan_json,
        )
    }

    /// Render a GitHub Issue / PR friendly sanitized Markdown report.
    pub fn to_markdown(&self) -> String {
        let bench_row = kleidi_bench_md_value(&self.cpu.kleidiai_bench);
        let (fastrpc_row, libs_row) = fastrpc_md_values(&self.qualcomm_fastrpc);
        let nnapi_row = nnapi_md_value(&self.nnapi);
        let vulkan_row = vulkan_md_value(&self.vulkan_compute);
        let readiness = compute_readiness_verdict(&self.soc, &self.cpu, &self.qualcomm_fastrpc, &vulkan_row);
        assemble_staged_report_markdown(
            &self.collector,
            &self.device,
            &self.soc,
            &self.cpu,
            &readiness,
            &bench_row,
            &fastrpc_row,
            &libs_row,
            &nnapi_row,
            &vulkan_row,
        )
    }
}

/// Probe device metadata, SoC signals + registry match, and CPU topology (fast, zero risky drivers).
pub fn probe_base_info() -> (DeviceOsInfo, SocProbeInfo, CpuProbeInfo) {
    let device = probe_device_os_info();
    let soc = probe_soc_info();
    let profile = DeviceProfile::probe();
    let cores = probe_raw_core_signals();
    let clusters = profile
        .clusters
        .iter()
        .map(|c| ClusterReport {
            kind: match c.kind {
                ClusterKind::Prime => "prime",
                ClusterKind::Perf => "perf",
                ClusterKind::Little => "little",
                ClusterKind::Uniform => "uniform",
            },
            core_ids: c.core_ids.clone(),
            max_freq_khz: c.max_freq_khz,
            l2_cache_kb: c.l2_cache_kb,
        })
        .collect();

    let f = profile.isa_features;
    let cpu = CpuProbeInfo {
        arch: profile.arch.to_string(),
        logical_cores: profile.logical_cores,
        isa_tier: profile.isa_tier.cache_tag().to_string(),
        hwcap_hex: format!("0x{:x}", f.raw_hwcap),
        hwcap2_hex: format!("0x{:x}", f.raw_hwcap2),
        arm_fp16: f.arm_fp16,
        arm_dotprod: f.arm_dotprod,
        arm_i8mm: f.arm_i8mm,
        arm_bf16: f.arm_bf16,
        arm_sve2: f.arm_sve2,
        arm_sme: f.arm_sme,
        arm_sme2: f.arm_sme2,
        x86_avx2: f.x86_avx2,
        x86_avx512f: f.x86_avx512f,
        live_allowed_cpus: DeviceProfile::live_allowed_cpus(),
        clusters,
        cores,
        kleidiai_bench: KleidiBenchReport::skipped(),
    };
    (device, soc, cpu)
}

fn probe_device_os_info() -> DeviceOsInfo {
    let page_size_bytes = query_page_size_bytes();
    let (total_ram_mb, available_ram_mb, swap_total_mb) = read_meminfo_mb();
    let (adpf_hint_api, thermal_api) = probe_adpf_and_thermal_apis();
    let abi = read_android_sysprop("ro.product.cpu.abi")
        .and_then(|s| sanitize_strict_ident(&s, 24))
        .unwrap_or_else(|| std::env::consts::ARCH.to_string());
    let sdk_int = read_android_sysprop("ro.build.version.sdk").and_then(|s| s.parse::<u32>().ok());
    DeviceOsInfo {
        brand: read_android_sysprop("ro.product.brand").map(|s| sanitize_display(&s, 48)),
        manufacturer: read_android_sysprop("ro.product.manufacturer")
            .map(|s| sanitize_display(&s, 48)),
        model: read_android_sysprop("ro.product.model").map(|s| sanitize_display(&s, 64)),
        device: read_android_sysprop("ro.product.device").map(|s| sanitize_display(&s, 48)),
        android_release: read_android_sysprop("ro.build.version.release")
            .and_then(|s| sanitize_strict_ident(&s, 16)),
        sdk_int,
        abi,
        total_ram_mb,
        available_ram_mb,
        swap_total_mb,
        page_size_bytes,
        adpf_hint_api,
        thermal_api,
        audio_output_sample_rate_hz: None,
        audio_output_frames_per_buffer: None,
    }
}

fn probe_soc_info() -> SocProbeInfo {
    let owned = OwnedSocSignals::probe();
    let borrowed = owned.as_borrowed();
    let resolution = resolve_soc_identity(&borrowed);
    let auth = authorize_accel(&resolution);

    let (matched_id, marketing_name, vendor, backend, target_tag, status, conflict) = match resolution
    {
        SocIdentityResolution::Matched(e) => (
            Some(e.id.to_string()),
            Some(e.marketing_name.to_string()),
            Some(e.vendor.to_string()),
            Some(e.backend.to_string()),
            Some(e.target_tag.to_string()),
            e.status.as_str().to_string(),
            false,
        ),
        SocIdentityResolution::NumericCandidateOnly(e) => (
            Some(e.id.to_string()),
            Some(e.marketing_name.to_string()),
            Some(e.vendor.to_string()),
            Some(e.backend.to_string()),
            Some(e.target_tag.to_string()),
            "numeric_candidate_only".to_string(),
            false,
        ),
        SocIdentityResolution::Conflict { .. } => {
            (None, None, None, None, None, "conflict".to_string(), true)
        }
        SocIdentityResolution::KnownNonQualcomm { vendor } => (
            None,
            None,
            Some(vendor.to_string()),
            None,
            None,
            "known_non_qualcomm".to_string(),
            false,
        ),
        SocIdentityResolution::Unknown => (None, None, None, None, None, "unknown".to_string(), false),
    };

    let (auth_policy, auth_reason) = match auth {
        AccelAuthPolicy::Authoritative { .. } => ("authoritative".to_string(), None),
        AccelAuthPolicy::AllowSelfProbe { .. } => ("allow_self_probe".to_string(), None),
        AccelAuthPolicy::Denied { reason } => ("denied".to_string(), Some(reason.to_string())),
    };

    SocProbeInfo {
        ro_soc_manufacturer: owned.soc_manufacturer.map(|s| sanitize_display(&s, 48)),
        ro_soc_model: owned.soc_model.map(|s| sanitize_display(&s, 48)),
        ro_hardware: owned.hardware.map(|s| sanitize_display(&s, 48)),
        ro_hardware_chipname: read_android_sysprop("ro.hardware.chipname")
            .map(|s| sanitize_display(&s, 48)),
        ro_board_platform: owned.board_platform.map(|s| sanitize_display(&s, 48)),
        ro_mediatek_platform: read_android_sysprop("ro.mediatek.platform")
            .map(|s| sanitize_display(&s, 48)),
        ro_product_board: read_android_sysprop("ro.product.board")
            .map(|s| sanitize_display(&s, 48)),
        soc0_machine: owned.soc_machine.map(|s| sanitize_display(&s, 48)),
        soc0_id: owned
            .soc_id
            .as_deref()
            .and_then(|s| s.trim().parse::<u32>().ok())
            .map(|n| n.to_string()),
        soc0_family: owned.soc_family.map(|s| sanitize_display(&s, 48)),
        matched_id,
        marketing_name,
        vendor,
        backend,
        target_tag,
        status,
        conflict,
        auth_policy,
        auth_reason,
    }
}

fn query_page_size_bytes() -> u64 {
    #[cfg(unix)]
    {
        let v = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        if v > 0 {
            return v as u64;
        }
    }
    4096
}

fn read_meminfo_mb() -> (Option<u64>, Option<u64>, Option<u64>) {
    let Ok(text) = std::fs::read_to_string("/proc/meminfo") else {
        return (None, None, None);
    };
    let mut total = None;
    let mut avail = None;
    let mut swap = None;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            total = rest.split_whitespace().next().and_then(|s| s.parse::<u64>().ok()).map(|kb| kb / 1024);
        } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
            avail = rest.split_whitespace().next().and_then(|s| s.parse::<u64>().ok()).map(|kb| kb / 1024);
        } else if let Some(rest) = line.strip_prefix("SwapTotal:") {
            swap = rest.split_whitespace().next().and_then(|s| s.parse::<u64>().ok()).map(|kb| kb / 1024);
        }
    }
    (total, avail, swap)
}

fn probe_adpf_and_thermal_apis() -> (bool, bool) {
    #[cfg(target_os = "android")]
    {
        let Ok(c_lib) = CString::new("libandroid.so") else {
            return (false, false);
        };
        let raw = unsafe { libc::dlopen(c_lib.as_ptr(), probe_dlopen_flags()) };
        if raw.is_null() {
            return (false, false);
        }
        let guard = ProbeDlHandle(raw);
        type FnGetHintMgr = unsafe extern "C" fn() -> *mut c_void;
        type FnAcquireThermal = unsafe extern "C" fn() -> *mut c_void;
        type FnReleaseThermal = unsafe extern "C" fn(*mut c_void);

        let adpf_ok = unsafe { dlsym_opt::<FnGetHintMgr>(guard.0, "APerformanceHint_getManager") }
            .is_some_and(|f| !unsafe { f() }.is_null());

        let thermal_ok = match (
            unsafe { dlsym_opt::<FnAcquireThermal>(guard.0, "AThermal_acquireManager") },
            unsafe { dlsym_opt::<FnReleaseThermal>(guard.0, "AThermal_releaseManager") },
        ) {
            (Some(acq), Some(rel)) => {
                let mgr = unsafe { acq() };
                if !mgr.is_null() {
                    unsafe { rel(mgr) };
                    true
                } else {
                    false
                }
            }
            _ => false,
        };
        (adpf_ok, thermal_ok)
    }
    #[cfg(not(target_os = "android"))]
    {
        (false, false)
    }
}

#[cfg(test)]
mod tests;
