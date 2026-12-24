//! Self-contained JSON & Markdown serializers for `bellbird-device-report` (schema v1).

use std::fmt::Write as _;

use super::{
    CpuProbeInfo, DeviceOsInfo, FastRpcProbeInfo, KleidiBenchReport, NnapiProbeInfo,
    ProbeCollectorInfo, SocProbeInfo, VulkanProbeInfo, PROBE_REPORT_KIND,
    PROBE_REPORT_SCHEMA_VERSION,
};

/// Serialize `KleidiBenchReport` as a JSON object fragment.
pub fn kleidi_bench_to_json(b: &KleidiBenchReport) -> String {
    let mut s = String::with_capacity(256);
    s.push_str("{\n");
    let _ = writeln!(s, "      \"status\": {},", json_str(&b.status));
    let _ = writeln!(s, "      \"isa_tier\": {},", json_str(&b.isa_tier));
    let _ = writeln!(s, "      \"has_arm_kernels\": {},", b.has_arm_kernels);
    let _ = writeln!(s, "      \"threads\": {},", b.threads);
    let _ = writeln!(s, "      \"n\": {},", b.n);
    let _ = writeln!(s, "      \"k\": {},", b.k);
    let _ = writeln!(s, "      \"duration_ms\": {},", b.duration_ms);
    let _ = writeln!(s, "      \"m1_ms\": {},", json_opt_f64(b.m1_ms));
    let _ = writeln!(s, "      \"m4_ms\": {},", json_opt_f64(b.m4_ms));
    let _ = writeln!(s, "      \"m1_gflops\": {},", json_opt_f64(b.m1_gflops));
    let _ = writeln!(s, "      \"m4_gflops\": {}", json_opt_f64(b.m4_gflops));
    s.push_str("    }");
    s
}

/// Compute a concise developer readiness summary from real probed hardware & sandbox facts.
pub fn compute_readiness_verdict(
    soc: &SocProbeInfo,
    cpu: &CpuProbeInfo,
    fastrpc: &FastRpcProbeInfo,
    vulkan_row: &str,
) -> String {
    let mut parts = Vec::new();
    if soc.vendor.as_deref() == Some("qualcomm") || fastrpc.dlopen_libcdsprpc_status == "ok" {
        if fastrpc.dlopen_libcdsprpc_status == "ok" {
            let mut si = Vec::new();
            if let Some(a) = fastrpc.cdsp_hexagon_arch {
                si.push(format!("silicon=v{a}"));
            }
            if let Some(v) = fastrpc.cdsp_vtcm_mb {
                si.push(format!("VTCM={v}MB"));
            }
            if let Some(h) = fastrpc.cdsp_hvx_128b_units {
                si.push(format!("HVX={h}x128B"));
            }
            if let Some(u) = fastrpc.cdsp_unsigned_pd {
                si.push(format!("unsigned_pd={u}"));
            }
            let detail = if si.is_empty() {
                String::new()
            } else {
                format!(" ({})", si.join(", "))
            };
            match soc.auth_policy.as_str() {
                "authoritative" => {
                    let tag = soc.target_tag.as_deref().unwrap_or("qnn");
                    parts.push(format!("QNN HTP: READY [{tag}]{detail}"));
                }
                _ => {
                    let st = &soc.status;
                    parts.push(format!("QNN HTP: CANDIDATE [{st}]{detail}"));
                }
            }
        } else if soc.auth_policy == "authoritative" {
            parts.push(format!(
                "QNN HTP: BLOCKED (FastRPC={} -> CPU fallback)",
                fastrpc.dlopen_libcdsprpc_status
            ));
        }
    }
    parts.push(format!("CPU KleidiAI: {}", cpu.isa_tier));
    if fastrpc.opencl_dlopen_status == "ok" {
        parts.push("OpenCL: ok".to_string());
    }
    if fastrpc.mtk_neuron_dlopen_status == "ok" {
        parts.push("MTK Neuron: ok".to_string());
    }
    if !vulkan_row.starts_with("status=") && !vulkan_row.is_empty() {
        parts.push("Vulkan: ok".to_string());
    }
    parts.join(" · ")
}

/// Serialize `FastRpcProbeInfo` as a JSON object fragment.
pub fn fastrpc_to_json(f: &FastRpcProbeInfo) -> String {
    let mut s = String::with_capacity(512);
    s.push_str("{\n");
    let _ = writeln!(s, "    \"status\": {},", json_str(&f.status));
    s.push_str("    \"nodes\": {");
    for (i, (node, st)) in f.nodes.iter().enumerate() {
        if i > 0 {
            s.push_str(", ");
        }
        let _ = write!(s, "{}: {}", json_str(node), json_str(st.as_str()));
    }
    s.push_str("},\n");
    let _ = writeln!(
        s,
        "    \"vendor_libcdsprpc_stat\": {},",
        json_str(f.vendor_libcdsprpc_stat.as_str())
    );
    let _ = writeln!(
        s,
        "    \"vendor_dsp_cdsp_stat\": {},",
        json_str(f.vendor_dsp_cdsp_stat.as_str())
    );
    let _ = writeln!(
        s,
        "    \"dlopen_libcdsprpc_status\": {},",
        json_str(&f.dlopen_libcdsprpc_status)
    );
    let _ = writeln!(
        s,
        "    \"dlopen_error_code\": {},",
        json_opt_str(&f.dlopen_error_code)
    );
    let _ = writeln!(
        s,
        "    \"cdsp_hexagon_arch\": {},",
        json_opt_u64(f.cdsp_hexagon_arch.map(u64::from))
    );
    let _ = writeln!(
        s,
        "    \"cdsp_arch_ver_hex\": {},",
        json_opt_str(&f.cdsp_arch_ver_hex)
    );
    let _ = writeln!(
        s,
        "    \"cdsp_vtcm_mb\": {},",
        json_opt_u64(f.cdsp_vtcm_mb.map(u64::from))
    );
    let _ = writeln!(
        s,
        "    \"cdsp_hvx_128b_units\": {},",
        json_opt_u64(f.cdsp_hvx_128b_units.map(u64::from))
    );
    let _ = writeln!(
        s,
        "    \"cdsp_unsigned_pd\": {},",
        json_opt_bool(f.cdsp_unsigned_pd)
    );
    let _ = writeln!(
        s,
        "    \"opencl_dlopen_status\": {},",
        json_str(&f.opencl_dlopen_status)
    );
    let _ = writeln!(
        s,
        "    \"mtk_neuron_dlopen_status\": {},",
        json_str(&f.mtk_neuron_dlopen_status)
    );
    let _ = writeln!(
        s,
        "    \"public_libs_status\": {},",
        json_str(&f.public_libs_status)
    );
    s.push_str("    \"vendor_public_libs\": [");
    for (i, lib) in f.vendor_public_libs.iter().enumerate() {
        if i > 0 {
            s.push_str(", ");
        }
        s.push_str(&json_str(lib));
    }
    s.push_str("]\n  }");
    s
}

/// Serialize `NnapiProbeInfo` as a JSON object fragment.
pub fn nnapi_to_json(n: &NnapiProbeInfo) -> String {
    let mut s = String::with_capacity(384);
    s.push_str("{\n");
    let _ = writeln!(s, "    \"status\": {},", json_str(&n.status));
    let _ = writeln!(
        s,
        "    \"deprecated_on_android_15\": {},",
        n.deprecated_on_android_15
    );
    s.push_str("    \"devices\": [");
    for (i, d) in n.devices.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        s.push('\n');
        let _ = write!(
            s,
            "      {{\"name\": {}, \"version\": {}, \"type\": {}, \"feature_level\": {}}}",
            json_str(&d.name),
            json_str(&d.version),
            json_str(&d.device_type),
            json_opt_i64(d.feature_level)
        );
    }
    if !n.devices.is_empty() {
        s.push_str("\n    ");
    }
    s.push_str("]\n  }");
    s
}

/// Serialize `VulkanProbeInfo` as a JSON object fragment.
pub fn vulkan_to_json(v: &VulkanProbeInfo) -> String {
    let mut s = String::with_capacity(512);
    s.push_str("{\n");
    let _ = writeln!(s, "    \"status\": {},", json_str(&v.status));
    s.push_str("    \"devices\": [");
    for (i, d) in v.devices.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        s.push('\n');
        let _ = write!(
            s,
            "      {{\"name\": {}, \"vendor_id\": {}, \"device_type\": {}, \"api_version\": {}, \"driver_version\": {}, \"compute_queue_count\": {}, \"max_compute_shared_memory_bytes\": {}, \"max_compute_workgroup_invocations\": {}, \"max_compute_workgroup_size\": [{}, {}, {}], \"subgroup_size\": {}, \"subgroup_arithmetic\": {}, \"subgroup_shuffle\": {}, \"shader_float16\": {}, \"shader_int8\": {}, \"storage_16bit\": {}, \"storage_8bit\": {}, \"shader_integer_dot_product\": {}, \"cooperative_matrix\": {}, \"device_local_mb\": {}, \"uma_inferred\": {}}}",
            json_str(&d.name),
            json_str(&d.vendor_id_hex),
            json_str(&d.device_type),
            json_str(&d.api_version),
            json_str(&d.driver_version_hex),
            d.compute_queue_count,
            d.max_compute_shared_memory_bytes,
            d.max_compute_workgroup_invocations,
            d.max_compute_workgroup_size[0],
            d.max_compute_workgroup_size[1],
            d.max_compute_workgroup_size[2],
            json_opt_u64(d.subgroup_size.map(u64::from)),
            json_opt_bool(d.subgroup_arithmetic),
            json_opt_bool(d.subgroup_shuffle),
            json_opt_bool(d.shader_float16),
            json_opt_bool(d.shader_int8),
            json_opt_bool(d.storage_16bit),
            json_opt_bool(d.storage_8bit),
            json_opt_bool(d.shader_integer_dot_product),
            json_opt_bool(d.cooperative_matrix),
            d.device_local_mb,
            d.uma_inferred
        );
    }
    if !v.devices.is_empty() {
        s.push_str("\n    ");
    }
    s.push_str("]\n  }");
    s
}

pub fn kleidi_bench_md_value(b: &KleidiBenchReport) -> String {
    if b.status == "ok" {
        format!(
            "{}T · M=1 {} ms ({} GFLOP/s) · M=4 {} ms ({} GFLOP/s) · {} ms wall",
            b.threads,
            fmt_opt_f64(b.m1_ms, 2),
            fmt_opt_f64(b.m1_gflops, 2),
            fmt_opt_f64(b.m4_ms, 2),
            fmt_opt_f64(b.m4_gflops, 2),
            b.duration_ms
        )
    } else {
        b.status.clone()
    }
}

pub fn fastrpc_md_values(f: &FastRpcProbeInfo) -> (String, String) {
    let nodes_str = f
        .nodes
        .iter()
        .map(|(n, st)| format!("{}={}", n, st.as_str()))
        .collect::<Vec<_>>()
        .join(", ");
    let mut cdsp_parts = Vec::new();
    if let Some(a) = f.cdsp_hexagon_arch {
        cdsp_parts.push(format!("v{a}"));
    }
    if let Some(v) = f.cdsp_vtcm_mb {
        cdsp_parts.push(format!("VTCM={v}MB"));
    }
    if let Some(h) = f.cdsp_hvx_128b_units {
        cdsp_parts.push(format!("HVX={h}x128B"));
    }
    if let Some(u) = f.cdsp_unsigned_pd {
        cdsp_parts.push(format!("unsigned_pd={u}"));
    }
    let cdsp_seg = if cdsp_parts.is_empty() {
        String::new()
    } else {
        format!(" · CDSP: {}", cdsp_parts.join(", "))
    };
    let fastrpc_row = format!(
        "dlopen(libcdsprpc.so)={}{} · /vendor/lib64/libcdsprpc.so={} · /vendor/dsp/cdsp={} · nodes: {} · OpenCL={} · MTK-Neuron={}",
        f.dlopen_libcdsprpc_status,
        cdsp_seg,
        f.vendor_libcdsprpc_stat.as_str(),
        f.vendor_dsp_cdsp_stat.as_str(),
        if nodes_str.is_empty() { "none" } else { &nodes_str },
        f.opencl_dlopen_status,
        f.mtk_neuron_dlopen_status,
    );
    let libs_row = if f.vendor_public_libs.is_empty() {
        format!("none (status={})", f.public_libs_status)
    } else {
        f.vendor_public_libs.join(", ")
    };
    (fastrpc_row, libs_row)
}

pub fn nnapi_md_value(n: &NnapiProbeInfo) -> String {
    if n.devices.is_empty() {
        format!("status={}", n.status)
    } else {
        n.devices
            .iter()
            .map(|d| {
                format!(
                    "{} ({}, FL={})",
                    d.name,
                    d.device_type,
                    d.feature_level
                        .map(|v| v.to_string())
                        .unwrap_or_else(|| "N/A".to_string())
                )
            })
            .collect::<Vec<_>>()
            .join("; ")
    }
}

pub fn vulkan_md_value(v: &VulkanProbeInfo) -> String {
    if v.devices.is_empty() {
        format!("status={}", v.status)
    } else {
        let fmt_opt_b = |b: Option<bool>| match b {
            Some(true) => "true",
            Some(false) => "false",
            None => "N/A",
        };
        v.devices
            .iter()
            .map(|d| {
                format!(
                    "{} (API {}, shmem={}KB, sg={}, sg_arith={}, sg_shuf={}, fp16={}, int8={}, s16={}, s8={}, int8_dot={}, coop_mat={}, uma_inferred={})",
                    d.name,
                    d.api_version,
                    d.max_compute_shared_memory_bytes / 1024,
                    d.subgroup_size
                        .map(|s| s.to_string())
                        .unwrap_or_else(|| "N/A".to_string()),
                    fmt_opt_b(d.subgroup_arithmetic),
                    fmt_opt_b(d.subgroup_shuffle),
                    fmt_opt_b(d.shader_float16),
                    fmt_opt_b(d.shader_int8),
                    fmt_opt_b(d.storage_16bit),
                    fmt_opt_b(d.storage_8bit),
                    fmt_opt_b(d.shader_integer_dot_product),
                    fmt_opt_b(d.cooperative_matrix),
                    d.uma_inferred
                )
            })
            .collect::<Vec<_>>()
            .join("; ")
    }
}

/// Assemble a complete schema-v1 JSON report from base info + staged JSON object fragments.
#[allow(clippy::too_many_arguments)]
pub fn assemble_staged_report_json(
    collector: &ProbeCollectorInfo,
    device: &DeviceOsInfo,
    soc: &SocProbeInfo,
    cpu: &CpuProbeInfo,
    bench_json: &str,
    fastrpc_json: &str,
    nnapi_json: &str,
    vulkan_json: &str,
) -> String {
    let mut s = String::with_capacity(4096);
    s.push_str("{\n");
    let _ = writeln!(s, "  \"schema_version\": {},", PROBE_REPORT_SCHEMA_VERSION);
    let _ = writeln!(s, "  \"report_kind\": {},", json_str(PROBE_REPORT_KIND));

    s.push_str("  \"collector\": {\n");
    let _ = writeln!(s, "    \"source\": {},", json_str(&collector.source));
    let _ = writeln!(s, "    \"app_version\": {},", json_str(&collector.app_version));
    let _ = writeln!(
        s,
        "    \"sandbox_context\": {}",
        json_str(&collector.sandbox_context)
    );
    s.push_str("  },\n");

    s.push_str("  \"device\": {\n");
    let _ = writeln!(s, "    \"brand\": {},", json_opt_str(&device.brand));
    let _ = writeln!(
        s,
        "    \"manufacturer\": {},",
        json_opt_str(&device.manufacturer)
    );
    let _ = writeln!(s, "    \"model\": {},", json_opt_str(&device.model));
    let _ = writeln!(s, "    \"device\": {},", json_opt_str(&device.device));
    let _ = writeln!(
        s,
        "    \"android_release\": {},",
        json_opt_str(&device.android_release)
    );
    let _ = writeln!(
        s,
        "    \"sdk_int\": {},",
        json_opt_u64(device.sdk_int.map(u64::from))
    );
    let _ = writeln!(s, "    \"abi\": {},", json_str(&device.abi));
    let _ = writeln!(
        s,
        "    \"total_ram_mb\": {},",
        json_opt_u64(device.total_ram_mb)
    );
    let _ = writeln!(
        s,
        "    \"available_ram_mb\": {},",
        json_opt_u64(device.available_ram_mb)
    );
    let _ = writeln!(
        s,
        "    \"swap_total_mb\": {},",
        json_opt_u64(device.swap_total_mb)
    );
    let _ = writeln!(s, "    \"page_size_bytes\": {},", device.page_size_bytes);
    let _ = writeln!(s, "    \"adpf_hint_api\": {},", device.adpf_hint_api);
    let _ = writeln!(s, "    \"thermal_api\": {},", device.thermal_api);
    let _ = writeln!(
        s,
        "    \"audio_output_sample_rate_hz\": {},",
        json_opt_u64(device.audio_output_sample_rate_hz.map(u64::from))
    );
    let _ = writeln!(
        s,
        "    \"audio_output_frames_per_buffer\": {}",
        json_opt_u64(device.audio_output_frames_per_buffer.map(u64::from))
    );
    s.push_str("  },\n");

    s.push_str("  \"soc\": {\n");
    let _ = writeln!(
        s,
        "    \"ro_soc_manufacturer\": {},",
        json_opt_str(&soc.ro_soc_manufacturer)
    );
    let _ = writeln!(
        s,
        "    \"ro_soc_model\": {},",
        json_opt_str(&soc.ro_soc_model)
    );
    let _ = writeln!(
        s,
        "    \"ro_hardware\": {},",
        json_opt_str(&soc.ro_hardware)
    );
    let _ = writeln!(
        s,
        "    \"ro_hardware_chipname\": {},",
        json_opt_str(&soc.ro_hardware_chipname)
    );
    let _ = writeln!(
        s,
        "    \"ro_board_platform\": {},",
        json_opt_str(&soc.ro_board_platform)
    );
    let _ = writeln!(
        s,
        "    \"ro_mediatek_platform\": {},",
        json_opt_str(&soc.ro_mediatek_platform)
    );
    let _ = writeln!(
        s,
        "    \"ro_product_board\": {},",
        json_opt_str(&soc.ro_product_board)
    );
    let _ = writeln!(
        s,
        "    \"soc0_machine\": {},",
        json_opt_str(&soc.soc0_machine)
    );
    let _ = writeln!(s, "    \"soc0_id\": {},", json_opt_str(&soc.soc0_id));
    let _ = writeln!(
        s,
        "    \"soc0_family\": {},",
        json_opt_str(&soc.soc0_family)
    );
    s.push_str("    \"registry_match\": {\n");
    let _ = writeln!(s, "      \"matched_id\": {},", json_opt_str(&soc.matched_id));
    let _ = writeln!(
        s,
        "      \"marketing_name\": {},",
        json_opt_str(&soc.marketing_name)
    );
    let _ = writeln!(s, "      \"vendor\": {},", json_opt_str(&soc.vendor));
    let _ = writeln!(s, "      \"backend\": {},", json_opt_str(&soc.backend));
    let _ = writeln!(
        s,
        "      \"target_tag\": {},",
        json_opt_str(&soc.target_tag)
    );
    let _ = writeln!(s, "      \"status\": {},", json_str(&soc.status));
    let _ = writeln!(s, "      \"conflict\": {},", soc.conflict);
    let _ = writeln!(s, "      \"auth_policy\": {},", json_str(&soc.auth_policy));
    let _ = writeln!(s, "      \"auth_reason\": {}", json_opt_str(&soc.auth_reason));
    s.push_str("    }\n");
    s.push_str("  },\n");

    s.push_str("  \"cpu\": {\n");
    let _ = writeln!(s, "    \"arch\": {},", json_str(&cpu.arch));
    let _ = writeln!(s, "    \"logical_cores\": {},", cpu.logical_cores);
    let _ = writeln!(s, "    \"isa_tier\": {},", json_str(&cpu.isa_tier));
    let _ = writeln!(s, "    \"hwcap\": {},", json_str(&cpu.hwcap_hex));
    let _ = writeln!(s, "    \"hwcap2\": {},", json_str(&cpu.hwcap2_hex));
    s.push_str("    \"features\": {\n");
    let _ = writeln!(s, "      \"arm_fp16\": {},", cpu.arm_fp16);
    let _ = writeln!(s, "      \"arm_dotprod\": {},", cpu.arm_dotprod);
    let _ = writeln!(s, "      \"arm_i8mm\": {},", cpu.arm_i8mm);
    let _ = writeln!(s, "      \"arm_bf16\": {},", cpu.arm_bf16);
    let _ = writeln!(s, "      \"arm_sve2\": {},", cpu.arm_sve2);
    let _ = writeln!(s, "      \"arm_sme\": {},", cpu.arm_sme);
    let _ = writeln!(s, "      \"arm_sme2\": {},", cpu.arm_sme2);
    let _ = writeln!(s, "      \"x86_avx2\": {},", cpu.x86_avx2);
    let _ = writeln!(s, "      \"x86_avx512f\": {}", cpu.x86_avx512f);
    s.push_str("    },\n");
    let _ = writeln!(
        s,
        "    \"live_allowed_cpus\": {},",
        json_usize_array(&cpu.live_allowed_cpus)
    );
    s.push_str("    \"clusters\": [");
    for (i, c) in cpu.clusters.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        s.push('\n');
        let _ = write!(
            s,
            "      {{\"kind\": {}, \"core_ids\": {}, \"max_freq_khz\": {}, \"l2_cache_kb\": {}}}",
            json_str(c.kind),
            json_usize_array(&c.core_ids),
            c.max_freq_khz,
            c.l2_cache_kb
        );
    }
    if !cpu.clusters.is_empty() {
        s.push_str("\n    ");
    }
    s.push_str("],\n");
    s.push_str("    \"cores\": [");
    for (i, c) in cpu.cores.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        s.push('\n');
        let midr_hex = c.midr_el1.map(|m| format!("0x{m:016x}"));
        let _ = write!(
            s,
            "      {{\"cpu_id\": {}, \"max_freq_khz\": {}, \"cpu_capacity\": {}, \"midr_el1\": {}, \"l2_cache_kb\": {}}}",
            c.cpu_id,
            json_opt_u64(c.max_freq_khz),
            json_opt_u64(c.cpu_capacity.map(u64::from)),
            json_opt_str(&midr_hex),
            json_opt_u64(c.l2_cache_kb)
        );
    }
    if !cpu.cores.is_empty() {
        s.push_str("\n    ");
    }
    s.push_str("],\n");
    let _ = writeln!(s, "    \"kleidiai_bench\": {bench_json}");
    s.push_str("  },\n");
    let _ = writeln!(s, "  \"qualcomm_fastrpc\": {fastrpc_json},");
    let _ = writeln!(s, "  \"nnapi\": {nnapi_json},");
    let _ = writeln!(s, "  \"vulkan_compute\": {vulkan_json}");
    s.push_str("}\n");
    s
}

/// Assemble a GitHub Issue / PR friendly sanitized Markdown report from staged values.
#[allow(clippy::too_many_arguments)]
pub fn assemble_staged_report_markdown(
    collector: &ProbeCollectorInfo,
    device: &DeviceOsInfo,
    soc: &SocProbeInfo,
    cpu: &CpuProbeInfo,
    readiness: &str,
    bench_row: &str,
    fastrpc_row: &str,
    libs_row: &str,
    nnapi_row: &str,
    vulkan_row: &str,
) -> String {
    let mut md = String::with_capacity(2048);
    let brand = device.brand.as_deref().unwrap_or("Unknown");
    let model = device.model.as_deref().unwrap_or("Unknown");
    let _ = writeln!(
        md,
        "### Bellbird Device Hardware Report — {} {}",
        md_escape(brand),
        md_escape(model)
    );
    md.push('\n');
    let _ = writeln!(
        md,
        "> Collector: `{}` v{} (`{}`) · Schema v{} · Sanitized (zero PII / zero network)",
        md_code_span(&collector.source),
        md_escape(&collector.app_version),
        md_code_span(&collector.sandbox_context),
        PROBE_REPORT_SCHEMA_VERSION
    );
    md.push('\n');

    md.push_str("| Field | Value |\n| :--- | :--- |\n");
    let _ = writeln!(md, "| Readiness | {} |", md_escape(readiness));
    let avail_ram = device
        .available_ram_mb
        .map(|v| format!("{v} MB avail"))
        .unwrap_or_else(|| "avail N/A".to_string());
    let swap_ram = device
        .swap_total_mb
        .map(|v| format!("{v} MB swap"))
        .unwrap_or_else(|| "swap N/A".to_string());
    let _ = writeln!(
        md,
        "| Device / OS | {} {} (`{}`) · Android {} (SDK {}) · {} · {} MB RAM ({}, {}) · Page {} B |",
        md_escape(brand),
        md_escape(model),
        md_code_span(device.device.as_deref().unwrap_or("N/A")),
        md_escape(device.android_release.as_deref().unwrap_or("N/A")),
        device
            .sdk_int
            .map(|v| v.to_string())
            .unwrap_or_else(|| "N/A".to_string()),
        md_escape(&device.abi),
        device
            .total_ram_mb
            .map(|v| v.to_string())
            .unwrap_or_else(|| "N/A".to_string()),
        avail_ram,
        swap_ram,
        device.page_size_bytes
    );
    let audio_str = match (
        device.audio_output_sample_rate_hz,
        device.audio_output_frames_per_buffer,
    ) {
        (Some(sr), Some(fb)) => format!("{sr} Hz / {fb} frames"),
        (Some(sr), None) => format!("{sr} Hz"),
        _ => "N/A".to_string(),
    };
    let _ = writeln!(
        md,
        "| Runtime / Audio | `adpf={}` · `thermal={}` · native_audio={} |",
        device.adpf_hint_api, device.thermal_api, audio_str
    );
    let mut extra_soc = String::new();
    if let Some(p) = soc.ro_board_platform.as_deref() {
        let _ = write!(extra_soc, " · `platform={}`", md_code_span(p));
    }
    if let Some(c) = soc.ro_hardware_chipname.as_deref() {
        let _ = write!(extra_soc, " · `chipname={}`", md_code_span(c));
    }
    if let Some(m) = soc.ro_mediatek_platform.as_deref() {
        let _ = write!(extra_soc, " · `mtk={}`", md_code_span(m));
    }
    let _ = writeln!(
        md,
        "| SoC Identity | `ro.soc.model={}` · `soc0/machine={}` · `soc0/soc_id={}` · `ro.soc.manufacturer={}`{} |",
        md_code_span(soc.ro_soc_model.as_deref().unwrap_or("N/A")),
        md_code_span(soc.soc0_machine.as_deref().unwrap_or("N/A")),
        md_code_span(soc.soc0_id.as_deref().unwrap_or("N/A")),
        md_code_span(soc.ro_soc_manufacturer.as_deref().unwrap_or("N/A")),
        extra_soc,
    );
    let _ = writeln!(
        md,
        "| Registry Match | `matched_id={}` · `target_tag={}` · `status={}` · `auth={}` |",
        md_code_span(soc.matched_id.as_deref().unwrap_or("none")),
        md_code_span(soc.target_tag.as_deref().unwrap_or("none")),
        md_code_span(&soc.status),
        md_code_span(&soc.auth_policy),
    );
    let _ = writeln!(
        md,
        "| CPU / ISA | {} cores · `{}` (`fp16={} dotprod={} i8mm={} bf16={} sme2={}`) · `HWCAP={}` / `HWCAP2={}` |",
        cpu.logical_cores,
        md_code_span(&cpu.isa_tier),
        cpu.arm_fp16,
        cpu.arm_dotprod,
        cpu.arm_i8mm,
        cpu.arm_bf16,
        cpu.arm_sme2,
        md_code_span(&cpu.hwcap_hex),
        md_code_span(&cpu.hwcap2_hex),
    );
    let _ = writeln!(md, "| KleidiAI 2s Bench | {} |", md_escape(bench_row));
    let _ = writeln!(md, "| FastRPC / Accel Libs | {} |", md_escape(fastrpc_row));
    let _ = writeln!(md, "| Vendor Public Libs | `{}` |", md_code_span(libs_row));
    let _ = writeln!(md, "| ANeuralNetworks | {} |", md_escape(nnapi_row));
    let _ = writeln!(md, "| Vulkan Compute | {} |", md_escape(vulkan_row));

    if !cpu.clusters.is_empty() {
        md.push_str("\n#### CPU Clusters\n");
        for c in &cpu.clusters {
            let l2_str = if c.l2_cache_kb > 0 {
                format!("`{} KB`", c.l2_cache_kb)
            } else {
                "`N/A`".to_string()
            };
            let first_core = c
                .core_ids
                .first()
                .and_then(|&cid| cpu.cores.iter().find(|x| x.cpu_id == cid));
            let cap_str = first_core
                .and_then(|x| x.cpu_capacity)
                .map(|v| format!(", cap `{v}`"))
                .unwrap_or_default();
            let midr_str = first_core
                .and_then(|x| x.midr_el1)
                .map(|m| format!(", midr `0x{m:08x}`"))
                .unwrap_or_default();
            let _ = writeln!(
                md,
                "- **{}**: cores `{:?}`, max `{} MHz`, L2 {}{}{}",
                c.kind,
                c.core_ids,
                c.max_freq_khz / 1000,
                l2_str,
                cap_str,
                midr_str
            );
        }
    }
    md
}


pub fn json_str(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len() + 2);
    out.push('"');
    for ch in raw.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

pub(super) fn json_opt_str(v: &Option<String>) -> String {
    match v {
        Some(s) => json_str(s),
        None => "null".to_string(),
    }
}

pub(super) fn json_opt_u64(v: Option<u64>) -> String {
    match v {
        Some(n) => n.to_string(),
        None => "null".to_string(),
    }
}

pub(super) fn json_opt_i64(v: Option<i64>) -> String {
    match v {
        Some(n) => n.to_string(),
        None => "null".to_string(),
    }
}

pub(super) fn json_opt_bool(v: Option<bool>) -> String {
    match v {
        Some(b) => b.to_string(),
        None => "null".to_string(),
    }
}

pub(super) fn json_opt_f64(v: Option<f64>) -> String {
    match v {
        Some(x) if x.is_finite() => format!("{x:.3}"),
        _ => "null".to_string(),
    }
}

pub(super) fn json_usize_array(items: &[usize]) -> String {
    let mut out = String::from("[");
    for (i, n) in items.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        let _ = write!(out, "{n}");
    }
    out.push(']');
    out
}

/// Escape plain text inside a GitHub-Flavored Markdown table cell or heading.
/// Preserves parentheses for readability while neutralizing links/images (`[ ] !`),
/// raw HTML (`< >`), emphasis (`* _`), headings (`#`), code spans (`` ` ``), and table pipes (`|`).
pub fn md_escape(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        match ch {
            '\\' | '|' | '[' | ']' | '<' | '>' | '*' | '_' | '#' | '!' => {
                out.push('\\');
                out.push(ch);
            }
            '`' => out.push('\''),
            '\n' | '\r' => out.push(' '),
            c => out.push(c),
        }
    }
    out
}

/// Sanitize text placed inside an inline Markdown code span (`` `...` ``) within a GFM table cell.
/// Inside backticks, GitHub does not interpret backslash escapes for `_` or `(`, so only backticks,
/// table-splitting `|`, and newlines are neutralized.
pub fn md_code_span(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        match ch {
            '|' => out.push_str("\\|"),
            '`' => out.push('\''),
            '\n' | '\r' => out.push(' '),
            c => out.push(c),
        }
    }
    out
}

pub(super) fn fmt_opt_f64(v: Option<f64>, prec: usize) -> String {
    match v {
        Some(x) if x.is_finite() => format!("{x:.prec$}"),
        _ => "N/A".to_string(),
    }
}
