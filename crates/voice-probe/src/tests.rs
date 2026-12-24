use super::*;

#[test]
fn vendor_public_lib_filter_keeps_only_allowlisted_npu_gpu_libs() {
    let sample = r#"
        # vendor public libraries
        libcdsprpc.so
        libQnnHtp.so 64
        libneuron_adapter.so
        liboem_telemetry.so
        ../escape/libcdsprpc.so
        libOpenCL.so
        libcdsprpc.so
    "#;
    let filtered = filter_vendor_public_lib_lines(sample);
    assert_eq!(
        filtered,
        vec![
            "libOpenCL.so",
            "libQnnHtp.so",
            "libcdsprpc.so",
            "libneuron_adapter.so",
        ]
    );
}

#[test]
fn json_and_markdown_escape_independently_and_handle_nonfinite_floats() {
    assert_eq!(json_str("a\"b\\c\nd"), "\"a\\\"b\\\\c\\nd\"");
    assert_eq!(json_opt_f64(Some(f64::NAN)), "null");
    assert_eq!(json_opt_f64(Some(f64::INFINITY)), "null");
    assert_eq!(json_opt_f64(Some(12.3456)), "12.346");
    assert_eq!(
        md_escape("![img](https://x) <b>Adreno|830`test\nline</b>"),
        "\\!\\[img\\](https://x) \\<b\\>Adreno\\|830'test line\\</b\\>"
    );
    assert_eq!(
        md_code_span("untrusted_app|arm_i8mm`x\ny"),
        "untrusted_app\\|arm_i8mm'x y"
    );
    // Redacts paths, MACs, IMEI/serials BEFORE truncating.
    assert_eq!(sanitize_display("/data/user/0/secret", 64), "[redacted]");
    assert_eq!(sanitize_display("/sdcard/Download/foo", 64), "[redacted]");
    assert_eq!(sanitize_display("aa:bb:cc:dd:ee:ff", 64), "[redacted]");
    assert_eq!(sanitize_display("dev 861234567890123", 10), "[redacted]");
    assert_eq!(sanitize_display("0123456789abcdef", 64), "[redacted]");
    assert_eq!(sanitize_display("小米 15 Pro", 64), "小米 15 Pro");
}

#[test]
fn collect_probe_report_without_bench_produces_valid_json_and_markdown() {
    let opts = ProbeOptions::cli_default("0.1.0", false);
    let report = DeviceProbeReport::collect(&opts);
    let json = report.to_json();
    assert!(json.contains("\"schema_version\": 1"));
    assert!(json.contains("\"report_kind\": \"bellbird-device-report\""));
    assert!(json.contains("\"matched_id\":"));
    assert!(json.contains("\"dlopen_libcdsprpc_status\":"));
    let md = report.to_markdown();
    assert!(md.contains("Bellbird Device Hardware Report"));
    assert!(md.contains("Readiness"));
    assert!(md.contains("FastRPC / Accel Libs"));
}

#[test]
fn hexagon_arch_ver_bcd_and_fastrpc_ipc_roundtrip() {
    assert_eq!(decode_hexagon_arch_ver(0x1008c69), Some(69));
    assert_eq!(decode_hexagon_arch_ver(0x8c79), Some(79));
    assert_eq!(decode_hexagon_arch_ver(0x8c73), Some(73));
    assert_eq!(decode_hexagon_arch_ver(0x8c81), Some(81));
    assert_eq!(decode_hexagon_arch_ver(0x8c85), Some(85));
    assert_eq!(decode_hexagon_arch_ver(0), None);
    assert_eq!(decode_hexagon_arch_ver(0x8cff), None);

    let rt = FastRpcRuntimeProbe {
        dlopen_status: "ok".to_string(),
        dlopen_error_code: None,
        cdsp_hexagon_arch: Some(79),
        cdsp_arch_ver_hex: Some("0x8c79".to_string()),
        cdsp_vtcm_mb: Some(8),
        cdsp_hvx_128b_units: Some(6),
        cdsp_unsigned_pd: Some(true),
        opencl_dlopen_status: "ok".to_string(),
        mtk_neuron_dlopen_status: "not_found".to_string(),
    };
    let encoded = rt.encode_ipc();
    let decoded = FastRpcRuntimeProbe::decode_ipc(&encoded, None);
    assert_eq!(decoded.dlopen_status, "ok");
    assert_eq!(decoded.cdsp_hexagon_arch, Some(79));
    assert_eq!(decoded.cdsp_arch_ver_hex.as_deref(), Some("0x8c79"));
    assert_eq!(decoded.cdsp_vtcm_mb, Some(8));
    assert_eq!(decoded.cdsp_hvx_128b_units, Some(6));
    assert_eq!(decoded.cdsp_unsigned_pd, Some(true));
    assert_eq!(decoded.opencl_dlopen_status, "ok");
    assert_eq!(decoded.mtk_neuron_dlopen_status, "not_found");

    let crashed = FastRpcRuntimeProbe::decode_ipc("crashed", Some("crashed"));
    assert_eq!(crashed.dlopen_status, "crashed");
    assert_eq!(crashed.cdsp_hexagon_arch, None);
}

#[test]
fn mtk_neuron_probe_checks_mgvi_and_versioned_runtime_libs() {
    let mut tried = Vec::new();
    let st = select_mtk_neuron_probe_status(|lib| {
        tried.push(lib.to_string());
        if lib == "libneuron_adapter_mgvi.so" {
            "ok".to_string()
        } else {
            "not_found".to_string()
        }
    });
    assert_eq!(st, "ok");
    assert_eq!(
        tried,
        vec!["libneuronusdk_adapter.mtk.so", "libneuron_adapter_mgvi.so"]
    );

    let st_rt8 = select_mtk_neuron_probe_status(|lib| {
        if lib == "libneuron_runtime.8.so" {
            "ok".to_string()
        } else {
            "not_found".to_string()
        }
    });
    assert_eq!(st_rt8, "runtime_only");

    let st_both = select_mtk_neuron_probe_status(|lib| {
        if matches!(lib, "libneuron_adapter_mgvi.so" | "libneuron_runtime.8.so") {
            "ok".to_string()
        } else {
            "not_found".to_string()
        }
    });
    assert_eq!(st_both, "ok");

    let st_err = select_mtk_neuron_probe_status(|lib| {
        if lib == "libneuron_adapter_mgvi.so" {
            "permission_denied".to_string()
        } else {
            "not_found".to_string()
        }
    });
    assert_eq!(st_err, "permission_denied");

    let st_miss = select_mtk_neuron_probe_status(|_| "not_found".to_string());
    assert_eq!(st_miss, "not_found");
}
