//! JSON and human-readable report rendering for `voice-cli verify-plugin`.

use std::path::Path;

use serde_json::{json, Value};

use super::elf::StaticElfAudit;
use super::VerifyOptions;

pub(crate) struct DynamicSummary {
    pub(crate) passed: usize,
    pub(crate) mandatory_passed: usize,
    pub(crate) mandatory_total: usize,
    pub(crate) skipped: usize,
    pub(crate) failed: usize,
}

pub(crate) fn emit_and_exit_code(
    canonical_so: &Path,
    opts: &VerifyOptions,
    static_audit: &StaticElfAudit,
    static_pass: bool,
    dyn_results: &[Value],
    summary: DynamicSummary,
) -> i32 {
    let overall = if !static_pass || summary.failed > 0 {
        "FAIL"
    } else if !opts.execute || !static_audit.host_compatible {
        "STATIC_PASS_DYNAMIC_SKIPPED"
    } else if summary.mandatory_passed != summary.mandatory_total {
        "FAIL"
    } else {
        "PASS"
    };

    let report = json!({
        "plugin_path": canonical_so.display().to_string(),
        "overall": overall,
        "static_audit": {
            "status": if static_pass { "PASS" } else { "FAIL" },
            "machine": static_audit.machine_name,
            "machine_id": static_audit.machine,
            "host_compatible": static_audit.host_compatible,
            "load_segments": static_audit.load_segments,
            "min_load_align_hex": format!("0x{:x}", static_audit.min_load_align),
            "aligned_16kb": static_audit.aligned_16kb,
            "dt_needed": static_audit.dt_needed,
            "exported_v3_symbols": static_audit.exported_v3_symbols,
            "has_prepare_cache_v3": static_audit.has_prepare_cache_v3,
            "has_diag_sink_v3": static_audit.has_diag_sink_v3,
            "missing_v3_symbols": static_audit.missing_v3_symbols,
            "legacy_symbols_present": static_audit.legacy_symbols_present,
            "errors": static_audit.errors,
        },
        "dynamic_checks": {
            "executed": opts.execute && static_pass && static_audit.host_compatible,
            "passed": summary.passed,
            "mandatory_passed": summary.mandatory_passed,
            "mandatory_total": summary.mandatory_total,
            "skipped": summary.skipped,
            "failed": summary.failed,
            "cases": dyn_results,
        }
    });

    if opts.emit_json {
        println!(
            "{}",
            serde_json::to_string_pretty(&report).unwrap_or_default()
        );
    } else {
        println!(
            "=== Bellbird Plugin Compliance Audit: {} ===",
            canonical_so.display()
        );
        println!(
            "  Static ELF64 : {} (arch={}, loads={}, min_align=0x{:x}, 16KB={})",
            if static_pass { "PASS" } else { "FAIL" },
            static_audit.machine_name,
            static_audit.load_segments,
            static_audit.min_load_align,
            static_audit.aligned_16kb
        );
        println!("  DT_NEEDED    : {:?}", static_audit.dt_needed);
        println!("  v3 Symbols   : {:?}", static_audit.exported_v3_symbols);
        if !static_audit.errors.is_empty() {
            for e in &static_audit.errors {
                println!("  [STATIC ERR] : {e}");
            }
        }
        for item in dyn_results {
            println!(
                "  [{}] {}: {}",
                item["status"].as_str().unwrap_or("?"),
                item["case"].as_str().unwrap_or("?"),
                item["detail"].as_str().unwrap_or("")
            );
        }
        println!("  Overall      : {overall}");
    }

    if overall == "FAIL" {
        1
    } else {
        0
    }
}
