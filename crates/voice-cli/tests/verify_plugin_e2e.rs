#![cfg(all(unix, not(target_os = "android")))]

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;

use serde_json::Value;
use voice_contract::{CancelToken, TtsError};
use voice_hal::plugin_abi::{
    discover_plugin_candidates, AccelPluginLibrary, AccelSubgraphHandle,
};
use voice_hal::{ClusterRole, ClusterThreadPool, NpuCapability};
use voice_models::voxcpm15::accel::{
    PatchDiffusionSolver, PatchSolveInput, PluginLocDiTSolver,
};
use voice_models::voxcpm15::solve_cfm_euler_cfg;
use voice_runtime::accel::{
    recover_resident_if_poisoned, select_execution_profile, AccelBackendHealth, ExecutionProfile,
    PerfHint,
};

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
}

fn compile_cpp_plugin(src: &Path, out_so: &Path, page_size: u32) {
    let include_dir = repo_root().join("crates").join("voice-hal").join("include");
    let st = Command::new("g++")
        .args([
            "-std=c++17",
            "-O2",
            "-fPIC",
            "-fvisibility=hidden",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-shared",
            &format!("-Wl,-z,max-page-size={page_size}"),
            &format!("-Wl,-z,common-page-size={page_size}"),
            "-I",
        ])
        .arg(&include_dir)
        .arg(src)
        .args(["-lm", "-o"])
        .arg(out_so)
        .status()
        .expect("invoke g++");
    assert!(st.success(), "failed to compile {}", src.display());
}

fn run_verify_cli(args: &[&str]) -> (i32, Value) {
    let bin = env!("CARGO_BIN_EXE_voice-cli");
    let out = Command::new(bin)
        .arg("verify-plugin")
        .args(args)
        .arg("--json")
        .output()
        .expect("invoke voice-cli verify-plugin");
    let code = out.status.code().unwrap_or(-1);
    let stdout = String::from_utf8_lossy(&out.stdout);
    let json: Value = serde_json::from_str(&stdout).unwrap_or_else(|e| {
        panic!(
            "invalid JSON output from verify-plugin (exit={code}): {e}\nstdout={stdout}\nstderr={}",
            String::from_utf8_lossy(&out.stderr)
        )
    });
    (code, json)
}

#[test]
fn verify_plugin_e2e_discovery_compliance_fault_crash_and_poison_fallback() {
    let dir = std::env::temp_dir().join(format!(
        "voice_cli_verify_e2e_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let template_src = repo_root()
        .join("plugins")
        .join("voice-plugin-template")
        .join("voice_plugin_template.cpp");
    let template_so = dir.join("libvoice_plugin_template.so");
    compile_cpp_plugin(&template_src, &template_so, 16384);

    // 0. Zero-execution security boundary: passing `--internal-case`, bogus `BELLBIRD_VERIFY_CTRL_FD`,
    //    or default static-only mode MUST NEVER dlopen the plugin (constructor canary never created!).
    let canary_file = dir.join("unauthorized_exec.canary");
    let canary_src = dir.join("canary_plugin.cpp");
    std::fs::write(
        &canary_src,
        format!(
            r#"
#include "voice_accel_plugin.h"
#include <cstdio>
#include <cstring>
#define EXPORT __attribute__((visibility("default")))
__attribute__((constructor)) static void on_load() {{
  FILE* f = std::fopen("{}", "w");
  if (f) {{ std::fputs("ran\n", f); std::fclose(f); }}
}}
extern "C" {{
EXPORT int32_t voice_accel_probe_v3(const char*, const char*, VoiceAccelInfo*) {{ return VOICE_ACCEL_ERR_UNSUP; }}
EXPORT int32_t voice_accel_open_v3(const char*, const char*, const uint8_t[16], const char*, const VoiceAccelOpenConfig*, void** o) {{ if (o) *o = nullptr; return VOICE_ACCEL_ERR_UNSUP; }}
EXPORT int32_t voice_accel_run_v3(void*, const VoiceAccelRunParams*, const VoiceTensorIn*, uint32_t, const VoiceTensorOut*, uint32_t) {{ return VOICE_ACCEL_ERR_UNSUP; }}
EXPORT void voice_accel_close_v3(void*) {{}}
EXPORT const char* voice_accel_last_error_v3(void*) {{ return ""; }}
}}
"#,
            canary_file.display()
        ),
    )
    .unwrap();
    let canary_so = dir.join("libvoice_plugin_canary.so");
    compile_cpp_plugin(&canary_src, &canary_so, 16384);

    let bin = env!("CARGO_BIN_EXE_voice-cli");
    // 0a. Public CLI must reject `--internal-case` with exit=2 and ZERO execution.
    let st_internal = Command::new(bin)
        .args([
            "verify-plugin",
            canary_so.to_str().unwrap(),
            "--internal-case",
            "abi_probe_and_open_negatives",
        ])
        .output()
        .expect("invoke verify-plugin --internal-case");
    assert_eq!(st_internal.status.code(), Some(2));
    assert!(
        !canary_file.exists(),
        "--internal-case executed plugin without authorization!"
    );

    // 0b. Bogus BELLBIRD_VERIFY_CTRL_FD without --execute must reject with exit=2 and ZERO execution.
    let st_env = Command::new(bin)
        .args(["verify-plugin", canary_so.to_str().unwrap()])
        .env("BELLBIRD_VERIFY_CTRL_FD", "3")
        .output()
        .expect("invoke verify-plugin with spoofed CTRL_FD");
    assert_eq!(st_env.status.code(), Some(2));
    assert!(
        !canary_file.exists(),
        "spoofed BELLBIRD_VERIFY_CTRL_FD executed plugin without --execute!"
    );

    // 0c. Default static-only mode on canary plugin passes static audit with ZERO execution.
    let (code_c_static, rep_c_static) = run_verify_cli(&[canary_so.to_str().unwrap()]);
    assert_eq!(code_c_static, 0);
    assert_eq!(rep_c_static["overall"], "STATIC_PASS_DYNAMIC_SKIPPED");
    assert!(
        !canary_file.exists(),
        "static-only mode must never dlopen plugin!"
    );

    // 1. Default static-only mode on template: PASSes static audit without executing plugin code.
    let (code_static, rep_static) = run_verify_cli(&[template_so.to_str().unwrap()]);
    assert_eq!(code_static, 0);
    assert_eq!(rep_static["overall"], "STATIC_PASS_DYNAMIC_SKIPPED");
    assert_eq!(rep_static["static_audit"]["status"], "PASS");
    assert_eq!(rep_static["dynamic_checks"]["executed"], false);

    // 2. Explicit `--execute`: runs all dynamic cases in isolated child subprocesses -> PASS.
    let (code_exec, rep_exec) = run_verify_cli(&[template_so.to_str().unwrap(), "--execute"]);
    assert_eq!(code_exec, 0, "report: {rep_exec}");
    assert_eq!(rep_exec["overall"], "PASS");
    assert_eq!(rep_exec["dynamic_checks"]["executed"], true);
    assert_eq!(rep_exec["dynamic_checks"]["failed"], 0);
    assert_eq!(
        rep_exec["dynamic_checks"]["mandatory_passed"],
        rep_exec["dynamic_checks"]["mandatory_total"]
    );
    assert!(rep_exec["dynamic_checks"]["passed"].as_u64().unwrap() >= 4);

    // 2b. With a bogus `--ref-vel`, independent accuracy gate MUST FAIL!
    let bad_ref = dir.join("bad_ref.bin");
    let bad_ref_bytes: Vec<u8> = (0..512)
        .flat_map(|i| ((i as f32) * -10.0 + 5.0).to_le_bytes())
        .collect();
    std::fs::write(&bad_ref, &bad_ref_bytes).unwrap();
    let (code_bad_ref, rep_bad_ref) = run_verify_cli(&[
        template_so.to_str().unwrap(),
        "--execute",
        "--ref-vel",
        bad_ref.to_str().unwrap(),
    ]);
    assert_eq!(code_bad_ref, 1);
    assert_eq!(rep_bad_ref["overall"], "FAIL");

    // 3. Faulty v3 plugin returning NaN: passes static ELF audit, FAILS `--execute`, AND
    //    poisons AccelBackendHealth when invoked through PluginLocDiTSolver -> CpuOnly fallback.
    let nan_src = dir.join("nan_plugin.cpp");
    std::fs::write(
        &nan_src,
        r#"
#include "voice_accel_plugin.h"
#include <cmath>
#include <cstring>
#include <new>
#define EXPORT __attribute__((visibility("default")))
struct H { int dummy; };
extern "C" {
EXPORT int32_t voice_accel_probe_v3(const char* d, const char* req, VoiceAccelInfo* out) {
  if (!d || !out) return VOICE_ACCEL_ERR_INVALID;
  if (req && req[0] != '\0' && std::strcmp(req, "nanfault:v1") != 0) return VOICE_ACCEL_ERR_UNSUP;
  std::memset(out, 0, sizeof(*out));
  out->abi_version = VOICE_ACCEL_ABI_VERSION;
  std::strncpy(out->backend_id, "nanfault", sizeof(out->backend_id) - 1);
  std::strncpy(out->target_tag, "nanfault:v1", sizeof(out->target_tag) - 1);
  std::strncpy(out->backend_name, "nan-fault-plugin", sizeof(out->backend_name) - 1);
  out->max_batch = 1;
  return VOICE_ACCEL_OK;
}
EXPORT int32_t voice_accel_open_v3(
    const char* r, const char* c, const uint8_t* fp, const char* sg,
    const VoiceAccelOpenConfig* cfg, void** out) {
  if (!out) return VOICE_ACCEL_ERR_INVALID;
  *out = nullptr;
  if (!r || !c || !fp || !sg || !cfg || cfg->abi_version != VOICE_ACCEL_ABI_VERSION) return VOICE_ACCEL_ERR_INVALID;
  if (std::strcmp(sg, "voxcpm2.locdit.b1") != 0) return VOICE_ACCEL_ERR_UNSUP;
  *out = new (std::nothrow) H{1};
  return *out ? VOICE_ACCEL_OK : VOICE_ACCEL_ERR_RUNTIME;
}
EXPORT int32_t voice_accel_run_v3(
    void* h, const VoiceAccelRunParams* p,
    const VoiceTensorIn* ins, uint32_t n_in, const VoiceTensorOut* outs, uint32_t n_out) {
  if (!h || !p || !ins || !outs || n_in != 5 || n_out != 1) return VOICE_ACCEL_ERR_INVALID;
  for (size_t i = 0; i < 512; ++i) outs[0].data[i] = NAN;
  return VOICE_ACCEL_OK;
}
EXPORT int32_t voice_accel_set_perf_v3(void* h, int32_t) {
  return h ? VOICE_ACCEL_OK : VOICE_ACCEL_ERR_INVALID;
}
EXPORT const char* voice_accel_last_error_v3(void*) { return ""; }
EXPORT void voice_accel_close_v3(void* h) { delete static_cast<H*>(h); }
}
"#,
    )
    .unwrap();
    let nan_so = dir.join("libvoice_plugin_nanfault.so");
    compile_cpp_plugin(&nan_src, &nan_so, 16384);

    let (code_nan, rep_nan) = run_verify_cli(&[nan_so.to_str().unwrap(), "--execute"]);
    assert_eq!(code_nan, 1);
    assert_eq!(rep_nan["overall"], "FAIL");
    assert_eq!(rep_nan["static_audit"]["status"], "PASS");
    assert!(rep_nan["dynamic_checks"]["failed"].as_u64().unwrap() >= 1);

    // 4. Crashing v3 plugin calling abort() in run_v3: parent verifier stays alive and marks FAIL.
    let crash_src = dir.join("crash_plugin.cpp");
    std::fs::write(
        &crash_src,
        r#"
#include "voice_accel_plugin.h"
#include <cstdlib>
#include <cstring>
#include <new>
#define EXPORT __attribute__((visibility("default")))
struct H { int dummy; };
extern "C" {
EXPORT int32_t voice_accel_probe_v3(const char* d, const char* req, VoiceAccelInfo* out) {
  if (!d || !out) return VOICE_ACCEL_ERR_INVALID;
  if (req && req[0] != '\0' && std::strcmp(req, "crash:v1") != 0) return VOICE_ACCEL_ERR_UNSUP;
  std::memset(out, 0, sizeof(*out));
  out->abi_version = VOICE_ACCEL_ABI_VERSION;
  std::strncpy(out->backend_id, "crash", sizeof(out->backend_id) - 1);
  std::strncpy(out->target_tag, "crash:v1", sizeof(out->target_tag) - 1);
  std::strncpy(out->backend_name, "crash-plugin", sizeof(out->backend_name) - 1);
  out->max_batch = 1;
  return VOICE_ACCEL_OK;
}
EXPORT int32_t voice_accel_open_v3(
    const char* r, const char* c, const uint8_t* fp, const char* sg,
    const VoiceAccelOpenConfig* cfg, void** out) {
  if (!out) return VOICE_ACCEL_ERR_INVALID;
  *out = nullptr;
  if (!r || !c || !fp || !sg || !cfg || cfg->abi_version != VOICE_ACCEL_ABI_VERSION) return VOICE_ACCEL_ERR_INVALID;
  if (std::strcmp(sg, "voxcpm2.locdit.b1") != 0) return VOICE_ACCEL_ERR_UNSUP;
  *out = new (std::nothrow) H{1};
  return *out ? VOICE_ACCEL_OK : VOICE_ACCEL_ERR_RUNTIME;
}
EXPORT int32_t voice_accel_run_v3(
    void*, const VoiceAccelRunParams*,
    const VoiceTensorIn*, uint32_t, const VoiceTensorOut*, uint32_t) {
  std::abort();
}
EXPORT int32_t voice_accel_set_perf_v3(void* h, int32_t) {
  return h ? VOICE_ACCEL_OK : VOICE_ACCEL_ERR_INVALID;
}
EXPORT const char* voice_accel_last_error_v3(void*) { return ""; }
EXPORT void voice_accel_close_v3(void* h) { delete static_cast<H*>(h); }
}
"#,
    )
    .unwrap();
    let crash_so = dir.join("libvoice_plugin_crash.so");
    compile_cpp_plugin(&crash_src, &crash_so, 16384);

    let (code_crash, rep_crash) = run_verify_cli(&[crash_so.to_str().unwrap(), "--execute"]);
    assert_eq!(code_crash, 1);
    assert_eq!(rep_crash["overall"], "FAIL");
    let cases = rep_crash["dynamic_checks"]["cases"].as_array().unwrap();
    assert!(
        cases.iter().any(|c| {
            c["status"] == "FAIL"
                && c["detail"]
                    .as_str()
                    .unwrap_or("")
                    .contains("terminated by signal")
        }),
        "expected signal-terminated child case in report: {rep_crash}"
    );

    // 5. Multi-plugin discovery -> fallback from failing first candidate -> template -> poison -> CpuOnly.
    let disc_dir = dir.join("discovery");
    std::fs::create_dir_all(&disc_dir).unwrap();
    // Copy a broken/non-ELF file as higher-priority "litert" and the valid template as "template".
    std::fs::write(disc_dir.join("libvoice_plugin_litert.so"), b"not-an-elf").unwrap();
    std::fs::copy(&template_so, disc_dir.join("libvoice_plugin_template.so")).unwrap();

    let candidates = discover_plugin_candidates(&disc_dir, &["qnn", "litert", "vulkan"]);
    assert_eq!(candidates.len(), 2);
    assert_eq!(candidates[0].0, "litert");
    assert_eq!(candidates[1].0, "template");

    let mut chosen: Option<Arc<AccelPluginLibrary>> = None;
    for (_, path) in &candidates {
        if let Ok(lib) = AccelPluginLibrary::load_plugin_file(path, &disc_dir, None, None) {
            chosen = Some(Arc::new(lib));
            break;
        }
    }
    let chosen = chosen.expect("ordered discovery must fall through bad litert to template");
    assert_eq!(chosen.info().backend_id, "template");

    // Now test real runtime NaN fault -> automatic poison -> CpuOnly fallback.
    let nan_lib = Arc::new(
        AccelPluginLibrary::load_plugin_file(&nan_so, &dir, None, None).expect("load nan plugin"),
    );
    let fp = [0x42u8; 16];
    let nan_handle =
        AccelSubgraphHandle::open(Arc::clone(&nan_lib), &dir, &dir, fp, "voxcpm2.locdit.b1")
            .expect("open nan handle");
    let health = Arc::new(AccelBackendHealth::new());
    let solver = PluginLocDiTSolver::with_max_batch_and_health(
        nan_handle,
        fp,
        1,
        Arc::clone(&health),
    );
    let pool = ClusterThreadPool::with_cores(ClusterRole::PerfSteady, vec![0]);
    let mut out = vec![0.0f32; 256];
    let err = solver.solve_patches(
        &PatchSolveInput {
            batch_size: 1,
            patch_size: 4,
            feat_dim: 64,
            mu: &vec![0.1f32; 2048],
            prefix_cond: &vec![0.1f32; 256],
            init_noise: &vec![0.1f32; 256],
            steps: 2,
            cfg_scale: 2.0,
            use_cfg_zero_star: true,
            perf_hint: PerfHint::Sustained,
        },
        &mut out,
        &pool,
        &CancelToken::new(),
    );
    assert!(err.is_err(), "NaN output must fail solve_patches");
    assert!(
        health.is_poisoned(),
        "NaN output must automatically poison AccelBackendHealth"
    );
    let (ep, reason) = select_execution_profile(
        NpuCapability::allow_self_probe("test"),
        Ok(("nanfault", "nanfault:v1")),
        false,
        health.is_poisoned(),
    );
    assert_eq!(ep, ExecutionProfile::CpuOnly);
    assert_eq!(reason, "backend_poisoned");

    // 6. Cross-arch Android aarch64 template (if built) MUST report STATIC_PASS_DYNAMIC_SKIPPED, never PASS.
    let arm64_so = repo_root()
        .join("target")
        .join("plugins")
        .join("arm64-v8a")
        .join("libvoice_plugin_template.so");
    if arm64_so.exists() {
        let (code_arm, rep_arm) = run_verify_cli(&[arm64_so.to_str().unwrap(), "--execute"]);
        assert_eq!(code_arm, 0, "report: {rep_arm}");
        assert_eq!(rep_arm["overall"], "STATIC_PASS_DYNAMIC_SKIPPED");
        assert_eq!(rep_arm["static_audit"]["machine"], "aarch64");
        assert_eq!(rep_arm["static_audit"]["host_compatible"], false);
        assert_eq!(rep_arm["dynamic_checks"]["executed"], false);
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn verify_plugin_e2e_midstep_cancel_cpu_fallback_lm_pf16_and_timeout_grandchild() {
    use std::time::Instant;

    let dir = std::env::temp_dir().join(format!(
        "voice_cli_verify_e2e_ext_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // 1. Mid-step cancel (exact step counter = 2 of 6, no poison) AND
    //    step-2 runtime fault -> auto-poison -> real subsequent CPU `solve_cfm_euler_cfg` execution!
    let step_log = dir.join("step_count.txt");
    let reached_step2 = dir.join("reached_step2.flag");
    let allow_continue = dir.join("allow_continue.flag");
    let midstep_src = dir.join("midstep_plugin.cpp");
    std::fs::write(
        &midstep_src,
        format!(
            r#"
#include "voice_accel_plugin.h"
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <new>
#include <thread>
#include <chrono>
#define EXPORT __attribute__((visibility("default")))
struct H {{ int mode; std::atomic<int> calls{{0}}; }};
static void record_calls(int n) {{
  FILE* f = std::fopen("{}", "w");
  if (f) {{ std::fprintf(f, "%d\n", n); std::fclose(f); }}
}}
extern "C" {{
EXPORT int32_t voice_accel_probe_v3(const char* d, const char* req, VoiceAccelInfo* out) {{
  if (!d || !out) return VOICE_ACCEL_ERR_INVALID;
  if (req && req[0] != '\0' && std::strcmp(req, "mockstep:v1") != 0) return VOICE_ACCEL_ERR_UNSUP;
  std::memset(out, 0, sizeof(*out));
  out->abi_version = VOICE_ACCEL_ABI_VERSION;
  std::strncpy(out->backend_id, "mockstep", sizeof(out->backend_id) - 1);
  std::strncpy(out->target_tag, "mockstep:v1", sizeof(out->target_tag) - 1);
  std::strncpy(out->backend_name, "mock-step-plugin", sizeof(out->backend_name) - 1);
  out->max_batch = 1;
  return VOICE_ACCEL_OK;
}}
EXPORT int32_t voice_accel_open_v3(
    const char* r, const char* c, const uint8_t* fp, const char* sg,
    const VoiceAccelOpenConfig* cfg, void** out) {{
  if (!out) return VOICE_ACCEL_ERR_INVALID;
  *out = nullptr;
  if (!r || !c || !fp || !sg || !cfg || cfg->abi_version != VOICE_ACCEL_ABI_VERSION) return VOICE_ACCEL_ERR_INVALID;
  int mode = 0;
  if (std::strcmp(sg, "voxcpm2.locdit.b1") == 0) {{
    mode = (fp[0] == 0xF2) ? 2 : 1; // 1 = midstep-cancel handshake, 2 = fail on step 2
  }} else {{
    return VOICE_ACCEL_ERR_UNSUP;
  }}
  *out = new (std::nothrow) H{{mode, {{0}}}};
  return *out ? VOICE_ACCEL_OK : VOICE_ACCEL_ERR_RUNTIME;
}}
EXPORT int32_t voice_accel_run_v3(
    void* raw, const VoiceAccelRunParams* p,
    const VoiceTensorIn* ins, uint32_t n_in, const VoiceTensorOut* outs, uint32_t n_out) {{
  if (!raw || !p || !ins || !outs || n_in != 5 || n_out != 1) return VOICE_ACCEL_ERR_INVALID;
  auto* h = static_cast<H*>(raw);
  int step = h->calls.fetch_add(1) + 1;
  if (h->mode == 1) {{
    record_calls(step);
    for (size_t i = 0; i < 512; ++i) outs[0].data[i] = 0.05f * static_cast<float>(step);
    if (step == 2) {{
      FILE* rf = std::fopen("{}", "w");
      if (rf) {{ std::fputs("2\n", rf); std::fclose(rf); }}
      // Wait deterministically for test thread to flip CancelToken & touch allow_continue.flag.
      for (int k = 0; k < 200; ++k) {{
        FILE* cf = std::fopen("{}", "r");
        if (cf) {{ std::fclose(cf); break; }}
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
      }}
    }}
    return VOICE_ACCEL_OK;
  }}
  if (h->mode == 2) {{
    record_calls(step);
    if (step == 2) return VOICE_ACCEL_ERR_RUNTIME;
  }}
  for (size_t i = 0; i < 512; ++i) outs[0].data[i] = 0.1f;
  return VOICE_ACCEL_OK;
}}
EXPORT const char* voice_accel_last_error_v3(void*) {{ return "mock step runtime fault"; }}
EXPORT void voice_accel_close_v3(void* raw) {{ delete static_cast<H*>(raw); }}
}}
"#,
            step_log.display(),
            reached_step2.display(),
            allow_continue.display()
        ),
    )
    .unwrap();
    let midstep_so = dir.join("libvoice_plugin_mockstep.so");
    compile_cpp_plugin(&midstep_src, &midstep_so, 16384);

    let mock_lib = Arc::new(
        AccelPluginLibrary::load_plugin_file(&midstep_so, &dir, None, None).expect("load mockstep"),
    );
    let pool = ClusterThreadPool::with_cores(ClusterRole::PerfSteady, vec![0]);

    // 1a. Mid-step cancel after step 2 of 6: MUST stop at call_count == 2, return Cancelled, NOT poison!
    let cancel_fp = [0xC1u8; 16];
    let h_cancel = AccelSubgraphHandle::open(
        Arc::clone(&mock_lib),
        &dir,
        &dir,
        cancel_fp,
        "voxcpm2.locdit.b1",
    )
    .expect("open midstep cancel handle");
    let health_cancel = Arc::new(AccelBackendHealth::new());
    let solver_cancel = PluginLocDiTSolver::with_max_batch_and_health(
        h_cancel,
        cancel_fp,
        1,
        Arc::clone(&health_cancel),
    );
    let cancel_tok = CancelToken::new();
    let cancel_tok_bg = cancel_tok.clone();
    let reached_bg = reached_step2.clone();
    let allow_bg = allow_continue.clone();
    let trigger = std::thread::spawn(move || {
        for _ in 0..400 {
            if reached_bg.exists() {
                cancel_tok_bg.cancel();
                let _ = std::fs::write(&allow_bg, b"go\n");
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    });
    let mut out_cancel = vec![0.0f32; 256];
    let res_cancel = solver_cancel.solve_patches(
        &PatchSolveInput {
            batch_size: 1,
            patch_size: 4,
            feat_dim: 64,
            mu: &vec![0.1f32; 2048],
            prefix_cond: &vec![0.1f32; 256],
            init_noise: &vec![0.1f32; 256],
            steps: 6,
            cfg_scale: 2.0,
            use_cfg_zero_star: false,
            perf_hint: PerfHint::Sustained,
        },
        &mut out_cancel,
        &pool,
        &cancel_tok,
    );
    trigger.join().unwrap();
    assert_eq!(res_cancel, Err(TtsError::Cancelled));
    assert!(
        !health_cancel.is_poisoned(),
        "mid-step cancellation must NOT poison AccelBackendHealth"
    );
    let recorded_steps: usize = std::fs::read_to_string(&step_log)
        .unwrap()
        .trim()
        .parse()
        .unwrap();
    assert_eq!(
        recorded_steps, 2,
        "mid-step cancellation must stop immediately after step 2 of 6"
    );

    // 1b. Real runtime fault on step 2 -> auto-poison -> production `recover_resident_if_poisoned`
    //     swaps resident onto CPU for Request #2, runs CPU solve cleanly, and NEVER invokes plugin again!
    let fault_fp = [0xF2u8; 16];
    let h_fault = AccelSubgraphHandle::open(
        Arc::clone(&mock_lib),
        &dir,
        &dir,
        fault_fp,
        "voxcpm2.locdit.b1",
    )
    .expect("open step2 fault handle");
    let health_fault = Arc::new(AccelBackendHealth::new());
    let solver_fault = PluginLocDiTSolver::with_max_batch_and_health(
        h_fault,
        fault_fp,
        1,
        Arc::clone(&health_fault),
    );
    enum TestResident {
        Plugin(Box<PluginLocDiTSolver>),
        CpuFallback,
    }
    let resident = std::sync::RwLock::new(Arc::new(TestResident::Plugin(Box::new(solver_fault))));
    let noise = vec![0.15f32; 256];
    let mu_vec = vec![0.1f32; 2048];
    let cond_vec = vec![0.1f32; 256];
    let cpu_rebuilds = std::sync::atomic::AtomicUsize::new(0);
    let cpu_runs = std::sync::atomic::AtomicUsize::new(0);

    let dispatch_request = |out: &mut [f32]| -> Result<(), TtsError> {
        let (slot, _reused) = recover_resident_if_poisoned(
            &resident,
            &health_fault,
            |r| matches!(r, TestResident::Plugin(_)),
            |_| {
                cpu_rebuilds.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                Ok(TestResident::CpuFallback)
            },
        )?;
        match slot.as_ref() {
            TestResident::Plugin(plugin_solver) => plugin_solver.solve_patches(
                &PatchSolveInput {
                    batch_size: 1,
                    patch_size: 4,
                    feat_dim: 64,
                    mu: &mu_vec,
                    prefix_cond: &cond_vec,
                    init_noise: &noise,
                    steps: 6,
                    cfg_scale: 2.0,
                    use_cfg_zero_star: false,
                    perf_hint: PerfHint::Sustained,
                },
                out,
                &pool,
                &CancelToken::new(),
            ),
            TestResident::CpuFallback => {
                cpu_runs.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                let mut cpu_vel = vec![0.0f32; 512];
                solve_cfm_euler_cfg(
                    1,
                    256,
                    &noise,
                    6,
                    2.0,
                    true,
                    &mut cpu_vel,
                    out,
                    &CancelToken::new(),
                    |t, _dt, x_curr, vel_out| {
                        for i in 0..256 {
                            vel_out[i] = 0.2 * x_curr[i] + 0.05 * t;
                            vel_out[256 + i] = 0.1 * x_curr[i];
                        }
                        Ok(())
                    },
                )
            }
        }
    };

    // Request #1: enters plugin -> faults on step 2 -> poisons health!
    let mut out_req1 = vec![0.0f32; 256];
    let res_req1 = dispatch_request(&mut out_req1);
    assert!(matches!(res_req1, Err(TtsError::Internal(_))));
    assert!(health_fault.is_poisoned());
    let calls_after_req1: usize = std::fs::read_to_string(&step_log)
        .unwrap()
        .trim()
        .parse()
        .unwrap();
    assert_eq!(calls_after_req1, 2, "plugin should fault cleanly on step 2");
    assert_eq!(cpu_rebuilds.load(std::sync::atomic::Ordering::SeqCst), 0);

    // Request #2 through the EXACT SAME production recovery entry point: rebuilds resident onto CPU
    // ONCE, executes CPU solver to completion, and NEVER invokes the plugin again!
    let mut out_req2 = vec![f32::NAN; 256];
    dispatch_request(&mut out_req2).expect("Request #2 must recover onto CPU cleanly");
    assert!(out_req2.iter().all(|v| v.is_finite()));
    assert_eq!(cpu_rebuilds.load(std::sync::atomic::Ordering::SeqCst), 1);
    assert_eq!(cpu_runs.load(std::sync::atomic::Ordering::SeqCst), 1);
    let calls_after_req2: usize = std::fs::read_to_string(&step_log)
        .unwrap()
        .trim()
        .parse()
        .unwrap();
    assert_eq!(
        calls_after_req2, 2,
        "poisoned plugin call count MUST stay unchanged on Request #2!"
    );

    // Request #3: reuses CPU resident with zero additional rebuilds and zero plugin calls.
    let mut out_req3 = vec![f32::NAN; 256];
    dispatch_request(&mut out_req3).expect("Request #3 must reuse CPU resident");
    assert!(out_req3.iter().all(|v| v.is_finite()));
    assert_eq!(cpu_rebuilds.load(std::sync::atomic::Ordering::SeqCst), 1);
    assert_eq!(cpu_runs.load(std::sync::atomic::Ordering::SeqCst), 2);
    let calls_after_req3: usize = std::fs::read_to_string(&step_log)
        .unwrap()
        .trim()
        .parse()
        .unwrap();
    assert_eq!(calls_after_req3, 2);

    let (ep, reason) = select_execution_profile(
        NpuCapability::allow_self_probe("test"),
        Ok(("mockstep", "mockstep:v1")),
        true,
        health_fault.is_poisoned(),
    );
    assert_eq!(ep, ExecutionProfile::CpuOnly);
    assert_eq!(reason, "backend_poisoned");

    // 2. Full 3-shard LM + LocDiT mock plugin verified through `verify-plugin --execute`:
    //    exercises KV reset, pf16 [240..256), non-16 partial tail [245..256), len=5 step match & OOB!
    let lm_src = dir.join("full_lm_mock.cpp");
    std::fs::write(
        &lm_src,
        r#"
#include "voice_accel_plugin.h"
#include <cmath>
#include <cstring>
#include <new>
#include <vector>
#define EXPORT __attribute__((visibility("default")))
enum Kind { K_LOCDIT, K_BASE_P0, K_BASE_P1, K_RES };
struct H {
  Kind kind;
  std::vector<float> kv_acc; // [256] deterministic causal summary per position
  H(Kind k) : kind(k), kv_acc(256, 0.0f) {}
};
static bool valid_cstr(const char* s, size_t max_len) {
  if (!s) return false;
  for (size_t i = 0; i < max_len; ++i) if (s[i] == '\0') return true;
  return false;
}
extern "C" {
EXPORT int32_t voice_accel_probe_v3(const char* d, const char* req, VoiceAccelInfo* out) {
  if (!d || d[0] == '\0' || !out) return VOICE_ACCEL_ERR_INVALID;
  if (req && req[0] != '\0' && std::strcmp(req, "mocklm:v1") != 0) return VOICE_ACCEL_ERR_UNSUP;
  std::memset(out, 0, sizeof(*out));
  out->abi_version = VOICE_ACCEL_ABI_VERSION;
  std::strncpy(out->backend_id, "mocklm", sizeof(out->backend_id) - 1);
  std::strncpy(out->target_tag, "mocklm:v1", sizeof(out->target_tag) - 1);
  std::strncpy(out->backend_name, "mock-full-lm-v3", sizeof(out->backend_name) - 1);
  out->max_batch = 1;
  out->flags = VOICE_ACCEL_FLAG_NATIVE_W4A16;
  return VOICE_ACCEL_OK;
}
EXPORT int32_t voice_accel_open_v3(
    const char* r, const char* c, const uint8_t* fp, const char* sg,
    const VoiceAccelOpenConfig* cfg, void** out) {
  if (!out) return VOICE_ACCEL_ERR_INVALID;
  *out = nullptr;
  if (!r || !c || !fp || !sg || !cfg) return VOICE_ACCEL_ERR_INVALID;
  if (cfg->abi_version != VOICE_ACCEL_ABI_VERSION || cfg->flags != 0 || cfg->reserved != 0) return VOICE_ACCEL_ERR_INVALID;
  if (cfg->initial_perf_hint > 2) return VOICE_ACCEL_ERR_INVALID;
  if (!valid_cstr(cfg->target_tag, sizeof(cfg->target_tag))) return VOICE_ACCEL_ERR_INVALID;
  if (cfg->target_tag[0] != '\0' && std::strcmp(cfg->target_tag, "mocklm:v1") != 0) return VOICE_ACCEL_ERR_UNSUP;
  Kind k;
  if (std::strcmp(sg, "voxcpm2.locdit.b1") == 0) k = K_LOCDIT;
  else if (std::strcmp(sg, "voxcpm2.base_lm.p0") == 0) k = K_BASE_P0;
  else if (std::strcmp(sg, "voxcpm2.base_lm.p1") == 0) k = K_BASE_P1;
  else if (std::strcmp(sg, "voxcpm2.res_lm") == 0) k = K_RES;
  else return VOICE_ACCEL_ERR_UNSUP;
  *out = new (std::nothrow) H(k);
  return *out ? VOICE_ACCEL_OK : VOICE_ACCEL_ERR_RUNTIME;
}
EXPORT int32_t voice_accel_run_v3(
    void* raw, const VoiceAccelRunParams* p,
    const VoiceTensorIn* ins, uint32_t n_in, const VoiceTensorOut* outs, uint32_t n_out) {
  if (!raw || !p || !ins || !outs) return VOICE_ACCEL_ERR_INVALID;
  if (p->flags != 0 || p->reserved[0] || p->reserved[1] || p->reserved[2] || p->reserved[3]) return VOICE_ACCEL_ERR_INVALID;
  auto* h = static_cast<H*>(raw);
  if (h->kind == K_LOCDIT) {
    if (p->seq_pos != 0 || p->batch_size != 1 || n_in != 5 || n_out != 1) return VOICE_ACCEL_ERR_INVALID;
    const uint32_t exp_r[5] = {2, 2, 2, 2, 2};
    const uint32_t exp_d0[5] = {4, 2, 4, 1, 1};
    const uint32_t exp_d1[5] = {64, 1024, 64, 1024, 1024};
    for (uint32_t i = 0; i < 5; ++i) {
      if (!ins[i].name || !ins[i].data || ins[i].rank != exp_r[i] || ins[i].dims[0] != exp_d0[i] || ins[i].dims[1] != exp_d1[i])
        return VOICE_ACCEL_ERR_INVALID;
      size_t n = static_cast<size_t>(exp_d0[i]) * exp_d1[i];
      for (size_t j = 0; j < n; ++j) if (!std::isfinite(ins[i].data[j])) return VOICE_ACCEL_ERR_INVALID;
    }
    if (!outs[0].name || !outs[0].data || outs[0].rank != 2 || outs[0].dims[0] != 8 || outs[0].dims[1] != 64)
      return VOICE_ACCEL_ERR_INVALID;
    for (size_t i = 0; i < 256; ++i) {
      float v = std::tanh(ins[0].data[i] * 0.5f + ins[2].data[i] * 0.25f + 0.05f * ins[3].data[i]);
      outs[0].data[i] = v;
      outs[0].data[256 + i] = -0.5f * v;
    }
    return VOICE_ACCEL_OK;
  }
  const uint32_t need_in = (h->kind == K_RES) ? 1u : 3u;
  if (n_in != need_in || n_out != 1 || !ins[0].name || !ins[0].data || !outs[0].name || !outs[0].data)
    return VOICE_ACCEL_ERR_INVALID;
  if (ins[0].rank != 3 || outs[0].rank != 3 || ins[0].dims[0] != 1 || ins[0].dims[2] != 2048 ||
      outs[0].dims[0] != 1 || outs[0].dims[1] != ins[0].dims[1] || outs[0].dims[2] != 2048)
    return VOICE_ACCEL_ERR_INVALID;
  uint32_t t_len = ins[0].dims[1];
  if (t_len == 0 || t_len > 16 || p->seq_pos > 256 || p->seq_pos + t_len > 256)
    return VOICE_ACCEL_ERR_INVALID;
  if (p->seq_pos == 0) std::fill(h->kv_acc.begin(), h->kv_acc.end(), 0.0f);
  for (uint32_t t = 0; t < t_len; ++t) {
    uint32_t pos = p->seq_pos + t;
    float prev = (pos > 0) ? h->kv_acc[pos - 1] : 0.0f;
    const float* xin = ins[0].data + static_cast<size_t>(t) * 2048;
    float* xout = outs[0].data + static_cast<size_t>(t) * 2048;
    float cur = prev * 0.5f + xin[0] * 0.25f;
    h->kv_acc[pos] = cur;
    for (size_t d = 0; d < 2048; ++d) {
      xout[d] = xin[d] * 0.8f + cur * 0.1f;
    }
  }
  return VOICE_ACCEL_OK;
}
EXPORT const char* voice_accel_last_error_v3(void*) { return ""; }
EXPORT void voice_accel_close_v3(void* raw) { delete static_cast<H*>(raw); }
}
"#,
    )
    .unwrap();
    let lm_so = dir.join("libvoice_plugin_mocklm.so");
    compile_cpp_plugin(&lm_src, &lm_so, 16384);

    let (code_lm, rep_lm) = run_verify_cli(&[lm_so.to_str().unwrap(), "--execute"]);
    assert_eq!(code_lm, 0, "LM mock verify-plugin failed: {rep_lm}");
    assert_eq!(rep_lm["overall"], "PASS");
    let lm_cases = rep_lm["dynamic_checks"]["cases"].as_array().unwrap();
    let lm_case = lm_cases
        .iter()
        .find(|c| c["case"] == "lm_kv_bounds_and_contention")
        .expect("missing lm_kv_bounds_and_contention case");
    assert_eq!(
        lm_case["status"], "PASS",
        "expected lm_kv_bounds_and_contention PASS, got: {lm_case}"
    );

    // 3. Timeout + grandchild holding stdout open: verifier MUST kill subtree & finish promptly!
    let hang_src = dir.join("hang_grandchild.cpp");
    std::fs::write(
        &hang_src,
        r#"
#include "voice_accel_plugin.h"
#include <cstring>
#include <unistd.h>
#define EXPORT __attribute__((visibility("default")))
extern "C" {
EXPORT int32_t voice_accel_probe_v3(const char* d, const char*, VoiceAccelInfo* out) {
  if (!d || !out) return VOICE_ACCEL_ERR_INVALID;
  pid_t p = fork();
  if (p == 0) {
    // Detached sleeper grandchild holding stdout fd open!
    sleep(30);
    _exit(0);
  }
  sleep(30);
  return VOICE_ACCEL_ERR_RUNTIME;
}
EXPORT int32_t voice_accel_open_v3(const char*, const char*, const uint8_t*, const char*, const VoiceAccelOpenConfig*, void** o) { if (o) *o = nullptr; return VOICE_ACCEL_ERR_UNSUP; }
EXPORT int32_t voice_accel_run_v3(void*, const VoiceAccelRunParams*, const VoiceTensorIn*, uint32_t, const VoiceTensorOut*, uint32_t) { return VOICE_ACCEL_ERR_UNSUP; }
EXPORT const char* voice_accel_last_error_v3(void*) { return ""; }
EXPORT void voice_accel_close_v3(void*) {}
}
"#,
    )
    .unwrap();
    let hang_so = dir.join("libvoice_plugin_hang.so");
    compile_cpp_plugin(&hang_src, &hang_so, 16384);

    let t0 = Instant::now();
    let (code_hang, rep_hang) = run_verify_cli(&[
        hang_so.to_str().unwrap(),
        "--execute",
        "--case-timeout-ms",
        "500",
    ]);
    let elapsed = t0.elapsed();
    assert_eq!(code_hang, 1);
    assert_eq!(rep_hang["overall"], "FAIL");
    assert!(
        elapsed.as_secs() < 12,
        "hanging grandchild plugin took too long ({elapsed:?}), parent pipe drain likely stalled!"
    );

    // 4. Continuous dual-pipe spammer (infinite writes to BOTH stdout and stderr):
    //    parent bounded per-turn drain + deadline check MUST terminate promptly!
    let spam_src = dir.join("dual_pipe_spam.cpp");
    std::fs::write(
        &spam_src,
        r#"
#include "voice_accel_plugin.h"
#include <cstring>
#include <unistd.h>
#define EXPORT __attribute__((visibility("default")))
extern "C" {
EXPORT int32_t voice_accel_probe_v3(const char* d, const char*, VoiceAccelInfo* out) {
  if (!d || !out) return VOICE_ACCEL_ERR_INVALID;
  char buf[4096];
  std::memset(buf, 'S', sizeof(buf));
  for (;;) {
    ssize_t a = write(1, buf, sizeof(buf));
    ssize_t b = write(2, buf, sizeof(buf));
    if (a < 0 && b < 0) break;
  }
  return VOICE_ACCEL_ERR_RUNTIME;
}
EXPORT int32_t voice_accel_open_v3(const char*, const char*, const uint8_t*, const char*, const VoiceAccelOpenConfig*, void** o) { if (o) *o = nullptr; return VOICE_ACCEL_ERR_UNSUP; }
EXPORT int32_t voice_accel_run_v3(void*, const VoiceAccelRunParams*, const VoiceTensorIn*, uint32_t, const VoiceTensorOut*, uint32_t) { return VOICE_ACCEL_ERR_UNSUP; }
EXPORT const char* voice_accel_last_error_v3(void*) { return ""; }
EXPORT void voice_accel_close_v3(void*) {}
}
"#,
    )
    .unwrap();
    let spam_so = dir.join("libvoice_plugin_spam.so");
    compile_cpp_plugin(&spam_src, &spam_so, 16384);

    let t_spam = Instant::now();
    let (code_spam, rep_spam) = run_verify_cli(&[
        spam_so.to_str().unwrap(),
        "--execute",
        "--case-timeout-ms",
        "500",
    ]);
    let spam_elapsed = t_spam.elapsed();
    assert_eq!(code_spam, 1);
    assert_eq!(rep_spam["overall"], "FAIL");
    assert!(
        spam_elapsed.as_secs() < 12,
        "continuous dual-pipe spammer delayed timeout ({spam_elapsed:?})!"
    );

    // 5. Plugin with `RUNPATH=$ORIGIN` depending on a local sibling `libmock_origin_dep.so`
    //    (mirroring QNN's `RUNPATH=$ORIGIN` + `NEEDED=libonnxruntime.so`) MUST PASS `--execute`!
    let origin_dir = dir.join("origin_bundle");
    std::fs::create_dir_all(&origin_dir).unwrap();
    let dep_src = origin_dir.join("mock_origin_dep.cpp");
    let dep_so = origin_dir.join("libmock_origin_dep.so");
    std::fs::write(
        &dep_src,
        r#"
extern "C" __attribute__((visibility("default"))) float mock_origin_scale(float x) {
  return x * 0.5f;
}
"#,
    )
    .unwrap();
    let st_dep = Command::new("g++")
        .args([
            "-std=c++17",
            "-O2",
            "-fPIC",
            "-shared",
            "-Wl,-soname,libmock_origin_dep.so",
            "-Wl,-z,max-page-size=16384",
            "-Wl,-z,common-page-size=16384",
        ])
        .arg(&dep_src)
        .args(["-o"])
        .arg(&dep_so)
        .status()
        .expect("compile libmock_origin_dep.so");
    assert!(st_dep.success());

    let origin_plugin_src = origin_dir.join("origin_plugin.cpp");
    let origin_plugin_so = origin_dir.join("libvoice_plugin_origin.so");
    std::fs::write(
        &origin_plugin_src,
        r#"
#include "voice_accel_plugin.h"
#include <cmath>
#include <cstring>
#include <new>
#define EXPORT __attribute__((visibility("default")))
extern "C" float mock_origin_scale(float x);
struct H { int dummy; };
static bool valid_cstr(const char* s, size_t n) {
  if (!s) return false;
  for (size_t i = 0; i < n; ++i) if (s[i] == '\0') return true;
  return false;
}
extern "C" {
EXPORT int32_t voice_accel_probe_v3(const char* d, const char* req, VoiceAccelInfo* out) {
  if (!d || d[0] == '\0' || !out) return VOICE_ACCEL_ERR_INVALID;
  if (req && req[0] != '\0' && std::strcmp(req, "origin:v1") != 0) return VOICE_ACCEL_ERR_UNSUP;
  std::memset(out, 0, sizeof(*out));
  out->abi_version = VOICE_ACCEL_ABI_VERSION;
  std::strncpy(out->backend_id, "origin", sizeof(out->backend_id) - 1);
  std::strncpy(out->target_tag, "origin:v1", sizeof(out->target_tag) - 1);
  std::strncpy(out->backend_name, "origin-dep-plugin", sizeof(out->backend_name) - 1);
  out->max_batch = 1;
  return VOICE_ACCEL_OK;
}
EXPORT int32_t voice_accel_open_v3(
    const char* r, const char* c, const uint8_t* fp, const char* sg,
    const VoiceAccelOpenConfig* cfg, void** out) {
  if (!out) return VOICE_ACCEL_ERR_INVALID;
  *out = nullptr;
  if (!r || !c || !fp || !sg || !cfg) return VOICE_ACCEL_ERR_INVALID;
  if (cfg->abi_version != VOICE_ACCEL_ABI_VERSION || cfg->flags != 0 || cfg->reserved != 0) return VOICE_ACCEL_ERR_INVALID;
  if (cfg->initial_perf_hint > 2 || !valid_cstr(cfg->target_tag, sizeof(cfg->target_tag))) return VOICE_ACCEL_ERR_INVALID;
  if (std::strcmp(sg, "voxcpm2.locdit.b1") != 0) return VOICE_ACCEL_ERR_UNSUP;
  *out = new (std::nothrow) H{1};
  return *out ? VOICE_ACCEL_OK : VOICE_ACCEL_ERR_RUNTIME;
}
EXPORT int32_t voice_accel_run_v3(
    void* raw, const VoiceAccelRunParams* p,
    const VoiceTensorIn* ins, uint32_t n_in, const VoiceTensorOut* outs, uint32_t n_out) {
  if (!raw || !p || !ins || !outs || n_in != 5 || n_out != 1) return VOICE_ACCEL_ERR_INVALID;
  if (p->flags != 0 || p->seq_pos != 0 || p->batch_size != 1 || p->reserved[0] || p->reserved[1] || p->reserved[2] || p->reserved[3])
    return VOICE_ACCEL_ERR_INVALID;
  const uint32_t exp_d0[5] = {4, 2, 4, 1, 1};
  const uint32_t exp_d1[5] = {64, 1024, 64, 1024, 1024};
  for (uint32_t i = 0; i < 5; ++i) {
    if (!ins[i].name || !ins[i].data || ins[i].rank != 2 || ins[i].dims[0] != exp_d0[i] || ins[i].dims[1] != exp_d1[i])
      return VOICE_ACCEL_ERR_INVALID;
    size_t n = static_cast<size_t>(exp_d0[i]) * exp_d1[i];
    for (size_t j = 0; j < n; ++j) if (!std::isfinite(ins[i].data[j])) return VOICE_ACCEL_ERR_INVALID;
  }
  if (!outs[0].name || !outs[0].data || outs[0].rank != 2 || outs[0].dims[0] != 8 || outs[0].dims[1] != 64)
    return VOICE_ACCEL_ERR_INVALID;
  for (size_t i = 0; i < 256; ++i) {
    float v = mock_origin_scale(std::tanh(ins[0].data[i] + ins[2].data[i]));
    outs[0].data[i] = v;
    outs[0].data[256 + i] = -0.5f * v;
  }
  return VOICE_ACCEL_OK;
}
EXPORT const char* voice_accel_last_error_v3(void*) { return ""; }
EXPORT void voice_accel_close_v3(void* raw) { delete static_cast<H*>(raw); }
}
"#,
    )
    .unwrap();
    let include_dir = repo_root().join("crates").join("voice-hal").join("include");
    let st_orig = Command::new("g++")
        .args([
            "-std=c++17",
            "-O2",
            "-fPIC",
            "-fvisibility=hidden",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-shared",
            "-Wl,-z,max-page-size=16384",
            "-Wl,-z,common-page-size=16384",
            "-Wl,-rpath,$ORIGIN",
            "-Wl,--enable-new-dtags",
            "-I",
        ])
        .arg(&include_dir)
        .arg(&origin_plugin_src)
        .arg(format!("-L{}", origin_dir.display()))
        .args(["-lmock_origin_dep", "-lm", "-o"])
        .arg(&origin_plugin_so)
        .status()
        .expect("compile origin plugin");
    assert!(st_orig.success());

    let (code_orig, rep_orig) = run_verify_cli(&[origin_plugin_so.to_str().unwrap(), "--execute"]);
    assert_eq!(
        code_orig, 0,
        "$ORIGIN sibling dep plugin MUST pass verify-plugin --execute: {rep_orig}"
    );
    assert_eq!(rep_orig["overall"], "PASS");

    let _ = std::fs::remove_dir_all(&dir);
}
