//! Dynamic ABI v3 compliance test cases executed inside the isolated subprocess sandbox.

#[cfg(unix)]
use std::ffi::{c_char, c_void, CString};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use voice_contract::{CancelToken, TtsError};
#[cfg(unix)]
use voice_hal::plugin_abi::{
    AccelOpenConfig, AccelRunParams, AccelTensorIn, AccelTensorOut, RawVoiceAccelInfo,
    VOICE_ACCEL_ABI_VERSION, VOICE_ACCEL_ERR_UNSUP, VOICE_ACCEL_OK,
};
#[cfg(not(unix))]
use voice_hal::plugin_abi::AccelRunParams;
use voice_hal::plugin_abi::{AccelPluginLibrary, AccelSubgraphHandle, TensorIn, TensorOut};
use voice_hal::{ClusterRole, ClusterThreadPool, NpuCapability};
use voice_models::voxcpm15::accel::{
    LmBackboneAccel, PatchDiffusionSolver, PatchSolveInput, PluginLmBackbone, PluginLocDiTSolver,
};
use voice_models::voxcpm15::{sinusoidal_pos_emb, solve_cfm_euler_cfg};
use voice_runtime::accel::{
    recover_resident_if_poisoned, select_execution_profile, AccelBackendHealth, ExecutionProfile,
    PerfHint,
};

#[cfg(unix)]
use super::sandbox::resolve_raw_sym_same_dso;
use super::sandbox::{apply_child_rlimits, ChildAuthJob};

/// Numerical comparison metrics with safe zero-norm handling.
#[derive(Debug, Clone, Copy)]
pub struct NumericalMetrics {
    pub cosine: f64,
    pub snr_db: f64,
    pub max_abs_err: f64,
}

pub fn compute_cosine_and_snr(
    reference: &[f32],
    candidate: &[f32],
) -> Result<NumericalMetrics, String> {
    if reference.is_empty() || reference.len() != candidate.len() {
        return Err(format!(
            "tensor length mismatch: ref={} vs cand={}",
            reference.len(),
            candidate.len()
        ));
    }
    let mut dot = 0.0f64;
    let mut ref_sq = 0.0f64;
    let mut cand_sq = 0.0f64;
    let mut err_sq = 0.0f64;
    let mut max_abs = 0.0f64;
    for (&r, &c) in reference.iter().zip(candidate.iter()) {
        if !r.is_finite() || !c.is_finite() {
            return Err("non-finite element in numerical comparison".to_string());
        }
        let rf = r as f64;
        let cf = c as f64;
        dot += rf * cf;
        ref_sq += rf * rf;
        cand_sq += cf * cf;
        let diff = (rf - cf).abs();
        err_sq += diff * diff;
        if diff > max_abs {
            max_abs = diff;
        }
    }
    let (cosine, snr_db) = if ref_sq <= 1e-12 && cand_sq <= 1e-12 {
        (1.0, 120.0)
    } else if ref_sq <= 1e-12 || cand_sq <= 1e-12 {
        (0.0, -120.0)
    } else {
        let cos = (dot / (ref_sq.sqrt() * cand_sq.sqrt())).clamp(-1.0, 1.0);
        let snr = if err_sq <= 1e-15 {
            120.0
        } else {
            10.0 * (ref_sq / err_sq).log10()
        };
        (cos, snr)
    };
    Ok(NumericalMetrics {
        cosine,
        snr_db,
        max_abs_err: max_abs,
    })
}

struct LocDitTestInputs {
    x: Vec<f32>,
    mu: Vec<f32>,
    cond: Vec<f32>,
    sin_t: Vec<f32>,
    sin_dt: Vec<f32>,
}

fn deterministic_locdit_inputs() -> LocDitTestInputs {
    let x: Vec<f32> = (0..256).map(|i| ((i as f32) - 128.0) * 0.005).collect();
    let mu: Vec<f32> = (0..2048).map(|i| ((i as f32) * 0.001).sin() * 0.25).collect();
    let cond: Vec<f32> = (0..256).map(|i| ((i as f32) * 0.01).cos() * 0.2).collect();
    let mut sin_t = vec![0.0f32; 1024];
    let mut sin_dt = vec![0.0f32; 1024];
    sinusoidal_pos_emb(0.5, 1024, 1000.0, &mut sin_t);
    sinusoidal_pos_emb(0.0, 1024, 1000.0, &mut sin_dt);
    LocDitTestInputs {
        x,
        mu,
        cond,
        sin_t,
        sin_dt,
    }
}

fn emit_pass(nonce: &str, case_name: &str, detail: &str) -> i32 {
    println!("BELLBIRD_CASE_PASS:{nonce}:{case_name}:{detail}");
    0
}

fn emit_skip(nonce: &str, case_name: &str, detail: &str) -> i32 {
    println!("BELLBIRD_CASE_SKIP:{nonce}:{case_name}:{detail}");
    10
}

struct CaseCtx<'a> {
    so_path: &'a Path,
    rdir: &'a Path,
    req_tag: Option<&'a str>,
    fp: [u8; 16],
    nonce: &'a str,
    case_name: &'a str,
}

#[cfg(unix)]
type RawFnProbe = unsafe extern "C" fn(*const c_char, *const c_char, *mut RawVoiceAccelInfo) -> i32;
#[cfg(unix)]
type RawFnOpen = unsafe extern "C" fn(
    *const c_char,
    *const c_char,
    *const u8,
    *const c_char,
    *const AccelOpenConfig,
    *mut *mut c_void,
) -> i32;
#[cfg(unix)]
type RawFnRun = unsafe extern "C" fn(
    *mut c_void,
    *const AccelRunParams,
    *const AccelTensorIn,
    u32,
    *const AccelTensorOut,
    u32,
) -> i32;
#[cfg(unix)]
type RawFnClose = unsafe extern "C" fn(*mut c_void);

#[cfg(unix)]
struct RawPluginSession {
    dl: *mut c_void,
    fn_probe: RawFnProbe,
    fn_open: RawFnOpen,
    fn_close: RawFnClose,
    fbase: Option<*mut c_void>,
}

#[cfg(unix)]
impl RawPluginSession {
    fn open(so_path: &Path) -> Result<Self, String> {
        let c_so = CString::new(so_path.to_string_lossy().as_bytes())
            .map_err(|_| "invalid canonical plugin path".to_string())?;
        let dl = unsafe { libc::dlopen(c_so.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
        if dl.is_null() {
            return Err("dlopen failed".to_string());
        }
        let mut fbase: Option<*mut c_void> = None;
        let fn_probe: RawFnProbe = match unsafe {
            resolve_raw_sym_same_dso(dl, so_path, &mut fbase, c"voice_accel_probe_v3")
        } {
            Ok(f) => f,
            Err(e) => {
                unsafe { libc::dlclose(dl) };
                return Err(e);
            }
        };
        let fn_open: RawFnOpen = match unsafe {
            resolve_raw_sym_same_dso(dl, so_path, &mut fbase, c"voice_accel_open_v3")
        } {
            Ok(f) => f,
            Err(e) => {
                unsafe { libc::dlclose(dl) };
                return Err(e);
            }
        };
        let fn_close: RawFnClose = match unsafe {
            resolve_raw_sym_same_dso(dl, so_path, &mut fbase, c"voice_accel_close_v3")
        } {
            Ok(f) => f,
            Err(e) => {
                unsafe { libc::dlclose(dl) };
                return Err(e);
            }
        };
        Ok(Self {
            dl,
            fn_probe,
            fn_open,
            fn_close,
            fbase,
        })
    }

    fn resolve_run(&mut self, so_path: &Path) -> Result<RawFnRun, String> {
        unsafe { resolve_raw_sym_same_dso(self.dl, so_path, &mut self.fbase, c"voice_accel_run_v3") }
    }
}

#[cfg(unix)]
impl Drop for RawPluginSession {
    fn drop(&mut self) {
        unsafe { libc::dlclose(self.dl) };
    }
}

fn case_abi_probe_and_open_negatives(ctx: &CaseCtx<'_>) -> i32 {
    #[cfg(unix)]
    {
        let c_rdir = match CString::new(ctx.rdir.to_string_lossy().as_bytes()) {
            Ok(s) => s,
            Err(_) => {
                eprintln!("invalid runtime_dir");
                return 1;
            }
        };
        let raw_sess = match RawPluginSession::open(ctx.so_path) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("{e}");
                return 1;
            }
        };

        // ABI contract: close_v3(NULL) must be a safe no-op.
        unsafe { (raw_sess.fn_close)(std::ptr::null_mut()) };

        // First probe cleanly to obtain the valid baseline `target_tag` for single-mutation tests.
        let mut valid_info = RawVoiceAccelInfo::default();
        let c_req = ctx.req_tag.and_then(|s| CString::new(s).ok());
        let req_ptr = c_req.as_ref().map_or(std::ptr::null(), |s| s.as_ptr());
        if unsafe { (raw_sess.fn_probe)(c_rdir.as_ptr(), req_ptr, &mut valid_info) } != VOICE_ACCEL_OK {
            eprintln!("baseline voice_accel_probe_v3 failed");
            return 1;
        }

        // Probe negatives (one mutation at a time).
        let mut raw = RawVoiceAccelInfo::default();
        if unsafe { (raw_sess.fn_probe)(std::ptr::null(), std::ptr::null(), &mut raw) } == VOICE_ACCEL_OK
        {
            eprintln!("probe_v3 accepted NULL runtime_dir");
            return 1;
        }
        if unsafe { (raw_sess.fn_probe)(c_rdir.as_ptr(), std::ptr::null(), std::ptr::null_mut()) }
            == VOICE_ACCEL_OK
        {
            eprintln!("probe_v3 accepted NULL out_info");
            return 1;
        }
        if unsafe { (raw_sess.fn_probe)(c_rdir.as_ptr(), c"bogus:invalid_999".as_ptr(), &mut raw) }
            == VOICE_ACCEL_OK
        {
            eprintln!("probe_v3 accepted bogus target_tag");
            return 1;
        }

        // Single-mutation open_v3 negatives starting from the VALID baseline config!
        let base_cfg = AccelOpenConfig {
            abi_version: VOICE_ACCEL_ABI_VERSION,
            initial_perf_hint: 0,
            flags: 0,
            reserved: 0,
            target_tag: valid_info.target_tag,
        };
        let mutations: &[(&str, AccelOpenConfig)] = &[
            (
                "abi_version=2",
                AccelOpenConfig {
                    abi_version: 2,
                    ..base_cfg
                },
            ),
            (
                "flags=1",
                AccelOpenConfig {
                    flags: 1,
                    ..base_cfg
                },
            ),
            (
                "reserved=1",
                AccelOpenConfig {
                    reserved: 1,
                    ..base_cfg
                },
            ),
            (
                "initial_perf_hint=99",
                AccelOpenConfig {
                    initial_perf_hint: 99,
                    ..base_cfg
                },
            ),
            (
                "unterminated target_tag",
                AccelOpenConfig {
                    target_tag: [b'a' as c_char; 32],
                    ..base_cfg
                },
            ),
        ];
        for (label, cfg) in mutations {
            let mut h: *mut c_void = std::ptr::dangling_mut::<c_void>();
            let rc = unsafe {
                (raw_sess.fn_open)(
                    c_rdir.as_ptr(),
                    c_rdir.as_ptr(),
                    ctx.fp.as_ptr(),
                    c"voxcpm2.locdit.b1".as_ptr(),
                    cfg,
                    &mut h,
                )
            };
            if rc == VOICE_ACCEL_OK || !h.is_null() {
                eprintln!("open_v3 failed single-mutation check `{label}` (rc={rc})");
                return 1;
            }
        }
    }

    // Safe Rust loader verification (same-DSO dladdr provenance + legacy rejection + validated AccelInfo).
    match AccelPluginLibrary::load_plugin_file(ctx.so_path, ctx.rdir, None, ctx.req_tag) {
        Ok(lib) => {
            let lib = Arc::new(lib);
            if AccelSubgraphHandle::open(
                Arc::clone(&lib),
                ctx.rdir,
                ctx.rdir,
                ctx.fp,
                "voxcpm2.nonexistent",
            )
            .is_ok()
            {
                eprintln!("open_v3 accepted unknown subgraph voxcpm2.nonexistent");
                return 1;
            }
            emit_pass(
                ctx.nonce,
                ctx.case_name,
                &format!(
                    "probed backend={} target={} max_batch={} flags=0x{:x} (single-mutation negatives ok)",
                    lib.info().backend_id,
                    lib.info().target_tag,
                    lib.info().max_batch,
                    lib.info().flags
                ),
            )
        }
        Err(e) => {
            eprintln!("safe loader rejected plugin: {e}");
            1
        }
    }
}

fn case_stateless_locdit_run_negatives_and_nan(ctx: &CaseCtx<'_>) -> i32 {
    let LocDitTestInputs {
        x,
        mu,
        cond,
        sin_t,
        sin_dt,
    } = deterministic_locdit_inputs();

    // Part A: Raw C ABI `voice_accel_run_v3` negatives directly against the plugin symbol
    // (not intercepted by Rust safe wrapper!).
    #[cfg(unix)]
    {
        let c_rdir = CString::new(ctx.rdir.to_string_lossy().as_bytes()).unwrap();
        let mut raw_sess = match RawPluginSession::open(ctx.so_path) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("raw {e}");
                return 1;
            }
        };
        let fn_run = match raw_sess.resolve_run(ctx.so_path) {
            Ok(f) => f,
            Err(e) => {
                eprintln!("{e}");
                return 1;
            }
        };

        let mut info = RawVoiceAccelInfo::default();
        let c_req = ctx.req_tag.and_then(|s| CString::new(s).ok());
        let req_ptr = c_req.as_ref().map_or(std::ptr::null(), |s| s.as_ptr());
        if unsafe { (raw_sess.fn_probe)(c_rdir.as_ptr(), req_ptr, &mut info) } != VOICE_ACCEL_OK {
            eprintln!("raw probe_v3 failed");
            return 1;
        }
        let cfg = AccelOpenConfig {
            abi_version: VOICE_ACCEL_ABI_VERSION,
            initial_perf_hint: 0,
            flags: 0,
            reserved: 0,
            target_tag: info.target_tag,
        };
        let mut handle: *mut c_void = std::ptr::null_mut();
        if unsafe {
            (raw_sess.fn_open)(
                c_rdir.as_ptr(),
                c_rdir.as_ptr(),
                ctx.fp.as_ptr(),
                c"voxcpm2.locdit.b1".as_ptr(),
                &cfg,
                &mut handle,
            )
        } != VOICE_ACCEL_OK
            || handle.is_null()
        {
            eprintln!("raw open_v3(voxcpm2.locdit.b1) failed");
            return 1;
        }

        let ok_params = AccelRunParams::new(1, PerfHint::Balanced.to_abi());
        let mut vel = vec![f32::NAN; 512];
        let raw_good_in = [
            AccelTensorIn {
                name: c"x_in".as_ptr(),
                data: x.as_ptr(),
                rank: 2,
                dims: [4, 64, 0, 0],
            },
            AccelTensorIn {
                name: c"mu_in".as_ptr(),
                data: mu.as_ptr(),
                rank: 2,
                dims: [2, 1024, 0, 0],
            },
            AccelTensorIn {
                name: c"cond_in".as_ptr(),
                data: cond.as_ptr(),
                rank: 2,
                dims: [4, 64, 0, 0],
            },
            AccelTensorIn {
                name: c"sin_t".as_ptr(),
                data: sin_t.as_ptr(),
                rank: 2,
                dims: [1, 1024, 0, 0],
            },
            AccelTensorIn {
                name: c"sin_dt".as_ptr(),
                data: sin_dt.as_ptr(),
                rank: 2,
                dims: [1, 1024, 0, 0],
            },
        ];
        let raw_good_out = [AccelTensorOut {
            name: c"vel_out".as_ptr(),
            data: vel.as_mut_ptr(),
            rank: 2,
            dims: [8, 64, 0, 0],
        }];

        let bad_res_params = AccelRunParams {
            reserved: [1, 0, 0, 0],
            ..ok_params
        };
        let bad_flag_params = AccelRunParams {
            flags: 1,
            ..ok_params
        };
        let raw_null_name = [
            AccelTensorIn {
                name: std::ptr::null(),
                ..raw_good_in[0]
            },
            raw_good_in[1],
            raw_good_in[2],
            raw_good_in[3],
            raw_good_in[4],
        ];
        let raw_overflow_dims = [
            AccelTensorIn {
                dims: [u32::MAX, u32::MAX, 0, 0],
                ..raw_good_in[0]
            },
            raw_good_in[1],
            raw_good_in[2],
            raw_good_in[3],
            raw_good_in[4],
        ];
        let raw_dup_in = [
            raw_good_in[0],
            raw_good_in[1],
            raw_good_in[2],
            raw_good_in[3],
            raw_good_in[4],
            raw_good_in[0],
        ];

        let raw_checks: &[(&str, i32)] = &[
            (
                "NULL handle",
                unsafe {
                    fn_run(
                        std::ptr::null_mut(),
                        &ok_params,
                        raw_good_in.as_ptr(),
                        5,
                        raw_good_out.as_ptr(),
                        1,
                    )
                },
            ),
            (
                "NULL params",
                unsafe {
                    fn_run(
                        handle,
                        std::ptr::null(),
                        raw_good_in.as_ptr(),
                        5,
                        raw_good_out.as_ptr(),
                        1,
                    )
                },
            ),
            (
                "non-zero params.reserved",
                unsafe {
                    fn_run(
                        handle,
                        &bad_res_params,
                        raw_good_in.as_ptr(),
                        5,
                        raw_good_out.as_ptr(),
                        1,
                    )
                },
            ),
            (
                "non-zero params.flags",
                unsafe {
                    fn_run(
                        handle,
                        &bad_flag_params,
                        raw_good_in.as_ptr(),
                        5,
                        raw_good_out.as_ptr(),
                        1,
                    )
                },
            ),
            (
                "NULL tensor name",
                unsafe {
                    fn_run(
                        handle,
                        &ok_params,
                        raw_null_name.as_ptr(),
                        5,
                        raw_good_out.as_ptr(),
                        1,
                    )
                },
            ),
            (
                "overflowing dims",
                unsafe {
                    fn_run(
                        handle,
                        &ok_params,
                        raw_overflow_dims.as_ptr(),
                        5,
                        raw_good_out.as_ptr(),
                        1,
                    )
                },
            ),
            (
                "extra/duplicate 6th input",
                unsafe {
                    fn_run(
                        handle,
                        &ok_params,
                        raw_dup_in.as_ptr(),
                        6,
                        raw_good_out.as_ptr(),
                        1,
                    )
                },
            ),
        ];
        let mut failed_label: Option<&str> = None;
        for (label, rc) in raw_checks {
            if *rc == VOICE_ACCEL_OK {
                failed_label = Some(*label);
                break;
            }
        }
        unsafe { (raw_sess.fn_close)(handle) };
        if let Some(label) = failed_label {
            eprintln!("raw voice_accel_run_v3 accepted `{label}`");
            return 1;
        }
    }

    // Part B: Safe Rust wrapper negatives + NaN/Inf inputs + sentinel-prefilled valid run.
    let lib = match AccelPluginLibrary::load_plugin_file(ctx.so_path, ctx.rdir, None, ctx.req_tag) {
        Ok(l) => Arc::new(l),
        Err(e) => {
            eprintln!("load failed: {e}");
            return 1;
        }
    };
    let handle = match AccelSubgraphHandle::open(
        Arc::clone(&lib),
        ctx.rdir,
        ctx.rdir,
        ctx.fp,
        "voxcpm2.locdit.b1",
    ) {
        Ok(h) => h,
        Err(e) => {
            eprintln!("open(voxcpm2.locdit.b1) failed: {e}");
            return 1;
        }
    };
    let mut vel = vec![f32::NAN; 512];
    let good_in = [
        TensorIn::new(c"x_in", &x, 2, [4, 64, 0, 0]),
        TensorIn::new(c"mu_in", &mu, 2, [2, 1024, 0, 0]),
        TensorIn::new(c"cond_in", &cond, 2, [4, 64, 0, 0]),
        TensorIn::new(c"sin_t", &sin_t, 2, [1, 1024, 0, 0]),
        TensorIn::new(c"sin_dt", &sin_dt, 2, [1, 1024, 0, 0]),
    ];

    let bad_seq = AccelRunParams::for_lm_step(1, PerfHint::Balanced.to_abi());
    if handle
        .run(
            &bad_seq,
            &good_in,
            &mut [TensorOut::new(c"vel_out", &mut vel, 2, [8, 64, 0, 0])],
        )
        .is_ok()
    {
        eprintln!("stateless LocDiT accepted seq_pos=1");
        return 1;
    }

    let ok_params = AccelRunParams::new(1, PerfHint::Balanced.to_abi());
    let bad_shape_in = [
        TensorIn::new(c"x_in", &x, 3, [1, 4, 64, 0]),
        TensorIn::new(c"mu_in", &mu, 2, [2, 1024, 0, 0]),
        TensorIn::new(c"cond_in", &cond, 2, [4, 64, 0, 0]),
        TensorIn::new(c"sin_t", &sin_t, 2, [1, 1024, 0, 0]),
        TensorIn::new(c"sin_dt", &sin_dt, 2, [1, 1024, 0, 0]),
    ];
    if handle
        .run(
            &ok_params,
            &bad_shape_in,
            &mut [TensorOut::new(c"vel_out", &mut vel, 2, [8, 64, 0, 0])],
        )
        .is_ok()
    {
        eprintln!("LocDiT B1 accepted rank-3 x_in instead of native rank-2 [4,64]");
        return 1;
    }

    for bad_val in [f32::NAN, f32::INFINITY] {
        let mut bad_x = x.clone();
        bad_x[7] = bad_val;
        let bad_in = [
            TensorIn::new(c"x_in", &bad_x, 2, [4, 64, 0, 0]),
            TensorIn::new(c"mu_in", &mu, 2, [2, 1024, 0, 0]),
            TensorIn::new(c"cond_in", &cond, 2, [4, 64, 0, 0]),
            TensorIn::new(c"sin_t", &sin_t, 2, [1, 1024, 0, 0]),
            TensorIn::new(c"sin_dt", &sin_dt, 2, [1, 1024, 0, 0]),
        ];
        if handle
            .run(
                &ok_params,
                &bad_in,
                &mut [TensorOut::new(c"vel_out", &mut vel, 2, [8, 64, 0, 0])],
            )
            .is_ok()
        {
            eprintln!("LocDiT B1 accepted non-finite input ({bad_val})");
            return 1;
        }
    }

    // Valid single-step execution MUST overwrite all 512 NaN sentinel elements with finite floats.
    vel.fill(f32::NAN);
    if let Err(e) = handle.run(
        &ok_params,
        &good_in,
        &mut [TensorOut::new(c"vel_out", &mut vel, 2, [8, 64, 0, 0])],
    ) {
        eprintln!("valid single-step run_v3 failed: {e}");
        return 1;
    }
    if !vel.iter().all(|v| v.is_finite()) {
        eprintln!("valid single-step run_v3 left NaN sentinel or produced non-finite vel_out");
        return 1;
    }
    emit_pass(
        ctx.nonce,
        ctx.case_name,
        "raw C + safe wrapper negatives rejected; sentinel-checked finite vel_out[512]",
    )
}

fn case_rust_diffusion_cancel_and_poison_recovery(ctx: &CaseCtx<'_>) -> i32 {
    let lib = match AccelPluginLibrary::load_plugin_file(ctx.so_path, ctx.rdir, None, ctx.req_tag) {
        Ok(l) => Arc::new(l),
        Err(e) => {
            eprintln!("load failed: {e}");
            return 1;
        }
    };
    let handle = match AccelSubgraphHandle::open(
        Arc::clone(&lib),
        ctx.rdir,
        ctx.rdir,
        ctx.fp,
        "voxcpm2.locdit.b1",
    ) {
        Ok(h) => h,
        Err(e) => {
            eprintln!("open(voxcpm2.locdit.b1) failed: {e}");
            return 1;
        }
    };
    let health = Arc::new(AccelBackendHealth::new());
    let solver = PluginLocDiTSolver::with_max_batch_and_health(handle, ctx.fp, 1, Arc::clone(&health));
    let pool = ClusterThreadPool::with_cores(ClusterRole::PerfSteady, vec![0]);
    let LocDitTestInputs {
        x: noise,
        mu,
        cond,
        ..
    } = deterministic_locdit_inputs();
    let mut out = vec![0.0f32; 256];
    let cancel = CancelToken::new();

    if let Err(e) = solver.solve_patches(
        &PatchSolveInput {
            batch_size: 1,
            patch_size: 4,
            feat_dim: 64,
            mu: &mu,
            prefix_cond: &cond,
            init_noise: &noise,
            steps: 6,
            cfg_scale: 2.0,
            use_cfg_zero_star: true,
            perf_hint: PerfHint::Sustained,
        },
        &mut out,
        &pool,
        &cancel,
    ) {
        eprintln!("PluginLocDiTSolver 6-step solve failed: {e}");
        return 1;
    }
    if !out.iter().all(|v| v.is_finite()) {
        eprintln!("PluginLocDiTSolver output contains non-finite values");
        return 1;
    }

    // Cancellation must return Cancelled without poisoning health.
    let cancelled = CancelToken::new();
    cancelled.cancel();
    let res = solver.solve_patches(
        &PatchSolveInput {
            batch_size: 1,
            patch_size: 4,
            feat_dim: 64,
            mu: &mu,
            prefix_cond: &cond,
            init_noise: &noise,
            steps: 6,
            cfg_scale: 2.0,
            use_cfg_zero_star: true,
            perf_hint: PerfHint::Sustained,
        },
        &mut out,
        &pool,
        &cancelled,
    );
    if res != Err(TtsError::Cancelled) || health.is_poisoned() {
        eprintln!(
            "cancel test failed (res={res:?}, poisoned={})",
            health.is_poisoned()
        );
        return 1;
    }

    // Trigger a REAL runtime fault through `PluginLocDiTSolver` (huge finite noise causing
    // Euler/plugin overflow or runtime rejection) -> MUST automatically poison health, block
    // the next plugin request, and route next profile selection to CpuOnly!
    let huge_noise = vec![1.0e38f32; 256];
    let fault_res = solver.solve_patches(
        &PatchSolveInput {
            batch_size: 1,
            patch_size: 4,
            feat_dim: 64,
            mu: &mu,
            prefix_cond: &cond,
            init_noise: &huge_noise,
            steps: 6,
            cfg_scale: 2.0,
            use_cfg_zero_star: false,
            perf_hint: PerfHint::Sustained,
        },
        &mut out,
        &pool,
        &cancel,
    );
    if fault_res.is_ok() {
        // If plugin clamped huge input gracefully, trigger poison explicitly via execute_guarded.
        let _ = health.execute_guarded("LocDiT", &lib.info().backend_name, &cancel, || {
            Err("injected runtime fault".to_string())
        });
    }
    if !health.is_poisoned() {
        eprintln!("runtime fault did not poison AccelBackendHealth");
        return 1;
    }
    let second_req = solver.solve_patches(
        &PatchSolveInput {
            batch_size: 1,
            patch_size: 4,
            feat_dim: 64,
            mu: &mu,
            prefix_cond: &cond,
            init_noise: &noise,
            steps: 6,
            cfg_scale: 2.0,
            use_cfg_zero_star: true,
            perf_hint: PerfHint::Sustained,
        },
        &mut out,
        &pool,
        &cancel,
    );
    if !matches!(second_req, Err(TtsError::Internal(_))) {
        eprintln!("poisoned solver did not reject second request");
        return 1;
    }
    let (ep, reason) = select_execution_profile(
        NpuCapability::allow_self_probe("test"),
        Ok((lib.info().backend_id.as_str(), lib.info().target_tag.as_str())),
        true,
        health.is_poisoned(),
    );
    if ep != ExecutionProfile::CpuOnly || reason != "backend_poisoned" {
        eprintln!(
            "poisoned profile failed to fall back to CpuOnly (ep={ep}, reason={reason})"
        );
        return 1;
    }

    // Verify production resident recovery (`recover_resident_if_poisoned`) swaps from
    // offloaded plugin onto CPU on Request #2 and reuses CPU without invoking plugin on Request #3!
    enum ResidentSlot {
        Plugin(Box<PluginLocDiTSolver>),
        CpuFallback,
    }
    let resident = std::sync::RwLock::new(Arc::new(ResidentSlot::Plugin(Box::new(solver))));
    let mut cpu_rebuilds = 0usize;
    let (slot_req2, reused_req2) = match recover_resident_if_poisoned(
        &resident,
        &health,
        |r| matches!(r, ResidentSlot::Plugin(p) if p.is_poisoned()),
        |_| {
            cpu_rebuilds += 1;
            Ok(ResidentSlot::CpuFallback)
        },
    ) {
        Ok(pair) => pair,
        Err(e) => {
            eprintln!("production recover_resident_if_poisoned failed: {e}");
            return 1;
        }
    };
    if reused_req2 || cpu_rebuilds != 1 || !matches!(*slot_req2, ResidentSlot::CpuFallback) {
        eprintln!(
            "production recovery did not swap resident to CpuFallback (reused={reused_req2}, rebuilds={cpu_rebuilds})"
        );
        return 1;
    }
    let mut cpu_vel = vec![0.0f32; 512];
    let mut cpu_out = vec![f32::NAN; 256];
    if let Err(e) = solve_cfm_euler_cfg(
        1,
        256,
        &noise,
        6,
        2.0,
        true,
        &mut cpu_vel,
        &mut cpu_out,
        &cancel,
        |t, _dt, x_curr, vel_out| {
            for i in 0..256 {
                vel_out[i] = 0.25 * x_curr[i] + 0.1 * t;
                vel_out[256 + i] = 0.15 * x_curr[i];
            }
            Ok(())
        },
    ) {
        eprintln!("post-recovery CPU solve_cfm_euler_cfg failed: {e}");
        return 1;
    }
    if !cpu_out.iter().all(|v| v.is_finite()) {
        eprintln!("post-recovery CPU solve_cfm_euler_cfg produced non-finite output");
        return 1;
    }
    let (_, reused_req3) = match recover_resident_if_poisoned(
        &resident,
        &health,
        |r| matches!(r, ResidentSlot::Plugin(p) if p.is_poisoned()),
        |_| {
            cpu_rebuilds += 1;
            Ok(ResidentSlot::CpuFallback)
        },
    ) {
        Ok(pair) => pair,
        Err(e) => {
            eprintln!("req #3 recover_resident_if_poisoned failed: {e}");
            return 1;
        }
    };
    if !reused_req3 || cpu_rebuilds != 1 {
        eprintln!("req #3 unexpectedly rebuilt CpuFallback (reused={reused_req3}, rebuilds={cpu_rebuilds})");
        return 1;
    }
    emit_pass(
        ctx.nonce,
        ctx.case_name,
        "6-step Rust diffusion + cancel (no poison) + poison->recover_resident_if_poisoned->CPU solver ok",
    )
}

fn case_lm_kv_bounds_and_contention(ctx: &CaseCtx<'_>) -> i32 {
    // Check raw open_v3 return code first: ONLY `VOICE_ACCEL_ERR_UNSUP` (-3) is allowed to SKIP!
    #[cfg(unix)]
    {
        let c_rdir = CString::new(ctx.rdir.to_string_lossy().as_bytes()).unwrap();
        let raw_sess = match RawPluginSession::open(ctx.so_path) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("{e}");
                return 1;
            }
        };
        let mut info = RawVoiceAccelInfo::default();
        let c_req = ctx.req_tag.and_then(|s| CString::new(s).ok());
        let req_ptr = c_req.as_ref().map_or(std::ptr::null(), |s| s.as_ptr());
        if unsafe { (raw_sess.fn_probe)(c_rdir.as_ptr(), req_ptr, &mut info) } != VOICE_ACCEL_OK {
            eprintln!("probe_v3 failed in LM check");
            return 1;
        }
        let cfg = AccelOpenConfig {
            abi_version: VOICE_ACCEL_ABI_VERSION,
            initial_perf_hint: 0,
            flags: 0,
            reserved: 0,
            target_tag: info.target_tag,
        };
        let mut h_test: *mut c_void = std::ptr::null_mut();
        let rc = unsafe {
            (raw_sess.fn_open)(
                c_rdir.as_ptr(),
                c_rdir.as_ptr(),
                ctx.fp.as_ptr(),
                c"voxcpm2.base_lm.p0".as_ptr(),
                &cfg,
                &mut h_test,
            )
        };
        if !h_test.is_null() {
            unsafe { (raw_sess.fn_close)(h_test) };
        }
        if rc == VOICE_ACCEL_ERR_UNSUP {
            return emit_skip(
                ctx.nonce,
                ctx.case_name,
                "plugin returned VOICE_ACCEL_ERR_UNSUP for LM shards (optional for Hybrid plugins)",
            );
        }
        if rc != VOICE_ACCEL_OK {
            eprintln!(
                "open_v3(voxcpm2.base_lm.p0) failed with non-UNSUP error rc={rc} (only ERR_UNSUP may skip)"
            );
            return 1;
        }
    }

    let lib = match AccelPluginLibrary::load_plugin_file(ctx.so_path, ctx.rdir, None, ctx.req_tag) {
        Ok(l) => Arc::new(l),
        Err(e) => {
            eprintln!("load failed: {e}");
            return 1;
        }
    };
    let shards = AccelSubgraphHandle::open(
        Arc::clone(&lib),
        ctx.rdir,
        ctx.rdir,
        ctx.fp,
        "voxcpm2.base_lm.p0",
    )
    .and_then(|p0| {
        AccelSubgraphHandle::open(
            Arc::clone(&lib),
            ctx.rdir,
            ctx.rdir,
            ctx.fp,
            "voxcpm2.base_lm.p1",
        )
        .and_then(|p1| {
            AccelSubgraphHandle::open(
                Arc::clone(&lib),
                ctx.rdir,
                ctx.rdir,
                ctx.fp,
                "voxcpm2.res_lm",
            )
            .map(|res| (p0, p1, res))
        })
    });
    let (p0, p1, res) = match shards {
        Ok(s) => s,
        Err(e) => {
            eprintln!("LM shard open failed after base_lm.p0 succeeded: {e}");
            return 1;
        }
    };
    let health = Arc::new(AccelBackendHealth::new());
    let lm = PluginLmBackbone::new(p0, p1, res, health);
    let cancel = CancelToken::new();
    let mut s1 = match lm.acquire_session(&cancel) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("acquire_session failed: {e}");
            return 1;
        }
    };
    if lm.acquire_session(&cancel).is_ok() {
        eprintln!("LM session gate allowed concurrent acquisition");
        return 1;
    }
    let x = vec![0.01f32; PluginLmBackbone::HIDDEN_DIM];
    let cos = vec![1.0f32; PluginLmBackbone::HEAD_DIM];
    let sin = vec![0.0f32; PluginLmBackbone::HEAD_DIM];
    let mut out0_a = vec![f32::NAN; PluginLmBackbone::HIDDEN_DIM];
    let mut out0_b = vec![f32::NAN; PluginLmBackbone::HIDDEN_DIM];
    let mut out_tmp = vec![f32::NAN; PluginLmBackbone::HIDDEN_DIM];

    // KV reset determinism check: pos=0 -> out0_a, advance to pos=255, then pos=0 -> out0_b.
    if let Err(e) = s1.step_base(&x, 0, &cos, &sin, PerfHint::Balanced, &mut out0_a, &cancel) {
        eprintln!("step_base(pos=0 #1) failed: {e}");
        return 1;
    }
    if let Err(e) = s1.step_base(&x, 255, &cos, &sin, PerfHint::Balanced, &mut out_tmp, &cancel) {
        eprintln!("step_base(pos=255) failed: {e}");
        return 1;
    }
    if let Err(e) = s1.step_base(&x, 0, &cos, &sin, PerfHint::Balanced, &mut out0_b, &cancel) {
        eprintln!("step_base(pos=0 #2 reset) failed: {e}");
        return 1;
    }
    let reset_diff = out0_a
        .iter()
        .zip(out0_b.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    if reset_diff > 1e-4 {
        eprintln!("LM KV reset at pos=0 was not deterministic (max_diff={reset_diff})");
        return 1;
    }

    // Valid pf16 tail prefill at pos=240..256 (full 16-token chunk at max_seq boundary).
    let x16 = vec![0.01f32; 16 * PluginLmBackbone::HIDDEN_DIM];
    let c16 = vec![1.0f32; 16 * PluginLmBackbone::HEAD_DIM];
    let s16 = vec![0.0f32; 16 * PluginLmBackbone::HEAD_DIM];
    let mut o16 = vec![f32::NAN; 16 * PluginLmBackbone::HIDDEN_DIM];
    if let Err(e) =
        s1.prefill_base(&x16, 240, 16, &c16, &s16, PerfHint::Balanced, &mut o16, &cancel)
    {
        eprintln!("valid pf16 tail prefill(pos=240, len=16) failed: {e}");
        return 1;
    }
    if !o16.iter().all(|v| v.is_finite()) {
        eprintln!("pf16 tail prefill(pos=240, len=16) returned non-finite values");
        return 1;
    }

    // Valid non-16 partial tail prefill at pos=245..256 (len=11, exercises pf16 chunking + tail fallback).
    let x11 = vec![0.02f32; 11 * PluginLmBackbone::HIDDEN_DIM];
    let c11 = vec![1.0f32; 11 * PluginLmBackbone::HEAD_DIM];
    let s11 = vec![0.0f32; 11 * PluginLmBackbone::HEAD_DIM];
    let mut o11 = vec![f32::NAN; 11 * PluginLmBackbone::HIDDEN_DIM];
    if let Err(e) =
        s1.prefill_base(&x11, 245, 11, &c11, &s11, PerfHint::Balanced, &mut o11, &cancel)
    {
        eprintln!("valid non-16 partial tail prefill(pos=245, len=11) failed: {e}");
        return 1;
    }
    if !o11.iter().all(|v| v.is_finite()) {
        eprintln!("non-16 partial tail prefill(pos=245, len=11) returned non-finite values");
        return 1;
    }

    // Non-16 prefill equivalence vs token-by-token step_base across pos=0..5.
    let x5: Vec<f32> = (0..5 * PluginLmBackbone::HIDDEN_DIM)
        .map(|i| ((i % 97) as f32 - 48.0) * 0.002)
        .collect();
    let c5 = vec![1.0f32; 5 * PluginLmBackbone::HEAD_DIM];
    let s5 = vec![0.0f32; 5 * PluginLmBackbone::HEAD_DIM];
    let mut o5_pf = vec![f32::NAN; 5 * PluginLmBackbone::HIDDEN_DIM];
    if let Err(e) = s1.prefill_base(&x5, 0, 5, &c5, &s5, PerfHint::Balanced, &mut o5_pf, &cancel) {
        eprintln!("prefill_base(pos=0, len=5) failed: {e}");
        return 1;
    }
    let mut o5_step = vec![f32::NAN; 5 * PluginLmBackbone::HIDDEN_DIM];
    for tok in 0..5 {
        let xb = &x5[tok * PluginLmBackbone::HIDDEN_DIM..(tok + 1) * PluginLmBackbone::HIDDEN_DIM];
        let cb = &c5[tok * PluginLmBackbone::HEAD_DIM..(tok + 1) * PluginLmBackbone::HEAD_DIM];
        let sb = &s5[tok * PluginLmBackbone::HEAD_DIM..(tok + 1) * PluginLmBackbone::HEAD_DIM];
        let ob =
            &mut o5_step[tok * PluginLmBackbone::HIDDEN_DIM..(tok + 1) * PluginLmBackbone::HIDDEN_DIM];
        if let Err(e) = s1.step_base(xb, tok, cb, sb, PerfHint::Balanced, ob, &cancel) {
            eprintln!("step_base(pos={tok}) equivalence check failed: {e}");
            return 1;
        }
    }
    let pf_step_diff = o5_pf
        .iter()
        .zip(o5_step.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    if !pf_step_diff.is_finite() || pf_step_diff > 1e-2 {
        eprintln!(
            "prefill_base(pos=0, len=5) diverged from token-by-token step_base (max_diff={pf_step_diff})"
        );
        return 1;
    }

    // OOB bounds checks on base_lm: pos=256 and prefill(255+2).
    if s1
        .step_base(&x, 256, &cos, &sin, PerfHint::Balanced, &mut out_tmp, &cancel)
        .is_ok()
    {
        eprintln!("step_base(pos=256) was not rejected");
        return 1;
    }
    let x2 = vec![0.01f32; 2 * PluginLmBackbone::HIDDEN_DIM];
    let c2 = vec![1.0f32; 2 * PluginLmBackbone::HEAD_DIM];
    let s2 = vec![0.0f32; 2 * PluginLmBackbone::HEAD_DIM];
    let mut o2 = vec![f32::NAN; 2 * PluginLmBackbone::HIDDEN_DIM];
    if s1
        .prefill_base(&x2, 255, 2, &c2, &s2, PerfHint::Balanced, &mut o2, &cancel)
        .is_ok()
    {
        eprintln!("prefill_base(255+2) was not rejected");
        return 1;
    }

    // Full `res_lm` coverage: KV reset determinism, pf16 [240..256), non-16 partial tail
    // [245..256), len=5 prefill vs token-by-token step_res match, and OOB rejection!
    let mut r0_a = vec![f32::NAN; PluginLmBackbone::HIDDEN_DIM];
    let mut r0_b = vec![f32::NAN; PluginLmBackbone::HIDDEN_DIM];
    if let Err(e) = s1.step_res(&x, 0, PerfHint::Balanced, &mut r0_a, &cancel) {
        eprintln!("step_res(pos=0 #1) failed: {e}");
        return 1;
    }
    if let Err(e) = s1.step_res(&x, 255, PerfHint::Balanced, &mut out_tmp, &cancel) {
        eprintln!("step_res(pos=255) failed: {e}");
        return 1;
    }
    if let Err(e) = s1.step_res(&x, 0, PerfHint::Balanced, &mut r0_b, &cancel) {
        eprintln!("step_res(pos=0 #2 reset) failed: {e}");
        return 1;
    }
    let res_reset_diff = r0_a
        .iter()
        .zip(r0_b.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    if !res_reset_diff.is_finite() || res_reset_diff > 1e-4 {
        eprintln!("res_lm KV reset at pos=0 was not deterministic (max_diff={res_reset_diff})");
        return 1;
    }
    let mut ro16 = vec![f32::NAN; 16 * PluginLmBackbone::HIDDEN_DIM];
    if let Err(e) = s1.prefill_res(&x16, 240, 16, PerfHint::Balanced, &mut ro16, &cancel) {
        eprintln!("prefill_res(pos=240, len=16) failed: {e}");
        return 1;
    }
    if !ro16.iter().all(|v| v.is_finite()) {
        eprintln!("prefill_res(pos=240, len=16) returned non-finite values");
        return 1;
    }
    let mut ro11 = vec![f32::NAN; 11 * PluginLmBackbone::HIDDEN_DIM];
    if let Err(e) = s1.prefill_res(&x11, 245, 11, PerfHint::Balanced, &mut ro11, &cancel) {
        eprintln!("prefill_res(pos=245, len=11) failed: {e}");
        return 1;
    }
    if !ro11.iter().all(|v| v.is_finite()) {
        eprintln!("prefill_res(pos=245, len=11) returned non-finite values");
        return 1;
    }
    let mut ro5_pf = vec![f32::NAN; 5 * PluginLmBackbone::HIDDEN_DIM];
    if let Err(e) = s1.prefill_res(&x5, 0, 5, PerfHint::Balanced, &mut ro5_pf, &cancel) {
        eprintln!("prefill_res(pos=0, len=5) failed: {e}");
        return 1;
    }
    let mut ro5_step = vec![f32::NAN; 5 * PluginLmBackbone::HIDDEN_DIM];
    for tok in 0..5 {
        let xb = &x5[tok * PluginLmBackbone::HIDDEN_DIM..(tok + 1) * PluginLmBackbone::HIDDEN_DIM];
        let ob =
            &mut ro5_step[tok * PluginLmBackbone::HIDDEN_DIM..(tok + 1) * PluginLmBackbone::HIDDEN_DIM];
        if let Err(e) = s1.step_res(xb, tok, PerfHint::Balanced, ob, &cancel) {
            eprintln!("step_res(pos={tok}) equivalence check failed: {e}");
            return 1;
        }
    }
    let res_pf_diff = ro5_pf
        .iter()
        .zip(ro5_step.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    if !res_pf_diff.is_finite() || res_pf_diff > 1e-2 {
        eprintln!("prefill_res(pos=0, len=5) diverged from step_res (max_diff={res_pf_diff})");
        return 1;
    }
    if s1
        .step_res(&x, 256, PerfHint::Balanced, &mut out_tmp, &cancel)
        .is_ok()
    {
        eprintln!("step_res(pos=256) was not rejected");
        return 1;
    }
    if s1
        .prefill_res(&x2, 255, 2, PerfHint::Balanced, &mut o2, &cancel)
        .is_ok()
    {
        eprintln!("prefill_res(255+2) was not rejected");
        return 1;
    }

    drop(s1);
    if lm.acquire_session(&cancel).is_err() {
        eprintln!("LM session gate did not release permit on drop");
        return 1;
    }
    emit_pass(
        ctx.nonce,
        ctx.case_name,
        "base_lm + res_lm KV reset, pf16 [240..256), partial tail [245..256), len=5 step match, OOB & session gate ok",
    )
}

fn case_numerical_repeatability(ctx: &CaseCtx<'_>) -> i32 {
    let lib = match AccelPluginLibrary::load_plugin_file(ctx.so_path, ctx.rdir, None, ctx.req_tag) {
        Ok(l) => Arc::new(l),
        Err(e) => {
            eprintln!("load failed: {e}");
            return 1;
        }
    };
    let handle = match AccelSubgraphHandle::open(
        Arc::clone(&lib),
        ctx.rdir,
        ctx.rdir,
        ctx.fp,
        "voxcpm2.locdit.b1",
    ) {
        Ok(h) => h,
        Err(e) => {
            eprintln!("open(voxcpm2.locdit.b1) failed: {e}");
            return 1;
        }
    };
    let LocDitTestInputs {
        x,
        mu,
        cond,
        sin_t,
        sin_dt,
    } = deterministic_locdit_inputs();
    let params = AccelRunParams::new(1, PerfHint::Balanced.to_abi());
    let inputs = [
        TensorIn::new(c"x_in", &x, 2, [4, 64, 0, 0]),
        TensorIn::new(c"mu_in", &mu, 2, [2, 1024, 0, 0]),
        TensorIn::new(c"cond_in", &cond, 2, [4, 64, 0, 0]),
        TensorIn::new(c"sin_t", &sin_t, 2, [1, 1024, 0, 0]),
        TensorIn::new(c"sin_dt", &sin_dt, 2, [1, 1024, 0, 0]),
    ];
    let mut vel1 = vec![f32::NAN; 512];
    let mut vel2 = vec![f32::NAN; 512];
    if let Err(e) = handle.run(
        &params,
        &inputs,
        &mut [TensorOut::new(c"vel_out", &mut vel1, 2, [8, 64, 0, 0])],
    ) {
        eprintln!("repeatability run #1 failed: {e}");
        return 1;
    }
    if let Err(e) = handle.run(
        &params,
        &inputs,
        &mut [TensorOut::new(c"vel_out", &mut vel2, 2, [8, 64, 0, 0])],
    ) {
        eprintln!("repeatability run #2 failed: {e}");
        return 1;
    }
    if vel1.iter().all(|&v| v == 0.0) {
        eprintln!("repeatability rejected all-zero dummy output");
        return 1;
    }
    let metrics = match compute_cosine_and_snr(&vel2, &vel1) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("repeatability check error: {e}");
            return 1;
        }
    };
    if metrics.max_abs_err > 1e-4 || metrics.cosine < 0.9999 {
        eprintln!(
            "non-deterministic plugin output: cosine={:.6}, max_abs_err={:.3e}",
            metrics.cosine, metrics.max_abs_err
        );
        return 1;
    }
    emit_pass(
        ctx.nonce,
        ctx.case_name,
        &format!(
            "repeatability ok: cosine={:.6} snr_db={:.2} max_abs_err={:.3e}",
            metrics.cosine, metrics.snr_db, metrics.max_abs_err
        ),
    )
}

fn case_numerical_reference_accuracy(ctx: &CaseCtx<'_>, job: &ChildAuthJob) -> i32 {
    let Some(ref ref_path_str) = job.ref_vel else {
        return emit_skip(
            ctx.nonce,
            ctx.case_name,
            "no --ref-vel CPU reference tensor provided (independent accuracy check skipped)",
        );
    };
    let raw = match std::fs::read(ref_path_str) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("failed to read --ref-vel {ref_path_str}: {e}");
            return 1;
        }
    };
    if raw.len() != 512 * 4 {
        eprintln!("--ref-vel must contain 512 little-endian f32 values (2048 bytes)");
        return 1;
    }
    let reference: Vec<f32> = raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();

    let lib = match AccelPluginLibrary::load_plugin_file(ctx.so_path, ctx.rdir, None, ctx.req_tag) {
        Ok(l) => Arc::new(l),
        Err(e) => {
            eprintln!("load failed: {e}");
            return 1;
        }
    };
    let handle = match AccelSubgraphHandle::open(
        Arc::clone(&lib),
        ctx.rdir,
        ctx.rdir,
        ctx.fp,
        "voxcpm2.locdit.b1",
    ) {
        Ok(h) => h,
        Err(e) => {
            eprintln!("open(voxcpm2.locdit.b1) failed: {e}");
            return 1;
        }
    };
    let LocDitTestInputs {
        x,
        mu,
        cond,
        sin_t,
        sin_dt,
    } = deterministic_locdit_inputs();
    let params = AccelRunParams::new(1, PerfHint::Balanced.to_abi());
    let inputs = [
        TensorIn::new(c"x_in", &x, 2, [4, 64, 0, 0]),
        TensorIn::new(c"mu_in", &mu, 2, [2, 1024, 0, 0]),
        TensorIn::new(c"cond_in", &cond, 2, [4, 64, 0, 0]),
        TensorIn::new(c"sin_t", &sin_t, 2, [1, 1024, 0, 0]),
        TensorIn::new(c"sin_dt", &sin_dt, 2, [1, 1024, 0, 0]),
    ];
    let mut vel = vec![f32::NAN; 512];
    if let Err(e) = handle.run(
        &params,
        &inputs,
        &mut [TensorOut::new(c"vel_out", &mut vel, 2, [8, 64, 0, 0])],
    ) {
        eprintln!("reference run failed: {e}");
        return 1;
    }
    let metrics = match compute_cosine_and_snr(&reference, &vel) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("numerical check error: {e}");
            return 1;
        }
    };
    if metrics.cosine < job.min_cosine || metrics.snr_db < job.min_snr_db {
        eprintln!(
            "reference accuracy gate failed: cosine={:.6} (min {:.6}), snr={:.2} dB (min {:.2} dB)",
            metrics.cosine, job.min_cosine, metrics.snr_db, job.min_snr_db
        );
        return 1;
    }
    emit_pass(
        ctx.nonce,
        ctx.case_name,
        &format!(
            "vs --ref-vel: cosine={:.6} snr_db={:.2} max_abs_err={:.3e}",
            metrics.cosine, metrics.snr_db, metrics.max_abs_err
        ),
    )
}

pub(crate) fn run_authorized_case(job: &ChildAuthJob) -> i32 {
    if let Err(e) = apply_child_rlimits(job.case_timeout_ms) {
        eprintln!("{e}");
        return 1;
    }
    let so_path = PathBuf::from(&job.snapshot_so_path);
    let rdir = job
        .runtime_dir
        .as_deref()
        .map(PathBuf::from)
        .or_else(|| so_path.parent().map(Path::to_path_buf))
        .unwrap_or_else(|| PathBuf::from("."));
    let ctx = CaseCtx {
        so_path: &so_path,
        rdir: &rdir,
        req_tag: job.target_tag.as_deref(),
        fp: job.model_fp,
        nonce: &job.nonce,
        case_name: &job.case_name,
    };

    match job.case_name.as_str() {
        "abi_probe_and_open_negatives" => case_abi_probe_and_open_negatives(&ctx),
        "stateless_locdit_run_negatives_and_nan" => case_stateless_locdit_run_negatives_and_nan(&ctx),
        "rust_diffusion_cancel_and_poison_recovery" => {
            case_rust_diffusion_cancel_and_poison_recovery(&ctx)
        }
        "lm_kv_bounds_and_contention" => case_lm_kv_bounds_and_contention(&ctx),
        "numerical_repeatability" => case_numerical_repeatability(&ctx),
        "numerical_reference_accuracy" => case_numerical_reference_accuracy(&ctx, job),
        other => {
            eprintln!("unknown authorized case: {other}");
            2
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cosine_and_snr_handle_exact_quantized_and_zero_norm_vectors() {
        let a = [1.0f32, -2.0, 3.0, -4.0];
        let m_exact = compute_cosine_and_snr(&a, &a).unwrap();
        assert!((m_exact.cosine - 1.0).abs() < 1e-12);
        assert_eq!(m_exact.snr_db, 120.0);

        let zeros = [0.0f32; 4];
        let m_zero_zero = compute_cosine_and_snr(&zeros, &zeros).unwrap();
        assert_eq!(m_zero_zero.cosine, 1.0);
        assert_eq!(m_zero_zero.snr_db, 120.0);

        let m_zero_nonzero = compute_cosine_and_snr(&zeros, &a).unwrap();
        assert_eq!(m_zero_nonzero.cosine, 0.0);
        assert_eq!(m_zero_nonzero.snr_db, -120.0);

        let bad_nan = [1.0f32, f32::NAN, 3.0, -4.0];
        assert!(compute_cosine_and_snr(&a, &bad_nan).is_err());
    }
}
