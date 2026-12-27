//! Short-lock `BellbirdPerf v2` telemetry helpers, L0 Apple `hw_sample`, and `os_log` sink.
//!
//! All emitted lines pass through [`voice_runtime::diagnostics::validate_kv_line`] (Zero-PII).
//! Per-model call accumulators use a tiny `Mutex<PerfWindow>` to update/drain `(calls, setup_us,
//! exec_us, copy_us)` atomically with strict capture-session isolation. Diagnostics emission
//! (`emit_kv` / `emit_kv_for_gen`) ALWAYS runs strictly outside all mutexes.

use std::fmt::Write as _;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::Mutex;

use voice_contract::ThermalLevel;
use voice_runtime::diagnostics;

use crate::ffi::{query_apple_thermal_level, CoreMlComputeUnits, CoreMlPredictTiming};

#[cfg(target_vendor = "apple")]
extern "C" {
    fn bb_apple_phys_footprint_kb(out_kb: *mut u64) -> i32;
    fn bb_apple_os_log(msg: *const std::ffi::c_char);
}

/// Returns `true` when Apple unified logging (`os_log`) is explicitly enabled via
/// `VOICE_APPLE_OSLOG=1` (cached once per process). Always `false` on non-Apple targets.
#[inline]
pub fn apple_os_log_enabled() -> bool {
    #[cfg(target_vendor = "apple")]
    {
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ENABLED.get_or_init(|| {
            std::env::var_os("VOICE_APPLE_OSLOG").as_deref() == Some(std::ffi::OsStr::new("1"))
        })
    }
    #[cfg(not(target_vendor = "apple"))]
    {
        false
    }
}

#[inline]
fn filter_os_log_line(line: &str) -> Option<&str> {
    diagnostics::validate_kv_line(line).then_some(line)
}

/// Forward a single validated `BellbirdPerf v2` line to Apple `os_log` (`io.bellbird.tts` /
/// `BellbirdPerf`). Unvalidated or PII lines are silently dropped even if called directly.
/// No-op on non-Apple targets.
pub fn write_apple_os_log(line: &str) {
    let Some(safe_line) = filter_os_log_line(line) else {
        return;
    };
    #[cfg(target_vendor = "apple")]
    {
        if let Ok(cstr) = std::ffi::CString::new(safe_line) {
            // SAFETY: `cstr` remains valid and NUL-terminated for the duration of the call.
            unsafe { bb_apple_os_log(cstr.as_ptr()) };
        }
    }
    #[cfg(not(target_vendor = "apple"))]
    {
        let _ = safe_line;
    }
}

/// Register the Apple `os_log` platform sink with `voice_runtime::diagnostics`.
///
/// Idempotent (first registration wins via `OnceLock`).
pub fn register_apple_os_log_sink() {
    let _ = diagnostics::register_platform_sink(apple_os_log_enabled, write_apple_os_log);
}

/// Query process physical memory footprint (`TASK_VM_INFO.phys_footprint`) in MiB.
/// Returns `None` on non-Apple targets or if `task_info` fails.
pub fn query_apple_phys_footprint_mb() -> Option<f64> {
    #[cfg(target_vendor = "apple")]
    {
        let mut kb: u64 = 0;
        // SAFETY: valid writable pointer to stack-allocated `u64`.
        if unsafe { bb_apple_phys_footprint_kb(&mut kb) } == 0 {
            Some(kb as f64 / 1024.0)
        } else {
            None
        }
    }
    #[cfg(not(target_vendor = "apple"))]
    {
        None
    }
}

#[inline]
const fn compute_units_tag(cu: CoreMlComputeUnits) -> &'static str {
    match cu {
        CoreMlComputeUnits::CpuAndNeuralEngine => "ane",
        CoreMlComputeUnits::CpuAndGpu => "gpu",
    }
}

#[inline]
fn sanitize_role(role: &str) -> &'static str {
    match role {
        "pri" => "pri",
        "voc" => "voc",
        "aux" => "aux",
        _ => "aux",
    }
}

#[inline]
fn is_mac_or_hex_id(raw: &str) -> bool {
    let b = raw.as_bytes();
    if b.len() >= 12 && b.iter().all(|c| c.is_ascii_hexdigit()) {
        return true;
    }
    if b.windows(17).any(|w| {
        matches!(w[2], b':' | b'-' | b'_')
            && w.iter().enumerate().all(|(i, &c)| {
                if i % 3 == 2 { c == w[2] } else { c.is_ascii_hexdigit() }
            })
    }) {
        return true;
    }
    if raw
        .split('_')
        .any(|seg| seg.len() >= 12 && seg.bytes().all(|c| c.is_ascii_hexdigit()))
    {
        return true;
    }
    false
}

/// Strict CoreML subgraph/function identifier validator: `[a-z][a-z0-9_]{0,31}` with hex-MAC
/// and long-hex-ID rejection. Returns `"custom"` for anything else.
#[inline]
pub fn sanitize_coreml_ident(raw: &str) -> &str {
    let b = raw.as_bytes();
    let ok = !b.is_empty()
        && b.len() <= 32
        && b[0].is_ascii_lowercase()
        && b.iter()
            .all(|&c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == b'_')
        && !is_mac_or_hex_id(raw);
    if ok { raw } else { "custom" }
}

#[inline]
fn sanitize_fn_label(fn_name: Option<&str>) -> &str {
    match fn_name {
        None | Some("") => "main",
        Some(raw) => sanitize_coreml_ident(raw),
    }
}

#[inline]
const fn thermal_level_to_os(level: ThermalLevel) -> u8 {
    match level {
        ThermalLevel::None => 0,
        ThermalLevel::Light => 1,
        ThermalLevel::Moderate => 2,
        ThermalLevel::Severe => 2,
        ThermalLevel::Critical => 3,
    }
}

/// Format an L1 `ev=coreml_open` line with sanitized Zero-PII labels.
pub fn format_coreml_open_line(
    t_ms: u64,
    sg: &str,
    fn_name: Option<&str>,
    cu: CoreMlComputeUnits,
    open_ms: f64,
) -> String {
    let sg_safe = sanitize_coreml_ident(sg);
    let fn_safe = sanitize_fn_label(fn_name);
    let cu_tag = compute_units_tag(cu);
    let ms = if open_ms.is_finite() && open_ms >= 0.0 {
        open_ms
    } else {
        0.0
    };
    format!(
        "ev=coreml_open t_ms={t_ms} sg={sg_safe} target=coreml:ane cu={cu_tag} fn={fn_safe} open_ms={ms:.2}"
    )
}

/// Deferred L1 `ev=coreml_open` payload emitted strictly after releasing caller mutexes.
#[derive(Debug, Clone)]
pub struct CoreMlOpenEvent {
    t_ms: u64,
    sg: String,
    fn_label: String,
    cu: CoreMlComputeUnits,
    open_ms: f64,
    capture_gen: Option<u64>,
}

impl CoreMlOpenEvent {
    pub fn new(sg: &str, fn_name: Option<&str>, cu: CoreMlComputeUnits, open_ms: f64) -> Self {
        let capture_gen = diagnostics::capture_active().then(diagnostics::capture_session_gen);
        Self {
            t_ms: diagnostics::mono_ms(),
            sg: sanitize_coreml_ident(sg).to_owned(),
            fn_label: sanitize_fn_label(fn_name).to_owned(),
            cu,
            open_ms,
            capture_gen,
        }
    }

    pub fn emit(self) {
        let make = || {
            format_coreml_open_line(
                self.t_ms,
                &self.sg,
                Some(&self.fn_label),
                self.cu,
                self.open_ms,
            )
        };
        match self.capture_gen {
            Some(expected_gen) => diagnostics::emit_kv_for_gen(expected_gen, make),
            None => diagnostics::emit_kv_non_capture(make),
        }
    }
}

/// Emit an L1 `ev=coreml_open` event when diagnostics capture or logging is active.
pub fn emit_coreml_open(sg: &str, fn_name: Option<&str>, cu: CoreMlComputeUnits, open_ms: f64) {
    CoreMlOpenEvent::new(sg, fn_name, cu, open_ms).emit();
}

/// Format an L1 `ev=coreml_stat` line with sanitized Zero-PII labels.
#[allow(clippy::too_many_arguments)]
pub fn format_coreml_stat_line(
    t_ms: u64,
    sg: &str,
    role: &str,
    cu: &str,
    calls: u64,
    setup_us: u64,
    exec_us: u64,
    copy_us: u64,
) -> String {
    let sg_safe = sanitize_coreml_ident(sg);
    let role_safe = sanitize_role(role);
    let cu_safe = match cu {
        "ane" | "gpu" | "cpu" => cu,
        _ => "ane",
    };
    format!(
        "ev=coreml_stat t_ms={t_ms} sg={sg_safe} role={role_safe} cu={cu_safe} calls={calls} setup_ms={:.2} run_ms={:.2} copy_ms={:.2}",
        setup_us as f64 / 1000.0,
        exec_us as f64 / 1000.0,
        copy_us as f64 / 1000.0,
    )
}

#[derive(Default)]
struct PerfWindow {
    calls: u64,
    setup_us: u64,
    exec_us: u64,
    copy_us: u64,
    capture_active: bool,
    capture_gen: u64,
}

impl PerfWindow {
    fn clear_counters(&mut self) {
        self.calls = 0;
        self.setup_us = 0;
        self.exec_us = 0;
        self.copy_us = 0;
    }

    fn sync_session(&mut self, cap_on: bool, cur_gen: u64) {
        if cap_on {
            if !self.capture_active || self.capture_gen != cur_gen {
                self.clear_counters();
                self.capture_active = true;
                self.capture_gen = cur_gen;
            }
        } else if self.capture_active {
            self.clear_counters();
            self.capture_active = false;
        }
    }
}

struct PerfSnapshot {
    calls: u64,
    setup_us: u64,
    exec_us: u64,
    copy_us: u64,
    capture_gen: Option<u64>,
}

/// Short-lock per-model CoreML timing accumulator flushed every 64 calls and on `Drop`.
///
/// The internal `Mutex<PerfWindow>` is ONLY ever held to update or drain 4 `u64` counters and
/// session metadata — NEVER across `diagnostics::emit_kv`.
pub struct CoreMlModelPerf {
    sg: String,
    role: &'static str,
    cu: &'static str,
    fn_label: String,
    window: Mutex<PerfWindow>,
}

impl CoreMlModelPerf {
    pub const FLUSH_INTERVAL: u64 = 64;

    pub fn new(
        sg: &str,
        role: &'static str,
        cu: CoreMlComputeUnits,
        fn_name: Option<&str>,
    ) -> Self {
        Self {
            sg: sanitize_coreml_ident(sg).to_owned(),
            role: sanitize_role(role),
            cu: compute_units_tag(cu),
            fn_label: sanitize_fn_label(fn_name).to_owned(),
            window: Mutex::new(PerfWindow::default()),
        }
    }

    pub fn fn_label(&self) -> &str {
        &self.fn_label
    }

    /// Record a timing sample without emitting (safe to call while a caller mutex is held).
    pub fn record_deferred(&self, timing: CoreMlPredictTiming) {
        let cap_on = diagnostics::capture_active();
        let cur_gen = diagnostics::capture_session_gen();
        let any_on = diagnostics::enabled();
        let mut win = self.window.lock().unwrap_or_else(|e| e.into_inner());
        if !any_on {
            if win.calls > 0 || win.capture_active {
                win.clear_counters();
                win.capture_active = false;
            }
            return;
        }
        win.sync_session(cap_on, cur_gen);
        win.setup_us = win.setup_us.saturating_add(timing.setup_us);
        win.exec_us = win.exec_us.saturating_add(timing.exec_us);
        win.copy_us = win.copy_us.saturating_add(timing.copy_us);
        win.calls = win.calls.saturating_add(1);
    }

    /// Record a single CoreML prediction timing sample, flushing automatically every 64 calls.
    /// Must NOT be called while holding any caller mutex.
    pub fn record(&self, timing: CoreMlPredictTiming) {
        self.record_deferred(timing);
        self.flush_if_due();
    }

    fn take_snapshot(&self, only_if_due: bool) -> Option<PerfSnapshot> {
        let cap_on = diagnostics::capture_active();
        let cur_gen = diagnostics::capture_session_gen();
        let any_on = diagnostics::enabled();
        let mut win = self.window.lock().unwrap_or_else(|e| e.into_inner());
        if win.calls == 0 {
            if !cap_on && win.capture_active {
                win.capture_active = false;
            }
            return None;
        }
        if win.capture_active {
            if !cap_on || cur_gen != win.capture_gen {
                // Capture session ended or changed: discard stale tail to prevent cross-session leakage.
                win.clear_counters();
                win.capture_active = false;
                return None;
            }
        } else if cap_on || !any_on {
            // Non-capture samples must not leak into a newly started capture session.
            win.clear_counters();
            return None;
        }
        if only_if_due && win.calls < Self::FLUSH_INTERVAL {
            return None;
        }
        let snap = PerfSnapshot {
            calls: win.calls,
            setup_us: win.setup_us,
            exec_us: win.exec_us,
            copy_us: win.copy_us,
            capture_gen: win.capture_active.then_some(win.capture_gen),
        };
        win.clear_counters();
        Some(snap)
    }

    fn emit_snapshot(&self, snap: PerfSnapshot) {
        let t_ms = diagnostics::mono_ms();
        let make = || {
            format_coreml_stat_line(
                t_ms,
                &self.sg,
                self.role,
                self.cu,
                snap.calls,
                snap.setup_us,
                snap.exec_us,
                snap.copy_us,
            )
        };
        match snap.capture_gen {
            Some(expected_gen) => diagnostics::emit_kv_for_gen(expected_gen, make),
            None => diagnostics::emit_kv_non_capture(make),
        }
    }

    /// Flush accumulated timings if at least `FLUSH_INTERVAL` calls have been recorded.
    /// Must NOT be called while holding any caller mutex.
    pub fn flush_if_due(&self) {
        if let Some(snap) = self.take_snapshot(true) {
            self.emit_snapshot(snap);
        }
    }

    /// Atomically drain accumulated timings and emit `ev=coreml_stat` if any calls are pending.
    /// Must NOT be called while holding any caller mutex.
    pub fn flush(&self) {
        if let Some(snap) = self.take_snapshot(false) {
            self.emit_snapshot(snap);
        }
    }

    fn drop_with_emitter(&mut self, emit: impl FnOnce(&Self, PerfSnapshot)) {
        let _ = catch_unwind(AssertUnwindSafe(|| {
            if let Some(snap) = self.take_snapshot(false) {
                emit(self, snap);
            }
        }));
    }
}

impl Drop for CoreMlModelPerf {
    fn drop(&mut self) {
        self.drop_with_emitter(|this, snap| this.emit_snapshot(snap));
    }
}

/// Format an L0 Apple `ev=hw_sample` line containing `therm_os` and optional `mem_mb` / `soc_w`.
pub fn format_apple_hw_sample_line(
    t_ms: u64,
    therm_os: u8,
    mem_mb: Option<f64>,
    soc_w: Option<f64>,
) -> String {
    let mut line = format!("ev=hw_sample t_ms={t_ms} therm_os={}", therm_os.min(3));
    if let Some(mb) = mem_mb {
        if mb.is_finite() && mb >= 0.0 {
            let _ = write!(line, " mem_mb={mb:.1}");
        }
    }
    if let Some(w) = soc_w {
        if w.is_finite() && w >= 0.0 {
            let _ = write!(line, " soc_w={w:.2}");
        }
    }
    line
}

/// Emit an L0 Apple `ev=hw_sample` event (fast no-op when diagnostics are disabled).
pub fn emit_apple_hw_sample(soc_w: Option<f64>) {
    if !diagnostics::enabled() {
        return;
    }
    let t_ms = diagnostics::mono_ms();
    let therm_os = thermal_level_to_os(query_apple_thermal_level());
    let mem_mb = query_apple_phys_footprint_mb();
    diagnostics::emit_kv(|| format_apple_hw_sample_line(t_ms, therm_os, mem_mb, soc_w));
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    struct CaptureGuard;
    impl CaptureGuard {
        fn start() -> Self {
            diagnostics::set_capture_active(true);
            let _ = diagnostics::drain_capture_lines();
            Self
        }
    }
    impl Drop for CaptureGuard {
        fn drop(&mut self) {
            diagnostics::set_capture_active(false);
            let _ = diagnostics::drain_capture_lines();
        }
    }

    fn perf_test_lock() -> std::sync::MutexGuard<'static, ()> {
        static LOCK: Mutex<()> = Mutex::new(());
        LOCK.lock().unwrap_or_else(|e| e.into_inner())
    }

    #[test]
    fn formatted_lines_pass_zero_pii_validation_and_sanitize_paths() {
        let open = format_coreml_open_line(
            123,
            "dit0",
            Some("verify_8"),
            CoreMlComputeUnits::CpuAndNeuralEngine,
            42.567,
        );
        assert_eq!(
            open,
            "ev=coreml_open t_ms=123 sg=dit0 target=coreml:ane cu=ane fn=verify_8 open_ms=42.57"
        );
        assert!(diagnostics::validate_kv_line(&open));

        let open_pii = format_coreml_open_line(
            456,
            "/Users/alice/secret.mlmodelc",
            Some("aa:bb:cc:dd:ee:ff"),
            CoreMlComputeUnits::CpuAndGpu,
            f64::NAN,
        );
        assert_eq!(
            open_pii,
            "ev=coreml_open t_ms=456 sg=custom target=coreml:ane cu=gpu fn=custom open_ms=0.00"
        );
        assert!(diagnostics::validate_kv_line(&open_pii));

        let open_default_fn = format_coreml_open_line(
            10,
            "vocoder_256",
            None,
            CoreMlComputeUnits::CpuAndNeuralEngine,
            9.1,
        );
        assert!(open_default_fn.contains("fn=main"));
        assert!(diagnostics::validate_kv_line(&open_default_fn));

        let hw_full = format_apple_hw_sample_line(999, 1, Some(629.5), Some(19.98));
        assert_eq!(
            hw_full,
            "ev=hw_sample t_ms=999 therm_os=1 mem_mb=629.5 soc_w=19.98"
        );
        assert!(diagnostics::validate_kv_line(&hw_full));

        let hw_filtered = format_apple_hw_sample_line(1000, 9, Some(-1.0), Some(f64::INFINITY));
        assert_eq!(hw_filtered, "ev=hw_sample t_ms=1000 therm_os=3");
        assert!(diagnostics::validate_kv_line(&hw_filtered));
    }

    #[test]
    fn accumulator_flushes_at_64_calls_and_on_drop_without_loss() {
        let _serial = perf_test_lock();
        let _guard = CaptureGuard::start();

        {
            let perf = CoreMlModelPerf::new(
                "dit0",
                "pri",
                CoreMlComputeUnits::CpuAndNeuralEngine,
                Some("verify_8"),
            );
            assert_eq!(perf.fn_label(), "verify_8");
            for i in 0..69u64 {
                perf.record(CoreMlPredictTiming {
                    setup_us: 100,
                    exec_us: 1000 + i,
                    copy_us: 200,
                });
            }
            // Calls 0..64 flushed automatically; 5 remain until Drop.
            let mid = diagnostics::drain_capture_lines();
            assert_eq!(mid.len(), 1);
            assert!(diagnostics::validate_kv_line(&mid[0]));
            assert!(mid[0].contains("calls=64"));
            assert!(mid[0].contains("sg=dit0 role=pri cu=ane"));
            assert!(mid[0].contains("setup_ms=6.40"));
            assert!(mid[0].contains("copy_ms=12.80"));
        }

        let tail = diagnostics::drain_capture_lines();
        assert_eq!(tail.len(), 1);
        assert!(diagnostics::validate_kv_line(&tail[0]));
        assert!(tail[0].contains("calls=5"));
        assert!(tail[0].contains("setup_ms=0.50"));
        assert!(tail[0].contains("copy_ms=1.00"));
    }

    #[test]
    fn emit_apple_hw_sample_captures_cleanly() {
        let _serial = perf_test_lock();
        let _guard = CaptureGuard::start();

        emit_apple_hw_sample(Some(14.25));
        let lines = diagnostics::drain_capture_lines();
        assert_eq!(lines.len(), 1);
        assert!(diagnostics::validate_kv_line(&lines[0]));
        assert!(lines[0].starts_with("ev=hw_sample t_ms="));
        assert!(lines[0].contains("therm_os="));
        assert!(lines[0].contains("soc_w=14.25"));
    }

    #[test]
    fn strict_coreml_ident_and_os_log_filter_reject_pii() {
        for good in [
            "prompt0",
            "dit0",
            "front_cond",
            "head_raw",
            "music0",
            "dspark_draft",
            "dspark_append",
            "vocoder_256",
            "vocoder_128",
            "main",
            "n8",
            "decode_1",
            "verify_8",
            "n4",
        ] {
            assert_eq!(sanitize_coreml_ident(good), good, "expected keep for {good:?}");
        }
        for bad in [
            "",
            "secret.mlmodelc",
            "bundle.mlpackage",
            "aabb.ccdd.eeff",
            "foo_aa-bb-cc-dd-ee-ff",
            "foo_aa_bb_cc_dd_ee_ff",
            "deadbeef01234567",
            "foo_deadbeef01234567",
            "UpperCase",
            "1leading_digit",
            &"a".repeat(33),
        ] {
            assert_eq!(sanitize_coreml_ident(bad), "custom", "expected reject for {bad:?}");
        }

        assert!(filter_os_log_line("ev=coreml_open t_ms=1 sg=dit0 target=coreml:ane cu=ane fn=main open_ms=1.00").is_some());
        assert!(filter_os_log_line("free form /Users/alice/secret").is_none());
        assert!(filter_os_log_line("ev=coreml_open sg=secret.mlmodelc").is_none());
        assert!(!diagnostics::validate_kv_line("ev=coreml_open t_ms=1 sg=foo_aa_bb_cc_dd_ee_ff target=coreml:ane cu=ane fn=main open_ms=1.00"));
        assert!(!diagnostics::validate_kv_line("ev=coreml_open t_ms=1 sg=deadbeef01234567 target=coreml:ane cu=ane fn=main open_ms=1.00"));
        assert!(!diagnostics::validate_kv_line("ev=coreml_open t_ms=1 sg=dit0 target=coreml:ane cu=ane fn=deadbeef01234567 open_ms=1.00"));
        write_apple_os_log("free form /Users/alice/secret");
    }

    #[test]
    fn non_capture_snapshots_never_leak_into_new_capture_session() {
        let _serial = perf_test_lock();
        diagnostics::set_capture_active(false);
        let _ = diagnostics::drain_capture_lines();

        // Build both deferred payloads while capture is INACTIVE (`capture_gen == None`).
        let open_ev = CoreMlOpenEvent::new(
            "dit0",
            Some("verify_8"),
            CoreMlComputeUnits::CpuAndNeuralEngine,
            12.5,
        );
        assert!(open_ev.capture_gen.is_none());

        let perf = CoreMlModelPerf::new(
            "dit0",
            "pri",
            CoreMlComputeUnits::CpuAndNeuralEngine,
            Some("verify_8"),
        );
        let snap = PerfSnapshot {
            calls: 4,
            setup_us: 100,
            exec_us: 1000,
            copy_us: 50,
            capture_gen: None,
        };

        // Start a capture session AFTER constructing the snapshots.
        let _guard = CaptureGuard::start();
        open_ev.emit();
        perf.emit_snapshot(snap);
        assert!(diagnostics::drain_capture_lines().is_empty());
    }

    #[test]
    fn accumulator_isolates_capture_sessions_and_drop_survives_panic() {
        let _serial = perf_test_lock();

        // Session A records 10 calls, stops without dropping `perf`.
        diagnostics::set_capture_active(true);
        let _ = diagnostics::drain_capture_lines();
        {
            let perf = CoreMlModelPerf::new(
                "dit0",
                "pri",
                CoreMlComputeUnits::CpuAndNeuralEngine,
                Some("verify_8"),
            );
            for _ in 0..10 {
                perf.record_deferred(CoreMlPredictTiming {
                    setup_us: 100,
                    exec_us: 500,
                    copy_us: 50,
                });
            }
            diagnostics::set_capture_active(false);
            let _ = diagnostics::drain_capture_lines();

            // Session B starts and records 3 calls; Drop must emit ONLY calls=3.
            diagnostics::set_capture_active(true);
            let _ = diagnostics::drain_capture_lines();
            for _ in 0..3 {
                perf.record_deferred(CoreMlPredictTiming {
                    setup_us: 20,
                    exec_us: 200,
                    copy_us: 10,
                });
            }
        }
        let session_b = diagnostics::drain_capture_lines();
        diagnostics::set_capture_active(false);
        assert_eq!(session_b.len(), 1);
        assert!(session_b[0].contains("calls=3"), "got {}", session_b[0]);
        assert!(session_b[0].contains("setup_ms=0.06"), "got {}", session_b[0]);
        assert!(session_b[0].contains("run_ms=0.60"), "got {}", session_b[0]);

        // Stale Session A window with 0 calls in Session B emits nothing.
        diagnostics::set_capture_active(true);
        let _ = diagnostics::drain_capture_lines();
        {
            let perf = CoreMlModelPerf::new(
                "music0",
                "pri",
                CoreMlComputeUnits::CpuAndNeuralEngine,
                Some("decode_1"),
            );
            for _ in 0..4 {
                perf.record_deferred(CoreMlPredictTiming {
                    setup_us: 10,
                    exec_us: 100,
                    copy_us: 5,
                });
            }
            diagnostics::set_capture_active(false);
            diagnostics::set_capture_active(true);
            let _ = diagnostics::drain_capture_lines();
        }
        assert!(diagnostics::drain_capture_lines().is_empty());

        // Drop survives a panicking emitter without unwinding/aborting.
        {
            let mut perf = CoreMlModelPerf::new(
                "dit1",
                "pri",
                CoreMlComputeUnits::CpuAndNeuralEngine,
                None,
            );
            perf.record_deferred(CoreMlPredictTiming {
                setup_us: 10,
                exec_us: 100,
                copy_us: 5,
            });
            perf.drop_with_emitter(|_, _| panic!("simulated sink panic"));
        }
        diagnostics::set_capture_active(false);
        let _ = diagnostics::drain_capture_lines();
    }
}
