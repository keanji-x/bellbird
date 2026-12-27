//! Lock-free `BellbirdPerf v2` telemetry helpers, L0 Apple `hw_sample`, and `os_log` sink.
//!
//! All emitted lines pass through [`voice_runtime::diagnostics::validate_kv_line`] (Zero-PII).
//! Per-model call accumulators use lock-free `AtomicU64` counters flushed every 64 calls and
//! on `Drop`, keeping the 32 KiB `CaptureRing` bounded with zero mutex contention on hot paths.

use std::fmt::Write as _;
use std::sync::atomic::{AtomicU64, Ordering};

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

/// Forward a single telemetry line to Apple `os_log` (`io.bellbird.tts` / `BellbirdPerf`).
/// No-op on non-Apple targets.
pub fn write_apple_os_log(line: &str) {
    #[cfg(target_vendor = "apple")]
    {
        if let Ok(cstr) = std::ffi::CString::new(line) {
            // SAFETY: `cstr` remains valid and NUL-terminated for the duration of the call.
            unsafe { bb_apple_os_log(cstr.as_ptr()) };
        }
    }
    #[cfg(not(target_vendor = "apple"))]
    {
        let _ = line;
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
fn sanitize_fn_label(fn_name: Option<&str>) -> &str {
    match fn_name {
        None | Some("") => "main",
        Some(raw) => diagnostics::sanitize_label(raw),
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
    let sg_safe = diagnostics::sanitize_label(sg);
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

/// Emit an L1 `ev=coreml_open` event when diagnostics capture or logging is active.
pub fn emit_coreml_open(sg: &str, fn_name: Option<&str>, cu: CoreMlComputeUnits, open_ms: f64) {
    diagnostics::emit_kv(|| {
        format_coreml_open_line(diagnostics::mono_ms(), sg, fn_name, cu, open_ms)
    });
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
    let sg_safe = diagnostics::sanitize_label(sg);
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

/// Lock-free per-model CoreML timing accumulator flushed every 64 calls and on `Drop`.
pub struct CoreMlModelPerf {
    sg: String,
    role: &'static str,
    cu: &'static str,
    fn_label: String,
    calls: AtomicU64,
    setup_us: AtomicU64,
    exec_us: AtomicU64,
    copy_us: AtomicU64,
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
            sg: diagnostics::sanitize_label(sg).to_owned(),
            role: sanitize_role(role),
            cu: compute_units_tag(cu),
            fn_label: sanitize_fn_label(fn_name).to_owned(),
            calls: AtomicU64::new(0),
            setup_us: AtomicU64::new(0),
            exec_us: AtomicU64::new(0),
            copy_us: AtomicU64::new(0),
        }
    }

    pub fn fn_label(&self) -> &str {
        &self.fn_label
    }

    /// Record a single CoreML prediction timing sample, flushing automatically every 64 calls.
    pub fn record(&self, timing: CoreMlPredictTiming) {
        if !diagnostics::enabled() {
            return;
        }
        self.setup_us.fetch_add(timing.setup_us, Ordering::Relaxed);
        self.exec_us.fetch_add(timing.exec_us, Ordering::Relaxed);
        self.copy_us.fetch_add(timing.copy_us, Ordering::Relaxed);
        let prev = self.calls.fetch_add(1, Ordering::AcqRel);
        if (prev + 1).is_multiple_of(Self::FLUSH_INTERVAL) {
            self.flush_inner();
        }
    }

    /// Atomically drain accumulated timings and emit `ev=coreml_stat` if any calls are pending.
    pub fn flush(&self) {
        if !diagnostics::enabled() {
            return;
        }
        self.flush_inner();
    }

    fn flush_inner(&self) {
        let calls = self.calls.swap(0, Ordering::AcqRel);
        if calls == 0 {
            return;
        }
        let setup_us = self.setup_us.swap(0, Ordering::AcqRel);
        let exec_us = self.exec_us.swap(0, Ordering::AcqRel);
        let copy_us = self.copy_us.swap(0, Ordering::AcqRel);
        let t_ms = diagnostics::mono_ms();
        diagnostics::emit_kv(|| {
            format_coreml_stat_line(
                t_ms, &self.sg, self.role, self.cu, calls, setup_us, exec_us, copy_us,
            )
        });
    }
}

impl Drop for CoreMlModelPerf {
    fn drop(&mut self) {
        self.flush();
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
}
