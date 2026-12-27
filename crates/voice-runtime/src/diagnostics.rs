//! Model-agnostic, syntactic Zero-PII `BellbirdPerf v2` telemetry narrow waist.
//! L2 is intentionally blind to individual model/layer schemas while blocking paths,
//! filenames, MAC addresses, raw error strings, and oversized tokens at the boundary.

use std::collections::VecDeque;
use std::io::Write;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

pub const MAX_KV_LINE_BYTES: usize = 512;
pub const MAX_CAPTURE_LINES: usize = 512;
/// 32 KiB capture cap keeps the full `## Bellbird diagnostics v2` report comfortably under
/// GitHub's 64 KiB issue/comment limit while full long-run captures use ADB `logcat`.
pub const MAX_CAPTURE_BYTES: usize = 32 * 1024;

const HEAD_RESERVE_BYTES: usize = 8 * 1024;
const TRUNC_MARKER_RESERVE_BYTES: usize = 48;
const MAX_KEY_BYTES: usize = 24;
const MAX_VAL_BYTES: usize = 32;

static NEXT_RUN_ID: AtomicU64 = AtomicU64::new(1);
static CAPTURE_ACTIVE: AtomicBool = AtomicBool::new(false);
static CAPTURE_GEN: AtomicU64 = AtomicU64::new(0);

struct CaptureRing {
    active: bool,
    session_gen: u64,
    head: Vec<String>,
    head_bytes: usize,
    head_sealed: bool,
    tail: VecDeque<String>,
    tail_bytes: usize,
    dropped: u64,
}

impl CaptureRing {
    fn clear(&mut self) {
        self.head.clear();
        self.head_bytes = 0;
        self.head_sealed = false;
        self.tail.clear();
        self.tail_bytes = 0;
        self.dropped = 0;
    }

    fn total_lines(&self) -> usize {
        self.head.len() + self.tail.len() + usize::from(self.dropped > 0)
    }

    fn push(&mut self, line: &str) {
        let len = line.len();
        if len > MAX_KV_LINE_BYTES {
            return;
        }
        // Pin early session events (e.g. `qnn_open`, `vk_open`, `seg_start`) in the head bucket
        // until the 8 KiB head reserve fills, then roll subsequent lines in the tail FIFO ring.
        if !self.head_sealed {
            let add = len + usize::from(!self.head.is_empty());
            if self.head_bytes + add <= HEAD_RESERVE_BYTES && self.head.len() < MAX_CAPTURE_LINES / 2 {
                self.head_bytes += add;
                self.head.push(line.to_owned());
                return;
            }
            self.head_sealed = true;
        }

        // Exact tail wire budget guarantees `head + [trunc_marker] + tail <= MAX_CAPTURE_BYTES`.
        let head_wire = if self.head.is_empty() { 0 } else { self.head_bytes + 1 };
        let marker_wire = if self.dropped > 0 { TRUNC_MARKER_RESERVE_BYTES } else { 0 };
        let max_tail_bytes = MAX_CAPTURE_BYTES.saturating_sub(head_wire + marker_wire);
        if len > max_tail_bytes {
            self.dropped = self.dropped.saturating_add(1);
            return;
        }

        loop {
            let sep = usize::from(!self.tail.is_empty());
            let marker_now = if self.dropped > 0 { TRUNC_MARKER_RESERVE_BYTES } else { 0 };
            let budget = MAX_CAPTURE_BYTES.saturating_sub(head_wire + marker_now);
            if self.total_lines() < MAX_CAPTURE_LINES && self.tail_bytes + sep + len <= budget {
                break;
            }
            if let Some(oldest) = self.tail.pop_front() {
                self.tail_bytes = if self.tail.is_empty() {
                    0
                } else {
                    self.tail_bytes.saturating_sub(oldest.len() + 1)
                };
                self.dropped = self.dropped.saturating_add(1);
            } else {
                self.dropped = self.dropped.saturating_add(1);
                return;
            }
        }
        let sep = usize::from(!self.tail.is_empty());
        self.tail_bytes += sep + len;
        self.tail.push_back(line.to_owned());
    }

    fn drain(&mut self) -> Vec<String> {
        let mut out = Vec::with_capacity(self.total_lines());
        out.append(&mut self.head);
        if self.dropped > 0 {
            out.push(format!("ev=trace_truncated dropped={}", self.dropped));
        }
        out.extend(self.tail.drain(..));
        self.head_bytes = 0;
        self.head_sealed = false;
        self.tail_bytes = 0;
        self.dropped = 0;
        out
    }
}

fn capture_ring() -> &'static Mutex<CaptureRing> {
    static RING: OnceLock<Mutex<CaptureRing>> = OnceLock::new();
    RING.get_or_init(|| {
        Mutex::new(CaptureRing {
            active: false,
            session_gen: 0,
            head: Vec::new(),
            head_bytes: 0,
            head_sealed: false,
            tail: VecDeque::new(),
            tail_bytes: 0,
            dropped: 0,
        })
    })
}

#[cfg(target_os = "android")]
mod android {
    use std::ffi::{c_char, c_int, CString};
    const DEBUG: c_int = 3;
    const TAG: &[u8] = b"BellbirdPerf\0";
    #[link(name = "log")]
    extern "C" {
        fn __android_log_is_loggable(prio: c_int, tag: *const c_char, default: c_int) -> c_int;
        fn __android_log_write(prio: c_int, tag: *const c_char, message: *const c_char) -> c_int;
    }
    pub(super) fn enabled() -> bool {
        // SAFETY: TAG is a static NUL-terminated string. Default priority is INFO.
        unsafe { __android_log_is_loggable(DEBUG, TAG.as_ptr().cast(), 4) != 0 }
    }
    pub(super) fn write(line: &str) {
        if let Ok(message) = CString::new(line) {
            // SAFETY: both strings remain live through this synchronous call.
            unsafe { __android_log_write(DEBUG, TAG.as_ptr().cast(), message.as_ptr()); }
        }
    }
}

struct PlatformSink {
    enabled: fn() -> bool,
    write: fn(&str),
}

static PLATFORM_SINK: OnceLock<PlatformSink> = OnceLock::new();

/// Register an optional platform-specific `BellbirdPerf v2` log sink (e.g. OS unified logging).
///
/// First registration wins via `OnceLock::set`; returns `true` if installed or `false` if a
/// sink was already registered.
pub fn register_platform_sink(enabled: fn() -> bool, write: fn(&str)) -> bool {
    PLATFORM_SINK.set(PlatformSink { enabled, write }).is_ok()
}

#[inline]
fn platform_sink_enabled() -> bool {
    PLATFORM_SINK.get().is_some_and(|sink| (sink.enabled)())
}

#[cfg(test)]
#[inline]
fn dispatch_platform_sink(sink: Option<&PlatformSink>, line: &str) -> bool {
    let Some(s) = sink else {
        return false;
    };
    if !(s.enabled)() || !validate_kv_line(line) {
        return false;
    }
    (s.write)(line);
    true
}

fn env_profile_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var_os("VOICE_PROFILE").as_deref() == Some(std::ffi::OsStr::new("1"))
    })
}

#[inline]
fn write_stderr_fallible(line: &str) {
    let _ = writeln!(std::io::stderr().lock(), "{line}");
}

/// Process-wide timestamp in milliseconds (`CLOCK_BOOTTIME` on Android/Linux so L0–L3 share
/// one clock domain with zero sleep-induced drift; `CLOCK_MONOTONIC` on other Unix platforms).
#[inline]
pub fn mono_ms() -> u64 {
    #[cfg(unix)]
    {
        #[cfg(any(target_os = "android", target_os = "linux"))]
        const CLOCK_ID: libc::clockid_t = libc::CLOCK_BOOTTIME;
        #[cfg(not(any(target_os = "android", target_os = "linux")))]
        const CLOCK_ID: libc::clockid_t = libc::CLOCK_MONOTONIC;

        let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
        // SAFETY: valid writable pointer to stack-allocated timespec.
        if unsafe { libc::clock_gettime(CLOCK_ID, &mut ts) } == 0 {
            let secs = ts.tv_sec.max(0) as u64;
            let nsecs = ts.tv_nsec.max(0) as u64;
            return secs.saturating_mul(1000).saturating_add(nsecs / 1_000_000);
        }
        0
    }
    #[cfg(not(unix))]
    {
        static EPOCH: OnceLock<Instant> = OnceLock::new();
        EPOCH.get_or_init(Instant::now).elapsed().as_millis().min(u64::MAX as u128) as u64
    }
}

/// Process-wide monotonic run/segment identifier starting at 1.
#[inline]
pub fn next_run_id() -> u64 {
    NEXT_RUN_ID.fetch_add(1, Ordering::Relaxed)
}

#[inline]
fn is_ident(raw: &str, min_len: usize, max_len: usize) -> bool {
    let b = raw.as_bytes();
    b.len() >= min_len
        && b.len() <= max_len
        && b[0].is_ascii_lowercase()
        && b.iter().all(|&c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == b'_')
}

#[inline]
fn is_forbidden_pii_key(key: &str) -> bool {
    matches!(
        key,
        "text" | "prompt" | "lyrics" | "path" | "file" | "filename" | "imei" | "meid"
            | "serial" | "serialno" | "android_id" | "mac" | "user" | "username" | "home"
            | "hostname" | "message" | "error_msg"
    )
}

#[inline]
fn is_hex_mac_window(b: &[u8]) -> bool {
    if b.len() != 17 || !matches!(b[2], b'-' | b':' | b'_') {
        return false;
    }
    let sep = b[2];
    b.iter().enumerate().all(|(i, &c)| {
        if i % 3 == 2 { c == sep } else { c.is_ascii_hexdigit() }
    })
}

#[inline]
fn is_dotted_mac_window(b: &[u8]) -> bool {
    b.len() == 14
        && b[4] == b'.'
        && b[9] == b'.'
        && b.iter()
            .enumerate()
            .all(|(i, &c)| if i == 4 || i == 9 { c == b'.' } else { c.is_ascii_hexdigit() })
}

#[inline]
fn is_hex_mac_like(raw: &str) -> bool {
    let b = raw.as_bytes();
    b.windows(17).any(is_hex_mac_window)
        || b.windows(14).any(is_dotted_mac_window)
        || raw.split([':', '-', '_', '.']).any(|seg| {
            seg.len() >= 12
                && seg.bytes().all(|c| c.is_ascii_hexdigit())
                && seg.bytes().any(|c| c.is_ascii_digit())
                && seg.bytes().any(|c| c.is_ascii_alphabetic())
        })
}

#[inline]
fn has_blocked_file_ext(raw: &str) -> bool {
    raw.split('.').skip(1).any(|seg| {
        matches!(
            seg.to_ascii_lowercase().as_str(),
            "mp3" | "wav" | "flac" | "ogg" | "m4a" | "aac" | "mp4" | "txt" | "md" | "pdf"
                | "doc" | "docx" | "json" | "log" | "csv" | "zip" | "apk" | "jpg" | "png"
                | "onnx" | "qtts" | "so" | "mlmodelc" | "mlpackage" | "tflite"
        )
    })
}

#[inline]
fn is_valid_number(raw: &str) -> bool {
    let b = raw.as_bytes();
    let body = b.strip_prefix(b"-").unwrap_or(b);
    if body.is_empty() || b.len() > 24 {
        return false;
    }
    let (mut dot, mut pre, mut post) = (false, 0usize, 0usize);
    for &c in body {
        if c.is_ascii_digit() {
            if dot { post += 1; } else { pre += 1; }
        } else if c == b'.' && !dot {
            dot = true;
        } else {
            return false;
        }
    }
    pre > 0 && (!dot || post > 0)
}

#[inline]
fn is_valid_target(raw: &str) -> bool {
    let Some((lhs, rhs)) = raw.split_once(':') else { return false };
    !lhs.is_empty()
        && lhs.len() < 24
        && !rhs.is_empty()
        && raw.len() < MAX_VAL_BYTES
        && !is_hex_mac_like(raw)
        && !rhs.starts_with('.')
        && !rhs.ends_with('.')
        && !rhs.contains("..")
        && !has_blocked_file_ext(rhs)
        && lhs.bytes().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == b'_')
        && rhs.bytes().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || matches!(c, b'_' | b'.' | b'-'))
}

#[inline]
fn is_valid_value(key: &str, val: &str) -> bool {
    if val.is_empty() || val.len() > MAX_VAL_BYTES {
        return false;
    }
    if is_valid_number(val) {
        return true;
    }
    if is_hex_mac_like(val) {
        return false;
    }
    if key == "target" && val.contains(':') {
        return is_valid_target(val);
    }
    if val.starts_with('.') || val.ends_with('.') || val.contains("..") || has_blocked_file_ext(val) {
        return false;
    }
    val.bytes()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'_' | b'.' | b'-'))
}

/// Sanitize a short machine-readable label to `[A-Za-z0-9_-]{1,32}` (matches
/// `tools/resident/summarize.py`); returns `"custom"` otherwise.
#[inline]
pub fn sanitize_label(raw: &str) -> &str {
    let ok = !raw.is_empty()
        && raw.len() <= MAX_VAL_BYTES
        && !is_hex_mac_like(raw)
        && raw.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-');
    if ok { raw } else { "custom" }
}

/// Model-agnostic syntactic Zero-PII gate for `BellbirdPerf v2` `key=value` lines.
///
/// Enforces: `1..=512` printable ASCII bytes, no `/`, `\`, control chars, or double spaces;
/// leading `ev=<ident>` (`[a-z][a-z0-9_]{1,23}`); every subsequent token `<key>=<val>` where
/// `key` is `[a-z][a-z0-9_]{0,23}` (excluding `ev` and explicit PII keys) and `val` is a finite
/// number, a safe short `[A-Za-z0-9_.-]{1,32}` label (no `..`, no MAC, no media/doc extensions),
/// or `target=<backend>:<arch>`.
pub fn validate_kv_line(line: &str) -> bool {
    let bytes = line.as_bytes();
    if bytes.is_empty() || bytes.len() > MAX_KV_LINE_BYTES {
        return false;
    }
    if !bytes.iter().all(|&b| (0x20..=0x7E).contains(&b) && b != b'/' && b != b'\\') {
        return false;
    }
    let mut tokens = line.split(' ');
    let Some(first) = tokens.next() else { return false };
    let Some(("ev", ev)) = first.split_once('=') else { return false };
    if !is_ident(ev, 2, MAX_KEY_BYTES) || is_hex_mac_like(ev) {
        return false;
    }
    for token in tokens {
        let Some((key, val)) = token.split_once('=') else { return false };
        if key == "ev"
            || !is_ident(key, 1, MAX_KEY_BYTES)
            || is_forbidden_pii_key(key)
            || is_hex_mac_like(key)
        {
            return false;
        }
        if !is_valid_value(key, val) {
            return false;
        }
    }
    true
}

/// Enable or disable the bounded 32 KiB in-process capture ring (e.g. during self-check).
pub fn set_capture_active(active: bool) {
    let mut ring = capture_ring().lock().unwrap_or_else(|e| e.into_inner());
    if active {
        if !ring.active {
            ring.clear();
            let next_gen = ring.session_gen.wrapping_add(1);
            ring.session_gen = next_gen;
            ring.active = true;
            CAPTURE_GEN.store(next_gen, Ordering::Release);
            CAPTURE_ACTIVE.store(true, Ordering::Release);
        }
    } else {
        ring.active = false;
        CAPTURE_ACTIVE.store(false, Ordering::Release);
    }
}

#[inline]
pub fn capture_active() -> bool {
    CAPTURE_ACTIVE.load(Ordering::Acquire)
}

/// Monotonic generation identifier of the current (or most recent) capture session.
#[inline]
pub fn capture_session_gen() -> u64 {
    CAPTURE_GEN.load(Ordering::Acquire)
}

/// Drain and return captured lines (head + optional `ev=trace_truncated` + tail, `<= 32 KiB`).
pub fn drain_capture_lines() -> Vec<String> {
    let mut ring = capture_ring().lock().unwrap_or_else(|e| e.into_inner());
    ring.drain()
}

fn push_capture_line(line: &str, expected_gen: u64) {
    let mut ring = capture_ring().lock().unwrap_or_else(|e| e.into_inner());
    if ring.active && ring.session_gen == expected_gen {
        ring.push(line);
    }
}

/// Returns `true` if any `BellbirdPerf v2` sink is enabled (capture ring, env, platform, or Android DEBUG).
#[inline]
pub fn enabled() -> bool {
    let local = capture_active() || env_profile_enabled() || platform_sink_enabled();
    #[cfg(target_os = "android")]
    { local || android::enabled() }
    #[cfg(not(target_os = "android"))]
    { local }
}

fn emit_kv_str_with_gen(line: &str, cap_gen: u64, cap_on: bool) -> bool {
    let env_on = env_profile_enabled();
    let plat_on = platform_sink_enabled();
    #[cfg(target_os = "android")]
    let android_on = android::enabled();
    #[cfg(not(target_os = "android"))]
    let android_on = false;
    if !(cap_on || env_on || plat_on || android_on) || !validate_kv_line(line) {
        return false;
    }
    if cap_on {
        push_capture_line(line, cap_gen);
    }
    if env_on {
        write_stderr_fallible(&format!("BellbirdPerf: {line}"));
    }
    if plat_on {
        if let Some(sink) = PLATFORM_SINK.get() {
            (sink.write)(line);
        }
    }
    #[cfg(target_os = "android")]
    if android_on {
        android::write(line);
    }
    true
}

pub fn emit_kv_str(line: &str) -> bool {
    let cap_gen = CAPTURE_GEN.load(Ordering::Acquire);
    emit_kv_str_with_gen(line, cap_gen, capture_active())
}

#[inline]
pub fn emit_kv(make: impl FnOnce() -> String) {
    let cap_gen = CAPTURE_GEN.load(Ordering::Acquire);
    let cap_on = capture_active();
    let any_on = cap_on || env_profile_enabled() || platform_sink_enabled() || {
        #[cfg(target_os = "android")]
        { android::enabled() }
        #[cfg(not(target_os = "android"))]
        { false }
    };
    if any_on {
        let line = make();
        let _ = emit_kv_str_with_gen(&line, cap_gen, cap_on);
    }
}

/// Emit a `BellbirdPerf v2` line into the capture ring only if `expected_gen` still matches
/// the active capture session. Non-capture sinks still receive the validated line if enabled.
#[inline]
pub fn emit_kv_for_gen(expected_gen: u64, make: impl FnOnce() -> String) {
    let cur_gen = CAPTURE_GEN.load(Ordering::Acquire);
    let cap_on = capture_active() && cur_gen == expected_gen;
    let any_on = cap_on || env_profile_enabled() || platform_sink_enabled() || {
        #[cfg(target_os = "android")]
        { android::enabled() }
        #[cfg(not(target_os = "android"))]
        { false }
    };
    if any_on {
        let line = make();
        let _ = emit_kv_str_with_gen(&line, expected_gen, cap_on);
    }
}

/// Emit a `BellbirdPerf v2` line strictly to non-capture sinks (`VOICE_PROFILE`, platform
/// sink, Android DEBUG), NEVER pushing into `CaptureRing` even if a capture session starts
/// concurrently.
#[inline]
pub fn emit_kv_non_capture(make: impl FnOnce() -> String) {
    let any_non_cap = env_profile_enabled() || platform_sink_enabled() || {
        #[cfg(target_os = "android")]
        { android::enabled() }
        #[cfg(not(target_os = "android"))]
        { false }
    };
    if any_non_cap {
        let line = make();
        let _ = emit_kv_str_with_gen(&line, 0, false);
    }
}

/// Legacy free-form debug log output (`stderr` / `logcat` only; NEVER enters capture ring buffer).
pub fn log(make: impl FnOnce() -> String) {
    if env_profile_enabled() {
        write_stderr_fallible(&make());
    } else {
        #[cfg(target_os = "android")]
        if android::enabled() {
            let line = make();
            android::write(&line);
        }
    }
}

pub fn log_stage(stage: &str, backend: &str, calls: u64, total: Duration, max: Duration) {
    if calls == 0 {
        return;
    }
    emit_kv(|| {
        format!(
            "ev=stage t_ms={} stage={} backend={} calls={calls} total_us={} max_us={}",
            mono_ms(),
            sanitize_label(stage),
            sanitize_label(backend),
            total.as_micros(),
            max.as_micros()
        )
    });
}

fn sanitize_sg(raw: &str) -> &str {
    if is_valid_value("sg", raw) {
        return raw;
    }
    if raw.len() > MAX_VAL_BYTES
        && !is_hex_mac_like(raw)
        && !raw.starts_with('.')
        && !raw.contains("..")
        && !has_blocked_file_ext(raw)
        && raw
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'_' | b'.' | b'-'))
    {
        let cut = raw[..MAX_VAL_BYTES].trim_end_matches('.');
        if is_valid_value("sg", cut) {
            return cut;
        }
    }
    "unknown"
}

fn sanitize_label_or_unknown(raw: &str) -> &str {
    let ok = !raw.is_empty()
        && raw.len() <= MAX_VAL_BYTES
        && !is_hex_mac_like(raw)
        && !has_blocked_file_ext(raw)
        && raw.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-');
    if ok { raw } else { "unknown" }
}

/// Emit a strictly Zero-PII structured accelerator fault event (never leaks raw text or paths).
pub fn emit_accel_fault(
    op: &str,
    target: &str,
    subgraph_id: &str,
    fault: &crate::observation::Fault,
) {
    if fault.kind == crate::observation::FaultKind::None {
        return;
    }
    let op_safe = match op {
        "open" | "run" => op,
        _ => "other",
    };
    let target_safe = if is_valid_target(target) {
        target
    } else {
        "unknown"
    };
    let sg_safe = sanitize_sg(subgraph_id);
    let kind_str = fault.kind.as_str();
    let fault_u8 = fault.kind as u8;
    let rc_abs = fault.rc_abs;
    let vendor_code = fault.vendor_code;
    emit_kv(|| {
        format!(
            "ev=accel_err t_ms={} op={op_safe} target={target_safe} sg={sg_safe} kind={kind_str} fault={fault_u8} rc={rc_abs} vendor={vendor_code}",
            mono_ms()
        )
    });
}

/// Emit a strictly Zero-PII structured PCM anomaly event (e.g. non-finite output guard).
pub fn emit_pcm_anomaly(model: &str, reason: &str, fault: crate::observation::FaultKind) {
    let model_safe = sanitize_label_or_unknown(model);
    let reason_safe = sanitize_label_or_unknown(reason);
    let kind_str = fault.as_str();
    let fault_u8 = fault as u8;
    emit_kv(|| {
        format!(
            "ev=pcm_anomaly t_ms={} model={model_safe} reason={reason_safe} kind={kind_str} fault={fault_u8}",
            mono_ms()
        )
    });
}

/// RAII scoped duration emitter that records `Instant::now()` only when profiling is enabled.
pub struct SpanGuard {
    cat: &'static str,
    name: &'static str,
    backend: &'static str,
    start: Option<Instant>,
}

impl SpanGuard {
    #[inline]
    pub fn begin(cat: &'static str, name: &'static str, backend: &'static str) -> Self {
        Self { cat, name, backend, start: enabled().then(Instant::now) }
    }
}

impl Drop for SpanGuard {
    fn drop(&mut self) {
        if let Some(start) = self.start {
            let dur_us = start.elapsed().as_micros().min(u64::MAX as u128) as u64;
            let (cat, name, backend) = (
                sanitize_label(self.cat),
                sanitize_label(self.name),
                sanitize_label(self.backend),
            );
            emit_kv(|| {
                format!(
                    "ev=span t_ms={} dur_us={dur_us} cat={cat} name={name} backend={backend}",
                    mono_ms()
                )
            });
        }
    }
}

#[cfg(test)]
pub(crate) fn test_capture_lock() -> std::sync::MutexGuard<'static, ()> {
    static TEST_LOCK: Mutex<()> = Mutex::new(());
    TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

#[cfg(test)]
mod tests {
    use super::*;

    struct CaptureGuard;
    impl CaptureGuard {
        fn start() -> Self {
            set_capture_active(true);
            Self
        }
    }
    impl Drop for CaptureGuard {
        fn drop(&mut self) {
            set_capture_active(false);
            let _ = drain_capture_lines();
        }
    }

    #[test]
    fn sanitize_label_and_syntactic_zero_pii_validation() {
        assert_eq!(sanitize_label("qnn-htp-v79"), "qnn-htp-v79");
        assert_eq!(sanitize_label("has space"), "custom");
        assert_eq!(sanitize_label("/data/local"), "custom");
        assert_eq!(sanitize_label("中文"), "custom");

        // Model-agnostic: new events and numeric/label keys pass without editing L2.
        assert!(validate_kv_line("ev=stage t_ms=1234 stage=locdit backend=qnn-htp-v79 calls=4 total_us=4000 max_us=1200"));
        assert!(validate_kv_line("ev=qnn_open t_ms=10 sg=voxcpm2.locdit target=qnn:v79 htp_shared=ok vtcm_mb=8 open_ms=42.5"));
        assert!(validate_kv_line("ev=future_model_step t_ms=99 custom_metric=-18.4 mode=eco"));
        assert!(validate_kv_line("ev=trace_truncated dropped=42"));
        assert!(validate_kv_line("ev=stage t_ms=1700000000000 calls=1 total_us=1234567890123"));

        // Zero-PII boundaries strictly enforced.
        for bad in [
            "",
            "stage=locdit ev=stage",
            "ev=stage t_ms=1 ev=stage",
            "EV=stage",
            "ev=stage=x",
            "ev=stage  calls=1",
            "ev=stage text=hello",
            "ev=stage prompt=abc",
            "ev=stage file=song.mp3",
            "ev=stage path=/data/user/0/app",
            "ev=stage reason=a\\b",
            "ev=stage backend=aa:bb:cc:dd:ee:ff",
            "ev=stage backend=aa-bb-cc-dd-ee-ff",
            "ev=stage backend=foo_aa_bb_cc_dd_ee_ff",
            "ev=stage backend=deadbeef01234567",
            "ev=coreml_open sg=foo_aa_bb_cc_dd_ee_ff",
            "ev=coreml_open sg=deadbeef01234567",
            "ev=coreml_open sg=foo_deadbeef01234567",
            "ev=coreml_open target=coreml:deadbeef01234567",
            "ev=qnn_stat sg=song.mp3",
            "ev=qnn_stat sg=model.onnx",
            "ev=coreml_open sg=dit0.mlmodelc",
            "ev=coreml_open sg=dit0.mlpackage",
            "ev=litert_stat sg=model.tflite",
            "ev=stage sg=..escape",
            "ev=stage sg=.hidden",
            "ev=stage sg=trail.",
            "ev=stage sg=a:b",
            "ev=qnn_open target=aa:bb:cc:dd:ee:ff",
            "ev=qnn_open target=QNN:v79",
            "ev=qnn_open target=qnn:",
            "ev=qnn_open target=qnn:v79:extra",
            "ev=stage name=你好",
            "ev=stage calls=1\nseg=2",
            "ev=stage calls=1\rseg=2",
            "not_a_kv_token",
        ] {
            assert!(!validate_kv_line(bad), "expected reject for {bad:?}");
        }
        assert!(!validate_kv_line(&format!("ev=stage name={}", "a".repeat(33))));
        assert!(!validate_kv_line(&format!("ev={}", "x".repeat(MAX_KV_LINE_BYTES))));
    }

    #[test]
    fn capture_ring_32kib_head_tail_retention_and_truncation_marker() {
        let _serial = test_capture_lock();
        let _guard = CaptureGuard::start();
        assert_eq!(MAX_CAPTURE_BYTES, 32 * 1024);

        // Emit an early open event followed by enough lines to overflow 32 KiB.
        assert!(emit_kv_str("ev=qnn_open t_ms=10 sg=dit0 target=qnn:v79 open_ms=42.5"));
        let pad = "z".repeat(32);
        let mut emitted = 1usize;
        for i in 0..400 {
            let line = format!(
                "ev=qnn_stat t_ms={i:06} sg=dit0 role=pri calls=10 ovr=0 run_ms=50.0 bnd_ms=2.0 pad_a={pad} pad_b={pad}"
            );
            assert!(emit_kv_str(&line));
            emitted += 1;
        }
        let lines = drain_capture_lines();
        let joined = lines.join("\n");
        assert!(joined.len() <= MAX_CAPTURE_BYTES, "wire bytes {} > 32 KiB", joined.len());
        assert!(lines.len() < emitted);
        // Head preserved, truncation marker inserted, latest tail preserved.
        assert_eq!(lines.first().map(String::as_str), Some("ev=qnn_open t_ms=10 sg=dit0 target=qnn:v79 open_ms=42.5"));
        assert!(lines.iter().any(|l| l.starts_with("ev=trace_truncated dropped=")));
        assert!(lines.last().unwrap().contains("t_ms=000399"));
        assert!(lines.iter().all(|l| validate_kv_line(l)));
    }

    #[test]
    fn capture_ring_generation_isolation_and_legacy_log_barrier() {
        let _serial = test_capture_lock();
        let _guard = CaptureGuard::start();
        let stale_gen = CAPTURE_GEN.load(Ordering::Acquire);
        set_capture_active(false);
        set_capture_active(true);
        let cur_gen = CAPTURE_GEN.load(Ordering::Acquire);
        assert_ne!(stale_gen, cur_gen);
        push_capture_line("ev=seg_start seg=999", stale_gen);
        log(|| "free form /data/secret".to_owned());
        assert!(drain_capture_lines().is_empty());

        push_capture_line("ev=seg_start seg=1", cur_gen);
        {
            let _span = SpanGuard::begin("npu", "decode", "qnn-htp-v79");
        }
        log_stage("locdit", "qnn-htp-v79", 4, Duration::from_micros(4000), Duration::from_micros(1200));
        let lines = drain_capture_lines();
        assert_eq!(lines.len(), 3);
        assert!(lines[1].starts_with("ev=span t_ms="));
        assert!(lines[2].ends_with("stage=locdit backend=qnn-htp-v79 calls=4 total_us=4000 max_us=1200"));
        assert!(mono_ms() <= mono_ms() && next_run_id() < next_run_id());
    }

    #[test]
    fn emit_accel_fault_and_pcm_anomaly_are_structured_and_zero_pii() {
        use crate::observation::{Fault, FaultKind};
        let _serial = test_capture_lock();
        let _guard = CaptureGuard::start();

        emit_accel_fault("run", "qnn:v73", "voxcpm2.base_lm", &Fault::default());
        assert!(drain_capture_lines().is_empty());

        let ssr = Fault { kind: FaultKind::NpuSsr, op: None, rc_abs: 4, vendor_code: 1007 };
        let rt = Fault { kind: FaultKind::PluginRuntime, op: None, rc_abs: 4, vendor_code: 8003 };
        emit_accel_fault("run", "qnn:v73", "voxcpm2.base_lm", &ssr);
        emit_accel_fault("invalid_op", "qnn:aa-bb-cc-dd-ee-ff", "/data/local/tmp/evil.so", &rt);
        emit_accel_fault("open", "qnn:v79", &"z".repeat(40), &ssr);
        emit_accel_fault("open", "qnn:v79", "aabb.ccdd.eeff", &ssr);
        emit_accel_fault("open", "qnn:v79", "clip.wav.bak", &ssr);
        emit_pcm_anomaly("ming", "non_finite", FaultKind::NonFinite);
        emit_pcm_anomaly("ming", "x-aa-bb-cc-dd-ee-ff", FaultKind::NonFinite);

        let lines = drain_capture_lines();
        assert_eq!(lines.len(), 7);
        assert!(lines.iter().all(|l| validate_kv_line(l)));
        assert!(lines[0].ends_with("op=run target=qnn:v73 sg=voxcpm2.base_lm kind=npu_ssr fault=8 rc=4 vendor=1007"));
        assert!(lines[1].ends_with("op=other target=unknown sg=unknown kind=plugin_runtime fault=1 rc=4 vendor=8003"));
        assert!(lines[2].ends_with(&format!("op=open target=qnn:v79 sg={} kind=npu_ssr fault=8 rc=4 vendor=1007", "z".repeat(32))));
        assert!(lines[3].ends_with("op=open target=qnn:v79 sg=unknown kind=npu_ssr fault=8 rc=4 vendor=1007"));
        assert!(lines[4].ends_with("op=open target=qnn:v79 sg=unknown kind=npu_ssr fault=8 rc=4 vendor=1007"));
        assert!(lines[5].ends_with("model=ming reason=non_finite kind=non_finite fault=5"));
        assert!(lines[6].ends_with("model=ming reason=unknown kind=non_finite fault=5"));
        assert!(validate_kv_line("ev=accel_err target=litert:npu.v2"));
        for bad in [
            "ev=accel_err sg=aabb.ccdd.eeff",
            "ev=accel_err sg=clip.wav.bak",
            "ev=accel_err target=qnn:aa-bb-cc-dd-ee-ff",
            "ev=accel_err target=litert:npu.so",
            "ev=accel_err target=litert:.v2",
            "ev=accel_err target=litert:v2.",
            "ev=accel_err target=litert:a..b",
            "ev=pcm_anomaly reason=x-aa-bb-cc-dd-ee-ff",
        ] {
            assert!(!validate_kv_line(bad), "expected reject for {bad:?}");
        }
    }

    #[test]
    fn platform_sink_dispatch_enforces_enabled_and_zero_pii() {
        use std::cell::RefCell;

        thread_local! {
            static SINK_ENABLED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
            static SINK_LINES: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
        }
        fn mock_enabled() -> bool {
            SINK_ENABLED.with(|c| c.get())
        }
        fn mock_write(line: &str) {
            SINK_LINES.with(|v| v.borrow_mut().push(line.to_owned()));
        }

        let sink = PlatformSink { enabled: mock_enabled, write: mock_write };

        // Disabled sink receives nothing even for valid lines.
        SINK_ENABLED.with(|c| c.set(false));
        assert!(!dispatch_platform_sink(Some(&sink), "ev=coreml_open t_ms=1 sg=dit0 target=coreml:ane cu=ane fn=main open_ms=12.50"));
        assert!(!dispatch_platform_sink(None, "ev=coreml_open t_ms=1 sg=dit0 target=coreml:ane cu=ane fn=main open_ms=12.50"));
        SINK_LINES.with(|v| assert!(v.borrow().is_empty()));

        // Enabled sink rejects invalid / PII lines and forwards valid KV lines.
        SINK_ENABLED.with(|c| c.set(true));
        for bad in [
            "ev=coreml_open path=/Users/alice/model.mlmodelc",
            "ev=coreml_stat sg=aa:bb:cc:dd:ee:ff calls=1",
            "ev=coreml_open text=secret",
            "not_kv",
        ] {
            assert!(!dispatch_platform_sink(Some(&sink), bad), "expected reject for {bad:?}");
        }
        assert!(dispatch_platform_sink(
            Some(&sink),
            "ev=coreml_open t_ms=10 sg=dit0 target=coreml:ane cu=ane fn=main open_ms=12.50"
        ));
        SINK_LINES.with(|v| {
            let lines = v.borrow();
            assert_eq!(lines.len(), 1);
            assert!(lines[0].starts_with("ev=coreml_open "));
        });
    }

    #[test]
    fn register_platform_sink_is_first_wins() {
        fn disabled() -> bool {
            false
        }
        fn noop(_line: &str) {}
        // First registration in this process succeeds; subsequent calls return false.
        let _first = register_platform_sink(disabled, noop);
        assert!(!register_platform_sink(disabled, noop));
        assert!(!platform_sink_enabled());
    }

    #[test]
    fn emit_kv_non_capture_never_enters_capture_ring() {
        let _serial = test_capture_lock();
        let _guard = CaptureGuard::start();
        emit_kv_non_capture(|| "ev=coreml_open t_ms=1 sg=dit0 target=coreml:ane cu=ane fn=main open_ms=1.00".to_owned());
        assert!(drain_capture_lines().is_empty());
        assert!(!validate_kv_line("ev=deadbeef01234567 t_ms=1"));
        assert!(!validate_kv_line("ev=stage foo_aa_bb_cc_dd_ee_ff=1"));
    }
}
