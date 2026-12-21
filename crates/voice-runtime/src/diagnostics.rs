//! Optional, numerical-only measurements. No strings from a request enter the log.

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
    pub(super) fn write(line: String) {
        if let Ok(message) = CString::new(line) {
            // SAFETY: both strings remain live through this synchronous call.
            unsafe {
                __android_log_write(DEBUG, TAG.as_ptr().cast(), message.as_ptr());
            }
        }
    }
}

fn env_profile_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var_os("VOICE_PROFILE").as_deref() == Some(std::ffi::OsStr::new("1"))
    })
}

pub fn enabled() -> bool {
    #[cfg(target_os = "android")]
    if android::enabled() {
        return true;
    }
    env_profile_enabled()
}

pub fn log(make: impl FnOnce() -> String) {
    if env_profile_enabled() {
        eprintln!("{}", make());
    } else {
        #[cfg(target_os = "android")]
        if android::enabled() {
            android::write(make());
        }
    }
}

/// Emit a single stage timing summary line with a sanitized machine-readable backend label.
pub fn log_stage(
    stage: &str,
    backend: &str,
    calls: u64,
    total: std::time::Duration,
    max: std::time::Duration,
) {
    if calls == 0 {
        return;
    }
    // Only allow a short machine label, never arbitrary plugin-supplied log content.
    let label = if !backend.is_empty()
        && backend.len() <= 32
        && backend
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
    {
        backend
    } else {
        "custom"
    };
    log(|| {
        format!(
            "stage={stage} backend={label} calls={calls} total_us={} max_us={}",
            total.as_micros(),
            max.as_micros()
        )
    });
}
