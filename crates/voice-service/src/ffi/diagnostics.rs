//! C-ABI accelerator status, batch4 capability, public self-check, observation, and breadcrumbs.

use std::ptr;

use crate::{is_htp_active, supports_batch4, StreamHandle};

/// Private adapter for the app bridge: returns `1` if the active model has an active,
/// non-poisoned HTP accelerator backend, `0` otherwise.
#[no_mangle]
pub extern "C" fn bellbird_is_htp_active() -> u8 {
    u8::from(is_htp_active())
}

/// Private adapter for the app bridge: returns `1` if the active model has an active
/// `Batch=4` multi-sentence execution path (Hybrid CPU LM + HTP `locdit.b4`/`locenc.b4`).
#[no_mangle]
pub extern "C" fn bellbird_supports_batch4() -> u8 {
    u8::from(supports_batch4())
}

/// The only input source for the public WAV. No user text, style, voice or settings.
#[no_mangle]
pub extern "C" fn bellbird_open_self_check() -> *mut StreamHandle {
    let Ok((engine, active_stream)) = crate::current_engine_with_stream_guard() else {
        return ptr::null_mut();
    };
    let Some(diag) = engine.pipeline.diagnostics() else {
        return ptr::null_mut();
    };
    let Ok(lease) = crate::runtime().acquire_npu_lease(engine.handle) else {
        return ptr::null_mut();
    };
    let thermal = crate::ThermalLevel::from(engine.thermal.load(std::sync::atomic::Ordering::Acquire));
    let Ok(inner) = diag.public_self_check(thermal) else {
        return ptr::null_mut();
    };
    Box::into_raw(Box::new(StreamHandle {
        inner,
        alignment: Default::default(),
        _active_stream: Some(active_stream),
        _lease: Some(lease),
    }))
}

/// # Safety
/// A null handle requests inventory. Otherwise the handle must be live and
/// exclusively borrowed. Output must be writable for capacity doubles.
#[no_mangle]
pub unsafe extern "C" fn bellbird_observation(
    handle: *const StreamHandle, output: *mut f64, capacity: usize,
) -> usize {
    if output.is_null() || capacity > 1024 { return 0; }
    let out = std::slice::from_raw_parts_mut(output, capacity);
    match handle.as_ref() {
        Some(h) => h.inner.observation().map_or(0, |o| o.encode(out)),
        None => voice_runtime::observation::Observation::engine(out),
    }
}

/// # Safety
/// The caller owns the live, writable, process-private file descriptor throughout this call.
#[cfg(unix)]
#[no_mangle]
pub unsafe extern "C" fn bellbird_install_breadcrumb(fd: i32) -> i64 {
    use std::os::fd::BorrowedFd;
    if fd < 0 { return -1; }
    BorrowedFd::borrow_raw(fd).try_clone_to_owned().ok()
        .and_then(|owned| voice_runtime::observation::install(&owned.into()))
        .map_or(-1, |v| v as i64)
}
