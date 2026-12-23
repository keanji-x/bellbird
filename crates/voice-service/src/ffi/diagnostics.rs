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
    bellbird_install_breadcrumb_with_boot_id(fd, 0)
}

/// # Safety
/// The caller owns the live, writable, process-private file descriptor throughout this call.
#[cfg(unix)]
#[no_mangle]
pub unsafe extern "C" fn bellbird_install_breadcrumb_with_boot_id(fd: i32, boot_id: u64) -> i64 {
    use std::os::fd::BorrowedFd;
    if fd < 0 { return -1; }
    BorrowedFd::borrow_raw(fd).try_clone_to_owned().ok()
        .and_then(|owned| voice_runtime::observation::install_with_boot_id(&owned.into(), boot_id))
        .map_or(-1, |v| v as i64)
}

/// # Safety
/// `output` must be writable for `capacity` `i64` elements.
#[no_mangle]
pub unsafe extern "C" fn bellbird_flight_recorder(
    previous: i32,
    output: *mut i64,
    capacity: usize,
) -> usize {
    if output.is_null() || capacity < voice_runtime::observation::FLIGHT_WIRE_LEN {
        return 0;
    }
    let out = std::slice::from_raw_parts_mut(output, capacity);
    voice_runtime::observation::encode_flight_recorder(previous != 0, out)
}

/// Closed-enum model family for diagnostics:
/// `0 = UNKNOWN`, `1 = VOXCPM2`, `2 = MING`, `3 = MUSIC`.
#[no_mangle]
pub extern "C" fn bellbird_model_family() -> u8 {
    if (crate::active_modality() as u8) == 2 {
        return 3;
    }
    let Ok((engine, _guard)) = crate::current_engine_with_stream_guard() else {
        return 0;
    };
    let Some(info) = crate::list_loaded_models()
        .into_iter()
        .find(|m| m.handle == engine.handle)
    else {
        return 0;
    };
    let arch = info.arch.as_str();
    if arch == "ming_dense" {
        2
    } else if arch.starts_with("voxcpm") {
        1
    } else if arch.starts_with("ace") {
        3
    } else {
        0
    }
}

/// # Safety
/// `out` must be writable for `capacity` `i32` elements (>= 4).
/// Writes `[backend, accelerator, vendor, fully_delegated]`:
/// - backend: `0=UNKNOWN, 1=QNN, 2=LITERT, 3=VULKAN, 4=CPU`
/// - accelerator: `0=UNKNOWN, 1=NPU, 2=GPU, 3=CPU`
/// - vendor: `0=UNKNOWN, 1=QUALCOMM, 2=MEDIATEK, 3=GOOGLE, 4=CPU`
/// - fully_delegated: `-1=UNKNOWN, 0=false, 1=true`
#[no_mangle]
pub unsafe extern "C" fn bellbird_active_accel_info(out: *mut i32, capacity: usize) -> usize {
    if out.is_null() || capacity < 4 {
        return 0;
    }
    let slice = std::slice::from_raw_parts_mut(out, capacity);
    slice[..4].copy_from_slice(&[0, 0, 0, -1]);
    let Ok((engine, _guard)) = crate::current_engine_with_stream_guard() else {
        return 0;
    };
    let Some(info) = engine.pipeline.diagnostics().and_then(|d| d.execution_info()) else {
        return 4;
    };
    let b = info.loc_dit_backend.as_str();
    let (backend, accel, vendor) = if b.starts_with("qnn-htp-") {
        (1, 1, 1)
    } else if b.starts_with("qnn") {
        (1, 1, 0)
    } else if b.starts_with("litert-mtk") {
        (2, 1, 2)
    } else if b.starts_with("litert-tensor") {
        (2, 1, 3)
    } else if b == "litert-npu" {
        // Vendor must come from actual probe/adapter telemetry, never assumed to be MediaTek.
        (2, 1, 0)
    } else if b == "litert-gpu" {
        (2, 2, 0)
    } else if b.starts_with("vulkan") {
        (3, 2, 0)
    } else if b == "cpu" {
        (4, 3, 4)
    } else {
        (0, 0, 0)
    };
    // Never guess fully_delegated from backend string prefixes; report 0 only for CPU and
    // leave -1 (unknown) so Kotlin combines real plugin delegation node counts.
    let fully = if b == "cpu" { 0 } else { -1 };
    slice[0] = backend;
    slice[1] = accel;
    slice[2] = vendor;
    slice[3] = fully;
    4
}
