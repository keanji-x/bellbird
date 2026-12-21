//! Clean C-ABI (`extern "C"`) matching `crates/voice-contract/include/voice_engine.h`.
//! Used by Android Kotlin JNI (`DirectByteBuffer`), Flutter FFI, and future iOS Swift.

mod diagnostics;
mod prosody;
mod stream;
mod voices;
#[cfg(test)]
mod tests;

pub use diagnostics::*;
pub use prosody::*;
pub use stream::*;
pub use voices::*;

use std::ffi::{CStr, CString};
use std::os::raw::c_char;
use std::ptr;

use serde::Serialize;
use voice_contract::{ModelSource, TtsError, VoiceInfo};

use crate::{cancel, init_engine, list_voices, notify_thermal_status};

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VoiceStatus {
    Ok = 0,
    ErrNotInit = 1,
    ErrInvalidArg = 2,
    ErrInvalidModel = 3,
    ErrUnknownVoice = 4,
    ErrCancelled = 5,
    ErrInternal = 99,
}

#[repr(C)]
pub struct VoiceChunkMeta {
    pub bytes_written: u32,
    pub is_final: u8,
}

pub(super) fn map_err(err: TtsError) -> VoiceStatus {
    match err {
        TtsError::NotInitialized => VoiceStatus::ErrNotInit,
        TtsError::AlreadyInitialized => VoiceStatus::ErrInvalidModel,
        TtsError::InvalidArgument(_) => VoiceStatus::ErrInvalidArg,
        TtsError::InvalidModel(_) => VoiceStatus::ErrInvalidModel,
        TtsError::UnknownVoice(_) => VoiceStatus::ErrUnknownVoice,
        TtsError::Cancelled => VoiceStatus::ErrCancelled,
        TtsError::Internal(_) => VoiceStatus::ErrInternal,
    }
}

pub(super) unsafe fn cstr_to_string(ptr: *const c_char) -> Result<String, VoiceStatus> {
    if ptr.is_null() {
        return Err(VoiceStatus::ErrInvalidArg);
    }
    CStr::from_ptr(ptr)
        .to_str()
        .map(|s| s.to_owned())
        .map_err(|_| VoiceStatus::ErrInvalidArg)
}

pub(super) fn serialize_to_c_json<T: Serialize>(value: &T) -> Option<CString> {
    let json = serde_json::to_string(value).ok()?;
    CString::new(json).ok()
}

pub(super) fn serialize_into_out_json<T: Serialize>(
    value: &T,
    out_json: *mut *mut c_char,
) -> VoiceStatus {
    match serialize_to_c_json(value) {
        Some(c) => {
            // SAFETY: caller guarantees `out_json` is non-null and writable.
            unsafe {
                *out_json = c.into_raw();
            }
            VoiceStatus::Ok
        }
        None => VoiceStatus::ErrInternal,
    }
}

#[derive(Serialize)]
struct VoiceInfoJson<'a> {
    voice_id: &'a str,
    display_name: &'a str,
    language_tag: &'a str,
    preview_text: &'a str,
}

impl<'a> From<&'a VoiceInfo> for VoiceInfoJson<'a> {
    fn from(v: &'a VoiceInfo) -> Self {
        Self {
            voice_id: &v.voice_id,
            display_name: &v.display_name,
            language_tag: &v.language_tag,
            preview_text: &v.preview_text,
        }
    }
}

/// Initialize the global TTS engine from a `.qtts` model file path and cache directory.
///
/// # Safety
/// `model_path` and `cache_dir` must be valid, non-null, NUL-terminated UTF-8 C strings
/// readable for the duration of this call.
#[no_mangle]
pub unsafe extern "C" fn voice_init_from_path(
    model_path: *const c_char,
    cache_dir: *const c_char,
) -> VoiceStatus {
    let path = match cstr_to_string(model_path) {
        Ok(s) => s,
        Err(st) => return st,
    };
    let cache = match cstr_to_string(cache_dir) {
        Ok(s) => s,
        Err(st) => return st,
    };
    match init_engine(ModelSource::FilePath(path), cache) {
        Ok(()) => VoiceStatus::Ok,
        Err(e) => map_err(e),
    }
}

/// Initialize the global TTS engine from an open file descriptor, byte slice, and cache directory.
///
/// # Safety
/// `fd` must be a valid open file descriptor with at least `offset + len` readable bytes,
/// and `cache_dir` must be a valid, non-null, NUL-terminated UTF-8 C string.
#[no_mangle]
pub unsafe extern "C" fn voice_init_from_fd(
    fd: i32,
    offset: u64,
    len: u64,
    cache_dir: *const c_char,
) -> VoiceStatus {
    let cache = match cstr_to_string(cache_dir) {
        Ok(s) => s,
        Err(st) => return st,
    };
    match init_engine(ModelSource::MemoryMappedFd { fd, offset, len }, cache) {
        Ok(()) => VoiceStatus::Ok,
        Err(e) => map_err(e),
    }
}

#[cfg(any(target_os = "android", test))]
fn init_error_kind(err: &TtsError) -> &'static str {
    match err {
        TtsError::NotInitialized => "NotInitialized",
        TtsError::AlreadyInitialized => "AlreadyInitialized",
        TtsError::InvalidModel(_) => "InvalidModel",
        TtsError::UnknownVoice(_) => "UnknownVoice",
        TtsError::InvalidArgument(_) => "InvalidArgument",
        TtsError::Cancelled => "Cancelled",
        TtsError::Internal(_) => "Internal",
    }
}

#[cfg(any(target_os = "android", test))]
pub(super) fn format_init_error_log(err: &TtsError) -> String {
    let status = map_err(err.clone()) as i32;
    format!(
        "bellbird_init_native failed: kind={} status={status}",
        init_error_kind(err)
    )
}

#[cfg(target_os = "android")]
fn log_android_init_error(err: &TtsError) {
    #[link(name = "log")]
    extern "C" {
        fn __android_log_write(prio: i32, tag: *const c_char, text: *const c_char) -> i32;
    }
    const ANDROID_LOG_ERROR: i32 = 6;
    if let Ok(msg) = CString::new(format_init_error_log(err)) {
        unsafe {
            __android_log_write(ANDROID_LOG_ERROR, c"BellbirdNative".as_ptr(), msg.as_ptr());
        }
    }
}

#[cfg(not(target_os = "android"))]
fn log_android_init_error(_err: &TtsError) {}

/// Private Android entry point. A null path selects the descriptor slice.
///
/// # Safety
/// Cache and non-null path must be readable UTF-8 C strings. When path is null,
/// the descriptor must cover the requested slice for the duration of init.
#[no_mangle]
pub unsafe extern "C" fn bellbird_init_native(
    path: *const c_char,
    fd: i32,
    offset: u64,
    len: u64,
    cache: *const c_char,
) -> VoiceStatus {
    let source = if path.is_null() {
        ModelSource::MemoryMappedFd { fd, offset, len }
    } else {
        match cstr_to_string(path) {
            Ok(path) => ModelSource::FilePath(path),
            Err(st) => return st,
        }
    };
    let cache = match cstr_to_string(cache) {
        Ok(cache) => cache,
        Err(st) => return st,
    };
    match crate::init_with_output(source, cache, crate::OutputMode::Native) {
        Ok(()) => VoiceStatus::Ok,
        Err(e) => {
            log_android_init_error(&e);
            map_err(e)
        }
    }
}

#[no_mangle]
pub extern "C" fn bellbird_output_sample_rate() -> u32 {
    crate::current_engine().map_or(0, |e| e.pipeline.output_sample_rate())
}

/// Private Android entry point to unload the active default TTS engine for in-process hot-reload.
/// Returns `VoiceStatus::Ok` when unloaded (or already idle), or an error status if a stream is active.
#[no_mangle]
pub extern "C" fn bellbird_reset_engine() -> VoiceStatus {
    match crate::reset_default_engine() {
        Ok(()) => VoiceStatus::Ok,
        Err(e) => map_err(e),
    }
}

#[no_mangle]
pub extern "C" fn voice_list_voices_json() -> *mut c_char {
    let voices = list_voices();
    let payload: Vec<VoiceInfoJson<'_>> = voices.iter().map(VoiceInfoJson::from).collect();
    serialize_to_c_json(&payload).map_or(ptr::null_mut(), CString::into_raw)
}

/// Free a C string previously returned by [`voice_list_voices_json`].
///
/// # Safety
/// `ptr` must be either null or a pointer previously returned by `voice_list_voices_json`
/// that has not yet been freed.
#[no_mangle]
pub unsafe extern "C" fn voice_free_string(ptr: *mut c_char) {
    if !ptr.is_null() {
        drop(CString::from_raw(ptr));
    }
}

#[no_mangle]
pub extern "C" fn voice_cancel_token_new() -> *mut voice_contract::CancelToken {
    Box::into_raw(Box::new(voice_contract::CancelToken::new()))
}

/// Signal cancellation on a live [`CancelToken`](voice_contract::CancelToken).
///
/// # Safety
/// `token` must be either null or a valid pointer returned by [`voice_cancel_token_new`]
/// that has not yet been freed via [`voice_cancel_token_free`].
#[no_mangle]
pub unsafe extern "C" fn voice_cancel(token: *const voice_contract::CancelToken) {
    if let Some(tok) = token.as_ref() {
        cancel(tok);
    }
}

/// Free a [`CancelToken`](voice_contract::CancelToken) previously returned by [`voice_cancel_token_new`].
///
/// # Safety
/// `token` must be either null or a live pointer returned by `voice_cancel_token_new`
/// that is no longer accessed concurrently and has not yet been freed.
#[no_mangle]
pub unsafe extern "C" fn voice_cancel_token_free(token: *mut voice_contract::CancelToken) {
    if !token.is_null() {
        drop(Box::from_raw(token));
    }
}

#[no_mangle]
pub extern "C" fn voice_notify_thermal_status(level: u8) {
    notify_thermal_status(level);
}
