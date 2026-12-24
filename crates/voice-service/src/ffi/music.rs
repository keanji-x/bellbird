//! C-ABI music modality query and pull-mode streaming exports (`bellbird_bridge.h`).

use std::os::raw::c_char;
use std::ptr;

use voice_contract::CancelToken;

use super::{cstr_to_string, map_err, VoiceChunkMeta, VoiceStatus};
use crate::music::{
    parse_music_request_json, BellbirdMusicProgress, MusicStreamHandle, MUSIC_FRAME_BYTES,
};
use crate::{
    active_modality, music_capabilities_json, music_recommended_duration_ms,
    music_resolve_duration_ms, open_music_self_check, open_music_stream,
};

/// Return the active model modality: `0 = Unknown`, `1 = Tts`, `2 = Music`.
#[no_mangle]
pub extern "C" fn bellbird_model_modality() -> u8 {
    active_modality() as u8
}

/// Return the recommended default radio segment duration in ms for the active music model,
/// or `0` when the active model is not music.
#[no_mangle]
pub extern "C" fn bellbird_music_recommended_duration_ms() -> u32 {
    music_recommended_duration_ms()
}

/// Return the active music model's capabilities as a heap-allocated UTF-8 JSON C string
/// (freed via [`super::voice_free_string`]), or `NULL` when no music model is active.
#[no_mangle]
pub extern "C" fn bellbird_music_capabilities_json() -> *mut c_char {
    music_capabilities_json()
        .and_then(|json| std::ffi::CString::new(json).ok())
        .map_or(ptr::null_mut(), std::ffi::CString::into_raw)
}

/// Resolve the aligned or capacity-safe clamped segment duration in ms for a specific music
/// request JSON, returning `0` when the request is invalid, contains duplicate keys, already
/// fits unmodified for an explicit non-default duration, cannot fit even `2.0 s`, or no music
/// model is active.
///
/// # Safety
/// - `request_json` must be a valid non-null NUL-terminated UTF-8 C string.
#[no_mangle]
pub unsafe extern "C" fn bellbird_music_resolve_duration_ms(request_json: *const c_char) -> u32 {
    if request_json.is_null() {
        return 0;
    }
    if std::ffi::CStr::from_ptr(request_json).to_bytes().len()
        > crate::music::MAX_MUSIC_REQUEST_JSON_BYTES
    {
        return 0;
    }
    let Ok(json) = cstr_to_string(request_json) else {
        return 0;
    };
    let Ok(params) = parse_music_request_json(&json) else {
        return 0;
    };
    music_resolve_duration_ms(&params)
}

/// Open a pull-mode 48 kHz stereo music generation stream from a validated JSON request.
///
/// # Safety
/// - `request_json` must be a valid non-null NUL-terminated UTF-8 C string.
/// - `cancel_token` must be null or a live pointer from `voice_cancel_token_new`.
/// - `out_handle` must be a valid writable non-null pointer.
#[no_mangle]
pub unsafe extern "C" fn bellbird_music_open_stream(
    request_json: *const c_char,
    cancel_token: *const CancelToken,
    out_handle: *mut *mut MusicStreamHandle,
) -> VoiceStatus {
    if out_handle.is_null() {
        return VoiceStatus::ErrInvalidArg;
    }
    *out_handle = ptr::null_mut();
    if request_json.is_null() {
        return VoiceStatus::ErrInvalidArg;
    }
    // Reject oversized payloads before allocating a Rust String.
    if std::ffi::CStr::from_ptr(request_json).to_bytes().len()
        > crate::music::MAX_MUSIC_REQUEST_JSON_BYTES
    {
        return VoiceStatus::ErrInvalidArg;
    }
    let json = match cstr_to_string(request_json) {
        Ok(s) => s,
        Err(st) => return st,
    };
    let params = match parse_music_request_json(&json) {
        Ok(p) => p,
        Err(e) => return map_err(e),
    };
    let tok = match cancel_token.as_ref() {
        Some(t) => t.clone(),
        None => CancelToken::new(),
    };
    match open_music_stream(params, tok) {
        Ok(handle) => {
            *out_handle = Box::into_raw(Box::new(handle));
            VoiceStatus::Ok
        }
        Err(e) => map_err(e),
    }
}

/// Open the fixed public 10 s instrumental self-check stream for music RTF benchmarking.
///
/// # Safety
/// - `cancel_token` must be null or a live pointer from `voice_cancel_token_new`.
/// - `out_handle` must be a valid writable non-null pointer.
#[no_mangle]
pub unsafe extern "C" fn bellbird_music_open_self_check(
    cancel_token: *const CancelToken,
    out_handle: *mut *mut MusicStreamHandle,
) -> VoiceStatus {
    if out_handle.is_null() {
        return VoiceStatus::ErrInvalidArg;
    }
    *out_handle = ptr::null_mut();
    let tok = match cancel_token.as_ref() {
        Some(t) => t.clone(),
        None => CancelToken::new(),
    };
    match open_music_self_check(tok) {
        Ok(handle) => {
            *out_handle = Box::into_raw(Box::new(handle));
            VoiceStatus::Ok
        }
        Err(e) => map_err(e),
    }
}

/// Pull 48 kHz stereo PCM16 LE bytes (always 4-byte frame-aligned) into `out_buf`.
///
/// # Safety
/// - `handle` must be a live pointer from `bellbird_music_open_stream` or `open_self_check`.
/// - `out_buf` must be writable for `out_buf_len` bytes.
/// - `out_meta` must be non-null and writable.
#[no_mangle]
pub unsafe extern "C" fn bellbird_music_read_pcm_into(
    handle: *mut MusicStreamHandle,
    out_buf: *mut u8,
    out_buf_len: usize,
    out_meta: *mut VoiceChunkMeta,
) -> VoiceStatus {
    let Some(stream) = handle.as_ref() else {
        return VoiceStatus::ErrInvalidArg;
    };
    if out_meta.is_null() {
        return VoiceStatus::ErrInvalidArg;
    }
    *out_meta = VoiceChunkMeta {
        bytes_written: 0,
        is_final: 0,
    };
    if out_buf.is_null()
        || out_buf_len < MUSIC_FRAME_BYTES
        || out_buf_len > isize::MAX as usize
        || out_buf_len > u32::MAX as usize
    {
        return VoiceStatus::ErrInvalidArg;
    }
    let slice = std::slice::from_raw_parts_mut(out_buf, out_buf_len);
    match stream.read_pcm_into(slice) {
        Ok(Some(meta)) => {
            *out_meta = VoiceChunkMeta {
                bytes_written: meta.bytes_written,
                is_final: u8::from(meta.is_final),
            };
            VoiceStatus::Ok
        }
        Ok(None) => {
            *out_meta = VoiceChunkMeta {
                bytes_written: 0,
                is_final: 1,
            };
            VoiceStatus::Ok
        }
        Err(e) => map_err(e),
    }
}

/// Pull the latest generation progress snapshot without blocking the worker or invoking JNI callbacks.
///
/// # Safety
/// - `handle` must be a live pointer.
/// - `out_progress` must be non-null and writable.
#[no_mangle]
pub unsafe extern "C" fn bellbird_music_get_progress(
    handle: *const MusicStreamHandle,
    out_progress: *mut BellbirdMusicProgress,
) -> VoiceStatus {
    let Some(stream) = handle.as_ref() else {
        return VoiceStatus::ErrInvalidArg;
    };
    if out_progress.is_null() {
        return VoiceStatus::ErrInvalidArg;
    }
    *out_progress = stream.progress();
    VoiceStatus::Ok
}

/// Cancel and free a music stream handle.
///
/// # Safety
/// `handle` must be null or a live pointer not accessed concurrently and not previously freed.
#[no_mangle]
pub unsafe extern "C" fn bellbird_music_stream_free(handle: *mut MusicStreamHandle) {
    if !handle.is_null() {
        drop(Box::from_raw(handle));
    }
}
