//! C-ABI style preset discovery, custom voice CRUD, and anchor WAV import/export adapters.

use std::ffi::CString;
use std::os::raw::c_char;
use std::path::Path;
use std::ptr;

use voice_contract::CancelToken;

use super::{cstr_to_string, escape_json, map_err, VoiceStatus};
use crate::{
    create_voice_from_pcm, create_voice_from_style, delete_custom_voice, export_anchor_wav,
    import_anchor_wav, list_custom_voices, list_style_presets, rename_custom_voice,
    set_voices_dir, supports_style_control, supports_voice_cloning,
};

fn format_custom_voice_json(v: &voice_models::voice_store::StoredVoiceMeta) -> String {
    format!(
        "{{\"voice_id\":\"{}\",\"display_name\":\"{}\",\"language_tag\":\"{}\",\"preview_text\":\"{}\",\"created_at_ms\":{}}}",
        escape_json(&v.voice_id),
        escape_json(&v.display_name),
        escape_json(&v.language_tag),
        escape_json(&v.preview_text),
        v.created_at_ms,
    )
}

/// Private adapter for the app bridge, outside the frozen public `voice_*` C-ABI.
/// Lists curated built-in style/pace presets as a UTF-8 JSON array.
/// Caller frees the returned pointer via [`super::voice_free_string`].
#[no_mangle]
pub extern "C" fn bellbird_list_style_presets_json() -> *mut c_char {
    let presets = list_style_presets();
    let mut json = String::from("[");
    for (idx, p) in presets.iter().enumerate() {
        if idx > 0 {
            json.push(',');
        }
        json.push_str(&format!(
            "{{\"id\":\"{}\",\"display_name\":\"{}\",\"control_prompt\":\"{}\",\"description\":\"{}\"}}",
            escape_json(p.id),
            escape_json(p.display_name),
            escape_json(p.control_prompt),
            escape_json(p.description),
        ));
    }
    json.push(']');
    match CString::new(json) {
        Ok(c) => c.into_raw(),
        Err(_) => ptr::null_mut(),
    }
}

/// Private adapter for the app bridge: returns `1` if the active model natively supports
/// semantic style/pace control prompts, `0` otherwise.
#[no_mangle]
pub extern "C" fn bellbird_supports_style_control() -> u8 {
    u8::from(supports_style_control())
}

/// Private adapter for the app bridge: configure the durable directory where custom `.bbvoice`
/// characters are persisted and loaded from.
///
/// # Safety
/// `voices_dir` must be a valid, non-null, NUL-terminated UTF-8 C string.
#[no_mangle]
pub unsafe extern "C" fn bellbird_set_voices_dir(voices_dir: *const c_char) -> VoiceStatus {
    let dir = match cstr_to_string(voices_dir) {
        Ok(s) => s,
        Err(st) => return st,
    };
    match set_voices_dir(Path::new(&dir)) {
        Ok(()) => VoiceStatus::Ok,
        Err(e) => map_err(e),
    }
}

/// Private adapter for the app bridge: returns `1` if the active model supports zero-shot
/// reference audio voice cloning (`VoxCPM2` with bundled `AudioVAE V2` encoder weights).
#[no_mangle]
pub extern "C" fn bellbird_supports_voice_cloning() -> u8 {
    u8::from(supports_voice_cloning())
}

/// Private adapter for the app bridge: list persisted custom voices as UTF-8 JSON array.
/// Caller frees via [`super::voice_free_string`].
#[no_mangle]
pub extern "C" fn bellbird_list_custom_voices_json() -> *mut c_char {
    let voices = list_custom_voices();
    let mut json = String::from("[");
    for (idx, v) in voices.iter().enumerate() {
        if idx > 0 {
            json.push(',');
        }
        json.push_str(&format_custom_voice_json(v));
    }
    json.push(']');
    match CString::new(json) {
        Ok(c) => c.into_raw(),
        Err(_) => ptr::null_mut(),
    }
}

/// Private adapter for the app bridge: enroll and persist a new character voice from mono PCM16.
/// On `VOICE_OK`, writes a newly allocated UTF-8 JSON object into `*out_voice_json` (caller frees
/// via [`super::voice_free_string`]).
///
/// # Safety
/// - `display_name` must be a valid non-null NUL-terminated UTF-8 C string.
/// - `pcm_samples` must point to at least `sample_count` readable `i16` values.
/// - `language_tag` may be null or a valid NUL-terminated UTF-8 C string.
/// - `cancel_token` may be null or a live pointer from [`super::voice_cancel_token_new`].
/// - `out_voice_json` must be a valid writable non-null pointer.
#[no_mangle]
pub unsafe extern "C" fn bellbird_create_voice_from_pcm(
    display_name: *const c_char,
    pcm_samples: *const i16,
    sample_count: usize,
    sample_rate: u32,
    language_tag: *const c_char,
    cancel_token: *const CancelToken,
    out_voice_json: *mut *mut c_char,
) -> VoiceStatus {
    if out_voice_json.is_null() {
        return VoiceStatus::ErrInvalidArg;
    }
    *out_voice_json = ptr::null_mut();
    if pcm_samples.is_null()
        || sample_count == 0
        || sample_count > (isize::MAX as usize) / std::mem::size_of::<i16>()
    {
        return VoiceStatus::ErrInvalidArg;
    }
    let name = match cstr_to_string(display_name) {
        Ok(s) => s,
        Err(st) => return st,
    };
    let lang = if language_tag.is_null() {
        None
    } else {
        match cstr_to_string(language_tag) {
            Ok(s) => Some(s),
            Err(st) => return st,
        }
    };
    let tok = match cancel_token.as_ref() {
        Some(t) => t.clone(),
        None => CancelToken::new(),
    };
    let pcm = std::slice::from_raw_parts(pcm_samples, sample_count);
    match create_voice_from_pcm(&name, pcm, sample_rate, lang.as_deref(), &tok) {
        Ok(meta) => match CString::new(format_custom_voice_json(&meta)) {
            Ok(c) => {
                *out_voice_json = c.into_raw();
                VoiceStatus::Ok
            }
            Err(_) => VoiceStatus::ErrInternal,
        },
        Err(e) => map_err(e),
    }
}

/// Private adapter for the app bridge: synthesize or freeze a text-designed character voice from
/// a semantic style control prompt and persist it as a permanent `.bbvoice` acoustic anchor.
/// On `VOICE_OK`, writes a newly allocated UTF-8 JSON object into `*out_voice_json` (caller frees
/// via [`super::voice_free_string`]).
///
/// # Safety
/// - `display_name` and `control_prompt` must be valid non-null NUL-terminated UTF-8 C strings.
/// - `language_tag` may be null or a valid NUL-terminated UTF-8 C string.
/// - `cancel_token` may be null or a live pointer from [`super::voice_cancel_token_new`].
/// - `out_voice_json` must be a valid writable non-null pointer.
#[no_mangle]
pub unsafe extern "C" fn bellbird_create_voice_from_style(
    display_name: *const c_char,
    control_prompt: *const c_char,
    language_tag: *const c_char,
    cancel_token: *const CancelToken,
    out_voice_json: *mut *mut c_char,
) -> VoiceStatus {
    if out_voice_json.is_null() {
        return VoiceStatus::ErrInvalidArg;
    }
    *out_voice_json = ptr::null_mut();
    let name = match cstr_to_string(display_name) {
        Ok(s) => s,
        Err(st) => return st,
    };
    let prompt = match cstr_to_string(control_prompt) {
        Ok(s) => s,
        Err(st) => return st,
    };
    let lang = if language_tag.is_null() {
        None
    } else {
        match cstr_to_string(language_tag) {
            Ok(s) => Some(s),
            Err(st) => return st,
        }
    };
    let tok = match cancel_token.as_ref() {
        Some(t) => t.clone(),
        None => CancelToken::new(),
    };
    match create_voice_from_style(&name, &prompt, lang.as_deref(), &tok) {
        Ok(meta) => match CString::new(format_custom_voice_json(&meta)) {
            Ok(c) => {
                *out_voice_json = c.into_raw();
                VoiceStatus::Ok
            }
            Err(_) => VoiceStatus::ErrInternal,
        },
        Err(e) => map_err(e),
    }
}

/// Private adapter for the app bridge: delete a persisted custom character voice by `voice_id`.
///
/// # Safety
/// `voice_id` must be a valid non-null NUL-terminated UTF-8 C string.
#[no_mangle]
pub unsafe extern "C" fn bellbird_delete_custom_voice(voice_id: *const c_char) -> VoiceStatus {
    let id = match cstr_to_string(voice_id) {
        Ok(s) => s,
        Err(st) => return st,
    };
    match delete_custom_voice(&id) {
        Ok(true) => VoiceStatus::Ok,
        Ok(false) => VoiceStatus::ErrUnknownVoice,
        Err(e) => map_err(e),
    }
}

/// Private adapter for the app bridge: rename a persisted custom character voice.
///
/// # Safety
/// - `voice_id` and `display_name` must be valid non-null NUL-terminated UTF-8 C strings.
/// - `out_voice_json` must be a valid writable non-null pointer.
#[no_mangle]
pub unsafe extern "C" fn bellbird_rename_custom_voice(
    voice_id: *const c_char,
    display_name: *const c_char,
    out_voice_json: *mut *mut c_char,
) -> VoiceStatus {
    if out_voice_json.is_null() {
        return VoiceStatus::ErrInvalidArg;
    }
    *out_voice_json = ptr::null_mut();
    let id = match cstr_to_string(voice_id) {
        Ok(s) => s,
        Err(st) => return st,
    };
    let name = match cstr_to_string(display_name) {
        Ok(s) => s,
        Err(st) => return st,
    };
    match rename_custom_voice(&id, &name) {
        Ok(meta) => match CString::new(format_custom_voice_json(&meta)) {
            Ok(c) => {
                *out_voice_json = c.into_raw();
                VoiceStatus::Ok
            }
            Err(_) => VoiceStatus::ErrInternal,
        },
        Err(e) => map_err(e),
    }
}

/// Private adapter for the app bridge: import an external standard WAV (`PCM16 RIFF WAVE`,
/// optional `bban` v1 chunk) as a new local custom character voice.
///
/// # Safety
/// - `wav_bytes` must point to at least `wav_len` readable bytes.
/// - `display_name` may be null or a valid NUL-terminated UTF-8 C string.
/// - `cancel_token` may be null or a live pointer from [`super::voice_cancel_token_new`].
/// - `out_voice_json` must be a valid writable non-null pointer.
#[no_mangle]
pub unsafe extern "C" fn bellbird_import_anchor_wav(
    wav_bytes: *const u8,
    wav_len: usize,
    display_name: *const c_char,
    cancel_token: *const CancelToken,
    out_voice_json: *mut *mut c_char,
) -> VoiceStatus {
    if out_voice_json.is_null() {
        return VoiceStatus::ErrInvalidArg;
    }
    *out_voice_json = ptr::null_mut();
    if wav_bytes.is_null()
        || wav_len == 0
        || wav_len > voice_models::voice_store::MAX_ANCHOR_WAV_BYTES
    {
        return VoiceStatus::ErrInvalidArg;
    }
    let name_override = if display_name.is_null() {
        None
    } else {
        match cstr_to_string(display_name) {
            Ok(s) => Some(s),
            Err(st) => return st,
        }
    };
    let tok = match cancel_token.as_ref() {
        Some(t) => t.clone(),
        None => CancelToken::new(),
    };
    let bytes = std::slice::from_raw_parts(wav_bytes, wav_len);
    match import_anchor_wav(bytes, name_override.as_deref(), &tok) {
        Ok(meta) => match CString::new(format_custom_voice_json(&meta)) {
            Ok(c) => {
                *out_voice_json = c.into_raw();
                VoiceStatus::Ok
            }
            Err(_) => VoiceStatus::ErrInternal,
        },
        Err(e) => map_err(e),
    }
}

/// Private adapter for the app bridge: export a persisted custom voice as a sanitized, shareable
/// standard WAV + `bban` v1 byte buffer into caller-provided `out_buf[..out_cap]`.
///
/// # Safety
/// - `voice_id` must be a valid non-null NUL-terminated UTF-8 C string.
/// - `out_buf` must point to at least `out_cap` writable bytes.
/// - `out_len` must be a valid writable non-null pointer.
#[no_mangle]
pub unsafe extern "C" fn bellbird_export_anchor_wav(
    voice_id: *const c_char,
    include_transcript: u8,
    out_buf: *mut u8,
    out_cap: usize,
    out_len: *mut usize,
) -> VoiceStatus {
    if out_len.is_null() {
        return VoiceStatus::ErrInvalidArg;
    }
    *out_len = 0;
    if out_buf.is_null() || out_cap == 0 {
        return VoiceStatus::ErrInvalidArg;
    }
    let id = match cstr_to_string(voice_id) {
        Ok(s) => s,
        Err(st) => return st,
    };
    match export_anchor_wav(&id, include_transcript != 0) {
        Ok(bytes) => {
            *out_len = bytes.len();
            if bytes.len() > out_cap {
                return VoiceStatus::ErrInvalidArg;
            }
            ptr::copy_nonoverlapping(bytes.as_ptr(), out_buf, bytes.len());
            VoiceStatus::Ok
        }
        Err(e) => map_err(e),
    }
}
