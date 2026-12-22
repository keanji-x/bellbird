//! C-ABI style preset discovery, custom voice CRUD, and anchor WAV import/export adapters.

use std::ffi::CString;
use std::os::raw::c_char;
use std::path::Path;
use std::ptr;

use serde::Serialize;
use voice_contract::CancelToken;
use voice_models::style::StylePreset;
use voice_models::voice_store::StoredVoiceMeta;

use super::{
    cstr_to_string, map_err, serialize_into_out_json, serialize_to_c_json, VoiceStatus,
};
use crate::{
    create_voice_from_pcm, create_voice_from_style, delete_custom_voice, export_anchor_wav,
    import_anchor_wav, list_custom_voices, list_style_presets, list_supported_languages,
    rename_custom_voice, set_voices_dir, supports_style_control, supports_voice_cloning,
};

#[derive(Serialize)]
struct CustomVoiceJson<'a> {
    voice_id: &'a str,
    display_name: &'a str,
    language_tag: &'a str,
    preview_text: &'a str,
    created_at_ms: u64,
}

impl<'a> From<&'a StoredVoiceMeta> for CustomVoiceJson<'a> {
    fn from(v: &'a StoredVoiceMeta) -> Self {
        Self {
            voice_id: &v.voice_id,
            display_name: &v.display_name,
            language_tag: &v.language_tag,
            preview_text: &v.preview_text,
            created_at_ms: v.created_at_ms,
        }
    }
}

#[derive(Serialize)]
struct StylePresetJson<'a> {
    id: &'a str,
    display_name: &'a str,
    control_prompt: &'a str,
    description: &'a str,
}

impl<'a> From<&'a StylePreset> for StylePresetJson<'a> {
    fn from(p: &'a StylePreset) -> Self {
        Self {
            id: p.id,
            display_name: p.display_name,
            control_prompt: p.control_prompt,
            description: p.description,
        }
    }
}

/// Private adapter for the app bridge: returns the active model's declared canonical BCP-47
/// primary language codes as a UTF-8 JSON array (falls back to `["zh","en"]` when uninitialized).
/// Caller frees the returned pointer via [`super::voice_free_string`].
#[no_mangle]
pub extern "C" fn bellbird_list_supported_languages_json() -> *mut c_char {
    serialize_to_c_json(&list_supported_languages()).map_or(ptr::null_mut(), CString::into_raw)
}

/// Private adapter for the app bridge, outside the frozen public `voice_*` C-ABI.
/// Lists curated built-in style/pace presets as a UTF-8 JSON array.
/// Caller frees the returned pointer via [`super::voice_free_string`].
#[no_mangle]
pub extern "C" fn bellbird_list_style_presets_json() -> *mut c_char {
    let payload: Vec<StylePresetJson<'_>> =
        list_style_presets().iter().map(StylePresetJson::from).collect();
    serialize_to_c_json(&payload).map_or(ptr::null_mut(), CString::into_raw)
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
    let payload: Vec<CustomVoiceJson<'_>> = voices.iter().map(CustomVoiceJson::from).collect();
    serialize_to_c_json(&payload).map_or(ptr::null_mut(), CString::into_raw)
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
        Ok(meta) => serialize_into_out_json(&CustomVoiceJson::from(&meta), out_voice_json),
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
        Ok(meta) => serialize_into_out_json(&CustomVoiceJson::from(&meta), out_voice_json),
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
        Ok(meta) => serialize_into_out_json(&CustomVoiceJson::from(&meta), out_voice_json),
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
        Ok(meta) => serialize_into_out_json(&CustomVoiceJson::from(&meta), out_voice_json),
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
