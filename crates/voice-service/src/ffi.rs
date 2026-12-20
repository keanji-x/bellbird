//! Clean C-ABI (`extern "C"`) matching `crates/voice-contract/include/voice_engine.h`.
//! Used by Android Kotlin JNI (`DirectByteBuffer`), Flutter FFI, and future iOS Swift.

use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_float};
use std::path::Path;
use std::ptr;

use voice_contract::{
    CancelToken, ModelSource, ProsodyControlIntent, ProsodyIntensity, ProsodyMode,
    ProsodyModelSummary, SynthesisRequest, TtsError, VoiceInfo,
};
use voice_hal::DeviceProfile;

use crate::prosody::{global_prosody, inspect_model_file, validate_model_file_streaming};
use crate::{
    batch_read_pcm_into, cancel, create_voice_from_pcm, create_voice_from_style,
    delete_custom_voice, export_anchor_wav, import_anchor_wav, init_engine, is_htp_active,
    list_custom_voices, list_style_presets, list_voices, notify_thermal_status, read_pcm_into,
    rename_custom_voice, set_voices_dir, supports_batch4, supports_style_control,
    supports_voice_cloning, synthesize_batch_stream, synthesize_stream_with_intent,
    synthesize_voice_design_preview, BatchStreamHandle, StreamHandle, MAX_BATCH_SENTENCES,
    MAX_BATCH_TOTAL_BYTES,
};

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

fn map_err(err: TtsError) -> VoiceStatus {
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

unsafe fn cstr_to_string(ptr: *const c_char) -> Result<String, VoiceStatus> {
    if ptr.is_null() {
        return Err(VoiceStatus::ErrInvalidArg);
    }
    CStr::from_ptr(ptr)
        .to_str()
        .map(|s| s.to_owned())
        .map_err(|_| VoiceStatus::ErrInvalidArg)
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
        Err(e) => map_err(e),
    }
}

#[no_mangle]
pub extern "C" fn bellbird_output_sample_rate() -> u32 {
    crate::current_engine().map_or(0, |e| e.pipeline.output_sample_rate())
}

fn escape_json(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

fn format_voice_info_json(v: &VoiceInfo) -> String {
    format!(
        "{{\"voice_id\":\"{}\",\"display_name\":\"{}\",\"language_tag\":\"{}\",\"preview_text\":\"{}\"}}",
        escape_json(&v.voice_id),
        escape_json(&v.display_name),
        escape_json(&v.language_tag),
        escape_json(&v.preview_text),
    )
}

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

#[no_mangle]
pub extern "C" fn voice_list_voices_json() -> *mut c_char {
    let voices = list_voices();
    let mut json = String::from("[");
    for (idx, v) in voices.iter().enumerate() {
        if idx > 0 {
            json.push(',');
        }
        json.push_str(&format_voice_info_json(v));
    }
    json.push(']');
    match CString::new(json) {
        Ok(c) => c.into_raw(),
        Err(_) => ptr::null_mut(),
    }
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
pub extern "C" fn voice_cancel_token_new() -> *mut CancelToken {
    Box::into_raw(Box::new(CancelToken::new()))
}

/// Signal cancellation on a live [`CancelToken`].
///
/// # Safety
/// `token` must be either null or a valid pointer returned by [`voice_cancel_token_new`]
/// that has not yet been freed via [`voice_cancel_token_free`].
#[no_mangle]
pub unsafe extern "C" fn voice_cancel(token: *const CancelToken) {
    if let Some(tok) = token.as_ref() {
        cancel(tok);
    }
}

/// Free a [`CancelToken`] previously returned by [`voice_cancel_token_new`].
///
/// # Safety
/// `token` must be either null or a live pointer returned by `voice_cancel_token_new`
/// that is no longer accessed concurrently and has not yet been freed.
#[no_mangle]
pub unsafe extern "C" fn voice_cancel_token_free(token: *mut CancelToken) {
    if !token.is_null() {
        drop(Box::from_raw(token));
    }
}

unsafe fn synthesize_stream_intent_ffi(
    text: *const c_char,
    voice_id: *const c_char,
    speech_rate: c_float,
    intent_mode: u8,
    control_prompt: *const c_char,
    cancel_token: *const CancelToken,
    out_handle: *mut *mut StreamHandle,
) -> VoiceStatus {
    if out_handle.is_null() {
        return VoiceStatus::ErrInvalidArg;
    }
    *out_handle = ptr::null_mut();
    let text = match cstr_to_string(text) {
        Ok(s) => s,
        Err(st) => return st,
    };
    let voice_id = match cstr_to_string(voice_id) {
        Ok(s) => s,
        Err(st) => return st,
    };
    let control_prompt = if control_prompt.is_null() {
        None
    } else {
        match cstr_to_string(control_prompt) {
            Ok(s) if s.is_empty() => None,
            Ok(s) => Some(s),
            Err(st) => return st,
        }
    };
    let tok = match cancel_token.as_ref() {
        Some(t) => t.clone(),
        None => CancelToken::new(),
    };
    let req = SynthesisRequest {
        text,
        voice_id,
        speech_rate,
    };
    let res = match intent_mode {
        0 => synthesize_stream_with_intent(
            req,
            ProsodyControlIntent::ManualOverride(control_prompt),
            tok,
        ),
        1 => synthesize_stream_with_intent(
            req,
            ProsodyControlIntent::FollowSettings {
                fallback_control: control_prompt,
            },
            tok,
        ),
        2 => {
            if let Some(clean_ctrl) = control_prompt
                .as_deref()
                .and_then(voice_models::style::sanitize_control_prompt)
            {
                synthesize_voice_design_preview(req, clean_ctrl, tok)
            } else {
                synthesize_stream_with_intent(req, ProsodyControlIntent::ManualOverride(None), tok)
            }
        }
        _ => return VoiceStatus::ErrInvalidArg,
    };
    match res {
        Ok(handle) => {
            *out_handle = Box::into_raw(Box::new(handle));
            VoiceStatus::Ok
        }
        Err(e) => map_err(e),
    }
}

unsafe fn synthesize_stream_ffi(
    text: *const c_char,
    voice_id: *const c_char,
    speech_rate: c_float,
    control_prompt: *const c_char,
    cancel_token: *const CancelToken,
    out_handle: *mut *mut StreamHandle,
) -> VoiceStatus {
    synthesize_stream_intent_ffi(
        text,
        voice_id,
        speech_rate,
        0,
        control_prompt,
        cancel_token,
        out_handle,
    )
}

/// Start a pull-based PCM16 synthesis stream for `text` using `voice_id` and `speech_rate`.
///
/// # Safety
/// - `text` and `voice_id` must be valid, non-null, NUL-terminated UTF-8 C strings.
/// - `cancel_token` must be either null or a live pointer from [`voice_cancel_token_new`].
/// - `out_handle` must be a valid, writable, non-null pointer to `*mut StreamHandle`.
#[no_mangle]
pub unsafe extern "C" fn voice_synthesize_stream(
    text: *const c_char,
    voice_id: *const c_char,
    speech_rate: c_float,
    cancel_token: *const CancelToken,
    out_handle: *mut *mut StreamHandle,
) -> VoiceStatus {
    synthesize_stream_ffi(
        text,
        voice_id,
        speech_rate,
        ptr::null(),
        cancel_token,
        out_handle,
    )
}

/// Private adapter for the app bridge, outside the frozen public `voice_*` C-ABI.
/// Lists curated built-in style/pace presets as a UTF-8 JSON array.
/// Caller frees the returned pointer via [`voice_free_string`].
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

/// Private FFI chunk metadata for batched multi-sentence pull streams.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct BellbirdBatchChunkMeta {
    pub bytes_written: u32,
    pub sentence_index: u32,
    pub sentence_done: u8,
    pub is_final: u8,
}

/// Private adapter for the app bridge: open a pull-based multi-sentence `Batch=4` synthesis stream.
///
/// # Safety
/// - `sentences` must point to `sentence_count` valid non-null NUL-terminated UTF-8 C strings.
/// - `voice_id` must be a valid non-null NUL-terminated UTF-8 C string.
/// - `control_prompt` must be null or a valid NUL-terminated UTF-8 C string.
/// - `cancel_token` must be null or a live pointer from [`voice_cancel_token_new`].
/// - `out_handle` must be a valid, writable, non-null pointer to `*mut BatchStreamHandle`.
#[no_mangle]
pub unsafe extern "C" fn bellbird_synthesize_batch_stream(
    sentences: *const *const c_char,
    sentence_count: usize,
    voice_id: *const c_char,
    speech_rate: c_float,
    control_prompt: *const c_char,
    cancel_token: *const CancelToken,
    out_handle: *mut *mut BatchStreamHandle,
) -> VoiceStatus {
    if out_handle.is_null() {
        return VoiceStatus::ErrInvalidArg;
    }
    *out_handle = ptr::null_mut();
    if sentence_count == 0 || sentence_count > MAX_BATCH_SENTENCES || sentences.is_null() {
        return VoiceStatus::ErrInvalidArg;
    }
    if !speech_rate.is_finite() {
        return VoiceStatus::ErrInvalidArg;
    }
    let ptr_slice = std::slice::from_raw_parts(sentences, sentence_count);
    let mut sentence_vec = Vec::with_capacity(sentence_count);
    let mut total_bytes = 0usize;
    for &p in ptr_slice {
        match cstr_to_string(p) {
            Ok(s) => {
                total_bytes = total_bytes.saturating_add(s.len());
                if total_bytes > MAX_BATCH_TOTAL_BYTES {
                    return VoiceStatus::ErrInvalidArg;
                }
                sentence_vec.push(s);
            }
            Err(st) => return st,
        }
    }
    let voice_id = match cstr_to_string(voice_id) {
        Ok(s) => s,
        Err(st) => return st,
    };
    let control_prompt = if control_prompt.is_null() {
        None
    } else {
        match cstr_to_string(control_prompt) {
            Ok(s) => Some(s),
            Err(st) => return st,
        }
    };
    let tok = match cancel_token.as_ref() {
        Some(t) => t.clone(),
        None => CancelToken::new(),
    };
    match synthesize_batch_stream(sentence_vec, voice_id, speech_rate, control_prompt, tok) {
        Ok(handle) => {
            *out_handle = Box::into_raw(Box::new(handle));
            VoiceStatus::Ok
        }
        Err(e) => map_err(e),
    }
}

/// Private Android bridge. The same reader owns feedback, PCM and alignment.
///
/// # Safety
/// A non-null handle must be live and exclusively owned for the duration of this call.
#[no_mangle]
pub unsafe extern "C" fn bellbird_batch_report_runway(handle: *mut BatchStreamHandle, seconds: f64) {
    if let Some(stream) = handle.as_mut() {
        stream.inner.report_runway(seconds);
    }
}

/// Pull the next sentence-scoped PCM16 chunk from `handle` into caller-owned `out_buf`.
///
/// # Safety
/// - `handle` must be a live, exclusively accessed pointer returned by [`bellbird_synthesize_batch_stream`].
/// - `out_buf` must be writable for at least `out_buf_len` bytes.
/// - `out_meta` must be a valid, writable, non-null pointer to [`BellbirdBatchChunkMeta`].
#[no_mangle]
pub unsafe extern "C" fn bellbird_batch_read_pcm_into(
    handle: *mut BatchStreamHandle,
    out_buf: *mut u8,
    out_buf_len: usize,
    out_meta: *mut BellbirdBatchChunkMeta,
) -> VoiceStatus {
    let Some(stream) = handle.as_mut() else {
        return VoiceStatus::ErrInvalidArg;
    };
    if out_meta.is_null() {
        return VoiceStatus::ErrInvalidArg;
    }
    *out_meta = BellbirdBatchChunkMeta::default();
    if out_buf.is_null()
        || out_buf_len < 2
        || out_buf_len > isize::MAX as usize
        || out_buf_len > u32::MAX as usize
    {
        return VoiceStatus::ErrInvalidArg;
    }
    let slice = std::slice::from_raw_parts_mut(out_buf, out_buf_len);
    match batch_read_pcm_into(stream, slice) {
        Ok(Some(meta)) => {
            *out_meta = BellbirdBatchChunkMeta {
                bytes_written: meta.bytes_written,
                sentence_index: meta.sentence_index,
                sentence_done: u8::from(meta.sentence_done),
                is_final: u8::from(meta.is_final),
            };
            VoiceStatus::Ok
        }
        Ok(None) => {
            *out_meta = BellbirdBatchChunkMeta {
                bytes_written: 0,
                sentence_index: 0,
                sentence_done: 0,
                is_final: 1,
            };
            VoiceStatus::Ok
        }
        Err(e) => map_err(e),
    }
}

/// Free a [`BatchStreamHandle`] returned by [`bellbird_synthesize_batch_stream`].
///
/// # Safety
/// `handle` must be either null or a live pointer not concurrently accessed and not yet freed.
#[no_mangle]
pub unsafe extern "C" fn bellbird_batch_stream_free(handle: *mut BatchStreamHandle) {
    if !handle.is_null() {
        drop(Box::from_raw(handle));
    }
}

/// Private adapter for the app bridge: open a pull-based synthesis stream with an optional
/// UTF-8 `control_prompt` (nullable or empty for neutral delivery).
///
/// # Safety
/// - `text` and `voice_id` must be valid, non-null, NUL-terminated UTF-8 C strings.
/// - `control_prompt` must be either null or a valid NUL-terminated UTF-8 C string.
/// - `cancel_token` must be either null or a live pointer from [`voice_cancel_token_new`].
/// - `out_handle` must be a valid, writable, non-null pointer to `*mut StreamHandle`.
#[no_mangle]
pub unsafe extern "C" fn bellbird_synthesize_stream_with_control(
    text: *const c_char,
    voice_id: *const c_char,
    speech_rate: c_float,
    control_prompt: *const c_char,
    cancel_token: *const CancelToken,
    out_handle: *mut *mut StreamHandle,
) -> VoiceStatus {
    synthesize_stream_ffi(
        text,
        voice_id,
        speech_rate,
        control_prompt,
        cancel_token,
        out_handle,
    )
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
/// Caller frees via [`voice_free_string`].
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
/// via [`voice_free_string`]).
///
/// # Safety
/// - `display_name` must be a valid non-null NUL-terminated UTF-8 C string.
/// - `pcm_samples` must point to at least `sample_count` readable `i16` values.
/// - `language_tag` may be null or a valid NUL-terminated UTF-8 C string.
/// - `cancel_token` may be null or a live pointer from [`voice_cancel_token_new`].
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
/// via [`voice_free_string`]).
///
/// # Safety
/// - `display_name` and `control_prompt` must be valid non-null NUL-terminated UTF-8 C strings.
/// - `language_tag` may be null or a valid NUL-terminated UTF-8 C string.
/// - `cancel_token` may be null or a live pointer from [`voice_cancel_token_new`].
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
/// - `cancel_token` may be null or a live pointer from [`voice_cancel_token_new`].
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

/// Private adapter for the app bridge, outside the public voice_* API.
///
/// # Safety
/// A non-null handle must be live and exclusively owned by the calling thread.
#[no_mangle]
pub unsafe extern "C" fn bellbird_stream_enable_audiobook(
    handle: *mut StreamHandle,
) -> VoiceStatus {
    let Some(stream) = handle.as_mut() else {
        return VoiceStatus::ErrInvalidArg;
    };
    let config = voice_runtime::buffering::Buffering::audiobook();
    match stream.inner.configure_buffering(config) {
        Ok(()) => VoiceStatus::Ok,
        Err(e) => map_err(e),
    }
}

/// Enable the optional single-reader tap before the first read. The raw string
/// includes any prefix trimmed by the caller. No borrowed data is retained.
///
/// # Safety
/// A non-null handle must be live and exclusively accessed. Non-null text must
/// point to a NUL-terminated UTF-8 buffer valid for this call.
#[no_mangle]
pub unsafe extern "C" fn bellbird_stream_enable_alignment(
    handle: *mut StreamHandle,
    raw_text_utf8: *const c_char,
    leading_trim_utf16: u32,
    mode: u8,
) -> VoiceStatus {
    if handle.is_null() || !handle.is_aligned() {
        return VoiceStatus::ErrInvalidArg;
    }
    (*handle).alignment.enable(1, mode, false, |_| {
        if raw_text_utf8.is_null() {
            return None;
        }
        Some((
            CStr::from_ptr(raw_text_utf8).to_str().ok()?,
            leading_trim_utf16,
        ))
    });
    VoiceStatus::Ok
}

/// Enable up to four independent item taps. Invalid metadata silently falls
/// back to pause-only without changing synthesis.
///
/// # Safety
/// The non-null handle must be live and exclusively accessed. Each non-null
/// array must contain count readable entries, with NUL-terminated strings.
#[no_mangle]
pub unsafe extern "C" fn bellbird_batch_stream_enable_alignment(
    handle: *mut BatchStreamHandle,
    raw_texts_utf8: *const *const c_char,
    leading_trims_utf16: *const u32,
    count: usize,
    mode: u8,
) -> VoiceStatus {
    if handle.is_null() || !handle.is_aligned() {
        return VoiceStatus::ErrInvalidArg;
    }
    (*handle).alignment.enable(count, mode, true, |i| {
        // enable checks the actual owner count and the batch size bound first.
        if raw_texts_utf8.is_null()
            || !raw_texts_utf8.is_aligned()
            || leading_trims_utf16.is_null()
            || !leading_trims_utf16.is_aligned()
        {
            return None;
        }
        let text = *raw_texts_utf8.add(i);
        if text.is_null() {
            return None;
        }
        Some((
            CStr::from_ptr(text).to_str().ok()?,
            *leading_trims_utf16.add(i),
        ))
    });
    VoiceStatus::Ok
}

unsafe fn take_alignment(
    alignment: &mut crate::ReaderAlignment,
    index: usize,
    out: *mut i32,
    cap: usize,
) -> i32 {
    if out.is_null() || !out.is_aligned() || !(3..=voice_align::MAX_TOKEN_INTS).contains(&cap) {
        return 0;
    }
    let tokens = alignment.take(index);
    if tokens.len() > cap / 3 {
        return 0;
    }
    for (i, token) in tokens.iter().enumerate() {
        ptr::copy_nonoverlapping(token.packed().as_ptr(), out.add(i * 3), 3);
    }
    (tokens.len() * 3) as i32
}

/// Take packed triples once after the final read, before freeing the stream.
/// Both capacity and return value are counts of i32, not bytes.
///
/// # Safety
/// A non-null handle must be live and exclusively accessed. A non-null output
/// buffer must be writable for cap i32 values and must not alias the handle.
#[no_mangle]
pub unsafe extern "C" fn bellbird_stream_take_alignment_tokens(
    handle: *mut StreamHandle,
    out: *mut i32,
    cap: usize,
) -> i32 {
    if handle.is_null() || !handle.is_aligned() {
        return 0;
    }
    take_alignment(&mut (*handle).alignment, 0, out, cap)
}

/// Take one owner's packed triples once, after its sentence_done read.
///
/// # Safety
/// A non-null handle must be live and exclusively accessed. A non-null output
/// buffer must be writable for cap i32 values and must not alias the handle.
#[no_mangle]
pub unsafe extern "C" fn bellbird_batch_stream_take_alignment_tokens(
    handle: *mut BatchStreamHandle,
    local_idx: u32,
    out: *mut i32,
    cap: usize,
) -> i32 {
    if handle.is_null() || !handle.is_aligned() {
        return 0;
    }
    take_alignment(&mut (*handle).alignment, local_idx as usize, out, cap)
}

/// Pull the next PCM16 chunk from `handle` into caller-owned `out_buf`.
///
/// # Safety
/// - `handle` must be a live, exclusively accessed pointer returned by [`voice_synthesize_stream`].
/// - `out_buf` must be writable for at least `out_buf_len` bytes.
/// - `out_meta` must be a valid, writable, non-null pointer to [`VoiceChunkMeta`].
#[no_mangle]
pub unsafe extern "C" fn voice_read_pcm_into(
    handle: *mut StreamHandle,
    out_buf: *mut u8,
    out_buf_len: usize,
    out_meta: *mut VoiceChunkMeta,
) -> VoiceStatus {
    let Some(stream) = handle.as_mut() else {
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
        || out_buf_len < 2
        || out_buf_len > isize::MAX as usize
        || out_buf_len > u32::MAX as usize
    {
        return VoiceStatus::ErrInvalidArg;
    }
    let slice = std::slice::from_raw_parts_mut(out_buf, out_buf_len);
    match read_pcm_into(stream, slice) {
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

/// Close and free a [`StreamHandle`] previously returned by [`voice_synthesize_stream`].
///
/// # Safety
/// `handle` must be either null or a live pointer returned by `voice_synthesize_stream`
/// that is no longer accessed concurrently and has not yet been freed.
#[no_mangle]
pub unsafe extern "C" fn voice_stream_free(handle: *mut StreamHandle) {
    if !handle.is_null() {
        drop(Box::from_raw(handle));
    }
}

#[no_mangle]
pub extern "C" fn voice_notify_thermal_status(level: u8) {
    notify_thermal_status(level);
}

fn format_prosody_summary_json(m: &ProsodyModelSummary, fp_hex: Option<&str>) -> String {
    let fp_part = match fp_hex {
        Some(h) => format!(",\"fingerprint\":\"{}\"", escape_json(h)),
        None => String::new(),
    };
    format!(
        "{{\"model_id\":\"{}\",\"display_name\":\"{}\",\"backbone\":\"{}\",\"quant\":\"{}\",\"schema_version\":{},\"file_size_bytes\":{},\"label_count\":{}{}}}",
        escape_json(&m.model_id),
        escape_json(&m.display_name),
        escape_json(&m.backbone),
        escape_json(&m.quant),
        m.schema_version,
        m.file_size_bytes,
        m.label_count,
        fp_part
    )
}

/// Private adapter: synthesize stream with explicit intent (`0=ManualOverride`,
/// `1=FollowSettings`, `2=VoiceDesignPreview`). Any other `intent_mode` returns
/// [`VoiceStatus::ErrInvalidArg`]. Preserves the frozen 6-API `voice_*` contract.
///
/// # Safety
/// Pointer invariants match [`bellbird_synthesize_stream_with_control`].
#[no_mangle]
pub unsafe extern "C" fn bellbird_synthesize_stream_with_intent(
    text: *const c_char,
    voice_id: *const c_char,
    speech_rate: c_float,
    intent_mode: u8,
    control_prompt: *const c_char,
    cancel_token: *const CancelToken,
    out_handle: *mut *mut StreamHandle,
) -> VoiceStatus {
    synthesize_stream_intent_ffi(
        text,
        voice_id,
        speech_rate,
        intent_mode,
        control_prompt,
        cancel_token,
        out_handle,
    )
}

/// Private adapter: configure optional System 1 prosody mode (`0=Off, 1=RulesOnly, 2=AutoModel`)
/// and expressiveness intensity (`0=Subtle, 1=Standard, 2=Dramatic`).
#[no_mangle]
pub extern "C" fn bellbird_prosody_set_config(mode: u8, intensity: u8) -> VoiceStatus {
    global_prosody().set_config(ProsodyMode::from(mode), ProsodyIntensity::from(intensity));
    VoiceStatus::Ok
}

/// Private adapter: load or hot-swap a `prosody_lm` `.qtts` model from a filesystem path.
///
/// # Safety
/// `model_path` must be a valid NUL-terminated UTF-8 C string.
#[no_mangle]
pub unsafe extern "C" fn bellbird_prosody_load_path(model_path: *const c_char) -> VoiceStatus {
    let path = match cstr_to_string(model_path) {
        Ok(s) if !s.is_empty() => s,
        _ => return VoiceStatus::ErrInvalidArg,
    };
    let device = crate::device_profile().unwrap_or_else(|_| DeviceProfile::probe());
    match global_prosody().load_from_source(ModelSource::FilePath(path.clone()), Some(path), device)
    {
        Ok(_) => VoiceStatus::Ok,
        Err(e) => map_err(e),
    }
}

/// Private adapter: load or hot-swap a `prosody_lm` `.qtts` model from an open file descriptor.
///
/// # Safety
/// `fd` must be a valid open descriptor with `[offset..offset+len]` readable. `label` may be null.
#[no_mangle]
pub unsafe extern "C" fn bellbird_prosody_load_fd(
    fd: i32,
    offset: u64,
    len: u64,
    label: *const c_char,
) -> VoiceStatus {
    let lbl = if label.is_null() {
        None
    } else {
        cstr_to_string(label).ok().filter(|s| !s.is_empty())
    };
    let device = crate::device_profile().unwrap_or_else(|_| DeviceProfile::probe());
    match global_prosody().load_from_source(
        ModelSource::MemoryMappedFd { fd, offset, len },
        lbl,
        device,
    ) {
        Ok(_) => VoiceStatus::Ok,
        Err(e) => map_err(e),
    }
}

/// Private adapter: unload any resident System 1 prosody model and release its mappings & buffers.
#[no_mangle]
pub extern "C" fn bellbird_prosody_unload() -> VoiceStatus {
    global_prosody().unload();
    VoiceStatus::Ok
}

/// Private adapter: return current System 1 prosody lifecycle state, active model metadata,
/// and aggregate telemetry counters (never contains book text). Free with [`voice_free_string`].
#[no_mangle]
pub extern "C" fn bellbird_prosody_status_json() -> *mut c_char {
    let st = global_prosody().status();
    let model_json = match st.model.as_ref() {
        Some(m) => format_prosody_summary_json(m, None),
        None => "null".to_owned(),
    };
    let path_json = match st.active_path.as_deref() {
        Some(p) => format!("\"{}\"", escape_json(p)),
        None => "null".to_owned(),
    };
    let err_json = match st.last_error.as_deref() {
        Some(e) => format!("\"{}\"", escape_json(e)),
        None => "null".to_owned(),
    };
    let json = format!(
        "{{\"mode\":{},\"intensity\":{},\"state\":\"{}\",\"epoch\":{},\"active_path\":{},\"model\":{},\"last_error\":{},\"auto_hits\":{},\"rules_hits\":{},\"fallbacks\":{},\"timeouts\":{}}}",
        st.mode as u8,
        st.intensity as u8,
        st.state.as_str(),
        st.epoch,
        path_json,
        model_json,
        err_json,
        st.auto_hits,
        st.rules_hits,
        st.fallbacks,
        st.timeouts
    );
    match CString::new(json) {
        Ok(c) => c.into_raw(),
        Err(_) => ptr::null_mut(),
    }
}

/// Private adapter: header-only zero-mmap inspection of a candidate `prosody_lm` `.qtts` file.
/// Returns JSON `{"ok":true,"model":{...}}` or `{"ok":false,"error":"..."}`.
///
/// # Safety
/// `model_path` must be a valid NUL-terminated UTF-8 C string.
#[no_mangle]
pub unsafe extern "C" fn bellbird_prosody_inspect_json(model_path: *const c_char) -> *mut c_char {
    let json = match cstr_to_string(model_path) {
        Ok(path) if !path.is_empty() => match inspect_model_file(Path::new(&path)) {
            Ok(m) => format!("{{\"ok\":true,\"model\":{}}}", format_prosody_summary_json(&m, None)),
            Err(e) => format!("{{\"ok\":false,\"error\":\"{}\"}}", escape_json(&e.to_string())),
        },
        _ => "{\"ok\":false,\"error\":\"invalid path\"}".to_owned(),
    };
    match CString::new(json) {
        Ok(c) => c.into_raw(),
        Err(_) => ptr::null_mut(),
    }
}

/// Private adapter: full streaming SHA-256 + schema validation for imported `.qtts` files
/// (bounded 256 KiB buffers, zero `mmap`). Returns JSON with `fingerprint` hex on success.
///
/// # Safety
/// `model_path` must be a valid NUL-terminated UTF-8 C string.
#[no_mangle]
pub unsafe extern "C" fn bellbird_prosody_validate_file_json(
    model_path: *const c_char,
) -> *mut c_char {
    let json = match cstr_to_string(model_path) {
        Ok(path) if !path.is_empty() => match validate_model_file_streaming(Path::new(&path)) {
            Ok((m, fp)) => {
                let mut hex = String::with_capacity(32);
                for b in fp {
                    hex.push_str(&format!("{b:02x}"));
                }
                format!(
                    "{{\"ok\":true,\"model\":{}}}",
                    format_prosody_summary_json(&m, Some(&hex))
                )
            }
            Err(e) => format!("{{\"ok\":false,\"error\":\"{}\"}}", escape_json(&e.to_string())),
        },
        _ => "{\"ok\":false,\"error\":\"invalid path\"}".to_owned(),
    };
    match CString::new(json) {
        Ok(c) => c.into_raw(),
        Err(_) => ptr::null_mut(),
    }
}

/// The only input source for the public WAV. No user text, style, voice or settings.
#[no_mangle]
pub extern "C" fn bellbird_open_self_check() -> *mut StreamHandle {
    let Ok(engine) = crate::current_engine() else {
        return ptr::null_mut();
    };
    let Ok(lease) = crate::runtime().acquire_npu_lease(engine.handle) else {
        return ptr::null_mut();
    };
    let thermal = crate::ThermalLevel::from(engine.thermal.load(std::sync::atomic::Ordering::Acquire));
    let Ok(inner) = engine.pipeline.public_self_check(thermal) else {
        return ptr::null_mut();
    };
    Box::into_raw(Box::new(StreamHandle {
        inner,
        alignment: Default::default(),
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn observation_bounds_and_inventory() {
        let mut out = [0.; 1024];
        unsafe {
            assert_eq!(bellbird_observation(ptr::null(), ptr::null_mut(), 0), 0);
            assert_eq!(bellbird_observation(ptr::null(), out.as_mut_ptr(), 2), 0);
            let len = bellbird_observation(ptr::null(), out.as_mut_ptr(), out.len());
            assert_eq!(out[0], 2.);
            assert_eq!(len, (out[1] + out[2] * out[3]) as usize);
            #[cfg(unix)]
            assert_eq!(bellbird_install_breadcrumb(-1), -1);
        }
    }

    #[test]
    fn audiobook_adapter_checks_handle_and_propagates_stream_rejection() {
        struct Started;
        impl voice_runtime::stream::PcmStream for Started {
            fn configure_buffering(
                &mut self,
                _: voice_runtime::buffering::Buffering,
            ) -> Result<(), TtsError> {
                Err(TtsError::InvalidArgument("already reading".into()))
            }
            fn read_pcm_into(
                &mut self,
                _: &mut [u8],
            ) -> Result<Option<voice_contract::ChunkMeta>, TtsError> {
                unreachable!()
            }
        }
        let mut stream = StreamHandle {
            inner: Box::new(Started),
            alignment: Default::default(),
            _lease: None,
        };
        unsafe {
            for handle in [ptr::null_mut(), &mut stream as *mut _] {
                assert_eq!(
                    bellbird_stream_enable_audiobook(handle),
                    VoiceStatus::ErrInvalidArg
                );
            }
        }
    }

    #[test]
    fn rejects_nulls_and_bad_fd() {
        unsafe {
            assert_eq!(
                voice_init_from_path(ptr::null(), ptr::null()),
                VoiceStatus::ErrInvalidArg
            );
            assert_eq!(
                voice_init_from_fd(-1, 0, 1, c".".as_ptr()),
                VoiceStatus::ErrInvalidArg
            );
            assert_eq!(
                voice_synthesize_stream(
                    ptr::null(),
                    ptr::null(),
                    1.0,
                    ptr::null(),
                    ptr::null_mut()
                ),
                VoiceStatus::ErrInvalidArg
            );
            assert_eq!(
                voice_read_pcm_into(ptr::null_mut(), ptr::null_mut(), 0, ptr::null_mut()),
                VoiceStatus::ErrInvalidArg
            );
            voice_cancel(ptr::null());
            voice_cancel_token_free(ptr::null_mut());
            voice_stream_free(ptr::null_mut());
        }
    }

    #[test]
    fn ffi_propagates_stream_failure_and_clears_metadata() {
        struct Failed;
        impl voice_runtime::stream::PcmStream for Failed {
            fn read_pcm_into(
                &mut self,
                _: &mut [u8],
            ) -> Result<Option<voice_contract::ChunkMeta>, TtsError> {
                Err(TtsError::Internal("worker failed".into()))
            }
        }
        let mut handle = StreamHandle {
            inner: Box::new(Failed),
            alignment: Default::default(),
            _lease: None,
        };
        let mut meta = VoiceChunkMeta {
            bytes_written: 9,
            is_final: 1,
        };
        let mut buf = [0; 2];
        unsafe {
            for n in [1, usize::MAX] {
                assert_eq!(
                    voice_read_pcm_into(&mut handle, buf.as_mut_ptr(), n, &mut meta),
                    VoiceStatus::ErrInvalidArg
                );
            }
            assert_eq!(
                voice_read_pcm_into(&mut handle, buf.as_mut_ptr(), 2, &mut meta),
                VoiceStatus::ErrInternal
            );
        }
        assert_eq!((meta.bytes_written, meta.is_final), (0, 0));
    }

    #[cfg(all(feature = "mock-backend", not(feature = "kleidiai-backend")))]
    #[test]
    fn ffi_init_identity_unknown_voice_and_cancel() {
        let _serial = crate::TEST_GLOBAL_SERVICE_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        unsafe {
            let cache = c".".as_ptr();
            for _ in 0..2 {
                assert_eq!(
                    voice_init_from_path(c"mock.qtts".as_ptr(), cache),
                    VoiceStatus::Ok
                );
            }
            assert_eq!(bellbird_output_sample_rate(), voice_contract::AUDIO_SAMPLE_RATE);
            // Reopening the same source cannot silently change the PCM contract.
            assert_eq!(
                bellbird_init_native(c"mock.qtts".as_ptr(), -1, 0, 0, cache),
                VoiceStatus::ErrInvalidModel
            );
            assert_eq!(
                voice_init_from_path(c"other.qtts".as_ptr(), cache),
                VoiceStatus::ErrInvalidModel
            );
            let token = voice_cancel_token_new();
            let mut handle = ptr::null_mut();
            assert_eq!(
                voice_synthesize_stream(c"text".as_ptr(), c"bad".as_ptr(), 1.0, token, &mut handle),
                VoiceStatus::ErrUnknownVoice
            );
            assert!(handle.is_null());
            assert_eq!(
                voice_synthesize_stream(
                    c"text".as_ptr(),
                    c"zh_story_warm".as_ptr(),
                    1.0,
                    token,
                    &mut handle
                ),
                VoiceStatus::Ok
            );
            assert_eq!(bellbird_stream_enable_audiobook(handle), VoiceStatus::Ok);
            voice_cancel(token);
            voice_cancel_token_free(token);
            let mut meta = VoiceChunkMeta {
                bytes_written: 0,
                is_final: 0,
            };
            let mut buf = [0; 2];
            assert_eq!(
                voice_read_pcm_into(handle, buf.as_mut_ptr(), 2, &mut meta),
                VoiceStatus::ErrCancelled
            );
            voice_stream_free(handle);

            // Private style preset & control-prompt C adapters
            let presets_ptr = bellbird_list_style_presets_json();
            assert!(!presets_ptr.is_null());
            let presets_json = CStr::from_ptr(presets_ptr).to_str().expect("valid UTF-8");
            assert!(presets_json.starts_with('[') && presets_json.ends_with(']'));
            assert!(presets_json.contains("\"id\":\"natural\""));
            assert!(presets_json.contains("\"id\":\"fast_crisp\""));
            voice_free_string(presets_ptr);

            assert_eq!(bellbird_supports_style_control(), 0); // mock backend reports false

            // Null out_handle rejected cleanly
            assert_eq!(
                bellbird_synthesize_stream_with_control(
                    c"text".as_ptr(),
                    c"zh_story_warm".as_ptr(),
                    1.0,
                    ptr::null(),
                    ptr::null(),
                    ptr::null_mut()
                ),
                VoiceStatus::ErrInvalidArg
            );

            let mut h2 = ptr::null_mut();
            let bad_utf8: [u8; 2] = [0xFF, 0x00];
            assert_eq!(
                bellbird_synthesize_stream_with_control(
                    c"text".as_ptr(),
                    c"zh_story_warm".as_ptr(),
                    1.0,
                    bad_utf8.as_ptr().cast::<c_char>(),
                    ptr::null(),
                    &mut h2
                ),
                VoiceStatus::ErrInvalidArg
            );
            assert!(h2.is_null());

            // Null, empty, and UTF-8 Chinese control prompts all succeed cleanly
            for ctrl in [ptr::null(), c"".as_ptr(), c"语速很快，紧凑利落".as_ptr()] {
                assert_eq!(
                    bellbird_synthesize_stream_with_control(
                        c"text".as_ptr(),
                        c"zh_story_warm".as_ptr(),
                        1.0,
                        ctrl,
                        ptr::null(),
                        &mut h2
                    ),
                    VoiceStatus::Ok
                );
                assert!(!h2.is_null());
                voice_stream_free(h2);
                h2 = ptr::null_mut();
            }

            // Explicit intent modes: 0=ManualOverride, 1=FollowSettings, 2=VoiceDesignPreview
            // (with both non-empty prompt and null/empty fallback) succeed; >=3 rejected.
            for (mode, ctrl) in [
                (0u8, c"沉稳克制".as_ptr()),
                (1u8, c"温柔舒缓".as_ptr()),
                (2u8, c"年轻甜美少女，嗓音清脆软萌".as_ptr()),
                (2u8, ptr::null()),
                (2u8, c"   ".as_ptr()),
            ] {
                assert_eq!(
                    bellbird_synthesize_stream_with_intent(
                        c"text".as_ptr(),
                        c"zh_story_warm".as_ptr(),
                        1.0,
                        mode,
                        ctrl,
                        ptr::null(),
                        &mut h2
                    ),
                    VoiceStatus::Ok
                );
                assert!(!h2.is_null());
                voice_stream_free(h2);
                h2 = ptr::null_mut();
            }
            for invalid_mode in [3u8, 4u8, 255u8] {
                assert_eq!(
                    bellbird_synthesize_stream_with_intent(
                        c"text".as_ptr(),
                        c"zh_story_warm".as_ptr(),
                        1.0,
                        invalid_mode,
                        c"温柔舒缓".as_ptr(),
                        ptr::null(),
                        &mut h2
                    ),
                    VoiceStatus::ErrInvalidArg
                );
                assert!(h2.is_null());
            }

            // Private voice-cloning C adapters (null / bounds / unsupported checks on mock)
            assert_eq!(bellbird_set_voices_dir(ptr::null()), VoiceStatus::ErrInvalidArg);
            assert_eq!(
                bellbird_set_voices_dir(bad_utf8.as_ptr().cast::<c_char>()),
                VoiceStatus::ErrInvalidArg
            );
            assert_eq!(bellbird_set_voices_dir(c".".as_ptr()), VoiceStatus::Ok);
            assert_eq!(bellbird_supports_voice_cloning(), 0);

            let custom_ptr = bellbird_list_custom_voices_json();
            assert!(!custom_ptr.is_null());
            let custom_json = CStr::from_ptr(custom_ptr).to_str().expect("valid UTF-8");
            assert_eq!(custom_json, "[]");
            voice_free_string(custom_ptr);

            let dummy_pcm: [i16; 16] = [1000; 16];
            let mut created_json: *mut c_char = ptr::null_mut();
            assert_eq!(
                bellbird_create_voice_from_pcm(
                    c"test".as_ptr(),
                    dummy_pcm.as_ptr(),
                    dummy_pcm.len(),
                    16000,
                    ptr::null(),
                    ptr::null(),
                    ptr::null_mut()
                ),
                VoiceStatus::ErrInvalidArg
            );
            assert_eq!(
                bellbird_create_voice_from_pcm(
                    c"test".as_ptr(),
                    ptr::null(),
                    16,
                    16000,
                    ptr::null(),
                    ptr::null(),
                    &mut created_json
                ),
                VoiceStatus::ErrInvalidArg
            );
            assert_eq!(
                bellbird_create_voice_from_pcm(
                    c"test".as_ptr(),
                    dummy_pcm.as_ptr(),
                    0,
                    16000,
                    ptr::null(),
                    ptr::null(),
                    &mut created_json
                ),
                VoiceStatus::ErrInvalidArg
            );
            assert_eq!(
                bellbird_create_voice_from_pcm(
                    c"test".as_ptr(),
                    dummy_pcm.as_ptr(),
                    dummy_pcm.len(),
                    16000,
                    ptr::null(),
                    ptr::null(),
                    &mut created_json
                ),
                VoiceStatus::ErrInvalidModel
            );
            assert!(created_json.is_null());

            // Voice design anchor C adapter (null / UTF-8 / unsupported pipeline checks on mock)
            let mut designed_json: *mut c_char = ptr::null_mut();
            assert_eq!(
                bellbird_create_voice_from_style(
                    c"test".as_ptr(),
                    c"温柔舒缓".as_ptr(),
                    ptr::null(),
                    ptr::null(),
                    ptr::null_mut()
                ),
                VoiceStatus::ErrInvalidArg
            );
            assert_eq!(
                bellbird_create_voice_from_style(
                    ptr::null(),
                    c"温柔舒缓".as_ptr(),
                    ptr::null(),
                    ptr::null(),
                    &mut designed_json
                ),
                VoiceStatus::ErrInvalidArg
            );
            assert_eq!(
                bellbird_create_voice_from_style(
                    c"test".as_ptr(),
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    &mut designed_json
                ),
                VoiceStatus::ErrInvalidArg
            );
            assert_eq!(
                bellbird_create_voice_from_style(
                    bad_utf8.as_ptr().cast::<c_char>(),
                    c"温柔舒缓".as_ptr(),
                    ptr::null(),
                    ptr::null(),
                    &mut designed_json
                ),
                VoiceStatus::ErrInvalidArg
            );
            assert_eq!(
                bellbird_create_voice_from_style(
                    c"test".as_ptr(),
                    bad_utf8.as_ptr().cast::<c_char>(),
                    ptr::null(),
                    ptr::null(),
                    &mut designed_json
                ),
                VoiceStatus::ErrInvalidArg
            );
            assert_eq!(
                bellbird_create_voice_from_style(
                    c"test".as_ptr(),
                    c"温柔舒缓".as_ptr(),
                    bad_utf8.as_ptr().cast::<c_char>(),
                    ptr::null(),
                    &mut designed_json
                ),
                VoiceStatus::ErrInvalidArg
            );
            assert_eq!(
                bellbird_create_voice_from_style(
                    c"test".as_ptr(),
                    c"温柔舒缓".as_ptr(),
                    ptr::null(),
                    ptr::null(),
                    &mut designed_json
                ),
                VoiceStatus::ErrInvalidModel
            );
            assert!(designed_json.is_null());

            assert_eq!(
                bellbird_delete_custom_voice(ptr::null()),
                VoiceStatus::ErrInvalidArg
            );
            let mut imported_json: *mut c_char = ptr::null_mut();
            let dummy_wav = [0u8; 64];
            assert_eq!(
                bellbird_import_anchor_wav(ptr::null(), 64, ptr::null(), ptr::null(), &mut imported_json),
                VoiceStatus::ErrInvalidArg
            );
            assert_eq!(
                bellbird_import_anchor_wav(dummy_wav.as_ptr(), 0, ptr::null(), ptr::null(), &mut imported_json),
                VoiceStatus::ErrInvalidArg
            );
            assert_eq!(
                bellbird_import_anchor_wav(dummy_wav.as_ptr(), 64, ptr::null(), ptr::null(), ptr::null_mut()),
                VoiceStatus::ErrInvalidArg
            );
            assert_eq!(
                bellbird_import_anchor_wav(
                    dummy_wav.as_ptr(),
                    64,
                    bad_utf8.as_ptr().cast::<c_char>(),
                    ptr::null(),
                    &mut imported_json
                ),
                VoiceStatus::ErrInvalidArg
            );
            assert_eq!(
                bellbird_import_anchor_wav(dummy_wav.as_ptr(), 64, ptr::null(), ptr::null(), &mut imported_json),
                VoiceStatus::ErrInvalidModel
            );
            assert!(imported_json.is_null());

            let mut exp_buf = [0u8; 64];
            let mut exp_len: usize = 0;
            assert_eq!(
                bellbird_export_anchor_wav(ptr::null(), 0, exp_buf.as_mut_ptr(), exp_buf.len(), &mut exp_len),
                VoiceStatus::ErrInvalidArg
            );
            assert_eq!(
                bellbird_export_anchor_wav(c"custom_a".as_ptr(), 0, ptr::null_mut(), 64, &mut exp_len),
                VoiceStatus::ErrInvalidArg
            );
            assert_eq!(
                bellbird_export_anchor_wav(c"custom_a".as_ptr(), 0, exp_buf.as_mut_ptr(), 64, ptr::null_mut()),
                VoiceStatus::ErrInvalidArg
            );
            assert_eq!(
                bellbird_export_anchor_wav(c"custom_a".as_ptr(), 0, exp_buf.as_mut_ptr(), exp_buf.len(), &mut exp_len),
                VoiceStatus::ErrInvalidModel
            );
            assert_eq!(
                bellbird_delete_custom_voice(c"custom_nonexistent".as_ptr()),
                VoiceStatus::ErrUnknownVoice
            );

            let mut renamed_json: *mut c_char = ptr::null_mut();
            assert_eq!(
                bellbird_rename_custom_voice(c"custom_x".as_ptr(), c"new".as_ptr(), ptr::null_mut()),
                VoiceStatus::ErrInvalidArg
            );
            assert_eq!(
                bellbird_rename_custom_voice(
                    c"custom_nonexistent".as_ptr(),
                    c"new".as_ptr(),
                    &mut renamed_json
                ),
                VoiceStatus::ErrUnknownVoice
            );
            assert!(renamed_json.is_null());

            // Runtime HTP active query (mock backend has no HTP)
            assert_eq!(bellbird_is_htp_active(), 0);

            // Batch FFI null/bounds/validation rejection
            let valid_s1 = c"第一句话。".as_ptr();
            let valid_s2 = c"...".as_ptr();
            let valid_s3 = c"第三句话。".as_ptr();
            let valid_arr = [valid_s1, valid_s2, valid_s3];
            let mut bh = ptr::null_mut();

            assert_eq!(
                bellbird_synthesize_batch_stream(
                    valid_arr.as_ptr(),
                    valid_arr.len(),
                    c"zh_story_warm".as_ptr(),
                    1.0,
                    ptr::null(),
                    ptr::null(),
                    ptr::null_mut()
                ),
                VoiceStatus::ErrInvalidArg
            );
            assert_eq!(
                bellbird_synthesize_batch_stream(
                    ptr::null(),
                    1,
                    c"zh_story_warm".as_ptr(),
                    1.0,
                    ptr::null(),
                    ptr::null(),
                    &mut bh
                ),
                VoiceStatus::ErrInvalidArg
            );
            assert_eq!(
                bellbird_synthesize_batch_stream(
                    valid_arr.as_ptr(),
                    0,
                    c"zh_story_warm".as_ptr(),
                    1.0,
                    ptr::null(),
                    ptr::null(),
                    &mut bh
                ),
                VoiceStatus::ErrInvalidArg
            );
            // Oversized sentence_count > MAX_BATCH_SENTENCES rejected cleanly
            let oversized = vec![valid_s1; MAX_BATCH_SENTENCES + 1];
            assert_eq!(
                bellbird_synthesize_batch_stream(
                    oversized.as_ptr(),
                    oversized.len(),
                    c"zh_story_warm".as_ptr(),
                    1.0,
                    ptr::null(),
                    ptr::null(),
                    &mut bh
                ),
                VoiceStatus::ErrInvalidArg
            );
            // Non-finite speech_rate rejected cleanly
            for bad_rate in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                assert_eq!(
                    bellbird_synthesize_batch_stream(
                        valid_arr.as_ptr(),
                        valid_arr.len(),
                        c"zh_story_warm".as_ptr(),
                        bad_rate,
                        ptr::null(),
                        ptr::null(),
                        &mut bh
                    ),
                    VoiceStatus::ErrInvalidArg
                );
            }
            // Unknown voice_id rejected cleanly
            assert_eq!(
                bellbird_synthesize_batch_stream(
                    valid_arr.as_ptr(),
                    valid_arr.len(),
                    c"nonexistent_voice".as_ptr(),
                    1.0,
                    ptr::null(),
                    ptr::null(),
                    &mut bh
                ),
                VoiceStatus::ErrUnknownVoice
            );
            // Null item inside sentences array rejected cleanly
            let with_null = [valid_s1, ptr::null()];
            assert_eq!(
                bellbird_synthesize_batch_stream(
                    with_null.as_ptr(),
                    with_null.len(),
                    c"zh_story_warm".as_ptr(),
                    1.0,
                    ptr::null(),
                    ptr::null(),
                    &mut bh
                ),
                VoiceStatus::ErrInvalidArg
            );

            // Valid batch stream yields per-sentence boundaries (0 bytes for punctuation-only) and final marker
            assert_eq!(
                bellbird_synthesize_batch_stream(
                    valid_arr.as_ptr(),
                    valid_arr.len(),
                    c"zh_story_warm".as_ptr(),
                    1.0,
                    ptr::null(),
                    ptr::null(),
                    &mut bh
                ),
                VoiceStatus::Ok
            );
            assert!(!bh.is_null());
            let mut bmeta = BellbirdBatchChunkMeta::default();
            let mut bbuf = [0u8; 4096];
            // Null / tiny buffer rejection on batch read
            assert_eq!(
                bellbird_batch_read_pcm_into(ptr::null_mut(), bbuf.as_mut_ptr(), bbuf.len(), &mut bmeta),
                VoiceStatus::ErrInvalidArg
            );
            assert_eq!(
                bellbird_batch_read_pcm_into(bh, bbuf.as_mut_ptr(), 1, &mut bmeta),
                VoiceStatus::ErrInvalidArg
            );
            let mut per_sentence_bytes = [0u64; 3];
            let mut saw_done = [false; 3];
            let mut chunks = 0usize;
            loop {
                assert_eq!(
                    bellbird_batch_read_pcm_into(bh, bbuf.as_mut_ptr(), bbuf.len(), &mut bmeta),
                    VoiceStatus::Ok
                );
                if bmeta.is_final != 0 {
                    break;
                }
                chunks += 1;
                let idx = bmeta.sentence_index as usize;
                per_sentence_bytes[idx] += bmeta.bytes_written as u64;
                if bmeta.sentence_done != 0 {
                    saw_done[idx] = true;
                }
            }
            assert!(chunks > 0);
            assert!(saw_done.iter().all(|&d| d));
            assert!(per_sentence_bytes[0] > 0);
            assert_eq!(per_sentence_bytes[1], 0);
            assert!(per_sentence_bytes[2] > 0);
            bellbird_batch_stream_free(bh);

            // Batch stream cancellation propagates ErrCancelled (never Ok(is_final=1))
            let btok = voice_cancel_token_new();
            let mut bh_cancel = ptr::null_mut();
            assert_eq!(
                bellbird_synthesize_batch_stream(
                    valid_arr.as_ptr(),
                    valid_arr.len(),
                    c"zh_story_warm".as_ptr(),
                    1.0,
                    ptr::null(),
                    btok,
                    &mut bh_cancel
                ),
                VoiceStatus::Ok
            );
            voice_cancel(btok);
            assert_eq!(
                bellbird_batch_read_pcm_into(bh_cancel, bbuf.as_mut_ptr(), bbuf.len(), &mut bmeta),
                VoiceStatus::ErrCancelled
            );
            bellbird_batch_stream_free(bh_cancel);
            voice_cancel_token_free(btok);
            bellbird_batch_stream_free(ptr::null_mut());
        }
    }
}
