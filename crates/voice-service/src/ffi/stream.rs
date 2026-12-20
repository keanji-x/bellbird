//! C-ABI streaming, batch synthesis, reader alignment, and audiobook buffering exports.

use std::ffi::CStr;
use std::os::raw::{c_char, c_float};
use std::ptr;

use voice_contract::{CancelToken, ProsodyControlIntent, SynthesisRequest};

use super::{cstr_to_string, map_err, VoiceChunkMeta, VoiceStatus};
use crate::{
    batch_read_pcm_into, read_pcm_into, synthesize_batch_stream, synthesize_stream_with_intent,
    synthesize_voice_design_preview, BatchStreamHandle, StreamHandle, MAX_BATCH_SENTENCES,
    MAX_BATCH_TOTAL_BYTES,
};

/// Private FFI chunk metadata for batched multi-sentence pull streams.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct BellbirdBatchChunkMeta {
    pub bytes_written: u32,
    pub sentence_index: u32,
    pub sentence_done: u8,
    pub is_final: u8,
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
/// - `cancel_token` must be either null or a live pointer from [`super::voice_cancel_token_new`].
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

/// Private adapter for the app bridge: open a pull-based synthesis stream with an optional
/// UTF-8 `control_prompt` (nullable or empty for neutral delivery).
///
/// # Safety
/// - `text` and `voice_id` must be valid, non-null, NUL-terminated UTF-8 C strings.
/// - `control_prompt` must be either null or a valid NUL-terminated UTF-8 C string.
/// - `cancel_token` must be either null or a live pointer from [`super::voice_cancel_token_new`].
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

/// Private adapter for the app bridge: open a pull-based multi-sentence `Batch=4` synthesis stream.
///
/// # Safety
/// - `sentences` must point to `sentence_count` valid non-null NUL-terminated UTF-8 C strings.
/// - `voice_id` must be a valid non-null NUL-terminated UTF-8 C string.
/// - `control_prompt` must be null or a valid NUL-terminated UTF-8 C string.
/// - `cancel_token` must be null or a live pointer from [`super::voice_cancel_token_new`].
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
