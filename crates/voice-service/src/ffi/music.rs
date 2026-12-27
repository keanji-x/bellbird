//! C-ABI music modality query, pull-mode streaming, atomic WAV rendering, and DSP exports
//! (`bellbird_bridge.h`).

use std::mem::MaybeUninit;
use std::os::raw::{c_char, c_void};
use std::path::Path;
use std::ptr;

use voice_contract::CancelToken;
use voice_dsp::music_dsp::{
    apply_cosine_fade_in_stereo_pcm16_in_place, apply_cosine_fade_out_stereo_pcm16_in_place,
    check_stereo_pcm16_health, encode_stereo_wav_header,
    equal_power_crossfade_stereo_pcm16_into_uninit, validate_atomic_wav_target,
    write_stereo_wav_atomic, AtomicWavTemp, MusicDspError, StereoPcmHealth, StereoPcmHealthMeter,
    WAV_HEADER_BYTES,
};

use super::{cstr_to_string, map_err, VoiceChunkMeta, VoiceStatus};
use crate::music::{
    parse_music_request_json, BellbirdMusicProgress, MusicStreamHandle, MUSIC_FRAME_BYTES,
    MUSIC_SAMPLE_RATE,
};
use crate::{
    active_modality, music_capabilities_json, music_recommended_duration_ms,
    music_resolve_duration_ms, open_music_self_check, open_music_stream,
};

const RENDER_CHUNK_BYTES: usize = 64 * 1024; // 16,384 stereo frames (4-byte aligned)
const MAX_RIFF_DATA_BYTES: u64 = (u32::MAX - 36) as u64;

/// C-ABI stereo PCM16 LE health summary matching `bellbird_bridge.h`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BellbirdPcmHealth {
    pub frame_count: u64,
    pub clip_count: u64,
    pub hard_jump_count: u64,
    pub rms_db: f64,
    pub peak_abs: u32,
    pub is_silent: u8,
    pub is_clipped: u8,
    pub is_healthy: u8,
    pub _pad: u8,
}

impl Default for BellbirdPcmHealth {
    fn default() -> Self {
        Self::from(StereoPcmHealth::default())
    }
}

impl From<StereoPcmHealth> for BellbirdPcmHealth {
    fn from(h: StereoPcmHealth) -> Self {
        Self {
            frame_count: h.frame_count,
            clip_count: h.clip_count,
            hard_jump_count: h.hard_jump_count,
            rms_db: h.rms_db,
            peak_abs: h.peak_abs,
            is_silent: u8::from(h.is_silent),
            is_clipped: u8::from(h.is_clipped),
            is_healthy: u8::from(h.is_healthy),
            _pad: 0,
        }
    }
}

const _: () = assert!(std::mem::size_of::<BellbirdPcmHealth>() == 40);
const _: () = assert!(std::mem::align_of::<BellbirdPcmHealth>() == 8);
const _: () = assert!(std::mem::offset_of!(BellbirdPcmHealth, frame_count) == 0);
const _: () = assert!(std::mem::offset_of!(BellbirdPcmHealth, clip_count) == 8);
const _: () = assert!(std::mem::offset_of!(BellbirdPcmHealth, hard_jump_count) == 16);
const _: () = assert!(std::mem::offset_of!(BellbirdPcmHealth, rms_db) == 24);
const _: () = assert!(std::mem::offset_of!(BellbirdPcmHealth, peak_abs) == 32);
const _: () = assert!(std::mem::offset_of!(BellbirdPcmHealth, is_silent) == 36);
const _: () = assert!(std::mem::offset_of!(BellbirdPcmHealth, is_clipped) == 37);
const _: () = assert!(std::mem::offset_of!(BellbirdPcmHealth, is_healthy) == 38);
const _: () = assert!(std::mem::offset_of!(BellbirdPcmHealth, _pad) == 39);

/// C-ABI result metadata populated by `bellbird_music_render_to_wav`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct BellbirdMusicRenderResult {
    pub pcm_bytes_written: u64,
    pub sample_rate: u32,
    pub duration_ms: u32,
    pub health: BellbirdPcmHealth,
}

const _: () = assert!(std::mem::size_of::<BellbirdMusicRenderResult>() == 56);
const _: () = assert!(std::mem::align_of::<BellbirdMusicRenderResult>() == 8);
const _: () = assert!(std::mem::offset_of!(BellbirdMusicRenderResult, pcm_bytes_written) == 0);
const _: () = assert!(std::mem::offset_of!(BellbirdMusicRenderResult, sample_rate) == 8);
const _: () = assert!(std::mem::offset_of!(BellbirdMusicRenderResult, duration_ms) == 12);
const _: () = assert!(std::mem::offset_of!(BellbirdMusicRenderResult, health) == 16);

/// Optional C callback invoked with progress snapshots during `bellbird_music_render_to_wav`.
pub type BellbirdMusicProgressFn =
    Option<extern "C" fn(progress: *const BellbirdMusicProgress, user_data: *mut c_void)>;

fn map_music_dsp_err(err: MusicDspError) -> VoiceStatus {
    match err {
        MusicDspError::InvalidArgument(_) => VoiceStatus::ErrInvalidArg,
        MusicDspError::Io(_) => VoiceStatus::ErrInternal,
    }
}

unsafe fn slice_from_raw_checked<'a>(
    ptr: *const u8,
    len: usize,
) -> Result<&'a [u8], VoiceStatus> {
    if len > isize::MAX as usize || !len.is_multiple_of(MUSIC_FRAME_BYTES) {
        return Err(VoiceStatus::ErrInvalidArg);
    }
    if len == 0 {
        return Ok(&[]);
    }
    if ptr.is_null() {
        return Err(VoiceStatus::ErrInvalidArg);
    }
    Ok(std::slice::from_raw_parts(ptr, len))
}

unsafe fn slice_from_raw_mut_checked<'a>(
    ptr: *mut u8,
    len: usize,
) -> Result<&'a mut [u8], VoiceStatus> {
    if len > isize::MAX as usize || !len.is_multiple_of(MUSIC_FRAME_BYTES) {
        return Err(VoiceStatus::ErrInvalidArg);
    }
    if len == 0 {
        return Ok(&mut []);
    }
    if ptr.is_null() {
        return Err(VoiceStatus::ErrInvalidArg);
    }
    Ok(std::slice::from_raw_parts_mut(ptr, len))
}

fn ranges_overlap(a_ptr: *const u8, a_len: usize, b_ptr: *const u8, b_len: usize) -> Option<bool> {
    if a_len == 0 || b_len == 0 {
        return Some(false);
    }
    let a_start = a_ptr as usize;
    let b_start = b_ptr as usize;
    let a_end = a_start.checked_add(a_len)?;
    let b_end = b_start.checked_add(b_len)?;
    Some(a_start < b_end && b_start < a_end)
}

pub(crate) fn render_music_stream_to_wav(
    stream: &MusicStreamHandle,
    out_wav_path: &Path,
    cancel: &CancelToken,
    mut on_progress: impl FnMut(&BellbirdMusicProgress),
) -> Result<BellbirdMusicRenderResult, VoiceStatus> {
    if cancel.is_cancelled() {
        return Err(VoiceStatus::ErrCancelled);
    }
    let mut temp = AtomicWavTemp::create(out_wav_path).map_err(map_music_dsp_err)?;
    temp.write_all(&[0u8; WAV_HEADER_BYTES])
        .map_err(map_music_dsp_err)?;

    let mut buf = vec![0u8; RENDER_CHUNK_BYTES];
    let mut meter = StereoPcmHealthMeter::new();
    let mut pcm_bytes: u64 = 0;
    let mut emitted_final_progress = false;

    // Emit an initial snapshot before the first blocking read_pcm_into call.
    let initial_prog = stream.progress();
    on_progress(&initial_prog);

    loop {
        if cancel.is_cancelled() {
            return Err(VoiceStatus::ErrCancelled);
        }
        match stream.read_pcm_into(&mut buf) {
            Ok(Some(meta)) => {
                let n = meta.bytes_written as usize;
                if n > buf.len() || !n.is_multiple_of(MUSIC_FRAME_BYTES) {
                    return Err(VoiceStatus::ErrInternal);
                }
                if n > 0 {
                    let next_total = pcm_bytes
                        .checked_add(n as u64)
                        .ok_or(VoiceStatus::ErrInternal)?;
                    if next_total > MAX_RIFF_DATA_BYTES {
                        return Err(VoiceStatus::ErrInternal);
                    }
                    temp.write_all(&buf[..n]).map_err(map_music_dsp_err)?;
                    meter.push(&buf[..n]);
                    pcm_bytes = next_total;
                }
                let prog = stream.progress();
                on_progress(&prog);
                if meta.is_final {
                    emitted_final_progress = true;
                    break;
                }
            }
            Ok(None) => break,
            Err(e) => return Err(map_err(e)),
        }
    }

    if cancel.is_cancelled() {
        return Err(VoiceStatus::ErrCancelled);
    }
    if pcm_bytes == 0 {
        return Err(VoiceStatus::ErrInternal);
    }
    if !emitted_final_progress {
        let final_prog = stream.progress();
        on_progress(&final_prog);
    }
    if cancel.is_cancelled() {
        return Err(VoiceStatus::ErrCancelled);
    }

    let health = meter.finish();
    if !health.is_healthy {
        return Err(VoiceStatus::ErrInternal);
    }

    let header = encode_stereo_wav_header(pcm_bytes as usize, MUSIC_SAMPLE_RATE)
        .map_err(map_music_dsp_err)?;
    temp.prepare_with_header(&header)
        .map_err(map_music_dsp_err)?;
    let committed = temp
        .commit_if(|| !cancel.is_cancelled())
        .map_err(map_music_dsp_err)?;
    if !committed {
        return Err(VoiceStatus::ErrCancelled);
    }

    let duration_ms = (health
        .frame_count
        .saturating_mul(1000)
        / u64::from(MUSIC_SAMPLE_RATE))
    .min(u64::from(u32::MAX)) as u32;

    Ok(BellbirdMusicRenderResult {
        pcm_bytes_written: pcm_bytes,
        sample_rate: MUSIC_SAMPLE_RATE,
        duration_ms,
        health: BellbirdPcmHealth::from(health),
    })
}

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

/// Return the serialized lyric alignment JSON as a heap-allocated UTF-8 C string
/// (freed via [`super::voice_free_string`]), or `NULL` when `handle` is null or alignment
/// is unavailable / not yet ready.
///
/// # Safety
/// - `handle` must be null or a live pointer from `bellbird_music_open_stream` or `open_self_check`.
#[no_mangle]
pub unsafe extern "C" fn bellbird_music_stream_lyric_alignment_json(
    handle: *const MusicStreamHandle,
) -> *mut c_char {
    let Some(stream) = handle.as_ref() else {
        return ptr::null_mut();
    };
    stream
        .lyric_alignment_json()
        .and_then(|json| std::ffi::CString::new(json).ok())
        .map_or(ptr::null_mut(), std::ffi::CString::into_raw)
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

/// Stream a music request directly to disk as a canonical 48 kHz stereo PCM16 LE WAV file.
/// `render_to_wav` itself uses a fixed-size chunk write buffer (`64 KiB`) and does not buffer
/// the full song's PCM in memory. Atomically renames into `out_wav_path` only when EOF is reached
/// cleanly, not cancelled (re-checked after `sync_all` before rename), non-empty, and
/// `StereoPcmHealth::is_healthy` is true.
///
/// # Safety
/// - `request_json` and `out_wav_path` must be valid non-null NUL-terminated UTF-8 C strings.
/// - `cancel_token` must be null or a properly aligned live pointer from `voice_cancel_token_new`.
/// - `out_result` must be a valid, properly aligned, writable non-null pointer.
#[no_mangle]
pub unsafe extern "C" fn bellbird_music_render_to_wav(
    request_json: *const c_char,
    out_wav_path: *const c_char,
    cancel_token: *const CancelToken,
    progress_cb: BellbirdMusicProgressFn,
    progress_user_data: *mut c_void,
    out_result: *mut BellbirdMusicRenderResult,
) -> VoiceStatus {
    if out_result.is_null() || !out_result.is_aligned() {
        return VoiceStatus::ErrInvalidArg;
    }
    *out_result = BellbirdMusicRenderResult::default();
    if request_json.is_null() || out_wav_path.is_null() {
        return VoiceStatus::ErrInvalidArg;
    }
    if !cancel_token.is_null() && !cancel_token.is_aligned() {
        return VoiceStatus::ErrInvalidArg;
    }
    if std::ffi::CStr::from_ptr(request_json).to_bytes().len()
        > crate::music::MAX_MUSIC_REQUEST_JSON_BYTES
    {
        return VoiceStatus::ErrInvalidArg;
    }
    let json = match cstr_to_string(request_json) {
        Ok(s) => s,
        Err(st) => return st,
    };
    let path_str = match cstr_to_string(out_wav_path) {
        Ok(s) => s,
        Err(st) => return st,
    };
    let path = Path::new(&path_str);
    if let Err(err) = validate_atomic_wav_target(path) {
        return map_music_dsp_err(err);
    }
    let params = match parse_music_request_json(&json) {
        Ok(p) => p,
        Err(e) => return map_err(e),
    };
    let tok = match cancel_token.as_ref() {
        Some(t) => t.clone(),
        None => CancelToken::new(),
    };
    if tok.is_cancelled() {
        return VoiceStatus::ErrCancelled;
    }
    let stream = match open_music_stream(params, tok.clone()) {
        Ok(handle) => handle,
        Err(e) => return map_err(e),
    };
    let res = render_music_stream_to_wav(&stream, path, &tok, |prog| {
        if let Some(cb) = progress_cb {
            cb(prog, progress_user_data);
        }
    });
    match res {
        Ok(summary) => {
            *out_result = summary;
            VoiceStatus::Ok
        }
        Err(st) => st,
    }
}

/// Equal-power crossfade two stereo PCM16 LE buffers into `out_buf`.
///
/// # Safety
/// - Any buffer pointer with non-zero length must be valid and readable/writable for that length.
/// - `out_buf` may be uninitialized memory.
/// - `out_buf` and `out_len` must not overlap each other or `tail_a` / `head_b`.
/// - `out_len` must be a valid, properly aligned, writable non-null pointer.
#[no_mangle]
pub unsafe extern "C" fn bellbird_music_dsp_crossfade_pcm16(
    tail_a: *const u8,
    tail_a_len: usize,
    head_b: *const u8,
    head_b_len: usize,
    max_frames: u32,
    out_buf: *mut u8,
    out_cap: usize,
    out_len: *mut usize,
) -> VoiceStatus {
    if out_len.is_null() || !out_len.is_aligned() {
        return VoiceStatus::ErrInvalidArg;
    }
    let out_len_ptr = out_len.cast::<u8>();
    let out_len_bytes = std::mem::size_of::<usize>();
    // Reject any overlap between out_len and tail_a / head_b / out_buf (or address wraparound)
    // BEFORE clearing *out_len.
    if ranges_overlap(out_len_ptr, out_len_bytes, tail_a, tail_a_len) != Some(false)
        || ranges_overlap(out_len_ptr, out_len_bytes, head_b, head_b_len) != Some(false)
        || ranges_overlap(out_len_ptr, out_len_bytes, out_buf, out_cap) != Some(false)
    {
        return VoiceStatus::ErrInvalidArg;
    }
    *out_len = 0;
    if tail_a_len > isize::MAX as usize
        || head_b_len > isize::MAX as usize
        || out_cap > isize::MAX as usize
        || !tail_a_len.is_multiple_of(MUSIC_FRAME_BYTES)
        || !head_b_len.is_multiple_of(MUSIC_FRAME_BYTES)
    {
        return VoiceStatus::ErrInvalidArg;
    }
    if (tail_a_len > 0 && tail_a.is_null())
        || (head_b_len > 0 && head_b.is_null())
        || (out_cap > 0 && out_buf.is_null())
    {
        return VoiceStatus::ErrInvalidArg;
    }
    // Reject overlapping (or address-overflowing) output/input ranges BEFORE creating slices.
    if ranges_overlap(out_buf, out_cap, tail_a, tail_a_len) != Some(false)
        || ranges_overlap(out_buf, out_cap, head_b, head_b_len) != Some(false)
    {
        return VoiceStatus::ErrInvalidArg;
    }
    let frames = (tail_a_len / MUSIC_FRAME_BYTES)
        .min(head_b_len / MUSIC_FRAME_BYTES)
        .min(max_frames as usize);
    let Some(needed_bytes) = frames.checked_mul(MUSIC_FRAME_BYTES) else {
        return VoiceStatus::ErrInvalidArg;
    };
    if out_cap < needed_bytes {
        return VoiceStatus::ErrInvalidArg;
    }
    if needed_bytes == 0 {
        return VoiceStatus::Ok;
    }
    let a = match slice_from_raw_checked(tail_a, tail_a_len) {
        Ok(s) => s,
        Err(st) => return st,
    };
    let b = match slice_from_raw_checked(head_b, head_b_len) {
        Ok(s) => s,
        Err(st) => return st,
    };
    let out_uninit =
        std::slice::from_raw_parts_mut(out_buf.cast::<MaybeUninit<u8>>(), needed_bytes);
    match equal_power_crossfade_stereo_pcm16_into_uninit(a, b, max_frames as usize, out_uninit) {
        Ok(written) => {
            *out_len = written;
            VoiceStatus::Ok
        }
        Err(err) => map_music_dsp_err(err),
    }
}

/// Apply a continuous quarter-wave sine fade-in in place over stereo PCM16 LE bytes.
///
/// # Safety
/// - If `pcm_len > 0`, `pcm` must be non-null and writable for `pcm_len` bytes.
#[no_mangle]
pub unsafe extern "C" fn bellbird_music_dsp_fade_in_pcm16(
    pcm: *mut u8,
    pcm_len: usize,
    start_frame: u32,
    total_fade_frames: u32,
) -> VoiceStatus {
    let slice = match slice_from_raw_mut_checked(pcm, pcm_len) {
        Ok(s) => s,
        Err(st) => return st,
    };
    let _ = apply_cosine_fade_in_stereo_pcm16_in_place(
        slice,
        start_frame as usize,
        total_fade_frames as usize,
    );
    VoiceStatus::Ok
}

/// Apply a quarter-wave cosine fade-out in place over stereo PCM16 LE bytes.
///
/// # Safety
/// - If `pcm_len > 0`, `pcm` must be non-null and writable for `pcm_len` bytes.
#[no_mangle]
pub unsafe extern "C" fn bellbird_music_dsp_fade_out_pcm16(
    pcm: *mut u8,
    pcm_len: usize,
    fade_frames: u32,
) -> VoiceStatus {
    let slice = match slice_from_raw_mut_checked(pcm, pcm_len) {
        Ok(s) => s,
        Err(st) => return st,
    };
    let _ = apply_cosine_fade_out_stereo_pcm16_in_place(slice, fade_frames as usize);
    VoiceStatus::Ok
}

/// Compute health metrics for an interleaved stereo PCM16 LE buffer.
///
/// # Safety
/// - If `pcm_len > 0`, `pcm` must be non-null and readable for `pcm_len` bytes.
/// - `out_health` must be non-null, properly aligned, and writable.
#[no_mangle]
pub unsafe extern "C" fn bellbird_music_dsp_check_pcm_health(
    pcm: *const u8,
    pcm_len: usize,
    out_health: *mut BellbirdPcmHealth,
) -> VoiceStatus {
    if out_health.is_null() || !out_health.is_aligned() {
        return VoiceStatus::ErrInvalidArg;
    }
    *out_health = BellbirdPcmHealth::default();
    let slice = match slice_from_raw_checked(pcm, pcm_len) {
        Ok(s) => s,
        Err(st) => return st,
    };
    *out_health = BellbirdPcmHealth::from(check_stereo_pcm16_health(slice));
    VoiceStatus::Ok
}

/// Atomically write interleaved stereo PCM16 LE bytes to `out_wav_path` as a 44-byte WAV file.
///
/// # Safety
/// - `out_wav_path` must be a valid non-null NUL-terminated UTF-8 C string.
/// - If `pcm_len > 0`, `pcm` must be non-null and readable for `pcm_len` bytes.
#[no_mangle]
pub unsafe extern "C" fn bellbird_music_write_wav_atomic(
    out_wav_path: *const c_char,
    pcm: *const u8,
    pcm_len: usize,
    sample_rate: u32,
) -> VoiceStatus {
    let path_str = match cstr_to_string(out_wav_path) {
        Ok(s) => s,
        Err(st) => return st,
    };
    let slice = match slice_from_raw_checked(pcm, pcm_len) {
        Ok(s) => s,
        Err(st) => return st,
    };
    match write_stereo_wav_atomic(Path::new(&path_str), slice, sample_rate) {
        Ok(()) => VoiceStatus::Ok,
        Err(err) => map_music_dsp_err(err),
    }
}
