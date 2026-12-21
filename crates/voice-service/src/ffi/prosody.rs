//! C-ABI System 1 prosody control, hot-swap loading, and `.qtts` validation adapters.

use std::ffi::CString;
use std::fmt::Write as _;
use std::os::raw::c_char;
use std::path::Path;
use std::ptr;

use serde::Serialize;
use voice_contract::{ModelSource, ProsodyIntensity, ProsodyMode, ProsodyModelSummary};
use voice_hal::DeviceProfile;

use super::{cstr_to_string, map_err, serialize_to_c_json, VoiceStatus};
use crate::prosody::{global_prosody, inspect_model_file, validate_model_file_streaming};

#[derive(Serialize)]
struct ProsodyModelSummaryJson<'a> {
    model_id: &'a str,
    display_name: &'a str,
    backbone: &'a str,
    quant: &'a str,
    schema_version: u32,
    file_size_bytes: u64,
    label_count: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    fingerprint: Option<&'a str>,
}

impl<'a> ProsodyModelSummaryJson<'a> {
    fn new(m: &'a ProsodyModelSummary, fingerprint: Option<&'a str>) -> Self {
        Self {
            model_id: &m.model_id,
            display_name: &m.display_name,
            backbone: &m.backbone,
            quant: &m.quant,
            schema_version: m.schema_version,
            file_size_bytes: m.file_size_bytes,
            label_count: m.label_count,
            fingerprint,
        }
    }
}

#[derive(Serialize)]
struct ProsodyStatusJson<'a> {
    mode: u8,
    intensity: u8,
    state: &'a str,
    epoch: u64,
    active_path: Option<&'a str>,
    model: Option<ProsodyModelSummaryJson<'a>>,
    last_error: Option<&'a str>,
    auto_hits: u64,
    rules_hits: u64,
    fallbacks: u64,
    timeouts: u64,
}

#[derive(Serialize)]
struct ProsodyOkJson<'a> {
    ok: bool,
    model: ProsodyModelSummaryJson<'a>,
}

#[derive(Serialize)]
struct ProsodyErrJson<'a> {
    ok: bool,
    error: &'a str,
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
/// and aggregate telemetry counters (never contains book text). Free with [`super::voice_free_string`].
#[no_mangle]
pub extern "C" fn bellbird_prosody_status_json() -> *mut c_char {
    let st = global_prosody().status();
    let payload = ProsodyStatusJson {
        mode: st.mode as u8,
        intensity: st.intensity as u8,
        state: st.state.as_str(),
        epoch: st.epoch,
        active_path: st.active_path.as_deref(),
        model: st
            .model
            .as_ref()
            .map(|m| ProsodyModelSummaryJson::new(m, None)),
        last_error: st.last_error.as_deref(),
        auto_hits: st.auto_hits,
        rules_hits: st.rules_hits,
        fallbacks: st.fallbacks,
        timeouts: st.timeouts,
    };
    serialize_to_c_json(&payload).map_or(ptr::null_mut(), CString::into_raw)
}

/// Private adapter: header-only zero-mmap inspection of a candidate `prosody_lm` `.qtts` file.
/// Returns JSON `{"ok":true,"model":{...}}` or `{"ok":false,"error":"..."}`.
///
/// # Safety
/// `model_path` must be a valid NUL-terminated UTF-8 C string.
#[no_mangle]
pub unsafe extern "C" fn bellbird_prosody_inspect_json(model_path: *const c_char) -> *mut c_char {
    let out = match cstr_to_string(model_path) {
        Ok(path) if !path.is_empty() => match inspect_model_file(Path::new(&path)) {
            Ok(m) => serialize_to_c_json(&ProsodyOkJson {
                ok: true,
                model: ProsodyModelSummaryJson::new(&m, None),
            }),
            Err(e) => {
                let err = e.to_string();
                serialize_to_c_json(&ProsodyErrJson {
                    ok: false,
                    error: &err,
                })
            }
        },
        _ => serialize_to_c_json(&ProsodyErrJson {
            ok: false,
            error: "invalid path",
        }),
    };
    out.map_or(ptr::null_mut(), CString::into_raw)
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
    let out = match cstr_to_string(model_path) {
        Ok(path) if !path.is_empty() => match validate_model_file_streaming(Path::new(&path)) {
            Ok((m, fp)) => {
                let mut hex = String::with_capacity(fp.len() * 2);
                for b in fp {
                    let _ = write!(&mut hex, "{b:02x}");
                }
                serialize_to_c_json(&ProsodyOkJson {
                    ok: true,
                    model: ProsodyModelSummaryJson::new(&m, Some(&hex)),
                })
            }
            Err(e) => {
                let err = e.to_string();
                serialize_to_c_json(&ProsodyErrJson {
                    ok: false,
                    error: &err,
                })
            }
        },
        _ => serialize_to_c_json(&ProsodyErrJson {
            ok: false,
            error: "invalid path",
        }),
    };
    out.map_or(ptr::null_mut(), CString::into_raw)
}
