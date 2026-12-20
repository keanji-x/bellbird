//! C-ABI System 1 prosody control, hot-swap loading, and `.qtts` validation adapters.

use std::ffi::CString;
use std::os::raw::c_char;
use std::path::Path;
use std::ptr;

use voice_contract::{ModelSource, ProsodyIntensity, ProsodyMode, ProsodyModelSummary};
use voice_hal::DeviceProfile;

use super::{cstr_to_string, escape_json, map_err, VoiceStatus};
use crate::prosody::{global_prosody, inspect_model_file, validate_model_file_streaming};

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
