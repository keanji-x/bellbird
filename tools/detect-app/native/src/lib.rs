//! Minimal zero-dependency JNI bridge for `Bellbird-Detect.apk` (`io.bellbird.detect`).
//!
//! Uses ONLY `voice_probe` (shared 1:1 with `voice-cli probe-device`),
//! exact UTF-16 JNI string APIs (`NewString`/`GetStringChars`/`ExceptionCheck`) to handle
//! full Unicode safely, and splits risky `dlopen("libcdsprpc.so")` from safe FastRPC layers
//! so all 3 safe layers survive even if `:probe` crashes on `dlopen`.

use std::ffi::{c_int, c_void};

use voice_probe::{
    assemble_staged_report_json, assemble_staged_report_markdown, compute_readiness_verdict,
    fastrpc_md_values, fastrpc_to_json, kleidi_bench_md_value, kleidi_bench_to_json,
    nnapi_md_value, nnapi_to_json, probe_base_info, probe_kleidiai_microbench, probe_nnapi,
    probe_qualcomm_fastrpc_runtime, probe_qualcomm_fastrpc_safe, probe_vulkan_compute,
    vulkan_md_value, vulkan_to_json, FastRpcRuntimeProbe, KleidiBenchReport, NnapiProbeInfo,
    ProbeCollectorInfo, VulkanProbeInfo,
};

// Exact JNINativeInterface slot layout verified against Android NDK r29 `<jni.h>`:
//   17  = ExceptionClear
//   163 = NewString(JNIEnv*, const jchar*, jsize)
//   164 = GetStringLength(JNIEnv*, jstring)
//   165 = GetStringChars(JNIEnv*, jstring, jboolean*)
//   166 = ReleaseStringChars(JNIEnv*, jstring, const jchar*)
//   228 = ExceptionCheck(JNIEnv*)
#[repr(C)]
pub struct JniNativeInterface {
    _fns_0_to_16: [*const c_void; 17],
    exception_clear: unsafe extern "C" fn(*mut *const JniNativeInterface),
    _fns_18_to_162: [*const c_void; 145],
    new_string:
        unsafe extern "C" fn(*mut *const JniNativeInterface, *const u16, c_int) -> *mut c_void,
    get_string_length: unsafe extern "C" fn(*mut *const JniNativeInterface, *mut c_void) -> c_int,
    get_string_chars:
        unsafe extern "C" fn(*mut *const JniNativeInterface, *mut c_void, *mut u8) -> *const u16,
    release_string_chars:
        unsafe extern "C" fn(*mut *const JniNativeInterface, *mut c_void, *const u16),
    _fns_167_to_227: [*const c_void; 61],
    exception_check: unsafe extern "C" fn(*mut *const JniNativeInterface) -> u8,
}

const _: () = assert!(
    std::mem::offset_of!(JniNativeInterface, exception_clear) == 17 * std::mem::size_of::<*const c_void>()
);
const _: () = assert!(
    std::mem::offset_of!(JniNativeInterface, new_string) == 163 * std::mem::size_of::<*const c_void>()
);
const _: () = assert!(
    std::mem::offset_of!(JniNativeInterface, get_string_length) == 164 * std::mem::size_of::<*const c_void>()
);
const _: () = assert!(
    std::mem::offset_of!(JniNativeInterface, get_string_chars) == 165 * std::mem::size_of::<*const c_void>()
);
const _: () = assert!(
    std::mem::offset_of!(JniNativeInterface, release_string_chars) == 166 * std::mem::size_of::<*const c_void>()
);
const _: () = assert!(
    std::mem::offset_of!(JniNativeInterface, exception_check) == 228 * std::mem::size_of::<*const c_void>()
);

type JniEnv = *mut *const JniNativeInterface;
type JObject = *mut c_void;
type JString = *mut c_void;

unsafe fn has_pending_exception(env: JniEnv) -> bool {
    if env.is_null() {
        return true;
    }
    let funcs = &**env;
    (funcs.exception_check)(env) != 0
}

unsafe fn read_jstring_utf16(env: JniEnv, jstr: JString) -> Result<String, ()> {
    if env.is_null() || has_pending_exception(env) {
        return Err(());
    }
    if jstr.is_null() {
        return Ok(String::new());
    }
    let funcs = &**env;
    let len = (funcs.get_string_length)(env, jstr);
    if has_pending_exception(env) || len < 0 {
        return Err(());
    }
    if len == 0 {
        return Ok(String::new());
    }
    let chars = (funcs.get_string_chars)(env, jstr, std::ptr::null_mut());
    if chars.is_null() || has_pending_exception(env) {
        if !chars.is_null() {
            (funcs.release_string_chars)(env, jstr, chars);
        }
        return Err(());
    }
    let slice = std::slice::from_raw_parts(chars, len as usize);
    let out = String::from_utf16_lossy(slice);
    (funcs.release_string_chars)(env, jstr, chars);
    Ok(out)
}

unsafe fn to_jstring_utf16(env: JniEnv, s: &str) -> JString {
    if env.is_null() || has_pending_exception(env) {
        return std::ptr::null_mut();
    }
    let utf16: Vec<u16> = s.encode_utf16().collect();
    let Ok(len) = c_int::try_from(utf16.len()) else {
        return std::ptr::null_mut();
    };
    let funcs = &**env;
    let ptr = if utf16.is_empty() {
        std::ptr::null()
    } else {
        utf16.as_ptr()
    };
    let res = (funcs.new_string)(env, ptr, len);
    if has_pending_exception(env) {
        (funcs.exception_clear)(env);
        return std::ptr::null_mut();
    }
    res
}

fn pack_stage(a: &str, b: &str) -> String {
    let mut out = String::with_capacity(a.len() + b.len() + 1);
    out.push_str(a);
    out.push('\x1f');
    out.push_str(b);
    out
}

#[no_mangle]
pub unsafe extern "C" fn Java_io_bellbird_detect_NativeProbe_probeKleidiBench(
    env: JniEnv,
    _cls: JObject,
    budget_ms: c_int,
) -> JString {
    let ms = if budget_ms > 0 { budget_ms as u64 } else { 2000 };
    let bench = probe_kleidiai_microbench(ms);
    let packed = pack_stage(&kleidi_bench_to_json(&bench), &kleidi_bench_md_value(&bench));
    to_jstring_utf16(env, &packed)
}

/// Risky runtime `dlopen` + CDSP silicon capability step (run inside isolated `:probe` process).
/// The safe FastRPC layers are collected separately in `assembleReport` so a driver crash
/// or timeout never loses node/stat/public-lib diagnostics.
#[no_mangle]
pub unsafe extern "C" fn Java_io_bellbird_detect_NativeProbe_probeFastRpcDlopen(
    env: JniEnv,
    _cls: JObject,
) -> JString {
    let rt = probe_qualcomm_fastrpc_runtime();
    let packed = pack_stage(&rt.encode_ipc(), rt.dlopen_error_code.as_deref().unwrap_or(""));
    to_jstring_utf16(env, &packed)
}

#[no_mangle]
pub unsafe extern "C" fn Java_io_bellbird_detect_NativeProbe_probeNnapi(
    env: JniEnv,
    _cls: JObject,
    sdk_int: c_int,
) -> JString {
    let sdk = (sdk_int > 0).then_some(sdk_int as u32);
    let nnapi = probe_nnapi(sdk);
    let packed = pack_stage(&nnapi_to_json(&nnapi), &nnapi_md_value(&nnapi));
    to_jstring_utf16(env, &packed)
}

#[no_mangle]
pub unsafe extern "C" fn Java_io_bellbird_detect_NativeProbe_probeVulkan(
    env: JniEnv,
    _cls: JObject,
) -> JString {
    let vk = probe_vulkan_compute();
    let packed = pack_stage(&vulkan_to_json(&vk), &vulkan_md_value(&vk));
    to_jstring_utf16(env, &packed)
}

#[no_mangle]
pub unsafe extern "C" fn Java_io_bellbird_detect_NativeProbe_fallbackStage(
    env: JniEnv,
    _cls: JObject,
    stage_id: c_int,
    status: JString,
) -> JString {
    let Ok(st) = read_jstring_utf16(env, status) else {
        return std::ptr::null_mut();
    };
    let packed = match stage_id {
        1 => {
            let b = KleidiBenchReport::failed(&st);
            pack_stage(&kleidi_bench_to_json(&b), &kleidi_bench_md_value(&b))
        }
        2 => pack_stage(&st, &st),
        3 => {
            let n = NnapiProbeInfo::failed(&st);
            pack_stage(&nnapi_to_json(&n), &nnapi_md_value(&n))
        }
        4 => {
            let v = VulkanProbeInfo::failed(&st);
            pack_stage(&vulkan_to_json(&v), &vulkan_md_value(&v))
        }
        _ => pack_stage("{\"status\": \"unknown\"}", "unknown"),
    };
    to_jstring_utf16(env, &packed)
}

#[no_mangle]
pub unsafe extern "C" fn Java_io_bellbird_detect_NativeProbe_assembleReport(
    env: JniEnv,
    _cls: JObject,
    app_version: JString,
    bench_json: JString,
    bench_md: JString,
    dlopen_status: JString,
    dlopen_err: JString,
    nnapi_json: JString,
    nnapi_md: JString,
    vulkan_json: JString,
    vulkan_md: JString,
    audio_sample_rate_hz: c_int,
    audio_frames_per_buffer: c_int,
) -> JString {
    let Ok(ver) = read_jstring_utf16(env, app_version) else {
        return std::ptr::null_mut();
    };
    let Ok(b_json) = read_jstring_utf16(env, bench_json) else {
        return std::ptr::null_mut();
    };
    let Ok(b_md) = read_jstring_utf16(env, bench_md) else {
        return std::ptr::null_mut();
    };
    let Ok(dl_status) = read_jstring_utf16(env, dlopen_status) else {
        return std::ptr::null_mut();
    };
    let Ok(dl_err) = read_jstring_utf16(env, dlopen_err) else {
        return std::ptr::null_mut();
    };
    let Ok(n_json) = read_jstring_utf16(env, nnapi_json) else {
        return std::ptr::null_mut();
    };
    let Ok(n_md) = read_jstring_utf16(env, nnapi_md) else {
        return std::ptr::null_mut();
    };
    let Ok(v_json) = read_jstring_utf16(env, vulkan_json) else {
        return std::ptr::null_mut();
    };
    let Ok(v_md) = read_jstring_utf16(env, vulkan_md) else {
        return std::ptr::null_mut();
    };

    let collector = ProbeCollectorInfo::detect_apk(if ver.is_empty() { "0.2.0" } else { &ver });
    let (mut device, soc, cpu) = probe_base_info();
    if audio_sample_rate_hz > 0 {
        device.audio_output_sample_rate_hz = Some(audio_sample_rate_hz as u32);
    }
    if audio_frames_per_buffer > 0 {
        device.audio_output_frames_per_buffer = Some(audio_frames_per_buffer as u32);
    }
    // Safe layers (nodes, /vendor stats, public.libraries*.txt) are ALWAYS collected here
    // and combined with `:probe`'s isolated runtime dlopen + CDSP capability result.
    let rt = FastRpcRuntimeProbe::decode_ipc(
        &dl_status,
        (!dl_err.is_empty()).then_some(dl_err.as_str()),
    );
    let fastrpc = probe_qualcomm_fastrpc_safe().with_runtime_probe(rt);
    let f_json = fastrpc_to_json(&fastrpc);
    let (f_md, l_md) = fastrpc_md_values(&fastrpc);
    let readiness = compute_readiness_verdict(&soc, &cpu, &fastrpc, &v_md);

    let full_json = assemble_staged_report_json(
        &collector, &device, &soc, &cpu, &b_json, &f_json, &n_json, &v_json,
    );
    let full_md = assemble_staged_report_markdown(
        &collector, &device, &soc, &cpu, &readiness, &b_md, &f_md, &l_md, &n_md, &v_md,
    );

    let mut out = String::with_capacity(full_json.len() + full_md.len() + 1);
    out.push_str(&full_json);
    out.push('\x1f');
    out.push_str(&full_md);
    to_jstring_utf16(env, &out)
}
