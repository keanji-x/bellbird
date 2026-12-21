//! Dynamic Android `ANeuralNetworks` device enumeration via `dlopen("libneuralnetworks.so")`.

#[cfg(unix)]
use std::ffi::{c_char, c_int, c_void, CString};

#[cfg(unix)]
use super::fastrpc::{dlsym_opt, probe_dlopen_flags, read_bounded_cstr, ProbeDlHandle};
#[cfg(unix)]
use super::sanitize::sanitize_display;
#[cfg(unix)]
use super::NnapiDeviceInfo;
use super::NnapiProbeInfo;

/// Dynamic Android `ANeuralNetworks` device enumeration via `dlopen("libneuralnetworks.so")`.
pub fn probe_nnapi(sdk_int: Option<u32>) -> NnapiProbeInfo {
    let deprecated_on_android_15 = sdk_int.is_some_and(|v| v >= 35);
    #[cfg(not(unix))]
    {
        return NnapiProbeInfo {
            status: "unsupported".to_string(),
            deprecated_on_android_15,
            devices: Vec::new(),
        };
    }
    #[cfg(unix)]
    {
        let Ok(c_lib) = CString::new("libneuralnetworks.so") else {
            return NnapiProbeInfo::failed("other");
        };
        let raw = unsafe { libc::dlopen(c_lib.as_ptr(), probe_dlopen_flags()) };
        if raw.is_null() {
            return NnapiProbeInfo {
                status: "unavailable".to_string(),
                deprecated_on_android_15,
                devices: Vec::new(),
            };
        }
        let guard = ProbeDlHandle(raw);

        type FnGetDeviceCount = unsafe extern "C" fn(*mut u32) -> c_int;
        type FnGetDevice = unsafe extern "C" fn(u32, *mut *mut c_void) -> c_int;
        type FnGetName = unsafe extern "C" fn(*const c_void, *mut *const c_char) -> c_int;
        type FnGetVersion = unsafe extern "C" fn(*const c_void, *mut *const c_char) -> c_int;
        type FnGetType = unsafe extern "C" fn(*const c_void, *mut i32) -> c_int;
        type FnGetFeatureLevel = unsafe extern "C" fn(*const c_void, *mut i64) -> c_int;

        let Some(get_count) = (unsafe { dlsym_opt::<FnGetDeviceCount>(guard.0, "ANeuralNetworks_getDeviceCount") }) else {
            return NnapiProbeInfo {
                status: "symbols_missing".to_string(),
                deprecated_on_android_15,
                devices: Vec::new(),
            };
        };
        let Some(get_device) = (unsafe { dlsym_opt::<FnGetDevice>(guard.0, "ANeuralNetworks_getDevice") }) else {
            return NnapiProbeInfo {
                status: "symbols_missing".to_string(),
                deprecated_on_android_15,
                devices: Vec::new(),
            };
        };
        let get_name = unsafe { dlsym_opt::<FnGetName>(guard.0, "ANeuralNetworksDevice_getName") };
        let get_ver =
            unsafe { dlsym_opt::<FnGetVersion>(guard.0, "ANeuralNetworksDevice_getVersion") };
        let get_type = unsafe { dlsym_opt::<FnGetType>(guard.0, "ANeuralNetworksDevice_getType") };
        let get_fl = unsafe {
            dlsym_opt::<FnGetFeatureLevel>(guard.0, "ANeuralNetworksDevice_getFeatureLevel")
        };

        let mut count: u32 = 0;
        if unsafe { get_count(&mut count) } != 0 {
            return NnapiProbeInfo {
                status: "query_failed".to_string(),
                deprecated_on_android_15,
                devices: Vec::new(),
            };
        }
        let capped = count.min(32);
        let mut devices = Vec::with_capacity(capped as usize);
        for idx in 0..capped {
            let mut dev: *mut c_void = std::ptr::null_mut();
            if unsafe { get_device(idx, &mut dev) } != 0 || dev.is_null() {
                continue;
            }
            let name = get_name
                .and_then(|f| {
                    let mut p: *const c_char = std::ptr::null();
                    if unsafe { f(dev, &mut p) } == 0 && !p.is_null() {
                        let raw = unsafe { read_bounded_cstr(p, 256) }?;
                        Some(sanitize_display(&raw, 64))
                    } else {
                        None
                    }
                })
                .unwrap_or_else(|| "unknown".to_string());
            let version = get_ver
                .and_then(|f| {
                    let mut p: *const c_char = std::ptr::null();
                    if unsafe { f(dev, &mut p) } == 0 && !p.is_null() {
                        let raw = unsafe { read_bounded_cstr(p, 256) }?;
                        Some(sanitize_display(&raw, 48))
                    } else {
                        None
                    }
                })
                .unwrap_or_else(|| "unknown".to_string());
            let device_type = get_type
                .and_then(|f| {
                    let mut ty: i32 = 0;
                    if unsafe { f(dev, &mut ty) } == 0 {
                        Some(match ty {
                            1 => "OTHER".to_string(),
                            2 => "CPU".to_string(),
                            3 => "GPU".to_string(),
                            4 => "ACCELERATOR".to_string(),
                            other => format!("UNKNOWN({other})"),
                        })
                    } else {
                        None
                    }
                })
                .unwrap_or_else(|| "UNKNOWN".to_string());
            let feature_level = get_fl.and_then(|f| {
                let mut fl: i64 = 0;
                if unsafe { f(dev, &mut fl) } == 0 {
                    Some(fl)
                } else {
                    None
                }
            });
            devices.push(NnapiDeviceInfo {
                name,
                version,
                device_type,
                feature_level,
            });
        }

        NnapiProbeInfo {
            status: "ok".to_string(),
            deprecated_on_android_15,
            devices,
        }
    }
}
