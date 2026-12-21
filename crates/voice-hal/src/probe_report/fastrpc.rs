//! Qualcomm FastRPC / Hexagon CDSP silicon probe & shared `dlopen` helpers.

#[cfg(unix)]
use std::ffi::{c_char, c_int, c_void, CStr, CString};

use super::sanitize::sanitize_token;
use super::{FastRpcProbeInfo, FastRpcRuntimeProbe, PathAccessStatus};

/// Safe read-only FastRPC layers (nodes, `/vendor/lib64/libcdsprpc.so` stat, `/vendor/dsp/cdsp`, and public libs).
/// Never invokes `dlopen`, so these results survive even if `dlopen("libcdsprpc.so")` crashes.
pub fn probe_qualcomm_fastrpc_safe() -> FastRpcProbeInfo {
    let node_paths = [
        "/dev/adsprpc-smd",
        "/dev/fastrpc-cdsp",
        "/dev/fastrpc-cdsp-secure",
        "/dev/adsprpc-smd-secure",
    ];
    let nodes: Vec<(String, PathAccessStatus)> = node_paths
        .iter()
        .map(|&p| (p.to_string(), check_path_access(p)))
        .collect();
    let vendor_libcdsprpc_stat = check_path_access("/vendor/lib64/libcdsprpc.so");
    let vendor_dsp_cdsp_stat = check_path_access("/vendor/dsp/cdsp");
    let (public_libs_status, vendor_public_libs) = scan_vendor_public_libraries();

    FastRpcProbeInfo {
        status: "ok".to_string(),
        nodes,
        vendor_libcdsprpc_stat,
        vendor_dsp_cdsp_stat,
        dlopen_libcdsprpc_status: "pending".to_string(),
        dlopen_error_code: None,
        cdsp_hexagon_arch: None,
        cdsp_arch_ver_hex: None,
        cdsp_vtcm_mb: None,
        cdsp_hvx_128b_units: None,
        cdsp_unsigned_pd: None,
        opencl_dlopen_status: "pending".to_string(),
        mtk_neuron_dlopen_status: "pending".to_string(),
        public_libs_status,
        vendor_public_libs,
    }
}

/// Decode Qualcomm FastRPC `ARCH_VER` capability register low byte (BCD-encoded Hexagon ISA version).
/// E.g., `0x1008c69` (SM8475) -> `Some(69)`, `0x8c79` (SM8750) -> `Some(79)`.
pub fn decode_hexagon_arch_ver(raw: u32) -> Option<u16> {
    if raw == 0 {
        return None;
    }
    let low = (raw & 0xff) as u8;
    let hi = low >> 4;
    let lo = low & 0x0f;
    if hi > 9 || lo > 9 {
        return None;
    }
    let arch = u16::from(hi) * 10 + u16::from(lo);
    (60..=99).contains(&arch).then_some(arch)
}

/// Separate risky `dlopen("libcdsprpc.so")` sandbox check (run inside `:probe` in APK).
pub fn probe_qualcomm_fastrpc_dlopen() -> (String, Option<String>) {
    probe_dlopen_sanitized("libcdsprpc.so")
}

/// Full isolated runtime library & Qualcomm CDSP silicon capability probe (run inside `:probe`).
///
/// Queries `libcdsprpc.so` via `dlopen` + `dlsym("remote_handle_control")` (`DSPRPC_GET_DSP_INFO = 2`,
/// `CDSP_DOMAIN_ID = 3`) to read real Hexagon `ARCH_VER`, `VTCM`, `HVX_128B`, and `UNSIGNED_PD` directly
/// from silicon with zero vendor SDK static linking, plus checks `libOpenCL.so` & MediaTek Neuron `dlopen`.
pub fn probe_qualcomm_fastrpc_runtime() -> FastRpcRuntimeProbe {
    let mut cdsp_hexagon_arch = None;
    let mut cdsp_arch_ver_hex = None;
    let mut cdsp_vtcm_mb = None;
    let mut cdsp_hvx_128b_units = None;
    let mut cdsp_unsigned_pd = None;

    let (dlopen_status, dlopen_error_code) = {
        #[cfg(unix)]
        {
            let Ok(c_name) = CString::new("libcdsprpc.so") else {
                return FastRpcRuntimeProbe::failed("invalid_soname");
            };
            let raw = unsafe { libc::dlopen(c_name.as_ptr(), probe_dlopen_flags()) };
            if !raw.is_null() {
                let guard = ProbeDlHandle(raw);
                #[repr(C)]
                struct RemoteDspCapability {
                    domain: u32,
                    attribute_id: u32,
                    capability: u32,
                }
                type FnRemoteHandleControl =
                    unsafe extern "C" fn(u32, *mut c_void, u32) -> c_int;
                const DSPRPC_GET_DSP_INFO: u32 = 2;
                const CDSP_DOMAIN_ID: u32 = 3;
                const ATTR_UNSIGNED_PD_SUPPORT: u32 = 1;
                const ATTR_HVX_SUPPORT_128B: u32 = 3;
                const ATTR_VTCM_PAGE: u32 = 4;
                const ATTR_VTCM_COUNT: u32 = 5;
                const ATTR_ARCH_VER: u32 = 6;

                if let Some(ctrl) =
                    unsafe { dlsym_opt::<FnRemoteHandleControl>(guard.0, "remote_handle_control") }
                {
                    let query = |attr: u32| -> Option<u32> {
                        let mut cap = RemoteDspCapability {
                            domain: CDSP_DOMAIN_ID,
                            attribute_id: attr,
                            capability: 0,
                        };
                        let rc = unsafe {
                            ctrl(
                                DSPRPC_GET_DSP_INFO,
                                (&mut cap as *mut RemoteDspCapability).cast(),
                                std::mem::size_of::<RemoteDspCapability>() as u32,
                            )
                        };
                        (rc == 0).then_some(cap.capability)
                    };
                    if let Some(v) = query(ATTR_UNSIGNED_PD_SUPPORT) {
                        cdsp_unsigned_pd = Some(v != 0);
                    }
                    if let Some(v) = query(ATTR_HVX_SUPPORT_128B) {
                        if v > 0 {
                            cdsp_hvx_128b_units = Some(v);
                        }
                    }
                    if let (Some(page), Some(count)) =
                        (query(ATTR_VTCM_PAGE), query(ATTR_VTCM_COUNT))
                    {
                        let total_bytes = u64::from(page).saturating_mul(u64::from(count));
                        if total_bytes >= 1024 * 1024 {
                            cdsp_vtcm_mb = Some((total_bytes / (1024 * 1024)) as u32);
                        }
                    }
                    if let Some(raw_arch) = query(ATTR_ARCH_VER) {
                        if raw_arch != 0 {
                            cdsp_arch_ver_hex = Some(format!("0x{raw_arch:x}"));
                            cdsp_hexagon_arch = decode_hexagon_arch_ver(raw_arch);
                        }
                    }
                }
                ("ok".to_string(), None)
            } else {
                classify_dlerror()
            }
        }
        #[cfg(not(unix))]
        {
            ("unsupported".to_string(), Some("non_unix".to_string()))
        }
    };

    let (opencl_dlopen_status, _) = probe_dlopen_sanitized("libOpenCL.so");
    let mtk_neuron_dlopen_status = select_mtk_neuron_probe_status(|lib| probe_dlopen_sanitized(lib).0);

    FastRpcRuntimeProbe {
        dlopen_status,
        dlopen_error_code,
        cdsp_hexagon_arch,
        cdsp_arch_ver_hex,
        cdsp_vtcm_mb,
        cdsp_hvx_128b_units,
        cdsp_unsigned_pd,
        opencl_dlopen_status,
        mtk_neuron_dlopen_status,
    }
}

const MTK_NEURON_ADAPTER_LIBS: &[&str] = &[
    "libneuronusdk_adapter.mtk.so",
    "libneuron_adapter_mgvi.so",
    "libneuron_adapter.so",
];

const MTK_NEURON_RUNTIME_LIBS: &[&str] = &[
    "libneuron_runtime.8.so",
    "libneuron_runtime.7.so",
    "libneuron_runtime.6.so",
];

pub(super) fn select_mtk_neuron_probe_status<F>(mut probe_fn: F) -> String
where
    F: FnMut(&str) -> String,
{
    let mut first_non_missing: Option<String> = None;
    for &lib in MTK_NEURON_ADAPTER_LIBS {
        let status = probe_fn(lib);
        if status == "ok" {
            return "ok".to_string();
        }
        if status != "not_found" && first_non_missing.is_none() {
            first_non_missing = Some(status);
        }
    }
    for &lib in MTK_NEURON_RUNTIME_LIBS {
        let status = probe_fn(lib);
        if status == "ok" {
            return "runtime_only".to_string();
        }
        if status != "not_found" && first_non_missing.is_none() {
            first_non_missing = Some(status);
        }
    }
    first_non_missing.unwrap_or_else(|| "not_found".to_string())
}

/// Full Qualcomm FastRPC + CDSP silicon + cross-vendor runtime probe.
pub fn probe_qualcomm_fastrpc() -> FastRpcProbeInfo {
    let safe = probe_qualcomm_fastrpc_safe();
    let rt = probe_qualcomm_fastrpc_runtime();
    safe.with_runtime_probe(rt)
}

fn check_path_access(path: &str) -> PathAccessStatus {
    #[cfg(unix)]
    {
        let Ok(cstr) = CString::new(path) else {
            return PathAccessStatus::Other;
        };
        let rc = unsafe { libc::access(cstr.as_ptr(), libc::R_OK) };
        if rc == 0 {
            return PathAccessStatus::Ok;
        }
        match std::io::Error::last_os_error().raw_os_error() {
            Some(libc::EACCES) | Some(libc::EPERM) => PathAccessStatus::Denied,
            Some(libc::ENOENT) => PathAccessStatus::NotFound,
            _ => PathAccessStatus::Other,
        }
    }
    #[cfg(not(unix))]
    {
        let _ = path;
        PathAccessStatus::Other
    }
}

#[cfg(unix)]
pub(super) fn probe_dlopen_flags() -> c_int {
    // Pin OEM vendor/driver DSOs (FastRPC, NNAPI, Vulkan/Adreno ICD) in memory until
    // process teardown (`RTLD_NODELETE`) so `pthread_key_create` TLS destructors registered
    // by vendor libraries never jump into unmapped `.text` (`SEGV_ACCERR`) when a worker
    // thread exits after `dlclose()`.
    #[cfg(any(target_os = "android", target_os = "linux"))]
    {
        libc::RTLD_NOW | libc::RTLD_LOCAL | libc::RTLD_NODELETE
    }
    #[cfg(not(any(target_os = "android", target_os = "linux")))]
    {
        libc::RTLD_NOW | libc::RTLD_LOCAL
    }
}

#[cfg(unix)]
pub(super) struct ProbeDlHandle(pub(super) *mut c_void);

#[cfg(unix)]
impl Drop for ProbeDlHandle {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe {
                libc::dlclose(self.0);
            }
            self.0 = std::ptr::null_mut();
        }
    }
}

#[cfg(unix)]
fn classify_dlerror() -> (String, Option<String>) {
    let err_ptr = unsafe { libc::dlerror() };
    let err_msg = if err_ptr.is_null() {
        String::new()
    } else {
        unsafe { CStr::from_ptr(err_ptr) }
            .to_string_lossy()
            .to_ascii_lowercase()
    };
    if err_msg.contains("not accessible for the namespace") {
        ("denied".to_string(), Some("linker_namespace_denied".to_string()))
    } else if err_msg.contains("permission denied") || err_msg.contains("eacces") {
        ("denied".to_string(), Some("permission_denied".to_string()))
    } else if err_msg.contains("not found") || err_msg.contains("no such file") {
        ("not_found".to_string(), Some("library_not_found".to_string()))
    } else if err_msg.contains("cannot locate symbol") || err_msg.contains("undefined symbol") {
        ("symbol_error".to_string(), Some("unresolved_symbol".to_string()))
    } else {
        ("other".to_string(), Some("dlopen_failed".to_string()))
    }
}

fn probe_dlopen_sanitized(soname: &str) -> (String, Option<String>) {
    #[cfg(unix)]
    {
        let Ok(c_name) = CString::new(soname) else {
            return ("other".to_string(), Some("invalid_soname".to_string()));
        };
        let raw = unsafe { libc::dlopen(c_name.as_ptr(), probe_dlopen_flags()) };
        if !raw.is_null() {
            let _guard = ProbeDlHandle(raw);
            return ("ok".to_string(), None);
        }
        classify_dlerror()
    }
    #[cfg(not(unix))]
    {
        let _ = soname;
        ("unsupported".to_string(), Some("non_unix".to_string()))
    }
}

/// Allowlist filter for `/vendor/etc/public.libraries*.txt` (NPU / DSP / GPU libs only).
pub fn filter_vendor_public_lib_lines(content: &str) -> Vec<String> {
    const ALLOW_PREFIXES: &[&str] = &[
        "libcdsprpc",
        "libadsprpc",
        "libsdsprpc",
        "libqnn",
        "libsnpe",
        "libneuron",
        "libapu",
        "libmtk",
        "libhiai",
        "libenn",
        "libedgetpu",
        "liblitert",
        "libopencl",
        "libvulkan",
        "libhexagon",
        "libfastcv",
    ];
    let mut out = Vec::new();
    for raw_line in content.lines() {
        let line = raw_line.split('#').next().unwrap_or("").trim();
        let token = line.split_whitespace().next().unwrap_or("");
        if token.is_empty() || token.contains('/') || token.contains('\\') || token.contains("..") {
            continue;
        }
        let lower = token.to_ascii_lowercase();
        if ALLOW_PREFIXES.iter().any(|p| lower.starts_with(p)) {
            let clean = sanitize_token(token, 48);
            if !clean.is_empty() && !out.contains(&clean) {
                out.push(clean);
            }
        }
    }
    out.sort();
    out
}

fn scan_vendor_public_libraries() -> (String, Vec<String>) {
    let mut combined = String::new();
    let mut read_ok = 0usize;
    let mut read_err = 0usize;
    let mut dir_denied = false;

    match std::fs::read_dir("/vendor/etc") {
        Ok(entries) => {
            let mut paths = Vec::new();
            for entry in entries.flatten() {
                let name = entry.file_name();
                let s = name.to_string_lossy();
                if s == "public.libraries.txt"
                    || (s.starts_with("public.libraries-") && s.ends_with(".txt"))
                {
                    paths.push(entry.path());
                }
            }
            paths.sort();
            for p in paths {
                match std::fs::read_to_string(&p) {
                    Ok(text) => {
                        combined.push_str(&text);
                        combined.push('\n');
                        read_ok += 1;
                    }
                    Err(_) => read_err += 1,
                }
            }
        }
        Err(e) => {
            if e.kind() == std::io::ErrorKind::PermissionDenied {
                dir_denied = true;
            }
            // Even if `/vendor/etc` directory listing is denied by SELinux, directly reading
            // `/vendor/etc/public.libraries.txt` often succeeds in `untrusted_app`.
            match std::fs::read_to_string("/vendor/etc/public.libraries.txt") {
                Ok(text) => {
                    combined.push_str(&text);
                    combined.push('\n');
                    read_ok += 1;
                }
                Err(fe) if fe.kind() == std::io::ErrorKind::NotFound => {}
                Err(_) => read_err += 1,
            }
        }
    }

    let status = if read_ok > 0 && read_err == 0 && !dir_denied {
        "ok"
    } else if read_ok > 0 {
        "partial"
    } else if dir_denied {
        "dir_denied"
    } else if read_err > 0 {
        "read_error"
    } else {
        "not_found"
    };
    (status.to_string(), filter_vendor_public_lib_lines(&combined))
}

#[cfg(unix)]
pub(super) unsafe fn read_bounded_cstr(ptr: *const c_char, max_bytes: usize) -> Option<String> {
    if ptr.is_null() {
        return None;
    }
    let len = libc::strnlen(ptr, max_bytes);
    if len == max_bytes {
        return Some("unterminated".to_string());
    }
    let bytes = std::slice::from_raw_parts(ptr as *const u8, len);
    Some(String::from_utf8_lossy(bytes).into_owned())
}

#[cfg(unix)]
pub(super) unsafe fn dlsym_opt<T: Copy>(handle: *mut c_void, name: &str) -> Option<T> {
    let c_name = CString::new(name).ok()?;
    let ptr = libc::dlsym(handle, c_name.as_ptr());
    if ptr.is_null() {
        return None;
    }
    Some(std::mem::transmute_copy(&ptr))
}
