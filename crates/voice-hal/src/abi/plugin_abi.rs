//! Safe Rust FFI bindings and lazy `dlopen` loader for `voice_accel_plugin.h` (`v3`).
//!
//! Core `libvoice_engine.so` never links vendor NPU SDKs directly; optional accelerator
//! plugins (`libvoice_plugin_<backend>.so`) are loaded lazily at runtime via this 6-function
//! versioned C-ABI (`*_v3`) and gracefully fall back to CPU whenever unavailable.

use std::collections::HashSet;
use std::ffi::{c_char, c_void, CStr, CString};
use std::mem::{offset_of, size_of};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

pub const VOICE_ACCEL_ABI_VERSION: u32 = 3;
pub const VOICE_ACCEL_DIAG_EXT_VERSION: u16 = 1;
pub const VOICE_ACCEL_DIAG_UNKNOWN_COUNT: u32 = u32::MAX;

/// Pure numeric diagnostic event matching `VoiceAccelDiagEvent` in `voice_accel_diag_ext.h`.
#[derive(Debug, Clone, Copy, Default)]
#[repr(C)]
pub struct RawVoiceAccelDiagEvent {
    pub version: u16,
    pub backend: u8,
    pub step: u8,
    pub is_failure: u8,
    pub dispatch_present: u8,
    pub selected_adapter: u8,
    pub reserved: u8,
    pub accel_status: i32,
    pub vendor_status: i32,
    pub delegated_nodes: u32,
    pub total_nodes: u32,
    pub probe_attempted_bits: u32,
    pub probe_success_bits: u32,
}

const _: () = {
    assert!(size_of::<RawVoiceAccelDiagEvent>() == 32);
};

/// Pure-numeric, allocation-free, lock-free, non-unwinding diagnostic sink callback.
pub type VoiceAccelDiagSinkFn = unsafe extern "C" fn(*const RawVoiceAccelDiagEvent);

static DIAG_SINK: AtomicUsize = AtomicUsize::new(0);

/// Register a process-global diagnostic sink callback passed to plugins that export
/// the optional `voice_accel_set_diag_sink_v3` symbol.
pub fn register_diag_sink(sink: VoiceAccelDiagSinkFn) {
    DIAG_SINK.store(sink as *const () as usize, Ordering::Release);
}

/// Return the currently registered diagnostic sink callback, if any.
pub fn current_diag_sink() -> Option<VoiceAccelDiagSinkFn> {
    let raw = DIAG_SINK.load(Ordering::Acquire);
    if raw == 0 {
        None
    } else {
        // Safety: only valid `VoiceAccelDiagSinkFn` pointers are stored by `register_diag_sink`.
        Some(unsafe { std::mem::transmute::<usize, VoiceAccelDiagSinkFn>(raw) })
    }
}

pub const VOICE_ACCEL_OK: i32 = 0;
pub const VOICE_ACCEL_ERR_INVALID: i32 = -1;
pub const VOICE_ACCEL_ERR_UNSUP: i32 = -2;
pub const VOICE_ACCEL_ERR_IO: i32 = -3;
pub const VOICE_ACCEL_ERR_RUNTIME: i32 = -4;

pub const VOICE_ACCEL_FLAG_BALANCED: u32 = 1 << 0;
pub const VOICE_ACCEL_FLAG_ZERO_COPY: u32 = 1 << 1;
pub const VOICE_ACCEL_FLAG_PREPARE: u32 = 1 << 2;
pub const VOICE_ACCEL_FLAG_NATIVE_W4A16: u32 = 1 << 3;
pub const VOICE_ACCEL_KNOWN_FLAGS_MASK: u32 = VOICE_ACCEL_FLAG_BALANCED
    | VOICE_ACCEL_FLAG_ZERO_COPY
    | VOICE_ACCEL_FLAG_PREPARE
    | VOICE_ACCEL_FLAG_NATIVE_W4A16;

/// Hard upper bound on `max_batch` accepted from an external plugin before host scratch allocation.
pub const MAX_PLUGIN_BATCH: u32 = 64;

pub const QNN_PLUGIN_FILENAME: &str = "libvoice_plugin_qnn.so";

/// Ordered backend discovery priority for co-located `libvoice_plugin_<backend>.so` binaries.
pub const DEFAULT_PLUGIN_BACKENDS: &[&str] = &["qnn", "litert", "vulkan"];

/// Build canonical shared library filename `libvoice_plugin_<backend_id>.so`.
pub fn plugin_filename_for_backend(backend_id: &str) -> Result<String, String> {
    if !is_valid_backend_id(backend_id) {
        return Err(format!("invalid backend_id `{backend_id}`"));
    }
    Ok(format!("libvoice_plugin_{backend_id}.so"))
}

/// Validate a fixed-width ASCII `backend_id` (`[a-z0-9_]+`, 1..=23 bytes).
pub fn is_valid_backend_id(s: &str) -> bool {
    !s.is_empty()
        && s.len() < 24
        && s.bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
}

/// Validate a `target_tag` (`<backend_id>:<subtag>`, 3..=31 bytes, strict ASCII, no path separators).
pub fn is_valid_target_tag(tag: &str) -> bool {
    if tag.is_empty() || tag.len() >= 32 {
        return false;
    }
    let Some((backend, subtag)) = tag.split_once(':') else {
        return false;
    };
    if !is_valid_backend_id(backend) || subtag.is_empty() || subtag.contains("..") {
        return false;
    }
    subtag.bytes().all(|b| {
        b.is_ascii_lowercase()
            || b.is_ascii_digit()
            || matches!(b, b'_' | b'.' | b'-')
    })
}

/// Validate a human-readable `backend_name` (1..=31 bytes, printable non-whitespace ASCII,
/// no path separators or control characters).
pub fn is_valid_backend_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() < 32
        && !name.contains("..")
        && name.bytes().all(|b| {
            b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.' | b':')
        })
}

/// Parse Qualcomm Hexagon generation from a `"qnn:vNN"` target tag.
pub fn parse_qnn_target_arch(target_tag: &str) -> Option<u16> {
    let suffix = target_tag.strip_prefix("qnn:v")?;
    if suffix.is_empty() || !suffix.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let arch = suffix.parse::<u16>().ok()?;
    if arch > 0 {
        Some(arch)
    } else {
        None
    }
}

/// Discover candidate `(backend_id, so_path)` pairs inside `plugin_dir` in priority order.
///
/// Known backends in `priority_order` are checked first; any additional valid
/// `libvoice_plugin_<backend>.so` files in `plugin_dir` are appended in deterministic lexical order.
pub fn discover_plugin_candidates(
    plugin_dir: &Path,
    priority_order: &[&str],
) -> Vec<(String, PathBuf)> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();

    for &backend in priority_order {
        if !is_valid_backend_id(backend) || !seen.insert(backend.to_string()) {
            continue;
        }
        let candidate = plugin_dir.join(format!("libvoice_plugin_{backend}.so"));
        if candidate.is_file() {
            out.push((backend.to_string(), candidate));
        }
    }

    if let Ok(entries) = std::fs::read_dir(plugin_dir) {
        let mut extras: Vec<(String, PathBuf)> = Vec::new();
        for entry in entries.flatten() {
            let path = entry.path();
            if !path.is_file() {
                continue;
            }
            let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            let Some(rest) = name.strip_prefix("libvoice_plugin_") else {
                continue;
            };
            let Some(backend) = rest.strip_suffix(".so") else {
                continue;
            };
            if is_valid_backend_id(backend) && seen.insert(backend.to_string()) {
                extras.push((backend.to_string(), path));
            }
        }
        extras.sort_by(|a, b| a.0.cmp(&b.0));
        out.extend(extras);
    }

    out
}

/// Discover the directory containing the currently loaded `libvoice_engine.so` (Android's
/// `nativeLibraryDir`) when at least one sibling `libvoice_plugin_<backend>.so` is packaged
/// alongside it.
///
/// Avoids mutating process-global environment variables (`Os.setenv`) from multithreaded Android
/// apps. Returns `None` on non-Android targets (CLI and tests pass an explicit `plugin_dir`).
#[cfg(target_os = "android")]
pub fn discover_sibling_plugin_dir() -> Option<PathBuf> {
    use std::os::unix::ffi::OsStrExt;

    let mut info = std::mem::MaybeUninit::<libc::Dl_info>::zeroed();
    let addr = discover_sibling_plugin_dir as *const () as *const c_void;
    // Safety: `addr` is a valid code address inside this shared object and `info` points to
    // writable stack storage for `libc::Dl_info`.
    let rc = unsafe { libc::dladdr(addr, info.as_mut_ptr()) };
    if rc == 0 {
        return None;
    }
    // Safety: `dladdr` returned non-zero, so `info` is initialized.
    let info = unsafe { info.assume_init() };
    if info.dli_fname.is_null() {
        return None;
    }
    // Safety: `dli_fname` is a non-null, NUL-terminated path owned by the dynamic linker.
    let fname = unsafe { CStr::from_ptr(info.dli_fname) };
    let dir = Path::new(std::ffi::OsStr::from_bytes(fname.to_bytes())).parent()?;
    if !discover_plugin_candidates(dir, DEFAULT_PLUGIN_BACKENDS).is_empty() {
        Some(dir.to_path_buf())
    } else {
        None
    }
}

/// Non-Android stub: returns `None` so CLI and tests pass an explicit `plugin_dir`.
#[cfg(not(target_os = "android"))]
pub fn discover_sibling_plugin_dir() -> Option<PathBuf> {
    None
}

/// Performance hint matching `VOICE_PERF_*` in `voice_accel_plugin.h`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u32)]
pub enum AccelPerfHint {
    Burst = 0,
    #[default]
    Sustained = 1,
    Balanced = 2,
    Eco = 3,
}

impl AccelPerfHint {
    pub const fn as_u32(self) -> u32 {
        self as u32
    }

    pub fn from_str_name(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "burst" => Some(Self::Burst),
            "sustained" => Some(Self::Sustained),
            "balanced" => Some(Self::Balanced),
            "eco" => Some(Self::Eco),
            _ => None,
        }
    }
}

/// Raw C-ABI struct matching `VoiceAccelInfo` in `voice_accel_plugin.h` (104 bytes).
#[derive(Debug, Clone, Copy, Default)]
#[repr(C)]
pub struct RawVoiceAccelInfo {
    pub abi_version: u32,
    pub max_batch: u32,
    pub flags: u32,
    pub reserved: u32,
    pub backend_id: [c_char; 24],
    pub target_tag: [c_char; 32],
    pub backend_name: [c_char; 32],
}

/// Safe validated accelerator capability metadata returned by `voice_accel_probe_v3`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AccelInfo {
    pub abi_version: u32,
    pub max_batch: u32,
    pub flags: u32,
    pub backend_id: String,
    pub target_tag: String,
    pub backend_name: String,
}

fn decode_c_fixed_ascii<const N: usize>(field_name: &str, buf: &[c_char; N]) -> Result<String, String> {
    let nul_pos = buf
        .iter()
        .position(|&c| c == 0)
        .ok_or_else(|| format!("plugin `{field_name}` is missing NUL terminator"))?;
    let bytes: Vec<u8> = buf[..nul_pos].iter().map(|&c| c as u8).collect();
    if !bytes.is_ascii() {
        return Err(format!("plugin `{field_name}` contains non-ASCII bytes"));
    }
    String::from_utf8(bytes).map_err(|_| format!("plugin `{field_name}` is not valid UTF-8"))
}

fn encode_c_fixed_ascii<const N: usize>(field_name: &str, s: &str) -> Result<[c_char; N], String> {
    if !s.is_ascii() || s.as_bytes().contains(&0) {
        return Err(format!("`{field_name}` must be NUL-free ASCII"));
    }
    if s.len() >= N {
        return Err(format!(
            "`{field_name}` length {} exceeds fixed buffer capacity {}",
            s.len(),
            N - 1
        ));
    }
    let mut out = [0 as c_char; N];
    for (dst, &b) in out.iter_mut().zip(s.as_bytes().iter()) {
        *dst = b as c_char;
    }
    Ok(out)
}

impl AccelInfo {
    /// Validate and convert a raw `VoiceAccelInfo` returned by `voice_accel_probe_v3`.
    pub fn validate_raw(raw: &RawVoiceAccelInfo) -> Result<Self, String> {
        if raw.abi_version != VOICE_ACCEL_ABI_VERSION {
            return Err(format!(
                "unsupported plugin ABI version {} (expected {})",
                raw.abi_version, VOICE_ACCEL_ABI_VERSION
            ));
        }
        if raw.reserved != 0 {
            return Err(format!(
                "plugin reported non-zero VoiceAccelInfo.reserved={}",
                raw.reserved
            ));
        }
        if (raw.flags & !VOICE_ACCEL_KNOWN_FLAGS_MASK) != 0 {
            return Err(format!(
                "plugin reported unknown VoiceAccelInfo.flags=0x{:08x}",
                raw.flags
            ));
        }
        if raw.max_batch == 0 || raw.max_batch > MAX_PLUGIN_BATCH {
            return Err(format!(
                "plugin reported invalid max_batch={} (allowed 1..={MAX_PLUGIN_BATCH})",
                raw.max_batch
            ));
        }
        let backend_id = decode_c_fixed_ascii("backend_id", &raw.backend_id)?;
        if !is_valid_backend_id(&backend_id) {
            return Err(format!("plugin reported invalid backend_id `{backend_id}`"));
        }
        let target_tag = decode_c_fixed_ascii("target_tag", &raw.target_tag)?;
        if !is_valid_target_tag(&target_tag) {
            return Err(format!("plugin reported invalid target_tag `{target_tag}`"));
        }
        let tag_prefix = target_tag.split(':').next().unwrap_or("");
        if tag_prefix != backend_id {
            return Err(format!(
                "plugin target_tag `{target_tag}` prefix `{tag_prefix}` does not match backend_id `{backend_id}`"
            ));
        }
        let backend_name = decode_c_fixed_ascii("backend_name", &raw.backend_name)?;
        if !is_valid_backend_name(&backend_name) {
            return Err(format!(
                "plugin reported invalid backend_name `{backend_name}`"
            ));
        }
        Ok(Self {
            abi_version: raw.abi_version,
            max_batch: raw.max_batch,
            flags: raw.flags,
            backend_id,
            target_tag,
            backend_name,
        })
    }

    pub const fn supports_balanced(&self) -> bool {
        (self.flags & VOICE_ACCEL_FLAG_BALANCED) != 0
    }

    pub const fn supports_prepare(&self) -> bool {
        (self.flags & VOICE_ACCEL_FLAG_PREPARE) != 0
    }

    pub const fn supports_native_w4a16(&self) -> bool {
        (self.flags & VOICE_ACCEL_FLAG_NATIVE_W4A16) != 0
    }

    /// Extract numeric Hexagon arch when `target_tag` is `"qnn:vNN"`.
    pub fn hexagon_arch(&self) -> Option<u16> {
        parse_qnn_target_arch(&self.target_tag)
    }
}

/// Safe borrowed input tensor descriptor for [`AccelSubgraphHandle::run`].
///
/// Guarantees valid NUL-terminated `name`, live slice storage, and exact element-count validation
/// before crossing the C-ABI boundary.
#[derive(Debug, Clone, Copy)]
pub struct TensorIn<'a> {
    pub name: &'a CStr,
    pub data: &'a [f32],
    pub rank: u32,
    pub dims: [u32; 4],
}

impl<'a> TensorIn<'a> {
    pub const fn new(name: &'a CStr, data: &'a [f32], rank: u32, dims: [u32; 4]) -> Self {
        Self {
            name,
            data,
            rank,
            dims,
        }
    }
}

/// Safe borrowed mutable output tensor descriptor for [`AccelSubgraphHandle::run`].
///
/// Guarantees exclusive mutable access to `data`, valid NUL-terminated `name`, and exact
/// element-count validation before crossing the C-ABI boundary.
#[derive(Debug)]
pub struct TensorOut<'a> {
    pub name: &'a CStr,
    pub data: &'a mut [f32],
    pub rank: u32,
    pub dims: [u32; 4],
}

impl<'a> TensorOut<'a> {
    pub fn new(name: &'a CStr, data: &'a mut [f32], rank: u32, dims: [u32; 4]) -> Self {
        Self {
            name,
            data,
            rank,
            dims,
        }
    }
}

/// Raw C-ABI struct matching `VoiceTensorIn` in `voice_accel_plugin.h`.
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct AccelTensorIn {
    pub name: *const c_char,
    pub data: *const f32,
    pub rank: u32,
    pub dims: [u32; 4],
}

/// Raw C-ABI struct matching `VoiceTensorOut` in `voice_accel_plugin.h`.
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct AccelTensorOut {
    pub name: *const c_char,
    pub data: *mut f32,
    pub rank: u32,
    pub dims: [u32; 4],
}

/// Raw C-ABI struct matching `VoiceAccelOpenConfig` in `voice_accel_plugin.h` (48 bytes).
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct AccelOpenConfig {
    pub abi_version: u32,
    pub initial_perf_hint: u32,
    pub flags: u32,
    pub reserved: u32,
    pub target_tag: [c_char; 32],
}

impl AccelOpenConfig {
    pub fn new(target_tag: &str, initial_perf_hint: AccelPerfHint) -> Result<Self, String> {
        if !is_valid_target_tag(target_tag) {
            return Err(format!("invalid open target_tag `{target_tag}`"));
        }
        Ok(Self {
            abi_version: VOICE_ACCEL_ABI_VERSION,
            initial_perf_hint: initial_perf_hint.as_u32(),
            flags: 0,
            reserved: 0,
            target_tag: encode_c_fixed_ascii("target_tag", target_tag)?,
        })
    }
}

/// Raw C-ABI struct matching `VoiceAccelRunParams` in `voice_accel_plugin.h` (32 bytes).
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct AccelRunParams {
    pub batch_size: u32,
    pub perf_hint: u32,
    pub seq_pos: u32,
    pub flags: u32,
    pub reserved: [u32; 4],
}

impl AccelRunParams {
    pub const fn new(batch_size: u32, perf_hint: AccelPerfHint) -> Self {
        Self {
            batch_size,
            perf_hint: perf_hint.as_u32(),
            seq_pos: 0,
            flags: 0,
            reserved: [0; 4],
        }
    }

    pub const fn for_lm_step(seq_pos: u32, perf_hint: AccelPerfHint) -> Self {
        Self {
            batch_size: 1,
            perf_hint: perf_hint.as_u32(),
            seq_pos,
            flags: 0,
            reserved: [0; 4],
        }
    }
}

// Compile-time layout assertions mirroring `voice_accel_plugin.h` `static_assert`s.
const _: () = {
    assert!(size_of::<RawVoiceAccelInfo>() == 104);
    assert!(offset_of!(RawVoiceAccelInfo, abi_version) == 0);
    assert!(offset_of!(RawVoiceAccelInfo, max_batch) == 4);
    assert!(offset_of!(RawVoiceAccelInfo, flags) == 8);
    assert!(offset_of!(RawVoiceAccelInfo, reserved) == 12);
    assert!(offset_of!(RawVoiceAccelInfo, backend_id) == 16);
    assert!(offset_of!(RawVoiceAccelInfo, target_tag) == 40);
    assert!(offset_of!(RawVoiceAccelInfo, backend_name) == 72);

    assert!(size_of::<AccelOpenConfig>() == 48);
    assert!(offset_of!(AccelOpenConfig, abi_version) == 0);
    assert!(offset_of!(AccelOpenConfig, initial_perf_hint) == 4);
    assert!(offset_of!(AccelOpenConfig, flags) == 8);
    assert!(offset_of!(AccelOpenConfig, reserved) == 12);
    assert!(offset_of!(AccelOpenConfig, target_tag) == 16);

    assert!(size_of::<AccelRunParams>() == 32);
    assert!(offset_of!(AccelRunParams, batch_size) == 0);
    assert!(offset_of!(AccelRunParams, perf_hint) == 4);
    assert!(offset_of!(AccelRunParams, seq_pos) == 8);
    assert!(offset_of!(AccelRunParams, flags) == 12);
    assert!(offset_of!(AccelRunParams, reserved) == 16);
};

type FnProbeV3 =
    unsafe extern "C" fn(*const c_char, *const c_char, *mut RawVoiceAccelInfo) -> i32;
type FnOpenV3 = unsafe extern "C" fn(
    *const c_char,
    *const c_char,
    *const u8,
    *const c_char,
    *const AccelOpenConfig,
    *mut *mut c_void,
) -> i32;
type FnRunV3 = unsafe extern "C" fn(
    *mut c_void,
    *const AccelRunParams,
    *const AccelTensorIn,
    u32,
    *const AccelTensorOut,
    u32,
) -> i32;
type FnCloseV3 = unsafe extern "C" fn(*mut c_void);
type FnLastErrorV3 = unsafe extern "C" fn(*mut c_void) -> *const c_char;
type FnPrepareCacheV3 =
    unsafe extern "C" fn(*const c_char, *const c_char, *const c_char, u32) -> i32;
type FnSetDiagSinkV3 = unsafe extern "C" fn(Option<VoiceAccelDiagSinkFn>) -> i32;

/// Dynamically loaded ABI v3 accelerator plugin library (`libvoice_plugin_<backend>.so`).
pub struct AccelPluginLibrary {
    dl_handle: *mut c_void,
    plugin_dir: PathBuf,
    so_path: PathBuf,
    info: AccelInfo,
    fn_open: FnOpenV3,
    fn_run: FnRunV3,
    fn_close: FnCloseV3,
    fn_last_error: FnLastErrorV3,
    fn_prepare_cache: Option<FnPrepareCacheV3>,
    fn_set_diag_sink: Option<FnSetDiagSinkV3>,
}

// Safety: Function pointers and `dlopen` handles remain valid for the lifetime of
// `AccelPluginLibrary`, which is held via `Arc` by all open `AccelSubgraphHandle`s.
unsafe impl Send for AccelPluginLibrary {}
unsafe impl Sync for AccelPluginLibrary {}

impl Drop for AccelPluginLibrary {
    fn drop(&mut self) {
        #[cfg(unix)]
        if !self.dl_handle.is_null() {
            unsafe {
                libc::dlclose(self.dl_handle);
            }
            self.dl_handle = std::ptr::null_mut();
        }
    }
}

#[cfg(unix)]
fn plugin_dlopen_flags() -> libc::c_int {
    // Pin loaded accelerator plugin DSOs (and their transitive vendor/ORT runtimes) until
    // process teardown (`RTLD_NODELETE`) so `dlclose` on fallback or poison recovery cannot
    // unmap `.text` while `thread_local` destructors or vendor runtime threads still exist.
    #[cfg(any(target_os = "android", target_os = "linux"))]
    {
        libc::RTLD_NOW | libc::RTLD_LOCAL | libc::RTLD_NODELETE
    }
    #[cfg(not(any(target_os = "android", target_os = "linux")))]
    {
        libc::RTLD_NOW | libc::RTLD_LOCAL
    }
}

impl AccelPluginLibrary {
    /// Load `libvoice_plugin_<backend_id>.so` inside `plugin_dir`, verifying ABI v3 symbols,
    /// same-DSO provenance (`dladdr`), `backend_id` identity, and optional HAL `requested_target_tag`.
    pub fn load_backend(
        plugin_dir: &Path,
        expected_backend_id: &str,
        requested_target_tag: Option<&str>,
    ) -> Result<Self, String> {
        let filename = plugin_filename_for_backend(expected_backend_id)?;
        let so_path = plugin_dir.join(&filename);
        let lib = Self::load_plugin_file(
            &so_path,
            plugin_dir,
            Some(expected_backend_id),
            requested_target_tag,
        )?;
        Ok(lib)
    }

    /// Convenience helper for loading `libvoice_plugin_qnn.so` for a HAL-authoritative Hexagon arch.
    pub fn load_qnn_for_arch(plugin_dir: &Path, expected_arch: u16) -> Result<Self, String> {
        let tag = format!("qnn:v{expected_arch}");
        Self::load_backend(plugin_dir, "qnn", Some(&tag))
    }

    /// Lazily `dlopen` an explicit ABI v3 plugin `.so` file, verify all 5+1 `_v3` entry points
    /// belong to the candidate DSO itself (`dladdr` `dli_fbase` match), run `voice_accel_probe_v3`,
    /// and enforce `expected_backend_id` / `requested_target_tag` / `FLAG_PREPARE` consistency.
    pub fn load_plugin_file(
        so_path: &Path,
        runtime_dir: &Path,
        expected_backend_id: Option<&str>,
        requested_target_tag: Option<&str>,
    ) -> Result<Self, String> {
        if !so_path.is_file() {
            return Err(format!(
                "accelerator plugin not found at {}",
                so_path.display()
            ));
        }
        if let Some(req_tag) = requested_target_tag {
            if !req_tag.is_empty() && !is_valid_target_tag(req_tag) {
                return Err(format!("invalid requested target_tag `{req_tag}`"));
            }
        }
        #[cfg(not(unix))]
        {
            let _ = (runtime_dir, expected_backend_id, requested_target_tag);
            return Err("dynamic accelerator plugins are only supported on Unix targets".to_string());
        }
        #[cfg(unix)]
        {
            let c_so = path_to_cstring(so_path)?;
            let c_runtime_dir = path_to_cstring(runtime_dir)?;
            let c_req_tag = match requested_target_tag {
                Some(t) if !t.is_empty() => Some(
                    CString::new(t)
                        .map_err(|_| format!("requested target_tag contains NUL: `{t}`"))?,
                ),
                _ => None,
            };

            // Safety: `c_so` is a NUL-terminated path to an existing shared object.
            let raw_dl = unsafe { libc::dlopen(c_so.as_ptr(), plugin_dlopen_flags()) };
            if raw_dl.is_null() {
                return Err(format!(
                    "dlopen({}) failed: {}",
                    so_path.display(),
                    dlerror_string()
                ));
            }
            let mut dl_guard = DlGuard(raw_dl);

            // Resolve `voice_accel_probe_v3` first and confirm via `dladdr` that it is defined by
            // `so_path` itself (not a transitive dependency or host process), then require every
            // other `_v3` symbol to share the exact same `dli_fbase`.
            let (fn_probe, candidate_fbase) =
                unsafe { resolve_symbol_with_fbase::<FnProbeV3>(dl_guard.0, so_path, "voice_accel_probe_v3")? };
            verify_dso_matches_candidate_path(candidate_fbase, so_path, "voice_accel_probe_v3")?;
            unsafe { reject_legacy_exports_in_dso(dl_guard.0, so_path, candidate_fbase)? };

            let (fn_open, fn_run, fn_close, fn_last_error, fn_prepare_cache, fn_set_diag_sink) = unsafe {
                (
                    resolve_symbol_same_dso::<FnOpenV3>(
                        dl_guard.0,
                        so_path,
                        candidate_fbase,
                        "voice_accel_open_v3",
                    )?,
                    resolve_symbol_same_dso::<FnRunV3>(
                        dl_guard.0,
                        so_path,
                        candidate_fbase,
                        "voice_accel_run_v3",
                    )?,
                    resolve_symbol_same_dso::<FnCloseV3>(
                        dl_guard.0,
                        so_path,
                        candidate_fbase,
                        "voice_accel_close_v3",
                    )?,
                    resolve_symbol_same_dso::<FnLastErrorV3>(
                        dl_guard.0,
                        so_path,
                        candidate_fbase,
                        "voice_accel_last_error_v3",
                    )?,
                    resolve_optional_symbol_same_dso::<FnPrepareCacheV3>(
                        dl_guard.0,
                        so_path,
                        candidate_fbase,
                        "voice_accel_prepare_cache_v3",
                    )?,
                    resolve_optional_symbol_same_dso::<FnSetDiagSinkV3>(
                        dl_guard.0,
                        so_path,
                        candidate_fbase,
                        "voice_accel_set_diag_sink_v3",
                    )?,
                )
            };

            if let (Some(set_sink), Some(sink)) = (fn_set_diag_sink, current_diag_sink()) {
                // Best-effort optional diagnostic registration before probing.
                let _ = unsafe { set_sink(Some(sink)) };
            }

            let req_ptr = c_req_tag
                .as_ref()
                .map_or(std::ptr::null(), |s| s.as_ptr());
            let mut raw_info = RawVoiceAccelInfo::default();
            let rc = unsafe { fn_probe(c_runtime_dir.as_ptr(), req_ptr, &mut raw_info) };
            if rc != VOICE_ACCEL_OK {
                let detail = read_last_error(fn_last_error, std::ptr::null_mut());
                return Err(format!("voice_accel_probe_v3 failed (rc={rc}): {detail}"));
            }
            let info = AccelInfo::validate_raw(&raw_info)?;

            if info.supports_prepare() && fn_prepare_cache.is_none() {
                return Err(format!(
                    "plugin `{}` advertised VOICE_ACCEL_FLAG_PREPARE without exporting voice_accel_prepare_cache_v3",
                    info.backend_name
                ));
            }
            if let Some(exp_backend) = expected_backend_id {
                if info.backend_id != exp_backend {
                    return Err(format!(
                        "plugin `{}` reported backend_id `{}` (expected `{exp_backend}`)",
                        so_path.display(),
                        info.backend_id
                    ));
                }
            }
            if let Some(req_tag) = requested_target_tag.filter(|t| !t.is_empty()) {
                if info.target_tag != req_tag {
                    return Err(format!(
                        "plugin `{}` reported target_tag `{}` which conflicts with requested `{req_tag}`",
                        info.backend_name, info.target_tag
                    ));
                }
            } else if info.backend_id == "qnn" {
                return Err(
                    "QNN plugin requires HAL-authoritative requested_target_tag (self-probe disallowed)"
                        .to_string(),
                );
            }

            Ok(Self {
                dl_handle: dl_guard.take(),
                plugin_dir: runtime_dir.to_path_buf(),
                so_path: so_path.to_path_buf(),
                info,
                fn_open,
                fn_run,
                fn_close,
                fn_last_error,
                fn_prepare_cache,
                fn_set_diag_sink,
            })
        }
    }

    pub fn has_diag_sink_ext(&self) -> bool {
        self.fn_set_diag_sink.is_some()
    }

    pub fn info(&self) -> &AccelInfo {
        &self.info
    }

    pub fn plugin_dir(&self) -> &Path {
        &self.plugin_dir
    }

    pub fn so_path(&self) -> &Path {
        &self.so_path
    }

    /// Optional on-device cache preparation (`voice_accel_prepare_cache_v3`).
    pub fn prepare_cache(
        &self,
        runtime_dir: &Path,
        source_path: &Path,
        out_ctx_path: &Path,
        opt_level: u32,
    ) -> Result<(), String> {
        let Some(fn_prepare) = self.fn_prepare_cache else {
            return Err("plugin does not export voice_accel_prepare_cache_v3".to_string());
        };
        let c_runtime = path_to_cstring(runtime_dir)?;
        let c_src = path_to_cstring(source_path)?;
        let c_out = path_to_cstring(out_ctx_path)?;
        let rc = unsafe {
            fn_prepare(
                c_runtime.as_ptr(),
                c_src.as_ptr(),
                c_out.as_ptr(),
                opt_level,
            )
        };
        if rc != VOICE_ACCEL_OK {
            let detail = read_last_error(self.fn_last_error, std::ptr::null_mut());
            return Err(format!(
                "voice_accel_prepare_cache_v3 failed (rc={rc}): {detail}"
            ));
        }
        Ok(())
    }
}

/// Owned handle to an opened static subgraph inside an accelerator plugin.
pub struct AccelSubgraphHandle {
    lib: Arc<AccelPluginLibrary>,
    raw: *mut c_void,
    run_lock: Mutex<()>,
}

// Safety: `raw` is exclusively owned by this handle, serialized on `run_lock` during
// `run`, and released in `Drop` before `lib` (`Arc<AccelPluginLibrary>`) can be dropped.
unsafe impl Send for AccelSubgraphHandle {}
unsafe impl Sync for AccelSubgraphHandle {}

impl Drop for AccelSubgraphHandle {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            let _guard = self.run_lock.lock();
            unsafe {
                (self.lib.fn_close)(self.raw);
            }
            self.raw = std::ptr::null_mut();
        }
    }
}

impl AccelSubgraphHandle {
    /// Open a static subgraph bound to `model_fp` + `subgraph_id` using `AccelPerfHint::Balanced`.
    pub fn open(
        lib: Arc<AccelPluginLibrary>,
        runtime_dir: &Path,
        cache_dir: &Path,
        model_fp: [u8; 16],
        subgraph_id: &str,
    ) -> Result<Self, String> {
        Self::open_with_perf(
            lib,
            runtime_dir,
            cache_dir,
            model_fp,
            subgraph_id,
            AccelPerfHint::Balanced,
        )
    }

    /// Open a static subgraph bound to `model_fp` + `subgraph_id` with an explicit initial
    /// performance hint and HAL/probe-verified `target_tag`.
    pub fn open_with_perf(
        lib: Arc<AccelPluginLibrary>,
        runtime_dir: &Path,
        cache_dir: &Path,
        model_fp: [u8; 16],
        subgraph_id: &str,
        initial_perf_hint: AccelPerfHint,
    ) -> Result<Self, String> {
        if subgraph_id.is_empty() {
            return Err("subgraph_id must not be empty".to_string());
        }
        let c_runtime = path_to_cstring(runtime_dir)?;
        let c_cache = path_to_cstring(cache_dir)?;
        let c_subgraph = CString::new(subgraph_id)
            .map_err(|_| format!("subgraph_id contains interior NUL: {subgraph_id}"))?;
        let open_cfg = AccelOpenConfig::new(&lib.info().target_tag, initial_perf_hint)?;
        let mut raw: *mut c_void = std::ptr::null_mut();
        let rc = unsafe {
            (lib.fn_open)(
                c_runtime.as_ptr(),
                c_cache.as_ptr(),
                model_fp.as_ptr(),
                c_subgraph.as_ptr(),
                &open_cfg,
                &mut raw,
            )
        };
        if rc != VOICE_ACCEL_OK {
            let detail = read_last_error(lib.fn_last_error, raw);
            if !raw.is_null() {
                unsafe {
                    (lib.fn_close)(raw);
                }
            }
            return Err(format!(
                "voice_accel_open_v3({subgraph_id}) failed (rc={rc}): {detail}"
            ));
        }
        if raw.is_null() {
            return Err(format!(
                "voice_accel_open_v3({subgraph_id}) returned OK with NULL handle"
            ));
        }
        Ok(Self {
            lib,
            raw,
            run_lock: Mutex::new(()),
        })
    }

    pub fn info(&self) -> &AccelInfo {
        self.lib.info()
    }

    /// Execute one single-step static subgraph synchronously using safe borrowed tensor slices.
    pub fn run(
        &self,
        params: &AccelRunParams,
        inputs: &[TensorIn<'_>],
        outputs: &mut [TensorOut<'_>],
    ) -> Result<(), String> {
        with_checked_raw_descriptors(params, inputs, outputs, |raw_in, raw_out| {
            // Safety: `raw_in` and `raw_out` were validated by `with_checked_raw_descriptors`
            // and borrow exclusively from `inputs` and `outputs`, whose NUL-terminated `CStr`
            // names and exact-length slices remain live and non-aliasing for this synchronous call.
            unsafe { self.run_checked_raw(params, raw_in, raw_out) }
        })
    }

    /// Execute the static subgraph synchronously with raw C-ABI tensor descriptors.
    ///
    /// # Safety
    /// Every `AccelTensorIn` and `AccelTensorOut` must satisfy all of:
    /// - `name` points to a valid NUL-terminated C string for the duration of the call.
    /// - `data` points to valid storage of at least `product(dims[..rank])` `f32` elements
    ///   (readable for inputs, exclusively writable and non-aliasing for outputs) for the
    ///   entire synchronous call.
    pub unsafe fn run_raw(
        &self,
        params: &AccelRunParams,
        inputs: &[AccelTensorIn],
        outputs: &[AccelTensorOut],
    ) -> Result<(), String> {
        validate_run_descriptors(params, inputs, outputs)?;
        self.run_checked_raw(params, inputs, outputs)
    }

    unsafe fn run_checked_raw(
        &self,
        params: &AccelRunParams,
        inputs: &[AccelTensorIn],
        outputs: &[AccelTensorOut],
    ) -> Result<(), String> {
        let _guard = self
            .run_lock
            .lock()
            .map_err(|_| "accelerator handle mutex poisoned".to_string())?;
        let out_ptr = if outputs.is_empty() {
            std::ptr::null()
        } else {
            outputs.as_ptr()
        };
        let rc = (self.lib.fn_run)(
            self.raw,
            params as *const AccelRunParams,
            inputs.as_ptr(),
            inputs.len() as u32,
            out_ptr,
            outputs.len() as u32,
        );
        if rc != VOICE_ACCEL_OK {
            let detail = read_last_error(self.lib.fn_last_error, self.raw);
            return Err(format!("voice_accel_run_v3 failed (rc={rc}): {detail}"));
        }
        Ok(())
    }

    /// Delegate optional cache preparation to the backing plugin library.
    pub fn prepare_cache(
        &self,
        runtime_dir: &Path,
        source_path: &Path,
        out_ctx_path: &Path,
        opt_level: u32,
    ) -> Result<(), String> {
        self.lib
            .prepare_cache(runtime_dir, source_path, out_ctx_path, opt_level)
    }
}

fn validate_run_params(params: &AccelRunParams) -> Result<(), String> {
    if params.batch_size == 0 || params.batch_size > MAX_PLUGIN_BATCH {
        return Err(format!(
            "AccelRunParams.batch_size={} out of allowed range 1..={MAX_PLUGIN_BATCH}",
            params.batch_size
        ));
    }
    if params.flags != 0 {
        return Err(format!("AccelRunParams.flags={} must be 0", params.flags));
    }
    if params.reserved != [0; 4] {
        return Err(format!(
            "AccelRunParams.reserved={:?} must be all zero",
            params.reserved
        ));
    }
    Ok(())
}

const MAX_STACK_TENSORS: usize = 16;

const EMPTY_RAW_IN: AccelTensorIn = AccelTensorIn {
    name: std::ptr::null(),
    data: std::ptr::null(),
    rank: 0,
    dims: [0; 4],
};

const EMPTY_RAW_OUT: AccelTensorOut = AccelTensorOut {
    name: std::ptr::null(),
    data: std::ptr::null_mut(),
    rank: 0,
    dims: [0; 4],
};

fn check_tensor_in(idx: usize, t: &TensorIn<'_>) -> Result<AccelTensorIn, String> {
    if t.name.to_bytes().is_empty() {
        return Err(format!("input tensor [{idx}] has empty name"));
    }
    if t.rank == 0 || t.rank > 4 {
        return Err(format!("input tensor [{idx}] has invalid rank {}", t.rank));
    }
    let elems = checked_tensor_elems(t.rank, &t.dims)?;
    if t.data.len() != elems {
        return Err(format!(
            "input tensor [{idx}] slice len {} != shape product {elems}",
            t.data.len()
        ));
    }
    Ok(AccelTensorIn {
        name: t.name.as_ptr(),
        data: t.data.as_ptr(),
        rank: t.rank,
        dims: t.dims,
    })
}

fn check_tensor_out(idx: usize, t: &mut TensorOut<'_>) -> Result<AccelTensorOut, String> {
    if t.name.to_bytes().is_empty() {
        return Err(format!("output tensor [{idx}] has empty name"));
    }
    if t.rank == 0 || t.rank > 4 {
        return Err(format!("output tensor [{idx}] has invalid rank {}", t.rank));
    }
    let elems = checked_tensor_elems(t.rank, &t.dims)?;
    if t.data.len() != elems {
        return Err(format!(
            "output tensor [{idx}] slice len {} != shape product {elems}",
            t.data.len()
        ));
    }
    Ok(AccelTensorOut {
        name: t.name.as_ptr(),
        data: t.data.as_mut_ptr(),
        rank: t.rank,
        dims: t.dims,
    })
}

pub(crate) fn with_checked_raw_descriptors<R>(
    params: &AccelRunParams,
    inputs: &[TensorIn<'_>],
    outputs: &mut [TensorOut<'_>],
    f: impl FnOnce(&[AccelTensorIn], &[AccelTensorOut]) -> Result<R, String>,
) -> Result<R, String> {
    validate_run_params(params)?;
    if inputs.is_empty() {
        return Err("voice_accel_run_v3 requires at least one input tensor".to_string());
    }
    if inputs.len() <= MAX_STACK_TENSORS && outputs.len() <= MAX_STACK_TENSORS {
        let mut raw_in = [EMPTY_RAW_IN; MAX_STACK_TENSORS];
        let mut in_names: [&[u8]; MAX_STACK_TENSORS] = [&[]; MAX_STACK_TENSORS];
        for (idx, t) in inputs.iter().enumerate() {
            let desc = check_tensor_in(idx, t)?;
            let name_bytes = t.name.to_bytes();
            if in_names[..idx].contains(&name_bytes) {
                return Err(format!(
                    "duplicate input tensor name `{}`",
                    t.name.to_string_lossy()
                ));
            }
            in_names[idx] = name_bytes;
            raw_in[idx] = desc;
        }
        let mut raw_out = [EMPTY_RAW_OUT; MAX_STACK_TENSORS];
        let mut out_names: [&[u8]; MAX_STACK_TENSORS] = [&[]; MAX_STACK_TENSORS];
        for (idx, t) in outputs.iter_mut().enumerate() {
            let desc = check_tensor_out(idx, t)?;
            let name_bytes = t.name.to_bytes();
            if out_names[..idx].contains(&name_bytes) {
                return Err(format!(
                    "duplicate output tensor name `{}`",
                    t.name.to_string_lossy()
                ));
            }
            out_names[idx] = name_bytes;
            raw_out[idx] = desc;
        }
        return f(&raw_in[..inputs.len()], &raw_out[..outputs.len()]);
    }

    let mut in_names = HashSet::with_capacity(inputs.len());
    let mut raw_in = Vec::with_capacity(inputs.len());
    for (idx, t) in inputs.iter().enumerate() {
        let desc = check_tensor_in(idx, t)?;
        if !in_names.insert(t.name.to_bytes()) {
            return Err(format!(
                "duplicate input tensor name `{}`",
                t.name.to_string_lossy()
            ));
        }
        raw_in.push(desc);
    }
    let mut out_names = HashSet::with_capacity(outputs.len());
    let mut raw_out = Vec::with_capacity(outputs.len());
    for (idx, t) in outputs.iter_mut().enumerate() {
        let desc = check_tensor_out(idx, t)?;
        if !out_names.insert(t.name.to_bytes()) {
            return Err(format!(
                "duplicate output tensor name `{}`",
                t.name.to_string_lossy()
            ));
        }
        raw_out.push(desc);
    }
    f(&raw_in, &raw_out)
}

pub(crate) fn validate_run_descriptors(
    params: &AccelRunParams,
    inputs: &[AccelTensorIn],
    outputs: &[AccelTensorOut],
) -> Result<(), String> {
    validate_run_params(params)?;
    if inputs.is_empty() {
        return Err("voice_accel_run_v3 requires at least one input tensor".to_string());
    }
    for (idx, t) in inputs.iter().enumerate() {
        if t.name.is_null() {
            return Err(format!("input tensor [{idx}] has NULL name"));
        }
        if t.rank == 0 || t.rank > 4 {
            return Err(format!("input tensor [{idx}] has invalid rank {}", t.rank));
        }
        let elems = checked_tensor_elems(t.rank, &t.dims)?;
        if elems > 0 && t.data.is_null() {
            return Err(format!("input tensor [{idx}] has NULL data pointer"));
        }
    }
    for (idx, t) in outputs.iter().enumerate() {
        if t.name.is_null() {
            return Err(format!("output tensor [{idx}] has NULL name"));
        }
        if t.rank == 0 || t.rank > 4 {
            return Err(format!("output tensor [{idx}] has invalid rank {}", t.rank));
        }
        let elems = checked_tensor_elems(t.rank, &t.dims)?;
        if elems > 0 && t.data.is_null() {
            return Err(format!("output tensor [{idx}] has NULL data pointer"));
        }
    }
    Ok(())
}

fn checked_tensor_elems(rank: u32, dims: &[u32; 4]) -> Result<usize, String> {
    let mut elems: usize = 1;
    for &d in &dims[..rank as usize] {
        if d == 0 {
            return Err(format!("tensor dims must be non-zero: {dims:?}"));
        }
        elems = elems
            .checked_mul(d as usize)
            .ok_or_else(|| format!("tensor dims overflow usize: {dims:?}"))?;
    }
    elems
        .checked_mul(size_of::<f32>())
        .ok_or_else(|| format!("tensor byte size overflows usize: {dims:?}"))?;
    Ok(elems)
}

fn path_to_cstring(path: &Path) -> Result<CString, String> {
    let s = path
        .to_str()
        .ok_or_else(|| format!("non-UTF8 path: {}", path.display()))?;
    CString::new(s).map_err(|_| format!("path contains interior NUL: {}", path.display()))
}

fn read_last_error(fn_last_error: FnLastErrorV3, handle: *mut c_void) -> String {
    let ptr = unsafe { fn_last_error(handle) };
    if ptr.is_null() {
        return "no diagnostic message".to_string();
    }
    const MAX_ERR_BYTES: usize = 512;
    // Bounded scan strictly within `0..MAX_ERR_BYTES`: never read byte index 512 if unterminated.
    let mut scan_len = 0usize;
    let mut found_nul = false;
    while scan_len < MAX_ERR_BYTES {
        let byte = unsafe { *(ptr as *const u8).add(scan_len) };
        if byte == 0 {
            found_nul = true;
            break;
        }
        scan_len += 1;
    }
    let truncated = !found_nul;
    let slice = unsafe { std::slice::from_raw_parts(ptr as *const u8, scan_len) };
    let raw = String::from_utf8_lossy(slice);
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return "no diagnostic message".to_string();
    }
    if truncated {
        format!("{trimmed}...")
    } else {
        trimmed.to_string()
    }
}

#[cfg(unix)]
struct DlGuard(*mut c_void);

#[cfg(unix)]
impl DlGuard {
    fn take(&mut self) -> *mut c_void {
        std::mem::replace(&mut self.0, std::ptr::null_mut())
    }
}

#[cfg(unix)]
impl Drop for DlGuard {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // Safety: `self.0` is an un-transferred handle returned by `libc::dlopen`.
            unsafe {
                libc::dlclose(self.0);
            }
        }
    }
}

#[cfg(unix)]
unsafe fn symbol_dso_info(ptr: *mut c_void, sym_name: &str) -> Result<(*mut c_void, Option<PathBuf>), String> {
    use std::os::unix::ffi::OsStrExt;

    let mut info = std::mem::MaybeUninit::<libc::Dl_info>::zeroed();
    if libc::dladdr(ptr as *const c_void, info.as_mut_ptr()) == 0 {
        return Err(format!("dladdr failed for symbol `{sym_name}`"));
    }
    let info = info.assume_init();
    if info.dli_fbase.is_null() {
        return Err(format!("dladdr returned null dli_fbase for `{sym_name}`"));
    }
    let fname = if info.dli_fname.is_null() {
        None
    } else {
        let cstr = CStr::from_ptr(info.dli_fname);
        Some(PathBuf::from(std::ffi::OsStr::from_bytes(cstr.to_bytes())))
    };
    Ok((info.dli_fbase, fname))
}

#[cfg(unix)]
fn verify_dso_matches_candidate_path(
    dli_fbase: *mut c_void,
    so_path: &Path,
    sym_name: &str,
) -> Result<(), String> {
    use std::os::unix::fs::MetadataExt;

    // Re-query path via `dladdr` on `dli_fbase` or compare canonical path / (dev, ino).
    let (_, resolved_fname) = unsafe { symbol_dso_info(dli_fbase, sym_name)? };
    let Some(resolved_path) = resolved_fname else {
        return Err(format!(
            "symbol `{sym_name}` resolved without DSO filename (refusing transitive/process symbol)"
        ));
    };
    let cand_meta = std::fs::metadata(so_path)
        .map_err(|e| format!("failed to stat candidate plugin {}: {e}", so_path.display()))?;
    let res_meta = std::fs::metadata(&resolved_path).map_err(|e| {
        format!(
            "cannot verify DSO identity for `{sym_name}` (`{}` failed stat: {e})",
            resolved_path.display()
        )
    })?;
    if res_meta.dev() == cand_meta.dev() && res_meta.ino() == cand_meta.ino() {
        return Ok(());
    }
    Err(format!(
        "symbol `{sym_name}` resolved to `{}` instead of candidate DSO `{}`",
        resolved_path.display(),
        so_path.display()
    ))
}

#[cfg(unix)]
const LEGACY_ABI_SYMBOLS: &[&str] = &[
    "voice_accel_probe",
    "voice_accel_open",
    "voice_accel_run",
    "voice_accel_close",
    "voice_accel_last_error",
    "voice_accel_prepare_cache",
    "voice_accel_probe_v2",
    "voice_accel_open_v2",
    "voice_accel_prepare_cache_v2",
];

#[cfg(unix)]
unsafe fn reject_legacy_exports_in_dso(
    dl: *mut c_void,
    so_path: &Path,
    expected_fbase: *mut c_void,
) -> Result<(), String> {
    for &legacy in LEGACY_ABI_SYMBOLS {
        let c_name = CString::new(legacy).expect("static ASCII legacy symbol");
        let ptr = libc::dlsym(dl, c_name.as_ptr());
        if ptr.is_null() {
            continue;
        }
        if let Ok((fbase, _)) = symbol_dso_info(ptr, legacy) {
            if fbase == expected_fbase {
                return Err(format!(
                    "plugin `{}` exports forbidden legacy ABI symbol `{legacy}` alongside ABI v3",
                    so_path.display()
                ));
            }
        }
    }
    Ok(())
}

#[cfg(unix)]
unsafe fn resolve_symbol_with_fbase<T: Copy>(
    dl_handle: *mut c_void,
    so_path: &Path,
    name: &str,
) -> Result<(T, *mut c_void), String> {
    const {
        assert!(size_of::<T>() == size_of::<*mut c_void>());
    }
    let c_sym = CString::new(name).map_err(|_| format!("invalid symbol name {name}"))?;
    let ptr = libc::dlsym(dl_handle, c_sym.as_ptr());
    if ptr.is_null() {
        return Err(format!(
            "missing required symbol `{name}` in {}: {}",
            so_path.display(),
            dlerror_string()
        ));
    }
    let (fbase, _) = symbol_dso_info(ptr, name)?;
    Ok((std::mem::transmute_copy(&ptr), fbase))
}

#[cfg(unix)]
unsafe fn resolve_symbol_same_dso<T: Copy>(
    dl_handle: *mut c_void,
    so_path: &Path,
    expected_fbase: *mut c_void,
    name: &str,
) -> Result<T, String> {
    let (func, fbase) = resolve_symbol_with_fbase::<T>(dl_handle, so_path, name)?;
    if fbase != expected_fbase {
        return Err(format!(
            "symbol `{name}` in {} belongs to a different DSO (mixed/transitive export rejected)",
            so_path.display()
        ));
    }
    Ok(func)
}

#[cfg(unix)]
unsafe fn resolve_optional_symbol_same_dso<T: Copy>(
    dl_handle: *mut c_void,
    so_path: &Path,
    expected_fbase: *mut c_void,
    name: &str,
) -> Result<Option<T>, String> {
    const {
        assert!(size_of::<T>() == size_of::<*mut c_void>());
    }
    let c_sym = CString::new(name).map_err(|_| format!("invalid symbol name {name}"))?;
    let ptr = libc::dlsym(dl_handle, c_sym.as_ptr());
    if ptr.is_null() {
        return Ok(None);
    }
    let (fbase, _) = symbol_dso_info(ptr, name)?;
    if fbase != expected_fbase {
        return Err(format!(
            "optional symbol `{name}` in {} belongs to a different DSO (transitive export rejected)",
            so_path.display()
        ));
    }
    Ok(Some(std::mem::transmute_copy(&ptr)))
}

#[cfg(unix)]
fn dlerror_string() -> String {
    let err = unsafe { libc::dlerror() };
    if err.is_null() {
        "unknown dlopen/dlsym error".to_string()
    } else {
        unsafe { CStr::from_ptr(err) }
            .to_string_lossy()
            .into_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::topology::NpuCapability;
    use std::ffi::CString;

    fn write_c_field<const N: usize>(dst: &mut [c_char; N], s: &str) {
        dst.fill(0);
        for (i, &b) in s.as_bytes().iter().enumerate() {
            dst[i] = b as c_char;
        }
    }

    #[test]
    fn c_abi_struct_sizes_and_offsets_match_v3_header_contract() {
        assert_eq!(size_of::<RawVoiceAccelInfo>(), 104);
        assert_eq!(size_of::<AccelOpenConfig>(), 48);
        assert_eq!(size_of::<AccelRunParams>(), 32);
        assert_eq!(AccelPerfHint::Burst.as_u32(), 0);
        assert_eq!(AccelPerfHint::Sustained.as_u32(), 1);
        assert_eq!(AccelPerfHint::Balanced.as_u32(), 2);
        assert_eq!(AccelPerfHint::Eco.as_u32(), 3);
        assert_eq!(
            AccelPerfHint::from_str_name("Balanced"),
            Some(AccelPerfHint::Balanced)
        );
        assert_eq!(AccelPerfHint::from_str_name("unknown"), None);

        let lm_params = AccelRunParams::for_lm_step(42, AccelPerfHint::Balanced);
        assert_eq!(lm_params.batch_size, 1);
        assert_eq!(lm_params.seq_pos, 42);
        assert_eq!(lm_params.perf_hint, AccelPerfHint::Balanced.as_u32());
        assert_eq!(lm_params.flags, 0);
        assert_eq!(lm_params.reserved, [0; 4]);

        let cfg = AccelOpenConfig::new("qnn:v79", AccelPerfHint::Sustained).unwrap();
        assert_eq!(cfg.abi_version, VOICE_ACCEL_ABI_VERSION);
        assert_eq!(cfg.initial_perf_hint, AccelPerfHint::Sustained.as_u32());
        assert_eq!(cfg.flags, 0);
        assert_eq!(cfg.reserved, 0);
        assert_eq!(
            decode_c_fixed_ascii("target_tag", &cfg.target_tag).unwrap(),
            "qnn:v79"
        );
    }

    #[test]
    fn missing_plugin_returns_graceful_err() {
        let missing = Path::new("/tmp/voice-hal-nonexistent-plugin-dir-9999");
        let err = match AccelPluginLibrary::load_qnn_for_arch(missing, 79) {
            Ok(_) => panic!("missing plugin dir must fail gracefully"),
            Err(e) => e,
        };
        assert!(err.contains(QNN_PLUGIN_FILENAME), "unexpected err: {err}");
    }

    #[test]
    fn rejects_invalid_abi_v3_fields_and_null_or_duplicate_descriptors() {
        let mut raw = RawVoiceAccelInfo {
            abi_version: 2,
            max_batch: 4,
            flags: VOICE_ACCEL_FLAG_BALANCED | VOICE_ACCEL_FLAG_NATIVE_W4A16,
            reserved: 0,
            backend_id: [0; 24],
            target_tag: [0; 32],
            backend_name: [0; 32],
        };
        write_c_field(&mut raw.backend_id, "qnn");
        write_c_field(&mut raw.target_tag, "qnn:v79");
        write_c_field(&mut raw.backend_name, "qnn-htp-v79");

        assert!(AccelInfo::validate_raw(&raw)
            .unwrap_err()
            .contains("ABI version"));

        raw.abi_version = VOICE_ACCEL_ABI_VERSION;
        raw.reserved = 1;
        assert!(AccelInfo::validate_raw(&raw).is_err());
        raw.reserved = 0;

        raw.flags = 1u32 << 31;
        assert!(AccelInfo::validate_raw(&raw).is_err());
        raw.flags = VOICE_ACCEL_FLAG_BALANCED | VOICE_ACCEL_FLAG_NATIVE_W4A16;

        raw.max_batch = 0;
        assert!(AccelInfo::validate_raw(&raw).is_err());
        raw.max_batch = MAX_PLUGIN_BATCH + 1;
        assert!(AccelInfo::validate_raw(&raw).is_err());
        raw.max_batch = 4;

        // Prefix mismatch between backend_id and target_tag
        write_c_field(&mut raw.target_tag, "vulkan:adreno");
        assert!(AccelInfo::validate_raw(&raw).is_err());
        write_c_field(&mut raw.target_tag, "qnn:v79");

        // Unterminated string
        raw.backend_name.fill(b'a' as c_char);
        assert!(AccelInfo::validate_raw(&raw).is_err());
        write_c_field(&mut raw.backend_name, "qnn-htp-v79/evil");
        assert!(AccelInfo::validate_raw(&raw).is_err());
        write_c_field(&mut raw.backend_name, "qnn-htp-v79");

        let info = AccelInfo::validate_raw(&raw).unwrap();
        assert_eq!(info.backend_id, "qnn");
        assert_eq!(info.target_tag, "qnn:v79");
        assert_eq!(info.backend_name, "qnn-htp-v79");
        assert_eq!(info.hexagon_arch(), Some(79));
        assert!(info.supports_balanced());
        assert!(info.supports_native_w4a16());
        assert!(!info.supports_prepare());

        // Null pointer, invalid params, and duplicate tensor name checks
        let cname = CString::new("x_in").unwrap();
        let mut out_buf = [0.0f32; 4];
        let good_in = AccelTensorIn {
            name: cname.as_ptr(),
            data: out_buf.as_ptr(),
            rank: 2,
            dims: [1, 4, 0, 0],
        };
        let good_out = AccelTensorOut {
            name: cname.as_ptr(),
            data: out_buf.as_mut_ptr(),
            rank: 2,
            dims: [1, 4, 0, 0],
        };
        let bad_params = AccelRunParams::new(0, AccelPerfHint::Balanced);
        assert!(validate_run_descriptors(&bad_params, &[good_in], &[good_out]).is_err());

        let mut bad_reserved = AccelRunParams::new(1, AccelPerfHint::Balanced);
        bad_reserved.reserved[3] = 7;
        assert!(validate_run_descriptors(&bad_reserved, &[good_in], &[good_out]).is_err());

        let good_params = AccelRunParams::new(1, AccelPerfHint::Balanced);
        assert!(validate_run_descriptors(&good_params, &[good_in], &[good_out]).is_ok());
        assert!(validate_run_descriptors(&good_params, &[good_in], &[]).is_ok());

        // Duplicate input tensor name rejected in safe wrapper
        let in_data = [1.0f32; 4];
        let mut out_data = [0.0f32; 4];
        let empty_out_ok = with_checked_raw_descriptors(
            &good_params,
            &[TensorIn::new(&cname, &in_data, 2, [1, 4, 0, 0])],
            &mut [],
            |ri, ro| Ok((ri.len(), ro.len())),
        );
        assert_eq!(empty_out_ok.unwrap(), (1, 0));
        let dup_err = with_checked_raw_descriptors(
            &good_params,
            &[
                TensorIn::new(&cname, &in_data, 2, [1, 4, 0, 0]),
                TensorIn::new(&cname, &in_data, 2, [1, 4, 0, 0]),
            ],
            &mut [TensorOut::new(&cname, &mut out_data, 2, [1, 4, 0, 0])],
            |_, _| Ok(()),
        )
        .unwrap_err();
        assert!(dup_err.contains("duplicate input tensor name"));
    }

    #[test]
    fn parses_qualcomm_npu_soc_models_ids_and_htp_stubs() {
        assert_eq!(NpuCapability::parse_qualcomm_soc_model("SM8475"), Some(69));
        assert_eq!(NpuCapability::parse_qualcomm_soc_model("SM8550"), Some(73));
        assert_eq!(NpuCapability::parse_qualcomm_soc_model("SM8650"), Some(75));
        assert_eq!(NpuCapability::parse_qualcomm_soc_model("SM8650Q"), Some(75));
        assert_eq!(NpuCapability::parse_qualcomm_soc_model("SM8750"), Some(79));
        assert_eq!(NpuCapability::parse_qualcomm_soc_model("SM8850"), Some(81));
        assert_eq!(NpuCapability::parse_qualcomm_soc_model("SM8950"), Some(85));
        assert_eq!(NpuCapability::parse_qualcomm_soc_model("SM8975"), Some(85));
        assert_eq!(NpuCapability::parse_qualcomm_soc_model("MT6989"), None);

        assert_eq!(NpuCapability::parse_qualcomm_soc_id("530\n"), Some(69));
        assert_eq!(NpuCapability::parse_qualcomm_soc_id("696"), Some(75));
        assert_eq!(NpuCapability::parse_qualcomm_soc_id("618"), Some(79));
        assert_eq!(NpuCapability::parse_qualcomm_soc_id("735"), Some(85));
        assert_eq!(NpuCapability::parse_qualcomm_soc_id("707"), Some(85));
        assert_eq!(NpuCapability::parse_qualcomm_soc_id("999999"), None);

        assert_eq!(
            NpuCapability::parse_htp_stub_filename("libSnpeHtpV69Stub.so"),
            Some(69)
        );
        assert_eq!(
            NpuCapability::parse_htp_stub_filename("libSnpeHtpV79Stub.so"),
            Some(79)
        );
        assert_eq!(
            NpuCapability::parse_htp_stub_filename("libQnnHtpV75Stub.so"),
            Some(75)
        );
        assert_eq!(
            NpuCapability::parse_htp_stub_filename("libcdsprpc.so"),
            None
        );

        let cap = NpuCapability::qualcomm(69, true);
        assert_eq!(cap.qualcomm_arch(), Some(69));
        assert_eq!(NpuCapability::default().qualcomm_arch(), None);

        assert_eq!(
            NpuCapability::resolve_qualcomm_arch(Some("SM8475"), None, None),
            Some(69)
        );
        assert_eq!(
            NpuCapability::resolve_qualcomm_arch(Some("SM8475"), None, Some("530")),
            Some(69)
        );
        assert_eq!(
            NpuCapability::resolve_qualcomm_arch(Some("SM8475"), None, Some("618")),
            None
        );
        assert_eq!(
            NpuCapability::resolve_qualcomm_arch(Some("MT6989"), None, None),
            None
        );
        assert_eq!(
            NpuCapability::resolve_qualcomm_arch(None, None, Some("603")),
            None
        );
        assert_eq!(
            NpuCapability::resolve_qualcomm_arch(None, None, Some("639")),
            None
        );
        assert_eq!(
            NpuCapability::resolve_qualcomm_arch(Some("SM8650Q"), None, Some("696")),
            Some(75)
        );
        assert_eq!(
            NpuCapability::resolve_qualcomm_arch(None, None, Some("696")),
            None
        );
        assert_eq!(
            NpuCapability::resolve_qualcomm_arch_with_signals(&crate::soc_registry::SocSignals {
                soc_manufacturer: Some("QTI"),
                soc_id: Some("696"),
                ..Default::default()
            }),
            Some(75)
        );
        assert_eq!(
            NpuCapability::resolve_qualcomm_arch_with_signals(&crate::soc_registry::SocSignals {
                soc_manufacturer: Some("Qualcomm"),
                soc_id: Some("639"),
                ..Default::default()
            }),
            Some(79)
        );
        assert_eq!(
            NpuCapability::resolve_qualcomm_arch(Some("SM8950"), None, Some("735")),
            Some(85)
        );
        assert_eq!(
            NpuCapability::resolve_qualcomm_arch(Some("SM8975"), None, Some("707")),
            Some(85)
        );
        assert_eq!(
            NpuCapability::resolve_qualcomm_arch(Some("SM8950"), None, Some("707")),
            None
        );
        assert_eq!(
            NpuCapability::resolve_qualcomm_arch_with_signals(&crate::soc_registry::SocSignals {
                soc_manufacturer: Some("QTI"),
                soc_id: Some("735"),
                ..Default::default()
            }),
            Some(85)
        );
        assert_eq!(
            NpuCapability::resolve_qualcomm_arch_with_signals(&crate::soc_registry::SocSignals {
                soc_manufacturer: Some("Qualcomm"),
                soc_id: Some("707"),
                ..Default::default()
            }),
            Some(85)
        );
    }

    #[test]
    fn safe_tensor_wrapper_validates_exact_slice_lengths() {
        let name_in = CString::new("x_in").unwrap();
        let name_out = CString::new("vel_out").unwrap();
        let params = AccelRunParams::new(1, AccelPerfHint::Sustained);

        let in_data = [1.0f32; 4];
        let mut out_data = [0.0f32; 4];

        let ok = with_checked_raw_descriptors(
            &params,
            &[TensorIn::new(&name_in, &in_data, 2, [1, 4, 0, 0])],
            &mut [TensorOut::new(&name_out, &mut out_data, 2, [1, 4, 0, 0])],
            |ri, ro| Ok((ri.len(), ro.len())),
        );
        assert_eq!(ok.unwrap(), (1, 1));

        let bad_in = with_checked_raw_descriptors(
            &params,
            &[TensorIn::new(&name_in, &in_data[..3], 2, [1, 4, 0, 0])],
            &mut [TensorOut::new(&name_out, &mut out_data, 2, [1, 4, 0, 0])],
            |_, _| Ok(()),
        );
        assert!(bad_in
            .unwrap_err()
            .contains("slice len 3 != shape product 4"));

        let mut short_out = [0.0f32; 2];
        let bad_out = with_checked_raw_descriptors(
            &params,
            &[TensorIn::new(&name_in, &in_data, 2, [1, 4, 0, 0])],
            &mut [TensorOut::new(&name_out, &mut short_out, 2, [1, 4, 0, 0])],
            |_, _| Ok(()),
        );
        assert!(bad_out
            .unwrap_err()
            .contains("slice len 2 != shape product 4"));
    }

    #[test]
    fn checked_descriptors_handle_stack_and_heap_paths_and_reject_dups() {
        let params = AccelRunParams::new(1, AccelPerfHint::Balanced);
        let in_buf = [1.0f32; 2];
        let in_names: Vec<CString> = (0..17)
            .map(|i| CString::new(format!("in_{i}")).unwrap())
            .collect();
        let out_names: Vec<CString> = (0..17)
            .map(|i| CString::new(format!("out_{i}")).unwrap())
            .collect();
        let mut out_bufs: Vec<[f32; 2]> = vec![[0.0f32; 2]; 17];

        // Boundary 16 inputs / 16 outputs executes on the stack path.
        let ins16: Vec<TensorIn<'_>> = in_names[..16]
            .iter()
            .map(|n| TensorIn::new(n, &in_buf, 1, [2, 0, 0, 0]))
            .collect();
        let mut outs16: Vec<TensorOut<'_>> = out_names[..16]
            .iter()
            .zip(out_bufs[..16].iter_mut())
            .map(|(n, b)| TensorOut::new(n, b, 1, [2, 0, 0, 0]))
            .collect();
        let (in_len, out_len) = with_checked_raw_descriptors(
            &params,
            &ins16,
            &mut outs16,
            |ri, ro| {
                assert_eq!(ri[0].data, in_buf.as_ptr());
                assert_eq!(ri[15].name, in_names[15].as_ptr());
                assert_eq!(ro[15].name, out_names[15].as_ptr());
                Ok((ri.len(), ro.len()))
            },
        )
        .unwrap();
        assert_eq!((in_len, out_len), (16, 16));

        // Duplicate output name on stack path is rejected.
        let mut dup_outs16: Vec<TensorOut<'_>> = out_bufs[..2]
            .iter_mut()
            .map(|b| TensorOut::new(&out_names[0], b, 1, [2, 0, 0, 0]))
            .collect();
        let err = with_checked_raw_descriptors(
            &params,
            &ins16[..1],
            &mut dup_outs16,
            |_, _| Ok(()),
        )
        .unwrap_err();
        assert!(err.contains("duplicate output tensor name"), "got: {err}");

        // 17 inputs falls back to heap path.
        let ins17: Vec<TensorIn<'_>> = in_names
            .iter()
            .map(|n| TensorIn::new(n, &in_buf, 1, [2, 0, 0, 0]))
            .collect();
        let mut outs1: Vec<TensorOut<'_>> = out_bufs[..1]
            .iter_mut()
            .map(|b| TensorOut::new(&out_names[0], b, 1, [2, 0, 0, 0]))
            .collect();
        let res = with_checked_raw_descriptors(&params, &ins17, &mut outs1, |ri, ro| {
            Ok((ri.len(), ro.len()))
        })
        .unwrap();
        assert_eq!(res, (17, 1));

        // 17 outputs falls back to heap path.
        let mut outs17: Vec<TensorOut<'_>> = out_names
            .iter()
            .zip(out_bufs.iter_mut())
            .map(|(n, b)| TensorOut::new(n, b, 1, [2, 0, 0, 0]))
            .collect();
        let res = with_checked_raw_descriptors(&params, &ins16[..1], &mut outs17, |ri, ro| {
            Ok((ri.len(), ro.len()))
        })
        .unwrap();
        assert_eq!(res, (1, 17));

        // Duplicate input and output names on heap path are rejected.
        let mut dup_ins17 = ins17.clone();
        dup_ins17[16] = TensorIn::new(&in_names[0], &in_buf, 1, [2, 0, 0, 0]);
        let err = with_checked_raw_descriptors(
            &params,
            &dup_ins17,
            &mut outs17[..1],
            |_, _| Ok(()),
        )
        .unwrap_err();
        assert!(err.contains("duplicate input tensor name"), "got: {err}");

        let mut dup_outs17: Vec<TensorOut<'_>> = out_names
            .iter()
            .enumerate()
            .zip(out_bufs.iter_mut())
            .map(|((i, n), b)| {
                let name = if i == 16 { &out_names[0] } else { n };
                TensorOut::new(name, b, 1, [2, 0, 0, 0])
            })
            .collect();
        let err = with_checked_raw_descriptors(
            &params,
            &ins16[..1],
            &mut dup_outs17,
            |_, _| Ok(()),
        )
        .unwrap_err();
        assert!(err.contains("duplicate output tensor name"), "got: {err}");
    }

    #[test]
    fn discovers_multiple_plugins_in_priority_order_plus_sorted_extras() {
        let dir = std::env::temp_dir().join(format!(
            "voice_hal_multi_plugin_discover_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        for name in [
            "libvoice_plugin_vulkan.so",
            "libvoice_plugin_qnn.so",
            "libvoice_plugin_custom_b.so",
            "libvoice_plugin_custom_a.so",
            "libvoice_plugin_BAD!.so",
            "libunrelated.so",
        ] {
            std::fs::write(dir.join(name), b"stub").unwrap();
        }

        let found = discover_plugin_candidates(&dir, DEFAULT_PLUGIN_BACKENDS);
        let ids: Vec<&str> = found.iter().map(|(id, _)| id.as_str()).collect();
        assert_eq!(ids, vec!["qnn", "vulkan", "custom_a", "custom_b"]);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(not(target_os = "android"))]
    #[test]
    fn discover_sibling_plugin_dir_returns_none_on_non_android() {
        assert!(discover_sibling_plugin_dir().is_none());
    }

    #[cfg(all(unix, not(target_os = "android")))]
    #[test]
    fn rejects_legacy_v1_v2_mixed_transitive_and_missing_prepare_plugins() {
        use std::process::Command;

        let dir = std::env::temp_dir().join(format!(
            "voice_hal_v3_plugin_reject_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let compile = |src_name: &str, so_name: &str, code: &str, extra_args: &[&str]| -> PathBuf {
            let src = dir.join(src_name);
            let so = dir.join(so_name);
            std::fs::write(&src, code).unwrap();
            let mut cmd = Command::new("cc");
            cmd.args(["-shared", "-fPIC", "-I"])
                .arg(Path::new(env!("CARGO_MANIFEST_DIR")).join("include"))
                .arg(&src)
                .args(extra_args)
                .arg("-o")
                .arg(&so);
            let status = cmd.status().expect("invoke cc");
            assert!(status.success(), "failed to compile {src_name}");
            so
        };

        // 1. Legacy v1 plugin (must be rejected before calling v1 probe)
        let v1_so = compile(
            "v1.c",
            "libvoice_plugin_v1.so",
            r#"
            #include <stdlib.h>
            #include <stdint.h>
            int32_t voice_accel_probe(const char* d, void* out) { (void)d; (void)out; abort(); }
            "#,
            &[],
        );
        let err = AccelPluginLibrary::load_plugin_file(&v1_so, &dir, None, Some("qnn:v79"))
            .err()
            .expect("v1 must fail");
        assert!(err.contains("voice_accel_probe_v3"), "got: {err}");

        // 2. Legacy v2 plugin (must be rejected before calling v2 probe)
        let v2_so = compile(
            "v2.c",
            "libvoice_plugin_v2.so",
            r#"
            #include <stdlib.h>
            #include <stdint.h>
            int32_t voice_accel_probe_v2(const char* d, uint16_t a, void* o) { (void)d; (void)a; (void)o; abort(); }
            int32_t voice_accel_open_v2(const char* a, const char* b, const uint8_t* c, const char* d, const void* e, void** f) {
                (void)a; (void)b; (void)c; (void)d; (void)e; (void)f; abort();
            }
            int32_t voice_accel_run(void* h, const void* p, const void* i, uint32_t ni, const void* o, uint32_t no) {
                (void)h; (void)p; (void)i; (void)ni; (void)o; (void)no; abort();
            }
            void voice_accel_close(void* h) { (void)h; }
            const char* voice_accel_last_error(void* h) { (void)h; return "v2"; }
            "#,
            &[],
        );
        let err = AccelPluginLibrary::load_plugin_file(&v2_so, &dir, None, Some("qnn:v79"))
            .err()
            .expect("v2 must fail");
        assert!(err.contains("voice_accel_probe_v3"), "got: {err}");

        // 3. Mixed v3 plugin missing voice_accel_run_v3
        let mixed_so = compile(
            "mixed.c",
            "libvoice_plugin_mixed.so",
            r#"
            #include "voice_accel_plugin.h"
            #include <stdlib.h>
            int32_t voice_accel_probe_v3(const char* d, const char* t, VoiceAccelInfo* o) { (void)d; (void)t; (void)o; abort(); }
            int32_t voice_accel_open_v3(const char* a, const char* b, const uint8_t c[16], const char* d, const VoiceAccelOpenConfig* e, void** f) {
                (void)a; (void)b; (void)c; (void)d; (void)e; (void)f; abort();
            }
            void voice_accel_close_v3(void* h) { (void)h; }
            const char* voice_accel_last_error_v3(void* h) { (void)h; return "mixed"; }
            "#,
            &[],
        );
        let err = AccelPluginLibrary::load_plugin_file(&mixed_so, &dir, None, None)
            .err()
            .expect("mixed must fail");
        assert!(err.contains("voice_accel_run_v3"), "got: {err}");

        // 4. Transitive dependency providing voice_accel_run_v3 must be rejected by dladdr dli_fbase check
        let _dep_so = compile(
            "dep.c",
            "libvoice_dep_helper.so",
            r#"
            #include "voice_accel_plugin.h"
            int32_t voice_accel_run_v3(void* h, const VoiceAccelRunParams* p, const VoiceTensorIn* i, uint32_t ni, const VoiceTensorOut* o, uint32_t no) {
                (void)h; (void)p; (void)i; (void)ni; (void)o; (void)no; return VOICE_ACCEL_ERR_UNSUP;
            }
            "#,
            &[],
        );
        let rpath_arg = format!("-Wl,-rpath,{}", dir.display());
        let ldir_arg = format!("-L{}", dir.display());
        let trans_so = compile(
            "trans.c",
            "libvoice_plugin_trans.so",
            r#"
            #include "voice_accel_plugin.h"
            #include <string.h>
            int32_t voice_accel_probe_v3(const char* d, const char* t, VoiceAccelInfo* o) {
                (void)d; (void)t; memset(o, 0, sizeof(*o));
                o->abi_version = VOICE_ACCEL_ABI_VERSION; o->max_batch = 1;
                strcpy(o->backend_id, "trans"); strcpy(o->target_tag, "trans:v1"); strcpy(o->backend_name, "trans-v1");
                return VOICE_ACCEL_OK;
            }
            int32_t voice_accel_open_v3(const char* a, const char* b, const uint8_t c[16], const char* d, const VoiceAccelOpenConfig* e, void** f) {
                (void)a; (void)b; (void)c; (void)d; (void)e; *f = NULL; return VOICE_ACCEL_ERR_UNSUP;
            }
            void voice_accel_close_v3(void* h) { (void)h; }
            const char* voice_accel_last_error_v3(void* h) { (void)h; return ""; }
            "#,
            &["-Wl,--no-as-needed", &ldir_arg, "-lvoice_dep_helper", &rpath_arg],
        );
        let err = AccelPluginLibrary::load_plugin_file(&trans_so, &dir, Some("trans"), None)
            .err()
            .expect("transitive symbol must fail");
        assert!(err.contains("different DSO"), "got: {err}");

        // 5. Advertising VOICE_ACCEL_FLAG_PREPARE without exporting voice_accel_prepare_cache_v3
        let noprep_so = compile(
            "noprep.c",
            "libvoice_plugin_noprep.so",
            r#"
            #include "voice_accel_plugin.h"
            #include <string.h>
            int32_t voice_accel_probe_v3(const char* d, const char* t, VoiceAccelInfo* o) {
                (void)d; (void)t; memset(o, 0, sizeof(*o));
                o->abi_version = VOICE_ACCEL_ABI_VERSION; o->max_batch = 1;
                o->flags = VOICE_ACCEL_FLAG_PREPARE;
                strcpy(o->backend_id, "noprep"); strcpy(o->target_tag, "noprep:v1"); strcpy(o->backend_name, "noprep-v1");
                return VOICE_ACCEL_OK;
            }
            int32_t voice_accel_open_v3(const char* a, const char* b, const uint8_t c[16], const char* d, const VoiceAccelOpenConfig* e, void** f) {
                (void)a; (void)b; (void)c; (void)d; (void)e; *f = NULL; return VOICE_ACCEL_ERR_UNSUP;
            }
            int32_t voice_accel_run_v3(void* h, const VoiceAccelRunParams* p, const VoiceTensorIn* i, uint32_t ni, const VoiceTensorOut* o, uint32_t no) {
                (void)h; (void)p; (void)i; (void)ni; (void)o; (void)no; return VOICE_ACCEL_ERR_UNSUP;
            }
            void voice_accel_close_v3(void* h) { (void)h; }
            const char* voice_accel_last_error_v3(void* h) { (void)h; return ""; }
            "#,
            &[],
        );
        let err = AccelPluginLibrary::load_plugin_file(&noprep_so, &dir, Some("noprep"), None)
            .err()
            .expect("missing prepare_cache_v3 must fail");
        assert!(err.contains("voice_accel_prepare_cache_v3"), "got: {err}");

        // 6. Dual-export plugin (complete ABI v3 + legacy v2 symbol in the same DSO) must be rejected!
        let dual_so = compile(
            "dual.c",
            "libvoice_plugin_dual.so",
            r#"
            #include "voice_accel_plugin.h"
            #include <string.h>
            int32_t voice_accel_probe_v2(const char* d, uint16_t a, void* o) { (void)d; (void)a; (void)o; return -1; }
            int32_t voice_accel_probe_v3(const char* d, const char* t, VoiceAccelInfo* o) {
                (void)d; (void)t; memset(o, 0, sizeof(*o));
                o->abi_version = VOICE_ACCEL_ABI_VERSION; o->max_batch = 1;
                strcpy(o->backend_id, "dual"); strcpy(o->target_tag, "dual:v1"); strcpy(o->backend_name, "dual-v1");
                return VOICE_ACCEL_OK;
            }
            int32_t voice_accel_open_v3(const char* a, const char* b, const uint8_t c[16], const char* d, const VoiceAccelOpenConfig* e, void** f) {
                (void)a; (void)b; (void)c; (void)d; (void)e; *f = NULL; return VOICE_ACCEL_ERR_UNSUP;
            }
            int32_t voice_accel_run_v3(void* h, const VoiceAccelRunParams* p, const VoiceTensorIn* i, uint32_t ni, const VoiceTensorOut* o, uint32_t no) {
                (void)h; (void)p; (void)i; (void)ni; (void)o; (void)no; return VOICE_ACCEL_ERR_UNSUP;
            }
            void voice_accel_close_v3(void* h) { (void)h; }
            const char* voice_accel_last_error_v3(void* h) { (void)h; return ""; }
            "#,
            &[],
        );
        let err = AccelPluginLibrary::load_plugin_file(&dual_so, &dir, Some("dual"), None)
            .err()
            .expect("dual-export v3+v2 plugin must fail");
        assert!(err.contains("voice_accel_probe_v2"), "got: {err}");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
