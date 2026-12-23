//! Lazy `dlopen` loader for the standalone `libvk_ace_decoder.so` C-ABI library.

use std::{
    ffi::{c_char, c_void, CStr, CString},
    os::unix::ffi::OsStrExt,
    path::Path,
    sync::atomic::{AtomicBool, Ordering},
};
use voice_contract::TtsError;
use crate::{
    audio::{
        LatentDecoder, DECODER_CHUNK_FRAMES, DECODER_CHUNK_FRAMES_256,
        DECODER_SPEC_FLOATS, DECODER_SPEC_FLOATS_256,
    },
    config::LATENT_DIM,
    invalid,
};

pub const VK_ACE_DECODER_LIB_NAME: &str = "libvk_ace_decoder.so";
pub const VK_ACE_DECODER_ABI_VERSION: u32 = 1;
pub const VK_ACE_OK: i32 = 0;
pub const VK_ACE_ERR_UNSUP: i32 = -2;
pub const VK_ACE_MODE_FP32: i32 = 0;
pub const VK_ACE_MODE_MIX: i32 = 1;
pub const VK_ACE_MODE_FP16: i32 = 2;

type AbiVersionFn = unsafe extern "C" fn() -> u32;
type OpenMemoryFn = unsafe extern "C" fn(*const u8, usize, i32, *mut c_char, usize) -> *mut c_void;
type Decode128Fn = unsafe extern "C" fn(*mut c_void, *const f32, usize, *mut f32, usize, *mut c_char, usize) -> i32;
type Decode256Fn = unsafe extern "C" fn(*mut c_void, *const f32, usize, *mut f32, usize, *mut c_char, usize) -> i32;
type CloseFn = unsafe extern "C" fn(*mut c_void);

struct VkDecoderFns {
    abi_version: AbiVersionFn,
    open_memory: OpenMemoryFn,
    decode_128: Decode128Fn,
    decode_256: Option<Decode256Fn>,
    close: CloseFn,
}

/// Handle to `VkAceDecoderHandle` from lazily loaded `libvk_ace_decoder.so`.
/// `Drop` calls `vk_ace_decoder_close` strictly before `dlclose`.
pub struct VkAceDecoder {
    lib: *mut c_void,
    handle: *mut c_void,
    fns: VkDecoderFns,
    supports_256: AtomicBool,
}

// Safety: C library guards all decode calls with an internal `std::mutex`.
unsafe impl Send for VkAceDecoder {}
unsafe impl Sync for VkAceDecoder {}

fn last_dlerror() -> String {
    unsafe {
        let p = libc::dlerror();
        if p.is_null() { "unknown dlerror".into() } else { CStr::from_ptr(p).to_string_lossy().into_owned() }
    }
}
fn err_buf_to_string(buf: &[c_char]) -> String {
    let bytes = unsafe { std::slice::from_raw_parts(buf.as_ptr() as *const u8, buf.len()) };
    String::from_utf8_lossy(&bytes[..bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len())]).into_owned()
}
unsafe fn load_sym<T: Copy>(lib: *mut c_void, name: &str) -> Result<T, TtsError> {
    let c_name = CString::new(name).map_err(|_| invalid("invalid symbol name"))?;
    unsafe { let _ = libc::dlerror(); }
    let ptr = unsafe { libc::dlsym(lib, c_name.as_ptr()) };
    if ptr.is_null() { return Err(invalid(format!("missing symbol {name} in {VK_ACE_DECODER_LIB_NAME}: {}", last_dlerror()))); }
    Ok(unsafe { std::mem::transmute_copy::<*mut c_void, T>(&ptr) })
}
unsafe fn load_opt_sym<T: Copy>(lib: *mut c_void, name: &str) -> Result<Option<T>, TtsError> {
    let c_name = CString::new(name).map_err(|_| invalid("invalid symbol name"))?;
    unsafe { let _ = libc::dlerror(); }
    let ptr = unsafe { libc::dlsym(lib, c_name.as_ptr()) };
    if ptr.is_null() { return Ok(None); }
    Ok(Some(unsafe { std::mem::transmute_copy::<*mut c_void, T>(&ptr) }))
}

impl VkAceDecoder {
    pub fn open_from_path(so_path: &Path, blob: &[u8], mode: i32) -> Result<Self, TtsError> {
        if !so_path.is_file() { return Err(invalid(format!("Vulkan decoder library not found: {}", so_path.display()))); }
        if blob.is_empty() { return Err(invalid("empty Vulkan decoder weight blob")); }
        let c_path = CString::new(so_path.as_os_str().as_bytes()).map_err(|_| invalid("library path contains NUL byte"))?;
        let lib = unsafe { libc::dlopen(c_path.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
        if lib.is_null() { return Err(invalid(format!("dlopen {} failed: {}", so_path.display(), last_dlerror()))); }
        let init = (|| -> Result<(VkDecoderFns, *mut c_void), TtsError> {
            let fns = unsafe {
                VkDecoderFns {
                    abi_version: load_sym(lib, "vk_ace_decoder_abi_version")?,
                    open_memory: load_sym(lib, "vk_ace_decoder_open_memory")?,
                    decode_128: load_sym(lib, "vk_ace_decoder_decode_128")?,
                    decode_256: load_opt_sym(lib, "vk_ace_decoder_decode_256")?,
                    close: load_sym(lib, "vk_ace_decoder_close")?,
                }
            };
            let ver = unsafe { (fns.abi_version)() };
            if ver != VK_ACE_DECODER_ABI_VERSION {
                return Err(invalid(format!("{VK_ACE_DECODER_LIB_NAME} ABI version {ver} != expected {VK_ACE_DECODER_ABI_VERSION}")));
            }
            let mut err_buf = vec![0 as c_char; 512];
            let handle = unsafe { (fns.open_memory)(blob.as_ptr(), blob.len(), mode, err_buf.as_mut_ptr(), err_buf.len()) };
            if handle.is_null() { return Err(invalid(format!("vk_ace_decoder_open_memory failed: {}", err_buf_to_string(&err_buf)))); }
            Ok((fns, handle))
        })();
        match init {
            Ok((fns, handle)) => {
                let has_256 = fns.decode_256.is_some();
                Ok(Self { lib, handle, fns, supports_256: AtomicBool::new(has_256) })
            }
            Err(e) => { unsafe { libc::dlclose(lib); } Err(e) }
        }
    }
    pub fn open_from_dir(dir: &Path, blob: &[u8], mode: i32) -> Result<Self, TtsError> {
        Self::open_from_path(&dir.join(VK_ACE_DECODER_LIB_NAME), blob, mode)
    }
    pub fn open_auto(runtime_dir: Option<&Path>, blob: &[u8], mode: i32) -> Result<Self, TtsError> {
        for dir in [runtime_dir.map(Path::to_path_buf), voice_hal::plugin_abi::discover_sibling_plugin_dir()].into_iter().flatten() {
            let p = dir.join(VK_ACE_DECODER_LIB_NAME);
            if p.is_file() { return Self::open_from_path(&p, blob, mode); }
        }
        Err(invalid(format!("{VK_ACE_DECODER_LIB_NAME} not found in runtime_dir ({runtime_dir:?}) or sibling plugin directory")))
    }
}

impl LatentDecoder for VkAceDecoder {
    fn decode_128(&self, latents: &[f32], spectrum_out: &mut [f32]) -> Result<(), TtsError> {
        if latents.len() != DECODER_CHUNK_FRAMES * LATENT_DIM || spectrum_out.len() != DECODER_SPEC_FLOATS {
            return Err(invalid("decode_128 latent/spectrum length mismatch"));
        }
        let mut err_buf = vec![0 as c_char; 512];
        let rc = unsafe {
            (self.fns.decode_128)(self.handle, latents.as_ptr(), latents.len(), spectrum_out.as_mut_ptr(), spectrum_out.len(), err_buf.as_mut_ptr(), err_buf.len())
        };
        if rc != VK_ACE_OK {
            return Err(TtsError::Internal(format!("vk_ace_decoder_decode_128 failed (rc={rc}): {}", err_buf_to_string(&err_buf))));
        }
        Ok(())
    }

    fn supports_256(&self) -> bool {
        self.fns.decode_256.is_some() && self.supports_256.load(Ordering::Relaxed)
    }

    fn decode_256(&self, latents: &[f32], spectrum_out: &mut [f32]) -> Result<(), TtsError> {
        let Some(decode_256) = self.fns.decode_256 else {
            return Err(invalid("vk_ace_decoder_decode_256 symbol not present"));
        };
        if !self.supports_256.load(Ordering::Relaxed) {
            return Err(invalid("vk_ace_decoder_decode_256 unsupported on this device"));
        }
        if latents.len() != DECODER_CHUNK_FRAMES_256 * LATENT_DIM || spectrum_out.len() != DECODER_SPEC_FLOATS_256 {
            return Err(invalid("decode_256 latent/spectrum length mismatch"));
        }
        let mut err_buf = vec![0 as c_char; 512];
        let rc = unsafe {
            decode_256(self.handle, latents.as_ptr(), latents.len(), spectrum_out.as_mut_ptr(), spectrum_out.len(), err_buf.as_mut_ptr(), err_buf.len())
        };
        if rc == VK_ACE_ERR_UNSUP {
            self.supports_256.store(false, Ordering::Relaxed);
            return Err(invalid(format!("vk_ace_decoder_decode_256 unsupported (rc={rc}): {}", err_buf_to_string(&err_buf))));
        }
        if rc != VK_ACE_OK {
            return Err(TtsError::Internal(format!("vk_ace_decoder_decode_256 failed (rc={rc}): {}", err_buf_to_string(&err_buf))));
        }
        Ok(())
    }
}

impl Drop for VkAceDecoder {
    fn drop(&mut self) {
        if !self.handle.is_null() { unsafe { (self.fns.close)(self.handle); } self.handle = std::ptr::null_mut(); }
        if !self.lib.is_null() { unsafe { libc::dlclose(self.lib); } self.lib = std::ptr::null_mut(); }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn missing_or_invalid_library_fails_fast() {
        let tmp = crate::TempTestDir::new("vk_dl");
        assert!(VkAceDecoder::open_from_path(&tmp.0.join("missing.so"), b"ACEDEC01", VK_ACE_MODE_FP32).err().unwrap().to_string().contains("not found"));
        assert!(VkAceDecoder::open_from_dir(&tmp.0, b"ACEDEC01", VK_ACE_MODE_FP32).err().unwrap().to_string().contains("not found"));
        assert!(VkAceDecoder::open_auto(Some(&tmp.0), b"ACEDEC01", VK_ACE_MODE_FP32).err().unwrap().to_string().contains(VK_ACE_DECODER_LIB_NAME));
        let fake = tmp.0.join(VK_ACE_DECODER_LIB_NAME);
        std::fs::write(&fake, b"not an elf").unwrap();
        assert!(VkAceDecoder::open_from_path(&fake, b"ACEDEC01", VK_ACE_MODE_FP32).err().unwrap().to_string().contains("dlopen"));
    }
}
