//! Lazy `dlopen` loader for the standalone `libvk_ace_decoder.so` C-ABI library.

use std::{
    ffi::{c_char, c_void},
    path::Path,
    sync::atomic::{AtomicBool, Ordering},
};
use voice_contract::TtsError;
use voice_hal::plugin_abi::NativeLibrary;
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
/// Field declaration order guarantees `Drop` calls `vk_ace_decoder_close` strictly before
/// `NativeLibrary` runs `dlclose`.
pub struct VkAceDecoder {
    handle: *mut c_void,
    fns: VkDecoderFns,
    supports_256: AtomicBool,
    _lib: NativeLibrary,
}

// Safety: C library guards all decode calls with an internal `std::mutex`.
unsafe impl Send for VkAceDecoder {}
unsafe impl Sync for VkAceDecoder {}

fn err_buf_to_string(buf: &[c_char]) -> String {
    let bytes = unsafe { std::slice::from_raw_parts(buf.as_ptr() as *const u8, buf.len()) };
    String::from_utf8_lossy(&bytes[..bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len())]).into_owned()
}

impl VkAceDecoder {
    pub fn open_from_path(so_path: &Path, blob: &[u8], mode: i32) -> Result<Self, TtsError> {
        if blob.is_empty() { return Err(invalid("empty Vulkan decoder weight blob")); }
        let lib = NativeLibrary::open_regular_file(so_path)?;
        let fns = unsafe {
            VkDecoderFns {
                abi_version: lib.symbol("vk_ace_decoder_abi_version")?,
                open_memory: lib.symbol("vk_ace_decoder_open_memory")?,
                decode_128: lib.symbol("vk_ace_decoder_decode_128")?,
                decode_256: lib.optional_symbol("vk_ace_decoder_decode_256")?,
                close: lib.symbol("vk_ace_decoder_close")?,
            }
        };
        let ver = unsafe { (fns.abi_version)() };
        if ver != VK_ACE_DECODER_ABI_VERSION {
            return Err(invalid(format!("{VK_ACE_DECODER_LIB_NAME} ABI version {ver} != expected {VK_ACE_DECODER_ABI_VERSION}")));
        }
        let mut err_buf = vec![0 as c_char; 512];
        let handle = unsafe { (fns.open_memory)(blob.as_ptr(), blob.len(), mode, err_buf.as_mut_ptr(), err_buf.len()) };
        if handle.is_null() {
            return Err(invalid(format!("vk_ace_decoder_open_memory failed: {}", err_buf_to_string(&err_buf))));
        }
        let has_256 = fns.decode_256.is_some();
        Ok(Self { handle, fns, supports_256: AtomicBool::new(has_256), _lib: lib })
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
        if !self.handle.is_null() {
            unsafe { (self.fns.close)(self.handle); }
            self.handle = std::ptr::null_mut();
        }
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

    #[cfg(unix)]
    #[test]
    fn symlink_library_is_rejected() {
        let tmp = crate::TempTestDir::new("vk_dl_sym");
        let target = tmp.0.join("real.so");
        std::fs::write(&target, b"not an elf").unwrap();
        let link = tmp.0.join(VK_ACE_DECODER_LIB_NAME);
        std::os::unix::fs::symlink(&target, &link).unwrap();
        let err = VkAceDecoder::open_from_path(&link, b"ACEDEC01", VK_ACE_MODE_FP32)
            .err()
            .unwrap()
            .to_string();
        assert!(err.contains("symlink"), "unexpected err: {err}");
    }
}
