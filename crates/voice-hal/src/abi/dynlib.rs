//! Minimal audited dynamic library loader for unloadable companion `.so` libraries.
//!
//! Unlike [`super::plugin_abi::AccelPluginLibrary`] (which pins ABI v3 NPU plugins with
//! `RTLD_NODELETE`), [`NativeLibrary`] uses `RTLD_NOW | RTLD_LOCAL` and supports clean
//! `dlclose` on drop for companion libraries such as `libvk_ace_decoder.so`.

use std::ffi::{c_void, CStr, CString};
use std::path::{Path, PathBuf};

use voice_contract::TtsError;

/// Dynamically loaded shared library opened from a verified non-symlink regular file.
pub struct NativeLibrary {
    dl_handle: *mut c_void,
    path: PathBuf,
}

// Safety: `dl_handle` is valid until `Drop` runs under exclusive `&mut self` ownership.
unsafe impl Send for NativeLibrary {}
unsafe impl Sync for NativeLibrary {}

impl Drop for NativeLibrary {
    fn drop(&mut self) {
        #[cfg(unix)]
        if !self.dl_handle.is_null() {
            // Safety: `dl_handle` was returned by `libc::dlopen` and has not been closed yet.
            unsafe {
                libc::dlclose(self.dl_handle);
            }
            self.dl_handle = std::ptr::null_mut();
        }
    }
}

#[cfg(unix)]
fn last_dlerror() -> String {
    // Safety: `dlerror` returns NULL or a valid NUL-terminated thread-local string.
    let p = unsafe { libc::dlerror() };
    if p.is_null() {
        "unknown dlerror".to_string()
    } else {
        unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
    }
}

#[cfg(unix)]
fn path_to_cstr(path: &Path) -> Result<CString, TtsError> {
    use std::os::unix::ffi::OsStrExt;
    CString::new(path.as_os_str().as_bytes())
        .map_err(|_| TtsError::InvalidModel(format!("library path contains NUL byte: {}", path.display())))
}

impl NativeLibrary {
    /// Open a regular non-symlink shared library file with `RTLD_NOW | RTLD_LOCAL`.
    pub fn open_regular_file(path: &Path) -> Result<Self, TtsError> {
        let meta = std::fs::symlink_metadata(path).map_err(|e| {
            TtsError::InvalidModel(format!("native library not found: {}: {e}", path.display()))
        })?;
        if meta.file_type().is_symlink() {
            return Err(TtsError::InvalidModel(format!(
                "refusing to load symlink native library: {}",
                path.display()
            )));
        }
        if !meta.is_file() {
            return Err(TtsError::InvalidModel(format!(
                "native library path is not a regular file: {}",
                path.display()
            )));
        }
        #[cfg(not(unix))]
        {
            return Err(TtsError::InvalidModel(
                "dynamic native libraries are only supported on Unix targets".to_string(),
            ));
        }
        #[cfg(unix)]
        {
            let c_path = path_to_cstr(path)?;
            // Safety: `c_path` is a NUL-terminated path to a verified regular non-symlink file.
            let handle = unsafe { libc::dlopen(c_path.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
            if handle.is_null() {
                return Err(TtsError::InvalidModel(format!(
                    "dlopen {} failed: {}",
                    path.display(),
                    last_dlerror()
                )));
            }
            Ok(Self {
                dl_handle: handle,
                path: path.to_path_buf(),
            })
        }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Resolve a required symbol from this library.
    ///
    /// # Safety
    /// Caller must ensure `T` matches the exact C-ABI signature of `name` and does not outlive `self`.
    pub unsafe fn symbol<T: Copy>(&self, name: &str) -> Result<T, TtsError> {
        match self.lookup_symbol::<T>(name)? {
            Ok(sym) => Ok(sym),
            Err(err) => Err(TtsError::InvalidModel(format!(
                "missing symbol {name} in {}: {err}",
                self.path.display()
            ))),
        }
    }

    /// Resolve an optional symbol from this library, returning `Ok(None)` if absent.
    ///
    /// # Safety
    /// Caller must ensure `T` matches the exact C-ABI signature of `name` and does not outlive `self`.
    pub unsafe fn optional_symbol<T: Copy>(&self, name: &str) -> Result<Option<T>, TtsError> {
        match self.lookup_symbol::<T>(name)? {
            Ok(sym) => Ok(Some(sym)),
            Err(_) => Ok(None),
        }
    }

    unsafe fn lookup_symbol<T: Copy>(&self, name: &str) -> Result<Result<T, String>, TtsError> {
        const {
            assert!(std::mem::size_of::<T>() == std::mem::size_of::<*mut c_void>());
        }
        #[cfg(not(unix))]
        {
            let _ = name;
            return Err(TtsError::InvalidModel(
                "dynamic native libraries are only supported on Unix targets".to_string(),
            ));
        }
        #[cfg(unix)]
        {
            let c_name = CString::new(name)
                .map_err(|_| TtsError::InvalidModel(format!("invalid symbol name `{name}`")))?;
            let _ = libc::dlerror();
            let ptr = libc::dlsym(self.dl_handle, c_name.as_ptr());
            if ptr.is_null() {
                return Ok(Err(last_dlerror()));
            }
            Ok(Ok(std::mem::transmute_copy::<*mut c_void, T>(&ptr)))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn open_regular_file_rejects_missing_and_symlink() {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "voice_hal_dynlib_test_{}_{nanos}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();

        let missing = dir.join("does_not_exist.so");
        let err = NativeLibrary::open_regular_file(&missing).err().unwrap().to_string();
        assert!(err.contains("not found"), "unexpected err: {err}");

        let target = dir.join("real.so");
        std::fs::write(&target, b"not an elf").unwrap();
        let err = NativeLibrary::open_regular_file(&target).err().unwrap().to_string();
        assert!(err.contains("dlopen"), "unexpected err: {err}");

        #[cfg(unix)]
        {
            let link = dir.join("link.so");
            std::os::unix::fs::symlink(&target, &link).unwrap();
            let err = NativeLibrary::open_regular_file(&link).err().unwrap().to_string();
            assert!(err.contains("symlink"), "unexpected err: {err}");
        }

        let _ = std::fs::remove_dir_all(&dir);
    }
}
