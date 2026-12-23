//! Canonical source identity keys for model initialization and deduplication.

use voice_contract::{ModelSource, TtsError};

/// Canonical identity of a loaded model source (path string or Unix `(dev, ino, offset, len)`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ModelSourceKey {
    Path(String),
    #[cfg(unix)]
    Region {
        dev: u64,
        ino: u64,
        offset: u64,
        len: u64,
    },
}

impl ModelSourceKey {
    /// Identify a primary TTS model source.
    ///
    /// File paths are kept as strings so logical/mock paths work without touching the filesystem.
    /// Unix file descriptors are `dup()`ed and `fstat()`ed so descriptor reuse cannot alias.
    pub(crate) fn from_source(source: &ModelSource) -> Result<Self, TtsError> {
        match source {
            ModelSource::FilePath(path) if path.is_empty() => {
                Err(TtsError::InvalidArgument("empty model path".into()))
            }
            ModelSource::FilePath(path) => Ok(Self::Path(path.clone())),
            #[cfg(unix)]
            ModelSource::MemoryMappedFd { fd, offset, len } => Self::region_from_fd(*fd, *offset, *len),
            #[cfg(not(unix))]
            ModelSource::MemoryMappedFd { .. } => {
                Err(TtsError::InvalidArgument("unsupported model fd".into()))
            }
        }
    }

    #[cfg(unix)]
    fn region_from_fd(fd: i32, offset: u64, len: u64) -> Result<Self, TtsError> {
        use std::os::fd::FromRawFd;
        use std::os::unix::fs::MetadataExt;
        unsafe extern "C" {
            fn dup(fd: i32) -> i32;
        }
        // A caller may close and reuse the descriptor number between init/load calls.
        let copy = unsafe { dup(fd) };
        if copy < 0 {
            return Err(TtsError::InvalidArgument("invalid model fd".into()));
        }
        // SAFETY: dup succeeded, transferring ownership of a fresh descriptor.
        let file = unsafe { std::fs::File::from_raw_fd(copy) };
        let meta = file
            .metadata()
            .map_err(|e| TtsError::InvalidArgument(e.to_string()))?;
        if len == 0 || offset.checked_add(len).is_none_or(|end| end > meta.len()) {
            return Err(TtsError::InvalidArgument("invalid model fd region".into()));
        }
        Ok(Self::Region {
            dev: meta.dev(),
            ino: meta.ino(),
            offset,
            len,
        })
    }
}
