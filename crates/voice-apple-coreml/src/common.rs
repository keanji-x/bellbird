//! Model-agnostic CoreML ANE utilities shared across ACE Music and Ming TTS adapters.
//!
//! 100% safe Rust (0 `unsafe`), zero dependency on `voice-ace` / `voice-ming` / `voice-nn` /
//! `voice-models`, and unconditionally pins `CoreMlComputeUnits::CpuAndNeuralEngine`.

use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use voice_contract::TtsError;
use voice_hal::{AccelAuthPolicy, NpuCapability};
use voice_runtime::accel::BundleRequirements;
use voice_runtime::{AccelPolicy, ModelLoadRequest};

use crate::ffi::{CoreMlComputeUnits, CoreMlModel};

pub const MAX_MLMODELC_DEPTH: usize = 8;
pub const MAX_MLMODELC_ENTRIES: usize = 2048;

/// All ANE CoreML graphs unconditionally execute on CPU + Neural Engine (never `.all`, never GPU).
pub const ANE_UNITS: CoreMlComputeUnits = CoreMlComputeUnits::CpuAndNeuralEngine;

/// Statistics collected while walking a `.mlmodelc` directory tree.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct MlModelcStats {
    pub entries: usize,
    pub files: usize,
    pub total_bytes: u64,
}

fn invalid(msg: impl Into<String>) -> TtsError {
    TtsError::InvalidModel(msg.into())
}

pub fn is_safe_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 128
        && !id.starts_with('.')
        && !id.contains("..")
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
}

pub fn is_safe_filename(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 160
        && !name.starts_with('.')
        && !name.contains("..")
        && !name.contains('/')
        && !name.contains('\\')
        && !name.bytes().any(|b| b < 0x20 || b == 0x7f)
}

/// Strip trailing `/` and `/.` components without following symlinks so `/path/link/` and
/// `/path/link/.` reduce to `/path/link` before `symlink_metadata`.
fn normalize_no_follow(path: &Path) -> PathBuf {
    path.components().collect()
}

pub fn is_real_non_symlink_dir(path: &Path) -> Result<bool, TtsError> {
    let normalized = normalize_no_follow(path);
    match std::fs::symlink_metadata(&normalized) {
        Ok(meta) if meta.file_type().is_symlink() => Err(invalid(format!(
            "symlink rejected: {}",
            normalized.display()
        ))),
        Ok(meta) => Ok(meta.file_type().is_dir()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(invalid(format!("stat {}: {e}", normalized.display()))),
    }
}

pub fn validate_non_empty_regular_file(path: &Path, label: &str) -> Result<(), TtsError> {
    let meta = std::fs::symlink_metadata(path)
        .map_err(|e| invalid(format!("missing {label} {}: {e}", path.display())))?;
    if meta.file_type().is_symlink() || !meta.file_type().is_file() {
        return Err(invalid(format!(
            "{label} must be a regular non-symlink file: {}",
            path.display()
        )));
    }
    if meta.len() == 0 {
        return Err(invalid(format!(
            "{label} must be non-empty: {}",
            path.display()
        )));
    }
    Ok(())
}

/// Validate a compiled `.mlmodelc` directory tree strictly read-only.
///
/// Rejects symlinks (at root or nested), non-directories, depth > [`MAX_MLMODELC_DEPTH`],
/// entry count > [`MAX_MLMODELC_ENTRIES`], empty directory trees, and zero-byte regular files.
pub fn validate_mlmodelc_dir(path: &Path) -> Result<MlModelcStats, TtsError> {
    let root = normalize_no_follow(path);
    let root_meta = std::fs::symlink_metadata(&root)
        .map_err(|e| invalid(format!("missing CoreML model {}: {e}", root.display())))?;
    if root_meta.file_type().is_symlink() || !root_meta.file_type().is_dir() {
        return Err(invalid(format!(
            "CoreML model must be a real directory (no symlink): {}",
            root.display()
        )));
    }

    let mut stats = MlModelcStats::default();
    let mut stack: Vec<(PathBuf, usize)> = vec![(root.clone(), 0)];
    while let Some((dir, depth)) = stack.pop() {
        if depth > MAX_MLMODELC_DEPTH {
            return Err(invalid(format!(
                "CoreML model exceeds max depth {MAX_MLMODELC_DEPTH}: {}",
                dir.display()
            )));
        }
        let read = std::fs::read_dir(&dir)
            .map_err(|e| invalid(format!("read_dir {}: {e}", dir.display())))?;
        for entry_res in read {
            let entry =
                entry_res.map_err(|e| invalid(format!("dir entry {}: {e}", dir.display())))?;
            let child = entry.path();
            stats.entries += 1;
            if stats.entries > MAX_MLMODELC_ENTRIES {
                return Err(invalid(format!(
                    "CoreML model exceeds max entry count {MAX_MLMODELC_ENTRIES}: {}",
                    path.display()
                )));
            }
            let meta = std::fs::symlink_metadata(&child)
                .map_err(|e| invalid(format!("stat {}: {e}", child.display())))?;
            let ftype = meta.file_type();
            if ftype.is_symlink() {
                return Err(invalid(format!(
                    "symlink rejected inside CoreML model: {}",
                    child.display()
                )));
            }
            if ftype.is_dir() {
                if depth + 1 > MAX_MLMODELC_DEPTH {
                    return Err(invalid(format!(
                        "CoreML model exceeds max depth {MAX_MLMODELC_DEPTH}: {}",
                        child.display()
                    )));
                }
                stack.push((child, depth + 1));
            } else if ftype.is_file() {
                let len = meta.len();
                if len == 0 {
                    return Err(invalid(format!(
                        "zero-byte file rejected inside CoreML model: {}",
                        child.display()
                    )));
                }
                stats.files += 1;
                stats.total_bytes = stats.total_bytes.saturating_add(len);
            } else {
                return Err(invalid(format!(
                    "unsupported special file inside CoreML model: {}",
                    child.display()
                )));
            }
        }
    }

    if stats.files == 0 || stats.total_bytes == 0 {
        return Err(invalid(format!(
            "empty CoreML model directory: {}",
            path.display()
        )));
    }
    Ok(stats)
}

/// Lazily opened CoreML function handle so uncalled multi-function variants never compile into
/// Apple's per-app E5RT bundle cache.
#[cfg_attr(not(any(feature = "ace", feature = "ming")), allow(dead_code))]
pub struct LazyCoreMlFn {
    mlc_path: PathBuf,
    function_name: Option<String>,
    tag: Option<(String, &'static str)>,
    model: OnceLock<CoreMlModel>,
    open_mu: Mutex<()>,
}

#[cfg_attr(not(any(feature = "ace", feature = "ming")), allow(dead_code))]
impl LazyCoreMlFn {
    pub(crate) fn new_tagged(
        mlc_path: PathBuf,
        function_name: Option<&str>,
        sg: &str,
        role: &'static str,
    ) -> Self {
        Self {
            mlc_path,
            function_name: function_name.map(str::to_string),
            tag: Some((sg.to_owned(), role)),
            model: OnceLock::new(),
            open_mu: Mutex::new(()),
        }
    }

    pub(crate) fn get(&self) -> Result<&CoreMlModel, String> {
        if let Some(m) = self.model.get() {
            return Ok(m);
        }
        let open_ev = {
            let _guard = self
                .open_mu
                .lock()
                .map_err(|_| "lazy CoreML open lock poisoned".to_string())?;
            if let Some(m) = self.model.get() {
                return Ok(m);
            }
            let (opened, ev) = match self.tag {
                Some((ref sg, role)) => CoreMlModel::open_tagged_deferred(
                    &self.mlc_path,
                    self.function_name.as_deref(),
                    ANE_UNITS,
                    sg,
                    role,
                ),
                None => CoreMlModel::open(&self.mlc_path, self.function_name.as_deref(), ANE_UNITS)
                    .map(|m| (m, None)),
            }
            .map_err(|e| e.to_string())?;
            let _ = self.model.set(opened);
            ev
        };
        if let Some(ev) = open_ev {
            ev.emit();
        }
        Ok(self.model.get().expect("just initialized"))
    }
}

/// Verify HAL policy and CoreML self-probe, upgrading `AllowSelfProbe("apple")` to the
/// authoritative [`NpuCapability::apple_ane()`] token.
#[cfg_attr(not(any(feature = "ace", feature = "ming")), allow(dead_code))]
pub(crate) fn check_ane_policy(
    npu: &NpuCapability,
    ane_available: bool,
) -> Result<NpuCapability, TtsError> {
    match npu.auth_policy {
        AccelAuthPolicy::Denied { reason } => Err(TtsError::InvalidModel(format!(
            "Apple ANE denied by HAL policy: {reason}"
        ))),
        AccelAuthPolicy::AllowSelfProbe { vendor } => {
            if vendor != "apple" {
                return Err(TtsError::InvalidModel(format!(
                    "CoreML backend requires apple self-probe policy, got vendor={vendor:?}"
                )));
            }
            if !ane_available {
                return Err(TtsError::InvalidModel(
                    "CoreML ANE runtime is unavailable on this device".into(),
                ));
            }
            Ok(NpuCapability::apple_ane())
        }
        AccelAuthPolicy::Authoritative {
            backend_id,
            target_tag,
            ..
        } => {
            if backend_id != "coreml" || target_tag != "coreml:ane" {
                return Err(TtsError::InvalidModel(format!(
                    "CoreML backend unauthorized for backend={backend_id:?} target={target_tag:?}"
                )));
            }
            if !ane_available {
                return Err(TtsError::InvalidModel(
                    "CoreML ANE runtime is unavailable on this device".into(),
                ));
            }
            Ok(NpuCapability::apple_ane())
        }
    }
}

#[cfg_attr(not(any(feature = "ace", feature = "ming")), allow(dead_code))]
pub(crate) fn check_bundle_requirements(
    requirements: &BundleRequirements,
    authorized_npu: &NpuCapability,
) -> Result<(), TtsError> {
    requirements
        .check_device(authorized_npu)
        .map_err(|reason| {
            TtsError::InvalidModel(format!("CoreML bundle requirements not met: {reason}"))
        })
}

#[cfg_attr(not(any(feature = "ace", feature = "ming")), allow(dead_code))]
pub(crate) fn check_accel_policy(policy: AccelPolicy) -> Result<(), TtsError> {
    if policy == AccelPolicy::CpuOnly {
        return Err(TtsError::InvalidArgument(
            "model requires an accelerator".into(),
        ));
    }
    Ok(())
}

#[cfg_attr(not(any(feature = "ace", feature = "ming")), allow(dead_code))]
pub(crate) fn resolve_bundle_dir(req: &ModelLoadRequest<'_>) -> PathBuf {
    req.config
        .accel
        .graph_dir
        .as_deref()
        .or(req.config.accel.plugin_dir.as_deref())
        .unwrap_or(req.cache_dir)
        .to_path_buf()
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::os::unix::fs::symlink;

    #[test]
    fn rejects_symlink_with_trailing_slash_or_dot_components() {
        static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let id = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let base = std::env::temp_dir().join(format!(
            "voice_apple_coreml_common_symlink_{}_{id}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&base);
        let target = base.join("real.mlmodelc");
        std::fs::create_dir_all(&target).unwrap();
        std::fs::write(target.join("metadata.json"), br#"{"ok":true}"#).unwrap();
        let link = base.join("link.mlmodelc");
        symlink(&target, &link).unwrap();

        let raw = link.to_string_lossy();
        for variant in [
            link.clone(),
            PathBuf::from(format!("{raw}/")),
            PathBuf::from(format!("{raw}/.")),
            PathBuf::from(format!("{raw}/./")),
        ] {
            let err_dir = is_real_non_symlink_dir(&variant)
                .expect_err("is_real_non_symlink_dir must reject symlink");
            assert!(
                err_dir.to_string().contains("symlink"),
                "variant {}: unexpected err {err_dir}",
                variant.display()
            );
            let err_mlc = validate_mlmodelc_dir(&variant)
                .expect_err("validate_mlmodelc_dir must reject symlink");
            assert!(
                err_mlc.to_string().contains("symlink"),
                "variant {}: unexpected err {err_mlc}",
                variant.display()
            );
        }

        // Control: real directory with trailing `/` and `/.` succeeds.
        let real_raw = target.to_string_lossy();
        assert!(is_real_non_symlink_dir(Path::new(&format!("{real_raw}/"))).unwrap());
        assert!(is_real_non_symlink_dir(Path::new(&format!("{real_raw}/.") )).unwrap());
        assert!(validate_mlmodelc_dir(Path::new(&format!("{real_raw}/"))).is_ok());
        assert!(validate_mlmodelc_dir(Path::new(&format!("{real_raw}/.") )).is_ok());

        let _ = std::fs::remove_dir_all(&base);
    }
}
