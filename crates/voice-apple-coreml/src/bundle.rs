//! Purely read-only validation of Apple CoreML ACE bundle directories and `.mlmodelc` trees.
//!
//! 100% safe Rust: never writes to `bundle_dir`, rejects symlinks at every level, enforces bounded
//! traversal depth and entry counts, rejects empty trees or zero-byte files, verifies contiguous
//! physical sub-shard chains without silent truncation, and validates the complete logical subgraph
//! set required by `AceConfig`.

use std::collections::HashSet;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use voice_ace::config::AceConfig;
use voice_contract::TtsError;
use voice_runtime::accel::{
    read_bundle_manifest_catalog, BundleManifestStatus, BundleRequirements,
};
use voice_runtime::observation::Catalog;

use crate::cpu_stages::{
    is_cpu_hosted_subgraph, is_regular_cpu_stages_file, CpuStagesStore, CPU_STAGES_FILENAME,
};

pub const MAX_MLMODELC_DEPTH: usize = 8;
pub const MAX_MLMODELC_ENTRIES: usize = 2048;
pub const MAX_AUDIT_JSON_BYTES: u64 = 64 * 1024;
pub const DEFAULT_MAX_CHAIN_SHARDS: usize = 2;

/// Steady-state active CoreML ANE function budget for the 16-slot hybrid layout:
/// `music0..5` (`verify_8`, 6) + `dspark_draft` (1) + `dspark_append` (`n4`, 1) +
/// `head_raw` (`n8`, 1) + `dit0..2` (`_a/_b`, 6) + `vocoder_256` (1) = **16 functions (32 E5RT bundles)**.
pub const HYBRID_STEADY_ANE_FUNCTIONS: usize = 16;

/// Worst-case active CoreML ANE function count when an extreme song tail (`pos + 8 > capacity`)
/// lazily triggers `music0..5 decode_1`: 16 + 6 = **22 functions (44 E5RT bundles)**, still well
/// under M4 Pro's 52-bundle and M3 Pro's 60-bundle E5RT LRU ceilings.
pub const HYBRID_PEAK_ANE_FUNCTIONS: usize = 22;

const BASE_REQUIRED_SUBGRAPHS: [&str; 18] = [
    "prompt0",
    "prompt1",
    "lyrics0",
    "lyrics1",
    "music0",
    "music1",
    "music2",
    "music3",
    "music4",
    "music5",
    "write",
    "head",
    "dit0",
    "dit1",
    "dit2",
    "front_cond",
    "front_step",
    "tail",
];

/// Single source of truth for which logical ACE subgraphs may be split into an exact
/// two-shard physical chain (`<id>_a.mlmodelc` + `<id>_b.mlmodelc`).
///
/// Stateful / multi-function / auxiliary subgraphs (`music0..5`, `write`, `head`, `head_raw`,
/// `front_cond`, `front_step`, `dspark_draft`, `dspark_append`) MUST remain single directories.
pub(crate) fn supports_physical_subshard_chain(subgraph_id: &str) -> bool {
    matches!(
        subgraph_id,
        "prompt0" | "prompt1" | "lyrics0" | "lyrics1" | "dit0" | "dit1" | "dit2" | "tail"
    )
}

/// Summary returned after validating a read-only CoreML ACE bundle directory.
#[derive(Debug, Clone)]
pub struct ValidatedCoreMlBundle {
    pub bundle_dir: PathBuf,
    pub cfg: AceConfig,
    pub subgraphs: Vec<String>,
    pub requirements: BundleRequirements,
    pub vocoder_256: Option<PathBuf>,
    pub vocoder_128: Option<PathBuf>,
    pub has_cpu_stages: bool,
    /// Single opened & validated `CpuStagesStore` handed directly to `CoreMlAccelBackend`
    /// so validation and runtime share the exact same instance (zero double-open / mode drift).
    pub cpu_stages: Option<Arc<CpuStagesStore>>,
}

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

fn is_safe_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 128
        && !id.starts_with('.')
        && !id.contains("..")
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
}

fn is_safe_filename(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 160
        && !name.starts_with('.')
        && !name.contains("..")
        && !name.contains('/')
        && !name.contains('\\')
        && !name.bytes().any(|b| b < 0x20 || b == 0x7f)
}

fn is_real_non_symlink_dir(path: &Path) -> Result<bool, TtsError> {
    match std::fs::symlink_metadata(path) {
        Ok(meta) if meta.file_type().is_symlink() => {
            Err(invalid(format!("symlink rejected: {}", path.display())))
        }
        Ok(meta) => Ok(meta.file_type().is_dir()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(invalid(format!("stat {}: {e}", path.display()))),
    }
}

fn validate_non_empty_regular_file(path: &Path, label: &str) -> Result<(), TtsError> {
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

/// Compute the complete set of logical subgraphs required by `cfg` on the CoreML backend.
pub fn required_logical_subgraphs(cfg: &AceConfig) -> Result<Vec<&'static str>, TtsError> {
    if cfg.short_dit.is_some() {
        return Err(invalid(
            "short_dit is not supported by the CoreML ANE backend",
        ));
    }
    let mut ids: Vec<&'static str> = BASE_REQUIRED_SUBGRAPHS.to_vec();
    if cfg.dspark.is_some() {
        ids.push("dspark_draft");
        ids.push("head_raw");
    }
    Ok(ids)
}

/// Validate a compiled `.mlmodelc` directory tree strictly read-only.
///
/// Rejects symlinks (at root or nested), non-directories, depth > [`MAX_MLMODELC_DEPTH`],
/// entry count > [`MAX_MLMODELC_ENTRIES`], empty directory trees, and zero-byte regular files.
pub fn validate_mlmodelc_dir(path: &Path) -> Result<MlModelcStats, TtsError> {
    let root_meta = std::fs::symlink_metadata(path)
        .map_err(|e| invalid(format!("missing CoreML model {}: {e}", path.display())))?;
    if root_meta.file_type().is_symlink() || !root_meta.file_type().is_dir() {
        return Err(invalid(format!(
            "CoreML model must be a real directory (no symlink): {}",
            path.display()
        )));
    }

    let mut stats = MlModelcStats::default();
    let mut stack: Vec<(PathBuf, usize)> = vec![(path.to_path_buf(), 0)];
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

/// Resolve and validate either a single `<id>.mlmodelc` directory or, ONLY for subgraphs
/// permitted by [`supports_physical_subshard_chain`], an exact two-shard physical chain
/// (`<id>_a.mlmodelc` + `<id>_b.mlmodelc`).
///
/// Strictly rejects:
/// - Symlinks on base or any sub-shard entry.
/// - Any sub-shard directory on non-chainable subgraphs (e.g. `music0_a.mlmodelc`, `head_a.mlmodelc`).
/// - Ambiguous coexistence of `<id>.mlmodelc` and `<id>_<letter>.mlmodelc`.
/// - Lone sub-shards (only `_a`), gaps (`_a` + `_c`), wrong start (`_b` + `_c`), or 3+ shards (`_c`..`_z`).
/// - Chains exceeding `max_chain_shards` (never silently truncates).
pub fn resolve_subgraph_model_paths(
    bundle_dir: &Path,
    subgraph_id: &str,
    max_chain_shards: usize,
) -> Result<Vec<PathBuf>, TtsError> {
    if !is_safe_id(subgraph_id) {
        return Err(invalid(format!("unsafe subgraph id: {subgraph_id:?}")));
    }
    if max_chain_shards == 0 {
        return Err(invalid("max_chain_shards must be >= 1"));
    }

    let base_name = format!("{subgraph_id}.mlmodelc");
    let chain_prefix = format!("{subgraph_id}_");
    let mut has_base = false;
    let mut chains: Vec<(u8, PathBuf)> = Vec::new();

    for entry_res in std::fs::read_dir(bundle_dir)
        .map_err(|e| invalid(format!("read_dir {}: {e}", bundle_dir.display())))?
    {
        let entry =
            entry_res.map_err(|e| invalid(format!("dir entry {}: {e}", bundle_dir.display())))?;
        let fname_os = entry.file_name();
        let Some(fname) = fname_os.to_str() else {
            continue;
        };
        if fname == base_name {
            let p = entry.path();
            if !is_real_non_symlink_dir(&p)? {
                return Err(invalid(format!(
                    "CoreML model must be a real directory: {}",
                    p.display()
                )));
            }
            has_base = true;
            continue;
        }
        if let Some(rest) = fname
            .strip_prefix(&chain_prefix)
            .and_then(|s| s.strip_suffix(".mlmodelc"))
        {
            if rest.len() == 1 && rest.as_bytes()[0].is_ascii_lowercase() {
                let p = entry.path();
                if !is_real_non_symlink_dir(&p)? {
                    return Err(invalid(format!(
                        "CoreML sub-shard must be a real directory: {}",
                        p.display()
                    )));
                }
                chains.push((rest.as_bytes()[0], p));
            }
        }
    }

    if !chains.is_empty() && !supports_physical_subshard_chain(subgraph_id) {
        return Err(invalid(format!(
            "CoreML subgraph `{subgraph_id}` does not allow physical sub-shard splitting"
        )));
    }

    if has_base && !chains.is_empty() {
        return Err(invalid(format!(
            "ambiguous CoreML subgraph `{subgraph_id}`: both base .mlmodelc and sub-shard chain exist"
        )));
    }

    if !chains.is_empty() {
        chains.sort_by_key(|(suffix, _)| *suffix);
        if chains.len() > max_chain_shards {
            return Err(invalid(format!(
                "CoreML sub-shard chain for `{subgraph_id}` has {} shards, exceeding limit {max_chain_shards}",
                chains.len()
            )));
        }
        if chains.len() != 2 || chains[0].0 != b'a' || chains[1].0 != b'b' {
            let found: String = chains
                .iter()
                .map(|(c, _)| format!("_{}", *c as char))
                .collect::<Vec<_>>()
                .join(",");
            return Err(invalid(format!(
                "CoreML sub-shard chain for `{subgraph_id}` must be exact `_a,_b`, found {found}"
            )));
        }
        let mut paths = Vec::with_capacity(2);
        for (_, path) in chains {
            validate_mlmodelc_dir(&path)?;
            paths.push(path);
        }
        return Ok(paths);
    }

    if has_base {
        let single = bundle_dir.join(base_name);
        validate_mlmodelc_dir(&single)?;
        return Ok(vec![single]);
    }

    Err(invalid(format!(
        "missing CoreML subgraph model for `{subgraph_id}` in {}",
        bundle_dir.display()
    )))
}

/// Validate a single `<id>.audit.json` file strictly read-only (no symlink, bounded <= 64 KiB,
/// non-empty, valid JSON object).
pub fn validate_audit_json(bundle_dir: &Path, subgraph_id: &str) -> Result<(), TtsError> {
    if !is_safe_id(subgraph_id) {
        return Err(invalid(format!("unsafe subgraph id: {subgraph_id:?}")));
    }
    let path = bundle_dir.join(format!("{subgraph_id}.audit.json"));
    let meta = std::fs::symlink_metadata(&path)
        .map_err(|e| invalid(format!("missing audit JSON for `{subgraph_id}`: {e}")))?;
    if meta.file_type().is_symlink() || !meta.file_type().is_file() {
        return Err(invalid(format!(
            "audit JSON must be a regular non-symlink file: {}",
            path.display()
        )));
    }
    if meta.len() == 0 || meta.len() > MAX_AUDIT_JSON_BYTES {
        return Err(invalid(format!(
            "audit JSON size {} out of bounds (1..={MAX_AUDIT_JSON_BYTES}): {}",
            meta.len(),
            path.display()
        )));
    }
    let file = std::fs::File::open(&path)
        .map_err(|e| invalid(format!("open audit JSON {}: {e}", path.display())))?;
    let mut buf = Vec::new();
    file.take(MAX_AUDIT_JSON_BYTES + 1)
        .read_to_end(&mut buf)
        .map_err(|e| invalid(format!("read audit JSON {}: {e}", path.display())))?;
    if buf.is_empty() || buf.len() as u64 > MAX_AUDIT_JSON_BYTES {
        return Err(invalid(format!("audit JSON out of bounds: {}", path.display())));
    }
    let parsed: serde_json::Value = serde_json::from_slice(&buf)
        .map_err(|e| invalid(format!("malformed audit JSON {}: {e}", path.display())))?;
    if !parsed.is_object() {
        return Err(invalid(format!(
            "audit JSON must be a JSON object: {}",
            path.display()
        )));
    }
    Ok(())
}

/// Resolve and validate available CoreML vocoder `.mlmodelc` directories in `bundle_dir`.
/// Returns `(vocoder_256, vocoder_128)` requiring at least one valid vocoder.
pub fn resolve_vocoder_paths(
    bundle_dir: &Path,
    allow_256: bool,
) -> Result<(Option<PathBuf>, Option<PathBuf>), TtsError> {
    let p256 = bundle_dir.join("vocoder_256.mlmodelc");
    let v256 = if allow_256 && is_real_non_symlink_dir(&p256)? {
        validate_mlmodelc_dir(&p256)?;
        Some(p256)
    } else {
        None
    };

    let p128 = bundle_dir.join("vocoder_128.mlmodelc");
    let v128 = if is_real_non_symlink_dir(&p128)? {
        validate_mlmodelc_dir(&p128)?;
        Some(p128)
    } else {
        None
    };

    if v256.is_none() && v128.is_none() {
        return Err(invalid(format!(
            "no valid CoreML vocoder (vocoder_256.mlmodelc or vocoder_128.mlmodelc) in {}",
            bundle_dir.display()
        )));
    }
    Ok((v256, v128))
}

/// Validate an entire CoreML ACE bundle directory strictly read-only.
pub fn validate_coreml_bundle(bundle_dir: &Path) -> Result<ValidatedCoreMlBundle, TtsError> {
    validate_coreml_bundle_with_chain_limit(bundle_dir, DEFAULT_MAX_CHAIN_SHARDS)
}

/// Validate an entire CoreML ACE bundle directory with an explicit sub-shard chain limit.
pub fn validate_coreml_bundle_with_chain_limit(
    bundle_dir: &Path,
    max_chain_shards: usize,
) -> Result<ValidatedCoreMlBundle, TtsError> {
    if !is_real_non_symlink_dir(bundle_dir)? {
        return Err(invalid(format!(
            "CoreML bundle path must be a real directory: {}",
            bundle_dir.display()
        )));
    }

    let manifest_meta =
        match read_bundle_manifest_catalog(bundle_dir, &mut Catalog::default(), &[]) {
            BundleManifestStatus::Valid(meta) => meta,
            BundleManifestStatus::Absent => {
                return Err(invalid(format!(
                    "missing accel_bundle_manifest.json in {}",
                    bundle_dir.display()
                )));
            }
            BundleManifestStatus::Invalid => {
                return Err(invalid(format!(
                    "invalid accel_bundle_manifest.json in {}",
                    bundle_dir.display()
                )));
            }
        };

    let cfg = AceConfig::from_bundle_dir(bundle_dir)?;
    if cfg.backend_id != "coreml" || cfg.expected_target_tag() != "coreml:ane" {
        return Err(invalid(format!(
            "expected CoreML ANE bundle (coreml:ane), got backend={:?} target={:?}",
            cfg.backend_id,
            cfg.expected_target_tag()
        )));
    }
    if !cfg.varlen {
        return Err(invalid("CoreML ACE bundle requires varlen=true"));
    }

    let cpu_stages_path = bundle_dir.join(CPU_STAGES_FILENAME);
    let has_cpu_stages = is_regular_cpu_stages_file(&cpu_stages_path)?;
    let cpu_stages = if has_cpu_stages {
        if cfg.dspark.is_none() {
            return Err(invalid(
                "16-slot cpu_stages hybrid bundle requires dspark metadata",
            ));
        }
        Some(Arc::new(CpuStagesStore::open_with_fingerprint(
            &cpu_stages_path,
            cfg.model_fp,
        )?))
    } else {
        None
    };

    let required = required_logical_subgraphs(&cfg)?;
    let declared: HashSet<&str> = manifest_meta.subgraphs.iter().map(String::as_str).collect();
    for req_id in &required {
        if !declared.contains(req_id) {
            return Err(invalid(format!(
                "CoreML bundle manifest missing required subgraph `{req_id}`"
            )));
        }
    }

    for id in &manifest_meta.subgraphs {
        validate_audit_json(bundle_dir, id)?;
        if has_cpu_stages && is_cpu_hosted_subgraph(id) {
            continue;
        }
        let paths = resolve_subgraph_model_paths(bundle_dir, id, max_chain_shards)?;
        if has_cpu_stages && matches!(id.as_str(), "dit0" | "dit1" | "dit2") && paths.len() != 2 {
            return Err(invalid(format!(
                "16-slot cpu_stages hybrid bundle requires two-shard `_a/_b` safe envelope for `{id}`, found {} shard(s)",
                paths.len()
            )));
        }
    }

    if let Some(ref ds) = cfg.dspark {
        let _ = resolve_subgraph_model_paths(bundle_dir, "dspark_append", 1)?;
        if let Some(ref markov_name) = ds.markov_asset {
            if !is_safe_filename(markov_name) {
                return Err(invalid(format!("unsafe dspark markov_asset: {markov_name:?}")));
            }
            validate_non_empty_regular_file(&bundle_dir.join(markov_name), "dspark markov_asset")?;
        } else {
            let default_markov = bundle_dir.join("dspark_markov.bin");
            if std::fs::symlink_metadata(&default_markov).is_ok() {
                validate_non_empty_regular_file(&default_markov, "dspark_markov.bin")?;
            }
        }
    }

    let (vocoder_256, vocoder_128) = resolve_vocoder_paths(bundle_dir, true)?;
    if has_cpu_stages {
        if vocoder_256.is_none() {
            return Err(invalid(
                "16-slot cpu_stages hybrid bundle requires vocoder_256.mlmodelc",
            ));
        }
        if vocoder_128.is_some() {
            return Err(invalid(
                "16-slot cpu_stages hybrid bundle forbids vocoder_128.mlmodelc (short songs use decode_128_via_256)",
            ));
        }
    }

    Ok(ValidatedCoreMlBundle {
        bundle_dir: bundle_dir.to_path_buf(),
        cfg,
        subgraphs: manifest_meta.subgraphs,
        requirements: manifest_meta.requirements,
        vocoder_256,
        vocoder_128,
        has_cpu_stages,
        cpu_stages,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> Self {
            static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let id = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "voice_apple_coreml_bundle_{tag}_{}_{id}",
                std::process::id()
            ));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn write_valid_mlmodelc(dir: &Path) {
        let weights = dir.join("weights");
        std::fs::create_dir_all(&weights).unwrap();
        std::fs::write(dir.join("metadata.json"), br#"{"ok":true}"#).unwrap();
        std::fs::write(weights.join("weight.bin"), b"abcd").unwrap();
    }

    fn write_full_bundle(dir: &Path, with_dspark: bool, extra_ace_fields: &str) -> Vec<String> {
        let mut ids: Vec<String> = BASE_REQUIRED_SUBGRAPHS
            .iter()
            .map(|s| (*s).to_string())
            .collect();
        if with_dspark {
            ids.push("dspark_draft".into());
            ids.push("head_raw".into());
        }
        for id in &ids {
            std::fs::write(dir.join(format!("{id}.audit.json")), br#"{"inputs":{},"outputs":{}}"#)
                .unwrap();
            if id == "dit2" {
                write_valid_mlmodelc(&dir.join("dit2_a.mlmodelc"));
                write_valid_mlmodelc(&dir.join("dit2_b.mlmodelc"));
            } else {
                write_valid_mlmodelc(&dir.join(format!("{id}.mlmodelc")));
            }
        }
        if with_dspark {
            write_valid_mlmodelc(&dir.join("dspark_append.mlmodelc"));
            std::fs::write(dir.join("dspark_markov.bin"), b"ACMK0001dummy").unwrap();
        }
        write_valid_mlmodelc(&dir.join("vocoder_256.mlmodelc"));

        let fp = "a".repeat(32);
        let subs_json = serde_json::to_string(&ids).unwrap();
        let dspark_field = if with_dspark {
            r#","dspark":{"block_size":8,"verify_n":8,"append_seq":1,"markov_asset":"dspark_markov.bin"}"#
        } else {
            ""
        };
        let manifest = format!(
            r#"{{
                "schema_version": 1,
                "backend_id": "coreml",
                "target_tag": "coreml:ane",
                "model_fp": "{fp}",
                "ace_bundle": {{
                    "varlen": true,
                    "capacity": 1152,
                    "frames": 256,
                    "prompt_max": 256,
                    "lyrics_max": 384,
                    "text_budget": 510,
                    "dit_seq": 768,
                    "prefill": 16
                    {dspark_field}
                    {extra_ace_fields}
                }},
                "subgraphs": {subs_json}
            }}"#
        );
        std::fs::write(dir.join("accel_bundle_manifest.json"), manifest).unwrap();
        ids
    }

    #[test]
    fn validates_full_dspark_and_standard_bundles_read_only() {
        let tmp_ds = TempDir::new("valid_dspark");
        let expected_ds = write_full_bundle(&tmp_ds.0, true, "");
        let before = std::fs::read_dir(&tmp_ds.0).unwrap().count();
        let validated = validate_coreml_bundle(&tmp_ds.0).expect("full dspark bundle valid");
        let after = std::fs::read_dir(&tmp_ds.0).unwrap().count();
        assert_eq!(before, after, "bundle validation must be strictly read-only");
        assert_eq!(validated.subgraphs, expected_ds);
        assert!(validated.vocoder_256.is_some());
        assert!(validated.vocoder_128.is_none());

        let tmp_std = TempDir::new("valid_std");
        let expected_std = write_full_bundle(&tmp_std.0, false, "");
        let validated_std = validate_coreml_bundle(&tmp_std.0).expect("standard bundle valid");
        assert_eq!(validated_std.subgraphs, expected_std);
    }

    #[test]
    fn rejects_missing_required_subgraph_dspark_append_markov_and_short_dit() {
        // Missing dspark_append.mlmodelc
        let tmp_no_app = TempDir::new("no_dspark_append");
        write_full_bundle(&tmp_no_app.0, true, "");
        std::fs::remove_dir_all(tmp_no_app.0.join("dspark_append.mlmodelc")).unwrap();
        assert!(validate_coreml_bundle(&tmp_no_app.0).is_err());

        // Missing dspark_markov.bin
        let tmp_no_mk = TempDir::new("no_dspark_markov");
        write_full_bundle(&tmp_no_mk.0, true, "");
        std::fs::remove_file(tmp_no_mk.0.join("dspark_markov.bin")).unwrap();
        assert!(validate_coreml_bundle(&tmp_no_mk.0).is_err());

        // Missing required logical subgraph `write`
        let tmp_no_write = TempDir::new("no_write");
        write_full_bundle(&tmp_no_write.0, false, "");
        std::fs::remove_dir_all(tmp_no_write.0.join("write.mlmodelc")).unwrap();
        assert!(validate_coreml_bundle(&tmp_no_write.0).is_err());

        // Unsupported short_dit rejected at load validation time
        let tmp_short = TempDir::new("short_dit");
        write_full_bundle(
            &tmp_short.0,
            false,
            r#","short_dit":{"frames":128,"dit_seq":640}"#,
        );
        assert!(validate_coreml_bundle(&tmp_short.0).is_err());
    }

    #[test]
    fn rejects_non_varlen_and_missing_head_in_dspark_bundle() {
        let tmp_novar = TempDir::new("non_varlen");
        let ids = write_full_bundle(&tmp_novar.0, false, "");
        let fp = "a".repeat(32);
        let subs_json = serde_json::to_string(&ids).unwrap();
        let manifest = format!(
            r#"{{
                "schema_version": 1,
                "backend_id": "coreml",
                "target_tag": "coreml:ane",
                "model_fp": "{fp}",
                "ace_bundle": {{
                    "varlen": false,
                    "capacity": 1152,
                    "frames": 256,
                    "prompt_max": 256,
                    "lyrics_max": 384,
                    "text_budget": 510,
                    "dit_seq": 898,
                    "prefill": 16
                }},
                "subgraphs": {subs_json}
            }}"#
        );
        std::fs::write(tmp_novar.0.join("accel_bundle_manifest.json"), manifest).unwrap();
        let err = validate_coreml_bundle(&tmp_novar.0).expect_err("varlen=false must be rejected");
        assert!(err.to_string().contains("varlen=true"), "unexpected err: {err}");

        let tmp_no_head = TempDir::new("dspark_missing_head");
        write_full_bundle(&tmp_no_head.0, true, "");
        std::fs::remove_dir_all(tmp_no_head.0.join("head.mlmodelc")).unwrap();
        assert!(validate_coreml_bundle(&tmp_no_head.0).is_err());
    }

    #[test]
    fn chain_validation_rejects_disallowed_non_chainable_and_non_pair_chains() {
        // Allowed chainable subgraph accepts exact `_a` + `_b` pair.
        let tok = TempDir::new("chain_ok");
        write_valid_mlmodelc(&tok.0.join("dit2_a.mlmodelc"));
        write_valid_mlmodelc(&tok.0.join("dit2_b.mlmodelc"));
        assert_eq!(
            resolve_subgraph_model_paths(&tok.0, "dit2", DEFAULT_MAX_CHAIN_SHARDS)
                .unwrap()
                .len(),
            2
        );

        // Disallowed subgraphs (`music0`, `head`, `dspark_append`) reject `_a` + `_b`.
        for id in ["music0", "head", "dspark_append", "write", "head_raw", "front_cond"] {
            let td = TempDir::new(&format!("chain_disallow_{id}"));
            write_valid_mlmodelc(&td.0.join(format!("{id}_a.mlmodelc")));
            write_valid_mlmodelc(&td.0.join(format!("{id}_b.mlmodelc")));
            assert!(
                resolve_subgraph_model_paths(&td.0, id, DEFAULT_MAX_CHAIN_SHARDS).is_err(),
                "{id} must not allow physical sub-shard chains"
            );
        }

        // Lone `_a`
        let t1 = TempDir::new("chain_lone");
        write_valid_mlmodelc(&t1.0.join("dit2_a.mlmodelc"));
        assert!(resolve_subgraph_model_paths(&t1.0, "dit2", DEFAULT_MAX_CHAIN_SHARDS).is_err());

        // Gap `_a` + `_c`
        let t2 = TempDir::new("chain_gap");
        write_valid_mlmodelc(&t2.0.join("dit2_a.mlmodelc"));
        write_valid_mlmodelc(&t2.0.join("dit2_c.mlmodelc"));
        assert!(resolve_subgraph_model_paths(&t2.0, "dit2", DEFAULT_MAX_CHAIN_SHARDS).is_err());

        // Ambiguous base + `_a` + `_b`
        let t3 = TempDir::new("chain_ambig");
        write_valid_mlmodelc(&t3.0.join("dit2.mlmodelc"));
        write_valid_mlmodelc(&t3.0.join("dit2_a.mlmodelc"));
        write_valid_mlmodelc(&t3.0.join("dit2_b.mlmodelc"));
        assert!(resolve_subgraph_model_paths(&t3.0, "dit2", DEFAULT_MAX_CHAIN_SHARDS).is_err());

        // Wrong start `_b` + `_c`
        let t4 = TempDir::new("chain_start_b");
        write_valid_mlmodelc(&t4.0.join("dit2_b.mlmodelc"));
        write_valid_mlmodelc(&t4.0.join("dit2_c.mlmodelc"));
        assert!(resolve_subgraph_model_paths(&t4.0, "dit2", DEFAULT_MAX_CHAIN_SHARDS).is_err());

        // 3 shards (`_a`, `_b`, `_c`) rejected even when caller passes a higher limit (never truncated).
        let t5 = TempDir::new("chain_over");
        write_valid_mlmodelc(&t5.0.join("dit2_a.mlmodelc"));
        write_valid_mlmodelc(&t5.0.join("dit2_b.mlmodelc"));
        write_valid_mlmodelc(&t5.0.join("dit2_c.mlmodelc"));
        assert!(resolve_subgraph_model_paths(&t5.0, "dit2", DEFAULT_MAX_CHAIN_SHARDS).is_err());
        assert!(resolve_subgraph_model_paths(&t5.0, "dit2", 6).is_err());
    }

    #[test]
    fn rejects_empty_dir_zero_byte_file_and_bounds() {
        let tmp = TempDir::new("bad_trees");

        let empty = tmp.0.join("empty.mlmodelc");
        std::fs::create_dir_all(&empty).unwrap();
        assert!(validate_mlmodelc_dir(&empty).is_err());

        let zero = tmp.0.join("zero.mlmodelc");
        write_valid_mlmodelc(&zero);
        std::fs::write(zero.join("empty.bin"), b"").unwrap();
        assert!(validate_mlmodelc_dir(&zero).is_err());

        let deep = tmp.0.join("deep.mlmodelc");
        let mut cur = deep.clone();
        for i in 0..=MAX_MLMODELC_DEPTH + 1 {
            cur = cur.join(format!("d{i}"));
        }
        std::fs::create_dir_all(&cur).unwrap();
        std::fs::write(cur.join("leaf.bin"), b"x").unwrap();
        assert!(validate_mlmodelc_dir(&deep).is_err());

        let wide = tmp.0.join("wide.mlmodelc");
        std::fs::create_dir_all(&wide).unwrap();
        for i in 0..=MAX_MLMODELC_ENTRIES {
            std::fs::write(wide.join(format!("f{i}.bin")), b"x").unwrap();
        }
        assert!(validate_mlmodelc_dir(&wide).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn rejects_symlinks_in_bundle_and_mlmodelc() {
        use std::os::unix::fs::symlink;
        let tmp = TempDir::new("symlinks");
        let real = tmp.0.join("real.bin");
        std::fs::write(&real, b"data").unwrap();

        let mlc = tmp.0.join("bad.mlmodelc");
        write_valid_mlmodelc(&mlc);
        symlink(&real, mlc.join("evil.bin")).unwrap();
        assert!(validate_mlmodelc_dir(&mlc).is_err());

        let linked_audit = tmp.0.join("sg.audit.json");
        let real_audit = tmp.0.join("real_audit.json");
        std::fs::write(&real_audit, br#"{"inputs":{}}"#).unwrap();
        symlink(&real_audit, &linked_audit).unwrap();
        assert!(validate_audit_json(&tmp.0, "sg").is_err());
    }

    #[test]
    fn rejects_missing_or_malformed_audit_and_non_coreml_manifest() {
        let tmp = TempDir::new("bad_manifest");
        let fp = "b".repeat(32);
        std::fs::write(
            tmp.0.join("accel_bundle_manifest.json"),
            format!(
                r#"{{"backend_id":"qnn","target_tag":"qnn:v79","compile_options":{{"htp_arch":"v79"}},"model_fp":"{fp}","ace_bundle":{{"varlen":true,"capacity":1152,"frames":256,"prompt_max":256,"lyrics_max":384,"text_budget":510,"dit_seq":768,"prefill":16}},"subgraphs":["music0"]}}"#
            ),
        )
        .unwrap();
        assert!(validate_coreml_bundle(&tmp.0).is_err());

        std::fs::write(tmp.0.join("bad.audit.json"), b"[1,2,3]").unwrap();
        assert!(validate_audit_json(&tmp.0, "bad").is_err());
        assert!(validate_audit_json(&tmp.0, "missing").is_err());
    }

    fn write_16_slot_bundle(dir: &Path, fp_byte: u8) {
        write_full_bundle(dir, true, "");
        // Upgrade dit0 and dit1 to two-shard `_a/_b` safe envelope as required for 16-slot hybrid.
        for id in ["dit0", "dit1"] {
            std::fs::remove_dir_all(dir.join(format!("{id}.mlmodelc"))).unwrap();
            write_valid_mlmodelc(&dir.join(format!("{id}_a.mlmodelc")));
            write_valid_mlmodelc(&dir.join(format!("{id}_b.mlmodelc")));
        }
        // Remove all 8 CPU-hosted .mlmodelc dirs while keeping their .audit.json files.
        for id in crate::cpu_stages::CPU_HOSTED_SUBGRAPHS {
            std::fs::remove_dir_all(dir.join(format!("{id}.mlmodelc"))).unwrap();
        }
        crate::cpu_stages::tests::write_sparse_full_cpu_stages_qtts_with_fp(
            &dir.join(CPU_STAGES_FILENAME),
            [fp_byte; 16],
            None,
        );
    }

    #[test]
    fn validates_16_slot_bundle_with_cpu_stages_and_enforces_core_ane_and_audit() {
        let tmp = TempDir::new("slot16_valid");
        write_16_slot_bundle(&tmp.0, 0xAA);
        let validated = validate_coreml_bundle(&tmp.0).expect("16-slot bundle valid");
        assert!(validated.has_cpu_stages);
        assert!(validated.cpu_stages.is_some());

        // Without cpu_stages.qtts, PR-2 backward-compat MUST reject missing write/text .mlmodelc.
        let tmp_no_sidecar = TempDir::new("slot16_no_sidecar");
        write_16_slot_bundle(&tmp_no_sidecar.0, 0xAA);
        std::fs::remove_file(tmp_no_sidecar.0.join(CPU_STAGES_FILENAME)).unwrap();
        assert!(validate_coreml_bundle(&tmp_no_sidecar.0).is_err());

        // Mismatched model_fp (0xAA manifest vs 0x5A sidecar) MUST fail closed.
        let tmp_bad_fp = TempDir::new("slot16_bad_fp");
        write_16_slot_bundle(&tmp_bad_fp.0, 0x5A);
        let err = validate_coreml_bundle(&tmp_bad_fp.0).expect_err("fp mismatch must fail");
        assert!(err.to_string().contains("fingerprint"), "unexpected err: {err}");

        // Single-shard dit0 MUST be rejected in 16-slot hybrid mode.
        let tmp_single_dit = TempDir::new("slot16_single_dit");
        write_16_slot_bundle(&tmp_single_dit.0, 0xAA);
        std::fs::remove_dir_all(tmp_single_dit.0.join("dit0_a.mlmodelc")).unwrap();
        std::fs::remove_dir_all(tmp_single_dit.0.join("dit0_b.mlmodelc")).unwrap();
        write_valid_mlmodelc(&tmp_single_dit.0.join("dit0.mlmodelc"));
        assert!(validate_coreml_bundle(&tmp_single_dit.0).is_err());

        // Missing vocoder_256 (only vocoder_128) MUST be rejected in 16-slot hybrid mode.
        let tmp_no_v256 = TempDir::new("slot16_no_v256");
        write_16_slot_bundle(&tmp_no_v256.0, 0xAA);
        std::fs::remove_dir_all(tmp_no_v256.0.join("vocoder_256.mlmodelc")).unwrap();
        write_valid_mlmodelc(&tmp_no_v256.0.join("vocoder_128.mlmodelc"));
        assert!(validate_coreml_bundle(&tmp_no_v256.0).is_err());

        // Coexisting vocoder_128.mlmodelc MUST also be rejected in 16-slot hybrid mode.
        let tmp_both_voc = TempDir::new("slot16_both_voc");
        write_16_slot_bundle(&tmp_both_voc.0, 0xAA);
        write_valid_mlmodelc(&tmp_both_voc.0.join("vocoder_128.mlmodelc"));
        let err = validate_coreml_bundle(&tmp_both_voc.0)
            .expect_err("vocoder_128 coexistence must be rejected in 16-slot hybrid mode");
        assert!(
            err.to_string().contains("vocoder_128"),
            "unexpected err: {err}"
        );

        // Missing dspark metadata MUST be rejected in 16-slot hybrid mode.
        let tmp_no_ds = TempDir::new("slot16_no_dspark");
        write_full_bundle(&tmp_no_ds.0, false, "");
        for id in ["dit0", "dit1"] {
            std::fs::remove_dir_all(tmp_no_ds.0.join(format!("{id}.mlmodelc"))).unwrap();
            write_valid_mlmodelc(&tmp_no_ds.0.join(format!("{id}_a.mlmodelc")));
            write_valid_mlmodelc(&tmp_no_ds.0.join(format!("{id}_b.mlmodelc")));
        }
        for id in crate::cpu_stages::CPU_HOSTED_SUBGRAPHS {
            std::fs::remove_dir_all(tmp_no_ds.0.join(format!("{id}.mlmodelc"))).unwrap();
        }
        crate::cpu_stages::tests::write_sparse_full_cpu_stages_qtts_with_fp(
            &tmp_no_ds.0.join(CPU_STAGES_FILENAME),
            [0xAA; 16],
            None,
        );
        assert!(validate_coreml_bundle(&tmp_no_ds.0).is_err());

        // Missing audit JSON for a CPU-hosted subgraph must still fail.
        std::fs::remove_file(tmp.0.join("write.audit.json")).unwrap();
        assert!(validate_coreml_bundle(&tmp.0).is_err());
        std::fs::write(tmp.0.join("write.audit.json"), br#"{"inputs":{},"outputs":{}}"#).unwrap();

        // Missing any core ANE subgraph must still fail.
        std::fs::remove_dir_all(tmp.0.join("music0.mlmodelc")).unwrap();
        assert!(validate_coreml_bundle(&tmp.0).is_err());

        // Empty or corrupt cpu_stages.qtts must fail closed.
        let tmp_bad = TempDir::new("slot16_corrupt");
        write_full_bundle(&tmp_bad.0, true, "");
        std::fs::write(tmp_bad.0.join(CPU_STAGES_FILENAME), b"not-a-qtts").unwrap();
        assert!(validate_coreml_bundle(&tmp_bad.0).is_err());
        std::fs::write(tmp_bad.0.join(CPU_STAGES_FILENAME), b"").unwrap();
        assert!(validate_coreml_bundle(&tmp_bad.0).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn rejects_symlink_cpu_stages_qtts() {
        use std::os::unix::fs::symlink;
        let tmp = TempDir::new("slot16_symlink");
        write_full_bundle(&tmp.0, true, "");
        let real = tmp.0.join("real_cpu.qtts");
        crate::cpu_stages::tests::write_sparse_full_cpu_stages_qtts(&real);
        symlink(&real, tmp.0.join(CPU_STAGES_FILENAME)).unwrap();
        assert!(validate_coreml_bundle(&tmp.0).is_err());
    }
}
