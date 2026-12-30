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

use crate::common::{
    is_real_non_symlink_dir, is_safe_filename, is_safe_id, validate_non_empty_regular_file,
};
pub use crate::common::{
    validate_mlmodelc_dir, MlModelcStats, MAX_MLMODELC_DEPTH, MAX_MLMODELC_ENTRIES,
};
use crate::cpu_stages::{
    is_cpu_hosted_subgraph, is_regular_cpu_stages_file, CpuStagesStore, CPU_STAGES_FILENAME,
};

pub const MAX_AUDIT_JSON_BYTES: u64 = 64 * 1024;
pub const MAX_BUNDLE_MANIFEST_BYTES: u64 = 64 * 1024;
pub const MAX_VOCODER_TAIL_MIL_BYTES: u64 = 1024 * 1024;
pub const MAX_WARMUP_MODELS: usize = 32;
pub const DEFAULT_MAX_CHAIN_SHARDS: usize = 2;

/// Exact receptive field halo for `vocoder_256_b` (`blocks_3..7 + out_conv`: `5*2 + 3 = 13`).
pub const VOCODER_MIN_STRIP_HALO: usize = 13;
/// Default strip halo for two-shard `vocoder_256_a + vocoder_256_b` when manifest omits it.
pub const VOCODER_DEFAULT_STRIP_HALO: usize = 16;

/// Steady-state active CoreML ANE function budget for the 16-slot hybrid layout:
/// `music0..5` (`verify_8`, 6) + `dspark_draft` (1) + `dspark_append` (`n4`, 1) +
/// `head_raw` (`n8`, 1) + `dit0..2` (`_a/_b`, 6) + `vocoder_256` (1) = **16 functions (32 E5RT bundles)**.
pub const HYBRID_STEADY_ANE_FUNCTIONS: usize = 16;

/// Worst-case active CoreML ANE function count when an extreme song tail (`pos + 8 > capacity`)
/// lazily triggers `music0..5 decode_1`: 16 + 6 = **22 functions (44 E5RT bundles)**, still well
/// under M4 Pro's 52-bundle and M3 Pro's 60-bundle E5RT LRU ceilings.
pub const HYBRID_PEAK_ANE_FUNCTIONS: usize = 22;

/// Steady-state active CoreML ANE function budget for the 8GB-safe two-shard vocoder layout
/// (`vocoder_256_a` + `vocoder_256_b` instead of monolithic `vocoder_256`): **17 functions (34 E5RT bundles)**.
pub const HYBRID_TWO_SHARD_VOCODER_STEADY_ANE_FUNCTIONS: usize = 17;

/// Worst-case active CoreML ANE function count with two-shard vocoder when an extreme song tail
/// lazily triggers `music0..5 decode_1`: 17 + 6 = **23 functions (46 E5RT bundles)**.
pub const HYBRID_TWO_SHARD_VOCODER_PEAK_ANE_FUNCTIONS: usize = 23;

const VOCODER_256_MONO_DIR: &str = "vocoder_256.mlmodelc";
const VOCODER_256_FRONT_DIR: &str = "vocoder_256_a.mlmodelc";
const VOCODER_256_TAIL_DIR: &str = "vocoder_256_b.mlmodelc";
const VOCODER_FEAT_CHANNELS: usize = 512;
const VOCODER_FEAT_FREQ: usize = 32;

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

/// Two-shard pure-FP16 `vocoder_256_a.mlmodelc` + `vocoder_256_b.mlmodelc` specification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Vocoder256TwoShard {
    pub front: PathBuf,
    pub tail: PathBuf,
    pub strip_steps: usize,
    pub strip_halo: usize,
}

/// Resolved 256-frame CoreML vocoder layout (either legacy monolithic or 8GB-safe two-shard).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Vocoder256Spec {
    Monolithic(PathBuf),
    TwoShard(Vocoder256TwoShard),
}

impl Vocoder256Spec {
    pub fn primary_path(&self) -> &Path {
        match self {
            Self::Monolithic(p) => p.as_path(),
            Self::TwoShard(ts) => ts.front.as_path(),
        }
    }
}

/// Single overlapping strip execution plan for two-shard `vocoder_256_b`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VocoderStripPlan {
    pub src_start: usize,
    pub src_end: usize,
    pub crop_start: usize,
    pub crop_end: usize,
    pub dst_start: usize,
}

/// Data-driven warmup entry emitted in `accel_bundle_manifest.json` (`coreml_warmup_models`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CoreMlWarmupEntry {
    pub model: String,
    pub function: Option<String>,
}

/// Build an exact overlapping strip partition covering `0..total_steps` for `vocoder_256_b`.
pub fn build_vocoder_strip_plan(
    total_steps: usize,
    strip_steps: usize,
    strip_halo: usize,
) -> Result<Vec<VocoderStripPlan>, TtsError> {
    if total_steps == 0 {
        return Err(invalid("vocoder strip plan: total_steps must be > 0"));
    }
    if strip_halo < VOCODER_MIN_STRIP_HALO {
        return Err(invalid(format!(
            "vocoder strip plan: strip_halo={strip_halo} must be >= {VOCODER_MIN_STRIP_HALO}"
        )));
    }
    let two_halo = strip_halo
        .checked_mul(2)
        .ok_or_else(|| invalid("vocoder strip plan: strip_halo overflow"))?;
    if strip_steps <= two_halo {
        return Err(invalid(format!(
            "vocoder strip plan: strip_steps={strip_steps} must be > 2 * strip_halo ({two_halo})"
        )));
    }
    if strip_steps > total_steps {
        return Err(invalid(format!(
            "vocoder strip plan: strip_steps={strip_steps} must be <= total_steps={total_steps}"
        )));
    }

    let valid = strip_steps - two_halo;
    let mut strips = Vec::new();
    let mut pos = 0usize;
    while pos < total_steps {
        let plan = if pos == 0 {
            let take = valid.min(total_steps);
            VocoderStripPlan {
                src_start: 0,
                src_end: strip_steps,
                crop_start: 0,
                crop_end: take,
                dst_start: 0,
            }
        } else if total_steps - pos <= valid {
            let take = total_steps - pos;
            VocoderStripPlan {
                src_start: total_steps - strip_steps,
                src_end: total_steps,
                crop_start: strip_steps - take,
                crop_end: strip_steps,
                dst_start: pos,
            }
        } else {
            let src_start = pos.saturating_sub(strip_halo).min(total_steps - strip_steps);
            let crop_start = pos - src_start;
            VocoderStripPlan {
                src_start,
                src_end: src_start + strip_steps,
                crop_start,
                crop_end: crop_start + valid,
                dst_start: pos,
            }
        };
        let take = plan.crop_end - plan.crop_start;
        if plan.src_end > total_steps
            || plan.src_end - plan.src_start != strip_steps
            || plan.crop_end > strip_steps
            || take == 0
        {
            return Err(invalid(format!(
                "vocoder strip plan produced invalid strip {plan:?} for total_steps={total_steps}, strip_steps={strip_steps}"
            )));
        }
        if (plan.src_start > 0 && plan.crop_start < strip_halo)
            || (plan.src_end < total_steps && strip_steps - plan.crop_end < strip_halo)
        {
            return Err(invalid(format!(
                "vocoder strip plan lacks required halo={strip_halo} on inner seam: {plan:?}"
            )));
        }
        pos = plan.dst_start + take;
        strips.push(plan);
    }

    let mut covered = 0usize;
    for s in &strips {
        let take = s.crop_end - s.crop_start;
        if s.dst_start != covered {
            return Err(invalid(format!(
                "vocoder strip plan gap/overlap at dst={} (expected {covered})",
                s.dst_start
            )));
        }
        covered += take;
    }
    if covered != total_steps {
        return Err(invalid(format!(
            "vocoder strip plan covered {covered} steps != total_steps={total_steps}"
        )));
    }
    Ok(strips)
}

/// Summary returned after validating a read-only CoreML ACE bundle directory.
#[derive(Debug, Clone)]
pub struct ValidatedCoreMlBundle {
    pub bundle_dir: PathBuf,
    pub cfg: AceConfig,
    pub subgraphs: Vec<String>,
    pub requirements: BundleRequirements,
    pub vocoder_256: Option<PathBuf>,
    pub vocoder_256_spec: Option<Vocoder256Spec>,
    pub vocoder_128: Option<PathBuf>,
    pub warmup_models: Vec<CoreMlWarmupEntry>,
    pub has_cpu_stages: bool,
    /// Single opened & validated `CpuStagesStore` handed directly to `CoreMlAccelBackend`
    /// so validation and runtime share the exact same instance (zero double-open / mode drift).
    pub cpu_stages: Option<Arc<CpuStagesStore>>,
}

fn invalid(msg: impl Into<String>) -> TtsError {
    TtsError::InvalidModel(msg.into())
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

#[derive(Debug, Clone, PartialEq, Eq)]
enum ManifestVocoder256Spec {
    Monolithic,
    TwoShard {
        strip_steps: usize,
        strip_halo: usize,
    },
}

fn read_bounded_json_object(path: &Path, max_bytes: u64, label: &str) -> Result<serde_json::Value, TtsError> {
    let meta = std::fs::symlink_metadata(path)
        .map_err(|e| invalid(format!("missing {label}: {e}")))?;
    if meta.file_type().is_symlink() || !meta.file_type().is_file() {
        return Err(invalid(format!(
            "{label} must be a regular non-symlink file: {}",
            path.display()
        )));
    }
    if meta.len() == 0 || meta.len() > max_bytes {
        return Err(invalid(format!(
            "{label} size {} out of bounds (1..={max_bytes}): {}",
            meta.len(),
            path.display()
        )));
    }
    let file = std::fs::File::open(path)
        .map_err(|e| invalid(format!("open {label} {}: {e}", path.display())))?;
    let mut buf = Vec::new();
    file.take(max_bytes + 1)
        .read_to_end(&mut buf)
        .map_err(|e| invalid(format!("read {label} {}: {e}", path.display())))?;
    if buf.is_empty() || buf.len() as u64 > max_bytes {
        return Err(invalid(format!("{label} out of bounds: {}", path.display())));
    }
    let parsed: serde_json::Value = serde_json::from_slice(&buf)
        .map_err(|e| invalid(format!("malformed {label} {}: {e}", path.display())))?;
    if !parsed.is_object() {
        return Err(invalid(format!(
            "{label} must be a JSON object: {}",
            path.display()
        )));
    }
    Ok(parsed)
}

fn read_audit_json_object(bundle_dir: &Path, subgraph_id: &str) -> Result<serde_json::Value, TtsError> {
    if !is_safe_id(subgraph_id) {
        return Err(invalid(format!("unsafe subgraph id: {subgraph_id:?}")));
    }
    let path = bundle_dir.join(format!("{subgraph_id}.audit.json"));
    read_bounded_json_object(&path, MAX_AUDIT_JSON_BYTES, &format!("audit JSON for `{subgraph_id}`"))
}

fn parse_manifest_vocoder_256_spec(manifest: &serde_json::Value) -> Result<Option<ManifestVocoder256Spec>, TtsError> {
    let Some(raw) = manifest.get("coreml_vocoder_256") else {
        return Ok(None);
    };
    let obj = raw
        .as_object()
        .ok_or_else(|| invalid("manifest coreml_vocoder_256 must be a JSON object"))?;
    let mode = obj
        .get("mode")
        .and_then(serde_json::Value::as_str)
        .ok_or_else(|| invalid("manifest coreml_vocoder_256.mode must be a string"))?;
    match mode {
        "two_shard" => {
            let front = obj
                .get("front")
                .and_then(serde_json::Value::as_str)
                .ok_or_else(|| invalid("manifest coreml_vocoder_256.front must be a string"))?;
            let tail = obj
                .get("tail")
                .and_then(serde_json::Value::as_str)
                .ok_or_else(|| invalid("manifest coreml_vocoder_256.tail must be a string"))?;
            if front != VOCODER_256_FRONT_DIR {
                return Err(invalid(format!(
                    "manifest coreml_vocoder_256.front must be `{VOCODER_256_FRONT_DIR}`, got {front:?}"
                )));
            }
            if tail != VOCODER_256_TAIL_DIR {
                return Err(invalid(format!(
                    "manifest coreml_vocoder_256.tail must be `{VOCODER_256_TAIL_DIR}`, got {tail:?}"
                )));
            }
            let strip_steps = obj
                .get("strip_steps")
                .and_then(serde_json::Value::as_u64)
                .and_then(|v| usize::try_from(v).ok())
                .filter(|&v| v > 0)
                .ok_or_else(|| {
                    invalid("manifest coreml_vocoder_256.strip_steps must be a positive integer")
                })?;
            let strip_halo = obj
                .get("strip_halo")
                .and_then(serde_json::Value::as_u64)
                .and_then(|v| usize::try_from(v).ok())
                .filter(|&v| v >= VOCODER_MIN_STRIP_HALO)
                .ok_or_else(|| {
                    invalid(format!(
                        "manifest coreml_vocoder_256.strip_halo must be an integer >= {VOCODER_MIN_STRIP_HALO}"
                    ))
                })?;
            Ok(Some(ManifestVocoder256Spec::TwoShard {
                strip_steps,
                strip_halo,
            }))
        }
        "monolithic" => {
            if let Some(model_val) = obj.get("model") {
                let model = model_val
                    .as_str()
                    .ok_or_else(|| invalid("manifest coreml_vocoder_256.model must be a string"))?;
                if model != VOCODER_256_MONO_DIR {
                    return Err(invalid(format!(
                        "manifest coreml_vocoder_256.model must be `{VOCODER_256_MONO_DIR}`, got {model:?}"
                    )));
                }
            }
            Ok(Some(ManifestVocoder256Spec::Monolithic))
        }
        other => Err(invalid(format!(
            "unsupported manifest coreml_vocoder_256.mode: {other:?}"
        ))),
    }
}

fn read_manifest_vocoder_256_spec(bundle_dir: &Path) -> Result<Option<ManifestVocoder256Spec>, TtsError> {
    let path = bundle_dir.join("accel_bundle_manifest.json");
    match std::fs::symlink_metadata(&path) {
        Ok(_) => {}
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(invalid(format!("stat accel_bundle_manifest.json: {e}"))),
    }
    let obj = read_bounded_json_object(&path, MAX_BUNDLE_MANIFEST_BYTES, "accel_bundle_manifest.json")?;
    parse_manifest_vocoder_256_spec(&obj)
}

fn parse_manifest_warmup_models(manifest: &serde_json::Value) -> Result<Vec<CoreMlWarmupEntry>, TtsError> {
    let Some(raw) = manifest.get("coreml_warmup_models") else {
        return Ok(Vec::new());
    };
    let arr = raw
        .as_array()
        .ok_or_else(|| invalid("manifest coreml_warmup_models must be a JSON array"))?;
    if arr.is_empty() || arr.len() > MAX_WARMUP_MODELS {
        return Err(invalid(format!(
            "manifest coreml_warmup_models length {} out of bounds (1..={MAX_WARMUP_MODELS})",
            arr.len()
        )));
    }
    let mut entries = Vec::with_capacity(arr.len());
    let mut seen: HashSet<(String, Option<String>)> = HashSet::with_capacity(arr.len());
    for (idx, item) in arr.iter().enumerate() {
        let obj = item.as_object().ok_or_else(|| {
            invalid(format!("manifest coreml_warmup_models[{idx}] must be an object"))
        })?;
        let model = obj
            .get("model")
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| {
                invalid(format!(
                    "manifest coreml_warmup_models[{idx}].model must be a string"
                ))
            })?;
        if !model.ends_with(".mlmodelc") || !is_safe_filename(model) {
            return Err(invalid(format!(
                "manifest coreml_warmup_models[{idx}].model invalid: {model:?}"
            )));
        }
        let function = match obj.get("function") {
            None | Some(serde_json::Value::Null) => None,
            Some(v) => {
                let s = v.as_str().ok_or_else(|| {
                    invalid(format!(
                        "manifest coreml_warmup_models[{idx}].function must be a string or null"
                    ))
                })?;
                if !is_safe_id(s) {
                    return Err(invalid(format!(
                        "manifest coreml_warmup_models[{idx}].function unsafe: {s:?}"
                    )));
                }
                Some(s.to_string())
            }
        };
        let key = (model.to_string(), function.clone());
        if !seen.insert(key) {
            return Err(invalid(format!(
                "manifest coreml_warmup_models[{idx}] duplicates model `{model}` function `{function:?}`"
            )));
        }
        entries.push(CoreMlWarmupEntry {
            model: model.to_string(),
            function,
        });
    }
    Ok(entries)
}

fn allowed_warmup_functions(model_name: &str) -> Option<&'static [&'static str]> {
    match model_name {
        "music0.mlmodelc" | "music1.mlmodelc" | "music2.mlmodelc" | "music3.mlmodelc"
        | "music4.mlmodelc" | "music5.mlmodelc" => Some(&["verify_8", "decode_1", "prefill_16"]),
        "head_raw.mlmodelc" => Some(&["n1", "n8"]),
        "dspark_append.mlmodelc" => Some(&["n1", "n4", "n16"]),
        _ => None,
    }
}

fn validate_warmup_models_against_active(
    warmup_models: &[CoreMlWarmupEntry],
    active_models: &HashSet<String>,
) -> Result<(), TtsError> {
    for (idx, entry) in warmup_models.iter().enumerate() {
        if !active_models.contains(&entry.model) {
            return Err(invalid(format!(
                "manifest coreml_warmup_models[{idx}].model `{}` is not an active .mlmodelc in this bundle",
                entry.model
            )));
        }
        if let Some(ref fn_name) = entry.function {
            if fn_name.len() > 64 {
                return Err(invalid(format!(
                    "manifest coreml_warmup_models[{idx}].function length {} exceeds 64",
                    fn_name.len()
                )));
            }
            match allowed_warmup_functions(&entry.model) {
                Some(allowed) => {
                    if !allowed.contains(&fn_name.as_str()) {
                        return Err(invalid(format!(
                            "manifest coreml_warmup_models[{idx}].function `{fn_name}` is not allowed for `{}` (allowed: {allowed:?})",
                            entry.model
                        )));
                    }
                }
                None => {
                    if fn_name != "main" {
                        return Err(invalid(format!(
                            "manifest coreml_warmup_models[{idx}].function `{fn_name}` invalid for single-function model `{}`",
                            entry.model
                        )));
                    }
                }
            }
        }
    }
    Ok(())
}

fn check_reserved_vocoder_dir(path: &Path) -> Result<bool, TtsError> {
    match std::fs::symlink_metadata(path) {
        Ok(meta) if meta.file_type().is_symlink() => Err(invalid(format!(
            "reserved CoreML vocoder path must not be a symlink: {}",
            path.display()
        ))),
        Ok(meta) if !meta.file_type().is_dir() => Err(invalid(format!(
            "reserved CoreML vocoder path must be a directory: {}",
            path.display()
        ))),
        Ok(_) => Ok(true),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(invalid(format!("stat {}: {e}", path.display()))),
    }
}

/// Read-only bounded parser extracting `T` from `vocoder_256_b.mlmodelc/model.mil`'s
/// exact `func main<...>(tensor<fp16, [1, 512, T, 32]> <name>)` signature.
///
/// Returns `Ok(None)` when `model.mil` is absent, and fails closed if `model.mil` is a symlink,
/// exceeds [`MAX_VOCODER_TAIL_MIL_BYTES`], or declares a malformed/non-FP16/wrong-shape/multi-arg input.
pub fn parse_vocoder_tail_strip_steps_from_mil(tail_mlc: &Path) -> Result<Option<usize>, TtsError> {
    let mil_path = tail_mlc.join("model.mil");
    let meta = match std::fs::symlink_metadata(&mil_path) {
        Ok(m) => m,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => {
            return Err(invalid(format!(
                "stat {}: {e}",
                mil_path.display()
            )));
        }
    };
    if meta.file_type().is_symlink() || !meta.file_type().is_file() {
        return Err(invalid(format!(
            "vocoder tail model.mil must be a regular non-symlink file: {}",
            mil_path.display()
        )));
    }
    if meta.len() == 0 || meta.len() > MAX_VOCODER_TAIL_MIL_BYTES {
        return Err(invalid(format!(
            "vocoder tail model.mil size {} out of bounds (1..={MAX_VOCODER_TAIL_MIL_BYTES}): {}",
            meta.len(),
            mil_path.display()
        )));
    }
    let file = std::fs::File::open(&mil_path)
        .map_err(|e| invalid(format!("open {}: {e}", mil_path.display())))?;
    let mut buf = Vec::new();
    file.take(MAX_VOCODER_TAIL_MIL_BYTES + 1)
        .read_to_end(&mut buf)
        .map_err(|e| invalid(format!("read {}: {e}", mil_path.display())))?;
    if buf.is_empty() || buf.len() as u64 > MAX_VOCODER_TAIL_MIL_BYTES {
        return Err(invalid(format!(
            "vocoder tail model.mil out of bounds: {}",
            mil_path.display()
        )));
    }
    let text = std::str::from_utf8(&buf)
        .map_err(|e| invalid(format!("vocoder tail model.mil is not valid UTF-8: {e}")))?;

    // Match an exact non-comment `func main` declaration line.
    let mut found_header: Option<&str> = None;
    for line_start in std::iter::once(0usize).chain(text.match_indices('\n').map(|(i, _)| i + 1)) {
        let rest = &text[line_start..];
        let trimmed = rest.trim_start_matches([' ', '\t', '\r']);
        if trimmed.starts_with("//") {
            continue;
        }
        if let Some(after_func) = trimmed.strip_prefix("func") {
            if !after_func.starts_with(|c: char| c.is_ascii_whitespace()) {
                continue;
            }
            let after_ws = after_func.trim_start_matches(|c: char| c.is_ascii_whitespace());
            if let Some(after_main) = after_ws.strip_prefix("main") {
                if after_main.starts_with(|c: char| c.is_ascii_whitespace() || c == '<' || c == '(') {
                    if found_header.is_some() {
                        return Err(invalid("vocoder_256_b model.mil contains multiple `func main` declarations"));
                    }
                    found_header = Some(after_main);
                }
            }
        }
    }
    let after_main = found_header
        .ok_or_else(|| invalid("vocoder_256_b model.mil missing `func main` declaration"))?;
    let mut cursor = after_main.trim_start();
    if let Some(after_lt) = cursor.strip_prefix('<') {
        let gt = after_lt
            .find('>')
            .ok_or_else(|| invalid("vocoder_256_b model.mil unclosed target tag `<...>` on `func main`"))?;
        cursor = after_lt[gt + 1..].trim_start();
    }
    let after_lp = cursor
        .strip_prefix('(')
        .ok_or_else(|| invalid("vocoder_256_b model.mil `func main` missing `(` after name/tag"))?;
    // Find matching `)` strictly before `{`.
    let body_pos = after_lp
        .find('{')
        .ok_or_else(|| invalid("vocoder_256_b model.mil `func main` missing `{`"))?;
    let mut depth = 1usize;
    let mut close_rel = None;
    for (i, ch) in after_lp[..body_pos].char_indices() {
        match ch {
            '(' => depth += 1,
            ')' => {
                depth -= 1;
                if depth == 0 {
                    close_rel = Some(i);
                    break;
                }
            }
            _ => {}
        }
    }
    let close_paren = close_rel
        .ok_or_else(|| invalid("vocoder_256_b model.mil `func main` missing matching `)`"))?;
    let compact: String = after_lp[..close_paren]
        .chars()
        .filter(|c| !c.is_ascii_whitespace())
        .collect();
    let spec_rest = compact
        .strip_prefix("tensor<")
        .ok_or_else(|| invalid("vocoder_256_b model.mil `func main` must start with `tensor<fp16, [1, 512, T, 32]>`"))?;
    let gt_pos = spec_rest
        .find('>')
        .ok_or_else(|| invalid("vocoder_256_b model.mil `func main` has unclosed `tensor<`"))?;
    let spec = &spec_rest[..gt_pos];
    let param_name = &spec_rest[gt_pos + 1..];
    if param_name != "feat" {
        return Err(invalid(format!(
            "vocoder_256_b model.mil `func main` input parameter must be named `feat`, found `{param_name}`"
        )));
    }
    let (dtype, shape_raw) = spec
        .split_once(',')
        .ok_or_else(|| invalid(format!("vocoder_256_b model.mil malformed tensor spec: `{spec}`")))?;
    if dtype != "fp16" {
        return Err(invalid(format!(
            "vocoder_256_b model.mil input dtype must be fp16, got `{dtype}`"
        )));
    }
    let shape_inner = shape_raw
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .ok_or_else(|| {
            invalid(format!(
                "vocoder_256_b model.mil malformed input shape: `{shape_raw}`"
            ))
        })?;
    let dims: Vec<usize> = shape_inner
        .split(',')
        .map(|d| {
            d.parse::<usize>().map_err(|_| {
                invalid(format!(
                    "vocoder_256_b model.mil non-integer input dim `{d}` in `[{shape_inner}]`"
                ))
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    if dims.len() != 4
        || dims[0] != 1
        || dims[1] != VOCODER_FEAT_CHANNELS
        || dims[3] != VOCODER_FEAT_FREQ
        || dims[2] == 0
    {
        return Err(invalid(format!(
            "vocoder_256_b model.mil input shape must be [1, {VOCODER_FEAT_CHANNELS}, T, {VOCODER_FEAT_FREQ}], got {dims:?}"
        )));
    }
    Ok(Some(dims[2]))
}

/// Validate a single `<id>.audit.json` file strictly read-only (no symlink, bounded <= 64 KiB,
/// non-empty, valid JSON object).
pub fn validate_audit_json(bundle_dir: &Path, subgraph_id: &str) -> Result<(), TtsError> {
    let _ = read_audit_json_object(bundle_dir, subgraph_id)?;
    Ok(())
}

/// Read optional `outputs.align_attn == [1, cap]` from `<subgraph_id>.audit.json`.
/// Returns `Ok(None)` when the audit file is absent (unit test fixtures) or omits `align_attn`.
pub(crate) fn read_lm_align_attn_cap(
    bundle_dir: &Path,
    subgraph_id: &str,
    max_cap: usize,
) -> Result<Option<usize>, TtsError> {
    if !is_safe_id(subgraph_id) {
        return Err(invalid(format!("unsafe subgraph id: {subgraph_id:?}")));
    }
    let path = bundle_dir.join(format!("{subgraph_id}.audit.json"));
    match std::fs::symlink_metadata(&path) {
        Ok(_) => {}
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(invalid(format!("stat audit JSON {}: {e}", path.display()))),
    }
    let obj = read_audit_json_object(bundle_dir, subgraph_id)?;
    let parse_cap = |field: &str, expected_n: u64| -> Result<Option<usize>, TtsError> {
        let Some(raw) = obj.get(field).and_then(|m| m.get("align_attn")) else {
            return Ok(None);
        };
        let arr = raw.as_array().ok_or_else(|| {
            invalid(format!("{subgraph_id}.audit.json {field}.align_attn must be [n, cap]"))
        })?;
        if arr.len() != 2 {
            return Err(invalid(format!("{subgraph_id}.audit.json {field}.align_attn must have rank 2")));
        }
        let n = arr[0].as_u64().ok_or_else(|| invalid("invalid align_attn dim[0]"))?;
        let cap = arr[1].as_u64().ok_or_else(|| invalid("invalid align_attn dim[1]"))? as usize;
        if n != expected_n || cap == 0 || cap > max_cap {
            return Err(invalid(format!(
                "{subgraph_id}.audit.json {field}.align_attn=[{n}, {cap}] invalid (expected n={expected_n}, max_cap={max_cap})"
            )));
        }
        Ok(Some(cap))
    };
    let base_cap = parse_cap("outputs", 1)?;
    if obj.get("v8_outputs").is_some() {
        let v8_cap = parse_cap("v8_outputs", voice_ace::dspark::DSPARK_BLOCK_SIZE as u64)?;
        if v8_cap != base_cap {
            return Err(invalid(format!(
                "{subgraph_id}.audit.json align_attn mismatch: outputs={base_cap:?} v8_outputs={v8_cap:?}"
            )));
        }
    }
    Ok(base_cap)
}

/// Resolve and validate available CoreML vocoder `.mlmodelc` directories in `bundle_dir`.
///
/// Supports both legacy monolithic `vocoder_256.mlmodelc` and 8GB-safe two-shard
/// `vocoder_256_a.mlmodelc` + `vocoder_256_b.mlmodelc`, failing closed on symlinks,
/// ambiguous coexistence, lone shards, or manifest vs `model.mil` disagreement.
pub fn resolve_vocoder_spec(
    bundle_dir: &Path,
    allow_256: bool,
) -> Result<(Option<Vocoder256Spec>, Option<PathBuf>), TtsError> {
    let p_mono = bundle_dir.join(VOCODER_256_MONO_DIR);
    let p_front = bundle_dir.join(VOCODER_256_FRONT_DIR);
    let p_tail = bundle_dir.join(VOCODER_256_TAIL_DIR);
    let p128 = bundle_dir.join("vocoder_128.mlmodelc");

    let has_mono = check_reserved_vocoder_dir(&p_mono)?;
    let has_front = check_reserved_vocoder_dir(&p_front)?;
    let has_tail = check_reserved_vocoder_dir(&p_tail)?;
    let has_128 = check_reserved_vocoder_dir(&p128)?;

    if has_mono && (has_front || has_tail) {
        return Err(invalid(format!(
            "ambiguous CoreML vocoder_256 layout in {}: both `{VOCODER_256_MONO_DIR}` and two-shard `_a`/`_b` exist",
            bundle_dir.display()
        )));
    }
    if has_front != has_tail {
        let present = if has_front {
            VOCODER_256_FRONT_DIR
        } else {
            VOCODER_256_TAIL_DIR
        };
        return Err(invalid(format!(
            "incomplete two-shard CoreML vocoder_256 in {}: found only `{present}` (need both `{VOCODER_256_FRONT_DIR}` and `{VOCODER_256_TAIL_DIR}`)",
            bundle_dir.display()
        )));
    }

    let man_spec = read_manifest_vocoder_256_spec(bundle_dir)?;
    match man_spec {
        Some(ManifestVocoder256Spec::TwoShard { .. }) if !(has_front && has_tail) => {
            return Err(invalid(
                "manifest coreml_vocoder_256.mode is `two_shard` but vocoder_256_a/b.mlmodelc are missing",
            ));
        }
        Some(ManifestVocoder256Spec::Monolithic) if !has_mono => {
            return Err(invalid(
                "manifest coreml_vocoder_256.mode is `monolithic` but vocoder_256.mlmodelc is missing",
            ));
        }
        _ => {}
    }

    let v256_spec = if allow_256 && has_front && has_tail {
        validate_mlmodelc_dir(&p_front)?;
        validate_mlmodelc_dir(&p_tail)?;
        let (man_steps, man_halo) = match man_spec {
            Some(ManifestVocoder256Spec::TwoShard {
                strip_steps,
                strip_halo,
            }) => (Some(strip_steps), Some(strip_halo)),
            Some(ManifestVocoder256Spec::Monolithic) => {
                return Err(invalid(
                    "manifest coreml_vocoder_256.mode is `monolithic` but bundle contains two-shard vocoder_256_a/b.mlmodelc",
                ));
            }
            None => (None, None),
        };
        let mil_steps = parse_vocoder_tail_strip_steps_from_mil(&p_tail)?;
        if let (Some(ms), Some(ts)) = (man_steps, mil_steps) {
            if ms != ts {
                return Err(invalid(format!(
                    "vocoder_256_b strip_steps mismatch: manifest={ms} vs model.mil={ts}"
                )));
            }
        }
        let strip_steps = man_steps.or(mil_steps).ok_or_else(|| {
            invalid(
                "two-shard vocoder_256 requires strip_steps from accel_bundle_manifest.json (`coreml_vocoder_256`) or vocoder_256_b.mlmodelc/model.mil",
            )
        })?;
        let strip_halo = man_halo.unwrap_or(VOCODER_DEFAULT_STRIP_HALO);
        let _ = build_vocoder_strip_plan(
            voice_ace::audio::ACE_STFT_STEPS_256,
            strip_steps,
            strip_halo,
        )?;
        Some(Vocoder256Spec::TwoShard(Vocoder256TwoShard {
            front: p_front,
            tail: p_tail,
            strip_steps,
            strip_halo,
        }))
    } else if allow_256 && has_mono {
        validate_mlmodelc_dir(&p_mono)?;
        if let Some(ManifestVocoder256Spec::TwoShard { .. }) = man_spec {
            return Err(invalid(
                "manifest coreml_vocoder_256.mode is `two_shard` but bundle contains monolithic vocoder_256.mlmodelc",
            ));
        }
        Some(Vocoder256Spec::Monolithic(p_mono))
    } else {
        None
    };

    let v128 = if has_128 {
        validate_mlmodelc_dir(&p128)?;
        Some(p128)
    } else {
        None
    };

    if v256_spec.is_none() && v128.is_none() {
        return Err(invalid(format!(
            "no valid CoreML vocoder (vocoder_256.mlmodelc, vocoder_256_a/b.mlmodelc, or vocoder_128.mlmodelc) in {}",
            bundle_dir.display()
        )));
    }
    Ok((v256_spec, v128))
}

/// Resolve and validate available CoreML vocoder `.mlmodelc` directories in `bundle_dir`.
/// Returns `(vocoder_256_primary, vocoder_128)` requiring at least one valid vocoder.
pub fn resolve_vocoder_paths(
    bundle_dir: &Path,
    allow_256: bool,
) -> Result<(Option<PathBuf>, Option<PathBuf>), TtsError> {
    let (v256_spec, v128) = resolve_vocoder_spec(bundle_dir, allow_256)?;
    Ok((v256_spec.map(|s| s.primary_path().to_path_buf()), v128))
}

/// Validate a CoreML DSpark Markov filename matching Python `bbpack.py` / `manifest_gen.py`:
/// `^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$`, no `".."`, and case-insensitive `.bin` suffix.
fn validate_markov_asset_filename(name: &str) -> Result<(), TtsError> {
    let bytes = name.as_bytes();
    let ok = !bytes.is_empty()
        && bytes.len() <= 128
        && bytes[0].is_ascii_alphanumeric()
        && !name.contains("..")
        && bytes
            .iter()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
        && name.to_ascii_lowercase().ends_with(".bin");
    if !ok {
        return Err(invalid(format!("unsafe dspark markov_asset: {name:?}")));
    }
    Ok(())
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

    let manifest_obj = read_bounded_json_object(
        &bundle_dir.join("accel_bundle_manifest.json"),
        MAX_BUNDLE_MANIFEST_BYTES,
        "accel_bundle_manifest.json",
    )?;
    let _ = parse_manifest_vocoder_256_spec(&manifest_obj)?;
    let warmup_models = parse_manifest_warmup_models(&manifest_obj)?;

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
    if has_cpu_stages && cfg.dspark.is_none() {
        return Err(invalid(
            "16-slot cpu_stages hybrid bundle requires dspark metadata",
        ));
    }

    let required = required_logical_subgraphs(&cfg)?;
    let declared: HashSet<&str> = manifest_meta.subgraphs.iter().map(String::as_str).collect();
    for req_id in &required {
        // Slim 16-slot hybrid DSpark bundles may omit the redundant `head` subgraph because
        // `head_raw` is mandatory and covers both DSpark and CPU-RMSNorm fallback paths.
        if has_cpu_stages && cfg.dspark.is_some() && *req_id == "head" {
            continue;
        }
        if !declared.contains(req_id) {
            return Err(invalid(format!(
                "CoreML bundle manifest missing required subgraph `{req_id}`"
            )));
        }
    }
    if has_cpu_stages && !declared.contains("head") {
        let entries = std::fs::read_dir(bundle_dir)
            .map_err(|e| invalid(format!("cannot list CoreML bundle dir: {e}")))?;
        for entry in entries {
            let entry = entry.map_err(|e| invalid(format!("failed reading CoreML bundle dir: {e}")))?;
            let Some(name) = entry.file_name().to_str().map(str::to_owned) else {
                continue;
            };
            let lower = name.to_ascii_lowercase();
            let is_stray_head = lower == "head.mlmodelc"
                || lower == "head.audit.json"
                || (lower.starts_with("head_")
                    && lower != "head_raw.mlmodelc"
                    && lower.ends_with(".mlmodelc"));
            if is_stray_head {
                return Err(invalid(format!(
                    "CoreML bundle omits `head` from manifest subgraphs but contains stray `{name}`"
                )));
            }
        }
    }

    let mut active_models: HashSet<String> = HashSet::new();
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
        // In 16-slot hybrid mode, `head.mlmodelc` is a lazy fallback and not steady-state active.
        if !(has_cpu_stages && id == "head") {
            for p in paths {
                if let Some(name) = p.file_name().and_then(|n| n.to_str()) {
                    active_models.insert(name.to_string());
                }
            }
        }
    }

    let mut allowed_bin: Option<&str> = None;
    if let Some(ref ds) = cfg.dspark {
        let app_paths = resolve_subgraph_model_paths(bundle_dir, "dspark_append", 1)?;
        for p in app_paths {
            if let Some(name) = p.file_name().and_then(|n| n.to_str()) {
                active_models.insert(name.to_string());
            }
        }
        if let Some(ref markov_name) = ds.markov_asset {
            validate_markov_asset_filename(markov_name)?;
            validate_non_empty_regular_file(&bundle_dir.join(markov_name), "dspark markov_asset")?;
            allowed_bin = Some(markov_name.as_str());
        } else {
            let default_markov = bundle_dir.join("dspark_markov.bin");
            if std::fs::symlink_metadata(&default_markov).is_ok() {
                validate_non_empty_regular_file(&default_markov, "dspark_markov.bin")?;
            }
            allowed_bin = Some("dspark_markov.bin");
        }
    }
    for entry in std::fs::read_dir(bundle_dir)
        .map_err(|e| invalid(format!("cannot list CoreML bundle dir: {e}")))?
    {
        let entry =
            entry.map_err(|e| invalid(format!("failed reading CoreML bundle dir: {e}")))?;
        let Some(name) = entry.file_name().to_str().map(str::to_owned) else {
            continue;
        };
        if name.to_ascii_lowercase().ends_with(".bin") && Some(name.as_str()) != allowed_bin {
            return Err(invalid(format!(
                "CoreML bundle contains undeclared stray top-level `.bin` file `{name}`"
            )));
        }
    }

    let (vocoder_256_spec, vocoder_128) = resolve_vocoder_spec(bundle_dir, true)?;
    if has_cpu_stages {
        if vocoder_256_spec.is_none() {
            return Err(invalid(
                "16-slot cpu_stages hybrid bundle requires vocoder_256.mlmodelc or vocoder_256_a/b.mlmodelc",
            ));
        }
        if vocoder_128.is_some() {
            return Err(invalid(
                "16-slot cpu_stages hybrid bundle forbids vocoder_128.mlmodelc (short songs use decode_128_via_256)",
            ));
        }
    }
    match vocoder_256_spec {
        Some(Vocoder256Spec::TwoShard(ref ts)) => {
            if let Some(name) = ts.front.file_name().and_then(|n| n.to_str()) {
                active_models.insert(name.to_string());
            }
            if let Some(name) = ts.tail.file_name().and_then(|n| n.to_str()) {
                active_models.insert(name.to_string());
            }
        }
        Some(Vocoder256Spec::Monolithic(ref p)) => {
            if let Some(name) = p.file_name().and_then(|n| n.to_str()) {
                active_models.insert(name.to_string());
            }
        }
        None => {}
    }
    if let Some(ref p128) = vocoder_128 {
        if let Some(name) = p128.file_name().and_then(|n| n.to_str()) {
            active_models.insert(name.to_string());
        }
    }
    validate_warmup_models_against_active(&warmup_models, &active_models)?;

    // Open `CpuStagesStore` only after all cheap metadata/audit/directory checks pass so corrupt
    // bundles fail fast without spinning up thread pools.
    let cpu_stages = if has_cpu_stages {
        Some(Arc::new(CpuStagesStore::open_with_fingerprint(
            &cpu_stages_path,
            cfg.model_fp,
        )?))
    } else {
        None
    };

    let vocoder_256 = vocoder_256_spec
        .as_ref()
        .map(|s| s.primary_path().to_path_buf());

    Ok(ValidatedCoreMlBundle {
        bundle_dir: bundle_dir.to_path_buf(),
        cfg,
        subgraphs: manifest_meta.subgraphs,
        requirements: manifest_meta.requirements,
        vocoder_256,
        vocoder_256_spec,
        vocoder_128,
        warmup_models,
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

    fn write_two_shard_vocoder_mil(tail_dir: &Path, dtype: &str, c: usize, t: usize, f: usize) {
        let mil = format!(
            "program(1.3)\n[buildInfo = dict<string, string>({{}})]\n{{\n    func main<ios18>(tensor<{dtype}, [1, {c}, {t}, {f}]> feat) {{\n    }} -> (feat);\n}}\n"
        );
        std::fs::write(tail_dir.join("model.mil"), mil).unwrap();
    }

    fn write_16_slot_two_shard_bundle(
        dir: &Path,
        strip_steps: usize,
        strip_halo: usize,
        with_mil: bool,
        with_manifest_spec: bool,
        with_warmup: bool,
    ) {
        write_16_slot_bundle(dir, 0xAA);
        std::fs::remove_dir_all(dir.join("vocoder_256.mlmodelc")).unwrap();
        write_valid_mlmodelc(&dir.join("vocoder_256_a.mlmodelc"));
        write_valid_mlmodelc(&dir.join("vocoder_256_b.mlmodelc"));
        if with_mil {
            write_two_shard_vocoder_mil(
                &dir.join("vocoder_256_b.mlmodelc"),
                "fp16",
                512,
                strip_steps,
                32,
            );
        }
        let man_path = dir.join("accel_bundle_manifest.json");
        let mut doc: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&man_path).unwrap()).unwrap();
        if with_manifest_spec {
            doc["coreml_vocoder_256"] = serde_json::json!({
                "mode": "two_shard",
                "front": "vocoder_256_a.mlmodelc",
                "tail": "vocoder_256_b.mlmodelc",
                "strip_steps": strip_steps,
                "strip_halo": strip_halo,
            });
        }
        if with_warmup {
            doc["coreml_warmup_models"] = serde_json::json!([
                {"model": "music0.mlmodelc", "function": "verify_8"},
                {"model": "vocoder_256_a.mlmodelc"},
                {"model": "vocoder_256_b.mlmodelc"}
            ]);
        }
        std::fs::write(&man_path, serde_json::to_vec_pretty(&doc).unwrap()).unwrap();
    }

    #[test]
    fn strip_plan_partitions_1024_and_enforces_halo_bounds() {
        for &(strip_steps, halo) in &[(160usize, 16usize), (288, 16), (96, 13), (40, 16), (1024, 16)] {
            let plan = build_vocoder_strip_plan(1024, strip_steps, halo).unwrap();
            assert!(!plan.is_empty());
            let mut covered = 0usize;
            for s in &plan {
                assert_eq!(s.src_end - s.src_start, strip_steps);
                assert_eq!(s.dst_start, covered);
                let take = s.crop_end - s.crop_start;
                assert!(take > 0);
                if s.src_start > 0 {
                    assert!(s.crop_start >= halo);
                }
                if s.src_end < 1024 {
                    assert!(strip_steps - s.crop_end >= halo);
                }
                covered += take;
            }
            assert_eq!(covered, 1024);
        }

        // Exact 8-strip layout for default (1024, 160, 16).
        assert_eq!(build_vocoder_strip_plan(1024, 160, 16).unwrap().len(), 8);

        assert!(build_vocoder_strip_plan(0, 160, 16).is_err());
        assert!(build_vocoder_strip_plan(1024, 160, 12).is_err());
        assert!(build_vocoder_strip_plan(1024, 32, 16).is_err());
        assert!(build_vocoder_strip_plan(128, 160, 16).is_err());
    }

    #[test]
    fn parses_vocoder_tail_strip_steps_from_mil_and_rejects_bad_signatures() {
        let tmp = TempDir::new("mil_parse");
        let tail = tmp.0.join("vocoder_256_b.mlmodelc");
        write_valid_mlmodelc(&tail);
        assert_eq!(parse_vocoder_tail_strip_steps_from_mil(&tail).unwrap(), None);

        write_two_shard_vocoder_mil(&tail, "fp16", 512, 160, 32);
        assert_eq!(parse_vocoder_tail_strip_steps_from_mil(&tail).unwrap(), Some(160));

        // Flexible whitespace with exact required `feat` parameter name
        std::fs::write(
            tail.join("model.mil"),
            "func main <ios18> (\n  tensor< fp16 , [ 1 , 512 , 224 , 32 ] > feat\n) { } -> (feat);",
        )
        .unwrap();
        assert_eq!(parse_vocoder_tail_strip_steps_from_mil(&tail).unwrap(), Some(224));

        // Renamed input parameter (not `feat`) must fail closed.
        std::fs::write(
            tail.join("model.mil"),
            "func main<ios18>(tensor<fp16, [1, 512, 160, 32]> x) { } -> (x);",
        )
        .unwrap();
        assert!(parse_vocoder_tail_strip_steps_from_mil(&tail).is_err());

        // Non-FP16, wrong channels, multi-arg, commented func main, or trailing junk must fail closed.
        write_two_shard_vocoder_mil(&tail, "fp32", 512, 160, 32);
        assert!(parse_vocoder_tail_strip_steps_from_mil(&tail).is_err());
        write_two_shard_vocoder_mil(&tail, "fp16", 256, 160, 32);
        assert!(parse_vocoder_tail_strip_steps_from_mil(&tail).is_err());
        write_two_shard_vocoder_mil(&tail, "fp16", 512, 160, 64);
        assert!(parse_vocoder_tail_strip_steps_from_mil(&tail).is_err());
        std::fs::write(
            tail.join("model.mil"),
            "func main<ios18>(tensor<fp16, [1, 512, 160, 32]> a, tensor<fp16, [1]> b) { } -> (a);",
        )
        .unwrap();
        assert!(parse_vocoder_tail_strip_steps_from_mil(&tail).is_err());
        std::fs::write(
            tail.join("model.mil"),
            "// func main<ios18>(tensor<fp16, [1, 512, 160, 32]> feat) { }\nlet x = tensor<fp16, [1, 512, 224, 32]>(feat);",
        )
        .unwrap();
        assert!(parse_vocoder_tail_strip_steps_from_mil(&tail).is_err());
        std::fs::write(tail.join("model.mil"), "not valid mil").unwrap();
        assert!(parse_vocoder_tail_strip_steps_from_mil(&tail).is_err());
    }

    #[test]
    fn resolves_two_shard_vocoder_and_fails_closed_on_conflicts_or_bad_warmup() {
        let ok = TempDir::new("two_shard_ok");
        write_16_slot_two_shard_bundle(&ok.0, 160, 16, true, true, true);
        let validated = validate_coreml_bundle(&ok.0).expect("two-shard bundle valid");
        assert_eq!(validated.warmup_models.len(), 3);
        match validated.vocoder_256_spec {
            Some(Vocoder256Spec::TwoShard(ref ts)) => {
                assert_eq!(ts.strip_steps, 160);
                assert_eq!(ts.strip_halo, 16);
                assert_eq!(validated.vocoder_256.as_deref(), Some(ts.front.as_path()));
            }
            other => panic!("expected TwoShard, got {other:?}"),
        }

        // Derives strip_steps purely from model.mil when manifest omits coreml_vocoder_256.
        let mil_only = TempDir::new("two_shard_mil_only");
        write_16_slot_two_shard_bundle(&mil_only.0, 224, 16, true, false, false);
        let v_mil = validate_coreml_bundle(&mil_only.0).expect("mil-only two-shard valid");
        match v_mil.vocoder_256_spec {
            Some(Vocoder256Spec::TwoShard(ref ts)) => {
                assert_eq!(ts.strip_steps, 224);
                assert_eq!(ts.strip_halo, VOCODER_DEFAULT_STRIP_HALO);
            }
            other => panic!("expected TwoShard, got {other:?}"),
        }

        // Manifest vs model.mil disagreement must fail closed.
        let mismatch = TempDir::new("two_shard_mismatch");
        write_16_slot_two_shard_bundle(&mismatch.0, 160, 16, true, true, false);
        write_two_shard_vocoder_mil(&mismatch.0.join("vocoder_256_b.mlmodelc"), "fp16", 512, 224, 32);
        let err = validate_coreml_bundle(&mismatch.0).expect_err("mismatch must fail");
        assert!(err.to_string().contains("mismatch"), "unexpected err: {err}");

        // Neither manifest nor model.mil -> fail closed.
        let no_src = TempDir::new("two_shard_no_strip");
        write_16_slot_two_shard_bundle(&no_src.0, 160, 16, false, false, false);
        assert!(validate_coreml_bundle(&no_src.0).is_err());

        // Ambiguous coexistence with monolithic vocoder_256.mlmodelc -> fail closed.
        let ambig = TempDir::new("two_shard_ambig");
        write_16_slot_two_shard_bundle(&ambig.0, 160, 16, true, true, false);
        write_valid_mlmodelc(&ambig.0.join("vocoder_256.mlmodelc"));
        assert!(validate_coreml_bundle(&ambig.0).is_err());

        // Lone `_a` without `_b` -> fail closed.
        let lone_a = TempDir::new("two_shard_lone_a");
        write_16_slot_two_shard_bundle(&lone_a.0, 160, 16, false, false, false);
        std::fs::remove_dir_all(lone_a.0.join("vocoder_256_b.mlmodelc")).unwrap();
        assert!(validate_coreml_bundle(&lone_a.0).is_err());

        // Empty, unsafe, duplicate, bogus, inactive head, or > MAX_WARMUP_MODELS -> fail closed.
        let bad_warm = TempDir::new("two_shard_bad_warm");
        write_16_slot_two_shard_bundle(&bad_warm.0, 160, 16, true, true, false);
        let mp = bad_warm.0.join("accel_bundle_manifest.json");
        let mut doc: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&mp).unwrap()).unwrap();
        for bad_list in [
            serde_json::json!([]),
            serde_json::json!([{"model": "../evil.mlmodelc"}]),
            serde_json::json!([{"model": "nonexistent.mlmodelc"}]),
            serde_json::json!([{"model": "vocoder_256.mlmodelc"}]),
            serde_json::json!([{"model": "head.mlmodelc"}]),
            serde_json::json!([{"model": "music0.mlmodelc", "function": "does_not_exist"}]),
            serde_json::json!([{"model": "vocoder_256_a.mlmodelc", "function": "verify_8"}]),
            serde_json::json!([{"model": "music0.mlmodelc", "function": "a".repeat(65)}]),
            serde_json::json!([
                {"model": "music0.mlmodelc", "function": "verify_8"},
                {"model": "music0.mlmodelc", "function": "verify_8"}
            ]),
            serde_json::Value::Array(
                (0..=MAX_WARMUP_MODELS)
                    .map(|i| serde_json::json!({"model": format!("m{i}.mlmodelc")}))
                    .collect(),
            ),
        ] {
            doc["coreml_warmup_models"] = bad_list;
            std::fs::write(&mp, serde_json::to_vec(&doc).unwrap()).unwrap();
            assert!(
                validate_coreml_bundle(&bad_warm.0).is_err(),
                "expected invalid warmup list to fail: {}",
                doc["coreml_warmup_models"]
            );
        }

        // Regular file at reserved vocoder path must fail closed (never silently treated as absent).
        let file_voc = TempDir::new("voc_regular_file");
        write_16_slot_two_shard_bundle(&file_voc.0, 160, 16, true, true, false);
        std::fs::write(file_voc.0.join("vocoder_128.mlmodelc"), b"not-a-dir").unwrap();
        assert!(resolve_vocoder_spec(&file_voc.0, true).is_err());

        // Manifest declares two_shard / monolithic but matching layout is missing on disk.
        let declared_missing = TempDir::new("voc_declared_missing");
        write_16_slot_two_shard_bundle(&declared_missing.0, 160, 16, true, true, false);
        std::fs::remove_dir_all(declared_missing.0.join("vocoder_256_a.mlmodelc")).unwrap();
        std::fs::remove_dir_all(declared_missing.0.join("vocoder_256_b.mlmodelc")).unwrap();
        write_valid_mlmodelc(&declared_missing.0.join("vocoder_128.mlmodelc"));
        assert!(resolve_vocoder_spec(&declared_missing.0, true).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn rejects_symlink_vocoder_shards_and_mil() {
        use std::os::unix::fs::symlink;
        let tmp = TempDir::new("voc_symlink");
        write_16_slot_two_shard_bundle(&tmp.0, 160, 16, false, true, false);
        let real_mil = tmp.0.join("real.mil");
        std::fs::write(
            &real_mil,
            "func main<ios18>(tensor<fp16, [1, 512, 160, 32]> feat) { } -> (feat);",
        )
        .unwrap();
        symlink(&real_mil, tmp.0.join("vocoder_256_b.mlmodelc/model.mil")).unwrap();
        assert!(validate_coreml_bundle(&tmp.0).is_err());

        let tmp2 = TempDir::new("voc_dir_symlink");
        write_16_slot_bundle(&tmp2.0, 0xAA);
        let real_a = tmp2.0.join("real_a.mlmodelc");
        write_valid_mlmodelc(&real_a);
        symlink(&real_a, tmp2.0.join("vocoder_256_a.mlmodelc")).unwrap();
        assert!(resolve_vocoder_spec(&tmp2.0, false).is_err());
    }

    #[test]
    fn validates_slim_v2_bundle_without_head_or_markov_and_rejects_stray_head() {
        let tmp = TempDir::new("slim_v2_ok");
        write_16_slot_two_shard_bundle(&tmp.0, 160, 16, true, true, true);
        std::fs::remove_dir_all(tmp.0.join("head.mlmodelc")).unwrap();
        std::fs::remove_file(tmp.0.join("head.audit.json")).unwrap();
        std::fs::remove_file(tmp.0.join("dspark_markov.bin")).unwrap();

        let man_path = tmp.0.join("accel_bundle_manifest.json");
        let mut doc: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&man_path).unwrap()).unwrap();
        doc["subgraphs"]
            .as_array_mut()
            .unwrap()
            .retain(|v| v.as_str() != Some("head"));
        doc["ace_bundle"]["dspark"]
            .as_object_mut()
            .unwrap()
            .remove("markov_asset");
        std::fs::write(&man_path, serde_json::to_vec_pretty(&doc).unwrap()).unwrap();

        let validated = validate_coreml_bundle(&tmp.0).expect("slim v2 bundle valid");
        assert!(validated.has_cpu_stages);
        assert!(!validated.subgraphs.iter().any(|s| s == "head"));
        assert!(validated.cfg.dspark.as_ref().unwrap().markov_asset.is_none());

        // Stray head.mlmodelc, head_a.mlmodelc, or head.audit.json when `head` is omitted must fail closed.
        write_valid_mlmodelc(&tmp.0.join("head.mlmodelc"));
        assert!(validate_coreml_bundle(&tmp.0).is_err());
        std::fs::remove_dir_all(tmp.0.join("head.mlmodelc")).unwrap();

        write_valid_mlmodelc(&tmp.0.join("head_a.mlmodelc"));
        assert!(validate_coreml_bundle(&tmp.0).is_err());
        std::fs::remove_dir_all(tmp.0.join("head_a.mlmodelc")).unwrap();

        std::fs::write(tmp.0.join("head.audit.json"), br#"{"inputs":{},"outputs":{}}"#).unwrap();
        assert!(validate_coreml_bundle(&tmp.0).is_err());
        std::fs::remove_file(tmp.0.join("head.audit.json")).unwrap();

        // Case-insensitive APFS safety: mixed-case Head.audit.json must also fail closed.
        std::fs::write(tmp.0.join("Head.audit.json"), br#"{"inputs":{},"outputs":{}}"#).unwrap();
        assert!(validate_coreml_bundle(&tmp.0).is_err());
        std::fs::remove_file(tmp.0.join("Head.audit.json")).unwrap();

        // Markov filename parity with Python bbpack.py / compat_gate.py:
        // reject >128-char, non-.bin, whitespace, and stray top-level .bin files; accept .BIN.
        let orig_man = std::fs::read(&man_path).unwrap();
        let long_name = format!("{}.bin", "a".repeat(125)); // 129 chars
        for bad_mk in [long_name.as_str(), "markov.dat", "my markov.bin", "../evil.bin"] {
            let mut d: serde_json::Value = serde_json::from_slice(&orig_man).unwrap();
            d["ace_bundle"]["dspark"]["markov_asset"] = serde_json::json!(bad_mk);
            std::fs::write(&man_path, serde_json::to_vec_pretty(&d).unwrap()).unwrap();
            assert!(validate_coreml_bundle(&tmp.0).is_err(), "expected rejection for {bad_mk:?}");
        }
        let mut d_upper: serde_json::Value = serde_json::from_slice(&orig_man).unwrap();
        d_upper["ace_bundle"]["dspark"]["markov_asset"] = serde_json::json!("CUSTOM_MARKOV.BIN");
        std::fs::write(&man_path, serde_json::to_vec_pretty(&d_upper).unwrap()).unwrap();
        std::fs::write(tmp.0.join("CUSTOM_MARKOV.BIN"), b"ACMK0001").unwrap();
        assert!(validate_coreml_bundle(&tmp.0).is_ok());

        // Coexisting stray dspark_markov.bin alongside CUSTOM_MARKOV.BIN must fail closed.
        std::fs::write(tmp.0.join("dspark_markov.bin"), b"ACMK0001").unwrap();
        assert!(validate_coreml_bundle(&tmp.0).is_err());
        std::fs::remove_file(tmp.0.join("CUSTOM_MARKOV.BIN")).unwrap();
        std::fs::remove_file(tmp.0.join("dspark_markov.bin")).unwrap();

        // Undeclared stray .bin when markov_asset is omitted must fail closed.
        std::fs::write(&man_path, &orig_man).unwrap();
        std::fs::write(tmp.0.join("extra.bin"), b"junk").unwrap();
        assert!(validate_coreml_bundle(&tmp.0).is_err());
    }
}
