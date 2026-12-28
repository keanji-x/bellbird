//! Model-agnostic Android staged asset manifest and bundle manifest discovery.
//!
//! Preserves strict fail-closed safety guards against symlinks, path traversal,
//! stale/revoked files, oversized manifests, and `cpu_fallback` directory escape.

use std::collections::HashSet;
use std::path::{Path, PathBuf};

use crate::observation::{Catalog, Op};

/// Top-level manifest written atomically by Android `AccelAssetStaging.kt` inside `cacheDir`
/// once all per-backend `assets/accel/<backend>/` assets have been SHA-256 verified and committed.
pub const ACCEL_STAGED_MANIFEST_FILENAME: &str = ".accel_staged_manifest";
const ACCEL_BACKEND_MANIFEST_FILENAME: &str = ".accel_backend_manifest";
const ACCEL_INCOMPLETE_STAMP: &str = "INCOMPLETE";

/// Maximum size (64 KiB) accepted when reading `accel_bundle_manifest.json` from `backend_cache_dir`.
pub const MAX_BUNDLE_MANIFEST_BYTES: u64 = 64 * 1024;
const ACCEL_BUNDLE_MANIFEST_FILENAME: &str = "accel_bundle_manifest.json";
const MAX_MIN_VTCM_MB: u64 = 64;

/// Optional graph quantization / precision variant declared in `accel_bundle_manifest.json`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GraphVariant {
    Fp16Mixed,
    IntOnly,
}

/// Hardware capability requirements declared by (or implicitly derived for) a bundle manifest.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct BundleRequirements {
    pub requires_fp16: bool,
    pub min_vtcm_mb: u8,
}

impl BundleRequirements {
    /// Fail-closed check against HAL-reported effective SoC capabilities.
    pub fn check_device(&self, npu: &voice_hal::NpuCapability) -> Result<(), &'static str> {
        match npu.auth_policy {
            voice_hal::AccelAuthPolicy::Denied { reason } => Err(reason),
            voice_hal::AccelAuthPolicy::Authoritative {
                hexagon_arch,
                native_fp16,
                physical_vtcm_mb,
                ..
            } => {
                if self.requires_fp16 {
                    match native_fp16 {
                        voice_hal::CapabilitySupport::Supported => {}
                        voice_hal::CapabilitySupport::Unsupported => return Err("fp16_unsupported"),
                        voice_hal::CapabilitySupport::Unknown => return Err("fp16_unknown"),
                    }
                }
                if self.min_vtcm_mb > 0 {
                    if hexagon_arch == 0 {
                        return Err("vtcm_insufficient");
                    }
                    if physical_vtcm_mb == 0 {
                        return Err("vtcm_unknown");
                    }
                    if physical_vtcm_mb < self.min_vtcm_mb {
                        return Err("vtcm_insufficient");
                    }
                }
                Ok(())
            }
            voice_hal::AccelAuthPolicy::AllowSelfProbe { .. } => {
                if self.requires_fp16 {
                    return Err("fp16_unknown");
                }
                if self.min_vtcm_mb > 0 {
                    return Err("vtcm_unknown");
                }
                Ok(())
            }
        }
    }
}

/// Bounds enforced when parsing optional `compile_options.lm_max_seq` from a bundle manifest.
/// Upper bound matches the physical ACE-Music-V1-Flash weight capacity (`24576`).
pub const MIN_MANIFEST_LM_MAX_SEQ: usize = 64;
pub const MAX_MANIFEST_LM_MAX_SEQ: usize = 24_576;

/// Outcome of inspecting `accel_bundle_manifest.json` inside a backend cache directory.
///
/// Callers MUST distinguish [`BundleManifestStatus::Absent`] (legacy directory without a manifest)
/// from [`BundleManifestStatus::Invalid`] (present but symlinked, oversized, malformed, or
/// containing unsafe subgraph IDs — fail closed, do NOT open plugin).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BundleManifestStatus {
    Absent,
    Valid(BundleManifestMeta),
    Invalid,
}

impl BundleManifestStatus {
    pub fn into_meta(self) -> Option<BundleManifestMeta> {
        match self {
            Self::Valid(meta) => Some(meta),
            Self::Absent | Self::Invalid => None,
        }
    }
}

/// Parsed metadata from a per-backend `accel_bundle_manifest.json`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BundleManifestMeta {
    pub subgraphs: Vec<String>,
    pub lm_max_seq: Option<usize>,
    pub graph_variant: Option<GraphVariant>,
    pub requirements: BundleRequirements,
}

fn parse_bundle_requirements(
    root: &serde_json::Map<String, serde_json::Value>,
) -> Option<(Option<GraphVariant>, BundleRequirements)> {
    let graph_variant = match root.get("graph_variant") {
        None => None,
        Some(v) => match v.as_str()? {
            "fp16_mixed" => Some(GraphVariant::Fp16Mixed),
            "int_only" => Some(GraphVariant::IntOnly),
            _ => return None,
        },
    };

    let mut req_fp16: Option<bool> = None;
    let mut min_vtcm_mb: u8 = 0;
    if let Some(req_val) = root.get("requires") {
        let req = req_val.as_object()?;
        for (k, v) in req {
            match k.as_str() {
                "fp16" => req_fp16 = Some(v.as_bool()?),
                "min_vtcm_mb" => {
                    let n = v.as_u64()?;
                    if n > MAX_MIN_VTCM_MB {
                        return None;
                    }
                    min_vtcm_mb = n as u8;
                }
                _ => return None,
            }
        }
    }

    let mut co_fp16: Option<bool> = None;
    let mut has_qnn_compile_opts = false;
    if let Some(co_val) = root.get("compile_options") {
        let co = co_val.as_object()?;
        has_qnn_compile_opts = co.contains_key("htp_arch") || co.contains_key("fp16_precision");
        if let Some(v) = co.get("fp16_precision") {
            co_fp16 = Some(v.as_bool()?);
        }
    }

    let backend_id = match root.get("backend_id") {
        None => None,
        Some(v) => Some(v.as_str()?),
    };
    let target_tag = root.get("target_tag").and_then(|v| v.as_str());
    let is_non_qnn = match backend_id {
        Some(b) => b != "qnn",
        None => target_tag.is_some_and(|t| !t.starts_with("qnn:")),
    };
    if is_non_qnn
        && (min_vtcm_mb > 0
            || has_qnn_compile_opts
            || graph_variant.is_some()
            || target_tag.is_some_and(|t| t.starts_with("qnn:")))
    {
        return None;
    }

    if graph_variant == Some(GraphVariant::IntOnly) && req_fp16 == Some(true) {
        return None;
    }
    if graph_variant == Some(GraphVariant::Fp16Mixed) && req_fp16 == Some(false) {
        return None;
    }
    if co_fp16 == Some(true)
        && (req_fp16 == Some(false) || graph_variant == Some(GraphVariant::IntOnly))
    {
        return None;
    }

    let is_qnn = !is_non_qnn
        && (backend_id == Some("qnn")
            || target_tag.is_some_and(|t| t.starts_with("qnn:"))
            || has_qnn_compile_opts);
    if co_fp16 == Some(false)
        && (req_fp16 == Some(true)
            || graph_variant == Some(GraphVariant::Fp16Mixed)
            || (is_qnn && req_fp16 != Some(false) && graph_variant != Some(GraphVariant::IntOnly)))
    {
        return None;
    }
    let requires_fp16 = match req_fp16 {
        Some(explicit) => explicit,
        None if is_qnn => graph_variant != Some(GraphVariant::IntOnly),
        None => false,
    };

    Some((
        graph_variant,
        BundleRequirements {
            requires_fp16,
            min_vtcm_mb,
        },
    ))
}

fn is_safe_staged_asset_name(name: &str) -> bool {
    if name.is_empty()
        || name.len() > 160
        || name.starts_with('.')
        || name.contains('/')
        || name.contains('\\')
        || name.contains("..")
        || name.bytes().any(|b| b < 0x20 || b == 0x7f)
    {
        return false;
    }
    let lower = name.to_ascii_lowercase();
    lower.ends_with(".onnx")
        || lower.ends_with(".onnx.data")
        || lower.ends_with(".tflite")
        || lower.ends_with(".bin")
        || lower.ends_with(".json")
}

fn is_lower_hex_sha256(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn is_real_non_symlink_dir(p: &Path) -> bool {
    std::fs::symlink_metadata(p).is_ok_and(|m| m.file_type().is_dir())
}

fn is_real_non_symlink_file(p: &Path) -> bool {
    std::fs::symlink_metadata(p).is_ok_and(|m| m.file_type().is_file())
}

fn is_valid_generation_dir_name(name: &str) -> bool {
    let Some(hex) = name.strip_prefix("gen_") else {
        return false;
    };
    hex.len() == 16 && hex.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// Verify and parse the Android top-level `.accel_staged_manifest` inside `cache_dir`.
///
/// Fail-closed rules (closes Android `cpu_fallback` plugin-escape and stale/revoked-file shadowing):
/// - Returns `None` if `cache_dir` ends with `cpu_fallback`, is a symlink, or if
///   `.accel_staged_manifest` is missing, a symlink, unreadable, empty, or stamped `INCOMPLETE`.
/// - Every listed `backend_id` must be unique, pass `is_valid_backend_id`, have a committed,
///   non-symlink `cache_dir/accel/<backend_id>/.accel_backend_manifest` whose line 1 matches the
///   top-level stamp and whose line 2 names a generation-isolated `gen=<gen_16hex>` directory.
/// - The generation directory `cache_dir/accel/<backend_id>/<gen_16hex>` must be a real
///   non-symlink directory containing ONLY the exact non-empty unique `<name>\t<size>\t<sha256>`
///   entries listed in `.accel_backend_manifest` (zero stray/revoked files!).
/// - For `qnn` and `litert`, the staged file set MUST explicitly include
///   `accel_bundle_manifest.json` so a lone unrelated JSON file can never authorize them.
pub fn parse_android_staged_manifest(cache_dir: &Path) -> Option<Vec<(String, PathBuf)>> {
    if cache_dir.file_name().and_then(|n| n.to_str()) == Some("cpu_fallback") {
        return None;
    }
    if !is_real_non_symlink_dir(cache_dir) {
        return None;
    }
    let manifest_path = cache_dir.join(ACCEL_STAGED_MANIFEST_FILENAME);
    if !is_real_non_symlink_file(&manifest_path) {
        return None;
    }
    let accel_root = cache_dir.join("accel");
    if !is_real_non_symlink_dir(&accel_root) {
        return None;
    }
    let content = std::fs::read_to_string(&manifest_path).ok()?;
    let mut lines = content.lines().map(str::trim);
    let stamp = lines.next()?;
    if stamp.is_empty() || stamp == ACCEL_INCOMPLETE_STAMP {
        return None;
    }
    let mut backends = Vec::new();
    let mut seen_backends = HashSet::new();
    for line in lines {
        if line.is_empty() {
            continue;
        }
        if !voice_hal::plugin_abi::is_valid_backend_id(line) {
            return None;
        }
        if !seen_backends.insert(line.to_string()) {
            return None;
        }
        let backend_dir = accel_root.join(line);
        if !is_real_non_symlink_dir(&backend_dir) {
            return None;
        }
        let backend_manifest = backend_dir.join(ACCEL_BACKEND_MANIFEST_FILENAME);
        if !is_real_non_symlink_file(&backend_manifest) {
            return None;
        }
        let b_content = std::fs::read_to_string(&backend_manifest).ok()?;
        let mut b_lines = b_content.lines();
        let b_stamp = b_lines.next().map(str::trim).unwrap_or("");
        if b_stamp != stamp {
            return None;
        }
        let gen_line = b_lines.next().map(str::trim).unwrap_or("");
        let gen_name = gen_line.strip_prefix("gen=")?;
        if !is_valid_generation_dir_name(gen_name) {
            return None;
        }
        let gen_dir = backend_dir.join(gen_name);
        if !is_real_non_symlink_dir(&gen_dir) {
            return None;
        }

        let mut seen_files = HashSet::new();
        for raw_entry in b_lines {
            let trimmed = raw_entry.trim();
            if trimmed.is_empty() {
                continue;
            }
            let mut cols = trimmed.split('\t');
            let name = cols.next()?;
            let size_str = cols.next()?;
            let sha = cols.next()?;
            if cols.next().is_some() {
                return None;
            }
            let size: u64 = size_str.parse().ok()?;
            if !is_safe_staged_asset_name(name)
                || size == 0
                || !is_lower_hex_sha256(sha)
                || !seen_files.insert(name.to_string())
            {
                return None;
            }
            let asset_path = gen_dir.join(name);
            let meta = std::fs::symlink_metadata(&asset_path).ok()?;
            if !meta.file_type().is_file() || meta.len() != size {
                return None;
            }
        }
        if seen_files.is_empty() {
            return None;
        }
        if matches!(line, "qnn" | "litert") && !seen_files.contains("accel_bundle_manifest.json") {
            return None;
        }
        // Closed-directory guarantee: generation dir must contain ONLY declared entries.
        let mut dir_count = 0usize;
        for entry in std::fs::read_dir(&gen_dir).ok()? {
            let entry = entry.ok()?;
            let fname = entry.file_name();
            let fname_str = fname.to_str()?;
            if !seen_files.contains(fname_str) {
                return None;
            }
            dir_count += 1;
        }
        if dir_count != seen_files.len() {
            return None;
        }
        backends.push((line.to_string(), gen_dir));
    }
    if backends.is_empty() {
        None
    } else {
        Some(backends)
    }
}

/// Read the declared subgraph IDs from `backend_cache_dir/accel_bundle_manifest.json` (bounded <= 64 KiB).
///
/// Accepts both the production object form (`"subgraphs": { "<id>": { ... } }`) emitted by
/// `compile_htp_offline.py` and the flat array form (`"subgraphs": ["<id>", ...]`).
/// Only records manifest SDK versions when `op_bindings` is non-empty; passing `&[]` safely skips it.
/// Returns `None` if the file is absent, a symlink, oversized, malformed, or declares no valid subgraphs.
pub fn read_bundle_manifest_subgraphs(
    backend_cache_dir: &Path,
    op_bindings: &[(Op, &str)],
) -> Option<Vec<String>> {
    read_bundle_manifest_catalog(backend_cache_dir, &mut Catalog::default(), op_bindings)
        .into_meta()
        .map(|m| m.subgraphs)
}

/// Read optional `compile_options.lm_max_seq` from `accel_bundle_manifest.json` (valid range
/// `64..=24576`). Legacy manifests omit this field (`None`).
pub fn read_bundle_manifest_lm_max_seq(backend_cache_dir: &Path) -> Option<usize> {
    read_bundle_manifest_catalog(backend_cache_dir, &mut Catalog::default(), &[])
        .into_meta()
        .and_then(|m| m.lm_max_seq)
}

fn parse_json_no_duplicate_keys(buf: &[u8]) -> Option<serde_json::Value> {
    use serde::de::{DeserializeSeed, MapAccess, SeqAccess, Visitor};
    struct UniqueVal;
    impl<'de> DeserializeSeed<'de> for UniqueVal {
        type Value = serde_json::Value;
        fn deserialize<D: serde::Deserializer<'de>>(self, de: D) -> Result<Self::Value, D::Error> {
            struct V;
            impl<'de> Visitor<'de> for V {
                type Value = serde_json::Value;
                fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                    f.write_str("JSON value without duplicate object keys")
                }
                fn visit_bool<E>(self, v: bool) -> Result<Self::Value, E> { Ok(v.into()) }
                fn visit_i64<E>(self, v: i64) -> Result<Self::Value, E> { Ok(v.into()) }
                fn visit_u64<E>(self, v: u64) -> Result<Self::Value, E> { Ok(v.into()) }
                fn visit_f64<E: serde::de::Error>(self, v: f64) -> Result<Self::Value, E> {
                    serde_json::Number::from_f64(v).map(Into::into).ok_or_else(|| E::custom("non-finite"))
                }
                fn visit_str<E>(self, v: &str) -> Result<Self::Value, E> { Ok(v.into()) }
                fn visit_string<E>(self, v: String) -> Result<Self::Value, E> { Ok(v.into()) }
                fn visit_unit<E>(self) -> Result<Self::Value, E> { Ok(serde_json::Value::Null) }
                fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                    let mut out = Vec::new();
                    while let Some(v) = seq.next_element_seed(UniqueVal)? { out.push(v); }
                    Ok(serde_json::Value::Array(out))
                }
                fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                    let mut out = serde_json::Map::new();
                    while let Some(k) = map.next_key::<String>()? {
                        if out.contains_key(&k) { return Err(serde::de::Error::custom("duplicate key")); }
                        out.insert(k, map.next_value_seed(UniqueVal)?);
                    }
                    Ok(serde_json::Value::Object(out))
                }
            }
            de.deserialize_any(V)
        }
    }
    let mut de = serde_json::Deserializer::from_slice(buf);
    let val = UniqueVal.deserialize(&mut de).ok()?;
    de.end().ok()?;
    Some(val)
}

/// Read `accel_bundle_manifest.json` and populate the observation [`Catalog`] SDK metadata
/// for caller-supplied `op_bindings` (skipped when empty), explicitly distinguishing an absent
/// manifest from an invalid/unsafe one.
pub fn read_bundle_manifest_catalog(
    backend_cache_dir: &Path,
    catalog: &mut Catalog,
    op_bindings: &[(Op, &str)],
) -> BundleManifestStatus {
    use std::io::Read;

    let path = backend_cache_dir.join(ACCEL_BUNDLE_MANIFEST_FILENAME);
    match std::fs::symlink_metadata(&path) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return BundleManifestStatus::Absent;
        }
        Err(_) => return BundleManifestStatus::Invalid,
        Ok(meta) if !meta.file_type().is_file() => return BundleManifestStatus::Invalid,
        Ok(_) => {}
    }
    let Ok(file) = std::fs::File::open(&path) else {
        return BundleManifestStatus::Invalid;
    };
    let mut buf = Vec::new();
    if file
        .take(MAX_BUNDLE_MANIFEST_BYTES + 1)
        .read_to_end(&mut buf)
        .is_err()
    {
        return BundleManifestStatus::Invalid;
    }
    if buf.len() as u64 > MAX_BUNDLE_MANIFEST_BYTES {
        return BundleManifestStatus::Invalid;
    }
    let Some(parsed) = parse_json_no_duplicate_keys(&buf) else {
        return BundleManifestStatus::Invalid;
    };
    if !op_bindings.is_empty() {
        catalog.manifest(&parsed, op_bindings);
    }
    let Some(root) = parsed.as_object() else {
        return BundleManifestStatus::Invalid;
    };
    let Some((graph_variant, requirements)) = parse_bundle_requirements(root) else {
        return BundleManifestStatus::Invalid;
    };
    let lm_max_seq = root
        .get("compile_options")
        .and_then(|co| co.get("lm_max_seq"))
        .and_then(|v| v.as_u64())
        .and_then(|v| usize::try_from(v).ok())
        .filter(|&v| (MIN_MANIFEST_LM_MAX_SEQ..=MAX_MANIFEST_LM_MAX_SEQ).contains(&v));
    let Some(subgraphs) = root.get("subgraphs") else {
        return BundleManifestStatus::Invalid;
    };
    let declared = match subgraphs {
        serde_json::Value::Array(items) => {
            if items.is_empty() {
                return BundleManifestStatus::Invalid;
            }
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                let Some(s) = item.as_str() else {
                    return BundleManifestStatus::Invalid;
                };
                if !is_safe_subgraph_id(s) {
                    return BundleManifestStatus::Invalid;
                }
                out.push(s.to_string());
            }
            out
        }
        serde_json::Value::Object(map) => {
            if map.is_empty() {
                return BundleManifestStatus::Invalid;
            }
            let mut out = Vec::with_capacity(map.len());
            for key in map.keys() {
                if !is_safe_subgraph_id(key) {
                    return BundleManifestStatus::Invalid;
                }
                out.push(key.clone());
            }
            out
        }
        _ => return BundleManifestStatus::Invalid,
    };
    BundleManifestStatus::Valid(BundleManifestMeta {
        subgraphs: declared,
        lm_max_seq,
        graph_variant,
        requirements,
    })
}

fn is_safe_subgraph_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 128
        && !id.starts_with('.')
        && !id.contains("..")
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
}

/// Check whether `backend_cache_dir` contains a real (non-symlink) `.ctx.onnx`, `.onnx`, or
/// `.tflite` graph file for `subgraph_id`. Rejects path separators, parent components, or unsafe IDs.
pub fn bundle_has_graph_file(backend_cache_dir: &Path, subgraph_id: &str) -> bool {
    if !is_safe_subgraph_id(subgraph_id) {
        return false;
    }
    is_real_non_symlink_file(&backend_cache_dir.join(format!("{subgraph_id}.ctx.onnx")))
        || is_real_non_symlink_file(&backend_cache_dir.join(format!("{subgraph_id}.onnx")))
        || is_real_non_symlink_file(&backend_cache_dir.join(format!("{subgraph_id}.tflite")))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "voice_runtime_manifest_{tag}_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn staged_manifest_enforces_closed_dir_sha_gen_and_blocks_cpu_fallback() {
        let sha = "a".repeat(64);
        let root = temp_dir("staged");
        let gen_dir = root.join("accel").join("qnn").join("gen_0123456789abcdef");
        std::fs::create_dir_all(&gen_dir).unwrap();
        let manifest_bytes = br#"{"subgraphs":{"demo.sg":{"qnn_sdk_version":"2.53.0"}}}"#;
        std::fs::write(gen_dir.join("accel_bundle_manifest.json"), manifest_bytes).unwrap();
        std::fs::write(
            root.join("accel").join("qnn").join(".accel_backend_manifest"),
            format!(
                "stamp1\ngen=gen_0123456789abcdef\naccel_bundle_manifest.json\t{}\t{sha}\n",
                manifest_bytes.len()
            ),
        )
        .unwrap();
        std::fs::write(root.join(ACCEL_STAGED_MANIFEST_FILENAME), "stamp1\nqnn\n").unwrap();

        // Valid staged tree parses cleanly.
        let parsed = parse_android_staged_manifest(&root).expect("valid staged manifest");
        assert_eq!(parsed, vec![("qnn".to_string(), gen_dir.clone())]);
        assert_eq!(
            read_bundle_manifest_subgraphs(&gen_dir, &[]).unwrap(),
            vec!["demo.sg".to_string()]
        );
        let mut empty_catalog = Catalog::default();
        assert!(matches!(
            read_bundle_manifest_catalog(&gen_dir, &mut empty_catalog, &[]),
            BundleManifestStatus::Valid(_)
        ));
        let mut bound_catalog = Catalog::default();
        assert!(matches!(
            read_bundle_manifest_catalog(&gen_dir, &mut bound_catalog, &[(Op::P0, "demo.sg")]),
            BundleManifestStatus::Valid(_)
        ));
        let mut empty_enc = [0.0; 128];
        let mut bound_enc = [0.0; 128];
        let empty_obs = crate::observation::Observation::default();
        empty_obs.update(|f| f.catalog = empty_catalog);
        empty_obs.encode(&mut empty_enc);
        let bound_obs = crate::observation::Observation::default();
        bound_obs.update(|f| f.catalog = bound_catalog);
        bound_obs.encode(&mut bound_enc);
        // Op::P0 row starts right after the observation header; columns 2..4 are (major, minor) SDK version.
        let h = empty_enc[1] as usize;
        assert_eq!(bound_enc[1] as usize, h);
        assert_eq!(&empty_enc[h + 2..h + 4], &[0.0, 0.0]);
        assert_eq!(&bound_enc[h + 2..h + 4], &[2.0, 53.0]);

        // Stray undeclared file fails closed.
        let stray = gen_dir.join("stray.bin");
        std::fs::write(&stray, b"evil").unwrap();
        assert!(parse_android_staged_manifest(&root).is_none());
        std::fs::remove_file(&stray).unwrap();

        // INCOMPLETE stamp fails closed.
        std::fs::write(
            root.join(ACCEL_STAGED_MANIFEST_FILENAME),
            "INCOMPLETE\nqnn\n",
        )
        .unwrap();
        assert!(parse_android_staged_manifest(&root).is_none());

        // Directory named `cpu_fallback` always returns None.
        let fb = root.join("cpu_fallback");
        std::fs::create_dir_all(&fb).unwrap();
        assert!(parse_android_staged_manifest(&fb).is_none());

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn bundle_manifest_reader_validates_lm_max_seq_and_size_bounds() {
        let dir = temp_dir("bundle");
        std::fs::write(
            dir.join("accel_bundle_manifest.json"),
            r#"{"compile_options":{"lm_max_seq":512},"subgraphs":["sg.a","sg.b"]}"#,
        )
        .unwrap();
        assert_eq!(read_bundle_manifest_lm_max_seq(&dir), Some(512));
        assert_eq!(
            read_bundle_manifest_subgraphs(&dir, &[]).unwrap(),
            vec!["sg.a".to_string(), "sg.b".to_string()]
        );

        // Out-of-bounds lm_max_seq is ignored cleanly (below min and above max).
        std::fs::write(
            dir.join("accel_bundle_manifest.json"),
            r#"{"compile_options":{"lm_max_seq":32},"subgraphs":["sg.a"]}"#,
        )
        .unwrap();
        assert_eq!(read_bundle_manifest_lm_max_seq(&dir), None);
        std::fs::write(
            dir.join("accel_bundle_manifest.json"),
            r#"{"compile_options":{"lm_max_seq":6144},"subgraphs":["sg.a"]}"#,
        )
        .unwrap();
        assert_eq!(read_bundle_manifest_lm_max_seq(&dir), Some(6144));
        std::fs::write(
            dir.join("accel_bundle_manifest.json"),
            r#"{"compile_options":{"lm_max_seq":24577},"subgraphs":["sg.a"]}"#,
        )
        .unwrap();
        assert_eq!(read_bundle_manifest_lm_max_seq(&dir), None);

        // Oversized manifest (> 64 KiB) rejected.
        let oversized = format!(
            "{{\"subgraphs\":[\"{}\"]}}",
            "x".repeat(MAX_BUNDLE_MANIFEST_BYTES as usize + 16)
        );
        std::fs::write(dir.join("accel_bundle_manifest.json"), oversized).unwrap();
        assert!(read_bundle_manifest_subgraphs(&dir, &[]).is_none());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn bundle_has_graph_file_rejects_traversal_and_unsafe_ids() {
        let root = temp_dir("traversal");
        let sub = root.join("bundle");
        std::fs::create_dir_all(&sub).unwrap();
        std::fs::write(root.join("outside.onnx"), b"outside").unwrap();
        std::fs::write(sub.join("safe.sg_1.ctx.onnx"), b"ok").unwrap();

        assert!(bundle_has_graph_file(&sub, "safe.sg_1"));
        assert!(!bundle_has_graph_file(&sub, "../outside"));
        assert!(!bundle_has_graph_file(&sub, "a/b"));
        assert!(!bundle_has_graph_file(&sub, "a\\b"));
        assert!(!bundle_has_graph_file(&sub, ".hidden"));
        assert!(!bundle_has_graph_file(&sub, ""));
        assert!(!bundle_has_graph_file(&sub, "/etc/passwd"));

        // Manifest declaring traversal subgraph ID must be rejected as a whole.
        std::fs::write(
            sub.join("accel_bundle_manifest.json"),
            r#"{"subgraphs":["../outside"]}"#,
        )
        .unwrap();
        assert!(read_bundle_manifest_subgraphs(&sub, &[]).is_none());

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn litert_staging_accepts_tflite_and_requires_bundle_manifest() {
        let sha = "b".repeat(64);
        let root = temp_dir("litert_staged");
        let gen_dir = root.join("accel").join("litert").join("gen_fedcba9876543210");
        std::fs::create_dir_all(&gen_dir).unwrap();
        let tflite_bytes = b"TFL3_MOCK_BYTES";
        std::fs::write(gen_dir.join("model.stage.b1.tflite"), tflite_bytes).unwrap();
        // Without accel_bundle_manifest.json, `litert` MUST fail closed.
        std::fs::write(
            root.join("accel").join("litert").join(".accel_backend_manifest"),
            format!(
                "stamp_lt\ngen=gen_fedcba9876543210\nmodel.stage.b1.tflite\t{}\t{sha}\n",
                tflite_bytes.len()
            ),
        )
        .unwrap();
        std::fs::write(root.join(ACCEL_STAGED_MANIFEST_FILENAME), "stamp_lt\nlitert\n").unwrap();
        assert!(parse_android_staged_manifest(&root).is_none());

        // With accel_bundle_manifest.json, `litert` and `.tflite` pass.
        let manifest_bytes = br#"{"subgraphs":{"model.stage.b1":{"files":{}}}}"#;
        std::fs::write(gen_dir.join("accel_bundle_manifest.json"), manifest_bytes).unwrap();
        std::fs::write(
            root.join("accel").join("litert").join(".accel_backend_manifest"),
            format!(
                "stamp_lt\ngen=gen_fedcba9876543210\naccel_bundle_manifest.json\t{}\t{sha}\nmodel.stage.b1.tflite\t{}\t{sha}\n",
                manifest_bytes.len(),
                tflite_bytes.len()
            ),
        )
        .unwrap();
        let parsed = parse_android_staged_manifest(&root).expect("valid litert staged manifest");
        assert_eq!(parsed, vec![("litert".to_string(), gen_dir.clone())]);
        assert!(bundle_has_graph_file(&gen_dir, "model.stage.b1"));
        assert!(!bundle_has_graph_file(&gen_dir, "../model.stage.b1"));

        let _ = std::fs::remove_dir_all(&root);
    }

    fn npu_from_registry_entry(model: &str, soc_id: Option<&str>) -> voice_hal::NpuCapability {
        let res = voice_hal::soc_registry::resolve_soc_identity(&voice_hal::soc_registry::SocSignals {
            soc_manufacturer: Some("Qualcomm"),
            soc_model: Some(model),
            soc_id,
            ..Default::default()
        });
        let voice_hal::soc_registry::SocIdentityResolution::Matched(entry) = res else {
            panic!("expected Matched entry for {model}, got {res:?}");
        };
        voice_hal::NpuCapability {
            vendor: voice_hal::NpuVendor::QualcommHexagon {
                arch: entry.hexagon_arch,
            },
            fast_rpc_accessible: true,
            auth_policy: voice_hal::AccelAuthPolicy::Authoritative {
                soc_id: entry.id,
                backend_id: entry.backend,
                target_tag: entry.target_tag,
                hexagon_arch: entry.hexagon_arch,
                native_w4a16: true,
                native_fp16: entry.native_fp16,
                physical_vtcm_mb: entry.physical_vtcm_mb,
            },
        }
    }

    fn parse_meta(dir: &Path, json: &str) -> BundleManifestStatus {
        std::fs::write(dir.join(ACCEL_BUNDLE_MANIFEST_FILENAME), json).unwrap();
        read_bundle_manifest_catalog(dir, &mut Catalog::default(), &[])
    }

    #[test]
    fn bundle_manifest_exact_64kib_size_boundary() {
        let dir = temp_dir("cap_64k");
        let base = r#"{"schema_version":1,"backend_id":"qnn","subgraphs":{"sg.a":{}}}"#;
        let pad_len = MAX_BUNDLE_MANIFEST_BYTES as usize - base.len();
        let exact = format!("{base}{}", " ".repeat(pad_len));
        assert_eq!(exact.len(), 65536);
        assert!(matches!(parse_meta(&dir, &exact), BundleManifestStatus::Valid(_)));

        let over = format!("{exact} ");
        assert_eq!(over.len(), 65537);
        assert_eq!(parse_meta(&dir, &over), BundleManifestStatus::Invalid);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn legacy_replay_and_capability_requirements_matrix() {
        let dir = temp_dir("caps_matrix");
        let sm8550 = npu_from_registry_entry("SM8550", Some("519"));
        let sm7675 = npu_from_registry_entry("SM7675", Some("632"));
        let sm8635 = npu_from_registry_entry("SM8635", None);
        let sm8735 = npu_from_registry_entry("SM8735", None);
        let sm8950 = npu_from_registry_entry("SM8950", Some("735"));
        let sm8975 = npu_from_registry_entry("SM8975", Some("707"));
        let unknown_v73 = voice_hal::NpuCapability::qualcomm(73, true);

        // Historical model-v4 (qnn:v73, qnn:v79) & ming-v2 (qnn:v73, litert:npu) replay.
        for (tag, json) in [
            ("model_v4_v73", r#"{"schema_version":1,"runtime_abi":3,"backend_id":"qnn","target_tag":"qnn:v73","compile_options":{"htp_arch":"v73","fp16_precision":true},"subgraphs":{"voxcpm2.locdit.b1":{"files":{}}}}"#),
            ("model_v4_v79", r#"{"schema_version":1,"runtime_abi":3,"backend_id":"qnn","target_tag":"qnn:v79","compile_options":{"htp_arch":"v79","fp16_precision":true},"subgraphs":{"voxcpm2.locdit.b1":{"files":{}}}}"#),
            ("ming_v2_v73", r#"{"schema_version":1,"runtime_abi":3,"backend_id":"qnn","target_tag":"qnn:v73","subgraphs":{"ming.dit":{"files":{}}}}"#),
        ] {
            let meta = parse_meta(&dir, json).into_meta().expect(tag);
            assert_eq!(meta.graph_variant, None, "{tag}");
            assert_eq!(meta.requirements, BundleRequirements { requires_fp16: true, min_vtcm_mb: 0 }, "{tag}");
            assert_eq!(meta.requirements.check_device(&sm8550), Ok(()), "{tag}");
            assert_eq!(meta.requirements.check_device(&sm7675), Err("fp16_unsupported"), "{tag}");
            assert_eq!(meta.requirements.check_device(&sm8635), Err("fp16_unsupported"), "{tag}");
            assert_eq!(meta.requirements.check_device(&sm8735), Err("fp16_unsupported"), "{tag}");
            assert_eq!(meta.requirements.check_device(&unknown_v73), Err("fp16_unknown"), "{tag}");
        }

        // Legacy ming-v2 litert:npu omits requires -> does not force FP16.
        let litert_meta = parse_meta(
            &dir,
            r#"{"schema_version":1,"runtime_abi":3,"backend_id":"litert","target_tag":"litert:npu","subgraphs":{"ming.dit":{"files":{}}}}"#,
        )
        .into_meta()
        .expect("litert legacy");
        assert_eq!(litert_meta.requirements, BundleRequirements { requires_fp16: false, min_vtcm_mb: 0 });
        assert_eq!(litert_meta.requirements.check_device(&unknown_v73), Ok(()));

        // int_only (fp16=false, min_vtcm_mb=4) accepts SM7675 (4 MB), rejects SM8635 (0/unknown).
        let int_meta = parse_meta(
            &dir,
            r#"{"schema_version":1,"backend_id":"qnn","target_tag":"qnn:v73","graph_variant":"int_only","requires":{"fp16":false,"min_vtcm_mb":4},"compile_options":{"htp_arch":"v73","fp16_precision":false},"subgraphs":{"sg.a":{}}}"#,
        )
        .into_meta()
        .expect("int_only valid");
        assert_eq!(int_meta.graph_variant, Some(GraphVariant::IntOnly));
        assert_eq!(int_meta.requirements.check_device(&sm7675), Ok(()));
        assert_eq!(int_meta.requirements.check_device(&sm8635), Err("vtcm_unknown"));

        // Implicit fp16=false only from explicit graph_variant=int_only (never co.fp16_precision=false alone).
        let implicit_int = parse_meta(
            &dir,
            r#"{"schema_version":1,"backend_id":"qnn","target_tag":"qnn:v73","graph_variant":"int_only","subgraphs":{"sg.a":{}}}"#,
        )
        .into_meta()
        .expect("implicit int_only");
        assert!(!implicit_int.requirements.requires_fp16);
        let explicit_req_false = parse_meta(
            &dir,
            r#"{"schema_version":1,"backend_id":"qnn","requires":{"fp16":false},"compile_options":{"htp_arch":"v73","fp16_precision":false},"subgraphs":{"sg.a":{}}}"#,
        )
        .into_meta()
        .expect("explicit req false with co false");
        assert!(!explicit_req_false.requirements.requires_fp16);

        // min_vtcm_mb=12 rejects SM8950 (8 MB), accepts SM8975 (12 MB).
        let vtcm12 = parse_meta(
            &dir,
            r#"{"schema_version":1,"backend_id":"qnn","target_tag":"qnn:v85","graph_variant":"fp16_mixed","requires":{"fp16":true,"min_vtcm_mb":12},"subgraphs":{"sg.a":{}}}"#,
        )
        .into_meta()
        .expect("vtcm 12 valid");
        assert_eq!(vtcm12.graph_variant, Some(GraphVariant::Fp16Mixed));
        assert_eq!(vtcm12.requirements.check_device(&sm8950), Err("vtcm_insufficient"));
        assert_eq!(vtcm12.requirements.check_device(&sm8975), Ok(()));

        // Invalid types, unknown keys, out-of-range VTCM, nulls, and contradictions fail closed.
        for bad in [
            r#"{"backend_id":"qnn","graph_variant":"bf16","subgraphs":{"sg":{}}}"#,
            r#"{"backend_id":"qnn","graph_variant":null,"subgraphs":{"sg":{}}}"#,
            r#"{"backend_id":"qnn","requires":null,"subgraphs":{"sg":{}}}"#,
            r#"{"backend_id":"qnn","requires":[],"subgraphs":{"sg":{}}}"#,
            r#"{"backend_id":"qnn","requires":{"unknown":true},"subgraphs":{"sg":{}}}"#,
            r#"{"backend_id":"qnn","requires":{"fp16":1},"subgraphs":{"sg":{}}}"#,
            r#"{"backend_id":"qnn","requires":{"fp16":null},"subgraphs":{"sg":{}}}"#,
            r#"{"backend_id":"qnn","requires":{"min_vtcm_mb":true},"subgraphs":{"sg":{}}}"#,
            r#"{"backend_id":"qnn","requires":{"min_vtcm_mb":65},"subgraphs":{"sg":{}}}"#,
            r#"{"backend_id":"qnn","requires":{"min_vtcm_mb":-1},"subgraphs":{"sg":{}}}"#,
            r#"{"backend_id":"qnn","requires":{"min_vtcm_mb":4.0},"subgraphs":{"sg":{}}}"#,
            r#"{"backend_id":"qnn","compile_options":{"fp16_precision":"true"},"subgraphs":{"sg":{}}}"#,
            r#"{"backend_id":"qnn","graph_variant":"int_only","requires":{"fp16":true},"subgraphs":{"sg":{}}}"#,
            r#"{"backend_id":"qnn","graph_variant":"fp16_mixed","requires":{"fp16":false},"subgraphs":{"sg":{}}}"#,
            r#"{"backend_id":"qnn","compile_options":{"fp16_precision":false},"requires":{"fp16":true},"subgraphs":{"sg":{}}}"#,
            r#"{"backend_id":"qnn","compile_options":{"fp16_precision":false},"graph_variant":"fp16_mixed","subgraphs":{"sg":{}}}"#,
            r#"{"backend_id":"qnn","compile_options":{"fp16_precision":true},"requires":{"fp16":false},"subgraphs":{"sg":{}}}"#,
            r#"{"backend_id":"qnn","compile_options":{"fp16_precision":true},"graph_variant":"int_only","subgraphs":{"sg":{}}}"#,
            r#"{"backend_id":"litert","requires":{"min_vtcm_mb":4},"subgraphs":{"sg":{}}}"#,
            r#"{"backend_id":"litert","compile_options":{"htp_arch":"v73"},"subgraphs":{"sg":{}}}"#,
            r#"{"backend_id":"litert","graph_variant":"int_only","subgraphs":{"sg":{}}}"#,
            r#"{"backend_id":"litert","target_tag":"qnn:v73","subgraphs":{"sg":{}}}"#,
            // P1-1: co.fp16_precision=false without explicit int_only or requires.fp16=false.
            r#"{"backend_id":"qnn","compile_options":{"htp_arch":"v73","fp16_precision":false},"subgraphs":{"sg":{}}}"#,
            // P1-2: duplicate keys at top level and nested inside requires (including \u escape).
            r#"{"backend_id":"qnn","backend_id":"qnn","subgraphs":{"sg":{}}}"#,
            r#"{"backend_id":"qnn","requires":{"fp16":true,"fp16":false},"subgraphs":{"sg":{}}}"#,
            r#"{"backend_id":"qnn","requires":{"fp16":true,"\u0066p16":false},"subgraphs":{"sg":{}}}"#,
            // P2-3: null backend_id and omitted backend_id with non-qnn target_tag carrying QNN fields.
            r#"{"backend_id":null,"subgraphs":{"sg":{}}}"#,
            r#"{"target_tag":"litert:npu","requires":{"min_vtcm_mb":4},"subgraphs":{"sg":{}}}"#,
            r#"{"target_tag":"litert:npu","graph_variant":"int_only","subgraphs":{"sg":{}}}"#,
            r#"{"target_tag":"litert:npu","compile_options":{"htp_arch":"v73"},"subgraphs":{"sg":{}}}"#,
            // P2-4: negative zero literal rejected.
            r#"{"requires":{"min_vtcm_mb":-0}}"#,
            r#"{"backend_id":"qnn","requires":{"min_vtcm_mb":-0},"subgraphs":{"sg":{}}}"#,
        ] {
            assert_eq!(parse_meta(&dir, bad), BundleManifestStatus::Invalid, "expected Invalid for {bad}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn bundle_requirements_checks_auth_policy_capabilities_generically() {
        assert_eq!(
            BundleRequirements::default()
                .check_device(&voice_hal::NpuCapability::denied("apple_simulator_no_ane")),
            Err("apple_simulator_no_ane")
        );

        let self_probe = voice_hal::NpuCapability::allow_self_probe("apple");
        assert_eq!(BundleRequirements::default().check_device(&self_probe), Ok(()));
        assert_eq!(
            (BundleRequirements { requires_fp16: true, min_vtcm_mb: 0 }).check_device(&self_probe),
            Err("fp16_unknown")
        );
        assert_eq!(
            (BundleRequirements { requires_fp16: false, min_vtcm_mb: 4 }).check_device(&self_probe),
            Err("vtcm_unknown")
        );

        let non_qcom_auth = voice_hal::NpuCapability::apple_ane();
        assert_eq!(BundleRequirements::default().check_device(&non_qcom_auth), Ok(()));
        assert_eq!(
            (BundleRequirements { requires_fp16: true, min_vtcm_mb: 0 }).check_device(&non_qcom_auth),
            Ok(())
        );
        assert_eq!(
            (BundleRequirements { requires_fp16: true, min_vtcm_mb: 4 }).check_device(&non_qcom_auth),
            Err("vtcm_insufficient")
        );
    }
}
