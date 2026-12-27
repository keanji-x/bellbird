//! Strictly read-only validation of Apple CoreML Ming 3.0 TTS (`ming_dense`) bundles.
//!
//! 100% safe Rust (0 `unsafe`): rejects symlinks at every level, enforces bounded manifest
//! reads and `.mlmodelc` directory traversal, pins `backend_id == "coreml"`,
//! `target_tag == "coreml:ane"`, and `model_fp`, and resolves either MultiFunction
//! (`ming.lm{i}.mlmodelc` with `"decode"` / `"prefill"`) or standalone (`ming.dec{i}.mlmodelc`
//! + `ming.prefill{i}.mlmodelc`) layouts across all 20 canonical logical subgraphs.

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::io::Read;
use std::path::{Path, PathBuf};

use voice_contract::TtsError;
use voice_runtime::accel::{
    read_bundle_manifest_catalog, BundleManifestStatus, BundleRequirements,
};
use voice_runtime::observation::Catalog;

use crate::common::{is_real_non_symlink_dir, validate_mlmodelc_dir};

pub const MAX_MING_MANIFEST_BYTES: u64 = 256 * 1024;
const MANIFEST_FILENAME: &str = "accel_bundle_manifest.json";

/// Exact set of 20 canonical logical subgraphs required by `voice-ming`.
pub const MING_REQUIRED_SUBGRAPHS: [&str; 20] = [
    "ming.dit",
    "ming.feedback",
    "ming.dec0",
    "ming.dec1",
    "ming.dec2",
    "ming.dec3",
    "ming.dec4",
    "ming.dec5",
    "ming.prefill0",
    "ming.prefill1",
    "ming.prefill2",
    "ming.prefill3",
    "ming.prefill4",
    "ming.prefill5",
    "ming.wave0",
    "ming.wave1",
    "ming.wave2",
    "ming.wave3",
    "ming.wave4",
    "ming.wave5",
];

/// Physical CoreML model path and optional MultiFunction entry point for one logical Ming subgraph.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedMingSubgraph {
    pub mlmodelc_path: PathBuf,
    pub fn_name: Option<&'static str>,
}

/// Validated read-only CoreML Ming bundle metadata handed directly to [`crate::ming::CoreMlMingBackend`].
#[derive(Debug, Clone)]
pub struct ValidatedMingCoreMlBundle {
    pub bundle_dir: PathBuf,
    pub model_fp: [u8; 16],
    pub requirements: BundleRequirements,
    pub subgraphs: BTreeMap<String, ResolvedMingSubgraph>,
}

impl ValidatedMingCoreMlBundle {
    pub fn subgraph(&self, subgraph_id: &str) -> Option<&ResolvedMingSubgraph> {
        self.subgraphs.get(subgraph_id)
    }

    pub fn unique_mlmodelc_dirs(&self) -> Vec<&Path> {
        let mut seen = BTreeSet::new();
        for entry in self.subgraphs.values() {
            seen.insert(entry.mlmodelc_path.as_path());
        }
        seen.into_iter().collect()
    }
}

fn invalid(msg: impl Into<String>) -> TtsError {
    TtsError::InvalidModel(msg.into())
}

fn parse_model_fp_hex(hex: &str) -> Result<[u8; 16], TtsError> {
    if hex.len() != 32 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(invalid(format!(
            "Ming bundle manifest model_fp must be 32 hex chars, got {hex:?}"
        )));
    }
    let mut out = [0u8; 16];
    for (i, slot) in out.iter_mut().enumerate() {
        let pair = &hex[i * 2..i * 2 + 2];
        *slot = u8::from_str_radix(pair, 16).map_err(|_| {
            invalid(format!(
                "Ming bundle manifest model_fp contains invalid hex byte {pair:?}"
            ))
        })?;
    }
    Ok(out)
}

fn read_manifest_json_bounded(bundle_dir: &Path) -> Result<serde_json::Value, TtsError> {
    let path = bundle_dir.join(MANIFEST_FILENAME);
    let meta = std::fs::symlink_metadata(&path)
        .map_err(|e| invalid(format!("missing {MANIFEST_FILENAME} in {}: {e}", bundle_dir.display())))?;
    if meta.file_type().is_symlink() || !meta.file_type().is_file() {
        return Err(invalid(format!(
            "{MANIFEST_FILENAME} must be a regular non-symlink file: {}",
            path.display()
        )));
    }
    if meta.len() == 0 || meta.len() > MAX_MING_MANIFEST_BYTES {
        return Err(invalid(format!(
            "{MANIFEST_FILENAME} size {} out of bounds (1..={MAX_MING_MANIFEST_BYTES}): {}",
            meta.len(),
            path.display()
        )));
    }
    let file = std::fs::File::open(&path)
        .map_err(|e| invalid(format!("open {}: {e}", path.display())))?;
    let mut buf = Vec::new();
    file.take(MAX_MING_MANIFEST_BYTES + 1)
        .read_to_end(&mut buf)
        .map_err(|e| invalid(format!("read {}: {e}", path.display())))?;
    if buf.is_empty() || buf.len() as u64 > MAX_MING_MANIFEST_BYTES {
        return Err(invalid(format!(
            "{MANIFEST_FILENAME} size out of bounds: {}",
            path.display()
        )));
    }
    let parsed: serde_json::Value = serde_json::from_slice(&buf)
        .map_err(|e| invalid(format!("malformed {}: {e}", path.display())))?;
    if !parsed.is_object() {
        return Err(invalid(format!(
            "{MANIFEST_FILENAME} must be a JSON object: {}",
            path.display()
        )));
    }
    Ok(parsed)
}

fn probe_optional_mlmodelc_dir(path: &Path) -> Result<bool, TtsError> {
    match std::fs::symlink_metadata(path) {
        Ok(meta) if meta.file_type().is_symlink() => {
            Err(invalid(format!("symlink rejected: {}", path.display())))
        }
        Ok(meta) if meta.file_type().is_dir() => Ok(true),
        Ok(_) => Err(invalid(format!(
            "CoreML model path must be a real directory: {}",
            path.display()
        ))),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(invalid(format!("stat {}: {e}", path.display()))),
    }
}

fn require_real_dir(path: &Path, label: &str) -> Result<(), TtsError> {
    if !is_real_non_symlink_dir(path)? {
        return Err(invalid(format!(
            "missing CoreML {label} directory: {}",
            path.display()
        )));
    }
    Ok(())
}

/// Validate a Ming CoreML ANE bundle directory strictly read-only.
pub fn validate_ming_coreml_bundle(
    bundle_dir: &Path,
    expected_fp: Option<[u8; 16]>,
) -> Result<ValidatedMingCoreMlBundle, TtsError> {
    if !is_real_non_symlink_dir(bundle_dir)? {
        return Err(invalid(format!(
            "Ming CoreML bundle path must be a real directory: {}",
            bundle_dir.display()
        )));
    }

    let manifest_meta =
        match read_bundle_manifest_catalog(bundle_dir, &mut Catalog::default(), &[]) {
            BundleManifestStatus::Valid(meta) => meta,
            BundleManifestStatus::Absent => {
                return Err(invalid(format!(
                    "missing {MANIFEST_FILENAME} in {}",
                    bundle_dir.display()
                )));
            }
            BundleManifestStatus::Invalid => {
                return Err(invalid(format!(
                    "invalid {MANIFEST_FILENAME} in {}",
                    bundle_dir.display()
                )));
            }
        };

    let raw = read_manifest_json_bounded(bundle_dir)?;
    let obj = raw.as_object().expect("verified object");

    let backend_id = obj
        .get("backend_id")
        .and_then(|v| v.as_str())
        .ok_or_else(|| invalid(format!("{MANIFEST_FILENAME} missing string backend_id")))?;
    if backend_id != "coreml" {
        return Err(invalid(format!(
            "expected Ming CoreML backend_id=\"coreml\", got {backend_id:?}"
        )));
    }

    let target_tag = obj
        .get("target_tag")
        .and_then(|v| v.as_str())
        .ok_or_else(|| invalid(format!("{MANIFEST_FILENAME} missing string target_tag")))?;
    if target_tag != "coreml:ane" {
        return Err(invalid(format!(
            "expected Ming CoreML target_tag=\"coreml:ane\", got {target_tag:?}"
        )));
    }

    let fp_hex = obj
        .get("model_fp")
        .and_then(|v| v.as_str())
        .ok_or_else(|| invalid(format!("{MANIFEST_FILENAME} missing string model_fp")))?;
    let model_fp = parse_model_fp_hex(fp_hex)?;
    if let Some(exp) = expected_fp {
        if model_fp != exp {
            return Err(invalid(format!(
                "Ming CoreML bundle model_fp mismatch in {}",
                bundle_dir.display()
            )));
        }
    }

    let declared: HashSet<&str> = manifest_meta.subgraphs.iter().map(String::as_str).collect();
    for req_id in MING_REQUIRED_SUBGRAPHS {
        if !declared.contains(req_id) {
            return Err(invalid(format!(
                "Ming CoreML bundle manifest missing required subgraph `{req_id}`"
            )));
        }
    }

    let mut resolved = BTreeMap::new();

    for id in ["ming.dit", "ming.feedback"] {
        let path = bundle_dir.join(format!("{id}.mlmodelc"));
        require_real_dir(&path, id)?;
        resolved.insert(
            id.to_string(),
            ResolvedMingSubgraph {
                mlmodelc_path: path,
                fn_name: None,
            },
        );
    }

    for i in 0..6 {
        let wave_id = format!("ming.wave{i}");
        let wave_path = bundle_dir.join(format!("{wave_id}.mlmodelc"));
        require_real_dir(&wave_path, &wave_id)?;
        resolved.insert(
            wave_id,
            ResolvedMingSubgraph {
                mlmodelc_path: wave_path,
                fn_name: None,
            },
        );

        let dec_id = format!("ming.dec{i}");
        let pf_id = format!("ming.prefill{i}");
        let lm_path = bundle_dir.join(format!("ming.lm{i}.mlmodelc"));
        if probe_optional_mlmodelc_dir(&lm_path)? {
            resolved.insert(
                dec_id,
                ResolvedMingSubgraph {
                    mlmodelc_path: lm_path.clone(),
                    fn_name: Some("decode"),
                },
            );
            resolved.insert(
                pf_id,
                ResolvedMingSubgraph {
                    mlmodelc_path: lm_path,
                    fn_name: Some("prefill"),
                },
            );
        } else {
            let dec_path = bundle_dir.join(format!("{dec_id}.mlmodelc"));
            let pf_path = bundle_dir.join(format!("{pf_id}.mlmodelc"));
            require_real_dir(&dec_path, &dec_id)?;
            require_real_dir(&pf_path, &pf_id)?;
            resolved.insert(
                dec_id,
                ResolvedMingSubgraph {
                    mlmodelc_path: dec_path,
                    fn_name: None,
                },
            );
            resolved.insert(
                pf_id,
                ResolvedMingSubgraph {
                    mlmodelc_path: pf_path,
                    fn_name: None,
                },
            );
        }
    }

    let mut unique_dirs = BTreeSet::new();
    for entry in resolved.values() {
        unique_dirs.insert(entry.mlmodelc_path.clone());
    }
    for dir in &unique_dirs {
        validate_mlmodelc_dir(dir)?;
    }

    Ok(ValidatedMingCoreMlBundle {
        bundle_dir: bundle_dir.to_path_buf(),
        model_fp,
        requirements: manifest_meta.requirements,
        subgraphs: resolved,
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
                "voice_apple_coreml_ming_bundle_{tag}_{}_{id}",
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

    pub(super) fn write_valid_mlmodelc(dir: &Path) {
        let weights = dir.join("weights");
        std::fs::create_dir_all(&weights).unwrap();
        std::fs::write(dir.join("metadata.json"), br#"{"ok":true}"#).unwrap();
        std::fs::write(weights.join("weight.bin"), b"abcd").unwrap();
    }

    pub(super) fn write_manifest(
        dir: &Path,
        backend_id: &str,
        target_tag: &str,
        model_fp_hex: &str,
        subgraphs: &[&str],
        requires_json: Option<&str>,
    ) {
        let subs_json = serde_json::to_string(subgraphs).unwrap();
        let req_field = match requires_json {
            Some(r) => format!(r#","requires":{r}"#),
            None => String::new(),
        };
        let manifest = format!(
            r#"{{
                "schema_version": 1,
                "backend_id": "{backend_id}",
                "target_tag": "{target_tag}",
                "model_fp": "{model_fp_hex}",
                "subgraphs": {subs_json}
                {req_field}
            }}"#
        );
        std::fs::write(dir.join(MANIFEST_FILENAME), manifest).unwrap();
    }

    pub(super) fn build_ming_multifn_bundle(dir: &Path, fp: [u8; 16]) {
        let fp_hex: String = fp.iter().map(|b| format!("{b:02x}")).collect();
        write_valid_mlmodelc(&dir.join("ming.dit.mlmodelc"));
        write_valid_mlmodelc(&dir.join("ming.feedback.mlmodelc"));
        for i in 0..6 {
            write_valid_mlmodelc(&dir.join(format!("ming.lm{i}.mlmodelc")));
            write_valid_mlmodelc(&dir.join(format!("ming.wave{i}.mlmodelc")));
        }
        write_manifest(dir, "coreml", "coreml:ane", &fp_hex, &MING_REQUIRED_SUBGRAPHS, None);
    }

    pub(super) fn build_ming_standalone_bundle(dir: &Path, fp: [u8; 16]) {
        let fp_hex: String = fp.iter().map(|b| format!("{b:02x}")).collect();
        for id in MING_REQUIRED_SUBGRAPHS {
            write_valid_mlmodelc(&dir.join(format!("{id}.mlmodelc")));
        }
        write_manifest(dir, "coreml", "coreml:ane", &fp_hex, &MING_REQUIRED_SUBGRAPHS, None);
    }

    #[test]
    fn validates_multifn_14_dir_and_standalone_20_dir_layouts() {
        let fp = [0xAB; 16];

        let td_mf = TempDir::new("multifn");
        build_ming_multifn_bundle(&td_mf.0, fp);
        let validated =
            validate_ming_coreml_bundle(&td_mf.0, Some(fp)).expect("multifn bundle valid");
        assert_eq!(validated.model_fp, fp);
        assert_eq!(validated.subgraphs.len(), 20);
        assert_eq!(validated.unique_mlmodelc_dirs().len(), 14);
        assert_eq!(validated.subgraph("ming.dec0").unwrap().fn_name, Some("decode"));
        assert_eq!(
            validated.subgraph("ming.prefill0").unwrap().fn_name,
            Some("prefill")
        );
        assert_eq!(validated.subgraph("ming.dit").unwrap().fn_name, None);
        assert_eq!(validated.subgraph("ming.feedback").unwrap().fn_name, None);
        assert_eq!(validated.subgraph("ming.wave5").unwrap().fn_name, None);

        let td_sa = TempDir::new("standalone");
        build_ming_standalone_bundle(&td_sa.0, fp);
        let validated_sa =
            validate_ming_coreml_bundle(&td_sa.0, None).expect("standalone bundle valid");
        assert_eq!(validated_sa.model_fp, fp);
        assert_eq!(validated_sa.subgraphs.len(), 20);
        assert_eq!(validated_sa.unique_mlmodelc_dirs().len(), 20);
        assert_eq!(validated_sa.subgraph("ming.dec3").unwrap().fn_name, None);
        assert_eq!(validated_sa.subgraph("ming.prefill3").unwrap().fn_name, None);
    }

    #[test]
    fn rejects_missing_subgraphs_in_manifest_and_on_disk() {
        let fp = [0x11; 16];
        let fp_hex: String = fp.iter().map(|b| format!("{b:02x}")).collect();

        // Missing from manifest declaration.
        for missing in MING_REQUIRED_SUBGRAPHS {
            let td = TempDir::new("missing_decl");
            build_ming_multifn_bundle(&td.0, fp);
            let partial: Vec<&str> = MING_REQUIRED_SUBGRAPHS
                .into_iter()
                .filter(|&id| id != missing)
                .collect();
            write_manifest(&td.0, "coreml", "coreml:ane", &fp_hex, &partial, None);
            assert!(
                validate_ming_coreml_bundle(&td.0, Some(fp)).is_err(),
                "missing manifest entry {missing} must fail"
            );
        }

        // Missing physical directory (both lm0 and standalone dec0/prefill0 absent).
        let td_no_lm = TempDir::new("missing_lm0");
        build_ming_multifn_bundle(&td_no_lm.0, fp);
        std::fs::remove_dir_all(td_no_lm.0.join("ming.lm0.mlmodelc")).unwrap();
        assert!(validate_ming_coreml_bundle(&td_no_lm.0, Some(fp)).is_err());

        // Missing standalone prefill when lm missing.
        let td_half = TempDir::new("missing_pf2");
        build_ming_standalone_bundle(&td_half.0, fp);
        std::fs::remove_dir_all(td_half.0.join("ming.prefill2.mlmodelc")).unwrap();
        assert!(validate_ming_coreml_bundle(&td_half.0, Some(fp)).is_err());

        // Missing wave directory.
        let td_wave = TempDir::new("missing_wave4");
        build_ming_multifn_bundle(&td_wave.0, fp);
        std::fs::remove_dir_all(td_wave.0.join("ming.wave4.mlmodelc")).unwrap();
        assert!(validate_ming_coreml_bundle(&td_wave.0, Some(fp)).is_err());
    }

    #[test]
    fn rejects_backend_target_and_fingerprint_mismatches_and_vtcm_requirement() {
        let fp = [0x22; 16];
        let other_fp = [0x33; 16];
        let fp_hex: String = fp.iter().map(|b| format!("{b:02x}")).collect();

        let td = TempDir::new("meta_checks");
        build_ming_multifn_bundle(&td.0, fp);

        // Wrong expected fingerprint.
        assert!(validate_ming_coreml_bundle(&td.0, Some(other_fp)).is_err());

        // Wrong backend_id.
        write_manifest(&td.0, "qnn", "coreml:ane", &fp_hex, &MING_REQUIRED_SUBGRAPHS, None);
        assert!(validate_ming_coreml_bundle(&td.0, Some(fp)).is_err());

        // Wrong target_tag.
        write_manifest(&td.0, "coreml", "coreml:gpu", &fp_hex, &MING_REQUIRED_SUBGRAPHS, None);
        assert!(validate_ming_coreml_bundle(&td.0, Some(fp)).is_err());

        // Malformed model_fp.
        write_manifest(&td.0, "coreml", "coreml:ane", "not_hex", &MING_REQUIRED_SUBGRAPHS, None);
        assert!(validate_ming_coreml_bundle(&td.0, None).is_err());

        // Unsupported VTCM requirement fails closed during manifest validation (non-QNN backend)
        // and is also rejected by check_bundle_requirements against Apple ANE.
        write_manifest(
            &td.0,
            "coreml",
            "coreml:ane",
            &fp_hex,
            &MING_REQUIRED_SUBGRAPHS,
            Some(r#"{"fp16":true,"min_vtcm_mb":8}"#),
        );
        assert!(validate_ming_coreml_bundle(&td.0, Some(fp)).is_err());
        assert!(crate::common::check_bundle_requirements(
            &BundleRequirements {
                requires_fp16: true,
                min_vtcm_mb: 8,
            },
            &voice_hal::NpuCapability::apple_ane(),
        )
        .is_err());
    }

    #[cfg(unix)]
    #[test]
    fn rejects_symlinks_on_bundle_manifest_and_mlmodelc() {
        use std::os::unix::fs::symlink;

        let fp = [0x44; 16];
        let td = TempDir::new("symlink_src");
        build_ming_multifn_bundle(&td.0, fp);

        // Symlinked bundle_dir root.
        let root_link_parent = TempDir::new("symlink_root");
        let root_link = root_link_parent.0.join("linked_bundle");
        symlink(&td.0, &root_link).unwrap();
        assert!(validate_ming_coreml_bundle(&root_link, Some(fp)).is_err());

        // Symlinked ming.lm0.mlmodelc.
        let td_lm = TempDir::new("symlink_lm");
        build_ming_multifn_bundle(&td_lm.0, fp);
        let target_dir = TempDir::new("symlink_lm_target");
        write_valid_mlmodelc(&target_dir.0);
        std::fs::remove_dir_all(td_lm.0.join("ming.lm0.mlmodelc")).unwrap();
        symlink(&target_dir.0, td_lm.0.join("ming.lm0.mlmodelc")).unwrap();
        assert!(validate_ming_coreml_bundle(&td_lm.0, Some(fp)).is_err());

        // Symlinked accel_bundle_manifest.json.
        let td_man = TempDir::new("symlink_manifest");
        build_ming_multifn_bundle(&td_man.0, fp);
        let real_manifest = td_man.0.join("real_manifest.json");
        std::fs::rename(td_man.0.join(MANIFEST_FILENAME), &real_manifest).unwrap();
        symlink(&real_manifest, td_man.0.join(MANIFEST_FILENAME)).unwrap();
        assert!(validate_ming_coreml_bundle(&td_man.0, Some(fp)).is_err());
    }
}
