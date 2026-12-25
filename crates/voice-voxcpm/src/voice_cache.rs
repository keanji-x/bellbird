//! Disposable model-private L2 disk cache (`.vcache`) for VoxCPM2 `AudioVAE` `f16` prompt patches.
//!
//! Pure memoization cache under `cache_dir/voice_cache/<adapter>/<model_fp_32hex>/<digest_32hex>.vcache`.
//! Never stores user metadata; any missing, corrupt, or version-mismatched file returns `None` and
//! cleanly triggers deterministic rebuild from the canonical anchor WAV.

use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use voice_hal::quant::{f16_from_f32_finite, f16_to_f32};

use voice_runtime::package::crc32_ieee;
use voice_models::ref_audio::MIN_REF_PATCHES;
use voice_models::voice_store::format_digest_hex;

pub(crate) const VCACHE_MAGIC: &[u8; 8] = b"BBVCACH1";
pub(crate) const VCACHE_VERSION: u32 = 1;
pub(crate) const VOXCPM2_ADAPTER_ID: &str = "voxcpm2_vae_f16_p4d64_dsp3";
pub(crate) const VOXCPM2_ADAPTER_ID_DN: &str = "voxcpm2_vae_f16_p4d64_dsp3_dn";

const VCACHE_HEADER_LEN: usize = 56;
const VCACHE_FLAG_DENOISE: u16 = 1;
const MAX_VCACHE_BYTES: usize = 128 * 1024;

static VCACHE_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn adapter_id(denoise: bool) -> &'static str {
    if denoise {
        VOXCPM2_ADAPTER_ID_DN
    } else {
        VOXCPM2_ADAPTER_ID
    }
}

fn policy_flags(denoise: bool) -> u16 {
    if denoise {
        VCACHE_FLAG_DENOISE
    } else {
        0
    }
}

/// Round-trip latent patches through `f16` so freshly compiled prompts match disk cache bit-for-bit.
pub(crate) fn canonicalize_patches_f16(patches: &mut [Vec<f32>]) {
    for patch in patches.iter_mut() {
        for v in patch.iter_mut() {
            *v = f16_to_f32(f16_from_f32_finite(*v));
        }
    }
}

fn is_valid_model_fp(model_fp: &[u8; 16]) -> bool {
    model_fp.iter().any(|&b| b != 0)
}

pub(crate) fn vcache_path(
    cache_dir: &Path,
    model_fp: &[u8; 16],
    content_digest: &[u8; 16],
    denoise: bool,
) -> PathBuf {
    cache_dir
        .join("voice_cache")
        .join(adapter_id(denoise))
        .join(format_digest_hex(model_fp))
        .join(format!("{}.vcache", format_digest_hex(content_digest)))
}

fn encode_vcache(
    model_fp: &[u8; 16],
    content_digest: &[u8; 16],
    patch_size: usize,
    feat_dim: usize,
    denoise: bool,
    patches: &[Vec<f32>],
) -> Option<Vec<u8>> {
    if !is_valid_model_fp(model_fp)
        || patches.len() < MIN_REF_PATCHES
        || patches.len() > super::VOXCPM2_REF_PREFIX_MAX_PATCHES
    {
        return None;
    }
    let pd = patch_size.checked_mul(feat_dim)?;
    if pd == 0
        || !patches
            .iter()
            .all(|p| p.len() == pd && p.iter().all(|v| v.is_finite()))
    {
        return None;
    }
    let payload_len = patches.len().checked_mul(pd)?.checked_mul(2)?;
    if VCACHE_HEADER_LEN + payload_len > MAX_VCACHE_BYTES {
        return None;
    }

    let mut payload = Vec::with_capacity(payload_len);
    for p in patches {
        for &v in p {
            payload.extend_from_slice(&f16_from_f32_finite(v).to_le_bytes());
        }
    }
    let crc = crc32_ieee(&payload);

    let mut out = Vec::with_capacity(VCACHE_HEADER_LEN + payload.len());
    out.extend_from_slice(VCACHE_MAGIC);
    out.extend_from_slice(&VCACHE_VERSION.to_le_bytes());
    out.extend_from_slice(model_fp);
    out.extend_from_slice(content_digest);
    out.extend_from_slice(&(u16::try_from(patch_size).ok()?).to_le_bytes());
    out.extend_from_slice(&(u16::try_from(feat_dim).ok()?).to_le_bytes());
    out.extend_from_slice(&(u16::try_from(patches.len()).ok()?).to_le_bytes());
    out.extend_from_slice(&policy_flags(denoise).to_le_bytes());
    out.extend_from_slice(&crc.to_le_bytes());
    debug_assert_eq!(out.len(), VCACHE_HEADER_LEN);
    out.extend_from_slice(&payload);
    Some(out)
}

fn decode_vcache(
    bytes: &[u8],
    expected_model_fp: &[u8; 16],
    expected_digest: &[u8; 16],
    expected_patch_size: usize,
    expected_feat_dim: usize,
    expected_denoise: bool,
) -> Option<Vec<Vec<f32>>> {
    if !is_valid_model_fp(expected_model_fp)
        || bytes.len() < VCACHE_HEADER_LEN
        || bytes.len() > MAX_VCACHE_BYTES
        || &bytes[0..8] != VCACHE_MAGIC
    {
        return None;
    }
    let version = u32::from_le_bytes(bytes[8..12].try_into().ok()?);
    if version != VCACHE_VERSION
        || &bytes[12..28] != expected_model_fp
        || &bytes[28..44] != expected_digest
    {
        return None;
    }
    let patch_size = usize::from(u16::from_le_bytes(bytes[44..46].try_into().ok()?));
    let feat_dim = usize::from(u16::from_le_bytes(bytes[46..48].try_into().ok()?));
    let num_patches = usize::from(u16::from_le_bytes(bytes[48..50].try_into().ok()?));
    let flags = u16::from_le_bytes(bytes[50..52].try_into().ok()?);
    let stored_crc = u32::from_le_bytes(bytes[52..56].try_into().ok()?);
    if flags != policy_flags(expected_denoise)
        || patch_size != expected_patch_size
        || feat_dim != expected_feat_dim
        || !(MIN_REF_PATCHES..=super::VOXCPM2_REF_PREFIX_MAX_PATCHES).contains(&num_patches)
    {
        return None;
    }
    let pd = patch_size.checked_mul(feat_dim)?;
    let expected_payload = num_patches.checked_mul(pd)?.checked_mul(2)?;
    let payload = &bytes[VCACHE_HEADER_LEN..];
    if payload.len() != expected_payload || crc32_ieee(payload) != stored_crc {
        return None;
    }
    let mut patches = Vec::with_capacity(num_patches);
    for idx in 0..num_patches {
        let mut patch = Vec::with_capacity(pd);
        let base = idx * pd * 2;
        for j in 0..pd {
            let bits = u16::from_le_bytes([payload[base + j * 2], payload[base + j * 2 + 1]]);
            let val = f16_to_f32(bits);
            if !val.is_finite() {
                return None;
            }
            patch.push(val);
        }
        patches.push(patch);
    }
    Some(patches)
}

/// Load validated VoxCPM2 `f16` prompt patches from L2 disk cache, returning `None` on any miss/error.
pub(crate) fn load_vcache(
    cache_dir: &Path,
    model_fp: &[u8; 16],
    content_digest: &[u8; 16],
    patch_size: usize,
    feat_dim: usize,
    denoise: bool,
) -> Option<Vec<Vec<f32>>> {
    let path = vcache_path(cache_dir, model_fp, content_digest, denoise);
    let meta = fs::symlink_metadata(&path).ok()?;
    if meta.file_type().is_symlink() || !meta.is_file() {
        return None;
    }
    let file = fs::File::open(&path).ok()?;
    let mut buf = Vec::new();
    file.take((MAX_VCACHE_BYTES + 1) as u64)
        .read_to_end(&mut buf)
        .ok()?;
    decode_vcache(&buf, model_fp, content_digest, patch_size, feat_dim, denoise)
}

/// Best-effort atomic save of VoxCPM2 `f16` prompt patches into L2 disk cache.
pub(crate) fn save_vcache(
    cache_dir: &Path,
    model_fp: &[u8; 16],
    content_digest: &[u8; 16],
    patch_size: usize,
    feat_dim: usize,
    denoise: bool,
    patches: &[Vec<f32>],
) {
    let Some(bytes) = encode_vcache(
        model_fp,
        content_digest,
        patch_size,
        feat_dim,
        denoise,
        patches,
    ) else {
        return;
    };
    let dest = vcache_path(cache_dir, model_fp, content_digest, denoise);
    let Some(parent) = dest.parent() else {
        return;
    };
    if fs::create_dir_all(parent).is_err() {
        return;
    }
    let seq = VCACHE_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = parent.join(format!(
        "{}.vcache.tmp.{}.{seq}",
        format_digest_hex(content_digest),
        std::process::id()
    ));
    let ok = (|| -> std::io::Result<()> {
        let mut f = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp)?;
        f.write_all(&bytes)?;
        f.sync_all()?;
        fs::rename(&tmp, &dest)?;
        Ok(())
    })()
    .is_ok();
    if !ok {
        let _ = fs::remove_file(&tmp);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vcache_roundtrip_version_fingerprint_and_corruption_miss() {
        let dir = std::env::temp_dir().join(format!(
            "bellbird_vcache_test_{}_{}",
            std::process::id(),
            voice_models::voice_store::now_epoch_ms()
        ));
        let _ = fs::remove_dir_all(&dir);

        let fp = [0xABu8; 16];
        let digest = [0x12u8; 16];
        let mut patches: Vec<Vec<f32>> = (0..8)
            .map(|p| (0..256).map(|j| ((p * 256 + j) as f32 * 0.002).sin()).collect())
            .collect();
        canonicalize_patches_f16(&mut patches);

        save_vcache(&dir, &fp, &digest, 4, 64, false, &patches);
        let loaded = load_vcache(&dir, &fp, &digest, 4, 64, false).expect("cache hit");
        assert_eq!(loaded, patches);

        // Zero model_fp rejected; wrong model_fp / digest / dims / denoise policy miss cleanly
        assert!(load_vcache(&dir, &[0u8; 16], &digest, 4, 64, false).is_none());
        assert!(load_vcache(&dir, &[0xCDu8; 16], &digest, 4, 64, false).is_none());
        assert!(load_vcache(&dir, &fp, &[0x34u8; 16], 4, 64, false).is_none());
        assert!(load_vcache(&dir, &fp, &digest, 4, 128, false).is_none());
        assert!(load_vcache(&dir, &fp, &digest, 4, 64, true).is_none());

        // Previous DSP adapter revision (`dsp2`) must miss cleanly under `dsp3` so existing
        // voices rebuild from their canonical WAV with updated reference preprocessing.
        assert_eq!(VOXCPM2_ADAPTER_ID, "voxcpm2_vae_f16_p4d64_dsp3");
        assert_eq!(VOXCPM2_ADAPTER_ID_DN, "voxcpm2_vae_f16_p4d64_dsp3_dn");
        let legacy_path = dir
            .join("voice_cache")
            .join("voxcpm2_vae_f16_p4d64_dsp2")
            .join(format_digest_hex(&fp))
            .join(format!("{}.vcache", format_digest_hex(&digest)));
        let current_path = vcache_path(&dir, &fp, &digest, false);
        fs::create_dir_all(legacy_path.parent().unwrap()).unwrap();
        fs::copy(&current_path, &legacy_path).unwrap();
        fs::remove_file(&current_path).unwrap();
        assert!(load_vcache(&dir, &fp, &digest, 4, 64, false).is_none());

        // Restore current entry and verify 1-byte corruption -> clean miss
        save_vcache(&dir, &fp, &digest, 4, 64, false, &patches);
        let mut raw = fs::read(&current_path).unwrap();
        let last = raw.len() - 1;
        raw[last] ^= 1;
        fs::write(&current_path, &raw).unwrap();
        assert!(load_vcache(&dir, &fp, &digest, 4, 64, false).is_none());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn vcache_isolates_raw_and_denoise_policies_by_path_and_header_flags() {
        let dir = std::env::temp_dir().join(format!(
            "bellbird_vcache_policy_test_{}_{}",
            std::process::id(),
            voice_models::voice_store::now_epoch_ms()
        ));
        let _ = fs::remove_dir_all(&dir);

        let fp = [0xEFu8; 16];
        let digest = [0x56u8; 16];
        let mut raw_patches: Vec<Vec<f32>> = (0..8)
            .map(|p| (0..256).map(|j| ((p * 256 + j) as f32 * 0.002).sin()).collect())
            .collect();
        let mut dn_patches: Vec<Vec<f32>> = (0..8)
            .map(|p| (0..256).map(|j| ((p * 256 + j) as f32 * 0.003).cos()).collect())
            .collect();
        canonicalize_patches_f16(&mut raw_patches);
        canonicalize_patches_f16(&mut dn_patches);
        assert_ne!(raw_patches, dn_patches);

        let raw_path = vcache_path(&dir, &fp, &digest, false);
        let dn_path = vcache_path(&dir, &fp, &digest, true);
        assert_ne!(raw_path, dn_path);

        // Order 1: write raw -> dn
        save_vcache(&dir, &fp, &digest, 4, 64, false, &raw_patches);
        save_vcache(&dir, &fp, &digest, 4, 64, true, &dn_patches);
        assert_eq!(load_vcache(&dir, &fp, &digest, 4, 64, false), Some(raw_patches.clone()));
        assert_eq!(load_vcache(&dir, &fp, &digest, 4, 64, true), Some(dn_patches.clone()));

        // Order 2: wipe and write dn -> raw
        let _ = fs::remove_dir_all(&dir);
        save_vcache(&dir, &fp, &digest, 4, 64, true, &dn_patches);
        save_vcache(&dir, &fp, &digest, 4, 64, false, &raw_patches);
        assert_eq!(load_vcache(&dir, &fp, &digest, 4, 64, false), Some(raw_patches.clone()));
        assert_eq!(load_vcache(&dir, &fp, &digest, 4, 64, true), Some(dn_patches.clone()));

        // Manual cross-path copy must still miss due to header flags mismatch
        fs::copy(&raw_path, &dn_path).unwrap();
        assert!(load_vcache(&dir, &fp, &digest, 4, 64, true).is_none());
        save_vcache(&dir, &fp, &digest, 4, 64, true, &dn_patches);
        fs::copy(&dn_path, &raw_path).unwrap();
        assert!(load_vcache(&dir, &fp, &digest, 4, 64, false).is_none());

        let _ = fs::remove_dir_all(&dir);
    }
}
