//! Crash-safe, CRC32-verified persistence for cloned / custom character voices (`.bbvoice`).
//!
//! Each `.bbvoice` file stores compact `f16` `AudioVAE` latent patches (`<= 32` patches = `~16 KB`)
//! plus UTF-8 character metadata (`voice_id`, `display_name`, `language_tag`, `preview_text`,
//! `created_at_ms`). Because only device-independent `AudioVAE` latents are stored on disk,
//! persisted voices survive app upgrades and seamlessly work across CPU and QNN HTP backends.

use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use voice_contract::{TtsError, VoiceInfo};
use voice_hal::quant::{f16_from_f32_finite, f16_to_f32};

use crate::qtts_format::crc32_ieee;

const BBVOICE_MAGIC: &[u8; 8] = b"BBVC0001";
const BBVOICE_VERSION: u32 = 1;
const BBVOICE_HEADER_LEN: usize = 32;
const MAX_META_JSON_BYTES: usize = 16 * 1024;
/// Maximum number of latent patches persisted in a single `.bbvoice` file.
pub const MAX_STORED_PATCHES: usize = 64;
const MAX_PATCH_SIZE: usize = 64;
const MAX_FEAT_DIM: usize = 1024;
/// Isolated subdirectory under `voices_dir` for persisted built-in voice anchors.
pub const BUILTIN_ANCHORS_SUBDIR: &str = "anchors";
/// Hard ceiling on `.bbvoice` file size read from disk (256 KiB; typical 32-patch voice is ~16 KiB).
pub const MAX_BBVOICE_FILE_BYTES: usize = 256 * 1024;

/// Maximum number of persisted custom voices allowed per device store.
pub const MAX_CUSTOM_VOICES: usize = 32;

/// Maximum Unicode scalar characters for a character's display name.
pub const MAX_VOICE_NAME_CHARS: usize = 24;

/// Model architecture tag embedded in `.bbvoice` headers.
pub const VOICE_ARCH_VOXCPM15: u32 = 1;
pub const VOICE_ARCH_VOXCPM2: u32 = 2;

const DEFAULT_CUSTOM_PREVIEW_TEXT: &str =
    "夜色如墨，风穿过青石长街，远处的灯笼在雨雾里轻轻摇晃。";

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StoredVoiceMeta {
    pub voice_id: String,
    pub display_name: String,
    pub language_tag: String,
    pub preview_text: String,
    pub created_at_ms: u64,
}

#[derive(Debug, Clone)]
pub struct StoredVoiceRecord {
    pub meta: StoredVoiceMeta,
    pub arch_tag: u32,
    pub patch_size: usize,
    pub feat_dim: usize,
    pub prompt_patches: Vec<Vec<f32>>,
}

impl StoredVoiceRecord {
    pub fn to_voice_info(&self) -> VoiceInfo {
        VoiceInfo {
            voice_id: self.meta.voice_id.clone(),
            display_name: self.meta.display_name.clone(),
            language_tag: self.meta.language_tag.clone(),
            preview_text: self.meta.preview_text.clone(),
        }
    }
}

/// Round-trip latent patches through the exact `f16` representation stored in `.bbvoice`
/// so freshly enrolled in-memory prompts produce bit-identical audio before and after cold restart.
pub fn canonicalize_patches_f16(patches: &mut [Vec<f32>]) {
    for patch in patches.iter_mut() {
        for v in patch.iter_mut() {
            *v = f16_to_f32(f16_from_f32_finite(*v));
        }
    }
}

/// Validate a custom `voice_id` so it is strictly safe as a filename stem (no path traversal).
pub fn is_valid_custom_voice_id(id: &str) -> bool {
    const PREFIX: &str = "custom_";
    let len = id.len();
    len > PREFIX.len()
        && len <= 48
        && id.starts_with(PREFIX)
        && id
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_' || b == b'-')
}

/// Validate a built-in voice anchor `voice_id` so it is strictly safe as a filename stem
/// (lowercase ASCII, digits, `_`, `-`, length `1..=48`, NOT starting with `custom_`, no path traversal).
pub fn is_valid_builtin_anchor_id(id: &str) -> bool {
    let len = id.len();
    (1..=48).contains(&len)
        && !id.starts_with("custom_")
        && id
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_' || b == b'-')
}

/// Sanitize a character display name (strip control chars, trim, cap at 24 Unicode scalar chars).
pub fn sanitize_voice_display_name(raw: &str) -> Option<String> {
    let mut out = String::with_capacity(raw.len().min(MAX_VOICE_NAME_CHARS * 3));
    let mut chars_written = 0usize;
    let mut pending_space = false;
    for ch in raw.chars() {
        if ch.is_control() || ch.is_whitespace() {
            if chars_written > 0 {
                pending_space = true;
            }
            continue;
        }
        if pending_space {
            if chars_written + 1 >= MAX_VOICE_NAME_CHARS {
                break;
            }
            out.push(' ');
            chars_written += 1;
            pending_space = false;
        }
        if chars_written >= MAX_VOICE_NAME_CHARS {
            break;
        }
        out.push(ch);
        chars_written += 1;
    }
    if out.is_empty() {
        None
    } else {
        Some(out)
    }
}

/// Generate a collision-resistant custom voice ID (`custom_<ts_hex>_<seq>`).
pub fn generate_custom_voice_id() -> String {
    let now_ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0);
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    format!("custom_{now_ms:x}_{seq:02x}")
}

pub fn now_epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

pub fn default_preview_text_for_lang(lang: &str) -> String {
    if lang.to_ascii_lowercase().starts_with("en") {
        "The evening breeze drifted gently across the quiet cobblestone street.".to_string()
    } else {
        DEFAULT_CUSTOM_PREVIEW_TEXT.to_string()
    }
}

pub fn encode_bbvoice(record: &StoredVoiceRecord) -> Result<Vec<u8>, TtsError> {
    encode_bbvoice_with_validator(record, is_valid_custom_voice_id, "custom voice_id")
}

fn encode_bbvoice_with_validator(
    record: &StoredVoiceRecord,
    validate_id: fn(&str) -> bool,
    id_kind: &str,
) -> Result<Vec<u8>, TtsError> {
    if !validate_id(&record.meta.voice_id) {
        return Err(TtsError::InvalidArgument(format!(
            "invalid {id_kind}: {}",
            record.meta.voice_id
        )));
    }
    let num_patches = record.prompt_patches.len();
    if num_patches == 0 || num_patches > MAX_STORED_PATCHES {
        return Err(TtsError::InvalidArgument(format!(
            "invalid patch count for .bbvoice: {num_patches}"
        )));
    }
    let pd = record
        .patch_size
        .checked_mul(record.feat_dim)
        .filter(|&n| n > 0)
        .ok_or_else(|| TtsError::InvalidArgument("invalid patch dimensions".into()))?;
    for p in &record.prompt_patches {
        if p.len() != pd || p.iter().any(|v| !v.is_finite()) {
            return Err(TtsError::InvalidArgument(
                "non-finite or mismatched patch latent in .bbvoice".into(),
            ));
        }
    }

    if record.patch_size == 0
        || record.patch_size > MAX_PATCH_SIZE
        || record.feat_dim == 0
        || record.feat_dim > MAX_FEAT_DIM
    {
        return Err(TtsError::InvalidArgument(
            "voice patch dimensions out of supported bounds".into(),
        ));
    }
    let patch_size_u16 = u16::try_from(record.patch_size)
        .map_err(|_| TtsError::InvalidArgument("patch_size exceeds u16".into()))?;
    let feat_dim_u16 = u16::try_from(record.feat_dim)
        .map_err(|_| TtsError::InvalidArgument("feat_dim exceeds u16".into()))?;
    let num_patches_u16 = u16::try_from(num_patches)
        .map_err(|_| TtsError::InvalidArgument("num_patches exceeds u16".into()))?;

    let meta_bytes = serde_json::to_vec(&record.meta)
        .map_err(|e| TtsError::Internal(format!("serialize voice meta failed: {e}")))?;
    if meta_bytes.len() > MAX_META_JSON_BYTES {
        return Err(TtsError::InvalidArgument("voice metadata too large".into()));
    }

    let latent_bytes = num_patches
        .checked_mul(pd)
        .and_then(|n| n.checked_mul(2))
        .ok_or_else(|| TtsError::InvalidArgument("latent payload size overflow".into()))?;
    let payload_len = meta_bytes
        .len()
        .checked_add(latent_bytes)
        .ok_or_else(|| TtsError::InvalidArgument("bbvoice payload size overflow".into()))?;
    if BBVOICE_HEADER_LEN.saturating_add(payload_len) > MAX_BBVOICE_FILE_BYTES {
        return Err(TtsError::InvalidArgument(
            "encoded .bbvoice exceeds maximum allowed size".into(),
        ));
    }
    let mut payload = Vec::with_capacity(payload_len);
    payload.extend_from_slice(&meta_bytes);
    for p in &record.prompt_patches {
        for &v in p {
            payload.extend_from_slice(&f16_from_f32_finite(v).to_le_bytes());
        }
    }
    let crc = crc32_ieee(&payload);

    let mut out = Vec::with_capacity(BBVOICE_HEADER_LEN + payload.len());
    out.extend_from_slice(BBVOICE_MAGIC);
    out.extend_from_slice(&BBVOICE_VERSION.to_le_bytes());
    out.extend_from_slice(&record.arch_tag.to_le_bytes());
    out.extend_from_slice(&patch_size_u16.to_le_bytes());
    out.extend_from_slice(&feat_dim_u16.to_le_bytes());
    out.extend_from_slice(&num_patches_u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&(meta_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(&crc.to_le_bytes());
    debug_assert_eq!(out.len(), BBVOICE_HEADER_LEN);
    out.extend_from_slice(&payload);
    Ok(out)
}

pub fn decode_bbvoice(bytes: &[u8]) -> Result<StoredVoiceRecord, TtsError> {
    decode_bbvoice_with_validator(bytes, is_valid_custom_voice_id)
}

fn decode_bbvoice_with_validator(
    bytes: &[u8],
    validate_id: fn(&str) -> bool,
) -> Result<StoredVoiceRecord, TtsError> {
    if bytes.len() > MAX_BBVOICE_FILE_BYTES {
        return Err(TtsError::InvalidModel(".bbvoice exceeds maximum file size".into()));
    }
    if bytes.len() < BBVOICE_HEADER_LEN || &bytes[0..8] != BBVOICE_MAGIC {
        return Err(TtsError::InvalidModel("invalid .bbvoice magic or truncated header".into()));
    }
    let version = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
    if version != BBVOICE_VERSION {
        return Err(TtsError::InvalidModel(format!(
            "unsupported .bbvoice version: {version}"
        )));
    }
    let arch_tag = u32::from_le_bytes(bytes[12..16].try_into().unwrap());
    let patch_size = usize::from(u16::from_le_bytes(bytes[16..18].try_into().unwrap()));
    let feat_dim = usize::from(u16::from_le_bytes(bytes[18..20].try_into().unwrap()));
    let num_patches = usize::from(u16::from_le_bytes(bytes[20..22].try_into().unwrap()));
    let reserved = u16::from_le_bytes(bytes[22..24].try_into().unwrap());
    let meta_len = u32::from_le_bytes(bytes[24..28].try_into().unwrap()) as usize;
    let stored_crc = u32::from_le_bytes(bytes[28..32].try_into().unwrap());

    if reserved != 0
        || patch_size == 0
        || patch_size > MAX_PATCH_SIZE
        || feat_dim == 0
        || feat_dim > MAX_FEAT_DIM
        || num_patches == 0
        || num_patches > MAX_STORED_PATCHES
        || meta_len > MAX_META_JSON_BYTES
    {
        return Err(TtsError::InvalidModel("invalid .bbvoice bounds".into()));
    }
    let pd = patch_size
        .checked_mul(feat_dim)
        .filter(|&n| n > 0)
        .ok_or_else(|| TtsError::InvalidModel("invalid .bbvoice patch dims".into()))?;
    let latent_bytes = num_patches
        .checked_mul(pd)
        .and_then(|n| n.checked_mul(2))
        .ok_or_else(|| TtsError::InvalidModel("overflow in .bbvoice payload size".into()))?;
    let expected_payload = meta_len
        .checked_add(latent_bytes)
        .ok_or_else(|| TtsError::InvalidModel("overflow in .bbvoice total size".into()))?;
    let payload = &bytes[BBVOICE_HEADER_LEN..];
    if payload.len() != expected_payload {
        return Err(TtsError::InvalidModel(format!(
            ".bbvoice length mismatch: got {} expected {}",
            payload.len(),
            expected_payload
        )));
    }
    if crc32_ieee(payload) != stored_crc {
        return Err(TtsError::InvalidModel(".bbvoice CRC32 checksum mismatch".into()));
    }

    let mut meta: StoredVoiceMeta = serde_json::from_slice(&payload[..meta_len])
        .map_err(|e| TtsError::InvalidModel(format!("corrupt .bbvoice metadata JSON: {e}")))?;
    if !validate_id(&meta.voice_id) {
        return Err(TtsError::InvalidModel("invalid voice_id inside .bbvoice".into()));
    }
    meta.display_name = sanitize_voice_display_name(&meta.display_name)
        .ok_or_else(|| TtsError::InvalidModel("empty display_name inside .bbvoice".into()))?;

    let raw_f16 = &payload[meta_len..];
    let mut prompt_patches = Vec::with_capacity(num_patches);
    for p_idx in 0..num_patches {
        let mut patch = Vec::with_capacity(pd);
        let base = p_idx * pd * 2;
        for j in 0..pd {
            let bits = u16::from_le_bytes([raw_f16[base + j * 2], raw_f16[base + j * 2 + 1]]);
            let val = f16_to_f32(bits);
            if !val.is_finite() {
                return Err(TtsError::InvalidModel("non-finite f16 latent in .bbvoice".into()));
            }
            patch.push(val);
        }
        prompt_patches.push(patch);
    }

    Ok(StoredVoiceRecord {
        meta,
        arch_tag,
        patch_size,
        feat_dim,
        prompt_patches,
    })
}

fn voice_file_path(dir: &Path, voice_id: &str) -> Result<PathBuf, TtsError> {
    if !is_valid_custom_voice_id(voice_id) {
        return Err(TtsError::InvalidArgument(format!(
            "invalid custom voice_id: {voice_id}"
        )));
    }
    Ok(dir.join(format!("{voice_id}.bbvoice")))
}

fn write_bbvoice_bytes_atomic(
    dir: &Path,
    stem: &str,
    dest: &Path,
    bytes: &[u8],
) -> Result<PathBuf, TtsError> {
    if let Ok(meta) = fs::symlink_metadata(dest) {
        if meta.file_type().is_symlink() || !meta.is_file() {
            return Err(TtsError::Internal(
                "refusing to overwrite non-regular or symlink .bbvoice path".into(),
            ));
        }
    }
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = dir.join(format!("{stem}.bbvoice.tmp.{}.{seq}", std::process::id()));
    let write_res = (|| -> std::io::Result<()> {
        let mut f = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp)?;
        f.write_all(bytes)?;
        f.sync_all()?;
        Ok(())
    })();
    if let Err(e) = write_res {
        let _ = fs::remove_file(&tmp);
        return Err(TtsError::Internal(format!("write .bbvoice temp failed: {e}")));
    }
    if let Err(e) = fs::rename(&tmp, dest) {
        let _ = fs::remove_file(&tmp);
        return Err(TtsError::Internal(format!("rename .bbvoice failed: {e}")));
    }
    Ok(dest.to_path_buf())
}

/// Atomically persist a `.bbvoice` record (write temp + `sync_all` + `rename`).
pub fn save_bbvoice_atomic(dir: &Path, record: &StoredVoiceRecord) -> Result<PathBuf, TtsError> {
    fs::create_dir_all(dir)
        .map_err(|e| TtsError::Internal(format!("create voices dir failed: {e}")))?;
    let bytes = encode_bbvoice(record)?;
    let dest = voice_file_path(dir, &record.meta.voice_id)?;
    write_bbvoice_bytes_atomic(dir, &record.meta.voice_id, &dest, &bytes)
}

/// Return the isolated subdirectory storing built-in voice anchors (`<voices_dir>/anchors`).
pub fn builtin_anchors_dir(voices_dir: &Path) -> PathBuf {
    voices_dir.join(BUILTIN_ANCHORS_SUBDIR)
}

fn builtin_anchor_file_path(voices_dir: &Path, voice_id: &str) -> Result<PathBuf, TtsError> {
    if !is_valid_builtin_anchor_id(voice_id) {
        return Err(TtsError::InvalidArgument(format!(
            "invalid built-in anchor voice_id: {voice_id}"
        )));
    }
    Ok(builtin_anchors_dir(voices_dir).join(format!("{voice_id}.bbvoice")))
}

/// Load a persisted built-in voice anchor from `<voices_dir>/anchors/<voice_id>.bbvoice`.
///
/// Rejects symlinks and gracefully returns `Ok(None)` (logging a diagnostic) on missing,
/// corrupt, oversized, or architecture/dimension-mismatched files so startup never fails.
pub fn load_builtin_anchor(
    voices_dir: &Path,
    voice_id: &str,
    expected_arch_tag: u32,
    expected_patch_size: usize,
    expected_feat_dim: usize,
) -> Result<Option<StoredVoiceRecord>, TtsError> {
    let path = builtin_anchor_file_path(voices_dir, voice_id)?;
    match fs::symlink_metadata(voices_dir) {
        Ok(meta) if !meta.file_type().is_symlink() && meta.is_dir() => {}
        Ok(_) => {
            crate::diagnostics::log(|| {
                format!("stage=builtin_anchor_reject reason=voices_dir_symlink_or_non_dir voice={voice_id}")
            });
            return Ok(None);
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => {
            crate::diagnostics::log(|| {
                format!("stage=builtin_anchor_reject reason=voices_dir_stat_err voice={voice_id} err={e}")
            });
            return Ok(None);
        }
    }

    let anchors_dir = builtin_anchors_dir(voices_dir);
    match fs::symlink_metadata(&anchors_dir) {
        Ok(meta) if !meta.file_type().is_symlink() && meta.is_dir() => {}
        Ok(_) => {
            crate::diagnostics::log(|| {
                format!("stage=builtin_anchor_reject reason=anchors_dir_symlink_or_non_dir voice={voice_id}")
            });
            return Ok(None);
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => {
            crate::diagnostics::log(|| {
                format!("stage=builtin_anchor_reject reason=anchors_dir_stat_err voice={voice_id} err={e}")
            });
            return Ok(None);
        }
    }

    match fs::symlink_metadata(&path) {
        Ok(meta) if !meta.file_type().is_symlink() && meta.is_file() => {}
        Ok(_) => {
            crate::diagnostics::log(|| {
                format!("stage=builtin_anchor_reject reason=anchor_symlink_or_non_file voice={voice_id}")
            });
            return Ok(None);
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => {
            crate::diagnostics::log(|| {
                format!("stage=builtin_anchor_reject reason=anchor_stat_err voice={voice_id} err={e}")
            });
            return Ok(None);
        }
    }

    let bytes = match read_bbvoice_bounded(&path) {
        Ok(b) => b,
        Err(err) => {
            crate::diagnostics::log(|| {
                format!("stage=builtin_anchor_reject reason=read_failed voice={voice_id} err={err}")
            });
            return Ok(None);
        }
    };
    let rec = match decode_bbvoice_with_validator(&bytes, is_valid_builtin_anchor_id) {
        Ok(r) => r,
        Err(err) => {
            crate::diagnostics::log(|| {
                format!("stage=builtin_anchor_reject reason=decode_failed voice={voice_id} err={err}")
            });
            return Ok(None);
        }
    };
    if rec.arch_tag != expected_arch_tag
        || rec.patch_size != expected_patch_size
        || rec.feat_dim != expected_feat_dim
        || rec.meta.voice_id != voice_id
        || rec.prompt_patches.is_empty()
        || rec.prompt_patches.len() > MAX_STORED_PATCHES
    {
        crate::diagnostics::log(|| {
            format!(
                "stage=builtin_anchor_reject reason=mismatch voice={} file_voice={} arch={}/{} patch={}/{} feat={}/{} patches={}",
                voice_id,
                rec.meta.voice_id,
                rec.arch_tag,
                expected_arch_tag,
                rec.patch_size,
                expected_patch_size,
                rec.feat_dim,
                expected_feat_dim,
                rec.prompt_patches.len(),
            )
        });
        return Ok(None);
    }
    Ok(Some(rec))
}

/// Atomically persist a built-in voice anchor into `<voices_dir>/anchors/<voice_id>.bbvoice`.
pub fn save_builtin_anchor_atomic(
    voices_dir: &Path,
    record: &StoredVoiceRecord,
) -> Result<(), TtsError> {
    let bytes =
        encode_bbvoice_with_validator(record, is_valid_builtin_anchor_id, "built-in anchor voice_id")?;
    let dest = builtin_anchor_file_path(voices_dir, &record.meta.voice_id)?;
    if let Ok(meta) = fs::symlink_metadata(voices_dir) {
        if meta.file_type().is_symlink() || !meta.is_dir() {
            return Err(TtsError::Internal(
                "voices_dir is a symlink or non-directory".into(),
            ));
        }
    }
    let anchors_dir = builtin_anchors_dir(voices_dir);
    if let Ok(meta) = fs::symlink_metadata(&anchors_dir) {
        if meta.file_type().is_symlink() || !meta.is_dir() {
            return Err(TtsError::Internal(
                "built-in anchors path is a symlink or non-directory".into(),
            ));
        }
    }
    fs::create_dir_all(&anchors_dir)
        .map_err(|e| TtsError::Internal(format!("create built-in anchors dir failed: {e}")))?;
    write_bbvoice_bytes_atomic(&anchors_dir, &record.meta.voice_id, &dest, &bytes)?;
    Ok(())
}

/// Remove a persisted built-in voice anchor (`<voices_dir>/anchors/<voice_id>.bbvoice`).
/// Returns `true` if a file was removed, `false` if no anchor existed. Never touches custom voices.
pub fn clear_builtin_anchor(voices_dir: &Path, voice_id: &str) -> Result<bool, TtsError> {
    let path = builtin_anchor_file_path(voices_dir, voice_id)?;
    match fs::symlink_metadata(voices_dir) {
        Ok(meta) if !meta.file_type().is_symlink() && meta.is_dir() => {}
        Ok(_) => {
            return Err(TtsError::Internal(
                "voices_dir is a symlink or non-directory".into(),
            ));
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(false),
        Err(e) => {
            return Err(TtsError::Internal(format!(
                "stat voices_dir failed: {e}"
            )));
        }
    }
    let anchors_dir = builtin_anchors_dir(voices_dir);
    match fs::symlink_metadata(&anchors_dir) {
        Ok(meta) if !meta.file_type().is_symlink() && meta.is_dir() => {}
        Ok(_) => {
            return Err(TtsError::Internal(
                "built-in anchors path is a symlink or non-directory".into(),
            ));
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(false),
        Err(e) => {
            return Err(TtsError::Internal(format!(
                "stat built-in anchors dir failed: {e}"
            )));
        }
    }
    match fs::symlink_metadata(&path) {
        Ok(meta) if !meta.file_type().is_symlink() && meta.is_file() => {}
        Ok(_) => {
            return Err(TtsError::Internal(
                "refusing to delete symlink or non-regular built-in anchor path".into(),
            ));
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(false),
        Err(e) => {
            return Err(TtsError::Internal(format!(
                "stat built-in anchor failed: {e}"
            )));
        }
    }
    match fs::remove_file(&path) {
        Ok(()) => Ok(true),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(TtsError::Internal(format!(
            "delete built-in anchor failed: {e}"
        ))),
    }
}

/// Delete a persisted `.bbvoice` file by validated `voice_id`. Returns `true` if a file was removed.
pub fn delete_bbvoice(dir: &Path, voice_id: &str) -> Result<bool, TtsError> {
    let path = voice_file_path(dir, voice_id)?;
    match fs::remove_file(&path) {
        Ok(()) => Ok(true),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(TtsError::Internal(format!("delete .bbvoice failed: {e}"))),
    }
}

/// Read a `.bbvoice` file with a strict [`MAX_BBVOICE_FILE_BYTES`] upper bound to prevent OOM
/// from malformed or oversized files on disk.
pub fn read_bbvoice_bounded(path: &Path) -> Result<Vec<u8>, TtsError> {
    let file = fs::File::open(path)
        .map_err(|e| TtsError::Internal(format!("open .bbvoice failed: {e}")))?;
    let mut buf = Vec::new();
    file.take((MAX_BBVOICE_FILE_BYTES + 1) as u64)
        .read_to_end(&mut buf)
        .map_err(|e| TtsError::Internal(format!("read .bbvoice failed: {e}")))?;
    if buf.len() > MAX_BBVOICE_FILE_BYTES {
        return Err(TtsError::InvalidModel(
            ".bbvoice exceeds maximum allowed file size".into(),
        ));
    }
    Ok(buf)
}

/// Load all valid `.bbvoice` records matching `(arch_tag, patch_size, feat_dim)` from `dir`.
/// Corrupt or mismatched files are skipped safely so one bad file never breaks engine startup.
pub fn load_all_bbvoices(
    dir: &Path,
    expected_arch_tag: u32,
    expected_patch_size: usize,
    expected_feat_dim: usize,
) -> Vec<StoredVoiceRecord> {
    let Ok(entries) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|s| s.to_str()) != Some("bbvoice") {
            continue;
        }
        if fs::symlink_metadata(&path).map_or(true, |m| m.file_type().is_symlink() || !m.is_file())
        {
            continue;
        }
        let Ok(bytes) = read_bbvoice_bounded(&path) else {
            continue;
        };
        let Ok(rec) = decode_bbvoice(&bytes) else {
            continue;
        };
        if rec.arch_tag != expected_arch_tag
            || rec.patch_size != expected_patch_size
            || rec.feat_dim != expected_feat_dim
        {
            continue;
        }
        // Reject filename vs embedded voice_id mismatch to prevent shadowing.
        let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("");
        if stem != rec.meta.voice_id {
            continue;
        }
        out.push(rec);
    }
    out.sort_by_key(|r| (r.meta.created_at_ms, r.meta.voice_id.clone()));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bbvoice_roundtrip_crc_corruption_and_atomic_dir_ops() {
        let dir = std::env::temp_dir().join(format!(
            "bellbird_voice_store_test_{}_{}",
            std::process::id(),
            now_epoch_ms()
        ));
        let _ = fs::remove_dir_all(&dir);

        let rec = StoredVoiceRecord {
            meta: StoredVoiceMeta {
                voice_id: "custom_narrator_01".into(),
                display_name: "我的音色".into(),
                language_tag: "zh-CN".into(),
                preview_text: "窗外的雨轻轻敲着玻璃。".into(),
                created_at_ms: 1_700_000_000_000,
            },
            arch_tag: VOICE_ARCH_VOXCPM2,
            patch_size: 4,
            feat_dim: 64,
            prompt_patches: (0..8)
                .map(|p| (0..256).map(|j| ((p * 256 + j) as f32 * 0.003).sin()).collect())
                .collect(),
        };

        let encoded = encode_bbvoice(&rec).expect("encode ok");
        assert!(encoded.len() < 8 * 1024);
        let decoded = decode_bbvoice(&encoded).expect("decode ok");
        assert_eq!(decoded.meta.voice_id, rec.meta.voice_id);
        assert_eq!(decoded.meta.display_name, rec.meta.display_name);
        assert_eq!(decoded.prompt_patches.len(), 8);
        for (a, b) in rec.prompt_patches[0].iter().zip(decoded.prompt_patches[0].iter()) {
            assert!((a - b).abs() < 2e-3, "f16 drift too large: {a} vs {b}");
        }

        // Corrupt 1 payload byte -> CRC must reject
        let mut bad = encoded.clone();
        let last = bad.len() - 1;
        bad[last] ^= 0x01;
        assert!(decode_bbvoice(&bad).is_err());

        // Reject bare prefix, path-traversal, and built-in voice IDs
        assert!(!is_valid_custom_voice_id("custom_"));
        assert!(!is_valid_custom_voice_id("../evil"));
        assert!(!is_valid_custom_voice_id("voxcpm_default"));
        assert!(is_valid_custom_voice_id("custom_abc123"));

        // Finite f32 values in [65520.0, 65536.0) must clamp to max finite f16, never ±Inf
        for edge in [65520.0f32, 65535.0, -65520.0, -65535.0, 1e9, -1e9] {
            let h = f16_from_f32_finite(edge);
            assert!(
                f16_to_f32(h).is_finite(),
                "f16_from_f32_finite({edge}) produced non-finite {h:#x}"
            );
        }

        // Reject non-zero reserved header bytes
        let mut bad_reserved = encoded.clone();
        bad_reserved[22] = 1;
        assert!(decode_bbvoice(&bad_reserved).is_err());

        // Save, load, and delete roundtrip on disk (including oversized file skip)
        save_bbvoice_atomic(&dir, &rec).expect("save ok");
        fs::write(dir.join("corrupt.bbvoice"), b"junk").unwrap();
        let oversized_path = dir.join("custom_oversized.bbvoice");
        fs::write(&oversized_path, vec![0u8; MAX_BBVOICE_FILE_BYTES + 16]).unwrap();
        assert!(read_bbvoice_bounded(&oversized_path).is_err());
        let loaded = load_all_bbvoices(&dir, VOICE_ARCH_VOXCPM2, 4, 64);
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].meta.voice_id, "custom_narrator_01");
        assert!(delete_bbvoice(&dir, "custom_narrator_01").expect("delete ok"));
        assert!(!delete_bbvoice(&dir, "custom_narrator_01").expect("idempotent delete"));
        assert!(load_all_bbvoices(&dir, VOICE_ARCH_VOXCPM2, 4, 64).is_empty());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn builtin_anchor_id_validation_rejects_custom_and_traversal() {
        assert!(is_valid_builtin_anchor_id("voxcpm_default"));
        assert!(is_valid_builtin_anchor_id("a"));
        assert!(is_valid_builtin_anchor_id("narrator-01_zh"));
        assert!(is_valid_builtin_anchor_id(&"a".repeat(48)));

        assert!(!is_valid_builtin_anchor_id(""));
        assert!(!is_valid_builtin_anchor_id(&"a".repeat(49)));
        assert!(!is_valid_builtin_anchor_id("custom_"));
        assert!(!is_valid_builtin_anchor_id("custom_narrator_01"));
        assert!(!is_valid_builtin_anchor_id("../evil"));
        assert!(!is_valid_builtin_anchor_id("sub/voice"));
        assert!(!is_valid_builtin_anchor_id("sub\\voice"));
        assert!(!is_valid_builtin_anchor_id("VoxCpm_Default"));
        assert!(!is_valid_builtin_anchor_id("voxcpm_default.bbvoice"));
        assert!(!is_valid_builtin_anchor_id("voxcpm default"));
    }

    #[test]
    fn builtin_anchor_roundtrip_integrity_isolation_and_clear() {
        let dir = std::env::temp_dir().join(format!(
            "bellbird_builtin_anchor_test_{}_{}",
            std::process::id(),
            now_epoch_ms()
        ));
        let _ = fs::remove_dir_all(&dir);

        let mut patches: Vec<Vec<f32>> = (0..12)
            .map(|p| (0..256).map(|j| ((p * 256 + j) as f32 * 0.004).cos()).collect())
            .collect();
        canonicalize_patches_f16(&mut patches);

        let anchor = StoredVoiceRecord {
            meta: StoredVoiceMeta {
                voice_id: "voxcpm_default".into(),
                display_name: "VoxCPM2 默认音色 (48kHz)".into(),
                language_tag: "zh-CN".into(),
                preview_text: DEFAULT_CUSTOM_PREVIEW_TEXT.into(),
                created_at_ms: 1_700_000_000_001,
            },
            arch_tag: VOICE_ARCH_VOXCPM2,
            patch_size: 4,
            feat_dim: 64,
            prompt_patches: patches.clone(),
        };

        // Missing dir / anchor returns Ok(None) cleanly
        assert!(load_builtin_anchor(&dir, "voxcpm_default", VOICE_ARCH_VOXCPM2, 4, 64)
            .expect("missing anchor should be Ok(None)")
            .is_none());

        // Reject custom_* and path-traversal IDs across all built-in anchor APIs
        assert!(load_builtin_anchor(&dir, "custom_abc", VOICE_ARCH_VOXCPM2, 4, 64).is_err());
        assert!(load_builtin_anchor(&dir, "../evil", VOICE_ARCH_VOXCPM2, 4, 64).is_err());
        assert!(clear_builtin_anchor(&dir, "custom_abc").is_err());
        assert!(clear_builtin_anchor(&dir, "../evil").is_err());
        let mut bad_custom = anchor.clone();
        bad_custom.meta.voice_id = "custom_not_builtin".into();
        assert!(save_builtin_anchor_atomic(&dir, &bad_custom).is_err());

        // Save and load round-trip -> bit-identical f16 patches!
        save_builtin_anchor_atomic(&dir, &anchor).expect("save builtin anchor ok");
        let anchor_path = builtin_anchors_dir(&dir).join("voxcpm_default.bbvoice");
        assert!(anchor_path.is_file());

        let loaded = load_builtin_anchor(&dir, "voxcpm_default", VOICE_ARCH_VOXCPM2, 4, 64)
            .expect("load builtin anchor ok")
            .expect("anchor must be present");
        assert_eq!(loaded.meta.voice_id, "voxcpm_default");
        assert_eq!(loaded.arch_tag, VOICE_ARCH_VOXCPM2);
        assert_eq!(loaded.patch_size, 4);
        assert_eq!(loaded.feat_dim, 64);
        assert_eq!(loaded.prompt_patches, patches);

        // Arch / patch_size / feat_dim mismatches gracefully return Ok(None)
        assert!(load_builtin_anchor(&dir, "voxcpm_default", VOICE_ARCH_VOXCPM15, 4, 64)
            .expect("arch mismatch returns Ok(None)")
            .is_none());
        assert!(load_builtin_anchor(&dir, "voxcpm_default", VOICE_ARCH_VOXCPM2, 2, 64)
            .expect("patch_size mismatch returns Ok(None)")
            .is_none());
        assert!(load_builtin_anchor(&dir, "voxcpm_default", VOICE_ARCH_VOXCPM2, 4, 32)
            .expect("feat_dim mismatch returns Ok(None)")
            .is_none());

        // Filename vs embedded meta.voice_id mismatch returns Ok(None)
        let renamed_path = builtin_anchors_dir(&dir).join("other_voice.bbvoice");
        fs::copy(&anchor_path, &renamed_path).unwrap();
        assert!(load_builtin_anchor(&dir, "other_voice", VOICE_ARCH_VOXCPM2, 4, 64)
            .expect("voice_id mismatch returns Ok(None)")
            .is_none());

        // CRC corruption returns Ok(None) without crashing init
        let mut raw = fs::read(&anchor_path).unwrap();
        let last = raw.len() - 1;
        raw[last] ^= 0xFF;
        fs::write(builtin_anchors_dir(&dir).join("corrupt_voice.bbvoice"), &raw).unwrap();
        assert!(load_builtin_anchor(&dir, "corrupt_voice", VOICE_ARCH_VOXCPM2, 4, 64)
            .expect("corrupt CRC returns Ok(None)")
            .is_none());

        // Oversized anchor returns Ok(None) without OOM
        fs::write(
            builtin_anchors_dir(&dir).join("oversized_voice.bbvoice"),
            vec![0u8; MAX_BBVOICE_FILE_BYTES + 32],
        )
        .unwrap();
        assert!(load_builtin_anchor(&dir, "oversized_voice", VOICE_ARCH_VOXCPM2, 4, 64)
            .expect("oversized file returns Ok(None)")
            .is_none());

        // Symlink rejection (Unix)
        #[cfg(unix)]
        {
            let sym_path = builtin_anchors_dir(&dir).join("symlink_voice.bbvoice");
            std::os::unix::fs::symlink(&anchor_path, &sym_path).unwrap();
            assert!(load_builtin_anchor(&dir, "symlink_voice", VOICE_ARCH_VOXCPM2, 4, 64)
                .expect("symlink anchor returns Ok(None)")
                .is_none());
            let mut sym_rec = anchor.clone();
            sym_rec.meta.voice_id = "symlink_voice".into();
            assert!(save_builtin_anchor_atomic(&dir, &sym_rec).is_err());
            assert!(clear_builtin_anchor(&dir, "symlink_voice").is_err());
            let _ = fs::remove_file(&sym_path);
        }

        // Total isolation from custom voice store & MAX_CUSTOM_VOICES
        for i in 0..MAX_CUSTOM_VOICES {
            let custom = StoredVoiceRecord {
                meta: StoredVoiceMeta {
                    voice_id: format!("custom_voice_{i:02}"),
                    display_name: format!("角色{i}"),
                    language_tag: "zh-CN".into(),
                    preview_text: DEFAULT_CUSTOM_PREVIEW_TEXT.into(),
                    created_at_ms: 1_700_000_000_000 + i as u64,
                },
                arch_tag: VOICE_ARCH_VOXCPM2,
                patch_size: 4,
                feat_dim: 64,
                prompt_patches: vec![patches[0].clone()],
            };
            save_bbvoice_atomic(&dir, &custom).expect("save custom voice ok");
        }
        // Even a stray built-in file copied into top-level voices_dir must never load as custom
        fs::copy(&anchor_path, dir.join("voxcpm_default.bbvoice")).unwrap();
        let all_customs = load_all_bbvoices(&dir, VOICE_ARCH_VOXCPM2, 4, 64);
        assert_eq!(all_customs.len(), MAX_CUSTOM_VOICES);
        assert!(all_customs.iter().all(|r| r.meta.voice_id.starts_with("custom_")));

        // Clear built-in anchor without touching any custom voice
        assert!(clear_builtin_anchor(&dir, "voxcpm_default").expect("clear ok"));
        assert!(!clear_builtin_anchor(&dir, "voxcpm_default").expect("idempotent clear"));
        assert!(load_builtin_anchor(&dir, "voxcpm_default", VOICE_ARCH_VOXCPM2, 4, 64)
            .expect("cleared anchor returns Ok(None)")
            .is_none());
        assert_eq!(
            load_all_bbvoices(&dir, VOICE_ARCH_VOXCPM2, 4, 64).len(),
            MAX_CUSTOM_VOICES
        );

        let _ = fs::remove_dir_all(&dir);
    }
}
