//! Model-agnostic standard external voice anchor storage (canonical PCM16 WAV + `bban` RIFF chunk).
//!
//! Each persisted anchor is a standard playable mono PCM16 RIFF WAVE file (`16 / 24 / 44.1 / 48 kHz`,
//! `<= 10 s`) with a trailing `bban` metadata chunk (`BBAN_VERSION = 1`, JSON `schema_version = 1`)
//! protected by an IEEE CRC32 over `(LE32(sample_rate) || LE32(pcm_len) || pcm16le || json)`.
//! Model-specific features (e.g. VoxCPM2 AudioVAE `f16` latents) live in disposable L2 caches keyed
//! by [`compute_anchor_content_digest`], never in the durable anchor file.

use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use voice_contract::{TtsError, VoiceInfo};

use voice_runtime::package::{crc32_ieee, Sha256};

/// Binary chunk version for the trailing `bban` RIFF chunk header.
pub const BBAN_VERSION: u16 = 1;
/// Manifest JSON schema version embedded inside `bban`.
pub const ANCHOR_SCHEMA_VERSION: u32 = 1;
/// Supported canonical mono PCM16 sample rates (Hz).
pub const SUPPORTED_ANCHOR_SAMPLE_RATES: [u32; 4] = [16_000, 24_000, 44_100, 48_000];
/// Maximum persisted anchor waveform duration in seconds.
pub const MAX_ANCHOR_DURATION_SECS: usize = 10;
/// Hard file size ceiling when reading an anchor WAV from disk (`1.25 MiB`).
pub const MAX_ANCHOR_WAV_BYTES: usize = 1_310_720;
/// Maximum UTF-8 JSON metadata length inside a `bban` chunk (`16 KiB`).
pub const MAX_META_JSON_BYTES: usize = 16 * 1024;
/// Maximum top-level RIFF chunks accepted before failing fast.
pub const MAX_RIFF_CHUNKS: usize = 32;
/// Isolated subdirectory under `voices_dir` for engine cold-generated built-in voice anchors.
pub const BUILTIN_ANCHORS_SUBDIR: &str = "anchors";
/// Isolated subdirectory under `voices_dir` for APK/ModelPack bundled built-in voice anchor seeds
/// (takes priority over `anchors/` and is managed independently on pack switches).
pub const BUNDLED_ANCHORS_SUBDIR: &str = "bundled_anchors";
/// File extension for canonical voice anchor files.
pub const ANCHOR_WAV_EXTENSION: &str = "wav";
/// Maximum number of persisted custom voices allowed per device store.
pub const MAX_CUSTOM_VOICES: usize = 32;
/// Maximum Unicode scalar characters for a character's display name.
pub const MAX_VOICE_NAME_CHARS: usize = 24;

const BBAN_CHUNK_ID: &[u8; 4] = b"bban";
const CONTENT_DIGEST_DOMAIN: &[u8] = b"bbanchor-content-v1";
const DEFAULT_CUSTOM_PREVIEW_TEXT: &str =
    "夜色如墨，风穿过青石长街，远处的灯笼在雨雾里轻轻摇晃。";

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn default_schema_version() -> u32 {
    ANCHOR_SCHEMA_VERSION
}

// Keep existing discriminants 0..=5 stable for Android `Observation.kt` wire decoding.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum AnchorOrigin {
    None = 0,
    Bundled = 1,
    ColdGen = 2,
    Cloned = 3,
    Designed = 4,
    #[default]
    Unknown = 5,
    Imported = 6,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AnchorTranscript {
    pub text: String,
    pub language_tag: String,
    pub confirmed: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StoredVoiceMeta {
    #[serde(default = "default_schema_version")]
    pub schema_version: u32,
    #[serde(default)]
    pub origin: AnchorOrigin,
    pub voice_id: String,
    pub display_name: String,
    pub language_tag: String,
    pub preview_text: String,
    pub created_at_ms: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transcript: Option<AnchorTranscript>,
}

impl StoredVoiceMeta {
    pub fn to_voice_info(&self) -> VoiceInfo {
        VoiceInfo {
            voice_id: self.voice_id.clone(),
            display_name: self.display_name.clone(),
            language_tag: self.language_tag.clone(),
            preview_text: self.preview_text.clone(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VoiceAnchor {
    pub meta: StoredVoiceMeta,
    pub sample_rate: u32,
    pub pcm_i16: Vec<i16>,
}

impl VoiceAnchor {
    pub fn content_digest(&self) -> [u8; 16] {
        compute_anchor_content_digest(self.sample_rate, &self.pcm_i16, self.meta.transcript.as_ref())
    }

    pub fn digest_hex(&self) -> String {
        format_digest_hex(&self.content_digest())
    }
}

pub fn is_supported_anchor_sample_rate(sample_rate: u32) -> bool {
    SUPPORTED_ANCHOR_SAMPLE_RATES.contains(&sample_rate)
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
    let now_ms = now_epoch_ms();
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

/// Return the isolated subdirectory storing built-in voice anchors (`<voices_dir>/anchors`).
pub fn builtin_anchors_dir(voices_dir: &Path) -> PathBuf {
    voices_dir.join(BUILTIN_ANCHORS_SUBDIR)
}

pub fn bundled_anchors_dir(voices_dir: &Path) -> PathBuf {
    voices_dir.join(BUNDLED_ANCHORS_SUBDIR)
}

pub fn format_digest_hex(digest: &[u8; 16]) -> String {
    let mut s = String::with_capacity(32);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

/// Deterministic 128-bit content digest over canonical audio + optional transcript.
/// Excludes `voice_id`, `display_name`, `preview_text`, and `created_at_ms` so renames keep L2 cache hits.
pub fn compute_anchor_content_digest(
    sample_rate: u32,
    pcm_i16: &[i16],
    transcript: Option<&AnchorTranscript>,
) -> [u8; 16] {
    let mut sha = Sha256::new();
    sha.update(&(CONTENT_DIGEST_DOMAIN.len() as u32).to_le_bytes());
    sha.update(CONTENT_DIGEST_DOMAIN);
    sha.update(&sample_rate.to_le_bytes());
    sha.update(&(pcm_i16.len() as u32).to_le_bytes());
    for &s in pcm_i16 {
        sha.update(&s.to_le_bytes());
    }
    match transcript {
        Some(t) => {
            sha.update(&[1u8]);
            sha.update(&(t.text.len() as u32).to_le_bytes());
            sha.update(t.text.as_bytes());
            sha.update(&(t.language_tag.len() as u32).to_le_bytes());
            sha.update(t.language_tag.as_bytes());
            sha.update(&[u8::from(t.confirmed)]);
        }
        None => sha.update(&[0u8]),
    }
    let full = sha.finalize();
    let mut out = [0u8; 16];
    out.copy_from_slice(&full[..16]);
    out
}

fn bban_payload_crc32(sample_rate: u32, pcm_le: &[u8], json_utf8: &[u8]) -> u32 {
    let mut buf = Vec::with_capacity(8 + pcm_le.len() + json_utf8.len());
    buf.extend_from_slice(&sample_rate.to_le_bytes());
    buf.extend_from_slice(&(pcm_le.len() as u32).to_le_bytes());
    buf.extend_from_slice(pcm_le);
    buf.extend_from_slice(json_utf8);
    crc32_ieee(&buf)
}

fn validate_pcm_bounds(sample_rate: u32, pcm_len_samples: usize) -> Result<(), TtsError> {
    if !is_supported_anchor_sample_rate(sample_rate) {
        return Err(TtsError::InvalidArgument(format!(
            "unsupported anchor sample rate: {sample_rate} Hz"
        )));
    }
    let max_samples = (sample_rate as usize).saturating_mul(MAX_ANCHOR_DURATION_SECS);
    if pcm_len_samples == 0 || pcm_len_samples > max_samples {
        return Err(TtsError::InvalidArgument(format!(
            "anchor audio sample count {pcm_len_samples} out of bounds (1..={max_samples} @ {sample_rate} Hz)"
        )));
    }
    Ok(())
}

fn encode_wav_inner(
    anchor: &VoiceAnchor,
    validate_id: Option<fn(&str) -> bool>,
    id_kind: &str,
) -> Result<Vec<u8>, TtsError> {
    if anchor.meta.schema_version != ANCHOR_SCHEMA_VERSION {
        return Err(TtsError::InvalidArgument(format!(
            "unsupported anchor schema_version: {}",
            anchor.meta.schema_version
        )));
    }
    if let Some(check) = validate_id {
        if !check(&anchor.meta.voice_id) {
            return Err(TtsError::InvalidArgument(format!(
                "invalid {id_kind}: {}",
                anchor.meta.voice_id
            )));
        }
    }
    if sanitize_voice_display_name(&anchor.meta.display_name).is_none() {
        return Err(TtsError::InvalidArgument(
            "display_name must not be empty".into(),
        ));
    }
    validate_pcm_bounds(anchor.sample_rate, anchor.pcm_i16.len())?;

    let json_bytes = serde_json::to_vec(&anchor.meta)
        .map_err(|e| TtsError::Internal(format!("serialize anchor metadata failed: {e}")))?;
    if json_bytes.is_empty() || json_bytes.len() > MAX_META_JSON_BYTES {
        return Err(TtsError::InvalidArgument(
            "anchor metadata JSON out of bounds".into(),
        ));
    }

    let pcm_byte_len = anchor
        .pcm_i16
        .len()
        .checked_mul(2)
        .ok_or_else(|| TtsError::InvalidArgument("pcm byte length overflow".into()))?;
    let mut pcm_le = Vec::with_capacity(pcm_byte_len);
    for &s in &anchor.pcm_i16 {
        pcm_le.extend_from_slice(&s.to_le_bytes());
    }

    let crc = bban_payload_crc32(anchor.sample_rate, &pcm_le, &json_bytes);
    let bban_chunk_len = 8usize
        .checked_add(json_bytes.len())
        .ok_or_else(|| TtsError::InvalidArgument("bban length overflow".into()))?;
    let bban_pad = bban_chunk_len & 1;

    // RIFF body: "WAVE"(4) + fmt(24) + data_hdr(8) + pcm_le + bban_hdr(8) + bban_body + pad
    let riff_body_len = 4usize
        .checked_add(24)
        .and_then(|n| n.checked_add(8))
        .and_then(|n| n.checked_add(pcm_le.len()))
        .and_then(|n| n.checked_add(8))
        .and_then(|n| n.checked_add(bban_chunk_len))
        .and_then(|n| n.checked_add(bban_pad))
        .ok_or_else(|| TtsError::InvalidArgument("WAV total size overflow".into()))?;
    let total_len = riff_body_len
        .checked_add(8)
        .ok_or_else(|| TtsError::InvalidArgument("WAV total size overflow".into()))?;
    if total_len > MAX_ANCHOR_WAV_BYTES {
        return Err(TtsError::InvalidArgument(
            "encoded anchor WAV exceeds maximum allowed size".into(),
        ));
    }

    let byte_rate = anchor.sample_rate.checked_mul(2).unwrap_or(0);
    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(riff_body_len as u32).to_le_bytes());
    out.extend_from_slice(b"WAVE");

    // fmt chunk (16 bytes, mono PCM16)
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&1u16.to_le_bytes()); // mono
    out.extend_from_slice(&anchor.sample_rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes()); // block_align
    out.extend_from_slice(&16u16.to_le_bytes()); // bits_per_sample

    // data chunk
    out.extend_from_slice(b"data");
    out.extend_from_slice(&(pcm_le.len() as u32).to_le_bytes());
    out.extend_from_slice(&pcm_le);

    // trailing bban chunk
    out.extend_from_slice(BBAN_CHUNK_ID);
    out.extend_from_slice(&(bban_chunk_len as u32).to_le_bytes());
    out.extend_from_slice(&BBAN_VERSION.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&crc.to_le_bytes());
    out.extend_from_slice(&json_bytes);
    if bban_pad == 1 {
        out.push(0);
    }
    debug_assert_eq!(out.len(), total_len);
    Ok(out)
}

pub fn encode_anchor_wav(anchor: &VoiceAnchor) -> Result<Vec<u8>, TtsError> {
    encode_wav_inner(anchor, Some(is_valid_custom_voice_id), "custom voice_id")
}

pub fn encode_builtin_anchor_wav(anchor: &VoiceAnchor) -> Result<Vec<u8>, TtsError> {
    encode_wav_inner(
        anchor,
        Some(is_valid_builtin_anchor_id),
        "built-in anchor voice_id",
    )
}

/// Encode a sanitized shareable WAV (strips local `voice_id`, `display_name`, `origin`, and
/// `created_at_ms`; omits `transcript` unless explicitly authorized; preserves PCM zero-transcode).
pub fn encode_shareable_anchor_wav(
    anchor: &VoiceAnchor,
    include_transcript: bool,
) -> Result<Vec<u8>, TtsError> {
    let mut sanitized = anchor.clone();
    sanitized.meta.schema_version = ANCHOR_SCHEMA_VERSION;
    sanitized.meta.voice_id.clear();
    sanitized.meta.display_name = "Bellbird Voice".to_owned();
    sanitized.meta.origin = AnchorOrigin::Unknown;
    sanitized.meta.created_at_ms = 0;
    sanitized.meta.preview_text = default_preview_text_for_lang(&sanitized.meta.language_tag);
    if !include_transcript {
        sanitized.meta.transcript = None;
    }
    encode_wav_inner(&sanitized, None, "shareable")
}

struct ParsedWav<'a> {
    sample_rate: u32,
    pcm_le: &'a [u8],
    bban_body: Option<&'a [u8]>,
}

fn parse_strict_riff(bytes: &[u8]) -> Result<ParsedWav<'_>, TtsError> {
    if bytes.len() > MAX_ANCHOR_WAV_BYTES {
        return Err(TtsError::InvalidModel(
            "anchor WAV exceeds maximum file size".into(),
        ));
    }
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(TtsError::InvalidModel(
            "invalid RIFF WAVE header".into(),
        ));
    }
    let riff_size = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
    let expected_len = riff_size
        .checked_add(8)
        .ok_or_else(|| TtsError::InvalidModel("RIFF size overflow".into()))?;
    if expected_len != bytes.len() {
        return Err(TtsError::InvalidModel(
            "RIFF size does not match file length".into(),
        ));
    }

    let mut cursor = 12usize;
    let mut chunks = 0usize;
    let mut sample_rate: Option<u32> = None;
    let mut pcm_le: Option<&[u8]> = None;
    let mut bban_body: Option<&[u8]> = None;

    while cursor < bytes.len() {
        chunks += 1;
        if chunks > MAX_RIFF_CHUNKS {
            return Err(TtsError::InvalidModel(
                "anchor WAV exceeds maximum RIFF chunk count".into(),
            ));
        }
        let header_end = cursor
            .checked_add(8)
            .filter(|&e| e <= bytes.len())
            .ok_or_else(|| TtsError::InvalidModel("truncated RIFF chunk header".into()))?;
        let id = &bytes[cursor..cursor + 4];
        let chunk_len = u32::from_le_bytes(bytes[cursor + 4..header_end].try_into().unwrap()) as usize;
        let data_end = header_end
            .checked_add(chunk_len)
            .filter(|&e| e <= bytes.len())
            .ok_or_else(|| TtsError::InvalidModel("truncated RIFF chunk payload".into()))?;
        let pad = chunk_len & 1;
        let next = data_end
            .checked_add(pad)
            .filter(|&e| e <= bytes.len())
            .ok_or_else(|| TtsError::InvalidModel("missing odd-byte RIFF chunk pad".into()))?;
        if pad == 1 && bytes[data_end] != 0 {
            return Err(TtsError::InvalidModel(
                "non-zero RIFF chunk padding byte".into(),
            ));
        }
        let body = &bytes[header_end..data_end];

        match id {
            b"fmt " => {
                if sample_rate.is_some() || pcm_le.is_some() {
                    return Err(TtsError::InvalidModel(
                        "duplicate or out-of-order fmt chunk".into(),
                    ));
                }
                if body.len() != 16 {
                    return Err(TtsError::InvalidModel(
                        "unsupported fmt chunk length (expected 16-byte PCM)".into(),
                    ));
                }
                let audio_fmt = u16::from_le_bytes(body[0..2].try_into().unwrap());
                let channels = u16::from_le_bytes(body[2..4].try_into().unwrap());
                let sr = u32::from_le_bytes(body[4..8].try_into().unwrap());
                let byte_rate = u32::from_le_bytes(body[8..12].try_into().unwrap());
                let block_align = u16::from_le_bytes(body[12..14].try_into().unwrap());
                let bits = u16::from_le_bytes(body[14..16].try_into().unwrap());
                if audio_fmt != 1
                    || channels != 1
                    || bits != 16
                    || block_align != 2
                    || byte_rate != sr.saturating_mul(2)
                    || !is_supported_anchor_sample_rate(sr)
                {
                    return Err(TtsError::InvalidModel(
                        "unsupported WAV fmt parameters (requires mono 16-bit PCM at 16/24/44.1/48 kHz)".into(),
                    ));
                }
                sample_rate = Some(sr);
            }
            b"data" => {
                let sr = sample_rate.ok_or_else(|| {
                    TtsError::InvalidModel("data chunk appeared before fmt chunk".into())
                })?;
                if pcm_le.is_some() {
                    return Err(TtsError::InvalidModel("duplicate data chunk".into()));
                }
                if body.is_empty() || (body.len() & 1) != 0 {
                    return Err(TtsError::InvalidModel(
                        "invalid PCM16 data chunk length".into(),
                    ));
                }
                validate_pcm_bounds(sr, body.len() / 2)
                    .map_err(|e| TtsError::InvalidModel(e.to_string()))?;
                pcm_le = Some(body);
            }
            b"bban" => {
                if pcm_le.is_none() || bban_body.is_some() || next != bytes.len() {
                    return Err(TtsError::InvalidModel(
                        "bban chunk must appear once after data at end of WAV".into(),
                    ));
                }
                bban_body = Some(body);
            }
            b"RIFF" => {
                return Err(TtsError::InvalidModel("nested RIFF chunk rejected".into()));
            }
            _ => {}
        }
        cursor = next;
    }

    let sr = sample_rate.ok_or_else(|| TtsError::InvalidModel("missing fmt chunk".into()))?;
    let pcm = pcm_le.ok_or_else(|| TtsError::InvalidModel("missing data chunk".into()))?;
    Ok(ParsedWav {
        sample_rate: sr,
        pcm_le: pcm,
        bban_body,
    })
}

fn pcm_le_to_i16(pcm_le: &[u8]) -> Vec<i16> {
    pcm_le
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&pair| i16::from_le_bytes(pair))
        .collect()
}

fn parse_bban_meta(
    sample_rate: u32,
    pcm_le: &[u8],
    bban: &[u8],
) -> Result<StoredVoiceMeta, TtsError> {
    if bban.len() < 2 {
        return Err(TtsError::InvalidModel("truncated bban header".into()));
    }
    let version = u16::from_le_bytes([bban[0], bban[1]]);
    if version != BBAN_VERSION {
        return Err(TtsError::InvalidModel(format!(
            "unsupported bban version: {version}"
        )));
    }
    if bban.len() <= 8 || bban.len() - 8 > MAX_META_JSON_BYTES {
        return Err(TtsError::InvalidModel("invalid bban payload length".into()));
    }
    let reserved = u16::from_le_bytes([bban[2], bban[3]]);
    if reserved != 0 {
        return Err(TtsError::InvalidModel("non-zero bban reserved field".into()));
    }
    let stored_crc = u32::from_le_bytes(bban[4..8].try_into().unwrap());
    let json_bytes = &bban[8..];
    if bban_payload_crc32(sample_rate, pcm_le, json_bytes) != stored_crc {
        return Err(TtsError::InvalidModel("bban CRC32 mismatch".into()));
    }
    let mut meta: StoredVoiceMeta = serde_json::from_slice(json_bytes)
        .map_err(|e| TtsError::InvalidModel(format!("corrupt bban metadata JSON: {e}")))?;
    if meta.schema_version != ANCHOR_SCHEMA_VERSION {
        return Err(TtsError::InvalidModel(format!(
            "unsupported anchor schema_version: {}",
            meta.schema_version
        )));
    }
    meta.display_name = sanitize_voice_display_name(&meta.display_name)
        .ok_or_else(|| TtsError::InvalidModel("empty display_name in bban".into()))?;
    Ok(meta)
}

fn decode_local_wav(bytes: &[u8], validate_id: fn(&str) -> bool) -> Result<VoiceAnchor, TtsError> {
    let parsed = parse_strict_riff(bytes)?;
    let bban = parsed
        .bban_body
        .ok_or_else(|| TtsError::InvalidModel("missing bban chunk in local anchor WAV".into()))?;
    let meta = parse_bban_meta(parsed.sample_rate, parsed.pcm_le, bban)?;
    if !validate_id(&meta.voice_id) {
        return Err(TtsError::InvalidModel(format!(
            "invalid voice_id inside anchor WAV: {}",
            meta.voice_id
        )));
    }
    Ok(VoiceAnchor {
        meta,
        sample_rate: parsed.sample_rate,
        pcm_i16: pcm_le_to_i16(parsed.pcm_le),
    })
}

pub fn decode_anchor_wav(bytes: &[u8]) -> Result<VoiceAnchor, TtsError> {
    decode_local_wav(bytes, is_valid_custom_voice_id)
}

pub fn decode_builtin_anchor_wav(bytes: &[u8]) -> Result<VoiceAnchor, TtsError> {
    decode_local_wav(bytes, is_valid_builtin_anchor_id)
}

/// Decode an untrusted external WAV (strict RIFF/PCM fail-fast).
/// If `bban` is absent, version-mismatched, or CRC-mismatched (e.g. edited externally), returns
/// `meta = None` while preserving the verified PCM. When `bban` is valid, clears `confirmed = false`,
/// clears `voice_id`, and forces `origin = AnchorOrigin::Imported`.
pub fn decode_external_anchor_wav(
    bytes: &[u8],
) -> Result<(u32, Vec<i16>, Option<StoredVoiceMeta>), TtsError> {
    let parsed = parse_strict_riff(bytes)?;
    let pcm_i16 = pcm_le_to_i16(parsed.pcm_le);
    let meta = match parsed.bban_body {
        None => None,
        Some(bban) => match parse_bban_meta(parsed.sample_rate, parsed.pcm_le, bban) {
            Ok(mut m) => {
                m.voice_id.clear();
                m.origin = AnchorOrigin::Imported;
                m.created_at_ms = 0;
                if let Some(ref mut t) = m.transcript {
                    t.confirmed = false;
                }
                Some(m)
            }
            Err(_) => None,
        },
    };
    Ok((parsed.sample_rate, pcm_i16, meta))
}

fn check_not_symlink_dir(dir: &Path, label: &str) -> Result<bool, TtsError> {
    match fs::symlink_metadata(dir) {
        Ok(meta) if !meta.file_type().is_symlink() && meta.is_dir() => Ok(true),
        Ok(_) => Err(TtsError::Internal(format!(
            "{label} is a symlink or non-directory"
        ))),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(TtsError::Internal(format!("stat {label} failed: {e}"))),
    }
}

fn voice_file_path(dir: &Path, voice_id: &str) -> Result<PathBuf, TtsError> {
    if !is_valid_custom_voice_id(voice_id) {
        return Err(TtsError::InvalidArgument(format!(
            "invalid custom voice_id: {voice_id}"
        )));
    }
    Ok(dir.join(format!("{voice_id}.{ANCHOR_WAV_EXTENSION}")))
}

fn builtin_anchor_file_path(voices_dir: &Path, voice_id: &str) -> Result<PathBuf, TtsError> {
    if !is_valid_builtin_anchor_id(voice_id) {
        return Err(TtsError::InvalidArgument(format!(
            "invalid built-in anchor voice_id: {voice_id}"
        )));
    }
    Ok(builtin_anchors_dir(voices_dir).join(format!("{voice_id}.{ANCHOR_WAV_EXTENSION}")))
}

fn write_bytes_atomic(dir: &Path, stem: &str, dest: &Path, bytes: &[u8]) -> Result<PathBuf, TtsError> {
    if let Ok(meta) = fs::symlink_metadata(dest) {
        if meta.file_type().is_symlink() || !meta.is_file() {
            return Err(TtsError::Internal(
                "refusing to overwrite non-regular or symlink anchor path".into(),
            ));
        }
    }
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = dir.join(format!("{stem}.{ANCHOR_WAV_EXTENSION}.tmp.{}.{seq}", std::process::id()));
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
        return Err(TtsError::Internal(format!("write anchor WAV temp failed: {e}")));
    }
    if let Err(e) = fs::rename(&tmp, dest) {
        let _ = fs::remove_file(&tmp);
        return Err(TtsError::Internal(format!("rename anchor WAV failed: {e}")));
    }
    Ok(dest.to_path_buf())
}

pub fn read_anchor_wav_bounded(path: &Path) -> Result<Vec<u8>, TtsError> {
    let meta = fs::symlink_metadata(path)
        .map_err(|e| TtsError::Internal(format!("stat anchor WAV failed: {e}")))?;
    if meta.file_type().is_symlink() || !meta.is_file() {
        return Err(TtsError::InvalidModel(
            "anchor WAV path is a symlink or non-regular file".into(),
        ));
    }
    let file = fs::File::open(path)
        .map_err(|e| TtsError::Internal(format!("open anchor WAV failed: {e}")))?;
    let mut buf = Vec::new();
    file.take((MAX_ANCHOR_WAV_BYTES + 1) as u64)
        .read_to_end(&mut buf)
        .map_err(|e| TtsError::Internal(format!("read anchor WAV failed: {e}")))?;
    if buf.len() > MAX_ANCHOR_WAV_BYTES {
        return Err(TtsError::InvalidModel(
            "anchor WAV exceeds maximum allowed file size".into(),
        ));
    }
    Ok(buf)
}

pub fn save_anchor_wav_atomic(dir: &Path, anchor: &VoiceAnchor) -> Result<PathBuf, TtsError> {
    check_not_symlink_dir(dir, "voices_dir")?;
    fs::create_dir_all(dir)
        .map_err(|e| TtsError::Internal(format!("create voices dir failed: {e}")))?;
    let bytes = encode_anchor_wav(anchor)?;
    let dest = voice_file_path(dir, &anchor.meta.voice_id)?;
    write_bytes_atomic(dir, &anchor.meta.voice_id, &dest, &bytes)
}

pub fn load_custom_anchor_wav(dir: &Path, voice_id: &str) -> Result<VoiceAnchor, TtsError> {
    check_not_symlink_dir(dir, "voices_dir")?;
    let path = voice_file_path(dir, voice_id)?;
    let bytes = read_anchor_wav_bounded(&path)?;
    let anchor = decode_anchor_wav(&bytes)?;
    if anchor.meta.voice_id != voice_id {
        return Err(TtsError::InvalidModel(
            "anchor WAV voice_id does not match filename".into(),
        ));
    }
    Ok(anchor)
}

/// Scan `dir` for valid custom anchor WAVs, returning `(meta, content_digest)` without keeping PCM in RAM.
pub fn load_all_custom_anchor_metas(dir: &Path) -> Vec<(StoredVoiceMeta, [u8; 16])> {
    if !matches!(check_not_symlink_dir(dir, "voices_dir"), Ok(true)) {
        return Vec::new();
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|s| s.to_str()) != Some(ANCHOR_WAV_EXTENSION) {
            continue;
        }
        let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("");
        if !is_valid_custom_voice_id(stem) {
            continue;
        }
        let Ok(bytes) = read_anchor_wav_bounded(&path) else {
            continue;
        };
        let Ok(anchor) = decode_anchor_wav(&bytes) else {
            continue;
        };
        if anchor.meta.voice_id != stem {
            continue;
        }
        let digest = anchor.content_digest();
        out.push((anchor.meta, digest));
    }
    out.sort_by_key(|(m, _)| (m.created_at_ms, m.voice_id.clone()));
    out.truncate(MAX_CUSTOM_VOICES);
    out
}

pub fn delete_anchor_wav(dir: &Path, voice_id: &str) -> Result<bool, TtsError> {
    let path = voice_file_path(dir, voice_id)?;
    if !check_not_symlink_dir(dir, "voices_dir")? {
        return Ok(false);
    }
    match fs::symlink_metadata(&path) {
        Ok(meta) if meta.file_type().is_symlink() => {
            return Err(TtsError::InvalidArgument(
                "refusing to delete symlink anchor WAV".into(),
            ));
        }
        Ok(_) => {}
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(false),
        Err(e) => return Err(TtsError::Internal(format!("stat anchor WAV failed: {e}"))),
    }
    match fs::remove_file(&path) {
        Ok(()) => Ok(true),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(TtsError::Internal(format!("delete anchor WAV failed: {e}"))),
    }
}

pub fn load_builtin_anchor_wav(
    voices_dir: &Path,
    voice_id: &str,
) -> Result<Option<VoiceAnchor>, TtsError> {
    if !is_valid_builtin_anchor_id(voice_id) {
        return Err(TtsError::InvalidArgument(format!(
            "invalid built-in anchor voice_id: {voice_id}"
        )));
    }
    if !matches!(check_not_symlink_dir(voices_dir, "voices_dir"), Ok(true)) {
        return Ok(None);
    }
    let file_name = format!("{voice_id}.{ANCHOR_WAV_EXTENSION}");
    // Bundled pack seeds (`bundled_anchors/`) take priority over local cold-generated anchors (`anchors/`).
    for (dir, label) in [
        (bundled_anchors_dir(voices_dir), "bundled_anchors_dir"),
        (builtin_anchors_dir(voices_dir), "anchors_dir"),
    ] {
        if !matches!(check_not_symlink_dir(&dir, label), Ok(true)) {
            continue;
        }
        let path = dir.join(&file_name);
        match fs::symlink_metadata(&path) {
            Ok(meta) if !meta.file_type().is_symlink() && meta.is_file() => {}
            _ => continue,
        }
        let Ok(bytes) = read_anchor_wav_bounded(&path) else {
            continue;
        };
        if let Ok(anchor) = decode_builtin_anchor_wav(&bytes) {
            if anchor.meta.voice_id == voice_id {
                return Ok(Some(anchor));
            }
        }
    }
    Ok(None)
}

pub fn save_builtin_anchor_wav_atomic(
    voices_dir: &Path,
    anchor: &VoiceAnchor,
) -> Result<(), TtsError> {
    let bytes = encode_builtin_anchor_wav(anchor)?;
    let dest = builtin_anchor_file_path(voices_dir, &anchor.meta.voice_id)?;
    check_not_symlink_dir(voices_dir, "voices_dir")?;
    let anchors_dir = builtin_anchors_dir(voices_dir);
    check_not_symlink_dir(&anchors_dir, "anchors_dir")?;
    fs::create_dir_all(&anchors_dir)
        .map_err(|e| TtsError::Internal(format!("create built-in anchors dir failed: {e}")))?;
    write_bytes_atomic(&anchors_dir, &anchor.meta.voice_id, &dest, &bytes)?;
    Ok(())
}

pub fn clear_builtin_anchor_wav(voices_dir: &Path, voice_id: &str) -> Result<bool, TtsError> {
    let path = builtin_anchor_file_path(voices_dir, voice_id)?;
    if !check_not_symlink_dir(voices_dir, "voices_dir")? {
        return Ok(false);
    }
    let anchors_dir = builtin_anchors_dir(voices_dir);
    if !check_not_symlink_dir(&anchors_dir, "anchors_dir")? {
        return Ok(false);
    }
    match fs::symlink_metadata(&path) {
        Ok(meta) if !meta.file_type().is_symlink() && meta.is_file() => {}
        Ok(_) => {
            return Err(TtsError::Internal(
                "refusing to delete symlink or non-regular built-in anchor path".into(),
            ));
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(false),
        Err(e) => return Err(TtsError::Internal(format!("stat built-in anchor failed: {e}"))),
    }
    match fs::remove_file(&path) {
        Ok(()) => Ok(true),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(TtsError::Internal(format!(
            "delete built-in anchor failed: {e}"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_anchor(sr: u32, voice_id: &str, display_name: &str) -> VoiceAnchor {
        let pcm: Vec<i16> = (0..(sr as usize))
            .map(|i| ((i as f32 * 0.05).sin() * 12000.0) as i16)
            .collect();
        VoiceAnchor {
            meta: StoredVoiceMeta {
                schema_version: ANCHOR_SCHEMA_VERSION,
                origin: AnchorOrigin::Cloned,
                voice_id: voice_id.into(),
                display_name: display_name.into(),
                language_tag: "zh-CN".into(),
                preview_text: DEFAULT_CUSTOM_PREVIEW_TEXT.into(),
                created_at_ms: 1_700_000_000_000,
                transcript: Some(AnchorTranscript {
                    text: "测试逐字稿".into(),
                    language_tag: "zh-CN".into(),
                    confirmed: true,
                }),
            },
            sample_rate: sr,
            pcm_i16: pcm,
        }
    }

    #[test]
    fn anchor_origin_discriminants_match_observation_abi() {
        assert_eq!(AnchorOrigin::None as u8, 0);
        assert_eq!(AnchorOrigin::Bundled as u8, 1);
        assert_eq!(AnchorOrigin::ColdGen as u8, 2);
        assert_eq!(AnchorOrigin::Cloned as u8, 3);
        assert_eq!(AnchorOrigin::Designed as u8, 4);
        assert_eq!(AnchorOrigin::Unknown as u8, 5);
        assert_eq!(AnchorOrigin::Imported as u8, 6);
    }

    #[test]
    fn wav_roundtrip_all_sample_rates_even_and_odd_json() {
        for sr in SUPPORTED_ANCHOR_SAMPLE_RATES {
            for name in ["偶数名", "奇数名A"] {
                let anchor = sample_anchor(sr, "custom_test_01", name);
                let bytes = encode_anchor_wav(&anchor).expect("encode ok");
                assert_eq!(&bytes[0..4], b"RIFF");
                assert_eq!(&bytes[8..12], b"WAVE");
                assert_eq!(
                    u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize + 8,
                    bytes.len()
                );
                let decoded = decode_anchor_wav(&bytes).expect("decode ok");
                assert_eq!(decoded, anchor);
            }
        }
    }

    #[test]
    fn strict_riff_and_version_guards_fail_fast() {
        let anchor = sample_anchor(16_000, "custom_test_02", "测试");
        let bytes = encode_anchor_wav(&anchor).expect("encode ok");

        // Truncated & trailing junk
        assert!(decode_anchor_wav(&bytes[..bytes.len() - 1]).is_err());
        let mut junk = bytes.clone();
        junk.push(0);
        assert!(decode_anchor_wav(&junk).is_err());

        // Corrupt PCM byte -> CRC fails locally, external degrades to audio-only
        let mut flipped = bytes.clone();
        flipped[44] ^= 0x01;
        assert!(decode_anchor_wav(&flipped).is_err());
        let (sr, pcm, meta) = decode_external_anchor_wav(&flipped).expect("external fallback");
        assert_eq!(sr, 16_000);
        assert_eq!(pcm.len(), 16_000);
        assert!(meta.is_none());

        // Unknown bban_version -> local fails, external degrades to audio-only
        let bban_pos = 44 + 16_000 * 2;
        let mut future_ver = bytes.clone();
        future_ver[bban_pos + 8..bban_pos + 10].copy_from_slice(&2u16.to_le_bytes());
        assert!(decode_anchor_wav(&future_ver).is_err());
        let (_, _, meta) = decode_external_anchor_wav(&future_ver).expect("external fallback");
        assert!(meta.is_none());

        // External import forces confirmed = false and clears voice_id
        let (_, _, ext_meta) = decode_external_anchor_wav(&bytes).expect("external ok");
        let ext_meta = ext_meta.expect("valid bban parsed");
        assert!(ext_meta.voice_id.is_empty());
        assert_eq!(ext_meta.origin, AnchorOrigin::Imported);
        assert!(!ext_meta.transcript.unwrap().confirmed);

        // 16 kHz > 10s (160_001 samples) must fail even though < 960_000 B
        let mut over_10s = anchor.clone();
        over_10s.pcm_i16 = vec![100i16; 160_001];
        assert!(encode_anchor_wav(&over_10s).is_err());
    }

    #[test]
    fn digest_excludes_display_name_and_shareable_export_strips_identity() {
        let mut a = sample_anchor(48_000, "custom_alpha_01", "角色甲");
        let d1 = a.digest_hex();
        assert_eq!(d1.len(), 32);
        a.meta.display_name = "角色乙".into();
        a.meta.voice_id = "custom_beta_02".into();
        assert_eq!(a.digest_hex(), d1);
        a.meta.transcript.as_mut().unwrap().confirmed = false;
        assert_ne!(a.digest_hex(), d1);

        let shared = encode_shareable_anchor_wav(&a, false).expect("shareable encode");
        let (sr, pcm, meta) = decode_external_anchor_wav(&shared).expect("external decode");
        assert_eq!(sr, 48_000);
        assert_eq!(pcm, a.pcm_i16);
        let meta = meta.expect("meta present");
        assert!(meta.voice_id.is_empty());
        assert_eq!(meta.display_name, "Bellbird Voice");
        assert!(meta.transcript.is_none());
    }

    #[test]
    fn disk_store_roundtrip_and_builtin_isolation() {
        let dir = std::env::temp_dir().join(format!(
            "bellbird_anchor_wav_test_{}_{}",
            std::process::id(),
            now_epoch_ms()
        ));
        let _ = fs::remove_dir_all(&dir);

        let custom = sample_anchor(24_000, "custom_disk_01", "磁盘测试");
        save_anchor_wav_atomic(&dir, &custom).expect("save custom");
        let metas = load_all_custom_anchor_metas(&dir);
        assert_eq!(metas.len(), 1);
        assert_eq!(metas[0].0.voice_id, "custom_disk_01");
        assert_eq!(metas[0].1, custom.content_digest());
        assert_eq!(load_custom_anchor_wav(&dir, "custom_disk_01").unwrap(), custom);

        let mut builtin = sample_anchor(48_000, "voxcpm_default", "默认音色");
        builtin.meta.origin = AnchorOrigin::ColdGen;
        save_builtin_anchor_wav_atomic(&dir, &builtin).expect("save local cold-gen builtin");
        assert_eq!(
            load_builtin_anchor_wav(&dir, "voxcpm_default").unwrap(),
            Some(builtin.clone())
        );

        // Bundled seed in `bundled_anchors/` takes priority over same-name local `anchors/`,
        // and removing the bundled seed cleanly restores the local ColdGen anchor.
        let mut bundled = sample_anchor(48_000, "voxcpm_default", "官方母带");
        bundled.meta.origin = AnchorOrigin::Bundled;
        bundled.pcm_i16[0] = 12345;
        let bundled_dir = bundled_anchors_dir(&dir);
        fs::create_dir_all(&bundled_dir).unwrap();
        let bundled_path = bundled_dir.join("voxcpm_default.wav");
        fs::write(&bundled_path, encode_builtin_anchor_wav(&bundled).unwrap()).unwrap();
        assert_eq!(
            load_builtin_anchor_wav(&dir, "voxcpm_default").unwrap(),
            Some(bundled)
        );
        fs::remove_file(&bundled_path).unwrap();
        assert_eq!(
            load_builtin_anchor_wav(&dir, "voxcpm_default").unwrap(),
            Some(builtin)
        );

        assert_eq!(load_all_custom_anchor_metas(&dir).len(), 1);
        assert!(clear_builtin_anchor_wav(&dir, "voxcpm_default").unwrap());
        assert!(delete_anchor_wav(&dir, "custom_disk_01").unwrap());
        assert!(load_all_custom_anchor_metas(&dir).is_empty());

        // Symlink voices_dir must never follow and delete files outside the sandbox.
        #[cfg(unix)]
        {
            let outside = dir.join("outside");
            fs::create_dir_all(&outside).unwrap();
            let victim = outside.join("custom_victim_01.wav");
            fs::write(&victim, b"do-not-delete").unwrap();
            let sym_dir = dir.join("sym_voices");
            std::os::unix::fs::symlink(&outside, &sym_dir).unwrap();
            assert!(delete_anchor_wav(&sym_dir, "custom_victim_01").is_err());
            assert!(victim.exists());
        }

        let _ = fs::remove_dir_all(&dir);
    }
}
