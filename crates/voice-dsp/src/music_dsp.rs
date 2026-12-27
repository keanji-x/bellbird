//! Pure-Rust 48 kHz stereo PCM16 LE music DSP, WAV codec, atomic writer, and health meter.
//!
//! Zero `unsafe` and zero external dependencies beyond `std`. Mirrors the core numerical
//! semantics of Android `MusicAudioDsp.kt` and `PcmHealth.kt` so Swift (`AppleAudioHost`)
//! and Rust (`bellbird_music_render_to_wav`) share one drift-free implementation.

use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io::{Seek, SeekFrom, Write};
use std::mem::MaybeUninit;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

pub const MUSIC_SAMPLE_RATE: u32 = 48_000;
pub const MUSIC_CHANNELS: u16 = 2;
pub const MUSIC_FRAME_BYTES: usize = 4;
pub const WAV_HEADER_BYTES: usize = 44;

/// 1.5 s gentle equal-power blend for same-station instrumental transitions.
pub const HARMONIC_SOFT_BLEND_FRAMES: usize = (MUSIC_SAMPLE_RATE as usize * 3) / 2;
/// 1.2 s gentle cosine tail fade-out for album-style track endings.
pub const ALBUM_TAIL_FADE_FRAMES: usize = (MUSIC_SAMPLE_RATE as usize * 6) / 5;
/// 0.6 s silent breathing gap between distinct radio tracks.
pub const ALBUM_GAP_FRAMES: usize = (MUSIC_SAMPLE_RATE as usize * 3) / 5;
/// 0.15 s gentle cosine head fade-in for incoming radio tracks.
pub const ALBUM_HEAD_FADE_FRAMES: usize = (MUSIC_SAMPLE_RATE as usize * 3) / 20;
/// 0.25 s crisp short crossfade for manual skip actions.
pub const MANUAL_SKIP_FADE_FRAMES: usize = MUSIC_SAMPLE_RATE as usize / 4;

const RIFF_FIXED_OVERHEAD_BYTES: u32 = 36;
const SILENCE_RMS_DB: f64 = -120.0;
const SILENCE_PEAK_THRESHOLD: u32 = 32;
const SILENCE_RMS_DB_THRESHOLD: f64 = -60.0;
const HARD_JUMP_DELTA_THRESHOLD: u32 = 16_384;
const CLIP_RATIO_THRESHOLD: f64 = 0.05;
const FULL_SCALE_SQ: f64 = 1_073_741_824.0; // 32768.0 * 32768.0
const MAX_TEMP_CREATE_ATTEMPTS: u32 = 64;

static TEMP_FILE_SEQ: AtomicU64 = AtomicU64::new(0);

/// Errors returned by [`music_dsp`](self) validation, WAV codec, or atomic file operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MusicDspError {
    InvalidArgument(String),
    Io(String),
}

impl fmt::Display for MusicDspError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidArgument(msg) => write!(f, "invalid argument: {msg}"),
            Self::Io(msg) => write!(f, "io error: {msg}"),
        }
    }
}

impl std::error::Error for MusicDspError {}

/// Parsed metadata from a 48 kHz (or arbitrary valid sample-rate) stereo PCM16 LE WAV header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StereoWavInfo {
    pub sample_rate: u32,
    pub channels: u16,
    pub bits_per_sample: u16,
    pub data_offset: usize,
    pub data_bytes: u32,
}

/// Summary health metrics for a stereo PCM16 LE stream or buffer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StereoPcmHealth {
    pub frame_count: u64,
    pub peak_abs: u32,
    pub clip_count: u64,
    pub hard_jump_count: u64,
    pub rms_db: f64,
    pub is_silent: bool,
    pub is_clipped: bool,
    pub is_healthy: bool,
}

impl Default for StereoPcmHealth {
    fn default() -> Self {
        Self {
            frame_count: 0,
            peak_abs: 0,
            clip_count: 0,
            hard_jump_count: 0,
            rms_db: SILENCE_RMS_DB,
            is_silent: true,
            is_clipped: false,
            is_healthy: false,
        }
    }
}

/// O(1)-memory streaming health meter for interleaved stereo PCM16 LE frames.
#[derive(Debug, Clone, Default)]
pub struct StereoPcmHealthMeter {
    frame_count: u64,
    energy_sum_sq: u128,
    peak_abs: u32,
    clip_count: u64,
    hard_jump_count: u64,
    prev_left: i32,
    prev_right: i32,
    has_prev: bool,
}

impl StereoPcmHealthMeter {
    pub fn new() -> Self {
        Self::default()
    }

    /// Feed interleaved stereo PCM16 LE bytes (processes complete 4-byte frames only).
    pub fn push(&mut self, pcm: &[u8]) {
        for frame in pcm.as_chunks::<MUSIC_FRAME_BYTES>().0 {
            let left = i32::from(i16::from_le_bytes([frame[0], frame[1]]));
            let right = i32::from(i16::from_le_bytes([frame[2], frame[3]]));

            self.peak_abs = self
                .peak_abs
                .max(left.unsigned_abs())
                .max(right.unsigned_abs());

            if left.unsigned_abs() >= u32::from(i16::MAX as u16) {
                self.clip_count = self.clip_count.saturating_add(1);
            }
            if right.unsigned_abs() >= u32::from(i16::MAX as u16) {
                self.clip_count = self.clip_count.saturating_add(1);
            }

            if self.has_prev {
                if left.wrapping_sub(self.prev_left).unsigned_abs() >= HARD_JUMP_DELTA_THRESHOLD {
                    self.hard_jump_count = self.hard_jump_count.saturating_add(1);
                }
                if right.wrapping_sub(self.prev_right).unsigned_abs() >= HARD_JUMP_DELTA_THRESHOLD {
                    self.hard_jump_count = self.hard_jump_count.saturating_add(1);
                }
            } else {
                self.has_prev = true;
            }

            self.prev_left = left;
            self.prev_right = right;
            let l_sq = (i64::from(left) * i64::from(left)) as u128;
            let r_sq = (i64::from(right) * i64::from(right)) as u128;
            self.energy_sum_sq = self.energy_sum_sq.saturating_add(l_sq + r_sq);
            self.frame_count = self.frame_count.saturating_add(1);
        }
    }

    pub fn frame_count(&self) -> u64 {
        self.frame_count
    }

    /// Compute the current health snapshot without resetting the meter.
    pub fn finish(&self) -> StereoPcmHealth {
        if self.frame_count == 0 {
            return StereoPcmHealth::default();
        }
        let total_samples = self.frame_count.saturating_mul(u64::from(MUSIC_CHANNELS));
        let rms_db = if self.energy_sum_sq == 0 || total_samples == 0 {
            SILENCE_RMS_DB
        } else {
            let mean_norm = (self.energy_sum_sq as f64) / (total_samples as f64) / FULL_SCALE_SQ;
            if mean_norm <= 0.0 || !mean_norm.is_finite() {
                SILENCE_RMS_DB
            } else {
                (10.0 * mean_norm.log10()).max(SILENCE_RMS_DB)
            }
        };
        let is_silent = self.peak_abs < SILENCE_PEAK_THRESHOLD || rms_db < SILENCE_RMS_DB_THRESHOLD;
        let is_clipped = (self.clip_count as f64) > (total_samples as f64) * CLIP_RATIO_THRESHOLD;
        let is_healthy = !is_silent && !is_clipped && rms_db.is_finite();
        StereoPcmHealth {
            frame_count: self.frame_count,
            peak_abs: self.peak_abs,
            clip_count: self.clip_count,
            hard_jump_count: self.hard_jump_count,
            rms_db,
            is_silent,
            is_clipped,
            is_healthy,
        }
    }
}

/// Evaluate health metrics for a complete stereo PCM16 LE buffer.
pub fn check_stereo_pcm16_health(pcm: &[u8]) -> StereoPcmHealth {
    let mut meter = StereoPcmHealthMeter::new();
    meter.push(pcm);
    meter.finish()
}

/// Return `true` if any sample in `samples` is `NaN` or infinite.
pub fn has_non_finite_f32(samples: &[f32]) -> bool {
    samples.iter().any(|s| !s.is_finite())
}

#[inline]
fn read_i16_le(buf: &[u8], off: usize) -> i16 {
    i16::from_le_bytes([buf[off], buf[off + 1]])
}

#[inline]
fn write_i16_le(buf: &mut [u8], off: usize, value: i16) {
    let bytes = value.to_le_bytes();
    buf[off] = bytes[0];
    buf[off + 1] = bytes[1];
}

#[inline]
fn clamp_round_i16(value: f64) -> i16 {
    if !value.is_finite() {
        return 0;
    }
    value
        .round()
        .clamp(f64::from(i16::MIN), f64::from(i16::MAX)) as i16
}

fn equal_power_crossfade_stereo_pcm16_with(
    tail_a: &[u8],
    head_b: &[u8],
    max_frames: usize,
    out_len: usize,
    mut write_sample: impl FnMut(usize, [u8; 2]),
) -> Result<usize, MusicDspError> {
    let frames_a = tail_a.len() / MUSIC_FRAME_BYTES;
    let frames_b = head_b.len() / MUSIC_FRAME_BYTES;
    let frames = frames_a.min(frames_b).min(max_frames);
    if frames == 0 {
        return Ok(0);
    }
    let out_bytes = frames
        .checked_mul(MUSIC_FRAME_BYTES)
        .ok_or_else(|| MusicDspError::InvalidArgument("crossfade output size overflow".into()))?;
    if out_len < out_bytes {
        return Err(MusicDspError::InvalidArgument(format!(
            "output buffer too small: need {out_bytes} bytes, got {out_len}"
        )));
    }
    let start_a = (frames_a - frames) * MUSIC_FRAME_BYTES;
    let denom = if frames > 1 { (frames - 1) as f64 } else { 1.0 };
    for i in 0..frames {
        let t = if frames > 1 { i as f64 / denom } else { 0.5 };
        let angle = t * std::f64::consts::FRAC_PI_2;
        let gain_a = angle.cos();
        let gain_b = angle.sin();
        let frame_off = i * MUSIC_FRAME_BYTES;
        for ch in 0..usize::from(MUSIC_CHANNELS) {
            let off = frame_off + ch * 2;
            let s_a = f64::from(read_i16_le(tail_a, start_a + off));
            let s_b = f64::from(read_i16_le(head_b, off));
            write_sample(off, clamp_round_i16(s_a * gain_a + s_b * gain_b).to_le_bytes());
        }
    }
    Ok(out_bytes)
}

/// Blend the tail of `tail_a` with the head of `head_b` using quarter-wave equal-power
/// `cos/sin` curves into a potentially uninitialized output buffer. Returns the number of
/// initialized output bytes written (4-byte aligned).
pub fn equal_power_crossfade_stereo_pcm16_into_uninit(
    tail_a: &[u8],
    head_b: &[u8],
    max_frames: usize,
    out: &mut [MaybeUninit<u8>],
) -> Result<usize, MusicDspError> {
    equal_power_crossfade_stereo_pcm16_with(tail_a, head_b, max_frames, out.len(), |off, bytes| {
        out[off].write(bytes[0]);
        out[off + 1].write(bytes[1]);
    })
}

/// Blend the tail of `tail_a` with the head of `head_b` using quarter-wave equal-power
/// `cos/sin` curves into `out`. Returns the number of output bytes written (4-byte aligned).
pub fn equal_power_crossfade_stereo_pcm16_into(
    tail_a: &[u8],
    head_b: &[u8],
    max_frames: usize,
    out: &mut [u8],
) -> Result<usize, MusicDspError> {
    equal_power_crossfade_stereo_pcm16_with(tail_a, head_b, max_frames, out.len(), |off, bytes| {
        out[off] = bytes[0];
        out[off + 1] = bytes[1];
    })
}

/// Convenience wrapper returning a newly allocated equal-power crossfaded stereo PCM16 LE buffer.
pub fn equal_power_crossfade_stereo_pcm16(
    tail_a: &[u8],
    head_b: &[u8],
    max_frames: usize,
) -> Vec<u8> {
    let frames = (tail_a.len() / MUSIC_FRAME_BYTES)
        .min(head_b.len() / MUSIC_FRAME_BYTES)
        .min(max_frames);
    let mut out = vec![0u8; frames.saturating_mul(MUSIC_FRAME_BYTES)];
    let written = equal_power_crossfade_stereo_pcm16_into(tail_a, head_b, max_frames, &mut out)
        .unwrap_or(0);
    out.truncate(written);
    out
}

/// Apply a continuous quarter-wave sine fade-in (`0.0 -> 1.0`) in place starting at global frame
/// `start_frame` out of `total_fade_frames`. Returns the number of frames modified.
pub fn apply_cosine_fade_in_stereo_pcm16_in_place(
    pcm: &mut [u8],
    start_frame: usize,
    total_fade_frames: usize,
) -> usize {
    let total_frames = pcm.len() / MUSIC_FRAME_BYTES;
    if total_frames == 0 || total_fade_frames == 0 || start_frame >= total_fade_frames {
        return 0;
    }
    let denom = if total_fade_frames > 1 {
        (total_fade_frames - 1) as f64
    } else {
        1.0
    };
    let mut applied = 0usize;
    for i in 0..total_frames {
        let Some(global_frame) = start_frame.checked_add(i) else {
            break;
        };
        if global_frame >= total_fade_frames {
            break;
        }
        let t = if total_fade_frames > 1 {
            global_frame as f64 / denom
        } else {
            0.0
        };
        let gain = (t * std::f64::consts::FRAC_PI_2).sin();
        let frame_off = i * MUSIC_FRAME_BYTES;
        for ch in 0..usize::from(MUSIC_CHANNELS) {
            let off = frame_off + ch * 2;
            let sample = f64::from(read_i16_le(pcm, off));
            write_i16_le(pcm, off, clamp_round_i16(sample * gain));
        }
        applied += 1;
    }
    applied
}

/// Apply a quarter-wave cosine fade-out (`1.0 -> 0.0`) in place over the last `fade_frames`
/// frames (clamped to buffer length). Returns the number of frames modified.
pub fn apply_cosine_fade_out_stereo_pcm16_in_place(
    pcm: &mut [u8],
    fade_frames: usize,
) -> usize {
    let total_frames = pcm.len() / MUSIC_FRAME_BYTES;
    let actual_fade = fade_frames.min(total_frames);
    if actual_fade == 0 {
        return 0;
    }
    let start_frame = total_frames - actual_fade;
    let denom = if actual_fade > 1 {
        (actual_fade - 1) as f64
    } else {
        1.0
    };
    for i in 0..actual_fade {
        let t = if actual_fade > 1 {
            i as f64 / denom
        } else {
            1.0
        };
        let gain = (t * std::f64::consts::FRAC_PI_2).cos();
        let frame_off = (start_frame + i) * MUSIC_FRAME_BYTES;
        for ch in 0..usize::from(MUSIC_CHANNELS) {
            let off = frame_off + ch * 2;
            let sample = f64::from(read_i16_le(pcm, off));
            write_i16_le(pcm, off, clamp_round_i16(sample * gain));
        }
    }
    actual_fade
}

/// Encode a canonical 44-byte RIFF/WAVE header for stereo PCM16 LE audio.
pub fn encode_stereo_wav_header(
    data_bytes: usize,
    sample_rate: u32,
) -> Result<[u8; WAV_HEADER_BYTES], MusicDspError> {
    if sample_rate == 0 {
        return Err(MusicDspError::InvalidArgument(
            "sample_rate must be > 0".into(),
        ));
    }
    let byte_rate = u64::from(sample_rate) * (MUSIC_FRAME_BYTES as u64);
    if byte_rate > u64::from(u32::MAX) {
        return Err(MusicDspError::InvalidArgument(
            "byte_rate exceeds u32::MAX".into(),
        ));
    }
    if !data_bytes.is_multiple_of(MUSIC_FRAME_BYTES) {
        return Err(MusicDspError::InvalidArgument(
            "data_bytes must be 4-byte frame aligned".into(),
        ));
    }
    let max_data = (u32::MAX - RIFF_FIXED_OVERHEAD_BYTES) as usize;
    if data_bytes > max_data {
        return Err(MusicDspError::InvalidArgument(
            "WAV payload exceeds 32-bit RIFF limit".into(),
        ));
    }
    let data_u32 = data_bytes as u32;
    let riff_size = RIFF_FIXED_OVERHEAD_BYTES + data_u32;

    let mut hdr = [0u8; WAV_HEADER_BYTES];
    hdr[0..4].copy_from_slice(b"RIFF");
    hdr[4..8].copy_from_slice(&riff_size.to_le_bytes());
    hdr[8..16].copy_from_slice(b"WAVEfmt ");
    hdr[16..20].copy_from_slice(&16u32.to_le_bytes());
    hdr[20..22].copy_from_slice(&1u16.to_le_bytes()); // PCM
    hdr[22..24].copy_from_slice(&MUSIC_CHANNELS.to_le_bytes());
    hdr[24..28].copy_from_slice(&sample_rate.to_le_bytes());
    hdr[28..32].copy_from_slice(&(byte_rate as u32).to_le_bytes());
    hdr[32..34].copy_from_slice(&(MUSIC_FRAME_BYTES as u16).to_le_bytes());
    hdr[34..36].copy_from_slice(&16u16.to_le_bytes());
    hdr[36..40].copy_from_slice(b"data");
    hdr[40..44].copy_from_slice(&data_u32.to_le_bytes());
    Ok(hdr)
}

/// Parse and strictly validate a canonical 44-byte stereo PCM16 LE RIFF/WAVE header and its
/// `data` chunk bounds against `wav.len()`.
pub fn parse_stereo_wav_header(wav: &[u8]) -> Result<StereoWavInfo, MusicDspError> {
    if wav.len() < WAV_HEADER_BYTES {
        return Err(MusicDspError::InvalidArgument(
            "WAV buffer shorter than 44-byte header".into(),
        ));
    }
    if &wav[0..4] != b"RIFF" || &wav[8..12] != b"WAVE" {
        return Err(MusicDspError::InvalidArgument(
            "invalid RIFF/WAVE magic".into(),
        ));
    }
    let riff_size = u32::from_le_bytes([wav[4], wav[5], wav[6], wav[7]]);
    if &wav[12..16] != b"fmt " {
        return Err(MusicDspError::InvalidArgument(
            "expected 'fmt ' chunk at offset 12".into(),
        ));
    }
    let fmt_size = u32::from_le_bytes([wav[16], wav[17], wav[18], wav[19]]);
    let audio_format = u16::from_le_bytes([wav[20], wav[21]]);
    let channels = u16::from_le_bytes([wav[22], wav[23]]);
    let sample_rate = u32::from_le_bytes([wav[24], wav[25], wav[26], wav[27]]);
    let byte_rate = u32::from_le_bytes([wav[28], wav[29], wav[30], wav[31]]);
    let block_align = u16::from_le_bytes([wav[32], wav[33]]);
    let bits_per_sample = u16::from_le_bytes([wav[34], wav[35]]);
    if fmt_size != 16
        || audio_format != 1
        || channels != MUSIC_CHANNELS
        || bits_per_sample != 16
        || block_align as usize != MUSIC_FRAME_BYTES
        || sample_rate == 0
    {
        return Err(MusicDspError::InvalidArgument(
            "WAV fmt chunk must be 16-bit 2-channel PCM with valid sample rate".into(),
        ));
    }
    let expected_byte_rate = sample_rate
        .checked_mul(MUSIC_FRAME_BYTES as u32)
        .ok_or_else(|| MusicDspError::InvalidArgument("WAV byte_rate overflow".into()))?;
    if byte_rate != expected_byte_rate {
        return Err(MusicDspError::InvalidArgument(
            "WAV byte_rate mismatch".into(),
        ));
    }
    if &wav[36..40] != b"data" {
        return Err(MusicDspError::InvalidArgument(
            "expected 'data' chunk at offset 36".into(),
        ));
    }
    let data_bytes = u32::from_le_bytes([wav[40], wav[41], wav[42], wav[43]]);
    if !(data_bytes as usize).is_multiple_of(MUSIC_FRAME_BYTES) {
        return Err(MusicDspError::InvalidArgument(
            "WAV data chunk size is not 4-byte aligned".into(),
        ));
    }
    let min_riff_size = RIFF_FIXED_OVERHEAD_BYTES
        .checked_add(data_bytes)
        .ok_or_else(|| MusicDspError::InvalidArgument("WAV RIFF size overflow".into()))?;
    if riff_size < min_riff_size {
        return Err(MusicDspError::InvalidArgument(
            "WAV RIFF size smaller than fmt+data payload".into(),
        ));
    }
    let data_end = WAV_HEADER_BYTES
        .checked_add(data_bytes as usize)
        .ok_or_else(|| MusicDspError::InvalidArgument("WAV data end overflow".into()))?;
    let riff_end = 8usize
        .checked_add(riff_size as usize)
        .ok_or_else(|| MusicDspError::InvalidArgument("WAV RIFF end overflow".into()))?;
    if data_end > wav.len() || riff_end > wav.len() {
        return Err(MusicDspError::InvalidArgument(
            "WAV data or RIFF chunk exceeds buffer length".into(),
        ));
    }
    Ok(StereoWavInfo {
        sample_rate,
        channels,
        bits_per_sample,
        data_offset: WAV_HEADER_BYTES,
        data_bytes,
    })
}

fn has_trailing_separator(path: &Path) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        path.as_os_str().as_bytes().ends_with(b"/")
    }
    #[cfg(not(unix))]
    {
        path.to_string_lossy()
            .chars()
            .next_back()
            .is_some_and(std::path::is_separator)
    }
}

fn has_non_leading_cur_dir(path: &Path) -> bool {
    // `Path::components()` silently normalizes away non-leading `.` segments, so inspect
    // raw path segments directly to reject paths such as `sym_dir/./out.wav` or `/./out.wav`.
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        let bytes = path.as_os_str().as_bytes();
        let mut saw_prefix = bytes.starts_with(b"/");
        for seg in bytes.split(|&b| b == b'/') {
            if seg.is_empty() {
                continue;
            }
            if seg == b"." && saw_prefix {
                return true;
            }
            saw_prefix = true;
        }
        false
    }
    #[cfg(not(unix))]
    {
        let text = path.to_string_lossy();
        let mut saw_prefix =
            path.has_root() || text.chars().next().is_some_and(std::path::is_separator);
        for seg in text.split(std::path::is_separator) {
            if seg.is_empty() {
                continue;
            }
            if seg == "." && saw_prefix {
                return true;
            }
            saw_prefix = true;
        }
        false
    }
}

/// Validate that `path` is non-empty, contains no `..` traversal or non-leading `.` segments,
/// names a regular-file target (not a directory or symlink), and has a direct parent that is a
/// real non-symlink directory.
///
/// Earlier OS-level symlink ancestors (such as `/var -> /private/var` or `/tmp -> /private/tmp`
/// on macOS/iOS) are safely resolved via [`fs::canonicalize`] on the validated direct parent.
/// Returns `(canonical_parent, canonical_target)`.
pub fn validate_atomic_wav_target(path: &Path) -> Result<(PathBuf, PathBuf), MusicDspError> {
    if path.as_os_str().is_empty() {
        return Err(MusicDspError::InvalidArgument(
            "WAV output path must not be empty".into(),
        ));
    }
    if has_trailing_separator(path) {
        return Err(MusicDspError::InvalidArgument(
            "WAV output path must not end with a path separator".into(),
        ));
    }
    if has_non_leading_cur_dir(path) {
        return Err(MusicDspError::InvalidArgument(
            "non-leading '.' component rejected in WAV output path".into(),
        ));
    }
    let mut file_name = None;
    for comp in path.components() {
        if matches!(comp, Component::ParentDir) {
            return Err(MusicDspError::InvalidArgument(
                "parent traversal ('..') rejected in WAV output path".into(),
            ));
        }
        file_name = match comp {
            Component::Normal(name) => Some(name),
            _ => None,
        };
    }
    let Some(file_name) = file_name.filter(|_| path.file_name().is_some()) else {
        return Err(MusicDspError::InvalidArgument(
            "WAV output path must end in a normal file name".into(),
        ));
    };
    let parent = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };

    // Check the direct parent with symlink_metadata so `sym_dir/out.wav` fails closed while
    // OS-level symlink ancestors (e.g. `/var -> /private/var`) remain usable once canonicalized.
    let parent_meta = fs::symlink_metadata(parent)
        .map_err(|e| MusicDspError::Io(format!("stat parent {}: {e}", parent.display())))?;
    if parent_meta.file_type().is_symlink() {
        return Err(MusicDspError::InvalidArgument(format!(
            "symlink parent rejected: {}",
            parent.display()
        )));
    }
    if !parent_meta.file_type().is_dir() {
        return Err(MusicDspError::InvalidArgument(format!(
            "parent is not a directory: {}",
            parent.display()
        )));
    }

    let canonical_parent = fs::canonicalize(parent).map_err(|e| {
        MusicDspError::Io(format!("canonicalize parent {}: {e}", parent.display()))
    })?;
    let canonical_target = canonical_parent.join(file_name);

    match fs::symlink_metadata(&canonical_target) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                return Err(MusicDspError::InvalidArgument(format!(
                    "symlink target rejected: {}",
                    canonical_target.display()
                )));
            }
            if !meta.file_type().is_file() {
                return Err(MusicDspError::InvalidArgument(format!(
                    "target path is not a regular file: {}",
                    canonical_target.display()
                )));
            }
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => {
            return Err(MusicDspError::Io(format!(
                "stat target {}: {e}",
                canonical_target.display()
            )));
        }
    }

    Ok((canonical_parent, canonical_target))
}

/// RAII handle for a unique same-directory temporary WAV file created with `create_new(true)`.
/// Automatically deletes the temporary file on drop unless [`commit`](Self::commit) succeeds.
pub struct AtomicWavTemp {
    target_path: PathBuf,
    temp_path: PathBuf,
    file: Option<File>,
    armed: bool,
}

impl AtomicWavTemp {
    /// Validate `target_path` (no empty path, no `..`/non-leading `.` segments, no symlink direct
    /// parent or target; OS-level symlink ancestors are canonicalized) and create a unique
    /// temporary file in the canonical parent directory using `OpenOptions::create_new(true)`.
    pub fn create(target_path: &Path) -> Result<Self, MusicDspError> {
        let (canonical_parent, canonical_target) = validate_atomic_wav_target(target_path)?;
        let pid = std::process::id();
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);

        for _ in 0..MAX_TEMP_CREATE_ATTEMPTS {
            let seq = TEMP_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
            let temp_name = format!(".bellbird_wav_{pid}_{nanos}_{seq}.tmp");
            let temp_path = canonical_parent.join(temp_name);
            match OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&temp_path)
            {
                Ok(file) => {
                    return Ok(Self {
                        target_path: canonical_target,
                        temp_path,
                        file: Some(file),
                        armed: true,
                    });
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => {
                    return Err(MusicDspError::Io(format!(
                        "create temp WAV {}: {e}",
                        temp_path.display()
                    )));
                }
            }
        }
        Err(MusicDspError::Io(
            "exhausted attempts creating unique temp WAV file".into(),
        ))
    }

    pub fn temp_path(&self) -> &Path {
        &self.temp_path
    }

    pub fn write_all(&mut self, bytes: &[u8]) -> Result<(), MusicDspError> {
        let file = self
            .file
            .as_mut()
            .ok_or_else(|| MusicDspError::Io("temp WAV already closed".into()))?;
        file.write_all(bytes)
            .map_err(|e| MusicDspError::Io(format!("write temp WAV: {e}")))
    }

    /// Seek to byte 0 and patch the final 44-byte RIFF/WAVE header, then flush, fsync, and close
    /// the temp file handle without publishing it yet. Call [`commit`](Self::commit) to atomically
    /// rename onto `target_path`, or drop to delete the temp file.
    pub fn prepare_with_header(
        &mut self,
        header: &[u8; WAV_HEADER_BYTES],
    ) -> Result<(), MusicDspError> {
        let file = self
            .file
            .as_mut()
            .ok_or_else(|| MusicDspError::Io("temp WAV already closed".into()))?;
        file.seek(SeekFrom::Start(0))
            .map_err(|e| MusicDspError::Io(format!("seek temp WAV header: {e}")))?;
        file.write_all(header)
            .map_err(|e| MusicDspError::Io(format!("write temp WAV header: {e}")))?;
        self.prepare()
    }

    /// Flush, fsync, and close the temp file handle without publishing it yet.
    pub fn prepare(&mut self) -> Result<(), MusicDspError> {
        if let Some(mut file) = self.file.take() {
            file.flush()
                .map_err(|e| MusicDspError::Io(format!("flush temp WAV: {e}")))?;
            file.sync_all()
                .map_err(|e| MusicDspError::Io(format!("sync temp WAV: {e}")))?;
            drop(file);
        }
        Ok(())
    }

    /// Seek to byte 0 and patch the final 44-byte RIFF/WAVE header, then flush, fsync, and
    /// atomically rename the temporary file onto `target_path`.
    pub fn finish_with_header(
        mut self,
        header: &[u8; WAV_HEADER_BYTES],
    ) -> Result<(), MusicDspError> {
        self.prepare_with_header(header)?;
        self.commit()
    }

    /// Flush/fsync if not already prepared, re-validate temp and target file types, invoke
    /// `should_commit()` immediately before `fs::rename`, and atomically publish onto
    /// `target_path`. Returns `Ok(false)` (and unlinks the temp file on drop) if
    /// `should_commit()` returns `false`.
    pub fn commit_if<F: FnOnce() -> bool>(mut self, should_commit: F) -> Result<bool, MusicDspError> {
        self.prepare()?;
        // Re-check temp file is still a regular non-symlink file before rename.
        let temp_meta = fs::symlink_metadata(&self.temp_path).map_err(|e| {
            MusicDspError::Io(format!(
                "stat temp WAV {}: {e}",
                self.temp_path.display()
            ))
        })?;
        if temp_meta.file_type().is_symlink() || !temp_meta.file_type().is_file() {
            return Err(MusicDspError::InvalidArgument(format!(
                "temp WAV became symlink or non-file before rename: {}",
                self.temp_path.display()
            )));
        }
        // Re-check target symlink right before rename to narrow TOCTOU window.
        match fs::symlink_metadata(&self.target_path) {
            Ok(meta) => {
                if meta.file_type().is_symlink() || !meta.file_type().is_file() {
                    return Err(MusicDspError::InvalidArgument(format!(
                        "target became symlink or non-file before rename: {}",
                        self.target_path.display()
                    )));
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => {
                return Err(MusicDspError::Io(format!(
                    "stat target {}: {e}",
                    self.target_path.display()
                )));
            }
        }
        if !should_commit() {
            return Ok(false);
        }
        fs::rename(&self.temp_path, &self.target_path).map_err(|e| {
            MusicDspError::Io(format!(
                "rename temp WAV to {}: {e}",
                self.target_path.display()
            ))
        })?;
        self.armed = false;
        Ok(true)
    }

    /// Flush/fsync if not already prepared, re-validate temp and target file types, and
    /// atomically rename the temp file onto `target_path`.
    pub fn commit(self) -> Result<(), MusicDspError> {
        let _ = self.commit_if(|| true)?;
        Ok(())
    }
}

impl Drop for AtomicWavTemp {
    fn drop(&mut self) {
        drop(self.file.take());
        if self.armed {
            let _ = fs::remove_file(&self.temp_path);
        }
    }
}

/// Atomically write a canonical 44-byte stereo PCM16 LE WAV file to `path`.
/// Rejects empty paths, `..`/non-leading `.` segments, non-4-byte-aligned PCM, invalid headers,
/// and direct-parent/target symlinks while canonicalizing OS-level symlink ancestors.
pub fn write_stereo_wav_atomic(
    path: &Path,
    pcm: &[u8],
    sample_rate: u32,
) -> Result<(), MusicDspError> {
    let header = encode_stereo_wav_header(pcm.len(), sample_rate)?;
    let mut temp = AtomicWavTemp::create(path)?;
    temp.write_all(&header)?;
    if !pcm.is_empty() {
        temp.write_all(pcm)?;
    }
    temp.commit()
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> Self {
            static COUNTER: AtomicU64 = AtomicU64::new(0);
            let id = COUNTER.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "voice_dsp_music_{tag}_{}_{id}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn make_const_stereo(frames: usize, left: i16, right: i16) -> Vec<u8> {
        let mut out = Vec::with_capacity(frames * MUSIC_FRAME_BYTES);
        for _ in 0..frames {
            out.extend_from_slice(&left.to_le_bytes());
            out.extend_from_slice(&right.to_le_bytes());
        }
        out
    }

    fn make_sine_stereo(frames: usize, freq_hz: f64, amplitude: f64) -> Vec<u8> {
        let mut out = Vec::with_capacity(frames * MUSIC_FRAME_BYTES);
        for i in 0..frames {
            let phase = 2.0 * std::f64::consts::PI * freq_hz * (i as f64) / f64::from(MUSIC_SAMPLE_RATE);
            let s = clamp_round_i16(phase.sin() * amplitude);
            out.extend_from_slice(&s.to_le_bytes());
            out.extend_from_slice(&s.to_le_bytes());
        }
        out
    }

    #[test]
    fn equal_power_crossfade_preserves_energy_and_handles_bounds() {
        let a = make_const_stereo(100, 10_000, -10_000);
        let b = make_const_stereo(100, 10_000, -10_000);
        let mut out = vec![0u8; 64 * MUSIC_FRAME_BYTES];
        let written = equal_power_crossfade_stereo_pcm16_into(&a, &b, 64, &mut out).unwrap();
        assert_eq!(written, 64 * MUSIC_FRAME_BYTES);

        // Endpoints match A[0] and B[last].
        assert_eq!(read_i16_le(&out, 0), 10_000);
        assert_eq!(read_i16_le(&out, 2), -10_000);
        assert_eq!(read_i16_le(&out, 63 * MUSIC_FRAME_BYTES), 10_000);
        assert_eq!(read_i16_le(&out, 63 * MUSIC_FRAME_BYTES + 2), -10_000);

        // Midpoint of equal-power curves is ~sqrt(2) * A for identical coherent signals.
        let mid = 32 * MUSIC_FRAME_BYTES;
        let mid_l = read_i16_le(&out, mid);
        assert!((f64::from(mid_l) - 10_000.0 * std::f64::consts::SQRT_2).abs() < 250.0);

        // Verify cos^2 + sin^2 = 1 energy conservation using uncorrelated DC inputs.
        let only_a = make_const_stereo(100, 12_000, 0);
        let only_b = make_const_stereo(100, 0, 12_000);
        let mixed = equal_power_crossfade_stereo_pcm16(&only_a, &only_b, 100);
        for i in 0..100 {
            let l = f64::from(read_i16_le(&mixed, i * 4)) / 12_000.0;
            let r = f64::from(read_i16_le(&mixed, i * 4 + 2)) / 12_000.0;
            assert!((l * l + r * r - 1.0).abs() < 0.01, "frame {i}: energy={}", l * l + r * r);
        }

        // Saturation clamp at i16::MAX / i16::MIN.
        let hi_a = make_const_stereo(16, i16::MAX, i16::MIN);
        let hi_b = make_const_stereo(16, i16::MAX, i16::MIN);
        let sat = equal_power_crossfade_stereo_pcm16(&hi_a, &hi_b, 16);
        assert_eq!(read_i16_le(&sat, 8 * 4), i16::MAX);
        assert_eq!(read_i16_le(&sat, 8 * 4 + 2), i16::MIN);

        // Output buffer too small errors cleanly.
        let mut tiny = [0u8; 4];
        assert!(matches!(
            equal_power_crossfade_stereo_pcm16_into(&a, &b, 10, &mut tiny),
            Err(MusicDspError::InvalidArgument(_))
        ));

        // Zero frames returns 0.
        assert_eq!(
            equal_power_crossfade_stereo_pcm16_into(&[], &b, 10, &mut tiny).unwrap(),
            0
        );
    }

    #[test]
    fn fade_in_is_continuous_across_chunks_and_fade_out_hits_endpoints() {
        let full_len = 100;
        let mut whole = make_const_stereo(full_len, 20_000, -20_000);
        let mut split_a = whole[..40 * 4].to_vec();
        let mut split_b = whole[40 * 4..].to_vec();

        assert_eq!(
            apply_cosine_fade_in_stereo_pcm16_in_place(&mut whole, 0, 80),
            80
        );
        assert_eq!(
            apply_cosine_fade_in_stereo_pcm16_in_place(&mut split_a, 0, 80),
            40
        );
        assert_eq!(
            apply_cosine_fade_in_stereo_pcm16_in_place(&mut split_b, 40, 80),
            40
        );

        let mut joined = split_a;
        joined.extend_from_slice(&split_b);
        assert_eq!(whole, joined, "chunked fade-in must match continuous fade-in");
        assert_eq!(read_i16_le(&whole, 0), 0);
        assert_eq!(read_i16_le(&whole, 79 * 4), 20_000);
        assert_eq!(read_i16_le(&whole, 99 * 4), 20_000);

        // Single-frame fade-in produces 0 gain; fade-out produces 0 gain.
        let mut one = make_const_stereo(1, 15_000, -15_000);
        assert_eq!(apply_cosine_fade_in_stereo_pcm16_in_place(&mut one, 0, 1), 1);
        assert_eq!(read_i16_le(&one, 0), 0);

        let mut out_buf = make_const_stereo(50, 15_000, -15_000);
        assert_eq!(apply_cosine_fade_out_stereo_pcm16_in_place(&mut out_buf, 20), 20);
        assert_eq!(read_i16_le(&out_buf, 29 * 4), 15_000);
        assert_eq!(read_i16_le(&out_buf, 30 * 4), 15_000);
        assert_eq!(read_i16_le(&out_buf, 49 * 4), 0);
        assert_eq!(read_i16_le(&out_buf, 49 * 4 + 2), 0);
    }

    #[test]
    fn wav_header_roundtrip_and_strict_rejection() {
        let pcm = make_sine_stereo(256, 440.0, 8_000.0);
        let hdr = encode_stereo_wav_header(pcm.len(), MUSIC_SAMPLE_RATE).unwrap();
        let mut wav = Vec::with_capacity(WAV_HEADER_BYTES + pcm.len());
        wav.extend_from_slice(&hdr);
        wav.extend_from_slice(&pcm);

        let info = parse_stereo_wav_header(&wav).unwrap();
        assert_eq!(info.sample_rate, MUSIC_SAMPLE_RATE);
        assert_eq!(info.channels, 2);
        assert_eq!(info.bits_per_sample, 16);
        assert_eq!(info.data_offset, WAV_HEADER_BYTES);
        assert_eq!(info.data_bytes as usize, pcm.len());

        // Reject invalid sample rates, byte_rate overflow, unaligned, and oversized data.
        assert!(encode_stereo_wav_header(0, 0).is_err());
        assert!(encode_stereo_wav_header(0, (u32::MAX / 4) + 1).is_err());
        assert!(encode_stereo_wav_header(3, MUSIC_SAMPLE_RATE).is_err());
        assert!(encode_stereo_wav_header((u32::MAX - 35) as usize, MUSIC_SAMPLE_RATE).is_err());

        // Reject truncated / bad magic / mono / wrong bits / misaligned data chunk.
        assert!(parse_stereo_wav_header(&wav[..43]).is_err());
        assert!(parse_stereo_wav_header(&wav[..100]).is_err());
        let mut bad = wav.clone();
        bad[0] = b'X';
        assert!(parse_stereo_wav_header(&bad).is_err());
        let mut mono = wav.clone();
        mono[22..24].copy_from_slice(&1u16.to_le_bytes());
        assert!(parse_stereo_wav_header(&mono).is_err());
        let mut bad_bps = wav.clone();
        bad_bps[34..36].copy_from_slice(&24u16.to_le_bytes());
        assert!(parse_stereo_wav_header(&bad_bps).is_err());
        let mut bad_fmt = wav.clone();
        bad_fmt[20..22].copy_from_slice(&3u16.to_le_bytes());
        assert!(parse_stereo_wav_header(&bad_fmt).is_err());
    }

    #[test]
    fn atomic_wav_write_roundtrip_and_cleanup() {
        let tmp = TempDir::new("atomic");
        let pcm = make_sine_stereo(480, 440.0, 12_000.0);
        let out = tmp.0.join("track.wav");
        write_stereo_wav_atomic(&out, &pcm, MUSIC_SAMPLE_RATE).unwrap();

        let disk = fs::read(&out).unwrap();
        let info = parse_stereo_wav_header(&disk).unwrap();
        assert_eq!(info.sample_rate, MUSIC_SAMPLE_RATE);
        assert_eq!(&disk[info.data_offset..], pcm.as_slice());

        // Ensure no leftover .tmp files exist.
        let entries: Vec<_> = fs::read_dir(&tmp.0)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(entries, vec!["track.wav"]);

        // Empty path, trailing separator, misaligned PCM, and directory target fail without leaving temps.
        assert!(write_stereo_wav_atomic(Path::new(""), &pcm, MUSIC_SAMPLE_RATE).is_err());
        let trailing_sep_existing = PathBuf::from(format!("{}/", out.display()));
        let original_bytes = fs::read(&out).unwrap();
        assert!(write_stereo_wav_atomic(&trailing_sep_existing, &pcm, MUSIC_SAMPLE_RATE).is_err());
        assert_eq!(fs::read(&out).unwrap(), original_bytes);
        let trailing_sep_new = PathBuf::from(format!("{}/", tmp.0.join("trailing_new.wav").display()));
        assert!(write_stereo_wav_atomic(&trailing_sep_new, &pcm, MUSIC_SAMPLE_RATE).is_err());
        assert!(!tmp.0.join("trailing_new.wav").exists());
        assert!(write_stereo_wav_atomic(&tmp.0.join("bad.wav"), &[1, 2, 3], MUSIC_SAMPLE_RATE).is_err());
        assert!(write_stereo_wav_atomic(&tmp.0, &pcm, MUSIC_SAMPLE_RATE).is_err());

        // Dropping AtomicWavTemp without commit removes the temporary file.
        let dropped_target = tmp.0.join("aborted.wav");
        let temp_path = {
            let mut t = AtomicWavTemp::create(&dropped_target).unwrap();
            t.write_all(&[0u8; 44]).unwrap();
            t.temp_path().to_path_buf()
        };
        assert!(!temp_path.exists());
        assert!(!dropped_target.exists());

        // Dropping AtomicWavTemp after prepare_with_header (without commit) removes temp and never publishes.
        let prepared_target = tmp.0.join("prepared_cancelled.wav");
        let hdr = encode_stereo_wav_header(pcm.len(), MUSIC_SAMPLE_RATE).unwrap();
        let prep_temp_path = {
            let mut t = AtomicWavTemp::create(&prepared_target).unwrap();
            t.write_all(&[0u8; WAV_HEADER_BYTES]).unwrap();
            t.write_all(&pcm).unwrap();
            t.prepare_with_header(&hdr).unwrap();
            assert!(!prepared_target.exists());
            t.temp_path().to_path_buf()
        };
        assert!(!prep_temp_path.exists());
        assert!(!prepared_target.exists());

        // commit_if(|| false) after prepare_with_header and path checks cleans up temp without publishing.
        let aborted_commit_target = tmp.0.join("aborted_commit_if.wav");
        let mut t_abort = AtomicWavTemp::create(&aborted_commit_target).unwrap();
        let abort_temp_path = t_abort.temp_path().to_path_buf();
        t_abort.write_all(&[0u8; WAV_HEADER_BYTES]).unwrap();
        t_abort.write_all(&pcm).unwrap();
        t_abort.prepare_with_header(&hdr).unwrap();
        assert!(!t_abort.commit_if(|| false).unwrap());
        assert!(!abort_temp_path.exists());
        assert!(!aborted_commit_target.exists());
    }

    #[cfg(unix)]
    #[test]
    fn atomic_wav_symlink_and_canonical_parent_policy() {
        use std::os::unix::fs::symlink;

        let tmp = TempDir::new("symlink");
        let real_prefix = tmp.0.join("real_prefix");
        let real_app_dir = real_prefix.join("real_app_dir");
        fs::create_dir_all(&real_app_dir).unwrap();
        let os_prefix_link = tmp.0.join("os_prefix_link");
        symlink(&real_prefix, &os_prefix_link).unwrap();

        let pcm = make_sine_stereo(64, 440.0, 10_000.0);

        // OS-style symlink ancestor (e.g. `/var -> /private/var`) with a real direct parent
        // succeeds and writes to the canonicalized real path with no leftover temp files.
        let canonical_app_dir = fs::canonicalize(&real_app_dir).unwrap();
        let via_os_prefix = os_prefix_link.join("real_app_dir").join("out.wav");
        let (validated_parent, validated_target) =
            validate_atomic_wav_target(&via_os_prefix).unwrap();
        assert_eq!(validated_parent, canonical_app_dir);
        assert_eq!(validated_target, canonical_app_dir.join("out.wav"));

        write_stereo_wav_atomic(&via_os_prefix, &pcm, MUSIC_SAMPLE_RATE).unwrap();
        let disk = fs::read(&validated_target).unwrap();
        let info = parse_stereo_wav_header(&disk).unwrap();
        assert_eq!(&disk[info.data_offset..], pcm.as_slice());
        let entries: Vec<_> = fs::read_dir(&real_app_dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(entries, vec!["out.wav"]);

        let real_dir = tmp.0.join("real");
        fs::create_dir_all(&real_dir).unwrap();
        let sym_dir = tmp.0.join("link_dir");
        symlink(&real_dir, &sym_dir).unwrap();

        // Direct symlink parent, `/./` bypass, and `..` traversal must be rejected.
        assert!(!has_non_leading_cur_dir(Path::new("out.wav")));
        assert!(!has_non_leading_cur_dir(Path::new("./out.wav")));
        assert!(has_non_leading_cur_dir(Path::new("././out.wav")));
        assert!(has_non_leading_cur_dir(Path::new("/./out.wav")));
        assert!(has_non_leading_cur_dir(Path::new("sym_dir//./out.wav")));

        assert!(write_stereo_wav_atomic(&sym_dir.join("out.wav"), &pcm, MUSIC_SAMPLE_RATE).is_err());
        let curdir_bypass_err =
            write_stereo_wav_atomic(&sym_dir.join(".").join("out.wav"), &pcm, MUSIC_SAMPLE_RATE)
                .unwrap_err();
        assert!(matches!(
            curdir_bypass_err,
            MusicDspError::InvalidArgument(ref msg) if msg.contains("non-leading '.'")
        ));
        assert!(write_stereo_wav_atomic(
            &real_dir.join("..").join("real").join("out.wav"),
            &pcm,
            MUSIC_SAMPLE_RATE
        )
        .is_err());
        assert!(write_stereo_wav_atomic(
            &real_dir.join(".").join("out.wav"),
            &pcm,
            MUSIC_SAMPLE_RATE
        )
        .is_err());

        // Symlink target must be rejected without touching the referent.
        let real_file = real_dir.join("existing.wav");
        fs::write(&real_file, b"sentinel").unwrap();
        let sym_file = real_dir.join("link.wav");
        symlink(&real_file, &sym_file).unwrap();
        assert!(write_stereo_wav_atomic(&sym_file, &pcm, MUSIC_SAMPLE_RATE).is_err());
        assert_eq!(fs::read(&real_file).unwrap(), b"sentinel");

        // Replacing the temp file with a symlink between prepare and commit must fail closed.
        let swapped_target = real_dir.join("swapped.wav");
        let mut t = AtomicWavTemp::create(&swapped_target).unwrap();
        let hdr = encode_stereo_wav_header(pcm.len(), MUSIC_SAMPLE_RATE).unwrap();
        t.write_all(&[0u8; WAV_HEADER_BYTES]).unwrap();
        t.write_all(&pcm).unwrap();
        t.prepare_with_header(&hdr).unwrap();
        let temp_path = t.temp_path().to_path_buf();
        fs::remove_file(&temp_path).unwrap();
        symlink(&real_file, &temp_path).unwrap();
        assert!(t.commit().is_err());
        assert!(!swapped_target.exists());
        assert_eq!(fs::read(&real_file).unwrap(), b"sentinel");

        // Swapping target to a symlink between prepare and commit must fail closed.
        let race_target = real_dir.join("race.wav");
        let mut t2 = AtomicWavTemp::create(&race_target).unwrap();
        t2.write_all(&[0u8; WAV_HEADER_BYTES]).unwrap();
        t2.write_all(&pcm).unwrap();
        t2.prepare_with_header(&hdr).unwrap();
        symlink(&real_file, &race_target).unwrap();
        assert!(t2.commit().is_err());
        assert_eq!(fs::read(&real_file).unwrap(), b"sentinel");
    }

    #[test]
    fn pcm_health_detects_silence_clipping_jumps_healthy_and_non_finite() {
        // Empty buffer
        let empty = check_stereo_pcm16_health(&[]);
        assert_eq!(empty.frame_count, 0);
        assert!(empty.is_silent);
        assert!(!empty.is_clipped);
        assert!(!empty.is_healthy);
        assert_eq!(empty.rms_db, -120.0);

        // Silent low-level buffer
        let quiet = make_const_stereo(256, 10, -10);
        let qh = check_stereo_pcm16_health(&quiet);
        assert!(qh.is_silent);
        assert!(!qh.is_healthy);
        assert_eq!(qh.peak_abs, 10);

        // Clipped buffer (>5% samples with |sample| >= 32767: -32768, -32767, +32767)
        let clipped = make_const_stereo(100, i16::MIN, i16::MAX);
        let ch = check_stereo_pcm16_health(&clipped);
        assert_eq!(ch.peak_abs, 32_768);
        assert_eq!(ch.clip_count, 200);
        assert!(ch.is_clipped);
        assert!(!ch.is_healthy);

        // Symmetric quantization boundary: -32767 counts as clipped, +/-32766 do not.
        let sym_clipped = make_const_stereo(100, -32_767, 32_767);
        let sch = check_stereo_pcm16_health(&sym_clipped);
        assert_eq!(sch.peak_abs, 32_767);
        assert_eq!(sch.clip_count, 200);
        assert!(sch.is_clipped);
        assert!(!sch.is_healthy);

        let near_clip = make_const_stereo(100, -32_766, 32_766);
        let nch = check_stereo_pcm16_health(&near_clip);
        assert_eq!(nch.peak_abs, 32_766);
        assert_eq!(nch.clip_count, 0);
        assert!(!nch.is_clipped);
        assert!(nch.is_healthy);

        // Healthy sine wave matches streaming meter bit-for-bit.
        let sine = make_sine_stereo(4_800, 440.0, 16_000.0);
        let batch = check_stereo_pcm16_health(&sine);
        let mut meter = StereoPcmHealthMeter::new();
        for chunk in sine.chunks(256 * MUSIC_FRAME_BYTES) {
            meter.push(chunk);
        }
        let streamed = meter.finish();
        assert_eq!(batch, streamed);
        assert!(batch.is_healthy);
        assert!(!batch.is_silent);
        assert!(!batch.is_clipped);
        assert!(batch.rms_db > -20.0 && batch.rms_db < -5.0);

        // Hard jumps: alternating -12000 and +12000 gives |delta| = 24000 >= 16384 on both channels.
        let mut jump_pcm = Vec::new();
        for i in 0..10 {
            let v: i16 = if i % 2 == 0 { -12_000 } else { 12_000 };
            jump_pcm.extend_from_slice(&v.to_le_bytes());
            jump_pcm.extend_from_slice(&v.to_le_bytes());
        }
        let jh = check_stereo_pcm16_health(&jump_pcm);
        assert_eq!(jh.hard_jump_count, 9 * 2);
        assert!(jh.is_healthy);

        // Non-finite f32 helper
        assert!(!has_non_finite_f32(&[]));
        assert!(!has_non_finite_f32(&[-1.0, 0.0, 1.0]));
        assert!(has_non_finite_f32(&[0.0, f32::NAN]));
        assert!(has_non_finite_f32(&[f32::INFINITY]));
        assert!(has_non_finite_f32(&[f32::NEG_INFINITY]));
    }
}
