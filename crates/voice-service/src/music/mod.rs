//! Pull-mode 48 kHz stereo music generation stream and progress state for `voice-service`.

#[cfg(any(feature = "ace", test))]
use std::sync::Arc;

use serde::Deserialize;
use voice_contract::{CancelToken, TtsError};

pub const MUSIC_SAMPLE_RATE: u32 = 48_000;
pub const MUSIC_CHANNELS: u16 = 2;
pub const MUSIC_FRAME_BYTES: usize = 4; // 2 channels * 2 bytes (PCM16 LE)
pub const MAX_MUSIC_REQUEST_JSON_BYTES: usize = 64 * 1024;
/// Protocol-level song duration safety envelope (actual per-model limit is derived dynamically
/// from the loaded bundle's capacity via `AceMusicCapabilities`).
pub const MIN_MUSIC_DURATION_SECS: f32 = 2.0;
pub const MAX_MUSIC_DURATION_SECS: f32 = 600.0;
#[cfg(feature = "ace")]
const _: () = {
    assert!(MIN_MUSIC_DURATION_SECS == voice_ace::frontend::MIN_SONG_DURATION_SECS);
    assert!(MAX_MUSIC_DURATION_SECS == voice_ace::frontend::MAX_SONG_DURATION_SECS);
};
pub const MAX_DIT_STEPS: usize = 64;
pub const MUSIC_CHANNEL_DEPTH: usize = 8;
pub const SELF_CHECK_CAPTION: &str =
    "warm ambient lofi piano, soft vinyl crackle, relaxing study beat";

pub const MUSIC_STAGE_ENCODING_TEXT: u8 = 0;
pub const MUSIC_STAGE_COMPOSING_LM: u8 = 1;
pub const MUSIC_STAGE_RENDERING_FLOW: u8 = 2;
pub const MUSIC_STAGE_DECODING_AUDIO: u8 = 3;
pub const MUSIC_STAGE_DONE: u8 = 4;

pub const MUSIC_FLAG_NPU_RELEASED: u8 = 1;
pub const MUSIC_FLAG_DECODER_256: u8 = 2;
pub const MUSIC_FLAG_LYRIC_ALIGNMENT_READY: u8 = 4;

pub(crate) fn normalize_lyrics_for_hash(s: &str) -> String {
    s.replace("\r\n", "\n").replace('\r', "\n").trim().to_string()
}

/// Pure-Rust zero-dependency FIPS 180-4 SHA-256 returning lowercase 64-char hex.
pub(crate) fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut padded = Vec::with_capacity((data.len() + 9 + 63) & !63);
    padded.extend_from_slice(data);
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());
    let mut w = [0u32; 64];
    for chunk in padded.as_chunks::<64>().0 {
        for (slot, b) in w[..16].iter_mut().zip(chunk.as_chunks::<4>().0) {
            *slot = u32::from_be_bytes(*b);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g; g = f; f = e; e = d.wrapping_add(t1);
            d = c; c = b; b = a; a = t1.wrapping_add(t2);
        }
        for (hi, v) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *hi = hi.wrapping_add(v);
        }
    }
    let mut out = String::with_capacity(64);
    for word in h {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{word:08x}");
    }
    out
}

pub(crate) fn serialize_lyric_alignment_json(
    timeline: &voice_align::lyric_align::LyricAlignmentTimeline,
    lyrics_sha256: &str,
) -> Option<String> {
    #[derive(serde::Serialize)]
    #[serde(rename_all = "camelCase")]
    struct Word<'a> {
        text: &'a str,
        start_ms: u32,
        end_ms: u32,
    }
    #[derive(serde::Serialize)]
    #[serde(rename_all = "camelCase")]
    struct Line<'a> {
        line_index: usize,
        text: &'a str,
        sung: bool,
        start_ms: u32,
        end_ms: u32,
        words: Vec<Word<'a>>,
    }
    #[derive(serde::Serialize)]
    #[serde(rename_all = "camelCase")]
    struct Payload<'a> {
        version: u32,
        source: &'static str,
        lyrics_sha256: &'a str,
        duration_ms: u32,
        confidence: f32,
        lines: Vec<Line<'a>>,
    }
    let payload = Payload {
        version: 1,
        source: "ace_lm",
        lyrics_sha256,
        duration_ms: timeline.duration_ms,
        confidence: if timeline.confidence.is_finite() { timeline.confidence } else { 0.0 },
        lines: timeline
            .lines
            .iter()
            .map(|l| Line {
                line_index: l.line_index,
                text: &l.text,
                sung: l.sung,
                start_ms: l.start_ms,
                end_ms: l.end_ms,
                words: l
                    .words
                    .iter()
                    .map(|w| Word {
                        text: &w.text,
                        start_ms: w.start_ms,
                        end_ms: w.end_ms,
                    })
                    .collect(),
            })
            .collect(),
    };
    serde_json::to_string(&payload).ok()
}

/// C-ABI compatible snapshot of background music generation progress (pull-only, zero JNI callbacks).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BellbirdMusicProgress {
    pub stage: u8,
    pub flags: u8,
    pub _pad: [u8; 2],
    pub current: u32,
    pub total: u32,
    pub _pad2: u32,
    pub emitted_samples: u64,
}

const _: () = assert!(std::mem::size_of::<BellbirdMusicProgress>() == 24);
const _: () = assert!(std::mem::align_of::<BellbirdMusicProgress>() == 8);
const _: () = assert!(std::mem::offset_of!(BellbirdMusicProgress, stage) == 0);
const _: () = assert!(std::mem::offset_of!(BellbirdMusicProgress, flags) == 1);
const _: () = assert!(std::mem::offset_of!(BellbirdMusicProgress, current) == 4);
const _: () = assert!(std::mem::offset_of!(BellbirdMusicProgress, total) == 8);
const _: () = assert!(std::mem::offset_of!(BellbirdMusicProgress, emitted_samples) == 16);

/// Strictly validated parameters parsed from `bellbird_music_open_stream` JSON.
#[derive(Debug, Clone, Deserialize)]
pub struct MusicRequestParams {
    pub caption: String,
    #[serde(default)]
    pub lyrics: String,
    pub duration_secs: f32,
    #[serde(default)]
    pub max_duration_secs: Option<f32>,
    #[serde(default)]
    pub bpm: Option<u16>,
    #[serde(default)]
    pub keyscale: Option<String>,
    #[serde(default)]
    pub timesignature: Option<String>,
    #[serde(default)]
    pub language: Option<String>,
    #[serde(default)]
    pub seed: u64,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_k: Option<usize>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub rep_penalty: Option<f32>,
    #[serde(default)]
    pub quality_profile: Option<String>,
    #[serde(default)]
    pub dit_steps: Option<usize>,
    #[serde(default)]
    pub dit_cache: Option<u32>,
    #[serde(default)]
    pub loop_depth: Option<usize>,
    #[serde(default)]
    pub warmup_only: bool,
    #[serde(default)]
    pub is_background: bool,
}

impl MusicRequestParams {
    pub fn validate(&self) -> Result<(), TtsError> {
        if self.caption.trim().is_empty() {
            return Err(TtsError::InvalidArgument("caption must not be empty".into()));
        }
        if !self.duration_secs.is_finite()
            || !(MIN_MUSIC_DURATION_SECS..=MAX_MUSIC_DURATION_SECS).contains(&self.duration_secs)
        {
            return Err(TtsError::InvalidArgument(format!(
                "duration_secs {} must be finite and within [{MIN_MUSIC_DURATION_SECS}, {MAX_MUSIC_DURATION_SECS}]",
                self.duration_secs
            )));
        }
        if let Some(m) = self.max_duration_secs {
            if !m.is_finite()
                || !(MIN_MUSIC_DURATION_SECS..=MAX_MUSIC_DURATION_SECS).contains(&m)
                || m < self.duration_secs
            {
                return Err(TtsError::InvalidArgument(format!(
                    "max_duration_secs {m} must be finite, within [{MIN_MUSIC_DURATION_SECS}, {MAX_MUSIC_DURATION_SECS}], and >= duration_secs {}",
                    self.duration_secs
                )));
            }
        }
        if self.bpm == Some(0) {
            return Err(TtsError::InvalidArgument("bpm must be > 0".into()));
        }
        if let Some(t) = self.temperature {
            if !t.is_finite() || t < 0.0 {
                return Err(TtsError::InvalidArgument("invalid temperature".into()));
            }
        }
        if let Some(p) = self.top_p {
            if !p.is_finite() || !(0.0..=1.0).contains(&p) || p == 0.0 {
                return Err(TtsError::InvalidArgument("invalid top_p".into()));
            }
        }
        if let Some(r) = self.rep_penalty {
            if !r.is_finite() || r <= 0.0 {
                return Err(TtsError::InvalidArgument("invalid rep_penalty".into()));
            }
        }
        if let Some(ref profile) = self.quality_profile {
            if !matches!(profile.as_str(), "fast" | "balanced" | "studio") {
                return Err(TtsError::InvalidArgument(format!(
                    "quality_profile {profile:?} must be one of fast, balanced, studio"
                )));
            }
        }
        if let Some(steps) = self.dit_steps {
            if !(1..=MAX_DIT_STEPS).contains(&steps) {
                return Err(TtsError::InvalidArgument(format!(
                    "dit_steps {steps} must be within 1..={MAX_DIT_STEPS}"
                )));
            }
        }
        if self.dit_cache.is_some_and(|c| !matches!(c, 0 | 3 | 4)) {
            return Err(TtsError::InvalidArgument("dit_cache must be 0, 3, or 4".into()));
        }
        if let Some(d) = self.loop_depth {
            if d != 1 && d != 2 {
                return Err(TtsError::InvalidArgument("loop_depth must be 1 or 2".into()));
            }
        }
        Ok(())
    }

    pub fn self_check() -> Self {
        Self {
            caption: SELF_CHECK_CAPTION.to_string(),
            lyrics: String::new(),
            duration_secs: 10.0,
            max_duration_secs: None,
            bpm: Some(86),
            keyscale: None,
            timesignature: None,
            language: None,
            seed: 42,
            temperature: None,
            top_k: None,
            top_p: None,
            rep_penalty: None,
            quality_profile: None,
            dit_steps: None,
            dit_cache: None,
            loop_depth: None,
            warmup_only: false,
            is_background: false,
        }
    }
}

pub fn parse_music_request_json(json: &str) -> Result<MusicRequestParams, TtsError> {
    if json.len() > MAX_MUSIC_REQUEST_JSON_BYTES {
        return Err(TtsError::InvalidArgument(format!(
            "request_json exceeds {MAX_MUSIC_REQUEST_JSON_BYTES} bytes"
        )));
    }
    let params: MusicRequestParams = serde_json::from_str(json)
        .map_err(|e| TtsError::InvalidArgument(format!("invalid music request json: {e}")))?;
    params.validate()?;
    Ok(params)
}

/// Convert interleaved stereo `f32` samples to little-endian `i16` stereo PCM bytes.
/// Drops a dangling odd sample so byte count is always a multiple of [`MUSIC_FRAME_BYTES`].
pub fn f32_stereo_to_pcm16_le(samples: &[f32], out: &mut Vec<u8>) {
    let aligned = samples.len() - (samples.len() % 2);
    out.reserve(aligned * 2);
    for &s in &samples[..aligned] {
        let clamped = if s.is_finite() {
            s.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let q = (clamped * 32767.0).round() as i16;
        out.extend_from_slice(&q.to_le_bytes());
    }
}

pub(crate) type SliceCallback<'a> = &'a mut dyn FnMut(&[f32]);

pub(crate) type LyricAlignCallback<'a> =
    &'a mut dyn FnMut(Option<&voice_align::lyric_align::LyricAlignmentTimeline>);

/// Streaming callbacks passed to [`MusicRunner::run_streaming`].
#[cfg_attr(not(any(feature = "ace", test)), allow(dead_code))]
pub(crate) struct MusicStreamHooks<'a> {
    pub(crate) on_progress: &'a mut dyn FnMut(u8, u32, u32),
    pub(crate) on_pcm_f32: SliceCallback<'a>,
    pub(crate) on_npu_released: Option<SliceCallback<'a>>,
    pub(crate) on_decoder_mode_256: Option<&'a mut dyn FnMut(bool)>,
    pub(crate) on_lyric_alignment: Option<LyricAlignCallback<'a>>,
}

impl<'a> MusicStreamHooks<'a> {
    pub(crate) fn new(
        on_progress: &'a mut dyn FnMut(u8, u32, u32),
        on_pcm_f32: &'a mut dyn FnMut(&[f32]),
    ) -> Self {
        Self {
            on_progress,
            on_pcm_f32,
            on_npu_released: None,
            on_decoder_mode_256: None,
            on_lyric_alignment: None,
        }
    }

    pub(crate) fn with_npu_released(mut self, on_npu_released: &'a mut dyn FnMut(&[f32])) -> Self {
        self.on_npu_released = Some(on_npu_released);
        self
    }

    pub(crate) fn with_decoder_mode_256(
        mut self,
        on_decoder_mode_256: &'a mut dyn FnMut(bool),
    ) -> Self {
        self.on_decoder_mode_256 = Some(on_decoder_mode_256);
        self
    }

    pub(crate) fn with_lyric_alignment(
        mut self,
        on_lyric_alignment: LyricAlignCallback<'a>,
    ) -> Self {
        self.on_lyric_alignment = Some(on_lyric_alignment);
        self
    }
}

/// Internal runner trait decoupled from `voice-ace` so `mock-backend` builds cleanly.
pub(crate) trait MusicRunner: Send + Sync {
    fn run_streaming(
        &self,
        params: &MusicRequestParams,
        cancel: &CancelToken,
        hooks: &mut MusicStreamHooks<'_>,
    ) -> Result<(), TtsError>;

    fn warmup(
        &self,
        _params: &MusicRequestParams,
        cancel: &CancelToken,
    ) -> Result<(), TtsError> {
        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }
        Ok(())
    }

    fn decoder_supports_256(&self) -> bool {
        false
    }

    fn recommended_duration_ms(&self) -> u32 {
        0
    }

    fn resolve_duration_ms(&self, _params: &MusicRequestParams) -> u32 {
        0
    }

    fn capabilities(&self) -> Option<String> {
        None
    }
}

#[cfg(feature = "ace")]
fn params_to_ace_request(params: &MusicRequestParams) -> Result<voice_ace::MusicRequest, TtsError> {
    let mut sample_params = voice_ace::music::SampleParams::default();
    if let Some(t) = params.temperature {
        sample_params.temperature = t;
    }
    if let Some(k) = params.top_k {
        sample_params.top_k = k;
    }
    if let Some(p) = params.top_p {
        sample_params.top_p = p;
    }
    if let Some(r) = params.rep_penalty {
        sample_params.rep_penalty = r;
    }
    let quality_profile = params
        .quality_profile
        .as_deref()
        .map(voice_ace::QualityProfile::parse_str)
        .transpose()
        .map_err(|e| TtsError::InvalidArgument(e.to_string()))?;
    Ok(voice_ace::MusicRequest {
        prompt: voice_ace::frontend::SongPrompt {
            caption: params.caption.clone(),
            lyrics: params.lyrics.clone(),
            duration_secs: params.duration_secs,
            max_duration_secs: params.max_duration_secs,
            bpm: params.bpm,
            keyscale: params.keyscale.clone(),
            timesignature: params.timesignature.clone(),
            language: params.language.clone(),
        },
        seed: params.seed,
        sample_params,
        quality_profile,
        dit_steps: params.dit_steps,
        dit_cache: params.dit_cache,
        loop_depth: params.loop_depth,
        is_background: params.is_background,
    })
}

#[cfg(feature = "ace")]
pub(crate) struct AceRunnerAdapter(pub(crate) Arc<dyn voice_ace::AceMusicRunner>);

#[cfg(feature = "ace")]
impl MusicRunner for AceRunnerAdapter {
    fn run_streaming(
        &self,
        params: &MusicRequestParams,
        cancel: &CancelToken,
        hooks: &mut MusicStreamHooks<'_>,
    ) -> Result<(), TtsError> {
        let req = params_to_ace_request(params)?;
        let on_progress = &mut *hooks.on_progress;
        let mut prog_cb = |p: voice_ace::MusicProgress| {
            let code = match p.stage {
                voice_ace::MusicStage::EncodingText => MUSIC_STAGE_ENCODING_TEXT,
                voice_ace::MusicStage::ComposingLm => MUSIC_STAGE_COMPOSING_LM,
                voice_ace::MusicStage::RenderingFlow => MUSIC_STAGE_RENDERING_FLOW,
                voice_ace::MusicStage::DecodingAudio => MUSIC_STAGE_DECODING_AUDIO,
            };
            on_progress(
                code,
                u32::try_from(p.current).unwrap_or(u32::MAX),
                u32::try_from(p.total).unwrap_or(u32::MAX),
            );
        };
        let mut ace_hooks = voice_ace::AceStreamHooks::new(&mut prog_cb, hooks.on_pcm_f32);
        if let Some(cb) = hooks.on_npu_released.as_deref_mut() {
            ace_hooks.on_npu_released = Some(cb);
        }
        if let Some(cb) = hooks.on_decoder_mode_256.as_deref_mut() {
            ace_hooks.on_decoder_mode_256 = Some(cb);
        }
        if let Some(cb) = hooks.on_lyric_alignment.as_deref_mut() {
            ace_hooks = ace_hooks.with_lyric_alignment(cb);
        }
        self.0.generate_streaming(&req, cancel, &mut ace_hooks)?;
        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }
        Ok(())
    }

    fn warmup(
        &self,
        params: &MusicRequestParams,
        cancel: &CancelToken,
    ) -> Result<(), TtsError> {
        let req = params_to_ace_request(params)?;
        self.0.warmup(&req, cancel)
    }

    fn decoder_supports_256(&self) -> bool {
        self.0.decoder_supports_256()
    }

    fn recommended_duration_ms(&self) -> u32 {
        self.0.recommended_segment_duration_ms()
    }

    fn resolve_duration_ms(&self, params: &MusicRequestParams) -> u32 {
        let Ok(req) = params_to_ace_request(params) else {
            return 0;
        };
        self.0.resolve_segment_duration_ms(&req.prompt)
    }

    fn capabilities(&self) -> Option<String> {
        self.0
            .capabilities()
            .and_then(|c| serde_json::to_string(&c).ok())
    }
}

mod stream;
pub use stream::MusicStreamHandle;

#[cfg(test)]
mod tests;
