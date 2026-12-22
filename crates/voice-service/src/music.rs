//! Pull-mode 48 kHz stereo music generation stream and progress state for `voice-service`.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

use serde::Deserialize;
use voice_contract::{CancelToken, ChunkMeta, TtsError};
use voice_runtime::NpuLeaseGuard;

pub const MUSIC_SAMPLE_RATE: u32 = 48_000;
pub const MUSIC_CHANNELS: u16 = 2;
pub const MUSIC_FRAME_BYTES: usize = 4; // 2 channels * 2 bytes (PCM16 LE)
pub const MAX_MUSIC_REQUEST_JSON_BYTES: usize = 64 * 1024;
pub const MAX_DIT_STEPS: usize = 64;
pub const MUSIC_CHANNEL_DEPTH: usize = 8;
pub const ROLLING_REF_FRAMES: usize = 128;
pub const ROLLING_LATENT_DIM: usize = 128;
pub const MAX_ROLLING_SESSION_ID_BYTES: usize = 128;
const MAX_ROLLED_BACK_GENS: usize = 64;
pub const SELF_CHECK_CAPTION: &str =
    "warm ambient lofi piano, soft vinyl crackle, relaxing study beat";

/// Lightweight trailing latent anchor cached across segments for Rolling Latent continuation.
/// At most `ROLLING_REF_FRAMES * ROLLING_LATENT_DIM` floats (64 KiB).
#[derive(Debug, Clone, PartialEq)]
pub struct RollingLatentAnchor {
    pub session_id: String,
    pub latents: Vec<f32>,
    pub frames: usize,
}

impl RollingLatentAnchor {
    pub fn is_valid(&self) -> bool {
        self.frames > 0
            && self.frames <= ROLLING_REF_FRAMES
            && self.latents.len() == self.frames.saturating_mul(ROLLING_LATENT_DIM)
            && self.latents.iter().all(|v| v.is_finite())
    }
}

#[derive(Debug, Clone, PartialEq)]
struct PendingRollingAnchor {
    gen: u64,
    anchor: RollingLatentAnchor,
    dep_gen: Option<u64>,
}

/// Dual-slot Rolling Latent anchor state supporting speculative `pending` publication on NPU
/// release, atomic promotion to `committed` on clean EOF, and orphan-safe rollback on failure.
#[derive(Debug, Default)]
pub struct RollingAnchorState {
    committed: Option<RollingLatentAnchor>,
    pending: Option<PendingRollingAnchor>,
    next_anchor_gen: u64,
    rolled_back_gens: VecDeque<u64>,
}

impl RollingAnchorState {
    pub fn clear(&mut self) {
        self.committed = None;
        self.pending = None;
        self.rolled_back_gens.clear();
    }

    fn is_rolled_back(&self, gen: u64) -> bool {
        self.rolled_back_gens.contains(&gen)
    }

    fn record_rolled_back(&mut self, gen: u64) {
        if gen == 0 || self.rolled_back_gens.contains(&gen) {
            return;
        }
        if self.rolled_back_gens.len() >= MAX_ROLLED_BACK_GENS {
            self.rolled_back_gens.pop_front();
        }
        self.rolled_back_gens.push_back(gen);
    }

    fn alloc_gen(&mut self) -> u64 {
        self.next_anchor_gen = self.next_anchor_gen.wrapping_add(1);
        if self.next_anchor_gen == 0 {
            self.next_anchor_gen = 1;
        }
        self.next_anchor_gen
    }

    fn read_for_session(&self, sid: &str) -> (Option<Vec<f32>>, Option<u64>) {
        if let Some(p) = self.pending.as_ref() {
            let dep_ok = p.dep_gen.is_none_or(|d| !self.is_rolled_back(d));
            if p.anchor.session_id == sid
                && p.anchor.is_valid()
                && !self.is_rolled_back(p.gen)
                && dep_ok
            {
                return (Some(p.anchor.latents.clone()), Some(p.gen));
            }
        }
        if let Some(c) = self.committed.as_ref() {
            if c.session_id == sid && c.is_valid() {
                return (Some(c.latents.clone()), None);
            }
        }
        (None, None)
    }

    fn publish_pending(&mut self, anchor: RollingLatentAnchor, dep_gen: Option<u64>) -> Option<u64> {
        if !anchor.is_valid() {
            return None;
        }
        if dep_gen.is_some_and(|d| self.is_rolled_back(d)) {
            return None;
        }
        let gen = self.alloc_gen();
        self.pending = Some(PendingRollingAnchor {
            gen,
            anchor,
            dep_gen,
        });
        Some(gen)
    }

    fn rollback(&mut self, my_gen: u64) {
        if my_gen == 0 {
            return;
        }
        self.record_rolled_back(my_gen);
        if let Some(p) = self.pending.as_ref() {
            if p.gen == my_gen || p.dep_gen == Some(my_gen) {
                let child_gen = p.gen;
                self.pending = None;
                if child_gen != my_gen {
                    self.record_rolled_back(child_gen);
                }
            }
        }
    }

    fn commit_clear(&mut self) {
        self.committed = None;
        if let Some(p) = self.pending.take() {
            self.record_rolled_back(p.gen);
        }
    }

    fn commit_set(
        &mut self,
        my_gen: Option<u64>,
        dep_gen: Option<u64>,
        candidate: RollingLatentAnchor,
    ) {
        let tainted = dep_gen.is_some_and(|d| self.is_rolled_back(d))
            || my_gen.is_some_and(|g| self.is_rolled_back(g));
        if let Some(g) = my_gen {
            if self.pending.as_ref().is_some_and(|p| p.gen == g) {
                self.pending = None;
            }
            if tainted {
                self.record_rolled_back(g);
            }
        }
        if tainted {
            return;
        }
        if candidate.is_valid() {
            self.committed = Some(candidate);
        }
    }

    #[cfg(test)]
    pub(crate) fn committed_ref(&self) -> Option<&RollingLatentAnchor> {
        self.committed.as_ref()
    }

    #[cfg(test)]
    pub(crate) fn pending_ref(&self) -> Option<&RollingLatentAnchor> {
        self.pending.as_ref().map(|p| &p.anchor)
    }
}

/// Trailing latent slice returned by a [`MusicRunner`] after a successful generation.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct RollingLatentTail {
    pub(crate) latents: Vec<f32>,
    pub(crate) frames: usize,
}

impl RollingLatentTail {
    pub(crate) fn from_full_latents(
        latents: &[f32],
        info_frames: usize,
        window_frames: Option<usize>,
    ) -> Option<Self> {
        if !latents.len().is_multiple_of(ROLLING_LATENT_DIM) || info_frames == 0 {
            return None;
        }
        let available_frames = (latents.len() / ROLLING_LATENT_DIM).min(info_frames);
        let max_by_window = window_frames.map_or(ROLLING_REF_FRAMES, |wf| wf / 2);
        let keep_frames = ROLLING_REF_FRAMES.min(available_frames).min(max_by_window);
        if keep_frames == 0 {
            return None;
        }
        let start_elem = (available_frames - keep_frames).checked_mul(ROLLING_LATENT_DIM)?;
        let end_elem = available_frames.checked_mul(ROLLING_LATENT_DIM)?;
        let tail = latents.get(start_elem..end_elem)?;
        if tail.iter().any(|v| !v.is_finite()) {
            return None;
        }
        Some(Self {
            latents: tail.to_vec(),
            frames: keep_frames,
        })
    }
}

fn normalized_rolling_session_id(raw: Option<&str>) -> Option<&str> {
    raw.map(str::trim).filter(|s| !s.is_empty())
}

pub const MUSIC_STAGE_ENCODING_TEXT: u8 = 0;
pub const MUSIC_STAGE_COMPOSING_LM: u8 = 1;
pub const MUSIC_STAGE_RENDERING_FLOW: u8 = 2;
pub const MUSIC_STAGE_DECODING_AUDIO: u8 = 3;
pub const MUSIC_STAGE_DONE: u8 = 4;

pub const MUSIC_FLAG_NPU_RELEASED: u8 = 1;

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
    pub dit_steps: Option<usize>,
    #[serde(default)]
    pub dit_cache: Option<u32>,
    #[serde(default)]
    pub loop_depth: Option<usize>,
    #[serde(default)]
    pub continue_rolling: bool,
    #[serde(default)]
    pub rolling_session_id: Option<String>,
}

impl MusicRequestParams {
    pub fn validate(&self) -> Result<(), TtsError> {
        if self.caption.trim().is_empty() {
            return Err(TtsError::InvalidArgument("caption must not be empty".into()));
        }
        if !self.duration_secs.is_finite() || !(2.0..=120.0).contains(&self.duration_secs) {
            return Err(TtsError::InvalidArgument(format!(
                "duration_secs {} must be finite and within [2.0, 120.0]",
                self.duration_secs
            )));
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
        if let Some(steps) = self.dit_steps {
            if !(1..=MAX_DIT_STEPS).contains(&steps) {
                return Err(TtsError::InvalidArgument(format!(
                    "dit_steps {steps} must be within 1..={MAX_DIT_STEPS}"
                )));
            }
        }
        if self.dit_cache.is_some_and(|c| c > 2) {
            return Err(TtsError::InvalidArgument("dit_cache must be 0..=2".into()));
        }
        if let Some(d) = self.loop_depth {
            if d != 1 && d != 2 {
                return Err(TtsError::InvalidArgument("loop_depth must be 1 or 2".into()));
            }
        }
        if let Some(sid) = &self.rolling_session_id {
            if sid.len() > MAX_ROLLING_SESSION_ID_BYTES {
                return Err(TtsError::InvalidArgument(format!(
                    "rolling_session_id exceeds {MAX_ROLLING_SESSION_ID_BYTES} bytes"
                )));
            }
        }
        Ok(())
    }

    pub fn self_check() -> Self {
        Self {
            caption: SELF_CHECK_CAPTION.to_string(),
            lyrics: String::new(),
            duration_secs: 10.0,
            bpm: Some(86),
            keyscale: None,
            timesignature: None,
            language: None,
            seed: 42,
            temperature: None,
            top_k: None,
            top_p: None,
            rep_penalty: None,
            dit_steps: None,
            dit_cache: None,
            loop_depth: None,
            continue_rolling: false,
            rolling_session_id: None,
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

/// Internal runner trait decoupled from `voice-ace` so `mock-backend` builds cleanly.
pub(crate) trait MusicRunner: Send + Sync {
    fn run_streaming(
        &self,
        params: &MusicRequestParams,
        initial_reference: Option<&[f32]>,
        cancel: &CancelToken,
        on_progress: &mut dyn FnMut(u8, u32, u32),
        on_pcm_f32: &mut dyn FnMut(&[f32]),
    ) -> Result<Option<RollingLatentTail>, TtsError>;

    fn run_streaming_with_hooks(
        &self,
        params: &MusicRequestParams,
        initial_reference: Option<&[f32]>,
        cancel: &CancelToken,
        on_progress: &mut dyn FnMut(u8, u32, u32),
        on_pcm_f32: &mut dyn FnMut(&[f32]),
        _on_npu_released: &mut dyn FnMut(&[f32]),
    ) -> Result<Option<RollingLatentTail>, TtsError> {
        self.run_streaming(params, initial_reference, cancel, on_progress, on_pcm_f32)
    }

    fn window_frames(&self) -> Option<usize> {
        None
    }
}

#[cfg(any(feature = "ace", test))]
pub(crate) struct AceRunnerAdapter(pub(crate) Arc<dyn voice_ace::AceMusicRunner>);

#[cfg(any(feature = "ace", test))]
impl MusicRunner for AceRunnerAdapter {
    fn run_streaming(
        &self,
        params: &MusicRequestParams,
        initial_reference: Option<&[f32]>,
        cancel: &CancelToken,
        on_progress: &mut dyn FnMut(u8, u32, u32),
        on_pcm_f32: &mut dyn FnMut(&[f32]),
    ) -> Result<Option<RollingLatentTail>, TtsError> {
        self.run_streaming_with_hooks(
            params,
            initial_reference,
            cancel,
            on_progress,
            on_pcm_f32,
            &mut |_| {},
        )
    }

    fn run_streaming_with_hooks(
        &self,
        params: &MusicRequestParams,
        initial_reference: Option<&[f32]>,
        cancel: &CancelToken,
        on_progress: &mut dyn FnMut(u8, u32, u32),
        on_pcm_f32: &mut dyn FnMut(&[f32]),
        on_npu_released: &mut dyn FnMut(&[f32]),
    ) -> Result<Option<RollingLatentTail>, TtsError> {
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
        let window_frames = self.0.window_frames();
        // Forward valid bounded references straight to AceMusicPipeline, which validates and
        // clamps against actual post-LM token count (handling early EOS cleanly).
        let validated_ref = initial_reference.and_then(|ref_lat| {
            if !ref_lat.len().is_multiple_of(ROLLING_LATENT_DIM) || ref_lat.is_empty() {
                return None;
            }
            let ref_frames = ref_lat.len() / ROLLING_LATENT_DIM;
            if ref_frames > ROLLING_REF_FRAMES || ref_lat.iter().any(|v| !v.is_finite()) {
                return None;
            }
            Some(ref_lat.to_vec())
        });
        let req = voice_ace::MusicRequest {
            prompt: voice_ace::frontend::SongPrompt {
                caption: params.caption.clone(),
                lyrics: params.lyrics.clone(),
                duration_secs: params.duration_secs,
                bpm: params.bpm,
                keyscale: params.keyscale.clone(),
                timesignature: params.timesignature.clone(),
                language: params.language.clone(),
            },
            seed: params.seed,
            sample_params,
            dit_steps: params.dit_steps,
            dit_cache: params.dit_cache,
            loop_depth: params.loop_depth,
            initial_reference_latents: validated_ref,
        };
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
        let info = self.0.generate_streaming_with_hooks(
            &req,
            cancel,
            &mut prog_cb,
            on_pcm_f32,
            on_npu_released,
        )?;
        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }
        let tail = if normalized_rolling_session_id(params.rolling_session_id.as_deref()).is_some()
        {
            RollingLatentTail::from_full_latents(&info.latents, info.frames, window_frames)
        } else {
            None
        };
        Ok(tail)
    }

    fn window_frames(&self) -> Option<usize> {
        self.0.window_frames()
    }
}

enum RollingAnchorUpdate {
    Preserve,
    Clear,
    Set {
        my_gen: Option<u64>,
        dep_gen: Option<u64>,
        candidate: RollingLatentAnchor,
    },
}

enum MusicStreamMsg {
    Pcm(Vec<u8>),
    Err(TtsError),
    Eof(RollingAnchorUpdate),
}

struct MusicReaderState {
    rx: Option<Receiver<MusicStreamMsg>>,
    rolling_anchor: Option<Arc<Mutex<RollingAnchorState>>>,
    pending: Vec<u8>,
    pending_off: usize,
    finished: bool,
    eof_committed: bool,
}

/// Opaque Pull-mode 48 kHz stereo music generation stream.
///
/// Field declaration order guarantees `reader` and `worker` drop BEFORE `_lease`, so the worker
/// thread exits completely before releasing exclusive NPU ownership.
pub struct MusicStreamHandle {
    reader: Mutex<MusicReaderState>,
    cancel: CancelToken,
    progress: Arc<Mutex<BellbirdMusicProgress>>,
    published_gen: Arc<AtomicU64>,
    worker: Option<JoinHandle<()>>,
    _lease: Option<NpuLeaseGuard>,
}

impl MusicStreamHandle {
    pub(crate) fn spawn(
        runner: Arc<dyn MusicRunner>,
        params: MusicRequestParams,
        cancel: CancelToken,
        rolling_anchor: Option<Arc<Mutex<RollingAnchorState>>>,
        lease: Option<NpuLeaseGuard>,
    ) -> Result<Self, TtsError> {
        let (tx, rx) = mpsc::sync_channel::<MusicStreamMsg>(MUSIC_CHANNEL_DEPTH);
        let progress = Arc::new(Mutex::new(BellbirdMusicProgress::default()));
        let published_gen = Arc::new(AtomicU64::new(0));
        let worker_progress = Arc::clone(&progress);
        let worker_published_gen = Arc::clone(&published_gen);
        let worker_anchor_arc = rolling_anchor.as_ref().map(Arc::clone);
        let worker_cancel = cancel.clone();
        let active_sid = normalized_rolling_session_id(params.rolling_session_id.as_deref())
            .map(str::to_owned);
        let clear_on_eof =
            rolling_anchor.is_some() && !params.continue_rolling && active_sid.is_none();
        // P1-4: Read-only snapshot in spawn(); prefer valid speculative pending anchor
        // over committed anchor within the same rolling_session_id.
        let (initial_reference, dep_gen) = if params.continue_rolling {
            match (&rolling_anchor, active_sid.as_deref()) {
                (Some(anchor_arc), Some(sid)) => anchor_arc
                    .lock()
                    .map(|guard| guard.read_for_session(sid))
                    .unwrap_or((None, None)),
                _ => (None, None),
            }
        } else {
            (None, None)
        };

        let worker_has_anchor = worker_anchor_arc.is_some();
        let window_frames_hook = runner.window_frames();
        let worker = std::thread::Builder::new()
            .name("bellbird-music".into())
            .spawn(move || {
                let mut on_progress = |stage: u8, current: u32, total: u32| {
                    if let Ok(mut guard) = worker_progress.lock() {
                        guard.stage = stage;
                        guard.current = current;
                        guard.total = total;
                    }
                };
                let mut aborted_send = false;
                let mut on_pcm_f32 = |samples: &[f32]| {
                    if aborted_send || worker_cancel.is_cancelled() {
                        return;
                    }
                    let mut bytes = Vec::with_capacity(samples.len() * 2);
                    f32_stereo_to_pcm16_le(samples, &mut bytes);
                    if bytes.is_empty() {
                        return;
                    }
                    let added_samples = (bytes.len() / 2) as u64;
                    if tx.send(MusicStreamMsg::Pcm(bytes)).is_err() {
                        aborted_send = true;
                        worker_cancel.cancel();
                        return;
                    }
                    if let Ok(mut guard) = worker_progress.lock() {
                        guard.emitted_samples =
                            guard.emitted_samples.saturating_add(added_samples);
                    }
                };
                let mut published_candidate: Option<RollingLatentAnchor> = None;
                let mut on_npu_released = |latents: &[f32]| {
                    if worker_cancel.is_cancelled() {
                        return;
                    }
                    // Publish speculative pending anchor BEFORE setting NPU_RELEASED so any
                    // stream spawned immediately upon observing the flag sees the tail anchor.
                    if let (Some(anchor_arc), Some(sid)) =
                        (worker_anchor_arc.as_ref(), active_sid.as_deref())
                    {
                        if let Some(tail) = RollingLatentTail::from_full_latents(
                            latents,
                            latents.len() / ROLLING_LATENT_DIM,
                            window_frames_hook,
                        ) {
                            let candidate = RollingLatentAnchor {
                                session_id: sid.to_owned(),
                                latents: tail.latents,
                                frames: tail.frames,
                            };
                            if candidate.is_valid() {
                                if let Ok(mut guard) = anchor_arc.lock() {
                                    if !worker_cancel.is_cancelled() {
                                        if let Some(gen) =
                                            guard.publish_pending(candidate.clone(), dep_gen)
                                        {
                                            worker_published_gen.store(gen, Ordering::Release);
                                            published_candidate = Some(candidate);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if !worker_cancel.is_cancelled() {
                        if let Ok(mut guard) = worker_progress.lock() {
                            guard.flags |= MUSIC_FLAG_NPU_RELEASED;
                        }
                    }
                };
                let res = runner.run_streaming_with_hooks(
                    &params,
                    initial_reference.as_deref(),
                    &worker_cancel,
                    &mut on_progress,
                    &mut on_pcm_f32,
                    &mut on_npu_released,
                );
                let rollback_pending = || {
                    let g = worker_published_gen.load(Ordering::Acquire);
                    if g != 0 {
                        if let Some(anchor_arc) = worker_anchor_arc.as_ref() {
                            if let Ok(mut guard) = anchor_arc.lock() {
                                guard.rollback(g);
                            }
                        }
                    }
                };
                match res {
                    Ok(tail_opt) if !worker_cancel.is_cancelled() => {
                        let my_gen = match worker_published_gen.load(Ordering::Acquire) {
                            0 => None,
                            g => Some(g),
                        };
                        let update = if !worker_has_anchor {
                            RollingAnchorUpdate::Preserve
                        } else if clear_on_eof {
                            RollingAnchorUpdate::Clear
                        } else if let Some(sid) = active_sid.as_ref() {
                            let candidate = tail_opt
                                .map(|tail| RollingLatentAnchor {
                                    session_id: sid.clone(),
                                    latents: tail.latents,
                                    frames: tail.frames,
                                })
                                .filter(RollingLatentAnchor::is_valid)
                                .or_else(|| published_candidate.take());
                            match candidate {
                                Some(cand) => RollingAnchorUpdate::Set {
                                    my_gen,
                                    dep_gen,
                                    candidate: cand,
                                },
                                None => RollingAnchorUpdate::Preserve,
                            }
                        } else {
                            RollingAnchorUpdate::Preserve
                        };
                        if let Ok(mut guard) = worker_progress.lock() {
                            guard.stage = MUSIC_STAGE_DONE;
                            if guard.total > 0 {
                                guard.current = guard.total;
                            }
                        }
                        let _ = tx.send(MusicStreamMsg::Eof(update));
                    }
                    Ok(_) => {
                        rollback_pending();
                        let _ = tx.send(MusicStreamMsg::Err(TtsError::Cancelled));
                    }
                    Err(err) => {
                        rollback_pending();
                        let _ = tx.send(MusicStreamMsg::Err(err));
                    }
                }
            })
            .map_err(|e| TtsError::Internal(format!("spawn music worker failed: {e}")))?;

        Ok(Self {
            reader: Mutex::new(MusicReaderState {
                rx: Some(rx),
                rolling_anchor,
                pending: Vec::new(),
                pending_off: 0,
                finished: false,
                eof_committed: false,
            }),
            cancel,
            progress,
            published_gen,
            worker: Some(worker),
            _lease: lease,
        })
    }

    fn rollback_if_uncommitted(&self, reader: &MusicReaderState) {
        if reader.eof_committed {
            return;
        }
        let g = self.published_gen.load(Ordering::Acquire);
        if g == 0 {
            return;
        }
        if let Some(anchor_arc) = reader.rolling_anchor.as_ref() {
            if let Ok(mut guard) = anchor_arc.lock() {
                guard.rollback(g);
            }
        }
    }

    pub fn progress(&self) -> BellbirdMusicProgress {
        self.progress
            .lock()
            .map(|g| *g)
            .unwrap_or_default()
    }

    /// Pull 48 kHz stereo PCM16 LE bytes using interior mutability (`&self`) so concurrent
    /// `progress(&self)` polling never creates overlapping `&mut`/`&` borrows across FFI.
    pub fn read_pcm_into(&self, out_buf: &mut [u8]) -> Result<Option<ChunkMeta>, TtsError> {
        if out_buf.len() < MUSIC_FRAME_BYTES {
            return Err(TtsError::InvalidArgument(
                "out_buf must hold at least one stereo PCM16 frame (4 bytes)".into(),
            ));
        }
        let mut reader = self
            .reader
            .lock()
            .map_err(|_| TtsError::Internal("music reader mutex poisoned".into()))?;
        if reader.finished {
            return Ok(None);
        }
        if self.cancel.is_cancelled() {
            reader.finished = true;
            self.rollback_if_uncommitted(&reader);
            return Err(TtsError::Cancelled);
        }
        let max_bytes = (out_buf.len() / MUSIC_FRAME_BYTES) * MUSIC_FRAME_BYTES;
        let mut written = 0usize;

        while written < max_bytes {
            let avail = reader.pending.len().saturating_sub(reader.pending_off);
            if avail > 0 {
                let take = (max_bytes - written).min(avail);
                let aligned_take = (take / MUSIC_FRAME_BYTES) * MUSIC_FRAME_BYTES;
                if aligned_take == 0 {
                    break;
                }
                let off = reader.pending_off;
                out_buf[written..written + aligned_take]
                    .copy_from_slice(&reader.pending[off..off + aligned_take]);
                reader.pending_off += aligned_take;
                written += aligned_take;
                if reader.pending_off >= reader.pending.len() {
                    reader.pending.clear();
                    reader.pending_off = 0;
                }
                continue;
            }
            if written > 0 {
                // Return already-buffered bytes immediately for low latency.
                break;
            }
            let Some(rx) = reader.rx.as_ref() else {
                reader.finished = true;
                return Ok(None);
            };
            match rx.recv() {
                Ok(MusicStreamMsg::Pcm(chunk)) => {
                    if self.cancel.is_cancelled() {
                        reader.finished = true;
                        self.rollback_if_uncommitted(&reader);
                        return Err(TtsError::Cancelled);
                    }
                    reader.pending = chunk;
                    reader.pending_off = 0;
                }
                Ok(MusicStreamMsg::Err(err)) => {
                    reader.finished = true;
                    self.rollback_if_uncommitted(&reader);
                    return Err(err);
                }
                Ok(MusicStreamMsg::Eof(update)) => {
                    reader.finished = true;
                    if self.cancel.is_cancelled() {
                        self.rollback_if_uncommitted(&reader);
                        return Err(TtsError::Cancelled);
                    }
                    // P1-4: Commit rolling anchor mutation strictly upon clean EOF consumption.
                    if let Some(anchor_arc) = reader.rolling_anchor.as_ref() {
                        match update {
                            RollingAnchorUpdate::Preserve => {}
                            RollingAnchorUpdate::Clear => {
                                if let Ok(mut guard) = anchor_arc.lock() {
                                    guard.commit_clear();
                                }
                            }
                            RollingAnchorUpdate::Set {
                                my_gen,
                                dep_gen,
                                candidate,
                            } => {
                                if let Ok(mut guard) = anchor_arc.lock() {
                                    guard.commit_set(my_gen, dep_gen, candidate);
                                }
                            }
                        }
                    }
                    reader.eof_committed = true;
                    return Ok(None);
                }
                Err(_) => {
                    reader.finished = true;
                    self.rollback_if_uncommitted(&reader);
                    return Err(if self.cancel.is_cancelled() {
                        TtsError::Cancelled
                    } else {
                        TtsError::Internal("music worker terminated unexpectedly".into())
                    });
                }
            }
        }

        if self.cancel.is_cancelled() {
            reader.finished = true;
            self.rollback_if_uncommitted(&reader);
            return Err(TtsError::Cancelled);
        }
        let bytes_written = u32::try_from(written).unwrap_or(u32::MAX);
        Ok(Some(ChunkMeta {
            bytes_written,
            is_final: false,
        }))
    }
}

impl Drop for MusicStreamHandle {
    fn drop(&mut self) {
        self.cancel.cancel();
        // Drop receiver BEFORE joining worker so a full sync_channel can never deadlock.
        if let Ok(mut reader) = self.reader.lock() {
            drop(reader.rx.take());
        }
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
        if let Ok(reader) = self.reader.lock() {
            self.rollback_if_uncommitted(&reader);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CString;
    use std::ptr;
    use std::sync::atomic::AtomicBool;

    use crate::ffi::{
        bellbird_model_modality, bellbird_music_get_progress, bellbird_music_open_self_check,
        bellbird_music_open_stream, bellbird_music_read_pcm_into, bellbird_music_stream_free,
        VoiceChunkMeta, VoiceStatus,
    };
    use crate::{
        current_engine, is_htp_active, list_voices, output_sample_rate, runtime, unload_model,
        DefaultMusicBinding, ModelModality, ModelSourceKey, DEFAULT_MUSIC_SLOT, DEFAULT_TTS_SLOT,
        INIT_MUTEX, TEST_GLOBAL_SERVICE_LOCK,
    };
    use voice_runtime::{LoadedModel, MemoryFootprint, NpuPolicy, ResidencyState};

    struct DummyMusicModel {
        healthy: AtomicBool,
    }
    impl LoadedModel for DummyMusicModel {
        fn model_id(&self) -> &str { "dummy-ace" }
        fn arch(&self) -> &str { "ace_music" }
        fn npu_policy(&self) -> NpuPolicy { NpuPolicy::ExclusiveNpu }
        fn residency(&self) -> ResidencyState { ResidencyState::Active }
        fn memory_footprint(&self) -> MemoryFootprint { MemoryFootprint::default() }
        fn park_npu(&self) -> Result<(), TtsError> { Ok(()) }
        fn activate_npu(&self) -> Result<(), TtsError> { Ok(()) }
        fn is_healthy(&self) -> bool { self.healthy.load(std::sync::atomic::Ordering::Acquire) }
        fn as_any(&self) -> &dyn std::any::Any { self }
        fn into_any_arc(self: Arc<Self>) -> Arc<dyn std::any::Any + Send + Sync> { self }
    }

    struct FakeMusicRunner {
        chunks: usize,
        chunk_frames: usize,
        wait_cancel: bool,
        seen_caption: Mutex<String>,
        seen_ref: Mutex<Option<Vec<f32>>>,
        emit_tail: Option<RollingLatentTail>,
    }
    impl MusicRunner for FakeMusicRunner {
        fn run_streaming(
            &self,
            params: &MusicRequestParams,
            initial_reference: Option<&[f32]>,
            cancel: &CancelToken,
            on_progress: &mut dyn FnMut(u8, u32, u32),
            on_pcm_f32: &mut dyn FnMut(&[f32]),
        ) -> Result<Option<RollingLatentTail>, TtsError> {
            *self.seen_caption.lock().unwrap() = params.caption.clone();
            *self.seen_ref.lock().unwrap() = initial_reference.map(|r| r.to_vec());
            on_progress(MUSIC_STAGE_ENCODING_TEXT, 2, 2);
            on_progress(MUSIC_STAGE_COMPOSING_LM, 1, 4);
            if self.wait_cancel {
                while !cancel.is_cancelled() {
                    std::thread::sleep(std::time::Duration::from_millis(5));
                }
                return Err(TtsError::Cancelled);
            }
            let buf = vec![0.5f32; self.chunk_frames * 2];
            for i in 0..self.chunks {
                if cancel.is_cancelled() {
                    return Err(TtsError::Cancelled);
                }
                on_progress(MUSIC_STAGE_DECODING_AUDIO, (i + 1) as u32, self.chunks as u32);
                on_pcm_f32(&buf);
            }
            Ok(self.emit_tail.clone())
        }
    }

    #[test]
    fn request_json_validation_and_pcm_conversion() {
        assert!(parse_music_request_json(r#"{"caption":"lofi","duration_secs":10.0}"#).is_ok());
        assert!(parse_music_request_json(r#"{"caption":"lofi","duration_secs":10.0,"bpm":90}"#).is_ok());
        assert!(parse_music_request_json(r#"{"caption":"lofi","duration_secs":10.0,"bpm":0}"#).is_err());
        assert!(parse_music_request_json(r#"{"caption":"  ","duration_secs":10.0}"#).is_err());
        assert!(parse_music_request_json(r#"{"caption":"lofi","duration_secs":1.9}"#).is_err());
        assert!(parse_music_request_json(r#"{"caption":"lofi","duration_secs":120.1}"#).is_err());
        assert!(parse_music_request_json(r#"{"caption":"lofi","duration_secs":10.0,"dit_steps":0}"#).is_err());
        assert!(parse_music_request_json(r#"{"caption":"lofi","duration_secs":10.0,"dit_steps":65}"#).is_err());
        assert!(parse_music_request_json(r#"{"caption":"lofi","duration_secs":10.0,"dit_steps":1}"#).is_ok());
        assert!(parse_music_request_json(r#"{"caption":"lofi","duration_secs":10.0,"dit_steps":64}"#).is_ok());
        assert!(parse_music_request_json(r#"{"caption":"lofi","duration_secs":10.0,"dit_cache":3}"#).is_err());
        assert!(parse_music_request_json(r#"{"caption":"lofi","duration_secs":10.0,"loop_depth":3}"#).is_err());
        let huge = format!(r#"{{"caption":"{}","duration_secs":10.0}}"#, "a".repeat(MAX_MUSIC_REQUEST_JSON_BYTES));
        assert!(parse_music_request_json(&huge).is_err());
        let long_sid = format!(
            r#"{{"caption":"lofi","duration_secs":10.0,"rolling_session_id":"{}"}}"#,
            "s".repeat(MAX_ROLLING_SESSION_ID_BYTES + 1)
        );
        assert!(parse_music_request_json(&long_sid).is_err());
        let ok_sid = format!(
            r#"{{"caption":"lofi","duration_secs":10.0,"continue_rolling":true,"rolling_session_id":"{}"}}"#,
            "s".repeat(MAX_ROLLING_SESSION_ID_BYTES)
        );
        assert!(parse_music_request_json(&ok_sid).is_ok());

        let mut out = Vec::new();
        // Includes clipping bounds, NaN safety, and dangling odd sample drop.
        f32_stereo_to_pcm16_le(&[2.0, -2.0, f32::NAN, 0.5, 0.25], &mut out);
        assert_eq!(out.len(), 8);
        let s = |i: usize| i16::from_le_bytes([out[i * 2], out[i * 2 + 1]]);
        assert_eq!((s(0), s(1), s(2)), (32767, -32767, 0));
        assert!(s(3) > 16380);
    }

    #[test]
    fn music_modality_routing_alignment_progress_cancel_and_self_check() {
        let _serial = TEST_GLOBAL_SERVICE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let prev_tts = {
            let _init = INIT_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
            DEFAULT_TTS_SLOT.write().unwrap_or_else(|e| e.into_inner()).take()
        };
        let prev_music = {
            let _init = INIT_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
            DEFAULT_MUSIC_SLOT.write().unwrap_or_else(|e| e.into_inner()).take()
        };

        let model = Arc::new(DummyMusicModel { healthy: AtomicBool::new(true) });
        let protected = runtime().register_protected(Arc::clone(&model) as Arc<dyn LoadedModel>).unwrap();
        let handle_id = protected.handle();
        let runner = Arc::new(FakeMusicRunner {
            chunks: 3,
            chunk_frames: 6,
            wait_cancel: false,
            seen_caption: Mutex::new(String::new()),
            seen_ref: Mutex::new(None),
            emit_tail: None,
        });
        {
            let mut slot = DEFAULT_MUSIC_SLOT.write().unwrap_or_else(|e| e.into_inner());
            *slot = Some(DefaultMusicBinding {
                protected,
                model: Arc::clone(&model) as Arc<dyn LoadedModel>,
                runner: Arc::clone(&runner) as Arc<dyn MusicRunner>,
                rolling_anchor: Arc::new(Mutex::new(RollingAnchorState::default())),
                thermal: runtime().thermal().clone(),
                source: ModelSourceKey::Path("ace_test.qtts".into()),
            });
        }

        assert_eq!(bellbird_model_modality(), ModelModality::Music as u8);
        assert_eq!(output_sample_rate(), MUSIC_SAMPLE_RATE);
        assert!(is_htp_active());
        assert!(list_voices().is_empty());
        assert!(matches!(current_engine(), Err(TtsError::InvalidModel(msg)) if msg.contains("music")));

        model.healthy.store(false, std::sync::atomic::Ordering::Release);
        assert!(!is_htp_active());
        model.healthy.store(true, std::sync::atomic::Ordering::Release);

        // Open stream via C-ABI and read with odd buffer length (10 bytes -> aligned to 8 bytes).
        let req_json = CString::new(r#"{"caption":"night rain piano","duration_secs":8.0,"bpm":90}"#).unwrap();
        let mut h: *mut MusicStreamHandle = ptr::null_mut();
        unsafe {
            assert_eq!(bellbird_music_open_stream(req_json.as_ptr(), ptr::null(), &mut h), VoiceStatus::Ok);
            assert!(!h.is_null());

            // Buffer < 4 bytes rejected.
            let mut tiny = [0u8; 3];
            let mut meta = VoiceChunkMeta { bytes_written: 9, is_final: 1 };
            assert_eq!(bellbird_music_read_pcm_into(h, tiny.as_mut_ptr(), tiny.len(), &mut meta), VoiceStatus::ErrInvalidArg);
            assert_eq!((meta.bytes_written, meta.is_final), (0, 0));

            let mut buf = [0u8; 10];
            let mut total_bytes = 0usize;
            loop {
                let st = bellbird_music_read_pcm_into(h, buf.as_mut_ptr(), buf.len(), &mut meta);
                assert_eq!(st, VoiceStatus::Ok);
                assert_eq!(meta.bytes_written as usize % MUSIC_FRAME_BYTES, 0);
                total_bytes += meta.bytes_written as usize;
                if meta.is_final != 0 {
                    break;
                }
            }
            assert_eq!(total_bytes, 3 * 6 * MUSIC_FRAME_BYTES);
            let mut prog = BellbirdMusicProgress::default();
            assert_eq!(bellbird_music_get_progress(h, &mut prog), VoiceStatus::Ok);
            assert_eq!(prog.stage, MUSIC_STAGE_DONE);
            assert_eq!(prog.emitted_samples, (3 * 6 * 2) as u64);
            bellbird_music_stream_free(h);
        }

        // Verify self-check uses fixed public caption.
        unsafe {
            let mut sc: *mut MusicStreamHandle = ptr::null_mut();
            assert_eq!(bellbird_music_open_self_check(ptr::null(), &mut sc), VoiceStatus::Ok);
            let mut buf = [0u8; 64];
            let mut meta = VoiceChunkMeta { bytes_written: 0, is_final: 0 };
            while meta.is_final == 0 {
                assert_eq!(bellbird_music_read_pcm_into(sc, buf.as_mut_ptr(), buf.len(), &mut meta), VoiceStatus::Ok);
            }
            bellbird_music_stream_free(sc);
        }
        assert_eq!(runner.seen_caption.lock().unwrap().as_str(), SELF_CHECK_CAPTION);

        // Unload clears DEFAULT_MUSIC_SLOT cleanly.
        unload_model(handle_id).unwrap();
        assert_eq!(bellbird_model_modality(), ModelModality::Unknown as u8);
        assert_eq!(output_sample_rate(), 0);

        // Cancellation test with waiting worker.
        let cancel_model = Arc::new(DummyMusicModel { healthy: AtomicBool::new(true) });
        let cancel_prot = runtime().register_protected(Arc::clone(&cancel_model) as Arc<dyn LoadedModel>).unwrap();
        let cancel_hid = cancel_prot.handle();
        let cancel_runner = Arc::new(FakeMusicRunner {
            chunks: 1,
            chunk_frames: 4,
            wait_cancel: true,
            seen_caption: Mutex::new(String::new()),
            seen_ref: Mutex::new(None),
            emit_tail: None,
        });
        {
            let mut slot = DEFAULT_MUSIC_SLOT.write().unwrap_or_else(|e| e.into_inner());
            *slot = Some(DefaultMusicBinding {
                protected: cancel_prot,
                model: cancel_model,
                runner: cancel_runner,
                rolling_anchor: Arc::new(Mutex::new(RollingAnchorState::default())),
                thermal: runtime().thermal().clone(),
                source: ModelSourceKey::Path("ace_cancel.qtts".into()),
            });
        }
        let tok = CancelToken::new();
        let s = crate::open_music_stream(MusicRequestParams::self_check(), tok.clone()).unwrap();
        tok.cancel();
        let mut buf = [0u8; 16];
        assert_eq!(s.read_pcm_into(&mut buf).unwrap_err(), TtsError::Cancelled);
        drop(s);
        unload_model(cancel_hid).unwrap();

        if let Some(binding) = prev_music {
            *DEFAULT_MUSIC_SLOT.write().unwrap_or_else(|e| e.into_inner()) = Some(binding);
        }
        if let Some(binding) = prev_tts {
            *DEFAULT_TTS_SLOT.write().unwrap_or_else(|e| e.into_inner()) = Some(binding);
        }
    }

    #[test]
    fn ace_runner_adapter_maps_stages_and_audio() {
        struct MockAce;
        impl voice_ace::AceMusicRunner for MockAce {
            fn generate_streaming(
                &self,
                req: &voice_ace::MusicRequest,
                _cancel: &CancelToken,
                on_progress: &mut dyn FnMut(voice_ace::MusicProgress),
                on_pcm_chunk: &mut dyn FnMut(&[f32]),
            ) -> Result<voice_ace::GeneratedSongInfo, TtsError> {
                assert_eq!(req.prompt.caption, "test synth");
                on_progress(voice_ace::MusicProgress {
                    stage: voice_ace::MusicStage::RenderingFlow,
                    current: 2,
                    total: 5,
                });
                on_pcm_chunk(&[0.25, -0.25]);
                Ok(voice_ace::GeneratedSongInfo {
                    sample_rate: MUSIC_SAMPLE_RATE,
                    channels: 2,
                    frames: 1,
                    total_samples: 2,
                    music_tokens: vec![],
                    latents: vec![],
                    timings: voice_ace::StageTimings::default(),
                    resolved_language: "en".into(),
                })
            }
        }
        let adapter = AceRunnerAdapter(Arc::new(MockAce));
        let params = parse_music_request_json(r#"{"caption":"test synth","duration_secs":4.0}"#).unwrap();
        let (mut seen_stage, mut seen_pcm) = (None, 0usize);
        adapter
            .run_streaming(
                &params,
                None,
                &CancelToken::new(),
                &mut |st, cur, tot| seen_stage = Some((st, cur, tot)),
                &mut |pcm| seen_pcm += pcm.len(),
            )
            .unwrap();
        assert_eq!(seen_stage, Some((MUSIC_STAGE_RENDERING_FLOW, 2, 5)));
        assert_eq!(seen_pcm, 2);
    }

    #[test]
    fn worker_panic_returns_internal_error_instead_of_eof() {
        struct PanicRunner;
        impl MusicRunner for PanicRunner {
            fn run_streaming(
                &self,
                _params: &MusicRequestParams,
                _initial_reference: Option<&[f32]>,
                _cancel: &CancelToken,
                _on_progress: &mut dyn FnMut(u8, u32, u32),
                _on_pcm_f32: &mut dyn FnMut(&[f32]),
            ) -> Result<Option<RollingLatentTail>, TtsError> {
                panic!("simulated worker crash");
            }
        }
        let handle = MusicStreamHandle::spawn(
            Arc::new(PanicRunner),
            MusicRequestParams::self_check(),
            CancelToken::new(),
            None,
            None,
        )
        .unwrap();
        let mut buf = [0u8; 16];
        let err = handle.read_pcm_into(&mut buf).unwrap_err();
        assert!(matches!(err, TtsError::Internal(msg) if msg.contains("unexpectedly")));
    }

    #[test]
    fn concurrent_read_and_progress_poll_are_consistent_and_deadlock_free() {
        struct SlowChunkRunner;
        impl MusicRunner for SlowChunkRunner {
            fn run_streaming(
                &self,
                _params: &MusicRequestParams,
                _initial_reference: Option<&[f32]>,
                _cancel: &CancelToken,
                on_progress: &mut dyn FnMut(u8, u32, u32),
                on_pcm_f32: &mut dyn FnMut(&[f32]),
            ) -> Result<Option<RollingLatentTail>, TtsError> {
                let pcm = vec![0.25f32; 8 * 2];
                for i in 0..6u32 {
                    on_progress(MUSIC_STAGE_DECODING_AUDIO, i + 1, 6);
                    on_pcm_f32(&pcm);
                    std::thread::sleep(std::time::Duration::from_millis(5));
                }
                Ok(None)
            }
        }
        let handle = Arc::new(
            MusicStreamHandle::spawn(
                Arc::new(SlowChunkRunner),
                MusicRequestParams::self_check(),
                CancelToken::new(),
                None,
                None,
            )
            .unwrap(),
        );
        let done = Arc::new(AtomicBool::new(false));
        let poll_handle = Arc::clone(&handle);
        let poll_done = Arc::clone(&done);
        let poller = std::thread::spawn(move || {
            let mut max_emitted = 0u64;
            while !poll_done.load(std::sync::atomic::Ordering::Acquire) {
                let p = poll_handle.progress();
                assert!(p.emitted_samples >= max_emitted);
                max_emitted = p.emitted_samples;
                std::thread::yield_now();
            }
            max_emitted
        });
        let mut total_bytes = 0usize;
        let mut buf = [0u8; 32];
        while let Some(meta) = handle.read_pcm_into(&mut buf).unwrap() {
            total_bytes += meta.bytes_written as usize;
        }
        done.store(true, std::sync::atomic::Ordering::Release);
        let _ = poller.join().unwrap();
        let final_prog = handle.progress();
        assert_eq!(total_bytes, 6 * 8 * MUSIC_FRAME_BYTES);
        assert_eq!(final_prog.stage, MUSIC_STAGE_DONE);
        assert_eq!(final_prog.emitted_samples, (6 * 8 * 2) as u64);
    }

    #[test]
    fn rolling_latent_anchor_reuses_same_session_isolates_switch_self_check_and_unload() {
        let _serial = TEST_GLOBAL_SERVICE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let prev_tts = {
            let _init = INIT_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
            DEFAULT_TTS_SLOT.write().unwrap_or_else(|e| e.into_inner()).take()
        };
        let prev_music = {
            let _init = INIT_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
            DEFAULT_MUSIC_SLOT.write().unwrap_or_else(|e| e.into_inner()).take()
        };

        let anchor_arc = Arc::new(Mutex::new(RollingAnchorState::default()));
        let model = Arc::new(DummyMusicModel { healthy: AtomicBool::new(true) });
        let protected = runtime()
            .register_protected(Arc::clone(&model) as Arc<dyn LoadedModel>)
            .unwrap();
        let handle_id = protected.handle();
        let tail_latents = vec![0.25f32; 4 * ROLLING_LATENT_DIM];
        let runner = Arc::new(FakeMusicRunner {
            chunks: 1,
            chunk_frames: 4,
            wait_cancel: false,
            seen_caption: Mutex::new(String::new()),
            seen_ref: Mutex::new(None),
            emit_tail: Some(RollingLatentTail {
                latents: tail_latents.clone(),
                frames: 4,
            }),
        });
        {
            let mut slot = DEFAULT_MUSIC_SLOT.write().unwrap_or_else(|e| e.into_inner());
            *slot = Some(DefaultMusicBinding {
                protected,
                model: Arc::clone(&model) as Arc<dyn LoadedModel>,
                runner: Arc::clone(&runner) as Arc<dyn MusicRunner>,
                rolling_anchor: Arc::clone(&anchor_arc),
                thermal: runtime().thermal().clone(),
                source: ModelSourceKey::Path("ace_rolling.qtts".into()),
            });
        }

        let drain = |handle: MusicStreamHandle| {
            let mut buf = [0u8; 64];
            while handle.read_pcm_into(&mut buf).unwrap().is_some() {}
        };

        // 1. Segment 1 with rolling_session_id = "s1", continue_rolling = false: no input ref, saves tail.
        let p1 = parse_music_request_json(
            r#"{"caption":"lofi","duration_secs":10.0,"continue_rolling":false,"rolling_session_id":"s1"}"#,
        )
        .unwrap();
        drain(crate::open_music_stream(p1, CancelToken::new()).unwrap());
        assert!(runner.seen_ref.lock().unwrap().is_none());
        assert_eq!(
            anchor_arc.lock().unwrap().committed_ref().map(|a| (a.session_id.as_str(), a.frames)),
            Some(("s1", 4))
        );

        // 2. Segment 2 with same session_id = "s1" & continue_rolling = true: receives tail.
        let p2 = parse_music_request_json(
            r#"{"caption":"lofi","duration_secs":10.0,"continue_rolling":true,"rolling_session_id":"s1"}"#,
        )
        .unwrap();
        drain(crate::open_music_stream(p2, CancelToken::new()).unwrap());
        assert_eq!(runner.seen_ref.lock().unwrap().as_deref(), Some(tail_latents.as_slice()));

        // 3. Self-check never reads nor mutates RollingLatentAnchor.
        drain(crate::open_music_self_check(CancelToken::new()).unwrap());
        assert!(runner.seen_ref.lock().unwrap().is_none());
        assert_eq!(
            anchor_arc.lock().unwrap().committed_ref().map(|a| a.session_id.as_str()),
            Some("s1")
        );

        // 4. Switching rolling_session_id to "s2" with continue_rolling=true does NOT reuse "s1".
        let p3 = parse_music_request_json(
            r#"{"caption":"jazz","duration_secs":10.0,"continue_rolling":true,"rolling_session_id":"s2"}"#,
        )
        .unwrap();
        drain(crate::open_music_stream(p3, CancelToken::new()).unwrap());
        assert!(runner.seen_ref.lock().unwrap().is_none());
        assert_eq!(
            anchor_arc.lock().unwrap().committed_ref().map(|a| a.session_id.as_str()),
            Some("s2")
        );

        // 5. continue_rolling=false and empty session_id clears anchor immediately.
        let p4 = parse_music_request_json(r#"{"caption":"folk","duration_secs":10.0}"#).unwrap();
        drain(crate::open_music_stream(p4, CancelToken::new()).unwrap());
        assert!(runner.seen_ref.lock().unwrap().is_none());
        assert!(anchor_arc.lock().unwrap().committed_ref().is_none());

        // 6. P1-4: Cancelled non-rolling request must NOT clear existing anchor, and
        //    cancelled/dropped rolling request before reading EOF must NOT overwrite anchor.
        let p_seed = parse_music_request_json(
            r#"{"caption":"ambient","duration_secs":10.0,"rolling_session_id":"s3"}"#,
        )
        .unwrap();
        drain(crate::open_music_stream(p_seed, CancelToken::new()).unwrap());
        assert_eq!(
            anchor_arc.lock().unwrap().committed_ref().map(|a| a.session_id.as_str()),
            Some("s3")
        );

        let cancel_clear = CancelToken::new();
        cancel_clear.cancel();
        let p_cancel_clear = parse_music_request_json(
            r#"{"caption":"folk","duration_secs":10.0}"#,
        )
        .unwrap();
        let h_cc = crate::open_music_stream(p_cancel_clear, cancel_clear).unwrap();
        let mut tmp_buf = [0u8; 16];
        assert_eq!(h_cc.read_pcm_into(&mut tmp_buf).unwrap_err(), TtsError::Cancelled);
        drop(h_cc);
        assert_eq!(
            anchor_arc.lock().unwrap().committed_ref().map(|a| a.session_id.as_str()),
            Some("s3")
        );

        // Early drop before consuming EOF must preserve "s3".
        let p_drop = parse_music_request_json(
            r#"{"caption":"synth","duration_secs":10.0,"rolling_session_id":"s4"}"#,
        )
        .unwrap();
        let h_drop = crate::open_music_stream(p_drop, CancelToken::new()).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(20));
        drop(h_drop);
        assert_eq!(
            anchor_arc.lock().unwrap().committed_ref().map(|a| a.session_id.as_str()),
            Some("s3")
        );

        // 7. Unload clears anchor cleanly.
        unload_model(handle_id).unwrap();
        assert!(anchor_arc.lock().unwrap().committed_ref().is_none());
        assert!(anchor_arc.lock().unwrap().pending_ref().is_none());

        if let Some(binding) = prev_music {
            *DEFAULT_MUSIC_SLOT.write().unwrap_or_else(|e| e.into_inner()) = Some(binding);
        }
        if let Some(binding) = prev_tts {
            *DEFAULT_TTS_SLOT.write().unwrap_or_else(|e| e.into_inner()) = Some(binding);
        }
    }

    #[test]
    fn rolling_tail_clamps_to_128_and_half_window_and_rejects_non_finite() {
        let mut big = vec![0.0f32; 200 * ROLLING_LATENT_DIM];
        for f in 0..200 {
            big[f * ROLLING_LATENT_DIM] = f as f32;
        }
        let tail = RollingLatentTail::from_full_latents(&big, 200, Some(768)).unwrap();
        assert_eq!(tail.frames, ROLLING_REF_FRAMES);
        assert_eq!(tail.latents[0], (200 - 128) as f32);

        let half_capped = RollingLatentTail::from_full_latents(&big, 200, Some(80)).unwrap();
        assert_eq!(half_capped.frames, 40);
        assert_eq!(half_capped.latents[0], 160.0);

        big[199 * ROLLING_LATENT_DIM] = f32::NAN;
        assert!(RollingLatentTail::from_full_latents(&big, 200, Some(768)).is_none());
    }

    #[test]
    fn ace_runner_adapter_clamps_ref_frames_and_returns_tail() {
        struct RefCaptureAce {
            seen_ref_len: Mutex<Option<usize>>,
        }
        impl voice_ace::AceMusicRunner for RefCaptureAce {
            fn window_frames(&self) -> Option<usize> {
                Some(72)
            }
            fn generate_streaming(
                &self,
                req: &voice_ace::MusicRequest,
                _cancel: &CancelToken,
                _on_progress: &mut dyn FnMut(voice_ace::MusicProgress),
                _on_pcm_chunk: &mut dyn FnMut(&[f32]),
            ) -> Result<voice_ace::GeneratedSongInfo, TtsError> {
                *self.seen_ref_len.lock().unwrap() =
                    req.initial_reference_latents.as_ref().map(|v| v.len());
                Ok(voice_ace::GeneratedSongInfo {
                    sample_rate: MUSIC_SAMPLE_RATE,
                    channels: 2,
                    frames: 80,
                    total_samples: 0,
                    music_tokens: vec![],
                    latents: vec![0.5f32; 80 * ROLLING_LATENT_DIM],
                    timings: voice_ace::StageTimings::default(),
                    resolved_language: "en".into(),
                })
            }
        }
        let ace = Arc::new(RefCaptureAce {
            seen_ref_len: Mutex::new(None),
        });
        let adapter = AceRunnerAdapter(Arc::clone(&ace) as Arc<dyn voice_ace::AceMusicRunner>);
        let params = parse_music_request_json(
            r#"{"caption":"lofi","duration_secs":10.0,"continue_rolling":true,"rolling_session_id":"s1"}"#,
        )
        .unwrap();

        // Reference > ROLLING_REF_FRAMES (129) is dropped safely at adapter boundary.
        let huge_ref = vec![0.1f32; (ROLLING_REF_FRAMES + 1) * ROLLING_LATENT_DIM];
        let tail = adapter
            .run_streaming(&params, Some(&huge_ref), &CancelToken::new(), &mut |_, _, _| {}, &mut |_| {})
            .unwrap()
            .unwrap();
        assert!(ace.seen_ref_len.lock().unwrap().is_none());
        // Captured tail clamped to window_frames / 2 = 36.
        assert_eq!(tail.frames, 36);

        // Valid finite reference within ROLLING_REF_FRAMES is forwarded to pipeline
        // (pipeline clamps against actual post-LM token count and window_frames).
        let ok_ref = vec![0.2f32; 36 * ROLLING_LATENT_DIM];
        adapter
            .run_streaming(&params, Some(&ok_ref), &CancelToken::new(), &mut |_, _, _| {}, &mut |_| {})
            .unwrap();
        assert_eq!(*ace.seen_ref_len.lock().unwrap(), Some(36 * ROLLING_LATENT_DIM));

        // 60-frame reference on short duration (2.0s) is forwarded to pipeline for post-LM clamping.
        let short_params = parse_music_request_json(
            r#"{"caption":"lofi","duration_secs":2.0,"continue_rolling":true,"rolling_session_id":"s1"}"#,
        )
        .unwrap();
        let ref_60 = vec![0.2f32; 60 * ROLLING_LATENT_DIM];
        adapter
            .run_streaming(&short_params, Some(&ref_60), &CancelToken::new(), &mut |_, _, _| {}, &mut |_| {})
            .unwrap();
        assert_eq!(*ace.seen_ref_len.lock().unwrap(), Some(60 * ROLLING_LATENT_DIM));

        // Non-finite reference is dropped cleanly.
        let mut nan_ref = vec![0.2f32; 16 * ROLLING_LATENT_DIM];
        nan_ref[3] = f32::NAN;
        adapter
            .run_streaming(&params, Some(&nan_ref), &CancelToken::new(), &mut |_, _, _| {}, &mut |_| {})
            .unwrap();
        assert!(ace.seen_ref_len.lock().unwrap().is_none());
    }

    #[test]
    fn open_music_stream_when_uninitialized_does_not_deadlock() {
        let _serial = TEST_GLOBAL_SERVICE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let prev_music = {
            let _init = INIT_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
            DEFAULT_MUSIC_SLOT.write().unwrap_or_else(|e| e.into_inner()).take()
        };
        let err = crate::open_music_stream(MusicRequestParams::self_check(), CancelToken::new()).err().unwrap();
        assert!(matches!(err, TtsError::NotInitialized | TtsError::InvalidModel(_)));
        if let Some(binding) = prev_music {
            *DEFAULT_MUSIC_SLOT.write().unwrap_or_else(|e| e.into_inner()) = Some(binding);
        }
    }

    #[test]
    fn bellbird_music_progress_layout_and_npu_released_flag() {
        assert_eq!(std::mem::size_of::<BellbirdMusicProgress>(), 24);
        assert_eq!(std::mem::align_of::<BellbirdMusicProgress>(), 8);
        assert_eq!(std::mem::offset_of!(BellbirdMusicProgress, stage), 0);
        assert_eq!(std::mem::offset_of!(BellbirdMusicProgress, flags), 1);
        assert_eq!(std::mem::offset_of!(BellbirdMusicProgress, current), 4);
        assert_eq!(std::mem::offset_of!(BellbirdMusicProgress, total), 8);
        assert_eq!(std::mem::offset_of!(BellbirdMusicProgress, emitted_samples), 16);

        let gate = Arc::new(std::sync::Barrier::new(2));
        struct HookRunner {
            gate: Arc<std::sync::Barrier>,
        }
        impl MusicRunner for HookRunner {
            fn run_streaming(
                &self,
                _: &MusicRequestParams,
                _: Option<&[f32]>,
                _: &CancelToken,
                _: &mut dyn FnMut(u8, u32, u32),
                _: &mut dyn FnMut(&[f32]),
            ) -> Result<Option<RollingLatentTail>, TtsError> {
                unreachable!()
            }
            fn run_streaming_with_hooks(
                &self,
                _: &MusicRequestParams,
                _: Option<&[f32]>,
                _: &CancelToken,
                on_progress: &mut dyn FnMut(u8, u32, u32),
                on_pcm_f32: &mut dyn FnMut(&[f32]),
                on_npu_released: &mut dyn FnMut(&[f32]),
            ) -> Result<Option<RollingLatentTail>, TtsError> {
                on_progress(MUSIC_STAGE_RENDERING_FLOW, 2, 2);
                let lat = vec![0.25f32; 4 * ROLLING_LATENT_DIM];
                on_npu_released(&lat);
                self.gate.wait(); // hold GPU phase until test observes flag
                on_pcm_f32(&[0.1, -0.1, 0.2, -0.2]);
                Ok(None)
            }
        }
        let handle = MusicStreamHandle::spawn(
            Arc::new(HookRunner { gate: Arc::clone(&gate) }),
            MusicRequestParams::self_check(),
            CancelToken::new(),
            None,
            None,
        )
        .unwrap();

        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        while handle.progress().flags & MUSIC_FLAG_NPU_RELEASED == 0 {
            assert!(std::time::Instant::now() < deadline, "flag not set in time");
            std::thread::yield_now();
        }
        assert_eq!(handle.progress().stage, MUSIC_STAGE_RENDERING_FLOW);
        assert_eq!(handle.progress().flags, MUSIC_FLAG_NPU_RELEASED);
        gate.wait();

        let mut buf = [0u8; 32];
        while handle.read_pcm_into(&mut buf).unwrap().is_some() {}
        let done = handle.progress();
        assert_eq!(done.stage, MUSIC_STAGE_DONE);
        assert_eq!(done.flags, MUSIC_FLAG_NPU_RELEASED);
    }

    #[test]
    fn speculative_rolling_anchor_overlap_promotion_and_orphan_rollback() {
        let mk_lat = |val: f32| vec![val; 4 * ROLLING_LATENT_DIM];
        let anchor_arc = Arc::new(Mutex::new(RollingAnchorState::default()));

        struct ScriptedRunner {
            tag: f32,
            seen_ref: Arc<Mutex<Option<Vec<f32>>>>,
            after_release: Option<Arc<std::sync::Barrier>>,
            fail_gpu: bool,
        }
        impl MusicRunner for ScriptedRunner {
            fn run_streaming(
                &self,
                _: &MusicRequestParams,
                _: Option<&[f32]>,
                _: &CancelToken,
                _: &mut dyn FnMut(u8, u32, u32),
                _: &mut dyn FnMut(&[f32]),
            ) -> Result<Option<RollingLatentTail>, TtsError> {
                unreachable!()
            }
            fn run_streaming_with_hooks(
                &self,
                _: &MusicRequestParams,
                initial_reference: Option<&[f32]>,
                cancel: &CancelToken,
                _: &mut dyn FnMut(u8, u32, u32),
                on_pcm_f32: &mut dyn FnMut(&[f32]),
                on_npu_released: &mut dyn FnMut(&[f32]),
            ) -> Result<Option<RollingLatentTail>, TtsError> {
                *self.seen_ref.lock().unwrap() = initial_reference.map(|r| r.to_vec());
                let lat = vec![self.tag; 4 * ROLLING_LATENT_DIM];
                on_npu_released(&lat);
                if let Some(bar) = &self.after_release {
                    bar.wait();
                }
                if cancel.is_cancelled() {
                    return Err(TtsError::Cancelled);
                }
                if self.fail_gpu {
                    return Err(TtsError::Internal("gpu tail failed".into()));
                }
                on_pcm_f32(&[0.1, -0.1]);
                Ok(Some(RollingLatentTail { latents: lat, frames: 4 }))
            }
        }

        let drain = |h: &MusicStreamHandle| {
            let mut buf = [0u8; 32];
            while h.read_pcm_into(&mut buf).unwrap().is_some() {}
        };
        let wait_npu_released = |h: &MusicStreamHandle| {
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
            while h.progress().flags & MUSIC_FLAG_NPU_RELEASED == 0 {
                assert!(std::time::Instant::now() < deadline, "timed out waiting for NPU_RELEASED");
                std::thread::yield_now();
            }
        };
        let p_roll = |cont: bool, sid: &str| {
            parse_music_request_json(&format!(
                r#"{{"caption":"rolling","duration_secs":10.0,"continue_rolling":{cont},"rolling_session_id":"{sid}"}}"#
            ))
            .unwrap()
        };

        // Seed stream 0 -> committed = 0.0
        let h0 = MusicStreamHandle::spawn(
            Arc::new(ScriptedRunner { tag: 0.0, seen_ref: Arc::new(Mutex::new(None)), after_release: None, fail_gpu: false }),
            p_roll(false, "s1"),
            CancelToken::new(),
            Some(Arc::clone(&anchor_arc)),
            None,
        )
        .unwrap();
        drain(&h0);
        assert_eq!(anchor_arc.lock().unwrap().committed_ref().unwrap().latents, mk_lat(0.0));
        assert!(anchor_arc.lock().unwrap().pending_ref().is_none());

        // --- Case A: Stream 1 publishes pending(1.0); before GPU finishes, Stream 2 reads pending(1.0);
        //             Stream 1 EOF promotes committed=1.0; Stream 2 EOF promotes committed=2.0. ---
        let b1 = Arc::new(std::sync::Barrier::new(2));
        let h1 = MusicStreamHandle::spawn(
            Arc::new(ScriptedRunner { tag: 1.0, seen_ref: Arc::new(Mutex::new(None)), after_release: Some(Arc::clone(&b1)), fail_gpu: false }),
            p_roll(true, "s1"),
            CancelToken::new(),
            Some(Arc::clone(&anchor_arc)),
            None,
        )
        .unwrap();
        wait_npu_released(&h1);
        assert_eq!(anchor_arc.lock().unwrap().pending_ref().unwrap().latents, mk_lat(1.0));
        assert_eq!(anchor_arc.lock().unwrap().committed_ref().unwrap().latents, mk_lat(0.0));

        let seen2 = Arc::new(Mutex::new(None));
        let h2 = MusicStreamHandle::spawn(
            Arc::new(ScriptedRunner { tag: 2.0, seen_ref: Arc::clone(&seen2), after_release: None, fail_gpu: false }),
            p_roll(true, "s1"),
            CancelToken::new(),
            Some(Arc::clone(&anchor_arc)),
            None,
        )
        .unwrap();
        wait_npu_released(&h2);
        assert_eq!(seen2.lock().unwrap().as_deref(), Some(mk_lat(1.0).as_slice()));
        assert_eq!(anchor_arc.lock().unwrap().pending_ref().unwrap().latents, mk_lat(2.0));

        // Release Stream 1 GPU and drain Stream 1 first -> committed becomes 1.0, pending stays 2.0.
        b1.wait();
        drain(&h1);
        assert_eq!(anchor_arc.lock().unwrap().committed_ref().unwrap().latents, mk_lat(1.0));
        assert_eq!(anchor_arc.lock().unwrap().pending_ref().unwrap().latents, mk_lat(2.0));

        // Drain Stream 2 -> committed becomes 2.0, pending cleared.
        drain(&h2);
        assert_eq!(anchor_arc.lock().unwrap().committed_ref().unwrap().latents, mk_lat(2.0));
        assert!(anchor_arc.lock().unwrap().pending_ref().is_none());

        // --- Case B: Stream 3 publishes pending(3.0), Stream 4 depends on it (reads 3.0),
        //             Stream 3 fails in GPU tail -> pending cleared, committed stays 2.0,
        //             and orphan Stream 4 reaching EOF does NOT corrupt committed! ---
        let b3 = Arc::new(std::sync::Barrier::new(2));
        let h3 = MusicStreamHandle::spawn(
            Arc::new(ScriptedRunner { tag: 3.0, seen_ref: Arc::new(Mutex::new(None)), after_release: Some(Arc::clone(&b3)), fail_gpu: true }),
            p_roll(true, "s1"),
            CancelToken::new(),
            Some(Arc::clone(&anchor_arc)),
            None,
        )
        .unwrap();
        wait_npu_released(&h3);
        assert_eq!(anchor_arc.lock().unwrap().pending_ref().unwrap().latents, mk_lat(3.0));

        let seen4 = Arc::new(Mutex::new(None));
        let b4 = Arc::new(std::sync::Barrier::new(2));
        let h4 = MusicStreamHandle::spawn(
            Arc::new(ScriptedRunner { tag: 4.0, seen_ref: Arc::clone(&seen4), after_release: Some(Arc::clone(&b4)), fail_gpu: false }),
            p_roll(true, "s1"),
            CancelToken::new(),
            Some(Arc::clone(&anchor_arc)),
            None,
        )
        .unwrap();
        wait_npu_released(&h4);
        assert_eq!(seen4.lock().unwrap().as_deref(), Some(mk_lat(3.0).as_slice()));

        // Stream 3 fails in GPU tail.
        b3.wait();
        let mut buf = [0u8; 32];
        let err3 = h3.read_pcm_into(&mut buf).unwrap_err();
        assert!(matches!(err3, TtsError::Internal(msg) if msg.contains("gpu tail failed")));
        assert_eq!(anchor_arc.lock().unwrap().committed_ref().unwrap().latents, mk_lat(2.0));

        // Orphan Stream 4 finishes EOF cleanly, but MUST NOT overwrite committed=2.0 with 4.0!
        b4.wait();
        drain(&h4);
        assert_eq!(anchor_arc.lock().unwrap().committed_ref().unwrap().latents, mk_lat(2.0));
        assert!(anchor_arc.lock().unwrap().pending_ref().is_none());

        // --- Case C: Stream 5 publishes pending(5.0) and is cancelled before EOF -> rollback clears pending,
        //             committed remains 2.0. ---
        let cancel5 = CancelToken::new();
        let b5 = Arc::new(std::sync::Barrier::new(2));
        let h5 = MusicStreamHandle::spawn(
            Arc::new(ScriptedRunner { tag: 5.0, seen_ref: Arc::new(Mutex::new(None)), after_release: Some(Arc::clone(&b5)), fail_gpu: false }),
            p_roll(true, "s1"),
            cancel5.clone(),
            Some(Arc::clone(&anchor_arc)),
            None,
        )
        .unwrap();
        wait_npu_released(&h5);
        assert_eq!(anchor_arc.lock().unwrap().pending_ref().unwrap().latents, mk_lat(5.0));
        cancel5.cancel();
        b5.wait();
        assert_eq!(h5.read_pcm_into(&mut buf).unwrap_err(), TtsError::Cancelled);
        assert!(anchor_arc.lock().unwrap().pending_ref().is_none());
        assert_eq!(anchor_arc.lock().unwrap().committed_ref().unwrap().latents, mk_lat(2.0));
    }
}
