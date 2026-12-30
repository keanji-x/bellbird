//! End-to-end staged ACE Music Flash pipeline (TextEnc -> LM -> Multi-Window DiT -> Streaming iSTFT).

pub mod align;
pub mod audio;
pub mod factory;
pub mod flow;
pub mod music;
pub mod vk_decoder;

mod gpu_gate;
mod npu_decoder;
mod residency;
mod streaming;
mod text_cache;
#[cfg(test)]
mod tests;

pub use factory::{AceLoadedModel, AceModelFactory, AceMusicRunner, AceStreamHooks};

use std::{
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering},
        Arc, Mutex,
    },
};
use voice_contract::{CancelToken, ThermalLevel, TtsError};
use voice_runtime::{AccelBackend, LoadedModel, MemoryFootprint, ResidencyState};
use crate::{
    assets::AceAssets,
    audio::LatentDecoder,
    config::{resolve_decoder_backend, AceConfig, DecoderBackendChoice, NpuDecoderMeta},
    dspark::DSPARK_BLOCK_SIZE,
    dspark_flash,
    frontend::{prepare_song, SongPrompt},
    invalid,
    music::SampleParams,
    select_decoder_perf_hint, select_stage_perf_hints, select_text_perf_hint,
    vk_decoder::VkAceDecoder,
};
use gpu_gate::GpuDecodeGate;
#[cfg(test)]
use gpu_gate::{run_gpu_decode_worker, LatentStreamMsg, PrioritizedDecoder};
use residency::{NpuGroupSlot, NpuStageGate, PipelineReentrantGuard, ResidentNpuGroups};
use text_cache::{choose_flow_group, TextCondCache, TEXT_COND_CACHE_CAP};

use crate::frontend::{
    duration_secs_to_frames, MAX_PROTOCOL_DURATION_FRAMES, MAX_SONG_DURATION_SECS,
    MIN_REQUEST_DURATION_FRAMES, MIN_SONG_DURATION_SECS,
};

/// Read-only capability descriptor derived dynamically from [`AceConfig`] and the active backend.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct AceMusicCapabilities {
    pub capacity: usize,
    pub window_frames: usize,
    pub window_overlap_frames: usize,
    pub window_stride_frames: usize,
    pub recommended_segment_ms: u32,
    pub max_duration_ms: u32,
    pub prompt_max_tokens: usize,
    pub lyrics_max_tokens: usize,
    pub text_budget_tokens: usize,
    pub short_dit_text_budget_tokens: Option<usize>,
    pub uses_npu_decoder: bool,
    pub supports_intra_song_streaming: bool,
}

fn descending_candidate_frames(avail: usize, frames: usize, overlap: usize) -> Vec<usize> {
    if avail < MIN_REQUEST_DURATION_FRAMES {
        return Vec::new();
    }
    let mut cands = Vec::new();
    let stride = frames.saturating_sub(overlap);
    if frames <= 256 && avail >= frames && stride > 0 {
        let k = (avail - frames) / stride;
        let mut cur = frames + k * stride;
        while cur >= frames && cur >= MIN_REQUEST_DURATION_FRAMES {
            cands.push(cur);
            match cur.checked_sub(stride) {
                Some(next) if next >= frames => cur = next,
                _ => break,
            }
        }
        let below_start = frames.min(avail).saturating_sub(4);
        let mut f = below_start;
        while f >= MIN_REQUEST_DURATION_FRAMES {
            cands.push(f);
            match f.checked_sub(4) {
                Some(next) => f = next,
                None => break,
            }
        }
    } else {
        let mut f = avail;
        while f >= MIN_REQUEST_DURATION_FRAMES {
            cands.push(f);
            match f.checked_sub(4) {
                Some(next) => f = next,
                None => break,
            }
        }
    }
    if cands.last().copied() != Some(MIN_REQUEST_DURATION_FRAMES) {
        cands.push(MIN_REQUEST_DURATION_FRAMES);
    }
    cands
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MusicStage { EncodingText, ComposingLm, RenderingFlow, DecodingAudio }

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MusicProgress { pub stage: MusicStage, pub current: usize, pub total: usize }

#[derive(Debug, Clone)]
pub struct MusicRequest {
    pub prompt: SongPrompt, pub seed: u64, pub sample_params: SampleParams,
    pub quality_profile: Option<flow::QualityProfile>,
    pub dit_steps: Option<usize>, pub dit_cache: Option<u32>, pub loop_depth: Option<usize>,
    pub is_background: bool,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct StageTimings { pub text_ms: f64, pub lm_ms: f64, pub flow_ms: f64, pub decode_ms: f64, pub total_ms: f64 }

#[derive(Debug, Clone)]
pub struct GeneratedSongInfo {
    pub sample_rate: u32, pub channels: usize, pub frames: usize, pub total_samples: usize,
    pub music_tokens: Vec<usize>, pub latents: Vec<f32>, pub timings: StageTimings, pub resolved_language: String,
    pub lyric_alignment: Option<voice_align::lyric_align::LyricAlignmentTimeline>,
}

#[derive(Debug, Clone)]
pub struct GeneratedSong {
    pub pcm_stereo: Vec<f32>, pub sample_rate: u32, pub channels: usize, pub frames: usize,
    pub music_tokens: Vec<usize>, pub latents: Vec<f32>, pub timings: StageTimings, pub resolved_language: String,
    pub lyric_alignment: Option<voice_align::lyric_align::LyricAlignmentTimeline>,
}

/// Conservative per-slot memory estimates reported by [`AceMusicPipeline::memory_footprint`]
/// (O(1) snapshot, no filesystem I/O).
const EST_LM_NPU_BYTES: u64 = 256 * 1024 * 1024;
const EST_FLOW_NPU_BYTES: u64 = 512 * 1024 * 1024;
const EST_DEC_NPU_BYTES: u64 = 256 * 1024 * 1024;
const EST_VK_DECODER_BYTES: u64 = 650 * 1024 * 1024;

enum AceDecoderBackend {
    Vulkan {
        vk_mode: i32,
        supports_256: AtomicBool,
        active: Mutex<Option<Arc<VkAceDecoder>>>,
    },
    External(Arc<dyn LatentDecoder>),
    Npu(Box<NpuDecoderMeta>),
}

pub(super) struct ActiveNpuDecoderBytesGuard<'a> {
    target: &'a AtomicU64,
    bytes: u64,
}

impl<'a> ActiveNpuDecoderBytesGuard<'a> {
    pub(super) fn acquire(target: &'a AtomicU64, bytes: u64) -> Self {
        target.fetch_add(bytes, Ordering::AcqRel);
        Self { target, bytes }
    }
}

impl Drop for ActiveNpuDecoderBytesGuard<'_> {
    fn drop(&mut self) {
        self.target.fetch_sub(self.bytes, Ordering::AcqRel);
    }
}

/// Staged ACE Music pipeline that activates and parks each subgraph group sequentially.
pub struct AceMusicPipeline {
    assets: Arc<AceAssets>,
    cfg: AceConfig,
    runtime_dir: PathBuf,
    bundle_dir: PathBuf,
    decoder_backend: AceDecoderBackend,
    backend_override: Option<Arc<dyn AccelBackend>>,
    #[cfg(test)]
    backend_factory: Option<Arc<dyn Fn() -> Arc<dyn AccelBackend> + Send + Sync>>,
    text_cache: Mutex<TextCondCache>,
    resident: Mutex<ResidentNpuGroups>,
    npu_gate: NpuStageGate,
    gpu_gate: Arc<GpuDecodeGate>,
    active_npu_decoder_bytes: AtomicU64,
    thermal: Arc<AtomicU8>,
    npu_cap: Option<voice_hal::NpuCapability>,
}

impl AceMusicPipeline {
    pub fn open(assets: Arc<AceAssets>, runtime_dir: PathBuf, bundle_dir: PathBuf, cfg: AceConfig, vk_mode: i32) -> Result<Self, TtsError> {
        Self::open_with_backend(assets, Some(runtime_dir.as_path()), bundle_dir, cfg, vk_mode, None)
    }

    pub fn open_with_backend(
        assets: Arc<AceAssets>,
        runtime_dir: Option<&Path>,
        bundle_dir: PathBuf,
        cfg: AceConfig,
        vk_mode: i32,
        backend_override: Option<Arc<dyn AccelBackend>>,
    ) -> Result<Self, TtsError> {
        cfg.verify_against_assets(&assets)?;
        match backend_override {
            Some(ref be) => cfg.verify_against_backend(be.as_ref())?,
            None if cfg.backend_id != "qnn" => {
                return Err(invalid(format!(
                    "ACE pipeline without injected backend only supports backend_id=\"qnn\", got {:?}",
                    cfg.backend_id
                )));
            }
            None => {}
        }
        let decoder_backend = match resolve_decoder_backend(&cfg, &bundle_dir)? {
            DecoderBackendChoice::Npu => {
                let meta = cfg
                    .npu_decoder
                    .clone()
                    .ok_or_else(|| invalid("npu_decoder metadata missing"))?;
                AceDecoderBackend::Npu(Box::new(meta))
            }
            DecoderBackendChoice::Vulkan => {
                let decoder = Arc::new(VkAceDecoder::open_auto(runtime_dir, assets.vk_decoder_blob()?, vk_mode)?);
                let _ = assets.reclaim_vk_decoder_blob_pages();
                let supports_256 = AtomicBool::new(decoder.supports_256());
                AceDecoderBackend::Vulkan {
                    vk_mode,
                    supports_256,
                    active: Mutex::new(Some(decoder)),
                }
            }
        };
        Ok(Self {
            assets,
            cfg,
            runtime_dir: runtime_dir.map(Path::to_path_buf).unwrap_or_default(),
            bundle_dir,
            decoder_backend,
            backend_override,
            #[cfg(test)]
            backend_factory: None,
            text_cache: Mutex::new(TextCondCache::new(TEXT_COND_CACHE_CAP)),
            resident: Mutex::new(ResidentNpuGroups::new()),
            npu_gate: NpuStageGate::new(),
            gpu_gate: Arc::new(GpuDecodeGate::new()),
            active_npu_decoder_bytes: AtomicU64::new(0),
            thermal: Arc::new(AtomicU8::new(ThermalLevel::None as u8)),
            npu_cap: None,
        })
    }

    pub fn with_decoder(assets: Arc<AceAssets>, runtime_dir: PathBuf, bundle_dir: PathBuf, cfg: AceConfig, decoder: Arc<dyn LatentDecoder>) -> Self {
        Self { assets, cfg, runtime_dir, bundle_dir, decoder_backend: AceDecoderBackend::External(decoder), backend_override: None, #[cfg(test)] backend_factory: None, text_cache: Mutex::new(TextCondCache::new(TEXT_COND_CACHE_CAP)), resident: Mutex::new(ResidentNpuGroups::new()), npu_gate: NpuStageGate::new(), gpu_gate: Arc::new(GpuDecodeGate::new()), active_npu_decoder_bytes: AtomicU64::new(0), thermal: Arc::new(AtomicU8::new(ThermalLevel::None as u8)), npu_cap: None }
    }

    pub fn with_npu_decoder(assets: Arc<AceAssets>, runtime_dir: PathBuf, bundle_dir: PathBuf, cfg: AceConfig, meta: NpuDecoderMeta) -> Self {
        Self { assets, cfg, runtime_dir, bundle_dir, decoder_backend: AceDecoderBackend::Npu(Box::new(meta)), backend_override: None, #[cfg(test)] backend_factory: None, text_cache: Mutex::new(TextCondCache::new(TEXT_COND_CACHE_CAP)), resident: Mutex::new(ResidentNpuGroups::new()), npu_gate: NpuStageGate::new(), gpu_gate: Arc::new(GpuDecodeGate::new()), active_npu_decoder_bytes: AtomicU64::new(0), thermal: Arc::new(AtomicU8::new(ThermalLevel::None as u8)), npu_cap: None }
    }

    pub fn with_backend_and_decoder(assets: Arc<AceAssets>, bundle_dir: PathBuf, cfg: AceConfig, backend: Arc<dyn AccelBackend>, decoder: Arc<dyn LatentDecoder>) -> Self {
        Self { assets, cfg, runtime_dir: PathBuf::new(), bundle_dir, decoder_backend: AceDecoderBackend::External(decoder), backend_override: Some(backend), #[cfg(test)] backend_factory: None, text_cache: Mutex::new(TextCondCache::new(TEXT_COND_CACHE_CAP)), resident: Mutex::new(ResidentNpuGroups::new()), npu_gate: NpuStageGate::new(), gpu_gate: Arc::new(GpuDecodeGate::new()), active_npu_decoder_bytes: AtomicU64::new(0), thermal: Arc::new(AtomicU8::new(ThermalLevel::None as u8)), npu_cap: None }
    }

    pub fn with_backend_and_npu_decoder(assets: Arc<AceAssets>, bundle_dir: PathBuf, cfg: AceConfig, backend: Arc<dyn AccelBackend>, meta: NpuDecoderMeta) -> Self {
        Self { assets, cfg, runtime_dir: PathBuf::new(), bundle_dir, decoder_backend: AceDecoderBackend::Npu(Box::new(meta)), backend_override: Some(backend), #[cfg(test)] backend_factory: None, text_cache: Mutex::new(TextCondCache::new(TEXT_COND_CACHE_CAP)), resident: Mutex::new(ResidentNpuGroups::new()), npu_gate: NpuStageGate::new(), gpu_gate: Arc::new(GpuDecodeGate::new()), active_npu_decoder_bytes: AtomicU64::new(0), thermal: Arc::new(AtomicU8::new(ThermalLevel::None as u8)), npu_cap: None }
    }

    #[cfg(test)]
    pub(crate) fn with_backend_factory_and_decoder(
        assets: Arc<AceAssets>,
        bundle_dir: PathBuf,
        cfg: AceConfig,
        factory: Arc<dyn Fn() -> Arc<dyn AccelBackend> + Send + Sync>,
        decoder: Arc<dyn LatentDecoder>,
    ) -> Self {
        Self { assets, cfg, runtime_dir: PathBuf::new(), bundle_dir, decoder_backend: AceDecoderBackend::External(decoder), backend_override: None, backend_factory: Some(factory), text_cache: Mutex::new(TextCondCache::new(TEXT_COND_CACHE_CAP)), resident: Mutex::new(ResidentNpuGroups::new()), npu_gate: NpuStageGate::new(), gpu_gate: Arc::new(GpuDecodeGate::new()), active_npu_decoder_bytes: AtomicU64::new(0), thermal: Arc::new(AtomicU8::new(ThermalLevel::None as u8)), npu_cap: None }
    }

    pub fn uses_npu_decoder(&self) -> bool {
        matches!(self.decoder_backend, AceDecoderBackend::Npu(_))
    }

    /// Recommended default radio segment duration in milliseconds aligned to window/vocoder boundaries.
    ///
    /// Returns `29_440` (`736f = 256 + 240 + 240` under `ov16_redo8`) only when the NPU vocoder backend
    /// is active and the primary multi-window DiT frame size is `256` (so unequal-width
    /// `cfg.frames != 256` + `short_dit.frames == 256` configurations never get upgraded);
    /// returns `28_160` (`704f = 3x256f/224s` Vulkan blocks) otherwise.
    pub fn recommended_segment_duration_ms(&self) -> u32 {
        if self.uses_npu_decoder() && self.cfg.frames == 256 {
            29_440
        } else {
            28_160
        }
    }

    /// Return read-only capabilities derived dynamically from the active [`AceConfig`] and backend.
    pub fn capabilities(&self) -> AceMusicCapabilities {
        let overlap = flow::window_overlap(self.cfg.frames);
        let stride = self.cfg.frames.saturating_sub(overlap);
        let max_frames = self.cfg.max_audio_frames();
        let probe = SongPrompt {
            caption: "a".to_string(),
            lyrics: String::new(),
            duration_secs: 2.0,
            max_duration_secs: None,
            bpm: None,
            keyscale: None,
            timesignature: None,
            language: None,
        };
        let max_duration_ms = prepare_song(
            &probe,
            self.assets.tokenizer(),
            self.assets.special_tokens(),
            &self.cfg,
            max_frames,
        )
        .map_or(0, |min_prep| {
            let avail = self
                .cfg
                .capacity
                .saturating_sub(min_prep.lm_prefix_ids.len())
                .min(max_frames);
            self.first_fitting_duration_ms(&probe, avail, max_frames, overlap)
        });
        let (prompt_max_tokens, lyrics_max_tokens, text_budget_tokens) = if self.cfg.varlen {
            (self.cfg.prompt_max, self.cfg.lyrics_max, self.cfg.text_budget)
        } else {
            (
                self.cfg.prompt_len,
                self.cfg.lyrics_len,
                self.cfg.prompt_len.saturating_add(self.cfg.lyrics_len),
            )
        };
        AceMusicCapabilities {
            capacity: self.cfg.capacity,
            window_frames: self.cfg.frames,
            window_overlap_frames: overlap,
            window_stride_frames: stride,
            recommended_segment_ms: self.recommended_segment_duration_ms(),
            max_duration_ms,
            prompt_max_tokens,
            lyrics_max_tokens,
            text_budget_tokens,
            short_dit_text_budget_tokens: self
                .cfg
                .short_dit
                .as_ref()
                .map(|sd| sd.effective_text_budget(&self.cfg)),
            uses_npu_decoder: self.uses_npu_decoder(),
            supports_intra_song_streaming: self.cfg.dspark.is_some()
                && self.cfg.varlen
                && self.cfg.frames <= 256,
        }
    }

    fn first_fitting_duration_ms(
        &self,
        base_prompt: &SongPrompt,
        avail: usize,
        max_frames: usize,
        overlap: usize,
    ) -> u32 {
        for cand_frames in descending_candidate_frames(avail, self.cfg.frames, overlap) {
            let mut cand = base_prompt.clone();
            // Divide in f64 before narrowing to f32 so exact decimal durations (e.g. 1936f -> 77.44s)
            // match canonical JSON float parsing without `f32 * 0.04f32` under-rounding to 1935f.
            cand.duration_secs = ((cand_frames as f64) / 25.0) as f32;
            if let Ok(p) = prepare_song(
                &cand,
                self.assets.tokenizer(),
                self.assets.special_tokens(),
                &self.cfg,
                max_frames,
            ) {
                if p.target_frames == cand_frames
                    && p.lm_prefix_ids
                        .len()
                        .checked_add(cand_frames)
                        .is_some_and(|n| n <= self.cfg.capacity)
                {
                    return (cand_frames * 40) as u32;
                }
            }
        }
        0
    }

    /// Resolve the aligned or capacity-safe clamped segment duration in ms for a specific [`SongPrompt`].
    ///
    /// - Returns `0` when `prompt.duration_secs` is outside `[MIN_SONG_DURATION_SECS, MAX_SONG_DURATION_SECS]`
    ///   or non-finite, when an explicit non-default request already fits unmodified, or when even `2.0 s` cannot fit.
    /// - For the default radio duration (`28.16 s` within `1e-4`): returns `29_440` (`736f`) when
    ///   `self.uses_npu_decoder() && self.cfg.frames == 256` and `736f` fits; `28_160` (`704f`) when
    ///   `704f` fits; otherwise clamps downward to the largest fitting duration (or `0`).
    /// - For any other explicit duration within the protocol envelope: returns `0` if it already fits, or
    ///   clamps downward to the largest valid window-aligned duration `>= 50` frames that fits.
    pub fn resolve_segment_duration_ms(&self, prompt: &SongPrompt) -> u32 {
        if !prompt.duration_secs.is_finite()
            || !(MIN_SONG_DURATION_SECS..=MAX_SONG_DURATION_SECS).contains(&prompt.duration_secs)
        {
            return 0;
        }
        if let Some(m) = prompt.max_duration_secs {
            if !m.is_finite() || m < prompt.duration_secs || m > MAX_SONG_DURATION_SECS {
                return 0;
            }
        }
        let mut base = prompt.clone();
        base.max_duration_secs = None;
        let max_frames = self.cfg.max_audio_frames();
        let overlap = flow::window_overlap(self.cfg.frames);
        let is_default_radio = (base.duration_secs - 28.16f32).abs() <= 1e-4;
        let requested_frames = duration_secs_to_frames(
            base.duration_secs,
            MIN_REQUEST_DURATION_FRAMES,
            MAX_PROTOCOL_DURATION_FRAMES,
        );
        if is_default_radio {
            if self.uses_npu_decoder()
                && self.cfg.frames == 256
                && prompt.max_duration_secs.is_none_or(|m| m >= 29.44f32)
            {
                let mut candidate = base.clone();
                candidate.duration_secs = 29.44;
                if let Ok(p) = prepare_song(
                    &candidate,
                    self.assets.tokenizer(),
                    self.assets.special_tokens(),
                    &self.cfg,
                    max_frames,
                ) {
                    if p.target_frames == 736
                        && p.lm_prefix_ids
                            .len()
                            .checked_add(736)
                            .is_some_and(|n| n <= self.cfg.capacity)
                    {
                        return 29_440;
                    }
                }
            }
            let mut default_candidate = base.clone();
            default_candidate.duration_secs = 28.16;
            if let Ok(p) = prepare_song(
                &default_candidate,
                self.assets.tokenizer(),
                self.assets.special_tokens(),
                &self.cfg,
                max_frames,
            ) {
                if p.target_frames == 704
                    && p.lm_prefix_ids
                        .len()
                        .checked_add(704)
                        .is_some_and(|n| n <= self.cfg.capacity)
                {
                    return 28_160;
                }
            }
        } else if let Ok(p) = prepare_song(
            &base,
            self.assets.tokenizer(),
            self.assets.special_tokens(),
            &self.cfg,
            max_frames,
        ) {
            if p.target_frames == requested_frames {
                return 0;
            }
        }

        let mut min_prompt = base.clone();
        min_prompt.duration_secs = 2.0;
        let Ok(min_probe) = prepare_song(
            &min_prompt,
            self.assets.tokenizer(),
            self.assets.special_tokens(),
            &self.cfg,
            max_frames,
        ) else {
            return 0;
        };
        let avail = self
            .cfg
            .capacity
            .saturating_sub(min_probe.lm_prefix_ids.len())
            .min(requested_frames)
            .min(max_frames);
        self.first_fitting_duration_ms(&base, avail, max_frames, overlap)
    }

    /// Attach a shared OS/battery thermal source updated by `EngineRuntime`.
    pub fn with_thermal(mut self, thermal: Arc<AtomicU8>) -> Self {
        self.thermal = thermal;
        self
    }

    pub fn with_npu(mut self, npu: voice_hal::NpuCapability) -> Self {
        self.npu_cap = Some(npu);
        self
    }

    pub(crate) fn current_thermal(&self) -> ThermalLevel {
        ThermalLevel::from(self.thermal.load(Ordering::Acquire))
    }

    pub fn bundle_dir(&self) -> &Path { &self.bundle_dir }
    pub fn config(&self) -> &AceConfig { &self.cfg }
    pub fn decoder_supports_256(&self) -> bool {
        match &self.decoder_backend {
            AceDecoderBackend::Vulkan { supports_256, active, .. } => {
                if let Some(dec) = active.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
                    let live = dec.supports_256();
                    supports_256.store(live, Ordering::Release);
                    return live;
                }
                supports_256.load(Ordering::Acquire)
            }
            AceDecoderBackend::External(dec) => dec.supports_256(),
            AceDecoderBackend::Npu(_) => false,
        }
    }

    pub(super) fn resolve_external_decoder(&self) -> Result<Arc<dyn LatentDecoder>, TtsError> {
        match &self.decoder_backend {
            AceDecoderBackend::External(dec) => Ok(dec.clone()),
            AceDecoderBackend::Npu(_) => {
                Err(TtsError::Internal("NPU decoder is not an external decoder".into()))
            }
            AceDecoderBackend::Vulkan { vk_mode, supports_256, active } => {
                if let Some(dec) = active.lock().unwrap_or_else(|e| e.into_inner()).as_ref().cloned() {
                    return Ok(dec);
                }
                let rt_dir = (!self.runtime_dir.as_os_str().is_empty())
                    .then_some(self.runtime_dir.as_path());
                let opened = Arc::new(VkAceDecoder::open_auto(
                    rt_dir,
                    self.assets.vk_decoder_blob()?,
                    *vk_mode,
                )?);
                let _ = self.assets.reclaim_vk_decoder_blob_pages();
                supports_256.store(opened.supports_256(), Ordering::Release);
                let chosen = {
                    let mut guard = active.lock().unwrap_or_else(|e| e.into_inner());
                    guard.get_or_insert_with(|| opened.clone()).clone()
                };
                drop(opened);
                Ok(chosen)
            }
        }
    }

    /// Current live residency state derived directly from NPU slots and managed Vulkan decoder.
    pub fn residency_state(&self) -> ResidencyState {
        let has_npu = {
            let guard = self.resident.lock().unwrap_or_else(|e| e.into_inner());
            guard.lm.is_some() || guard.flow.is_some() || guard.dec.is_some()
        };
        if has_npu {
            return ResidencyState::Active;
        }
        match &self.decoder_backend {
            AceDecoderBackend::Vulkan { active, .. } => {
                if active.lock().unwrap_or_else(|e| e.into_inner()).is_some() {
                    ResidencyState::Active
                } else {
                    ResidencyState::Parked
                }
            }
            AceDecoderBackend::External(_) | AceDecoderBackend::Npu(_) => ResidencyState::Parked,
        }
    }

    /// Report live mmap and estimated resident CPU/NPU memory footprint.
    pub fn memory_footprint(&self) -> MemoryFootprint {
        let (lm_active, flow_active, dec_active) = {
            let guard = self.resident.lock().unwrap_or_else(|e| e.into_inner());
            (guard.lm.is_some(), guard.flow.is_some(), guard.dec.is_some())
        };
        let mut npu_bytes = 0u64;
        if lm_active { npu_bytes += EST_LM_NPU_BYTES; }
        if flow_active { npu_bytes += EST_FLOW_NPU_BYTES; }
        if dec_active { npu_bytes += EST_DEC_NPU_BYTES; }

        let cpu_ram_bytes = match &self.decoder_backend {
            AceDecoderBackend::Vulkan { active, .. } => {
                if active.lock().unwrap_or_else(|e| e.into_inner()).is_some() {
                    EST_VK_DECODER_BYTES
                } else {
                    0
                }
            }
            AceDecoderBackend::Npu(_) => self.active_npu_decoder_bytes.load(Ordering::Acquire),
            AceDecoderBackend::External(_) => 0,
        };
        MemoryFootprint {
            mmap_bytes: self.assets.mmap_bytes(),
            cpu_ram_bytes,
            npu_bytes,
        }
    }

    pub fn is_healthy(&self) -> bool {
        if self.backend_override.as_ref().is_some_and(|b| b.health().is_poisoned()) {
            return false;
        }
        let (lm, flow, dec) = {
            let guard = self.resident.lock().unwrap_or_else(|e| e.into_inner());
            (
                guard.lm.as_ref().map(|(_, f)| f.clone()),
                guard.flow.as_ref().map(|(_, f)| f.clone()),
                guard.dec.as_ref().map(|(_, f)| f.clone()),
            )
        };
        lm.is_none_or(|f| f.is_healthy())
            && flow.is_none_or(|f| f.is_healthy())
            && dec.is_none_or(|f| f.is_healthy())
    }

    /// Park and drop LM, Flow, Dec resident `Flash` handles and any managed `VkAceDecoder` so
    /// CDSP VA and ~650 MiB unified Vulkan memory are freed immediately, while resetting residency
    /// capability flags so future sessions can re-attempt full dual/triple residency.
    ///
    /// Atomically try-acquires BOTH `npu_gate` and `gpu_gate` (and checks `Arc::strong_count == 1`
    /// on any cached `VkAceDecoder`) so direct calls during `warmup()`, `generate_*()`, active
    /// GPU drain, or reentrant callbacks fail immediately without racing or detaching in-use
    /// Vulkan handles. Keeps both guards alive until detached slots finish `park_npu()`/`Drop`,
    /// while keeping `resident`, `active`, `npu_gate.state`, and `gpu_gate.state` strictly unlocked
    /// during teardown.
    pub fn park_resident_npu(&self) -> Result<(), TtsError> {
        let _npu_gate = self.npu_gate.try_acquire_for_park()?;
        let _gpu_gate = self.gpu_gate.try_acquire_for_park()?;
        let vk_dec = match &self.decoder_backend {
            AceDecoderBackend::Vulkan { active, .. } => {
                let mut guard = active.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(dec) = guard.as_ref() {
                    if Arc::strong_count(dec) > 1 {
                        return Err(TtsError::Internal(
                            "AceMusicPipeline Vulkan decoder busy".into(),
                        ));
                    }
                }
                guard.take()
            }
            AceDecoderBackend::External(_) | AceDecoderBackend::Npu(_) => None,
        };
        let (lm, flow, dec, lm_cache) = {
            let mut guard = self.resident.lock().unwrap_or_else(|e| e.into_inner());
            guard.dual_residency_enabled = true;
            guard.triple_residency_enabled = true;
            (
                guard.lm.take().map(|(_, f)| f),
                guard.flow.take().map(|(_, f)| f),
                guard.dec.take().map(|(_, f)| f),
                guard.lm_prefix_cache.take(),
            )
        };
        drop(lm_cache);
        ResidentNpuGroups::park_and_drop_detached(lm);
        ResidentNpuGroups::park_and_drop_detached(flow);
        ResidentNpuGroups::park_and_drop_detached(dec);
        drop(vk_dec);
        Ok(())
    }

    fn effective_config(&self, req: &MusicRequest) -> Result<AceConfig, TtsError> {
        let mut cfg = self.cfg.clone();
        cfg.apply_profile_and_overrides(
            req.quality_profile,
            req.loop_depth,
            req.dit_steps,
            req.dit_cache,
        )?;
        cfg.verify_against_assets(&self.assets)?;
        Ok(cfg)
    }

    /// Select fallback stateful LM shards when DSpark cannot be used (e.g. `prefix_len + 8 > capacity`).
    /// Slim DSpark bundles may omit the duplicate `head` subgraph and reuse `head_raw` with CPU RMSNorm.
    pub(super) fn fallback_lm_shard_ids(&self, cfg: &AceConfig) -> &'static [&'static str] {
        let has_head_audit = if cfg.flat_layout {
            self.bundle_dir.join("head.audit.json").is_file()
        } else {
            self.bundle_dir.join("head").join("audit.json").is_file()
        };
        if cfg.dspark.is_some() && !has_head_audit {
            music::shard_ids_raw()
        } else {
            music::shard_ids()
        }
    }

    /// Pre-warm Stage 1 text conditioning cache and resident LM/Flow NPU subgraph groups
    /// without executing LM, DiT, or Vulkan audio decoding. Emits 0 PCM.
    pub fn warmup(&self, req: &MusicRequest, cancel: &CancelToken) -> Result<(), TtsError> {
        let _reentrant = PipelineReentrantGuard::enter(self)?;
        let npu_guard = self.npu_gate.acquire(cancel)?;
        let cfg = self.effective_config(req)?;
        if cancel.is_cancelled() { return Err(TtsError::Cancelled); }
        let max_frames = cfg.max_audio_frames();
        let prepared = prepare_song(&req.prompt, self.assets.tokenizer(), self.assets.special_tokens(), &cfg, max_frames)?;
        let text_perf = select_text_perf_hint();
        let (lm_perf, flow_perf) = select_stage_perf_hints(true, self.current_thermal());
        self.ensure_text_cond(&cfg, &prepared, text_perf, cancel, &mut |_| {})?;
        if cancel.is_cancelled() { return Err(TtsError::Cancelled); }

        let use_dspark = cfg.dspark.is_some()
            && prepared.lm_prefix_ids.len().checked_add(DSPARK_BLOCK_SIZE).is_some_and(|n| n <= cfg.capacity);
        let lm_ids: &[&str] = if use_dspark {
            &dspark_flash::DSPARK_SHARD_IDS
        } else {
            self.fallback_lm_shard_ids(&cfg)
        };
        let (_use_short_dit, flow_shards, _flow_frames, _dit_seq, _eff_text_budget) =
            choose_flow_group(&cfg, prepared.prompt_ids.len(), prepared.lyrics_ids.len(), None);
        let flow_shard_refs = flow_shards.as_refs();

        self.ensure_resident_slot(&cfg, NpuGroupSlot::Lm, lm_ids, lm_perf, true, cancel)?;
        if cancel.is_cancelled() { return Err(TtsError::Cancelled); }
        let dual_enabled = self
            .resident
            .lock()
            .map_err(|_| invalid("resident NPU lock poisoned"))?
            .dual_residency_enabled;
        if dual_enabled {
            match self.ensure_resident_slot(&cfg, NpuGroupSlot::Flow, &flow_shard_refs, flow_perf, false, cancel) {
                Ok(_) => {}
                Err(TtsError::Cancelled) => return Err(TtsError::Cancelled),
                Err(err) => {
                    // Speculative Flow preload failed alongside resident LM.
                    // If the backend became unhealthy (e.g. shared AccelBackendHealth poisoned),
                    // evict unhealthy slots and surface the error instead of returning Ok(()).
                    if !self.is_healthy() {
                        self.evict_unhealthy_slots();
                        return Err(err);
                    }
                    if self.resident.lock().unwrap_or_else(|e| e.into_inner()).lm.is_none() {
                        return Err(err);
                    }
                }
            }
        }
        if let AceDecoderBackend::Npu(ref npu_meta) = self.decoder_backend {
            let (dual_ok, triple_ok) = {
                let guard = self.resident.lock().map_err(|_| invalid("resident NPU lock poisoned"))?;
                (guard.dual_residency_enabled, guard.triple_residency_enabled)
            };
            if dual_ok && triple_ok {
                let dec_perf = select_decoder_perf_hint(true, self.current_thermal());
                let dec_ids = npu_meta.subgraph_ids();
                match self.ensure_resident_slot(&cfg, NpuGroupSlot::Dec, &dec_ids, dec_perf, false, cancel) {
                    Ok(_) => {}
                    Err(TtsError::Cancelled) => return Err(TtsError::Cancelled),
                    Err(err) => {
                        if !self.is_healthy() {
                            self.evict_unhealthy_slots();
                            return Err(err);
                        }
                    }
                }
            }
        }
        drop(npu_guard);
        Ok(())
    }

    /// Run all stages end-to-end, streaming interleaved 48 kHz stereo PCM chunks as windows
    /// finalize and invoking any optional lifecycle hooks configured on `hooks`.
    pub fn generate_streaming(
        &self,
        req: &MusicRequest,
        cancel: &CancelToken,
        hooks: &mut AceStreamHooks<'_>,
    ) -> Result<GeneratedSongInfo, TtsError> {
        self.generate_streaming_inner(req, cancel, hooks)
    }

    #[cfg(test)]
    pub fn generate_song(&self, req: &MusicRequest, cancel: &CancelToken, on_progress: &mut dyn FnMut(MusicProgress)) -> Result<GeneratedSong, TtsError> {
        let mut pcm_stereo = Vec::new();
        let mut on_pcm = |c: &[f32]| pcm_stereo.extend_from_slice(c);
        let mut hooks = AceStreamHooks::new(on_progress, &mut on_pcm);
        let info = self.generate_streaming(req, cancel, &mut hooks)?;
        Ok(GeneratedSong {
            pcm_stereo, sample_rate: info.sample_rate, channels: info.channels, frames: info.frames,
            music_tokens: info.music_tokens, latents: info.latents, timings: info.timings, resolved_language: info.resolved_language,
            lyric_alignment: info.lyric_alignment,
        })
    }
}
