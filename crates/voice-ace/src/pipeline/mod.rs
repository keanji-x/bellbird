//! End-to-end staged ACE Music Flash pipeline (TextEnc -> LM -> Multi-Window DiT -> Streaming iSTFT).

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

pub use factory::{AceLoadedModel, AceModelFactory, AceMusicRunner};
pub use text_cache::resolve_effective_reference;

use std::{
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicU8, Ordering},
        Arc, Mutex,
    },
};
use voice_contract::{CancelToken, ThermalLevel, TtsError};
use voice_runtime::{AccelBackend, LoadedModel};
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

pub const ROLLING_REDO_FRAMES: usize = 16;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MusicStage { EncodingText, ComposingLm, RenderingFlow, DecodingAudio }

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MusicProgress { pub stage: MusicStage, pub current: usize, pub total: usize }

#[derive(Debug, Clone)]
pub struct MusicRequest {
    pub prompt: SongPrompt, pub seed: u64, pub sample_params: SampleParams,
    pub quality_profile: Option<flow::QualityProfile>,
    pub dit_steps: Option<usize>, pub dit_cache: Option<u32>, pub loop_depth: Option<usize>,
    pub initial_reference_latents: Option<Vec<f32>>,
    pub is_background: bool,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct StageTimings { pub text_ms: f64, pub lm_ms: f64, pub flow_ms: f64, pub decode_ms: f64, pub total_ms: f64 }

#[derive(Debug, Clone)]
pub struct GeneratedSongInfo {
    pub sample_rate: u32, pub channels: usize, pub frames: usize, pub total_samples: usize,
    pub music_tokens: Vec<usize>, pub latents: Vec<f32>, pub timings: StageTimings, pub resolved_language: String,
}

#[derive(Debug, Clone)]
pub struct GeneratedSong {
    pub pcm_stereo: Vec<f32>, pub sample_rate: u32, pub channels: usize, pub frames: usize,
    pub music_tokens: Vec<usize>, pub latents: Vec<f32>, pub timings: StageTimings, pub resolved_language: String,
}

enum AceDecoderBackend {
    External(Arc<dyn LatentDecoder>),
    Npu(Box<NpuDecoderMeta>),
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
    thermal: Arc<AtomicU8>,
}

impl AceMusicPipeline {
    pub fn open(assets: Arc<AceAssets>, runtime_dir: PathBuf, bundle_dir: PathBuf, cfg: AceConfig, vk_mode: i32) -> Result<Self, TtsError> {
        cfg.verify_against_assets(&assets)?;
        match resolve_decoder_backend(&cfg, &bundle_dir)? {
            DecoderBackendChoice::Npu => {
                let meta = cfg
                    .npu_decoder
                    .clone()
                    .ok_or_else(|| invalid("npu_decoder metadata missing"))?;
                Ok(Self::with_npu_decoder(assets, runtime_dir, bundle_dir, cfg, meta))
            }
            DecoderBackendChoice::Vulkan => {
                let decoder = Arc::new(VkAceDecoder::open_auto(Some(&runtime_dir), assets.vk_decoder_blob()?, vk_mode)?);
                let _ = assets.reclaim_vk_decoder_blob_pages();
                Ok(Self::with_decoder(assets, runtime_dir, bundle_dir, cfg, decoder))
            }
        }
    }

    pub fn with_decoder(assets: Arc<AceAssets>, runtime_dir: PathBuf, bundle_dir: PathBuf, cfg: AceConfig, decoder: Arc<dyn LatentDecoder>) -> Self {
        Self { assets, cfg, runtime_dir, bundle_dir, decoder_backend: AceDecoderBackend::External(decoder), backend_override: None, #[cfg(test)] backend_factory: None, text_cache: Mutex::new(TextCondCache::new(TEXT_COND_CACHE_CAP)), resident: Mutex::new(ResidentNpuGroups::new()), npu_gate: NpuStageGate::new(), gpu_gate: Arc::new(GpuDecodeGate::new()), thermal: Arc::new(AtomicU8::new(ThermalLevel::None as u8)) }
    }

    pub fn with_npu_decoder(assets: Arc<AceAssets>, runtime_dir: PathBuf, bundle_dir: PathBuf, cfg: AceConfig, meta: NpuDecoderMeta) -> Self {
        Self { assets, cfg, runtime_dir, bundle_dir, decoder_backend: AceDecoderBackend::Npu(Box::new(meta)), backend_override: None, #[cfg(test)] backend_factory: None, text_cache: Mutex::new(TextCondCache::new(TEXT_COND_CACHE_CAP)), resident: Mutex::new(ResidentNpuGroups::new()), npu_gate: NpuStageGate::new(), gpu_gate: Arc::new(GpuDecodeGate::new()), thermal: Arc::new(AtomicU8::new(ThermalLevel::None as u8)) }
    }

    pub fn with_backend_and_decoder(assets: Arc<AceAssets>, bundle_dir: PathBuf, cfg: AceConfig, backend: Arc<dyn AccelBackend>, decoder: Arc<dyn LatentDecoder>) -> Self {
        Self { assets, cfg, runtime_dir: PathBuf::new(), bundle_dir, decoder_backend: AceDecoderBackend::External(decoder), backend_override: Some(backend), #[cfg(test)] backend_factory: None, text_cache: Mutex::new(TextCondCache::new(TEXT_COND_CACHE_CAP)), resident: Mutex::new(ResidentNpuGroups::new()), npu_gate: NpuStageGate::new(), gpu_gate: Arc::new(GpuDecodeGate::new()), thermal: Arc::new(AtomicU8::new(ThermalLevel::None as u8)) }
    }

    pub fn with_backend_and_npu_decoder(assets: Arc<AceAssets>, bundle_dir: PathBuf, cfg: AceConfig, backend: Arc<dyn AccelBackend>, meta: NpuDecoderMeta) -> Self {
        Self { assets, cfg, runtime_dir: PathBuf::new(), bundle_dir, decoder_backend: AceDecoderBackend::Npu(Box::new(meta)), backend_override: Some(backend), #[cfg(test)] backend_factory: None, text_cache: Mutex::new(TextCondCache::new(TEXT_COND_CACHE_CAP)), resident: Mutex::new(ResidentNpuGroups::new()), npu_gate: NpuStageGate::new(), gpu_gate: Arc::new(GpuDecodeGate::new()), thermal: Arc::new(AtomicU8::new(ThermalLevel::None as u8)) }
    }

    #[cfg(test)]
    pub(crate) fn with_backend_factory_and_decoder(
        assets: Arc<AceAssets>,
        bundle_dir: PathBuf,
        cfg: AceConfig,
        factory: Arc<dyn Fn() -> Arc<dyn AccelBackend> + Send + Sync>,
        decoder: Arc<dyn LatentDecoder>,
    ) -> Self {
        Self { assets, cfg, runtime_dir: PathBuf::new(), bundle_dir, decoder_backend: AceDecoderBackend::External(decoder), backend_override: None, backend_factory: Some(factory), text_cache: Mutex::new(TextCondCache::new(TEXT_COND_CACHE_CAP)), resident: Mutex::new(ResidentNpuGroups::new()), npu_gate: NpuStageGate::new(), gpu_gate: Arc::new(GpuDecodeGate::new()), thermal: Arc::new(AtomicU8::new(ThermalLevel::None as u8)) }
    }

    pub fn uses_npu_decoder(&self) -> bool {
        matches!(self.decoder_backend, AceDecoderBackend::Npu(_))
    }

    /// Attach a shared OS/battery thermal source updated by `EngineRuntime`.
    pub fn with_thermal(mut self, thermal: Arc<AtomicU8>) -> Self {
        self.thermal = thermal;
        self
    }

    pub(crate) fn current_thermal(&self) -> ThermalLevel {
        ThermalLevel::from(self.thermal.load(Ordering::Acquire))
    }

    pub fn bundle_dir(&self) -> &Path { &self.bundle_dir }
    pub fn config(&self) -> &AceConfig { &self.cfg }
    pub fn decoder_supports_256(&self) -> bool {
        match &self.decoder_backend {
            AceDecoderBackend::External(dec) => dec.supports_256(),
            AceDecoderBackend::Npu(_) => false,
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

    /// Park and drop LM, Flow, and Dec resident `Flash` handles so CDSP VA is freed immediately.
    ///
    /// Atomically try-acquires `npu_gate` so direct calls during `warmup()`, `generate_*()`,
    /// or reentrant callbacks fail immediately without racing. Keeps `_gate` alive until all
    /// detached slots finish `park_npu()`/`Drop`, while keeping `resident` and `npu_gate.state`
    /// mutexes strictly unlocked during teardown.
    pub fn park_resident_npu(&self) -> Result<(), TtsError> {
        let _gate = self.npu_gate.try_acquire_for_park()?;
        let (lm, flow, dec, lm_cache) = {
            let mut guard = self.resident.lock().unwrap_or_else(|e| e.into_inner());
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

    /// Pre-warm Stage 1 text conditioning cache and resident LM/Flow NPU subgraph groups
    /// without executing LM, DiT, or Vulkan audio decoding. Emits 0 PCM.
    pub fn warmup(&self, req: &MusicRequest, cancel: &CancelToken) -> Result<(), TtsError> {
        let _reentrant = PipelineReentrantGuard::enter(self)?;
        let npu_guard = self.npu_gate.acquire(cancel)?;
        let cfg = self.effective_config(req)?;
        if cancel.is_cancelled() { return Err(TtsError::Cancelled); }
        let max_frames = cfg.capacity.min(cfg.frames.saturating_mul(16)).max(cfg.frames);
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
            music::shard_ids()
        };
        let (_use_short_dit, flow_shards, _flow_frames, _dit_seq, _eff_text_budget) =
            choose_flow_group(&cfg, prepared.prompt_ids.len(), prepared.lyrics_ids.len(), None, None);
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

    /// Run all stages end-to-end, streaming interleaved 48 kHz stereo PCM chunks as windows finalize.
    pub fn generate_streaming(
        &self, req: &MusicRequest, cancel: &CancelToken,
        on_progress: &mut dyn FnMut(MusicProgress), on_pcm_chunk: &mut dyn FnMut(&[f32]),
    ) -> Result<GeneratedSongInfo, TtsError> {
        self.generate_streaming_with_hooks(req, cancel, on_progress, on_pcm_chunk, &mut |_| {})
    }

    /// Run all stages end-to-end, invoking `on_npu_released` with the finalized DiT latents once
    /// all flow windows complete and `FLOW_SHARDS` are parked (just before releasing the NPU gate
    /// so waiters always observe published state), then draining remaining GPU-decoded PCM chunks.
    pub fn generate_streaming_with_hooks(
        &self, req: &MusicRequest, cancel: &CancelToken,
        on_progress: &mut dyn FnMut(MusicProgress),
        on_pcm_chunk: &mut dyn FnMut(&[f32]),
        on_npu_released: &mut dyn FnMut(&[f32]),
    ) -> Result<GeneratedSongInfo, TtsError> {
        self.generate_streaming_inner(
            req,
            cancel,
            &mut || req.initial_reference_latents.clone(),
            on_progress,
            on_pcm_chunk,
            on_npu_released,
            &mut |_| {},
        )
    }

    /// Streaming variant that resolves `initial_reference_latents` only after acquiring the NPU
    /// stage gate, guaranteeing visibility of any `Pending` anchor published by the preceding
    /// stream before it released the gate.
    pub fn generate_streaming_with_deferred_ref(
        &self, req: &MusicRequest, cancel: &CancelToken,
        resolve_reference: &mut dyn FnMut() -> Option<Vec<f32>>,
        on_progress: &mut dyn FnMut(MusicProgress),
        on_pcm_chunk: &mut dyn FnMut(&[f32]),
        on_npu_released: &mut dyn FnMut(&[f32]),
    ) -> Result<GeneratedSongInfo, TtsError> {
        self.generate_streaming_inner(
            req,
            cancel,
            resolve_reference,
            on_progress,
            on_pcm_chunk,
            on_npu_released,
            &mut |_| {},
        )
    }

    /// Streaming variant that also reports the actual per-stream decoder chunk mode
    /// (`true` when `StreamingLatentDecoder` enters 256f mode, `false` for 128f or fallback).
    #[allow(clippy::too_many_arguments)]
    pub fn generate_streaming_with_mode(
        &self, req: &MusicRequest, cancel: &CancelToken,
        resolve_reference: &mut dyn FnMut() -> Option<Vec<f32>>,
        on_progress: &mut dyn FnMut(MusicProgress),
        on_pcm_chunk: &mut dyn FnMut(&[f32]),
        on_npu_released: &mut dyn FnMut(&[f32]),
        on_decoder_mode_256: &mut dyn FnMut(bool),
    ) -> Result<GeneratedSongInfo, TtsError> {
        self.generate_streaming_inner(
            req,
            cancel,
            resolve_reference,
            on_progress,
            on_pcm_chunk,
            on_npu_released,
            on_decoder_mode_256,
        )
    }

    pub fn generate_song(&self, req: &MusicRequest, cancel: &CancelToken, on_progress: &mut dyn FnMut(MusicProgress)) -> Result<GeneratedSong, TtsError> {
        let mut pcm_stereo = Vec::new();
        let info = self.generate_streaming(req, cancel, on_progress, &mut |c| pcm_stereo.extend_from_slice(c))?;
        Ok(GeneratedSong {
            pcm_stereo, sample_rate: info.sample_rate, channels: info.channels, frames: info.frames,
            music_tokens: info.music_tokens, latents: info.latents, timings: info.timings, resolved_language: info.resolved_language,
        })
    }
}
