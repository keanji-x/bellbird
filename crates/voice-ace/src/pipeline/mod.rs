//! End-to-end staged ACE Music Flash pipeline (TextEnc -> LM -> Multi-Window DiT -> Streaming iSTFT).

pub mod audio;
pub mod factory;
pub mod flow;
pub mod music;
pub mod vk_decoder;

pub use factory::{AceLoadedModel, AceModelFactory, AceMusicRunner};

use std::{
    cell::{Cell, RefCell},
    collections::VecDeque,
    path::{Path, PathBuf},
    sync::{mpsc, Arc, Condvar, Mutex},
    thread::ThreadId,
    time::Duration,
};
use voice_contract::{CancelToken, TtsError};
use voice_runtime::{AccelBackend, LoadedModel};
use crate::{
    assets::AceAssets,
    audio::{LatentDecoder, StreamingLatentDecoder, ACE_CHANNELS, ACE_SAMPLE_RATE, ACE_SAMPLES_PER_LATENT},
    config::{AceConfig, DIT_HIDDEN_DIM, LM_WIDTH},
    dspark::DSPARK_BLOCK_SIZE,
    dspark_flash,
    flow::FlowShards, frontend::{prepare_song, SongPrompt}, invalid,
    music::SampleParams, perf_hint_from_env, vk_decoder::VkAceDecoder, wall_ms, ExpectedRecurrent, Flash,
};

const TEXT_COND_CACHE_CAP: usize = 4;
pub const ROLLING_REDO_FRAMES: usize = 16;

type TextCondKey = (Vec<u32>, Vec<u32>);
type TextCondVal = (Arc<Vec<f32>>, Arc<Vec<f32>>);

/// Fixed-capacity LRU cache for Stage 1 projected text conditioning (`prompt_proj`, `lyrics_proj`).
struct TextCondCache {
    capacity: usize,
    entries: VecDeque<(TextCondKey, TextCondVal)>,
}

impl TextCondCache {
    fn new(capacity: usize) -> Self {
        Self { capacity: capacity.max(1), entries: VecDeque::with_capacity(capacity.max(1)) }
    }

    fn get(&mut self, prompt_ids: &[u32], lyrics_ids: &[u32]) -> Option<TextCondVal> {
        let pos = self.entries.iter().position(|((p, l), _)| p.as_slice() == prompt_ids && l.as_slice() == lyrics_ids)?;
        let entry = self.entries.remove(pos)?;
        let val = (entry.1 .0.clone(), entry.1 .1.clone());
        self.entries.push_back(entry);
        Some(val)
    }

    fn insert(&mut self, prompt_ids: Vec<u32>, lyrics_ids: Vec<u32>, prompt_proj: Arc<Vec<f32>>, lyrics_proj: Arc<Vec<f32>>) {
        if let Some(pos) = self.entries.iter().position(|((p, l), _)| p.as_slice() == prompt_ids.as_slice() && l.as_slice() == lyrics_ids.as_slice()) {
            self.entries.remove(pos);
        } else if self.entries.len() >= self.capacity {
            self.entries.pop_front();
        }
        self.entries.push_back(((prompt_ids, lyrics_ids), (prompt_proj, lyrics_proj)));
    }
}

/// Clamp or drop `initial_reference_latents` against the actual LM token count `total_frames`
/// and window width `window_frames` so early EOS never fails flow rendering and at least 50%
/// of each segment is fresh audio.
///
/// Always retains a contiguous trailing suffix of the previous segment's tail.
pub fn resolve_effective_reference(
    initial_reference: Option<&[f32]>,
    total_frames: usize,
    window_frames: usize,
    redo_frames: usize,
) -> Option<(&[f32], usize)> {
    let ref_lat = initial_reference?;
    if ref_lat.is_empty() || !ref_lat.len().is_multiple_of(crate::config::LATENT_DIM) {
        return None;
    }
    if ref_lat.iter().any(|v| !v.is_finite()) {
        return None;
    }
    if window_frames <= 1 {
        return None;
    }
    // Unconditionally cap reference latents to <= 50% of actual LM tokens and < window width,
    // guaranteeing at least half of emitted PCM is fresh audio (never 1 frame / 40 ms).
    let max_ref = (total_frames / 2).min(window_frames.saturating_sub(1));
    if max_ref == 0 || max_ref <= redo_frames {
        return None;
    }
    let ref_frames = ref_lat.len() / crate::config::LATENT_DIM;
    let keep_frames = ref_frames.min(max_ref);
    let start_elem = (ref_frames - keep_frames) * crate::config::LATENT_DIM;
    Some((&ref_lat[start_elem..], keep_frames))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MusicStage { EncodingText, ComposingLm, RenderingFlow, DecodingAudio }

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MusicProgress { pub stage: MusicStage, pub current: usize, pub total: usize }

#[derive(Debug, Clone)]
pub struct MusicRequest {
    pub prompt: SongPrompt, pub seed: u64, pub sample_params: SampleParams,
    pub dit_steps: Option<usize>, pub dit_cache: Option<u32>, pub loop_depth: Option<usize>,
    pub initial_reference_latents: Option<Vec<f32>>,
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

thread_local! {
    static ACTIVE_PIPELINES: RefCell<Vec<usize>> = const { RefCell::new(Vec::new()) };
}

/// Covers the entire `generate_streaming_*` lifetime (including GPU drain and join) so
/// same-thread reentrancy always fails fast without blocking cross-thread NPU || GPU overlap.
struct PipelineReentrantGuard {
    key: usize,
}

impl PipelineReentrantGuard {
    fn enter(pipe: &AceMusicPipeline) -> Result<Self, TtsError> {
        let key = pipe as *const AceMusicPipeline as usize;
        ACTIVE_PIPELINES.with(|active| {
            let mut list = active.borrow_mut();
            if list.contains(&key) {
                return Err(TtsError::Internal(
                    "AceMusicPipeline generation already in progress".into(),
                ));
            }
            list.push(key);
            Ok(Self { key })
        })
    }
}

impl Drop for PipelineReentrantGuard {
    fn drop(&mut self) {
        ACTIVE_PIPELINES.with(|active| {
            let mut list = active.borrow_mut();
            if let Some(pos) = list.iter().rposition(|&k| k == self.key) {
                list.remove(pos);
            }
        });
    }
}

struct NpuStageState {
    holder: Option<ThreadId>,
    next_ticket: u64,
    queue: VecDeque<u64>,
}

/// Cancellable FIFO NPU stage gate allowing cross-segment NPU || GPU overlap while failing fast
/// on same-thread reentrancy and waking waiters promptly on cancellation.
struct NpuStageGate {
    state: Mutex<NpuStageState>,
    cv: Condvar,
}

struct NpuStageGuard<'a> {
    gate: &'a NpuStageGate,
}

impl Drop for NpuStageGuard<'_> {
    fn drop(&mut self) {
        let mut st = self.gate.state.lock().unwrap_or_else(|e| e.into_inner());
        st.holder = None;
        self.gate.cv.notify_all();
    }
}

impl NpuStageGate {
    fn new() -> Self {
        Self {
            state: Mutex::new(NpuStageState {
                holder: None,
                next_ticket: 0,
                queue: VecDeque::new(),
            }),
            cv: Condvar::new(),
        }
    }

    fn acquire(&self, cancel: &CancelToken) -> Result<NpuStageGuard<'_>, TtsError> {
        let me = std::thread::current().id();
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if st.holder == Some(me) {
            return Err(TtsError::Internal(
                "AceMusicPipeline generation already in progress".into(),
            ));
        }
        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }
        let ticket = st.next_ticket;
        st.next_ticket = st.next_ticket.wrapping_add(1);
        st.queue.push_back(ticket);
        loop {
            if st.holder == Some(me) {
                st.queue.retain(|&t| t != ticket);
                self.cv.notify_all();
                return Err(TtsError::Internal(
                    "AceMusicPipeline generation already in progress".into(),
                ));
            }
            if cancel.is_cancelled() {
                st.queue.retain(|&t| t != ticket);
                self.cv.notify_all();
                return Err(TtsError::Cancelled);
            }
            if st.holder.is_none() && st.queue.front().copied() == Some(ticket) {
                st.queue.pop_front();
                st.holder = Some(me);
                return Ok(NpuStageGuard { gate: self });
            }
            let (next, _) = self
                .cv
                .wait_timeout(st, Duration::from_millis(10))
                .unwrap_or_else(|e| e.into_inner());
            st = next;
        }
    }

    #[cfg(test)]
    fn is_held(&self) -> bool {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).holder.is_some()
    }
}

/// Staged ACE Music pipeline that activates and parks each subgraph group sequentially.
pub struct AceMusicPipeline {
    assets: Arc<AceAssets>,
    cfg: AceConfig,
    runtime_dir: PathBuf,
    bundle_dir: PathBuf,
    decoder: Arc<dyn LatentDecoder>,
    backend_override: Option<Arc<dyn AccelBackend>>,
    text_cache: Mutex<TextCondCache>,
    npu_gate: NpuStageGate,
}

impl AceMusicPipeline {
    pub fn open(assets: Arc<AceAssets>, runtime_dir: PathBuf, bundle_dir: PathBuf, cfg: AceConfig, vk_mode: i32) -> Result<Self, TtsError> {
        cfg.verify_against_assets(&assets)?;
        let decoder = Arc::new(VkAceDecoder::open_auto(Some(&runtime_dir), assets.vk_decoder_blob()?, vk_mode)?);
        Ok(Self::with_decoder(assets, runtime_dir, bundle_dir, cfg, decoder))
    }
    pub fn with_decoder(assets: Arc<AceAssets>, runtime_dir: PathBuf, bundle_dir: PathBuf, cfg: AceConfig, decoder: Arc<dyn LatentDecoder>) -> Self {
        Self { assets, cfg, runtime_dir, bundle_dir, decoder, backend_override: None, text_cache: Mutex::new(TextCondCache::new(TEXT_COND_CACHE_CAP)), npu_gate: NpuStageGate::new() }
    }
    pub fn with_backend_and_decoder(assets: Arc<AceAssets>, bundle_dir: PathBuf, cfg: AceConfig, backend: Arc<dyn AccelBackend>, decoder: Arc<dyn LatentDecoder>) -> Self {
        Self { assets, cfg, runtime_dir: PathBuf::new(), bundle_dir, decoder, backend_override: Some(backend), text_cache: Mutex::new(TextCondCache::new(TEXT_COND_CACHE_CAP)), npu_gate: NpuStageGate::new() }
    }
    pub fn bundle_dir(&self) -> &Path { &self.bundle_dir }
    pub fn config(&self) -> &AceConfig { &self.cfg }
    pub fn is_healthy(&self) -> bool {
        !self.backend_override.as_ref().is_some_and(|b| b.health().is_poisoned())
    }

    fn effective_config(&self, req: &MusicRequest) -> Result<AceConfig, TtsError> {
        let mut cfg = self.cfg.clone();
        if let Some(s) = req.dit_steps { cfg.dit_steps = s; }
        if let Some(c) = req.dit_cache { cfg.dit_cache = c; }
        if let Some(d) = req.loop_depth { cfg.loop_depth = d; }
        cfg.verify_against_assets(&self.assets)?;
        Ok(cfg)
    }

    fn with_group<T>(&self, cfg: &AceConfig, ids: &[&str], cancel: &CancelToken, f: impl FnOnce(&Flash) -> Result<T, TtsError>) -> Result<T, TtsError> {
        if cancel.is_cancelled() { return Err(TtsError::Cancelled); }
        let flash = match &self.backend_override {
            Some(be) => {
                let exp = ExpectedRecurrent { capacity: cfg.capacity, hidden: LM_WIDTH, ctrl_w: cfg.ctrl_width()?, prefill: cfg.prefill };
                Flash::from_backend(be.clone(), &self.bundle_dir, ids, perf_hint_from_env(), Some(exp), cfg.flat_layout, cfg.model_fp, Some((self.assets.model_fp(), self.assets.dims_tuple())))?
            }
            None => Flash::open_with_dirs(&self.runtime_dir, &self.bundle_dir, ids, cfg, &self.assets)?,
        };
        if cancel.is_cancelled() { return Err(TtsError::Cancelled); }
        flash.activate_npu()?;
        let res = f(&flash);
        let _ = flash.park_npu();
        res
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
        )
    }

    fn generate_streaming_inner(
        &self, req: &MusicRequest, cancel: &CancelToken,
        resolve_reference: &mut dyn FnMut() -> Option<Vec<f32>>,
        on_progress: &mut dyn FnMut(MusicProgress),
        on_pcm_chunk: &mut dyn FnMut(&[f32]),
        on_npu_released: &mut dyn FnMut(&[f32]),
    ) -> Result<GeneratedSongInfo, TtsError> {
        let _reentrant = PipelineReentrantGuard::enter(self)?;
        let mut npu_guard = Some(self.npu_gate.acquire(cancel)?);
        let resolved_reference = resolve_reference();
        let (t_total, cfg) = (wall_ms(), self.effective_config(req)?);
        req.sample_params.validate()?;
        if cancel.is_cancelled() { return Err(TtsError::Cancelled); }
        let max_frames = cfg.capacity.min(cfg.frames.saturating_mul(16)).max(cfg.frames);
        let prepared = prepare_song(&req.prompt, self.assets.tokenizer(), self.assets.special_tokens(), &cfg, max_frames)?;
        let (p_len, l_len) = (prepared.prompt_ids.len(), prepared.lyrics_ids.len());
        let exp_l = cfg.lyrics_max.checked_mul(DIT_HIDDEN_DIM).ok_or_else(|| invalid("lyrics_max * DIT_HIDDEN_DIM overflow"))?;
        let keep_l = l_len.checked_mul(DIT_HIDDEN_DIM).ok_or_else(|| invalid("l_len * DIT_HIDDEN_DIM overflow"))?;
        let exp_p = cfg.prompt_max.checked_mul(DIT_HIDDEN_DIM).ok_or_else(|| invalid("prompt_max * DIT_HIDDEN_DIM overflow"))?;
        let keep_p = p_len.checked_mul(DIT_HIDDEN_DIM).ok_or_else(|| invalid("p_len * DIT_HIDDEN_DIM overflow"))?;

        // Stage 1: EncodingText with 4-entry LRU cache (lyrics0/1 then prompt0/1 on miss).
        let t_text = wall_ms();
        let cached = self.text_cache.lock().ok().and_then(|mut c| c.get(&prepared.prompt_ids, &prepared.lyrics_ids));
        let (prompt_proj, lyrics_proj, text_ms) = if let Some((pp, lp)) = cached {
            on_progress(MusicProgress { stage: MusicStage::EncodingText, current: 2, total: 2 });
            (pp, lp, 0.0)
        } else {
            let lyrics_in = self.assets.embed_lyrics(&prepared.lyrics_ids, cfg.lyrics_max)?;
            let mut lyrics_vec = self.with_group(&cfg, &["lyrics0", "lyrics1"], cancel, |m| {
                let mid = m.run("lyrics0", &lyrics_in, cancel)?; m.run("lyrics1", &mid, cancel)
            })?;
            if lyrics_vec.len() != exp_l { return Err(invalid("lyrics1 output length mismatch")); }
            lyrics_vec.truncate(keep_l);
            on_progress(MusicProgress { stage: MusicStage::EncodingText, current: 1, total: 2 });
            if cancel.is_cancelled() { return Err(TtsError::Cancelled); }

            let prompt_in = self.assets.embed_prompt(&prepared.prompt_ids, cfg.prompt_max)?;
            let mut prompt_vec = self.with_group(&cfg, &["prompt0", "prompt1"], cancel, |m| {
                let mid = m.run("prompt0", &prompt_in, cancel)?; m.run("prompt1", &mid, cancel)
            })?;
            if prompt_vec.len() != exp_p { return Err(invalid("prompt1 output length mismatch")); }
            prompt_vec.truncate(keep_p);
            on_progress(MusicProgress { stage: MusicStage::EncodingText, current: 2, total: 2 });
            let pp = Arc::new(prompt_vec);
            let lp = Arc::new(lyrics_vec);
            if let Ok(mut c) = self.text_cache.lock() {
                c.insert(prepared.prompt_ids.clone(), prepared.lyrics_ids.clone(), pp.clone(), lp.clone());
            }
            (pp, lp, wall_ms() - t_text)
        };
        if cancel.is_cancelled() { return Err(TtsError::Cancelled); }

        // Stage 2: ComposingLm (DSpark v8 when declared & fits capacity, else ace-v1 stateful LM).
        let t_lm = wall_ms();
        let music_tokens = if cfg.dspark.is_some() {
            let markov = self.assets.dspark_markov()
                .ok_or_else(|| invalid("bundle declares dspark but .qtts is missing ace.dspark.markov_blob"))?;
            if prepared.lm_prefix_ids.len().checked_add(DSPARK_BLOCK_SIZE).is_some_and(|n| n <= cfg.capacity) {
                self.with_group(&cfg, &dspark_flash::DSPARK_SHARD_IDS, cancel, |m| {
                    let mut lm_prog = |cur, tot| on_progress(MusicProgress { stage: MusicStage::ComposingLm, current: cur, total: tot });
                    dspark_flash::generate_dspark_flash(m, &self.assets, &cfg, markov, &prepared.lm_prefix_ids, prepared.target_frames, req.seed, req.sample_params, Some(&mut lm_prog), cancel)
                })?.tokens
            } else {
                self.with_group(&cfg, music::shard_ids(), cancel, |m| {
                    let mut lm_prog = |cur, tot| on_progress(MusicProgress { stage: MusicStage::ComposingLm, current: cur, total: tot });
                    music::generate_stateful_in_memory(m, &self.assets, &cfg, &prepared.lm_prefix_ids, prepared.target_frames, req.seed, req.sample_params, Some(&mut lm_prog), cancel)
                })?
            }
        } else {
            self.with_group(&cfg, music::shard_ids(), cancel, |m| {
                let mut lm_prog = |cur, tot| on_progress(MusicProgress { stage: MusicStage::ComposingLm, current: cur, total: tot });
                music::generate_stateful_in_memory(m, &self.assets, &cfg, &prepared.lm_prefix_ids, prepared.target_frames, req.seed, req.sample_params, Some(&mut lm_prog), cancel)
            })?
        };
        let lm_ms = wall_ms() - t_lm;
        if cancel.is_cancelled() { return Err(TtsError::Cancelled); }
        if music_tokens.len() < 2 { return Err(invalid("music LM emitted fewer than 2 tokens")); }

        // Stage 3: RenderingFlow (NPU) || DecodingAudio (GPU Vulkan 48 kHz Stereo iSTFT).
        // Select short_dit shard group when sequence and optional reference fit within short window.
        let use_short_dit = cfg.short_dit.as_ref().is_some_and(|sd| {
            if sd.frames < 4 || music_tokens.len() > sd.frames {
                return false;
            }
            if resolved_reference.is_none() {
                return true;
            }
            let sd_redo = (sd.frames / 2).min(256).min(ROLLING_REDO_FRAMES);
            let long_redo = (cfg.frames / 2).min(256).min(ROLLING_REDO_FRAMES);
            let short_ref = resolve_effective_reference(resolved_reference.as_deref(), music_tokens.len(), sd.frames, sd_redo);
            let long_ref = resolve_effective_reference(resolved_reference.as_deref(), music_tokens.len(), cfg.frames, long_redo);
            matches!((short_ref, long_ref), (None, None)) || matches!((short_ref, long_ref), (Some((_, sn)), Some((_, ln))) if sn == ln)
        });
        let (flow_shards, flow_frames) = match (&cfg.short_dit, use_short_dit) {
            (Some(sd), true) => (FlowShards::short(sd.frames), sd.frames),
            _ => (FlowShards::long(), cfg.frames),
        };
        let flow_shard_refs = flow_shards.as_refs();
        let redo_frames = (flow_frames / 2).min(256).min(ROLLING_REDO_FRAMES);
        let (effective_ref, skip_frames) = match resolve_effective_reference(
            resolved_reference.as_deref(),
            music_tokens.len(),
            flow_frames,
            redo_frames,
        ) {
            Some((slice, frames)) => (Some(slice), frames),
            None => (None, 0),
        };
        let samples_per_latent_f32 = ACE_SAMPLES_PER_LATENT
            .checked_mul(ACE_CHANNELS)
            .ok_or_else(|| invalid("samples_per_latent overflow"))?;
        let initial_skip_samples = skip_frames
            .checked_mul(samples_per_latent_f32)
            .ok_or_else(|| invalid("skip_samples overflow"))?;
        let target_samples = music_tokens.len()
            .checked_sub(skip_frames)
            .and_then(|n| n.checked_mul(samples_per_latent_f32))
            .ok_or_else(|| invalid("target_samples overflow"))?;

        let t_flow_wall = wall_ms();
        let (latents, emitted_samples, flow_ms, decode_ms) = std::thread::scope(|scope| -> Result<(Vec<f32>, usize, f64, f64), TtsError> {
            let (lat_tx, lat_rx) = mpsc::sync_channel::<(Vec<f32>, bool)>(2);
            let (pcm_tx, pcm_rx) = mpsc::sync_channel::<Result<Vec<f32>, TtsError>>(4);
            let worker_dec = self.decoder.clone();
            let worker_assets = self.assets.clone();
            let worker_cancel = cancel.clone();

            let gpu_handle = scope.spawn(move || -> f64 {
                let mut stream_dec = StreamingLatentDecoder::new(worker_dec);
                let mut remaining_skip = initial_skip_samples;
                let mut worker_decode_ms = 0.0f64;
                while let Ok((finalized, is_final)) = lat_rx.recv() {
                    if worker_cancel.is_cancelled() {
                        let _ = pcm_tx.send(Err(TtsError::Cancelled));
                        break;
                    }
                    let mut send_aborted = false;
                    let mut send_wait_ms = 0.0f64;
                    let mut on_chunk = |chunk: &[f32]| {
                        if send_aborted { return; }
                        let slice = if remaining_skip >= chunk.len() {
                            remaining_skip -= chunk.len();
                            return;
                        } else if remaining_skip > 0 {
                            let s = &chunk[remaining_skip..];
                            remaining_skip = 0;
                            s
                        } else {
                            chunk
                        };
                        if !slice.is_empty() {
                            let ts = wall_ms();
                            if pcm_tx.send(Ok(slice.to_vec())).is_err() {
                                send_aborted = true;
                            }
                            send_wait_ms += wall_ms() - ts;
                        }
                    };
                    let td = wall_ms();
                    let res = stream_dec.push_finalized_latents(
                        &finalized,
                        is_final,
                        |f, dst| worker_assets.silence_latent_row(f, dst),
                        &worker_cancel,
                        &mut on_chunk,
                    );
                    // R2 P2-3: Exclude channel backpressure wait from GPU compute decode_ms.
                    worker_decode_ms += (wall_ms() - td - send_wait_ms).max(0.0);
                    if let Err(err) = res {
                        let _ = pcm_tx.send(Err(err));
                        break;
                    }
                    if send_aborted || is_final {
                        break;
                    }
                }
                worker_decode_ms
            });

            let mut lat_tx_opt = Some(lat_tx);
            let mut pcm_rx_opt = Some(pcm_rx);
            let emitted_cell = Cell::new(0usize);

            let emit_item = |item: Result<Vec<f32>, TtsError>,
                             emitted: &Cell<usize>,
                             on_prog: &mut dyn FnMut(MusicProgress),
                             on_pcm: &mut dyn FnMut(&[f32])|
             -> Result<(), TtsError> {
                let chunk = item?;
                if cancel.is_cancelled() { return Err(TtsError::Cancelled); }
                on_pcm(&chunk);
                let next_emitted = emitted.get() + chunk.len();
                emitted.set(next_emitted);
                if cancel.is_cancelled() { return Err(TtsError::Cancelled); }
                on_prog(MusicProgress { stage: MusicStage::DecodingAudio, current: next_emitted, total: target_samples });
                Ok(())
            };

            let drain_ready = |rx: &mpsc::Receiver<Result<Vec<f32>, TtsError>>,
                               emitted: &Cell<usize>,
                               on_prog: &mut dyn FnMut(MusicProgress),
                               on_pcm: &mut dyn FnMut(&[f32])|
             -> Result<(), TtsError> {
                while let Ok(item) = rx.try_recv() {
                    emit_item(item, emitted, on_prog, on_pcm)?;
                }
                Ok(())
            };

            let t_flow_only = wall_ms();
            let flow_res = self.with_group(&cfg, &flow_shard_refs, cancel, |m| {
                let prog_cell = RefCell::new(&mut *on_progress);
                let pcm_cell = RefCell::new(&mut *on_pcm_chunk);
                let mut flow_prog = |cur, tot| {
                    (prog_cell.borrow_mut())(MusicProgress { stage: MusicStage::RenderingFlow, current: cur, total: tot });
                };
                let mut on_win = |finalized: &[f32], _fin_frames: usize, is_final: bool| -> Result<(), TtsError> {
                    let rx = pcm_rx_opt.as_ref().ok_or_else(|| TtsError::Internal("PCM channel closed".into()))?;
                    let tx = lat_tx_opt.as_ref().ok_or_else(|| TtsError::Internal("latent channel closed".into()))?;
                    let mut pending = Some((finalized.to_vec(), is_final));
                    while let Some(msg) = pending.take() {
                        if cancel.is_cancelled() { return Err(TtsError::Cancelled); }
                        drain_ready(rx, &emitted_cell, *prog_cell.borrow_mut(), *pcm_cell.borrow_mut())?;
                        match tx.try_send(msg) {
                            Ok(()) => break,
                            Err(mpsc::TrySendError::Full(returned)) => {
                                pending = Some(returned);
                                match rx.recv_timeout(Duration::from_millis(2)) {
                                    Ok(item) => emit_item(item, &emitted_cell, *prog_cell.borrow_mut(), *pcm_cell.borrow_mut())?,
                                    Err(mpsc::RecvTimeoutError::Timeout) => {}
                                    Err(mpsc::RecvTimeoutError::Disconnected) => {
                                        return Err(if cancel.is_cancelled() {
                                            TtsError::Cancelled
                                        } else {
                                            TtsError::Internal("GPU decoder thread disconnected".into())
                                        });
                                    }
                                }
                            }
                            Err(mpsc::TrySendError::Disconnected(_)) => {
                                drain_ready(rx, &emitted_cell, *prog_cell.borrow_mut(), *pcm_cell.borrow_mut())?;
                                return Err(if cancel.is_cancelled() {
                                    TtsError::Cancelled
                                } else {
                                    TtsError::Internal("GPU decoder thread disconnected".into())
                                });
                            }
                        }
                    }
                    drain_ready(rx, &emitted_cell, *prog_cell.borrow_mut(), *pcm_cell.borrow_mut())?;
                    Ok(())
                };
                let mut flow_step = || -> Result<(), TtsError> {
                    if let Some(rx) = pcm_rx_opt.as_ref() {
                        drain_ready(rx, &emitted_cell, *prog_cell.borrow_mut(), *pcm_cell.borrow_mut())?;
                    }
                    Ok(())
                };
                flow::render_multi_window_latents_streaming_with_shards(
                    m, &self.assets, &cfg, &prompt_proj, &lyrics_proj, &music_tokens,
                    req.seed, effective_ref, Some(&mut flow_prog), Some(&mut flow_step), &mut on_win,
                    use_short_dit, &flow_shards, cancel,
                )
            });

            // DiT NPU subgraphs are now parked & freed (~1 GB Hexagon RAM reclaimed)
            // before we block to drain any remaining GPU-decoded PCM chunks.
            let flow_ms = (wall_ms() - t_flow_only).max(0.0);
            drop(lat_tx_opt.take());

            let latents = match flow_res {
                Ok(l) => l,
                Err(err) => {
                    drop(npu_guard.take());
                    drop(pcm_rx_opt.take());
                    let _ = gpu_handle.join();
                    return Err(err);
                }
            };

            // Invoke on_npu_released BEFORE dropping npu_guard (FLOW_SHARDS are already parked &
            // dropped) so any waiter awakened by drop(npu_guard) is guaranteed to observe published
            // speculative anchors and flags.
            if !cancel.is_cancelled() {
                on_npu_released(&latents);
            }
            drop(npu_guard.take());

            let mut drain_err: Option<TtsError> = None;
            if let Some(rx) = pcm_rx_opt.as_ref() {
                while let Ok(item) = rx.recv() {
                    if let Err(err) = emit_item(item, &emitted_cell, &mut *on_progress, &mut *on_pcm_chunk) {
                        drain_err = Some(err);
                        break;
                    }
                }
            }
            drop(pcm_rx_opt.take());

            let worker_decode_ms = gpu_handle.join()
                .map_err(|_| TtsError::Internal("GPU decoder thread panicked".into()))?;

            if let Some(err) = drain_err {
                return Err(err);
            }
            if cancel.is_cancelled() {
                return Err(TtsError::Cancelled);
            }
            let emitted_samples = emitted_cell.get();
            if emitted_samples != target_samples {
                return Err(invalid(format!(
                    "decoded sample count mismatch: emitted {emitted_samples} != expected {target_samples}"
                )));
            }
            Ok((latents, emitted_samples, flow_ms, worker_decode_ms))
        })?;

        let _ = t_flow_wall;
        let timings = StageTimings { text_ms, lm_ms, flow_ms, decode_ms, total_ms: wall_ms() - t_total };
        Ok(GeneratedSongInfo {
            sample_rate: ACE_SAMPLE_RATE, channels: ACE_CHANNELS, frames: music_tokens.len(),
            total_samples: emitted_samples, music_tokens, latents, timings, resolved_language: prepared.resolved_language,
        })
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::{ACE_STFT_BINS, ACE_STFT_STEPS, DECODER_CHUNK_FRAMES, DECODER_SPEC_FLOATS};
    use crate::config::{LATENT_DIM, LM_VOCAB, TEXT_DIM};
    use voice_hal::plugin_abi::{AccelInfo, AccelRunParams, TensorIn, TensorOut};
    use voice_runtime::{AccelBackendHealth, AccelTarget, CompiledSubgraph, PerfHint};

    const ZERO_SHA: &str = "0000000000000000000000000000000000000000000000000000000000000000";
    struct MockSg { id: String, health: Arc<AccelBackendHealth>, info: AccelInfo }
    impl CompiledSubgraph for MockSg {
        fn subgraph_id(&self) -> &str { &self.id }
        fn backend_name(&self) -> &str { "mock" }
        fn info(&self) -> &AccelInfo { &self.info }
        fn health(&self) -> &Arc<AccelBackendHealth> { &self.health }
        fn run_raw(&self, _: &[TensorIn<'_>], outs: &mut [TensorOut<'_>], _: &AccelRunParams) -> Result<(), String> {
            for o in outs {
                o.data.fill(0.0);
                if self.id == "head" { o.data[1] = 5.0; } else if self.id == "tail" { o.data.fill(0.1); }
            }
            Ok(())
        }
    }
    struct MockBe { health: Arc<AccelBackendHealth>, opened: Arc<Mutex<Vec<String>>> }
    impl AccelBackend for MockBe {
        fn backend_id(&self) -> &str { "qnn" }
        fn target(&self) -> AccelTarget { AccelTarget::from_tag("qnn:v79").unwrap() }
        fn health(&self) -> &Arc<AccelBackendHealth> { &self.health }
        fn open_subgraph(&self, id: &str, _: &Path, _: [u8; 16], _: PerfHint) -> Result<Arc<dyn CompiledSubgraph>, TtsError> {
            self.opened.lock().unwrap().push(id.to_string());
            let info = AccelInfo { abi_version: 3, max_batch: 1, flags: 0, backend_id: "qnn".into(), target_tag: "qnn:v79".into(), backend_name: "mock".into() };
            Ok(Arc::new(MockSg { id: id.to_string(), health: self.health.clone(), info }))
        }
    }
    struct MockDec(Arc<std::sync::atomic::AtomicUsize>);
    impl LatentDecoder for MockDec {
        fn decode_128(&self, lat: &[f32], out: &mut [f32]) -> Result<(), TtsError> {
            assert_eq!((lat.len(), out.len()), (DECODER_CHUNK_FRAMES * LATENT_DIM, DECODER_SPEC_FLOATS));
            self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            out.fill(0.0);
            let plane = ACE_STFT_STEPS * ACE_STFT_BINS;
            for t in 0..ACE_STFT_STEPS { (out[t * ACE_STFT_BINS], out[2 * plane + t * ACE_STFT_BINS]) = (409.6, -409.6); }
            Ok(())
        }
    }

    fn write_flow_audits(dir: &Path, frames: usize, dit_seq: usize, suffix: &str) {
        let put = |id: &str, body: String| std::fs::write(dir.join(format!("{id}{suffix}.audit.json")), body).unwrap();
        put("front_cond", format!(r#"{{"source_sha256":"{ZERO_SHA}","inputs":{{"x":[{},128]}},"outputs":{{"y":[{frames},{DIT_HIDDEN_DIM}]}}}}"#, frames * 37));
        put("front_step", format!(r#"{{"source_sha256":"{ZERO_SHA}","inputs":{{"x":[{},128]}},"outputs":{{"y":[{},{DIT_HIDDEN_DIM}]}}}}"#, frames + 2, frames + 1));
        for id in ["dit0", "dit1", "dit2"] {
            put(id, format!(r#"{{"source_sha256":"{ZERO_SHA}","inputs":{{"x":[{dit_seq},{DIT_HIDDEN_DIM}],"valid_mask":[{dit_seq},1]}},"outputs":{{"y":[{dit_seq},{DIT_HIDDEN_DIM}]}}}}"#));
        }
        put("tail", format!(r#"{{"source_sha256":"{ZERO_SHA}","inputs":{{"x":[{dit_seq},{DIT_HIDDEN_DIM}],"valid_mask":[{dit_seq},1]}},"outputs":{{"y":[{frames},{LATENT_DIM}]}}}}"#));
    }

    fn write_audits(dir: &Path, cfg: &AceConfig) {
        let (cw, f, ds, pmax, lmax) = (cfg.ctrl_width().unwrap(), cfg.frames, cfg.dit_seq, cfg.prompt_max, cfg.lyrics_max);
        let put = |id: &str, body: String| std::fs::write(dir.join(format!("{id}.audit.json")), body).unwrap();
        for (id, mx) in [("lyrics0", lmax), ("lyrics1", lmax), ("prompt0", pmax), ("prompt1", pmax)] {
            let out_dim = if id.ends_with('0') { TEXT_DIM } else { DIT_HIDDEN_DIM };
            put(id, format!(r#"{{"source_sha256":"{ZERO_SHA}","inputs":{{"x":[{mx},{TEXT_DIM}]}},"outputs":{{"y":[{mx},{out_dim}]}}}}"#));
        }
        for i in 0..6 {
            put(&format!("music{i}"), format!(r#"{{"source_sha256":"{ZERO_SHA}","inputs":{{"hidden_in":[1,{LM_WIDTH}],"ctrl_in":[1,{cw}],"gdn_in":[8,128],"k_in":[4,{},128],"v_in":[4,{},128]}},"outputs":{{"hidden_out":[1,{LM_WIDTH}]}}}}"#, cfg.capacity, cfg.capacity));
        }
        put("write", format!(r#"{{"source_sha256":"{ZERO_SHA}","inputs":{{"x":[1,{LM_WIDTH}]}},"outputs":{{"y":[1,{LM_WIDTH}]}}}}"#));
        put("head", format!(r#"{{"source_sha256":"{ZERO_SHA}","inputs":{{"x":[1,{LM_WIDTH}]}},"outputs":{{"y":[1,{LM_VOCAB}]}}}}"#));
        write_flow_audits(dir, f, ds, "");
    }

    #[test]
    fn mock_pipeline_runs_end_to_end_multi_window_cancel_and_validation() {
        let tmp = crate::TempTestDir::new("pipe");
        // frames=72 (max time_embed tick=15 < 16 synthetic rows), 5.5s -> 137 frames (3 DiT windows, 2 decoder chunks).
        let (cap, frames, pmax, lmax, budget, fp) = (640, 72, 128, 128, 250, [0x42; 16]);
        let assets = Arc::new(crate::assets::tests::open_synth_assets(&tmp.0.join("m.qtts"), cap, frames, pmax, lmax, budget, fp));
        let cfg = AceConfig {
            target: "v79".into(), capacity: cap, frames, prefill: 16, prompt_len: pmax, lyrics_len: lmax,
            dit_seq: budget + 2 + frames, include_decoder: false, loop_depth: 1, dit_steps: 2, dit_cache: 0,
            tokens: frames, varlen: true, prompt_max: pmax, lyrics_max: lmax, text_budget: budget,
            dit_masked: true, front_split: true, flat_layout: true, model_fp: Some(fp), dspark: None, short_dit: None,
        };
        write_audits(&tmp.0, &cfg);
        let (dec_calls, opened) = (Arc::new(std::sync::atomic::AtomicUsize::new(0)), Arc::new(Mutex::new(Vec::new())));
        let pipe = AceMusicPipeline::with_backend_and_decoder(assets, tmp.0.clone(), cfg.clone(), Arc::new(MockBe { health: Arc::new(AccelBackendHealth::new()), opened: opened.clone() }), Arc::new(MockDec(dec_calls.clone())));
        let req = MusicRequest {
            prompt: SongPrompt { caption: "ambient lofi beat".into(), lyrics: "".into(), duration_secs: 5.5, bpm: Some(90), keyscale: Some("C minor".into()), timesignature: Some("4/4".into()), language: None },
            seed: 7, sample_params: SampleParams { temperature: 0.0, ..Default::default() },
            dit_steps: None, dit_cache: None, loop_depth: None, initial_reference_latents: None,
        };
        let (mut stages, mut chunks, mut streamed) = (Vec::new(), 0usize, Vec::new());
        let info = pipe.generate_streaming(&req, &CancelToken::new(), &mut |p| stages.push(p), &mut |c| { chunks += 1; streamed.extend_from_slice(c); }).unwrap();
        assert_eq!((info.frames, info.sample_rate, info.channels, info.total_samples), (137, ACE_SAMPLE_RATE, ACE_CHANNELS, 137 * ACE_SAMPLES_PER_LATENT * ACE_CHANNELS));
        assert!(streamed.len() == info.total_samples && chunks >= 2 && dec_calls.load(std::sync::atomic::Ordering::SeqCst) >= 2);
        let pos = |s| stages.iter().position(|p| p.stage == s).unwrap();
        assert!(pos(MusicStage::EncodingText) < pos(MusicStage::ComposingLm) && pos(MusicStage::ComposingLm) < pos(MusicStage::RenderingFlow) && pos(MusicStage::RenderingFlow) < pos(MusicStage::DecodingAudio));
        let mut bad = req.clone(); bad.prompt.caption = "   ".into();
        assert!(pipe.generate_song(&bad, &CancelToken::new(), &mut |_| {}).is_err());
        let tok = CancelToken::new(); tok.cancel();
        assert!(matches!(pipe.generate_song(&req, &tok, &mut |_| {}), Err(TtsError::Cancelled)));

        // Regression: stage-transition cancel prevents loading ComposingLm shards.
        opened.lock().unwrap().clear();
        let mid_tok = CancelToken::new();
        assert!(matches!(
            pipe.generate_song(&req, &mid_tok, &mut |p| { if p.stage == MusicStage::EncodingText && p.current == 2 { mid_tok.cancel(); } }),
            Err(TtsError::Cancelled)
        ));
        assert!(!opened.lock().unwrap().iter().any(|s| s == "music0"));

        // Regression: reentrant call fails fast via in_flight Mutex.
        let mut reenter_err = String::new();
        let _ = pipe.generate_song(&req, &CancelToken::new(), &mut |p| {
            if p.stage == MusicStage::EncodingText && reenter_err.is_empty() {
                reenter_err = pipe.generate_song(&req, &CancelToken::new(), &mut |_| {}).unwrap_err().to_string();
            }
        });
        assert!(reenter_err.contains("already in progress"), "got: {reenter_err}");

        // Regression: cancel inside final (2nd) on_pcm_chunk returns Cancelled and omits final DecodingAudio progress.
        let (fin_tok, mut fin_chunks, mut fin_prog) = (CancelToken::new(), 0usize, Vec::new());
        assert!(matches!(
            pipe.generate_streaming(&req, &fin_tok, &mut |p| fin_prog.push(p), &mut |_| {
                fin_chunks += 1;
                if fin_chunks == 2 { fin_tok.cancel(); }
            }),
            Err(TtsError::Cancelled)
        ));
        assert_eq!(fin_chunks, 2);
        assert!(!fin_prog.iter().any(|p| p.stage == MusicStage::DecodingAudio && p.current == p.total));

        // Regression: oversized prompt_max / lyrics_max rejected by AceConfig::validate().
        let mut huge_p = cfg.clone(); huge_p.prompt_max = 10_000;
        assert!(huge_p.validate().is_err());
        let mut huge_l = cfg; huge_l.lyrics_max = usize::MAX / 2;
        assert!(huge_l.validate().is_err());
    }

    #[test]
    fn resolve_effective_reference_handles_early_eos_and_trailing_clamp() {
        let mut ref_60 = vec![0.0f32; 60 * LATENT_DIM];
        for f in 0..60 {
            ref_60[f * LATENT_DIM] = f as f32;
        }
        // Normal fit: ref (60) < total (120) and < window (72).
        let (s, n) = resolve_effective_reference(Some(&ref_60), 120, 72, 16).unwrap();
        assert_eq!((n, s[0]), (60, 0.0));

        // Early EOS: total=80, ref=100 (>= total) -> clamp to trailing allowed = min(80/2, 71) = 40.
        let mut ref_100 = vec![0.0f32; 100 * LATENT_DIM];
        for f in 0..100 {
            ref_100[f * LATENT_DIM] = f as f32;
        }
        let (s2, n2) = resolve_effective_reference(Some(&ref_100), 80, 72, 16).unwrap();
        assert_eq!((n2, s2[0]), (40, 60.0));

        // R2 P1-3: t = ref_frames + 1 (129 vs 128) MUST clamp unconditionally to t / 2 = 64
        // (never keep 128 frames leaving only 1 frame / 40 ms of fresh audio).
        let mut ref_128 = vec![0.0f32; 128 * LATENT_DIM];
        for f in 0..128 {
            ref_128[f * LATENT_DIM] = f as f32;
        }
        let (s3, n3) = resolve_effective_reference(Some(&ref_128), 129, 768, 16).unwrap();
        assert_eq!((n3, s3[0]), (64, 64.0));
        assert!(129 - n3 >= 129 / 2);

        // When t = ref_frames + 1 yields max_ref <= redo (e.g. t = 33, max_ref = 16 == redo), drop.
        assert!(resolve_effective_reference(Some(&ref_128[..32 * LATENT_DIM]), 33, 768, 16).is_none());

        // Early EOS where allowed (32/2 = 16) <= redo (16) -> drop reference.
        assert!(resolve_effective_reference(Some(&ref_100), 32, 72, 16).is_none());
        // Very short EOS (total <= redo + 1) -> drop reference.
        assert!(resolve_effective_reference(Some(&ref_60), 17, 72, 16).is_none());
        // Non-finite reference -> drop cleanly.
        ref_60[3] = f32::NAN;
        assert!(resolve_effective_reference(Some(&ref_60), 120, 72, 16).is_none());
    }

    #[test]
    fn pipeline_skips_reference_prefix_pcm_and_survives_oversized_ref_on_short_generation() {
        let tmp = crate::TempTestDir::new("pipe_roll");
        let (cap, frames, pmax, lmax, budget, fp) = (640, 72, 128, 128, 250, [0x42; 16]);
        let assets = Arc::new(crate::assets::tests::open_synth_assets(&tmp.0.join("m.qtts"), cap, frames, pmax, lmax, budget, fp));
        let cfg = AceConfig {
            target: "v79".into(), capacity: cap, frames, prefill: 16, prompt_len: pmax, lyrics_len: lmax,
            dit_seq: budget + 2 + frames, include_decoder: false, loop_depth: 1, dit_steps: 2, dit_cache: 0,
            tokens: frames, varlen: true, prompt_max: pmax, lyrics_max: lmax, text_budget: budget,
            dit_masked: true, front_split: true, flat_layout: true, model_fp: Some(fp), dspark: None, short_dit: None,
        };
        write_audits(&tmp.0, &cfg);
        let pipe = AceMusicPipeline::with_backend_and_decoder(
            assets,
            tmp.0.clone(),
            cfg,
            Arc::new(MockBe { health: Arc::new(AccelBackendHealth::new()), opened: Arc::new(Mutex::new(Vec::new())) }),
            Arc::new(MockDec(Arc::new(std::sync::atomic::AtomicUsize::new(0)))),
        );

        // 1. 5.5s (137 tokens) with 30-frame reference -> emits exact (137 - 30) frames PCM,
        //    progress reaches target_samples, and info.latents keeps all 137 frames.
        let mut ref_30 = vec![0.0f32; 30 * LATENT_DIM];
        for (i, v) in ref_30.iter_mut().enumerate() {
            *v = (i % 7) as f32 * 0.01;
        }
        let req = MusicRequest {
            prompt: SongPrompt { caption: "ambient lofi".into(), lyrics: "".into(), duration_secs: 5.5, bpm: Some(90), keyscale: Some("C minor".into()), timesignature: Some("4/4".into()), language: None },
            seed: 7, sample_params: SampleParams { temperature: 0.0, ..Default::default() },
            dit_steps: None, dit_cache: None, loop_depth: None, initial_reference_latents: Some(ref_30),
        };
        let (mut streamed, mut last_dec) = (Vec::new(), None);
        let info = pipe.generate_streaming(
            &req,
            &CancelToken::new(),
            &mut |p| if p.stage == MusicStage::DecodingAudio { last_dec = Some((p.current, p.total)); },
            &mut |c| streamed.extend_from_slice(c),
        ).unwrap();
        let expected_emitted = (137 - 30) * ACE_SAMPLES_PER_LATENT * ACE_CHANNELS;
        assert_eq!(info.frames, 137);
        assert_eq!(info.latents.len(), 137 * LATENT_DIM);
        assert_eq!(info.total_samples, expected_emitted);
        assert_eq!(streamed.len(), expected_emitted);
        assert_eq!(last_dec, Some((expected_emitted, expected_emitted)));

        // 2. Short generation (2.0s -> 50 tokens) with oversized 60-frame reference -> clamps to
        //    trailing 25 frames (> redo=16), succeeds cleanly, emits exact (50 - 25) frames PCM!
        let ref_60 = vec![0.05f32; 60 * LATENT_DIM];
        let short_req = MusicRequest {
            prompt: SongPrompt { caption: "ambient lofi".into(), lyrics: "".into(), duration_secs: 2.0, bpm: Some(90), keyscale: Some("C minor".into()), timesignature: Some("4/4".into()), language: None },
            seed: 8, sample_params: SampleParams { temperature: 0.0, ..Default::default() },
            dit_steps: None, dit_cache: None, loop_depth: None, initial_reference_latents: Some(ref_60),
        };
        let mut short_pcm = Vec::new();
        let short_info = pipe.generate_streaming(&short_req, &CancelToken::new(), &mut |_| {}, &mut |c| short_pcm.extend_from_slice(c)).unwrap();
        let expected_short = (50 - 25) * ACE_SAMPLES_PER_LATENT * ACE_CHANNELS;
        assert_eq!(short_info.frames, 50);
        assert_eq!(short_info.total_samples, expected_short);
        assert_eq!(short_pcm.len(), expected_short);

        // 3. R2 P1-3 end-to-end: t = ref_frames + 1 (50 tokens vs 49-frame ref) MUST clamp to
        //    t / 2 = 25 frames, emitting 25 fresh frames (>= 50%), never 1 frame / 40 ms.
        let ref_49 = vec![0.05f32; 49 * LATENT_DIM];
        let tight_req = MusicRequest {
            prompt: SongPrompt { caption: "ambient lofi".into(), lyrics: "".into(), duration_secs: 2.0, bpm: Some(90), keyscale: Some("C minor".into()), timesignature: Some("4/4".into()), language: None },
            seed: 9, sample_params: SampleParams { temperature: 0.0, ..Default::default() },
            dit_steps: None, dit_cache: None, loop_depth: None, initial_reference_latents: Some(ref_49),
        };
        let mut tight_pcm = Vec::new();
        let tight_info = pipe.generate_streaming(&tight_req, &CancelToken::new(), &mut |_| {}, &mut |c| tight_pcm.extend_from_slice(c)).unwrap();
        assert_eq!(tight_info.frames, 50);
        assert_eq!(tight_info.total_samples, expected_short);
        assert_eq!(tight_pcm.len(), expected_short);
    }

    #[test]
    fn text_conditioning_lru_cache_hits_evicts_and_matches_output() {
        let mut lru = TextCondCache::new(4);
        for i in 0..4u32 {
            lru.insert(vec![i], vec![i], Arc::new(vec![i as f32]), Arc::new(vec![i as f32 * 2.0]));
        }
        // Touch entry 0 so entry 1 becomes least recently used.
        assert_eq!(*lru.get(&[0], &[0]).unwrap().0, vec![0.0]);
        lru.insert(vec![4], vec![4], Arc::new(vec![4.0]), Arc::new(vec![8.0]));
        assert!(lru.get(&[1], &[1]).is_none(), "LRU entry 1 should be evicted");
        assert!(lru.get(&[0], &[0]).is_some());
        assert!(lru.get(&[2], &[2]).is_some());
        assert!(lru.get(&[3], &[3]).is_some());
        assert!(lru.get(&[4], &[4]).is_some());

        let tmp = crate::TempTestDir::new("pipe_lru");
        let (cap, frames, pmax, lmax, budget, fp) = (640, 72, 128, 128, 250, [0x42; 16]);
        let assets = Arc::new(crate::assets::tests::open_synth_assets(&tmp.0.join("m.qtts"), cap, frames, pmax, lmax, budget, fp));
        let cfg = AceConfig {
            target: "v79".into(), capacity: cap, frames, prefill: 16, prompt_len: pmax, lyrics_len: lmax,
            dit_seq: budget + 2 + frames, include_decoder: false, loop_depth: 1, dit_steps: 2, dit_cache: 0,
            tokens: frames, varlen: true, prompt_max: pmax, lyrics_max: lmax, text_budget: budget,
            dit_masked: true, front_split: true, flat_layout: true, model_fp: Some(fp), dspark: None, short_dit: None,
        };
        write_audits(&tmp.0, &cfg);
        let opened = Arc::new(Mutex::new(Vec::new()));
        let pipe = AceMusicPipeline::with_backend_and_decoder(
            assets,
            tmp.0.clone(),
            cfg,
            Arc::new(MockBe { health: Arc::new(AccelBackendHealth::new()), opened: opened.clone() }),
            Arc::new(MockDec(Arc::new(std::sync::atomic::AtomicUsize::new(0)))),
        );
        let mk_req = |caption: &str| MusicRequest {
            prompt: SongPrompt { caption: caption.into(), lyrics: "".into(), duration_secs: 3.0, bpm: Some(90), keyscale: Some("C minor".into()), timesignature: Some("4/4".into()), language: None },
            seed: 11, sample_params: SampleParams { temperature: 0.0, ..Default::default() },
            dit_steps: None, dit_cache: None, loop_depth: None, initial_reference_latents: None,
        };
        let req_a = mk_req("ambient rain piano");
        let s1 = pipe.generate_song(&req_a, &CancelToken::new(), &mut |_| {}).unwrap();
        assert!(opened.lock().unwrap().iter().any(|s| s == "lyrics0"));
        assert!(opened.lock().unwrap().iter().any(|s| s == "prompt0"));

        // Second identical request hits cache, skips Stage 1 subgraphs, emits EncodingText(2, 2), and matches PCM.
        opened.lock().unwrap().clear();
        let mut hit_prog = Vec::new();
        let s2 = pipe.generate_song(&req_a, &CancelToken::new(), &mut |p| {
            if p.stage == MusicStage::EncodingText { hit_prog.push((p.current, p.total)); }
        }).unwrap();
        assert!(!opened.lock().unwrap().iter().any(|s| s.starts_with("lyrics") || s.starts_with("prompt")));
        assert_eq!(hit_prog, vec![(2, 2)]);
        assert_eq!(s2.timings.text_ms, 0.0);
        assert_eq!(s1.pcm_stereo, s2.pcm_stereo);

        // Distinct prompt misses cache and re-runs Stage 1 subgraphs.
        opened.lock().unwrap().clear();
        let _ = pipe.generate_song(&mk_req("jazz saxophone night"), &CancelToken::new(), &mut |_| {}).unwrap();
        assert!(opened.lock().unwrap().iter().any(|s| s == "lyrics0"));
        assert!(opened.lock().unwrap().iter().any(|s| s == "prompt0"));
    }

    #[test]
    fn concurrent_gpu_decoder_overlaps_npu_matches_sequential_cancels_and_propagates_errors() {
        use std::sync::atomic::{AtomicBool, Ordering};
        let tmp = crate::TempTestDir::new("pipe_conc");
        let (cap, frames, pmax, lmax, budget, fp) = (640, 72, 128, 128, 250, [0x42; 16]);
        let assets = Arc::new(crate::assets::tests::open_synth_assets(&tmp.0.join("m.qtts"), cap, frames, pmax, lmax, budget, fp));
        let cfg = AceConfig {
            target: "v79".into(), capacity: cap, frames, prefill: 16, prompt_len: pmax, lyrics_len: lmax,
            dit_seq: budget + 2 + frames, include_decoder: false, loop_depth: 1, dit_steps: 2, dit_cache: 0,
            tokens: frames, varlen: true, prompt_max: pmax, lyrics_max: lmax, text_budget: budget,
            dit_masked: true, front_split: true, flat_layout: true, model_fp: Some(fp), dspark: None, short_dit: None,
        };
        write_audits(&tmp.0, &cfg);

        // 1. Multi-window overlap: 10.0s -> 250 frames. Non-final win 3 locks 128 frames -> starts GPU chunk #1
        //    while win 4 runs on NPU concurrently.
        let gpu_entered = Arc::new(AtomicBool::new(false));
        let npu_saw_gpu = Arc::new(AtomicBool::new(false));
        let (gpu_entered_d, gpu_entered_n, npu_saw_gpu_n) = (gpu_entered.clone(), gpu_entered.clone(), npu_saw_gpu.clone());
        struct OverlapDec { entered: Arc<AtomicBool>, calls: Arc<std::sync::atomic::AtomicUsize> }
        impl LatentDecoder for OverlapDec {
            fn decode_128(&self, _: &[f32], out: &mut [f32]) -> Result<(), TtsError> {
                let c = self.calls.fetch_add(1, Ordering::SeqCst);
                if c == 0 {
                    self.entered.store(true, Ordering::SeqCst);
                    std::thread::sleep(Duration::from_millis(60));
                }
                out.fill(0.0);
                let plane = ACE_STFT_STEPS * ACE_STFT_BINS;
                for t in 0..ACE_STFT_STEPS { (out[t * ACE_STFT_BINS], out[2 * plane + t * ACE_STFT_BINS]) = (409.6, -409.6); }
                Ok(())
            }
        }
        struct OverlapSg { id: String, health: Arc<AccelBackendHealth>, info: AccelInfo, gpu_entered: Arc<AtomicBool>, npu_saw_gpu: Arc<AtomicBool> }
        impl CompiledSubgraph for OverlapSg {
            fn subgraph_id(&self) -> &str { &self.id }
            fn backend_name(&self) -> &str { "mock" }
            fn info(&self) -> &AccelInfo { &self.info }
            fn health(&self) -> &Arc<AccelBackendHealth> { &self.health }
            fn run_raw(&self, _: &[TensorIn<'_>], outs: &mut [TensorOut<'_>], _: &AccelRunParams) -> Result<(), String> {
                if self.id == "front_cond" && self.gpu_entered.load(Ordering::SeqCst) {
                    self.npu_saw_gpu.store(true, Ordering::SeqCst);
                }
                for o in outs {
                    o.data.fill(0.0);
                    if self.id == "head" { o.data[1] = 5.0; } else if self.id == "tail" { o.data.fill(0.1); }
                }
                Ok(())
            }
        }
        struct OverlapBe { health: Arc<AccelBackendHealth>, gpu_entered: Arc<AtomicBool>, npu_saw_gpu: Arc<AtomicBool> }
        impl AccelBackend for OverlapBe {
            fn backend_id(&self) -> &str { "qnn" }
            fn target(&self) -> AccelTarget { AccelTarget::from_tag("qnn:v79").unwrap() }
            fn health(&self) -> &Arc<AccelBackendHealth> { &self.health }
            fn open_subgraph(&self, id: &str, _: &Path, _: [u8; 16], _: PerfHint) -> Result<Arc<dyn CompiledSubgraph>, TtsError> {
                let info = AccelInfo { abi_version: 3, max_batch: 1, flags: 0, backend_id: "qnn".into(), target_tag: "qnn:v79".into(), backend_name: "mock".into() };
                Ok(Arc::new(OverlapSg { id: id.to_string(), health: self.health.clone(), info, gpu_entered: self.gpu_entered.clone(), npu_saw_gpu: self.npu_saw_gpu.clone() }))
            }
        }
        let pipe = AceMusicPipeline::with_backend_and_decoder(
            assets.clone(),
            tmp.0.clone(),
            cfg.clone(),
            Arc::new(OverlapBe { health: Arc::new(AccelBackendHealth::new()), gpu_entered: gpu_entered_n, npu_saw_gpu: npu_saw_gpu_n }),
            Arc::new(OverlapDec { entered: gpu_entered_d, calls: Arc::new(0.into()) }),
        );
        let req = MusicRequest {
            prompt: SongPrompt { caption: "ambient overlap".into(), lyrics: "".into(), duration_secs: 10.0, bpm: Some(90), keyscale: Some("C minor".into()), timesignature: Some("4/4".into()), language: None },
            seed: 5, sample_params: SampleParams { temperature: 0.0, ..Default::default() },
            dit_steps: None, dit_cache: None, loop_depth: None, initial_reference_latents: None,
        };
        let song = pipe.generate_song(&req, &CancelToken::new(), &mut |_| {}).unwrap();
        assert_eq!(song.frames, 250);
        assert_eq!(song.pcm_stereo.len(), 250 * ACE_SAMPLES_PER_LATENT * ACE_CHANNELS);
        assert!(gpu_entered.load(Ordering::SeqCst), "GPU decoder should have started");
        assert!(npu_saw_gpu.load(Ordering::SeqCst), "NPU should overlap with GPU decode on multi-window generation");

        // Compare bit-identically against sequential StreamingLatentDecoder over the same latents.
        let mut seq_pcm = Vec::new();
        let mut seq_dec = StreamingLatentDecoder::new(Arc::new(MockDec(Arc::new(0.into()))));
        seq_dec.push_finalized_latents(
            &song.latents,
            true,
            |f, dst| assets.silence_latent_row(f, dst),
            &CancelToken::new(),
            &mut |c| seq_pcm.extend_from_slice(c),
        ).unwrap();
        assert_eq!(song.pcm_stereo, seq_pcm);

        // 2. Mid-decode cancellation aborts GPU worker promptly and returns Cancelled.
        let cancel_tok = CancelToken::new();
        struct CancelDec(CancelToken);
        impl LatentDecoder for CancelDec {
            fn decode_128(&self, _: &[f32], out: &mut [f32]) -> Result<(), TtsError> {
                out.fill(0.0);
                self.0.cancel();
                Ok(())
            }
        }
        let cancel_pipe = AceMusicPipeline::with_backend_and_decoder(
            assets.clone(),
            tmp.0.clone(),
            cfg.clone(),
            Arc::new(MockBe { health: Arc::new(AccelBackendHealth::new()), opened: Arc::new(Mutex::new(Vec::new())) }),
            Arc::new(CancelDec(cancel_tok.clone())),
        );
        assert!(matches!(cancel_pipe.generate_song(&req, &cancel_tok, &mut |_| {}), Err(TtsError::Cancelled)));

        // 3. GPU decoder error propagation.
        struct FailDec;
        impl LatentDecoder for FailDec {
            fn decode_128(&self, _: &[f32], _: &mut [f32]) -> Result<(), TtsError> {
                Err(TtsError::Internal("gpu boom".into()))
            }
        }
        let fail_pipe = AceMusicPipeline::with_backend_and_decoder(
            assets,
            tmp.0.clone(),
            cfg,
            Arc::new(MockBe { health: Arc::new(AccelBackendHealth::new()), opened: Arc::new(Mutex::new(Vec::new())) }),
            Arc::new(FailDec),
        );
        let err = fail_pipe.generate_song(&req, &CancelToken::new(), &mut |_| {}).unwrap_err();
        assert!(err.to_string().contains("gpu boom"), "got: {err}");
    }

    #[test]
    fn single_window_dit_reports_monotonic_per_nfe_progress() {
        let tmp = crate::TempTestDir::new("pipe_nfe_prog");
        let (cap, frames, pmax, lmax, budget, fp) = (640, 72, 128, 128, 250, [0x42; 16]);
        let assets = Arc::new(crate::assets::tests::open_synth_assets(&tmp.0.join("m.qtts"), cap, frames, pmax, lmax, budget, fp));
        let cfg = AceConfig {
            target: "v79".into(), capacity: cap, frames, prefill: 16, prompt_len: pmax, lyrics_len: lmax,
            dit_seq: budget + 2 + frames, include_decoder: false, loop_depth: 1, dit_steps: 4, dit_cache: 0,
            tokens: frames, varlen: true, prompt_max: pmax, lyrics_max: lmax, text_budget: budget,
            dit_masked: true, front_split: true, flat_layout: true, model_fp: Some(fp),
            dspark: None, short_dit: None,
        };
        write_audits(&tmp.0, &cfg);
        let pipe = AceMusicPipeline::with_backend_and_decoder(
            assets,
            tmp.0.clone(),
            cfg,
            Arc::new(MockBe { health: Arc::new(AccelBackendHealth::new()), opened: Arc::new(Mutex::new(Vec::new())) }),
            Arc::new(MockDec(Arc::new(std::sync::atomic::AtomicUsize::new(0)))),
        );
        // 2.0s -> 50 tokens <= 72 frame window -> exactly 1 window, dit_steps=4 -> 5 NFE steps (incl. RK2 midpoint).
        let req = MusicRequest {
            prompt: SongPrompt { caption: "solo piano".into(), lyrics: "".into(), duration_secs: 2.0, bpm: Some(80), keyscale: Some("C major".into()), timesignature: Some("4/4".into()), language: None },
            seed: 3, sample_params: SampleParams { temperature: 0.0, ..Default::default() },
            dit_steps: None, dit_cache: None, loop_depth: None, initial_reference_latents: None,
        };
        let mut flow_prog = Vec::new();
        pipe.generate_song(&req, &CancelToken::new(), &mut |p| {
            if p.stage == MusicStage::RenderingFlow {
                flow_prog.push((p.current, p.total));
            }
        }).unwrap();
        assert_eq!(flow_prog, vec![(0, 5), (1, 5), (2, 5), (3, 5), (4, 5), (5, 5)]);
    }

    #[test]
    fn pipeline_selects_short_or_long_dit_shards_and_fails_fast_without_dspark_markov() {
        let tmp = crate::TempTestDir::new("pipe_v2");
        let (cap, frames, pmax, lmax, budget, fp) = (640, 72, 128, 128, 250, [0x42; 16]);
        let (sd_frames, sd_seq) = (56usize, budget + 2 + 56);
        let assets = Arc::new(crate::assets::tests::open_synth_assets(&tmp.0.join("m.qtts"), cap, frames, pmax, lmax, budget, fp));
        let cfg = AceConfig {
            target: "v79".into(), capacity: cap, frames, prefill: 16, prompt_len: pmax, lyrics_len: lmax,
            dit_seq: budget + 2 + frames, include_decoder: false, loop_depth: 1, dit_steps: 2, dit_cache: 0,
            tokens: frames, varlen: true, prompt_max: pmax, lyrics_max: lmax, text_budget: budget,
            dit_masked: true, front_split: true, flat_layout: true, model_fp: Some(fp), dspark: None,
            short_dit: Some(crate::config::ShortDitMeta { frames: sd_frames, dit_seq: sd_seq }),
        };
        write_audits(&tmp.0, &cfg);
        write_flow_audits(&tmp.0, sd_frames, sd_seq, &format!("_s{sd_frames}"));
        let opened = Arc::new(Mutex::new(Vec::new()));
        let pipe = AceMusicPipeline::with_backend_and_decoder(
            assets.clone(), tmp.0.clone(), cfg.clone(),
            Arc::new(MockBe { health: Arc::new(AccelBackendHealth::new()), opened: opened.clone() }),
            Arc::new(MockDec(Arc::new(std::sync::atomic::AtomicUsize::new(0)))),
        );
        let mk_req = |dur: f32| MusicRequest {
            prompt: SongPrompt { caption: "short vs long".into(), lyrics: "".into(), duration_secs: dur, bpm: Some(90), keyscale: Some("C minor".into()), timesignature: Some("4/4".into()), language: None },
            seed: 4, sample_params: SampleParams { temperature: 0.0, ..Default::default() },
            dit_steps: None, dit_cache: None, loop_depth: None, initial_reference_latents: None,
        };
        // 2.0s -> 50 tokens <= sd_frames (56) -> picks *_s56 shards.
        pipe.generate_song(&mk_req(2.0), &CancelToken::new(), &mut |_| {}).unwrap();
        assert!(opened.lock().unwrap().iter().any(|s| s == &format!("dit0_s{sd_frames}")));
        assert!(!opened.lock().unwrap().iter().any(|s| s == "dit0"));

        // 2.6s -> 65 tokens > sd_frames (56) -> picks long shards.
        opened.lock().unwrap().clear();
        pipe.generate_song(&mk_req(2.6), &CancelToken::new(), &mut |_| {}).unwrap();
        assert!(opened.lock().unwrap().iter().any(|s| s == "dit0"));
        assert!(!opened.lock().unwrap().iter().any(|s| s == &format!("dit0_s{sd_frames}")));

        // cfg.dspark.is_some() without ace.dspark.markov_blob fails fast before loading LM shards.
        let ds_cfg = AceConfig {
            dspark: Some(crate::config::DsparkMeta { block_size: 8, verify_n: 8, layers: 5, kv_heads: 2, head_dim: 256, width: DIT_HIDDEN_DIM, append_seq: Some(1), markov_asset: None }),
            ..cfg.clone()
        };
        opened.lock().unwrap().clear();
        let ds_pipe = AceMusicPipeline::with_backend_and_decoder(
            assets.clone(), tmp.0.clone(), ds_cfg,
            Arc::new(MockBe { health: Arc::new(AccelBackendHealth::new()), opened: opened.clone() }),
            Arc::new(MockDec(Arc::new(std::sync::atomic::AtomicUsize::new(0)))),
        );
        let err = ds_pipe.generate_song(&mk_req(2.0), &CancelToken::new(), &mut |_| {}).unwrap_err();
        assert!(err.to_string().contains("markov_blob"), "got: {err}");
        assert!(!opened.lock().unwrap().iter().any(|s| s == "music0"));

        // Short-window with non-empty initial_reference_latents selects *_s56 and emits exact trimmed PCM.
        let ref_20 = vec![0.02f32; 20 * LATENT_DIM];
        let mut ref_req = mk_req(2.0); // 50 tokens <= sd_frames (56), ref_20 <= 50/2=25 (> redo=16)
        ref_req.initial_reference_latents = Some(ref_20);
        opened.lock().unwrap().clear();
        let ref_song = pipe.generate_song(&ref_req, &CancelToken::new(), &mut |_| {}).unwrap();
        assert!(opened.lock().unwrap().iter().any(|s| s == &format!("dit0_s{sd_frames}")));
        assert!(!opened.lock().unwrap().iter().any(|s| s == "dit0"));
        assert_eq!(ref_song.frames, 50);
        assert_eq!(ref_song.pcm_stereo.len(), (50 - 20) * ACE_SAMPLES_PER_LATENT * ACE_CHANNELS);

        // prefix_len + 8 > capacity (with valid Markov blob) falls back cleanly to standard stateful LM ("head").
        let fb_dir = tmp.0.join("fb");
        std::fs::create_dir_all(&fb_dir).unwrap();
        let fb_frames = 16usize;
        let probe_prompt = SongPrompt { caption: "hi".into(), lyrics: "".into(), duration_secs: 0.2, bpm: Some(90), keyscale: Some("C minor".into()), timesignature: Some("4/4".into()), language: None };
        let probe = prepare_song(&probe_prompt, assets.tokenizer(), assets.special_tokens(), &cfg, fb_frames).unwrap();
        let tight_cap = probe.lm_prefix_ids.len() + probe.target_frames; // fits target_frames (5), fails prefix + 8
        assert!(tight_cap > fb_frames && probe.lm_prefix_ids.len() + DSPARK_BLOCK_SIZE > tight_cap);
        let mk_bytes = [crate::dspark::MARKOV_MAGIC.as_slice(), &4u32.to_le_bytes(), &2u32.to_le_bytes(), &[0u8; 32]].concat();
        let fb_assets = Arc::new(crate::assets::tests::open_synth_assets_with_markov(&fb_dir.join("fb.qtts"), tight_cap, fb_frames, pmax, lmax, budget, fp, Some(&mk_bytes)));
        let fb_cfg = AceConfig {
            capacity: tight_cap,
            frames: fb_frames,
            dit_seq: budget + 2 + fb_frames,
            tokens: fb_frames,
            dspark: Some(crate::config::DsparkMeta { block_size: 8, verify_n: 8, layers: 5, kv_heads: 2, head_dim: 256, width: DIT_HIDDEN_DIM, append_seq: Some(1), markov_asset: None }),
            short_dit: None,
            ..cfg
        };
        write_audits(&fb_dir, &fb_cfg);
        opened.lock().unwrap().clear();
        let fb_pipe = AceMusicPipeline::with_backend_and_decoder(
            fb_assets, fb_dir, fb_cfg,
            Arc::new(MockBe { health: Arc::new(AccelBackendHealth::new()), opened: opened.clone() }),
            Arc::new(MockDec(Arc::new(std::sync::atomic::AtomicUsize::new(0)))),
        );
        let fb_song = fb_pipe.generate_song(&MusicRequest { prompt: probe_prompt, seed: 1, sample_params: SampleParams { temperature: 0.0, ..Default::default() }, dit_steps: None, dit_cache: None, loop_depth: None, initial_reference_latents: None }, &CancelToken::new(), &mut |_| {}).unwrap();
        assert_eq!(fb_song.frames, probe.target_frames);
        let fb_opened = opened.lock().unwrap();
        assert!(fb_opened.iter().any(|s| s == "head") && !fb_opened.iter().any(|s| s == "dspark_draft" || s == "head_raw"));
    }

    #[test]
    fn cross_segment_npu_gate_allows_npu_gpu_overlap_and_prompt_wait_cancel() {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

        struct WaitGate { open: Mutex<bool>, cv: Condvar }
        impl WaitGate {
            fn new() -> Self { Self { open: Mutex::new(false), cv: Condvar::new() } }
            fn open(&self) {
                *self.open.lock().unwrap_or_else(|e| e.into_inner()) = true;
                self.cv.notify_all();
            }
            fn wait_timeout(&self, dur: Duration) -> bool {
                let deadline = std::time::Instant::now() + dur;
                let mut g = self.open.lock().unwrap_or_else(|e| e.into_inner());
                while !*g {
                    let Some(rem) = deadline.checked_duration_since(std::time::Instant::now()) else {
                        return false;
                    };
                    let (n, _) = self.cv.wait_timeout(g, rem).unwrap_or_else(|e| e.into_inner());
                    g = n;
                }
                true
            }
        }

        let tmp = crate::TempTestDir::new("pipe_cross_seg");
        let (cap, frames, pmax, lmax, budget, fp) = (640, 72, 128, 128, 250, [0x42; 16]);
        let assets = Arc::new(crate::assets::tests::open_synth_assets(&tmp.0.join("m.qtts"), cap, frames, pmax, lmax, budget, fp));
        let cfg = AceConfig {
            target: "v79".into(), capacity: cap, frames, prefill: 16, prompt_len: pmax, lyrics_len: lmax,
            dit_seq: budget + 2 + frames, include_decoder: false, loop_depth: 1, dit_steps: 2, dit_cache: 0,
            tokens: frames, varlen: true, prompt_max: pmax, lyrics_max: lmax, text_budget: budget,
            dit_masked: true, front_split: true, flat_layout: true, model_fp: Some(fp), dspark: None, short_dit: None,
        };
        write_audits(&tmp.0, &cfg);

        // Stream 1 blocks in GPU decode waiting on s2_npu_done_gate; Stream 2 MUST acquire NPU,
        // resolve Stream 1's published latent via deferred_ref, complete its NPU stage, and open
        // s2_npu_done_gate BEFORE Stream 1's GPU decode can finish.
        let s2_npu_done_gate = Arc::new(WaitGate::new());
        let stream1_in_gpu = Arc::new(AtomicBool::new(false));
        let stream2_npu_while_stream1_gpu = Arc::new(AtomicBool::new(false));
        let dec_calls = Arc::new(AtomicUsize::new(0));
        let stream1_release_count = Arc::new(AtomicUsize::new(0));
        let s1_gpu_done = Arc::new(AtomicBool::new(false));
        let published_ref = Arc::new(Mutex::new(None::<Vec<f32>>));

        struct CrossDec {
            calls: Arc<AtomicUsize>,
            s1_in_gpu: Arc<AtomicBool>,
            s1_gpu_done: Arc<AtomicBool>,
            s2_npu_done_gate: Arc<WaitGate>,
        }
        impl LatentDecoder for CrossDec {
            fn decode_128(&self, _: &[f32], out: &mut [f32]) -> Result<(), TtsError> {
                let c = self.calls.fetch_add(1, Ordering::SeqCst);
                if c == 0 {
                    self.s1_in_gpu.store(true, Ordering::SeqCst);
                    assert!(self.s2_npu_done_gate.wait_timeout(Duration::from_secs(5)), "timed out waiting for stream 2 NPU");
                    self.s1_gpu_done.store(true, Ordering::SeqCst);
                }
                out.fill(0.0);
                let plane = ACE_STFT_STEPS * ACE_STFT_BINS;
                for t in 0..ACE_STFT_STEPS { (out[t * ACE_STFT_BINS], out[2 * plane + t * ACE_STFT_BINS]) = (409.6, -409.6); }
                Ok(())
            }
        }
        let pipe = Arc::new(AceMusicPipeline::with_backend_and_decoder(
            assets,
            tmp.0.clone(),
            cfg,
            Arc::new(MockBe { health: Arc::new(AccelBackendHealth::new()), opened: Arc::new(Mutex::new(Vec::new())) }),
            Arc::new(CrossDec {
                calls: dec_calls,
                s1_in_gpu: stream1_in_gpu.clone(),
                s1_gpu_done: s1_gpu_done.clone(),
                s2_npu_done_gate: s2_npu_done_gate.clone(),
            }),
        ));
        let req = MusicRequest {
            prompt: SongPrompt { caption: "cross segment overlap".into(), lyrics: "".into(), duration_secs: 2.0, bpm: Some(90), keyscale: Some("C minor".into()), timesignature: Some("4/4".into()), language: None },
            seed: 21, sample_params: SampleParams { temperature: 0.0, ..Default::default() },
            dit_steps: None, dit_cache: None, loop_depth: None, initial_reference_latents: None,
        };

        let s1_released_tx = Arc::new(AtomicBool::new(false));
        let (p1, r1, rel1, rel_cnt1, pub1) = (
            pipe.clone(),
            req.clone(),
            s1_released_tx.clone(),
            stream1_release_count.clone(),
            published_ref.clone(),
        );
        let t1 = std::thread::spawn(move || {
            p1.generate_streaming_with_hooks(
                &r1,
                &CancelToken::new(),
                &mut |_| {},
                &mut |_| {},
                &mut |lat| {
                    assert_eq!(lat.len(), 50 * LATENT_DIM);
                    *pub1.lock().unwrap() = Some(lat[..20 * LATENT_DIM].to_vec());
                    rel_cnt1.fetch_add(1, Ordering::SeqCst);
                    rel1.store(true, Ordering::Release);
                },
            )
            .unwrap()
        });

        // Wait until Stream 1 has released NPU and entered GPU decode.
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while !(s1_released_tx.load(Ordering::Acquire) && stream1_in_gpu.load(Ordering::Acquire)) {
            assert!(std::time::Instant::now() < deadline, "timed out waiting for stream 1 GPU decode");
            std::thread::yield_now();
        }

        // Stream 2 runs concurrently: deferred_ref sees Stream 1's published anchor after acquiring NPU gate.
        let (p2, r2, s1_done_c, s2_gate, ov_c, pub2) = (
            pipe.clone(),
            req.clone(),
            s1_gpu_done.clone(),
            s2_npu_done_gate,
            stream2_npu_while_stream1_gpu.clone(),
            published_ref,
        );
        let t2 = std::thread::spawn(move || {
            let mut saw_ref = false;
            let info = p2.generate_streaming_with_deferred_ref(
                &r2,
                &CancelToken::new(),
                &mut || {
                    let r = pub2.lock().unwrap().clone();
                    saw_ref = r.is_some();
                    r
                },
                &mut |_| {},
                &mut |_| {},
                &mut |_| {
                    if !s1_done_c.load(Ordering::SeqCst) {
                        ov_c.store(true, Ordering::SeqCst);
                    }
                    s2_gate.open();
                },
            )
            .unwrap();
            assert!(saw_ref, "deferred_ref must observe stream 1 published anchor");
            info
        });

        let info1 = t1.join().unwrap();
        let info2 = t2.join().unwrap();
        assert_eq!((info1.frames, info2.frames), (50, 50));
        assert_eq!(stream1_release_count.load(Ordering::SeqCst), 1);
        assert!(stream2_npu_while_stream1_gpu.load(Ordering::SeqCst));

        // Same-thread reentrancy inside BOTH on_npu_released AND GPU-drain on_pcm_chunk fails fast!
        let mut reenter_rel_err = String::new();
        let mut reenter_pcm_err = String::new();
        let res = pipe.generate_streaming_with_hooks(
            &req,
            &CancelToken::new(),
            &mut |_| {},
            &mut |_| {
                if reenter_pcm_err.is_empty() {
                    reenter_pcm_err = pipe.generate_song(&req, &CancelToken::new(), &mut |_| {}).unwrap_err().to_string();
                }
            },
            &mut |_| {
                reenter_rel_err = pipe.generate_song(&req, &CancelToken::new(), &mut |_| {}).unwrap_err().to_string();
            },
        );
        assert!(res.is_ok());
        assert!(reenter_rel_err.contains("already in progress"), "on_npu_released reenter: {reenter_rel_err}");
        assert!(reenter_pcm_err.contains("already in progress"), "on_pcm_chunk reenter: {reenter_pcm_err}");

        // Waiting on NpuStageGate cancels promptly (< 100 ms).
        let gate_guard = pipe.npu_gate.acquire(&CancelToken::new()).unwrap();
        let cancel_tok = CancelToken::new();
        let cancel_bg = cancel_tok.clone();
        let canceller = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(15));
            cancel_bg.cancel();
        });
        let start = std::time::Instant::now();
        let pipe_wait = pipe.clone();
        let req_wait = req;
        let wait_err = std::thread::spawn(move || {
            pipe_wait.generate_streaming(&req_wait, &cancel_tok, &mut |_| {}, &mut |_| {})
        })
        .join()
        .unwrap()
        .unwrap_err();
        let elapsed = start.elapsed();
        drop(gate_guard);
        canceller.join().unwrap();
        assert_eq!(wait_err, TtsError::Cancelled);
        assert!(elapsed < Duration::from_millis(100), "cancel took {elapsed:?}");
    }

    #[test]
    fn multi_window_invokes_on_npu_released_once_after_final_dit_window_and_park() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let tmp = crate::TempTestDir::new("pipe_mw_rel");
        let (cap, frames, pmax, lmax, budget, fp) = (640, 72, 128, 128, 250, [0x42; 16]);
        let assets = Arc::new(crate::assets::tests::open_synth_assets(&tmp.0.join("m.qtts"), cap, frames, pmax, lmax, budget, fp));
        let cfg = AceConfig {
            target: "v79".into(), capacity: cap, frames, prefill: 16, prompt_len: pmax, lyrics_len: lmax,
            dit_seq: budget + 2 + frames, include_decoder: false, loop_depth: 1, dit_steps: 2, dit_cache: 0,
            tokens: frames, varlen: true, prompt_max: pmax, lyrics_max: lmax, text_budget: budget,
            dit_masked: true, front_split: true, flat_layout: true, model_fp: Some(fp), dspark: None, short_dit: None,
        };
        write_audits(&tmp.0, &cfg);

        let tail_calls = Arc::new(AtomicUsize::new(0));
        struct CountTailSg { id: String, health: Arc<AccelBackendHealth>, info: AccelInfo, tail_calls: Arc<AtomicUsize> }
        impl CompiledSubgraph for CountTailSg {
            fn subgraph_id(&self) -> &str { &self.id }
            fn backend_name(&self) -> &str { "mock" }
            fn info(&self) -> &AccelInfo { &self.info }
            fn health(&self) -> &Arc<AccelBackendHealth> { &self.health }
            fn run_raw(&self, _: &[TensorIn<'_>], outs: &mut [TensorOut<'_>], _: &AccelRunParams) -> Result<(), String> {
                if self.id == "tail" {
                    self.tail_calls.fetch_add(1, Ordering::SeqCst);
                }
                for o in outs {
                    o.data.fill(0.0);
                    if self.id == "head" { o.data[1] = 5.0; } else if self.id == "tail" { o.data.fill(0.1); }
                }
                Ok(())
            }
        }
        struct CountTailBe { health: Arc<AccelBackendHealth>, tail_calls: Arc<AtomicUsize> }
        impl AccelBackend for CountTailBe {
            fn backend_id(&self) -> &str { "qnn" }
            fn target(&self) -> AccelTarget { AccelTarget::from_tag("qnn:v79").unwrap() }
            fn health(&self) -> &Arc<AccelBackendHealth> { &self.health }
            fn open_subgraph(&self, id: &str, _: &Path, _: [u8; 16], _: PerfHint) -> Result<Arc<dyn CompiledSubgraph>, TtsError> {
                let info = AccelInfo { abi_version: 3, max_batch: 1, flags: 0, backend_id: "qnn".into(), target_tag: "qnn:v79".into(), backend_name: "mock".into() };
                Ok(Arc::new(CountTailSg { id: id.to_string(), health: self.health.clone(), info, tail_calls: self.tail_calls.clone() }))
            }
        }
        let pipe = AceMusicPipeline::with_backend_and_decoder(
            assets,
            tmp.0.clone(),
            cfg,
            Arc::new(CountTailBe { health: Arc::new(AccelBackendHealth::new()), tail_calls: tail_calls.clone() }),
            Arc::new(MockDec(Arc::new(AtomicUsize::new(0)))),
        );
        // 5.5s -> 137 frames (> 72 window frames -> 3 DiT windows).
        let req = MusicRequest {
            prompt: SongPrompt { caption: "multi window release".into(), lyrics: "".into(), duration_secs: 5.5, bpm: Some(90), keyscale: Some("C minor".into()), timesignature: Some("4/4".into()), language: None },
            seed: 9, sample_params: SampleParams { temperature: 0.0, ..Default::default() },
            dit_steps: None, dit_cache: None, loop_depth: None, initial_reference_latents: None,
        };
        let mut release_events = Vec::new();
        let last_flow_prog = Cell::new(None);
        let info = pipe.generate_streaming_with_hooks(
            &req,
            &CancelToken::new(),
            &mut |p| {
                if p.stage == MusicStage::RenderingFlow {
                    last_flow_prog.set(Some((p.current, p.total)));
                }
            },
            &mut |_| {},
            &mut |lat| {
                // on_npu_released runs after all DiT windows finished and FLOW_SHARDS are parked,
                // while npu_guard is still held so waiters cannot wake before publication completes.
                let gate_held = pipe.npu_gate.is_held();
                release_events.push((lat.len(), tail_calls.load(Ordering::SeqCst), last_flow_prog.get(), gate_held));
            },
        ).unwrap();
        assert_eq!(info.frames, 137);
        assert_eq!(release_events.len(), 1);
        let (lat_len, tails, flow_prog, gate_held) = release_events[0];
        assert_eq!(lat_len, 137 * LATENT_DIM);
        assert!(tails >= 3, "expected >= 3 DiT window tail runs before release, got {tails}");
        assert_eq!(flow_prog, Some((9, 9))); // 3 windows * (dit_steps=2 + 1) = 9
        assert!(gate_held, "on_npu_released must run before dropping npu_guard to order waiters");
    }
}
