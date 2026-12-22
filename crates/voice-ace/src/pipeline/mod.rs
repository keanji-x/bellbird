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
    sync::{
        atomic::{AtomicU64, Ordering},
        mpsc, Arc, Condvar, Mutex,
    },
    thread::ThreadId,
    time::Duration,
};
use voice_contract::{CancelToken, TtsError};
use voice_runtime::{AccelBackend, LoadedModel};
use crate::{
    assets::AceAssets,
    audio::{LatentDecoder, StreamingLatentDecoder, ACE_CHANNELS, ACE_SAMPLE_RATE, ACE_SAMPLES_PER_LATENT},
    config::{AceConfig, DIT_HIDDEN_DIM, LATENT_DIM, LM_WIDTH, TIME_ROWS},
    dspark::DSPARK_BLOCK_SIZE,
    dspark_flash,
    flow::FlowShards, frontend::{prepare_song, PreparedSong, SongPrompt}, invalid,
    music::SampleParams, perf_hint_from_env, vk_decoder::VkAceDecoder, wall_ms, ExpectedRecurrent, Flash,
};
use voice_runtime::ResidencyState;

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

    fn try_acquire_for_park(&self) -> Result<NpuStageGuard<'_>, TtsError> {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if st.holder.is_some() {
            return Err(TtsError::Internal(
                "AceMusicPipeline NPU stage busy".into(),
            ));
        }
        st.holder = Some(std::thread::current().id());
        Ok(NpuStageGuard { gate: self })
    }

    #[cfg(test)]
    fn is_held(&self) -> bool {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).holder.is_some()
    }
}

struct GpuDecodeState {
    in_use: bool,
    waiters: Vec<u64>,
    reserved: Vec<(u64, CancelToken, CancelToken)>,
}

/// Lowest-ticket-first (foreground-priority) GPU decode gate with ready-work reservation.
///
/// Each `generate_streaming_*` call allocates a monotonically increasing ticket; earlier
/// (foreground playing) segments always acquire the next `decode_128` call ahead of newer
/// (background prebuffer) segments, including across consecutive ready chunks and queued latent
/// messages via `GpuReadyReservation`. Cancelled waiters and cancelled reservations (via either
/// external `cancel` or worker-local `local_cancel`) vacate promptly without leaking, and
/// blocking PCM backpressure yields the reservation.
struct GpuDecodeGate {
    next_ticket: AtomicU64,
    state: Mutex<GpuDecodeState>,
    cv: Condvar,
}

struct GpuReadyReservation<'a> {
    gate: &'a GpuDecodeGate,
    ticket: u64,
}

impl Drop for GpuReadyReservation<'_> {
    fn drop(&mut self) {
        let mut st = self.gate.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(pos) = st.reserved.iter().position(|(t, _, _)| *t == self.ticket) {
            st.reserved.swap_remove(pos);
        }
        self.gate.cv.notify_all();
    }
}

struct GpuDecodeGuard<'a> {
    gate: &'a GpuDecodeGate,
}

impl Drop for GpuDecodeGuard<'_> {
    fn drop(&mut self) {
        let mut st = self.gate.state.lock().unwrap_or_else(|e| e.into_inner());
        st.in_use = false;
        self.gate.cv.notify_all();
    }
}

impl GpuDecodeGate {
    fn new() -> Self {
        Self {
            next_ticket: AtomicU64::new(0),
            state: Mutex::new(GpuDecodeState {
                in_use: false,
                waiters: Vec::new(),
                reserved: Vec::new(),
            }),
            cv: Condvar::new(),
        }
    }

    fn allocate_ticket(&self) -> u64 {
        self.next_ticket.fetch_add(1, Ordering::Relaxed)
    }

    fn reserve_ready(
        &self,
        ticket: u64,
        cancel: &CancelToken,
        local_cancel: &CancelToken,
    ) -> GpuReadyReservation<'_> {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, tok, ltok)) = st.reserved.iter_mut().find(|(t, _, _)| *t == ticket) {
            *tok = cancel.clone();
            *ltok = local_cancel.clone();
        } else {
            st.reserved
                .push((ticket, cancel.clone(), local_cancel.clone()));
        }
        self.cv.notify_all();
        GpuReadyReservation { gate: self, ticket }
    }

    fn acquire(
        &self,
        ticket: u64,
        cancel: &CancelToken,
        local_cancel: &CancelToken,
    ) -> Result<GpuDecodeGuard<'_>, TtsError> {
        if cancel.is_cancelled() || local_cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }
        struct WaiterGuard<'a> {
            gate: &'a GpuDecodeGate,
            ticket: u64,
            armed: bool,
        }
        impl Drop for WaiterGuard<'_> {
            fn drop(&mut self) {
                if self.armed {
                    let mut st = self.gate.state.lock().unwrap_or_else(|e| e.into_inner());
                    if let Some(pos) = st.waiters.iter().position(|&t| t == self.ticket) {
                        st.waiters.swap_remove(pos);
                    }
                    self.gate.cv.notify_all();
                }
            }
        }
        let mut waiter_guard = WaiterGuard {
            gate: self,
            ticket,
            armed: true,
        };
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.waiters.push(ticket);
        loop {
            if cancel.is_cancelled() || local_cancel.is_cancelled() {
                if let Some(pos) = st.waiters.iter().position(|&t| t == ticket) {
                    st.waiters.swap_remove(pos);
                }
                waiter_guard.armed = false;
                self.cv.notify_all();
                return Err(TtsError::Cancelled);
            }
            let has_lower_reserved = st
                .reserved
                .iter()
                .any(|(t, c, lc)| *t < ticket && !c.is_cancelled() && !lc.is_cancelled());
            if !st.in_use && !has_lower_reserved && st.waiters.iter().min().copied() == Some(ticket)
            {
                if let Some(pos) = st.waiters.iter().position(|&t| t == ticket) {
                    st.waiters.swap_remove(pos);
                }
                st.in_use = true;
                waiter_guard.armed = false;
                return Ok(GpuDecodeGuard { gate: self });
            }
            let (next, _) = self
                .cv
                .wait_timeout(st, Duration::from_millis(10))
                .unwrap_or_else(|e| e.into_inner());
            st = next;
        }
    }
}

struct PrioritizedDecoder {
    inner: Arc<dyn LatentDecoder>,
    gate: Arc<GpuDecodeGate>,
    ticket: u64,
    cancel: CancelToken,
    local_cancel: CancelToken,
}

impl LatentDecoder for PrioritizedDecoder {
    fn decode_128(&self, latents_128x128: &[f32], spectrum_out: &mut [f32]) -> Result<(), TtsError> {
        let _guard = self
            .gate
            .acquire(self.ticket, &self.cancel, &self.local_cancel)?;
        self.inner.decode_128(latents_128x128, spectrum_out)?;
        if self.cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
fn run_gpu_decode_worker<F>(
    scope_lat_rx: mpsc::Receiver<LatentStreamMsg>,
    pcm_tx: mpsc::SyncSender<Result<Vec<f32>, TtsError>>,
    worker_dec: Arc<dyn LatentDecoder>,
    worker_gate: Arc<GpuDecodeGate>,
    worker_ticket: u64,
    worker_cancel: CancelToken,
    local_cancel: CancelToken,
    mut silence_fn: F,
) -> f64
where
    F: FnMut(usize, &mut [f32]) -> Result<(), TtsError>,
{
    let prioritized_dec: Arc<dyn LatentDecoder> = Arc::new(PrioritizedDecoder {
        inner: worker_dec,
        gate: worker_gate.clone(),
        ticket: worker_ticket,
        cancel: worker_cancel.clone(),
        local_cancel: local_cancel.clone(),
    });
    let mut stream_dec = StreamingLatentDecoder::new(prioritized_dec);
    let mut remaining_skip = 0usize;
    let mut worker_decode_ms = 0.0f64;
    let mut ready_res: Option<GpuReadyReservation<'_>> = None;
    loop {
        let msg = match scope_lat_rx.try_recv() {
            Ok(msg) => msg,
            Err(mpsc::TryRecvError::Empty) => {
                // Never hold ready reservation while idle waiting for NPU.
                drop(ready_res.take());
                match scope_lat_rx.recv() {
                    Ok(msg) => msg,
                    Err(_) => break,
                }
            }
            Err(mpsc::TryRecvError::Disconnected) => break,
        };
        let (finalized, is_final, skip_opt) = msg;
        if let Some(s) = skip_opt {
            remaining_skip = s;
        }
        if worker_cancel.is_cancelled() || local_cancel.is_cancelled() {
            drop(ready_res.take());
            if worker_cancel.is_cancelled() {
                let _ = pcm_tx.send(Err(TtsError::Cancelled));
            }
            break;
        }
        if ready_res.is_none() {
            ready_res = Some(worker_gate.reserve_ready(
                worker_ticket,
                &worker_cancel,
                &local_cancel,
            ));
        }
        let mut send_aborted = false;
        let mut send_wait_ms = 0.0f64;
        let mut on_chunk = |chunk: &[f32]| {
            if send_aborted {
                return;
            }
            if worker_cancel.is_cancelled() {
                drop(ready_res.take());
                local_cancel.cancel();
                return;
            }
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
                match pcm_tx.try_send(Ok(slice.to_vec())) {
                    Ok(()) => {}
                    Err(mpsc::TrySendError::Disconnected(_)) => {
                        drop(ready_res.take());
                        send_aborted = true;
                        local_cancel.cancel();
                    }
                    Err(mpsc::TrySendError::Full(returned)) => {
                        // Yield ready reservation while backpressured on blocking PCM send
                        // so background decoding is not starved.
                        drop(ready_res.take());
                        let ts = wall_ms();
                        if pcm_tx.send(returned).is_err() {
                            send_aborted = true;
                            local_cancel.cancel();
                        }
                        send_wait_ms += wall_ms() - ts;
                        if !send_aborted
                            && !worker_cancel.is_cancelled()
                            && !local_cancel.is_cancelled()
                        {
                            ready_res = Some(worker_gate.reserve_ready(
                                worker_ticket,
                                &worker_cancel,
                                &local_cancel,
                            ));
                        }
                    }
                }
            }
        };
        let td = wall_ms();
        let res = stream_dec.push_finalized_latents(
            &finalized,
            is_final,
            &mut silence_fn,
            &local_cancel,
            &mut on_chunk,
        );
        drop(on_chunk);
        // Exclude channel backpressure wait from GPU compute decode_ms.
        worker_decode_ms += (wall_ms() - td - send_wait_ms).max(0.0);
        if let Err(err) = res {
            drop(ready_res.take());
            if !send_aborted {
                let _ = pcm_tx.send(Err(err));
            }
            break;
        }
        if send_aborted || is_final {
            drop(ready_res.take());
            break;
        }
    }
    drop(ready_res);
    worker_decode_ms
}

#[derive(Clone, Copy)]
enum NpuGroupSlot {
    Lm,
    Flow,
}

impl NpuGroupSlot {
    fn other(self) -> Self {
        match self {
            Self::Lm => Self::Flow,
            Self::Flow => Self::Lm,
        }
    }
}

enum OpenGroupError {
    Cancelled,
    Unhealthy(TtsError),
    Failed(TtsError),
}

impl OpenGroupError {
    fn into_tts_error(self) -> TtsError {
        match self {
            Self::Cancelled => TtsError::Cancelled,
            Self::Unhealthy(err) | Self::Failed(err) => err,
        }
    }
}

type ResidentSlot = Option<(Vec<String>, Arc<Flash>)>;
type DualFlashPair = (Arc<Flash>, Arc<Flash>);

struct ResidentNpuGroups {
    lm: ResidentSlot,
    flow: ResidentSlot,
    dual_residency_enabled: bool,
}

impl ResidentNpuGroups {
    fn new() -> Self {
        Self {
            lm: None,
            flow: None,
            dual_residency_enabled: true,
        }
    }

    fn park_and_drop_detached(flash: Option<Arc<Flash>>) {
        if let Some(flash) = flash {
            let _ = flash.park_npu();
        }
    }

    fn park_all(&mut self) {
        Self::park_and_drop_detached(self.lm.take().map(|(_, f)| f));
        Self::park_and_drop_detached(self.flow.take().map(|(_, f)| f));
    }

    fn ids_match(cur: &[String], ids: &[&str]) -> bool {
        cur.len() == ids.len() && cur.iter().zip(ids).all(|(a, &b)| a == b)
    }

    #[cfg(test)]
    fn matches(slot: &ResidentSlot, ids: &[&str]) -> bool {
        slot.as_ref().is_some_and(|(cur, f)| {
            f.residency() == ResidencyState::Active
                && f.is_healthy()
                && Self::ids_match(cur, ids)
        })
    }

    fn slot_pair(&mut self, slot: NpuGroupSlot) -> (&mut ResidentSlot, &mut ResidentSlot) {
        match slot {
            NpuGroupSlot::Lm => (&mut self.lm, &mut self.flow),
            NpuGroupSlot::Flow => (&mut self.flow, &mut self.lm),
        }
    }

    fn slot_pair_ref(&self, slot: NpuGroupSlot) -> (&ResidentSlot, &ResidentSlot) {
        match slot {
            NpuGroupSlot::Lm => (&self.lm, &self.flow),
            NpuGroupSlot::Flow => (&self.flow, &self.lm),
        }
    }
}

impl Drop for ResidentNpuGroups {
    fn drop(&mut self) {
        self.park_all();
    }
}

fn choose_flow_group(
    cfg: &AceConfig,
    p_len: usize,
    l_len: usize,
    music_tokens_len: Option<usize>,
    resolved_reference: Option<&[f32]>,
) -> (bool, FlowShards, usize, usize, usize) {
    let use_short_dit = cfg.short_dit.as_ref().is_some_and(|sd| {
        if sd.frames < 4 || p_len.checked_add(l_len).is_none_or(|s| s > sd.effective_text_budget(cfg)) {
            return false;
        }
        if sd.frames == cfg.frames {
            // ace-v3 dual-text short_dit applies to any song length (incl. multi-window).
            return true;
        }
        let Some(tok_len) = music_tokens_len else {
            return false;
        };
        if tok_len > sd.frames {
            return false;
        }
        if resolved_reference.is_none() {
            return true;
        }
        let sd_redo = flow::window_overlap(sd.frames).min(ROLLING_REDO_FRAMES);
        let long_redo = flow::window_overlap(cfg.frames).min(ROLLING_REDO_FRAMES);
        let short_ref = resolve_effective_reference(resolved_reference, tok_len, sd.frames, sd_redo);
        let long_ref = resolve_effective_reference(resolved_reference, tok_len, cfg.frames, long_redo);
        matches!((short_ref, long_ref), (None, None))
            || matches!((short_ref, long_ref), (Some((_, sn)), Some((_, ln))) if sn == ln)
    });
    match (&cfg.short_dit, use_short_dit) {
        (Some(sd), true) => (
            true,
            FlowShards::short_for(cfg, sd),
            sd.frames,
            sd.dit_seq,
            sd.effective_text_budget(cfg),
        ),
        _ => (
            false,
            FlowShards::long(),
            cfg.frames,
            cfg.dit_seq,
            cfg.text_budget,
        ),
    }
}

type LatentStreamMsg = (Vec<f32>, bool, Option<usize>);

/// Staged ACE Music pipeline that activates and parks each subgraph group sequentially.
pub struct AceMusicPipeline {
    assets: Arc<AceAssets>,
    cfg: AceConfig,
    runtime_dir: PathBuf,
    bundle_dir: PathBuf,
    decoder: Arc<dyn LatentDecoder>,
    backend_override: Option<Arc<dyn AccelBackend>>,
    #[cfg(test)]
    backend_factory: Option<Arc<dyn Fn() -> Arc<dyn AccelBackend> + Send + Sync>>,
    text_cache: Mutex<TextCondCache>,
    resident: Mutex<ResidentNpuGroups>,
    npu_gate: NpuStageGate,
    gpu_gate: Arc<GpuDecodeGate>,
}

impl AceMusicPipeline {
    pub fn open(assets: Arc<AceAssets>, runtime_dir: PathBuf, bundle_dir: PathBuf, cfg: AceConfig, vk_mode: i32) -> Result<Self, TtsError> {
        cfg.verify_against_assets(&assets)?;
        let decoder = Arc::new(VkAceDecoder::open_auto(Some(&runtime_dir), assets.vk_decoder_blob()?, vk_mode)?);
        Ok(Self::with_decoder(assets, runtime_dir, bundle_dir, cfg, decoder))
    }
    pub fn with_decoder(assets: Arc<AceAssets>, runtime_dir: PathBuf, bundle_dir: PathBuf, cfg: AceConfig, decoder: Arc<dyn LatentDecoder>) -> Self {
        Self { assets, cfg, runtime_dir, bundle_dir, decoder, backend_override: None, #[cfg(test)] backend_factory: None, text_cache: Mutex::new(TextCondCache::new(TEXT_COND_CACHE_CAP)), resident: Mutex::new(ResidentNpuGroups::new()), npu_gate: NpuStageGate::new(), gpu_gate: Arc::new(GpuDecodeGate::new()) }
    }
    pub fn with_backend_and_decoder(assets: Arc<AceAssets>, bundle_dir: PathBuf, cfg: AceConfig, backend: Arc<dyn AccelBackend>, decoder: Arc<dyn LatentDecoder>) -> Self {
        Self { assets, cfg, runtime_dir: PathBuf::new(), bundle_dir, decoder, backend_override: Some(backend), #[cfg(test)] backend_factory: None, text_cache: Mutex::new(TextCondCache::new(TEXT_COND_CACHE_CAP)), resident: Mutex::new(ResidentNpuGroups::new()), npu_gate: NpuStageGate::new(), gpu_gate: Arc::new(GpuDecodeGate::new()) }
    }
    #[cfg(test)]
    fn with_backend_factory_and_decoder(
        assets: Arc<AceAssets>,
        bundle_dir: PathBuf,
        cfg: AceConfig,
        factory: Arc<dyn Fn() -> Arc<dyn AccelBackend> + Send + Sync>,
        decoder: Arc<dyn LatentDecoder>,
    ) -> Self {
        Self { assets, cfg, runtime_dir: PathBuf::new(), bundle_dir, decoder, backend_override: None, backend_factory: Some(factory), text_cache: Mutex::new(TextCondCache::new(TEXT_COND_CACHE_CAP)), resident: Mutex::new(ResidentNpuGroups::new()), npu_gate: NpuStageGate::new(), gpu_gate: Arc::new(GpuDecodeGate::new()) }
    }
    pub fn bundle_dir(&self) -> &Path { &self.bundle_dir }
    pub fn config(&self) -> &AceConfig { &self.cfg }
    pub fn is_healthy(&self) -> bool {
        if self.backend_override.as_ref().is_some_and(|b| b.health().is_poisoned()) {
            return false;
        }
        let (lm, flow) = {
            let guard = self.resident.lock().unwrap_or_else(|e| e.into_inner());
            (
                guard.lm.as_ref().map(|(_, f)| f.clone()),
                guard.flow.as_ref().map(|(_, f)| f.clone()),
            )
        };
        lm.is_none_or(|f| f.is_healthy()) && flow.is_none_or(|f| f.is_healthy())
    }

    /// Park and drop both LM and Flow resident `Flash` handles so CDSP VA is freed immediately.
    ///
    /// Atomically try-acquires `npu_gate` so direct calls during `warmup()`, `generate_*()`,
    /// or reentrant callbacks fail immediately without racing. Keeps `_gate` alive until both
    /// detached slots finish `park_npu()`/`Drop`, while keeping `resident` and `npu_gate.state`
    /// mutexes strictly unlocked during teardown.
    pub fn park_resident_npu(&self) -> Result<(), TtsError> {
        let _gate = self.npu_gate.try_acquire_for_park()?;
        let (lm, flow) = {
            let mut guard = self.resident.lock().unwrap_or_else(|e| e.into_inner());
            (
                guard.lm.take().map(|(_, f)| f),
                guard.flow.take().map(|(_, f)| f),
            )
        };
        ResidentNpuGroups::park_and_drop_detached(lm);
        ResidentNpuGroups::park_and_drop_detached(flow);
        Ok(())
    }

    fn effective_config(&self, req: &MusicRequest) -> Result<AceConfig, TtsError> {
        let mut cfg = self.cfg.clone();
        if let Some(s) = req.dit_steps { cfg.dit_steps = s; }
        if let Some(c) = req.dit_cache { cfg.dit_cache = c; }
        if let Some(d) = req.loop_depth { cfg.loop_depth = d; }
        cfg.verify_against_assets(&self.assets)?;
        Ok(cfg)
    }

    fn open_group(&self, cfg: &AceConfig, ids: &[&str], cancel: &CancelToken) -> Result<Flash, TtsError> {
        if cancel.is_cancelled() { return Err(TtsError::Cancelled); }
        #[cfg(test)]
        if let Some(factory) = &self.backend_factory {
            let exp = ExpectedRecurrent { capacity: cfg.capacity, hidden: LM_WIDTH, ctrl_w: cfg.ctrl_width()?, prefill: cfg.prefill };
            return Flash::from_backend(factory(), &self.bundle_dir, ids, perf_hint_from_env(), Some(exp), cfg.flat_layout, cfg.model_fp, Some((self.assets.model_fp(), self.assets.dims_tuple())));
        }
        match &self.backend_override {
            Some(be) => {
                let exp = ExpectedRecurrent { capacity: cfg.capacity, hidden: LM_WIDTH, ctrl_w: cfg.ctrl_width()?, prefill: cfg.prefill };
                Flash::from_backend(be.clone(), &self.bundle_dir, ids, perf_hint_from_env(), Some(exp), cfg.flat_layout, cfg.model_fp, Some((self.assets.model_fp(), self.assets.dims_tuple())))
            }
            None => Flash::open_with_dirs(&self.runtime_dir, &self.bundle_dir, ids, cfg, &self.assets),
        }
    }

    fn open_and_activate_checked(&self, cfg: &AceConfig, ids: &[&str], cancel: &CancelToken) -> Result<Flash, OpenGroupError> {
        if cancel.is_cancelled() { return Err(OpenGroupError::Cancelled); }
        if self.backend_override.as_ref().is_some_and(|b| b.health().is_poisoned()) {
            return Err(OpenGroupError::Unhealthy(TtsError::Internal(
                "NPU backend health is poisoned".into(),
            )));
        }
        let flash = self.open_group(cfg, ids, cancel).map_err(|err| match err {
            TtsError::Cancelled => OpenGroupError::Cancelled,
            other => OpenGroupError::Failed(other),
        })?;
        if cancel.is_cancelled() { return Err(OpenGroupError::Cancelled); }
        flash.activate_npu().map_err(|err| match err {
            TtsError::Cancelled => OpenGroupError::Cancelled,
            other => OpenGroupError::Failed(other),
        })?;
        if !flash.is_healthy() {
            let _ = flash.park_npu();
            return Err(OpenGroupError::Unhealthy(TtsError::Internal(
                "opened NPU backend is unhealthy".into(),
            )));
        }
        Ok(flash)
    }

    fn evict_slot_if_same(&self, slot: NpuGroupSlot, expected: &Arc<Flash>) {
        let detached = {
            let mut guard = self.resident.lock().unwrap_or_else(|e| e.into_inner());
            let (target, _) = guard.slot_pair(slot);
            if target.as_ref().is_some_and(|(_, f)| Arc::ptr_eq(f, expected)) {
                target.take().map(|(_, f)| f)
            } else {
                None
            }
        };
        ResidentNpuGroups::park_and_drop_detached(detached);
    }

    fn evict_unhealthy_slots(&self) {
        let (lm, flow) = {
            let guard = self.resident.lock().unwrap_or_else(|e| e.into_inner());
            (
                guard.lm.as_ref().map(|(_, f)| f.clone()),
                guard.flow.as_ref().map(|(_, f)| f.clone()),
            )
        };
        if let Some(f) = lm {
            if !f.is_healthy() {
                self.evict_slot_if_same(NpuGroupSlot::Lm, &f);
            }
        }
        if let Some(f) = flow {
            if !f.is_healthy() {
                self.evict_slot_if_same(NpuGroupSlot::Flow, &f);
            }
        }
    }

    fn evict_slot_and_unhealthy_other(&self, slot: NpuGroupSlot, expected: &Arc<Flash>) {
        let (detached_target, maybe_other) = {
            let mut guard = self.resident.lock().unwrap_or_else(|e| e.into_inner());
            let (target, other) = guard.slot_pair(slot);
            let dt = if target.as_ref().is_some_and(|(_, f)| Arc::ptr_eq(f, expected)) {
                target.take().map(|(_, f)| f)
            } else {
                None
            };
            let other_clone = other.as_ref().map(|(_, f)| f.clone());
            (dt, other_clone)
        };
        ResidentNpuGroups::park_and_drop_detached(detached_target);
        if let Some(other_flash) = maybe_other {
            if !other_flash.is_healthy() {
                self.evict_slot_if_same(slot.other(), &other_flash);
            }
        }
    }

    /// Ensure `slot` holds an active, healthy `Flash` matching `ids` without holding
    /// `self.resident.lock()` across disk I/O, `open_subgraph`, or QNN `Drop`.
    /// Rejects unhealthy/poisoned backends before publication and evicts unhealthy siblings.
    /// When `allow_evict_other` is `false` (used by speculative `warmup()`), a non-cancelled,
    /// healthy-backend open/activate failure leaves the other resident slot intact and preserves
    /// `dual_residency_enabled`.
    fn ensure_resident_slot(
        &self,
        cfg: &AceConfig,
        slot: NpuGroupSlot,
        ids: &[&str],
        allow_evict_other: bool,
        cancel: &CancelToken,
    ) -> Result<Arc<Flash>, TtsError> {
        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }
        let existing = {
            let guard = self.resident.lock().map_err(|_| invalid("resident NPU lock poisoned"))?;
            let (target, _) = guard.slot_pair_ref(slot);
            target
                .as_ref()
                .filter(|(cur, _)| ResidentNpuGroups::ids_match(cur, ids))
                .map(|(_, f)| f.clone())
        };
        if let Some(flash) = existing {
            if flash.residency() == ResidencyState::Active && flash.is_healthy() {
                return Ok(flash);
            }
        }
        let (detached_target, detached_other, dual_enabled, other_present) = {
            let mut guard = self.resident.lock().map_err(|_| invalid("resident NPU lock poisoned"))?;
            let dual_enabled = guard.dual_residency_enabled;
            let (target, other) = guard.slot_pair(slot);
            let dt = target.take().map(|(_, f)| f);
            let d_other = if !dual_enabled {
                other.take().map(|(_, f)| f)
            } else {
                None
            };
            let other_present = other.is_some();
            (dt, d_other, dual_enabled, other_present)
        };
        ResidentNpuGroups::park_and_drop_detached(detached_target);
        ResidentNpuGroups::park_and_drop_detached(detached_other);

        let flash = match self.open_and_activate_checked(cfg, ids, cancel) {
            Ok(f) => Arc::new(f),
            Err(OpenGroupError::Cancelled) => return Err(TtsError::Cancelled),
            Err(OpenGroupError::Unhealthy(err)) => {
                self.evict_unhealthy_slots();
                return Err(err);
            }
            Err(OpenGroupError::Failed(_))
                if allow_evict_other && dual_enabled && other_present =>
            {
                let evicted_other = {
                    let mut guard = self.resident.lock().map_err(|_| invalid("resident NPU lock poisoned"))?;
                    guard.dual_residency_enabled = false;
                    let (_, other) = guard.slot_pair(slot);
                    other.take().map(|(_, f)| f)
                };
                ResidentNpuGroups::park_and_drop_detached(evicted_other);
                match self.open_and_activate_checked(cfg, ids, cancel) {
                    Ok(f) => Arc::new(f),
                    Err(OpenGroupError::Unhealthy(u_err)) => {
                        self.evict_unhealthy_slots();
                        return Err(u_err);
                    }
                    Err(other_err) => return Err(other_err.into_tts_error()),
                }
            }
            Err(OpenGroupError::Failed(err)) => return Err(err),
        };
        if !flash.is_healthy() {
            ResidentNpuGroups::park_and_drop_detached(Some(flash));
            self.evict_unhealthy_slots();
            return Err(TtsError::Internal("opened NPU backend is unhealthy".into()));
        }
        if cancel.is_cancelled() {
            ResidentNpuGroups::park_and_drop_detached(Some(flash));
            return Err(TtsError::Cancelled);
        }
        let owned_ids: Vec<String> = ids.iter().map(|&s| s.to_string()).collect();
        let superseded = {
            let mut guard = self.resident.lock().map_err(|_| invalid("resident NPU lock poisoned"))?;
            let (target, _) = guard.slot_pair(slot);
            target.replace((owned_ids, flash.clone())).map(|(_, f)| f)
        };
        ResidentNpuGroups::park_and_drop_detached(superseded);
        Ok(flash)
    }

    fn ensure_dual_resident_unlocked(
        &self,
        cfg: &AceConfig,
        lm_ids: &[&str],
        flow_ids: &[&str],
        cancel: &CancelToken,
    ) -> Result<Option<DualFlashPair>, TtsError> {
        let dual_enabled = self
            .resident
            .lock()
            .map_err(|_| invalid("resident NPU lock poisoned"))?
            .dual_residency_enabled;
        if !dual_enabled {
            return Ok(None);
        }
        let _lm = self.ensure_resident_slot(cfg, NpuGroupSlot::Lm, lm_ids, true, cancel)?;
        let _flow = self.ensure_resident_slot(cfg, NpuGroupSlot::Flow, flow_ids, true, cancel)?;
        let guard = self.resident.lock().map_err(|_| invalid("resident NPU lock poisoned"))?;
        if guard.dual_residency_enabled {
            if let (Some((_, lm)), Some((_, flow))) = (guard.lm.as_ref(), guard.flow.as_ref()) {
                return Ok(Some((lm.clone(), flow.clone())));
            }
        }
        Ok(None)
    }

    /// Open a transient Stage 1 text-encoder group. On single-group devices, proactively parks
    /// resident LM/DiT slots first; on dual-group devices, retries once after parking resident
    /// slots on non-cancelled open/activate failure WITHOUT disabling `dual_residency_enabled`.
    fn with_ephemeral_group<T>(&self, cfg: &AceConfig, ids: &[&str], cancel: &CancelToken, f: impl FnOnce(&Flash) -> Result<T, TtsError>) -> Result<T, TtsError> {
        if cancel.is_cancelled() { return Err(TtsError::Cancelled); }
        let (pre_lm, pre_flow) = {
            let mut guard = self.resident.lock().map_err(|_| invalid("resident NPU lock poisoned"))?;
            if !guard.dual_residency_enabled {
                (guard.lm.take().map(|(_, f)| f), guard.flow.take().map(|(_, f)| f))
            } else {
                (None, None)
            }
        };
        ResidentNpuGroups::park_and_drop_detached(pre_lm);
        ResidentNpuGroups::park_and_drop_detached(pre_flow);
        let flash = match self.open_and_activate_checked(cfg, ids, cancel) {
            Ok(f) => f,
            Err(OpenGroupError::Cancelled) => return Err(TtsError::Cancelled),
            Err(OpenGroupError::Unhealthy(err)) => {
                self.evict_unhealthy_slots();
                return Err(err);
            }
            Err(OpenGroupError::Failed(err)) => {
                let (park_lm, park_flow) = {
                    let mut guard = self.resident.lock().map_err(|_| invalid("resident NPU lock poisoned"))?;
                    (guard.lm.take().map(|(_, f)| f), guard.flow.take().map(|(_, f)| f))
                };
                let parked_any = park_lm.is_some() || park_flow.is_some();
                ResidentNpuGroups::park_and_drop_detached(park_lm);
                ResidentNpuGroups::park_and_drop_detached(park_flow);
                if !parked_any {
                    return Err(err);
                }
                self.open_and_activate_checked(cfg, ids, cancel).map_err(|e| match e {
                    OpenGroupError::Unhealthy(u_err) => {
                        self.evict_unhealthy_slots();
                        u_err
                    }
                    other => other.into_tts_error(),
                })?
            }
        };
        let res = f(&flash);
        let unhealthy = !flash.is_healthy();
        let _ = flash.park_npu();
        if res.is_err() || unhealthy {
            self.evict_unhealthy_slots();
        }
        res
    }

    fn with_resident_slot<T>(
        &self,
        cfg: &AceConfig,
        slot: NpuGroupSlot,
        ids: &[&str],
        cancel: &CancelToken,
        f: impl FnOnce(&Flash) -> Result<T, TtsError>,
    ) -> Result<T, TtsError> {
        let flash = self.ensure_resident_slot(cfg, slot, ids, true, cancel)?;
        let res = f(&flash);
        let unhealthy = !flash.is_healthy();
        let non_cancel_err = res.as_ref().is_err_and(|e| !matches!(e, TtsError::Cancelled));
        if non_cancel_err || unhealthy {
            self.evict_slot_and_unhealthy_other(slot, &flash);
        }
        res
    }

    fn ensure_text_cond(
        &self,
        cfg: &AceConfig,
        prepared: &PreparedSong,
        cancel: &CancelToken,
        on_progress: &mut dyn FnMut(MusicProgress),
    ) -> Result<(TextCondVal, f64), TtsError> {
        let (p_len, l_len) = (prepared.prompt_ids.len(), prepared.lyrics_ids.len());
        let exp_l = cfg.lyrics_max.checked_mul(DIT_HIDDEN_DIM).ok_or_else(|| invalid("lyrics_max * DIT_HIDDEN_DIM overflow"))?;
        let keep_l = l_len.checked_mul(DIT_HIDDEN_DIM).ok_or_else(|| invalid("l_len * DIT_HIDDEN_DIM overflow"))?;
        let exp_p = cfg.prompt_max.checked_mul(DIT_HIDDEN_DIM).ok_or_else(|| invalid("prompt_max * DIT_HIDDEN_DIM overflow"))?;
        let keep_p = p_len.checked_mul(DIT_HIDDEN_DIM).ok_or_else(|| invalid("p_len * DIT_HIDDEN_DIM overflow"))?;

        let t_text = wall_ms();
        let cached = self.text_cache.lock().ok().and_then(|mut c| c.get(&prepared.prompt_ids, &prepared.lyrics_ids));
        if let Some(pair) = cached {
            on_progress(MusicProgress { stage: MusicStage::EncodingText, current: 2, total: 2 });
            return Ok((pair, 0.0));
        }
        let lyrics_in = self.assets.embed_lyrics(&prepared.lyrics_ids, cfg.lyrics_max)?;
        let mut lyrics_vec = self.with_ephemeral_group(cfg, &["lyrics0", "lyrics1"], cancel, |m| {
            let mid = m.run("lyrics0", &lyrics_in, cancel)?; m.run("lyrics1", &mid, cancel)
        })?;
        if lyrics_vec.len() != exp_l { return Err(invalid("lyrics1 output length mismatch")); }
        lyrics_vec.truncate(keep_l);
        on_progress(MusicProgress { stage: MusicStage::EncodingText, current: 1, total: 2 });
        if cancel.is_cancelled() { return Err(TtsError::Cancelled); }

        let prompt_in = self.assets.embed_prompt(&prepared.prompt_ids, cfg.prompt_max)?;
        let mut prompt_vec = self.with_ephemeral_group(cfg, &["prompt0", "prompt1"], cancel, |m| {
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
        Ok(((pp, lp), wall_ms() - t_text))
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
        self.ensure_text_cond(&cfg, &prepared, cancel, &mut |_| {})?;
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

        self.ensure_resident_slot(&cfg, NpuGroupSlot::Lm, lm_ids, true, cancel)?;
        if cancel.is_cancelled() { return Err(TtsError::Cancelled); }
        let dual_enabled = self
            .resident
            .lock()
            .map_err(|_| invalid("resident NPU lock poisoned"))?
            .dual_residency_enabled;
        if dual_enabled {
            match self.ensure_resident_slot(&cfg, NpuGroupSlot::Flow, &flow_shard_refs, false, cancel) {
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
        let gpu_ticket = self.gpu_gate.allocate_ticket();
        let resolved_reference = resolve_reference();
        let (t_total, cfg) = (wall_ms(), self.effective_config(req)?);
        req.sample_params.validate()?;
        if cancel.is_cancelled() { return Err(TtsError::Cancelled); }
        let max_frames = cfg.capacity.min(cfg.frames.saturating_mul(16)).max(cfg.frames);
        let prepared = prepare_song(&req.prompt, self.assets.tokenizer(), self.assets.special_tokens(), &cfg, max_frames)?;
        let (p_len, l_len) = (prepared.prompt_ids.len(), prepared.lyrics_ids.len());
        // Stage 1: EncodingText with 4-entry LRU cache (lyrics0/1 then prompt0/1 on miss).
        let ((prompt_proj, lyrics_proj), text_ms) =
            self.ensure_text_cond(&cfg, &prepared, cancel, on_progress)?;
        if cancel.is_cancelled() { return Err(TtsError::Cancelled); }

        // Stage 2 + 3: Fail fast if dspark is declared without Markov blob.
        let use_dspark = cfg.dspark.is_some()
            && prepared.lm_prefix_ids.len().checked_add(DSPARK_BLOCK_SIZE).is_some_and(|n| n <= cfg.capacity);
        let markov_opt = if cfg.dspark.is_some() {
            Some(
                self.assets
                    .dspark_markov()
                    .ok_or_else(|| invalid("bundle declares dspark but .qtts is missing ace.dspark.markov_blob"))?,
            )
        } else {
            None
        };
        let samples_per_latent_f32 = ACE_SAMPLES_PER_LATENT
            .checked_mul(ACE_CHANNELS)
            .ok_or_else(|| invalid("samples_per_latent overflow"))?;

        let spawn_gpu_worker = |scope_lat_rx: mpsc::Receiver<LatentStreamMsg>,
                                pcm_tx: mpsc::SyncSender<Result<Vec<f32>, TtsError>>,
                                worker_dec: Arc<dyn LatentDecoder>,
                                worker_gate: Arc<GpuDecodeGate>,
                                worker_ticket: u64,
                                worker_assets: Arc<AceAssets>,
                                worker_cancel: CancelToken| {
            let local_cancel = CancelToken::new();
            move || -> f64 {
                run_gpu_decode_worker(
                    scope_lat_rx,
                    pcm_tx,
                    worker_dec,
                    worker_gate,
                    worker_ticket,
                    worker_cancel,
                    local_cancel,
                    |f, dst| worker_assets.silence_latent_row(f, dst),
                )
            }
        };

        let emit_item = |item: Result<Vec<f32>, TtsError>,
                         emitted: &Cell<usize>,
                         total_samples: usize,
                         on_prog: &mut dyn FnMut(MusicProgress),
                         on_pcm: &mut dyn FnMut(&[f32])|
         -> Result<(), TtsError> {
            let chunk = item?;
            if cancel.is_cancelled() { return Err(TtsError::Cancelled); }
            on_pcm(&chunk);
            let next_emitted = emitted.get() + chunk.len();
            emitted.set(next_emitted);
            if cancel.is_cancelled() { return Err(TtsError::Cancelled); }
            on_prog(MusicProgress { stage: MusicStage::DecodingAudio, current: next_emitted, total: total_samples });
            Ok(())
        };

        let drain_ready = |rx: &mpsc::Receiver<Result<Vec<f32>, TtsError>>,
                           emitted: &Cell<usize>,
                           total_samples: usize,
                           on_prog: &mut dyn FnMut(MusicProgress),
                           on_pcm: &mut dyn FnMut(&[f32])|
         -> Result<(), TtsError> {
            while let Ok(item) = rx.try_recv() {
                emit_item(item, emitted, total_samples, on_prog, on_pcm)?;
            }
            Ok(())
        };

        let send_latent_msg = |tx: &mpsc::SyncSender<LatentStreamMsg>,
                               rx: &mpsc::Receiver<Result<Vec<f32>, TtsError>>,
                               mut pending: Option<LatentStreamMsg>,
                               emitted: &Cell<usize>,
                               total_samples: usize,
                               on_prog: &mut dyn FnMut(MusicProgress),
                               on_pcm: &mut dyn FnMut(&[f32])|
         -> Result<(), TtsError> {
            while let Some(msg) = pending.take() {
                if cancel.is_cancelled() { return Err(TtsError::Cancelled); }
                drain_ready(rx, emitted, total_samples, on_prog, on_pcm)?;
                match tx.try_send(msg) {
                    Ok(()) => break,
                    Err(mpsc::TrySendError::Full(returned)) => {
                        pending = Some(returned);
                        match rx.recv_timeout(Duration::from_millis(2)) {
                            Ok(item) => emit_item(item, emitted, total_samples, on_prog, on_pcm)?,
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
                        drain_ready(rx, emitted, total_samples, on_prog, on_pcm)?;
                        return Err(if cancel.is_cancelled() {
                            TtsError::Cancelled
                        } else {
                            TtsError::Internal("GPU decoder thread disconnected".into())
                        });
                    }
                }
            }
            drain_ready(rx, emitted, total_samples, on_prog, on_pcm)?;
            Ok(())
        };

        // Fast path: Intra-song multi-window streaming LM <-> DiT when dual residency holds.
        let can_stream_intra_song = use_dspark
            && prepared.target_frames > cfg.frames
            && cfg.varlen
            && self.resident.lock().map(|g| g.dual_residency_enabled).unwrap_or(false);

        if can_stream_intra_song {
            let markov = markov_opt.expect("markov checked when dspark is enabled");
            let (_use_short_dit, flow_shards, flow_frames, dit_seq, eff_text_budget) =
                choose_flow_group(&cfg, p_len, l_len, None, resolved_reference.as_deref());
            let flow_shard_refs = flow_shards.as_refs();
            if let Some((lm_flash, flow_flash)) = self.ensure_dual_resident_unlocked(
                &cfg, &dspark_flash::DSPARK_SHARD_IDS, &flow_shard_refs, cancel,
            )? {
                let pad_left = eff_text_budget - (p_len + l_len);
                let max_overlap = flow::window_overlap(flow_frames);
                let redo_cap = max_overlap.min(ROLLING_REDO_FRAMES);
                let t_lm_start = wall_ms();
                struct IntraStreamOut {
                    music_tokens: Vec<usize>,
                    latents: Vec<f32>,
                    emitted_samples: usize,
                    lm_ms: f64,
                    flow_ms: f64,
                    decode_ms: f64,
                }
                let stream_res = std::thread::scope(|scope| -> Result<IntraStreamOut, TtsError> {
                    let (lat_tx, lat_rx) = mpsc::sync_channel::<LatentStreamMsg>(2);
                    let (pcm_tx, pcm_rx) = mpsc::sync_channel::<Result<Vec<f32>, TtsError>>(4);
                    let gpu_handle = scope.spawn(spawn_gpu_worker(
                        lat_rx, pcm_tx, self.decoder.clone(), self.gpu_gate.clone(), gpu_ticket, self.assets.clone(), cancel.clone(),
                    ));
                    let mut lat_tx_opt = Some(lat_tx);
                    let mut pcm_rx_opt = Some(pcm_rx);
                    let emitted_cell = Cell::new(0usize);
                    let target_samples_cell = Cell::new(prepared.target_frames.saturating_mul(samples_per_latent_f32));

                    if let Err(err) = flow_flash.verify_bound_assets(&cfg, &self.assets) {
                        if !matches!(err, TtsError::Cancelled) || !flow_flash.is_healthy() {
                            self.evict_slot_and_unhealthy_other(NpuGroupSlot::Flow, &flow_flash);
                        }
                        drop(lat_tx_opt.take());
                        drop(npu_guard.take());
                        drop(pcm_rx_opt.take());
                        let _ = gpu_handle.join();
                        return Err(err);
                    }

                    let start_res = dspark_flash::start_dspark_flash_session(
                        &lm_flash, &self.assets, &cfg, markov, &prepared.lm_prefix_ids,
                        prepared.target_frames, req.seed, req.sample_params, cancel,
                    );
                    let (mut lm_backend, mut lm_session) = match start_res {
                        Ok(pair) => pair,
                        Err(err) => {
                            if !matches!(err, TtsError::Cancelled) || !lm_flash.is_healthy() {
                                self.evict_slot_and_unhealthy_other(NpuGroupSlot::Lm, &lm_flash);
                            }
                            drop(lat_tx_opt.take());
                            drop(npu_guard.take());
                            drop(pcm_rx_opt.take());
                            let _ = gpu_handle.join();
                            return Err(err);
                        }
                    };
                    let mut lm_ms_acc = (wall_ms() - t_lm_start).max(0.0);
                    let mut flow_ms_acc = 0.0f64;

                    let count_remaining_windows = |from_rendered: usize, target: usize| -> usize {
                        let mut r = from_rendered;
                        let mut w = 0usize;
                        while r < target {
                            r = (r - r.min(max_overlap) + flow_frames).min(target);
                            w += 1;
                        }
                        w
                    };
                    // Tentative rolling ref length (bounded against target_frames) solely to pick Window 1's LM target.
                    let tentative_ref = resolve_effective_reference(
                        resolved_reference.as_deref(),
                        prepared.target_frames,
                        flow_frames,
                        redo_cap,
                    )
                    .map(|(_, f)| f)
                    .unwrap_or(0);
                    let tentative_ov = tentative_ref.min(max_overlap);
                    let first_want_end = (tentative_ref - tentative_ov + flow_frames).min(prepared.target_frames);
                    // For oversized public refs (e.g. ref=255), ensure LM reaches 2 * tentative_ref (or EOS)
                    // before resolving skip_frames so intra-song streaming matches monolithic parity.
                    let first_lm_target = first_want_end
                        .max(tentative_ref.saturating_mul(2))
                        .min(prepared.target_frames);
                    let est_windows = count_remaining_windows(tentative_ref, prepared.target_frames);
                    let nfe_per_window = match cfg.dit_steps.checked_add(1) {
                        Some(v) => v,
                        None => {
                            drop(lm_backend);
                            drop(lat_tx_opt.take());
                            drop(npu_guard.take());
                            drop(pcm_rx_opt.take());
                            let _ = gpu_handle.join();
                            return Err(invalid("dit_steps overflow"));
                        }
                    };
                    let total_nfe_steps = match est_windows.checked_mul(nfe_per_window) {
                        Some(v) => v,
                        None => {
                            drop(lm_backend);
                            drop(lat_tx_opt.take());
                            drop(npu_guard.take());
                            drop(pcm_rx_opt.take());
                            let _ = gpu_handle.join();
                            return Err(invalid("total_nfe_steps overflow"));
                        }
                    };
                    let mut done_nfe_steps = 0usize;
                    let mut ctx = flow::FlowWindowCtx {
                        model: &flow_flash,
                        assets: &self.assets,
                        cfg: &cfg,
                        shards: &flow_shards,
                        prompt_proj: &prompt_proj,
                        lyrics_proj: &lyrics_proj,
                        frames: flow_frames,
                        dit_seq,
                        pad_left,
                        seed: req.seed,
                        total_nfe_steps,
                    };
                    let step_in_len = (flow_frames + TIME_ROWS).checked_mul(LATENT_DIM).ok_or_else(|| invalid("step_in overflow"))?;
                    let dit_in_len = dit_seq.checked_mul(DIT_HIDDEN_DIM).ok_or_else(|| invalid("dit_in overflow"))?;
                    let mut step_in = vec![0.0f32; step_in_len];
                    let mut dit_in = vec![0.0f32; dit_in_len];
                    let mut retained: Vec<f32> = Vec::with_capacity(prepared.target_frames.saturating_mul(LATENT_DIM));
                    let mut rendered = 0usize;
                    let mut skip_frames = 0usize;
                    let mut initial_skip_samples = 0usize;
                    let mut initial_skip_sent = false;
                    let mut first_window = true;
                    let mut lm_done = lm_session.is_finished();
                    let mut loop_err: Option<TtsError> = None;

                    loop {
                        if cancel.is_cancelled() {
                            loop_err = Some(TtsError::Cancelled);
                            break;
                        }
                        let want_end = if first_window {
                            first_lm_target
                        } else {
                            let ov = rendered.min(max_overlap);
                            (rendered - ov + flow_frames).min(prepared.target_frames)
                        };
                        if !lm_done {
                            let t_w = wall_ms();
                            let prog_cell = RefCell::new(&mut *on_progress);
                            let pcm_cell = RefCell::new(&mut *on_pcm_chunk);
                            let mut lm_prog = |cur, tot| {
                                (prog_cell.borrow_mut())(MusicProgress { stage: MusicStage::ComposingLm, current: cur, total: tot });
                            };
                            let mut lm_step = || -> Result<(), TtsError> {
                                if let Some(rx) = pcm_rx_opt.as_ref() {
                                    drain_ready(rx, &emitted_cell, target_samples_cell.get(), *prog_cell.borrow_mut(), *pcm_cell.borrow_mut())?;
                                }
                                Ok(())
                            };
                            match lm_session.step_until(&mut lm_backend, markov, want_end, req.sample_params, Some(&mut lm_prog), Some(&mut lm_step), cancel) {
                                Ok(done) => lm_done = done,
                                Err(err) => { loop_err = Some(err); break; }
                            }
                            lm_ms_acc += (wall_ms() - t_w).max(0.0);
                            if let Some(rx) = pcm_rx_opt.as_ref() {
                                if let Err(err) = drain_ready(rx, &emitted_cell, target_samples_cell.get(), *prog_cell.borrow_mut(), *pcm_cell.borrow_mut()) {
                                    loop_err = Some(err);
                                    break;
                                }
                            }
                        }
                        if cancel.is_cancelled() {
                            loop_err = Some(TtsError::Cancelled);
                            break;
                        }
                        let lm_tokens = lm_session.tokens();
                        if first_window {
                            if lm_tokens.len() < 2 {
                                loop_err = Some(invalid("music LM emitted fewer than 2 tokens"));
                                break;
                            }
                            // P2 #1: Bound actual rolling ref against lm_tokens.len() (NOT target_frames)
                            // so keep_frames <= final_tokens / 2 even on oversized ref + early EOS.
                            if let Some((ref_slice, ref_frames)) = resolve_effective_reference(
                                resolved_reference.as_deref(),
                                lm_tokens.len(),
                                flow_frames,
                                redo_cap,
                            ) {
                                retained.extend_from_slice(ref_slice);
                                rendered = ref_frames;
                                skip_frames = ref_frames;
                            }
                            initial_skip_samples = skip_frames.saturating_mul(samples_per_latent_f32);
                            let est_total = if lm_done { lm_tokens.len() } else { prepared.target_frames };
                            target_samples_cell.set(est_total.saturating_sub(skip_frames).saturating_mul(samples_per_latent_f32));
                            if lm_done {
                                ctx.total_nfe_steps = done_nfe_steps + count_remaining_windows(rendered, lm_tokens.len()) * nfe_per_window;
                            } else if rendered != tentative_ref {
                                ctx.total_nfe_steps = done_nfe_steps + count_remaining_windows(rendered, prepared.target_frames) * nfe_per_window;
                            }
                            on_progress(MusicProgress { stage: MusicStage::RenderingFlow, current: 0, total: ctx.total_nfe_steps });
                        } else if lm_done {
                            target_samples_cell.set(lm_tokens.len().saturating_sub(skip_frames).saturating_mul(samples_per_latent_f32));
                            // P2 #2: EOS at exact window boundary (0 new tokens) -> skip redundant DiT render.
                            if lm_tokens.len() <= rendered {
                                ctx.total_nfe_steps = done_nfe_steps.max(1);
                                on_progress(MusicProgress {
                                    stage: MusicStage::RenderingFlow,
                                    current: done_nfe_steps,
                                    total: ctx.total_nfe_steps,
                                });
                                let skip_opt = if !initial_skip_sent {
                                    Some(initial_skip_samples)
                                } else {
                                    None
                                };
                                if let (Some(tx), Some(rx)) = (lat_tx_opt.as_ref(), pcm_rx_opt.as_ref()) {
                                    if let Err(err) = send_latent_msg(
                                        tx, rx,
                                        Some((retained[..lm_tokens.len() * LATENT_DIM].to_vec(), true, skip_opt)),
                                        &emitted_cell, target_samples_cell.get(),
                                        &mut *on_progress, &mut *on_pcm_chunk,
                                    ) {
                                        loop_err = Some(err);
                                    }
                                }
                                break;
                            }
                            ctx.total_nfe_steps = done_nfe_steps + count_remaining_windows(rendered, lm_tokens.len()) * nfe_per_window;
                        }

                        // Exact same window geometry as flow.rs for BOTH Window 1 and subsequent windows.
                        let overlap = rendered.min(max_overlap);
                        let start = rendered - overlap;
                        let end = (start + flow_frames).min(lm_tokens.len());
                        let redo = overlap.min(16);
                        let t_f = wall_ms();
                        let prog_cell = RefCell::new(&mut *on_progress);
                        let pcm_cell = RefCell::new(&mut *on_pcm_chunk);
                        let mut flow_prog = |cur, tot| {
                            (prog_cell.borrow_mut())(MusicProgress { stage: MusicStage::RenderingFlow, current: cur, total: tot });
                        };
                        let mut flow_step = || -> Result<(), TtsError> {
                            if let Some(rx) = pcm_rx_opt.as_ref() {
                                drain_ready(rx, &emitted_cell, target_samples_cell.get(), *prog_cell.borrow_mut(), *pcm_cell.borrow_mut())?;
                            }
                            Ok(())
                        };
                        let win_lat = match flow::render_flow_window(
                            &ctx,
                            &lm_tokens[start..end],
                            &retained[start * LATENT_DIM..],
                            redo,
                            &mut step_in,
                            &mut dit_in,
                            &mut done_nfe_steps,
                            Some(&mut flow_prog),
                            Some(&mut flow_step),
                            cancel,
                        ) {
                            Ok(v) => v,
                            Err(err) => { loop_err = Some(err); break; }
                        };
                        flow_ms_acc += (wall_ms() - t_f).max(0.0);
                        retained.truncate(start * LATENT_DIM);
                        retained.extend_from_slice(&win_lat);
                        rendered = end;
                        first_window = false;
                        let is_final = lm_done && end == lm_tokens.len();
                        let finalized_frames = if is_final { lm_tokens.len() } else { end.saturating_sub(16) };
                        if is_final || finalized_frames > 0 {
                            let skip_opt = if !initial_skip_sent {
                                initial_skip_sent = true;
                                Some(initial_skip_samples)
                            } else {
                                None
                            };
                            if let (Some(tx), Some(rx)) = (lat_tx_opt.as_ref(), pcm_rx_opt.as_ref()) {
                                if let Err(err) = send_latent_msg(
                                    tx, rx,
                                    Some((retained[..finalized_frames * LATENT_DIM].to_vec(), is_final, skip_opt)),
                                    &emitted_cell, target_samples_cell.get(),
                                    *prog_cell.borrow_mut(), *pcm_cell.borrow_mut(),
                                ) {
                                    loop_err = Some(err);
                                    break;
                                }
                            }
                        }
                        if is_final {
                            break;
                        }
                    }

                    drop(lm_backend);
                    // Evict any slot that hit a non-Cancelled error or became unhealthy.
                    // Clean cancellation preserves healthy resident LM/Flow sessions for reuse.
                    let non_cancel_err = loop_err.as_ref().is_some_and(|e| !matches!(e, TtsError::Cancelled));
                    if non_cancel_err || !lm_flash.is_healthy() {
                        self.evict_slot_if_same(NpuGroupSlot::Lm, &lm_flash);
                    }
                    if non_cancel_err || !flow_flash.is_healthy() {
                        self.evict_slot_if_same(NpuGroupSlot::Flow, &flow_flash);
                    }
                    if let Some(err) = loop_err {
                        drop(lat_tx_opt.take());
                        drop(npu_guard.take());
                        drop(pcm_rx_opt.take());
                        let _ = gpu_handle.join();
                        return Err(err);
                    }
                    let music_tokens = lm_session.into_result().tokens;
                    retained.truncate(music_tokens.len() * LATENT_DIM);
                    let final_target_samples = music_tokens
                        .len()
                        .checked_sub(skip_frames)
                        .and_then(|n| n.checked_mul(samples_per_latent_f32))
                        .ok_or_else(|| invalid("target_samples overflow"))?;

                    // `self.resident` is already unlocked; notify listener before releasing `npu_guard`
                    // so the next segment immediately reuses resident sessions in 0 ms.
                    drop(lat_tx_opt.take());
                    if !cancel.is_cancelled() {
                        on_npu_released(&retained);
                    }
                    drop(npu_guard.take());

                    let mut drain_err: Option<TtsError> = None;
                    if let Some(rx) = pcm_rx_opt.as_ref() {
                        while let Ok(item) = rx.recv() {
                            if let Err(err) = emit_item(item, &emitted_cell, final_target_samples, &mut *on_progress, &mut *on_pcm_chunk) {
                                drain_err = Some(err);
                                break;
                            }
                        }
                    }
                    drop(pcm_rx_opt.take());
                    let worker_decode_ms = gpu_handle
                        .join()
                        .map_err(|_| TtsError::Internal("GPU decoder thread panicked".into()))?;
                    if let Some(err) = drain_err {
                        return Err(err);
                    }
                    if cancel.is_cancelled() {
                        return Err(TtsError::Cancelled);
                    }
                    let emitted_samples = emitted_cell.get();
                    if emitted_samples != final_target_samples {
                        return Err(invalid(format!(
                            "decoded sample count mismatch: emitted {emitted_samples} != expected {final_target_samples}"
                        )));
                    }
                    Ok(IntraStreamOut {
                        music_tokens,
                        latents: retained,
                        emitted_samples,
                        lm_ms: lm_ms_acc,
                        flow_ms: flow_ms_acc,
                        decode_ms: worker_decode_ms,
                    })
                })?;

                let timings = StageTimings {
                    text_ms,
                    lm_ms: stream_res.lm_ms,
                    flow_ms: stream_res.flow_ms,
                    decode_ms: stream_res.decode_ms,
                    total_ms: wall_ms() - t_total,
                };
                return Ok(GeneratedSongInfo {
                    sample_rate: ACE_SAMPLE_RATE, channels: ACE_CHANNELS, frames: stream_res.music_tokens.len(),
                    total_samples: stream_res.emitted_samples, music_tokens: stream_res.music_tokens,
                    latents: stream_res.latents, timings, resolved_language: prepared.resolved_language,
                });
            }
            // Dual residency fell back to single-group: run monolithic LM-then-DiT.
        }

        // Monolithic path: Stage 2 (ComposingLm) then Stage 3 (RenderingFlow || DecodingAudio).
        let t_lm = wall_ms();
        let music_tokens = if use_dspark {
            let markov = markov_opt.expect("markov checked when dspark is enabled");
            self.with_resident_slot(&cfg, NpuGroupSlot::Lm, &dspark_flash::DSPARK_SHARD_IDS, cancel, |m| {
                let mut lm_prog = |cur, tot| on_progress(MusicProgress { stage: MusicStage::ComposingLm, current: cur, total: tot });
                dspark_flash::generate_dspark_flash(m, &self.assets, &cfg, markov, &prepared.lm_prefix_ids, prepared.target_frames, req.seed, req.sample_params, Some(&mut lm_prog), cancel)
            })?.tokens
        } else {
            self.with_resident_slot(&cfg, NpuGroupSlot::Lm, music::shard_ids(), cancel, |m| {
                let mut lm_prog = |cur, tot| on_progress(MusicProgress { stage: MusicStage::ComposingLm, current: cur, total: tot });
                music::generate_stateful_in_memory(m, &self.assets, &cfg, &prepared.lm_prefix_ids, prepared.target_frames, req.seed, req.sample_params, Some(&mut lm_prog), cancel)
            })?
        };
        let lm_ms = wall_ms() - t_lm;
        if cancel.is_cancelled() { return Err(TtsError::Cancelled); }
        if music_tokens.len() < 2 { return Err(invalid("music LM emitted fewer than 2 tokens")); }

        // Stage 3: RenderingFlow (NPU) || DecodingAudio (GPU Vulkan 48 kHz Stereo iSTFT).
        let (use_short_dit, flow_shards, flow_frames, _dit_seq, _eff_text_budget) =
            choose_flow_group(&cfg, p_len, l_len, Some(music_tokens.len()), resolved_reference.as_deref());
        let flow_shard_refs = flow_shards.as_refs();
        let redo_frames = flow::window_overlap(flow_frames).min(ROLLING_REDO_FRAMES);
        let (effective_ref, skip_frames) = match resolve_effective_reference(
            resolved_reference.as_deref(),
            music_tokens.len(),
            flow_frames,
            redo_frames,
        ) {
            Some((slice, frames)) => (Some(slice), frames),
            None => (None, 0),
        };
        let initial_skip_samples = skip_frames
            .checked_mul(samples_per_latent_f32)
            .ok_or_else(|| invalid("skip_samples overflow"))?;
        let target_samples = music_tokens.len()
            .checked_sub(skip_frames)
            .and_then(|n| n.checked_mul(samples_per_latent_f32))
            .ok_or_else(|| invalid("target_samples overflow"))?;

        let (latents, emitted_samples, flow_ms, decode_ms) = std::thread::scope(|scope| -> Result<(Vec<f32>, usize, f64, f64), TtsError> {
            let (lat_tx, lat_rx) = mpsc::sync_channel::<LatentStreamMsg>(2);
            let (pcm_tx, pcm_rx) = mpsc::sync_channel::<Result<Vec<f32>, TtsError>>(4);
            let gpu_handle = scope.spawn(spawn_gpu_worker(
                lat_rx, pcm_tx, self.decoder.clone(), self.gpu_gate.clone(), gpu_ticket, self.assets.clone(), cancel.clone(),
            ));

            let mut lat_tx_opt = Some(lat_tx);
            let mut pcm_rx_opt = Some(pcm_rx);
            let emitted_cell = Cell::new(0usize);
            let initial_skip_sent = Cell::new(false);

            let t_flow_only = wall_ms();
            let flow_res = self.with_resident_slot(&cfg, NpuGroupSlot::Flow, &flow_shard_refs, cancel, |m| {
                let prog_cell = RefCell::new(&mut *on_progress);
                let pcm_cell = RefCell::new(&mut *on_pcm_chunk);
                let mut flow_prog = |cur, tot| {
                    (prog_cell.borrow_mut())(MusicProgress { stage: MusicStage::RenderingFlow, current: cur, total: tot });
                };
                let mut on_win = |finalized: &[f32], _fin_frames: usize, is_final: bool| -> Result<(), TtsError> {
                    let rx = pcm_rx_opt.as_ref().ok_or_else(|| TtsError::Internal("PCM channel closed".into()))?;
                    let tx = lat_tx_opt.as_ref().ok_or_else(|| TtsError::Internal("latent channel closed".into()))?;
                    let skip_opt = if !initial_skip_sent.get() {
                        initial_skip_sent.set(true);
                        Some(initial_skip_samples)
                    } else {
                        None
                    };
                    send_latent_msg(
                        tx, rx, Some((finalized.to_vec(), is_final, skip_opt)),
                        &emitted_cell, target_samples,
                        *prog_cell.borrow_mut(), *pcm_cell.borrow_mut(),
                    )
                };
                let mut flow_step = || -> Result<(), TtsError> {
                    if let Some(rx) = pcm_rx_opt.as_ref() {
                        drain_ready(rx, &emitted_cell, target_samples, *prog_cell.borrow_mut(), *pcm_cell.borrow_mut())?;
                    }
                    Ok(())
                };
                flow::render_multi_window_latents_streaming_with_shards(
                    m, &self.assets, &cfg, &prompt_proj, &lyrics_proj, &music_tokens,
                    req.seed, effective_ref, Some(&mut flow_prog), Some(&mut flow_step), &mut on_win,
                    use_short_dit, &flow_shards, cancel,
                )
            });

            // `with_resident_slot` has already dropped the resident mutex; drop `lat_tx` now.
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

            // Invoke on_npu_released BEFORE dropping npu_guard (resident mutex is already dropped)
            // so any waiter awakened by drop(npu_guard) observes published anchors and reuses
            // resident NPU sessions in 0 ms.
            if !cancel.is_cancelled() {
                on_npu_released(&latents);
            }
            drop(npu_guard.take());

            let mut drain_err: Option<TtsError> = None;
            if let Some(rx) = pcm_rx_opt.as_ref() {
                while let Ok(item) = rx.recv() {
                    if let Err(err) = emit_item(item, &emitted_cell, target_samples, &mut *on_progress, &mut *on_pcm_chunk) {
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
            short_dit: Some(crate::config::ShortDitMeta { frames: sd_frames, dit_seq: sd_seq, text_budget: None }),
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

    #[test]
    fn dual_residency_reuses_lm_and_dit_and_falls_back_cleanly() {
        use std::collections::{HashMap, HashSet};
        use std::sync::atomic::{AtomicBool, Ordering};

        let tmp = crate::TempTestDir::new("pipe_dual_res");
        let (cap, frames, pmax, lmax, budget, fp) = (640, 72, 128, 128, 250, [0x42; 16]);
        let assets = Arc::new(crate::assets::tests::open_synth_assets(&tmp.0.join("m.qtts"), cap, frames, pmax, lmax, budget, fp));
        let cfg = AceConfig {
            target: "v79".into(), capacity: cap, frames, prefill: 16, prompt_len: pmax, lyrics_len: lmax,
            dit_seq: budget + 2 + frames, include_decoder: false, loop_depth: 1, dit_steps: 2, dit_cache: 0,
            tokens: frames, varlen: true, prompt_max: pmax, lyrics_max: lmax, text_budget: budget,
            dit_masked: true, front_split: true, flat_layout: true, model_fp: Some(fp), dspark: None, short_dit: None,
        };
        write_audits(&tmp.0, &cfg);

        struct TrackSg { id: String, health: Arc<AccelBackendHealth>, info: AccelInfo, active: Arc<Mutex<HashSet<String>>> }
        impl Drop for TrackSg {
            fn drop(&mut self) {
                self.active.lock().unwrap().remove(&self.id);
            }
        }
        impl CompiledSubgraph for TrackSg {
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
        struct TrackBe {
            health: Arc<AccelBackendHealth>,
            open_counts: Arc<Mutex<HashMap<String, usize>>>,
            active: Arc<Mutex<HashSet<String>>>,
            reject_dual: bool,
            saw_dual_reject: Arc<AtomicBool>,
        }
        impl AccelBackend for TrackBe {
            fn backend_id(&self) -> &str { "qnn" }
            fn target(&self) -> AccelTarget { AccelTarget::from_tag("qnn:v79").unwrap() }
            fn health(&self) -> &Arc<AccelBackendHealth> { &self.health }
            fn open_subgraph(&self, id: &str, _: &Path, _: [u8; 16], _: PerfHint) -> Result<Arc<dyn CompiledSubgraph>, TtsError> {
                if self.reject_dual && id == "dit0" && self.active.lock().unwrap().contains("music0") {
                    self.saw_dual_reject.store(true, Ordering::SeqCst);
                    return Err(TtsError::Internal("simulated CDSP VA limit".into()));
                }
                *self.open_counts.lock().unwrap().entry(id.to_string()).or_insert(0) += 1;
                self.active.lock().unwrap().insert(id.to_string());
                let info = AccelInfo { abi_version: 3, max_batch: 1, flags: 0, backend_id: "qnn".into(), target_tag: "qnn:v79".into(), backend_name: "mock".into() };
                Ok(Arc::new(TrackSg { id: id.to_string(), health: self.health.clone(), info, active: self.active.clone() }))
            }
        }

        let req = MusicRequest {
            prompt: SongPrompt { caption: "dual residency reuse".into(), lyrics: "".into(), duration_secs: 2.0, bpm: Some(90), keyscale: Some("C minor".into()), timesignature: Some("4/4".into()), language: None },
            seed: 3, sample_params: SampleParams { temperature: 0.0, ..Default::default() },
            dit_steps: None, dit_cache: None, loop_depth: None, initial_reference_latents: None,
        };

        // 1. Dual residency enabled: 2 consecutive songs open LM & DiT subgraphs ONCE total.
        let (counts, active) = (Arc::new(Mutex::new(HashMap::new())), Arc::new(Mutex::new(HashSet::new())));
        let pipe = AceMusicPipeline::with_backend_and_decoder(
            assets.clone(), tmp.0.clone(), cfg.clone(),
            Arc::new(TrackBe { health: Arc::new(AccelBackendHealth::new()), open_counts: counts.clone(), active, reject_dual: false, saw_dual_reject: Arc::new(AtomicBool::new(false)) }),
            Arc::new(MockDec(Arc::new(std::sync::atomic::AtomicUsize::new(0)))),
        );
        pipe.generate_song(&req, &CancelToken::new(), &mut |_| {}).unwrap();
        pipe.generate_song(&req, &CancelToken::new(), &mut |_| {}).unwrap();
        assert_eq!(counts.lock().unwrap().get("music0").copied(), Some(1));
        assert_eq!(counts.lock().unwrap().get("dit0").copied(), Some(1));
        assert_eq!(counts.lock().unwrap().get("front_cond").copied(), Some(1));
        assert_eq!(counts.lock().unwrap().get("lyrics0").copied(), Some(1)); // TextCondCache hit on song 2.

        // 2. Rejecting simultaneous open triggers clean fallback (parks LM, disables dual residency, retries).
        let (fb_counts, fb_active, saw_rej) = (Arc::new(Mutex::new(HashMap::new())), Arc::new(Mutex::new(HashSet::new())), Arc::new(AtomicBool::new(false)));
        let fb_pipe = AceMusicPipeline::with_backend_and_decoder(
            assets, tmp.0.clone(), cfg,
            Arc::new(TrackBe { health: Arc::new(AccelBackendHealth::new()), open_counts: fb_counts.clone(), active: fb_active, reject_dual: true, saw_dual_reject: saw_rej.clone() }),
            Arc::new(MockDec(Arc::new(std::sync::atomic::AtomicUsize::new(0)))),
        );
        fb_pipe.generate_song(&req, &CancelToken::new(), &mut |_| {}).unwrap();
        assert!(saw_rej.load(Ordering::SeqCst));
        assert!(!fb_pipe.resident.lock().unwrap().dual_residency_enabled);
        fb_pipe.generate_song(&req, &CancelToken::new(), &mut |_| {}).unwrap();
        assert_eq!(fb_counts.lock().unwrap().get("music0").copied(), Some(2));
        assert_eq!(fb_counts.lock().unwrap().get("dit0").copied(), Some(2));
    }

    #[test]
    fn intra_song_streaming_emits_pcm_before_last_lm_window_and_matches_monolithic() {
        use crate::dspark::{DSPARK_GDN_ROWS_PER_SHARD, DSPARK_TRACE_ROWS_PER_SHARD, MARKOV_MAGIC};
        use crate::dspark_flash::DSPARK_TAP_TOTAL_DIM;
        use std::sync::atomic::{AtomicBool, Ordering};

        let tmp = crate::TempTestDir::new("pipe_intra_stream");
        let (cap, frames, pmax, lmax, budget, fp) = (640, 72, 128, 128, 250, [0x55; 16]);
        let mut mk_bytes = Vec::with_capacity(16 + 4 * LM_VOCAB);
        mk_bytes.extend_from_slice(MARKOV_MAGIC);
        mk_bytes.extend_from_slice(&(LM_VOCAB as u32).to_le_bytes());
        mk_bytes.extend_from_slice(&1u32.to_le_bytes());
        mk_bytes.resize(16 + 4 * LM_VOCAB, 0);
        let assets = Arc::new(crate::assets::tests::open_synth_assets_with_markov(
            &tmp.0.join("m.qtts"), cap, frames, pmax, lmax, budget, fp, Some(&mk_bytes),
        ));
        let cfg = AceConfig {
            target: "v79".into(), capacity: cap, frames, prefill: 16, prompt_len: pmax, lyrics_len: lmax,
            dit_seq: budget + 2 + frames, include_decoder: false, loop_depth: 1, dit_steps: 2, dit_cache: 0,
            tokens: frames, varlen: true, prompt_max: pmax, lyrics_max: lmax, text_budget: budget,
            dit_masked: true, front_split: true, flat_layout: true, model_fp: Some(fp),
            dspark: Some(crate::config::DsparkMeta {
                block_size: 8, verify_n: 8, layers: 5, kv_heads: 2, head_dim: 256,
                width: DIT_HIDDEN_DIM, append_seq: Some(1), markov_asset: None,
            }),
            short_dit: None,
        };
        write_audits(&tmp.0, &cfg);
        let (cw, dcw) = (cfg.ctrl_width().unwrap(), cfg.dspark_ctrl_width().unwrap());
        let (gr, tr) = (DSPARK_GDN_ROWS_PER_SHARD, DSPARK_TRACE_ROWS_PER_SHARD);
        for i in 0..6 {
            let id = format!("music{i}");
            let tap = if matches!(i, 0 | 1 | 4 | 5) { format!(r#","tap_out":[8,{LM_WIDTH}]"#) } else { String::new() };
            let audit = format!(
                r#"{{"source_sha256":"{ZERO_SHA}","inputs":{{"hidden_in":[1,{LM_WIDTH}],"ctrl_in":[1,{cw}],"gdn_in":[{gr},128],"k_in":[2,{cap},256],"v_in":[2,{cap},256]}},"outputs":{{"hidden_out":[1,{LM_WIDTH}],"gdn_out":[{gr},128],"k_new":[2,1,256],"v_new":[2,1,256]}},"v8_inputs":{{"hidden_in":[8,{LM_WIDTH}],"ctrl_in":[8,{cw}],"gdn_in":[{gr},128],"k_in":[2,{cap},256],"v_in":[2,{cap},256]}},"v8_outputs":{{"hidden_out":[8,{LM_WIDTH}],"gdn_out":[{gr},128],"k_new":[2,8,256],"v_new":[2,8,256]{tap},"gdn_trace":[{tr},128]}}}}"#
            );
            std::fs::write(tmp.0.join(format!("{id}.audit.json")), audit).unwrap();
            std::fs::write(tmp.0.join(format!("{id}.v8.ctx.onnx")), b"stub").unwrap();
        }
        std::fs::write(tmp.0.join("write.audit.json"), format!(r#"{{"source_sha256":"{ZERO_SHA}","inputs":{{"x":[1,{LM_WIDTH}]}},"outputs":{{"y":[1,{LM_WIDTH}]}}}}"#)).unwrap();
        std::fs::write(tmp.0.join("head_raw.audit.json"), format!(r#"{{"source_sha256":"{ZERO_SHA}","inputs":{{"x":[1,{LM_WIDTH}]}},"outputs":{{"y":[1,{LM_VOCAB}]}},"v8_inputs":{{"x":[8,{LM_WIDTH}]}},"v8_outputs":{{"y":[8,{LM_VOCAB}]}}}}"#)).unwrap();
        std::fs::write(tmp.0.join("head_raw.v8.ctx.onnx"), b"stub").unwrap();
        std::fs::write(tmp.0.join("dspark_draft.audit.json"), format!(r#"{{"source_sha256":"{ZERO_SHA}","inputs":{{"hidden_in":[8,{LM_WIDTH}],"ctrl_in":[8,{dcw}],"k_in":[5,2,{cap},256],"v_in":[5,2,{cap},256]}},"outputs":{{"hidden_out":[8,{LM_WIDTH}]}},"append_inputs":{{"taps_in":[1,{DSPARK_TAP_TOTAL_DIM}],"rope_in":[1,256]}},"append_outputs":{{"k_new":[5,2,1,256],"v_new":[5,2,1,256]}}}}"#)).unwrap();
        std::fs::write(tmp.0.join("dspark_draft.append.ctx.onnx"), b"stub").unwrap();

        struct StreamDec {
            calls: Arc<std::sync::atomic::AtomicUsize>,
            max_draft_pos: Arc<std::sync::atomic::AtomicUsize>,
            saw_early_decode: Arc<AtomicBool>,
            early_decode_gate: Arc<(Mutex<bool>, Condvar)>,
            threshold_pos: usize,
        }
        impl LatentDecoder for StreamDec {
            fn decode_128(&self, lat: &[f32], out: &mut [f32]) -> Result<(), TtsError> {
                assert_eq!((lat.len(), out.len()), (DECODER_CHUNK_FRAMES * LATENT_DIM, DECODER_SPEC_FLOATS));
                let c = self.calls.fetch_add(1, Ordering::SeqCst);
                if c == 0 {
                    if self.max_draft_pos.load(Ordering::SeqCst) < self.threshold_pos {
                        self.saw_early_decode.store(true, Ordering::SeqCst);
                    }
                    let (mu, cv) = &*self.early_decode_gate;
                    *mu.lock().unwrap() = true;
                    cv.notify_all();
                }
                out.fill(0.0);
                let plane = ACE_STFT_STEPS * ACE_STFT_BINS;
                for t in 0..ACE_STFT_STEPS { (out[t * ACE_STFT_BINS], out[2 * plane + t * ACE_STFT_BINS]) = (409.6, -409.6); }
                Ok(())
            }
        }

        struct DsSg {
            id: String,
            health: Arc<AccelBackendHealth>,
            info: AccelInfo,
            max_draft_pos: Arc<std::sync::atomic::AtomicUsize>,
            early_decode_gate: Option<Arc<(Mutex<bool>, Condvar)>>,
            threshold_pos: usize,
        }
        impl CompiledSubgraph for DsSg {
            fn subgraph_id(&self) -> &str { &self.id }
            fn backend_name(&self) -> &str { "mock" }
            fn info(&self) -> &AccelInfo { &self.info }
            fn health(&self) -> &Arc<AccelBackendHealth> { &self.health }
            fn run_raw(&self, _: &[TensorIn<'_>], outs: &mut [TensorOut<'_>], params: &AccelRunParams) -> Result<(), String> {
                if self.id == "dspark_draft" && !outs.is_empty() {
                    let pos = (params.seq_pos & 0x00FF_FFFF) as usize;
                    // On Window 4 LM start, wait briefly for the concurrently spawned Window 3 GPU decode
                    // to prove Window 3 was dispatched to Vulkan BEFORE Window 4 LM even ran.
                    if pos >= self.threshold_pos {
                        if let Some(gate) = &self.early_decode_gate {
                            let (mu, cv) = &**gate;
                            let deadline = std::time::Instant::now() + Duration::from_secs(5);
                            let mut g = mu.lock().unwrap();
                            while !*g {
                                let Some(rem) = deadline.checked_duration_since(std::time::Instant::now()) else {
                                    break;
                                };
                                let (ng, _) = cv.wait_timeout(g, rem).unwrap();
                                g = ng;
                            }
                        }
                    }
                    self.max_draft_pos.fetch_max(pos, Ordering::SeqCst);
                }
                for o in outs {
                    o.data.fill(0.0);
                    match o.name.to_str().unwrap_or("") {
                        "y" if self.id == "head_raw" => {
                            let rows = o.data.len() / LM_VOCAB;
                            for r in 0..rows { o.data[r * LM_VOCAB + 2] = 10.0; }
                        }
                        "y" if self.id == "tail" => o.data.fill(0.1),
                        _ => {}
                    }
                }
                Ok(())
            }
        }
        struct DsBe {
            health: Arc<AccelBackendHealth>,
            max_draft_pos: Arc<std::sync::atomic::AtomicUsize>,
            early_decode_gate: Option<Arc<(Mutex<bool>, Condvar)>>,
            threshold_pos: usize,
        }
        impl AccelBackend for DsBe {
            fn backend_id(&self) -> &str { "qnn" }
            fn target(&self) -> AccelTarget { AccelTarget::from_tag("qnn:v79").unwrap() }
            fn health(&self) -> &Arc<AccelBackendHealth> { &self.health }
            fn open_subgraph(&self, id: &str, _: &Path, _: [u8; 16], _: PerfHint) -> Result<Arc<dyn CompiledSubgraph>, TtsError> {
                let info = AccelInfo { abi_version: 3, max_batch: 1, flags: 0, backend_id: "qnn".into(), target_tag: "qnn:v79".into(), backend_name: "mock".into() };
                Ok(Arc::new(DsSg {
                    id: id.to_string(),
                    health: self.health.clone(),
                    info,
                    max_draft_pos: self.max_draft_pos.clone(),
                    early_decode_gate: self.early_decode_gate.clone(),
                    threshold_pos: self.threshold_pos,
                }))
            }
        }

        // 7.2s -> 180 frames (> 72 window). Window 3 finalizes 136 frames >= 128 -> GPU decode #1
        // starts BEFORE Window 4 LM runs (prefix_len + 152).
        let req = MusicRequest {
            prompt: SongPrompt { caption: "intra song stream".into(), lyrics: "".into(), duration_secs: 7.2, bpm: Some(90), keyscale: Some("C minor".into()), timesignature: Some("4/4".into()), language: None },
            seed: 13, sample_params: SampleParams { temperature: 0.0, rep_penalty: 1.0, ..Default::default() },
            dit_steps: None, dit_cache: None, loop_depth: None, initial_reference_latents: None,
        };
        let prefix_len = prepare_song(&req.prompt, assets.tokenizer(), assets.special_tokens(), &cfg, cap).unwrap().lm_prefix_ids.len();
        let threshold_pos = prefix_len + 152;

        let max_draft_stream = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let saw_early_decode = Arc::new(AtomicBool::new(false));
        let early_decode_gate = Arc::new((Mutex::new(false), Condvar::new()));
        let stream_pipe = AceMusicPipeline::with_backend_and_decoder(
            assets.clone(), tmp.0.clone(), cfg.clone(),
            Arc::new(DsBe {
                health: Arc::new(AccelBackendHealth::new()),
                max_draft_pos: max_draft_stream.clone(),
                early_decode_gate: Some(early_decode_gate.clone()),
                threshold_pos,
            }),
            Arc::new(StreamDec {
                calls: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
                max_draft_pos: max_draft_stream,
                saw_early_decode: saw_early_decode.clone(),
                early_decode_gate,
                threshold_pos,
            }),
        );
        let mut stream_pcm = Vec::new();
        let stream_info = stream_pipe.generate_streaming(
            &req,
            &CancelToken::new(),
            &mut |_| {},
            &mut |c| stream_pcm.extend_from_slice(c),
        ).unwrap();
        assert_eq!(stream_info.frames, 180);
        assert_eq!(stream_pcm.len(), 180 * ACE_SAMPLES_PER_LATENT * ACE_CHANNELS);
        assert!(saw_early_decode.load(Ordering::SeqCst), "expected Window 3 GPU decode BEFORE Window 4 LM ran");

        // Compare bit-for-bit against monolithic path (dual_residency_enabled = false).
        let mono_pipe = AceMusicPipeline::with_backend_and_decoder(
            assets, tmp.0.clone(), cfg,
            Arc::new(DsBe {
                health: Arc::new(AccelBackendHealth::new()),
                max_draft_pos: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
                early_decode_gate: None,
                threshold_pos,
            }),
            Arc::new(MockDec(Arc::new(std::sync::atomic::AtomicUsize::new(0)))),
        );
        mono_pipe.resident.lock().unwrap().dual_residency_enabled = false;
        let mono = mono_pipe.generate_song(&req, &CancelToken::new(), &mut |_| {}).unwrap();
        assert_eq!(stream_info.music_tokens, mono.music_tokens);
        assert_eq!(stream_info.latents, mono.latents);
        assert_eq!(stream_pcm, mono.pcm_stereo);
    }

    #[test]
    fn ace_v3_dual_text_short_dit_routes_by_effective_text_budget() {
        let tmp = crate::TempTestDir::new("pipe_v3_dual_txt");
        let (cap, frames, pmax, lmax, budget, fp) = (640, 72, 260, 260, 400, [0x66; 16]);
        let (short_tb, short_seq) = (260usize, 260 + 2 + frames);
        let assets = Arc::new(crate::assets::tests::open_synth_assets(&tmp.0.join("m.qtts"), cap, frames, pmax, lmax, budget, fp));
        let cfg = AceConfig {
            target: "v79".into(), capacity: cap, frames, prefill: 16, prompt_len: pmax, lyrics_len: lmax,
            dit_seq: budget + 2 + frames, include_decoder: false, loop_depth: 1, dit_steps: 2, dit_cache: 0,
            tokens: frames, varlen: true, prompt_max: pmax, lyrics_max: lmax, text_budget: budget,
            dit_masked: true, front_split: true, flat_layout: true, model_fp: Some(fp), dspark: None,
            short_dit: Some(crate::config::ShortDitMeta { frames, dit_seq: short_seq, text_budget: Some(short_tb) }),
        };
        write_audits(&tmp.0, &cfg);
        // Only write dit0..2_s72 and tail_s72 (NO front_cond_s72 / front_step_s72) to verify shared front reuse!
        for id in ["dit0", "dit1", "dit2"] {
            std::fs::write(
                tmp.0.join(format!("{id}_s{frames}.audit.json")),
                format!(r#"{{"source_sha256":"{ZERO_SHA}","inputs":{{"x":[{short_seq},{DIT_HIDDEN_DIM}],"valid_mask":[{short_seq},1]}},"outputs":{{"y":[{short_seq},{DIT_HIDDEN_DIM}]}}}}"#),
            ).unwrap();
        }
        std::fs::write(
            tmp.0.join(format!("tail_s{frames}.audit.json")),
            format!(r#"{{"source_sha256":"{ZERO_SHA}","inputs":{{"x":[{short_seq},{DIT_HIDDEN_DIM}],"valid_mask":[{short_seq},1]}},"outputs":{{"y":[{frames},{LATENT_DIM}]}}}}"#),
        ).unwrap();

        let opened = Arc::new(Mutex::new(Vec::new()));
        let pipe = AceMusicPipeline::with_backend_and_decoder(
            assets, tmp.0.clone(), cfg,
            Arc::new(MockBe { health: Arc::new(AccelBackendHealth::new()), opened: opened.clone() }),
            Arc::new(MockDec(Arc::new(std::sync::atomic::AtomicUsize::new(0)))),
        );

        // Multi-window 5.5s (137 > 72 frames) with SHORT text (<= 260) -> dit0_s72..tail_s72 + primary front_cond/front_step!
        let short_req = MusicRequest {
            prompt: SongPrompt { caption: "short text".into(), lyrics: "".into(), duration_secs: 5.5, bpm: Some(90), keyscale: Some("C minor".into()), timesignature: Some("4/4".into()), language: None },
            seed: 1, sample_params: SampleParams { temperature: 0.0, ..Default::default() },
            dit_steps: None, dit_cache: None, loop_depth: None, initial_reference_latents: None,
        };
        let short_prep = prepare_song(&short_req.prompt, pipe.assets.tokenizer(), pipe.assets.special_tokens(), pipe.config(), 640).unwrap();
        assert!(short_prep.prompt_ids.len() + short_prep.lyrics_ids.len() <= short_tb);
        let short_song = pipe.generate_song(&short_req, &CancelToken::new(), &mut |_| {}).unwrap();
        assert_eq!(short_song.frames, 137);
        {
            let o = opened.lock().unwrap();
            assert!(o.iter().any(|s| s == "front_cond") && o.iter().any(|s| s == "front_step"));
            assert!(!o.iter().any(|s| s.starts_with("front_cond_s") || s.starts_with("front_step_s")));
            assert!(o.iter().any(|s| s == &format!("dit0_s{frames}")) && o.iter().any(|s| s == &format!("tail_s{frames}")));
            assert!(!o.iter().any(|s| s == "dit0" || s == "tail"));
        }

        // Long text (> 260 tokens) -> primary dit0..tail (dit_seq = 400 + 2 + 72 = 474).
        opened.lock().unwrap().clear();
        let long_req = MusicRequest {
            prompt: SongPrompt {
                caption: "warm acoustic ambient piano ".repeat(2),
                lyrics: "a".repeat(80),
                duration_secs: 5.5,
                bpm: Some(90), keyscale: Some("C minor".into()), timesignature: Some("4/4".into()), language: None,
            },
            seed: 2, sample_params: SampleParams { temperature: 0.0, ..Default::default() },
            dit_steps: None, dit_cache: None, loop_depth: None, initial_reference_latents: None,
        };
        let long_prep = prepare_song(&long_req.prompt, pipe.assets.tokenizer(), pipe.assets.special_tokens(), pipe.config(), 640).unwrap();
        assert!(long_prep.prompt_ids.len() + long_prep.lyrics_ids.len() > short_tb);
        let long_song = pipe.generate_song(&long_req, &CancelToken::new(), &mut |_| {}).unwrap();
        assert_eq!(long_song.frames, 137);
        {
            let o = opened.lock().unwrap();
            assert!(o.iter().any(|s| s == "dit0" || s == "tail"));
            assert!(!o.iter().any(|s| s == &format!("dit0_s{frames}") || s == &format!("tail_s{frames}")));
        }
    }

    fn write_dspark_test_audits(dir: &Path, cfg: &AceConfig) {
        use crate::dspark::{DSPARK_GDN_ROWS_PER_SHARD, DSPARK_TRACE_ROWS_PER_SHARD};
        use crate::dspark_flash::DSPARK_TAP_TOTAL_DIM;
        let (cap, cw, dcw) = (cfg.capacity, cfg.ctrl_width().unwrap(), cfg.dspark_ctrl_width().unwrap());
        let (gr, tr) = (DSPARK_GDN_ROWS_PER_SHARD, DSPARK_TRACE_ROWS_PER_SHARD);
        for i in 0..6 {
            let id = format!("music{i}");
            let tap = if matches!(i, 0 | 1 | 4 | 5) { format!(r#","tap_out":[8,{LM_WIDTH}]"#) } else { String::new() };
            let audit = format!(
                r#"{{"source_sha256":"{ZERO_SHA}","inputs":{{"hidden_in":[1,{LM_WIDTH}],"ctrl_in":[1,{cw}],"gdn_in":[{gr},128],"k_in":[2,{cap},256],"v_in":[2,{cap},256]}},"outputs":{{"hidden_out":[1,{LM_WIDTH}],"gdn_out":[{gr},128],"k_new":[2,1,256],"v_new":[2,1,256]}},"v8_inputs":{{"hidden_in":[8,{LM_WIDTH}],"ctrl_in":[8,{cw}],"gdn_in":[{gr},128],"k_in":[2,{cap},256],"v_in":[2,{cap},256]}},"v8_outputs":{{"hidden_out":[8,{LM_WIDTH}],"gdn_out":[{gr},128],"k_new":[2,8,256],"v_new":[2,8,256]{tap},"gdn_trace":[{tr},128]}}}}"#
            );
            std::fs::write(dir.join(format!("{id}.audit.json")), audit).unwrap();
            std::fs::write(dir.join(format!("{id}.v8.ctx.onnx")), b"stub").unwrap();
        }
        std::fs::write(dir.join("write.audit.json"), format!(r#"{{"source_sha256":"{ZERO_SHA}","inputs":{{"x":[1,{LM_WIDTH}]}},"outputs":{{"y":[1,{LM_WIDTH}]}}}}"#)).unwrap();
        std::fs::write(dir.join("head_raw.audit.json"), format!(r#"{{"source_sha256":"{ZERO_SHA}","inputs":{{"x":[1,{LM_WIDTH}]}},"outputs":{{"y":[1,{LM_VOCAB}]}},"v8_inputs":{{"x":[8,{LM_WIDTH}]}},"v8_outputs":{{"y":[8,{LM_VOCAB}]}}}}"#)).unwrap();
        std::fs::write(dir.join("head_raw.v8.ctx.onnx"), b"stub").unwrap();
        std::fs::write(dir.join("dspark_draft.audit.json"), format!(r#"{{"source_sha256":"{ZERO_SHA}","inputs":{{"hidden_in":[8,{LM_WIDTH}],"ctrl_in":[8,{dcw}],"k_in":[5,2,{cap},256],"v_in":[5,2,{cap},256]}},"outputs":{{"hidden_out":[8,{LM_WIDTH}]}},"append_inputs":{{"taps_in":[1,{DSPARK_TAP_TOTAL_DIM}],"rope_in":[1,256]}},"append_outputs":{{"k_new":[5,2,1,256],"v_new":[5,2,1,256]}}}}"#)).unwrap();
        std::fs::write(dir.join("dspark_draft.append.ctx.onnx"), b"stub").unwrap();
    }

    fn make_markov_blob() -> Vec<u8> {
        let mut mk_bytes = Vec::with_capacity(16 + 4 * LM_VOCAB);
        mk_bytes.extend_from_slice(crate::dspark::MARKOV_MAGIC);
        mk_bytes.extend_from_slice(&(LM_VOCAB as u32).to_le_bytes());
        mk_bytes.extend_from_slice(&1u32.to_le_bytes());
        mk_bytes.resize(16 + 4 * LM_VOCAB, 0);
        mk_bytes
    }

    #[test]
    fn ace_loaded_model_park_npu_releases_live_graph_handles_across_owners() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct LiveSg { id: String, health: Arc<AccelBackendHealth>, info: AccelInfo, live: Arc<AtomicUsize> }
        impl Drop for LiveSg {
            fn drop(&mut self) { self.live.fetch_sub(1, Ordering::SeqCst); }
        }
        impl CompiledSubgraph for LiveSg {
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
        struct LiveBe { health: Arc<AccelBackendHealth>, live: Arc<AtomicUsize> }
        impl AccelBackend for LiveBe {
            fn backend_id(&self) -> &str { "qnn" }
            fn target(&self) -> AccelTarget { AccelTarget::from_tag("qnn:v79").unwrap() }
            fn health(&self) -> &Arc<AccelBackendHealth> { &self.health }
            fn open_subgraph(&self, id: &str, _: &Path, _: [u8; 16], _: PerfHint) -> Result<Arc<dyn CompiledSubgraph>, TtsError> {
                self.live.fetch_add(1, Ordering::SeqCst);
                let info = AccelInfo { abi_version: 3, max_batch: 1, flags: 0, backend_id: "qnn".into(), target_tag: "qnn:v79".into(), backend_name: "mock".into() };
                Ok(Arc::new(LiveSg { id: id.to_string(), health: self.health.clone(), info, live: self.live.clone() }))
            }
        }

        let tmp = crate::TempTestDir::new("pipe_park_owners");
        let (cap, frames, pmax, lmax, budget, fp) = (640, 72, 128, 128, 250, [0x42; 16]);
        let assets = Arc::new(crate::assets::tests::open_synth_assets(&tmp.0.join("m.qtts"), cap, frames, pmax, lmax, budget, fp));
        let cfg = AceConfig {
            target: "v79".into(), capacity: cap, frames, prefill: 16, prompt_len: pmax, lyrics_len: lmax,
            dit_seq: budget + 2 + frames, include_decoder: false, loop_depth: 1, dit_steps: 2, dit_cache: 0,
            tokens: frames, varlen: true, prompt_max: pmax, lyrics_max: lmax, text_budget: budget,
            dit_masked: true, front_split: true, flat_layout: true, model_fp: Some(fp), dspark: None, short_dit: None,
        };
        write_audits(&tmp.0, &cfg);
        let live_a = Arc::new(AtomicUsize::new(0));
        let live_b = Arc::new(AtomicUsize::new(0));
        let dec = Arc::new(MockDec(Arc::new(AtomicUsize::new(0))));
        let owner_a = AceLoadedModel::new(Arc::new(AceMusicPipeline::with_backend_and_decoder(
            assets.clone(), tmp.0.clone(), cfg.clone(),
            Arc::new(LiveBe { health: Arc::new(AccelBackendHealth::new()), live: live_a.clone() }),
            dec.clone(),
        )), "a");
        let owner_b = AceLoadedModel::new(Arc::new(AceMusicPipeline::with_backend_and_decoder(
            assets, tmp.0.clone(), cfg,
            Arc::new(LiveBe { health: Arc::new(AccelBackendHealth::new()), live: live_b.clone() }),
            dec,
        )), "b");
        let req = MusicRequest {
            prompt: SongPrompt { caption: "park test".into(), lyrics: "".into(), duration_secs: 2.0, bpm: Some(90), keyscale: Some("C minor".into()), timesignature: Some("4/4".into()), language: None },
            seed: 1, sample_params: SampleParams { temperature: 0.0, ..Default::default() },
            dit_steps: None, dit_cache: None, loop_depth: None, initial_reference_latents: None,
        };
        // A -> park -> B -> park -> A
        owner_a.pipeline().generate_streaming(&req, &CancelToken::new(), &mut |_| {}, &mut |_| {}).unwrap();
        assert!(live_a.load(Ordering::SeqCst) > 0);
        owner_a.park_npu().unwrap();
        assert_eq!(owner_a.residency(), ResidencyState::Parked);
        assert_eq!(live_a.load(Ordering::SeqCst), 0);

        owner_b.pipeline().generate_streaming(&req, &CancelToken::new(), &mut |_| {}, &mut |_| {}).unwrap();
        assert!(live_b.load(Ordering::SeqCst) > 0);
        owner_b.park_npu().unwrap();
        assert_eq!(live_b.load(Ordering::SeqCst), 0);

        owner_a.activate_npu().unwrap();
        owner_a.pipeline().generate_streaming(&req, &CancelToken::new(), &mut |_| {}, &mut |_| {}).unwrap();
        assert!(live_a.load(Ordering::SeqCst) > 0);
        owner_a.park_npu().unwrap();
        assert_eq!(live_a.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn ephemeral_text_cache_miss_parks_resident_on_single_and_tight_dual_capacity() {
        use std::collections::HashSet;

        struct CapSg { id: String, health: Arc<AccelBackendHealth>, info: AccelInfo, active_groups: Arc<Mutex<HashSet<String>>>, group: String }
        impl Drop for CapSg {
            fn drop(&mut self) { self.active_groups.lock().unwrap().remove(&self.group); }
        }
        impl CompiledSubgraph for CapSg {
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
        fn group_of(id: &str) -> &'static str {
            if id.starts_with("lyrics") { "lyrics" }
            else if id.starts_with("prompt") { "prompt" }
            else if id.starts_with("music") || id == "write" || id == "head" { "lm" }
            else { "flow" }
        }
        struct CapBe { health: Arc<AccelBackendHealth>, active_groups: Arc<Mutex<HashSet<String>>>, max_groups: usize }
        impl AccelBackend for CapBe {
            fn backend_id(&self) -> &str { "qnn" }
            fn target(&self) -> AccelTarget { AccelTarget::from_tag("qnn:v79").unwrap() }
            fn health(&self) -> &Arc<AccelBackendHealth> { &self.health }
            fn open_subgraph(&self, id: &str, _: &Path, _: [u8; 16], _: PerfHint) -> Result<Arc<dyn CompiledSubgraph>, TtsError> {
                let grp = group_of(id).to_string();
                let mut set = self.active_groups.lock().unwrap();
                if !set.contains(&grp) && set.len() >= self.max_groups {
                    return Err(TtsError::Internal(format!("capacity exceeded ({}) opening {grp}", self.max_groups)));
                }
                set.insert(grp.clone());
                let info = AccelInfo { abi_version: 3, max_batch: 1, flags: 0, backend_id: "qnn".into(), target_tag: "qnn:v79".into(), backend_name: "mock".into() };
                Ok(Arc::new(CapSg { id: id.to_string(), health: self.health.clone(), info, active_groups: self.active_groups.clone(), group: grp }))
            }
        }

        let tmp = crate::TempTestDir::new("pipe_text_cap");
        let (cap, frames, pmax, lmax, budget, fp) = (640, 72, 128, 128, 250, [0x42; 16]);
        let assets = Arc::new(crate::assets::tests::open_synth_assets(&tmp.0.join("m.qtts"), cap, frames, pmax, lmax, budget, fp));
        let cfg = AceConfig {
            target: "v79".into(), capacity: cap, frames, prefill: 16, prompt_len: pmax, lyrics_len: lmax,
            dit_seq: budget + 2 + frames, include_decoder: false, loop_depth: 1, dit_steps: 2, dit_cache: 0,
            tokens: frames, varlen: true, prompt_max: pmax, lyrics_max: lmax, text_budget: budget,
            dit_masked: true, front_split: true, flat_layout: true, model_fp: Some(fp), dspark: None, short_dit: None,
        };
        write_audits(&tmp.0, &cfg);
        let mk_req = |c: &str| MusicRequest {
            prompt: SongPrompt { caption: c.into(), lyrics: "".into(), duration_secs: 2.0, bpm: Some(90), keyscale: Some("C minor".into()), timesignature: Some("4/4".into()), language: None },
            seed: 1, sample_params: SampleParams { temperature: 0.0, ..Default::default() },
            dit_steps: None, dit_cache: None, loop_depth: None, initial_reference_latents: None,
        };

        // 1. Tight dual-group capacity (max_groups=2: LM+DiT fits, LM+DiT+text fails -> parks LM+DiT, KEEPS dual_residency_enabled=true).
        let dual_pipe = AceMusicPipeline::with_backend_and_decoder(
            assets.clone(), tmp.0.clone(), cfg.clone(),
            Arc::new(CapBe { health: Arc::new(AccelBackendHealth::new()), active_groups: Arc::new(Mutex::new(HashSet::new())), max_groups: 2 }),
            Arc::new(MockDec(Arc::new(std::sync::atomic::AtomicUsize::new(0)))),
        );
        dual_pipe.generate_song(&mk_req("first station"), &CancelToken::new(), &mut |_| {}).unwrap();
        assert!(dual_pipe.resident.lock().unwrap().dual_residency_enabled);
        dual_pipe.generate_song(&mk_req("second station"), &CancelToken::new(), &mut |_| {}).unwrap();
        assert!(dual_pipe.resident.lock().unwrap().dual_residency_enabled);

        // 2. Single-group device (max_groups=1): falls back once, then proactively parks before text encoders on song 2.
        let single_pipe = AceMusicPipeline::with_backend_and_decoder(
            assets, tmp.0.clone(), cfg,
            Arc::new(CapBe { health: Arc::new(AccelBackendHealth::new()), active_groups: Arc::new(Mutex::new(HashSet::new())), max_groups: 1 }),
            Arc::new(MockDec(Arc::new(std::sync::atomic::AtomicUsize::new(0)))),
        );
        single_pipe.generate_song(&mk_req("first station"), &CancelToken::new(), &mut |_| {}).unwrap();
        assert!(!single_pipe.resident.lock().unwrap().dual_residency_enabled);
        single_pipe.generate_song(&mk_req("second station"), &CancelToken::new(), &mut |_| {}).unwrap();
        assert!(!single_pipe.resident.lock().unwrap().dual_residency_enabled);
    }

    #[test]
    fn resident_slot_evicts_failed_and_poisoned_handles_and_recovers() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct FlakySg { id: String, health: Arc<AccelBackendHealth>, info: AccelInfo, music0_runs: Arc<AtomicUsize>, fail_first: bool }
        impl CompiledSubgraph for FlakySg {
            fn subgraph_id(&self) -> &str { &self.id }
            fn backend_name(&self) -> &str { "mock" }
            fn info(&self) -> &AccelInfo { &self.info }
            fn health(&self) -> &Arc<AccelBackendHealth> { &self.health }
            fn run_raw(&self, _: &[TensorIn<'_>], outs: &mut [TensorOut<'_>], _: &AccelRunParams) -> Result<(), String> {
                if self.fail_first && self.id == "music0" && self.music0_runs.fetch_add(1, Ordering::SeqCst) == 0 {
                    return Err("transient NPU fault".into());
                }
                for o in outs {
                    o.data.fill(0.0);
                    if self.id == "head" { o.data[1] = 5.0; } else if self.id == "tail" { o.data.fill(0.1); }
                }
                Ok(())
            }
        }
        struct FlakyBe { health: Arc<AccelBackendHealth>, music0_opens: Arc<AtomicUsize>, music0_runs: Arc<AtomicUsize>, fail_first: bool }
        impl AccelBackend for FlakyBe {
            fn backend_id(&self) -> &str { "qnn" }
            fn target(&self) -> AccelTarget { AccelTarget::from_tag("qnn:v79").unwrap() }
            fn health(&self) -> &Arc<AccelBackendHealth> { &self.health }
            fn open_subgraph(&self, id: &str, _: &Path, _: [u8; 16], _: PerfHint) -> Result<Arc<dyn CompiledSubgraph>, TtsError> {
                if id == "music0" { self.music0_opens.fetch_add(1, Ordering::SeqCst); }
                let info = AccelInfo { abi_version: 3, max_batch: 1, flags: 0, backend_id: "qnn".into(), target_tag: "qnn:v79".into(), backend_name: "mock".into() };
                Ok(Arc::new(FlakySg { id: id.to_string(), health: self.health.clone(), info, music0_runs: self.music0_runs.clone(), fail_first: self.fail_first }))
            }
        }

        let tmp = crate::TempTestDir::new("pipe_evict_poison");
        let (cap, frames, pmax, lmax, budget, fp) = (640, 72, 128, 128, 250, [0x42; 16]);
        let assets = Arc::new(crate::assets::tests::open_synth_assets(&tmp.0.join("m.qtts"), cap, frames, pmax, lmax, budget, fp));
        let cfg = AceConfig {
            target: "v79".into(), capacity: cap, frames, prefill: 16, prompt_len: pmax, lyrics_len: lmax,
            dit_seq: budget + 2 + frames, include_decoder: false, loop_depth: 1, dit_steps: 2, dit_cache: 0,
            tokens: frames, varlen: true, prompt_max: pmax, lyrics_max: lmax, text_budget: budget,
            dit_masked: true, front_split: true, flat_layout: true, model_fp: Some(fp), dspark: None, short_dit: None,
        };
        write_audits(&tmp.0, &cfg);
        let req = MusicRequest {
            prompt: SongPrompt { caption: "retry recover".into(), lyrics: "".into(), duration_secs: 2.0, bpm: Some(90), keyscale: Some("C minor".into()), timesignature: Some("4/4".into()), language: None },
            seed: 1, sample_params: SampleParams { temperature: 0.0, ..Default::default() },
            dit_steps: None, dit_cache: None, loop_depth: None, initial_reference_latents: None,
        };

        // 1. Verify ResidentNpuGroups::matches rejects an explicitly poisoned Flash handle and reopens fresh.
        let opens = Arc::new(AtomicUsize::new(0));
        let pipe = AceMusicPipeline::with_backend_and_decoder(
            assets.clone(), tmp.0.clone(), cfg.clone(),
            Arc::new(FlakyBe { health: Arc::new(AccelBackendHealth::new()), music0_opens: opens.clone(), music0_runs: Arc::new(AtomicUsize::new(0)), fail_first: false }),
            Arc::new(MockDec(Arc::new(AtomicUsize::new(0)))),
        );
        let poisoned_h = Arc::new(AccelBackendHealth::new());
        poisoned_h.poison();
        let exp = ExpectedRecurrent { capacity: cap, hidden: LM_WIDTH, ctrl_w: cfg.ctrl_width().unwrap(), prefill: cfg.prefill };
        let poisoned_flash = Flash::from_backend(
            Arc::new(FlakyBe { health: poisoned_h, music0_opens: Arc::new(AtomicUsize::new(0)), music0_runs: Arc::new(AtomicUsize::new(0)), fail_first: false }),
            &tmp.0, music::shard_ids(), perf_hint_from_env(), Some(exp), cfg.flat_layout, cfg.model_fp, Some((assets.model_fp(), assets.dims_tuple())),
        ).unwrap();
        poisoned_flash.activate_npu().unwrap();
        assert!(!poisoned_flash.is_healthy());
        pipe.resident.lock().unwrap().lm = Some((music::shard_ids().iter().map(|s| s.to_string()).collect(), Arc::new(poisoned_flash)));
        assert!(!pipe.is_healthy());
        assert!(!ResidentNpuGroups::matches(&pipe.resident.lock().unwrap().lm, music::shard_ids()));
        pipe.generate_song(&req, &CancelToken::new(), &mut |_| {}).unwrap();
        assert_eq!(opens.load(Ordering::SeqCst), 1);
        assert!(pipe.is_healthy());

        // 2. Transient run error evicts failed resident slot immediately; retry opens a fresh healthy handle and succeeds.
        let runs = Arc::new(AtomicUsize::new(0));
        let t_opens = Arc::new(AtomicUsize::new(0));
        let (runs_f, opens_f) = (runs.clone(), t_opens.clone());
        let t_pipe = AceMusicPipeline::with_backend_factory_and_decoder(
            assets,
            tmp.0.clone(),
            cfg,
            Arc::new(move || {
                Arc::new(FlakyBe {
                    health: Arc::new(AccelBackendHealth::new()),
                    music0_opens: opens_f.clone(),
                    music0_runs: runs_f.clone(),
                    fail_first: true,
                })
            }),
            Arc::new(MockDec(Arc::new(AtomicUsize::new(0)))),
        );
        assert!(t_pipe.generate_song(&req, &CancelToken::new(), &mut |_| {}).is_err());
        assert!(t_pipe.resident.lock().unwrap().lm.is_none(), "failed resident LM slot must be evicted");
        assert_eq!(t_opens.load(Ordering::SeqCst), 1);
        assert!(t_pipe.is_healthy());
        let retry_song = t_pipe.generate_song(&req, &CancelToken::new(), &mut |_| {}).unwrap();
        assert!(!retry_song.pcm_stereo.is_empty());
        assert_eq!(t_opens.load(Ordering::SeqCst), 2);
        assert!(t_pipe.is_healthy());
    }

    #[test]
    fn intra_song_step_until_on_step_drains_pcm_before_window_lm_finishes() {
        use std::sync::atomic::{AtomicBool, Ordering};

        let tmp = crate::TempTestDir::new("pipe_lm_onstep");
        let (cap, frames, pmax, lmax, budget, fp) = (640, 72, 128, 128, 250, [0x71; 16]);
        let assets = Arc::new(crate::assets::tests::open_synth_assets_with_markov(
            &tmp.0.join("m.qtts"), cap, frames, pmax, lmax, budget, fp, Some(&make_markov_blob()),
        ));
        let cfg = AceConfig {
            target: "v79".into(), capacity: cap, frames, prefill: 16, prompt_len: pmax, lyrics_len: lmax,
            dit_seq: budget + 2 + frames, include_decoder: false, loop_depth: 1, dit_steps: 2, dit_cache: 0,
            tokens: frames, varlen: true, prompt_max: pmax, lyrics_max: lmax, text_budget: budget,
            dit_masked: true, front_split: true, flat_layout: true, model_fp: Some(fp),
            dspark: Some(crate::config::DsparkMeta { block_size: 8, verify_n: 8, layers: 5, kv_heads: 2, head_dim: 256, width: DIT_HIDDEN_DIM, append_seq: Some(1), markov_asset: None }),
            short_dit: None,
        };
        write_audits(&tmp.0, &cfg);
        write_dspark_test_audits(&tmp.0, &cfg);

        struct WaitSg { id: String, health: Arc<AccelBackendHealth>, info: AccelInfo, gate: Arc<(Mutex<bool>, Condvar)>, threshold_pos: usize, hit_last_pos: Arc<AtomicBool> }
        impl CompiledSubgraph for WaitSg {
            fn subgraph_id(&self) -> &str { &self.id }
            fn backend_name(&self) -> &str { "mock" }
            fn info(&self) -> &AccelInfo { &self.info }
            fn health(&self) -> &Arc<AccelBackendHealth> { &self.health }
            fn run_raw(&self, _: &[TensorIn<'_>], outs: &mut [TensorOut<'_>], params: &AccelRunParams) -> Result<(), String> {
                if self.id == "dspark_draft" && !outs.is_empty() {
                    let pos = (params.seq_pos & 0x00FF_FFFF) as usize;
                    if pos >= self.threshold_pos {
                        let (mu, cv) = &*self.gate;
                        let deadline = std::time::Instant::now() + Duration::from_secs(5);
                        let mut g = mu.lock().unwrap();
                        while !*g {
                            let Some(rem) = deadline.checked_duration_since(std::time::Instant::now()) else { break; };
                            g = cv.wait_timeout(g, rem).unwrap().0;
                        }
                        if pos >= self.threshold_pos && pos < self.threshold_pos + 16 {
                            // Give StereoIstft time to finish and enqueue Chunk #1 into pcm_rx
                            // while step_until is still executing this DSpark round so on_step()
                            // drains and delivers it before pos reaches threshold_pos + 16.
                            std::thread::sleep(Duration::from_millis(150));
                        }
                        if pos >= self.threshold_pos + 16 {
                            self.hit_last_pos.store(true, Ordering::SeqCst);
                        }
                    }
                }
                for o in outs {
                    o.data.fill(0.0);
                    match o.name.to_str().unwrap_or("") {
                        "y" if self.id == "head_raw" => { for r in 0..(o.data.len() / LM_VOCAB) { o.data[r * LM_VOCAB + 2] = 10.0; } }
                        "y" if self.id == "tail" => o.data.fill(0.1),
                        _ => {}
                    }
                }
                Ok(())
            }
        }
        struct WaitBe { health: Arc<AccelBackendHealth>, gate: Arc<(Mutex<bool>, Condvar)>, threshold_pos: usize, hit_last_pos: Arc<AtomicBool> }
        impl AccelBackend for WaitBe {
            fn backend_id(&self) -> &str { "qnn" }
            fn target(&self) -> AccelTarget { AccelTarget::from_tag("qnn:v79").unwrap() }
            fn health(&self) -> &Arc<AccelBackendHealth> { &self.health }
            fn open_subgraph(&self, id: &str, _: &Path, _: [u8; 16], _: PerfHint) -> Result<Arc<dyn CompiledSubgraph>, TtsError> {
                let info = AccelInfo { abi_version: 3, max_batch: 1, flags: 0, backend_id: "qnn".into(), target_tag: "qnn:v79".into(), backend_name: "mock".into() };
                Ok(Arc::new(WaitSg { id: id.to_string(), health: self.health.clone(), info, gate: self.gate.clone(), threshold_pos: self.threshold_pos, hit_last_pos: self.hit_last_pos.clone() }))
            }
        }
        struct NotifyDec(Arc<(Mutex<bool>, Condvar)>);
        impl LatentDecoder for NotifyDec {
            fn decode_128(&self, _: &[f32], out: &mut [f32]) -> Result<(), TtsError> {
                out.fill(0.0);
                let plane = ACE_STFT_STEPS * ACE_STFT_BINS;
                for t in 0..ACE_STFT_STEPS { (out[t * ACE_STFT_BINS], out[2 * plane + t * ACE_STFT_BINS]) = (409.6, -409.6); }
                let (mu, cv) = &*self.0;
                *mu.lock().unwrap() = true;
                cv.notify_all();
                Ok(())
            }
        }

        let req = MusicRequest {
            prompt: SongPrompt { caption: "on step drain".into(), lyrics: "".into(), duration_secs: 7.2, bpm: Some(90), keyscale: Some("C minor".into()), timesignature: Some("4/4".into()), language: None },
            seed: 5, sample_params: SampleParams { temperature: 0.0, rep_penalty: 1.0, ..Default::default() },
            dit_steps: None, dit_cache: None, loop_depth: None, initial_reference_latents: None,
        };
        let prefix_len = prepare_song(&req.prompt, assets.tokenizer(), assets.special_tokens(), &cfg, cap).unwrap().lm_prefix_ids.len();
        let gate = Arc::new((Mutex::new(false), Condvar::new()));
        let hit_last_pos = Arc::new(AtomicBool::new(false));
        let pipe = AceMusicPipeline::with_backend_and_decoder(
            assets, tmp.0.clone(), cfg,
            Arc::new(WaitBe { health: Arc::new(AccelBackendHealth::new()), gate: gate.clone(), threshold_pos: prefix_len + 152, hit_last_pos: hit_last_pos.clone() }),
            Arc::new(NotifyDec(gate)),
        );
        let mut drained_before_window_end = false;
        let info = pipe.generate_streaming(&req, &CancelToken::new(), &mut |_| {}, &mut |_| {
            if !hit_last_pos.load(Ordering::SeqCst) {
                drained_before_window_end = true;
            }
        }).unwrap();
        assert_eq!(info.frames, 180);
        assert!(drained_before_window_end, "expected GPU PCM chunk to drain inside DsparkSession::step_until before last LM round");
    }

    #[test]
    fn intra_song_rolling_latent_matches_monolithic_and_caps_oversized_ref_on_early_eos() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct RollDsSg {
            id: String,
            health: Arc<AccelBackendHealth>,
            info: AccelInfo,
            eos_after_tokens: Option<usize>,
            prefix_len: usize,
            tail_calls: Arc<AtomicUsize>,
        }
        impl CompiledSubgraph for RollDsSg {
            fn subgraph_id(&self) -> &str { &self.id }
            fn backend_name(&self) -> &str { "mock" }
            fn info(&self) -> &AccelInfo { &self.info }
            fn health(&self) -> &Arc<AccelBackendHealth> { &self.health }
            fn run_raw(&self, _: &[TensorIn<'_>], outs: &mut [TensorOut<'_>], params: &AccelRunParams) -> Result<(), String> {
                if self.id == "tail" { self.tail_calls.fetch_add(1, Ordering::SeqCst); }
                let pos = (params.seq_pos & 0x00FF_FFFF) as usize;
                for o in outs {
                    o.data.fill(0.0);
                    match o.name.to_str().unwrap_or("") {
                        "hidden_out" if self.id == "music5" => {
                            if let Some(eos_at) = self.eos_after_tokens {
                                let rows = o.data.len() / LM_WIDTH;
                                for r in 0..rows {
                                    // Trigger EOS strictly via music5 hidden_out dot product with emb_eos (row 256, idx 0 = 2.0).
                                    let tok_idx = (pos + r).saturating_sub(self.prefix_len);
                                    if pos + r >= self.prefix_len && tok_idx >= eos_at {
                                        o.data[r * LM_WIDTH] = 50.0;
                                    }
                                }
                            }
                        }
                        "y" if self.id == "head_raw" => {
                            for r in 0..(o.data.len() / LM_VOCAB) { o.data[r * LM_VOCAB + 2] = 10.0; }
                        }
                        "y" if self.id == "tail" => o.data.fill(0.05),
                        _ => {}
                    }
                }
                Ok(())
            }
        }
        struct RollDsBe { health: Arc<AccelBackendHealth>, eos_after_tokens: Option<usize>, prefix_len: usize, tail_calls: Arc<AtomicUsize> }
        impl AccelBackend for RollDsBe {
            fn backend_id(&self) -> &str { "qnn" }
            fn target(&self) -> AccelTarget { AccelTarget::from_tag("qnn:v79").unwrap() }
            fn health(&self) -> &Arc<AccelBackendHealth> { &self.health }
            fn open_subgraph(&self, id: &str, _: &Path, _: [u8; 16], _: PerfHint) -> Result<Arc<dyn CompiledSubgraph>, TtsError> {
                let info = AccelInfo { abi_version: 3, max_batch: 1, flags: 0, backend_id: "qnn".into(), target_tag: "qnn:v79".into(), backend_name: "mock".into() };
                Ok(Arc::new(RollDsSg { id: id.to_string(), health: self.health.clone(), info, eos_after_tokens: self.eos_after_tokens, prefix_len: self.prefix_len, tail_calls: self.tail_calls.clone() }))
            }
        }

        let tmp = crate::TempTestDir::new("pipe_v3_roll256");
        let (cap, frames, pmax, lmax, budget, fp) = (1152, 256, 128, 128, 250, [0x88; 16]);
        let assets = Arc::new(crate::assets::tests::open_synth_assets_with_markov(
            &tmp.0.join("m.qtts"), cap, frames, pmax, lmax, budget, fp, Some(&make_markov_blob()),
        ));
        let cfg = AceConfig {
            target: "v79".into(), capacity: cap, frames, prefill: 16, prompt_len: pmax, lyrics_len: lmax,
            dit_seq: budget + 2 + frames, include_decoder: false, loop_depth: 1, dit_steps: 1, dit_cache: 0,
            tokens: frames, varlen: true, prompt_max: pmax, lyrics_max: lmax, text_budget: budget,
            dit_masked: true, front_split: true, flat_layout: true, model_fp: Some(fp),
            dspark: Some(crate::config::DsparkMeta { block_size: 8, verify_n: 8, layers: 5, kv_heads: 2, head_dim: 256, width: DIT_HIDDEN_DIM, append_seq: Some(1), markov_asset: None }),
            short_dit: None,
        };
        write_audits(&tmp.0, &cfg);
        write_dspark_test_audits(&tmp.0, &cfg);

        // 1. frames=256, ref=128, overlap=32, target=520 (20.8s): streaming == monolithic bit-for-bit.
        let mut ref_128 = vec![0.0f32; 128 * LATENT_DIM];
        for (i, v) in ref_128.iter_mut().enumerate() { *v = ((i % 13) as f32) * 0.01; }
        let req = MusicRequest {
            prompt: SongPrompt { caption: "rolling 256".into(), lyrics: "".into(), duration_secs: 20.8, bpm: Some(90), keyscale: Some("C minor".into()), timesignature: Some("4/4".into()), language: None },
            seed: 42, sample_params: SampleParams { temperature: 0.0, rep_penalty: 1.0, ..Default::default() },
            dit_steps: None, dit_cache: None, loop_depth: None, initial_reference_latents: Some(ref_128),
        };
        let prefix_len = prepare_song(&req.prompt, assets.tokenizer(), assets.special_tokens(), &cfg, cap).unwrap().lm_prefix_ids.len();

        let s_pipe = AceMusicPipeline::with_backend_and_decoder(
            assets.clone(), tmp.0.clone(), cfg.clone(),
            Arc::new(RollDsBe { health: Arc::new(AccelBackendHealth::new()), eos_after_tokens: None, prefix_len, tail_calls: Arc::new(AtomicUsize::new(0)) }),
            Arc::new(MockDec(Arc::new(AtomicUsize::new(0)))),
        );
        let m_pipe = AceMusicPipeline::with_backend_and_decoder(
            assets.clone(), tmp.0.clone(), cfg.clone(),
            Arc::new(RollDsBe { health: Arc::new(AccelBackendHealth::new()), eos_after_tokens: None, prefix_len, tail_calls: Arc::new(AtomicUsize::new(0)) }),
            Arc::new(MockDec(Arc::new(AtomicUsize::new(0)))),
        );
        m_pipe.resident.lock().unwrap().dual_residency_enabled = false;
        let s_song = s_pipe.generate_song(&req, &CancelToken::new(), &mut |_| {}).unwrap();
        let m_song = m_pipe.generate_song(&req, &CancelToken::new(), &mut |_| {}).unwrap();
        assert_eq!(s_song.frames, 520);
        assert_eq!(s_song.music_tokens, m_song.music_tokens);
        assert_eq!(s_song.latents, m_song.latents);
        assert_eq!(s_song.pcm_stereo, m_song.pcm_stereo);

        // 2. Oversized ref=255 (frames=256, overlap=32, target=520) parity:
        //    (a) without EOS: BOTH streaming and monolithic keep 255 frames and match bit-for-bit.
        let ref_255 = vec![0.02f32; 255 * LATENT_DIM];
        let full_ref_req = MusicRequest {
            prompt: SongPrompt { caption: "rolling 256".into(), lyrics: "".into(), duration_secs: 20.8, bpm: Some(90), keyscale: Some("C minor".into()), timesignature: Some("4/4".into()), language: None },
            seed: 42, sample_params: SampleParams { temperature: 0.0, rep_penalty: 1.0, ..Default::default() },
            dit_steps: None, dit_cache: None, loop_depth: None, initial_reference_latents: Some(ref_255.clone()),
        };
        let rs_pipe = AceMusicPipeline::with_backend_and_decoder(
            assets.clone(), tmp.0.clone(), cfg.clone(),
            Arc::new(RollDsBe { health: Arc::new(AccelBackendHealth::new()), eos_after_tokens: None, prefix_len, tail_calls: Arc::new(AtomicUsize::new(0)) }),
            Arc::new(MockDec(Arc::new(AtomicUsize::new(0)))),
        );
        let rm_pipe = AceMusicPipeline::with_backend_and_decoder(
            assets.clone(), tmp.0.clone(), cfg.clone(),
            Arc::new(RollDsBe { health: Arc::new(AccelBackendHealth::new()), eos_after_tokens: None, prefix_len, tail_calls: Arc::new(AtomicUsize::new(0)) }),
            Arc::new(MockDec(Arc::new(AtomicUsize::new(0)))),
        );
        rm_pipe.resident.lock().unwrap().dual_residency_enabled = false;
        let rs_song = rs_pipe.generate_song(&full_ref_req, &CancelToken::new(), &mut |_| {}).unwrap();
        let rm_song = rm_pipe.generate_song(&full_ref_req, &CancelToken::new(), &mut |_| {}).unwrap();
        let rs_skip = rs_song.frames - (rs_song.pcm_stereo.len() / (ACE_SAMPLES_PER_LATENT * ACE_CHANNELS));
        let rm_skip = rm_song.frames - (rm_song.pcm_stereo.len() / (ACE_SAMPLES_PER_LATENT * ACE_CHANNELS));
        assert_eq!((rs_skip, rm_skip), (255, 255));
        assert_eq!(rs_song.music_tokens, rm_song.music_tokens);
        assert_eq!(rs_song.latents, rm_song.latents);
        assert_eq!(rs_song.pcm_stereo, rm_song.pcm_stereo);

        //    (b) with early EOS at 260: BOTH streaming and monolithic cap skip to 130 and match bit-for-bit.
        let eos_req = MusicRequest {
            prompt: SongPrompt { caption: "rolling 256".into(), lyrics: "".into(), duration_secs: 20.8, bpm: Some(90), keyscale: Some("C minor".into()), timesignature: Some("4/4".into()), language: None },
            seed: 42, sample_params: SampleParams { temperature: 0.0, rep_penalty: 1.0, ..Default::default() },
            dit_steps: None, dit_cache: None, loop_depth: None, initial_reference_latents: Some(ref_255),
        };
        let eos_s_pipe = AceMusicPipeline::with_backend_and_decoder(
            assets.clone(), tmp.0.clone(), cfg.clone(),
            Arc::new(RollDsBe { health: Arc::new(AccelBackendHealth::new()), eos_after_tokens: Some(259), prefix_len, tail_calls: Arc::new(AtomicUsize::new(0)) }),
            Arc::new(MockDec(Arc::new(AtomicUsize::new(0)))),
        );
        let eos_m_pipe = AceMusicPipeline::with_backend_and_decoder(
            assets, tmp.0.clone(), cfg,
            Arc::new(RollDsBe { health: Arc::new(AccelBackendHealth::new()), eos_after_tokens: Some(259), prefix_len, tail_calls: Arc::new(AtomicUsize::new(0)) }),
            Arc::new(MockDec(Arc::new(AtomicUsize::new(0)))),
        );
        eos_m_pipe.resident.lock().unwrap().dual_residency_enabled = false;
        let eos_s = eos_s_pipe.generate_song(&eos_req, &CancelToken::new(), &mut |_| {}).unwrap();
        let eos_m = eos_m_pipe.generate_song(&eos_req, &CancelToken::new(), &mut |_| {}).unwrap();
        let s_skip = eos_s.frames - (eos_s.pcm_stereo.len() / (ACE_SAMPLES_PER_LATENT * ACE_CHANNELS));
        let m_skip = eos_m.frames - (eos_m.pcm_stereo.len() / (ACE_SAMPLES_PER_LATENT * ACE_CHANNELS));
        assert_eq!(eos_s.frames, 260);
        assert_eq!((s_skip, m_skip), (130, 130));
        assert_eq!(eos_s.music_tokens, eos_m.music_tokens);
        assert_eq!(eos_s.latents, eos_m.latents);
        assert_eq!(eos_s.pcm_stereo, eos_m.pcm_stereo);
    }

    #[test]
    fn intra_song_early_eos_at_boundary_and_mid_window_reconciles_nfe_progress() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct EosDsSg { id: String, health: Arc<AccelBackendHealth>, info: AccelInfo, eos_at: usize, prefix_len: usize, tail_calls: Arc<AtomicUsize> }
        impl CompiledSubgraph for EosDsSg {
            fn subgraph_id(&self) -> &str { &self.id }
            fn backend_name(&self) -> &str { "mock" }
            fn info(&self) -> &AccelInfo { &self.info }
            fn health(&self) -> &Arc<AccelBackendHealth> { &self.health }
            fn run_raw(&self, _: &[TensorIn<'_>], outs: &mut [TensorOut<'_>], params: &AccelRunParams) -> Result<(), String> {
                if self.id == "tail" { self.tail_calls.fetch_add(1, Ordering::SeqCst); }
                let pos = (params.seq_pos & 0x00FF_FFFF) as usize;
                for o in outs {
                    o.data.fill(0.0);
                    match o.name.to_str().unwrap_or("") {
                        "hidden_out" if self.id == "music5" => {
                            let rows = o.data.len() / LM_WIDTH;
                            for r in 0..rows {
                                let tok_idx = (pos + r).saturating_sub(self.prefix_len);
                                if pos + r >= self.prefix_len && tok_idx >= self.eos_at {
                                    o.data[r * LM_WIDTH] = 50.0;
                                }
                            }
                        }
                        "y" if self.id == "head_raw" => {
                            for r in 0..(o.data.len() / LM_VOCAB) { o.data[r * LM_VOCAB + 2] = 10.0; }
                        }
                        "y" if self.id == "tail" => o.data.fill(0.05),
                        _ => {}
                    }
                }
                Ok(())
            }
        }
        struct EosDsBe { health: Arc<AccelBackendHealth>, eos_at: usize, prefix_len: usize, tail_calls: Arc<AtomicUsize> }
        impl AccelBackend for EosDsBe {
            fn backend_id(&self) -> &str { "qnn" }
            fn target(&self) -> AccelTarget { AccelTarget::from_tag("qnn:v79").unwrap() }
            fn health(&self) -> &Arc<AccelBackendHealth> { &self.health }
            fn open_subgraph(&self, id: &str, _: &Path, _: [u8; 16], _: PerfHint) -> Result<Arc<dyn CompiledSubgraph>, TtsError> {
                let info = AccelInfo { abi_version: 3, max_batch: 1, flags: 0, backend_id: "qnn".into(), target_tag: "qnn:v79".into(), backend_name: "mock".into() };
                Ok(Arc::new(EosDsSg { id: id.to_string(), health: self.health.clone(), info, eos_at: self.eos_at, prefix_len: self.prefix_len, tail_calls: self.tail_calls.clone() }))
            }
        }

        let tmp = crate::TempTestDir::new("pipe_v3_eos_nfe");
        let (cap, frames, pmax, lmax, budget, fp) = (1152, 256, 128, 128, 250, [0x99; 16]);
        let assets = Arc::new(crate::assets::tests::open_synth_assets_with_markov(
            &tmp.0.join("m.qtts"), cap, frames, pmax, lmax, budget, fp, Some(&make_markov_blob()),
        ));
        let cfg = AceConfig {
            target: "v79".into(), capacity: cap, frames, prefill: 16, prompt_len: pmax, lyrics_len: lmax,
            dit_seq: budget + 2 + frames, include_decoder: false, loop_depth: 1, dit_steps: 1, dit_cache: 0,
            tokens: frames, varlen: true, prompt_max: pmax, lyrics_max: lmax, text_budget: budget,
            dit_masked: true, front_split: true, flat_layout: true, model_fp: Some(fp),
            dspark: Some(crate::config::DsparkMeta { block_size: 8, verify_n: 8, layers: 5, kv_heads: 2, head_dim: 256, width: DIT_HIDDEN_DIM, append_seq: Some(1), markov_asset: None }),
            short_dit: None,
        };
        write_audits(&tmp.0, &cfg);
        write_dspark_test_audits(&tmp.0, &cfg);

        let req = MusicRequest {
            prompt: SongPrompt { caption: "early eos nfe".into(), lyrics: "".into(), duration_secs: 30.0, bpm: Some(90), keyscale: Some("C minor".into()), timesignature: Some("4/4".into()), language: None },
            seed: 7, sample_params: SampleParams { temperature: 0.0, rep_penalty: 1.0, ..Default::default() },
            dit_steps: None, dit_cache: None, loop_depth: None, initial_reference_latents: None,
        };
        let prefix_len = prepare_song(&req.prompt, assets.tokenizer(), assets.special_tokens(), &cfg, cap).unwrap().lm_prefix_ids.len();

        // 1. EOS right at 256 tokens (exact window boundary, 0 new tokens for Window 2):
        //    Only 1 window (2 NFE tail calls for dit_steps=1 + RK2 midpoint), no extra DiT window!
        let tails_b = Arc::new(AtomicUsize::new(0));
        let pipe_b = AceMusicPipeline::with_backend_and_decoder(
            assets.clone(), tmp.0.clone(), cfg.clone(),
            Arc::new(EosDsBe { health: Arc::new(AccelBackendHealth::new()), eos_at: 255, prefix_len, tail_calls: tails_b.clone() }),
            Arc::new(MockDec(Arc::new(AtomicUsize::new(0)))),
        );
        let mut flow_b = Vec::new();
        let song_b = pipe_b.generate_song(&req, &CancelToken::new(), &mut |p| {
            if p.stage == MusicStage::RenderingFlow { flow_b.push((p.current, p.total)); }
        }).unwrap();
        assert_eq!(song_b.frames, 256);
        assert_eq!(tails_b.load(Ordering::SeqCst), 2, "must NOT run a redundant second DiT window at exact 256 boundary");
        let last_b = flow_b.last().copied().unwrap();
        assert_eq!(last_b, (2, 2));

        // 2. Early EOS at 300/750 -> 2 windows total, RenderingFlow reconciles to exact (4, 4).
        let tails_m = Arc::new(AtomicUsize::new(0));
        let pipe_m = AceMusicPipeline::with_backend_and_decoder(
            assets, tmp.0.clone(), cfg,
            Arc::new(EosDsBe { health: Arc::new(AccelBackendHealth::new()), eos_at: 299, prefix_len, tail_calls: tails_m.clone() }),
            Arc::new(MockDec(Arc::new(AtomicUsize::new(0)))),
        );
        let mut flow_m = Vec::new();
        let song_m = pipe_m.generate_song(&req, &CancelToken::new(), &mut |p| {
            if p.stage == MusicStage::RenderingFlow { flow_m.push((p.current, p.total)); }
        }).unwrap();
        assert_eq!(song_m.frames, 300);
        assert_eq!(tails_m.load(Ordering::SeqCst), 4);
        let last_m = flow_m.last().copied().unwrap();
        assert_eq!(last_m, (4, 4));
    }

    #[test]
    fn warmup_populates_text_cache_and_dual_resident_groups_and_honors_fallback_and_cancel() {
        use std::collections::{HashMap, HashSet};
        use std::sync::atomic::Ordering;

        let tmp = crate::TempTestDir::new("pipe_warmup");
        let (cap, frames, pmax, lmax, budget, fp) = (640, 72, 128, 128, 250, [0x44; 16]);
        let assets = Arc::new(crate::assets::tests::open_synth_assets(&tmp.0.join("m.qtts"), cap, frames, pmax, lmax, budget, fp));
        let cfg = AceConfig {
            target: "v79".into(), capacity: cap, frames, prefill: 16, prompt_len: pmax, lyrics_len: lmax,
            dit_seq: budget + 2 + frames, include_decoder: false, loop_depth: 1, dit_steps: 2, dit_cache: 0,
            tokens: frames, varlen: true, prompt_max: pmax, lyrics_max: lmax, text_budget: budget,
            dit_masked: true, front_split: true, flat_layout: true, model_fp: Some(fp), dspark: None, short_dit: None,
        };
        write_audits(&tmp.0, &cfg);

        struct TrackSg { id: String, health: Arc<AccelBackendHealth>, info: AccelInfo, active: Arc<Mutex<HashSet<String>>> }
        impl Drop for TrackSg { fn drop(&mut self) { self.active.lock().unwrap().remove(&self.id); } }
        impl CompiledSubgraph for TrackSg {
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
        struct TrackBe {
            health: Arc<AccelBackendHealth>,
            open_counts: Arc<Mutex<HashMap<String, usize>>>,
            active: Arc<Mutex<HashSet<String>>>,
            fail_dit: bool,
        }
        impl AccelBackend for TrackBe {
            fn backend_id(&self) -> &str { "qnn" }
            fn target(&self) -> AccelTarget { AccelTarget::from_tag("qnn:v79").unwrap() }
            fn health(&self) -> &Arc<AccelBackendHealth> { &self.health }
            fn open_subgraph(&self, id: &str, _: &Path, _: [u8; 16], _: PerfHint) -> Result<Arc<dyn CompiledSubgraph>, TtsError> {
                if self.fail_dit && id == "dit0" {
                    return Err(TtsError::Internal("simulated flow open failure".into()));
                }
                *self.open_counts.lock().unwrap().entry(id.to_string()).or_insert(0) += 1;
                self.active.lock().unwrap().insert(id.to_string());
                let info = AccelInfo { abi_version: 3, max_batch: 1, flags: 0, backend_id: "qnn".into(), target_tag: "qnn:v79".into(), backend_name: "mock".into() };
                Ok(Arc::new(TrackSg { id: id.to_string(), health: self.health.clone(), info, active: self.active.clone() }))
            }
        }

        let req = MusicRequest {
            prompt: SongPrompt { caption: "warm study piano".into(), lyrics: "".into(), duration_secs: 2.0, bpm: Some(84), keyscale: Some("C minor".into()), timesignature: Some("4/4".into()), language: None },
            seed: 1, sample_params: SampleParams { temperature: 0.0, ..Default::default() },
            dit_steps: None, dit_cache: None, loop_depth: None, initial_reference_latents: None,
        };

        // 1. Warmup populates text_cache + dual-resident LM/Flow; subsequent generate_song opens 0 subgraphs & skips text encode.
        let (counts, active, dec_calls) = (Arc::new(Mutex::new(HashMap::new())), Arc::new(Mutex::new(HashSet::new())), Arc::new(std::sync::atomic::AtomicUsize::new(0)));
        let pipe = AceMusicPipeline::with_backend_and_decoder(
            assets.clone(), tmp.0.clone(), cfg.clone(),
            Arc::new(TrackBe { health: Arc::new(AccelBackendHealth::new()), open_counts: counts.clone(), active, fail_dit: false }),
            Arc::new(MockDec(dec_calls.clone())),
        );
        pipe.warmup(&req, &CancelToken::new()).unwrap();
        assert_eq!(dec_calls.load(Ordering::SeqCst), 0);
        let after_warmup = counts.lock().unwrap().clone();
        assert_eq!(after_warmup.get("lyrics0").copied(), Some(1));
        assert_eq!(after_warmup.get("prompt0").copied(), Some(1));
        assert_eq!(after_warmup.get("music0").copied(), Some(1));
        assert_eq!(after_warmup.get("dit0").copied(), Some(1));

        let song = pipe.generate_song(&req, &CancelToken::new(), &mut |_| {}).unwrap();
        assert_eq!(song.timings.text_ms, 0.0);
        assert_eq!(*counts.lock().unwrap(), after_warmup, "subsequent generate_song must open 0 subgraphs");

        // 2. Cancelled warmup returns Err(Cancelled) and opens nothing.
        let c_counts = Arc::new(Mutex::new(HashMap::new()));
        let c_pipe = AceMusicPipeline::with_backend_and_decoder(
            assets.clone(), tmp.0.clone(), cfg.clone(),
            Arc::new(TrackBe { health: Arc::new(AccelBackendHealth::new()), open_counts: c_counts.clone(), active: Arc::new(Mutex::new(HashSet::new())), fail_dit: false }),
            Arc::new(MockDec(Arc::new(std::sync::atomic::AtomicUsize::new(0)))),
        );
        let tok = CancelToken::new();
        tok.cancel();
        assert!(matches!(c_pipe.warmup(&req, &tok), Err(TtsError::Cancelled)));
        assert!(c_counts.lock().unwrap().is_empty());

        // 3. Flow failure during warmup after LM opened stays non-fatal, keeps LM resident,
        //    and preserves `dual_residency_enabled` so transient failures never cripple dual residency.
        let f_counts = Arc::new(Mutex::new(HashMap::new()));
        let f_pipe = AceMusicPipeline::with_backend_and_decoder(
            assets, tmp.0.clone(), cfg,
            Arc::new(TrackBe { health: Arc::new(AccelBackendHealth::new()), open_counts: f_counts.clone(), active: Arc::new(Mutex::new(HashSet::new())), fail_dit: true }),
            Arc::new(MockDec(Arc::new(std::sync::atomic::AtomicUsize::new(0)))),
        );
        assert!(f_pipe.warmup(&req, &CancelToken::new()).is_ok());
        assert_eq!(f_counts.lock().unwrap().get("music0").copied(), Some(1));
        {
            let g = f_pipe.resident.lock().unwrap();
            assert!(g.lm.is_some(), "LM must remain resident when speculative Flow warmup fails");
            assert!(g.flow.is_none(), "Flow must remain empty after open failure");
            assert!(g.dual_residency_enabled, "speculative Flow warmup failure must NOT disable dual_residency_enabled");
        }
    }

    #[test]
    fn resident_cancel_reuses_healthy_sessions_and_health_visible_during_inference_and_poison_park() {
        use std::collections::{HashMap, HashSet};

        struct HealthTrackSg { id: String, health: Arc<AccelBackendHealth>, info: AccelInfo, active: Arc<Mutex<HashSet<String>>> }
        impl Drop for HealthTrackSg { fn drop(&mut self) { self.active.lock().unwrap().remove(&self.id); } }
        impl CompiledSubgraph for HealthTrackSg {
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
        struct HealthTrackBe {
            health: Arc<AccelBackendHealth>,
            open_counts: Arc<Mutex<HashMap<String, usize>>>,
            active: Arc<Mutex<HashSet<String>>>,
        }
        impl AccelBackend for HealthTrackBe {
            fn backend_id(&self) -> &str { "qnn" }
            fn target(&self) -> AccelTarget { AccelTarget::from_tag("qnn:v79").unwrap() }
            fn health(&self) -> &Arc<AccelBackendHealth> { &self.health }
            fn open_subgraph(&self, id: &str, _: &Path, _: [u8; 16], _: PerfHint) -> Result<Arc<dyn CompiledSubgraph>, TtsError> {
                *self.open_counts.lock().unwrap().entry(id.to_string()).or_insert(0) += 1;
                self.active.lock().unwrap().insert(id.to_string());
                let info = AccelInfo { abi_version: 3, max_batch: 1, flags: 0, backend_id: "qnn".into(), target_tag: "qnn:v79".into(), backend_name: "mock".into() };
                Ok(Arc::new(HealthTrackSg { id: id.to_string(), health: self.health.clone(), info, active: self.active.clone() }))
            }
        }

        let tmp = crate::TempTestDir::new("pipe_cancel_reuse_health");
        let (cap, frames, pmax, lmax, budget, fp) = (640, 72, 128, 128, 250, [0x45; 16]);
        let assets = Arc::new(crate::assets::tests::open_synth_assets(&tmp.0.join("m.qtts"), cap, frames, pmax, lmax, budget, fp));
        let cfg = AceConfig {
            target: "v79".into(), capacity: cap, frames, prefill: 16, prompt_len: pmax, lyrics_len: lmax,
            dit_seq: budget + 2 + frames, include_decoder: false, loop_depth: 1, dit_steps: 2, dit_cache: 0,
            tokens: frames, varlen: true, prompt_max: pmax, lyrics_max: lmax, text_budget: budget,
            dit_masked: true, front_split: true, flat_layout: true, model_fp: Some(fp), dspark: None, short_dit: None,
        };
        write_audits(&tmp.0, &cfg);
        let req = MusicRequest {
            prompt: SongPrompt { caption: "cancel reuse".into(), lyrics: "".into(), duration_secs: 2.0, bpm: Some(90), keyscale: Some("C minor".into()), timesignature: Some("4/4".into()), language: None },
            seed: 2, sample_params: SampleParams { temperature: 0.0, ..Default::default() },
            dit_steps: None, dit_cache: None, loop_depth: None, initial_reference_latents: None,
        };

        // 1. Cancelled song keeps healthy resident LM & Flow; next song opens 0 extra subgraphs.
        let (counts, active, health) = (
            Arc::new(Mutex::new(HashMap::new())),
            Arc::new(Mutex::new(HashSet::new())),
            Arc::new(AccelBackendHealth::new()),
        );
        let pipe = Arc::new(AceMusicPipeline::with_backend_and_decoder(
            assets.clone(), tmp.0.clone(), cfg.clone(),
            Arc::new(HealthTrackBe { health: health.clone(), open_counts: counts.clone(), active: active.clone() }),
            Arc::new(MockDec(Arc::new(std::sync::atomic::AtomicUsize::new(0)))),
        ));
        pipe.generate_song(&req, &CancelToken::new(), &mut |_| {}).unwrap();
        let after_first = counts.lock().unwrap().clone();
        assert_eq!(after_first.get("music0").copied(), Some(1));
        assert_eq!(after_first.get("dit0").copied(), Some(1));

        let c_tok = CancelToken::new();
        let err = pipe.generate_song(&req, &c_tok, &mut |p| {
            if p.stage == MusicStage::RenderingFlow && p.current >= 1 {
                c_tok.cancel();
            }
        });
        assert!(matches!(err, Err(TtsError::Cancelled)));
        assert!(pipe.resident.lock().unwrap().lm.is_some());
        assert!(pipe.resident.lock().unwrap().flow.is_some());

        pipe.generate_song(&req, &CancelToken::new(), &mut |_| {}).unwrap();
        assert_eq!(*counts.lock().unwrap(), after_first, "cancelled song must not evict healthy resident LM/Flow");

        // 1b. Cancellation mid-stateful-step (ComposingLm) also retains healthy resident LM & Flow,
        //     and direct park_resident_npu() from callback returns busy Err without deadlocking.
        let lm_cancel = CancelToken::new();
        let mut saw_park_busy_in_cb = false;
        let lm_err = pipe.generate_song(&req, &lm_cancel, &mut |p| {
            if p.stage == MusicStage::ComposingLm && !saw_park_busy_in_cb {
                saw_park_busy_in_cb = pipe.park_resident_npu().is_err();
                lm_cancel.cancel();
            }
        });
        assert!(saw_park_busy_in_cb, "park_resident_npu must fail fast as busy inside active callback");
        assert!(matches!(lm_err, Err(TtsError::Cancelled)));
        assert!(pipe.resident.lock().unwrap().lm.is_some());
        assert!(pipe.resident.lock().unwrap().flow.is_some());
        pipe.generate_song(&req, &CancelToken::new(), &mut |_| {}).unwrap();
        assert_eq!(*counts.lock().unwrap(), after_first, "mid-LM cancel must not evict healthy resident LM/Flow");

        // 2. is_healthy() observes a poisoned resident Flash *during active inference* (no lock held).
        //    Poison only the slot's Flash health (not backend_override) to prove resident inspection works.
        let slot_health = Arc::new(AccelBackendHealth::new());
        let exp = ExpectedRecurrent { capacity: cap, hidden: LM_WIDTH, ctrl_w: cfg.ctrl_width().unwrap(), prefill: cfg.prefill };
        let separate_flash = Arc::new(Flash::from_backend(
            Arc::new(HealthTrackBe { health: slot_health.clone(), open_counts: Arc::new(Mutex::new(HashMap::new())), active: active.clone() }),
            &tmp.0, music::shard_ids(), perf_hint_from_env(), Some(exp), cfg.flat_layout, cfg.model_fp, Some((assets.model_fp(), assets.dims_tuple())),
        ).unwrap());
        separate_flash.activate_npu().unwrap();
        pipe.resident.lock().unwrap().lm = Some((music::shard_ids().iter().map(|s| s.to_string()).collect(), separate_flash));
        let mut saw_unhealthy = false;
        let _ = pipe.generate_song(&req, &CancelToken::new(), &mut |p| {
            if p.stage == MusicStage::ComposingLm && !saw_unhealthy {
                slot_health.poison();
                saw_unhealthy = !pipe.is_healthy();
            }
        });
        assert!(saw_unhealthy, "is_healthy() must observe poisoned resident Flash during active inference");

        // 3. park_resident_npu() recovers a poisoned resident mutex and frees all active subgraphs.
        let p_poison = pipe.clone();
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
            let _g = p_poison.resident.lock().unwrap();
            panic!("simulated poison");
        }));
        assert!(pipe.resident.is_poisoned());
        pipe.park_resident_npu().unwrap();
        assert!(pipe.resident.lock().unwrap_or_else(|e| e.into_inner()).lm.is_none());
        assert!(pipe.resident.lock().unwrap_or_else(|e| e.into_inner()).flow.is_none());
        assert!(active.lock().unwrap().is_empty(), "park_resident_npu must release CDSP subgraphs even when mutex is poisoned");
        let _ = health;

        // 4. PrioritizedDecoder checks cancel right after inner.decode_128 returns Ok.
        struct CancellingDec(CancelToken);
        impl LatentDecoder for CancellingDec {
            fn decode_128(&self, _lat: &[f32], _out: &mut [f32]) -> Result<(), TtsError> {
                self.0.cancel();
                Ok(())
            }
        }
        let dec_cancel = CancelToken::new();
        let gate = Arc::new(GpuDecodeGate::new());
        let pri = PrioritizedDecoder {
            inner: Arc::new(CancellingDec(dec_cancel.clone())),
            ticket: gate.allocate_ticket(),
            gate,
            cancel: dec_cancel,
            local_cancel: CancelToken::new(),
        };
        let mut spec_out = vec![0.0f32; 8];
        assert!(matches!(
            pri.decode_128(&vec![0.0f32; DECODER_CHUNK_FRAMES * LATENT_DIM], &mut spec_out),
            Err(TtsError::Cancelled)
        ));
    }

    #[test]
    fn park_resident_npu_busy_during_blocked_open_and_shared_health_poison_rejects_warmup() {
        use std::sync::atomic::{AtomicBool, Ordering};

        struct SharedSg {
            id: String,
            health: Arc<AccelBackendHealth>,
            info: AccelInfo,
            poison_on_music0_run: Arc<AtomicBool>,
        }
        impl CompiledSubgraph for SharedSg {
            fn subgraph_id(&self) -> &str { &self.id }
            fn backend_name(&self) -> &str { "mock" }
            fn info(&self) -> &AccelInfo { &self.info }
            fn health(&self) -> &Arc<AccelBackendHealth> { &self.health }
            fn run_raw(&self, _: &[TensorIn<'_>], outs: &mut [TensorOut<'_>], _: &AccelRunParams) -> Result<(), String> {
                if self.id == "music0" && self.poison_on_music0_run.swap(false, Ordering::SeqCst) {
                    self.health.poison();
                    return Err("simulated fatal shared HTP fault".into());
                }
                for o in outs {
                    o.data.fill(0.0);
                    if self.id == "head" { o.data[1] = 5.0; } else if self.id == "tail" { o.data.fill(0.1); }
                }
                Ok(())
            }
        }
        struct SharedBe {
            health: Arc<AccelBackendHealth>,
            poison_on_music0_run: Arc<AtomicBool>,
            block_dit0_open: Arc<AtomicBool>,
            dit0_entered: Arc<(Mutex<bool>, Condvar)>,
            dit0_release: Arc<(Mutex<bool>, Condvar)>,
        }
        impl AccelBackend for SharedBe {
            fn backend_id(&self) -> &str { "qnn" }
            fn target(&self) -> AccelTarget { AccelTarget::from_tag("qnn:v79").unwrap() }
            fn health(&self) -> &Arc<AccelBackendHealth> { &self.health }
            fn open_subgraph(&self, id: &str, _: &Path, _: [u8; 16], _: PerfHint) -> Result<Arc<dyn CompiledSubgraph>, TtsError> {
                if id == "dit0" && self.block_dit0_open.swap(false, Ordering::SeqCst) {
                    {
                        let (mu, cv) = &*self.dit0_entered;
                        *mu.lock().unwrap() = true;
                        cv.notify_all();
                    }
                    let (mu, cv) = &*self.dit0_release;
                    let mut g = mu.lock().unwrap();
                    while !*g { g = cv.wait(g).unwrap(); }
                }
                let info = AccelInfo { abi_version: 3, max_batch: 1, flags: 0, backend_id: "qnn".into(), target_tag: "qnn:v79".into(), backend_name: "mock".into() };
                Ok(Arc::new(SharedSg { id: id.to_string(), health: self.health.clone(), info, poison_on_music0_run: self.poison_on_music0_run.clone() }))
            }
        }

        let tmp = crate::TempTestDir::new("pipe_park_busy_shared_poison");
        let (cap, frames, pmax, lmax, budget, fp) = (640, 72, 128, 128, 250, [0x46; 16]);
        let assets = Arc::new(crate::assets::tests::open_synth_assets(&tmp.0.join("m.qtts"), cap, frames, pmax, lmax, budget, fp));
        let cfg = AceConfig {
            target: "v79".into(), capacity: cap, frames, prefill: 16, prompt_len: pmax, lyrics_len: lmax,
            dit_seq: budget + 2 + frames, include_decoder: false, loop_depth: 1, dit_steps: 2, dit_cache: 0,
            tokens: frames, varlen: true, prompt_max: pmax, lyrics_max: lmax, text_budget: budget,
            dit_masked: true, front_split: true, flat_layout: true, model_fp: Some(fp), dspark: None, short_dit: None,
        };
        write_audits(&tmp.0, &cfg);
        let req = MusicRequest {
            prompt: SongPrompt { caption: "shared health test".into(), lyrics: "".into(), duration_secs: 2.0, bpm: Some(90), keyscale: Some("C minor".into()), timesignature: Some("4/4".into()), language: None },
            seed: 4, sample_params: SampleParams { temperature: 0.0, ..Default::default() },
            dit_steps: None, dit_cache: None, loop_depth: None, initial_reference_latents: None,
        };

        let shared_health = Arc::new(AccelBackendHealth::new());
        let poison_flag = Arc::new(AtomicBool::new(false));
        let block_dit = Arc::new(AtomicBool::new(true));
        let dit_entered = Arc::new((Mutex::new(false), Condvar::new()));
        let dit_release = Arc::new((Mutex::new(false), Condvar::new()));
        let pipe = Arc::new(AceMusicPipeline::with_backend_and_decoder(
            assets, tmp.0.clone(), cfg,
            Arc::new(SharedBe {
                health: shared_health.clone(),
                poison_on_music0_run: poison_flag.clone(),
                block_dit0_open: block_dit,
                dit0_entered: dit_entered.clone(),
                dit0_release: dit_release.clone(),
            }),
            Arc::new(MockDec(Arc::new(std::sync::atomic::AtomicUsize::new(0)))),
        ));

        // 1. Direct park_resident_npu() during blocked Flow open inside warmup() fails as busy
        //    without racing or detaching LM; warmup() completes with both LM & Flow resident.
        let p_warm = pipe.clone();
        let r_warm = req.clone();
        let warm_th = std::thread::spawn(move || p_warm.warmup(&r_warm, &CancelToken::new()));
        {
            let (mu, cv) = &*dit_entered;
            let mut g = mu.lock().unwrap();
            while !*g { g = cv.wait(g).unwrap(); }
        }
        assert!(pipe.park_resident_npu().is_err(), "park_resident_npu must fail while warmup holds npu_gate");
        {
            let (mu, cv) = &*dit_release;
            *mu.lock().unwrap() = true;
            cv.notify_all();
        }
        warm_th.join().unwrap().unwrap();
        assert!(pipe.resident.lock().unwrap().lm.is_some());
        assert!(pipe.resident.lock().unwrap().flow.is_some());

        // 2. Single-slot failure poisoning shared AccelBackendHealth evicts BOTH LM and sibling Flow,
        //    and subsequent same-request warmup() (text-cache hit) returns Err without republishing.
        poison_flag.store(true, Ordering::SeqCst);
        assert!(pipe.generate_song(&req, &CancelToken::new(), &mut |_| {}).is_err());
        assert!(shared_health.is_poisoned());
        {
            let g = pipe.resident.lock().unwrap();
            assert!(g.lm.is_none(), "poisoned LM must be evicted");
            assert!(g.flow.is_none(), "unhealthy sibling Flow sharing poisoned health must also be evicted");
        }
        assert!(pipe.warmup(&req, &CancelToken::new()).is_err(), "warmup with text-cache hit must reject poisoned backend");
        {
            let g = pipe.resident.lock().unwrap();
            assert!(g.lm.is_none());
            assert!(g.flow.is_none());
        }
    }

    #[test]
    fn park_holds_npu_gate_through_drop_and_ephemeral_poison_evicts_residents() {
        use std::sync::atomic::{AtomicBool, Ordering};

        struct TeardownSg {
            id: String,
            health: Arc<AccelBackendHealth>,
            info: AccelInfo,
            block_drop: Arc<AtomicBool>,
            drop_entered: Arc<(Mutex<bool>, Condvar)>,
            drop_release: Arc<(Mutex<bool>, Condvar)>,
            poison_lyrics0_run: Arc<AtomicBool>,
        }
        impl Drop for TeardownSg {
            fn drop(&mut self) {
                if self.id == "music0" && self.block_drop.swap(false, Ordering::SeqCst) {
                    {
                        let (mu, cv) = &*self.drop_entered;
                        *mu.lock().unwrap() = true;
                        cv.notify_all();
                    }
                    let (mu, cv) = &*self.drop_release;
                    let mut g = mu.lock().unwrap();
                    while !*g { g = cv.wait(g).unwrap(); }
                }
            }
        }
        impl CompiledSubgraph for TeardownSg {
            fn subgraph_id(&self) -> &str { &self.id }
            fn backend_name(&self) -> &str { "mock" }
            fn info(&self) -> &AccelInfo { &self.info }
            fn health(&self) -> &Arc<AccelBackendHealth> { &self.health }
            fn run_raw(&self, _: &[TensorIn<'_>], outs: &mut [TensorOut<'_>], _: &AccelRunParams) -> Result<(), String> {
                if self.id == "lyrics0" && self.poison_lyrics0_run.swap(false, Ordering::SeqCst) {
                    self.health.poison();
                    return Err("simulated ephemeral lyrics0 shared fault".into());
                }
                for o in outs {
                    o.data.fill(0.0);
                    if self.id == "head" { o.data[1] = 5.0; } else if self.id == "tail" { o.data.fill(0.1); }
                }
                Ok(())
            }
        }
        struct TeardownBe {
            health: Arc<AccelBackendHealth>,
            block_drop: Arc<AtomicBool>,
            drop_entered: Arc<(Mutex<bool>, Condvar)>,
            drop_release: Arc<(Mutex<bool>, Condvar)>,
            poison_lyrics0_run: Arc<AtomicBool>,
            reopen_after_park: Arc<AtomicBool>,
            track_reopen: Arc<AtomicBool>,
        }
        impl AccelBackend for TeardownBe {
            fn backend_id(&self) -> &str { "qnn" }
            fn target(&self) -> AccelTarget { AccelTarget::from_tag("qnn:v79").unwrap() }
            fn health(&self) -> &Arc<AccelBackendHealth> { &self.health }
            fn open_subgraph(&self, id: &str, _: &Path, _: [u8; 16], _: PerfHint) -> Result<Arc<dyn CompiledSubgraph>, TtsError> {
                if self.track_reopen.load(Ordering::SeqCst) {
                    self.reopen_after_park.store(true, Ordering::SeqCst);
                }
                let info = AccelInfo { abi_version: 3, max_batch: 1, flags: 0, backend_id: "qnn".into(), target_tag: "qnn:v79".into(), backend_name: "mock".into() };
                Ok(Arc::new(TeardownSg {
                    id: id.to_string(),
                    health: self.health.clone(),
                    info,
                    block_drop: self.block_drop.clone(),
                    drop_entered: self.drop_entered.clone(),
                    drop_release: self.drop_release.clone(),
                    poison_lyrics0_run: self.poison_lyrics0_run.clone(),
                }))
            }
        }

        let tmp = crate::TempTestDir::new("pipe_park_drop_ephemeral_poison");
        let (cap, frames, pmax, lmax, budget, fp) = (640, 72, 128, 128, 250, [0x47; 16]);
        let assets = Arc::new(crate::assets::tests::open_synth_assets(&tmp.0.join("m.qtts"), cap, frames, pmax, lmax, budget, fp));
        let cfg = AceConfig {
            target: "v79".into(), capacity: cap, frames, prefill: 16, prompt_len: pmax, lyrics_len: lmax,
            dit_seq: budget + 2 + frames, include_decoder: false, loop_depth: 1, dit_steps: 2, dit_cache: 0,
            tokens: frames, varlen: true, prompt_max: pmax, lyrics_max: lmax, text_budget: budget,
            dit_masked: true, front_split: true, flat_layout: true, model_fp: Some(fp), dspark: None, short_dit: None,
        };
        write_audits(&tmp.0, &cfg);
        let mk_req = |caption: &str| MusicRequest {
            prompt: SongPrompt { caption: caption.into(), lyrics: "".into(), duration_secs: 2.0, bpm: Some(90), keyscale: Some("C minor".into()), timesignature: Some("4/4".into()), language: None },
            seed: 5, sample_params: SampleParams { temperature: 0.0, ..Default::default() },
            dit_steps: None, dit_cache: None, loop_depth: None, initial_reference_latents: None,
        };

        // 1. park_resident_npu() holds npu_gate (with resident & gate.state unlocked) until Drop completes,
        //    blocking concurrent warmup() and rejecting a second park_resident_npu().
        let block_drop = Arc::new(AtomicBool::new(false));
        let drop_entered = Arc::new((Mutex::new(false), Condvar::new()));
        let drop_release = Arc::new((Mutex::new(false), Condvar::new()));
        let reopen_after_park = Arc::new(AtomicBool::new(false));
        let track_reopen = Arc::new(AtomicBool::new(false));
        let pipe = Arc::new(AceMusicPipeline::with_backend_and_decoder(
            assets.clone(), tmp.0.clone(), cfg.clone(),
            Arc::new(TeardownBe {
                health: Arc::new(AccelBackendHealth::new()),
                block_drop: block_drop.clone(),
                drop_entered: drop_entered.clone(),
                drop_release: drop_release.clone(),
                poison_lyrics0_run: Arc::new(AtomicBool::new(false)),
                reopen_after_park: reopen_after_park.clone(),
                track_reopen: track_reopen.clone(),
            }),
            Arc::new(MockDec(Arc::new(std::sync::atomic::AtomicUsize::new(0)))),
        ));
        pipe.warmup(&mk_req("first prompt"), &CancelToken::new()).unwrap();
        assert!(pipe.resident.lock().unwrap().lm.is_some());
        assert!(pipe.resident.lock().unwrap().flow.is_some());

        block_drop.store(true, Ordering::SeqCst);
        track_reopen.store(true, Ordering::SeqCst);
        let p_park = pipe.clone();
        let park_th = std::thread::spawn(move || p_park.park_resident_npu());
        {
            let (mu, cv) = &*drop_entered;
            let mut g = mu.lock().unwrap();
            while !*g { g = cv.wait(g).unwrap(); }
        }
        // Mutexes are unlocked during Drop while npu_gate stays held.
        assert!(pipe.resident.try_lock().is_ok_and(|g| g.lm.is_none() && g.flow.is_none()));
        assert!(pipe.npu_gate.is_held());
        assert!(pipe.park_resident_npu().is_err(), "second park_resident_npu must fail while teardown holds npu_gate");

        let p_warm = pipe.clone();
        let warm_th = std::thread::spawn(move || p_warm.warmup(&mk_req("first prompt"), &CancelToken::new()));
        std::thread::sleep(Duration::from_millis(40));
        assert!(!reopen_after_park.load(Ordering::SeqCst), "warmup must wait until park teardown drops npu_gate");

        {
            let (mu, cv) = &*drop_release;
            *mu.lock().unwrap() = true;
            cv.notify_all();
        }
        park_th.join().unwrap().unwrap();
        warm_th.join().unwrap().unwrap();
        assert!(reopen_after_park.load(Ordering::SeqCst));
        assert!(pipe.resident.lock().unwrap().lm.is_some());
        assert!(pipe.resident.lock().unwrap().flow.is_some());

        // 2. Dual warmup -> text-cache miss -> lyrics0 run fails and poisons shared health ->
        //    BOTH resident LM and Flow slots are immediately evicted.
        let shared_health2 = Arc::new(AccelBackendHealth::new());
        let poison_lyrics0 = Arc::new(AtomicBool::new(false));
        let pipe2 = AceMusicPipeline::with_backend_and_decoder(
            assets, tmp.0.clone(), cfg,
            Arc::new(TeardownBe {
                health: shared_health2.clone(),
                block_drop: Arc::new(AtomicBool::new(false)),
                drop_entered: Arc::new((Mutex::new(false), Condvar::new())),
                drop_release: Arc::new((Mutex::new(false), Condvar::new())),
                poison_lyrics0_run: poison_lyrics0.clone(),
                reopen_after_park: Arc::new(AtomicBool::new(false)),
                track_reopen: Arc::new(AtomicBool::new(false)),
            }),
            Arc::new(MockDec(Arc::new(std::sync::atomic::AtomicUsize::new(0)))),
        );
        pipe2.warmup(&mk_req("cached station"), &CancelToken::new()).unwrap();
        assert!(pipe2.resident.lock().unwrap().lm.is_some());
        assert!(pipe2.resident.lock().unwrap().flow.is_some());

        poison_lyrics0.store(true, Ordering::SeqCst);
        assert!(pipe2.warmup(&mk_req("new uncached station"), &CancelToken::new()).is_err());
        assert!(shared_health2.is_poisoned());
        {
            let g = pipe2.resident.lock().unwrap();
            assert!(g.lm.is_none(), "resident LM must be evicted when ephemeral lyrics0 poisons shared health");
            assert!(g.flow.is_none(), "resident Flow must be evicted when ephemeral lyrics0 poisons shared health");
        }
    }

    #[test]
    fn gpu_decode_gate_prioritizes_lower_ticket_cancels_cleanly_and_releases_on_panic() {
        let gate = Arc::new(GpuDecodeGate::new());
        let order = Arc::new(Mutex::new(Vec::<&'static str>::new()));

        struct GateTestDec {
            label: &'static str,
            order: Arc<Mutex<Vec<&'static str>>>,
            hold: Option<Arc<(Mutex<bool>, Condvar)>>,
            entered: Option<Arc<(Mutex<bool>, Condvar)>>,
            panic: bool,
        }
        impl LatentDecoder for GateTestDec {
            fn decode_128(&self, _lat: &[f32], _out: &mut [f32]) -> Result<(), TtsError> {
                if let Some(entered) = &self.entered {
                    let (mu, cv) = &**entered;
                    *mu.lock().unwrap() = true;
                    cv.notify_all();
                }
                self.order.lock().unwrap().push(self.label);
                if let Some(hold) = &self.hold {
                    let (mu, cv) = &**hold;
                    let mut g = mu.lock().unwrap();
                    while !*g {
                        g = cv.wait(g).unwrap();
                    }
                }
                if self.panic {
                    panic!("simulated decode panic");
                }
                Ok(())
            }
        }

        let dummy_lat = vec![0.0f32; DECODER_CHUNK_FRAMES * LATENT_DIM];
        let dummy_spec = vec![0.0f32; 8];

        // 1. Lower ticket (foreground=0) always acquires next decode_128 ahead of waiting higher ticket (background=2).
        let t_fg = gate.allocate_ticket();
        let t_holder = gate.allocate_ticket();
        let t_bg = gate.allocate_ticket();
        assert!(t_fg < t_holder && t_holder < t_bg);

        let entered = Arc::new((Mutex::new(false), Condvar::new()));
        let release = Arc::new((Mutex::new(false), Condvar::new()));
        let holder_dec = PrioritizedDecoder {
            inner: Arc::new(GateTestDec {
                label: "holder",
                order: order.clone(),
                hold: Some(release.clone()),
                entered: Some(entered.clone()),
                panic: false,
            }),
            gate: gate.clone(),
            ticket: t_holder,
            cancel: CancelToken::new(),
            local_cancel: CancelToken::new(),
        };
        let bg_dec = PrioritizedDecoder {
            inner: Arc::new(GateTestDec {
                label: "bg",
                order: order.clone(),
                hold: None,
                entered: None,
                panic: false,
            }),
            gate: gate.clone(),
            ticket: t_bg,
            cancel: CancelToken::new(),
            local_cancel: CancelToken::new(),
        };
        let fg_dec = PrioritizedDecoder {
            inner: Arc::new(GateTestDec {
                label: "fg",
                order: order.clone(),
                hold: None,
                entered: None,
                panic: false,
            }),
            gate: gate.clone(),
            ticket: t_fg,
            cancel: CancelToken::new(),
            local_cancel: CancelToken::new(),
        };

        let (lat_h, lat_b, lat_f) = (dummy_lat.clone(), dummy_lat.clone(), dummy_lat.clone());
        let h_thread = std::thread::spawn(move || {
            let mut out = vec![0.0f32; 8];
            holder_dec.decode_128(&lat_h, &mut out).unwrap();
        });
        {
            let (mu, cv) = &*entered;
            let mut g = mu.lock().unwrap();
            while !*g {
                g = cv.wait(g).unwrap();
            }
        }

        // Enqueue bg FIRST, then fg, while holder is still inside decode_128.
        let b_thread = std::thread::spawn(move || {
            let mut out = vec![0.0f32; 8];
            bg_dec.decode_128(&lat_b, &mut out).unwrap();
        });
        wait_for_waiters(&gate, 1);

        let f_thread = std::thread::spawn(move || {
            let mut out = vec![0.0f32; 8];
            fg_dec.decode_128(&lat_f, &mut out).unwrap();
        });
        wait_for_waiters(&gate, 2);

        // Release holder; fg (ticket 0) must run before bg (ticket 2).
        {
            let (mu, cv) = &*release;
            *mu.lock().unwrap() = true;
            cv.notify_all();
        }
        h_thread.join().unwrap();
        f_thread.join().unwrap();
        b_thread.join().unwrap();
        assert_eq!(*order.lock().unwrap(), vec!["holder", "fg", "bg"]);
        assert!(gate.state.lock().unwrap().waiters.is_empty());

        // 2. Cancelling a waiting lower ticket wakes promptly (bounded latency) before holder releases.
        let t_holder2 = gate.allocate_ticket();
        let t_low = gate.allocate_ticket();
        let t_high = gate.allocate_ticket();
        let low_cancel = CancelToken::new();
        let holder_guard = gate
            .acquire(t_holder2, &CancelToken::new(), &CancelToken::new())
            .unwrap();
        let (low_tx, low_rx) = mpsc::channel();
        let low_dec = PrioritizedDecoder {
            inner: Arc::new(GateTestDec {
                label: "low_cancelled",
                order: order.clone(),
                hold: None,
                entered: None,
                panic: false,
            }),
            gate: gate.clone(),
            ticket: t_low,
            cancel: low_cancel.clone(),
            local_cancel: CancelToken::new(),
        };
        let lat_l = dummy_lat.clone();
        let low_handle = std::thread::spawn(move || {
            let mut out = vec![0.0f32; 8];
            let _ = low_tx.send(low_dec.decode_128(&lat_l, &mut out));
        });
        let gate_h = gate.clone();
        let high_handle = std::thread::spawn(move || {
            let _g = gate_h
                .acquire(t_high, &CancelToken::new(), &CancelToken::new())
                .unwrap();
        });
        wait_for_waiters(&gate, 2);
        // Cancel the waiting lower ticket while holder is still active; it must exit promptly
        // and vacate `waiters` so `t_high` can proceed as soon as holder drops.
        low_cancel.cancel();
        assert!(matches!(
            low_rx.recv_timeout(Duration::from_millis(500)),
            Ok(Err(TtsError::Cancelled))
        ));
        low_handle.join().unwrap();
        assert_eq!(gate.state.lock().unwrap().waiters, vec![t_high]);
        drop(holder_guard);
        high_handle.join().unwrap();
        assert!(gate.state.lock().unwrap().waiters.is_empty());

        // 3. Panic inside decode_128 releases the gate cleanly so subsequent callers proceed.
        let panic_dec = PrioritizedDecoder {
            inner: Arc::new(GateTestDec {
                label: "panic",
                order: order.clone(),
                hold: None,
                entered: None,
                panic: true,
            }),
            gate: gate.clone(),
            ticket: gate.allocate_ticket(),
            cancel: CancelToken::new(),
            local_cancel: CancelToken::new(),
        };
        let mut out_p = dummy_spec.clone();
        assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = panic_dec.decode_128(&dummy_lat, &mut out_p);
        }))
        .is_err());
        assert!(!gate.state.lock().unwrap().in_use);
        let ok_dec = PrioritizedDecoder {
            inner: Arc::new(GateTestDec {
                label: "after_panic",
                order: order.clone(),
                hold: None,
                entered: None,
                panic: false,
            }),
            gate: gate.clone(),
            ticket: gate.allocate_ticket(),
            cancel: CancelToken::new(),
            local_cancel: CancelToken::new(),
        };
        let mut out_ok = dummy_spec;
        ok_dec.decode_128(&dummy_lat, &mut out_ok).unwrap();
        assert_eq!(order.lock().unwrap().last().copied(), Some("after_panic"));
    }

    #[test]
    fn gpu_decode_gate_production_worker_queued_reuse_backpressure_and_disconnect() {
        struct RecordingDec {
            prefix: &'static str,
            calls: Arc<std::sync::atomic::AtomicUsize>,
            order: Arc<Mutex<Vec<String>>>,
            first_entered: Option<Arc<(Mutex<bool>, Condvar)>>,
            first_release: Option<Arc<(Mutex<bool>, Condvar)>>,
        }
        impl LatentDecoder for RecordingDec {
            fn decode_128(&self, _lat: &[f32], out: &mut [f32]) -> Result<(), TtsError> {
                let n = self.calls.fetch_add(1, Ordering::SeqCst) + 1;
                if n == 1 {
                    if let Some(entered) = &self.first_entered {
                        let (mu, cv) = &**entered;
                        *mu.lock().unwrap() = true;
                        cv.notify_all();
                    }
                }
                self.order.lock().unwrap().push(format!("{}{n}", self.prefix));
                out.fill(0.0);
                if n == 1 {
                    if let Some(release) = &self.first_release {
                        let (mu, cv) = &**release;
                        let mut g = mu.lock().unwrap();
                        while !*g {
                            g = cv.wait(g).unwrap();
                        }
                    }
                }
                Ok(())
            }
        }

        // (1) Real production worker: 2 queued latent messages keep reservation across try_recv().
        //     BG enters decode_128 while FG decodes message 1; exact order must be FG1 -> FG2 -> BG1.
        let gate = Arc::new(GpuDecodeGate::new());
        let order = Arc::new(Mutex::new(Vec::<String>::new()));
        let t_fg = gate.allocate_ticket();
        let t_bg = gate.allocate_ticket();
        let (lat_tx, lat_rx) = mpsc::sync_channel::<LatentStreamMsg>(4);
        lat_tx.send((vec![0.0f32; 128 * LATENT_DIM], false, Some(0))).unwrap();
        lat_tx.send((vec![0.0f32; 224 * LATENT_DIM], true, None)).unwrap();
        drop(lat_tx);

        let (pcm_tx, pcm_rx) = mpsc::sync_channel::<Result<Vec<f32>, TtsError>>(4);
        let fg_entered = Arc::new((Mutex::new(false), Condvar::new()));
        let fg_release = Arc::new((Mutex::new(false), Condvar::new()));
        let fg_dec: Arc<dyn LatentDecoder> = Arc::new(RecordingDec {
            prefix: "FG",
            calls: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            order: order.clone(),
            first_entered: Some(fg_entered.clone()),
            first_release: Some(fg_release.clone()),
        });
        let bg_dec: Arc<dyn LatentDecoder> = Arc::new(RecordingDec {
            prefix: "BG",
            calls: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            order: order.clone(),
            first_entered: None,
            first_release: None,
        });
        let (gate_f, gate_b) = (gate.clone(), gate.clone());
        let fg_handle = std::thread::spawn(move || {
            run_gpu_decode_worker(
                lat_rx,
                pcm_tx,
                fg_dec,
                gate_f,
                t_fg,
                CancelToken::new(),
                CancelToken::new(),
                |_, dst| {
                    dst.fill(0.0);
                    Ok(())
                },
            );
        });
        {
            let (mu, cv) = &*fg_entered;
            let mut g = mu.lock().unwrap();
            while !*g {
                g = cv.wait(g).unwrap();
            }
        }
        let bg_prioritized = PrioritizedDecoder {
            inner: bg_dec,
            gate: gate_b,
            ticket: t_bg,
            cancel: CancelToken::new(),
            local_cancel: CancelToken::new(),
        };
        let bg_handle = std::thread::spawn(move || {
            let mut out = vec![0.0f32; crate::audio::DECODER_SPEC_FLOATS];
            bg_prioritized
                .decode_128(&vec![0.0f32; 128 * LATENT_DIM], &mut out)
                .unwrap();
        });
        wait_for_waiters(&gate, 1);
        {
            let (mu, cv) = &*fg_release;
            *mu.lock().unwrap() = true;
            cv.notify_all();
        }
        fg_handle.join().unwrap();
        bg_handle.join().unwrap();
        let chunks_q: Vec<_> = pcm_rx.into_iter().collect();
        assert_eq!(chunks_q.len(), 2);
        assert!(chunks_q.iter().all(Result::is_ok));
        assert_eq!(*order.lock().unwrap(), vec!["FG1", "FG2", "BG1"]);
        {
            let st = gate.state.lock().unwrap();
            assert!(st.waiters.is_empty() && st.reserved.is_empty() && !st.in_use);
        }

        // (2) Cancelling FG while holding ready reservation unblocks BG promptly.
        let t_fg2 = gate.allocate_ticket();
        let t_bg2 = gate.allocate_ticket();
        let fg2_cancel = CancelToken::new();
        let fg2_res = gate.reserve_ready(t_fg2, &fg2_cancel, &CancelToken::new());
        let (bg2_tx, bg2_rx) = mpsc::channel();
        let gate_b2 = gate.clone();
        let bg2_handle = std::thread::spawn(move || {
            let _g = gate_b2
                .acquire(t_bg2, &CancelToken::new(), &CancelToken::new())
                .unwrap();
            let _ = bg2_tx.send(());
        });
        wait_for_waiters(&gate, 1);
        assert!(
            bg2_rx.recv_timeout(Duration::from_millis(30)).is_err(),
            "BG must stay blocked while lower-ticket FG holds uncancelled ready reservation"
        );
        fg2_cancel.cancel();
        assert!(
            bg2_rx.recv_timeout(Duration::from_millis(500)).is_ok(),
            "BG must unblock promptly once FG reservation is cancelled"
        );
        bg2_handle.join().unwrap();
        drop(fg2_res);
        {
            let st = gate.state.lock().unwrap();
            assert!(st.waiters.is_empty() && st.reserved.is_empty() && !st.in_use);
        }

        // (3) Real production worker backpressure: pre-filled sync_channel(1) forces TrySendError::Full
        //     and blocking pcm_tx.send; BG must acquire decode_128 while FG is blocked, then FG finishes.
        let t_fg3 = gate.allocate_ticket();
        let t_bg3 = gate.allocate_ticket();
        let (lat_tx3, lat_rx3) = mpsc::sync_channel::<LatentStreamMsg>(2);
        lat_tx3.send((vec![0.0f32; 224 * LATENT_DIM], true, Some(0))).unwrap();
        drop(lat_tx3);
        let (pcm_tx3, pcm_rx3) = mpsc::sync_channel::<Result<Vec<f32>, TtsError>>(1);
        // Fill the single PCM slot so FG's first chunk hits TrySendError::Full and blocks.
        pcm_tx3.send(Ok(vec![0.1f32; 4])).unwrap();

        let (bg3_done_tx, bg3_done_rx) = mpsc::channel();
        let fg3_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let fg3_order = Arc::new(Mutex::new(Vec::<String>::new()));
        let fg3_entered = Arc::new((Mutex::new(false), Condvar::new()));
        let fg3_release = Arc::new((Mutex::new(false), Condvar::new()));
        let fg3_dec: Arc<dyn LatentDecoder> = Arc::new(RecordingDec {
            prefix: "FG",
            calls: fg3_calls.clone(),
            order: fg3_order.clone(),
            first_entered: Some(fg3_entered.clone()),
            first_release: Some(fg3_release.clone()),
        });
        let bg3_dec: Arc<dyn LatentDecoder> = Arc::new(RecordingDec {
            prefix: "BG",
            calls: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            order: fg3_order.clone(),
            first_entered: None,
            first_release: None,
        });
        let (gate_f3, gate_b3) = (gate.clone(), gate.clone());
        let fg3_handle = std::thread::spawn(move || {
            run_gpu_decode_worker(
                lat_rx3,
                pcm_tx3,
                fg3_dec,
                gate_f3,
                t_fg3,
                CancelToken::new(),
                CancelToken::new(),
                |_, dst| {
                    dst.fill(0.0);
                    Ok(())
                },
            );
        });
        {
            let (mu, cv) = &*fg3_entered;
            let mut g = mu.lock().unwrap();
            while !*g {
                g = cv.wait(g).unwrap();
            }
        }
        let bg3_pri = PrioritizedDecoder {
            inner: bg3_dec,
            gate: gate_b3,
            ticket: t_bg3,
            cancel: CancelToken::new(),
            local_cancel: CancelToken::new(),
        };
        let bg3_handle = std::thread::spawn(move || {
            let mut out = vec![0.0f32; crate::audio::DECODER_SPEC_FLOATS];
            bg3_pri
                .decode_128(&vec![0.0f32; 128 * LATENT_DIM], &mut out)
                .unwrap();
            let _ = bg3_done_tx.send(());
        });
        wait_for_waiters(&gate, 1);
        {
            let (mu, cv) = &*fg3_release;
            *mu.lock().unwrap() = true;
            cv.notify_all();
        }
        // FG will finish chunk 1 (iSTFT takes longer in debug builds), hit Full on pcm_tx3,
        // yield its reservation, and block. BG must acquire and complete while pcm_rx3 is still full.
        assert!(
            bg3_done_rx.recv_timeout(Duration::from_secs(5)).is_ok(),
            "BG must run while FG is backpressured on blocking pcm_tx.send"
        );
        bg3_handle.join().unwrap();
        // Now drain PCM so FG unblocks and completes chunk 2 cleanly.
        let mut drained = Vec::new();
        while let Ok(item) = pcm_rx3.recv() {
            drained.push(item.unwrap());
        }
        fg3_handle.join().unwrap();
        assert_eq!(drained.len(), 3, "expected 1 pre-filled item + 2 FG PCM chunks");
        assert_eq!(fg3_calls.load(Ordering::SeqCst), 2);
        assert_eq!(*fg3_order.lock().unwrap(), vec!["FG1", "BG1", "FG2"]);
        {
            let st = gate.state.lock().unwrap();
            assert!(st.waiters.is_empty() && st.reserved.is_empty() && !st.in_use);
        }

        // (4) Disconnecting pcm_rx aborts remaining chunks via local_cancel without mutating external cancel.
        let t_fg4 = gate.allocate_ticket();
        let fg4_ext_cancel = CancelToken::new();
        let fg4_local_cancel = CancelToken::new();
        let fg4_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let fg4_dec: Arc<dyn LatentDecoder> = Arc::new(RecordingDec {
            prefix: "FG",
            calls: fg4_calls.clone(),
            order: Arc::new(Mutex::new(Vec::new())),
            first_entered: None,
            first_release: None,
        });
        let (lat_tx4, lat_rx4) = mpsc::sync_channel::<LatentStreamMsg>(2);
        lat_tx4.send((vec![0.0f32; 224 * LATENT_DIM], true, Some(0))).unwrap();
        drop(lat_tx4);
        let (pcm_tx4, pcm_rx4) = mpsc::sync_channel::<Result<Vec<f32>, TtsError>>(1);
        drop(pcm_rx4);
        run_gpu_decode_worker(
            lat_rx4,
            pcm_tx4,
            fg4_dec,
            gate.clone(),
            t_fg4,
            fg4_ext_cancel.clone(),
            fg4_local_cancel.clone(),
            |_, dst| {
                dst.fill(0.0);
                Ok(())
            },
        );
        assert_eq!(
            fg4_calls.load(Ordering::SeqCst),
            1,
            "worker must abort via local_cancel before decoding chunk 2 after PCM disconnect"
        );
        assert!(fg4_local_cancel.is_cancelled());
        assert!(
            !fg4_ext_cancel.is_cancelled(),
            "PCM disconnect must NEVER mutate caller's external CancelToken"
        );
        {
            let st = gate.state.lock().unwrap();
            assert!(st.waiters.is_empty() && st.reserved.is_empty() && !st.in_use);
        }
    }

    fn wait_for_waiters(gate: &GpuDecodeGate, expected: usize) {
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        while gate.state.lock().unwrap().waiters.len() < expected {
            assert!(std::time::Instant::now() < deadline, "timed out waiting for {expected} GPU gate waiters");
            std::thread::yield_now();
        }
    }
}
