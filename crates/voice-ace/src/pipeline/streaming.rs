//! Intra-song and monolithic streaming orchestration with shared GPU drain/abort lifecycle.

use std::{
    cell::{Cell, RefCell},
    sync::{
        atomic::{AtomicU8, Ordering},
        mpsc, Arc,
    },
    thread::{Scope, ScopedJoinHandle},
    time::{Duration, Instant},
};
use voice_contract::{CancelToken, TtsError};
use voice_runtime::LoadedModel;
use crate::{
    assets::AceAssets,
    audio::{LatentDecoder, ACE_CHANNELS, ACE_SAMPLE_RATE, ACE_SAMPLES_PER_LATENT},
    config::{DIT_HIDDEN_DIM, LATENT_DIM, TIME_ROWS},
    dspark::DSPARK_BLOCK_SIZE,
    dspark_flash,
    frontend::prepare_song,
    invalid, select_stage_perf_hints, select_text_perf_hint,
};
use super::{
    flow,
    gpu_gate::{run_gpu_decode_worker, GpuDecodeGate, LatentStreamMsg},
    music,
    npu_decoder::NpuAceDecoder,
    residency::{NpuGroupSlot, NpuStageGuard, PipelineReentrantGuard},
    text_cache::{choose_flow_group, resolve_effective_reference},
    AceDecoderBackend, AceMusicPipeline, AceStreamHooks, ActiveNpuDecoderBytesGuard,
    GeneratedSongInfo, MusicProgress, MusicRequest, MusicStage, StageTimings,
};
use crate::{select_decoder_perf_hint, select_decoder_tail_perf_hint};

struct GpuDrainBridge<'scope, 'a> {
    // Implicit unwind drop order: close `pcm_rx` first to unblock any stalled `pcm_tx.send`,
    // then close `lat_tx` so `lat_rx.recv` exits cleanly, before `gpu_handle` drops.
    pcm_rx: Option<mpsc::Receiver<Result<Vec<f32>, TtsError>>>,
    lat_tx: Option<mpsc::SyncSender<LatentStreamMsg>>,
    gpu_handle: Option<ScopedJoinHandle<'scope, f64>>,
    emitted: Cell<usize>,
    mode_flag: Arc<AtomicU8>,
    last_mode: Cell<u8>,
    on_decoder_mode_256: RefCell<&'a mut dyn FnMut(bool)>,
    cancel: &'a CancelToken,
}

impl<'scope, 'a> GpuDrainBridge<'scope, 'a> {
    #[allow(clippy::too_many_arguments)]
    fn spawn(
        scope: &'scope Scope<'scope, '_>,
        decoder: Arc<dyn LatentDecoder>,
        gpu_gate: Arc<GpuDecodeGate>,
        gpu_ticket: u64,
        seg_id: u64,
        assets: Arc<AceAssets>,
        cancel: &'a CancelToken,
        on_decoder_mode_256: &'a mut dyn FnMut(bool),
    ) -> Self {
        let (lat_tx, lat_rx) = mpsc::sync_channel::<LatentStreamMsg>(2);
        let (pcm_tx, pcm_rx) = mpsc::sync_channel::<Result<Vec<f32>, TtsError>>(4);
        let mode_flag = Arc::new(AtomicU8::new(0));
        let worker_mode_flag = Arc::clone(&mode_flag);
        let worker_cancel = cancel.clone();
        let local_cancel = CancelToken::new();
        let gpu_handle = scope.spawn(move || -> f64 {
            run_gpu_decode_worker(
                lat_rx,
                pcm_tx,
                decoder,
                gpu_gate,
                gpu_ticket,
                seg_id,
                worker_cancel,
                local_cancel,
                Some(worker_mode_flag),
                |f, dst| assets.silence_latent_row(f, dst),
            )
        });
        Self {
            lat_tx: Some(lat_tx),
            pcm_rx: Some(pcm_rx),
            gpu_handle: Some(gpu_handle),
            emitted: Cell::new(0usize),
            mode_flag,
            last_mode: Cell::new(0u8),
            on_decoder_mode_256: RefCell::new(on_decoder_mode_256),
            cancel,
        }
    }

    fn sync_decoder_mode(&self) {
        let cur = self.mode_flag.load(Ordering::Acquire);
        if cur != 0 && cur != self.last_mode.get() {
            self.last_mode.set(cur);
            (self.on_decoder_mode_256.borrow_mut())(cur == 2);
        }
    }

    fn emit_item(
        &self,
        item: Result<Vec<f32>, TtsError>,
        total_samples: usize,
        on_prog: &mut dyn FnMut(MusicProgress),
        on_pcm: &mut dyn FnMut(&[f32]),
    ) -> Result<(), TtsError> {
        let chunk = item?;
        if self.cancel.is_cancelled() { return Err(TtsError::Cancelled); }
        self.sync_decoder_mode();
        on_pcm(&chunk);
        let next_emitted = self.emitted.get() + chunk.len();
        self.emitted.set(next_emitted);
        if self.cancel.is_cancelled() { return Err(TtsError::Cancelled); }
        on_prog(MusicProgress { stage: MusicStage::DecodingAudio, current: next_emitted, total: total_samples });
        Ok(())
    }

    fn drain_ready(
        &self,
        total_samples: usize,
        on_prog: &mut dyn FnMut(MusicProgress),
        on_pcm: &mut dyn FnMut(&[f32]),
    ) -> Result<(), TtsError> {
        self.sync_decoder_mode();
        if let Some(rx) = self.pcm_rx.as_ref() {
            while let Ok(item) = rx.try_recv() {
                self.emit_item(item, total_samples, on_prog, on_pcm)?;
            }
        }
        self.sync_decoder_mode();
        Ok(())
    }

    fn send_latent_msg(
        &self,
        mut pending: Option<LatentStreamMsg>,
        total_samples: usize,
        on_prog: &mut dyn FnMut(MusicProgress),
        on_pcm: &mut dyn FnMut(&[f32]),
    ) -> Result<(), TtsError> {
        let rx = self.pcm_rx.as_ref().ok_or_else(|| TtsError::Internal("PCM channel closed".into()))?;
        let tx = self.lat_tx.as_ref().ok_or_else(|| TtsError::Internal("latent channel closed".into()))?;
        while let Some(msg) = pending.take() {
            if self.cancel.is_cancelled() { return Err(TtsError::Cancelled); }
            self.drain_ready(total_samples, on_prog, on_pcm)?;
            match tx.try_send(msg) {
                Ok(()) => break,
                Err(mpsc::TrySendError::Full(returned)) => {
                    pending = Some(returned);
                    match rx.recv_timeout(Duration::from_millis(2)) {
                        Ok(item) => self.emit_item(item, total_samples, on_prog, on_pcm)?,
                        Err(mpsc::RecvTimeoutError::Timeout) => {}
                        Err(mpsc::RecvTimeoutError::Disconnected) => {
                            return Err(if self.cancel.is_cancelled() {
                                TtsError::Cancelled
                            } else {
                                TtsError::Internal("GPU decoder thread disconnected".into())
                            });
                        }
                    }
                }
                Err(mpsc::TrySendError::Disconnected(_)) => {
                    self.drain_ready(total_samples, on_prog, on_pcm)?;
                    return Err(if self.cancel.is_cancelled() {
                        TtsError::Cancelled
                    } else {
                        TtsError::Internal("GPU decoder thread disconnected".into())
                    });
                }
            }
        }
        self.drain_ready(total_samples, on_prog, on_pcm)?;
        Ok(())
    }

    fn close_latents(&mut self) {
        drop(self.lat_tx.take());
    }

    /// Abort the background GPU worker preserving exact teardown order:
    /// close `lat_tx` -> release `npu_guard` -> drop `pcm_rx` -> join worker thread.
    fn abort_worker(mut self, npu_guard: &mut Option<NpuStageGuard<'_>>) {
        drop(self.lat_tx.take());
        drop(npu_guard.take());
        drop(self.pcm_rx.take());
        if let Some(handle) = self.gpu_handle.take() {
            let _ = handle.join();
        }
    }

    /// Close `lat_tx`, invoke `on_npu_released` while `npu_guard` is still held, release
    /// `npu_guard`, drain remaining PCM chunks, join the GPU worker, and validate sample count.
    fn finish_gpu_drain(
        mut self,
        npu_guard: &mut Option<NpuStageGuard<'_>>,
        latents: &[f32],
        target_samples: usize,
        on_npu_released: &mut dyn FnMut(&[f32]),
        on_progress: &mut dyn FnMut(MusicProgress),
        on_pcm_chunk: &mut dyn FnMut(&[f32]),
    ) -> Result<(usize, f64), TtsError> {
        // `self.resident` is already unlocked; notify listener before releasing `npu_guard`
        // so any waiter awakened by drop(npu_guard) observes published anchors and reuses
        // resident NPU sessions in 0 ms.
        drop(self.lat_tx.take());
        if !self.cancel.is_cancelled() {
            on_npu_released(latents);
        }
        drop(npu_guard.take());

        let mut drain_err: Option<TtsError> = None;
        if let Some(rx) = self.pcm_rx.as_ref() {
            while let Ok(item) = rx.recv() {
                if let Err(err) = self.emit_item(item, target_samples, on_progress, on_pcm_chunk) {
                    drain_err = Some(err);
                    break;
                }
            }
        }
        drop(self.pcm_rx.take());
        let worker_decode_ms = self
            .gpu_handle
            .take()
            .ok_or_else(|| TtsError::Internal("GPU decoder thread handle missing".into()))?
            .join()
            .map_err(|_| TtsError::Internal("GPU decoder thread panicked".into()))?;
        self.sync_decoder_mode();
        if let Some(err) = drain_err {
            return Err(err);
        }
        if self.cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }
        let emitted_samples = self.emitted.get();
        if emitted_samples != target_samples {
            return Err(invalid(format!(
                "decoded sample count mismatch: emitted {emitted_samples} != expected {target_samples}"
            )));
        }
        Ok((emitted_samples, worker_decode_ms))
    }
}

enum SequentialSink<'a> {
    Npu {
        flash: Arc<crate::Flash>,
        decoder: Box<RefCell<NpuAceDecoder>>,
        _bytes_guard: ActiveNpuDecoderBytesGuard<'a>,
    },
    External {
        decoder: Box<RefCell<crate::audio::StreamingLatentDecoder>>,
        assets: &'a AceAssets,
        mode_flag: Arc<AtomicU8>,
        last_mode: Cell<u8>,
        on_decoder_mode_256: RefCell<&'a mut dyn FnMut(bool)>,
    },
}

/// Shared sequential decoder state unifying in-graph NPU decoding and synchronous external
/// decoding (e.g. Apple ANE). Holds `NpuStageGuard` until after the final vocoder tile completes,
/// cancellation is checked, and sample count is validated.
struct SequentialDecoderState<'a> {
    sink: SequentialSink<'a>,
    emitted: Cell<usize>,
    decode_ms: Cell<f64>,
    remaining_skip: Cell<usize>,
    skip_applied: Cell<bool>,
}

impl<'a> SequentialDecoderState<'a> {
    fn new_npu(
        flash: Arc<crate::Flash>,
        decoder: NpuAceDecoder,
        bytes_guard: ActiveNpuDecoderBytesGuard<'a>,
    ) -> Self {
        Self {
            sink: SequentialSink::Npu {
                flash,
                decoder: Box::new(RefCell::new(decoder)),
                _bytes_guard: bytes_guard,
            },
            emitted: Cell::new(0),
            decode_ms: Cell::new(0.0),
            remaining_skip: Cell::new(0),
            skip_applied: Cell::new(false),
        }
    }

    fn new_external(
        ext_dec: Arc<dyn LatentDecoder>,
        assets: &'a AceAssets,
        on_decoder_mode_256: &'a mut dyn FnMut(bool),
    ) -> Self {
        let mode_flag = Arc::new(AtomicU8::new(0));
        let mut sdec = crate::audio::StreamingLatentDecoder::new(ext_dec);
        sdec.set_mode_observer(mode_flag.clone());
        Self {
            sink: SequentialSink::External {
                decoder: Box::new(RefCell::new(sdec)),
                assets,
                mode_flag,
                last_mode: Cell::new(0),
                on_decoder_mode_256: RefCell::new(on_decoder_mode_256),
            },
            emitted: Cell::new(0),
            decode_ms: Cell::new(0.0),
            remaining_skip: Cell::new(0),
            skip_applied: Cell::new(false),
        }
    }

    fn sync_mode(&self) {
        if let SequentialSink::External {
            mode_flag,
            last_mode,
            on_decoder_mode_256,
            ..
        } = &self.sink
        {
            let cur = mode_flag.load(Ordering::Acquire);
            if cur != 0 && cur != last_mode.get() {
                last_mode.set(cur);
                (on_decoder_mode_256.borrow_mut())(cur == 2);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn push_window(
        &self,
        latents: &[f32],
        is_final: bool,
        skip_opt: Option<usize>,
        total_samples: usize,
        dec_perf: voice_runtime::PerfHint,
        tail_perf: voice_runtime::PerfHint,
        cancel: &CancelToken,
        on_prog: &mut dyn FnMut(MusicProgress),
        on_pcm: &mut dyn FnMut(&[f32]),
    ) -> Result<(), TtsError> {
        let mut cb_err: Option<TtsError> = None;
        let mut emit_chunk = |chunk: &[f32]| {
            if cb_err.is_some() {
                return;
            }
            if cancel.is_cancelled() {
                cb_err = Some(TtsError::Cancelled);
                return;
            }
            let rem = self.remaining_skip.get();
            let slice = if rem >= chunk.len() {
                self.remaining_skip.set(rem - chunk.len());
                return;
            } else if rem > 0 {
                self.remaining_skip.set(0);
                &chunk[rem..]
            } else {
                chunk
            };
            if slice.is_empty() {
                return;
            }
            // Notify actual external decoder mode strictly BEFORE emitting the first PCM chunk.
            self.sync_mode();
            on_pcm(slice);
            let next_emitted = self.emitted.get() + slice.len();
            self.emitted.set(next_emitted);
            if cancel.is_cancelled() {
                cb_err = Some(TtsError::Cancelled);
                return;
            }
            on_prog(MusicProgress {
                stage: MusicStage::DecodingAudio,
                current: next_emitted,
                total: total_samples,
            });
        };

        let t_d = Instant::now();
        let res = match &self.sink {
            SequentialSink::Npu { flash, decoder, .. } => {
                flash.set_perf_hint(dec_perf);
                let mut dec = decoder.borrow_mut();
                dec.set_stage_perf_hints(dec_perf, tail_perf);
                if let Some(skip) = skip_opt {
                    if !self.skip_applied.replace(true) {
                        dec.set_initial_skip_samples(skip);
                    }
                }
                dec.push_finalized_latents(&**flash, latents, is_final, cancel, &mut emit_chunk)
            }
            SequentialSink::External { decoder, assets, .. } => {
                if let Some(skip) = skip_opt {
                    if !self.skip_applied.replace(true) {
                        self.remaining_skip.set(skip);
                    }
                }
                let mut dec = decoder.borrow_mut();
                dec.push_finalized_latents(
                    latents,
                    is_final,
                    |idx, dst| assets.silence_latent_row(idx, dst),
                    cancel,
                    &mut emit_chunk,
                )
            }
        };
        self.sync_mode();
        self.decode_ms.set(self.decode_ms.get() + t_d.elapsed().as_secs_f64() * 1000.0);
        if let Some(err) = cb_err {
            return Err(err);
        }
        res
    }

    fn abort(self, npu_guard: &mut Option<NpuStageGuard<'_>>) {
        drop(npu_guard.take());
    }

    fn finish(
        self,
        npu_guard: &mut Option<NpuStageGuard<'_>>,
        latents: &[f32],
        target_samples: usize,
        cancel: &CancelToken,
        on_npu_released: &mut dyn FnMut(&[f32]),
    ) -> Result<(usize, f64), TtsError> {
        self.sync_mode();
        if cancel.is_cancelled() {
            drop(npu_guard.take());
            return Err(TtsError::Cancelled);
        }
        let got = self.emitted.get();
        if got != target_samples {
            drop(npu_guard.take());
            return Err(invalid(format!(
                "decoded sample count mismatch: emitted {got} != expected {target_samples}"
            )));
        }
        // Release the primary accelerator lease ONLY AFTER the final vocoder tile completes,
        // cancellation is checked, and sample count is validated.
        on_npu_released(latents);
        drop(npu_guard.take());
        Ok((got, self.decode_ms.get()))
    }
}

struct FlowSlotRequest<'a> {
    cfg: &'a crate::config::AceConfig,
    shard_refs: &'a [&'a str],
    shards: &'a flow::FlowShards,
    prompt_proj: &'a [f32],
    lyrics_proj: &'a [f32],
    use_short_dit: bool,
    music_tokens: &'a [usize],
    seed: u64,
    effective_ref: Option<&'a [f32]>,
    flow_perf: voice_runtime::PerfHint,
    seg_id: u64,
}

type FlowStepHook<'a> =
    &'a mut dyn FnMut(&mut dyn FnMut(MusicProgress), &mut dyn FnMut(&[f32])) -> Result<(), TtsError>;
type FlowWindowHook<'a> = &'a mut dyn FnMut(
    &[f32],
    usize,
    bool,
    &mut dyn FnMut(MusicProgress),
    &mut dyn FnMut(&[f32]),
) -> Result<(), TtsError>;

impl AceMusicPipeline {
    #[allow(clippy::too_many_arguments)]
    fn render_flow_slot_with_window_hook(
        &self,
        flow_req: &FlowSlotRequest<'_>,
        cancel: &CancelToken,
        on_progress: &mut dyn FnMut(MusicProgress),
        on_pcm_chunk: &mut dyn FnMut(&[f32]),
        mut on_step: Option<FlowStepHook<'_>>,
        on_window: FlowWindowHook<'_>,
    ) -> Result<Vec<f32>, TtsError> {
        let has_step = on_step.is_some();
        self.with_resident_slot(
            flow_req.cfg,
            NpuGroupSlot::Flow,
            flow_req.shard_refs,
            flow_req.flow_perf,
            cancel,
            |m| {
                let prog_cell = RefCell::new(&mut *on_progress);
                let pcm_cell = RefCell::new(&mut *on_pcm_chunk);
                let mut flow_prog = |cur, tot| {
                    (prog_cell.borrow_mut())(MusicProgress {
                        stage: MusicStage::RenderingFlow,
                        current: cur,
                        total: tot,
                    });
                };
                let mut on_win = |finalized: &[f32], fin_frames: usize, is_final: bool| {
                    on_window(
                        finalized,
                        fin_frames,
                        is_final,
                        *prog_cell.borrow_mut(),
                        *pcm_cell.borrow_mut(),
                    )
                };
                let mut flow_step = || -> Result<(), TtsError> {
                    match on_step.as_deref_mut() {
                        Some(f) => f(*prog_cell.borrow_mut(), *pcm_cell.borrow_mut()),
                        None => Ok(()),
                    }
                };
                let target = flow::FlowRenderTarget {
                    model: m,
                    assets: &self.assets,
                    cfg: flow_req.cfg,
                    prompt_proj: flow_req.prompt_proj,
                    lyrics_proj: flow_req.lyrics_proj,
                    use_short_dit: flow_req.use_short_dit,
                    shards: flow_req.shards,
                };
                let mut callbacks = flow::FlowCallbacks {
                    on_progress: Some(&mut flow_prog),
                    on_step: has_step
                        .then_some(&mut flow_step as &mut dyn FnMut() -> Result<(), TtsError>),
                };
                flow::render_multi_window_latents_streaming_with_shards(
                    &target,
                    flow_req.music_tokens,
                    flow_req.seed,
                    flow_req.effective_ref,
                    &mut callbacks,
                    &mut on_win,
                    flow_req.seg_id,
                    cancel,
                )
            },
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn start_dspark_session_cached<'a>(
        &'a self,
        lm_flash: &'a Arc<crate::Flash>,
        cfg: &'a crate::config::AceConfig,
        markov: &crate::dspark::MarkovHead,
        lm_prefix_ids: &[u32],
        target_frames: usize,
        seed: u64,
        sample_params: crate::music::SampleParams,
        seg_id: u64,
        align_collector: Option<super::align::AlignAttnCollector>,
        cancel: &CancelToken,
    ) -> Result<(dspark_flash::FlashDsparkBackend<'a>, crate::dspark::DsparkSession), TtsError> {
        let align_target = align_collector
            .as_ref()
            .map(|c| (music::shard_ids()[c.shard_idx], c.prefix_cap));
        let prefill_key = dspark_flash::PrefixPrefillKey::from_run_with_align(
            cfg,
            &self.assets,
            lm_prefix_ids,
            align_target,
        );
        let mut cache_slot = self.take_lm_prefix_cache(lm_flash, &prefill_key);
        let start_res = dspark_flash::start_dspark_flash_session_with_cache_and_align(
            lm_flash,
            &self.assets,
            cfg,
            markov,
            lm_prefix_ids,
            target_frames,
            seed,
            sample_params,
            &mut cache_slot,
            seg_id,
            align_collector,
            cancel,
        );
        match start_res {
            Ok((backend, session, _cache_hit)) => {
                self.restore_lm_prefix_cache(lm_flash, cache_slot);
                Ok((backend, session))
            }
            Err(err) => {
                if matches!(err, TtsError::Cancelled) && lm_flash.is_healthy() {
                    self.restore_lm_prefix_cache(lm_flash, cache_slot);
                } else {
                    drop(cache_slot);
                }
                Err(err)
            }
        }
    }

    pub(super) fn generate_streaming_inner(
        &self,
        req: &MusicRequest,
        cancel: &CancelToken,
        hooks: &mut AceStreamHooks<'_>,
    ) -> Result<GeneratedSongInfo, TtsError> {
        let mut default_ref = || req.initial_reference_latents.clone();
        let mut noop_npu = |_: &[f32]| {};
        let mut noop_mode = |_: bool| {};
        let resolve_reference: &mut dyn FnMut() -> Option<Vec<f32>> =
            match hooks.resolve_reference.as_deref_mut() {
                Some(f) => f,
                None => &mut default_ref,
            };
        let on_progress: &mut dyn FnMut(MusicProgress) = &mut *hooks.on_progress;
        let on_pcm_chunk: &mut dyn FnMut(&[f32]) = &mut *hooks.on_pcm_chunk;
        let on_npu_released: &mut dyn FnMut(&[f32]) = match hooks.on_npu_released.as_deref_mut() {
            Some(f) => f,
            None => &mut noop_npu,
        };
        let on_decoder_mode_256: &mut dyn FnMut(bool) =
            match hooks.on_decoder_mode_256.as_deref_mut() {
                Some(f) => f,
                None => &mut noop_mode,
            };
        let mut noop_align = |_: &voice_align::lyric_align::LyricAlignmentTimeline| {};
        let on_lyric_alignment: &mut dyn FnMut(&voice_align::lyric_align::LyricAlignmentTimeline) =
            match hooks.on_lyric_alignment.as_deref_mut() {
                Some(f) => f,
                None => &mut noop_align,
            };
        let _reentrant = PipelineReentrantGuard::enter(self)?;
        let mut npu_guard = Some(self.npu_gate.acquire(cancel)?);
        let gpu_ticket = self.gpu_gate.allocate_ticket();
        let resolved_reference = resolve_reference();
        let (t_total, cfg) = (Instant::now(), self.effective_config(req)?);
        req.sample_params.validate()?;
        if cancel.is_cancelled() { return Err(TtsError::Cancelled); }
        let max_frames = cfg.capacity.min(cfg.frames.saturating_mul(16)).max(cfg.frames);
        let prepared = prepare_song(&req.prompt, self.assets.tokenizer(), self.assets.special_tokens(), &cfg, max_frames)?;
        let (p_len, l_len) = (prepared.prompt_ids.len(), prepared.lyrics_ids.len());
        let text_perf = select_text_perf_hint();
        let cur_thermal = self.current_thermal();
        let (lm_perf, flow_perf) = select_stage_perf_hints(req.is_background, cur_thermal);
        let prof = crate::perf::enabled();
        let seg_id = crate::perf::next_run_id();
        if prof {
            let dec_perf_init = select_decoder_perf_hint(req.is_background, cur_thermal);
            let dec_backend_name = match &self.decoder_backend {
                AceDecoderBackend::Npu(_) => "npu",
                AceDecoderBackend::External(dec) if dec.prefers_sequential_decode() => "sync_ext",
                AceDecoderBackend::External(_) | AceDecoderBackend::Vulkan { .. } => "gpu",
            };
            let bg = u8::from(req.is_background);
            let therm = cur_thermal as u8;
            let lm_p = crate::perf::perf_hint_id(lm_perf);
            let dit_p = crate::perf::perf_hint_id(flow_perf);
            let dec_p = crate::perf::perf_hint_id(dec_perf_init);
            let frames = prepared.target_frames;
            crate::perf::emit(|| {
                format!(
                    "ev=seg_start t_ms={} seg={seg_id} bg={bg} thermal={therm} lm_perf={lm_p} dit_perf={dit_p} dec_perf={dec_p} dec_backend={dec_backend_name} frames={frames}",
                    crate::perf::mono_ms(),
                )
            });
        }
        // Stage 1: EncodingText with 4-entry LRU cache (lyrics0/1 then prompt0/1 on miss).
        let ((prompt_proj, lyrics_proj), text_ms) =
            self.ensure_text_cond(&cfg, &prepared, text_perf, cancel, on_progress)?;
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

        // Extract active decoder backend once for this invocation.
        let (npu_meta_opt, ext_decoder_opt) = match &self.decoder_backend {
            AceDecoderBackend::Npu(meta) => (Some(meta.as_ref().clone()), None),
            AceDecoderBackend::External(dec) => (None, Some(dec.clone())),
            AceDecoderBackend::Vulkan { .. } => (None, Some(self.resolve_external_decoder()?)),
        };

        // Fast path: Intra-song multi-window streaming LM <-> DiT when dual (or triple) residency holds.
        let residency_allows_stream = self
            .resident
            .lock()
            .map(|g| {
                if npu_meta_opt.is_some() {
                    g.dual_residency_enabled && g.triple_residency_enabled
                } else {
                    g.dual_residency_enabled
                }
            })
            .unwrap_or(false);
        let can_stream_intra_song = use_dspark
            && prepared.target_frames > cfg.frames
            && cfg.varlen
            && residency_allows_stream;

        if can_stream_intra_song {
            let markov = markov_opt.expect("markov checked when dspark is enabled");
            let (_use_short_dit, flow_shards, flow_frames, dit_seq, eff_text_budget) =
                choose_flow_group(&cfg, p_len, l_len, None, resolved_reference.as_deref());
            let flow_shard_refs = flow_shards.as_refs();
            let resident_group = if let Some(ref npu_meta) = npu_meta_opt {
                let dec_perf = select_decoder_perf_hint(req.is_background, self.current_thermal());
                let dec_ids = npu_meta.subgraph_ids();
                self.ensure_triple_resident_unlocked(
                    &cfg,
                    &dspark_flash::DSPARK_SHARD_IDS,
                    &flow_shard_refs,
                    &dec_ids,
                    lm_perf,
                    flow_perf,
                    dec_perf,
                    cancel,
                )?
                .map(|(lm, flow, dec)| (lm, flow, Some(dec)))
            } else {
                self.ensure_dual_resident_unlocked(
                    &cfg,
                    &dspark_flash::DSPARK_SHARD_IDS,
                    &flow_shard_refs,
                    lm_perf,
                    flow_perf,
                    cancel,
                )?
                .map(|(lm, flow)| (lm, flow, None))
            };
            if let Some((lm_flash, flow_flash, dec_flash_opt)) = resident_group {
                let pad_left = eff_text_budget - (p_len + l_len);
                let max_overlap = flow::window_overlap(flow_frames);
                let redo_cap = max_overlap.min(flow::window_redo(flow_frames));
                struct IntraStreamOut {
                    music_tokens: Vec<usize>,
                    latents: Vec<f32>,
                    emitted_samples: usize,
                    prefill_ms: f64,
                    lm_ms: f64,
                    flow_ms: f64,
                    decode_ms: f64,
                    lyric_alignment: Option<voice_align::lyric_align::LyricAlignmentTimeline>,
                }
                let stream_res = std::thread::scope(|scope| -> Result<IntraStreamOut, TtsError> {
                    enum StreamOut<'scope, 'a> {
                        AsyncGpu(GpuDrainBridge<'scope, 'a>),
                        Sequential(SequentialDecoderState<'a>),
                    }
                    impl StreamOut<'_, '_> {
                        fn drain_ready(
                            &self,
                            total_samples: usize,
                            on_prog: &mut dyn FnMut(MusicProgress),
                            on_pcm: &mut dyn FnMut(&[f32]),
                        ) -> Result<(), TtsError> {
                            match self {
                                Self::AsyncGpu(bridge) => bridge.drain_ready(total_samples, on_prog, on_pcm),
                                Self::Sequential(_) => Ok(()),
                            }
                        }

                        #[allow(clippy::too_many_arguments)]
                        fn push_window(
                            &self,
                            latents: &[f32],
                            is_final: bool,
                            skip_opt: Option<usize>,
                            total_samples: usize,
                            dec_perf: voice_runtime::PerfHint,
                            tail_perf: voice_runtime::PerfHint,
                            cancel: &CancelToken,
                            on_prog: &mut dyn FnMut(MusicProgress),
                            on_pcm: &mut dyn FnMut(&[f32]),
                        ) -> Result<(), TtsError> {
                            match self {
                                Self::AsyncGpu(bridge) => bridge.send_latent_msg(
                                    Some((latents.to_vec(), is_final, skip_opt)),
                                    total_samples,
                                    on_prog,
                                    on_pcm,
                                ),
                                Self::Sequential(state) => state.push_window(
                                    latents,
                                    is_final,
                                    skip_opt,
                                    total_samples,
                                    dec_perf,
                                    tail_perf,
                                    cancel,
                                    on_prog,
                                    on_pcm,
                                ),
                            }
                        }

                        fn abort(self, npu_guard: &mut Option<NpuStageGuard<'_>>) {
                            match self {
                                Self::AsyncGpu(bridge) => bridge.abort_worker(npu_guard),
                                Self::Sequential(state) => state.abort(npu_guard),
                            }
                        }

                        #[allow(clippy::too_many_arguments)]
                        fn finish(
                            self,
                            npu_guard: &mut Option<NpuStageGuard<'_>>,
                            latents: &[f32],
                            target_samples: usize,
                            cancel: &CancelToken,
                            on_npu_released: &mut dyn FnMut(&[f32]),
                            on_progress: &mut dyn FnMut(MusicProgress),
                            on_pcm_chunk: &mut dyn FnMut(&[f32]),
                        ) -> Result<(usize, f64), TtsError> {
                            match self {
                                Self::AsyncGpu(bridge) => bridge.finish_gpu_drain(
                                    npu_guard,
                                    latents,
                                    target_samples,
                                    on_npu_released,
                                    on_progress,
                                    on_pcm_chunk,
                                ),
                                Self::Sequential(state) => state.finish(
                                    npu_guard,
                                    latents,
                                    target_samples,
                                    cancel,
                                    on_npu_released,
                                ),
                            }
                        }
                    }

                    let dec_flash_for_evict = dec_flash_opt.clone();
                    let stream_out = match (dec_flash_opt, npu_meta_opt.as_ref(), ext_decoder_opt.as_ref()) {
                        (Some(dec_flash), Some(npu_meta), _) => {
                            on_decoder_mode_256(false);
                            let mut npu_dec = NpuAceDecoder::new(npu_meta.clone(), 0)?;
                            npu_dec.set_seg_id(seg_id);
                            let bytes_guard = ActiveNpuDecoderBytesGuard::acquire(
                                &self.active_npu_decoder_bytes,
                                npu_dec.estimated_rss_bytes(),
                            );
                            StreamOut::Sequential(SequentialDecoderState::new_npu(
                                dec_flash,
                                npu_dec,
                                bytes_guard,
                            ))
                        }
                        (_, _, Some(ext_dec)) if ext_dec.prefers_sequential_decode() => {
                            StreamOut::Sequential(SequentialDecoderState::new_external(
                                ext_dec.clone(),
                                &self.assets,
                                on_decoder_mode_256,
                            ))
                        }
                        (_, _, Some(ext_dec)) => StreamOut::AsyncGpu(GpuDrainBridge::spawn(
                            scope, ext_dec.clone(), self.gpu_gate.clone(), gpu_ticket, seg_id, self.assets.clone(), cancel, on_decoder_mode_256,
                        )),
                        _ => return Err(TtsError::Internal("no active decoder backend".into())),
                    };
                    let target_samples_cell = Cell::new(prepared.target_frames.saturating_mul(samples_per_latent_f32));

                    if let Err(err) = flow_flash.verify_bound_assets(&cfg, &self.assets) {
                        if !matches!(err, TtsError::Cancelled) || !flow_flash.is_healthy() {
                            self.evict_slot_and_unhealthy_other(NpuGroupSlot::Flow, &flow_flash);
                        }
                        stream_out.abort(&mut npu_guard);
                        return Err(err);
                    }

                    let t_prefill = Instant::now();
                    let align_col = match super::align::AlignAttnCollector::try_new(
                        &cfg,
                        &lm_flash,
                        prepared.lyric_align.as_ref(),
                    ) {
                        Ok(c) => c,
                        Err(err) => {
                            stream_out.abort(&mut npu_guard);
                            return Err(err);
                        }
                    };
                    let start_res = self.start_dspark_session_cached(
                        &lm_flash, &cfg, markov, &prepared.lm_prefix_ids,
                        prepared.target_frames, req.seed, req.sample_params, seg_id, align_col, cancel,
                    );
                    let (mut lm_backend, mut lm_session) = match start_res {
                        Ok(pair) => pair,
                        Err(err) => {
                            if !matches!(err, TtsError::Cancelled) || !lm_flash.is_healthy() {
                                self.evict_slot_and_unhealthy_other(NpuGroupSlot::Lm, &lm_flash);
                            }
                            stream_out.abort(&mut npu_guard);
                            return Err(err);
                        }
                    };
                    let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;
                    let mut lm_ms_acc = prefill_ms;
                    let mut flow_ms_acc = 0.0f64;
                    let mut win_idx = 0usize;
                    let mut lm_perf_buf = crate::perf::LmWinPerf::default();
                    let mut dit_perf_buf = crate::perf::DitWinPerf::default();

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
                    let nfe_per_window = match cfg.effective_solver().and_then(|s| s.nfe_per_window()) {
                        Ok(v) => v,
                        Err(err) => {
                            drop(lm_backend);
                            stream_out.abort(&mut npu_guard);
                            return Err(err);
                        }
                    };
                    let total_nfe_steps = match est_windows.checked_mul(nfe_per_window) {
                        Some(v) => v,
                        None => {
                            drop(lm_backend);
                            stream_out.abort(&mut npu_guard);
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
                    let mut lyric_alignment: Option<voice_align::lyric_align::LyricAlignmentTimeline> = None;
                    let mut emit_align_if_done = |sess: &mut crate::dspark::DsparkSession,
                                                    eff_skip: usize|
                     -> Result<(), TtsError> {
                        if lyric_alignment.is_none() {
                            if let (Some(col), Some(la), Some(meta)) = (
                                sess.take_align_collector(),
                                prepared.lyric_align.as_ref(),
                                cfg.align_attn.as_ref(),
                            ) {
                                if cancel.is_cancelled() {
                                    return Err(TtsError::Cancelled);
                                }
                                lyric_alignment = col.finish_with_skip(la, meta, eff_skip);
                                if cancel.is_cancelled() {
                                    return Err(TtsError::Cancelled);
                                }
                                if let Some(ref tl) = lyric_alignment {
                                    on_lyric_alignment(tl);
                                }
                            }
                        }
                        Ok(())
                    };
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
                            let (step_lm_perf, _) = select_stage_perf_hints(req.is_background, self.current_thermal());
                            lm_flash.set_perf_hint(step_lm_perf);
                            let t_w = Instant::now();
                            let prog_cell = RefCell::new(&mut *on_progress);
                            let pcm_cell = RefCell::new(&mut *on_pcm_chunk);
                            let mut lm_prog = |cur, tot| {
                                (prog_cell.borrow_mut())(MusicProgress { stage: MusicStage::ComposingLm, current: cur, total: tot });
                            };
                            let mut lm_step = || -> Result<(), TtsError> {
                                stream_out.drain_ready(target_samples_cell.get(), *prog_cell.borrow_mut(), *pcm_cell.borrow_mut())
                            };
                            lm_perf_buf.reset();
                            let lm_res = lm_session.step_until_profiled(
                                &mut lm_backend,
                                markov,
                                want_end,
                                req.sample_params,
                                Some(&mut lm_prog),
                                Some(&mut lm_step),
                                prof.then_some(&mut lm_perf_buf),
                                cancel,
                            );
                            match lm_res {
                                Ok(done) => lm_done = done,
                                Err(err) => { loop_err = Some(err); break; }
                            }
                            if prof {
                                lm_perf_buf.emit_win(seg_id, win_idx);
                            }
                            lm_ms_acc += t_w.elapsed().as_secs_f64() * 1000.0;
                            let drain_res = stream_out.drain_ready(
                                target_samples_cell.get(),
                                *prog_cell.borrow_mut(),
                                *pcm_cell.borrow_mut(),
                            );
                            if let Err(err) = drain_res {
                                loop_err = Some(err);
                                break;
                            }
                        }
                        if cancel.is_cancelled() {
                            loop_err = Some(TtsError::Cancelled);
                            break;
                        }
                        let lm_len = lm_session.tokens().len();
                        if first_window {
                            if lm_len < 2 {
                                loop_err = Some(invalid("music LM emitted fewer than 2 tokens"));
                                break;
                            }
                            // P2 #1: Bound actual rolling ref against lm_len (NOT target_frames)
                            // so keep_frames <= final_tokens / 2 even on oversized ref + early EOS.
                            if let Some((ref_slice, ref_frames)) = resolve_effective_reference(
                                resolved_reference.as_deref(),
                                lm_len,
                                flow_frames,
                                redo_cap,
                            ) {
                                retained.extend_from_slice(ref_slice);
                                rendered = ref_frames;
                                skip_frames = ref_frames;
                            }
                            initial_skip_samples = skip_frames.saturating_mul(samples_per_latent_f32);
                            let est_total = if lm_done { lm_len } else { prepared.target_frames };
                            target_samples_cell.set(est_total.saturating_sub(skip_frames).saturating_mul(samples_per_latent_f32));
                            if lm_done {
                                if let Err(err) = emit_align_if_done(&mut lm_session, skip_frames) {
                                    loop_err = Some(err);
                                    break;
                                }
                                ctx.total_nfe_steps = done_nfe_steps + count_remaining_windows(rendered, lm_len) * nfe_per_window;
                            } else if rendered != tentative_ref {
                                ctx.total_nfe_steps = done_nfe_steps + count_remaining_windows(rendered, prepared.target_frames) * nfe_per_window;
                            }
                            on_progress(MusicProgress { stage: MusicStage::RenderingFlow, current: 0, total: ctx.total_nfe_steps });
                        } else if lm_done {
                            if let Err(err) = emit_align_if_done(&mut lm_session, skip_frames) {
                                loop_err = Some(err);
                                break;
                            }
                            target_samples_cell.set(lm_len.saturating_sub(skip_frames).saturating_mul(samples_per_latent_f32));
                            // P2 #2: EOS at exact window boundary (0 new tokens) -> skip redundant DiT render.
                            if lm_len <= rendered {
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
                                let cur_th = self.current_thermal();
                                let dec_perf = select_decoder_perf_hint(req.is_background, cur_th);
                                let tail_perf = select_decoder_tail_perf_hint(
                                    npu_meta_opt.as_ref().is_some_and(|m| m.tail.micro_kernel.is_some()),
                                    cur_th as u8,
                                );
                                if let Err(err) = stream_out.push_window(
                                    &retained[..lm_len * LATENT_DIM],
                                    true,
                                    skip_opt,
                                    target_samples_cell.get(),
                                    dec_perf,
                                    tail_perf,
                                    cancel,
                                    &mut *on_progress,
                                    &mut *on_pcm_chunk,
                                ) {
                                    loop_err = Some(err);
                                }
                                break;
                            }
                            ctx.total_nfe_steps = done_nfe_steps + count_remaining_windows(rendered, lm_len) * nfe_per_window;
                        }
                        let lm_tokens = lm_session.tokens();

                        // Exact same window geometry as flow.rs for BOTH Window 1 and subsequent windows.
                        let overlap = rendered.min(max_overlap);
                        let start = rendered - overlap;
                        let end = (start + flow_frames).min(lm_tokens.len());
                        let redo = overlap.min(redo_cap);
                        let (_, step_flow_perf) = select_stage_perf_hints(req.is_background, self.current_thermal());
                        flow_flash.set_perf_hint(step_flow_perf);
                        let t_f = Instant::now();
                        let prog_cell = RefCell::new(&mut *on_progress);
                        let pcm_cell = RefCell::new(&mut *on_pcm_chunk);
                        let mut flow_prog = |cur, tot| {
                            (prog_cell.borrow_mut())(MusicProgress { stage: MusicStage::RenderingFlow, current: cur, total: tot });
                        };
                        let mut flow_step = || -> Result<(), TtsError> {
                            stream_out.drain_ready(target_samples_cell.get(), *prog_cell.borrow_mut(), *pcm_cell.borrow_mut())
                        };
                        dit_perf_buf.reset();
                        let mut scratch = flow::FlowScratch {
                            step_in: &mut step_in,
                            dit_in: &mut dit_in,
                            done_nfe_steps: &mut done_nfe_steps,
                            perf: prof.then_some(&mut dit_perf_buf),
                        };
                        let mut callbacks = flow::FlowCallbacks {
                            on_progress: Some(&mut flow_prog),
                            on_step: Some(&mut flow_step),
                        };
                        let win_lat = match flow::render_flow_window(
                            &ctx,
                            &lm_tokens[start..end],
                            &retained[start * LATENT_DIM..],
                            redo,
                            &mut scratch,
                            &mut callbacks,
                            cancel,
                        ) {
                            Ok(v) => v,
                            Err(err) => { loop_err = Some(err); break; }
                        };
                        if prof {
                            dit_perf_buf.emit_win(seg_id, win_idx);
                        }
                        win_idx += 1;
                        flow_ms_acc += t_f.elapsed().as_secs_f64() * 1000.0;
                        retained.truncate(start * LATENT_DIM);
                        retained.extend_from_slice(&win_lat);
                        rendered = end;
                        first_window = false;
                        let is_final = lm_done && end == lm_tokens.len();
                        let finalized_frames = if is_final { lm_tokens.len() } else { end.saturating_sub(redo_cap) };
                        if is_final || finalized_frames > 0 {
                            let skip_opt = if !initial_skip_sent {
                                initial_skip_sent = true;
                                Some(initial_skip_samples)
                            } else {
                                None
                            };
                            let cur_th = self.current_thermal();
                            let dec_perf = select_decoder_perf_hint(req.is_background, cur_th);
                            let tail_perf = select_decoder_tail_perf_hint(
                                npu_meta_opt.as_ref().is_some_and(|m| m.tail.micro_kernel.is_some()),
                                cur_th as u8,
                            );
                            if let Err(err) = stream_out.push_window(
                                &retained[..finalized_frames * LATENT_DIM],
                                is_final,
                                skip_opt,
                                target_samples_cell.get(),
                                dec_perf,
                                tail_perf,
                                cancel,
                                *prog_cell.borrow_mut(),
                                *pcm_cell.borrow_mut(),
                            ) {
                                loop_err = Some(err);
                                break;
                            }
                        }
                        if is_final {
                            break;
                        }
                    }

                    drop(lm_backend);
                    // Evict any slot that hit a non-Cancelled error or became unhealthy.
                    // Clean cancellation preserves healthy resident LM/Flow/Dec sessions for reuse.
                    let non_cancel_err = loop_err.as_ref().is_some_and(|e| !matches!(e, TtsError::Cancelled));
                    if non_cancel_err || !lm_flash.is_healthy() {
                        self.evict_slot_if_same(NpuGroupSlot::Lm, &lm_flash);
                    }
                    if non_cancel_err || !flow_flash.is_healthy() {
                        self.evict_slot_if_same(NpuGroupSlot::Flow, &flow_flash);
                    }
                    if let Some(ref dec_flash) = dec_flash_for_evict {
                        if non_cancel_err || !dec_flash.is_healthy() {
                            self.evict_slot_if_same(NpuGroupSlot::Dec, dec_flash);
                        }
                    }
                    if let Some(err) = loop_err {
                        stream_out.abort(&mut npu_guard);
                        return Err(err);
                    }
                    let music_tokens = lm_session.into_result().tokens;
                    retained.truncate(music_tokens.len() * LATENT_DIM);
                    let final_target_samples = music_tokens
                        .len()
                        .checked_sub(skip_frames)
                        .and_then(|n| n.checked_mul(samples_per_latent_f32))
                        .ok_or_else(|| invalid("target_samples overflow"))?;

                    let mut emit_release = |lat: &[f32]| {
                        crate::perf::emit(|| {
                            format!("ev=npu_release t_ms={} seg={seg_id}", crate::perf::mono_ms())
                        });
                        on_npu_released(lat);
                    };
                    let (emitted_samples, worker_decode_ms) = stream_out.finish(
                        &mut npu_guard,
                        &retained,
                        final_target_samples,
                        cancel,
                        &mut emit_release,
                        on_progress,
                        on_pcm_chunk,
                    )?;
                    Ok(IntraStreamOut {
                        music_tokens,
                        latents: retained,
                        emitted_samples,
                        prefill_ms,
                        lm_ms: lm_ms_acc,
                        flow_ms: flow_ms_acc,
                        decode_ms: worker_decode_ms,
                        lyric_alignment,
                    })
                })?;

                let timings = StageTimings {
                    text_ms,
                    lm_ms: stream_res.lm_ms,
                    flow_ms: stream_res.flow_ms,
                    decode_ms: stream_res.decode_ms,
                    total_ms: t_total.elapsed().as_secs_f64() * 1000.0,
                };
                let prefill_ms = stream_res.prefill_ms;
                let emitted = stream_res.emitted_samples;
                crate::perf::emit(|| {
                    format!(
                        "ev=seg_end t_ms={} seg={seg_id} wall_ms={:.2} prefill_ms={prefill_ms:.2} lm_ms={:.2} dit_ms={:.2} dec_ms={:.2} pcm_samples={emitted}",
                        crate::perf::mono_ms(),
                        timings.total_ms,
                        timings.lm_ms,
                        timings.flow_ms,
                        timings.decode_ms,
                    )
                });
                return Ok(GeneratedSongInfo {
                    sample_rate: ACE_SAMPLE_RATE, channels: ACE_CHANNELS, frames: stream_res.music_tokens.len(),
                    total_samples: stream_res.emitted_samples, music_tokens: stream_res.music_tokens,
                    latents: stream_res.latents, timings, resolved_language: prepared.resolved_language,
                    lyric_alignment: stream_res.lyric_alignment,
                });
            }
            // Dual/triple residency fell back to single-group: run monolithic LM-then-DiT.
        }

        // Monolithic path: Stage 2 (ComposingLm) then Stage 3 (RenderingFlow || DecodingAudio).
        let t_lm = Instant::now();
        let (lm_perf, _) = select_stage_perf_hints(req.is_background, self.current_thermal());
        let mut prefill_ms = 0.0f64;
        let (music_tokens, raw_align_col) = if use_dspark {
            let markov = markov_opt.expect("markov checked when dspark is enabled");
            let (res, col) = self.with_resident_slot_arc(&cfg, NpuGroupSlot::Lm, &dspark_flash::DSPARK_SHARD_IDS, lm_perf, cancel, |m| {
                let mut lm_prog = |cur, tot| on_progress(MusicProgress { stage: MusicStage::ComposingLm, current: cur, total: tot });
                let align_col = super::align::AlignAttnCollector::try_new(
                    &cfg,
                    m,
                    prepared.lyric_align.as_ref(),
                )?;
                let t_pf = crate::perf::enabled().then(Instant::now);
                let (mut backend, mut session) = self.start_dspark_session_cached(
                    m, &cfg, markov, &prepared.lm_prefix_ids,
                    prepared.target_frames, req.seed, req.sample_params, seg_id, align_col, cancel,
                )?;
                prefill_ms = t_pf.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1000.0);
                let mut lm_perf_buf = crate::perf::LmWinPerf::default();
                let lm_prof = crate::perf::enabled();
                let _ = session.step_until_profiled(
                    &mut backend,
                    markov,
                    prepared.target_frames,
                    req.sample_params,
                    Some(&mut lm_prog),
                    None,
                    lm_prof.then_some(&mut lm_perf_buf),
                    cancel,
                )?;
                if lm_prof {
                    lm_perf_buf.emit_win(seg_id, 0);
                }
                let col = session.take_align_collector();
                Ok((session.into_result(), col))
            })?;
            (res.tokens, col)
        } else {
            self.clear_lm_prefix_cache();
            self.with_resident_slot(&cfg, NpuGroupSlot::Lm, music::shard_ids(), lm_perf, cancel, |m| {
                let mut lm_prog = |cur, tot| on_progress(MusicProgress { stage: MusicStage::ComposingLm, current: cur, total: tot });
                let mut align_col = super::align::AlignAttnCollector::try_new(
                    &cfg,
                    m,
                    prepared.lyric_align.as_ref(),
                )?;
                let toks = music::generate_stateful_in_memory_with_align(
                    m, &self.assets, &cfg, &prepared.lm_prefix_ids, prepared.target_frames,
                    req.seed, req.sample_params, Some(&mut lm_prog), align_col.as_mut(), cancel,
                )?;
                Ok((toks, align_col))
            })?
        };
        let lm_ms = t_lm.elapsed().as_secs_f64() * 1000.0;
        if cancel.is_cancelled() { return Err(TtsError::Cancelled); }
        if music_tokens.len() < 2 { return Err(invalid("music LM emitted fewer than 2 tokens")); }

        // Stage 3: RenderingFlow (NPU) || DecodingAudio (GPU Vulkan 48 kHz Stereo iSTFT).
        let (use_short_dit, flow_shards, flow_frames, _dit_seq, _eff_text_budget) =
            choose_flow_group(&cfg, p_len, l_len, Some(music_tokens.len()), resolved_reference.as_deref());
        let flow_shard_refs = flow_shards.as_refs();
        let redo_frames = flow::window_overlap(flow_frames).min(flow::window_redo(flow_frames));
        let (effective_ref, skip_frames) = match resolve_effective_reference(
            resolved_reference.as_deref(),
            music_tokens.len(),
            flow_frames,
            redo_frames,
        ) {
            Some((slice, frames)) => (Some(slice), frames),
            None => (None, 0),
        };
        let lyric_alignment = match (raw_align_col, prepared.lyric_align.as_ref(), cfg.align_attn.as_ref()) {
            (Some(col), Some(la), Some(meta)) => {
                if cancel.is_cancelled() { return Err(TtsError::Cancelled); }
                let tl = col.finish_with_skip(la, meta, skip_frames);
                if cancel.is_cancelled() { return Err(TtsError::Cancelled); }
                if let Some(ref timeline) = tl {
                    on_lyric_alignment(timeline);
                }
                tl
            }
            _ => None,
        };
        let initial_skip_samples = skip_frames
            .checked_mul(samples_per_latent_f32)
            .ok_or_else(|| invalid("skip_samples overflow"))?;
        let target_samples = music_tokens.len()
            .checked_sub(skip_frames)
            .and_then(|n| n.checked_mul(samples_per_latent_f32))
            .ok_or_else(|| invalid("target_samples overflow"))?;

        let (_, flow_perf) = select_stage_perf_hints(req.is_background, self.current_thermal());
        let flow_req = FlowSlotRequest {
            cfg: &cfg,
            shard_refs: &flow_shard_refs,
            shards: &flow_shards,
            prompt_proj: &prompt_proj,
            lyrics_proj: &lyrics_proj,
            use_short_dit,
            music_tokens: &music_tokens,
            seed: req.seed,
            effective_ref,
            flow_perf,
            seg_id,
        };
        let (latents, emitted_samples, flow_ms, decode_ms) = if let Some(ref npu_meta) = npu_meta_opt {
            // All-NPU monolithic path (0% GPU): render all DiT windows, then run NPU vocoder
            // before calling `on_npu_released` and dropping `npu_guard`.
            on_decoder_mode_256(false);
            let t_flow_only = Instant::now();
            let mut noop_win = |_: &[f32], _: usize, _: bool, _: &mut dyn FnMut(MusicProgress), _: &mut dyn FnMut(&[f32])| Ok(());
            let latents = self.render_flow_slot_with_window_hook(
                &flow_req,
                cancel,
                on_progress,
                on_pcm_chunk,
                None,
                &mut noop_win,
            )?;
            let flow_ms = t_flow_only.elapsed().as_secs_f64() * 1000.0;

            let cur_th = self.current_thermal();
            let dec_perf = select_decoder_perf_hint(req.is_background, cur_th);
            let tail_perf = select_decoder_tail_perf_hint(npu_meta.tail.micro_kernel.is_some(), cur_th as u8);
            let dec_ids = npu_meta.subgraph_ids();
            let mut npu_dec = NpuAceDecoder::new(npu_meta.clone(), initial_skip_samples)?;
            npu_dec.set_seg_id(seg_id);
            npu_dec.set_stage_perf_hints(dec_perf, tail_perf);
            let _npu_dec_bytes_guard = ActiveNpuDecoderBytesGuard::acquire(
                &self.active_npu_decoder_bytes,
                npu_dec.estimated_rss_bytes(),
            );
            let mut emitted_samples = 0usize;
            let t_dec = Instant::now();
            self.with_resident_slot_arc(&cfg, NpuGroupSlot::Dec, &dec_ids, dec_perf, cancel, |dec_flash| {
                let mut cb_err: Option<TtsError> = None;
                let res = npu_dec.push_finalized_latents(
                    &**dec_flash,
                    &latents,
                    true,
                    cancel,
                    &mut |chunk| {
                        if cb_err.is_some() {
                            return;
                        }
                        if cancel.is_cancelled() {
                            cb_err = Some(TtsError::Cancelled);
                            return;
                        }
                        on_pcm_chunk(chunk);
                        emitted_samples += chunk.len();
                        if cancel.is_cancelled() {
                            cb_err = Some(TtsError::Cancelled);
                            return;
                        }
                        on_progress(MusicProgress {
                            stage: MusicStage::DecodingAudio,
                            current: emitted_samples,
                            total: target_samples,
                        });
                    },
                );
                if let Some(err) = cb_err {
                    return Err(err);
                }
                res
            })?;
            let decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
            if cancel.is_cancelled() {
                drop(npu_guard.take());
                return Err(TtsError::Cancelled);
            }
            if emitted_samples != target_samples {
                drop(npu_guard.take());
                return Err(invalid(format!(
                    "decoded sample count mismatch: emitted {emitted_samples} != expected {target_samples}"
                )));
            }
            if prof {
                crate::perf::emit(|| {
                    format!("ev=npu_release t_ms={} seg={seg_id}", crate::perf::mono_ms())
                });
            }
            on_npu_released(&latents);
            drop(npu_guard.take());
            (latents, emitted_samples, flow_ms, decode_ms)
        } else if ext_decoder_opt
            .as_ref()
            .is_some_and(|d| d.prefers_sequential_decode())
        {
            // Synchronous external decoder (e.g. Apple ANE): never spawn a GPU worker.
            // Decode sequentially and hold `npu_guard` until after the final vocoder tile,
            // cancellation check, and sample count validation succeed.
            let ext_decoder = ext_decoder_opt.expect("checked is_some");
            let sync_dec =
                SequentialDecoderState::new_external(ext_decoder, &self.assets, on_decoder_mode_256);
            let initial_skip_sent = Cell::new(false);
            let t_flow_only = Instant::now();
            let mut on_win = |finalized: &[f32],
                              _fin_frames: usize,
                              is_final: bool,
                              prog: &mut dyn FnMut(MusicProgress),
                              pcm: &mut dyn FnMut(&[f32])|
             -> Result<(), TtsError> {
                let skip_opt = (!initial_skip_sent.replace(true)).then_some(initial_skip_samples);
                sync_dec.push_window(
                    finalized,
                    is_final,
                    skip_opt,
                    target_samples,
                    voice_runtime::PerfHint::Balanced,
                    voice_runtime::PerfHint::Balanced,
                    cancel,
                    prog,
                    pcm,
                )
            };
            let flow_res = self.render_flow_slot_with_window_hook(
                &flow_req,
                cancel,
                on_progress,
                on_pcm_chunk,
                None,
                &mut on_win,
            );
            let flow_ms = (t_flow_only.elapsed().as_secs_f64() * 1000.0 - sync_dec.decode_ms.get()).max(0.0);
            let latents = match flow_res {
                Ok(l) => l,
                Err(err) => {
                    sync_dec.abort(&mut npu_guard);
                    return Err(err);
                }
            };
            let mut emit_release = |lat: &[f32]| {
                if prof {
                    crate::perf::emit(|| {
                        format!("ev=npu_release t_ms={} seg={seg_id}", crate::perf::mono_ms())
                    });
                }
                on_npu_released(lat);
            };
            let (emitted_samples, decode_ms) = sync_dec.finish(
                &mut npu_guard,
                &latents,
                target_samples,
                cancel,
                &mut emit_release,
            )?;
            (latents, emitted_samples, flow_ms, decode_ms)
        } else {
            let ext_decoder = ext_decoder_opt
                .ok_or_else(|| TtsError::Internal("no active decoder backend".into()))?;
            std::thread::scope(|scope| -> Result<(Vec<f32>, usize, f64, f64), TtsError> {
                let mut bridge = GpuDrainBridge::spawn(
                    scope, ext_decoder, self.gpu_gate.clone(), gpu_ticket, seg_id, self.assets.clone(), cancel, on_decoder_mode_256,
                );
                let initial_skip_sent = Cell::new(false);
                let t_flow_only = Instant::now();
                let mut on_win = |finalized: &[f32],
                                  _fin_frames: usize,
                                  is_final: bool,
                                  prog: &mut dyn FnMut(MusicProgress),
                                  pcm: &mut dyn FnMut(&[f32])|
                 -> Result<(), TtsError> {
                    let skip_opt = (!initial_skip_sent.replace(true)).then_some(initial_skip_samples);
                    bridge.send_latent_msg(
                        Some((finalized.to_vec(), is_final, skip_opt)),
                        target_samples,
                        prog,
                        pcm,
                    )
                };
                let mut on_step = |prog: &mut dyn FnMut(MusicProgress), pcm: &mut dyn FnMut(&[f32])| {
                    bridge.drain_ready(target_samples, prog, pcm)
                };
                let flow_res = self.render_flow_slot_with_window_hook(
                    &flow_req,
                    cancel,
                    &mut *on_progress,
                    &mut *on_pcm_chunk,
                    Some(&mut on_step),
                    &mut on_win,
                );

                // `with_resident_slot` has already dropped the resident mutex; drop `lat_tx` now.
                let flow_ms = t_flow_only.elapsed().as_secs_f64() * 1000.0;
                bridge.close_latents();

                let latents = match flow_res {
                    Ok(l) => l,
                    Err(err) => {
                        bridge.abort_worker(&mut npu_guard);
                        return Err(err);
                    }
                };

                let mut emit_release = |lat: &[f32]| {
                    crate::perf::emit(|| {
                        format!("ev=npu_release t_ms={} seg={seg_id}", crate::perf::mono_ms())
                    });
                    on_npu_released(lat);
                };
                let (emitted_samples, worker_decode_ms) = bridge.finish_gpu_drain(
                    &mut npu_guard,
                    &latents,
                    target_samples,
                    &mut emit_release,
                    on_progress,
                    on_pcm_chunk,
                )?;
                Ok((latents, emitted_samples, flow_ms, worker_decode_ms))
            })?
        };

        let timings = StageTimings {
            text_ms,
            lm_ms,
            flow_ms,
            decode_ms,
            total_ms: t_total.elapsed().as_secs_f64() * 1000.0,
        };
        crate::perf::emit(|| {
            format!(
                "ev=seg_end t_ms={} seg={seg_id} wall_ms={:.2} prefill_ms={prefill_ms:.2} lm_ms={:.2} dit_ms={:.2} dec_ms={:.2} pcm_samples={emitted_samples}",
                crate::perf::mono_ms(),
                timings.total_ms,
                timings.lm_ms,
                timings.flow_ms,
                timings.decode_ms,
            )
        });
        Ok(GeneratedSongInfo {
            sample_rate: ACE_SAMPLE_RATE, channels: ACE_CHANNELS, frames: music_tokens.len(),
            total_samples: emitted_samples, music_tokens, latents, timings, resolved_language: prepared.resolved_language,
            lyric_alignment,
        })
    }
}
